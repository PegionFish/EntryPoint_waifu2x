"""waifu2x_runner.py — nunif waifu2x CLI 子进程封装（PLAN_WAIFU2X_MODULE D2）。

职责：
- 输入落地：上传字节写 tempfile（EP_WORKSPACE 优先，保留原始后缀供 CLI 图/视频分派）
- 输出路径：params.output_path（执行器注入）优先；否则
  `<EP_WORKSPACE>/waifu2x/<uuid>.<ext>`（图片 ext=format，视频 ext=video_format）
- 命令组装：`[venv_python, "-m", "waifu2x.cli", ...]`，PYTHONPATH=<EP_MODULE_DIR>/nunif，
  参数映射严格按 PLAN §2 冻结表（有声明默认值的参数恒传；可选参数有值才传；--tta 仅真时传）
- 权重解析：EP_MODEL_DIR 下找含 `swin_unet` 子目录的路径；EP_MODEL_DIR 为 zip 时
  解压到同目录 `<name>-extracted/` 再找；--model-dir 指向 `swin_unet/<style>` 叶子目录
  （上游 Waifu2x 从 model_dir 平铺加载 .pth，且 --model-dir 指定后 --style 被忽略，
  因此 style 通过叶子目录选择生效；上游 native 等价：scan ≡ art_scan）
- 进度：stderr 逐行读，解析 tqdm 风格 `N%`（含 \\r 单行多值），百分比变化才回调
- 失败：非零退出码 → RunnerError（stderr 尾部 40 行）；超时 → RunnerTimeout（先 kill）

本模块不依赖 torch/nunif 本体；测试经 PYTHONPATH 注入 tests/fake_nunif 假包。
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Callable, Optional

# ── 超时（冻结：图片 1800s / 视频 7200s；env 覆盖仅用于测试/运维调参） ──


def image_timeout() -> int:
    return int(os.environ.get("WAIFU2X_IMAGE_TIMEOUT", "1800") or "1800")


def video_timeout() -> int:
    return int(os.environ.get("WAIFU2X_VIDEO_TIMEOUT", "7200") or "7200")


class ModelNotFoundError(RuntimeError):
    """EP_MODEL_DIR 缺失 / zip 未含 swin_unet / style 叶子目录缺失。"""


class RunnerError(RuntimeError):
    """子进程执行失败（非零退出码 / 无产物）。"""

    def __init__(self, message: str, stderr_tail: str = ""):
        super().__init__(message)
        self.stderr_tail = stderr_tail


class RunnerTimeout(RunnerError):
    """子进程超出推理时限（已被 kill）。"""


TQDM_PERCENT_RE = re.compile(r"(\d+)%")

# style（PLAN §2 冻结选项）→ nunif 权重叶子目录名（waifu2x/ui_utils.py native 映射）
STYLE_LEAVES = {"art": "art", "photo": "photo", "art_scan": "art_scan"}

IMAGE_EXTS = {".png", ".webp", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}
VIDEO_EXTS = {
    ".mp4", ".mkv", ".avi", ".webm", ".mov", ".m4v",
    ".mpg", ".mpeg", ".ts", ".flv", ".wmv",
}


def allowed_input_exts(capability: str) -> set[str]:
    return VIDEO_EXTS if capability == "upscale_video" else IMAGE_EXTS


# ── 路径与环境（每次调用读 env，便于测试 monkeypatch 隔离） ──────────


def module_dir() -> Path:
    return Path(os.environ.get("EP_MODULE_DIR") or Path(__file__).resolve().parent)


def nunif_root() -> Path:
    """nunif 克隆根目录（PYTHONPATH 注入点；`waifu2x` 包位于其下）。"""
    return module_dir() / "nunif"


def _tail(lines: list[str], n: int) -> str:
    return "\n".join(lines[-n:])


# ── 权重解析（D4：平台下载 zip / 解压目录均可） ──────────────────────


def _find_swin_unet_dir(base: Path, deep: bool) -> Optional[Path]:
    """在 base 下定位 `swin_unet` 子目录；deep=False 只查一层（health 快路径）。"""
    direct = base / "swin_unet"
    if direct.is_dir():
        return direct
    try:
        if deep:
            for hit in sorted(base.rglob("swin_unet")):
                if hit.is_dir():
                    return hit
        else:
            for child in sorted(base.iterdir()):
                if child.is_dir() and (child / "swin_unet").is_dir():
                    return child / "swin_unet"
    except OSError:
        return None
    return None


def extracted_zip_candidate(zip_path: Path) -> Path:
    """zip → 同目录 `<name>-extracted/` 约定（PLAN §0/D4）。"""
    return zip_path.parent / (zip_path.stem + "-extracted")


def extract_model_archive(zip_path: Path, dest: Optional[Path] = None) -> Path:
    """幂等解压模型 zip；返回解压目录。zip 内无 swin_unet → ModelNotFoundError。"""
    dest = dest or extracted_zip_candidate(zip_path)
    if _find_swin_unet_dir(dest, deep=True):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            if Path(info.filename).is_absolute() or ".." in parts:
                raise ModelNotFoundError(
                    f"unsafe path in model archive: {info.filename!r}"
                )
        zf.extractall(dest)
    if not _find_swin_unet_dir(dest, deep=True):
        raise ModelNotFoundError(
            f"model archive has no swin_unet directory: {zip_path}"
        )
    return dest


def resolve_model_root(env_dir: Optional[str]) -> Path:
    """EP_MODEL_DIR → 含 `swin_unet` 子目录的模型根目录（zip 惰性解压）。"""
    if not env_dir:
        raise ModelNotFoundError("EP_MODEL_DIR is not set")
    base = Path(env_dir)
    if base.is_file() and base.suffix.lower() == ".zip":
        base = extract_model_archive(base)
    if base.is_dir():
        hit = _find_swin_unet_dir(base, deep=True)
        if hit is not None:
            return hit.parent
    raise ModelNotFoundError(
        f"no swin_unet model directory found under {env_dir!r}"
    )


def resolve_weights_dir(model_root: Path, style: str) -> Path:
    """模型根 → style 对应的权重叶子目录（--model-dir 实参）。"""
    leaf = STYLE_LEAVES.get(style)
    if leaf is None:
        raise ModelNotFoundError(f"unsupported style: {style!r}")
    weights = model_root / "swin_unet" / leaf
    if not weights.is_dir():
        raise ModelNotFoundError(
            f"weights directory for style {style!r} not found: {weights}"
        )
    return weights


def find_model_archive(env_dir: Optional[str]) -> Optional[Path]:
    """定位待解压的模型 zip：EP_MODEL_DIR 本身是 zip，或其目录下的单个 zip
    （平台 url 下载的实际落位：`<target_dir>/<原文件名>.zip`）。"""
    if not env_dir:
        return None
    base = Path(env_dir)
    if base.is_file() and base.suffix.lower() == ".zip":
        return base
    if base.is_dir():
        try:
            zips = sorted(p for p in base.glob("*.zip") if p.is_file())
        except OSError:
            return None
        if len(zips) == 1:
            return zips[0]
    return None


def peek_model_state() -> tuple[str, str]:
    """health 快速探测（只做一两层目录检查，无网络/无解压副作用）。

    返回 (state, reason)；state ∈ {"ok", "starting", "unavailable"}。
    """
    env_dir = os.environ.get("EP_MODEL_DIR")
    if not env_dir:
        return "unavailable", "EP_MODEL_DIR is not set"
    base = Path(env_dir)
    if base.is_file() and base.suffix.lower() == ".zip":
        dest = extracted_zip_candidate(base)
        if _find_swin_unet_dir(dest, deep=True):
            return "ok", str(dest)
        return "starting", f"model archive not extracted yet: {env_dir}"
    if base.is_dir():
        if _find_swin_unet_dir(base, deep=False):
            return "ok", str(base)
        # 浅层未见 → 深层确认一次（上游 zip 内层还有 pretrained_models/ 一级，
        # 解压完成后 swin_unet 距 EP_MODEL_DIR 两层深；rglob 代价可忽略）
        if _find_swin_unet_dir(base, deep=True):
            return "ok", str(base)
        # 目录里躺着一个待解压的 zip（平台 url 下载落位）→ 触发后台解压
        archive = find_model_archive(env_dir)
        if archive is not None:
            return "starting", f"model archive not extracted yet: {archive}"
        return "unavailable", f"no swin_unet directory under {env_dir}"
    return "unavailable", f"EP_MODEL_DIR does not exist: {env_dir}"


# ── 输入落地与输出路径（realesr 同款规则：output_path 注入优先） ─────


def materialize_input(data: bytes, filename: str) -> Path:
    """上传字节 → tempfile（EP_WORKSPACE 优先），保留原始后缀供 CLI 分派。"""
    ws = os.environ.get("EP_WORKSPACE") or ""
    base = Path(ws) if ws else Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename or "").suffix or ".bin"
    fd, name = tempfile.mkstemp(dir=str(base), prefix="waifu2x-input-", suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return Path(name)


def build_output_path(params: dict, capability: str) -> Path:
    """输出路径：params.output_path（执行器注入）优先；否则
    `<EP_WORKSPACE>/waifu2x/<uuid>.<ext>`（PLAN §2 输出规则）。"""
    injected = params.get("output_path")
    if injected:
        out = Path(str(injected)).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        return out
    ext = params["video_format"] if capability == "upscale_video" else params["format"]
    ws = os.environ.get("EP_WORKSPACE") or ""
    out_dir = (Path(ws) if ws else Path(tempfile.gettempdir())) / "waifu2x"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{uuid.uuid4().hex}.{ext}"


# ── 命令组装（PLAN §2 冻结表逐行映射） ───────────────────────────────


def gpu_arg() -> str:
    """EP_BACKEND=cuda → --gpu <EP_DEVICE_INDEX|0>；cpu → --gpu -1。"""
    backend = os.environ.get("EP_BACKEND", "cuda").strip().lower()
    if backend == "cpu":
        return "-1"
    try:
        index = int(os.environ.get("EP_DEVICE_INDEX", "0") or "0")
    except ValueError:
        index = 0
    return str(max(0, index))


def build_command(
    *,
    params: dict,
    capability: str,
    in_path: Path,
    out_path: Path,
    weights_dir: Path,
    python: Optional[str] = None,
) -> list[str]:
    """组装 `python -m waifu2x.cli` 命令行（D2；上游不可 pip 安装，仓库根运行）。

    映射规则：有声明默认值的参数恒传（保证行为与 /info 声明一致）；
    tile_size/batch_size/start_time/end_time 有值才传；--tta 仅真时传。
    """
    cmd = [
        python or sys.executable,
        "-m", "waifu2x.cli",
        "-i", str(in_path),
        "-o", str(out_path),
        "--method", str(params["method"]),
        "--noise-level", str(params["noise_level"]),
        "--style", str(params["style"]),
        "--model-dir", str(weights_dir),
        "--gpu", gpu_arg(),
    ]
    if capability == "upscale_image":
        cmd += ["--format", str(params["format"])]
    else:
        cmd += [
            "--video-format", str(params["video_format"]),
            "--video-codec", str(params["video_codec"]),
            "--crf", str(params["crf"]),
            "--preset", str(params["preset"]),
            "--max-fps", str(params["max_fps"]),
        ]
    if params.get("tta"):
        cmd.append("--tta")
    if params.get("tile_size") is not None:
        cmd += ["--tile-size", str(params["tile_size"])]
    if params.get("batch_size") is not None:
        cmd += ["--batch-size", str(params["batch_size"])]
    if params.get("start_time"):
        cmd += ["--start-time", str(params["start_time"])]
    if params.get("end_time"):
        cmd += ["--end-time", str(params["end_time"])]
    return cmd


def _subprocess_env() -> dict:
    env = dict(os.environ)
    root = str(nunif_root())
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{root}{os.pathsep}{existing}" if existing else root
    return env


# ── 子进程执行与进度解析 ─────────────────────────────────────────────


def _pump(
    stream, sink: list[str], on_progress: Optional[Callable[[int]], None],
    last_pct: list[int],
) -> None:
    """逐行读子进程输出；stderr 侧解析 tqdm `N%`（含 \\r 同行多值，取最新）。"""
    try:
        for line in iter(stream.readline, ""):
            sink.append(line.rstrip("\r\n"))
            if on_progress is None:
                continue
            matches = TQDM_PERCENT_RE.findall(line)
            if not matches:
                continue
            pct = max(0, min(100, int(matches[-1])))
            if pct != last_pct[0]:  # 节流：百分比变化才回调
                last_pct[0] = pct
                try:
                    on_progress(pct)
                except Exception:  # 回调异常不拖垮推理
                    pass
    finally:
        with contextlib.suppress(Exception):
            stream.close()


def _execute(
    cmd: list[str], *, timeout: int, on_progress: Optional[Callable[[int]], None]
) -> tuple[int, list[str], list[str]]:
    """运行子进程；超时 kill → RunnerTimeout；返回 (rc, stdout 行, stderr 行)。"""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_subprocess_env(),
        cwd=str(nunif_root()),
    )
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    last_pct = [-1]
    threads = [
        threading.Thread(
            target=_pump,
            args=(proc.stdout, stdout_lines, None, [-1]),
            daemon=True,
        ),
        threading.Thread(
            target=_pump,
            args=(proc.stderr, stderr_lines, on_progress, last_pct),
            daemon=True,
        ),
    ]
    for t in threads:
        t.start()
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                with contextlib.suppress(Exception):
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=10)
                raise RunnerTimeout(
                    f"waifu2x timed out after {timeout}s (process killed)",
                    stderr_tail=_tail(stderr_lines, 40),
                )
            try:
                rc = proc.wait(timeout=min(remaining, 0.5))
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        for t in threads:
            t.join(timeout=10)
    return rc, stdout_lines, stderr_lines


# ── 入口 ─────────────────────────────────────────────────────────────


def run_inference(
    *,
    input_bytes: bytes,
    input_filename: str,
    params: dict,
    capability: str,
    on_progress: Optional[Callable[[int], None]] = None,
) -> Path:
    """同步执行一次 waifu2x 推理，返回输出文件绝对路径。

    抛出：ModelNotFoundError / RunnerTimeout / RunnerError。
    """
    if capability not in ("upscale_image", "upscale_video"):
        raise ValueError(f"unknown capability: {capability!r}")
    in_path = materialize_input(input_bytes, input_filename)
    injected = bool(params.get("output_path"))
    out_path = build_output_path(params, capability)
    try:
        model_root = resolve_model_root(os.environ.get("EP_MODEL_DIR"))
        weights_dir = resolve_weights_dir(model_root, params["style"])
        cmd = build_command(
            params=params,
            capability=capability,
            in_path=in_path,
            out_path=out_path,
            weights_dir=weights_dir,
        )
        timeout = video_timeout() if capability == "upscale_video" else image_timeout()
        rc, _stdout_lines, stderr_lines = _execute(
            cmd, timeout=timeout, on_progress=on_progress
        )
        if rc != 0:
            raise RunnerError(
                f"waifu2x exited with code {rc}",
                stderr_tail=_tail(stderr_lines, 40),
            )
        if not out_path.is_file():
            raise RunnerError(
                f"waifu2x did not produce the expected output file: {out_path}",
                stderr_tail=_tail(stderr_lines, 40),
            )
        return out_path
    except BaseException:
        # 失败时清理自建输出（执行器注入的 output_path 归平台所有，不碰）
        if not injected:
            with contextlib.suppress(OSError):
                out_path.unlink(missing_ok=True)
        raise
    finally:
        with contextlib.suppress(OSError):
            in_path.unlink(missing_ok=True)
