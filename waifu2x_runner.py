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

import collections
import contextlib
import json
import logging
import os
import queue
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

logger = logging.getLogger("waifu2x.runner")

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


# ── 常驻 worker 模式（perf：消除每请求 torch/CUDA/权重冷启动） ──────────────
#
# CLI 模式每张图冷起子进程：torch 导入 ~1.8s + CUDA 上下文 + 214MB 权重加载
# 合计 ~3.5s 固定开销，GPU 实忙仅占墙钟 ~1/3（141/P4 采样实测）。worker 模式
# 拉起一次 waifu2x_worker.py 常驻进程（内缓 Waifu2x 引擎 + 已加载权重），
# 每请求只做图像推理；协议为行式 JSON、响应行带 @@EPW@@ 前缀。
#
# - 开关：WAIFU2X_WORKER ∈ {1,true,yes,on}（缺省关闭，行为与旧版完全一致）；
#   仅 upscale_image 走 worker，upscale_video 恒走 CLI（长任务冷启动占比可忽略）
# - 失败语义：worker 任何失败（超时/崩溃/响应错误）→ kill 后**回退 CLI 模式**
#   重跑该请求——任务不因 worker 故障失败，只多一次冷启动代价
# - 序列化：worker 单实例 + 锁，与适配器 Semaphore(1) 并发闸同口径

WORKER_SCRIPT = Path(__file__).with_name("waifu2x_worker.py")
_RESPONSE_PREFIX = "@@EPW@@"


def _worker_enabled() -> bool:
    return os.environ.get("WAIFU2X_WORKER", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _worker_spawn_timeout() -> int:
    # ready 行等待上限：覆盖 torch 冷页缓存导入（热机 ~2s，冷盘放宽到 120s）
    return int(os.environ.get("WAIFU2X_WORKER_SPAWN_TIMEOUT", "120") or "120")


class _WorkerProcess:
    """单例常驻 worker：懒拉起、请求-响应（带超时）、崩溃后由调用方 kill。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        self._out_queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stderr_buf: "collections.deque[str]" = collections.deque(maxlen=200)
        self._stderr_thread: Optional[threading.Thread] = None
        self._next_id = 1

    # ── 生命周期 ─────────────────────────────────────────────────────────

    def _spawn_locked(self) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, str(WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_subprocess_env(),
            cwd=str(nunif_root()),
        )
        self._out_queue = queue.Queue()
        self._reader = threading.Thread(
            target=self._pump_stdout, args=(self._proc.stdout, self._out_queue),
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr, args=(self._proc.stderr,),
            daemon=True,
        )
        self._reader.start()
        self._stderr_thread.start()

        # 等 ready 行（torch 导入完成后宣告）
        deadline = time.monotonic() + _worker_spawn_timeout()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.kill()
                raise RunnerError(
                    "worker did not report ready in time",
                    stderr_tail=self.stderr_tail(),
                )
            try:
                line = self._out_queue.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                if self._proc.poll() is not None:
                    raise RunnerError(
                        f"worker exited during startup (rc={self._proc.returncode})",
                        stderr_tail=self.stderr_tail(),
                    )
                continue
            if line is None:
                raise RunnerError(
                    "worker stdout closed during startup",
                    stderr_tail=self.stderr_tail(),
                )
            payload = self._parse_line(line)
            if payload is not None and payload.get("op") == "ready":
                return

    @staticmethod
    def _pump_stdout(stream, out_queue) -> None:
        for line in stream:
            out_queue.put(line)
        out_queue.put(None)

    def _pump_stderr(self, stream) -> None:
        for line in stream:
            self._stderr_buf.append(line.rstrip("\n"))

    def _parse_line(self, line: str) -> Optional[dict]:
        if not line.startswith(_RESPONSE_PREFIX):
            return None  # 第三方库向 stdout 混印的杂行，忽略
        try:
            return json.loads(line[len(_RESPONSE_PREFIX):])
        except json.JSONDecodeError:
            return None

    def stderr_tail(self, n: int = 40) -> str:
        return "\n".join(list(self._stderr_buf)[-n:])

    def kill(self) -> None:
        proc, self._proc, self._reader = self._proc, None, None
        if proc is not None:
            with contextlib.suppress(Exception):
                proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=10)

    # ── 请求-响应 ────────────────────────────────────────────────────────

    def infer(self, **kwargs) -> None:
        """阻塞版：持锁执行单图推理（池全忙时的排队入口）。"""
        with self._lock:
            self._infer_locked(**kwargs)

    def try_infer(self, **kwargs) -> bool:
        """非阻塞版：worker 空闲则执行并返回 True；忙则立即 False（池轮转下一台）。"""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            self._infer_locked(**kwargs)
            return True
        finally:
            self._lock.release()

    def _infer_locked(
        self,
        *,
        input_path: Path,
        output_path: Path,
        weights_dir: Path,
        gpu: int,
        method: str,
        noise_level: int,
        tile_size: Optional[int],
        batch_size: Optional[int],
        tta: bool,
        timeout: int,
    ) -> None:
        """执行单图推理（调用方持锁）；失败抛 RunnerTimeout / RunnerError。"""
        if self._proc is None or self._proc.poll() is not None:
            self.kill()
            self._spawn_locked()
        assert self._proc is not None and self._proc.stdin is not None

        req_id = self._next_id
        self._next_id += 1
        request = {
            "id": req_id,
            "op": "infer",
            "input": str(input_path),
            "output": str(output_path),
            "weights_dir": str(weights_dir),
            "gpu": gpu,
            "method": method,
            "noise_level": noise_level,
            "tile_size": tile_size,
            "batch_size": batch_size,
            "tta": tta,
        }
        deadline = time.monotonic() + timeout
        try:
            self._proc.stdin.write(json.dumps(request) + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            self.kill()
            raise RunnerError(f"worker stdin write failed: {exc}",
                              stderr_tail=self.stderr_tail())

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.kill()
                raise RunnerTimeout(
                    f"waifu2x worker timed out after {timeout}s (process killed)",
                    stderr_tail=self.stderr_tail(),
                )
            try:
                line = self._read_next(min(remaining, 0.5))
            except (queue.Empty, TimeoutError):
                if self._proc.poll() is not None:
                    self.kill()
                    raise RunnerError(
                        f"worker died during inference (rc={self._proc.returncode})",
                        stderr_tail=self.stderr_tail(),
                    )
                continue
            if line is None:
                self.kill()
                raise RunnerError("worker stdout closed during inference",
                                  stderr_tail=self.stderr_tail())
            payload = self._parse_line(line)
            if payload is None or payload.get("id") != req_id:
                continue
            if payload.get("ok"):
                if not output_path.is_file():
                    raise RunnerError(
                        f"worker did not produce the expected output file: {output_path}",
                        stderr_tail=self.stderr_tail(),
                    )
                return
            raise RunnerError(
                f"worker inference failed: {payload.get('error', 'unknown')}",
                stderr_tail=self.stderr_tail(),
            )

    def _read_next(self, timeout: float) -> "str | None":
        """从 stdout 泵线程取下一行（带 timeout；TimeoutError → 上层轮询进程存活）。"""
        try:
            return self._out_queue.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError


# ── worker 池（§6.8 动态并发的模块侧支撑） ──────────────────────────────────
#
# EP 按显存余额与 manifest `[compute] max_concurrent` 准入并发任务；适配器
# 侧以等容量 worker 进程池承接：每个 worker 独立引擎/显存（P4 上单实例
# ~1.3GB，8G 卡放 2 路），轮转分发、优先空闲实例。池容量 = 环境变量
# WAIFU2X_MAX_CONCURRENT（缺省 1 = 单 worker，行为与旧版一致），必须与
# module.toml 的 max_concurrent 声明一致。

_POOL: Optional["_WorkerPool"] = None
_POOL_LOCK = threading.Lock()


def max_concurrent() -> int:
    """池容量（= /info 报告的模块并发上限；module.toml 声明须与此一致）。"""
    try:
        return max(1, int(os.environ.get("WAIFU2X_MAX_CONCURRENT", "1") or "1"))
    except ValueError:
        return 1


def _get_pool() -> "_WorkerPool":
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = _WorkerPool(max_concurrent())
        return _POOL


def _kill_pool() -> None:
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.kill_all()


# 兼容旧名（测试/运维脚本）
_kill_worker = _kill_pool


class _WorkerPool:
    """N 个常驻 worker 的轮转池：优先派发空闲实例，全忙时排队等待。"""

    def __init__(self, size: int) -> None:
        self._size = max(1, size)
        self._workers = [_WorkerProcess() for _ in range(self._size)]
        self._idx = 0
        self._idx_lock = threading.Lock()

    @property
    def size(self) -> int:
        return self._size

    def infer(self, **kwargs) -> None:
        with self._idx_lock:
            idx = self._idx
            self._idx = (self._idx + 1) % self._size
        # 优先空闲 worker（从轮转位起扫一圈）；全忙 → 轮转位阻塞等待
        for off in range(self._size):
            w = self._workers[(idx + off) % self._size]
            if w.try_infer(**kwargs):
                return
        self._workers[idx].infer(**kwargs)

    def kill_all(self) -> None:
        for w in self._workers:
            w.kill()


# ── 入口 ─────────────────────────────────────────────────────────────


def _worker_infer_image(*, in_path: Path, out_path: Path, weights_dir: Path,
                        params: dict) -> None:
    _get_pool().infer(
        input_path=in_path,
        output_path=out_path,
        weights_dir=weights_dir,
        gpu=int(gpu_arg()),
        method=str(params["method"]),
        noise_level=int(params["noise_level"]),
        tile_size=params.get("tile_size"),
        batch_size=params.get("batch_size"),
        tta=bool(params.get("tta", False)),
        timeout=image_timeout(),
    )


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

        # worker 模式（WAIFU2X_WORKER=1，仅图片）：常驻进程推理；任何失败
        # 回退 CLI 子进程路径，任务不因 worker 故障失败
        if _worker_enabled() and capability == "upscale_image":
            try:
                _worker_infer_image(in_path=in_path, out_path=out_path,
                                    weights_dir=weights_dir, params=params)
                return out_path
            except RunnerTimeout:
                logger.warning(
                    "waifu2x worker timed out; killed and falling back to CLI subprocess")
            except RunnerError as exc:
                logger.warning(
                    "waifu2x worker failed (%s); falling back to CLI subprocess", exc)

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
