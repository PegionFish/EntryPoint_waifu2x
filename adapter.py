"""adapter.py — EntryPoint waifu2x 模块适配器。

冻结契约：docs/PLAN_WAIFU2X_MODULE.md §0（平台契约）/§1（D1/D2/D3/D4/D6）/
§2（capability 参数冻结表）。范式参照：modules/comfyui-bridge/adapter.py
（FastAPI 结构/错误体/EP-PROGRESS/健康 503）、modules/realesr/adapter.py
（子进程推理/输出路径规则）。

端点：
    GET  /health                 就绪 200 / 启动中或不可用 503（<1s，只查状态位）
    GET  /info                   模块信息 + capability 参数契约（与 PLAN §2 一致）
    POST /predict/upscale_image  multipart `file`(+`params` JSON 字符串) → 图片超分/降噪
    POST /predict/upscale_video  同上 → 视频超分
    POST /predict/{capability}   未登记能力 → 404 INVALID_CAPABILITY

生命周期（D3）：启动 lifespan 后台线程惰性克隆 nunif 到 `<EP_MODULE_DIR>/nunif`
（pin d23721f1b5f0a4c92c3ee1be013180bf298730c5，depth 1，幂等；已存在且 pin 匹配则跳过；
网络失败重试 2 次，间隔 5s；git 原生读取 https_proxy/HTTPS_PROXY 等代理变量）。
WAIFU2X_NUNIF_SEED 指向本地 git 仓库时从它克隆（离线/测试兜底），此时接受 seed HEAD
（本地种子仓库通常不含上游 pin 提交）。克隆进行中/失败 → /health 503。

错误码（ADAPTER_API §3）：INVALID_CAPABILITY(404)/INVALID_PARAMS(422)/
INVALID_INPUT(400)/MODEL_NOT_LOADED(503)/TIMEOUT(504)/INFERENCE_ERROR(500)/
INTERNAL_ERROR(500)；并发闸占用 → 503 QUEUE_FULL。

模块私有环境变量（可选）：
    WAIFU2X_NUNIF_SEED            本地 nunif git 仓库（clone 兜底源，测试/离线）
    WAIFU2X_IMAGE_TIMEOUT         图片推理超时秒（默认 1800）
    WAIFU2X_VIDEO_TIMEOUT         视频推理超时秒（默认 7200）
    WAIFU2X_CLONE_RETRY_DELAY     克隆重试间隔秒（默认 5；测试置 0）
    WAIFU2X_CLONE_DELAY           首次克隆前延迟秒（默认 0；health 迁移测试用）
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

import waifu2x_runner as runner

logger = logging.getLogger("waifu2x")

MODULE_ID = "waifu2x"
MODULE_NAME = "waifu2x"
VERSION = "0.1.0"
DEFAULT_PORT = 8921
DEFAULT_HOST = "127.0.0.1"

NUNIF_REPO = "https://github.com/nagadomi/nunif"
# 冻结 pin（PLAN §0）：master @ 2026-09-08 双侦察核实；测试可 monkeypatch 此常量
NUNIF_PIN = "d23721f1b5f0a4c92c3ee1be013180bf298730c5"
CLONE_ATTEMPTS = 3  # 首次 + 重试 2 次（PLAN §6 风险表）
CLONE_TIMEOUT_SECS = 600.0

# 单并发闸（D2：子进程推理重资源；第二请求立即 503 QUEUE_FULL）
# 并发闸容量 = runner.max_concurrent()（WAIFU2X_MAX_CONCURRENT，缺省 1），
# 与 module.toml `[compute] max_concurrent` 声明及 EP 准入器同口径；
# EP 动态准入是第一道闸，本闸为兜底——超发请求排队（WAIFU2X_QUEUE_TIMEOUT
# 秒，缺省 600）而非立即 503，超时才拒绝。asyncio 原生信号量：排队取消
# 语义干净（线程版信号量在 3.12+ wait_for 下超时不会触发）。
# 按事件循环惰性构建：模块级信号量会绑定首个使用的 loop（测试/多 loop
# 场景下跨 loop 使用直接 RuntimeError）。
_GATE_REF: tuple | None = None
_GATE_LOCK = threading.Lock()


def _get_gate() -> asyncio.Semaphore:
    global _GATE_REF
    loop = asyncio.get_running_loop()
    with _GATE_LOCK:
        if _GATE_REF is None or _GATE_REF[0] is not loop:
            _GATE_REF = (loop, asyncio.Semaphore(runner.max_concurrent()))
        return _GATE_REF[1]


def _queue_timeout_secs() -> float:
    try:
        return float(os.environ.get("WAIFU2X_QUEUE_TIMEOUT", "600") or "600")
    except ValueError:
        return 600.0

# 输入大小护栏（与 module.toml max_file_size_mb 一致，PLAN §2）
MAX_INPUT_MB = {"upscale_image": 100, "upscale_video": 2048}

# ── capability 参数契约（PLAN §2 冻结表；/info 与校验共用此单源） ────


def _p(ptype: str, **kw: Any) -> dict:
    entry = {"type": ptype}
    entry.update(kw)
    return entry


_PRESETS = ["medium", "fast", "slow", "p1", "p2", "p3", "p4", "p5", "p6", "p7"]
_TIME_PATTERN = r"^\d{1,2}:\d{2}:\d{2}$"

_COMMON_PARAMS: dict[str, dict] = {
    "method": _p(
        "select",
        options=["noise_scale", "scale", "noise", "noise_scale4x", "scale4x"],
        default="noise_scale",
    ),
    "noise_level": _p("integer", minimum=0, maximum=3, default=0),
    "style": _p("select", options=["art", "photo", "art_scan"], default="art"),
    "tta": _p("boolean", default=False),
    "tile_size": _p("integer", minimum=16, maximum=1024),  # 可选：有值才传
    "batch_size": _p("integer", minimum=1, maximum=8),  # 可选：有值才传
}
_VIDEO_EXTRA_PARAMS: dict[str, dict] = {
    "video_format": _p("select", options=["mp4", "mkv", "avi"], default="mp4"),
    "video_codec": _p(
        "select", options=["libx264", "h264_nvenc", "hevc_nvenc"], default="libx264"
    ),
    "crf": _p("integer", minimum=0, maximum=51, default=20),
    "preset": _p("select", options=_PRESETS, default="medium"),
    "max_fps": _p("integer", minimum=1, maximum=240, default=128),
    "start_time": _p("string", pattern=_TIME_PATTERN, default=""),  # 空=未提供
    "end_time": _p("string", pattern=_TIME_PATTERN, default=""),  # 空=未提供
}
# 视频：method 去掉 4x；format 固定由 video_format 决定（PLAN §2）
_VIDEO_METHODS = ["noise_scale", "scale", "noise"]

PARAM_SPECS: dict[str, dict[str, dict]] = {
    "upscale_image": {
        **_COMMON_PARAMS,
        "format": _p("select", options=["png", "webp"], default="png"),
    },
    "upscale_video": {
        **{k: dict(v) for k, v in _COMMON_PARAMS.items() if k != "method"},
        "method": _p("select", options=_VIDEO_METHODS, default="noise_scale"),
        **_VIDEO_EXTRA_PARAMS,
    },
}
CAPABILITIES: list[dict] = [
    {
        "name": "upscale_image",
        "input_type": "image",
        "output_type": "file",
        "params": PARAM_SPECS["upscale_image"],
    },
    {
        "name": "upscale_video",
        "input_type": "video",
        "output_type": "file",
        "params": PARAM_SPECS["upscale_video"],
    },
]


# ── nunif 惰性克隆状态（D3；health 只读状态位，<1s 响应） ────────────

_STATE_LOCK = threading.Lock()
_STATE: dict[str, Any] = {
    "status": "starting",  # starting | ready | unavailable
    "reason": "initializing",
    "head": None,
    "pin_match": False,
}
_READY = threading.Event()

_MODEL_EXTRACT_LOCK = threading.Lock()
_MODEL_EXTRACT: dict[str, Any] = {"running": False, "error": None}


def _set_state(
    status: str, reason: str, head: Optional[str] = None, pin_match: bool = False
) -> None:
    with _STATE_LOCK:
        _STATE["status"] = status
        _STATE["reason"] = reason
        _STATE["head"] = head
        _STATE["pin_match"] = pin_match
    if status == "ready":
        _READY.set()


def wait_ready(timeout: Optional[float] = None) -> bool:
    """阻塞直到 nunif 就绪（测试/运维辅助；不碰网络）。"""
    return _READY.wait(timeout)


def _snapshot_state() -> dict:
    with _STATE_LOCK:
        return dict(_STATE)


def _nunif_target() -> Path:
    base = os.environ.get("EP_MODULE_DIR") or Path(__file__).resolve().parent
    return Path(base) / "nunif"


def _git_head(repo: Path) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return (proc.stdout or "").strip() or None


def _rmtree(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def _clone_nunif(target: Path, seed: Optional[str]) -> tuple[Optional[str], bool]:
    """克隆 nunif 到 target（先落临时目录，校验后原子换名）。返回 (head, pin_match)。

    - seed 为空：克隆上游 NUNIF_REPO（depth 1），clone 后 checkout pin；
      checkout 失败时尽力 `git fetch --depth 1 origin <pin>` 自愈一次；
      仍不匹配 → 异常（unavailable，状态可观察）。
    - seed 非空（WAIFU2X_NUNIF_SEED，测试/离线兜底）：从本地仓库克隆；
      本地浅种不含 pin 提交 → 接受 seed HEAD（pin_match=False）。
    """
    src = seed or NUNIF_REPO
    last_error = ""
    for attempt in range(1, CLONE_ATTEMPTS + 1):
        tmp = target.parent / f".nunif.clone-{uuid.uuid4().hex[:8]}"
        _set_state("starting", f"cloning nunif (attempt {attempt}/{CLONE_ATTEMPTS})")
        try:
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", src, str(tmp)],
                capture_output=True, text=True, timeout=CLONE_TIMEOUT_SECS,
            )
            if proc.returncode != 0:
                tail = ((proc.stderr or "") or (proc.stdout or ""))[-400:]
                raise RuntimeError(f"git clone failed (rc={proc.returncode}): {tail}")
            head = _git_head(tmp)
            pin_match = head == NUNIF_PIN
            if not pin_match:
                subprocess.run(
                    ["git", "-C", str(tmp), "checkout", "--quiet", NUNIF_PIN],
                    capture_output=True, text=True, timeout=120,
                )
                head = _git_head(tmp)
                pin_match = head == NUNIF_PIN
                if not pin_match and not seed:
                    # 尽力自愈：上游 master 已前进时，按 pin 精确浅取一次
                    subprocess.run(
                        [
                            "git", "-C", str(tmp), "fetch",
                            "--depth", "1", "origin", NUNIF_PIN,
                        ],
                        capture_output=True, text=True, timeout=CLONE_TIMEOUT_SECS,
                    )
                    subprocess.run(
                        ["git", "-C", str(tmp), "checkout", "--quiet", NUNIF_PIN],
                        capture_output=True, text=True, timeout=120,
                    )
                    head = _git_head(tmp)
                    pin_match = head == NUNIF_PIN
                if not pin_match and not seed:
                    raise RuntimeError(
                        f"pin checkout failed: HEAD={head}, expected {NUNIF_PIN}"
                    )
            if target.exists():
                _rmtree(target)
            tmp.rename(target)
            return head, pin_match
        except Exception as exc:  # noqa: BLE001 —— 重试循环，最终统一上报
            last_error = str(exc)
            logger.warning("nunif clone attempt %d/%d failed: %s",
                           attempt, CLONE_ATTEMPTS, exc)
            _rmtree(tmp)
            if attempt < CLONE_ATTEMPTS:
                time.sleep(_clone_retry_delay())
    raise RuntimeError(
        f"nunif clone failed after {CLONE_ATTEMPTS} attempts: {last_error}"
    )


def _clone_retry_delay() -> float:
    try:
        return float(os.environ.get("WAIFU2X_CLONE_RETRY_DELAY", "5") or "5")
    except ValueError:
        return 5.0


def _clone_delay() -> float:
    try:
        return float(os.environ.get("WAIFU2X_CLONE_DELAY", "0") or "0")
    except ValueError:
        return 0.0


def _ensure_nunif() -> None:
    """克隆线程主体：已存在且 pin 匹配 → 跳过；否则克隆（可重试，幂等）。"""
    target = _nunif_target()
    seed = os.environ.get("WAIFU2X_NUNIF_SEED") or None
    head = _git_head(target)
    if head is not None and head == NUNIF_PIN:
        _set_state(
            "ready",
            "nunif already present at pinned commit; clone skipped",
            head=head,
            pin_match=True,
        )
        return
    # 进入克隆流程即更新状态（延迟睡眠期间 health 也能给出准确原因）
    _set_state("starting", "cloning nunif")
    delay = _clone_delay()
    if delay > 0:
        time.sleep(delay)
    try:
        head, pin_match = _clone_nunif(target, seed)
    except Exception as exc:  # noqa: BLE001
        _set_state("unavailable", f"nunif clone failed: {exc}")
        return
    _set_state(
        "ready",
        f"nunif cloned from {'local seed' if seed else NUNIF_REPO} (head={str(head)[:12]})",
        head=head,
        pin_match=pin_match,
    )


_CLONER_LOCK = threading.Lock()
_CLONER: Optional[threading.Thread] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """启动：重置状态 + 后台线程惰性克隆 nunif（D3）。

    关闭：有界等待克隆线程收尾，避免跨生命周期的状态串扰与线程泄漏。
    """
    global _CLONER
    with _STATE_LOCK:
        _STATE.update(
            status="starting", reason="initializing", head=None, pin_match=False
        )
    _READY.clear()
    thread = threading.Thread(
        target=_ensure_nunif, name="waifu2x-nunif-cloner", daemon=True
    )
    with _CLONER_LOCK:
        _CLONER = thread
    thread.start()
    try:
        yield
    finally:
        thread.join(timeout=60.0)


app = FastAPI(title=MODULE_ID, version=VERSION, docs_url=None, redoc_url=None,
              lifespan=lifespan)


# ── 通用错误体（ADAPTER_API §2/§3） ──────────────────────────────────


def _error(
    status_code: int, error_code: str, message: str, detail: Optional[str] = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "error_code": error_code,
            "message": message,
            "detail": detail,
        },
    )


def _print_progress(pct: int) -> None:
    """EP-PROGRESS:NN%（平台解析约定，与 comfyui-bridge 同格式）。"""
    try:
        value = max(0, min(100, int(pct)))
    except (TypeError, ValueError):
        return
    print(f"EP-PROGRESS:{value}%", flush=True)


# ── 参数解析与校验（PLAN §2 冻结表驱动） ─────────────────────────────


def _validate_value(name: str, spec: dict, value: Any) -> tuple[Any, Optional[str]]:
    """单参数校验 → (规范化值, 错误)。"""
    ptype = spec["type"]
    if ptype == "select":
        if not isinstance(value, str) or value not in spec["options"]:
            return None, (
                f"{name}: expected one of {spec['options']}, got {value!r}"
            )
        return value, None
    if ptype == "integer":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, f"{name}: expected integer, got {type(value).__name__}"
        if isinstance(value, float) and not value.is_integer():
            return None, f"{name}: expected integer, got {value!r}"
        value = int(value)
        lo, hi = spec.get("minimum"), spec.get("maximum")
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            return None, f"{name}: {value} out of range [{lo}, {hi}]"
        return value, None
    if ptype == "boolean":
        if not isinstance(value, bool):
            return None, f"{name}: expected boolean, got {type(value).__name__}"
        return value, None
    if ptype == "string":
        if not isinstance(value, str):
            return None, f"{name}: expected string, got {type(value).__name__}"
        pattern = spec.get("pattern")
        if pattern and not re.match(pattern, value):
            return None, f"{name}: {value!r} does not match {pattern}"
        return value, None
    return None, f"{name}: unsupported param type {ptype!r}"


# 执行器注入的平台保留键（executor.rs send_module_request）：output_path 已
# 被 runner 消费；staging_dir 是大体量中间数据的建议落点、output_format 是
# 节点声明残留——两者本模块不消费，校验时忽略而非拒绝。
PLATFORM_RESERVED_KEYS = {"staging_dir", "output_format"}

# 单模型模块：capability 可服务的 model id（module.toml models[].id）。
# 请求级 params.model 仅做校验——激活目录（EP_MODEL_DIR）就是该权重的目录，
# 不存在可切换的其它变体；缺省 / null / 空串保持既有行为。
SUPPORTED_MODEL_IDS = ("pretrained-20250502",)


def validate_params(capability: str, raw: Any) -> tuple[dict, list[str]]:
    """原始 params dict → (生效参数, 错误列表)。缺省填声明默认值；
    output_path（执行器注入）透传，仅要求非空字符串。"""
    specs = PARAM_SPECS[capability]
    effective: dict[str, Any] = {}
    errors: list[str] = []
    known = set(specs) | {"output_path"}
    for key, value in raw.items():
        if key == "output_path":
            if not isinstance(value, str) or not value.strip():
                errors.append("output_path: expected non-empty string")
            else:
                effective[key] = value
            continue
        if key in PLATFORM_RESERVED_KEYS:
            continue
        if key == "model":
            # 请求级模型校验：单模型不支持重载；空值视为未指定（保持现有行为）。
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            model_id = value.strip() if isinstance(value, str) else value
            if not isinstance(model_id, str) or model_id not in SUPPORTED_MODEL_IDS:
                errors.append(
                    f"model: unsupported model id {value!r} "
                    f"(this module serves: {', '.join(SUPPORTED_MODEL_IDS)})"
                )
            continue
        if key not in specs:
            errors.append(f"unknown param: {key!r}")
            continue
        # 平台会把声明默认注入 params（必填语义）：默认为空串的"可选
        # 时间参数"空值即未提供——跳过校验与生效参数（runner 有值才传 flag）
        if value == "" and specs[key].get("default") == "":
            continue
        normalized, err = _validate_value(key, specs[key], value)
        if err:
            errors.append(err)
        else:
            effective[key] = normalized
    for key, spec in specs.items():
        if key not in effective and "default" in spec:
            effective[key] = spec["default"]
    return effective, errors


def _parse_params(capability: str, raw: Any) -> tuple[dict, Optional[str]]:
    """multipart params 字段（JSON 字符串）→ 生效参数；非法 → 错误串。"""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        effective, errors = validate_params(capability, {})
        return effective, ("; ".join(errors) or None)
    if not isinstance(raw, str):
        return {}, "params: expected a JSON object as string"
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        return {}, f"invalid params JSON: {exc}"
    if not isinstance(parsed, dict):
        return {}, "params: expected a JSON object"
    effective, errors = validate_params(capability, parsed)
    if errors:
        return {}, "; ".join(errors)
    return effective, None


# ── 模型 zip 后台解压（health 触发一次；避免阻塞 <1s 契约） ──────────


def _kick_model_extraction() -> None:
    with _MODEL_EXTRACT_LOCK:
        if _MODEL_EXTRACT["running"]:
            return
        env_dir = os.environ.get("EP_MODEL_DIR") or ""
        # EP_MODEL_DIR 本身是 zip，或平台 url 下载落位（目录内单个 zip）
        zip_path = runner.find_model_archive(env_dir)
        if zip_path is None:
            return
        _MODEL_EXTRACT["running"] = True

    def _work() -> None:
        try:
            runner.extract_model_archive(zip_path)
            _MODEL_EXTRACT["error"] = None
        except Exception as exc:  # noqa: BLE001
            _MODEL_EXTRACT["error"] = str(exc)
            logger.warning("model archive extraction failed: %s", exc)
        finally:
            with _MODEL_EXTRACT_LOCK:
                _MODEL_EXTRACT["running"] = False

    threading.Thread(
        target=_work, name="waifu2x-model-extract", daemon=True
    ).start()


# ── 标准端点 ─────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    """就绪判定：nunif 克隆完成 + 模型目录可解析（只查状态位与目录存在性）。"""
    snap = _snapshot_state()
    if snap["status"] != "ready":
        status = "starting" if snap["status"] == "starting" else "unavailable"
        return JSONResponse({"status": status, "reason": snap["reason"]},
                            status_code=503)
    state, reason = runner.peek_model_state()
    if state == "ok":
        return {
            "status": "ok",
            "module_id": MODULE_ID,
            "nunif": {
                "head": snap["head"],
                "pin_match": snap["pin_match"],
                "note": snap["reason"],
            },
            "model_dir": reason,
        }
    if state == "starting":
        _kick_model_extraction()
        with _MODEL_EXTRACT_LOCK:
            extract_error = _MODEL_EXTRACT["error"]
        if extract_error:
            return JSONResponse(
                {"status": "unavailable",
                 "reason": f"model archive extraction failed: {extract_error}"},
                status_code=503,
            )
        return JSONResponse({"status": "starting", "reason": reason},
                            status_code=503)
    return JSONResponse({"status": "unavailable", "reason": reason},
                        status_code=503)


@app.get("/info")
async def info():
    """模块信息 + capability 参数契约（与 module.toml/PLAN §2 一致）。"""
    backend = os.environ.get("EP_BACKEND", "cuda").strip().lower() or "cuda"
    index = os.environ.get("EP_DEVICE_INDEX", "0") or "0"
    device = "cpu" if backend == "cpu" else f"cuda:{index}"
    return {
        "module_id": MODULE_ID,
        "name": MODULE_NAME,
        "version": VERSION,
        "model_id": os.environ.get("EP_MODEL_ID", ""),
        "device": device,
        "backend": backend,
        "max_concurrent": runner.max_concurrent(),
        "capabilities": CAPABILITIES,
    }


# ── 推理端点 ─────────────────────────────────────────────────────────


async def _predict(capability: str, request: Request):
    t0 = time.monotonic()
    try:
        form = await request.form()
    except Exception:  # noqa: BLE001 —— multipart 解析失败
        return _error(400, "INVALID_INPUT", "malformed multipart request body")

    upload = form.get("file")
    if upload is None or not isinstance(upload, UploadFile):
        return _error(400, "INVALID_INPUT",
                      "missing multipart field 'file' (required)")
    params, err = _parse_params(capability, form.get("params"))
    if err:
        return _error(422, "INVALID_PARAMS", err)
    data = await upload.read()
    filename = upload.filename or ""
    if not data:
        return _error(400, "INVALID_INPUT", "empty upload for field 'file'")
    suffix = Path(filename).suffix.lower()
    if suffix not in runner.allowed_input_exts(capability):
        return _error(
            400, "INVALID_INPUT",
            f"unsupported input type for {capability}: {suffix or '(no suffix)'}; "
            f"allowed: {sorted(runner.allowed_input_exts(capability))}",
        )
    max_mb = MAX_INPUT_MB.get(capability)
    if max_mb is not None and len(data) > max_mb * 1024 * 1024:
        return _error(400, "INVALID_INPUT",
                      f"input exceeds max size {max_mb} MB for {capability}")

    # 就绪门禁（D3）：nunif 未就绪/不可用 → 一律 MODEL_NOT_LOADED(503)
    snap = _snapshot_state()
    if snap["status"] != "ready":
        return _error(503, "MODEL_NOT_LOADED",
                      f"waifu2x runtime not ready: {snap['reason']}")

    # 并发闸：容量 = worker 池大小；超发请求排队（EP 动态准入正常时不会发生），
    # 超时才 503
    try:
        timeout = _queue_timeout_secs()
        gate = _get_gate()
        await asyncio.wait_for(gate.acquire(), timeout=timeout)
    except asyncio.TimeoutError:
        return _error(
            503, "QUEUE_FULL",
            f"all {runner.max_concurrent()} inference slots busy for "
            f"over {timeout}s; retry later",
        )
    try:
        out_path = await asyncio.to_thread(
            runner.run_inference,
            input_bytes=data,
            input_filename=filename,
            params=params,
            capability=capability,
            on_progress=_print_progress,
        )
    except runner.RunnerTimeout as exc:
        return _error(504, "TIMEOUT", str(exc), getattr(exc, "stderr_tail", ""))
    except runner.ModelNotFoundError as exc:
        return _error(503, "MODEL_NOT_LOADED", str(exc))
    except runner.RunnerError as exc:
        return _error(500, "INFERENCE_ERROR", str(exc), exc.stderr_tail)
    except Exception as exc:  # noqa: BLE001
        logger.exception("unexpected inference failure")
        return _error(500, "INTERNAL_ERROR", f"unexpected error: {exc}")
    finally:
        gate.release()
    return {
        "status": "completed",
        "output_type": "file",
        "result": str(out_path.resolve()),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }


@app.post("/predict/upscale_image")
async def predict_upscale_image(request: Request):
    return await _predict("upscale_image", request)


@app.post("/predict/upscale_video")
async def predict_upscale_video(request: Request):
    return await _predict("upscale_video", request)


@app.post("/predict/{capability}")
async def predict_unknown(capability: str):
    return _error(
        404, "INVALID_CAPABILITY",
        f'unknown capability "{capability}"; available: upscale_image, upscale_video',
    )


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=getattr(
            logging,
            os.environ.get("EP_LOG_LEVEL", "INFO").upper(),
            logging.INFO,
        ),
        format="%(asctime)s [waifu2x] %(levelname)s %(message)s",
    )
    host = os.environ.get("EP_HOST") or DEFAULT_HOST
    port = int(os.environ.get("EP_PORT") or DEFAULT_PORT)
    logger.info("starting waifu2x adapter on %s:%d", host, port)
    uvicorn.run(app, host=host, port=port, log_level="info")
