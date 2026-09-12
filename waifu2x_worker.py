"""waifu2x_worker.py — 常驻推理 worker（waifu2x_runner.py 的 worker 模式后端）。

设计（perf：消除每请求冷启动）：
- CLI 模式（原路径）每张图冷起一个 `python -m waifu2x.cli` 子进程，固定付出
  torch 导入（~1.8s）+ CUDA 上下文 + 214MB 权重加载（合计 ~3.5s），GPU 实忙
  仅占墙钟 ~1/3。本 worker 由 runner 拉起一次、跨请求存活：进程内缓存
  [`waifu2x.utils.Waifu2x`][] 引擎（`_load_model` 幂等，已加载的权重不重读），
  每请求只做图像推理。
- 协议：stdin/stdout 行式 JSON；**响应行带 `@@EPW@@` 前缀**——第三方库可能向
  stdout 混印杂行（tqdm/告警），runner 只认前缀行，其余行忽略。
- 行为与 CLI 单图分支逐字节同源：直接复用 `ui_utils.process_image` 原函数
  与 `pil_io.load_image/save_image`（EXIF 转正、alpha 通路、depth 元数据、
  png/webp/jpeg 保存全部同一实现），仅把「每请求重建引擎」换成「缓存复用」。
- 引擎缓存按 weights_dir 键控、只保留最近 1 个（style 切换时驱逐旧引擎并
  empty_cache，P4 8G 显存不积压多套权重）。
- 崩溃语义：单请求异常 → ok:false 响应（进程存活）；进程级崩溃（CUDA OOM
  abort 等）→ runner 观察 EOF/超时 → kill + 回退 CLI 模式重试该请求。
- 视频能力不走本 worker（CLI 子进程路径不变；长任务冷启动占比可忽略）。

环境变量：无新增必需项；GPU 选择由 runner 在请求里显式传 gpu（int，-1=CPU），
与 gpu_arg() 同源，worker 不重复解释 EP_BACKEND。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# 响应行前缀：runner 侧 _WorkerProcess 只认此前缀行
RESPONSE_PREFIX = "@@EPW@@"

# 引擎缓存（weights_dir → Waifu2x）；LRU=1，换 style 驱逐旧引擎释放显存
_ENGINES: dict[str, object] = {}
_STATE = None  # args.state（device/noise_buffer），引擎重挂后重建


def _emit(payload: dict) -> None:
    sys.stdout.write(RESPONSE_PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _reset_engines() -> None:
    """清空引擎缓存并释放显存（换权重目录/显存自愈时调用）。"""
    global _STATE
    _ENGINES.clear()
    _STATE = None
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 —— torch 未就绪时无需清理
        pass


def _get_engine(weights_dir: str, gpu: int):
    """引擎缓存复用；miss 时驱逐旧引擎再建（Waifu2x.__init__ 不加载权重）。"""
    global _STATE
    import torch
    from nunif.device import create_device
    from waifu2x.utils import Waifu2x

    key = str(Path(weights_dir).resolve())
    engine = _ENGINES.get(key)
    if engine is not None:
        return engine
    if _ENGINES:
        _reset_engines()
    # gpus 为列表：与 CLI 一致（--gpu nargs="+"，ui_utils.create_device 消费列表）
    engine = Waifu2x(model_dir=key, gpus=[gpu])
    device = create_device(gpu)
    _STATE = {
        "device": device,
        "noise_buffer": torch.zeros((1, 1, 1), dtype=torch.float32, device=device),
        "stop_event": None,
        "tqdm_fn": None,
    }
    _ENGINES[key] = engine
    return engine


def _infer(req: dict) -> dict:
    """单图推理：与 ui_utils.waifu2x_main 的单文件分支同实现（process_image 原函数）。"""
    import waifu2x.ui_utils as ui_utils
    from nunif.utils import pil_io as IL
    from os import path as osp
    from waifu2x.ui_utils import process_image
    # process_image 内部引用 ui_utils 模块级 IL（上游仅在 waifu2x_main 中赋值）；
    # worker 跳过 main → 此处显式注入（默认 pil 后端，与 CLI 缺省一致）
    ui_utils.IL = IL

    t0 = time.perf_counter()
    weights_dir = req["weights_dir"]
    gpu = int(req.get("gpu", 0))
    method = req["method"]
    noise_level = int(req.get("noise_level", 0))
    tile_size = req.get("tile_size")
    batch_size = req.get("batch_size")
    tta = bool(req.get("tta", False))
    in_path = req["input"]
    out_path = req["output"]

    fmt = osp.splitext(out_path)[-1].lower()[1:]
    if fmt not in {"png", "webp", "jpeg", "jpg"}:
        raise ValueError(f"Unable to recognize image extension: {fmt}")

    engine = _get_engine(weights_dir, gpu)
    engine.load_model(method, noise_level)

    args = _Args()
    args.method = method
    args.noise_level = noise_level
    args.tile_size = tile_size
    args.batch_size = batch_size
    args.tta = tta
    args.state = _STATE

    im, meta = IL.load_image(in_path, color="rgb", keep_alpha=True,
                             exif_transpose=True)
    output = process_image(engine, im, meta, args)
    IL.save_image(output, filename=out_path, meta=meta, format=fmt)
    return {"output": out_path, "elapsed": round(time.perf_counter() - t0, 3)}


class _Args:
    """process_image 所需的最小 args 面；取值镜像 CLI 默认。"""

    rotate_left = False
    rotate_right = False
    grain = None
    grain_strength = 0.0
    grayscale = False
    depth = None
    image_lib = "pil"
    disable_amp = False


def main() -> int:
    # 启动期重导入（torch ~秒级）完成后宣告 ready；runner 等此行再发首请求
    import torch  # noqa: F401 —— 预热导入
    from waifu2x.utils import Waifu2x  # noqa: F401 —— 提前暴露导入期错误
    from nunif.utils import pil_io as IL  # noqa: F401

    device_name = ""
    try:
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    _emit({"op": "ready", "ok": True, "device": device_name or "cpu"})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit({"ok": False, "error": f"bad request json: {exc}"})
            continue
        req_id = req.get("id")
        op = req.get("op", "infer")
        if op == "reset":
            _reset_engines()
            _emit({"id": req_id, "op": op, "ok": True})
            continue
        try:
            result = _infer(req)
            _emit({"id": req_id, "op": op, "ok": True, **result})
        except Exception as exc:  # noqa: BLE001 —— 单请求失败，进程存活
            _emit({"id": req_id, "op": op, "ok": False,
                   "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
