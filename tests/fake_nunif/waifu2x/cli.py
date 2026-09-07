"""fake waifu2x 包 — nunif 的纯 stdlib 替身（测试专用，永不 import torch）。

目录布局与真克隆一致：`<nunif 根>/waifu2x/`，经 PYTHONPATH=<nunif 根> 被
`python -m waifu2x.cli` 命中。测试中由 conftest 建立本地 git 种子仓库，
经 adapter 的惰性克隆流程（WAIFU2X_NUNIF_SEED）进入 EP_MODULE_DIR/nunif。

行为契约（tests/test_adapter_flow.py 断言依据）：
- 参数：argparse 镜像真 CLI（waifu2x/ui_utils.py create_parser）的冻结子集
- 产物：向 -o 写文本标记 "FAKE-<method>-<noise_level>-<style>"；
  另写 sidecar "<o>.args.json"（解析后 argparse vars + 原始 argv，
  供逐项断言 flag 映射与"未传 flag 不出现"）
- 进度：stderr 打印 tqdm 风格 "10%\n" 与 "50%\r100%\n"
- 注入：环境变量 FAKE_EXIT_CODE（非零退出码 + stderr 错误行）、FAKE_SLEEP（秒）
- --gpu -1 与 --gpu 0 行为一致（仅 sidecar 记录值不同）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="waifu2x.cli (fake)")
    parser.add_argument("--model-dir", type=str)
    parser.add_argument("--noise-level", "-n", type=int, default=0,
                        choices=[0, 1, 2, 3])
    parser.add_argument("--method", "-m", type=str,
                        choices=["scale4x", "scale2x", "noise_scale4x",
                                 "noise_scale2x", "scale", "noise",
                                 "noise_scale"],
                        default="noise_scale")
    parser.add_argument("--gpu", "-g", type=int, nargs="+", default=[0])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--tile-size", type=int, default=None)
    parser.add_argument("--output", "-o", type=str, required=True)
    parser.add_argument("--input", "-i", type=str, required=True)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--format", "-f", type=str, default="png",
                        choices=["png", "webp", "jpeg"])
    parser.add_argument("--style", type=str,
                        choices=["art", "photo", "scan", "art_scan"])
    parser.add_argument("--video-format", "-vf", type=str, default="mp4",
                        choices=["mp4", "mkv", "avi"])
    parser.add_argument("--video-codec", "-vc", type=str, default=None)
    parser.add_argument("--max-fps", type=float, default=128)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--preset", type=str, default="medium")
    parser.add_argument("--start-time", type=str)
    parser.add_argument("--end-time", type=str)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = create_parser()
    args = parser.parse_args(argv)

    sleep_secs = os.environ.get("FAKE_SLEEP", "").strip()
    if sleep_secs:
        time.sleep(float(sleep_secs))

    exit_code = int(os.environ.get("FAKE_EXIT_CODE", "0") or "0")
    if exit_code != 0:
        print(f"FAKE-ERROR: injected failure (exit {exit_code})",
              file=sys.stderr, flush=True)
        sys.exit(exit_code)

    # tqdm 风格进度：\n 行与 \r 同行多值两种形态都覆盖（runner 解析取行内最新值）
    sys.stderr.write("10%\n")
    sys.stderr.flush()
    sys.stderr.write("50%\r100%\n")
    sys.stderr.flush()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    style = args.style if args.style is not None else "None"
    output.write_text(
        f"FAKE-{args.method}-{args.noise_level}-{style}", encoding="utf-8"
    )
    sidecar = Path(str(output) + ".args.json")
    sidecar.write_text(
        json.dumps(
            {**vars(args), "argv": list(sys.argv[1:])}, indent=2, sort_keys=True
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
