# waifu2x（nunif）模块

waifu2x 图像/视频超分与降噪模块，基于 [nagadomi/nunif](https://github.com/nagadomi/nunif)
的 waifu2x 子项目（swin_unet / cunet / upconv_7 权重家族）。以平台标准 Python HTTP
模块形态接入：自建 FastAPI adapter（`adapter.py`），推理经子进程调用上游 CLI
`python -m waifu2x.cli`（图/视频同一入口自动分派）。

- 状态：experimental（首版接入）
- 上游许可：MIT（nunif）；PyAV 注意事项见下文「模型来源与许可」
- 运行时：Python `>=3.10,<3.13`；backends：`cuda`（默认）/ `cpu`

## 能力

### `upscale_image`（image → file，max_file_size_mb = 100）

| param | type | 约束 | 默认 | CLI 映射 |
|---|---|---|---|---|
| method | select | noise_scale/scale/noise/noise_scale4x/scale4x | noise_scale | `--method` |
| noise_level | integer | 0–3 | 0 | `--noise-level` |
| style | select | art/photo/art_scan | art | `--style`（art_scan→scan 别名） |
| format | select | png/webp | png | `--format` |
| tta | boolean | — | false | `--tta`（仅真时传） |
| tile_size | integer | 16–1024 | （缺省） | `--tile-size`（有值才传） |
| batch_size | integer | 1–8 | （缺省） | `--batch-size`（有值才传） |

### `upscale_video`（video → file，max_file_size_mb = 2048）

公共参数同上（method 去掉 4x；图片 `format` 固定由 `video_format` 决定），另加：

| param | type | 约束 | 默认 | CLI 映射 |
|---|---|---|---|---|
| video_format | select | mp4/mkv/avi | mp4 | `--video-format` |
| video_codec | select | libx264/h264_nvenc/hevc_nvenc | libx264 | `--video-codec` |
| crf | integer | 0–51 | 20 | `--crf` |
| preset | select | medium/fast/slow/p1–p7 | medium | `--preset` |
| max_fps | integer | 1–240 | 128 | `--max-fps` |
| start_time / end_time | string | HH:MM:SS | （缺省） | `--start-time/--end-time` |

**输出规则**：优先用执行器注入的 `output_path`；否则写
`<EP_WORKSPACE>/waifu2x/<uuid>.<ext>`。推理响应 `result` = 输出文件绝对路径。

## 模型来源与许可

- **代码**：nunif 仓库 master 为 playground，本模块 pin commit
  `d23721f1b5f0a4c92c3ee1be013180bf298730c5`，许可 MIT。
- **权重**：不在 git 内，取上游 GitHub Release 一体包
  `waifu2x_pretrained_models_20250502.zip`（约 417 MB），内含
  `swin_unet/{art,art_scan,photo}`、`cunet/art`、`upconv_7/{art,photo}`；
  `style` 参数在运行时选型，故不做多变体拆分（manifest 单一 `[[models]]`）。
- **PyAV（GPL）注意事项**：视频通路使用 `av==15.0.0` 官方 wheel，其内嵌
  GPL 构建 ffmpeg。该 GPL 义务仅在**分发含 PyAV 的二进制/安装包**时触发；
  本仓内以 HTTP 服务自用（本机运行、不随应用二进制分发）不受限。若未来将
  本模块打包进可分发的发行物，需重新评估 GPL 合规。

## nunif 代码落位（惰性克隆）

- 上游**不可 pip 安装**（无 setup.py / pyproject.toml），必须以仓库根为
  `PYTHONPATH` 运行 `python -m waifu2x.cli`。
- `modules/waifu2x/nunif/` 目录由 adapter **启动时惰性克隆**：
  pin `d23721f1b5f0a4c92c3ee1be013180bf298730c5`、`depth=1`、幂等可重入；
  克隆期间 `GET /health` 返回 503（daemon 就绪轮询据此等待，
  `ready_timeout_secs = 600`）。该目录不入库（`.gitignore` 已排除）。
- 首次启动需要网络；克隆失败时模块保持未就绪并可在日志中定位原因。

## 权重落位（平台 `[[models]]` 下载）

- 权重经平台 `[[models]]`（`source = "url"`）统一下载/校验/更新到
  `EP_MODEL_DIR/waifu2x-pretrained-20250502/`（模型仓库），不在 git 内。
- adapter 启动/执行时解析该目录（已解压目录或 zip 惰性解压均可），以上游
  CLI 的 `--model-dir` 显式传入，不依赖默认搜索路径。

## 依赖说明

- `requirements.txt` 为单文件依赖并集（所有后端共用，不使用
  `requirements_by_backend`）。**torch/torchvision 不在本文件声明**：版本由
  平台 `config/constraints.txt` 统一锁定 `torch==2.11.0`（cu130，含 sm_120
  内核，RTX 5090 可用），经 timm 传递依赖引入后由 constraints 收敛，模块侧
  不做任何 pin（详见该文件头注与 PLAN D5）。
- 视频处理依赖 PyAV 自带 ffmpeg，无需系统安装 ffmpeg。

## 模型下载源（2026-12-13 ModelScope 核实）

- `pretrained-20250502`：ModelScope 无 nagadomi/nunif 的 `waifu2x_pretrained_models_20250502.zip`
  （`deepghs/waifu2x_onnx` 是另一套 4.1 GB ONNX 权重，非本模块 zip）
  → **保留 nunif GitHub Release 直链**。
