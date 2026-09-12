# waifu2x 图像/视频超分降噪

本仓库是 [EntryPoint](https://github.com/PegionFish/EntryPoint) 对上游
[waifu2x 图像/视频超分降噪](https://github.com/nagadomi/nunif) 的适配层镜像，反向同步自主仓库。

- 同步自: https://github.com/PegionFish/EntryPoint（source commit: `36b753c9`，2026-09-12）
- GitHub 插件 repo: https://github.com/PegionFish/EntryPoint_waifu2x
- 上游: https://github.com/nagadomi/nunif
- 主仓库对应目录: modules/waifu2x
- 同步工具: scripts/sync-model-repos.sh
- 用法文档见仓库根 README.md；模块接口见主仓库 docs/MODULE_SPEC.md

## 内容

| 文件 | 说明 |
|------|------|
| `adapter.py` | HTTP 推理适配器（FastAPI 服务） |
| `module.toml` | EntryPoint 模块清单（模型注册、参数 schema、后端要求） |
| `requirements*.txt` | 依赖（默认/cuda/rocm/openvino 按后端分流） |
| `upstream.json` | 同步血缘元数据 |
| `README.md` | 模块用法文档 |

## 同步

```bash
# 从主仓库刷新
> /home/bob/EntryPoint/scripts/sync-model-repos.sh --only waifu2x

# 推送 GitHub
git push -u origin main
```
