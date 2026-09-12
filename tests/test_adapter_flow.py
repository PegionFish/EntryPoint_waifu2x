"""test_adapter_flow.py — waifu2x adapter HTTP 层流程测试（PLAN §8 D8 mock 层门禁）。

- 假 CLI：tests/fake_nunif/waifu2x（经 fake_seed_repo 种子仓库 → adapter 惰性克隆
  进入 EP_MODULE_DIR/nunif，`python -m waifu2x.cli` 命中假包）。
- adapter 经 httpx ASGITransport 进程内直发（不起 uvicorn、不占端口）。
- 每个测试用独立 tmp_path 作 EP_MODULE_DIR/EP_WORKSPACE/EP_MODEL_DIR。
- 永不依赖 torch / 真权重 / 外网（git 克隆仅走本地种子仓库）。

覆盖：健康 503(starting)→200 迁移、info 形状、图片/视频推理全流程（result 落盘 +
FAKE- 标记 + sidecar 逐项断言参数映射）、output_path 注入、错误码
404/400/422/503(MODEL_NOT_LOADED)/500/504(TIMEOUT)、并发闸 503(QUEUE_FULL)、
克隆跳过（pin 匹配）与重克隆（非 git 目标被替换）、cpu 后端 --gpu -1。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

# 兜底路径（conftest.py 已做同样处理，此处幂等）
_TESTS_DIR = Path(__file__).resolve().parent
_MODULE_DIR = _TESTS_DIR.parent
for _p in (str(_TESTS_DIR), str(_MODULE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import adapter  # noqa: E402

ADAPTER_BASE = "http://adapter.test"


def _run(coro):
    return asyncio.run(coro)


def _client() -> httpx.AsyncClient:
    """进程内 ASGI 客户端（不占端口、不起 uvicorn）。"""
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=adapter.app, raise_app_exceptions=False),
        base_url=ADAPTER_BASE,
        timeout=60.0,
    )


@contextlib.asynccontextmanager
async def _running_client(wait_timeout: float = 20.0):
    """进入 lifespan（触发惰性克隆）→ 等克隆完成 → yield 进程内客户端。"""
    async with adapter.app.router.lifespan_context(adapter.app):
        ready = await asyncio.to_thread(adapter.wait_ready, wait_timeout)
        assert ready, "nunif clone did not become ready in time"
        async with _client() as client:
            yield client


def _post_image(client, params=None, filename="in.png",
                content=b"fake-png-bytes"):
    data = {}
    if params is not None:
        data["params"] = params if isinstance(params, str) else json.dumps(params)
    return client.post(
        "/predict/upscale_image",
        data=data,
        files={"file": (filename, content, "application/octet-stream")},
    )


def _post_video(client, params=None, filename="in.mp4",
                content=b"fake-mp4-bytes"):
    data = {}
    if params is not None:
        data["params"] = params if isinstance(params, str) else json.dumps(params)
    return client.post(
        "/predict/upscale_video",
        data=data,
        files={"file": (filename, content, "application/octet-stream")},
    )


def _assert_error(resp, status: int, error_code: str) -> dict:
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert body["status"] == "error"
    assert body["error_code"] == error_code, body
    assert body["message"]
    return body


def _read_sidecar(result: Path) -> dict:
    sidecar = Path(str(result) + ".args.json")
    assert sidecar.is_file(), f"sidecar missing: {sidecar}"
    return json.loads(sidecar.read_text(encoding="utf-8"))


# ── /health：503(starting) → 200 迁移；模型缺失 → 503(unavailable) ──


def test_health_starting_then_ok_migration(module_env, monkeypatch):
    monkeypatch.setenv("WAIFU2X_CLONE_DELAY", "1.0")  # 拉长克隆窗口，确定性地观测 503

    async def _t():
        async with adapter.app.router.lifespan_context(adapter.app):
            await asyncio.sleep(0.15)  # 等克隆线程进入"cloning nunif"状态
            async with _client() as client:
                starting = await client.get("/health")
                ready_flag = await asyncio.to_thread(adapter.wait_ready, 15.0)
                assert ready_flag
                ready = await client.get("/health")
                return starting, ready

    starting, ready = _run(_t())
    assert starting.status_code == 503
    starting_body = starting.json()
    assert starting_body["status"] == "starting"
    assert "cloning nunif" in starting_body["reason"]

    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ok"
    assert body["module_id"] == "waifu2x"
    assert body["model_dir"] == str(module_env.model_dir)
    assert isinstance(body["nunif"]["head"], str)


def test_health_ok_skips_clone_when_pin_matches(module_env, monkeypatch,
                                                fake_seed_repo):
    target = module_env.module_dir / "nunif"
    subprocess.run(
        ["git", "clone", "--depth", "1", str(fake_seed_repo), str(target)],
        check=True, capture_output=True,
    )
    head = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    monkeypatch.setattr(adapter, "NUNIF_PIN", head)  # 视种子 HEAD 为已 pin
    sentinel = target / "sentinel.txt"
    sentinel.write_text("keep me", encoding="utf-8")

    async def _t():
        async with _running_client() as client:
            return await client.get("/health")

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "ok"
    assert body["nunif"]["pin_match"] is True
    assert "skipped" in body["nunif"]["note"]
    assert sentinel.read_text(encoding="utf-8") == "keep me"  # 未被重克隆破坏
    assert (target / "waifu2x" / "cli.py").is_file()


def test_health_unavailable_when_model_dir_has_no_swin_unet(module_env, monkeypatch):
    empty = module_env.tmp_path / "no-models"
    empty.mkdir()
    monkeypatch.setenv("EP_MODEL_DIR", str(empty))

    async def _t():
        async with _running_client() as client:
            return await client.get("/health")

    resp = _run(_t())
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "unavailable"
    assert "swin_unet" in body["reason"]


# ── /info：模块信息 + capability 参数契约形状 ────────────────────────


def test_info_shape(module_env, monkeypatch):
    async def _t():
        async with _client() as client:
            cuda_info = await client.get("/info")
            monkeypatch.setenv("EP_BACKEND", "cpu")
            cpu_info = await client.get("/info")
            return cuda_info, cpu_info

    cuda_info, cpu_info = _run(_t())
    assert cuda_info.status_code == 200
    body = cuda_info.json()
    assert body["module_id"] == "waifu2x"
    assert body["name"] == "waifu2x"
    assert body["version"] == "0.1.0"
    assert body["model_id"] == "pretrained-20250502"
    assert body["device"] == "cuda:0"
    assert body["backend"] == "cuda"

    caps = body["capabilities"]
    assert [c["name"] for c in caps] == ["upscale_image", "upscale_video"]
    img, vid = caps
    assert img["input_type"] == "image" and img["output_type"] == "file"
    assert vid["input_type"] == "video" and vid["output_type"] == "file"

    ip = img["params"]
    assert ip["method"] == {
        "type": "select",
        "options": ["noise_scale", "scale", "noise", "noise_scale4x", "scale4x"],
        "default": "noise_scale",
    }
    assert ip["noise_level"]["minimum"] == 0 and ip["noise_level"]["maximum"] == 3
    assert ip["noise_level"]["default"] == 0
    assert ip["style"]["options"] == ["art", "photo", "art_scan"]
    assert ip["style"]["default"] == "art"
    assert ip["format"]["options"] == ["png", "webp"]
    assert ip["format"]["default"] == "png"
    assert ip["tta"]["default"] is False
    assert "default" not in ip["tile_size"] and ip["tile_size"]["minimum"] == 16
    assert ip["tile_size"]["maximum"] == 1024
    assert "default" not in ip["batch_size"]

    vp = vid["params"]
    assert "format" not in vp  # 视频侧 format 固定由 video_format 决定
    assert vp["method"]["options"] == ["noise_scale", "scale", "noise"]
    assert vp["video_format"]["options"] == ["mp4", "mkv", "avi"]
    assert vp["video_format"]["default"] == "mp4"
    assert vp["video_codec"]["options"] == ["libx264", "h264_nvenc", "hevc_nvenc"]
    assert vp["video_codec"]["default"] == "libx264"
    assert vp["crf"]["default"] == 20 and vp["crf"]["maximum"] == 51
    assert vp["preset"]["default"] == "medium" and "p1" in vp["preset"]["options"]
    assert vp["max_fps"]["default"] == 128
    assert vp["start_time"].get("default") == "" and "pattern" in vp["start_time"]

    assert cpu_info.json()["device"] == "cpu"
    assert cpu_info.json()["backend"] == "cpu"


# ── 图片推理全流程 ───────────────────────────────────────────────────


def test_image_upscale_full_flow(module_env, capsys):
    params = {
        "method": "scale",
        "noise_level": 2,
        "style": "photo",
        "format": "webp",
        "tta": True,
        "tile_size": 128,
        "batch_size": 2,
    }

    async def _t():
        async with _running_client() as client:
            return await _post_image(client, params=params)

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "completed"
    assert body["output_type"] == "file"
    assert isinstance(body["elapsed_seconds"], (int, float))
    result = Path(body["result"])
    assert result.is_absolute()
    assert result.is_file(), f"result not on disk: {result}"
    # 输出规则：EP_WORKSPACE/waifu2x/<uuid>.webp
    assert result.parent == (module_env.workspace / "waifu2x").resolve()
    assert result.suffix == ".webp"
    # 假 CLI 标记 = FAKE-<method>-<noise_level>-<style>
    assert result.read_text(encoding="utf-8") == "FAKE-scale-2-photo"

    # sidecar 逐项断言 CLI 参数映射（PLAN §2 冻结表）
    side = _read_sidecar(result)
    assert side["method"] == "scale"
    assert side["noise_level"] == 2
    assert side["style"] == "photo"
    assert side["format"] == "webp"
    assert side["tta"] is True
    assert side["tile_size"] == 128
    assert side["batch_size"] == 2
    assert side["gpu"] == [0]  # EP_BACKEND=cuda + EP_DEVICE_INDEX=0
    assert side["model_dir"].endswith("swin_unet/photo")
    # 图片命令不携带任何视频 flag（PLAN §2：图片/视频参数域隔离）
    for absent_flag in ("--video-format", "--video-codec", "--crf", "--preset",
                        "--max-fps", "--start-time", "--end-time"):
        assert absent_flag not in side["argv"], absent_flag

    # 子进程 stderr tqdm 进度 → EP-PROGRESS 打印
    captured = capsys.readouterr()
    assert "EP-PROGRESS:10%" in captured.out
    assert "EP-PROGRESS:100%" in captured.out


def test_image_default_params_emit_only_declared_defaults(module_env):
    async def _t():
        async with _running_client() as client:
            return await _post_image(client)  # 不带 params

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    result = Path(resp.json()["result"])
    assert result.suffix == ".png"  # 缺省 format
    assert result.read_text(encoding="utf-8") == "FAKE-noise_scale-0-art"
    side = _read_sidecar(result)
    assert side["method"] == "noise_scale"
    assert side["noise_level"] == 0
    assert side["style"] == "art"
    assert side["format"] == "png"
    assert side["gpu"] == [0]
    # 冻结表缺省语义：命令行恰好只有必填项 + 声明默认值，无任何可选 flag
    assert side["argv"] == [
        "-i", side["input"],
        "-o", side["output"],
        "--method", "noise_scale",
        "--noise-level", "0",
        "--style", "art",
        "--model-dir", side["model_dir"],
        "--gpu", "0",
        "--format", "png",
    ]


def test_image_output_path_injection_wins(module_env, tmp_path):
    custom = tmp_path / "artifacts" / "out.png"

    async def _t():
        async with _running_client() as client:
            return await _post_image(client, params={"output_path": str(custom)})

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    result = Path(resp.json()["result"])
    assert result == custom.resolve()
    assert result.read_text(encoding="utf-8") == "FAKE-noise_scale-0-art"


def test_cpu_backend_maps_gpu_minus_one(module_env, monkeypatch):
    monkeypatch.setenv("EP_BACKEND", "cpu")

    async def _t():
        async with _running_client() as client:
            return await _post_image(client)

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    side = _read_sidecar(Path(resp.json()["result"]))
    assert side["gpu"] == [-1]


# ── 视频推理全流程 ───────────────────────────────────────────────────


def test_video_upscale_full_flow(module_env):
    params = {
        "method": "noise",
        "noise_level": 1,
        "style": "art_scan",
        "video_format": "mkv",
        "video_codec": "hevc_nvenc",
        "crf": 30,
        "preset": "fast",
        "max_fps": 60,
        "start_time": "00:00:01",
        "end_time": "00:00:05",
        "tta": True,
    }

    async def _t():
        async with _running_client() as client:
            return await _post_video(client, params=params)

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "completed"
    assert body["output_type"] == "file"
    result = Path(body["result"])
    assert result.parent == (module_env.workspace / "waifu2x").resolve()
    assert result.suffix == ".mkv"  # 输出 ext 按 video_format
    assert result.read_text(encoding="utf-8") == "FAKE-noise-1-art_scan"

    side = _read_sidecar(result)
    assert side["method"] == "noise"
    assert side["noise_level"] == 1
    assert side["style"] == "art_scan"
    assert side["video_format"] == "mkv"
    assert side["video_codec"] == "hevc_nvenc"
    assert side["crf"] == 30
    assert side["preset"] == "fast"
    assert side["max_fps"] == 60.0
    assert side["start_time"] == "00:00:01"
    assert side["end_time"] == "00:00:05"
    assert side["tta"] is True
    assert side["model_dir"].endswith("swin_unet/art_scan")


# ── 错误码 ───────────────────────────────────────────────────────────


def test_unknown_capability_404(module_env):
    async def _t():
        async with _client() as client:
            return await client.post("/predict/upscale_audio", files={})

    resp = _run(_t())
    body = _assert_error(resp, 404, "INVALID_CAPABILITY")
    assert "upscale_audio" in body["message"]


def test_missing_file_field_400(module_env):
    async def _t():
        async with _running_client() as client:
            return await client.post("/predict/upscale_image", data={})

    resp = _run(_t())
    _assert_error(resp, 400, "INVALID_INPUT")


def test_empty_upload_400(module_env):
    async def _t():
        async with _running_client() as client:
            return await _post_image(client, content=b"")

    resp = _run(_t())
    _assert_error(resp, 400, "INVALID_INPUT")


def test_unsupported_input_type_400(module_env):
    async def _t():
        async with _running_client() as client:
            txt = await _post_image(client, filename="notes.txt")
            png_to_video = await _post_video(client, filename="in.png")
            return txt, png_to_video

    txt, png_to_video = _run(_t())
    assert txt.status_code == 400
    assert txt.json()["error_code"] == "INVALID_INPUT"
    assert png_to_video.status_code == 400
    assert png_to_video.json()["error_code"] == "INVALID_INPUT"


def test_invalid_params_422(module_env):
    cases = [
        "{not json",  # 坏 JSON
        "[1, 2]",  # 非 JSON 对象
        json.dumps({"noise_level": 9}),  # 超范围
        json.dumps({"noise_level": "high"}),  # 类型错误
        json.dumps({"scale_factor": 2}),  # 未知参数
        json.dumps({"tile_size": 4}),  # 低于下界
        json.dumps({"tta": "yes"}),  # boolean 类型错误
        json.dumps({"format": "jpeg"}),  # 冻结表外取值
    ]

    async def _t():
        async with _running_client() as client:
            bodies = [
                _assert_error(await _post_image(client, params=c),
                              422, "INVALID_PARAMS")
                for c in cases
            ]
            # start_time 为视频侧参数（图片侧应报未知参数），格式校验在视频侧验证
            unknown = _assert_error(
                await _post_image(client, params={"start_time": "00:00:01"}),
                422, "INVALID_PARAMS",
            )
            bad_time = _assert_error(
                await _post_video(client, params={"start_time": "1:2:3"}),
                422, "INVALID_PARAMS",
            )
            return bodies, unknown, bad_time

    bodies, unknown, bad_time = _run(_t())
    assert "invalid params JSON" in bodies[0]["message"]
    assert "expected a JSON object" in bodies[1]["message"]
    assert "out of range" in bodies[2]["message"]
    assert "unknown param: 'scale_factor'" in bodies[4]["message"]
    assert "out of range" in bodies[5]["message"]
    assert "expected boolean" in bodies[6]["message"]
    assert "expected one of ['png', 'webp']" in bodies[7]["message"]
    assert "unknown param: 'start_time'" in unknown["message"]
    assert "does not match" in bad_time["message"]


def test_video_rejects_image_only_params_422(module_env):
    async def _t():
        async with _running_client() as client:
            return await _post_video(client, params={"format": "png"})

    resp = _run(_t())
    body = _assert_error(resp, 422, "INVALID_PARAMS")
    assert "format" in body["message"]


def test_model_not_loaded_503_when_no_swin_unet(module_env, monkeypatch):
    empty = module_env.tmp_path / "no-models"
    empty.mkdir()
    monkeypatch.setenv("EP_MODEL_DIR", str(empty))

    async def _t():
        async with _running_client() as client:
            return await _post_image(client)

    resp = _run(_t())
    _assert_error(resp, 503, "MODEL_NOT_LOADED")


def test_model_not_loaded_503_when_clone_not_ready(module_env, monkeypatch):
    monkeypatch.setenv("WAIFU2X_CLONE_DELAY", "5.0")

    async def _t():
        # 进入 lifespan 但不等克隆完成 → 克隆窗口内请求推理
        async with adapter.app.router.lifespan_context(adapter.app):
            async with _client() as client:
                return await _post_image(client)

    resp = _run(_t())
    body = _assert_error(resp, 503, "MODEL_NOT_LOADED")
    assert "not ready" in body["message"]


def test_runner_failure_500_inference_error(module_env, monkeypatch):
    monkeypatch.setenv("FAKE_EXIT_CODE", "2")

    async def _t():
        async with _running_client() as client:
            return await _post_image(client)

    resp = _run(_t())
    body = _assert_error(resp, 500, "INFERENCE_ERROR")
    assert "exited with code 2" in body["message"]
    assert "FAKE-ERROR" in (body["detail"] or "")  # stderr 尾部留存


def test_timeout_504(module_env, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "3")
    monkeypatch.setenv("WAIFU2X_IMAGE_TIMEOUT", "1")

    async def _t():
        async with _running_client() as client:
            return await _post_image(client)

    resp = _run(_t())
    body = _assert_error(resp, 504, "TIMEOUT")
    assert "timed out after 1s" in body["message"]


def test_concurrent_second_request_queues_then_succeeds(module_env, monkeypatch):
    """新语义（动态并发配套）：闸满后请求排队等待而非立即 503，空出即执行。

    直接操纵信号量占满并发闸（时序确定，不依赖子进程 sleep 竞态）。
    """
    async def _t():
        async with _running_client() as client:
            # 人为占满并发闸，再发起第二个请求（排队中）
            gate = adapter._get_gate()
            await gate.acquire()
            second_task = asyncio.create_task(_post_image(client))
            await asyncio.sleep(0.3)  # 确保第二个已在排队
            gate.release()  # 放行
            second = await second_task
            # 随后正常请求不受影响
            third = await _post_image(client)
            return second, third

    second, third = _run(_t())
    assert second.status_code == 200, second.text
    assert Path(second.json()["result"]).is_file()
    assert third.status_code == 200, third.text


def test_queue_full_503_after_queue_timeout(module_env, monkeypatch):
    """排队超过 WAIFU2X_QUEUE_TIMEOUT 才 503 QUEUE_FULL（兜底拒绝）。"""
    monkeypatch.setenv("WAIFU2X_QUEUE_TIMEOUT", "0.2")

    async def _t():
        async with _running_client() as client:
            # 占满并发闸且不放行 → 第二请求排队 0.2s 超时 → 503
            gate = adapter._get_gate()
            await gate.acquire()
            try:
                second = await asyncio.wait_for(_post_image(client), timeout=10)
            finally:
                gate.release()
            return second

    second = _run(_t())
    body = _assert_error(second, 503, "QUEUE_FULL")
    assert "inference slots busy" in body["message"]


# ── 直接单测：runner 的模型解析与命令组装（无 HTTP） ─────────────────


def test_runner_model_resolution_and_command(module_env):
    import waifu2x_runner as runner

    root = runner.resolve_model_root(str(module_env.model_dir))
    assert root == module_env.model_dir
    weights = runner.resolve_weights_dir(root, "art_scan")
    assert weights == module_env.model_dir / "swin_unet" / "art_scan"

    cmd = runner.build_command(
        params={
            "method": "noise_scale4x", "noise_level": 3, "style": "art_scan",
            "format": "png", "tta": False, "tile_size": None, "batch_size": None,
        },
        capability="upscale_image",
        in_path=Path("/tmp/in.png"),
        out_path=Path("/tmp/out.png"),
        weights_dir=weights,
        python="python-x",
    )
    assert cmd[:6] == ["python-x", "-m", "waifu2x.cli", "-i", "/tmp/in.png",
                       "-o"]
    assert "--method noise_scale4x --noise-level 3 --style art_scan" in " ".join(cmd)
    assert "--tta" not in cmd and "--tile-size" not in cmd
    assert "--format" in cmd and "--video-format" not in cmd
    assert cmd[cmd.index("--gpu") + 1] == "0"


def test_runner_resolve_missing_model_raises(module_env):
    import pytest as _pytest

    import waifu2x_runner as runner

    with _pytest.raises(runner.ModelNotFoundError):
        runner.resolve_model_root(str(module_env.tmp_path / "missing"))
