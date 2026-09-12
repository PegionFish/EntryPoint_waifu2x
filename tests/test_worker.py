"""test_worker.py — 常驻 worker 模式测试（WAIFU2X_WORKER=1 路由 + 回退语义）。

- 桩 worker：tmp_path 生成最小 worker 脚本（与真 worker 同协议：@@EPW@@ 前缀
  行式 JSON），monkeypatch runner.WORKER_SCRIPT 指向；永不依赖 torch/真权重。
- 覆盖：开关关闭走 CLI（行为不变）、worker 成功（输出标记 WORKER-OK 且
  stdout 杂行不破坏协议）、worker 崩溃/超时/错误响应三种失败 → 回退 CLI
  子进程（FAKE- 标记），任务不因 worker 故障失败。
- 真 worker 脚本（waifu2x_worker.py）import 级冒烟：无 torch 也可导入，
  _emit 输出带前缀。
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_MODULE_DIR = _TESTS_DIR.parent
for _p in (str(_TESTS_DIR), str(_MODULE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import adapter  # noqa: E402
import waifu2x_runner as runner  # noqa: E402

ADAPTER_BASE = "http://adapter.test"


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def worker_cleanup():
    """每测试后杀掉残留 worker 进程并复位单例。"""
    yield
    runner._kill_worker()
    runner._POOL = None


def _write_stub(tmp_path: Path, body: str) -> Path:
    stub = tmp_path / "stub_worker.py"
    stub.write_text(body, encoding="utf-8")
    return stub


_STUB_READY = (
    "import json, sys\n"
    'RESP = "@@EPW@@"\n'
    'sys.stdout.write(RESP + json.dumps({"op": "ready", "ok": True, "device": "stub"}) + "\\n")\n'
    "sys.stdout.flush()\n"
)


@contextlib.asynccontextmanager
async def _running_client():
    async with adapter.app.router.lifespan_context(adapter.app):
        ready = await asyncio.to_thread(adapter.wait_ready, 20.0)
        assert ready, "nunif clone did not become ready in time"
        import httpx

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=adapter.app, raise_app_exceptions=False),
            base_url=ADAPTER_BASE,
            timeout=60.0,
        ) as client:
            yield client


def _post_image(client, params=None):
    data = {}
    if params is not None:
        data["params"] = json.dumps(params)
    return client.post(
        "/predict/upscale_image",
        data=data,
        files={"file": ("in.png", b"fake-png-bytes", "application/octet-stream")},
    )


# ── 1. 开关关闭：行为与旧版完全一致（走 CLI，FAKE 标记） ─────────────────────

def test_worker_disabled_by_default(module_env, monkeypatch):
    monkeypatch.delenv("WAIFU2X_WORKER", raising=False)

    async def _t():
        async with _running_client() as client:
            return await _post_image(client, params={"method": "scale",
                                                     "noise_level": 0,
                                                     "style": "art"})

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    result = Path(resp.json()["result"])
    assert result.read_text(encoding="utf-8").startswith("FAKE-")


# ── 2. worker 成功路径：输出由 worker 写入；stdout 杂行不破坏协议 ────────────

def test_worker_happy_path(module_env, monkeypatch, tmp_path, worker_cleanup):
    monkeypatch.setenv("WAIFU2X_WORKER", "1")
    stub = _write_stub(tmp_path, _STUB_READY + (
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'reset':\n"
        "        sys.stdout.write(RESP + json.dumps({'id': req['id'], 'op': 'reset', 'ok': True}) + '\\n'); sys.stdout.flush(); continue\n"
        "    sys.stdout.write('noisy library output without prefix\\n'); sys.stdout.flush()\n"
        "    open(req['output'], 'w').write('WORKER-OK')\n"
        "    sys.stdout.write(RESP + json.dumps({'id': req['id'], 'op': 'infer', 'ok': True, 'output': req['output']}) + '\\n'); sys.stdout.flush()\n"
    ))
    monkeypatch.setattr(runner, "WORKER_SCRIPT", stub)
    monkeypatch.setattr(runner, "_POOL", None)

    async def _t():
        async with _running_client() as client:
            return await _post_image(client, params={"method": "scale",
                                                     "noise_level": 0,
                                                     "style": "art"})

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    result = Path(resp.json()["result"])
    # worker 路径产出（CLI 未被调用——FAKE 标记不存在）
    assert result.read_text(encoding="utf-8") == "WORKER-OK"
    # 输出路径语义与 CLI 模式一致（EP_WORKSPACE/waifu2x/<uuid>.<ext>）
    assert result.parent == (module_env.workspace / "waifu2x").resolve()
    # worker 进程存活可复用（后续请求不重拉）；容量与 env 一致
    assert runner._POOL is not None and runner._POOL.size == 1
    assert all(w._proc is not None and w._proc.poll() is None
               for w in runner._POOL._workers)


# ── 3. worker 推理中崩溃 → 回退 CLI，任务成功 ────────────────────────────────

def test_worker_crash_falls_back_to_cli(module_env, monkeypatch, tmp_path, worker_cleanup):
    monkeypatch.setenv("WAIFU2X_WORKER", "1")
    stub = _write_stub(tmp_path, _STUB_READY + (
        "import os\n"
        "for line in sys.stdin:\n"
        "    os._exit(1)  # 不响应直接死 → runner 观察进程死亡\n"
    ))
    monkeypatch.setattr(runner, "WORKER_SCRIPT", stub)
    monkeypatch.setattr(runner, "_POOL", None)

    async def _t():
        async with _running_client() as client:
            return await _post_image(client, params={"method": "scale",
                                                     "noise_level": 0,
                                                     "style": "art"})

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    result = Path(resp.json()["result"])
    assert result.read_text(encoding="utf-8").startswith("FAKE-")


# ── 4. worker 超时 → kill + 回退 CLI ────────────────────────────────────────

def test_worker_timeout_falls_back_to_cli(module_env, monkeypatch, tmp_path, worker_cleanup):
    monkeypatch.setenv("WAIFU2X_WORKER", "1")
    monkeypatch.setenv("WAIFU2X_IMAGE_TIMEOUT", "1")
    stub = _write_stub(tmp_path, _STUB_READY + (
        "import time\n"
        "for line in sys.stdin:\n"
        "    time.sleep(999)  # 永不应答 → RunnerTimeout\n"
    ))
    monkeypatch.setattr(runner, "WORKER_SCRIPT", stub)
    monkeypatch.setattr(runner, "_POOL", None)

    async def _t():
        async with _running_client() as client:
            return await _post_image(client, params={"method": "scale",
                                                     "noise_level": 0,
                                                     "style": "art"})

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    result = Path(resp.json()["result"])
    assert result.read_text(encoding="utf-8").startswith("FAKE-")


# ── 5. worker 错误响应 → 回退 CLI ────────────────────────────────────────────

def test_worker_error_response_falls_back_to_cli(module_env, monkeypatch, tmp_path, worker_cleanup):
    monkeypatch.setenv("WAIFU2X_WORKER", "1")
    stub = _write_stub(tmp_path, _STUB_READY + (
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    sys.stdout.write(RESP + json.dumps({'id': req['id'], 'op': 'infer', 'ok': False, 'error': 'CUDA OOM (stub)'}) + '\\n'); sys.stdout.flush()\n"
    ))
    monkeypatch.setattr(runner, "WORKER_SCRIPT", stub)
    monkeypatch.setattr(runner, "_POOL", None)

    async def _t():
        async with _running_client() as client:
            return await _post_image(client, params={"method": "scale",
                                                     "noise_level": 0,
                                                     "style": "art"})

    resp = _run(_t())
    assert resp.status_code == 200, resp.text
    result = Path(resp.json()["result"])
    assert result.read_text(encoding="utf-8").startswith("FAKE-")


# ── 6. 真 worker 脚本 import 级冒烟（无 torch 也可导入；_emit 带前缀） ────────

def test_real_worker_module_imports_and_emits_prefixed(monkeypatch, capsys):
    import waifu2x_worker as w

    assert w.RESPONSE_PREFIX == "@@EPW@@"
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    w._emit({"op": "ready", "ok": True})
    out = sys.stdout.getvalue()
    assert out.startswith(w.RESPONSE_PREFIX) and out.endswith("\n")
    assert json.loads(out[len(w.RESPONSE_PREFIX):])["op"] == "ready"
