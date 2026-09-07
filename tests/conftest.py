"""waifu2x 模块测试脚手架（pytest fixtures）。

提供：
- fake_seed_repo: session 级本地 git 仓库，内容 = tests/fake_nunif 的假 waifu2x 包，
  作为 WAIFU2X_NUNIF_SEED 克隆源（adapter 惰性克隆流程的离线兜底，D3）。
- module_env:     函数级隔离环境（monkeypatch EP_* 环境变量 + tmp_path）：
                  EP_MODULE_DIR（nunif 克隆目标）、EP_WORKSPACE、EP_MODEL_DIR
                  （含 swin_unet/{art,art_scan,photo} 假权重目录）、EP_BACKEND 等。

范式与 comfyui-bridge 一致：tests/ 与模块根目录均无 __init__.py，双路径兜底
sys.path，测试进程内 ASGITransport 直发，永不依赖 torch/真权重/外网。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# 保证测试模块可直接 import adapter / waifu2x_runner
_TESTS_DIR = Path(__file__).resolve().parent
_MODULE_DIR = _TESTS_DIR.parent
for _p in (str(_TESTS_DIR), str(_MODULE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FAKE_NUNIF_DIR = _TESTS_DIR / "fake_nunif"


@pytest.fixture(scope="session")
def fake_seed_repo(tmp_path_factory) -> Path:
    """本地 git 种子仓库（含假 waifu2x 包），供 WAIFU2X_NUNIF_SEED 克隆。"""
    root = tmp_path_factory.mktemp("nunif-seed")
    shutil.copytree(FAKE_NUNIF_DIR / "waifu2x", root / "waifu2x")

    def _git(*args: str) -> None:
        subprocess.run(
            ["git", *args], cwd=str(root), check=True, capture_output=True
        )

    _git("init")
    _git("add", "-A")
    _git(
        "-c", "user.name=ep-test",
        "-c", "user.email=ep-test@example.invalid",
        "-c", "commit.gpgsign=false",
        "commit", "-m", "fake nunif seed",
    )
    return root


@pytest.fixture()
def module_env(monkeypatch, tmp_path, fake_seed_repo) -> SimpleNamespace:
    """隔离 EP_* 环境变量；返回路径句柄（module_dir/workspace/model_dir/tmp_path）。"""
    module_dir = tmp_path / "module"
    module_dir.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    model_dir = tmp_path / "models" / "waifu2x-pretrained-20250502"
    for leaf in ("art", "art_scan", "photo"):
        (model_dir / "swin_unet" / leaf).mkdir(parents=True)

    monkeypatch.setenv("EP_MODULE_DIR", str(module_dir))
    monkeypatch.setenv("EP_WORKSPACE", str(workspace))
    monkeypatch.setenv("EP_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("EP_MODEL_ID", "pretrained-20250502")
    monkeypatch.setenv("EP_BACKEND", "cuda")
    monkeypatch.setenv("EP_DEVICE_INDEX", "0")
    monkeypatch.setenv("EP_HOST", "127.0.0.1")
    monkeypatch.setenv("EP_PORT", "8921")
    monkeypatch.setenv("EP_LOG_LEVEL", "INFO")
    monkeypatch.setenv("WAIFU2X_NUNIF_SEED", str(fake_seed_repo))
    monkeypatch.setenv("WAIFU2X_CLONE_RETRY_DELAY", "0")
    for key in (
        "WAIFU2X_CLONE_DELAY",
        "WAIFU2X_IMAGE_TIMEOUT",
        "WAIFU2X_VIDEO_TIMEOUT",
        "FAKE_EXIT_CODE",
        "FAKE_SLEEP",
    ):
        monkeypatch.delenv(key, raising=False)
    return SimpleNamespace(
        module_dir=module_dir,
        workspace=workspace,
        model_dir=model_dir,
        tmp_path=tmp_path,
    )
