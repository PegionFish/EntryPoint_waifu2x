"""平台 url 下载落位回归：EP_MODEL_DIR 是目录、zip 在目录内（真机 W3 实测缺陷）。

修复前：peek_model_state 对"目录含 zip"判 unavailable（health 不触发解压），
只有"EP_MODEL_DIR 本身是 zip"才走 starting。修复后两种布局均进入
starting → adapter._kick_model_extraction 解压 → ok。
"""

from __future__ import annotations

import zipfile

import waifu2x_runner as runner


def _make_model_zip(root, name: str = "model.zip") -> None:
    with zipfile.ZipFile(root / name, "w") as zf:
        zf.writestr("waifu2x_pretrained_models_20250502/swin_unet/art/noise0.pth", "x")
        zf.writestr("waifu2x_pretrained_models_20250502/swin_unet/art/scale4x.pth", "x")


def test_dir_containing_zip_reports_starting(monkeypatch, tmp_path):
    model_dir = tmp_path / "waifu2x-pretrained-20250502"
    model_dir.mkdir()
    _make_model_zip(model_dir)
    monkeypatch.setenv("EP_MODEL_DIR", str(model_dir))

    state, reason = runner.peek_model_state()
    assert state == "starting", reason
    assert "model.zip" in reason

    archive = runner.find_model_archive(str(model_dir))
    assert archive == model_dir / "model.zip"

    dest = runner.extract_model_archive(archive)
    root = runner.resolve_model_root(str(model_dir))
    # resolve_model_root 返回含 swin_unet 的那一层（zip 内层目录），
    # 契约层面只要求：root 下能定位 swin_unet，且 style 叶子可解析
    assert (root / "swin_unet").is_dir()
    weights = runner.resolve_weights_dir(root, "art")
    assert weights.is_dir() and weights.name == "art"


def test_dir_with_multiple_zips_is_unavailable(monkeypatch, tmp_path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    _make_model_zip(model_dir, "a.zip")
    _make_model_zip(model_dir, "b.zip")
    monkeypatch.setenv("EP_MODEL_DIR", str(model_dir))

    state, _ = runner.peek_model_state()
    assert state == "unavailable"


def test_dir_with_extracted_tree_is_ok(monkeypatch, tmp_path):
    model_dir = tmp_path / "m"
    (model_dir / "extracted" / "swin_unet" / "art").mkdir(parents=True)
    (model_dir / "extracted" / "swin_unet" / "art" / "noise0.pth").write_text("x")
    _make_model_zip(model_dir)  # zip 与已解压树并存 → 直接 ok
    monkeypatch.setenv("EP_MODEL_DIR", str(model_dir))

    state, reason = runner.peek_model_state()
    assert state == "ok", reason


def test_extracted_with_upstream_inner_folder_is_ok(monkeypatch, tmp_path):
    """上游 zip 内层有 pretrained_models/ 一级：解压完成后 swin_unet 距
    EP_MODEL_DIR 两层深，health 仍必须判 ok（真机 W3 卡 starting 的根因）。"""
    model_dir = tmp_path / "m"
    inner = model_dir / "model-extracted" / "pretrained_models" / "swin_unet" / "art"
    inner.mkdir(parents=True)
    (inner / "noise0.pth").write_text("x")
    _make_model_zip(model_dir)
    monkeypatch.setenv("EP_MODEL_DIR", str(model_dir))

    state, reason = runner.peek_model_state()
    assert state == "ok", reason

    root = runner.resolve_model_root(str(model_dir))
    assert runner.resolve_weights_dir(root, "art").is_dir()


def test_empty_string_time_defaults_skipped(monkeypatch):
    """平台注入声明默认 start_time/end_time=""（必填语义）→ 视为未提供，
    不得触发 HH:MM:SS pattern 校验失败（真机 W3 视频链路实测缺陷）。"""
    import adapter

    effective, errors = adapter.validate_params(
        "upscale_video",
        {"start_time": "", "end_time": "", "method": "noise_scale"},
    )
    assert errors == [], errors
    # 默认填充轮次会回填空串——runner 对空串跳过 flag，契约满足
    assert effective.get("start_time", "") == ""
    assert effective.get("end_time", "") == ""
    assert effective["method"] == "noise_scale"
