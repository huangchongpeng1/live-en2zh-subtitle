import json
from pathlib import Path

from live_subtitle.config import AppConfig, load_config, save_config


def test_default_config_has_expected_values():
    cfg = AppConfig()
    assert cfg.asr_model == "distil-large-v3"
    assert cfg.asr_device == "auto"
    assert cfg.translator_mode == "free"
    assert cfg.display_mode == "bilingual"
    assert cfg.zh_font_size == cfg.en_font_size
    assert cfg.zh_font_size >= 20
    assert cfg.sync_font_size is True
    assert cfg.opacity == 0.82


def test_save_and_load_config_roundtrip(tmp_path: Path):
    path = tmp_path / "config.json"
    cfg = AppConfig(
        asr_model="large-v3-turbo",
        translator_mode="openai_compatible",
        llm_api_key="test-key-123",
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        llm_model="gemini-2.5-flash",
        display_mode="en_only",
        zh_font_size=24,
        en_font_size=24,
        sync_font_size=True,
        opacity=0.75,
        window_x=240,
        window_y=820,
        window_width=960,
        window_height=260,
    )
    save_config(cfg, path)
    loaded = load_config(path)
    assert loaded == cfg


def test_load_config_migrates_legacy_bilingual_flag_and_ignores_corrupt_json(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"asr_model": "small.en", "bilingual": False, "legacy_field": 999}),
        encoding="utf-8",
    )
    loaded = load_config(path)
    assert loaded.asr_model == "small.en"
    assert loaded.display_mode == "zh_only"

    path.write_text("{not valid json", encoding="utf-8")
    fallback = load_config(path)
    assert fallback == AppConfig()
