"""Configuration dataclass, LLM presets, and JSON persistence."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

VALID_DISPLAY_MODES = ("bilingual", "en_only", "zh_only")

LLM_PRESETS: dict[str, dict[str, str]] = {
    "gemini_flash": {
        "label": "Google Gemini 2.5 Flash（推荐：响应快，AI Studio 有免费额度）",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
    },
    "deepseek": {
        "label": "DeepSeek Chat（中文意译自然，性价比高）",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
    },
    "openai": {
        "label": "OpenAI GPT-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "custom": {
        "label": "自定义 OpenAI 兼容接口",
        "base_url": "",
        "model": "",
    },
}


@dataclass
class AppConfig:
    audio_device_index: Optional[int] = None
    asr_model: str = "distil-large-v3"
    asr_device: str = "auto"  # "auto" | "cuda" | "cpu"
    translator_mode: str = "free"  # "free" | "openai_compatible"
    llm_preset: str = "gemini_flash"
    llm_api_key: str = ""
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-2.5-flash"
    display_mode: str = "bilingual"  # "bilingual" | "en_only" | "zh_only"
    zh_font_size: int = 22
    en_font_size: int = 22
    sync_font_size: bool = True
    opacity: float = 0.82
    window_x: Optional[int] = None
    window_y: Optional[int] = None
    window_width: int = 860
    window_height: Optional[int] = None
    interim_interval_sec: float = 0.45
    silence_duration_sec: float = 0.48


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config.json"


def load_config(path: Path) -> AppConfig:
    if not path.exists():
        return AppConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return AppConfig()
    except Exception as exc:
        logger.warning("Failed to load config from %s (%s); using defaults.", path, exc)
        return AppConfig()

    # Migrate legacy boolean `bilingual` field to `display_mode`
    if "display_mode" not in raw and "bilingual" in raw:
        raw["display_mode"] = "bilingual" if bool(raw["bilingual"]) else "zh_only"

    if raw.get("display_mode") not in VALID_DISPLAY_MODES:
        raw.pop("display_mode", None)

    valid_names = {f.name for f in fields(AppConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    try:
        return AppConfig(**filtered)
    except Exception as exc:
        logger.warning("Invalid config fields (%s); using defaults.", exc)
        return AppConfig()


def save_config(config: AppConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
