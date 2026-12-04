"""Settings dialog for audio device, Whisper model, translation engine, and overlay style."""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from live_subtitle.audio_capture import AudioDeviceInfo, list_loopback_devices
from live_subtitle.config import AppConfig, LLM_PRESETS


class SettingsDialog(QDialog):
    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("实时字幕设置")
        self.setMinimumWidth(520)
        self._config = config
        self._devices: list[AudioDeviceInfo] = []

        self._build_ui()
        self._load_values(config)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(12)

        # 1. Audio & Speech Recognition
        asr_group = QGroupBox("音频与本地语音识别 (Faster-Whisper + Silero VAD)")
        asr_form = QFormLayout(asr_group)

        self._device_combo = QComboBox()
        self._populate_audio_devices()
        asr_form.addRow("监听音频设备:", self._device_combo)

        self._model_combo = QComboBox()
        self._model_combo.addItem("distil-large-v3（推荐：英语专精高精度，RTX GPU 极快）", "distil-large-v3")
        self._model_combo.addItem("large-v3-turbo（复杂口音/背景音乐最强，约 1.6GB）", "large-v3-turbo")
        self._model_combo.addItem("small.en（轻量快速，约 480MB）", "small.en")
        asr_form.addRow("本地识别模型:", self._model_combo)

        self._compute_combo = QComboBox()
        self._compute_combo.addItem("自动（优先 NVIDIA GPU，自动兼容 CPU）", "auto")
        self._compute_combo.addItem("强制 GPU (CUDA)", "cuda")
        self._compute_combo.addItem("强制 CPU (int8)", "cpu")
        asr_form.addRow("计算设备:", self._compute_combo)

        root.addWidget(asr_group)

        # 2. Translation Engine
        tr_group = QGroupBox("翻译引擎")
        tr_form = QFormLayout(tr_group)

        self._tr_mode_combo = QComboBox()
        self._tr_mode_combo.addItem("免配置免费翻译（开箱即用，无需 API Key）", "free")
        self._tr_mode_combo.addItem("大模型意译（整句 LLM 结合上下文精译，限流自动回退）", "openai_compatible")
        self._tr_mode_combo.currentIndexChanged.connect(self._update_llm_visibility)
        tr_form.addRow("翻译模式:", self._tr_mode_combo)

        self._preset_combo = QComboBox()
        for key, preset in LLM_PRESETS.items():
            self._preset_combo.addItem(preset["label"], key)
        self._preset_combo.currentIndexChanged.connect(self._apply_preset)
        tr_form.addRow("API 预设:", self._preset_combo)

        self._base_url_edit = QLineEdit()
        self._base_url_edit.setPlaceholderText("https://generativelanguage.googleapis.com/v1beta/openai/")
        tr_form.addRow("Base URL:", self._base_url_edit)

        self._model_name_edit = QLineEdit()
        self._model_name_edit.setPlaceholderText("gemini-2.5-flash")
        tr_form.addRow("模型名称:", self._model_name_edit)

        self._api_key_edit = QLineEdit()
        self._api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._api_key_edit.setPlaceholderText("填入 API Key（留空将自动使用免费翻译）")
        tr_form.addRow("API Key:", self._api_key_edit)

        self._llm_hint = QLabel(
            "提示：推荐 Gemini 2.5 Flash（Google AI Studio 有免费额度且响应快）或 DeepSeek；"
            "仅在整句定稿时调用以节省额度，遇到限流自动回退免费翻译。"
        )
        self._llm_hint.setWordWrap(True)
        self._llm_hint.setStyleSheet("color: #64748B; font-size: 11px;")
        tr_form.addRow("", self._llm_hint)

        root.addWidget(tr_group)

        # 3. Appearance
        ui_group = QGroupBox("悬浮窗外观")
        ui_form = QFormLayout(ui_group)

        self._display_mode_combo = QComboBox()
        self._display_mode_combo.addItem("双语（先逐词出英文，句末补中文）", "bilingual")
        self._display_mode_combo.addItem("仅英语（YouTube 风格逐词弹出，不请求翻译）", "en_only")
        self._display_mode_combo.addItem("仅中文（安静显示中文译文）", "zh_only")
        ui_form.addRow("显示模式:", self._display_mode_combo)

        self._sync_font_check = QCheckBox("英文与中文保持相同字号")
        self._sync_font_check.toggled.connect(self._on_sync_toggled)
        ui_form.addRow("字号同步:", self._sync_font_check)

        self._zh_size_spin = QSpinBox()
        self._zh_size_spin.setRange(14, 48)
        self._zh_size_spin.setSuffix(" pt")
        self._zh_size_spin.valueChanged.connect(self._on_zh_size_changed)
        ui_form.addRow("中文字号:", self._zh_size_spin)

        self._en_size_spin = QSpinBox()
        self._en_size_spin.setRange(14, 48)
        self._en_size_spin.setSuffix(" pt")
        ui_form.addRow("英文字号:", self._en_size_spin)

        opacity_row = QHBoxLayout()
        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(20, 95)
        self._opacity_val_label = QLabel("82%")
        self._opacity_slider.valueChanged.connect(
            lambda v: self._opacity_val_label.setText(f"{v}%")
        )
        opacity_row.addWidget(self._opacity_slider, 1)
        opacity_row.addWidget(self._opacity_val_label)
        ui_form.addRow("背景不透明度:", opacity_row)

        root.addWidget(ui_group)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("保存并生效")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _populate_audio_devices(self) -> None:
        self._device_combo.clear()
        self._device_combo.addItem("跟随 Windows 默认播放设备（推荐）", None)
        try:
            self._devices = list_loopback_devices()
        except Exception:
            self._devices = []
        for dev in self._devices:
            tag = " [默认]" if dev.is_default else ""
            self._device_combo.addItem(f"{dev.name}{tag}", dev.index)

    def _load_values(self, cfg: AppConfig) -> None:
        self._device_combo.setCurrentIndex(max(0, self._device_combo.findData(cfg.audio_device_index)))
        self._model_combo.setCurrentIndex(max(0, self._model_combo.findData(cfg.asr_model)))
        self._compute_combo.setCurrentIndex(max(0, self._compute_combo.findData(cfg.asr_device)))
        self._tr_mode_combo.setCurrentIndex(max(0, self._tr_mode_combo.findData(cfg.translator_mode)))
        self._preset_combo.setCurrentIndex(max(0, self._preset_combo.findData(cfg.llm_preset)))
        self._display_mode_combo.setCurrentIndex(
            max(0, self._display_mode_combo.findData(cfg.display_mode))
        )

        self._base_url_edit.setText(cfg.llm_base_url)
        self._model_name_edit.setText(cfg.llm_model)
        self._api_key_edit.setText(cfg.llm_api_key)

        self._sync_font_check.setChecked(cfg.sync_font_size)
        self._zh_size_spin.setValue(cfg.zh_font_size)
        self._en_size_spin.setValue(cfg.zh_font_size if cfg.sync_font_size else cfg.en_font_size)
        self._en_size_spin.setEnabled(not cfg.sync_font_size)
        self._opacity_slider.setValue(int(round(cfg.opacity * 100)))

        self._update_llm_visibility()

    def _on_sync_toggled(self, checked: bool) -> None:
        self._en_size_spin.setEnabled(not checked)
        if checked:
            self._en_size_spin.setValue(self._zh_size_spin.value())

    def _on_zh_size_changed(self, value: int) -> None:
        if self._sync_font_check.isChecked():
            self._en_size_spin.setValue(value)

    def _apply_preset(self) -> None:
        key = self._preset_combo.currentData()
        preset = LLM_PRESETS.get(key)
        if preset and key != "custom":
            self._base_url_edit.setText(preset["base_url"])
            self._model_name_edit.setText(preset["model"])

    def _update_llm_visibility(self) -> None:
        is_llm = self._tr_mode_combo.currentData() == "openai_compatible"
        for widget in (
            self._preset_combo,
            self._base_url_edit,
            self._model_name_edit,
            self._api_key_edit,
            self._llm_hint,
        ):
            widget.setEnabled(is_llm)

    def result_config(self) -> AppConfig:
        device_idx: Optional[int] = self._device_combo.currentData()
        sync = self._sync_font_check.isChecked()
        zh_size = int(self._zh_size_spin.value())
        en_size = zh_size if sync else int(self._en_size_spin.value())
        return replace(
            self._config,
            audio_device_index=device_idx,
            asr_model=str(self._model_combo.currentData()),
            asr_device=str(self._compute_combo.currentData()),
            translator_mode=str(self._tr_mode_combo.currentData()),
            llm_preset=str(self._preset_combo.currentData()),
            llm_base_url=self._base_url_edit.text().strip(),
            llm_model=self._model_name_edit.text().strip(),
            llm_api_key=self._api_key_edit.text().strip(),
            display_mode=str(self._display_mode_combo.currentData()),
            zh_font_size=zh_size,
            en_font_size=en_size,
            sync_font_size=sync,
            opacity=round(self._opacity_slider.value() / 100.0, 2),
        )
