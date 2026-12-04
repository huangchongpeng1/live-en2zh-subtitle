"""Application entry point wiring Qt overlay, tray, global hotkey, audio capture, and pipeline."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from live_subtitle.asr_engine import FasterWhisperEngine, register_cuda_dlls
from live_subtitle.audio_capture import WasapiLoopbackCapture
from live_subtitle.config import AppConfig, default_config_path, load_config, save_config
from live_subtitle.pipeline import SubtitleEvent, SubtitlePipeline
from live_subtitle.translator import build_translator
from live_subtitle.ui.hotkey import WindowsGlobalHotkey
from live_subtitle.ui.overlay import SubtitleOverlay
from live_subtitle.ui.settings_dialog import SettingsDialog
from live_subtitle.ui.tray import SubtitleTrayIcon, create_app_icon
from live_subtitle.vad_segmenter import VADSegmenter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


class _UiBridge(QObject):
    subtitle_received = Signal(object)  # SubtitleEvent
    status_received = Signal(str)
    error_received = Signal(str)


class SubtitleController:
    def __init__(self, app: QApplication, config_path: Optional[Path] = None) -> None:
        self._app = app
        self._config_path = config_path or default_config_path()
        self._config: AppConfig = load_config(self._config_path)

        self._locked = False
        self._running = False
        self._bridge = _UiBridge()
        self._pipeline: Optional[SubtitlePipeline] = None
        self._capture: Optional[WasapiLoopbackCapture] = None
        self._asr: Optional[FasterWhisperEngine] = None
        self._restart_lock = threading.Lock()

        self._overlay = SubtitleOverlay(self._config)
        self._tray = SubtitleTrayIcon(
            on_toggle_visible=self.toggle_visible,
            on_toggle_lock=self.toggle_lock,
            on_toggle_running=self.toggle_running,
            on_set_display_mode=self.set_display_mode,
            on_open_settings=self.open_settings,
            on_quit=self.quit_app,
        )
        self._hotkey = WindowsGlobalHotkey(self.toggle_lock)

        self._wire_signals()

    def _wire_signals(self) -> None:
        self._bridge.subtitle_received.connect(self._on_subtitle_ui)
        self._bridge.status_received.connect(self._overlay.set_status)
        self._bridge.error_received.connect(self._on_error_ui)

        self._overlay.toggle_running_requested.connect(self.toggle_running)
        self._overlay.display_mode_changed.connect(self.set_display_mode)
        self._overlay.toggle_lock_requested.connect(self.toggle_lock)
        self._overlay.open_settings_requested.connect(self.open_settings)
        self._overlay.quit_requested.connect(self.quit_app)
        self._overlay.geometry_changed.connect(self._on_geometry_changed)
        self._overlay.font_size_changed.connect(self._on_font_size_changed)

    def start(self) -> None:
        self._app.installNativeEventFilter(self._hotkey)
        self._hotkey.register()
        self._tray.show()
        self._overlay.show()
        self._sync_ui_states()
        self._start_engine_async()

    def _start_engine_async(self) -> None:
        self._bridge.status_received.emit(f"⏳ 正在加载模型 {self._config.asr_model}...")
        threading.Thread(target=self._init_and_start_pipeline, daemon=True).start()

    def _init_and_start_pipeline(self) -> None:
        with self._restart_lock:
            self._stop_pipeline_locked()
            cfg = self._config
            try:
                asr = FasterWhisperEngine(
                    model_name=cfg.asr_model,
                    device=cfg.asr_device,
                    on_status=lambda msg: self._bridge.status_received.emit(msg),
                )
                asr.ensure_loaded()
                self._asr = asr

                translator = build_translator(cfg)
                vad = VADSegmenter(
                    sample_rate=16000,
                    interim_interval_sec=cfg.interim_interval_sec,
                    silence_duration_sec=cfg.silence_duration_sec,
                    use_silero=True,
                )
                pipeline = SubtitlePipeline(
                    asr_engine=asr,
                    translator=translator,
                    vad_segmenter=vad,
                    on_subtitle=lambda ev: self._bridge.subtitle_received.emit(ev),
                    on_status=lambda msg: self._bridge.status_received.emit(msg),
                    display_mode=cfg.display_mode,
                )
                pipeline.start_workers()

                capture = WasapiLoopbackCapture(
                    on_chunk=pipeline.push_audio,
                    on_error=lambda err: self._bridge.error_received.emit(err),
                    device_index=cfg.audio_device_index,
                )
                dev = capture.start()

                self._pipeline = pipeline
                self._capture = capture
                self._running = True

                dev_tag = asr.active_device.upper()
                tr_tag = (
                    "LLM精译"
                    if (cfg.translator_mode == "openai_compatible" and cfg.llm_api_key)
                    else "免费翻译"
                )
                short_dev = dev.name[:22] + ("…" if len(dev.name) > 22 else "")
                self._bridge.status_received.emit(
                    f"● 监听中 · {cfg.asr_model} ({dev_tag}) · {tr_tag} · {short_dev}"
                )
            except Exception as exc:
                logger.exception("Failed to initialize pipeline: %s", exc)
                self._running = False
                self._bridge.error_received.emit(f"启动失败: {exc}")

    def _stop_pipeline_locked(self) -> None:
        if self._capture is not None:
            try:
                self._capture.stop()
            except Exception:
                pass
            self._capture = None
        if self._pipeline is not None:
            try:
                self._pipeline.stop_workers()
            except Exception:
                pass
            self._pipeline = None
        self._running = False

    def _on_subtitle_ui(self, event: SubtitleEvent) -> None:
        self._overlay.handle_subtitle_event(event)

    def _on_error_ui(self, message: str) -> None:
        self._overlay.set_status(f"⚠ {message}")
        self._sync_ui_states()

    def _on_geometry_changed(self, x: int, y: int, width: int, height: int) -> None:
        self._config.window_x = x
        self._config.window_y = y
        self._config.window_width = width
        self._config.window_height = height
        save_config(self._config, self._config_path)

    def _on_font_size_changed(self, en_size: int, zh_size: int) -> None:
        self._config.en_font_size = en_size
        self._config.zh_font_size = zh_size
        save_config(self._config, self._config_path)
        self._overlay.apply_config(self._config, preserve_user_height=True)

    def toggle_visible(self) -> None:
        if self._overlay.isVisible():
            self._overlay.hide()
        else:
            self._overlay.show()
            self._overlay.raise_()

    def toggle_lock(self) -> None:
        self._locked = not self._locked
        self._overlay.set_click_through(self._locked)
        if self._locked:
            self._tray.showMessage(
                "字幕窗已锁定鼠标穿透",
                "现在点击字幕区域会直接操作下方视频。按 Ctrl+Shift+L 或右键托盘图标即可解锁。",
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )
        else:
            self._overlay.show_toast("🔓 已解锁字幕窗口，可拖动或调整设置")
        self._sync_ui_states()

    def toggle_running(self) -> None:
        if self._pipeline is None:
            self._start_engine_async()
            return
        self._running = not self._running
        self._pipeline.set_paused(not self._running)
        if self._running:
            self._overlay.set_status(f"● 监听中 · {self._config.asr_model}")
        else:
            self._overlay.set_status("○ 已暂停监听")
        self._sync_ui_states()

    def set_display_mode(self, mode: str) -> None:
        if mode == self._config.display_mode:
            return
        self._config.display_mode = mode
        save_config(self._config, self._config_path)
        if self._pipeline is not None:
            self._pipeline.set_display_mode(mode)
        self._overlay.apply_config(self._config)
        self._sync_ui_states()

    def open_settings(self) -> None:
        was_locked = self._locked
        if was_locked:
            self._locked = False
            self._overlay.set_click_through(False)
            self._sync_ui_states()

        dialog = SettingsDialog(self._config, parent=self._overlay)
        if dialog.exec() == SettingsDialog.DialogCode.Accepted:
            old_cfg = self._config
            new_cfg = dialog.result_config()
            self._config = new_cfg
            save_config(new_cfg, self._config_path)
            if self._pipeline is not None:
                self._pipeline.set_display_mode(new_cfg.display_mode)
            self._overlay.apply_config(new_cfg)
            self._sync_ui_states()

            needs_reload = (
                old_cfg.audio_device_index != new_cfg.audio_device_index
                or old_cfg.asr_model != new_cfg.asr_model
                or old_cfg.asr_device != new_cfg.asr_device
                or old_cfg.translator_mode != new_cfg.translator_mode
                or old_cfg.llm_api_key != new_cfg.llm_api_key
                or old_cfg.llm_base_url != new_cfg.llm_base_url
                or old_cfg.llm_model != new_cfg.llm_model
            )
            if needs_reload:
                self._start_engine_async()

    def _sync_ui_states(self) -> None:
        self._overlay.set_running_state(self._running)
        self._tray.update_state(
            running=self._running,
            locked=self._locked,
            display_mode=self._config.display_mode,
        )

    def quit_app(self) -> None:
        self._hotkey.unregister()
        self._tray.hide()
        with self._restart_lock:
            self._stop_pipeline_locked()
        self._app.quit()


def main() -> int:
    register_cuda_dlls()
    app = QApplication(sys.argv)
    app.setApplicationName("Live EN-to-ZH Subtitle")
    app.setWindowIcon(create_app_icon())
    app.setQuitOnLastWindowClosed(False)

    controller = SubtitleController(app)
    controller.start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
