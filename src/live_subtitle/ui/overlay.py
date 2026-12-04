"""Frameless translucent YouTube-style left-aligned subtitle overlay with word-by-word reveal."""

from __future__ import annotations

import ctypes
import logging
from typing import Optional

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from live_subtitle.config import AppConfig
from live_subtitle.pipeline import SubtitleEvent

logger = logging.getLogger(__name__)

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOZORDER = 0x0004
SWP_FRAMECHANGED = 0x0020

EDGE_MARGIN = 10


def _make_shadow(blur: float = 8.0, offset_y: float = 1.2) -> QGraphicsDropShadowEffect:
    effect = QGraphicsDropShadowEffect()
    effect.setBlurRadius(blur)
    effect.setColor(QColor(0, 0, 0, 220))
    effect.setOffset(0.0, offset_y)
    return effect


def _fit_tail_to_height(label: QLabel, text: str, max_height: int, width_hint: int) -> str:
    """Keep the newest tail of `text` so wrapped lines never overflow and get vertically clipped."""
    if not text:
        return ""
    avail_w = max(240, width_hint)
    fm = QFontMetrics(label.font())
    flags = int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap)

    def _height_of(candidate: str) -> int:
        return fm.boundingRect(0, 0, avail_w, 10000, flags, candidate).height()

    if _height_of(text) <= max_height:
        return text

    # Space-delimited (English): drop oldest words from the front via binary search
    if " " in text:
        words = text.split()
        lo, hi = 1, len(words) - 1
        best = words[-1]
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = "…" + " ".join(words[mid:])
            if _height_of(cand) <= max_height:
                best = cand
                hi = mid - 1
            else:
                lo = mid + 1
        return best

    # Character-delimited (Chinese): drop oldest characters from the front via binary search
    lo, hi = 1, len(text) - 1
    best = text[-1:]
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = "…" + text[mid:]
        if _height_of(cand) <= max_height:
            best = cand
            hi = mid - 1
        else:
            lo = mid + 1
    return best


class SubtitleOverlay(QWidget):
    toggle_running_requested = Signal()
    display_mode_changed = Signal(str)  # "bilingual" | "en_only" | "zh_only"
    toggle_lock_requested = Signal()
    open_settings_requested = Signal()
    quit_requested = Signal()
    geometry_changed = Signal(int, int, int)  # x, y, width

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = config
        self._locked = False
        self._running = True
        self._hovered = False
        self._drag_pos: Optional[QPoint] = None
        self._resize_edge: Optional[str] = None
        self._resize_start_x = 0
        self._resize_start_geo = None

        # Word-by-word YouTube-style English reveal state
        self._en_utterance_id: int = -1
        self._prev_en_line: str = ""
        self._en_displayed_words: list[str] = []
        self._en_target_words: list[str] = []
        self._zh_utterance_id: int = -1
        self._zh_text: str = ""

        self._word_timer = QTimer(self)
        self._word_timer.setInterval(45)
        self._word_timer.timeout.connect(self._tick_word_reveal)

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setMinimumWidth(460)
        self.setMaximumWidth(1600)

        self._build_ui()
        self.apply_config(config)
        self._restore_position(config)

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._restore_status_text)
        self._persistent_status = "就绪"

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 8, 18, 12)
        root.setSpacing(6)

        # Fixed-height top hover toolbar (never resizes window on hover/leave)
        self._toolbar = QWidget(self)
        self._toolbar.setFixedHeight(26)
        bar_layout = QHBoxLayout(self._toolbar)
        bar_layout.setContentsMargins(0, 0, 0, 0)
        bar_layout.setSpacing(5)

        self._status_label = QLabel("● 初始化中...", self._toolbar)
        self._status_label.setStyleSheet(
            "color: #94A3B8; font-size: 11px; font-family: 'Microsoft YaHei UI';"
        )
        bar_layout.addWidget(self._status_label)
        bar_layout.addStretch(1)

        self._btn_style_normal = (
            "QPushButton {"
            "  background-color: rgba(30, 41, 59, 200);"
            "  color: #CBD5E1;"
            "  border: 1px solid rgba(148, 163, 184, 70);"
            "  border-radius: 5px;"
            "  padding: 2px 8px;"
            "  font-size: 11px;"
            "  font-family: 'Microsoft YaHei UI';"
            "}"
            "QPushButton:hover {"
            "  background-color: rgba(56, 189, 248, 70);"
            "  border-color: #38BDF8;"
            "  color: #FFFFFF;"
            "}"
        )
        self._btn_style_active = (
            "QPushButton {"
            "  background-color: rgba(2, 132, 199, 225);"
            "  color: #FFFFFF;"
            "  border: 1px solid #38BDF8;"
            "  border-radius: 5px;"
            "  padding: 2px 8px;"
            "  font-size: 11px;"
            "  font-weight: bold;"
            "  font-family: 'Microsoft YaHei UI';"
            "}"
        )

        # 3-mode buttons: 双语 / 英语 / 中文
        self._mode_buttons: dict[str, QPushButton] = {}
        for mode_key, label in (("bilingual", "双语"), ("en_only", "英语"), ("zh_only", "中文")):
            btn = QPushButton(label, self._toolbar)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, m=mode_key: self.display_mode_changed.emit(m))
            self._mode_buttons[mode_key] = btn
            bar_layout.addWidget(btn)

        self._btn_run = QPushButton("暂停", self._toolbar)
        self._btn_run.setStyleSheet(self._btn_style_normal)
        self._btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_run.clicked.connect(self.toggle_running_requested.emit)

        self._btn_lock = QPushButton("锁定穿透", self._toolbar)
        self._btn_lock.setToolTip("锁定后鼠标点击穿透到下方视频，按 Ctrl+Shift+L 或右键托盘解锁")
        self._btn_lock.setStyleSheet(self._btn_style_normal)
        self._btn_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_lock.clicked.connect(self.toggle_lock_requested.emit)

        self._btn_settings = QPushButton("设置", self._toolbar)
        self._btn_settings.setStyleSheet(self._btn_style_normal)
        self._btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_settings.clicked.connect(self.open_settings_requested.emit)

        self._btn_close = QPushButton("×", self._toolbar)
        self._btn_close.setToolTip("退出软件")
        self._btn_close.setFixedWidth(24)
        self._btn_close.setStyleSheet(
            self._btn_style_normal
            + "QPushButton:hover { background-color: rgba(239, 68, 68, 180); border-color: #EF4444; }"
        )
        self._btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_close.clicked.connect(self.quit_requested.emit)

        for b in (self._btn_run, self._btn_lock, self._btn_settings, self._btn_close):
            bar_layout.addWidget(b)

        root.addWidget(self._toolbar)

        # Previous completed English sentence (smaller font + full 2-line room, bottom-aligned cleanly above current line)
        self._prev_en_label = QLabel("", self)
        self._prev_en_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        self._prev_en_label.setWordWrap(True)
        self._prev_en_label.setTextFormat(Qt.TextFormat.PlainText)
        self._prev_en_label.setGraphicsEffect(_make_shadow(blur=6.0, offset_y=1.0))
        root.addWidget(self._prev_en_label)

        # Current English line (left-aligned, top-anchored so top/bottom never clips)
        self._en_label = QLabel("", self)
        self._en_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._en_label.setWordWrap(True)
        self._en_label.setTextFormat(Qt.TextFormat.PlainText)
        self._en_label.setGraphicsEffect(_make_shadow(blur=8.0, offset_y=1.2))
        root.addWidget(self._en_label)

        # Chinese line (left-aligned, same size as English by default, top-anchored)
        self._zh_label = QLabel("播放英文视频即可实时出字幕（悬停可切换 双语/英语/中文 或拖动）", self)
        self._zh_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._zh_label.setWordWrap(True)
        self._zh_label.setTextFormat(Qt.TextFormat.PlainText)
        self._zh_label.setGraphicsEffect(_make_shadow(blur=10.0, offset_y=1.2))
        root.addWidget(self._zh_label)

        self._set_toolbar_controls_visible(True)

    def _set_toolbar_controls_visible(self, visible: bool) -> None:
        self._status_label.setVisible(visible)
        for btn in self._mode_buttons.values():
            btn.setVisible(visible)
        for btn in (self._btn_run, self._btn_lock, self._btn_settings, self._btn_close):
            btn.setVisible(visible)

    def _content_width(self) -> int:
        return max(320, self.width() - 38)

    def _apply_fixed_height(self) -> None:
        """Compute generous fixed heights from font metrics so text never clips or jumps."""
        prev_fm = QFontMetrics(self._prev_en_label.font())
        en_fm = QFontMetrics(self._en_label.font())
        zh_fm = QFontMetrics(self._zh_label.font())
        prev_line_h = prev_fm.lineSpacing()
        en_line_h = en_fm.lineSpacing()
        zh_line_h = zh_fm.lineSpacing()

        mode = self._config.display_mode
        if mode == "bilingual":
            self._prev_en_label.setVisible(False)
            self._en_label.setVisible(True)
            self._zh_label.setVisible(True)
            en_box_h = int(en_line_h * 2.35) + 4
            zh_box_h = int(zh_line_h * 2.35) + 4
            self._en_label.setFixedHeight(en_box_h)
            self._zh_label.setFixedHeight(zh_box_h)
            total_h = 26 + 20 + 12 + en_box_h + zh_box_h
        elif mode == "en_only":
            self._prev_en_label.setVisible(True)
            self._en_label.setVisible(True)
            self._zh_label.setVisible(False)
            # Expanded 2 full lines for the slightly smaller previous sentence + 2.35 lines for active sentence
            prev_h = int(prev_line_h * 2.25) + 4
            curr_h = int(en_line_h * 2.35) + 4
            self._prev_en_label.setFixedHeight(prev_h)
            self._en_label.setFixedHeight(curr_h)
            total_h = 26 + 20 + 14 + prev_h + curr_h
        else:  # zh_only
            self._prev_en_label.setVisible(False)
            self._en_label.setVisible(False)
            self._zh_label.setVisible(True)
            zh_box_h = int(zh_line_h * 2.45) + 4
            self._zh_label.setFixedHeight(zh_box_h)
            total_h = 26 + 20 + 8 + zh_box_h

        if self.height() != total_h:
            bottom = self.y() + self.height() if self.isVisible() else None
            self.setFixedHeight(total_h)
            if bottom is not None:
                self.move(self.x(), max(0, bottom - total_h))

    def apply_config(self, config: AppConfig) -> None:
        self._config = config
        self.resize(config.window_width, self.height())

        # Completed previous English line uses a slightly smaller font (~78%) so current line stands out clearly
        prev_pt = max(12, int(round(config.en_font_size * 0.78)))
        prev_font = QFont("Segoe UI", prev_pt, QFont.Weight.Normal)
        self._prev_en_label.setFont(prev_font)
        self._prev_en_label.setStyleSheet("color: #94A3B8;")

        en_font = QFont("Segoe UI", config.en_font_size, QFont.Weight.DemiBold)
        self._en_label.setFont(en_font)
        self._en_label.setStyleSheet("color: #F8FAFC;")

        zh_font = QFont("Microsoft YaHei UI", config.zh_font_size, QFont.Weight.DemiBold)
        self._zh_label.setFont(zh_font)
        self._zh_label.setStyleSheet("color: #FFFFFF;")

        for mode_key, btn in self._mode_buttons.items():
            btn.setStyleSheet(
                self._btn_style_active if mode_key == config.display_mode else self._btn_style_normal
            )

        self._apply_fixed_height()
        self._render_all_text()

        if config.display_mode == "en_only" and not self._en_label.text():
            self._en_label.setText("Play an English video to see live subtitles...")

        self.update()

    def _restore_position(self, config: AppConfig) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            default_x = geo.x() + (geo.width() - config.window_width) // 2
            default_y = geo.y() + geo.height() - self.height() - 48
        else:
            default_x, default_y = 240, 740

        x = config.window_x if config.window_x is not None else default_x
        y = config.window_y if config.window_y is not None else default_y
        self.move(x, y)
        self.resize(config.window_width, self.height())

    def handle_subtitle_event(self, event: SubtitleEvent) -> None:
        """Apply a streaming ASR or translated Chinese event without flicker."""
        if event.stage == "asr":
            self._update_english_stream(event.utterance_id, event.english, is_final=event.is_final)
            return

        if event.utterance_id < self._zh_utterance_id:
            return
        self._zh_utterance_id = event.utterance_id
        if event.chinese:
            self._zh_text = event.chinese
            self._render_chinese_text()
        elif not self._zh_text and event.english:
            self._zh_text = event.english
            self._render_chinese_text()

    def _update_english_stream(self, utterance_id: int, text: str, *, is_final: bool) -> None:
        words = text.strip().split()
        if not words:
            return

        if utterance_id != self._en_utterance_id:
            if self._en_target_words:
                self._prev_en_line = " ".join(self._en_target_words)
                self._render_prev_english_text()
            self._en_utterance_id = utterance_id
            self._en_displayed_words = []
            self._en_target_words = list(words)
            self._tick_word_reveal()
            if len(self._en_displayed_words) < len(self._en_target_words):
                self._word_timer.start()
            return

        if len(words) > len(self._en_target_words):
            self._en_target_words = list(words)
            if not self._word_timer.isActive():
                self._word_timer.start()
        elif is_final and words:
            self._en_target_words = list(words)
            if len(self._en_displayed_words) >= len(self._en_target_words):
                self._en_displayed_words = list(self._en_target_words)
                self._render_english_text()
            elif not self._word_timer.isActive():
                self._word_timer.start()

    def _tick_word_reveal(self) -> None:
        remaining = len(self._en_target_words) - len(self._en_displayed_words)
        if remaining <= 0:
            self._word_timer.stop()
            return

        step = 1 if remaining <= 5 else 2
        next_len = min(len(self._en_target_words), len(self._en_displayed_words) + step)
        self._en_displayed_words = list(self._en_target_words[:next_len])
        self._render_english_text()

        if len(self._en_displayed_words) >= len(self._en_target_words):
            self._word_timer.stop()

    def _render_prev_english_text(self) -> None:
        fitted = _fit_tail_to_height(
            self._prev_en_label,
            self._prev_en_line,
            max(20, self._prev_en_label.height() - 4),
            self._content_width(),
        )
        self._prev_en_label.setText(fitted)

    def _render_english_text(self) -> None:
        raw = " ".join(self._en_displayed_words)
        fitted = _fit_tail_to_height(
            self._en_label,
            raw,
            max(20, self._en_label.height() - 4),
            self._content_width(),
        )
        self._en_label.setText(fitted)

    def _render_chinese_text(self) -> None:
        if not self._zh_text:
            return
        fitted = _fit_tail_to_height(
            self._zh_label,
            self._zh_text,
            max(20, self._zh_label.height() - 4),
            self._content_width(),
        )
        self._zh_label.setText(fitted)

    def _render_all_text(self) -> None:
        if self._prev_en_line:
            self._render_prev_english_text()
        if self._en_displayed_words:
            self._render_english_text()
        if self._zh_text:
            self._render_chinese_text()

    def set_subtitle(self, english: str, chinese: str, *, is_final: bool) -> None:
        if english:
            self._en_target_words = english.split()
            self._en_displayed_words = list(self._en_target_words)
            self._render_english_text()
        if chinese:
            self._zh_text = chinese
            self._render_chinese_text()

    def set_status(self, text: str) -> None:
        self._persistent_status = text
        if not self._toast_timer.isActive():
            self._status_label.setText(text)

    def show_toast(self, text: str, duration_ms: int = 2600) -> None:
        self._status_label.setText(text)
        self._toast_timer.start(duration_ms)

    def _restore_status_text(self) -> None:
        self._status_label.setText(self._persistent_status)

    def set_running_state(self, running: bool) -> None:
        self._running = running
        self._btn_run.setText("暂停" if running else "开始")

    def set_click_through(self, locked: bool) -> None:
        self._locked = locked
        self._set_toolbar_controls_visible(not locked and self._hovered)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, locked)

        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            if locked:
                ex_style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
            else:
                ex_style &= ~WS_EX_TRANSPARENT
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex_style)
            user32.SetWindowPos(
                hwnd,
                0,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED,
            )
        except Exception as exc:
            logger.warning("Win32 click-through toggle failed: %s", exc)

        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        alpha = int(max(0.15, min(0.98, self._config.opacity)) * 255)
        bg = QColor(12, 16, 24, alpha)
        path = QPainterPath()
        path.addRoundedRect(1, 1, self.width() - 2, self.height() - 2, 12, 12)
        painter.fillPath(path, bg)

        if not self._locked:
            border_alpha = 110 if self._hovered else 35
            painter.setPen(QPen(QColor(148, 163, 184, border_alpha), 1.0))
            painter.drawPath(path)

    def enterEvent(self, event) -> None:
        self._hovered = True
        if not self._locked:
            self._set_toolbar_controls_visible(True)
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        if not self._locked:
            self._set_toolbar_controls_visible(False)
        self.unsetCursor()
        self.update()
        super().leaveEvent(event)

    def _hit_edge(self, x: int) -> Optional[str]:
        if x <= EDGE_MARGIN:
            return "left"
        if x >= self.width() - EDGE_MARGIN:
            return "right"
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._locked or event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position().toPoint()
        edge = self._hit_edge(pos.x())
        if edge:
            self._resize_edge = edge
            self._resize_start_x = int(event.globalPosition().x())
            self._resize_start_geo = self.geometry()
        else:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._locked:
            return
        if self._resize_edge and self._resize_start_geo is not None:
            dx = int(event.globalPosition().x()) - self._resize_start_x
            geo = self._resize_start_geo
            if self._resize_edge == "right":
                new_w = max(self.minimumWidth(), min(self.maximumWidth(), geo.width() + dx))
                self.setGeometry(geo.x(), geo.y(), new_w, geo.height())
            else:
                new_w = max(self.minimumWidth(), min(self.maximumWidth(), geo.width() - dx))
                new_x = geo.x() + (geo.width() - new_w)
                self.setGeometry(new_x, geo.y(), new_w, geo.height())
            self._render_all_text()
            event.accept()
            return

        if self._drag_pos is not None:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return

        edge = self._hit_edge(int(event.position().x()))
        if edge:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        changed = self._drag_pos is not None or self._resize_edge is not None
        self._drag_pos = None
        self._resize_edge = None
        self._resize_start_geo = None
        if changed:
            self.geometry_changed.emit(self.x(), self.y(), self.width())
        event.accept()
