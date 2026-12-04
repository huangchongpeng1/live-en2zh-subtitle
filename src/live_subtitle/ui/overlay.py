"""Frameless translucent YouTube-style left-aligned subtitle overlay with 8-way resize & word-by-word reveal."""

from __future__ import annotations

import ctypes
import logging
from typing import Optional

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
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
    avail_w = max(200, width_hint)
    fm = QFontMetrics(label.font())
    flags = int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap)

    def _height_of(candidate: str) -> int:
        return fm.boundingRect(0, 0, avail_w, 10000, flags, candidate).height()

    if _height_of(text) <= max_height:
        return text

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
    geometry_changed = Signal(int, int, int, int)  # x, y, width, height
    font_size_changed = Signal(int, int)  # en_font_size, zh_font_size

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = config
        self._locked = False
        self._running = True
        self._hovered = False
        self._drag_pos: Optional[QPoint] = None
        self._resize_edges: str = ""
        self._resize_start_global: Optional[QPoint] = None
        self._resize_start_geo: Optional[QRect] = None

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
        self.setMinimumSize(360, 96)
        self.setMaximumSize(2200, 900)

        self._build_ui()
        self.apply_config(config, preserve_user_height=False)
        self._restore_position(config)

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._restore_status_text)
        self._persistent_status = "就绪"

    def _build_ui(self) -> None:
        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(18, 10, 18, 12)
        self._root.setSpacing(6)

        # Fixed-height top hover toolbar
        self._toolbar = QWidget(self)
        self._toolbar.setFixedHeight(26)
        self._toolbar.setMouseTracking(True)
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

        self._root.addWidget(self._toolbar, 0)

        expanding = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # Previous completed English sentence (smaller font, expands flexibly with window height)
        self._prev_en_label = QLabel("", self)
        self._prev_en_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        self._prev_en_label.setWordWrap(True)
        self._prev_en_label.setTextFormat(Qt.TextFormat.PlainText)
        self._prev_en_label.setSizePolicy(expanding)
        self._prev_en_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._prev_en_label.setGraphicsEffect(_make_shadow(blur=6.0, offset_y=1.0))
        self._root.addWidget(self._prev_en_label, 4)

        # Current English line
        self._en_label = QLabel("", self)
        self._en_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._en_label.setWordWrap(True)
        self._en_label.setTextFormat(Qt.TextFormat.PlainText)
        self._en_label.setSizePolicy(expanding)
        self._en_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._en_label.setGraphicsEffect(_make_shadow(blur=8.0, offset_y=1.2))
        self._root.addWidget(self._en_label, 5)

        # Chinese line
        self._zh_label = QLabel("播放英文视频即可实时出字幕（可拖动四边/四角缩放窗口，Ctrl+滚轮调字号）", self)
        self._zh_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._zh_label.setWordWrap(True)
        self._zh_label.setTextFormat(Qt.TextFormat.PlainText)
        self._zh_label.setSizePolicy(expanding)
        self._zh_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._zh_label.setGraphicsEffect(_make_shadow(blur=10.0, offset_y=1.2))
        self._root.addWidget(self._zh_label, 5)

        self._set_toolbar_controls_visible(True)

    def _set_toolbar_controls_visible(self, visible: bool) -> None:
        self._status_label.setVisible(visible)
        for btn in self._mode_buttons.values():
            btn.setVisible(visible)
        for btn in (self._btn_run, self._btn_lock, self._btn_settings, self._btn_close):
            btn.setVisible(visible)

    def _content_width(self) -> int:
        return max(240, self.width() - 38)

    def _recommended_height(self) -> int:
        prev_line_h = QFontMetrics(self._prev_en_label.font()).lineSpacing()
        en_line_h = QFontMetrics(self._en_label.font()).lineSpacing()
        zh_line_h = QFontMetrics(self._zh_label.font()).lineSpacing()

        mode = self._config.display_mode
        if mode == "bilingual":
            return 26 + 24 + 12 + int(en_line_h * 2.35) + int(zh_line_h * 2.35)
        if mode == "en_only":
            return 26 + 24 + 14 + int(prev_line_h * 2.25) + int(en_line_h * 2.35)
        return 26 + 24 + 8 + int(zh_line_h * 2.45)

    def _apply_mode_layout(self, preserve_user_height: bool = True) -> None:
        mode = self._config.display_mode
        if mode == "bilingual":
            self._prev_en_label.setVisible(False)
            self._en_label.setVisible(True)
            self._zh_label.setVisible(True)
            self._root.setStretchFactor(self._en_label, 1)
            self._root.setStretchFactor(self._zh_label, 1)
        elif mode == "en_only":
            self._prev_en_label.setVisible(True)
            self._en_label.setVisible(True)
            self._zh_label.setVisible(False)
            self._root.setStretchFactor(self._prev_en_label, 4)
            self._root.setStretchFactor(self._en_label, 5)
        else:  # zh_only
            self._prev_en_label.setVisible(False)
            self._en_label.setVisible(False)
            self._zh_label.setVisible(True)
            self._root.setStretchFactor(self._zh_label, 1)

        rec_h = self._recommended_height()
        if preserve_user_height and self._config.window_height is not None:
            target_h = max(self.minimumHeight(), min(self.maximumHeight(), self._config.window_height))
        else:
            target_h = max(self.minimumHeight(), min(self.maximumHeight(), rec_h))

        if self.height() != target_h:
            bottom = self.y() + self.height() if self.isVisible() else None
            self.resize(self.width(), target_h)
            if bottom is not None:
                self.move(self.x(), max(0, bottom - target_h))

        self._root.activate()

    def apply_config(self, config: AppConfig, *, preserve_user_height: bool = True) -> None:
        self._config = config
        self.resize(config.window_width, self.height())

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

        self._apply_mode_layout(preserve_user_height=preserve_user_height)
        self._render_all_text()

        if config.display_mode == "en_only" and not self._en_label.text():
            self._en_label.setText("Play an English video to see live subtitles...")

        self.update()

    def _restore_position(self, config: AppConfig) -> None:
        target_h = (
            max(self.minimumHeight(), min(self.maximumHeight(), config.window_height))
            if config.window_height is not None
            else self._recommended_height()
        )
        self.resize(config.window_width, target_h)

        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            default_x = geo.x() + (geo.width() - config.window_width) // 2
            default_y = geo.y() + geo.height() - target_h - 48
        else:
            default_x, default_y = 240, 720

        x = config.window_x if config.window_x is not None else default_x
        y = config.window_y if config.window_y is not None else default_y
        self.move(x, y)

    def handle_subtitle_event(self, event: SubtitleEvent) -> None:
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

    def _label_avail_height(self, label: QLabel) -> int:
        # Before first show(), label.height() may still be small; fall back to proportional window share
        h = label.height()
        if h >= 24:
            return h - 2
        usable = max(48, self.height() - 56)
        return usable // 2 if self._config.display_mode != "zh_only" else usable

    def _render_prev_english_text(self) -> None:
        fitted = _fit_tail_to_height(
            self._prev_en_label,
            self._prev_en_line,
            self._label_avail_height(self._prev_en_label),
            self._content_width(),
        )
        self._prev_en_label.setText(fitted)

    def _render_english_text(self) -> None:
        raw = " ".join(self._en_displayed_words)
        fitted = _fit_tail_to_height(
            self._en_label,
            raw,
            self._label_avail_height(self._en_label),
            self._content_width(),
        )
        self._en_label.setText(fitted)

    def _render_chinese_text(self) -> None:
        if not self._zh_text:
            return
        fitted = _fit_tail_to_height(
            self._zh_label,
            self._zh_text,
            self._label_avail_height(self._zh_label),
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

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._root.activate()
        self._render_all_text()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        alpha = int(max(0.15, min(0.98, self._config.opacity)) * 255)
        bg = QColor(12, 16, 24, alpha)
        path = QPainterPath()
        path.addRoundedRect(1, 1, self.width() - 2, self.height() - 2, 12, 12)
        painter.fillPath(path, bg)

        if not self._locked:
            border_alpha = 120 if self._hovered else 35
            painter.setPen(QPen(QColor(148, 163, 184, border_alpha), 1.0))
            painter.drawPath(path)

            # Subtle diagonal resize grip lines at bottom-right corner on hover
            if self._hovered:
                grip_pen = QPen(QColor(148, 163, 184, 160), 1.4)
                painter.setPen(grip_pen)
                w, h = self.width(), self.height()
                for offset in (6, 10, 14):
                    painter.drawLine(w - offset, h - 4, w - 4, h - offset)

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

    def _hit_edges(self, pos: QPoint) -> str:
        edges = ""
        if pos.y() <= EDGE_MARGIN:
            edges += "T"
        elif pos.y() >= self.height() - EDGE_MARGIN:
            edges += "B"
        if pos.x() <= EDGE_MARGIN:
            edges += "L"
        elif pos.x() >= self.width() - EDGE_MARGIN:
            edges += "R"
        return edges

    def _cursor_for_edges(self, edges: str) -> Qt.CursorShape:
        if edges in ("TL", "BR"):
            return Qt.CursorShape.SizeFDiagCursor
        if edges in ("TR", "BL"):
            return Qt.CursorShape.SizeBDiagCursor
        if edges in ("L", "R"):
            return Qt.CursorShape.SizeHorCursor
        if edges in ("T", "B"):
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.OpenHandCursor

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._locked or event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position().toPoint()
        edges = self._hit_edges(pos)
        if edges:
            self._resize_edges = edges
            self._resize_start_global = event.globalPosition().toPoint()
            self._resize_start_geo = self.geometry()
        else:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._locked:
            return
        if self._resize_edges and self._resize_start_geo is not None and self._resize_start_global is not None:
            delta = event.globalPosition().toPoint() - self._resize_start_global
            geo = self._resize_start_geo
            left, top, right, bottom = geo.left(), geo.top(), geo.right(), geo.bottom()
            min_w, max_w = self.minimumWidth(), self.maximumWidth()
            min_h, max_h = self.minimumHeight(), self.maximumHeight()

            if "R" in self._resize_edges:
                new_w = max(min_w, min(max_w, geo.width() + delta.x()))
                right = left + new_w - 1
            if "L" in self._resize_edges:
                new_w = max(min_w, min(max_w, geo.width() - delta.x()))
                left = right - new_w + 1
            if "B" in self._resize_edges:
                new_h = max(min_h, min(max_h, geo.height() + delta.y()))
                bottom = top + new_h - 1
            if "T" in self._resize_edges:
                new_h = max(min_h, min(max_h, geo.height() - delta.y()))
                top = bottom - new_h + 1

            self.setGeometry(QRect(QPoint(left, top), QPoint(right, bottom)))
            event.accept()
            return

        if self._drag_pos is not None:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return

        edges = self._hit_edges(event.position().toPoint())
        self.setCursor(self._cursor_for_edges(edges))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        changed = self._drag_pos is not None or bool(self._resize_edges)
        self._drag_pos = None
        self._resize_edges = ""
        self._resize_start_global = None
        self._resize_start_geo = None
        if changed:
            self.geometry_changed.emit(self.x(), self.y(), self.width(), self.height())
        event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._locked:
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            step = 1 if event.angleDelta().y() > 0 else -1
            new_zh = max(14, min(48, self._config.zh_font_size + step))
            new_en = new_zh if self._config.sync_font_size else max(14, min(48, self._config.en_font_size + step))
            if new_zh != self._config.zh_font_size or new_en != self._config.en_font_size:
                self.font_size_changed.emit(new_en, new_zh)
                self.show_toast(f"字号：{new_zh} pt", duration_ms=1200)
            event.accept()
            return
        super().wheelEvent(event)
