"""Frameless translucent always-on-top subtitle overlay with Win32 click-through lock."""

from __future__ import annotations

import ctypes
import logging
from typing import Optional

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen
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

logger = logging.getLogger(__name__)

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOZORDER = 0x0004
SWP_FRAMECHANGED = 0x0020

EDGE_MARGIN = 10


def _make_shadow(blur: float = 10.0, offset_y: float = 1.5) -> QGraphicsDropShadowEffect:
    effect = QGraphicsDropShadowEffect()
    effect.setBlurRadius(blur)
    effect.setColor(QColor(0, 0, 0, 210))
    effect.setOffset(0.0, offset_y)
    return effect


class SubtitleOverlay(QWidget):
    toggle_running_requested = Signal()
    toggle_bilingual_requested = Signal()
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

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setMinimumWidth(420)
        self.setMaximumWidth(1600)

        self._build_ui()
        self.apply_config(config)
        self._restore_position(config)

        # Auto-hide status hint after short feedback
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._restore_status_text)
        self._persistent_status = "就绪"

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 10, 18, 14)
        root.setSpacing(6)

        # Top hover control bar
        self._toolbar = QWidget(self)
        self._toolbar.setObjectName("toolbar")
        bar_layout = QHBoxLayout(self._toolbar)
        bar_layout.setContentsMargins(0, 0, 0, 2)
        bar_layout.setSpacing(6)

        self._status_label = QLabel("● 初始化中...", self._toolbar)
        self._status_label.setStyleSheet(
            "color: #94A3B8; font-size: 11px; font-family: 'Microsoft YaHei UI';"
        )
        bar_layout.addWidget(self._status_label)
        bar_layout.addStretch(1)

        btn_style = (
            "QPushButton {"
            "  background-color: rgba(30, 41, 59, 200);"
            "  color: #E2E8F0;"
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

        self._btn_run = QPushButton("暂停", self._toolbar)
        self._btn_run.setStyleSheet(btn_style)
        self._btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_run.clicked.connect(self.toggle_running_requested.emit)

        self._btn_bilingual = QPushButton("双语", self._toolbar)
        self._btn_bilingual.setStyleSheet(btn_style)
        self._btn_bilingual.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_bilingual.clicked.connect(self.toggle_bilingual_requested.emit)

        self._btn_lock = QPushButton("锁定穿透", self._toolbar)
        self._btn_lock.setToolTip("锁定后鼠标点击穿透到下方视频，按 Ctrl+Shift+L 或右键托盘解锁")
        self._btn_lock.setStyleSheet(btn_style)
        self._btn_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_lock.clicked.connect(self.toggle_lock_requested.emit)

        self._btn_settings = QPushButton("设置", self._toolbar)
        self._btn_settings.setStyleSheet(btn_style)
        self._btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_settings.clicked.connect(self.open_settings_requested.emit)

        self._btn_close = QPushButton("×", self._toolbar)
        self._btn_close.setToolTip("退出软件")
        self._btn_close.setFixedWidth(24)
        self._btn_close.setStyleSheet(
            btn_style
            + "QPushButton:hover { background-color: rgba(239, 68, 68, 180); border-color: #EF4444; }"
        )
        self._btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_close.clicked.connect(self.quit_requested.emit)

        for b in (
            self._btn_run,
            self._btn_bilingual,
            self._btn_lock,
            self._btn_settings,
            self._btn_close,
        ):
            bar_layout.addWidget(b)

        root.addWidget(self._toolbar)

        # English source line
        self._en_label = QLabel("", self)
        self._en_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._en_label.setWordWrap(True)
        self._en_label.setTextFormat(Qt.TextFormat.PlainText)
        self._en_label.setGraphicsEffect(_make_shadow(blur=8.0, offset_y=1.0))
        root.addWidget(self._en_label)

        # Chinese translated line
        self._zh_label = QLabel("播放英文视频即可自动出中文字幕（悬停可拖动或设置）", self)
        self._zh_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._zh_label.setWordWrap(True)
        self._zh_label.setTextFormat(Qt.TextFormat.PlainText)
        self._zh_label.setGraphicsEffect(_make_shadow(blur=12.0, offset_y=1.5))
        root.addWidget(self._zh_label)

        self._toolbar.setVisible(True)

    def apply_config(self, config: AppConfig) -> None:
        self._config = config
        self.resize(config.window_width, self.height())

        en_font = QFont("Segoe UI", config.en_font_size)
        self._en_label.setFont(en_font)
        self._en_label.setStyleSheet("color: #CBD5E1;")
        self._en_label.setVisible(config.bilingual and bool(self._en_label.text()))

        zh_font = QFont("Microsoft YaHei UI", config.zh_font_size, QFont.Weight.DemiBold)
        self._zh_label.setFont(zh_font)
        self._zh_label.setStyleSheet("color: #FFFFFF;")

        self._btn_bilingual.setText("双语" if config.bilingual else "仅中文")
        self._adjust_height()
        self.update()

    def _restore_position(self, config: AppConfig) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            default_x = geo.x() + (geo.width() - config.window_width) // 2
            default_y = geo.y() + geo.height() - 165
        else:
            default_x, default_y = 240, 760

        x = config.window_x if config.window_x is not None else default_x
        y = config.window_y if config.window_y is not None else default_y
        self.move(x, y)
        self.resize(config.window_width, max(96, self.sizeHint().height()))

    def _adjust_height(self) -> None:
        self.layout().activate()
        hint_h = self.sizeHint().height()
        target_h = max(88, min(320, hint_h))
        if abs(self.height() - target_h) > 4:
            # Keep bottom anchor steady so subtitle grows upward instead of falling off-screen
            bottom = self.y() + self.height()
            new_y = max(0, bottom - target_h)
            self.setGeometry(self.x(), new_y, self.width(), target_h)

    def set_subtitle(self, english: str, chinese: str, *, is_final: bool) -> None:
        self._en_label.setText(english)
        self._en_label.setVisible(self._config.bilingual and bool(english))

        display_zh = chinese if chinese else english
        self._zh_label.setText(display_zh)

        if is_final:
            self._en_label.setStyleSheet("color: #CBD5E1;")
            self._zh_label.setStyleSheet("color: #FFFFFF;")
        else:
            self._en_label.setStyleSheet("color: #94A3B8; font-style: italic;")
            self._zh_label.setStyleSheet("color: #E2E8F0;")

        self._adjust_height()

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
        self._toolbar.setVisible(not locked and self._hovered)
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

        self._adjust_height()
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        alpha = int(max(0.15, min(0.98, self._config.opacity)) * 255)
        bg = QColor(15, 23, 42, alpha)
        path = QPainterPath()
        path.addRoundedRect(1, 1, self.width() - 2, self.height() - 2, 14, 14)
        painter.fillPath(path, bg)

        if not self._locked:
            border_alpha = 110 if self._hovered else 45
            painter.setPen(QPen(QColor(148, 163, 184, border_alpha), 1.0))
            painter.drawPath(path)

    def enterEvent(self, event) -> None:
        self._hovered = True
        if not self._locked:
            self._toolbar.setVisible(True)
            self._adjust_height()
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        if not self._locked:
            self._toolbar.setVisible(False)
            self._adjust_height()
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
            self._adjust_height()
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
