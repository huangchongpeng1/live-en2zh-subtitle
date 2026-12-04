"""System tray icon and menu for controlling the floating subtitle window."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


def create_app_icon() -> QIcon:
    """Create a clean programmatic tray/window icon without external asset dependencies."""
    size = 64
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    painter.setBrush(QColor("#1E293B"))
    painter.setPen(QColor("#38BDF8"))
    painter.drawRoundedRect(3, 3, size - 6, size - 6, 14, 14)

    font = QFont("Microsoft YaHei UI", 30, QFont.Weight.Bold)
    painter.setFont(font)
    painter.setPen(QColor("#F8FAFC"))
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "译")
    painter.end()

    return QIcon(pixmap)


class SubtitleTrayIcon(QSystemTrayIcon):
    def __init__(
        self,
        *,
        on_toggle_visible: Callable[[], None],
        on_toggle_lock: Callable[[], None],
        on_toggle_running: Callable[[], None],
        on_set_display_mode: Callable[[str], None],
        on_open_settings: Callable[[], None],
        on_quit: Callable[[], None],
        parent=None,
    ) -> None:
        super().__init__(create_app_icon(), parent)
        self.setToolTip("实时英译中字幕 (Ctrl+Shift+L 锁定/解锁)")

        menu = QMenu()
        self._act_visible = QAction("显示/隐藏字幕窗", menu)
        self._act_visible.triggered.connect(on_toggle_visible)

        self._act_running = QAction("暂停监听", menu)
        self._act_running.triggered.connect(on_toggle_running)

        self._act_lock = QAction("锁定鼠标穿透 (Ctrl+Shift+L)", menu)
        self._act_lock.triggered.connect(on_toggle_lock)

        mode_group = QActionGroup(menu)
        mode_group.setExclusive(True)
        self._mode_actions: dict[str, QAction] = {}
        for key, title in (
            ("bilingual", "显示模式：双语"),
            ("en_only", "显示模式：仅英语"),
            ("zh_only", "显示模式：仅中文"),
        ):
            act = QAction(title, menu)
            act.setCheckable(True)
            act.triggered.connect(lambda _checked=False, m=key: on_set_display_mode(m))
            mode_group.addAction(act)
            self._mode_actions[key] = act

        self._act_settings = QAction("设置...", menu)
        self._act_settings.triggered.connect(on_open_settings)

        self._act_quit = QAction("退出", menu)
        self._act_quit.triggered.connect(on_quit)

        menu.addAction(self._act_visible)
        menu.addAction(self._act_running)
        menu.addAction(self._act_lock)
        menu.addSeparator()
        for act in self._mode_actions.values():
            menu.addAction(act)
        menu.addSeparator()
        menu.addAction(self._act_settings)
        menu.addSeparator()
        menu.addAction(self._act_quit)

        self.setContextMenu(menu)
        self.activated.connect(self._on_activated)
        self._on_toggle_visible = on_toggle_visible

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._on_toggle_visible()

    def update_state(self, *, running: bool, locked: bool, display_mode: str) -> None:
        self._act_running.setText("暂停监听" if running else "开始监听")
        self._act_lock.setText(
            "解锁字幕窗口 (Ctrl+Shift+L)" if locked else "锁定鼠标穿透 (Ctrl+Shift+L)"
        )
        for key, act in self._mode_actions.items():
            act.setChecked(key == display_mode)
