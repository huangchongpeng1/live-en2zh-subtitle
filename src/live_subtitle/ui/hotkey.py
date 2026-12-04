"""Windows global hotkey manager using Win32 RegisterHotKey and Qt nativeEventFilter."""

from __future__ import annotations

import ctypes
import logging
from ctypes import wintypes
from typing import Callable

from PySide6.QtCore import QAbstractNativeEventFilter

logger = logging.getLogger(__name__)

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
VK_L = 0x4C


class MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


class WindowsGlobalHotkey(QAbstractNativeEventFilter):
    """Registers Ctrl+Shift+L globally on Windows to toggle subtitle click-through lock."""

    def __init__(self, callback: Callable[[], None], hotkey_id: int = 0x5A11) -> None:
        super().__init__()
        self._callback = callback
        self._hotkey_id = hotkey_id
        self._registered = False

    def register(self) -> bool:
        try:
            user32 = ctypes.windll.user32
            ok = user32.RegisterHotKey(
                None,
                self._hotkey_id,
                MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
                VK_L,
            )
            self._registered = bool(ok)
            if not self._registered:
                logger.warning("Failed to register global hotkey Ctrl+Shift+L (may be in use).")
            return self._registered
        except Exception as exc:
            logger.warning("Global hotkey registration error: %s", exc)
            return False

    def unregister(self) -> None:
        if self._registered:
            try:
                ctypes.windll.user32.UnregisterHotKey(None, self._hotkey_id)
            except Exception:
                pass
            self._registered = False

    def nativeEventFilter(self, eventType, message):
        if eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                msg = MSG.from_address(int(message))
                if msg.message == WM_HOTKEY and msg.wParam == self._hotkey_id:
                    self._callback()
                    return True, 0
            except Exception as exc:
                logger.debug("nativeEventFilter parse error: %s", exc)
        return False, 0
