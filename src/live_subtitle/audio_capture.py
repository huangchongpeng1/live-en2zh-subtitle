"""Windows WASAPI Loopback system audio capture with 16kHz mono resampling."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
CHUNK_DURATION_SEC = 0.1  # 100ms chunks -> 1600 samples at 16kHz
CHUNK_SAMPLES = int(TARGET_SAMPLE_RATE * CHUNK_DURATION_SEC)


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    channels: int
    sample_rate: int
    is_default: bool = False


def resample_to_16k_mono(
    pcm_bytes: bytes,
    channels: int,
    src_rate: int,
    dst_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Convert interleaved int16 PCM bytes into 16kHz mono float32 in [-1.0, 1.0]."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)

    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        usable = (len(samples) // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)

    if src_rate == dst_rate or len(samples) == 0:
        return samples.astype(np.float32, copy=False)

    dst_len = max(1, int(round(len(samples) * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def list_loopback_devices() -> list[AudioDeviceInfo]:
    """Enumerate Windows WASAPI loopback playback devices."""
    import pyaudiowpatch as pyaudio

    devices: list[AudioDeviceInfo] = []
    pa = pyaudio.PyAudio()
    try:
        wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        default_name = default_speakers["name"]

        for loopback in pa.get_loopback_device_info_generator():
            name = str(loopback["name"])
            is_default = default_name in name
            devices.append(
                AudioDeviceInfo(
                    index=int(loopback["index"]),
                    name=name,
                    channels=max(1, int(loopback["maxInputChannels"])),
                    sample_rate=int(round(float(loopback["defaultSampleRate"]))),
                    is_default=is_default,
                )
            )
    finally:
        pa.terminate()

    # Put default device first for convenience
    devices.sort(key=lambda d: (not d.is_default, d.name.lower()))
    return devices


class WasapiLoopbackCapture:
    """Non-blocking WASAPI Loopback audio capture with silence heartbeat.

    Windows WASAPI loopback stops delivering audio callbacks when playback pauses.
    A lightweight watchdog thread injects 100ms silence frames whenever loopback goes
    quiet so downstream VAD immediately detects pauses and finalizes the last sentence.
    """

    def __init__(
        self,
        on_chunk: Callable[[np.ndarray], None],
        on_error: Optional[Callable[[str], None]] = None,
        device_index: Optional[int] = None,
    ) -> None:
        self._on_chunk = on_chunk
        self._on_error = on_error
        self._device_index = device_index

        self._pa = None
        self._stream = None
        self._running = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._last_audio_time = 0.0
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_lock = threading.Lock()
        self._active_device: Optional[AudioDeviceInfo] = None

    @property
    def active_device(self) -> Optional[AudioDeviceInfo]:
        return self._active_device

    def start(self) -> AudioDeviceInfo:
        import pyaudiowpatch as pyaudio

        if self._running.is_set():
            assert self._active_device is not None
            return self._active_device

        devices = list_loopback_devices()
        if not devices:
            raise RuntimeError("未检测到可用的 Windows WASAPI 音频输出设备。")

        target: Optional[AudioDeviceInfo] = None
        if self._device_index is not None:
            for d in devices:
                if d.index == self._device_index:
                    target = d
                    break
        if target is None:
            target = devices[0]

        self._pa = pyaudio.PyAudio()
        channels = target.channels
        src_rate = target.sample_rate
        frames_per_buffer = max(256, int(src_rate * CHUNK_DURATION_SEC))

        def _callback(in_data, frame_count, time_info, status):
            if not self._running.is_set():
                return (None, pyaudio.paComplete)
            try:
                mono_16k = resample_to_16k_mono(in_data, channels, src_rate, TARGET_SAMPLE_RATE)
                self._last_audio_time = time.monotonic()
                self._emit_resampled(mono_16k)
            except Exception as exc:
                logger.exception("Audio callback error: %s", exc)
            return (None, pyaudio.paContinue)

        self._running.set()
        self._last_audio_time = time.monotonic()
        self._active_device = target
        try:
            self._stream = self._pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=src_rate,
                frames_per_buffer=frames_per_buffer,
                input=True,
                input_device_index=target.index,
                stream_callback=_callback,
            )
            self._stream.start_stream()
        except Exception as exc:
            self._running.clear()
            self._cleanup_pa()
            raise RuntimeError(f"无法打开音频设备「{target.name}」: {exc}") from exc

        self._watchdog_thread = threading.Thread(
            target=self._silence_watchdog,
            name="wasapi-silence-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()
        logger.info("WASAPI loopback started on: %s (%dHz, %dch)", target.name, src_rate, channels)
        return target

    def _emit_resampled(self, chunk: np.ndarray) -> None:
        with self._buf_lock:
            if len(self._buf) > 0:
                data = np.concatenate([self._buf, chunk])
            else:
                data = chunk
            offset = 0
            while offset + CHUNK_SAMPLES <= len(data):
                frame = data[offset : offset + CHUNK_SAMPLES]
                self._on_chunk(frame)
                offset += CHUNK_SAMPLES
            self._buf = data[offset:].copy() if offset < len(data) else np.zeros(0, dtype=np.float32)

    def _silence_watchdog(self) -> None:
        silence_frame = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        while self._running.is_set():
            time.sleep(CHUNK_DURATION_SEC)
            if not self._running.is_set():
                break
            try:
                if self._stream is not None and not self._stream.is_active():
                    if self._on_error:
                        self._on_error("音频流已中断，可能更换了耳机/扬声器，请在设置中重新选择设备。")
                    break
            except Exception:
                pass
            if time.monotonic() - self._last_audio_time > 0.18:
                self._on_chunk(silence_frame)

    def stop(self) -> None:
        self._running.clear()
        if self._watchdog_thread and self._watchdog_thread.is_alive():
            self._watchdog_thread.join(timeout=0.5)
        self._watchdog_thread = None
        self._cleanup_pa()
        with self._buf_lock:
            self._buf = np.zeros(0, dtype=np.float32)

    def _cleanup_pa(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop_stream()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
