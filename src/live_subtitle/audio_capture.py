"""Windows WASAPI Loopback system audio capture with anti-aliased 16kHz mono resampling."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import av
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


class StreamResampler:
    """Stateful studio-grade anti-aliased resampler (FFmpeg libswresample) to 16kHz mono float32."""

    def __init__(
        self,
        channels: int,
        src_rate: int,
        dst_rate: int = TARGET_SAMPLE_RATE,
    ) -> None:
        self.channels = max(1, channels)
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._resampler: Optional[av.AudioResampler] = (
            av.AudioResampler(format="flt", layout="mono", rate=dst_rate)
            if src_rate != dst_rate
            else None
        )

    def _bytes_to_mono_float32(self, pcm_bytes: bytes) -> np.ndarray:
        if not pcm_bytes:
            return np.zeros(0, dtype=np.float32)
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if self.channels > 1:
            usable = (len(samples) // self.channels) * self.channels
            if usable == 0:
                return np.zeros(0, dtype=np.float32)
            samples = samples[:usable].reshape(-1, self.channels).mean(axis=1)
        return np.ascontiguousarray(samples, dtype=np.float32)

    def process(self, pcm_bytes: bytes) -> np.ndarray:
        mono = self._bytes_to_mono_float32(pcm_bytes)
        if len(mono) == 0:
            return mono
        if self._resampler is None:
            return mono

        frame = av.AudioFrame.from_ndarray(mono.reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = self.src_rate
        out_frames = self._resampler.resample(frame)
        if not out_frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate([f.to_ndarray().reshape(-1) for f in out_frames]).astype(
            np.float32, copy=False
        )

    def flush(self) -> np.ndarray:
        if self._resampler is None:
            return np.zeros(0, dtype=np.float32)
        out_frames = self._resampler.resample(None)
        if not out_frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate([f.to_ndarray().reshape(-1) for f in out_frames]).astype(
            np.float32, copy=False
        )


def resample_to_16k_mono(
    pcm_bytes: bytes,
    channels: int,
    src_rate: int,
    dst_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """One-shot anti-aliased conversion from interleaved int16 PCM bytes to 16kHz mono float32."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    resampler = StreamResampler(channels=channels, src_rate=src_rate, dst_rate=dst_rate)
    body = resampler.process(pcm_bytes)
    tail = resampler.flush()
    if len(tail) > 0:
        return np.concatenate([body, tail]).astype(np.float32, copy=False)
    return body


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

    devices.sort(key=lambda d: (not d.is_default, d.name.lower()))
    return devices


class WasapiLoopbackCapture:
    """Non-blocking WASAPI Loopback audio capture with anti-aliased resampling & silence heartbeat."""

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
        self._resampler: Optional[StreamResampler] = None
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
        self._resampler = StreamResampler(
            channels=channels,
            src_rate=src_rate,
            dst_rate=TARGET_SAMPLE_RATE,
        )

        def _callback(in_data, frame_count, time_info, status):
            if not self._running.is_set():
                return (None, pyaudio.paComplete)
            try:
                assert self._resampler is not None
                mono_16k = self._resampler.process(in_data)
                self._last_audio_time = time.monotonic()
                if len(mono_16k) > 0:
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
        self._resampler = None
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
