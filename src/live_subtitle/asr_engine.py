"""Local Faster-Whisper ASR engine with CUDA DLL registration, auto-gain, and hallucination filtering."""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol

import numpy as np

logger = logging.getLogger(__name__)


def register_cuda_dlls() -> None:
    """Register pip-installed NVIDIA cuBLAS / cuDNN DLL folders on Windows."""
    venv_nvidia = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "nvidia"
    if not venv_nvidia.exists():
        return
    for sub in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
        bin_dir = venv_nvidia / sub / "bin"
        if bin_dir.exists():
            bin_str = str(bin_dir)
            if bin_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(bin_str)
                except OSError:
                    pass


def normalize_speech_gain(audio: np.ndarray, target_peak: float = 0.85, max_gain: float = 12.0) -> np.ndarray:
    """Boost quiet Windows loopback audio to Whisper's sweet spot without clipping or amplifying dead silence."""
    if len(audio) == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 0.004 or peak >= 0.75:
        return audio
    gain = min(max_gain, target_peak / peak)
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32, copy=False)


@dataclass
class TranscriptResult:
    text: str
    no_speech_prob: float = 0.0
    latency_ms: float = 0.0


class ASREngine(Protocol):
    def transcribe(
        self,
        audio: np.ndarray,
        *,
        is_final: bool,
        context_prompt: str = "",
    ) -> TranscriptResult: ...


class HallucinationFilter:
    """Filters common Whisper silence artifacts, low-confidence noise, and repetition loops."""

    _EXACT_HALLUCINATIONS = {
        "thank you for watching",
        "thanks for watching",
        "thank you for watching my video",
        "thanks for watching my video",
        "please subscribe",
        "please subscribe to my channel",
        "subscribe to my channel",
        "like and subscribe",
        "subtitles by the amara org community",
        "subtitles by the amara.org community",
        "transcribed by https otter ai",
        "thank you",
        "thanks",
        "you",
        "bye",
        "bye bye",
        "music",
        "applause",
    }

    _SUBSTRING_HALLUCINATIONS = (
        "amara.org community",
        "subtitles by",
        "captioned by",
    )

    def __init__(self, no_speech_threshold: float = 0.65) -> None:
        self.no_speech_threshold = no_speech_threshold

    def clean(self, text: str, no_speech_prob: float = 0.0) -> str:
        if no_speech_prob > self.no_speech_threshold:
            return ""

        cleaned = re.sub(r"\s+", " ", text or "").strip()
        if not cleaned:
            return ""

        stripped_tags = re.sub(r"[\[\(][^\]\)]*[\]\)]", "", cleaned).strip()
        if not stripped_tags:
            return ""

        alnum = re.sub(r"[^a-zA-Z0-9\s]", " ", stripped_tags).lower()
        norm = re.sub(r"\s+", " ", alnum).strip()
        if not norm:
            return ""

        if norm in self._EXACT_HALLUCINATIONS:
            return ""

        lower_raw = stripped_tags.lower()
        for sub in self._SUBSTRING_HALLUCINATIONS:
            if sub in lower_raw:
                return ""

        words = norm.split()
        if len(words) >= 4:
            run = 1
            for i in range(1, len(words)):
                if words[i] == words[i - 1]:
                    run += 1
                    if run >= 4:
                        return ""
                else:
                    run = 1
            if len(words) >= 5:
                most_common_count = Counter(words).most_common(1)[0][1]
                if most_common_count / len(words) >= 0.7:
                    return ""

        return stripped_tags


class FasterWhisperEngine:
    """Wrapper around faster-whisper WhisperModel with auto CUDA/CPU fallback."""

    def __init__(
        self,
        model_name: str = "distil-large-v3",
        device: str = "auto",
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.model_name = model_name
        self.requested_device = device
        self._on_status = on_status
        self._model = None
        self.active_device = "cpu"
        self.active_compute_type = "int8"

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return

        register_cuda_dlls()
        import ctranslate2
        from faster_whisper import WhisperModel

        want_cuda = self.requested_device == "cuda" or (
            self.requested_device == "auto" and ctranslate2.get_cuda_device_count() > 0
        )

        if want_cuda:
            if self._on_status:
                self._on_status(f"⏳ 正在加载 {self.model_name} (GPU CUDA)...")
            try:
                self._model = WhisperModel(
                    self.model_name,
                    device="cuda",
                    compute_type="float16",
                )
                self.active_device = "cuda"
                self.active_compute_type = "float16"
                _segs, _ = self._model.transcribe(
                    np.zeros(16000, dtype=np.float32),
                    language="en",
                    beam_size=1,
                )
                list(_segs)
                logger.info("Loaded %s on CUDA float16", self.model_name)
                return
            except Exception as exc:
                logger.warning("CUDA load/warmup failed (%s); falling back to CPU int8", exc)
                self._model = None
                if self.requested_device == "cuda":
                    raise RuntimeError(f"GPU 模式初始化失败: {exc}") from exc

        if self._on_status:
            self._on_status(f"⏳ 正在加载 {self.model_name} (CPU int8)...")
        self._model = WhisperModel(
            self.model_name,
            device="cpu",
            compute_type="int8",
        )
        self.active_device = "cpu"
        self.active_compute_type = "int8"
        logger.info("Loaded %s on CPU int8", self.model_name)

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        is_final: bool,
        context_prompt: str = "",
    ) -> TranscriptResult:
        self.ensure_loaded()
        assert self._model is not None

        t0 = time.perf_counter()
        prepared = normalize_speech_gain(audio)
        beam_size = 5 if is_final else 1
        temperature = (0.0, 0.2, 0.4) if is_final else 0.0

        segments_iter, _info = self._model.transcribe(
            prepared,
            language="en",
            beam_size=beam_size,
            best_of=beam_size,
            temperature=temperature,
            vad_filter=False,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.2,
            initial_prompt=context_prompt or None,
        )
        segments = list(segments_iter)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not segments:
            return TranscriptResult(text="", no_speech_prob=1.0, latency_ms=elapsed_ms)

        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        avg_no_speech = float(np.mean([seg.no_speech_prob for seg in segments]))
        return TranscriptResult(text=text, no_speech_prob=avg_no_speech, latency_ms=elapsed_ms)
