"""Silero neural VAD & adaptive two-stage (interim + final) speech segmenter."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SpeechSegment:
    utterance_id: int
    audio: np.ndarray
    is_final: bool


class SileroSpeechDetector:
    """Stateful streaming Silero VAD (512-sample windows at 16kHz) using faster-whisper's bundled ONNX."""

    WINDOW_SAMPLES = 512
    CONTEXT_SAMPLES = 64

    def __init__(self) -> None:
        from faster_whisper.vad import get_vad_model

        self._session = get_vad_model().session
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT_SAMPLES, dtype=np.float32)
        self._carry = np.zeros(0, dtype=np.float32)

    def speech_probability(self, chunk: np.ndarray) -> float:
        if len(chunk) == 0:
            return 0.0

        # Gentle boost for low-volume Windows playback without amplifying near-zero noise
        audio = chunk.astype(np.float32, copy=False)
        peak = float(np.max(np.abs(audio)))
        if 0.002 < peak < 0.15:
            gain = min(8.0, 0.25 / peak)
            audio = np.clip(audio * gain, -1.0, 1.0)

        data = np.concatenate([self._carry, audio]) if len(self._carry) > 0 else audio
        max_prob = 0.0
        offset = 0
        win = self.WINDOW_SAMPLES

        while offset + win <= len(data):
            frame = data[offset : offset + win]
            inp = np.concatenate([self._context, frame]).reshape(1, -1)
            out, self._h, self._c = self._session.run(
                None,
                {"input": inp, "h": self._h, "c": self._c},
            )
            self._context = frame[-self.CONTEXT_SAMPLES :].copy()
            prob = float(out.flat[0])
            if prob > max_prob:
                max_prob = prob
            offset += win

        self._carry = data[offset:].copy() if offset < len(data) else np.zeros(0, dtype=np.float32)
        return max_prob


class VADSegmenter:
    """Segments a 16kHz mono float32 stream into interim previews and finalized utterances."""

    def __init__(
        self,
        sample_rate: int = 16000,
        speech_threshold: float = 0.012,
        silero_threshold: float = 0.42,
        interim_interval_sec: float = 0.45,
        silence_duration_sec: float = 0.48,
        min_speech_sec: float = 0.35,
        soft_split_sec: float = 4.2,
        soft_silence_sec: float = 0.16,
        max_segment_sec: float = 7.0,
        pre_roll_sec: float = 0.30,
        use_silero: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.speech_threshold = speech_threshold
        self.silero_threshold = silero_threshold
        self.interim_interval_samples = int(interim_interval_sec * sample_rate)
        self.silence_duration_samples = int(silence_duration_sec * sample_rate)
        self.min_speech_samples = int(min_speech_sec * sample_rate)
        self.soft_split_samples = int(soft_split_sec * sample_rate)
        self.soft_silence_samples = int(soft_silence_sec * sample_rate)
        self.max_segment_samples = int(max_segment_sec * sample_rate)
        self.pre_roll_max_samples = int(pre_roll_sec * sample_rate)

        self._silero: Optional[SileroSpeechDetector] = None
        if use_silero:
            try:
                self._silero = SileroSpeechDetector()
            except Exception as exc:
                logger.warning("Silero VAD unavailable (%s); falling back to RMS VAD.", exc)

        self._noise_floor = 0.002
        self._in_speech = False
        self._utterance_id = 0
        self._pre_roll: deque[np.ndarray] = deque()
        self._pre_roll_samples = 0

        self._chunks: list[np.ndarray] = []
        self._total_samples = 0
        self._voiced_samples = 0
        self._trailing_silence_samples = 0
        self._samples_since_interim = 0

    def reset(self) -> None:
        self._in_speech = False
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        self._chunks.clear()
        self._total_samples = 0
        self._voiced_samples = 0
        self._trailing_silence_samples = 0
        self._samples_since_interim = 0
        if self._silero is not None:
            self._silero.reset()

    def _is_speech_frame(self, chunk: np.ndarray) -> bool:
        if len(chunk) == 0:
            return False

        if self._silero is not None:
            # Skip ONNX inference on literal digital zero silence
            if float(np.max(np.abs(chunk))) < 1e-4:
                return False
            prob = self._silero.speech_probability(chunk)
            # Slight hysteresis: lower threshold while already inside speech to avoid chopping soft endings
            thresh = self.silero_threshold * 0.78 if self._in_speech else self.silero_threshold
            return prob >= thresh

        rms = float(np.sqrt(np.mean(chunk * chunk)))
        dynamic_thresh = max(self.speech_threshold, self._noise_floor * 2.8)
        if rms >= dynamic_thresh:
            return True
        if not self._in_speech:
            self._noise_floor = min(0.015, 0.92 * self._noise_floor + 0.08 * rms)
        return False

    def _push_pre_roll(self, chunk: np.ndarray) -> None:
        self._pre_roll.append(chunk)
        self._pre_roll_samples += len(chunk)
        while self._pre_roll_samples > self.pre_roll_max_samples and len(self._pre_roll) > 1:
            removed = self._pre_roll.popleft()
            self._pre_roll_samples -= len(removed)

    def _start_utterance(self, first_chunk: np.ndarray) -> None:
        self._utterance_id += 1
        self._in_speech = True
        self._chunks = list(self._pre_roll)
        self._total_samples = self._pre_roll_samples
        self._pre_roll.clear()
        self._pre_roll_samples = 0

        self._chunks.append(first_chunk)
        self._total_samples += len(first_chunk)
        self._voiced_samples = len(first_chunk)
        self._trailing_silence_samples = 0
        self._samples_since_interim = len(first_chunk)

    def _finalize_current(self) -> SpeechSegment | None:
        segment: SpeechSegment | None = None
        if self._voiced_samples >= self.min_speech_samples and self._chunks:
            audio = np.concatenate(self._chunks).astype(np.float32, copy=False)
            segment = SpeechSegment(
                utterance_id=self._utterance_id,
                audio=audio,
                is_final=True,
            )
        self._in_speech = False
        self._chunks.clear()
        self._total_samples = 0
        self._voiced_samples = 0
        self._trailing_silence_samples = 0
        self._samples_since_interim = 0
        return segment

    def process(self, chunk: np.ndarray) -> list[SpeechSegment]:
        if len(chunk) == 0:
            return []

        events: list[SpeechSegment] = []
        is_speech = self._is_speech_frame(chunk)

        if not self._in_speech:
            if is_speech:
                self._start_utterance(chunk)
            else:
                self._push_pre_roll(chunk)
            return events

        self._chunks.append(chunk)
        self._total_samples += len(chunk)
        self._samples_since_interim += len(chunk)

        if is_speech:
            self._voiced_samples += len(chunk)
            self._trailing_silence_samples = 0
        else:
            self._trailing_silence_samples += len(chunk)

        # Case 1: Speaker paused long enough -> finalize utterance
        if self._trailing_silence_samples >= self.silence_duration_samples:
            seg = self._finalize_current()
            if seg is not None:
                events.append(seg)
            return events

        # Case 2: Long continuous monologue -> split cleanly on the first brief breath pause
        if (
            self._total_samples >= self.soft_split_samples
            and self._trailing_silence_samples >= self.soft_silence_samples
        ):
            seg = self._finalize_current()
            if seg is not None:
                events.append(seg)
            return events

        # Case 3: Hard max duration reached -> force finalize
        if self._total_samples >= self.max_segment_samples:
            seg = self._finalize_current()
            if seg is not None:
                events.append(seg)
            return events

        # Case 4: Periodic interim preview while speech continues
        if (
            self._voiced_samples >= self.min_speech_samples
            and self._samples_since_interim >= self.interim_interval_samples
        ):
            audio = np.concatenate(self._chunks).astype(np.float32, copy=False)
            events.append(
                SpeechSegment(
                    utterance_id=self._utterance_id,
                    audio=audio,
                    is_final=False,
                )
            )
            self._samples_since_interim = 0

        return events
