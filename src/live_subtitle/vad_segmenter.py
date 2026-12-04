"""Adaptive energy VAD & two-stage (interim + final) speech segmenter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class SpeechSegment:
    utterance_id: int
    audio: np.ndarray
    is_final: bool


class VADSegmenter:
    """Segments a 16kHz mono float32 stream into interim previews and finalized utterances."""

    def __init__(
        self,
        sample_rate: int = 16000,
        speech_threshold: float = 0.012,
        interim_interval_sec: float = 1.2,
        silence_duration_sec: float = 0.45,
        min_speech_sec: float = 0.35,
        max_segment_sec: float = 6.5,
        pre_roll_sec: float = 0.25,
    ) -> None:
        self.sample_rate = sample_rate
        self.speech_threshold = speech_threshold
        self.interim_interval_samples = int(interim_interval_sec * sample_rate)
        self.silence_duration_samples = int(silence_duration_sec * sample_rate)
        self.min_speech_samples = int(min_speech_sec * sample_rate)
        self.max_segment_samples = int(max_segment_sec * sample_rate)
        self.pre_roll_max_samples = int(pre_roll_sec * sample_rate)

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

    def _is_speech_frame(self, chunk: np.ndarray) -> bool:
        if len(chunk) == 0:
            return False
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        dynamic_thresh = max(self.speech_threshold, self._noise_floor * 2.8)
        if rms >= dynamic_thresh:
            return True
        if not self._in_speech:
            # Gently track ambient background level when idle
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

        # Currently inside an active speech utterance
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

        # Case 2: Continuous speech exceeded max duration -> force split
        if self._total_samples >= self.max_segment_samples:
            seg = self._finalize_current()
            if seg is not None:
                events.append(seg)
            return events

        # Case 3: Periodic interim preview while speech continues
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
