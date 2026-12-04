"""Multi-threaded real-time subtitle pipeline:
Audio -> Silero VAD -> Faster-Whisper -> Monotonic Word Stabilizer (EN immediately) -> Calm Final Translation (ZH).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from live_subtitle.asr_engine import ASREngine, HallucinationFilter
from live_subtitle.stabilizer import TextStabilizer
from live_subtitle.translator import ContextPair, Translator
from live_subtitle.vad_segmenter import SpeechSegment, VADSegmenter

logger = logging.getLogger(__name__)


@dataclass
class SubtitleEvent:
    utterance_id: int
    english: str
    chinese: str
    is_final: bool
    latency_ms: float
    stage: str = "translated"  # "asr" (immediate streaming English) | "translated" (finalized Chinese)


@dataclass
class _TranscriptJob:
    utterance_id: int
    english: str
    is_final: bool
    asr_ms: float


class SubtitlePipeline:
    def __init__(
        self,
        *,
        asr_engine: ASREngine,
        translator: Translator,
        vad_segmenter: VADSegmenter,
        on_subtitle: Callable[[SubtitleEvent], None],
        on_status: Optional[Callable[[str], None]] = None,
        hallucination_filter: Optional[HallucinationFilter] = None,
        display_mode: str = "bilingual",
    ) -> None:
        self._asr = asr_engine
        self._translator = translator
        self._vad = vad_segmenter
        self._on_subtitle = on_subtitle
        self._on_status = on_status
        self._filter = hallucination_filter or HallucinationFilter()
        self._stabilizer = TextStabilizer()
        self._display_mode = display_mode

        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=120)
        self._final_jobs: queue.Queue[_TranscriptJob] = queue.Queue(maxsize=32)
        self._translate_wakeup = threading.Event()

        self._stop_event = threading.Event()
        self._paused = threading.Event()
        self._asr_thread: Optional[threading.Thread] = None
        self._tr_thread: Optional[threading.Thread] = None

        self._context_history: deque[ContextPair] = deque(maxlen=2)
        self._last_asr_prompt = ""
        self._last_emitted_en = ""

    def set_display_mode(self, mode: str) -> None:
        self._display_mode = mode

    def start_workers(self) -> None:
        self._stop_event.clear()
        self._asr_thread = threading.Thread(target=self._asr_loop, name="subtitle-asr", daemon=True)
        self._tr_thread = threading.Thread(
            target=self._translate_loop, name="subtitle-translate", daemon=True
        )
        self._asr_thread.start()
        self._tr_thread.start()

    def stop_workers(self) -> None:
        self._stop_event.set()
        self._translate_wakeup.set()
        for t in (self._asr_thread, self._tr_thread):
            if t is not None and t.is_alive():
                t.join(timeout=2.0)
        self._asr_thread = None
        self._tr_thread = None

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
            self._vad.reset()
            self._stabilizer.reset()
            self._last_emitted_en = ""
            while not self._audio_queue.empty():
                try:
                    self._audio_queue.get_nowait()
                except queue.Empty:
                    break
        else:
            self._paused.clear()

    def push_audio(self, chunk: np.ndarray) -> None:
        if self._paused.is_set() or self._stop_event.is_set():
            return
        try:
            self._audio_queue.put_nowait(chunk)
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(chunk)
            except queue.Full:
                pass

    def _emit_safe(self, event: SubtitleEvent) -> None:
        try:
            self._on_subtitle(event)
        except Exception as exc:
            logger.exception("Subtitle callback error: %s", exc)

    def _asr_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if self._paused.is_set():
                continue

            segments = self._vad.process(chunk)
            for seg in segments:
                if self._stop_event.is_set() or self._paused.is_set():
                    break
                self._handle_speech_segment(seg)

    def _handle_speech_segment(self, seg: SpeechSegment) -> None:
        try:
            res = self._asr.transcribe(
                seg.audio,
                is_final=seg.is_final,
                context_prompt=self._last_asr_prompt,
            )
        except Exception as exc:
            logger.exception("ASR inference failed: %s", exc)
            return

        cleaned = self._filter.clean(res.text, no_speech_prob=res.no_speech_prob)
        if not cleaned:
            return

        stabilized = self._stabilizer.update(seg.utterance_id, cleaned, is_final=seg.is_final)
        if not stabilized:
            return

        if not seg.is_final:
            if stabilized == self._last_emitted_en:
                return
            self._last_emitted_en = stabilized
        else:
            self._last_emitted_en = ""
            if res.no_speech_prob < 0.35:
                self._last_asr_prompt = stabilized[-120:]

        mode = self._display_mode

        # Step 1: Immediately emit monotonic stabilized English (word-by-word streaming)
        if mode in ("bilingual", "en_only"):
            self._emit_safe(
                SubtitleEvent(
                    utterance_id=seg.utterance_id,
                    english=stabilized,
                    chinese="",
                    is_final=seg.is_final,
                    latency_ms=res.latency_ms,
                    stage="asr",
                )
            )

        # In English-only mode, skip translation completely
        if mode == "en_only":
            return

        # Step 2: Translate finalized sentences calmly (eliminates mid-sentence Chinese scrambling/flicker)
        if not seg.is_final:
            return

        job = _TranscriptJob(
            utterance_id=seg.utterance_id,
            english=stabilized,
            is_final=True,
            asr_ms=res.latency_ms,
        )
        try:
            self._final_jobs.put_nowait(job)
        except queue.Full:
            try:
                self._final_jobs.get_nowait()
            except queue.Empty:
                pass
            self._final_jobs.put_nowait(job)
        self._translate_wakeup.set()

    def _translate_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._final_jobs.get_nowait()
            except queue.Empty:
                self._translate_wakeup.wait(timeout=0.1)
                self._translate_wakeup.clear()
                continue

            if self._display_mode == "en_only":
                continue

            t0 = time.perf_counter()
            context = list(self._context_history)
            try:
                zh = self._translator.translate(
                    job.english,
                    context=context,
                    is_final=True,
                )
            except Exception as exc:
                logger.warning("Translation failed (%s); emitting English only.", exc)
                zh = ""

            tr_ms = (time.perf_counter() - t0) * 1000.0
            self._context_history.append((job.english, zh))

            self._emit_safe(
                SubtitleEvent(
                    utterance_id=job.utterance_id,
                    english=job.english,
                    chinese=zh,
                    is_final=True,
                    latency_ms=job.asr_ms + tr_ms,
                    stage="translated",
                )
            )
