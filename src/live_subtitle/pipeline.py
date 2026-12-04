"""Multi-threaded real-time subtitle pipeline: Audio -> VAD -> ASR -> Translation -> UI."""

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
    ) -> None:
        self._asr = asr_engine
        self._translator = translator
        self._vad = vad_segmenter
        self._on_subtitle = on_subtitle
        self._on_status = on_status
        self._filter = hallucination_filter or HallucinationFilter()

        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=120)
        self._final_jobs: queue.Queue[_TranscriptJob] = queue.Queue(maxsize=32)
        self._latest_interim_lock = threading.Lock()
        self._latest_interim: Optional[_TranscriptJob] = None
        self._translate_wakeup = threading.Event()

        self._stop_event = threading.Event()
        self._paused = threading.Event()
        self._asr_thread: Optional[threading.Thread] = None
        self._tr_thread: Optional[threading.Thread] = None

        self._context_history: deque[ContextPair] = deque(maxlen=2)
        self._last_asr_prompt = ""
        self._last_interim_text = ""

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
            # Drop oldest frame to prevent unbounded latency buildup
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(chunk)
            except queue.Full:
                pass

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

        if not seg.is_final:
            if cleaned == self._last_interim_text:
                return
            self._last_interim_text = cleaned
            with self._latest_interim_lock:
                self._latest_interim = _TranscriptJob(
                    utterance_id=seg.utterance_id,
                    english=cleaned,
                    is_final=False,
                    asr_ms=res.latency_ms,
                )
            self._translate_wakeup.set()
        else:
            self._last_interim_text = ""
            self._last_asr_prompt = cleaned[-120:]
            with self._latest_interim_lock:
                # Clear stale interim for this utterance once finalized
                if (
                    self._latest_interim is not None
                    and self._latest_interim.utterance_id <= seg.utterance_id
                ):
                    self._latest_interim = None
            try:
                self._final_jobs.put_nowait(
                    _TranscriptJob(
                        utterance_id=seg.utterance_id,
                        english=cleaned,
                        is_final=True,
                        asr_ms=res.latency_ms,
                    )
                )
            except queue.Full:
                try:
                    self._final_jobs.get_nowait()
                except queue.Empty:
                    pass
                self._final_jobs.put_nowait(
                    _TranscriptJob(
                        utterance_id=seg.utterance_id,
                        english=cleaned,
                        is_final=True,
                        asr_ms=res.latency_ms,
                    )
                )
            self._translate_wakeup.set()

    def _next_translation_job(self) -> Optional[_TranscriptJob]:
        # Prioritize finalized sentences over interim drafts
        try:
            return self._final_jobs.get_nowait()
        except queue.Empty:
            pass
        with self._latest_interim_lock:
            job = self._latest_interim
            self._latest_interim = None
            return job

    def _translate_loop(self) -> None:
        while not self._stop_event.is_set():
            job = self._next_translation_job()
            if job is None:
                self._translate_wakeup.wait(timeout=0.1)
                self._translate_wakeup.clear()
                continue

            t0 = time.perf_counter()
            context = list(self._context_history)
            try:
                zh = self._translator.translate(
                    job.english,
                    context=context,
                    is_final=job.is_final,
                )
            except Exception as exc:
                logger.warning("Translation failed (%s); emitting English only.", exc)
                zh = ""

            tr_ms = (time.perf_counter() - t0) * 1000.0
            if job.is_final:
                self._context_history.append((job.english, zh))

            event = SubtitleEvent(
                utterance_id=job.utterance_id,
                english=job.english,
                chinese=zh,
                is_final=job.is_final,
                latency_ms=job.asr_ms + tr_ms,
            )
            try:
                self._on_subtitle(event)
            except Exception as exc:
                logger.exception("Subtitle callback error: %s", exc)
