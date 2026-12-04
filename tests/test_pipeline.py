import time

import numpy as np

from live_subtitle.asr_engine import TranscriptResult
from live_subtitle.pipeline import SubtitleEvent, SubtitlePipeline
from live_subtitle.vad_segmenter import VADSegmenter


class FakeASR:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio: np.ndarray, *, is_final: bool, context_prompt: str = "") -> TranscriptResult:
        self.calls.append((len(audio), is_final, context_prompt))
        if is_final:
            return TranscriptResult(text="Hello from YouTube.", no_speech_prob=0.05, latency_ms=120.0)
        return TranscriptResult(text="Hello from", no_speech_prob=0.05, latency_ms=80.0)


class FakeTranslator:
    def __init__(self, delay_sec: float = 0.05):
        self.calls = 0
        self.delay_sec = delay_sec

    def translate(self, text: str, *, context=None, is_final: bool = True) -> str:
        self.calls += 1
        if self.delay_sec:
            time.sleep(self.delay_sec)
        return {"Hello from": "来自", "Hello from YouTube.": "来自 YouTube 的问候。"}.get(text, text)


def _tone(sec: float) -> np.ndarray:
    t = np.arange(int(sec * 16000), dtype=np.float32) / 16000.0
    return (0.25 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)


def _silence(sec: float) -> np.ndarray:
    return np.zeros(int(sec * 16000), dtype=np.float32)


def test_pipeline_emits_english_first_then_chinese_translation():
    events: list[SubtitleEvent] = []
    asr = FakeASR()
    translator = FakeTranslator(delay_sec=0.05)
    vad = VADSegmenter(
        sample_rate=16000,
        interim_interval_sec=0.8,
        silence_duration_sec=0.3,
        min_speech_sec=0.25,
        use_silero=False,
    )

    pipe = SubtitlePipeline(
        asr_engine=asr,
        translator=translator,
        vad_segmenter=vad,
        on_subtitle=events.append,
        display_mode="bilingual",
    )
    pipe.start_workers()
    try:
        audio = np.concatenate([_tone(1.4), _silence(0.5)])
        for i in range(0, len(audio), 1600):
            pipe.push_audio(audio[i : i + 1600])

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not any(
            e.is_final and e.stage == "translated" for e in events
        ):
            time.sleep(0.05)
    finally:
        pipe.stop_workers()

    # English ASR event must arrive BEFORE translated Chinese event
    asr_finals = [i for i, e in enumerate(events) if e.is_final and e.stage == "asr"]
    tr_finals = [i for i, e in enumerate(events) if e.is_final and e.stage == "translated"]
    assert len(asr_finals) == 1
    assert len(tr_finals) == 1
    assert asr_finals[0] < tr_finals[0]
    assert events[asr_finals[0]].english == "Hello from YouTube."
    assert events[asr_finals[0]].chinese == ""
    assert events[tr_finals[0]].chinese == "来自 YouTube 的问候。"


def test_pipeline_en_only_mode_skips_translator():
    events: list[SubtitleEvent] = []
    asr = FakeASR()
    translator = FakeTranslator(delay_sec=0.0)
    vad = VADSegmenter(
        sample_rate=16000,
        interim_interval_sec=0.8,
        silence_duration_sec=0.3,
        min_speech_sec=0.25,
        use_silero=False,
    )

    pipe = SubtitlePipeline(
        asr_engine=asr,
        translator=translator,
        vad_segmenter=vad,
        on_subtitle=events.append,
        display_mode="en_only",
    )
    pipe.start_workers()
    try:
        audio = np.concatenate([_tone(1.4), _silence(0.5)])
        for i in range(0, len(audio), 1600):
            pipe.push_audio(audio[i : i + 1600])

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not any(e.is_final for e in events):
            time.sleep(0.05)
    finally:
        pipe.stop_workers()

    assert translator.calls == 0
    finals = [e for e in events if e.is_final]
    assert len(finals) == 1
    assert finals[0].english == "Hello from YouTube."
    assert finals[0].stage == "asr"
