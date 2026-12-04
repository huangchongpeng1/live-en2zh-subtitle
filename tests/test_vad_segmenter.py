import numpy as np

from live_subtitle.vad_segmenter import SileroSpeechDetector, SpeechSegment, VADSegmenter


def _make_tone(duration_sec: float, amp: float = 0.25, sample_rate: int = 16000) -> np.ndarray:
    n = int(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float32) / sample_rate
    sig = amp * (0.6 * np.sin(2 * np.pi * 220 * t) + 0.4 * np.sin(2 * np.pi * 440 * t))
    return sig.astype(np.float32)


def _make_silence(duration_sec: float, sample_rate: int = 16000) -> np.ndarray:
    return np.zeros(int(duration_sec * sample_rate), dtype=np.float32)


def _feed_in_chunks(seg: VADSegmenter, audio: np.ndarray, chunk_samples: int = 1600) -> list[SpeechSegment]:
    events: list[SpeechSegment] = []
    for i in range(0, len(audio), chunk_samples):
        chunk = audio[i : i + chunk_samples]
        if len(chunk) > 0:
            events.extend(seg.process(chunk))
    return events


def test_silence_produces_no_segments():
    seg = VADSegmenter(
        sample_rate=16000,
        interim_interval_sec=1.0,
        silence_duration_sec=0.4,
        use_silero=False,
    )
    events = _feed_in_chunks(seg, _make_silence(3.0))
    assert events == []


def test_speech_then_pause_emits_interim_and_final():
    seg = VADSegmenter(
        sample_rate=16000,
        interim_interval_sec=1.0,
        silence_duration_sec=0.4,
        min_speech_sec=0.3,
        max_segment_sec=6.0,
        use_silero=False,
    )
    audio = np.concatenate([_make_silence(0.3), _make_tone(2.2), _make_silence(0.6)])
    events = _feed_in_chunks(seg, audio)

    interims = [e for e in events if not e.is_final]
    finals = [e for e in events if e.is_final]

    assert len(interims) >= 1
    assert len(finals) == 1
    assert finals[0].utterance_id == interims[0].utterance_id
    assert len(finals[0].audio) >= int(1.8 * 16000)


def test_continuous_speech_forces_split_at_max_duration():
    seg = VADSegmenter(
        sample_rate=16000,
        interim_interval_sec=1.0,
        silence_duration_sec=0.5,
        max_segment_sec=3.0,
        use_silero=False,
    )
    events = _feed_in_chunks(seg, _make_tone(6.5))
    finals = [e for e in events if e.is_final]
    assert len(finals) >= 2
    assert finals[0].utterance_id != finals[1].utterance_id


def test_soft_split_on_brief_breath_pause_after_soft_limit():
    seg = VADSegmenter(
        sample_rate=16000,
        interim_interval_sec=1.5,
        silence_duration_sec=0.6,
        soft_split_sec=2.0,
        soft_silence_sec=0.15,
        max_segment_sec=6.0,
        use_silero=False,
    )
    # Speak 2.3s, brief 0.2s breath pause (shorter than 0.6s normal pause), then speak 1.0s
    audio = np.concatenate([_make_tone(2.3), _make_silence(0.2), _make_tone(1.0), _make_silence(0.7)])
    events = _feed_in_chunks(seg, audio)
    finals = [e for e in events if e.is_final]
    assert len(finals) == 2


def test_short_click_noise_is_ignored():
    seg = VADSegmenter(
        sample_rate=16000,
        min_speech_sec=0.35,
        silence_duration_sec=0.3,
        use_silero=False,
    )
    audio = np.concatenate([_make_silence(0.5), _make_tone(0.1), _make_silence(0.5)])
    events = _feed_in_chunks(seg, audio)
    assert events == []


def test_silero_detector_returns_low_prob_for_silence():
    det = SileroSpeechDetector()
    prob = det.speech_probability(_make_silence(0.1))
    assert 0.0 <= prob < 0.2
