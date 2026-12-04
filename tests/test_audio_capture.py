import numpy as np

from live_subtitle.audio_capture import StreamResampler, resample_to_16k_mono


def test_resample_stereo_48khz_to_mono_16khz():
    t = np.arange(4800, dtype=np.float32) / 48000.0
    left = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    right = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    stereo = np.empty(9600, dtype=np.int16)
    stereo[0::2] = left
    stereo[1::2] = right

    out = resample_to_16k_mono(stereo.tobytes(), channels=2, src_rate=48000, dst_rate=16000)
    assert out.dtype == np.float32
    assert 1550 <= len(out) <= 1650
    assert 0.42 <= float(np.max(np.abs(out))) <= 0.56


def test_stream_resampler_rejects_high_frequency_aliasing():
    """A 14kHz tone at 48kHz is above 16kHz Nyquist (8kHz) and must be heavily attenuated."""
    resampler = StreamResampler(channels=2, src_rate=48000, dst_rate=16000)
    # Feed 0.3s of 14kHz stereo tone
    t = np.arange(14400, dtype=np.float32) / 48000.0
    sig = (0.8 * np.sin(2 * np.pi * 14000 * t) * 32767).astype(np.int16)
    stereo = np.empty(28800, dtype=np.int16)
    stereo[0::2] = sig
    stereo[1::2] = sig

    chunks = []
    for i in range(0, len(stereo), 9600):
        chunks.append(resampler.process(stereo[i : i + 9600].tobytes()))
    out = np.concatenate(chunks)
    # Skip initial filter transient (first 200 samples); steady-state aliasing must be tiny (< 0.05)
    steady_peak = float(np.max(np.abs(out[200:])))
    assert steady_peak < 0.05, f"Aliasing too high: {steady_peak}"


def test_resample_empty_returns_empty_float32():
    out = resample_to_16k_mono(b"", channels=2, src_rate=48000)
    assert len(out) == 0
    assert out.dtype == np.float32
