import numpy as np

from live_subtitle.audio_capture import resample_to_16k_mono


def test_resample_stereo_48khz_to_mono_16khz():
    # 0.1s of 48kHz stereo int16 PCM = 4800 frames * 2 channels
    t = np.arange(4800, dtype=np.float32) / 48000.0
    left = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    right = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    stereo = np.empty(9600, dtype=np.int16)
    stereo[0::2] = left
    stereo[1::2] = right

    out = resample_to_16k_mono(stereo.tobytes(), channels=2, src_rate=48000, dst_rate=16000)
    assert out.dtype == np.float32
    assert len(out) == 1600
    assert float(np.max(np.abs(out))) <= 0.55
    assert float(np.max(np.abs(out))) >= 0.45


def test_resample_empty_returns_empty_float32():
    out = resample_to_16k_mono(b"", channels=2, src_rate=48000)
    assert len(out) == 0
    assert out.dtype == np.float32
