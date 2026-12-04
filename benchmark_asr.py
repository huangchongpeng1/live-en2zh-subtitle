"""Benchmark local faster-whisper accuracy (WER) and latency on real spoken English.

Generates realistic multi-sentence spoken English WAV clips using Windows built-in SAPI5
(System.Speech.Synthesis) and benchmarks faster-whisper models on GPU (CUDA) / CPU.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

# Ensure src/ is importable
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


TEST_SENTENCES = [
    "Hey everyone, welcome back to the channel! Today we are testing a brand new graphics card on forty different games.",
    "Before we jump into the benchmark numbers, let's talk about why real-time speech recognition needs smart voice activity detection.",
    "If you cut an audio stream right in the middle of a sentence, even the best neural network will struggle to translate it naturally.",
    "That is why combining a fast local Whisper model with context-aware translation gives you smooth, accurate Chinese subtitles.",
]


def register_cuda_dlls() -> None:
    """Add pip-installed NVIDIA CUDA/cuDNN DLL directories on Windows so CTranslate2 finds them."""
    venv_site = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "nvidia"
    if not venv_site.exists():
        return
    for sub in ("cublas", "cudnn", "cuda_runtime"):
        bin_dir = venv_site / sub / "bin"
        if bin_dir.exists():
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(bin_dir))


def synthesize_english_wav(text: str, wav_path: Path, rate: int = 1) -> None:
    """Use Windows built-in System.Speech to render spoken English to a 16kHz mono WAV."""
    safe_text = text.replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$en = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'en-*' } | Select-Object -First 1; "
        "if ($en) { $s.SelectVoice($en.VoiceInfo.Name) }; "
        f"$s.Rate = {rate}; "
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono); "
        f"$s.SetOutputToWaveFile('{str(wav_path)}', $fmt); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose();"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        check=True,
        capture_output=True,
        text=True,
    )


def load_wav_float32(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getframerate() == 16000, f"Unexpected sample rate: {wf.getframerate()}"
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


def normalize_words(text: str) -> list[str]:
    text = text.lower()
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9'\s]", "", text)
    return text.split()


def word_error_rate(ref: str, hyp: str) -> float:
    r = normalize_words(ref)
    h = normalize_words(hyp)
    if not r:
        return 0.0
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return d[len(r)][len(h)] / len(r)


def benchmark_model(model_name: str, samples: list[tuple[str, np.ndarray]], translate: bool = True) -> None:
    import ctranslate2
    from faster_whisper import WhisperModel

    cuda_count = ctranslate2.get_cuda_device_count()
    device = "cuda" if cuda_count > 0 else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    print(f"\n=== Model: {model_name} | Device: {device} ({compute_type}) | CUDA devices: {cuda_count} ===")
    t_load0 = time.perf_counter()
    try:
        model = WhisperModel(model_name, device=device, compute_type=compute_type)
    except Exception as exc:
        print(f"CUDA init failed ({exc}), falling back to CPU int8...")
        device = "cpu"
        compute_type = "int8"
        model = WhisperModel(model_name, device=device, compute_type=compute_type)
    t_load = time.perf_counter() - t_load0
    print(f"Model ready in {t_load:.2f}s")

    # Warmup
    _ = list(model.transcribe(samples[0][1][:16000], language="en", beam_size=1)[0])

    translator = None
    if translate:
        try:
            from live_subtitle.translator import FreeWebTranslator

            translator = FreeWebTranslator()
        except Exception:
            translator = None

    wers = []
    latencies = []
    prev_prompt = ""

    for idx, (ref_text, audio) in enumerate(samples, 1):
        dur = len(audio) / 16000.0
        t0 = time.perf_counter()
        segments, _info = model.transcribe(
            audio,
            language="en",
            beam_size=2,
            vad_filter=True,
            condition_on_previous_text=False,
            initial_prompt=prev_prompt or None,
        )
        hyp = " ".join(s.text.strip() for s in segments).strip()
        asr_ms = (time.perf_counter() - t0) * 1000.0
        wer = word_error_rate(ref_text, hyp)
        wers.append(wer)
        latencies.append(asr_ms)
        prev_prompt = hyp[-120:]

        zh = ""
        tr_ms = 0.0
        if translator and hyp:
            t1 = time.perf_counter()
            zh = translator.translate(hyp)
            tr_ms = (time.perf_counter() - t1) * 1000.0

        print(f"[{idx}] Audio: {dur:.2f}s | ASR: {asr_ms:.0f}ms | WER: {wer * 100:.1f}%")
        print(f"    REF: {ref_text}")
        print(f"    HYP: {hyp}")
        if zh:
            print(f"    ZH ({tr_ms:.0f}ms): {zh}")

    print(
        f"--> Summary ({model_name} on {device}): "
        f"Avg WER = {np.mean(wers) * 100:.2f}%, Avg ASR Latency = {np.mean(latencies):.0f}ms"
    )


def main() -> None:
    register_cuda_dlls()
    models = sys.argv[1:] or ["small.en", "distil-large-v3"]
    with tempfile.TemporaryDirectory() as tmpdir:
        samples: list[tuple[str, np.ndarray]] = []
        print("Generating spoken English test clips via Windows SAPI5...")
        for i, sent in enumerate(TEST_SENTENCES):
            wav_path = Path(tmpdir) / f"sample_{i}.wav"
            synthesize_english_wav(sent, wav_path, rate=1)
            samples.append((sent, load_wav_float32(wav_path)))
        for model_name in models:
            benchmark_model(model_name, samples)


if __name__ == "__main__":
    main()
