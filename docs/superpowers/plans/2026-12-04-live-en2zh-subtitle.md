# Live EN-to-ZH Desktop Subtitle Translator Implementation Plan

> **For agentic workers:** Execute task-by-task using TDD (write failing test -> verify failure -> implement minimal code -> verify pass -> commit).

**Goal:** Build a Windows real-time English-to-Chinese floating subtitle desktop app using WASAPI Loopback, GPU-accelerated `faster-whisper`, pluggable zero-config + LLM translation, and a PySide6 translucent click-through overlay.

**Architecture:** Single-process multi-threaded Python application (`AudioCapture` -> `VADSegmenter` -> `FasterWhisperEngine` -> `Translator` -> `SubtitleOverlay`). Uses two-stage emission (interim drafts + finalized sentences), Win32 `WS_EX_TRANSPARENT` click-through lock with tray/hotkey unlock, and quota-smart hybrid translation fallback.

**Tech Stack:** Python 3.12 (venv from Miniconda Python 3.12.7), PySide6, PyAudioWPatch, faster-whisper, ctranslate2, nvidia-cublas-cu12, nvidia-cudnn-cu12, numpy, httpx, pytest.

---

### Task 1: Environment Setup & Dependency Verification
- Create project venv using `D:\4software\miniconda\1\python.exe -m venv .venv`.
- Create `requirements.txt`, `.gitignore`, and `pyproject.toml`.
- Install dependencies (`PySide6`, `PyAudioWPatch`, `faster-whisper`, `numpy`, `httpx`, `pytest`, `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`) and verify CUDA/GPU availability on RTX 5070 Ti.

### Task 2: Real English Speech ASR Accuracy & Latency Benchmark
- Create `benchmark_asr.py` that generates realistic multi-sentence spoken English test WAVs (via Windows Speech Synthesizer SAPI5) covering conversational YouTube-style speech, fast technical terms, and mixed pauses.
- Run `faster-whisper` (`small.en` vs `distil-large-v3` vs `large-v3-turbo`) on RTX 5070 Ti CUDA (or CPU fallback if needed), recording transcription accuracy, Word Error Rate (WER), Chinese translation, and per-sentence latency (ms).

### Task 3: Configuration Module (`config.py`)
- Create `src/live_subtitle/config.py` with `AppConfig` dataclass, defaults (including Gemini Flash / DeepSeek / OpenAI presets), and JSON load/save with graceful handling of missing/corrupt files.
- Unit tests in `tests/test_config.py`.

### Task 4: Adaptive VAD & Two-Stage Segmenter (`vad_segmenter.py`)
- Create `src/live_subtitle/vad_segmenter.py` with `SpeechSegment` dataclass and `VADSegmenter` class.
- Supports dynamic noise floor tracking, speech onset/offset hangover, periodic interim emission (`interim_interval_sec`), silence-based finalization (`silence_duration_sec`), and forced max-duration split (`max_segment_sec`).
- Unit tests in `tests/test_vad_segmenter.py`.

### Task 5: Local ASR Engine & Hallucination Filter (`asr_engine.py`)
- Create `src/live_subtitle/asr_engine.py` with `TranscriptResult`, `HallucinationFilter`, `ASREngine` protocol, and `FasterWhisperEngine` (auto CUDA/CPU detection, DLL path registration for pip-installed `nvidia-cublas-cu12`/`nvidia-cudnn-cu12` on Windows, context prompt chaining, progress/status callbacks).
- Unit tests in `tests/test_asr_filter.py`.

### Task 6: Pluggable Translator with Hybrid Quota-Smart Fallback (`translator.py`)
- Create `src/live_subtitle/translator.py` with `Translator` protocol, `FreeWebTranslator` (Google Translate free endpoint + MyMemory fallback + LRU cache), `OpenAICompatibleTranslator` (supports Gemini Flash OpenAI-compat, DeepSeek, OpenAI with rolling context), and `HybridTranslator` (free for interim, LLM for final, auto-fallback on 429/error).
- Unit tests in `tests/test_translator.py`.

### Task 7: WASAPI Loopback Audio Capture (`audio_capture.py`)
- Create `src/live_subtitle/audio_capture.py` using `PyAudioWPatch` to list WASAPI loopback playback devices, open default or selected device, downmix to mono float32, resample cleanly to 16kHz, and push 100ms chunks into a queue with clean start/stop lifecycle.

### Task 8: Multi-Threaded Pipeline Coordinator (`pipeline.py`)
- Create `src/live_subtitle/pipeline.py` coordinating audio queue -> VAD -> ASR -> latest-wins Translation -> subtitle events and status events, with thread-safe pause/resume/reconfigure.
- Unit tests in `tests/test_pipeline.py` with fake audio/ASR/translator doubles.

### Task 9: PySide6 Floating Overlay, Settings, Tray & Global Hotkey (`ui/` & `main.py`)
- `src/live_subtitle/ui/overlay.py`: Frameless always-on-top translucent window, bilingual/ZH-only toggle, drag & resize, hover toolbar, Win32 `WS_EX_TRANSPARENT` click-through lock, status badge.
- `src/live_subtitle/ui/settings_dialog.py`: Audio device selector, Whisper model & device selector, Translation mode (Free / Gemini / DeepSeek / OpenAI / Custom) with API Key & Base URL presets, appearance sliders (EN/ZH font size, background opacity).
- `src/live_subtitle/ui/tray.py`: System tray icon & context menu (Show/Hide, Lock/Unlock, Start/Pause, Settings, Quit).
- `src/live_subtitle/ui/hotkey.py`: Windows `RegisterHotKey` native event filter for `Ctrl+Shift+L` lock/unlock toggle.
- `src/live_subtitle/main.py` & `launcher.bat` & `README.md`.

### Task 10: Full Test Suite & End-to-End Verification
- Run full `pytest -v` test suite.
- Run UI + audio device discovery smoke test to confirm real WASAPI loopback devices are enumerated and PySide6 overlay initializes cleanly with zero errors.
