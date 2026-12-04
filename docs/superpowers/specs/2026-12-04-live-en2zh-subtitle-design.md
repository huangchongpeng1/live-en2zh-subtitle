# Live EN-to-ZH Desktop Subtitle Translator — Design Specification

Date: 2026-12-04
Project Path: `C:\Users\hcp\.gemini\antigravity\scratch\live-en2zh-subtitle`

## 1. Goal & Scope

Build a lightweight Windows desktop floating subtitle application that captures live system audio (YouTube, Bilibili, local video players, meetings, etc.) via Windows WASAPI Loopback, transcribes English speech locally with `faster-whisper` (NVIDIA GPU accelerated with CPU fallback), translates it to Chinese in real time, and renders a sleek always-on-top translucent overlay.

### In Scope
- Windows WASAPI Loopback audio capture (`PyAudioWPatch`) without requiring virtual audio cables.
- Device selection for playback loopback output devices.
- Energy + Silero/RMS-based Voice Activity Detection (VAD) and two-stage subtitle emission (fast interim draft + accurate finalized sentence).
- Local English ASR via `faster-whisper` supporting selectable models (`small.en`, `distil-large-v3`, `large-v3-turbo`), auto GPU/CPU selection, context prompt chaining, and hallucination filtering.
- Pluggable translation engine:
  - Default zero-config free web translator (Google Translate endpoint with Bing/Microsoft or MyMemory fallback + LRU cache).
  - Optional OpenAI-compatible LLM translator (supports Gemini Flash via OpenAI compatibility endpoint, DeepSeek, OpenAI, etc.) with rolling context window (last 2 sentences) for natural idiomatic translation and ASR homophone correction.
  - Quota-smart behavior in LLM mode: interim drafts use the fast free translator (or optional preview), finalized sentences use the LLM API, and `429`/network errors gracefully fall back to the free translator.
- PySide6 frameless, translucent, always-on-top subtitle overlay:
  - Bilingual (EN + ZH) and ZH-only display toggle.
  - Drag to move, resize width, adjust font sizes and background opacity.
  - Hover toolbar (Start/Pause, Bilingual/ZH-only toggle, Lock click-through, Settings, Quit).
  - One-click Lock (Win32 `WS_EX_TRANSPARENT` click-through) + system tray icon & global hotkey (`Ctrl+Shift+L`) to unlock/toggle.
  - Persistent JSON config (`config.json`).
- Automated unit test suite + real English speech benchmark script on the local RTX 5070 Ti GPU.

### Out of Scope (YAGNI)
- Subtitle export history panel (user chose floating overlay without history panel).
- Cloud ASR integration in v1 (architecture keeps `ASREngine` protocol extensible for future addition).
- Installer packaging / auto-updater (run directly via one-click `.bat` launcher in v1).

## 2. Architecture & Component Boundaries

```text
live-en2zh-subtitle/
├── launcher.bat                 # One-click Windows launcher
├── requirements.txt
├── benchmark_asr.py             # Real English speech accuracy & latency benchmark
├── src/
│   └── live_subtitle/
│       ├── __init__.py
│       ├── main.py              # Entry point, wires Qt app, tray, hotkey, pipeline
│       ├── config.py            # Dataclass AppConfig + JSON persistence
│       ├── audio_capture.py     # PyAudioWPatch WASAPI loopback -> 16kHz mono float32 chunks
│       ├── vad_segmenter.py     # Adaptive VAD & two-stage (interim/final) audio chunker
│       ├── asr_engine.py        # ASREngine protocol + FasterWhisperEngine + hallucination filter
│       ├── translator.py        # Translator protocol + FreeWebTranslator + OpenAICompatibleTranslator + FallbackTranslator
│       ├── pipeline.py          # Multi-threaded coordinator emitting SubtitleEvent signals
│       └── ui/
│           ├── __init__.py
│           ├── overlay.py       # Frameless translucent overlay + hover toolbar + Win32 click-through
│           ├── settings_dialog.py # Settings dialog (audio, ASR model, translator, appearance)
│           ├── tray.py          # System tray icon & menu
│           └── hotkey.py        # Windows global hotkey (RegisterHotKey via nativeEvent)
└── tests/
    ├── test_config.py
    ├── test_vad_segmenter.py
    ├── test_asr_filter.py
    ├── test_translator.py
    └── test_pipeline.py
```

## 3. Data Flow & Threading Model

1. **Audio Thread (`AudioCapture`)**:
   - Captures stereo/multi-channel loopback audio at the output device's native sample rate (e.g., 48kHz).
   - Converts to mono float32 and resamples cleanly to 16,000 Hz (`numpy` linear/polyphase resampling).
   - Pushes fixed 100ms frames (`1600` samples) into `audio_queue`.
2. **Segmenter & ASR Worker Thread (`SubtitlePipeline`)**:
   - Pulls 100ms frames from `audio_queue` and feeds `VADSegmenter`.
   - `VADSegmenter` tracks speech/silence state using RMS energy + zero-crossing/spectral speech gate (and optional Silero VAD if available) with dynamic noise floor adaptation:
     - Emits `SpeechSegment(audio, is_final=False, utterance_id)` every `interim_interval_sec` (default `1.2s`) while speech continues.
     - Emits `SpeechSegment(audio, is_final=True, utterance_id)` when trailing silence reaches `silence_duration_sec` (default `0.45s`) or max utterance length (`max_segment_sec`, default `6.5s`) is reached.
   - `FasterWhisperEngine.transcribe(audio, context_prompt)` runs Whisper with `language="en"`, `beam_size=1` (for interim) / `beam_size=2` (for final), `condition_on_previous_text=False` (we pass explicit clean `initial_prompt` from the last finalized sentence to prevent runaway loops), and `vad_filter=True`.
   - `HallucinationFilter` drops low-confidence/non-speech outputs (`no_speech_prob > 0.65`, known Whisper silence hallucinations like `"Thank you for watching."`, `"Thanks for watching!"`, `"Subscribe"`, excessive word repetition).
3. **Translation Worker Thread (`SubtitlePipeline`)**:
   - Receives `TranscriptEvent(utterance_id, english_text, is_final)` via a bounded latest-wins queue for interim events (stale interim drafts are skipped if a newer frame or final arrived) and FIFO ordering for final events.
   - Translates EN -> ZH:
     - In `free` mode: uses `FreeWebTranslator` (Google Translate free endpoint -> MyMemory fallback) with LRU caching.
     - In `openai_compatible` mode: uses `FreeWebTranslator` for `is_final=False` previews (saving API quota and latency) and `OpenAICompatibleTranslator` (with last 2 finalized EN/ZH pairs as context) for `is_final=True`, automatically falling back to `FreeWebTranslator` on HTTP 429 or timeout.
   - Emits `SubtitleUpdate(utterance_id, english_text, chinese_text, is_final, latency_ms)` back to the Qt main thread via Qt Signal.
4. **UI Main Thread (`SubtitleOverlay`)**:
   - Renders up to 2 lines/blocks cleanly: current active sentence (dimmed italic/lighter style while interim, crisp bright style when finalized) and optionally the previous finalized sentence so fast dialogue doesn't vanish instantaneously.
   - Never blocks on I/O or inference.

## 4. Error Handling & Edge Cases

- **RTX 5070 Ti (Blackwell / sm_120) CUDA Compatibility**: Verify `ctranslate2` + `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` during setup. If CUDA initialization fails on a specific machine/driver, catch runtime errors cleanly and fall back to CPU `int8` while reporting the active device (`CUDA` vs `CPU`) in the UI status indicator.
- **No Audio / Device Changed**: If loopback stream errors (e.g., headphones unplugged), emit status warning and allow one-click restart or device re-selection in Settings without crashing.
- **Network Offline / Rate Limit**: Translation failures never drop English subtitles; UI shows English text and a subtle fallback/offline indicator.
- **Locked Click-Through Escape Hatch**: When locked (`WS_EX_TRANSPARENT`), user can always unlock via:
  1. Global hotkey `Ctrl+Shift+L`
  2. Right-clicking / clicking the Windows system tray icon ("解锁字幕窗口")

## 5. Verification Strategy

1. **Automated Unit Tests (`pytest`)**:
   - Config load/save round-trip & defaults.
   - VAD segmenter: silence rejection, interim interval triggering, pause finalization, max-duration forced split.
   - Hallucination filter: drops known Whisper silence artifacts & repetitive loops, preserves legitimate speech.
   - Translator: mock HTTP responses, LRU cache hits, fallback on 429/timeout, OpenAI-compatible payload with context history.
   - Pipeline: fake audio + fake ASR + fake Translator end-to-end event ordering & stale interim dropping.
2. **Real Speech Accuracy & Latency Benchmark (`benchmark_asr.py`)**:
   - Synthesize or download real spoken English audio clips (using Windows built-in SAPI or clean test speech + multi-sentence conversational English) and benchmark `faster-whisper` (`small.en` vs `distil-large-v3` vs `large-v3-turbo`) on the user's RTX 5070 Ti GPU, printing WER/exact transcription, Chinese translation, and per-utterance latency (ms).
3. **UI Smoke Verification**:
   - Launch PySide6 overlay headlessly/briefly to verify widget construction, settings dialog, Win32 click-through toggle, and clean exit with zero exceptions.
