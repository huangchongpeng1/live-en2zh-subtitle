# Live EN-to-ZH Subtitle

Windows 实时英语转中文桌面悬浮字幕工具。通过 Windows 原生 WASAPI Loopback 直接监听系统声音（YouTube、B站、本地播放器、在线会议等全部通用，无需虚拟声卡），本地运行 `faster-whisper`（自动调用 NVIDIA GPU 加速，兼容 CPU）实现 YouTube 风格逐词弹出字幕与实时中文翻译。

## 核心特性
- **全系统音频监听**：基于 `PyAudioWPatch` 的 WASAPI Loopback，配合 FFmpeg `libswresample` 抗混叠重采样（48kHz → 16kHz）与自动增益归一化，无虚拟声卡配置门槛。
- **YouTube 风格逐词弹出、零闪烁**：
  - 流式 **Silero 神经网络 VAD** 智能区分人声与背景音乐，支持长句气口自然切分。
  - **前缀锁定稳定器**（`TextStabilizer`）自动锁定已上屏英文词并剔除跨句首尾重复，左对齐逐词平滑弹出，不重复、不来回改写。
  - 先即时显示英文（GPU 约 150~200ms），整句定稿后安静刷新中文译文，避免半句词序反复跳动。
- **三模式一键切换**：悬浮工具栏直接提供 **`双语` | `英语` | `中文`** 三个按钮（「英语」模式完全跳过翻译请求，零网络延迟）。
- **灵活翻译引擎**：
  - 内置免配置免费翻译（无需 API Key，开箱即用，多通道自动冷却备援 + 本地缓存）。
  - 支持在设置中填入 **Google Gemini 2.5 Flash / DeepSeek / OpenAI** 等兼容 API Key，整句结合前 2 句上下文高质量意译，触发限流自动无缝回退免费翻译。
- **自由顺手的悬浮窗交互**：
  - 无边框半透明置顶窗口，支持**四边 + 四角全方向拖拽缩放**、拖拽移动、`Ctrl + 鼠标滚轮` 快捷调字号。
  - 英文与中文默认相同字号（22 pt，可在设置中同步或单独调节），「英语」模式下上一句自动缩小移至上方、防裁切显示。
  - **一键锁定鼠标穿透**：锁定后点击字幕直接穿透到下方视频进度条/暂停键，按全局快捷键 **`Ctrl + Shift + L`** 或右键右下角系统托盘 **「译」** 图标随时解锁/退出。

## 快速安装与使用（Windows 10/11）

### 前置要求
- Windows 10 / 11 (64-bit)
- Python 3.10 ~ 3.12（推荐 Python 3.12）
- NVIDIA 显卡可自动启用 CUDA 加速（无独显也可自动回退 CPU `int8` 运行）

### 安装步骤
1. 从 [Releases](../../releases) 下载最新压缩包并解压，或克隆本仓库：
   ```powershell
   git clone https://github.com/huangchongpeng1/live-en2zh-subtitle.git
   cd live-en2zh-subtitle
   ```
2. 首次运行双击 **`setup.bat`** 自动创建 `.venv` 并安装全部依赖。
3. 安装完成后：
   - 日常使用（无控制台黑框）：双击 **`launcher.bat`**
   - 调试查看运行日志：双击 **`launcher_debug.bat`**

## 常用操作提示
- **锁定后如何解锁 / 退出**：按 **`Ctrl + Shift + L`** 解锁，或在任务栏右下角系统托盘右键 **「译」** 图标选择「解锁字幕窗口」或「退出」。
- **切换模型**：在设置中可切换 `distil-large-v3`（默认推荐）、`large-v3-turbo`（重口音/强配乐最强）、`small.en`（轻量快速）。
- **本地准确率与延迟基准测试**：
  ```powershell
  .\.venv\Scripts\python.exe benchmark_asr.py small.en distil-large-v3
  ```
- **运行单元测试**：
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```

## License
[MIT](LICENSE)
