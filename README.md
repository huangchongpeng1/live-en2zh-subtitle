# Live EN-to-ZH Desktop Subtitle Translator

Windows 实时英语转中文桌面悬浮字幕软件。通过 Windows WASAPI Loopback 直接监听系统声音（YouTube、B站、本地播放器、会议等全部通用，无需虚拟声卡），本地使用 `faster-whisper`（自动调用 NVIDIA GPU 加速，兼容 CPU）进行高精度英语语音识别，并实时翻译为中文字幕。

## 功能特点
- **全场景监听**：直接捕获 Windows 默认或指定播放设备的系统声音。
- **双阶段低延迟字幕**：说话过程中即时显示草稿预览，自然停顿后整句精准定稿，兼顾流畅度与准确率。
- **高精度本地识别**：支持 `small.en`、`distil-large-v3`（推荐）、`large-v3-turbo`，自带静音过滤与幻觉屏蔽。
- **灵活翻译引擎**：
  - 默认内置免配置免费翻译（无需 API Key，开箱即用，双通道自动备援）。
  - 支持在设置中填入 **Gemini Flash / DeepSeek / OpenAI** 等兼容 API Key，整句定稿自动结合前文语境进行自然口语意译，半句草稿仍走免费通道节省额度，遇到 `429` 限流自动回退。
- **顺手的悬浮窗交互（YouTube 风格）**：
  - 无边框半透明置顶窗口，左对齐 + 固定高度容器，英文逐词平滑弹出、前缀锁定防重复不闪烁。
  - 工具栏一键切换 **`双语` | `英语` | `中文`** 三种模式（「英语」模式跳过翻译，纯本地 GPU 识别延迟 ~150ms）。
  - 英文与中文默认相同字号（22 pt，可在设置中同步或单独微调），支持拖拽位置、边缘调宽、调节透明度。
  - **一键锁定鼠标穿透**：锁定后点击字幕不会遮挡视频暂停/进度条，按全局快捷键 `Ctrl+Shift+L` 或右键系统托盘图标随时解锁。

## 快速启动
- **日常使用（无控制台黑框）**：双击 `launcher.bat`
- **调试查看日志**：双击 `launcher_debug.bat`
- **手动命令行运行**：
  ```powershell
  .\.venv\Scripts\python.exe -m live_subtitle.main
  ```

## 实测本地识别准确率与耗时
```powershell
.\.venv\Scripts\python.exe benchmark_asr.py small.en distil-large-v3
```

## 运行单元测试
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
