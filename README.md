# Voice2SRT

本地语音转 SRT 字幕的 Windows 桌面应用（Tkinter UI，本地中文/英文/数字语音识别，未来可扩展在线模型）。

> 当前进度：**M0 已完成（附条件），M1–M7 已完成，M8 待开始（T6.7 ITN 待产品确认）**。应用已完成模型选择/本地标识/确认下载与进度、FFmpeg 解码、内置 Silero VAD、分块规划、本地 Qwen3-ASR/Qwen3-ForcedAligner 进程隔离子进程、停顿分类/文本保护/标点重建与开关/字幕条切分/中英文换行，以及 `TranscriptionPipeline` 真实流水线与 SRT 原子写出；“打开输出目录”在写出成功后可用。真实样例完整验收、阈值校准与数字策略确认在 M8 进行。见 [开发计划](docs/development-plan.md)。

## 文档

- [设计文档](docs/design.md)（v1.0）
- [模型选择评估](docs/model-selection.md)（v0.4）
- [开发计划](docs/development-plan.md)（v1.8）
- [M0 可行性验证报告](docs/m0-feasibility.md)
- [M2 实施与验证报告](docs/m2-report.md)
- [M3 实施与验证报告](docs/m3-report.md)
- [M4 实施与验证报告](docs/m4-report.md)
- [M5 实施与验证报告](docs/m5-report.md)
- [M6 实施与验证报告](docs/m6-report.md)
- [M7 实施与验证报告](docs/m7-report.md)

## 启动应用

```powershell
.\.venv312\Scripts\python.exe main.py
```

当前界面可完成真实转写：选择 MP3/WAV 音频与输出目录、切换本地/未下载模型（打开下拉自动热重载 `models.toml`）、确认并下载缺失模型（显示进度、可取消/重试）、点击“开始生成”运行真实流水线（解码 → VAD → 分块 → 识别子进程 → 对齐子进程 → 断句/标点/排版 → 原子写出 SRT），支持取消、进度/状态/日志，成功后“打开输出目录”可定位生成的 SRT。当前数字策略保留模型输出的中文数字（待 M8 确认 ITN 或豁免）。

## 开发环境

- Python **3.12 官方 python.org 版本**（必须自带 Tcl/Tk；uv 独立 CPython 在 Windows 上缺少可用的 Tcl/Tk 脚本库，无法创建 Tk 窗口）
- 独立虚拟环境 `.venv312`，不使用系统 Python 3.14 运行模型依赖
- Windows + NVIDIA CUDA 12.8 版 PyTorch 2.9.1（RTX 5060 Laptop 8GB 已实测）
- 环境创建与锁定依赖见 `scripts/setup_m0_env.ps1`、`scripts/requirements-m0.lock.txt`
- 测试不依赖 GPU、模型权重或网络：

```powershell
.\.venv312\Scripts\python.exe -m pytest -m "not gpu"
```

- 本地已有真实模型权重与 30 秒样例时，可运行 GPU 慢测（缺失时自动跳过）：

```powershell
.\.venv312\Scripts\python.exe -m pytest tests/gpu -m gpu -q -s
```

- 可选安装为可编辑包（不重复解析依赖）：

```powershell
uv pip install --python .venv312\Scripts\python.exe --no-deps --no-build-isolation -e .
```

## 目录

```text
voice2srt/          应用包
  config.py         运行参数与用户路径
  paths.py          输出路径与覆盖确认接口
  tempfiles.py      临时工作目录
  logging_setup.py  日志初始化
  core/             数据模型、错误、事件、UI 状态
  audio/            FFmpeg 解码、Silero VAD（ONNX）、分块规划与重叠单元归属
  inference_runtime.py 离线环境变量、设备/dtype、显存指标与 OOM 提示
  pipeline.py       TranscriptionPipeline：解码→VAD→分块→ASR→对齐→文本/排版→SRT
  asr/ align/       Qwen3-ASR / Qwen3-ForcedAligner 适配器、字符映射、对齐校验与恢复
  text/             词元/受保护区间扫描、标点重建与开关过滤、显示宽度与均衡换行
  workers/          独立 ASR/对齐阶段子进程、JSON 契约、阶段运行器与模型绑定
  models/           配置驱动模型清单、本地检测、安装器、适配器注册表/工厂与测试假实现
  ui/               Tkinter 主窗口、模型选择器、下载对话框、事件泵与控制器
  subtitle/         采样级时间换算、停顿分类、字幕条切分、字幕条校验与 SRT 写出
tests/              单元测试（unit / fixture / gpu / slow 标记；tests/adapters、tests/audio、tests/text、tests/gpu）
resources/          默认模型清单模板 models.default.toml 与内置 VAD 模型 resources/vad/
docs/               设计、模型评估、开发计划、M0/M2/M3/M4/M5/M6/M7 报告
scripts/            M0 环境脚本、冒烟脚本、M2 ModelScope 真实下载验证脚本
```

> `samples/` 中的大体积音频仅保留在本地，不纳入 Git；`artifacts/`、`.venv312/` 同样被忽略。
