# Voice2SRT

本地语音转 SRT 字幕的 Windows 桌面应用（Tkinter UI，本地中文/英文/数字语音识别，未来可扩展在线模型）。

> 当前进度：**M0 已完成（附条件），M1 已完成，M2 已完成，M3 已完成，M4 已完成，M5 待开始**。已完成模型选择/下载界面与占位处理任务；音频前端（FFmpeg 解码为 16 kHz PCM、内置 Silero VAD、保留停顿的分块规划）已实现。真实识别/对齐与 SRT 生成将在 M5–M7 接入。见 [开发计划](docs/development-plan.md)。

## 文档

- [设计文档](docs/design.md)（v0.7）
- [模型选择评估](docs/model-selection.md)（v0.4）
- [开发计划](docs/development-plan.md)（v1.5）
- [M0 可行性验证报告](docs/m0-feasibility.md)
- [M2 实施与验证报告](docs/m2-report.md)
- [M3 实施与验证报告](docs/m3-report.md)
- [M4 实施与验证报告](docs/m4-report.md)

## 启动应用

```powershell
.\.venv312\Scripts\python.exe main.py
```

当前界面可完成：选择音频/输出目录、切换本地/未下载模型（打开下拉自动热重载 `models.toml`）、确认并下载缺失模型（显示进度、可取消/重试）、用占位任务演示处理与取消。真实 SRT 生成尚未接入。

## 开发环境

- Python **3.12 官方 python.org 版本**（必须自带 Tcl/Tk；uv 独立 CPython 在 Windows 上缺少可用的 Tcl/Tk 脚本库，无法创建 Tk 窗口）
- 独立虚拟环境 `.venv312`，不使用系统 Python 3.14 运行模型依赖
- Windows + NVIDIA CUDA 12.8 版 PyTorch 2.9.1（RTX 5060 Laptop 8GB 已实测）
- 环境创建与锁定依赖见 `scripts/setup_m0_env.ps1`、`scripts/requirements-m0.lock.txt`
- 测试不依赖 GPU、模型权重或网络：

```powershell
.\.venv312\Scripts\python.exe -m pytest -m "not gpu"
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
  asr/ align/       ASR / 对齐协议（具体适配器在 M5 实现）
  models/           配置驱动模型清单、本地检测、安装器、适配器注册表与测试假实现
  ui/               Tkinter 主窗口、模型选择器、下载对话框、事件泵与控制器
  subtitle/         采样级时间换算、字幕条校验、SRT 写出
tests/              单元测试（unit / fixture / gpu / slow 标记；tests/audio 含真实模型/样例冒烟）
resources/          默认模型清单模板 models.default.toml 与内置 VAD 模型 resources/vad/
docs/               设计、模型评估、开发计划、M0/M2/M3/M4 报告
scripts/            M0 环境脚本、冒烟脚本、M2 ModelScope 真实下载验证脚本
```

> `samples/` 中的大体积音频仅保留在本地，不纳入 Git；`artifacts/`、`.venv312/` 同样被忽略。
