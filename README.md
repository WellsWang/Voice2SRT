# Voice2SRT

本地语音转 SRT 字幕的 Windows 桌面应用（Tkinter UI，本地中文/英文/数字语音识别，未来可扩展在线模型）。

> 当前进度：**M0–M9 全部完成（M0 附条件；M9 目录式打包与交付已完成，含轻量版 + 外置 GPU 运行库包）**。应用已完成模型选择/本地标识/确认下载与进度、FFmpeg 解码、内置 Silero VAD、分块规划、本地 Qwen3-ASR/Qwen3-ForcedAligner 进程隔离子进程、停顿分类/文本保护/标点重建与开关/按停顿标点逐条断句/单行字幕输出，以及 `TranscriptionPipeline` 真实流水线与 SRT 原子写出；“打开输出目录”在写出成功后可用。UAT 修复覆盖：中文之间多余空格清理、逗号/顿号/句号/问号等停顿标点逐条成字幕、英文后中文数字转阿拉伯数字（`Freedom一百 → Freedom 100`、`ADM三A → ADM3A`）、每条字幕默认单行无换行（不再把“技术”等词在字间断开）。M9 打包提供：完整版 `dist\Voice2SRT`（4,720.9 MiB，内置 CUDA）、轻量版 `dist\Voice2SRT-lite`（1,678.1 MiB，不含 CUDA/cuDNN）与外置运行库包 `dist\Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9`（3,042.8 MiB，CUDA 12.8 + cuDNN 9.10.2）；轻量版缺失运行库时给出中文安装提示，配置后真实 1.7B 冒烟成功。`pytest -m "not gpu"` **582 passed, 1 deselected**。独立中文数字 ITN 仍按验收豁免；人工听测/人工逐词时间标注/真实鼠标与 Explorer 交互为待人工签字项。见 [开发计划](docs/development-plan.md)、[M8 实施与验证报告](docs/m8-report.md)、[UAT 修复记录](docs/uat-fixes.md)、[M9 打包与交付报告](docs/m9-report.md) 与 [验收记录](docs/acceptance.md)。

## 文档

- [设计文档](docs/design.md)（v1.5）
- [模型选择评估](docs/model-selection.md)（v0.5）
- [开发计划](docs/development-plan.md)（v2.1）
- [验收记录（FR-01–FR-10）](docs/acceptance.md)（v1.4）
- [UAT 修复记录](docs/uat-fixes.md)（v1.1）
- [M9 打包与交付报告](docs/m9-report.md)（v1.2）
- [M0 可行性验证报告](docs/m0-feasibility.md)
- [M2 实施与验证报告](docs/m2-report.md)
- [M3 实施与验证报告](docs/m3-report.md)
- [M4 实施与验证报告](docs/m4-report.md)
- [M5 实施与验证报告](docs/m5-report.md)
- [M6 实施与验证报告](docs/m6-report.md)
- [M7 实施与验证报告](docs/m7-report.md)
- [M8 实施与验证报告](docs/m8-report.md)（v1.0）

## 启动应用

### 方式一：打包版（无需 Python 环境）

**完整版（内置 CUDA/cuDNN，开箱即用，约 4,720.9 MiB）**

```powershell
.\dist\Voice2SRT\Voice2SRT.exe
```

**轻量版（不含 CUDA/cuDNN，约 1,678.1 MiB）+ 外置 GPU 运行库包（约 3,042.8 MiB）**

```powershell
.\dist\Voice2SRT-lite\Voice2SRT.exe
```

- 轻量版需要匹配的 GPU 运行库包 `Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9`（CUDA 12.8 + cuDNN 9.10.2；与轻量版文件夹同级放置即可自动发现，或复制到 `%LOCALAPPDATA%\Voice2SRT\runtimes\cuda12.8-cudnn9\`）。
- 也可在 `%APPDATA%\Voice2SRT\settings.toml` 设置 `cuda_runtime_dir = "D:\\path\\to\\Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9"`，或设置环境变量 `VOICE2SRT_CUDA_DIR`；系统已安装匹配的全局 CUDA Toolkit 12.8 + cuDNN 9.10.x 时可通过 `CUDA_PATH`/`CUDNN_PATH` 复用（CUDA 11/13 或 cuDNN 8 不兼容）。
- 轻量版缺失运行库/驱动时，点击“开始生成”会给出中文安装提示（所需版本、放置目录、配置方式、缺失 DLL 列表），不会静默回退 CPU；不会自动下载 3 GB 运行库包（随附/手动放置或配置目录）。
- 整个程序文件夹需保持完整（`Voice2SRT.exe` 与 `_internal` 同级）；打包版不包含模型权重和用户配置：首次启动自动生成 `%APPDATA%\Voice2SRT\models.toml`；模型在 `%LOCALAPPDATA%\Voice2SRT\models\`；日志在 `%LOCALAPPDATA%\Voice2SRT\logs\voice2srt.log`。
- 可直接删除/替换程序目录升级或卸载，不会删除 `%APPDATA%`/`%LOCALAPPDATA%` 下的用户配置、日志与模型；外置运行库包可独立保留/复用。
- 重新打包：
  ```powershell
  uv pip install --python .venv312\Scripts\python.exe pyinstaller
  powershell -ExecutionPolicy Bypass -File scripts\build_m9.ps1 -Clean                  # 仅完整版
  powershell -ExecutionPolicy Bypass -File scripts\build_m9.ps1 -Clean -ExternalCuda    # 完整版 + 轻量版 + 运行库包
  ```
- 非交互冒烟诊断（创建正常主窗口并经相同控制器跑真实流水线，输出 JSON 报告）：
  ```powershell
  .\dist\Voice2SRT\Voice2SRT.exe --voice2srt-smoke <audio.mp3|wav> <output_dir> <result.json> [model_id]
  .\dist\Voice2SRT-lite\Voice2SRT.exe --voice2srt-smoke <audio.mp3|wav> <output_dir> <result.json> [model_id]
  ```
- 已知限制/故障排查：完整版包体积较大、未代码签名（SmartScreen 可能提示未知发布者）、目录式交付无安装器/卸载器；轻量版需要外置运行库包且版本固定为 CUDA 12.8 ABI + cuDNN 9.10.x。若启动失败请检查 `%LOCALAPPDATA%\Voice2SRT\logs\voice2srt.log` 或运行上述 `--voice2srt-smoke` 查看 JSON 错误。详见 [M9 打包与交付报告](docs/m9-report.md)。

### 方式二：源码环境

```powershell
.\.venv312\Scripts\python.exe main.py
```

当前界面可完成真实转写：选择 MP3/WAV 音频与输出目录、切换本地/未下载模型（打开下拉自动热重载 `models.toml`）、确认并下载缺失模型（显示进度、可取消/重试）、点击“开始生成”运行真实流水线（解码 → VAD → 分块 → 识别子进程 → 对齐子进程 → 断句/标点/排版 → 原子写出 SRT），支持取消、进度/状态/日志，成功后“打开输出目录”可定位生成的 SRT。首版数字策略接受模型原生数字形式（中文数字豁免，不启用 T6.7 ITN；受保护数字/缩写格式不被破坏）；如产品后续要求全部阿拉伯数字，再实现带字符映射的 ITN 并重新验收。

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

- M8 验收脚本（需本机真实模型权重与 27 条夹具；夹具生成 `scripts/generate_m8_fixtures.py`，详细数据见 [M8 报告](docs/m8-report.md)）：

```powershell
.\.venv312\Scripts\python.exe scripts\generate_m8_fixtures.py
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode fixtures --model 06b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode fixtures --model 17b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode full --model 06b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode full --model 17b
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
docs/               设计、模型评估、开发计划、验收记录、M0/M2/M3/M4/M5/M6/M7/M8/M9 报告与 UAT 修复记录
scripts/            M0 环境脚本、冒烟脚本、M2 ModelScope 真实下载验证脚本、M8 夹具生成与验收脚本、M9 打包脚本
```

> `samples/` 中的大体积音频仅保留在本地，不纳入 Git；`artifacts/`、`.venv312/` 同样被忽略。
