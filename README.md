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

## 代码依赖说明

### 运行环境要求

- **Windows 10/11 x64 桌面会话**：Tkinter 界面需要可用的桌面与 Tcl/Tk。
- **官方 python.org Python 3.12**（必须自带 Tcl/Tk；uv 独立 CPython 在 Windows 上缺少 Tcl/Tk 脚本库，无法创建 Tk 窗口）。
- **uv**：创建虚拟环境和安装依赖；Python 包与项目环境隔离在 `.venv312/`。
- **NVIDIA 显卡与驱动**：CUDA 12.8 版 PyTorch wheel（实测 RTX 5060 Laptop GPU 8GB、驱动 616.56；目标显卡 sm_120 需要 cu128 构建）。没有 NVIDIA 显卡时可以启动界面，但真实本地 GPU 推理需要兼容的 NVIDIA 环境。
- **网络**：仅首次建立环境、下载依赖和模型时需要；模型下载完成后识别/对齐推理完全离线。

### Python 直接依赖

以下依赖由 `scripts/setup_dev_env.ps1` 自动安装；`pyproject.toml` 与 `scripts/requirements-m0.txt` 为声明入口，完整解析版本见 `scripts/requirements-m0.lock.txt`。

| 依赖 | 版本 | 用途 |
|---|---|---|
| `torch` / `torchaudio` | `2.9.1` / `2.9.1`（PyTorch cu128 源，实际 `2.9.1+cu128`） | Qwen3-ASR 与对齐模型推理；CUDA 12.8 / cuDNN 9.10.x（RTX 5060 sm_120 支持） |
| `numpy` | `>=2.0`（锁文件 `2.5.5`） | 音频 PCM、特征与数值计算 |
| `qwen-asr` | `0.0.6` | Qwen3-ASR / Qwen3-ForcedAligner 本地推理包装 |
| `transformers` | `4.57.6` | 模型加载、tokenizer 与推理后端 |
| `accelerate` | `1.12.0` | 模型设备加载辅助 |
| `modelscope` | `1.40.3` | 模型下载（首选源） |
| `hf-xet` | `1.8.2` | Hugging Face 下载辅助（备用源） |
| `onnxruntime` | `1.32.0` | 内置 Silero VAD（ONNX CPU） |
| `imageio-ffmpeg` | `0.8.2` | 随包 FFmpeg（`ffmpeg-win-x86_64-v9.0.2.exe`）音频解码 |
| `psutil` | `7.2.2` | 进程/资源/阶段指标辅助 |
| `pytest` | `9.2.0` | 自动化测试（含 `gpu` 慢测标记） |
| `pyinstaller` | `6.22.3` | 打包（`packaging` 可选依赖，仅构建发行包需要） |

间接依赖（由 `qwen-asr` 等自动安装，锁文件中有完整列表）主要包括 `librosa`、`soundfile`、`nagisa`、`soynlp`、`scipy`、`scikit-learn`、`pillow` 等；这些不直接写在项目源码中。`scripts/requirements-m0.txt` 中还包含 `pytest`（开发测试）。

### 内置资源与外部数据

- 随仓库/打包内置：`resources/vad/silero_vad.onnx`（Silero VAD）、`resources/models.default.toml`（默认模型清单模板）、`resources/vad/LICENSE` 等。
- **不随仓库或安装包分发**：模型权重（约 0.6B ≈ 1.9 GB、1.7B ≈ 4.7 GB、对齐器 ≈ 1.8 GB，以实际仓库为准）。首次下载后存放于 `%LOCALAPPDATA%\Voice2SRT\models\<component>\<version>\`。
- 用户配置：`%APPDATA%\Voice2SRT\models.toml`（首次启动自动生成）与可选 `settings.toml`（如 `cuda_runtime_dir`、`split_on_punctuation`、`single_line`）。
- 日志：`%LOCALAPPDATA%\Voice2SRT\logs\voice2srt.log`；临时工作区：`%LOCALAPPDATA%\Voice2SRT\temp\`（任务结束自动清理）。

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
- 重新打包见下方 [打包方法](#打包方法)。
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

## 开发环境配置

### 一键建立开发环境（推荐）

在仓库根目录打开 PowerShell（或直接双击 `scripts\setup_dev_env.cmd`）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_dev_env.ps1
```

脚本会自动完成：

1. 检查 `uv` 和官方 python.org Python 3.12（验证能创建 Tk 窗口）；若缺失且系统有 `winget`，自动按当前用户安装 `astral-sh.uv` 和 `Python.Python.312`；
2. 创建/复用独立虚拟环境 `.venv312`；
3. 从 PyTorch cu128 源安装 `torch==2.9.1`、`torchaudio==2.9.1`；
4. 安装 `scripts/requirements-m0.txt`（qwen-asr、transformers、modelscope、onnxruntime、imageio-ffmpeg、pytest 等）与 `pyinstaller==6.22.3`；
5. 以可编辑模式安装当前仓库 `-e .`；
6. 验证关键模块、Tk 与 CUDA 可用性（无 CUDA 时仅警告，不阻止界面开发）。

常用参数：

```powershell
# 重建 .venv312（删除旧虚拟环境后重新安装；需确认无进程占用）
powershell -ExecutionPolicy Bypass -File scripts\setup_dev_env.ps1 -Recreate
# 不自动通过 winget 安装 uv/Python，仅检查并报错提示
powershell -ExecutionPolicy Bypass -File scripts\setup_dev_env.ps1 -SkipPrerequisiteInstall
# 建立完成后运行非 GPU 测试集
powershell -ExecutionPolicy Bypass -File scripts\setup_dev_env.ps1 -RunTests
```

> `scripts\setup_dev_env.cmd` 是双击友好的包装器，结束后会暂停显示结果；在终端中建议直接用 `.ps1`。旧脚本 `scripts/setup_m0_env.ps1` 保留用于 M0 复现（不安装 PyInstaller、不自动检查/安装前置工具），日常开发请使用 `setup_dev_env.ps1`。

### 手动建立环境（等价步骤）

需要已安装 `uv` 与官方 Python 3.12（含 Tk）：

```powershell
# 1) 创建虚拟环境（如系统同时安装多个 Python，可用 -p 指定官方 3.12 路径）
uv venv --python 3.12 .venv312
$py = ".\.venv312\Scripts\python.exe"

# 2) 安装 CUDA 12.8 版 PyTorch
uv pip install --python $py "torch==2.9.1" "torchaudio==2.9.1" --index-url https://download.pytorch.org/whl/cu128

# 3) 安装运行依赖、测试与打包工具
uv pip install --python $py -r scripts\requirements-m0.txt
uv pip install --python $py "pyinstaller==6.22.3"

# 4) 可编辑安装项目（不重复解析依赖）
uv pip install --python $py --no-deps --no-build-isolation -e .
```

依赖版本锁定清单见 `scripts/requirements-m0.lock.txt`；M8/M9 验收与打包脚本依赖本环境。若 PowerShell 提示无法运行脚本，请使用上面的 `-ExecutionPolicy Bypass` 方式。

### 运行与测试

```powershell
# 源码启动应用
.\.venv312\Scripts\python.exe main.py

# 默认测试（无 GPU、无模型权重、无网络）
.\.venv312\Scripts\python.exe -m pytest -m "not gpu" -q

# 本地已有真实模型权重与 30 秒样例时的 GPU 慢测（缺失时自动跳过）
.\.venv312\Scripts\python.exe -m pytest tests/gpu -m gpu -q -s
```

M8 验收脚本（需本机真实模型权重与 27 条夹具；夹具生成 `scripts/generate_m8_fixtures.py`，详细数据见 [M8 报告](docs/m8-report.md)）：

```powershell
.\.venv312\Scripts\python.exe scripts\generate_m8_fixtures.py
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode fixtures --model 06b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode fixtures --model 17b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode full --model 06b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode full --model 17b
```

## 打包方法

打包使用 PyInstaller 6.22.3（由开发环境脚本安装；也可手动 `uv pip install --python .venv312\Scripts\python.exe pyinstaller==6.22.3`）。所有产物位于 `dist\`（已 `.gitignore`，不纳入版本库），构建中间目录位于 `build\m9\`。

### 1. 完整版（内置 CUDA/cuDNN，开箱即用）

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_m9.ps1 -Clean
```

- 产物：`dist\Voice2SRT\Voice2SRT.exe` + `_internal\`，约 **4,720.9 MiB**。
- 采用 PyInstaller `--onedir --windowed`；内置 Python 3.12、PyTorch 2.9.1+cu128 及 CUDA/cuDNN 运行库、transformers/qwen_asr、onnxruntime、FFmpeg、Silero VAD 与默认模型模板；
- 安全排除运行时未加载的 `av`、`numba`、`llvmlite`、`pandas`、`torchaudio`（-226.5 MiB）；不打包模型权重与用户配置；
- 打包时包含 frozen 阶段子进程入口（`--voice2srt-stage`）与非交互冒烟入口（`--voice2srt-smoke`）。

### 2. 完整版 + 轻量版 + 外置 GPU 运行库包

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_m9.ps1 -Clean -ExternalCuda
```

- 先构建完整版，再由 `scripts/prepare_m9_cuda_runtime.py` 复制并拆分：
  - `dist\Voice2SRT`：完整版（约 4,720.9 MiB）；
  - `dist\Voice2SRT-lite`：轻量版，约 **1,678.1 MiB**，保留 PyTorch 核心 DLL（`torch_cuda.dll` 等），移出 24 个 CUDA/cuDNN DLL；
  - `dist\Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9`：外置运行库包，约 **3,042.8 MiB**，含 24 个 CUDA/cuDNN DLL + `runtime_manifest.json`（固定匹配 `torch 2.9.1+cu128` / CUDA 12.8 / cuDNN 9.10.2）。
- 轻量版运行时自动查找同级运行库包、`%LOCALAPPDATA%\Voice2SRT\runtimes\...`、`settings.toml` 的 `cuda_runtime_dir`、环境变量 `VOICE2SRT_CUDA_DIR` 或匹配的全局 CUDA 12.8 + cuDNN 9；缺失时给出中文安装提示，不静默回退 CPU。详见 [M9 打包与交付报告](docs/m9-report.md)。
- 仅想生成完整版时使用上面的第 1 条命令；只更新代码后重复构建也可保留 `-Clean` 以避免旧文件残留。

### 3. 打包后冒烟验证

```powershell
# 完整版 / 轻量版（使用真实模型目录与 30 秒左右样例）
.\dist\Voice2SRT\Voice2SRT.exe --voice2srt-smoke <audio.mp3|wav> <output_dir> <result.json> [model_id]
.\dist\Voice2SRT-lite\Voice2SRT.exe --voice2srt-smoke <audio.mp3|wav> <output_dir> <result.json> [model_id]
```

该命令创建正常主窗口并经真实控制器/流水线执行非交互转写，输出 JSON 报告（包含 `success`、模型、字幕条数、字节数、BOM/CRLF、多行数、错误与最近日志）。轻量版需要运行库包可用；详细验证数据与已知限制见 [M9 打包与交付报告](docs/m9-report.md)。

### 4. 打包注意事项

- 必须在已建立的 `.venv312` 开发环境中运行；打包前建议先跑 `pytest -m "not gpu" -q`。
- `dist\Voice2SRT` / `dist\Voice2SRT-lite` 目录必须整体分发（`Voice2SRT.exe` 与 `_internal` 保持同级），不要只复制 exe。
- 模型权重、用户配置、日志不写入安装目录：模型在 `%LOCALAPPDATA%\Voice2SRT\models\`，配置在 `%APPDATA%\Voice2SRT\`。
- Windows 未做代码签名：SmartScreen 可能提示未知发布者；目录式交付无安装器/卸载器，删除/替换 dist 目录不影响用户配置与模型。
- 构建日志、依赖收集项（`--collect-all qwen_asr/imageio_ffmpeg/nagisa`、hidden imports、安全排除项）见 `scripts/build_m9.ps1`；轻量版外置运行库由 `scripts/prepare_m9_cuda_runtime.py` 生成。

## 许可证

本项目采用 **GNU General Public License v3.0（GPL-3.0-only）** 许可证，完整法律条款见 [LICENSE](LICENSE)。

- 你可以自由使用、研究、修改和分发本软件；
- 分发本软件或衍生作品时，须遵守 GPLv3 关于保留许可证与版权声明、提供对应源码以及以相同许可证共享衍生作品等要求；
- 本软件按“现状”提供，不附带任何明示或暗示的担保，详见 LICENSE 第 15、16 条。

第三方依赖（PyTorch、Qwen3-ASR、Transformers、ONNX Runtime、FFmpeg、Silero VAD 等）遵循各自项目的许可证；内置资源 `resources/vad/` 另附原始 `LICENSE` 与来源说明。模型权重不随本仓库分发，其使用须同时遵守对应模型发布方的许可条款。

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
scripts/            一键开发环境脚本（setup_dev_env.ps1/.cmd）、M0 脚本、冒烟脚本、M2 下载验证、M8 夹具与验收脚本、M9 打包与 CUDA 运行库拆分脚本
```

> `samples/` 中的大体积音频仅保留在本地，不纳入 Git；`artifacts/`、`.venv312/` 同样被忽略。
