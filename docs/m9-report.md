# Voice2SRT M9 打包与交付（P1）实施与验证报告

- 版本：v1.2
- 日期：2026-12-22
- 状态：**M9 已完成（完整版 + 安全瘦身轻量版 + 外置 GPU 运行库包 + 真实模型干净环境冒烟通过）**
- 对应计划：[开发计划](development-plan.md) M9（T9.1–T9.2，P1）
- 相关文档：[验收记录](acceptance.md)（v1.3）、[UAT 修复记录](uat-fixes.md)、[设计文档](design.md)（v1.4）

---

## 1. 完成摘要

| 任务 | 状态 | 交付/结果 |
|---|---|---|
| T9.1 目录式打包 | 完成（完整版 + 轻量版 + 外置运行库） | `scripts/build_m9.ps1` 使用 PyInstaller 6.22.3 `--onedir --windowed` 生成完整版 `dist\Voice2SRT\Voice2SRT.exe`（4,720.9 MiB）；`-ExternalCuda` 再通过 `scripts/prepare_m9_cuda_runtime.py` 生成轻量版 `dist\Voice2SRT-lite`（**1,678.1 MiB**）和匹配的 `dist\Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9`（**3,042.8 MiB**，24 个 CUDA/cuDNN DLL + `runtime_manifest.json`）；`voice2srt/gpu_runtime.py` 在启动/执行前检测并注册外部运行库，缺失时给出中文安装提示；**不打包模型权重与用户配置** |
| T9.2 干净环境冒烟 | 完成 | 以全新 `APPDATA`/`LOCALAPPDATA` 空目录 + 预置本地 `Qwen3-ASR-1.7B` 模型：完整版与轻量版（自动发现同级运行库包）均真实转写 30 秒 `e2e_clip.wav` 成功，输出 13 条字幕/918 字节 SRT（UTF-8 BOM+CRLF，单行无换行）；首次启动自动生成 `models.toml`/`models.last_good.toml`；安装目录零写入；移走运行库包后轻量版 0.11 s 内给出缺少 CUDA 12.8/cuDNN 9 运行库的中文安装提示且不生成 SRT |

## 2. 打包实现

### 2.1 代码适配

- `main.py`：新增 frozen 子进程阶段入口 `--voice2srt-stage <asr|align>`（复用 `voice2srt.workers.asr_stage/align_stage.main`，不加载 Tk/GUI），以及打包冒烟入口 `--voice2srt-smoke <audio> <output_dir> <result.json> [model_id]`；普通启动仍直接进入 `voice2srt.app.main()`。
- `voice2srt/workers/stage_runner.py`：新增 `build_stage_command()`；源码环境仍用 `python -m voice2srt.workers.<stage>_stage`，PyInstaller frozen 环境改用 `[sys.executable, "--voice2srt-stage", stage, ...]`，保持 ASR/对齐阶段独立子进程隔离（ASR 进程退出后才启动对齐进程）。
- `voice2srt/app.py`：新增 `run_smoke()`，创建正常 `MainWindow`（真实 Tk 事件循环、控件、控制器、后台线程与真实流水线），将模态错误框替换为记录，选择已本地模型并调用与“开始生成”相同的 `AppController.request_start()` 路径，最后写出 JSON 报告并关闭窗口。
- `resources` 路径：`audio/vad.py` 与 `models/catalog_loader.py` 已有 `sys._MEIPASS` 查找逻辑，本次验证打包路径下能正确找到 `resources/vad/silero_vad.onnx` 与 `resources/models.default.toml`。
- 新增 `scripts/build_m9.ps1`：固定 PyInstaller 6.22.3 构建命令与资源收集项：
  - `--add-data "$root\resources;resources"`（VAD + 默认模型模板）
  - `--collect-all qwen_asr`、`--collect-all imageio_ffmpeg`、`--collect-all nagisa`
  - hidden imports `onnxruntime`、`soundfile`、`librosa`、`soynlp`、`nagisa`、`six`
  - 安全瘦身排除项：`--exclude-module av --exclude-module numba --exclude-module llvmlite --exclude-module pandas --exclude-module torchaudio`（依据：真实模型运行时模块监控与导入链确认这些包在 ASR/对齐/UI 路径未被加载；同时确认 `torch/lib` 中所有 CUDA/cuDNN DLL 均被 `torch_cuda` 等加载，因此**不裁减任何 CUDA DLL**）
  - 修复打包调试中发现的缺失：`nagisa` 数据文件（`nagisa/data/nagisa_v001.*` 需 `--collect-all nagisa`）与动态依赖 `six`（`--hidden-import six`），否则打包后的 ASR 子进程加载模型时报 `No module named 'six'`。

### 2.2 产物

```text
dist\
├─ Voice2SRT\                               完整版（内置全部 CUDA/cuDNN，4,720.9 MiB）
│  ├─ Voice2SRT.exe
│  └─ _internal\...
├─ Voice2SRT-lite\                          轻量版（不含 CUDA/cuDNN DLL，1,678.1 MiB）
│  ├─ Voice2SRT.exe
│  └─ _internal\torch\lib\ (仅 PyTorch 核心 DLL，如 torch_cuda.dll/torch_cpu.dll)
└─ Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9\   外置 GPU 运行库包（3,042.8 MiB）
   ├─ runtime_manifest.json
   ├─ cublas64_12.dll / cublasLt64_12.dll / cudart64_12.dll
   ├─ cudnn*64_9.dll (8 个)
   ├─ cufft64_11.dll / cufftw64_11.dll / cusolver*.dll / cusparse64_12.dll / curand64_10.dll
   └─ nvrtc*/nvJitLink*/cupti*/nvperf*/nvToolsExt*
```

| 项目 | 完整版 | 轻量版 | 外置运行库包 |
|---|---:|---:|---:|
| 目录大小 | **4,950,269,533 字节 ≈ 4,720.9 MiB**（7,130 文件） | **1,759,657,117 字节 ≈ 1,678.1 MiB**（7,106 文件） | **3,190,616,647 字节 ≈ 3,042.8 MiB**（24 DLL + manifest） |
| `Voice2SRT.exe` | 73,219,906 字节，SHA256 `2D8E152F0E90C423A0E3ADC11EF573032D3D5D894C03DF1779A3A0650985B488` | 同左（同一构建） | — |
| CUDA/cuDNN DLL | 内置 | **0 个（全部外置）**，保留 `torch_cuda.dll` 等核心 | 24 个必需 DLL + `runtime_manifest.json`（含每个文件大小/SHA256） |
| 版本锁定 | PyTorch 2.9.1+cu128 / CUDA 12.8 / cuDNN 9.10.2 | 同左 + 需外置/全局运行库 | `runtime_id=cuda12.8-cudnn9`、`cuda_version=12.8`、`cudnn_version=9.10.2`、`torch_build=2.9.1+cu128` |
| 打包工具 | PyInstaller 6.22.3（hooks-contrib 2026.11）、Python 3.12.10 | 同左（由完整版复制后拆分） | `scripts/prepare_m9_cuda_runtime.py` |
| 模型权重/用户配置 | **未打入包**；权重数量 0；运行时读写 `%APPDATA%\Voice2SRT`、`%LOCALAPPDATA%\Voice2SRT` | 同左 | — |

> 安全排除仍保留：`av/numba/llvmlite/pandas/torchaudio`；真实推理加载的全部 CUDA/cuDNN DLL 在轻量版中完整移入运行库包，不删减任何 CUDA 功能。

## 3. 冒烟验证结果

### 3.1 当前用户环境真实运行（瘦身前后）

瘦身前（v1.0 记录）：正常用户目录本地 `Qwen3-ASR-1.7B（本地）` + 对齐器，30 秒 WAV → 13 条字幕、918 字节 SRT，墙钟 51.2 s/应用内 48.41 s。

安全瘦身后（当前 `dist\Voice2SRT`）：干净用户目录冒烟通过（见 3.2），同样真实 `Qwen3-ASR-1.7B` + 对齐器、13 条字幕、918 字节 SRT（`artifacts\m9\clean_env_slim\out\e2e_clip.srt`），墙钟 46.1 s/应用内 43.86 s；日志状态/进度/写出正常。

### 3.2 干净用户目录冒烟（T9.2，瘦身后当前产物）

模拟全新用户：`APPDATA`、`LOCALAPPDATA` 指向 `artifacts\m9\clean_env_slim\AppData\...` 全新空目录，将 `%LOCALAPPDATA%\Voice2SRT\models` 目录联接（junction）到已预置的本地模型目录（`Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B`，不复制权重、不重新下载）；复制 30 秒 `e2e_clip.wav` 到干净目录。结果：

- `%APPDATA%\Voice2SRT\models.toml` 与 `models.last_good.toml` **首次启动自动生成**（内容来自内置模板，2,343/1,332 字节）；
- 模型下拉识别到本地 `Qwen3-ASR-1.7B（本地）`（0.6B 未在本机管理目录，显示未下载），smoke 自动回退选择本地模型；
- 真实转写成功：墙钟 46.1 s，应用内耗时 43.86 s，13 条字幕、918 字节 SRT（`artifacts\m9\clean_env_slim\out\e2e_clip.srt`），UTF-8 BOM + CRLF，单行无换行；
- 安装目录前后快照一致：7,130 个文件、4,950,258,277 字节、逐路径+大小完全相同（**安装目录零写入**）；
- 日志写入 `%LOCALAPPDATA%\Voice2SRT\logs\voice2srt.log`；`%LOCALAPPDATA%\Voice2SRT\temp` 无残留工作区；
- 运行时仅额外在干净用户 `%APPDATA%\NVIDIA\ComputeCache` 写入 CUDA 驱动缓存（正常驱动行为，不在安装目录）；
- 打包 exe 的 ASR/对齐阶段通过 `--voice2srt-stage` 自派生子进程成功运行（证明 frozen 阶段调度生效，无 `python -m` 依赖）；
- 未在本机重复执行 4.7 GB 真实下载流程（按计划 T9.2 允许“或使用预置模型目录”）；下载确认/进度/取消/重试/续跑由既有 FakeInstaller 测试、M2 真实 ModelScope 验证脚本与 M7 控制器集成测试覆盖。

### 3.2.1 安全瘦身依据与结果

- 真实冒烟时监控所有 `Voice2SRT.exe` 进程（主进程 + ASR/对齐子进程）加载模块：`torch/lib` 下全部 CUDA/cuDNN DLL 均被加载（`torch_cuda`、cuBLAS、cuDNN、cuFFT、cuSolver、cuSparse、cuRAND、NVRTC/NVJitLink 等），因此 CUDA 运行库**一个也未删除**。
- 导入链与运行时监控确认 `numba`、`llvmlite`、`pandas`、`av`、`torchaudio` 在应用 ASR/对齐/UI 路径均未导入/加载（`qwen_asr` 传输的是已解码 16 kHz numpy 音频，不触发 librosa/numba），故通过 `--exclude-module` 安全排除。
- 结果：目录 7,306→7,130 个文件、4,947.4→**4,720.9 MiB**（-226.5 MiB，约 -4.6%）；`Voice2SRT.exe` 80,279,188→73,208,650 字节；真实 GPU 冒烟通过，功能无变化。

### 3.3 外挂 CUDA 运行库（轻量版）验证

- **POC**：在 `.venv312` 中把 24 个 CUDA/cuDNN DLL（3,042.8 MiB）移至外部目录，`os.add_dll_directory()` + `PATH` 注册后导入 `torch 2.9.1+cu128`：`torch.cuda.is_available() == True`，RTX 5060 Laptop GPU 上完成 bf16 矩阵运算，验证外置加载机制可行。
- **运行库检测/注册实现**（`voice2srt/gpu_runtime.py`）：
  - 不导入 torch，检查 `torch/lib` 是否内置全部 24 个 DLL；轻量版无内置时按顺序查找：
    1. `settings.toml` 的 `cuda_runtime_dir`；
    2. 环境变量 `VOICE2SRT_CUDA_DIR`（可用 `os.pathsep` 指定多个目录）；
    3. `%LOCALAPPDATA%\Voice2SRT\runtimes\cuda12.8-cudnn9`；
    4. `%LOCALAPPDATA%\Voice2SRT\runtimes\Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9`；
    5. 程序目录及上一级目录下的 `Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9`、`runtime\cuda12.8-cudnn9`；
    6. 已有全局 CUDA 12.8 + cuDNN 9：`CUDA_PATH` / `CUDA_PATH_V12_8` / `CUDNN_PATH` / `CUDNN_HOME` / `CUDNN_ROOT` / `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin` 与 `C:\Program Files\NVIDIA\CUDNN\v9*\bin`（支持 CUDA bin 与 cuDNN bin 分目录组合）。
  - 若运行库目录带 `runtime_manifest.json`，校验 `runtime_id`、必需 DLL 与文件大小；版本不匹配给出中文提示。
  - 同时检查 NVIDIA 驱动（`nvcuda.dll`/`nvidia-smi`）；缺失驱动或运行库时抛出 `GpuRuntimeError`，由主界面“处理失败”对话框展示中文安装指引（包含目标目录、配置方式、缺失 DLL 列表、完整版替代方案），不静默回退 CPU，也不生成 SRT。
  - 找到外部运行库后在导入 torch 前调用 `os.add_dll_directory()`/更新当前进程 `PATH`，并把解析目录通过 `VOICE2SRT_CUDA_DIR` 传递给 ASR/对齐阶段子进程；`main.py --voice2srt-stage` 在导入 stage 模块前先调用 `configure_cuda_runtime()`。
- **轻量版 + 同级运行库包真实冒烟**（全新 `APPDATA`/`LOCALAPPDATA` + 本地 1.7B 模型）：成功，退出码 0，墙钟 41.1 s，应用内 38.23 s，13 条字幕/918 字节 SRT，UTF-8 BOM+CRLF，单行无换行（`artifacts\m9\clean_env_lite\out\e2e_clip.srt`）。
- **运行时模块监控**：轻量版冒烟加载的 CUDA/cuDNN 模块路径均指向 `dist\Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9\...`（例如 `cublas64_12.dll`、`cublasLt64_12.dll`、`cudnn_engines_precompiled64_9.dll`、`cufft64_11.dll`、`cusparse64_12.dll`、`cusolver64_11.dll`、`nvrtc64_120_0.dll` 等），轻量版包内未加载任何被外置的 CUDA DLL（仅保留核心 `caffe2_nvrtc.dll` 等）。
- **缺失运行库提示测试**：临时移走运行库包后启动轻量版 smoke：退出码 1、耗时 0.11 s，未生成 SRT；错误消息包含“缺少 GPU 运行库：需要 CUDA 12.8 + cuDNN 9.10.x”、预期放置目录、`cuda_runtime_dir`/`VOICE2SRT_CUDA_DIR` 配置说明、缺失的 24 个 DLL 列表及完整版替代方案（`artifacts\m9\clean_env_lite_missing\smoke_result.json`）。
- **完整版回归**：重新构建后的完整版 `dist\Voice2SRT\Voice2SRT.exe` 在当前环境真实 1.7B 冒烟成功（28.1 s 墙钟，13 条字幕/918 字节）。

### 3.4 自动化与资源检查

- `pytest -m "not gpu" -q` → **582 passed, 1 deselected**（M8/UAT 569 + `tests/test_packaging.py` 6 + `tests/test_gpu_runtime.py` 7：内置/外部运行库检测、manifest 版本校验、缺失与驱动缺失提示、配置读取、流水线快速失败）。
- `compileall voice2srt tests scripts main.py` → 通过。
- 打包内资源确认：`_internal/resources/vad/silero_vad.onnx`（2,204,103 B）、`_internal/resources/models.default.toml`（2,343 B）、FFmpeg（105,423,872 B）、nagisa 数据文件均存在；`install_model_weights=0`。
- 轻量版 `torch/lib` 确认 24 个外置 CUDA/cuDNN DLL 全部不在包内、保留 `torch_cuda.dll` 等 PyTorch 核心；运行库包含全部 24 个 DLL + manifest。
- PyInstaller 警告中的可选模块（`torch_xla`、`vllm`、部分 sklearn/scipy 懒加载项、pycparser 表等）未在真实冒烟路径触发；真实 ASR/对齐/UI 路径已通过运行验证。

## 4. 使用与故障排查

### 4.1 启动打包版

完整版（内置 CUDA/cuDNN，开箱即用）：

```powershell
.\dist\Voice2SRT\Voice2SRT.exe
```

轻量版（不含 CUDA/cuDNN DLL，1,678.1 MiB）：

```powershell
.\dist\Voice2SRT-lite\Voice2SRT.exe
```

- 轻量版首次/执行 GPU 转写前需要外置 GPU 运行库包 `Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9`（3,042.8 MiB，含 `runtime_manifest.json`）。默认最简便用法是把轻量版文件夹与运行库包文件夹放在同一父目录（当前 `dist\` 布局即可自动发现），或把运行库包复制到 `%LOCALAPPDATA%\Voice2SRT\runtimes\cuda12.8-cudnn9\`。
- 也支持在 `%APPDATA%\Voice2SRT\settings.toml` 中设置 `cuda_runtime_dir = "D:\\path\\to\\Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9"`，或设置环境变量 `VOICE2SRT_CUDA_DIR`；若系统已安装匹配的全局 **CUDA Toolkit 12.8 + cuDNN 9.10.x**，可设置 `CUDA_PATH` / `CUDNN_PATH` 或把 cuDNN DLL 放入 CUDA bin。
- 版本要求：轻量版 PyTorch 为 `2.9.1+cu128`，因此运行库必须是 **CUDA 12.8 ABI + cuDNN 9.x（打包包为 9.10.2）**，NVIDIA 驱动需支持 CUDA 12.8（当前 616.56 满足；一般需 570 系列或更新）。CUDA 11/13 或 cuDNN 8 不兼容；全局/外部同代运行库可被其他匹配 ABI 的应用复用，应用通过显式目录加载，不修改系统 PATH。
- 缺失运行库或驱动时，点击“开始生成”后会弹出中文错误提示，说明所需版本、放置/选择目录、配置项与缺失 DLL，不静默改用 CPU；安装后重试即可。
- 必须保持整个程序文件夹完整（`Voice2SRT.exe` 与 `_internal` 同级）；不要只复制 exe。
- 首次启动自动生成 `%APPDATA%\Voice2SRT\models.toml`；模型存放 `%LOCALAPPDATA%\Voice2SRT\models\<component>\<version>\`；日志 `%LOCALAPPDATA%\Voice2SRT\logs\voice2srt.log`。
- 预置离线模型：把已下载的组件目录放入 `%LOCALAPPDATA%\Voice2SRT\models\`（含 `complete.json` 与权重），或在界面中按提示确认下载。
- 卸载/升级：直接删除或替换 `dist\Voice2SRT`/`dist\Voice2SRT-lite` 目录不会删除 `%APPDATA%`/`%LOCALAPPDATA%` 下的配置、日志与模型；外置运行库包可独立保留/复用。

### 4.2 非交互冒烟诊断

```powershell
Voice2SRT.exe --voice2srt-smoke <audio.mp3|wav> <output_dir> <result.json> [model_id]
```

该模式创建正常主窗口并经相同控制器启动真实流水线（无模态文件对话框），把结果写入 JSON（包含 `frozen`、路径、模型、字幕条数、字节数、BOM/CRLF、多行条目数、最近日志）；适合打包回归与故障定位。正常用户直接双击/运行无参数 `Voice2SRT.exe`。

### 4.3 重新打包

```powershell
uv pip install --python .venv312\Scripts\python.exe pyinstaller
powershell -ExecutionPolicy Bypass -File scripts\build_m9.ps1 -Clean                  # 仅完整版
powershell -ExecutionPolicy Bypass -File scripts\build_m9.ps1 -Clean -ExternalCuda    # 完整版 + 轻量版 + 外置运行库包
```

`-ExternalCuda` 调用 `scripts/prepare_m9_cuda_runtime.py`，后者把完整版复制为轻量版并移出 24 个 CUDA/cuDNN DLL 到 `dist\Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9`，同时生成 `runtime_manifest.json`（runtime_id、CUDA/cuDNN/torch 版本、每个 DLL 的大小与 SHA256）。

### 4.4 已知限制

- 完整版 4,720.9 MiB；轻量版 1,678.1 MiB + 外置运行库包 3,042.8 MiB（按需单独分发/复用）；轻量版仍保留 PyTorch 核心 DLL（`torch_cuda.dll` 861 MiB、`torch_cpu.dll` 251 MiB 等，约 1.13 GiB）。
- 外置运行库版本固定匹配 `torch 2.9.1+cu128`：CUDA 12.8 ABI + cuDNN 9.x（打包包 9.10.2）；CUDA 11/13、cuDNN 8 不兼容。当前本机未安装全局 CUDA Toolkit/cuDNN，外置包由已验证的 PyTorch cu128 运行库拆分生成；如用户使用全局 NVIDIA CUDA Toolkit 12.8 + cuDNN 9.10.x，需保证上面列出的 DLL 在 `CUDA_PATH/bin`/`CUDNN_PATH/bin` 或配置目录中。
- 外置运行库采用显式目录加载，不修改系统 PATH；其他同 ABI 应用可复用该目录，但不会自动对所有应用生效。
- 轻量版未自动下载 3 GB 运行库包（当前通过随附/手动放置目录或配置目录，缺失时有明确中文提示）；自动下载/进度/校验可作为后续增强。
- 未做代码签名与自定义图标：Windows SmartScreen 可能提示未知发布者。
- 本交付是目录式 onedir，不是安装器/卸载器；更新时替换目录即可，用户数据目录独立保留。
- 本机当前“预置模型”为 `Qwen3-ASR-1.7B` + 对齐器（管理目录中 0.6B 已不在，源码/验收脚本仍可从 `m0_models_ms` 回退）；如需 0.6B 打包验证可重新下载后按上述步骤复跑。
- 真实下载流程未在打包版重新下载 4.7 GB 权重；相关逻辑与源码版相同，且已有 M2/M7/控制器测试覆盖。

## 5. 退出标准复核

| M9 退出标准 | 结果 | 证据 |
|---|---|---|
| 打包产物在目标 Windows 机器可启动并完成一次真实转写（或使用已下载模型目录离线完成） | **通过** | 完整版与轻量版（外置运行库）均在干净用户目录用真实 1.7B + 对齐器完成 30 秒音频转写并写出有效 SRT（13 条、918 B）；缺失运行库时给出中文安装提示且不生成 SRT |
| 模型权重、缓存和用户配置不写入安装目录；卸载/升级不误删 `%APPDATA%` 配置 | **通过** | 完整版 7,130 文件/4,950,269,533 字节、轻量版 7,106 文件/1,759,657,117 字节；运行库包 25 文件/3,190,616,647 字节；权重数 0；配置/日志/模型全部在 `%APPDATA%`/`%LOCALAPPDATA%`；删除/替换 dist 不影响用户目录 |
| PyTorch 体积/兼容问题导致延期时需记录并交付源码环境+启动脚本 | 未触发 | 实际完成 onedir 打包与冒烟；同时保留源码 `.venv312 + main.py` 运行方式 |
| README/文档记录已知限制与故障排查 | **通过** | 本文 + README 启动/打包/故障排查章节 |
