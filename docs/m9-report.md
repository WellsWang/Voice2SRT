# Voice2SRT M9 打包与交付（P1）实施与验证报告

- 版本：v1.0
- 日期：2026-12-22
- 状态：**M9 已完成（目录式打包 + 真实模型干净环境冒烟通过）**
- 对应计划：[开发计划](development-plan.md) M9（T9.1–T9.2，P1）
- 相关文档：[验收记录](acceptance.md)（v1.3）、[UAT 修复记录](uat-fixes.md)、[设计文档](design.md)（v1.4）

---

## 1. 完成摘要

| 任务 | 状态 | 交付/结果 |
|---|---|---|
| T9.1 目录式打包 | 完成 | `scripts/build_m9.ps1` 使用 PyInstaller 6.22.3 `--onedir --windowed` 生成 `dist\Voice2SRT\Voice2SRT.exe`；打包内置 Python 3.12.10、PyTorch 2.9.1+cu128/CUDA 运行库、transformers/qwen_asr/onnxruntime、imageio-ffmpeg FFmpeg、Silero VAD ONNX、默认模型清单模板；**不打包模型权重与用户配置** |
| T9.2 干净环境冒烟 | 完成 | 以 `APPDATA`/`LOCALAPPDATA` 指向全新空目录运行 `Voice2SRT.exe --voice2srt-smoke`：首次启动自动生成 `%APPDATA%\Voice2SRT\models.toml` 与 `models.last_good.toml`，发现预置本地模型 `Qwen3-ASR-1.7B（本地）`，通过真实主窗口/控制器/后台线程/流水线/独立阶段子进程完成 30 秒音频转写并写出 13 条字幕 SRT（24.45 s，918 字节，UTF-8 BOM+CRLF，单行无换行）；安装目录 7,306 个文件/5,187,700,411 字节前后逐文件一致（零写入） |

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
  - 修复打包调试中发现的缺失：`nagisa` 数据文件（`nagisa/data/nagisa_v001.*` 需 `--collect-all nagisa`）与动态依赖 `six`（`--hidden-import six`），否则打包后的 ASR 子进程加载模型时报 `No module named 'six'`。

### 2.2 产物

```text
dist\Voice2SRT\
├─ Voice2SRT.exe                 80,279,188 字节
└─ _internal\                    PyInstaller onedir 运行时与资源
   ├─ resources\vad\silero_vad.onnx
   ├─ resources\models.default.toml
   ├─ imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe
   ├─ qwen_asr\...\korean_dict_jieba.dict
   ├─ nagisa\data\nagisa_v001.*
   ├─ torch\lib\*.dll (CUDA 12.8/cuDNN 等)
   └─ ...
```

| 项目 | 值 |
|---|---|
| 目录总大小 | **5,187,700,411 字节 ≈ 4,947.4 MiB**（7,306 个文件） |
| `Voice2SRT.exe` SHA256 | `FE891BD9CB4954C2F696B354C7E33A31693F00FF4D6F9E869E83AA50FC7AE7F5` |
| 打包工具 | PyInstaller 6.22.3（hooks-contrib 2026.11）、Python 3.12.10、PyTorch 2.9.1+cu128 |
| 发行形态 | 目录式（onedir），无需 Python 环境；整个 `dist\Voice2SRT` 目录一起分发 |
| 模型权重/用户配置 | **未打入包**；`*.safetensors/*.bin/*.pt/*.pth` 数量 = 0；运行时读写 `%APPDATA%\Voice2SRT`、`%LOCALAPPDATA%\Voice2SRT` |
| 输出位置 | `artifacts/m9/...`（本地证据，不纳入 Git）；`dist/`、`build/` 已在 `.gitignore` |

## 3. 冒烟验证结果

### 3.1 当前用户环境真实运行

命令（正常用户目录，已有本地 `Qwen3-ASR-1.7B（本地）` + 对齐器）：

```powershell
Start-Process -FilePath "dist\Voice2SRT\Voice2SRT.exe" -ArgumentList `
  '--voice2srt-smoke "C:\Users\wells\AppData\Local\Voice2SRT\m0_work\sample_120s_30s.wav" "artifacts\m9\real_env\out" "artifacts\m9\real_env\smoke_result.json"' -Wait
```

结果：`success=true`，退出码 0，墙钟 51.2 s，应用内耗时 48.41 s；30.000 秒 WAV（480,000 采样）→ 1 个分块、16 个 VAD 语音段 → 真实 1.7B ASR 子进程 → 退出 → 真实对齐子进程 → 13 条字幕、918 字节 SRT，UTF-8 BOM + CRLF，单行条目 0 换行，临时工作区清理；日志为中文正常状态/进度/写出信息。

### 3.2 干净用户目录冒烟（T9.2）

模拟全新用户：`APPDATA`、`LOCALAPPDATA` 指向 `artifacts\m9\clean_env\AppData\...` 全新空目录，将 `%LOCALAPPDATA%\Voice2SRT\models` 目录联接（junction）到已预置的本地模型目录（`Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B`，不复制权重、不重新下载）；复制 30 秒 `e2e_clip.wav` 到干净目录。结果：

- `%APPDATA%\Voice2SRT\models.toml` 与 `models.last_good.toml` **首次启动自动生成**（内容来自内置模板，2,343/1,332 字节）；
- 模型下拉识别到本地 `Qwen3-ASR-1.7B（本地）`（0.6B 未在本机管理目录，显示未下载），smoke 自动回退选择本地模型；
- 真实转写成功：墙钟 26.1 s，应用内耗时 24.45 s，13 条字幕、918 字节 SRT（`artifacts\m9\clean_env\out\e2e_clip.srt`），UTF-8 BOM + CRLF，单行无换行；
- 安装目录前后快照一致：7,306 个文件、5,187,700,411 字节、逐路径+大小完全相同（**安装目录零写入**）；
- 日志写入 `%LOCALAPPDATA%\Voice2SRT\logs\voice2srt.log`；`%LOCALAPPDATA%\Voice2SRT\temp` 无残留工作区；
- 运行时仅额外在干净用户 `%APPDATA%\NVIDIA\ComputeCache` 写入 CUDA 驱动缓存（正常驱动行为，不在安装目录）；
- 打包 exe 的 ASR/对齐阶段通过 `--voice2srt-stage` 自派生子进程成功运行（证明 frozen 阶段调度生效，无 `python -m` 依赖）；
- 未在本机重复执行 4.7 GB 真实下载流程（按计划 T9.2 允许“或使用预置模型目录”）；下载确认/进度/取消/重试/续跑由既有 FakeInstaller 测试、M2 真实 ModelScope 验证脚本与 M7 控制器集成测试覆盖。

### 3.3 自动化与资源检查

- `pytest -m "not gpu" -q` → **575 passed, 1 deselected**（M8/UAT 569 + 新增 `tests/test_packaging.py` 6 项：源码/frozen 阶段命令、显式解释器覆盖、main 阶段/冒烟参数校验、内置资源存在性）。
- `compileall voice2srt tests scripts main.py` → 通过。
- 打包内资源确认：`_internal/resources/vad/silero_vad.onnx`（2,204,103 B）、`_internal/resources/models.default.toml`（2,343 B）、FFmpeg（105,423,872 B）、nagisa 数据文件均存在；`install_model_weights=0`。
- PyInstaller 警告中的可选模块（`torch_xla`、`vllm`、部分 sklearn/scipy 懒加载项、pycparser 表等）未在真实冒烟路径触发；真实 ASR/对齐/UI 路径已通过运行验证。

## 4. 使用与故障排查

### 4.1 启动打包版

```powershell
.\dist\Voice2SRT\Voice2SRT.exe
```

- 必须保持整个 `dist\Voice2SRT` 文件夹完整（`Voice2SRT.exe` 与 `_internal` 同级）；不要只复制 exe。
- 首次启动自动生成 `%APPDATA%\Voice2SRT\models.toml`；模型存放 `%LOCALAPPDATA%\Voice2SRT\models\<component>\<version>\`；日志 `%LOCALAPPDATA%\Voice2SRT\logs\voice2srt.log`。
- 预置离线模型：把已下载的组件目录放入 `%LOCALAPPDATA%\Voice2SRT\models\`（含 `complete.json` 与权重），或在界面中按提示确认下载。
- 卸载/升级：直接删除或替换 `dist\Voice2SRT` 目录不会删除 `%APPDATA%`/`%LOCALAPPDATA%` 下的配置、日志与模型；如需彻底清理用户数据，手工删除这两个目录下的 `Voice2SRT` 文件夹。

### 4.2 非交互冒烟诊断

```powershell
Voice2SRT.exe --voice2srt-smoke <audio.mp3|wav> <output_dir> <result.json> [model_id]
```

该模式创建正常主窗口并经相同控制器启动真实流水线（无模态文件对话框），把结果写入 JSON（包含 `frozen`、路径、模型、字幕条数、字节数、BOM/CRLF、多行条目数、最近日志）；适合打包回归与故障定位。正常用户直接双击/运行无参数 `Voice2SRT.exe`。

### 4.3 重新打包

```powershell
uv pip install --python .venv312\Scripts\python.exe pyinstaller
powershell -ExecutionPolicy Bypass -File scripts\build_m9.ps1 -Clean
```

### 4.4 已知限制

- 打包体积约 **4.95 GiB**：主要来自 PyTorch CUDA 12.8 运行库、cuDNN、transformers/scipy/sklearn/librosa 等；目录式启动无需解压，冷启动约 2 秒。
- 未做代码签名与自定义图标：Windows SmartScreen 可能提示未知发布者。
- 本交付是目录式 onedir，不是安装器/卸载器；更新时替换目录即可，用户数据目录独立保留。
- 本机当前“预置模型”为 `Qwen3-ASR-1.7B` + 对齐器（管理目录中 0.6B 已不在，源码/验收脚本仍可从 `m0_models_ms` 回退）；如需 0.6B 打包验证可重新下载后按上述步骤复跑。
- 真实下载流程未在打包版重新下载 4.7 GB 权重；相关逻辑与源码版相同，且已有 M2/M7/控制器测试覆盖。

## 5. 退出标准复核

| M9 退出标准 | 结果 | 证据 |
|---|---|---|
| 打包产物在目标 Windows 机器可启动并完成一次真实转写（或使用已下载模型目录离线完成） | **通过** | 打包 exe 在当前环境与干净用户目录均完成真实 1.7B + 对齐器 30 秒音频转写并写出有效 SRT（13 条、918 B） |
| 模型权重、缓存和用户配置不写入安装目录；卸载/升级不误删 `%APPDATA%` 配置 | **通过** | 安装目录 7,306 文件/5,187,700,411 字节前后一致；权重数 0；配置/日志/模型全部在 `%APPDATA%`/`%LOCALAPPDATA%`；删除/替换 dist 不影响用户目录 |
| PyTorch 体积/兼容问题导致延期时需记录并交付源码环境+启动脚本 | 未触发 | 实际完成 onedir 打包与冒烟；同时保留源码 `.venv312 + main.py` 运行方式 |
| README/文档记录已知限制与故障排查 | **通过** | 本文 + README 启动/打包/故障排查章节 |
