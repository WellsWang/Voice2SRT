# Voice2SRT M0 可行性验证报告

- 版本：v1.0
- 日期：2026-12-22
- 结论：**通过（附条件）**
- 对应计划：[开发计划](development-plan.md) M0（T0.1–T0.3）
- 依据文档：[设计文档](design.md)、[模型选择评估](model-selection.md)

> 本报告只记录 M0 的最小验证链路（一个 30 秒片段），不是完整质量验收。完整测试集、断句阈值、标点与数字验收在 M5/M6/M8 进行。

---

## 1. 结论摘要

1. **本机环境可用**：独立 Python 3.12.13 环境安装成功，PyTorch 2.9.1+cu128 可识别 RTX 5060 Laptop 8GB 并执行 CUDA 计算，`qwen-asr`、`transformers`、FFmpeg、ONNX Runtime、Tkinter 均可导入/运行。
2. **两个 ASR 模型与对齐器均可本地离线加载**：`Qwen3-ASR-1.7B`、`Qwen3-ASR-0.6B`、`Qwen3-ForcedAligner-0.6B` 在 30 秒片段上均完成“识别 + 强制对齐”，输出带时间戳文本，未发生 OOM。
3. **关键发现 1：1.7B 不能依赖同进程 `del + empty_cache` 释放显存**。同进程模式下 1.7B 释放后对齐器峰值分配显存达 5887 MB、推理耗时 15.89 s；改为两个独立进程分别执行 ASR 与对齐器后，对齐器峰值仅 1984 MB、推理 0.79 s。后续实现必须采用**进程隔离的阶段加载**。
4. **关键发现 2：ModelScope 与 Hugging Face 的 revision 哈希不通用**。ModelScope 下载快且稳定，直接 `hf download` 在本机网络下于大文件处长时间停滞。配置需改为按来源分别配置 revision，并用一个组件版本键标识本地已下载内容。
5. **关键发现 3：模型会把部分数字输出为中文数字**（`八八零零`、`三三`、`一九七零`），不符合阿拉伯数字预期；需要在 M5/M6 决定并实现带字符位置映射的 ITN（数字规范化），或由需求方明确接受中文数字。
6. **对齐质量初测良好**：30 秒片段 127 个对齐单元完整覆盖全部 147 个非标点字符（13 个标点被跳过），时间单调、无重叠；存在 3 个零时长单元。原始标点在大停顿处存在模型误用逗号的情况，验证了“句读由停顿重建”的必要性。
7. **0.6B 表现明显轻量**：ASR 峰值约 1.79 GB、对齐器峰值约 1.98 GB，30 秒片段总耗时约 9.4 s（含加载），文本质量与 1.7B 在该片段上接近。它是可靠的轻量选项与降级方案。

**对 M0 门槛的回答**：至少一个模型跑通 → 两个都跑通；记录显存/耗时 → 已记录；检查 1.7B 是否不可用 → 并非不可用，但必须使用进程隔离并保留 OOM 降级提示。因此 M0 判定为“通过（附条件）”，条件为第 6 节的设计修订在 M2/M5 实现中落实。

---

## 2. 环境与依赖

| 项目 | 结果 |
|---|---|
| 操作系统 / GPU | Windows，NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB，驱动 616.56，Compute Capability 12.0 |
| Python | 3.12.13（由 uv 0.11.24 安装并创建 `.venv312`；系统全局 Python 3.14 未改动） |
| PyTorch | 2.9.1+cu128（`torch.cuda.is_available() == True`，CUDA 矩阵乘法验证通过） |
| torchaudio | 2.9.1+cu128 |
| qwen-asr | 0.0.6（Transformers 后端） |
| transformers / accelerate | 4.57.6 / 1.12.0 |
| ModelScope | 1.40.3 |
| hf-xet | 1.8.2（安装后未能在本机网络下验证大文件提速） |
| ONNX Runtime | 1.32.0 |
| FFmpeg | imageio-ffmpeg 0.8.2 自带 `ffmpeg-win-x86_64-v9.0.2.exe` |
| Tkinter | Tk 8.6.12，可创建窗口（屏幕 2560×1440） |
| 依赖一致性 | `uv pip check`：106 个包全部兼容 |

- 可复现脚本：`scripts/setup_m0_env.ps1`
- 直接依赖：`scripts/requirements-m0.txt`
- 完整解析锁定：`scripts/requirements-m0.lock.txt`（106 个包）

---

## 3. 音频解码基线

使用随环境提供的 FFmpeg 将 `samples/sample.mp3` 全量解码为 16 kHz 单声道 float32 PCM（经管道计数）：

| 指标 | 结果 |
|---|---|
| 原始文件 | MP3，48 kHz 单声道，320 kb/s，16:57.94（FFmpeg 估算时长） |
| 解码采样数 | 16,286,976 samples @ 16 kHz |
| 解码时长 | 1017.936 s（16:57.936） |
| 解码耗时 | 0.48 s（约 0.0005× 实时） |
| 解码错误 | 无 |

- 采样数换算与容器时长一致（毫秒级四舍五入），验证了“一次解码、按采样点计时”的可行性。
- 用于 M0 冒烟的片段：`sample.mp3` 的 02:00.000–02:30.000，保存为 16 kHz 单声道 WAV，480,000 采样点、30.000 s；能量分析显示片段内以连续语音为主，包含多个 0.25–1.0 s 的停顿。

---

## 4. 模型下载与 revision

### 4.1 实际下载结果（ModelScope，`--max-workers 4`）

| 模型 | ModelScope revision（实测，HEAD） | Hugging Face revision（参考） | 文件数 | 字节数 | GiB |
|---|---|---|---:|---:|---:|
| Qwen3-ASR-1.7B | `a04930dbe5419bfee073f7cade734f572689a3a8` | `7278e1e70fe206f11671096ffdd38061171dd6e5` | 13 | 4,703,115,105 | 4.380 |
| Qwen3-ASR-0.6B | `4ce9cc728b473a5aedbe7b6e1ea45646316824dc` | `5eb144179a02acc5e5ba31e748d22b0cf3e303b0` | 11 | 1,880,620,391 | 1.751 |
| Qwen3-ForcedAligner-0.6B | `cf1c50164ea3ac48240d12bef5ead74aee0720cc` | `c7cbfc2048c462b0d63a45797104fc9db3ad62b7` | 11 | 1,840,073,172 | 1.714 |
| **合计** |  |  | **35** | **8,423,808,668** | **7.845** |

- 模型保存位置：`%LOCALAPPDATA%\Voice2SRT\m0_models_ms\<component>\`（M0 临时目录，不提交到仓库）。
- ModelScope 快照比 HF 多一个 `configuration.json` 及小型元数据文件；三个 safetensors 权重文件大小与 HF API 列出的文件大小一致。
- ModelScope 实际速度：首轮约 10–30 MB/s（1.7B 的 4.22 GB 分片约 5 分钟完成；并行下载时每路约 5–16 MB/s）。

### 4.2 下载问题与发现

1. **HF 直接下载在本机网络下不可靠**：
   - 未安装 `hf_xet` 时，三个模型的小文件均成功，但大 safetensors 在 90%–92% 处停滞（1.7B 停滞约 9 分钟无进展，0.6B 与对齐器在 90% 处停滞），最终强制终止。
   - 安装 `hf-xet==1.8.2` 后重试 0.6B 的 1.88 GB 权重，180 秒内未完成且无可见落盘进度，再次终止。
   - 结论：**ModelScope 作为首选下载源**；HF 作为备用源时必须配置超时、失败回退和清晰错误提示，且不能假设备用源一定可用。下载依赖需包含 `hf-xet` 并留待 M2 专项验证。
2. **两个源的 revision 哈希不通用**：
   - ModelScope API 使用 HF SHA `7278e1e...` 请求 `config.json` 返回 404；使用 ModelScope 自身 SHA `a04930d...` 或 `master` 返回 200。
   - 因此一个组件不能只写一个 `revision` 给两个源共用。设计文档已改为：每个组件有稳定的 `version`（本地版本目录键），每个来源分别配置 `repo_*` 与 `revision_*`。
3. **下载校验尚未做哈希比对**：M0 只对比了文件数量与权重文件大小；完整 SHA-256 校验与 `complete.json` 机制在 M2 安装器中实现。

---

## 5. 真实模型冒烟测试

### 5.1 测试方法

脚本 `scripts/spike_asr.py`：

- 设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，只从本地目录加载模型（`local_files_only` 生效，无联网请求日志）。
- 输入 30 秒片段，以 `bfloat16`、`device_map="cuda:0"` 运行。
- 模式：
  - `both`：同一进程内加载 ASR → 识别 → `del` + `gc.collect()` + `torch.cuda.empty_cache()` → 加载对齐器 → 对齐；
  - `--asr-only` 与 `--aligner-only --text-file ...`：两个独立进程依次执行 ASR 与对齐，验证进程隔离的阶段加载。
- 显存统计来自 `torch.cuda.max_memory_allocated()` / `max_memory_reserved()`（在模型仍驻留时采样，因此 `free_vram_mb_after` 是驻留期间剩余显存）。

**运行前 GPU 基线**：`nvidia-smi` 显示总显存 8151 MiB、空闲约 4481–4455 MiB、已被桌面/其他应用占用约 3419–3445 MiB（WDDM 下显示为系统/桌面应用，nvidia-smi 不给出有效进程明细）。这比“干净 8GB 卡”少了约 3.4 GB 可用显存，是本机测试的重要背景。

### 5.2 显存与耗时

| 模型 | 阶段方式 | ASR 加载 / 识别 (s) | ASR 峰值分配 / 预留 (MB) | ASR 后空闲 (MB) | 对齐器加载 / 推理 (s) | 对齐器峰值分配 / 预留 (MB) | 对齐器后空闲 (MB) | 4 段耗时合计 (s) | 结果 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1.7B | 同进程 `both` | 9.92 / 10.60 | 4480.8 / 4548.0 | 0.0 | 3.33 / 15.89 | 5887.0 / 5984.0 | 0.0 | 39.74 | 完成，明显显存压力 |
| 1.7B | 独立进程 | 5.99 / 7.83 | 4480.8 / 4548.0 | 0.0 | 2.82 / 0.79 | 1983.6 / 2066.0 | 4943.0 | 17.43 | 完成，推荐方式 |
| 0.6B | 同进程 `both` | 3.32 / 4.12 | 1789.2 / 1864.0 | 5145.0 | 1.64 / 0.16 | 3491.9 / 3572.0 | 350.1 | 9.24 | 完成 |
| 0.6B | 独立进程 | 2.75 / 4.24 | 1789.2 / 1864.0 | 5145.0 | 1.69 / 0.68 | 1983.6 / 2066.0 | 4943.0 | 9.36 | 完成，推荐方式 |

要点：

- **1.7B 独立进程**：ASR 峰值分配 4480.8 MB，正好接近运行时系统空闲显存（约 4455 MB），在 WDDM 共享内存机制下未 OOM 且完成推理；对齐器独立进程峰值仅 1983.6 MB。两进程退出后 `nvidia-smi` 空闲显存恢复到约 4481 MiB，无残留占用。
- **1.7B 同进程**：`del + empty_cache()` 后再次统计对齐器，峰值比独立进程高约 3.9 GB（5887.0 对 1983.6 MB），推理慢约 20 倍（15.89 对 0.79 s），且空闲显存为 0。说明在 Windows WDDM 下不能依赖同进程缓存释放，**必须在 M5 采用独立进程执行 ASR 与对齐阶段**。
- **0.6B** 同进程与独立进程差异很小（9.24 对 9.36 s），两种方式都能留出充足显存；但为统一实现与避免偶发残留，仍使用独立进程。
- 本机 1.7B 处于“可用但紧”的状态：桌面占用少时余量约 3.6 GB；像本次测试这样桌面已占约 3.4 GB 时仅剩约 0–100 MB 余量。必须保留 OOM → 提示改用 0.6B 的路径；若 M8 在干净机器/目标机器上不稳定，则按 R1 把默认模型改为 0.6B。
- 以上耗时包含首次/冷启动下的模型加载，受磁盘缓存和桌面 GPU 占用影响，只作为量级参考，不是性能基准。

### 5.3 识别文本对比

1.7B（`language='Chinese'`，160 字符）：

```text
命令从键盘上输入进去，结果被打印在纸上。现在的TTY这个缩写也是从teletype留下来的。等到个人电脑诞生，例如前几期节目中我们修复的Altair八八零零，最初也是连接ASR三三来完成输入输出的。不过随着技术的进步，一九七零年代CRT显示器开始普及，字符不再被打印，而是写进显存，随时可以改写。CRT终端出现了，最初。
```

0.6B（160 字符）与 1.7B 基本一致，差异：

- `teletype` → `Teletype`（大小写不同）；
- 末尾 `CRT终端出现了，最初。` → `CRT终端出现了。最初。`（原始标点不同）。

说明：

- 两个模型均自动判定语言为 `Chinese`，中英混说（TTY、teletype、Altair、ASR、CRT 等英文词）均正确保留为英文，未发生翻译。
- 片段中的数字内容被识别为**中文数字**：`Altair八八零零`（预期 8800 类数字）、`ASR三三`（预期 33 / ASR-33）、`一九七零年代`（预期 1970 年代）。识别本身正确，但不是阿拉伯数字形式。此项列入第 6 节待决策/后续任务。
- 1.7B 在最后一个大停顿（约 28.72–29.68 s，0.96 s）处原生输出逗号（“出现了，最初。”），0.6B 原生输出句号；按设计文档的停顿规则，两者都应重建为句号。该例直接说明不能依赖原生逗号/句号断句。

### 5.4 对齐结果

| 指标 | 1.7B + 对齐器 | 0.6B + 对齐器 |
|---|---|---|
| 对齐单元数 | 127 | 127 |
| 非标点字符数 / 被覆盖数 | 147 / 147 | 147 / 147 |
| 覆盖率 | 100% | 100% |
| 标点（13 个） | 对齐器跳过，不占单元 | 同左 |
| 时间范围 | 0.000–30.000 s | 0.000–30.000 s |
| 起始时间单调 | 是 | 是 |
| 结束 ≥ 起始 | 是 | 是 |
| 相邻重叠 | 0 | 0 |
| 零时长单元 | 3 个（如 `令 0.160→0.160`） | 3 个（与 1.7B 对齐单元一致） |
| 对齐器耗时（独立进程） | 2.82 s 加载 + 0.79 s 推理 | 1.69 s 加载 + 0.68 s 推理 |

对齐单元按字符切分中文、按词切分英文/缩写（如 `TTY`、`teletype`、`Altair`、`ASR`、`CRT` 各为一个单元），符合后续“单元间隙 + VAD 静音占比”做停顿判断的需要。

对齐单元之间超过 0.65 s 的间隙（不做 VAD 时的候选句边界）：

| 间隙 (s) | 前单元 → 后单元 | 原始文本在该处的标点（1.7B / 0.6B） | 设计停顿规则结果 |
|---:|---|---|---|
| 1.04 | 上 → 现 | `。` / `。` | 句号 |
| 0.88 | 的 → 等 | `，` / `。` | 句号（覆盖 1.7B 原始逗号） |
| 0.96 | 的 → 不 | `。` / `。` | 句号 |
| 0.96 | 了 → 最 | `，` / `。` | 句号（覆盖 1.7B 原始逗号） |

0.25–0.65 s 的候选分句间隙有 7 处（0.32–0.48 s）。以上只按对齐间隙统计，**尚未结合 VAD 静音占比**；真实停顿判定需在 M4/M6 接入 VAD 后验证。

---

## 6. 对设计与后续计划的影响

| 编号 | 发现 | 处理 |
|---|---|---|
| F1 | 同进程释放 1.7B 显存不彻底，导致对齐器峰值显存和耗时异常 | 设计文档 5.10/8.2 改为：ASR 与对齐器在两个独立子进程中执行（先 ASR 进程识别全部块并落盘文本，退出后由系统回收显存；再启动对齐进程），主进程只做调度与合并。M5 按此实现并记录各阶段峰值显存 |
| F2 | ModelScope 与 HF revision 哈希不通用；HF 大文件下载在本机不可用/极慢 | 设计文档模型配置改为：`version` 作为组件本地版本目录键，`repo_modelscope`/`revision_modelscope` 与 `repo_huggingface`/`revision_huggingface` 分别配置；ModelScope 为首选源，HF 作为备用源并纳入 `hf-xet` 依赖与超时/回退验证（M2） |
| F3 | 模型对数字输出中文数字（如“八八零零”“一九七零”） | 需要产品决策：接受中文数字，或在 M5/M6 增加带字符位置映射的 ITN 后处理（不改变时间轴，保护小数/千分位/时间等）。建议实现 ITN；在决策前不静默改变需求 |
| F4 | 原生逗号/句号在大停顿处与句子边界不一致（1.7B 在 0.96 s 停顿处输出逗号） | 验证了设计文档用停顿重建句读标点的必要性；M6 仍按 `NONE/CLAUSE/SENTENCE` 三类规则实现，不信任原生句读 |
| F5 | 对齐器输出存在零时长单元（3/127），但覆盖完整、单调、无重叠 | 对齐校验允许 `start <= end`，零时长单元不单独生成字幕条；M5 校验器按“覆盖 + 单调 + 无重叠”验收，不把零时长判为失败 |
| F6 | 本机 GPU 桌面基线占用约 3.4 GB，1.7B 峰值贴近物理显存上限 | 1.7B 仍保留为默认（干净 8GB 环境余量足够），但必须实现 OOM 可读提示与切换到 0.6B；若 M8 在目标环境不稳定，按 R1 规则改为默认 0.6B。下载/加载过程中不运行时切换模型 |
| F7 | 0.6B 在本片段质量接近 1.7B，显存/耗时显著更低 | 保持 0.6B 为下拉轻量选项；M8 用完整 `sample.mp3` 与测试集确认 1.7B 的质量优势是否足以支撑默认地位 |

设计文档已按 F1、F2 修订为 v0.4；F3 保留为待确认项并写入风险；F4–F7 在 M5/M6/M8 落实。

---

## 7. M0 退出标准核对

| 退出标准 | 结果 | 证据 |
|---|---|---|
| 至少一个模型完成识别，对齐器输出起止时间 | 通过（1.7B、0.6B 均通过） | `artifacts/m0/spike_1.7b_aligner_only.json`、`spike_0.6b_aligner_only.json` |
| 记录真实显存峰值与加载耗时 | 通过 | 第 5.2 节表格 |
| 确认模型在本机可运行；不可运行则触发 R1/R2 | 通过（附条件）：均完成，1.7B 需进程隔离并保留 0.6B 降级 | 第 5.2 节、F1、F6 |
| Python 3.12 环境可复现 | 通过 | `scripts/setup_m0_env.ps1`、`scripts/requirements-m0.lock.txt`、`uv pip check` 通过 |
| 记录模型下载源、revision、文件大小、许可证 | 通过 | 第 4.1 节；许可证已核对为 Apache-2.0 |
| 网络阻塞时有可用路径，不阻塞 M1 | 通过 | ModelScope 完整下载三组件；M1 不依赖真实权重 |

---

## 8. 产出物与复现方式

| 产出 | 位置 |
|---|---|
| 环境创建脚本 | `scripts/setup_m0_env.ps1` |
| 直接依赖 / 完整锁定 | `scripts/requirements-m0.txt`、`scripts/requirements-m0.lock.txt` |
| 冒烟脚本 | `scripts/spike_asr.py`（支持 `both`、`--asr-only`、`--aligner-only --text-file`） |
| 冒烟结果 JSON | `artifacts/m0/spike_1.7b.json`、`spike_1.7b_asr_only.json`、`spike_1.7b_aligner_only.json`、`spike_0.6b.json`、`spike_0.6b_asr_only.json`、`spike_0.6b_aligner_only.json` |
| M0 模型目录（本地临时，不提交） | `%LOCALAPPDATA%\Voice2SRT\m0_models_ms\{qwen3-asr-1.7b,qwen3-asr-0.6b,qwen3-forced-aligner-0.6b}` |
| 30 秒片段（本地临时） | `%LOCALAPPDATA%\Voice2SRT\m0_work\sample_120s_30s.wav` |

复现命令（PowerShell，仓库根目录）：

```powershell
# 1) 环境（只需一次；会联网下载 PyTorch 与依赖，约数分钟）
powershell -ExecutionPolicy Bypass -File scripts\setup_m0_env.ps1

# 2) 模型（ModelScope 首选；首次约 7.85 GiB）
$root = "$env:LOCALAPPDATA\Voice2SRT\m0_models_ms"
.\.venv312\Scripts\modelscope.exe download --model Qwen/Qwen3-ASR-1.7B --local-dir "$root\qwen3-asr-1.7b" --max-workers 4
.\.venv312\Scripts\modelscope.exe download --model Qwen/Qwen3-ASR-0.6B --local-dir "$root\qwen3-asr-0.6b" --max-workers 4
.\.venv312\Scripts\modelscope.exe download --model Qwen/Qwen3-ForcedAligner-0.6B --local-dir "$root\qwen3-forced-aligner-0.6b" --max-workers 4

# 3) 从 sample.mp3 截取 30 秒 16 kHz 单声道 WAV（示例起点 120 s）
$work = "$env:LOCALAPPDATA\Voice2SRT\m0_work"; New-Item -ItemType Directory -Force $work | Out-Null
$ff = .\.venv312\Scripts\python.exe -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
& $ff -hide_banner -nostdin -v error -ss 120 -t 30 -i samples\sample.mp3 -vn -ac 1 -ar 16000 -c:a pcm_s16le -y "$work\sample_120s_30s.wav"

# 4) 独立进程两阶段冒烟：先 ASR，再对齐器
.\.venv312\Scripts\python.exe scripts\spike_asr.py --audio "$work\sample_120s_30s.wav" --asr-dir "$root\qwen3-asr-1.7b" --aligner-dir "$root\qwen3-forced-aligner-0.6b" --out artifacts\m0\spike_1.7b_asr_only.json --asr-only
.\.venv312\Scripts\python.exe scripts\spike_asr.py --audio "$work\sample_120s_30s.wav" --asr-dir "$root\qwen3-asr-1.7b" --aligner-dir "$root\qwen3-forced-aligner-0.6b" --out artifacts\m0\spike_1.7b_aligner_only.json --aligner-only --text-file artifacts\m0\spike_1.7b_asr_only.json
```

> 复现说明：`m0_models_ms` 与 `m0_work` 位于 `%LOCALAPPDATA%\Voice2SRT`，不在仓库内；`artifacts/` 已在 `.gitignore` 中排除。工作区未初始化 git 仓库，M0 未做提交。

---

## 9. 遗留事项（移交 M2/M5/M6/M8）

1. **M2**：`models.toml` 采用 `version` + 每来源独立 revision；实现 ModelScope 首选、HF 备用（含 `hf-xet`、超时、回退），并用真实小文件/下载测试验证备用源行为与失败提示。
2. **M5**：ASR 与对齐器使用独立子进程（每阶段进程退出后由系统回收显存）；记录每个阶段峰值显存；保持 OOM → 可读错误 → 建议切换 0.6B 的路径。
3. **M5/M6**：待产品方确认数字规范化策略；建议增加带字符位置映射的 ITN 层，并确保 `3.14`、`1,000`、`12:30` 等受保护格式不被改写、时间轴不因 ITN 变化。
4. **M6**：用真实停顿 + VAD 校准 `0.25/0.65 s` 阈值；M0 只验证了对齐间隙候选。
5. **M8**：在完整 `sample.mp3` 和自建测试集上复核 1.7B 与 0.6B 的质量/显存/耗时；若 1.7B 在目标机器上不稳定，按 R1 将默认模型调整为 0.6B 并更新默认配置与模型评估文档。
