# Voice2SRT M8 真实样例验收、调参与文档回填报告

- 版本：v1.0
- 日期：2026-12-22
- 状态：**M8 已完成（自动化验收通过；人工听测/标注项与数字策略豁免已明确记录）**
- 对应计划：[开发计划](development-plan.md) M8（T8.1–T8.4）
- 验收矩阵：[验收记录](acceptance.md)
- 依据文档：[设计文档](design.md)（v1.2）、[模型选择评估](model-selection.md)（v0.5）、[M7 实施与验证报告](m7-report.md)、[UAT 修复记录](uat-fixes.md)

> **UAT 后续说明（2026-12-22）**：本文记录 M8 验收基线（完整样例 0.6B 188 条 / 1.7B 189 条）。人工 UAT 后按要求新增标点逐条断句策略并修复中文间空格、英文后中文数字转换，且默认改为每条字幕单行无换行（不再按 16 汉字折行拆开“技术”等词）；当前完整样例复测为 0.6B 93.33 s/331 条、1.7B 108.81 s/323 条，测试 **569 passed**；最新行为、指标与证据见 [UAT 修复记录](uat-fixes.md) 与 [验收记录](acceptance.md)（v1.2）。

---

## 1. 完成摘要

| 任务 | 状态 | 交付/结果 |
|---|---|---|
| T8.1 真实样例完整验收 | 完成 | 完整 `samples/sample.mp3`（16,286,976 采样 / 1,017,936 ms / 16:57.936）经真实 `TranscriptionPipeline` 分别用 1.7B 与 0.6B 跑通：32 分块、342 语音段、无 OOM、两阶段独立子进程；输出 SRT `artifacts/m8/full_17b/sample.srt`（189 条）与 `artifacts/m8/full_06b/sample.srt`（188 条），指标 JSON 与运行日志归档 |
| T8.2 自建测试集与调参 | 完成（含已知模型限制） | 新增 `scripts/generate_m8_fixtures.py`（离线 Windows SAPI TTS + 确定性静音/噪声，共 27 条夹具）和 `scripts/run_m8_acceptance.py`；真实 0.6B/1.7B 批量运行：检查通过 22/27（0.6B）、24/27（1.7B）；全部 25 条语音夹具对齐覆盖 100%、direct、无恢复失败；停顿阈值 80/400/880 ms 夹具分类全部符合预期；标点开关时间轴 25/25 一致；发现并修复分块内合并标点（`devpty，SSH`）的显示拆分/换行缺陷并补回归测试 |
| T8.3 备选模型 POC（按需） | 未触发 | 对齐覆盖率 25/25 语音夹具 + 32/32 全量分块均为 direct/100%，无对齐失败触发 R2；问号/感叹号夹具保留正常（R3 仅省略号原生召回不足，记录为已知模型限制）；不进行 Fun-ASR-Nano POC，Qwen3 决策不变 |
| T8.4 文档回填与验收签字 | 完成 | 更新 `docs/model-selection.md`（v0.5 实测数据/决策）、`docs/design.md`（v1.1 实现偏差/最终默认值/数字策略）、`docs/acceptance.md`（FR-01–FR-10 矩阵与证据）、`docs/development-plan.md`（v1.9 状态/矩阵）、`README.md`；人工听测与精确人工标注时间戳项明确标记待人工签字，不伪造数据 |

```text
pytest -m "not gpu" → 515 passed, 1 deselected in 16.67s（M7 为 514，新增内部标点拆分回归 1 项）
compileall voice2srt tests scripts main.py → 通过
```

---

## 2. 验收环境与模型版本

| 项目 | 值 |
|---|---|
| 日期 | 2026-12-22 |
| 操作系统 / GPU | Windows，NVIDIA GeForce RTX 5060 Laptop GPU（8151 MiB；驱动 616.56，Compute Capability 12.0） |
| Python / PyTorch | Python 3.12.10（官方 python.org，Tk 8.6.15）；PyTorch 2.9.1+cu128；transformers 4.57.6；qwen-asr 0.0.6 |
| FFmpeg / VAD | imageio-ffmpeg 0.8.2 自带 `ffmpeg-win-x86_64-v9.0.2.exe`；Silero VAD ONNX（`resources/vad/silero_vad.onnx`，commit `57053ec6ef95ab4704d380e3ff5b98c2f093586c`） |
| 设备 / 精度 | `cuda:0` / `bfloat16`（ASR 与对齐阶段均独立子进程） |
| 默认分块 / VAD | 目标 30 s / 上限 60 s；VAD 默认 `threshold=0.5`、`smoothing_window_frames=5`、`min_speech_ms=250`、`min_silence_ms=100` |
| 默认停顿 / 排版 | `sentence_s=0.65`、`clause_s=0.25`、`min_silence_ratio=0.50`；`max_cue_duration_s=6.0`、`max_lines=2`、`cjk_line_width=16`、`latin_line_width=42`、`cjk_cps_warn=9.0`、`latin_cps_warn=17.0` |
| Qwen3-ASR-1.7B | 组件 `qwen3-asr-1.7b`，version `2026-12-22-m0`，ModelScope revision `a04930dbe5419bfee073f7cade734f572689a3a8`（本机模型目录：`%LOCALAPPDATA%\Voice2SRT\m0_models_ms\qwen3-asr-1.7b`，由 `scripts/run_m8_acceptance.py` 只读绑定） |
| Qwen3-ASR-0.6B | 组件 `qwen3-asr-0.6b`，version `2026-12-22-m0`，ModelScope revision `4ce9cc728b473a5aedbe7b6e1ea45646316824dc`（`%LOCALAPPDATA%\Voice2SRT\models\qwen3-asr-0.6b\2026-12-22-m0`） |
| Qwen3-ForcedAligner-0.6B | 组件 `qwen3-forced-aligner-0.6b`，version `2026-12-22-m0`，ModelScope revision `cf1c50164ea3ac48240d12bef5ead74aee0720cc`（`%LOCALAPPDATA%\Voice2SRT\models\qwen3-forced-aligner-0.6b\2026-12-22-m0`） |

> 说明：1.7B 权重位于 M0 本地临时目录，未复制/写入仓库；验收脚本仅在内存中把组件路径绑定到该本地目录，不修改用户模型目录。所有真实运行均在阶段子进程强制离线环境变量下完成，模型仅从本地目录加载。

---

## 3. T8.1 完整 `samples/sample.mp3` 实测结果

命令（脚本位于 `scripts/run_m8_acceptance.py`，产物位于 `artifacts/m8/`，不纳入 Git）：

```powershell
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode full --model 06b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode full --model 17b
```

输入：`samples/sample.mp3` 完整解码 16,286,976 采样（16:57.936，1,017,936 ms）；真实 Silero VAD 得到 342 个语音段；默认分块规划 32 块；真实 ASR 子进程 → 退出 → 真实对齐子进程；真实断句/标点/排版与原子写出。

| 指标 | Qwen3-ASR-0.6B + Aligner | Qwen3-ASR-1.7B + Aligner |
|---|---:|---:|
| 总耗时（解码→写出，含模型加载） | **104.07 s** | **108.19 s** |
| 解码耗时 | ~0.5 s | ~0.5 s |
| VAD（全文 342 段） | ~2.3 s | ~2.3 s |
| 分块数 / 恢复模式 | 32 / direct 32 | 32 / direct 32 |
| ASR 子进程 PID | 110724 | 88328 |
| ASR 加载 / 推理 / 总耗时（阶段内） | 7.765 / 77.235 / 85.006 s | 8.795 / 81.737 / 90.538 s |
| ASR 峰值分配 / 预留显存 | **1789.2 / 1982.0 MB** | **4480.8 / 4558.0 MB** |
| 对齐子进程 PID | 113256 | 114312 |
| 对齐加载 / 推理 / 总耗时 | 6.721 / 6.412 / 13.138 s | 6.429 / 5.492 / 11.926 s |
| 对齐峰值分配 / 预留显存 | **2014.4 / 2500.0 MB** | **2014.4 / 2500.0 MB** |
| OOM / 阶段失败 | 无 | 无 |
| 输出字幕条数 | **188** | **189** |
| SRT 大小 | 17,956 字节 | 17,893 字节 |
| 首条字幕 | `00:00:00,560 --> 00:00:02,880` 我们的电脑里都有一个程序叫终端。 | 同左 |
| 末条字幕 | `00:15:38,160 --> 00:15:40,640` 我是 Wells，我们下期再见。 | 同左 |
| 时间轴检查 | 0 重叠、结束 ≤ 总时长、最长条 6.0 s | 同左 |
| 行数与禁则/行宽 | 最多 2 行，0 违规 | 最多 2 行，0 违规（修复后） |
| 阅读速度提示（仅日志） | 4 条 | 5 条（含第 92 条 `Pin.` 短条 37.5 字符/秒提示） |
| 中英混说保留 | `TTY`、`Teletype` 等保留 | `TTY`、`Teletype` 等保留 |
| 数字实际输出 | 中文数字 `八八零零`、`三三` 等（模型原生） | 混合：`8800`、`1970`、`三三` 等（模型原生） |
| 产物 | `artifacts/m8/full_06b/sample.srt`、`artifacts/m8/full_06b.json`、`artifacts/m8/full_06b.log` | `artifacts/m8/full_17b/sample.srt`、`artifacts/m8/full_17b.json`、`artifacts/m8/full_17b.log` |

结论：

- 1.7B 在 8GB 显存、独立子进程阶段加载下完整跑完 17 分钟样例，无 OOM；对齐进程峰值 **2014.4 MB**，与 M0 约 2 GB 基线同量级，ASR 峰值 4480.8 MB 未与对齐叠加（PID 不同、对齐阶段独立进程）——**不触发 R1 默认模型降级**，保持 1.7B 为默认、0.6B 为轻量选项。
- 两模型均直接通过对齐校验/恢复（32/32 direct），未触发 R2 备选模型 POC；`TTY`/`Teletype` 等中英混说保留良好；句读由停顿+受保护区间重建，原始标点误用不进入最终 SRT。
- SRT 均为 UTF-8 BOM + CRLF，`validate_cues` 通过；无重叠、无超时长（≤6.0 s）、≤2 行、无行首/行尾禁则与行宽违规（BOM/CRLF 结构由 M1 测试与实测文件确认）。

### 3.1 验收过程中发现并修复的缺陷

1.7B 全量第一次运行发现第 48 条字幕出现宽度 40 单元格的单行（限 32）且文本重复 `devpty，SSH`：Qwen 对齐器把英文词跨中文标点合并为一个对齐单元（`devptySSH`，原文字符区间覆盖 `devpty，SSH`），原 M6 显示层把整个原始切片当作单个 WORD token，导致：
- 内部句读逗号未作为可过滤标点 token（关闭标点模式可能残留）；
- 换行时单 token 跨两行，`_visible_line_from_tokens` 把整个 token 文本同时拼入两行，产生重复与超宽。

修复：
- `voice2srt/text/punctuation.py` 新增 `split_word_token()`：保持“单元时间/边界归属”不变，仅把含未保护标点的原文字符切片拆成 WORD/PUNCT/受保护片段（如 `devpty` + `，` + `SSH`），受保护片段（`3.14`、`ASR-33`、`Mr.` 等）保持完整；`PunctuatedTranscript.tokens` 与 segmenter 的 `cue_tokens()` 使用拆分后的 token。
- `voice2srt/subtitle/segmenter.py` 的 `_visible_line_from_tokens()` 改为按 token 与行 span 的重叠区间切取文本（不再整 token 重复拼接）。
- 新增回归测试 `test_aligned_unit_spanning_internal_comma_is_filtered_and_wrapped_without_duplication`（`tests/subtitle/test_segmenter.py`），断言标点开关、行宽、无重复与时间轴不变。
- 修复后重跑完整 0.6B/1.7B 全量：行宽/禁则违规均为 0，1.7B 第 48 条变为两行 `还有 devpty，\nSSH去会话还会分配一个伪终端pty。`；字幕条数/时间轴不变；全部非 GPU 测试 **515 passed**。

---

## 4. T8.2 自建测试集与调参结果

### 4.1 测试集生成

`scripts/generate_m8_fixtures.py` 使用离线 Windows SAPI TTS（`Microsoft Huihui Desktop` zh-CN / `Microsoft Zira Desktop` en-US，16 kHz 16-bit 单声道 WAV）加确定性 Python 生成的纯静音/白噪声，共 **27 条**（`artifacts/m8/fixtures/`，元数据 `metadata.json`）：

- 停顿边界：`zh_pause_100` / `zh_pause_400` / `zh_pause_900`（SSML `<break time="100/400/900ms"/>` 分隔两段中文短语，期望 NONE / CLAUSE / SENTENCE）；
- 标点：中文问号/感叹号/引号/顿号/省略号、英文问号/感叹号/引号/省略号；
- 数字与保护：英文小数 `3.14`、中文小数、英文千分位 `1,000`、版本 `v1.2.3`、时间 `12:30`、电话 `138-1234-5678`、缩写 `Mr. Smith`、英文数字句 `2026/365/12`、中文日期数字句；
- 中英混说/英文术语：`mixed_tech`（TTY/Teletype）、`mixed_digits`（Altair 8800/1970 年代）；
- 语速：`zh_fast`（Rate=3）、`zh_slow`（Rate=-3）；
- 非语音：`silence`（2 s 静音）、`noise`（2 s 高斯噪声，seed 20261222）。

### 4.2 真实批量推理结果（每条阶段模型只加载一次）

命令：

```powershell
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode fixtures --model 06b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode fixtures --model 17b
```

| 指标 | 0.6B | 1.7B |
|---|---:|---:|
| 夹具数 | 27 | 27 |
| 自动检查通过 | **22 / 27** | **24 / 27** |
| ASR 阶段耗时 / 峰值显存 | 21.1 s / 1789.2 MB（加载 7.404 + 推理 12.52 s） | 21.65 s / 4480.8 MB（加载 8.293 + 推理 12.215 s） |
| 对齐阶段耗时 / 峰值显存 | 9.73 s / 1814.7 MB（加载 6.65 + 推理 1.939 s） | 9.32 s / 1814.7 MB（加载 6.455 + 推理 1.778 s） |
| 25 条语音夹具对齐校验 | 25/25 覆盖 100%，无错误，全部可通过 | 25/25 覆盖 100%，无错误 |
| 标点开关时间轴一致（有语音夹具） | 25/25 一致 | 25/25 一致 |
| CER 均值 / 中位数 | 0.1644 / 0.0 | **0.0493 / 0.0** |
| 纯静音/噪声 | 均未识别出语音（空文本，不写 SRT） | 同左 |

**停顿阈值校准夹具实测（两模型一致）：**

| 夹具 | 期望 | 实测对齐 gap | VAD 静音占比 | 分类结果 | 输出 |
|---|---|---:|---:|---|---|
| `zh_pause_100` | NONE | 80 ms | 1.0 | NONE（无逗号/句号） | 今天天气不错我们一起去公园散步 |
| `zh_pause_400` | CLAUSE | 400 ms | 1.0 | CLAUSE（`，`） | 今天天气不错，我们一起去公园散步 |
| `zh_pause_900` | SENTENCE | 880 ms | 1.0 | SENTENCE（`。`，拆分为 2 条） | 今天天气不错。 / 我们一起去公园散步 |

- 实测 gap 与 SSML break 的偏差为 -20/0/-20 ms，远小于 100 ms；默认阈值 `0.25/0.65 s` 与静音占比 `0.50` 对这组边界（80/400/880 ms）分类全部正确，**保留默认值不改**（`PauseConfig` 默认 0.25/0.65/0.50；`LayoutConfig` 默认 6 s/2 行/16/42 保留）。
- 问号、感叹号、中文引号、顿号、英文小数/千分位/版本/时间/缩写、英文数字句、语速快/慢、静音/噪声夹具在两模型上均通过自动检查（其中 0.6B 英文时间 `12:30` 也在其他失败之外通过，1.7B 把 `12:30` 输出为 `twelve thirty`；0.6B 把电话读法转成英文单词，1.7B 保留 `138-1234-5678`）。

**未通过自动检查的夹具（模型/TTS 局限，非应用规则缺陷）：**

| 夹具 | 0.6B | 1.7B | 原因 |
|---|---|---|---|
| `zh_ellipsis`（等等……还有一件事。） | 输出“等等，还有一件事。” | 同左 | 模型未输出省略号（原生省略号召回为 0）；应用未生成/删除非句读标点，按设计仅保留模型原生省略号。R3 记录为模型原生标点限制 |
| `en_ellipsis`（Wait... I need to think.） | 输出“Wait. I need to think.”（句读重建为 2 条） | 同左 | 模型未输出省略号，输出逗号/句点；应用按停顿重建句读，无法恢复未输出的省略号 |
| `en_phone`（Call 138-1234-5678 now.） | 输出英文读法 “Call one thirty-eight dash ...” | **通过**（`138-1234-5678` 保留） | 0.6B 将数字读法转写为英文数词；1.7B 保留数字格式 |
| `mixed_tech`（现在的TTY缩写也是从Teletype留下来的。） | 输出 `现在的T D Y缩写也是从Tele type留下来的`（CER 0.0435） | **通过**（`现在的TTY缩写也是从teletype留下来的`） | 中文 TTS 对英文缩写逐字母发音，0.6B 识别为分开字母/词；真实 `sample.mp3` 人声下两模型均正确保留 `TTY`/`Teletype` |
| `mixed_digits`（Altair 8800 是一九七零年代的产品。） | 输出 “L tire 八千八百是一九七零年代的产品。”（CER 0.4） | **通过**（含 `Altair`/`八千八百`/`一九七零`） | 中文 TTS 读英文专有名词失真 + 模型输出中文数字（ITN 豁免范畴） |
| `en_time`（The meeting starts at 12:30.） | **通过**（`12:30` 保留） | 输出 `twelve thirty` | 1.7B 将时间读法转写为英文数词 |

说明：夹具检查中 `contains_any` 接受中英文等价读法（如中文小数允许“三点一四”），数字/保护规则的应用层正确性由 M6 单元矩阵与保护区间测试独立保证；上述未通过项主要反映模型在合成 TTS 音频上的原生标点/数字写法差异，不涉及时间轴或标点规则错误。

### 4.3 离线复测

在显式离线环境变量并把 HTTP/HTTPS 代理指向不可用地址（`HTTP_PROXY=http://127.0.0.1:9`、`HTTPS_PROXY=http://127.0.0.1:9`）下运行 3 条夹具（0.6B）：`3/3` 检查通过，模型从本地目录离线加载成功；阶段子进程本身始终强制 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`。结果为 `artifacts/m8/offline/fixtures_06b.json`。说明：自动化环境无法物理拔网线，本复测以“强制离线变量 + 不可用代理 + 本地目录加载”验证离线路径；真实人声 `sample.mp3` 全量运行亦为同一本地加载路径。

---

## 5. T8.3 备选模型 POC 结论

- **R2 对齐风险未触发**：27 条夹具中 25 条语音夹具对齐校验全部 100% 覆盖、单调、无重叠、direct；完整 `sample.mp3` 1.7B/0.6B 各 32 分块均 direct，无失败片段、无恢复失败；`Qwen3-ForcedAligner-0.6B` 在合成与真实样例上均达标，**不进行 Fun-ASR-Nano-2512 POC**。
- **R3 原生标点**：问号/感叹号/引号/顿号夹具均保留正常；仅省略号原生召回不足（两模型在 `zh_ellipsis`/`en_ellipsis` 未输出省略号），不构成引入额外标点恢复模型的触发条件（保留 R3 作为后续可选增强记录）。
- **R1 默认模型**：1.7B 在 8GB 显存目标环境完整 17 分钟样例稳定通过（峰值 4480.8 MB，无 OOM、对齐峰值 2014.4 MB），维持默认 1.7B；0.6B 继续作为轻量/降级选项。

---

## 6. 数字策略验收记录（R11）

- 现状：模型原生数字写法并不统一：0.6B 全量输出 `八八零零`、`三三` 等中文数字；1.7B 全量输出 `8800`、`1970` 等阿拉伯数字与 `三三` 等中文数字混用；夹具中文小数输出“三点一四”、中文日期输出“二零二六年十二月二十二日”；英文数字句输出 `2026/365/12`。
- 本次 M8 验收决定：**首版接受模型原生数字形式（中文数字豁免），不启用 T6.7 ITN**；任何模式下不破坏模型已输出的阿拉伯数字格式及受保护区间（`3.14`、`1,000`、`12:30`、`v1.2.3`、电话 `138-1234-5678`、`Mr.` 等，M6 单元矩阵与夹具通过的英文格式项均有证据）。此豁免使 M8 可完成发布候选；若产品后续要求全部阿拉伯数字，需按 T6.7 设计实现带字符位置映射的 ITN，并重新跑数字矩阵与时间轴不变回归。该决定已同步写入 `docs/model-selection.md` 与 `docs/design.md`。

---

## 7. 验收退出标准复核与已知限制

| 退出标准 | 结果 | 证据/说明 |
|---|---|---|
| FR-01–FR-10 验收矩阵逐项通过并留下证据 | 通过（自动化与真机流程）；人工听测/人工时间标注项在矩阵中明确标注待人工签字 | 见 [验收记录](acceptance.md)；515 项非 GPU 测试、真实 0.6B/1.7B 全量、27 条夹具、M7 真机主窗口 30 s E2E |
| 时间轴、断句、标点开关、数字保护、配置驱动与下载流程符合验收标准 | 自动化规则/夹具全部通过；模型原生省略号与部分合成 TTS 识别差异已声明 | 停顿 80/400/880 ms 分类正确；25/25 语音夹具开关时间轴一致；数字保护矩阵通过；数字策略豁免已记录 |
| 断网后再次运行本地模型成功；`sample.mp3` 1.7B 与 0.6B 各有完整 SRT | 通过 | 离线环境+不可用代理 3/3 夹具通过；全量 SRT 位于 `artifacts/m8/full_17b/sample.srt`、`full_06b/sample.srt` |
| 文档估算/待实测字段替换为实测值或标注未验证原因 | 完成 | `model-selection.md` v0.5、`design.md` v1.1、`acceptance.md`、`development-plan.md` v1.9、README |

**未由自动化完成/需人工签字确认的事项（明确声明，不伪装为已完成）：**

1. **人工听测**：自动化环境无法进行真人听音核对（时间轴听感、断句自然度、引号/问号语气）；已完成自动 CER、对齐覆盖、结构不变量、夹具标点检查，矩阵中标注“人工听测待人工签字”。真实 `sample.mp3` 全量 SRT 已产出供人工复核。
2. **人工标注时间偏差统计（p50/p95/平均带符号偏差）**：缺少人工逐词标注基准；已用结构测试（首尾单元采样点无漂移）与 SSML 停顿 gap 误差（≤20 ms）作为客观代理，矩阵中注明人工标注基准未测。
3. **真实网络物理断网**：以离线环境变量+不可用代理+本地目录验证；未操作系统网卡。
4. **真实鼠标拖拽 UI/Explorer 交互**：M7 真机主窗口 E2E 已自动驱动事件循环并截图；鼠标拖动、真实资源管理器窗口定位与下载真实 UI 交互仍待人工目视验收（M9/发布前手工清单）。
5. **省略号/部分 TTS 夹具模型差异**：见第 4 节，不是应用标点/时间轴规则缺陷；作为已知模型原生限制记录。
6. **M9 打包交付（P1）**：本次未实施 M9（计划标记 P1 可选，不阻塞核心验收）。

---

## 8. 产物与复现

| 产物 | 位置 |
|---|---|
| 夹具生成脚本 | `scripts/generate_m8_fixtures.py` |
| 验收执行脚本 | `scripts/run_m8_acceptance.py` |
| 全量 0.6B / 1.7B 结果 | `artifacts/m8/full_06b.json`、`full_06b/sample.srt`、`full_06b.log`；`artifacts/m8/full_17b.json`、`full_17b/sample.srt`、`full_17b.log` |
| 夹具 27 条元数据/音频 | `artifacts/m8/fixtures/`（`metadata.json` + 27 个 wav） |
| 夹具实测结果 | `artifacts/m8/fixtures_06b.json`、`fixtures_17b.json` |
| 离线复测 | `artifacts/m8/offline/fixtures_06b.json` |
| 验收矩阵 | [验收记录](acceptance.md) |

复现命令：

```powershell
.\.venv312\Scripts\python.exe scripts\generate_m8_fixtures.py
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode fixtures --model 06b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode fixtures --model 17b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode full --model 06b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode full --model 17b
.\.venv312\Scripts\python.exe -m pytest -m "not gpu"
```

> `artifacts/` 与本地权重均不纳入 Git；`scripts/run_m8_acceptance.py` 需要本机存在对应模型目录（管理目录或 M0 临时目录），缺失时给出明确错误。
