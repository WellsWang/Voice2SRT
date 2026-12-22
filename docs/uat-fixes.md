# Voice2SRT UAT 问题修复与复测记录

- 版本：v1.1
- 日期：2026-12-22
- 状态：3 项 UAT 反馈 + 单行字幕修复已完成并完成真实模型自测
- 相关文档：[设计文档](design.md)（v1.3）、[验收记录](acceptance.md)（v1.2）、[M8 报告](m8-report.md)

---

## 1. 问题与修复

### 1.1 中文字符之间出现不必要空格

- **原因**：ASR 原始文本可能在中文与中文/中文标点之间输出空格；此前只在重建逗号/句号时清理相邻空格，其他中文间空格会原样进入字幕和换行流程。
- **修复**：新增 `voice2srt/text/normalize.py` 的 `normalize_transcript_text()`，在进入对齐阶段前统一：
  - 移除中文字符之间、中文字符与全角中文标点之间的空白；
  - 合并连续空白；保留英文单词之间以及中英文之间有意义的空格；
  - 保留受保护内容不被破坏。
- **验证**：`tests/text/test_normalize.py`；完整样例两模型输出 `han-han-space = 0`、`han/cjkpunctuation 相邻空格 = 0`。

### 1.2 按标点断句形成独立字幕

- **原因**：旧策略只在超过 6 秒或两行容量时才利用分句边界拆条，短句内的逗号/顿号不会独立成条；此外对齐器会把无空格的英文+标点+英文合并成一个对齐单元（如 `Terminal，Linux`），使标点位于单元内部、无法按边界拆分。
- **修复**：
  - `voice2srt/subtitle/segmenter.py` 新增标点断句策略：默认对最终规范文本中的逗号（，,）、句号（。.）、问号/感叹号（？?！!）、顿号（、）、分号（；;）、冒号（：:）、省略号（……/...）所在边界直接拆成独立字幕条；超标条仍沿用原有“分句 → 最大停顿 → 均衡词元”继续拆分；受保护数字/缩写/时间内部标点不拆。可通过 `[layout] split_on_punctuation = false` 关闭（默认 `true`）。
  - `normalize.py` 新增 `prepare_alignment_text()` / `remap_alignment_span()`：仅在对齐阶段于英文/数字旁的标点前后插入保护空格，使对齐器输出分开的英文/中文单元，随后把字符偏移映射回规范文本，字幕文本本身不保留多余空格。
  - `text/punctuation.py`：当停顿分类为 `NONE` 但模型原文已有逗号/句号时保留原标点（不再删除），避免对齐后出现 `TTYSSH`/`devptySSH` 这种英文粘连并保证按文本标点断句；停顿决定的标点重建规则保持（小停顿补逗号、大停顿补句号、标点开关只隐藏句读逗号/句号）。
- **验证**：`tests/subtitle/test_segmenter.py`（逗号/句号/问号/感叹号/顿号/分号/冒号/省略号逐项拆条、受保护时间不拆、关闭开关、英文逗号不粘连）、`tests/text/test_punctuation.py`、`tests/pipeline/test_pipeline.py`；完整样例两模型 `mid_pause_punct = 0`（所有停顿标点后才拆条，无字幕条内部残留未拆的停顿标点）。

### 1.3 英文字母后跟的中文数字转阿拉伯数字

- **原因**：模型原生会把型号/年份读成中文数字（如 `Freedom一百`、`ADM三A`、`ASR三三`、`VT五零`、`ESP三二`），此前未规范化；首版 ITN 豁免只覆盖独立中文数字，不适用于紧贴英文字母的数字。
- **修复**：`normalize_transcript_text()` 在进入对齐前对紧邻英文字母/数字的中文数字串转阿拉伯数字：
  - 大写缩写/单字母/含数字前缀采用紧凑写法：`ADM三A → ADM3A`、`ASR三三 → ASR33`、`VT五零 → VT50`、`ESP三二 → ESP32`、`RS二三二 → RS232`、`DB零到DB七 → DB0到DB7`、`AL一一样 → AL1一样`、`ANSI X三点六四 → ANSI X3.64`；
  - 普通英文单词后加一个空格：`Freedom一百 → Freedom 100`、`Intel八零三五 → Intel 8035`、`Televideo九幺零 → Televideo 910`；
  - 支持十进制 `点`（`三点六四 → 3.64`）和单位解析（`一百 → 100`、`十二 → 12`）；不误改中文 lexical 词（`Web coding一个游戏`、`API一些接口` 保持不变）。
  - `text/tokens.py` 扩展受保护版本号模式，确保 `X3.64`/`v1.2.3` 等不拆行、不破坏。
- **验证**：`tests/text/test_normalize.py` 单元矩阵；完整样例两模型出现 `Freedom 100`、`ADM3A`、`ASR33`、`VT50/VT52/VT100`、`RS232`、`ESP32`、`DB0/DB7`、`AL1`、`X3.64`；`latin-chinese-numeral` 仅剩 `去Web coding一个游戏`（“一个”是中文词，不是数字）。仍保留首版对独立中文数字的豁免（如 `一九七三年` 不转换）。

### 1.4 字幕条内出现换行（如“技/术”被拆开）

- **原因**：旧排版把每条字幕按 16 汉字宽自动折成最多 2 行；中文没有词间空格，换行算法可在任意两个汉字间折行，因此出现 `设备小型化一直是技\n术演进的核心方向，`，把“技术”拆开。
- **修复**：`LayoutConfig.single_line`（默认 `true`）改为每条字幕文本只输出一行，不再自动插入换行；行宽约束不再强制折行或额外拆条，超过 6 秒的条目仍按原有分句/停顿/均衡规则拆分。旧的 2 行自动换行可通过 `%APPDATA%\Voice2SRT\settings.toml` 的 `[layout] single_line = false` 恢复（legacy 测试仍覆盖）。
- **验证**：`tests/subtitle/test_segmenter.py::test_default_single_line_cue_has_no_newline_and_keeps_word_whole` 及 legacy 换行/禁则测试；完整样例两模型所有条目均单行（`multiline_blocks = 0`），原示例第 16 条输出为单行 `设备小型化一直是技术演进的核心方向，`，整份 SRT 的条目文本内无 `\n`。

---

## 2. 自测结果（2026-12-22）

### 2.1 自动化

```powershell
.\.venv312\Scripts\python.exe -m pytest -m "not gpu" -q
# 569 passed, 1 deselected（M8 为 515，UAT 修复新增/更新覆盖）
.\.venv312\Scripts\python.exe -m compileall -q voice2srt tests scripts main.py
# 通过
```

覆盖：规范化矩阵（空格/数字/对齐空格与映射回映）、标点断句 8 种标点、受保护区间、停顿类别重建、标点开关不变性、单行字幕无换行、legacy 多行换行/禁则、流水线规范化与对齐请求、UI 集成与真实 Tk 测试。

### 2.2 完整 `samples/sample.mp3` 真实流水线复测（当前产物已更新）

| 指标 | Qwen3-ASR-0.6B + Aligner | Qwen3-ASR-1.7B + Aligner |
|---|---:|---:|
| 总耗时（含模型加载/解码/VAD/写出） | 93.33 s | 108.81 s |
| 字幕条数 / SRT 字节 | **331** / 23,519 B | **323** / 23,126 B |
| 时间轴 / 版式 | 0 重叠、最长 5.68 s、**全部单行无换行**、0 条内停顿标点 | 同左 |
| 中文字符间空格 / 标点旁空格 | 0 / 0 | 0 / 0 |
| 条内停顿标点未拆（mid_pause_punct） | 0 | 0 |
| 英文后中文数字残留（lexical `一个` 除外） | 0 | 0 |
| 多行条目数（multiline_blocks） | **0** | **0** |
| SRT 编码 | UTF-8 BOM + CRLF | UTF-8 BOM + CRLF |
| 产物 | `artifacts/m8/full_06b/sample.srt`、`full_06b.json` | `artifacts/m8/full_17b/sample.srt`、`full_17b.json` |

> 单行模式下不再按 16 汉字旧行宽切行；最长单条约 63/62 显示单元格（0.6B/1.7B），仍满足 6 秒时长与标点断句规则；`LayoutConfig(single_line=False)` 可恢复旧行宽/两行换行行为。

### 2.3 27 条短夹具真实复测

- 自动检查通过：0.6B **23/27**、1.7B **24/27**（M8 基线 22/27、24/27；0.6B `mixed_digits` 因数字规范化通过（0.6B 均值 CER 0.1564、1.7B 0.0413，中位数均 0））。
- 停顿 100/400/900 ms 夹具仍正确：`zh_pause_100` 1 条无标点、`zh_pause_400` 2 条（“今天天气不错，”/“我们一起去公园散步”）、`zh_pause_900` 2 条（句号分隔）；标点夹具 `zh_quotes` 拆成 3 条、`zh_dunhao` 拆成 2 条；标点开关前后时间轴仍一致。
- 失败项仍为已知模型原生限制（省略号未输出、0.6B 合成 TTS 英文电话/术语识别差异、1.7B 英文时间读法），非本次修复回归。
- 产物：`artifacts/m8/fixtures_06b.json`、`fixtures_17b.json`。

---

## 3. 复现命令

```powershell
.\.venv312\Scripts\python.exe -m pytest -m "not gpu" -q
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode fixtures --model 06b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode fixtures --model 17b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode full --model 06b
.\.venv312\Scripts\python.exe -X utf8 scripts\run_m8_acceptance.py --mode full --model 17b
```

> 可通过 `%APPDATA%\Voice2SRT\settings.toml` 的 `[layout] split_on_punctuation = false` 退回旧的“仅超长才按停顿/分句拆分”行为（默认开启标点断句）；`[layout] single_line = false` 可恢复旧的两行自动换行（默认单行无换行）。
