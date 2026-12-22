# Voice2SRT M6 实施与验证报告

- 版本：v1.0
- 日期：2026-12-22
- 状态：**M6 已完成（T6.7 ITN 条件项待产品确认）**
- 对应计划：[开发计划](development-plan.md) M6（T6.1–T6.7）
- 依据文档：[设计文档](design.md)（v0.9）、[M4 实施与验证报告](m4-report.md)、[M5 实施与验证报告](m5-report.md)

---

## 1. 完成摘要

| 任务 | 状态 | 交付 |
|---|---|---|
| T6.1 停顿分类器 | 完成 | `voice2srt/subtitle/pauses.py`：`classify_pause()` / `classify_pauses()`；gap + VAD 静音占比联合分类；受保护区间强制 NONE；VAD 不可用/降级日志“VAD 不可用，按时间间隙断句”；阈值读取 `PauseConfig` |
| T6.2 文本扫描与保护区间 | 完成 | `voice2srt/text/tokens.py`：`find_protected_spans()`（小数/百分比、版本、千分位、时间/比例、日期、电话、型号、可配置英文缩写）、`scan_text()` 生成对齐词元/标点/空白/受保护字面量并与原文逐字符一致 |
| T6.3 标点重写与开关 | 完成 | `voice2srt/text/punctuation.py`：`rebuild_punctuation()`、`filter_punctuation()`；移除/重建句读逗号句号，保留问号/感叹号/省略号/引号/括号/顿号/冒号/分号等；中英文风格与引号外/内放置；英文空格规范；受保护符号两种模式均保留 |
| T6.4 句/分句与时间条切分 | 完成 | `voice2srt/subtitle/segmenter.py`：`segment_cues()`；句边界不合并；长句按分句边界→最大内部停顿→均衡词元边界拆条；每条取首尾对齐单元采样点；毫秒换算与零时长修复；标点开关前后条数/时间不变 |
| T6.5 行内换行 | 完成 | `voice2srt/text/wrapper.py`：半角显示宽度、`cjk_line_width`/`latin_line_width` 行宽限制、空格/标点优先、行首/行尾禁则、不拆英文单词/数字/受保护片段、动态规划均衡换行、返回 ≤`max_lines` 行与原始字符 span |
| T6.6 规则测试集 | 完成 | `tests/text/` 49 项、`tests/subtitle/test_pauses.py` 6 项、`test_segmenter.py` 14 项、`test_m6_flow.py` 4 项，共新增 73 项 |
| T6.7 ITN 数字规范化 | 待产品确认（未实施） | 设计仍将阿拉伯数字策略列为待产品确认项；M6 不静默改写文本，真实样例仍输出“八八零零/三三/一九七零”，待确认要求阿拉伯数字后按设计实现带字符映射 ITN，或由验收记录确认豁免 |

```text
pytest -m "not gpu"    → 493 passed, 1 deselected in 15.26s（M5 为 420，新增 73）
tests/text + tests/subtitle → 130 passed（含既有 SRT 57 项）
compileall             → 通过
```

---

## 2. 模块实现

### 2.1 停顿分类（`subtitle/pauses.py`）

- `PauseCategory`：`SENTENCE` / `CLAUSE` / `NONE`。
- `classify_pause(gap_samples, silence_ratio, config, *, protected=False, vad_available=True)`：
  - `protected=True` 直接 `NONE`；
  - VAD 可用且 `silence_ratio` 非空：先要求 `silence_ratio >= min_silence_ratio`（默认 0.50），否则 `NONE`；然后 `gap_s >= sentence_s`（0.65 s）→ `SENTENCE`，`gap_s >= clause_s`（0.25 s）→ `CLAUSE`，否则 `NONE`；
  - VAD 不可用（`vad_available=False` 或 `silence_ratio=None`）：退化为仅按 gap 阈值分类。
- `classify_pauses(units, text, vad=None, *, config=None, protected_spans=None)`：
  - 对每一对相邻对齐单元（含跨分块边界）计算 `gap_samples = right.start_sample - left.end_sample`，重叠/乱序抛 `ValueError`；
  - VAD 可用时对区间 `[left.end_sample, right.start_sample)` 调用 `VadResult.silence_ratio()`（按 `vad.total_samples` 裁剪）；
  - 默认通过 `find_protected_spans(text)` 识别保护区间，边界两端字符位置任一严格落在保护区间内部则强制 `NONE`（`3.14` 拆分单元、`Mr.` 缩写均覆盖）；
  - VAD 为 `None` 或 `available=False` 时 `logger.warning("VAD 不可用，按时间间隙断句")`，每条 `PauseBoundary.reason` 标注 `gap-only (VAD unavailable)`；`PauseAnalysis` 暴露 `boundaries`、`categories`、`vad_available`、`warning`。

### 2.2 词元与保护区间（`text/tokens.py`）

- `ProtectedSpan(start, end, kind, text)` 半开区间；`find_protected_spans(text, abbreviations=DEFAULT_ABBREVIATIONS)` 汇总候选并按“起点早→更长→更高优先级”贪心选择互不重叠区间：
  - `version`：`v1.2.3` 等两段以上点分版本；
  - `date`：`2026-12-22`；
  - `phone`：`138-1234-5678` / 数字连字符组；
  - `thousands`：`1,000`、`1,234,567`（可带小数/百分号）；
  - `decimal`：`3.14`、`98.5%`；
  - `ratio`：`12:30`、`1:2`；
  - `model`：`A100`、`5G`、`ASR-33`、`3D` 等字母数字混排；
  - `abbreviation`：默认 `Mr.` `Mrs.` `Ms.` `Dr.` `Prof.` `St.` `vs.` `etc.` `e.g.` `i.e.` `U.S.` `No.` `A.M.` `P.M.`，可用 `abbreviations=` 替换列表；空列表禁用缩写保护。
- `PunctuationKind`：`COMMA`（`，,`）、`PERIOD`（`。.．｡`）、`TERMINAL`（`？?！!`）、`ELLIPSIS`（`…`/`⋯` 连续或三个以上 `.` 整体）、`OPEN_QUOTE`（`“‘（(【[《<「『〔{` 以及上下文判定为开引号的直引号）、`CLOSE_QUOTE`（`”’）)】]》>」』〕}` 及上下文判定为闭引号的直引号）、`OTHER`（顿号、分号、冒号、破折号、货币/百分号等）。
- `scan_text(text, units=(), abbreviations=...)`：
  - 对齐单元按 `[char_start, char_end)` 各生成一个 `WORD` 词元，文本取原文切片（保留 `ASR-33`、`3.14` 等内部受保护符号），携带 `unit_index/start_sample/end_sample`；
  - 单元外的受保护区间生成 `LITERAL protected=True`（例如 `Mr.` 中词元 `Mr` 后的 `.`；若受保护区间跨越下一个单元则在其起点截断，避免吞并后续词元）；空白为 `SPACE`；其余为 `PUNCT`；未对齐字母数字为 `LITERAL`；
  - 保证所有词元文本拼接严格等于原文；`ScannedText.unit_tokens()`、`boundary_is_protected(left_idx, right_idx)` 供上游使用；
  - `contains_han()` 用于中英文标点语境判定。

### 2.3 标点重建与开关过滤（`text/punctuation.py`）

- `RenderedToken`：词元/标点/空白/字面量，带 `unit_index/start_sample/end_sample`、`punct_kind`、`protected`、`auxiliary`（为英文标点补的空格）。`visible_when(keep)`：
  - `keep=True`：全部可见；
  - `keep=False`：隐藏 `COMMA`/`PERIOD` 标点 token 与 `auxiliary` 空格；受保护字面量、`TERMINAL`/`ELLIPSIS`/`OPEN_QUOTE`/`CLOSE_QUOTE`/`OTHER` 和普通空白均保留。
- `BoundaryRender`：记录每个相邻单元边界（及最后后缀）的 `category`、`style_language`（`zh`/`en`）、规范 token、`sentence_break`、`clause_break`。`PunctuatedTranscript` 保存 `prefix_tokens`、`word_tokens`、`boundaries`、`units`、`keep_comma_period`；`.tokens/.canonical_text` 为规范文本（含重建句读逗号/句号），`.text` 应用开关过滤。
- 处理流程（`rebuild_punctuation(scanned, pauses, keep_comma_period=...)`）：
  1. **语境判定**：根据 `SENTENCE` 级硬边界或原生终止标点（`？?！!`/省略号）划分句子范围，句内含汉字用 `zh`，否则 `en`；硬边界本身按前一句判断，后缀按最后一句判断。
  2. **边界簇预处理**：移除原生 `COMMA`/`PERIOD`（包括英文逗号句号）；保留其他标点、受保护字面量与空白；把簇末尾属于下一词元的开引号/开括号分离出来最后原样接回（避免在 `“下一句”` 前错误插入标点）。
  3. **按类别重建**：
     - `SENTENCE`：若已有问号/感叹号/省略号则不补；否则规范文本补 `。`（zh）或 `.`（en）；
     - `CLAUSE`：若已有其他语义标点（`；：、`/终止/省略号）则不补；否则补 `，`（zh）或 `,`（en）；
     - `NONE`：不补，只保留原有其他标点与折叠后的空格。
  4. **放置与空格**：
     - 中文：补入标点放在闭引号/闭括号之前，删除其相邻空格（中文相邻标点不留空格）；
     - 英文：去掉列表首尾分隔空格，补入标点放在闭引号/括号之后；后接下一词时保留原空格或补一个 `auxiliary` 单空格（不产生双空格）；原有多个空格折叠为一个。
  5. **最后后缀**：移除原生句读逗号/句号（按开关过滤）；若后缀原本有句读标点且无终止标点，规范文本补句末句号（中 `。`/英 `.`），终止标点/其他标点原样保留；后缀无标点时不额外补句号。
  6. **开关不变量**：规范 tokens 与开关无关；切换开关只通过 `visible_when` 隐藏句读逗号/句号（及 `auxiliary` 空格），因此段落的句子/分句结构、切条与时间轴保持完全一致。

### 2.4 行内换行（`text/wrapper.py`）

- `char_display_width()`：组合符/格式符 0，CJK/假名/谚文/东亚 W/F/A 字符 2，ASCII 1，制表符 4；`display_width()` 求和。
- `line_width_limit(text, config)`：含宽字符行 → `cjk_line_width * 2`（默认 32 半角单元 = 16 全角）；纯拉丁行 → `latin_line_width`（默认 42）。
- `wrap_text(text, config, protected_spans=...) -> WrapResult(lines, fits, line_spans)`：
  - 输入单行文本（含换行抛 `ValueError`）；先去除首尾空白；整行可容纳返回 1 行；
  - 候选断点：不位于受保护区间内部；不拆连续英文/拉丁字母数字词（`_is_word_char`）；不拆连续省略号点；下一个字符不在行首禁则集合 `，。、；：？！）》】”’…．,.;:?!)]}｡」』〉`；前一个字符不在行尾禁则集合 `（《【“‘([{「『〔`；
  - 动态规划在 2..`max_lines` 行中寻找可行切分（候选断点集合包含空格位置），成本二元组 `(非优先断点数, 各行宽度与目标宽度偏差平方和)`；优先断点为空格/紧邻空格/后接 `，,。.；;：:、！!？?…`；在第一个可行行数返回最优解；
  - 无法在 `max_lines` 内满足时返回 `WrapResult((), False, ())`，由 segmenter 继续拆条，不压扁行宽、不截断文本；
  - `line_spans` 为每行在原始输入字符串中的字符区间（已去首尾空格），供 segmenter 在规范行上按 token 过滤标点而保持断行位置。

### 2.5 字幕条切分（`subtitle/segmenter.py`）

- `segment_cues(transcript, layout=None, total_samples=None) -> SegmentationResult(spans, cues, reading_speed_warnings)`：
  - 校验词元时间单调不重叠；`SrtCue` 时间由 `samples_to_ms()` 整数换算，再经 `fit_cue_durations()` 只修复零时长条并 `validate_cues()` 校验。
  - **句划分**：在 `BoundaryRender.sentence_break`（`SENTENCE` 停顿或原生终止标点/省略号）处切句，绝不跨句合并。
  - **边界 token 归属**：拆条/切句处把边界簇拆成左（终止标点、闭引号等归上一条）与右（末尾开引号归下一条）；切点处空白丢弃，下一句开引号不会留在上一条末尾。
  - **单条判定**：时长 `words[b].end_sample - words[a].start_sample <= round(max_cue_duration_s * 16000)` 且 `wrap_text(规范文本)` 可放入 `max_lines` 行与行宽限制。
  - **拆条顺序**：先找 `clause_break` 内部边界（优先两侧单条均可容纳、按规范文本显示宽度差→时长差→索引取最均衡；无两侧均可容纳时取最均衡分句边界）；无分句边界则取内部停顿最大的词元边界（并列取最均衡）；全无停顿则取使左右显示宽度/时长最接近的词元边界；递归拆分直至每条满足限制。
  - **标点开关与行**：行断点基于规范文本计算的 `line_spans`；每行按 token 过滤（`visible_when`）后得到可见行，因此开关前后每条的字幕条数、起止毫秒、行数一致，差异仅在句读逗号/句号的显隐。
  - **时间**：`CueSpan.start_sample = words[a].start_sample`，`end_sample = words[b].end_sample`，`start_word_index/end_word_index` 可追溯；不做平均分配。
  - **阅读速度**：按可见文本非空白字母数字字符数 / 时长计算，含汉字用 `cjk_cps_warn`（默认 9），否则 `latin_cps_warn`（默认 17）；超阈值写入 `reading_speed_warnings` 并 `logger.warning`，不修改时间。
  - **极端单字词**：单个不可拆词元自身超时长/超行宽时保留单条/单行输出（规则禁止拆英文单词、截断文本或平均时间）。

---

## 3. 测试结果

```text
.\.venv312\Scripts\python.exe -m pytest -m "not gpu" -q
493 passed, 1 deselected in 15.26s

.\.venv312\Scripts\python.exe -m pytest tests/text tests/subtitle -q
130 passed in 0.47s
```

### 3.1 新增测试（73 项）

- `tests/text/test_tokens.py`：
  - 18 组保护模式矩阵（小数、百分比、版本、千分位、时间/比例、日期、电话、型号 `A100`/`5G`/`ASR-33`、缩写 `Mr./Dr./U.S./e.g./etc./No.`）；
  - 保护区间不吞句读标点、长匹配优先（`v1.2.3`、`1,000.50`）、自定义/空缩写列表；省略号非保护 span；
  - 标点字符分类矩阵（全角/半角逗号句号、句末问号感叹号、省略号、开闭引号括号、顿号分号冒号破折号货币符号、上下文直引号）；`contains_han`；
  - `scan_text` 拼接等于原文、对齐词元索引/时间/原文切片（`ASR-33`）、标点/空白/受保护 literal、与对齐单元交叉的小数拆分、`Mr.` 缩写 period 保护与 boundary 保护、`……`/`...` 整体 token、两点非省略号、无单元扫描、单元字符越界/重叠校验、endpoint 语义。
- `tests/text/test_punctuation.py`：
  - 中文逗号/句号重建与开关（`今天，我们去公园。你呢？` 开关文本、规范 token 相同、可见过滤后仅保留 `？`、boundary 元数据）；
  - 原生逗号在大停顿处替换为句号、空边界补逗号/句号、`NONE` 边界删除原句读标点；开关均一致；
  - 保护小数/千分位/版本/`98.5%` 不删除（`订单1,000件金额3.14万元`）；`Mr.` 缩写 period 作为受保护 literal 保留；
  - 问号/感叹号/省略号/`?!` 始终保留且不额外补句号；顿号、冒号、分号保留；冒号+开引号不补逗号；`。”` 中文闭引号前置；
  - `；：、` 在无 pause 时仍构成 `clause_break`；英文风格 `, ` / `. `、多空格折叠、英文标点置于闭引号外；中文插入标点相邻空格清理；中文/英文混合句子的语境风格；空单元/边界数量错误。
- `tests/text/test_wrapper.py`：
  - 显示宽度/行宽限制/组合符宽度；单行去空白 span、空文本/换行输入错误；中文均衡两行、超两行 `fits=False` 与 `max_lines=3`；
  - 标点后优先断行、英文空格均衡；受保护 `3.14/12:30/1,000/v1.2.3` 不被拆且完整存在于某行、长单词不可拆 `fits=False`、空格拆词；
  - 行首禁则逗号、行尾禁则开括号；`max_lines=1`；默认宽度下 32/33 CJK 与 42/43 Latin 边界。
- `tests/subtitle/test_pauses.py`：
  - 阈值表精确边界（1.0/0.65/0.64...、0.4/0.25/0.1 s、占比 0.5/0.49、protected、VAD 缺失、自定义阈值、非法参数）；
  - 1.0/0.4/0.1 s 夹具为 SENTENCE/CLAUSE/NONE 且 gap/silence/calls 正确；低静音占比抑制；逐边界不同占比；`3.14` 与 `Mr.` 保护边界强制 NONE；
  - VAD 缺失/VadResult 不可用日志警告与 gap-only；自定义阈值；空/单单元；时间重叠报错；VAD 总长度裁剪。
- `tests/subtitle/test_segmenter.py`：
  - 基础中文 2 条与标点开关条数/时间/首尾单元一致；1.0/0.4/0.1 s 停顿夹具（`甲。` / `乙，丙丁`）与开关文本；受保护 `3.14` 因保护边界不加句号保持单条；
  - 受保护千分位/小数开关时间一致；句子边界不合并；短停顿处原生问号仍切句；引号及跨句开引号归属正确（`他说：“今天下雨。”` / `然后走了。` 与 `第一句。` / `“第二句”`）；英文句子/开关；
  - 长句优先分句边界、无分句取最大内部停顿、无停顿取均衡边界（15/25 词元多条约 6 s 上限、文本无丢失重复、词元覆盖连续）；40 字两行放不下时拆条而非压窄，30 字两行均衡 30/30 单元；
  - 阅读速度警告不改时间（中文阈值与英文阈值）；零时长单元最小 1 ms 修复；空转写返回空结果。
- `tests/subtitle/test_m6_flow.py`：
  - 停顿分类 → 扫描 → 标点重建 → 切条完整链路；`今天，我们去公园。你呢？` 断言分类、规范/可见文本、7 个边界、2 条字幕、总采样 31400、开关时间一致；
  - VAD 不可用降级日志与 gap-only 全流程；低静音占比抑制标点；受保护 `3.14` 全流程两模式保持单条。

### 3.2 原有回归

- M1–M5 原有 420 项测试全部通过（新增 73 项，总数 493）；GPU 测试（1 项）标记 `gpu` 仍被 `-m "not gpu"` 排除。

---

## 4. 真实 30 秒对齐结果 + 真实 VAD 冒烟（本机，2026-12-22）

数据来源：M5 保存的 `artifacts/m0/spike_0.6b_aligner_only.json`（`samples/sample.mp3` 02:00–02:30 片段的 0.6B 识别文本 160 字符、127 个对齐单元），用 M5 `map_tokens_to_char_ranges()` 重建字符区间；VAD 用 M4 内置 Silero VAD 对 `sample_120s_30s.wav`（480,000 采样）真实推理（938 帧）；停顿阈值用 `PauseConfig()` 默认值；排版用 `LayoutConfig()` 默认值（6 s / 2 行 / 16 全角 / 42 半角）。

| 检查项 | 实际结果 |
|---|---|
| 停顿分类（127 单元 → 126 个边界） | `NONE` 115、`CLAUSE` 7、`SENTENCE` 4；受保护区间 0 个（该片段无阿拉伯数字/缩写内部符号） |
| 标点开启（keep=True）字幕条数 | 7 条；最长条 5.68 s；最多 2 行；行宽/行首/行尾禁则违规 0；阅读速度警告 0 |
| 标点关闭（keep=False）字幕条数 | 7 条；最长条 5.68 s；最多 2 行；违规 0 |
| 开关不变性 | 7 条起止毫秒逐条完全一致；行结构与条数完全相同，仅句读逗号/句号消失 |
| 预览（开启） | `0–3360 ms`「命令从键盘上输入进去，\n结果被打印在纸上。」；`4400–7760 ms`「现在的TTY这个缩写也是\n从Teletype留下来的。」；…；`29680–30000 ms`「最初。」 |
| 预览（关闭） | `0–3360 ms`「命令从键盘上输入进去\n结果被打印在纸上」；`4400–7760 ms`「现在的TTY这个缩写也是\n从Teletype留下来的」；…；`29680–30000 ms`「最初」 |
| 数字策略现状 | 仍为模型输出的中文数字：`Altair八八零零`、`ASR三三`、`一九七零年代`（T6.7 未实施） |

结果文件（本地，不纳入 Git）：`artifacts/m6/real_30s_m6_summary.json`。

---

## 5. 与设计/计划的偏差与已知限制

1. **T6.7 ITN 未实施（待产品确认）**：设计 8.1 明确数字策略为待产品确认项，M6 按“确认前不静默改变输出约定”保留模型输出的中文数字（真实 30 秒结果中 `八八零零`、`三三`、`一九七零` 未改写）。若产品要求阿拉伯数字，需实现带字符位置映射的 ITN 并保证时间轴不变；若接受中文数字，在 M8 验收记录中标注豁免。该条件项不阻塞 M7 流水线整合。
2. **M6 尚未接入主界面与流水线**：`AppController` 仍运行 M3 占位任务；`TranscriptionPipeline` 与真实 SRT 写出在 M7 接入。M6 已完成纯逻辑模块与真实文本/VAD 冒烟。
3. **标点重建以规范文本承载开关**：`PunctuatedTranscript.tokens/.canonical_text` 始终包含规范重建的句读逗号/句号，`.text` 与 segmenter 可见输出按 `keep_comma_period` 过滤；这样保证开关不改变切条与时间轴。若外部直接读取 `.tokens` 需注意它们是规范 token（用 `visible_when()`/`filter_punctuation()` 得到可见集合）。
4. **引号/括号清理范围**：实现保留原生问号/感叹号/省略号/引号/括号，删除句读后丢弃空标点簇，重建句号/逗号按中文放闭引号前、英文放闭引号后；未做跨句的复杂引号配对修复/语义引号重排（超出本里程碑规则范围，真实模型引号较少）。
5. **中文换行不依赖分词**：行内换行基于字符断点、禁则、受保护片段与宽度均衡；对无标点的长中文词可能在字间换行（真实 30 秒冒烟中「节/目」跨行），不会拆英文单词/数字或违反禁则。若 M8 需要更严格语义换行可引入词级信息，但不属于 M6 规则。
6. **极端单不可拆词元**：若单个对齐单元自身时长超过 6 s 或显示宽度超过行宽且无法拆分（如超长英文单词），segmenter 保留该单元单条/单行输出而不拆词、不截断、不平均时间；正常语句与真实样例均满足时长/行宽/行数限制。
7. **阅读速度公式**：按可见文本非空白字母数字字符数除以条时长计算，仅记录 `reading_speed_warnings` 与警告日志；中文/英文语境按条内是否含汉字选择阈值，不改时间轴。
8. **真实样例范围**：真实冒烟使用 M0 保存的 30 秒片段对齐结果与 M4 真实 VAD，未对完整 17 分钟 `sample.mp3` 做 M6 全流程冒烟（M7/M8 接入完整流水线后执行）。

---

## 6. 后续（M7）

- 新增 `TranscriptionPipeline`：`Decoder → SileroVad → ChunkPlanner → StageRunner(ASR→Align) → scan_text → classify_pauses → rebuild_punctuation → segment_cues → SrtWriter`，加权进度事件、阶段日志、取消检查点与临时目录清理。
- 用真实流水线替换 `AppController` 占位任务；启用“打开输出目录”；在 M7 端到端夹具与真实 `sample.mp3` 上验证 M6 标点/拆条/换行、零时长修复、对齐失败不产出部分 SRT。
- M8 根据产品确认决定 T6.7 ITN 或中文数字豁免，并用真实样例校准 `PauseConfig` 阈值与 `LayoutConfig` 行宽/阅读速度参数。
