# Voice2SRT M5 实施与验证报告

- 版本：v1.0
- 日期：2026-12-22
- 状态：**M5 已完成**
- 对应计划：[开发计划](development-plan.md) M5（T5.1–T5.5）
- 依据文档：[设计文档](design.md)（v0.8）、[M0 可行性验证报告](m0-feasibility.md)、[M4 实施与验证报告](m4-report.md)

---

## 1. 完成摘要

| 任务 | 状态 | 交付 |
|---|---|---|
| T5.1 适配器加载器与阶段子进程 | 完成 | `asr/qwen3.py`、`align/qwen3.py`、`inference_runtime.py`、`models/adapters.py`（适配器工厂）、`workers/contracts.py`、`workers/stage_common.py`、`workers/asr_stage.py`、`workers/align_stage.py`、`workers/stage_runner.py`、`workers/model_binding.py`：本地目录加载、离线环境变量、确定性解码、进程隔离的两阶段子进程、JSON 交换、取消终止、退出码/stderr/OOM 转换、峰值显存/PID 指标 |
| T5.2 ASR 分块推理 | 完成 | `Qwen3AsrAdapter.transcribe()`：16 kHz 单声道分块输入、自动语言/原生标点、空结果返回空文本、确定性 `do_sample=False`；ASR 阶段按分块读写 PCM 切片并输出文本/语言 |
| T5.3 强制对齐适配器 | 完成 | `Qwen3ForcedAlignerAdapter` + `align/mapping.py`：令牌到原文字符区间映射（跳过空白/标点、合并拉丁数字令牌）、秒→采样点整数四舍五入、对齐语言选择（中英混说/纯英文/其他语言）、字符区间与全局采样偏移 |
| T5.4 对齐校验与恢复 | 完成 | `align/validation.py`（时间范围/单调/相邻不重叠/零时长合法/字符覆盖与顺序校验）、`align/recovery.py`（整体 → VAD 语音段拆小 → 原生标点句子拆小 → 带分块序号的 `AlignmentError`；无平均时间兜底） |
| T5.5 真实适配器测试 | 完成 | `tests/adapters/` 66 项单元/夹具测试（覆盖适配器、映射校验、恢复、阶段执行、阶段运行器、模型绑定）；`tests/gpu/` 1 项慢测（GPU + 本地 30 秒样例，自动跳过缺失权重）；`tests/ui/test_controller.py` 新增 1 项 OOM 回 UI 状态机提示测试；真实 0.6B/1.7B 冒烟见第 4 节 |

```text
pytest -m "not gpu"        → 420 passed, 1 deselected in 16.13s
tests/adapters             → 66 passed
tests/gpu -m gpu           → 1 passed in 51.52s
compileall                 → 通过
```

---

## 2. 模块实现

### 2.1 运行时与适配器工厂（`inference_runtime.py`、`models/adapters.py`）

- **离线环境**：`OFFLINE_ENVIRONMENT` 强制设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`、`HF_HUB_DISABLE_TELEMETRY=1`、`TOKENIZERS_PARALLELISM=false`。阶段子进程模块顶部、适配器构造/加载前以及主进程启动子进程时的环境副本都会调用 `apply_offline_environment()`，确保在导入 `transformers`/`qwen_asr` 之前生效。
- **设备/dtype**：默认 CUDA 可用时 `cuda:0` + `bfloat16`，否则 `cpu` + `float32`；支持显式 `device`/`dtype` 字符串（`"float32"`、`"torch.bfloat16"` 等），无效 dtype 由适配器转换为 `ModelInferenceError`。
- **显存指标**：`reset_peak_memory()`、`synchronize()`、`collect_vram_metrics()` 提供与 M0 相同的 `max_memory_allocated_mb`、`max_memory_reserved_mb`、`peak_vram_mb`、`free_vram_mb_after`、`total_vram_mb`（仅 CUDA；CPU 返回 `{}`）。
- **错误翻译**：`is_oom_error()` 识别 `OutOfMemoryError`、`CUDA out of memory`、`CUBLAS_STATUS_ALLOC_FAILED`、`cudnn_status_alloc_failed`、`not enough memory`、中文“显存/内存不足”等；`translate_inference_exception()` 转为 `ModelOutOfMemoryError` 或 `ModelInferenceError`。OOM 消息固定为“显存不足：{动作}失败（模型）”。**请改用更轻量的本地模型（例如 Qwen3-ASR-0.6B），或在没有足够独立显存时使用 CPU 模式后重试。**
- **适配器工厂**（`models/adapters.py`）：
  - `create_asr_adapter("qwen3_asr", model_dir, **kwargs)` → 未加载的 `Qwen3AsrAdapter`；
  - `create_aligner_adapter("qwen3_forced_aligner", model_dir, **kwargs)` → 未加载的 `Qwen3ForcedAlignerAdapter`；
  - 未知/未实现适配器抛 `ModelLoadError`；重模块仅在工厂调用后延迟导入，不增加目录校验/UI 启动开销。
- **模型绑定**（`workers/model_binding.py`）：`bind_model(manager, model_id)` 用 `ModelManager` 的启用模型、组件快照与本地状态解析为 `BoundModel`（`asr`、可选 `aligner`、全部 `components` 及本地目录）；未下载/不完整/不存在组件抛 `ModelNotFoundError`，组件形状异常抛 `ModelLoadError`。

### 2.2 Qwen3-ASR 适配器（`asr/qwen3.py`）

- 构造参数：`model_dir`、`device`、`dtype`、`max_new_tokens=512`、可选 `model_loader`（测试注入；默认延迟导入 `Qwen3ASRModel.from_pretrained`）。
- `load()`：校验目录存在 → 强制离线环境 → 解析设备/dtype → 重置显存峰值 → 计时加载 `Qwen3ASRModel.from_pretrained(local_dir, dtype=..., device_map=..., max_inference_batch_size=1, max_new_tokens=...)` → 强制生成配置 `do_sample=False` 并调用 `model.eval()` → 记录加载耗时/设备/dtype。
- `transcribe(audio, sample_rate)`：要求 16 kHz 与一维 float32；空数组直接返回 `RawTranscript("", "")` 不加载模型；否则确保已加载，调用 `transcribe(audio=(array, 16000), language=None, return_time_stamps=False)`（不强制语言、允许原生标点、不启用内部时间戳/对齐）；结果取 `text.strip()` 与 `language.strip()`；无结果返回空文本。加载/推理异常经 `translate_inference_exception(action="加载识别模型"/"语音识别")` 转换为可读错误。
- `name()` = `qwen3_asr:<目录名>`；提供 `unload()` 尽力释放（子进程退出仍是真正的显存回收手段）。
- 真实模型的 `generation_config.json` 本身为 `do_sample=false`，适配器仍显式强制，保证确定性。

### 2.3 强制对齐适配器与字符映射（`align/qwen3.py`、`align/mapping.py`）

- **对齐语言选择** `choose_alignment_language(text, asr_language)`：
  - 文本含汉字：默认 `Chinese`；识别语言首项为 `Japanese`/`Korean` 时沿用该语言；
  - 纯拉丁文本：默认 `English`；若识别语言给出其他受支持的非中文语言（如 `French`、`German`）则沿用；
  - 其余（数字/无字母）沿用识别语言首项；未知/空时默认 `Chinese`。
- **令牌→原文字符区间** `map_tokens_to_char_ranges(text, tokens)`：
  - 与对齐器一致，只保留 Unicode 字母/数字/撇号（`is_alignment_kept_char`），跳过空白、标点、符号；
  - 逐令牌按顺序匹配“原文保留字符流”，记录首/末保留字符的原文字符下标（`char_start = first_index, char_end = last_index + 1`）；`ASR-33` 这类对齐器清洗后合并的令牌可跨标点匹配为 `"ASR-33"` 的字符区间；不匹配/超出/空令牌抛 `AlignmentError`；未覆盖的尾部留给校验器报告覆盖失败。
- **适配器** `Qwen3ForcedAlignerAdapter`：
  - 加载同 ASR（默认 `Qwen3ForcedAligner.from_pretrained(local_dir, dtype=..., device_map=...)`），`inner.eval()`；
  - `align(audio, text, language)`：空文本/纯标点返回 `[]` 不加载；校验一维 float32 且非空；调用 `align(audio=(array, 16000), text=text, language=选择后的语言)`；读取 `ForcedAlignResult.items`，按上述映射生成 `AlignedUnit`（`text` 为对齐令牌、`char_start/char_end` 原文区间、`start_sample/end_sample` 为分块内采样点、`confidence` 若提供则保留）；`seconds_to_samples()` 使用 16 kHz 整数四舍五入；负时间/结束早于开始/缺时间/非有限值等抛 `AlignmentError`；推理异常翻译为 `ModelInferenceError`/`ModelOutOfMemoryError`。

### 2.4 对齐校验（`align/validation.py`）

`validate_alignment(units, text, chunk_length_samples, chunk_index=0)` 逐块检查：

1. 每个单元时间非负、`end >= start`、`end <= chunk_length_samples`；相邻单元 `next.start >= prev.end`（不重叠、单调不减、起点不倒退）；零时长单元 `start == end` 合法，不拉伸；
2. 每个单元字符区间 `[char_start, char_end)` 在原文范围内且含可对齐字符；`normalize_alignment_text(unit.text)` 必须等于该区间内原文保留字符；
3. 所有单元按顺序恰好覆盖原文全部保留字符一次：重复覆盖报“重复覆盖已对齐字符”，跳过字符报“遗漏了 N 个非标点字符”，结尾缺失报“未覆盖全部非标点词元（已覆盖 x/y）”；原文没有保留字符时仅接受空单元列表。

失败抛 `AlignmentValidationError(AlignmentError)`，消息为 `分块 {chunk_index} 对齐校验失败：{原因}`；通过返回 `AlignmentReport(unit_count, kept_chars, covered_kept_chars)`。

### 2.5 对齐失败恢复（`align/recovery.py`）

`align_with_recovery(aligner, audio, text, language, *, vad_segments=None, chunk_index=0)`：

1. **整体尝试**：调用对齐器并校验；通过返回 `AlignmentOutcome(mode="direct", attempts=1)`。空文本/纯标点返回 `mode="empty", attempts=0`；空音频抛带分块序号的 `AlignmentError`。
2. **VAD 语音段拆小**（仅当首次尝试返回了可用的字符/时间单元且 VAD 给出 ≥2 段）：
   - 用首次尝试每个单元的时间中点把单元归属到 VAD 段；每段取所归属单元的原文区间 `[min(char_start), max(char_end))` 作为该段子文本；
   - 截取对应语音段音频 `<分块音频[s:e]>` 重新对齐并校验子结果；子结果采样点加 `s`、字符区间加子文本起点后拼接，最后按原文与原分块长度整体校验；
   - 通过返回 `mode="vad_split"`。
3. **按原生标点句子拆小**（VAD 步骤失败或只有 1 段）：
   - `split_sentences_with_spans()` 按 `。！？!?；;…`、英文句点（避开小数与 `Mr./Dr./etc.` 等缩写）及闭引号拆句并保留原字符偏移；
   - 用首次尝试单元的字符中点把单元分配到句子；按各句单元近似时间区间取相邻组间隙中点作为音频切分边界（首句从 0、末句到分块结尾），逐句重新对齐与校验，偏移采样点/字符后整体校验；
   - 通过返回 `mode="sentence_split"`。
4. 仍失败抛 `AlignmentError("分块 {index} 对齐失败（已尝试 N 次）：{最后失败原因}")`。不生成平均分配时间。
5. 若整体尝试在返回任何单元前即抛异常，则没有可用的字符/时间映射进行切分，直接抛带分块序号的 `AlignmentError`；任何 OOM（原始异常经 `is_oom_error` 识别，或已是 `ModelOutOfMemoryError`）和 `ProcessingCancelled` 始终向上冒泡，不转为通用对齐失败。

### 2.6 阶段子进程与主进程运行器（`workers/`）

**请求/结果契约**（`workers/contracts.py`，`schema_version = 1`）：

```json
// ASR 请求
{"schema_version":1,"stage":"asr","pcm_path":"<abs audio.f32>","sample_rate":16000,
 "component":{"id":"qwen3-asr-0.6b","adapter":"qwen3_asr","model_dir":"<abs>"},
 "options":{"device":null,"max_new_tokens":512},
 "chunks":[{"index":0,"start_sample":0,"end_sample":480000}]}

// 对齐请求 chunk 额外带 text / language / vad_segments（分块内局部采样）
{"index":0,"start_sample":0,"end_sample":480000,"text":"...","language":"Chinese",
 "vad_segments":[[7680,46080],[58880,77824]]}
```

- **ASR 阶段**（`workers/asr_stage.py`）：
  - 读取请求 JSON、只读 memmap 打开 PCM、校验分块范围/序号唯一；默认工厂 `create_asr_adapter(adapter, model_dir, device=..., max_new_tokens=...)`；
  - 加载引擎（`load()` 如存在）并计时；逐块复制 PCM 切片调用 `transcribe(audio, 16000)`，记录每块 `infer_s`、文本、语言；空文本保留为空字符串；
  - 结果 `chunks=[{index,start_sample,end_sample,text,language,infer_s}]`，`metrics` 含 `stage/process(pid,python,executable)/device/dtype/load_s/infer_s/total_s/chunk_count/vram 项/engine`；状态文件依次写 `loading → running(current) → done`；
  - 异常由 `stage_cli_main` 写入 `--error` JSON（`type` 为翻译后的异常类名，附 `message`、`detail`、`original_type`）并以退出码 1 结束。
- **对齐阶段**（`workers/align_stage.py`）：
  - 在 ASR 子进程完全退出后由主进程启动；校验请求（含 `vad_segments` 为分块内有效局部区间）；
  - 默认工厂 `create_aligner_adapter(...)`；逐块：空文本直接输出空单元与 `mode="empty"`；否则调用 `align_with_recovery()`，将局部单元采样点加上分块 `start_sample` 得到**全局采样点**（并校验落在分块全局范围内），字符区间为分块原文内下标；输出 `language_used`、`units`、`mode`、`attempts`、`infer_s`；
  - 结果 `metrics` 额外含 `recovery_modes` 计数；每个分块有 `AlignmentError` 时整个阶段写错误 JSON 并以 1 退出（不写部分结果文件）。
- **主进程运行器**（`workers/stage_runner.py`）：
  - `run_stage_process()` 写请求 JSON，删除旧结果/错误/状态/日志文件，以 `python -m voice2srt.workers.{asr|align}_stage --request --result --error --status` 启动子进程（`CREATE_NO_WINDOW`、stdin 空、日志重定向到工作目录文件、子进程环境强制离线变量+UTF-8+开发源码根 `PYTHONPATH`）；
  - 轮询 `cancel_event`、`--status` 文件变化（`status_callback`，回调异常不影响任务）、超时与退出码；取消时 `terminate()` → 等待 3 s → `kill()` 并抛 `ProcessingCancelled`；
  - 优先读取结构化错误 JSON 并按类型映射：`ModelOutOfMemoryError`、`ModelLoadError`、`ModelInferenceError`、`AlignmentError`/`AlignmentValidationError`→`AlignmentError`、`ProcessingCancelled`；无错误文件时按退出码与 stderr 分类：含 OOM 特征→`ModelOutOfMemoryError`（附轻量模型/CPU 提示），否则 `ModelInferenceError("...子进程异常退出（退出码 N）：{stderr 摘要}")`；成功但结果文件缺失/无效 JSON/格式错误→`ModelInferenceError`；
  - `StageRunner.run_asr()` / `run_align()` 把结果解析为 `AsrStageOutput` / `AlignStageOutput`（`AsrStageChunk`、`AlignStageChunk`、`AlignedUnit` 元组、`metrics`、原始 `raw`）。

---

## 3. 测试结果

```text
.\.venv312\Scripts\python.exe -m pytest -m "not gpu" -q
420 passed, 1 deselected in 16.13s

.\.venv312\Scripts\python.exe -m pytest tests/gpu -m gpu -q -s
1 passed in 51.52s
```

### 3.1 新增测试（M5 新增 67 项非 GPU 测试）

- `tests/adapters/test_mapping_validation.py`：
  - 保留字符规则与规范化；`choose_alignment_language` 16 组参数（中文、英文、中英混说、法语、日/韩、数字、空文本、未知语言）；
  - `map_tokens_to_char_ranges` 跳标点/空格、`ASR-33`/`3.14` 合并令牌、不匹配/超长/空令牌错误；
  - `split_sentences_with_spans` 中英文句子、数字小数不拆、`Mr.` 缩写不拆、引号闭合、空/纯标点；
  - `validate_alignment` 通过场景（零时长、跨逗号合并令牌、空文本）、时间问题（相邻重叠、倒退、越界、零时长在结尾、无效块长）、覆盖问题（缺尾、漏中间字符、重复覆盖、文本不符、字符区间无效/空、标点单元、纯标点文本却返回单元）。
- `tests/adapters/test_adapters.py`：
  - 离线环境强制/仅填充模式；OOM 检测与翻译消息（含“改用更轻量的本地模型”“CPU 模式”）；
  - ASR 适配器：本地目录加载、离线环境、加载参数（CPU/float32/max_new_tokens）、`do_sample=False` + `eval()`、一次加载复用、空结果、空音频不加载、sample_rate/维度校验、缺失目录、加载/推理 OOM 与普通错误翻译、无效 dtype、无结果；
  - 对齐适配器：秒→采样点舍入、令牌→字符区间与零时长单元、语言选择、`eval()`、空文本不加载、映射错误、负/反转时间、缺时间字段、推理错误/OOM、`unload`；
  - 适配器工厂创建未加载实例与未知名称错误。
- `tests/adapters/test_recovery.py`：
  - 整体通过（含零时长保留）；
  - 整体重叠 → VAD 两段拆分成功（调用文本/长度、采样与字符偏移正确、最终校验通过）；
  - VAD 拆分失败 → 按句拆分成功（3 次尝试、失败记录、偏移正确）；
  - 无 VAD 段时直接按句拆分（英文句子与字符偏移）；
  - 所有恢复尝试失败 → 带分块序号与尝试次数的 `AlignmentError`；整体异常 → `AlignmentError`；OOM 原始异常与已翻译异常均向上抛 `ModelOutOfMemoryError`；`ProcessingCancelled` 向上抛；空文本/非一维/空音频；单段 VAD 不触发 VAD 拆分而走句子路径。
- `tests/adapters/test_stages.py`：
  - 请求构造契约校验与序列化（分块范围、vad 区间、空 chunks）；
  - `execute_asr_stage`：多块结果/语言/范围/infer_s、PCM 切片与全局值一致、load 一次、指标/PID、状态序列、OOM/普通/加载错误翻译、无效范围/重复 index/缺失 PCM、引擎取消传播、默认工厂参数透传；
  - `execute_align_stage`：非零分块起点（+1000）全局采样点映射与往返校验、语言/模式/attempts/infer_s、状态、VAD 拆分与句子拆分恢复元数据、空文本块不调用对齐器、穷尽失败 `AlignmentError` 定位分块、加载 OOM、vad 区间非法、对齐器/加载取消传播；
  - `stage_cli_main`：成功写结果与状态、错误写结构化错误与状态并退出 1、坏 JSON 请求写错误；`write_status(None)` 无害。
- `tests/adapters/test_stage_runner.py`：
  - 阶段错误类型映射；退出码/stderr 分类（OOM、崩溃摘要、空 stderr、长 stderr 截断）；
  - 成功路径：轮询状态回调、请求 JSON、固定 `-m` 模块命令、离线/UTF-8 子进程环境、stdin 空；
  - 错误文件 OOM 抛 `ModelOutOfMemoryError`；无错误文件崩溃 stderr 摘要；OOM stderr 转 OOM；缺失结果/坏 JSON；启动 OSError；非法 stage/轮询间隔；开始前取消与运行中取消（终止/等待）；超时终止；`StageRunner` 解析 ASR/对齐类型化输出与畸形输出；
  - **真实子进程集成**（无 GPU/权重）：启动真实 `asr_stage`/`align_stage` 处理缺失模型目录请求，子进程写结构化错误文件，运行器映射为 `ModelLoadError`（消息含“ASR/对齐模型目录不存在”）；
  - `bind_model`：解析本地 0.6B 组件目录/对齐器；未下载模型/不存在模型/缺对齐器报错；防御性多 ASR/多对齐器/缺组件规格错误。
- `tests/ui/test_controller.py` 新增：处理工作抛 `ModelOutOfMemoryError`（含 OOM 提示）→ 控制器经 `ErrorEvent` 回到 `IDLE`，`show_error("处理失败", message)` 包含“显存不足”“改用更轻量的本地模型”“CPU 模式”“qwen3-asr-1.7b”，状态行“处理失败”，错误日志记录。
- `tests/gpu/test_qwen3_gpu.py`（`gpu` + `slow` 标记，缺失本地权重/30 秒片段自动 skip）：真实本地 0.6B/1.7B ASR 子进程 → 对齐子进程，校验文本非空、语言非空、对齐覆盖 100%、采样范围、两阶段 PID 不同、CUDA 下峰值显存记录且对齐峰值 <3000 MB（防同进程显存残留），1.7B 下 ASR 峰值大于对齐峰值。

### 3.2 原有回归

- M1–M4 原有 353 项测试全部通过（新增 66 + 1 = 67 项，总数 420）。

---

## 4. 真实模型与样例验证记录（本机，2026-12-22）

环境：官方 Python 3.12.10，PyTorch 2.9.1+cu128，RTX 5060 Laptop 8GB（桌面基线占用后可用显存有限）；`qwen3-asr-0.6b` 与 `qwen3-forced-aligner-0.6b` 取自应用管理的本地模型目录，`qwen3-asr-1.7b` 取自 M0 本地目录 `%LOCALAPPDATA%\Voice2SRT\m0_models_ms\qwen3-asr-1.7b`（本地临时目录，不纳入 Git）；样例为 `samples/sample.mp3` 02:00.000–02:30.000 的 30.000 秒片段（`sample_120s_30s.wav`，480,000 采样）。

### 4.1 30 秒样例：0.6B 与 1.7B 独立两阶段

| 指标 | 0.6B + 对齐器 | 1.7B + 对齐器 |
|---|---|---|
| ASR 子进程 PID | 111756 | 69288 |
| 对齐子进程 PID | 85636 | 101584 |
| ASR 设备 / dtype | cuda:0 / bfloat16 | cuda:0 / bfloat16 |
| ASR 加载 / 推理 / 总耗时（含子进程启动） | 8.874 / 4.553 / 13.438 s（外层 14.7 s） | 12.926 / 4.864 / 17.800 s（外层 19.23 s） |
| ASR 峰值分配 / 预留显存 | 1789.2 / 1864.0 MB | 4480.8 / 4548.0 MB |
| 对齐加载 / 推理 / 总耗时 | 8.106 / 0.800 / 8.910 s（外层 10.17 s） | 9.359 / 0.828 / 10.193 s（外层 11.48 s） |
| 对齐峰值分配 / 预留显存 | 1983.6 / 2066.0 MB | 1983.6 / 2066.0 MB |
| 识别文本 / 语言 | 160 字符 / Chinese | 160 字符 / Chinese |
| 对齐单元 / 覆盖 | 127 / 147 字符（100%） | 127 / 147 字符（100%） |
| 零时长单元 / 时间范围 | 3 / 0–480,000 采样 | 3 / 0–480,000 采样 |
| 对齐模式 / 尝试次数 | direct / 1 | direct / 1 |
| 校验报告 | `AlignmentReport(127, 147, 147)` | `AlignmentReport(127, 147, 147)` |

- 两个阶段 PID 不同：ASR 子进程退出后操作系统回收其显存，对齐子进程峰值约 **1984 MB**，与 M0 独立进程基线（1983.6 MB）一致；1.7B 下 ASR 峰值 4480.8 MB 明显高于对齐峰值，证明未在同一 CUDA 进程中叠加。M0 记录的 0.6B 文本差异（`Teletype` 大小写、末尾标点）仍存在；数字仍为中文数字（`八八零零`、`三三`、`一九七零`），产品决策（ITN）留待 M6 T6.7，M5 不改写文本。
- `pytest tests/gpu -m gpu -q -s` 重跑结果（1 passed in 51.52 s）：0.6B `asr_pid=94988 align_pid=33280 asr_vram=1789.2MB align_vram=1983.6MB units=127 chars=147/147`；1.7B `asr_pid=47308 align_pid=102528 asr_vram=4480.8MB align_vram=1983.6MB units=127 chars=147/147`。

### 4.2 完整 `sample.mp3` 规划分块（非零偏移）真实两阶段（0.6B）

使用 M4 `decode_audio` + `SileroVad` + `plan_chunks` 处理完整 `samples/sample.mp3`（16,286,976 采样 / 1,017,936 ms / 16:57.936；全文 VAD 342 段 / 32 块），取第 2 块（chunk index 1）`[482304, 968704)`（486,400 采样 ≈30.4 s，含 5 个分块内局部 VAD 语音段）送入真实两阶段子进程：

| 检查项 | 实测结果 |
|---|---|
| ASR（0.6B） | PID 97228；耗时 11.28 s；文本 52 字符；语言 Chinese；峰值 1789.2 MB |
| 对齐（0.6B 对齐器） | PID 112628；耗时 9.47 s；41 个单元；语言 Chinese；模式 direct / 1 次尝试；峰值 1990.7 MB |
| 分块内校验 | `AlignmentReport(unit_count=41, kept_chars=48, covered_kept_chars=48)`；零时长 0；局部时间范围 5,120–481,280（分块长度 486,400 内） |
| 全局采样偏移 | 全局时间范围 = 482,304 + [5,120, 481,280] = [487,424, 963,584]，完全落在分块绝对范围 `[482304, 968704)` 内；文本“用它去 Web coding 一个游戏…”与 M4 分块偏移一致 |
| 结果留存（本地，不纳入 Git） | `artifacts/m5/chunk1_06b_smoke.json`、`artifacts/m5/smoke_1.7b_text.txt`、`artifacts/m5/smoke_1.7b_metrics.json` |

### 4.3 离线与耗时说明

- 阶段子进程环境已强制离线变量（单元测试验证 `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` 等），模型只从本地目录加载；真实 GPU 运行未触发下载（无网络请求日志，模型目录均为已有本地目录）。
- 耗时包含 Python 进程启动、首次模型加载（受 Windows 文件缓存与桌面显存占用影响）；子进程每次任务独立加载模型是进程隔离的预期代价，M7 可按任务复用同一阶段进程内的多块推理（当前 ASR/对齐阶段已按分块循环，只加载一次）。

---

## 5. 与设计/计划的偏差与已知限制

1. **M5 尚未接入主界面流水线**：交付为适配器、阶段子进程、运行器、校验恢复模块及测试；`AppController` 仍运行 M3 占位任务，真实“解码 → VAD → 分块 → ASR 子进程 → 对齐子进程 → 字幕”在 M7 接入。OOM 到 UI 状态机路径通过控制器 `ErrorEvent` 测试验证，尚未用真实模型触发 UI 弹窗（M7 联调）。
2. **完整 17 分钟 `sample.mp3` 全块推理未执行**：真实模型测试使用 `sample.mp3` 的 30 秒片段（0.6B/1.7B 均通过）及由完整 `sample.mp3` 经 M4 规划出的非零偏移分块（0.6B 通过，验证全局偏移）；完整 32 块端到端耗时/峰值记录留待 M7/M8 验收。1.7B 权重目前位于 M0 本地目录，未加入用户 `models.toml` 管理目录（仅影响本地测试，不进入仓库）。
3. **对齐恢复依赖首次尝试的字符/时间映射**：若对齐器在返回任何单元前直接抛异常，恢复无法在不平均分配时间的前提下切分文本/音频，直接抛带分块序号的 `AlignmentError`；实际模型推理中的 OOM/取消仍按 OOM/取消处理。若需要进一步提高异常首轮恢复率，可在 M7 结合 ASR 块内 VAD 做文本预分段（属于增强，不影响当前验收路径）。
4. **CPU 路径**：适配器支持 CPU + float32，但真实 GPU 测试与冒烟均在 CUDA 上运行；CPU 上 1.7B 仍不推荐（与设计一致），无 GPU 环境的真实 CPU 耗时未单列基线。
5. **`free_vram_mb_after` 语义**：阶段 `metrics` 在模型仍驻留时采样该值，不能单凭它判断进程退出后显存回收；隔离证据使用两阶段不同 PID、对齐峰值与 M0 独立进程约 2 GB 的一致性。子进程退出后由操作系统回收显存（M0 基线与后续 M7/M8 可用 nvidia-smi 复核）。
6. **阶段状态进度**：当前 `--status` 仅按分块提供 `loading/running/done` 与当前块号；模型加载期间无细粒度进度，M7 用于主界面状态文字/进度百分比加权估算。
7. **数字规范化**：真实识别仍输出中文数字（`八八零零` 等），按设计不在 M5 静默改写；待产品确认后在 M6 T6.7 实现带字符映射 ITN（若要求阿拉伯数字）。
8. **GPU 测试跳过条件**：`tests/gpu/test_qwen3_gpu.py` 依赖本地权重与 M0 30 秒片段，缺失时自动 skip，不纳入 `-m "not gpu"` 默认套件；可在有本地模型时执行 `pytest tests/gpu -m gpu -q -s`。

---

## 6. 后续（M6/M7）

- M6：基于 M4 `VadResult.silence_ratio()` 与对齐单元实现停顿分类、文本扫描/保护区间、标点重写/开关、字幕条切分与行宽禁则；若产品确认要求阿拉伯数字则实现带字符映射 ITN。
- M7：新增 `TranscriptionPipeline` 串联 `Decoder → SileroVad → ChunkPlanner → StageRunner(ASR→Align) → 停顿/标点/排版 → SRT`，替换 `AppController` 占位任务；接入真实进度/取消、对齐错误定位与 OOM 提示；用完整 `sample.mp3` 做端到端验收记录。
