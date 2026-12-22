# Voice2SRT M7 实施与验证报告

- 版本：v1.0
- 日期：2026-12-22
- 状态：**M7 已完成**
- 对应计划：[开发计划](development-plan.md) M7（T7.1–T7.4）
- 依据文档：[设计文档](design.md)（v1.0）、[M4 实施与验证报告](m4-report.md)、[M5 实施与验证报告](m5-report.md)、[M6 实施与验证报告](m6-report.md)

---

## 1. 完成摘要

| 任务 | 状态 | 交付 |
|---|---|---|
| T7.1 流水线编排 | 完成 | `voice2srt/pipeline.py`：`TranscriptionPipeline` 串联解码 → VAD → 分块 → ASR 子进程 → 对齐子进程 → 停顿/标点/切条/换行 → 原子写出 SRT；加权进度 0–99（Done 后由控制器置 100）；阶段事件/日志；取消检查点；临时工作区清理；VAD 失败降级；跨分块全局偏移/重叠归属合并；`NoSpeechError` |
| T7.2 接入真实引擎与 UI | 完成 | `AppController` 默认使用 `TranscriptionPipeline.run`（保留 `processing_work`/`pipeline` 注入用于测试）；`MainWindow`/`create_window()` 传入完整 `AppConfig`；真实安装器/模型绑定接入启动流程；触发点 B 下载成功后自动续跑真实流水线；失败/取消不替换旧 SRT |
| T7.3 输出与结果操作 | 完成 | `PipelineResult(output_path, cue_count, …)` 随 `DoneEvent` 返回；控制器记录 `last_output_path` 并调用 `AppView.show_output_ready(path)`；写成功后“打开输出目录”启用，Windows 使用 Explorer `/select,` 定位 SRT、失败回退打开目录；失败/取消保留上一次成功输出路径；权限/写出错误以中文错误提示和日志显示 |
| T7.4 全链路夹具测试 | 完成 | `tests/pipeline/` 15 项（真实 FFmpeg 解码合成 WAV + FakeAsrAdapter/FakeAlignerAdapter/FakeVAD 全链路、多分块、合并、取消、降级与错误、写出失败、旧 SRT 保护）；`tests/ui/test_m7_integration.py` 4 项（控制器 + 真实流水线 + 触发点 B）；`tests/ui/test_tk_ui.py` 2 项（Tk 输出按钮启用/打开、Explorer 辅助函数）；真实主窗口 + 真实 0.6B 端到端冒烟见第 4 节 |

```text
pytest -m "not gpu"        → 514 passed, 1 deselected in 16.42s（M6 为 493，新增 21 项）
tests/pipeline             → 15 passed
tests/ui/test_m7_integration.py → 4 passed
tests/ui/test_tk_ui.py     → 6 passed（含 M7 新增 2 项）
compileall                 → 通过
```

---

## 2. 模块实现

### 2.1 `TranscriptionPipeline`（`pipeline.py`）

`TranscriptionPipeline.run(job: JobConfig, emit, cancel_event) -> PipelineResult`：

1. **模型绑定**：`bind_model(manager, job.model_id)` 解析 ASR/对齐组件本地目录；缺对齐组件抛 `ModelLoadError`。解析输出路径 `resolve_output_path(job.audio_path, job.output_dir)`（控制器此前已完成路径/覆盖确认）。
2. **临时工作区**：`with workspace(config.paths.temp_dir) as work:` 每任务独立目录；成功、取消、异常都在退出时递归清理；`create_window()` 启动时调用 `purge_stale_workspaces(paths.temp_dir)` 清理崩溃残留。
3. **解码**：`decode_audio(job.audio_path, work, cancel_event=...)` → `DecodedAudio`；发出 `StageEvent(stage="decode")`、加权进度；FFmpeg 解码中取消终止子进程（M4 行为）。
4. **VAD**：默认 `SileroVad(config=self.config.vad)`（关键字传参，使用配置的 `[vad]` 参数）；对只读 memmap 调用 `analyze(pcm, total_samples, cancel_event)`；`VAD` 初始化/推理异常或返回不可用结果时记录警告并降级为 `VadResult.unavailable`，日志写“VAD 不可用，按时间间隙断句”，仍继续后续流程。
5. **分块**：`plan_chunks(decoded.total_samples, vad_result, pcm=pcm, chunking=config.chunking)`，在 memmap 上下文内完成；记录语音段数/分块数日志。
6. **ASR 子进程**：`make_asr_request(...)` 使用 `AsrChunkInput(index, start_sample, end_sample)` 与绑定的 ASR 组件目录；`StageRunner.run_asr(request, work, cancel_event, status_callback)`；子进程状态 `loading/running/done` 映射到加权进度内的阶段百分比与中文状态文本：
   - 加载：`正在加载识别模型：<显示名>…`
   - 分块：`正在识别语音第 i/N 块 · 模型 <显示名>`（未开始时显示“正在识别语音（共 N 块）”）
   - 检查结果包含所有请求分块；若所有分块文本均无可对齐字符（空/纯标点）→ `NoSpeechError`，不启动对齐子进程。
7. **对齐子进程**：`make_align_request(...)` 使用 `AlignChunkInput(index, start_sample, end_sample, text, language, vad_segments)`；`vad_segments` 从全局 VAD 语音段裁剪到分块切片并转换为分块内局部采样区间（VAD 不可用时为空）；`StageRunner.run_align(...)` 状态映射到 `正在加载对齐模型…` / `正在对齐第 i/N 块` / `正在对齐语音时间轴（共 N 块）`；检查结果包含所有分块。
8. **全局转写合并** `_merge_chunks_to_transcript(chunks, align_by_index, asr_by_index)`：
   - 以对齐单元时间中点归属分块（`[owned_start, owned_end)`，末块含右端点）过滤重叠分块重复单元；
   - 普通分块保留整段 ASR 文本（含首尾标点）；存在重叠被丢弃头/尾单元时按保留单元字符区间裁剪对应文本；全局字符偏移累加，相邻 ASCII 词/ASCII 标点+词之间按需插入一个空格避免英文单词粘连；
   - 输出统一 `global_text` 与全局字符区间/全局采样点的 `AlignedUnit` 列表；合并后检查时间单调不重叠、字符区间合法，异常抛 `AlignmentError`/`ModelInferenceError`。
9. **文本阶段**：`scan_text(global_text, global_units)` → `classify_pauses(..., vad_result, config=config.pause, protected_spans=...)`（VAD 警告通过 `LogEvent` 记录）→ `rebuild_punctuation(..., keep_comma_period=job.keep_comma_period)` → `segment_cues(..., config.layout, total_samples=decoded.total_samples)`；阅读速度警告经 `LogEvent` 记录（仅日志不改时间）；无字幕条 → `NoSpeechError`。
10. **写出阶段**：`SrtWriter.write(segmentation.cues, output_path, total_ms=max(1, samples_to_ms(decoded.total_samples)), overwrite=True)` 原子替换；写出失败保留旧文件并清理临时文件；成功后 `DoneEvent(result=PipelineResult(...), message="生成完成：<文件名>（N 条字幕）")`。
11. **加权进度**：`STAGE_WEIGHTS = decode 5 / vad 10 / asr 55 / align 20 / text 7 / write 3`（合计 100）；`ProgressEvent(stage=阶段名, current=总体百分比, total=100)` 单调不减、上限 99；`DoneEvent` 后控制器调用 `view.update_progress("done",1,1,message)` 显示 100%。每个阶段开始发 `StageEvent`；解码/识别/对齐/排版/写出关键信息发 `LogEvent`（不含字幕/转写原文，仅路径、数量、时长、错误）。
12. **取消检查点**：任务开始、解码前后、VAD 前后、规划后、ASR 前后、对齐前后、文本处理前后、写出前检查 `cancel_event`；解码传入 `decode_audio`（终止 FFmpeg）；ASR/对齐传入 `StageRunner`（终止/杀死子进程并清理进程）。取消抛 `ProcessingCancelled`，不发出 `DoneEvent`，不替换已有 SRT，工作区清理。

### 2.2 控制器与主窗口接线

- `AppController.__init__` 新增 `config: AppConfig | None = None`、`pipeline: TranscriptionPipeline | None = None`；当未提供自定义 `processing_work` 时默认使用 `pipeline.run`（若未提供 `pipeline` 则以 `manager + config` 创建）。默认配置在测试/直接构造时使用 `AppConfig(paths=manager.paths, download=download_config)`，真实应用由 `create_window()` 传入完整 `cfg`。
- 保留 `processing_work` 参数兼容 M3 测试替身；`ui/placeholder_task.py` 不再默认使用（保留仅作历史/测试替身）。
- `AppView` 协议新增 `show_output_ready(path: Path | None)`；`AppController` 启动时调用 `show_output_ready(None)`；`_finish_processing_done` 从 `DoneEvent.result` 提取 `output_path`，更新 `last_output_path`（公开属性）并通知视图，再更新 100% 进度/状态/日志并回到 `IDLE`。错误/取消不清除最近一次成功输出路径。
- `MainWindow` 新增 `config` 参数并传给控制器；实现 `show_output_ready()`；`_update_controls()` 在 `IDLE` 且存在最近成功输出时启用“打开输出目录”，处理/下载期间禁用；`_on_open_output()` 调用 `open_output_location(path)`：Windows 用参数列表 `explorer /select, <path>` 定位文件（目录则直接打开），启动失败回退 `os.startfile` 打开父目录/目录；路径与父目录均不存在时弹中文错误。
- `app.create_window()` 传入 `config=cfg`，启动时 `purge_stale_workspaces(paths.temp_dir)`；继续执行 FFmpeg 启动可用性检查。M7 真实 `AppController` 流程保持既有校验顺序（音频/路径 → 覆盖确认 → 模型清单/本地检查 → 下载确认/下载 → 真实流水线），触发点 B 下载成功后自动续跑真实流水线。
- 失败/取消保护：流水线只在最后一步原子写出 SRT；控制器/流水线错误路径产生中文 `ErrorEvent` 登录日志并回到 `IDLE`；OOM 消息仍包含“改用更轻量的本地模型…CPU 模式”。

---

## 3. 测试结果

```text
.\.venv312\Scripts\python.exe -m pytest -m "not gpu" -q
514 passed, 1 deselected in 16.42s

.\.venv312\Scripts\python.exe -m pytest tests/pipeline -q
15 passed in 1.6s
```

### 3.1 新增测试（21 项）

- `tests/pipeline/test_pipeline.py`（15 项，`tests/pipeline/fakes.py` 提供 `FakeVadAnalyzer`、`FakeStageRunner`（内部使用真实 `FakeAsrAdapter`/`FakeAlignerAdapter` 协议替身）、默认字符级对齐单元、隔离模型管理器/配置）：
  1. 真实 FFmpeg 解码 0.5 s 合成 WAV + FakeVAD（两语音段、中间静音）+ FakeAsr/FakeAligner 全链路：校验 `PipelineResult` 字段、输出 SRT UTF-8 BOM/CRLF/精确文本 `你好，世界！` 与 `00:00:00,000 --> 00:00:00,500`、ASR/对齐请求分块与 VAD 局部区间、阶段顺序、加权进度单调且上限 99、ASR/对齐加载与逐块状态、DoneEvent 为末事件、日志关键行且不包含字幕原文、工作区清理；
  2. 标点开关关闭：同一时间轴/条数，文本去掉逗号保留问号/感叹号；
  3. 自定义输出目录写出；覆盖已有目标仅成功替换；
  4. 多分块（真实计划 4 块、不同起始采样偏移）：验证 ASR/对齐请求分块范围与局部 VAD 段、文本列表、全局时间范围与最后 cue 不超过总时长、工作区清理；
  5. `_merge_chunks_to_transcript`：重叠分块归属裁剪、ASCII 分隔空格、全局字符/采样偏移；
  6. 合并裁剪首部、时间重叠拒绝、缺阶段分块、非法字符映射错误；
  7. 取消：开始前取消不调用任何阶段/无工作区残留；解码抛取消；
  8. 取消：VAD 中取消不进入 ASR；ASR 结束后取消不进入对齐；对齐取消保留旧 SRT 并清空工作区；
  9. 默认 `SileroVad` 工厂以 `config=` 关键字传参回归测试（捕获到并修复真实冒烟发现的 `VadConfig` 位置参数错误）；
  10. 解码错误不产生 SRT 并清理工作区；
  11. VAD 异常降级：警告日志 + gap-only + 仍写出 SRT、对齐请求 `vad_segments=[]`；
  12. ASR OOM/普通错误、空识别结果 `NoSpeechError`（不启动对齐）、整体对齐 `AlignmentError` 保留旧 SRT 且无 DoneEvent；
  13. 写出失败（输出路径为目录）保留旧文件/清理临时文件；
  14. 文本阶段后、写出前取消不写出 SRT。
- `tests/ui/test_m7_integration.py`（4 项）：
  - 控制器默认使用注入的真实流水线：请求开始 → PROCESSING → 完成后 IDLE、SRT 写出、`last_output_path`、`view.output_ready`、状态/日志/进度、工作区清理；随后对齐失败时显示中文错误、保留上一次输出路径、不替换旧 SRT；
  - 流水线 OOM 错误回 UI 并显示轻量模型/CPU 提示；
  - 触发点 B：初始 1.7B 未下载 → 规划 → 确认 → FakeInstaller 下载完成 → 自动进入 PROCESSING 运行真实流水线并写出 SRT；
  - 取消真实流水线任务：回到 IDLE，旧 SRT 不变，不调用 ASR/对齐阶段。
- `tests/ui/test_tk_ui.py` 新增 2 项：
  - 真实 Tk 主窗口 + 自定义处理工作返回带 `output_path` 的 `DoneEvent`：初始/处理中“打开输出目录”禁用，成功后启用并显示完成消息，点击调用注入的 `open_output_location(path)`，状态不变；
  - `open_output_location`：文件使用 `explorer /select, <path>`、目录使用 `explorer <dir>`、不存在路径抛 `FileNotFoundError`、Explorer 启动失败回退 `os.startfile`。
- 既有 M1–M6 全部 493 项测试保持通过（其中 `test_tk_ui.py` 原有 4 项 + M7 2 项）。

---

## 4. 真实主窗口端到端冒烟（本机，2026-12-22）

环境：官方 Python 3.12.10，PyTorch 2.9.1+cu128，RTX 5060 Laptop 8GB；应用用户配置 `%APPDATA%\Voice2SRT\models.toml` 默认模板；本地管理目录安装 `qwen3-asr-0.6b` + `qwen3-forced-aligner-0.6b`；真实 `create_window()` 创建 Tk 主窗口，真实 `ThreadRunner`、真实 `SileroVad`、真实 `StageRunner`（两个独立子进程）、真实 FFmpeg 解码与 `SrtWriter`。

输入：`samples/sample.mp3` 02:00–02:30 的 30.000 秒片段复制到 `artifacts/m7/e2e_clip.wav`（480,000 采样 @16 kHz，本地样例/产物不纳入 Git）；输出 `artifacts/m7/e2e_clip.srt`。

| 检查项 | 实际结果 |
|---|---|
| 初始窗口 | 标题 `Voice2SRT`；下拉 `Qwen3-ASR-1.7B`、`Qwen3-ASR-0.6B（本地）`；初始“打开输出目录”禁用 |
| 选择模型 | 通过真实下拉选中 `Qwen3-ASR-0.6B（本地）`，`model_id=qwen3-asr-0.6b`，模型状态“本地模型已就绪，可离线使用” |
| 点击“开始生成” | 状态立即进入 `processing`；开始/选择控件禁用，取消启用；日志记录开始处理、模型、保留标点=是 |
| 真实流水线进度 | 0% 解码（16:… 解码 e2e_clip.wav，总时长 30.000 秒 / 480,000 采样）→ 5% VAD（真实 Silero VAD：**36 个语音段，规划 1 个分块**，无“VAD 不可用”警告）→ 15% 加载识别模型（`Qwen3-ASR-0.6B`）→ 20%…70% 识别 1/1 块 → 70% 加载/对齐 → 72% 对齐第 1/1 块 → 90% 断句标点排版（7 条字幕，127 个对齐单元）→ 97% 写出 `e2e_clip.srt` → 100% 生成完成 |
| 总耗时 | **19.55 s**（含两次独立子进程模型加载；VAD 约 0.1 s，识别约 10 s，对齐约 7.3 s，排版/写出 <1 s） |
| 输出 SRT | 文件存在，**706 字节**，UTF-8 BOM + CRLF；**7 条字幕**；首条 `00:00:00,000 --> 00:00:03,360`「命令从键盘上输入进去，\n结果被打印在纸上。」；三处含 `Altair八八零零` 等中文数字（数字策略仍待 M8 确认） |
| 完成状态 | 状态行“生成完成：e2e_clip.srt（7 条字幕）”，进度 100%，状态 `idle`；开始按钮重新启用、取消禁用；“打开输出目录”启用；`last_output_path = artifacts\m7\e2e_clip.srt` |
| 日志 | 17 行，包含解码时长、VAD 段数/分块、识别/对齐子进程完成、断句单元数/字幕条数、写出路径/字节数、总耗时；无 VAD 警告、无错误 |
| 清理与关闭 | `%LOCALAPPDATA%\Voice2SRT\temp` 下无 `voice2srt-*` 残留；窗口正常关闭 |
| 截图 | `artifacts/m7/m7_processing.png`、`artifacts/m7/m7_done.png`（界面布局、进度条 100%、日志全部正常） |

> 冒烟过程中发现并修复的问题：首次真实运行日志显示 `VAD 不可用，按时间间隙断句 (argument should be a str or an os.PathLike object ... not 'VadConfig')`——`TranscriptionPipeline` 默认 VAD 工厂错误地把 `self.config.vad` 作为 `SileroVad` 第一个位置参数（`model_path`）传入。已改为 `SileroVad(config=self.config.vad)`，新增回归测试（断言 `args == ()`、`kwargs == {"config": vad_config}`），并重新跑上述真实主窗口 E2E，确认真实 VAD 工作（36 语音段、无警告）。第一次冒烟结果（VAD 降级路径）已被第二次结果替代。

---

## 5. 与设计/计划的偏差与已知限制

1. **真实端到端范围**：主窗口真实 E2E 使用 `sample.mp3` 的 30 秒片段 + 0.6B + 对齐器（约 20 s），已验证从选择/点击开始到写出 SRT 的完整流程；完整 17 分钟 `sample.mp3` 的 1.7B/0.6B 全量 `SRT`、耗时、显存、人工质量验收仍按计划在 M8 执行。M7 的 T7.4 手工清单中以该真实 0.6B E2E 覆盖“真实引擎主界面完成一次转写”，1.7B 仅 M5 子进程冒烟（未在 UI E2E 重复跑 1.7B 以免受本机桌面显存波动影响；M8 复测）。
2. **多次任务模型加载开销**：每次任务启动新的 ASR/对齐子进程（进程隔离的设计要求），模型加载耗时（约每次数秒）会重复发生；同一任务内多分块只加载一次。M7 未引入跨任务常驻进程。
3. **VAD 模型加载**：每次任务创建 `SileroVad` 并加载内置 ONNX（约数十毫秒），未跨任务缓存；VAD 失败时按设计降级为仅 gap 断句并继续流程。
4. **打开输出目录的实机 Explorer 行为**：`open_output_location()` 的 `explorer /select, <path>` 参数与失败回退通过单元测试模拟验证；自动 E2E 未实际弹出资源管理器窗口（避免干扰桌面），真实鼠标点击资源管理器定位留待 M8/M9 手工验收。
5. **placeholder_task 保留**：`voice2srt/ui/placeholder_task.py` 仍存在但默认不再使用（M3 兼容/测试替身）；默认控制器已切换为真实 `TranscriptionPipeline`。
6. **数字策略与 ITN**：真实 30 秒 E2E SRT 中仍为模型输出的中文数字（`八八零零`、`三三`、`一九七零`）；T6.7 ITN 仍待产品确认，不在 M7 静默改写。
7. **单任务阶段结果校验**：`pipeline` 对缺失分块/跨块对齐时间重叠抛 `AlignmentError`/`ModelInferenceError`；对齐子进程内部已有 M5 恢复与校验，跨分块时间重叠属极罕见对齐异常，当前选择报错而不是静默调整时间。

---

## 6. 后续（M8）

- 使用完整 `samples/sample.mp3` 分别跑 1.7B 与 0.6B，记录耗时、峰值显存、分块数、字幕条数、失败片段；人工抽听核对时间轴/断句/标点/数字/中英混说。
- 自建短音频测试集并校准 `PauseConfig`（0.25/0.65 s、静音占比）与 `LayoutConfig` 行宽/阅读速度参数；决定 T6.7 ITN 或记录中文数字豁免；复测 1.7B 8GB 稳定性（必要时按 R1 调整默认模型）。
- 回填 `model-selection.md`、`design.md`、验收矩阵与 README；完成 M9 可选打包交付。
