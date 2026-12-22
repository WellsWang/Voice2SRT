# Voice2SRT M4 实施与验证报告

- 版本：v1.0
- 日期：2026-12-22
- 状态：**M4 已完成**
- 对应计划：[开发计划](development-plan.md) M4（T4.1–T4.4）
- 依据文档：[设计文档](design.md)（v0.7）、[M0 可行性验证报告](m0-feasibility.md)、[M3 实施与验证报告](m3-report.md)

---

## 1. 完成摘要

| 任务 | 状态 | 交付 |
|---|---|---|
| T4.1 FFmpeg 解码 | 完成 | `voice2srt/audio/decoder.py`：定位随 `imageio-ffmpeg` 分发的 FFmpeg；参数列表解码为临时 `audio.f32`（16 kHz 单声道 float32）；`DecodedAudio` + `numpy.memmap` 只读访问；`total_samples`/`total_ms`；空文件、损坏/无法识别、无音频流、无解码数据错误分类；取消时终止 FFmpeg 并清理；`create_window()` 启动时调用 `check_ffmpeg_available()` |
| T4.2 Silero VAD | 完成 | `voice2srt/audio/vad.py`：ONNX Runtime CPU 推理内置 `resources/vad/silero_vad.onnx`；512 采样帧 + 64 采样上下文 + `state`；帧级概率、短窗平滑、`silence_mask`、`speech_segments`、`silence_ratio()`；初始化/推理失败返回 `available=False` 并记录警告；模型来源/校验和/升级步骤见 `resources/vad/README.md` |
| T4.3 分块规划 | 完成 | `voice2srt/audio/chunk_planner.py`：静音间隙中心切分（目标 30 s、硬上限 60 s、±2 s 内优先长停顿）；块内停顿原位保留；>60 s 连续语音在目标 ±2 s 内取能量最低 100 ms 窗切分，两侧各 1 s 重叠；`AudioChunk` 归属范围与 `merge_chunk_units()` 中点归属/去重；VAD 不可用/无语音降级 |
| T4.4 音频测试 | 完成 | `tests/audio/` 49 项：解码 15、VAD 14、分块/单元归属 20；另补充 `tests/core/test_config.py` 9 项 `[vad]` 校验用例 |

```text
pytest -m "not gpu"        → 353 passed in 13.17s（M3 为 295，新增 58 项）
tests/audio                → 49 passed in 1.27s
compileall                 → 通过
```

---

## 2. 模块实现

### 2.1 解码器（`audio/decoder.py`）

- **FFmpeg 定位**：`ffmpeg_executable()` 调用 `imageio_ffmpeg.get_ffmpeg_exe()` 并校验文件存在；`check_ffmpeg_available()` 运行 `ffmpeg -version` 检查可启动（应用启动时在 `create_window()` 中调用，失败会以中文错误弹出启动失败对话框）。
- **解码命令**（固定参数列表、`shell=False`，Windows 下 `CREATE_NO_WINDOW`）：

```text
<ffmpeg> -hide_banner -nostdin -v error -i <input> -vn -ac 1 -ar 16000 -f f32le <workspace>/audio.f32
```

- **单次解码**：不按分块重复 `-ss`；所有分块切片都基于同一份 PCM，第 0 个采样就是时间轴 0 点。
- **`DecodedAudio`**：`pcm_path`、`total_samples`、`total_ms`、`duration_s`；`open_pcm()` 上下文管理器打开只读 `np.memmap`（`<f4`，形状 `(total_samples,)`）并在退出时关闭映射；`read_slice()` 返回复制的小窗口方便调试/测试。
- **错误分类**：
  - 扩展名不是 `.mp3`/`.wav`、文件不存在或不是文件 → `InvalidAudioError`；
  - 0 字节文件 → `DecodeError("音频文件为空：…")`；
  - FFmpeg stderr 含 `does not contain any stream` / `matches no streams` 等 → `音频文件不包含音频流：…`；
  - 含 `Invalid data found` / `Could not find codec parameters` / `moov atom` 等 → `音频文件损坏或格式无法识别：…`；
  - 其他非零退出 → `音频解码失败：…`；stderr 摘要截断至 400 字符用于日志/错误详情；
  - 成功但输出 0 采样 → `音频文件不包含可解码的音频数据：…`，并清理部分输出。
- **取消**：解码前已置位立即抛 `ProcessingCancelled`；解码中通过 20 ms 轮询检查 `cancel_event`，置位后 `terminate()`（超时 `kill()`）、清理 `.f32` 并抛 `ProcessingCancelled`。

### 2.2 Silero VAD（`audio/vad.py`）

- **模型文件**：`resources/vad/silero_vad.onnx`（2,204,103 字节，来自 snakers4/silero-vad 提交 `57053ec6ef95ab4704d380e3ff5b98c2f093586c`，MIT 许可；SHA-256 与升级说明在 `resources/vad/README.md`）。模型已纳入仓库，运行时离线、不联网、不依赖 torch。
- **推理约定**：16 kHz 下每帧 512 采样（32 ms）；每帧输入 `[batch, 576]` = 前 64 采样上下文（首帧为 0）+ 当前 512 采样帧（最后一帧不足补零）；`state` 形状 `[2, 1, 128]`，每段音频开始清零并在帧间传递；`sr = 16000`；`SessionOptions` 单线程（inter/intra 均为 1）。
- **配置**（`config.py` 新增 `VadConfig` 与 `AppConfig.vad`，TOML `[vad]` 节）：

| 配置项 | 默认 | 校验 |
|---|---|---|
| `threshold` | `0.5` | 有限数字，`0 < x < 1`（不含端点） |
| `smoothing_window_frames` | `5` | 整数 ≥ 1；居中滑动平均，边缘窗口收缩 |
| `min_speech_ms` | `250` | 整数 ≥ 0；换算为向上取整帧数（8 帧 = 256 ms） |
| `min_silence_ms` | `100` | 整数 ≥ 0；间隔小于 4 帧的语音段合并 |

- **`VadResult`**（不可变）：
  - `available`、`total_samples`、`frame_probs`（原始概率，裁剪到 `[0,1]`，拒绝非有限值）、`smoothed_probs`、`silence_mask`（平滑概率 `< threshold` 为 `True`）、`speech_segments`、`frame_size`、`sample_rate`、`threshold`、`error`；
  - `from_probs()` 校验帧数 = `ceil(total_samples / 512)`；`unavailable()` 只携带 `total_samples` 与错误原因；
  - `silence_ratio(start, end)`：仅统计 `[start, end)` 覆盖的帧；区间短于一帧时用起始帧的 `1 - smoothed_prob` 近似；空区间返回 `0.0`；不可用结果返回 `0.0`；区间越界或非整数抛异常。
  - 语音段：由平滑掩码得到语音帧游程 → 合并间隔小于 `min_silence_frames` 的段 → 丢弃短于 `min_speech_frames` 的段，端点裁剪到 `total_samples`。
- **降级**：
  - 模型路径缺失/损坏、onnxruntime 加载异常 → 记录 `WARNING`：“VAD 不可用，将按时间间隙断句：…”；`available=False`，`init_error` 保留原因；
  - 推理中异常 → 记录 `WARNING`：“VAD 推理失败，将降级为仅按时间间隙断句：…”；返回不可用结果；后续调用仍可重新尝试；
  - 取消 → 在帧间检查 `cancel_event`，抛 `ProcessingCancelled`（不降级、不吞掉取消）。

### 2.3 分块规划（`audio/chunk_planner.py`）

- **输入**：`total_samples`、`VadResult | None`、可选 `pcm`（用于能量兜底）、`ChunkingConfig`（默认 30 s / 60 s）。
- **输出**：`list[AudioChunk]`：`index`、`start_sample`、`end_sample`（送入识别/对齐的连续 PCM 切片）、`owned_start_sample`、`owned_end_sample`（中点归属核心区间）；普通块切片与归属区间相同，`has_overlap=False`。
- **正常路径**：
  - 总长 ≤ 目标（30 s）直接返回一个覆盖全文件的块；
  - 剩余语音跨度 ≤ 目标（且整块不超过上限）时结束当前末块；
  - 候选切点为相邻语音段之间静音间隙 `[gap_start, gap_end]` 的中点（必要时限制在允许时长范围内），且切点不进入语音段；块覆盖多个语音段时保留其间停顿在原采样位置；
  - 候选评分：与目标时长相差 ≤ ±2 s 视为“靠近目标”，其中优先停顿最长者（并列取更接近目标、再取更早）；否则取最接近目标者（并列取更长停顿、再取更早）。所有候选必须满足 `duration <= max_s`；
  - 切点位于间隙时，左右块归属区间首尾相接、切片无缝衔接（`owned_end == next.owned_start`），块偏移 + 块内采样点 = 全局采样点；
  - 首部静音过长时在语音开始前（或更早的静音内）切分，保证块不超过 60 s；尾部静音使末块超过 60 s 时在最后一个语音段末尾截断；不超过 60 s 时末块包含尾部静音至文件末尾。
- **连续语音 > 上限兜底**：
  - 没有可用静音间隙且当前连续语音跨度超过 `max_s` 时，在目标位置（`chunk_start + target_s`）附近 ±2 s 内，以 10 ms 步长滑动 100 ms 窗，选择均方能量最低的窗口中心（并列取离目标更近者）；未提供 PCM 时直接取目标位置；
  - 切点两侧各延伸 1 s（`CHUNK_OVERLAP_SAMPLES = 16000`）：左块切片结束于 `c + 16000`，右块切片开始于 `c - 16000`，重叠区共 2 s；左块归属区间结束于 `c`，右块归属区间开始于 `c`；
  - 重复直到所有块（含重叠扩展）≤ 60 s；默认 90 s 连续语音产生 3 块（边界附近约 30 s），150 s 产生 ≥4 块。
- **降级**：VAD 为 `None`/不可用、或 VAD 未检测到任何语音段时，把整段音频视为一个连续语音跨度，走同一套兜底切分，保证任何情况下都返回非空且受 `max_s` 约束的块。
- **对齐单元归属/去重**：
  - `local_to_global_units(chunk, units)`：校验局部起止在块切片长度内并加上 `chunk.start_sample`；
  - `dedupe_units_by_chunk_ownership(chunks, global_units_by_chunk)`：按单元时间中点（用 `start*2, end*2` 整数比较避免浮点）归属，非末块 `[owned_start, owned_end)`、末块包含 `owned_end`；每个单元只保留在其归属块内；
  - `merge_chunk_units(chunks, local_units_by_chunk)`：完成偏移 + 归属去重的便捷入口，输出按时间排序的全局 `AlignedUnit` 列表；零时长单元合法；重叠区两份重复单元只保留归属块的一份。

---

## 3. 测试结果

```text
.\.venv312\Scripts\python.exe -m pytest -m "not gpu" -q
353 passed in 13.17s
```

### 3.1 新增/更新测试

- `tests/audio/test_decoder.py`（15 项）：
  - FFmpeg 定位与启动检查成功、查找失败/非零退出转 `DecodeError`；
  - 路径校验（不支持扩展名、不存在、不是文件、大小写扩展名）；
  - 16 kHz WAV 采样数精确（20000 采样）、`total_ms`、只读 memmap、float32 值误差、`read_slice` 及越界；
  - 44.1 kHz 立体声 WAV 重采样为 16 kHz 单声道（时长 ±2 采样、主频仍约 440 Hz）；
  - 合成 MP3（libmp3lame）解码时长一致；
  - 空文件、损坏文件及清理部分 PCM、伪装为 `.mp3` 的视频容器（真实 FFmpeg 产出）→“不包含音频流”；FFmpeg 可执行文件缺失；
  - 错误分类文本与 stderr 摘要截断；
  - 取消：开始前取消不创建输出；解码中取消（假进程）调用 `terminate` 并清理 `.f32`，校验参数包含 `-nostdin -vn -f f32le`；
  - `samples/sample.mp3`（本地存在时执行，缺失自动 skip）：`total_samples == 16_286_976`、`total_ms == 1_017_936`、memmap 长度一致、前 1 s 有限值。
- `tests/audio/test_vad.py`（14 项）：
  - 平滑窗口与边缘收缩、越界值裁剪、非有限值拒绝；
  - `VadResult` 掩码/语音段/静音占比（整帧、短于一帧、空区间、越界、类型校验）、部分末帧、不可用结果约束；
  - 平滑后阈值判定、语音段合并/最短语音过滤、`min_silence_frames` 阈值边界、默认 250/100 ms 的向上取整帧数换算（8 帧保留、4 帧丢弃、3 帧间隔合并、4 帧间隔分隔）；
  - 假 ONNX 会话：帧数、576 输入形状、64 采样上下文传递、`state` 帧间传递、末帧补零、概率结果；
  - 推理失败降级并记录警告、失败后可重试；取消：帧间取消（仅调用 1 帧）与开始前取消；空输入；缺失/损坏模型降级并记录警告；
  - 真实内置模型存在性、可加载、2 s 静音推理：63 帧、概率 <0.5、无语音段、静音占比 >0.9。
- `tests/audio/test_chunk_planner.py`（20 项）：
  - 短音频单块；50 s 两段语音切点落在静音间隙且归属首尾相接；45 s 三语音段中短停顿保留在块内原位置、切片与全局 PCM 逐点一致；
  - 目标附近长停顿优先（0.2 s 短间隙更近但 3 s 长间隙胜出）；110 s 多段语音 4 块、切点均在间隙、语音段不被拆开、`owned_length <= 30 s`；
  - 首部静音 50 s 导致超限时在语音前切分；尾部 50 s 静音超限时截断末块到语音末尾；
  - 手工重叠语音段防御性合并；
  - 70 s 连续语音无 PCM：切点 = 30 s，两侧各 1 s 重叠（重叠区 2 s），块长 ≤60 s；
  - 90 s 连续语音 + 合成 PCM 28.2–28.8 s 静音低谷：首切点位于低谷附近（目标 ±2 s 内），共 3 块，各块重叠/归属区间正确、切片等于全局切片、重叠区两份都含低谷；
  - 150 s 连续语音块数 ≥4 且全部 ≤60 s、归属覆盖总和等于总采样数；自定义 10 s/20 s 分块配置；
  - VAD 不可用 90 s 音频降级为 3 块且首切点在低谷；不可用短音频单块；VAD 全静音音频安全分块；参数校验（0、布尔、`total_samples` 不一致）；
  - `AudioChunk` 校验/属性；重叠单元中点归属与去重（重叠区两份、切点处零时长单元归右块、末块允许中点等于结尾、偏移正确、字符区间/置信度保留）；`local_to_global_units` 越界校验；普通无重叠块的切点归属；空块列表。
- `tests/core/test_config.py`：新增默认 `VadConfig` 断言、`[vad]` 部分覆盖、9 项非法配置（阈值 0/1/非数字、平滑窗 0/小数、负时长、未知键、`vad = 1`）与直接构造校验。

### 3.2 原有回归

- M1/M2/M3 原有 295 项测试全部通过（含 4 项真实 Tk 冒烟）。

---

## 4. 真实音频冒烟记录（本机，2026-12-22）

使用真实 `samples/sample.mp3`（本地样例，不在 Git 中）、真实内置 `silero_vad.onnx`、默认 `ChunkingConfig()`：

| 检查项 | 实际结果 |
|---|---|
| 全量解码 | `total_samples = 16,286,976`，`total_ms = 1,017,936`（16:57.936），耗时 0.53 s，与 M0 基线一致 |
| VAD 模型加载 | `SileroVad.available = True`，路径 `resources/vad/silero_vad.onnx`（CPU ONNX Runtime） |
| 前 30 s 片段 VAD | 938 帧，耗时 0.09 s；14 个语音段（首段 `[7680, 46080)`），语音帧占比 0.706，概率范围 0.003–1.0 |
| 全文 VAD | 31,811 帧，耗时 2.97 s；342 个语音段 |
| 全文分块 | 32 块，最长块 32.896 s，0 个重叠块（样例无 >60 s 连续语音，正常路径） |
| 普通切点检查 | 31 个普通切点的采样索引对应 VAD 帧均为静音帧（`silence_mask=True`），无切在语音中的情况 |
| 应用启动 | `create_window()` 经 FFmpeg 启动检查后正常创建窗口并自动关闭，状态 `idle` |

真实样例上未出现 >60 s 连续语音，能量兜底切分路径由合成连续 70/90/150 s 音频测试覆盖。

---

## 5. 与设计/计划的偏差与已知限制

1. **Silero VAD ONNX 模型已随仓库分发**：`resources/vad/silero_vad.onnx` 约 2.2 MB（MIT 许可，保留 `LICENSE` 与说明）；若后续调整打包方式（PyInstaller 等），需把 `resources/vad/` 一并带入（`bundled_vad_model_path()` 已支持 `sys._MEIPASS`）。
2. **重叠区语义明确化**：按“两侧各带 1 秒重叠”实现为左块向后 1 s、右块向前 1 s，重叠区共 2 s；已在设计文档 v0.7 记录。
3. **无 PCM 时的能量兜底**：`plan_chunks(..., pcm=None)` 直接取目标位置切分（结果确定性、满足时长约束，但不是能量最低窗）；实际流水线应传入解码后的 memmap 以获得能量选择。
4. **VAD 极短静音间隙**：`min_silence_ms=100` 按帧向上取整为 4 帧（128 ms），因此实际分隔阈值略高于 100 ms；这是离散帧长的必然近似，已计入配置。
5. **尚未接入流水线与 UI**：M4 交付为独立音频前端模块与测试；`AppController` 仍运行 M3 占位任务，真实解码/VAD/分块在 M7 接入 `TranscriptionPipeline`。应用启动仅新增 FFmpeg 可用性检查。
6. **`samples/sample.mp3` 测试**：该文件被 `.gitignore` 排除；对应测试在文件缺失时自动 skip，不依赖网络或用户数据目录。

---

## 6. 后续（M5 起）

- M5：实现 `qwen3_asr` / `qwen3_forced_aligner` 适配器与 ASR/对齐独立阶段子进程，将分块 PCM 送入模型；处理对齐校验与失败恢复。
- M6：基于 `VadResult.silence_ratio()` 与对齐单元间隙实现停顿分类（`SENTENCE`/`CLAUSE`/`NONE`）、标点规则与字幕排版。
- M7：把 `Decoder → SileroVad → ChunkPlanner → ASR/对齐子进程 → 停顿/标点/排版 → SRT 写出` 接入 `TranscriptionPipeline` 与 `AppController`，替换占位任务并启用“打开输出目录”。
