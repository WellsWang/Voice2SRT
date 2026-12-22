# Voice2SRT M3 实施与验证报告

- 版本：v1.0
- 日期：2026-12-22
- 状态：**M3 已完成**
- 对应计划：[开发计划](development-plan.md) M3（T3.1–T3.5）
- 依据文档：[设计文档](design.md)（v0.6）、[模型选择评估](model-selection.md)（v0.4）、[M2 实施与验证报告](m2-report.md)

---

## 1. 完成摘要

| 任务 | 状态 | 交付 |
|---|---|---|
| T3.1 主窗口骨架 | 完成 | `main.py`、`voice2srt/app.py`、`voice2srt/ui/main_window.py`：完整主窗口布局、只读输入框、按钮、进度条、状态行、日志、关闭拦截 |
| T3.2 模型选择器 | 完成 | `voice2srt/ui/model_selector.py`：只读 Combobox、`（本地）`标签、`postcommand` 打开前重载、刷新/打开配置按钮、状态提示、可展开配置错误条 |
| T3.3 下载确认与进度对话框 | 完成 | `voice2srt/ui/download_dialog.py`：准备 → 确认 → 下载进度 → 取消中 → 错误/重试的单窗口流程；大小/速度/ETA 格式化 |
| T3.4 事件泵与状态机 | 完成 | `voice2srt/ui/controller.py`（`AppController`、`AppView`）、`ui/queue_pump.py`、`ui/runner.py`、`ui/placeholder_task.py`：触发点 A/B、取消/重试、热重载协调、占位处理任务 |
| T3.5 UI 流程测试与冒烟 | 完成 | `tests/ui/` 57 项测试（控制器 24、格式化 26、事件泵 3、真实 Tk 冒烟 4）；真实窗口截图与占位任务运行记录见第 4 节 |

```text
pytest -m "not gpu"  → 295 passed in 11.75s
tests/ui 收集        → 57 tests
```

---

## 2. 架构与关键实现

### 2.1 分层结构

```text
Tk 主线程
  MainWindow（实现 AppView）
    ├─ ModelSelector（下拉/按钮/状态/错误条）
    ├─ DownloadDialog（准备/确认/进度/错误重试）
    └─ QueuePump(root.after 50ms) ← controller.event_queue
                                         ▲
AppController（状态机/流程编排，UI 无关）
  ├─ ModelManager（M2）
  ├─ BackgroundRunner：真实 ThreadRunner / 测试 ManualRunner
  └─ 占位处理任务（M3）或未来真实流水线（M7）
                                         ▲
后台线程：仅执行 manager.estimate_download / manager.download_model / 处理任务
          只向 queue.Queue 放事件；只设置 threading.Event 取消标志；不碰任何 Tk 控件
```

- `AppController` 通过 `AppView` 协议与界面解耦；`FakeView` 可在无 Tk 环境完整测试状态机与流程。
- `QueuePump` 每个 Tk tick 最多处理 100 个事件；处理函数异常只记录日志，不中断后续事件。
- `ThreadRunner` 每个任务一个 daemon 线程；`shutdown(timeout=2.0)` 尽力等待收尾；`ManualRunner` 让测试精确控制“计划任务/下载任务/处理任务”何时执行。
- `AppController.handle_event` 只在主线程调用；M3 期间的所有 worker 回调（包括 `ModelManager` 的 `progress_callback`）都直接指向 `queue.put`。

### 2.2 触发点 A：下拉选择未下载模型

1. `ModelSelector` 的 `<<ComboboxSelected>>` 只把 `model_id` 交给 `AppController.select_model_requested()`；界面回调不直接读显示文本。
2. 控制器先 `manager.reload(force=False)` 同步配置与本地状态，再 `manager.select_model(model_id)` 并刷新显示（确保下拉显示新选择的模型）。
3. 若模型已本地就绪：不弹窗，状态更新为“本地模型已就绪，可离线使用”，写日志。
4. 若未下载：状态进入 `DOWNLOADING`，打开 `DownloadDialog` 的“准备”阶段（不确定进度条、“正在获取…的下载信息…”），启动后台规划任务 `manager.estimate_download(model_id)`；主窗口所有输入与按钮禁用，仅对话框“取消”可用。
5. 规划成功 → 对话框进入“需要下载模型”确认视图，列出缺失组件（ID、version、大小）、下载总大小、目标目录、下载源、说明（A：下载完成后可离线使用，现在不会开始转写）；规划失败 → 仍进入确认视图，但显示“大小未知”并记录警告日志。
6. 用户点“取消”：立即关闭对话框、清理流程、重新扫描本地状态并把选择回退到切换前的 `model_id`（若仍启用），不发出下载请求、不调用安装器；迟到的规划结果因 `flow_id` 不匹配被忽略。
7. 用户点“下载”：对话框切到进度视图，后台调用 `manager.download_model(model_id, cancel_event, progress_callback=queue.put)`；进度事件更新整体百分比、当前组件序号/名称、已下载/总量、速度、ETA 与提示文字。
8. 成功：刷新本地状态与模型清单（`manager.reload(force=False)`，可同时读取外部配置变化），关闭对话框，回到 `IDLE`；下拉标签变为 `模型名（本地）` 并保持该模型选中，状态“模型已就绪，可离线使用”，**不自动开始转写**。
9. 失败：停留在对话框错误视图，显示错误原因与已下载字节数，提供“重试”“取消”。重试重新启动下载任务并清空进度；取消则关闭、回退选择（A）、保持 `IDLE`，不标记本地。
10. 下载中取消：置取消标志，对话框进入“正在取消…”并禁用取消按钮；等后台安装器退出（清理暂存、不写 `complete.json`）后控制器才关闭对话框并回 `IDLE`；选择回退到之前的模型。

### 2.3 触发点 B：点击“开始生成”时模型未下载

1. “开始生成”按设计 11.3 顺序执行：音频存在/`.mp3|.wav` 检查 → `prepare_output_target`（必要时调用 `view.confirm_overwrite` 确认覆盖并创建输出目录）→ `manager.reload(force=False)` → 取当前选中模型。
2. 覆盖确认在下载确认之前：拒绝覆盖时立即返回，不打开下载对话框、不联网；接受后才可能进入下载流程。
3. 若模型缺失：进入与 A 相同的 `DownloadDialog` 流程，但 `origin="B"`，说明改为“下载完成后将自动开始生成字幕。”；取消时保持用户原选择不变，不启动处理任务。
4. 下载/校验成功并刷新状态后：若 `flow.model_id` 仍启用且已本地就绪，则自动构造并启动处理任务（M3 为占位任务，保留原 `JobConfig` 的音频、输出目录、标点开关与模型 ID），状态直接进入 `PROCESSING`，无需用户再点一次“开始生成”。
5. 若下载期间 `models.toml` 被修改导致该模型被删除/禁用：不自动开始处理，回到 `IDLE`，弹出“模型配置已变化”提示并写日志；已成功下载的组件仍保留在磁盘，本地清单按新配置刷新（可能出现选择已切换的日志）。
6. 下载失败可“重试”；重试成功后仍自动继续处理任务（测试覆盖）。

### 2.4 处理阶段（M3 占位）与取消

- `ui/placeholder_task.py` 的 `run_placeholder_processing` 模拟：准备 → 识别（5 个进度块）→ 对齐 → 整理 → 完成；每个阶段/进度块都检查 `cancel_event`，取消时发 `CancelledEvent`，正常发 `DoneEvent`。
- 控制器收到 `StageEvent` 更新状态行并写日志；`ProgressEvent` 更新进度条/百分比/状态行；`LogEvent` 写入日志；`DoneEvent` 置 100% 并回 `IDLE`；`CancelledEvent` 清空进度、状态“已取消处理”、警告日志、回 `IDLE`；`ErrorEvent` 清空进度、弹错误框、回 `IDLE`。
- 处理期间：主窗口输入/模型下拉/刷新/打开配置禁用，主“取消”按钮启用；点取消置取消标志并显示“正在取消处理…”，等待 worker 发回取消事件后恢复。
- **边界**：M3 不产生 SRT，不写文件；`打开输出目录` 按钮保持禁用；真实音频/识别/对齐/字幕在 M4–M7 接入。

### 2.5 模型下拉、热重载与错误条

- 下拉显示值来自 `ModelOption.label`（`display_name + （本地）`），选中始终按 `model_id` 维护；配置重载后即使排序/名称变化也按 ID 恢复选中。
- Combobox `postcommand` 调用 `controller.reload_before_dropdown()`：先 `manager.reload(force=False)`（内容未变不重解析，但重扫本地文件），再刷新下拉值/选中/状态；因此运行中修改 `models.toml` 后直接点开下拉即可看到新增/改名/禁用结果，无需重启。
- “刷新模型列表”调用 `manager.reload(force=True)` 强制重读；配置错误时保留旧清单并更新错误条。
- 错误条由 `ModelSelector.message_frame` 实现：无问题时隐藏；有问题时显示“模型配置有误：共 N 项问题，当前使用上一次有效清单”（致命回退）或“模型配置提示：共 N 项（含警告）”；“查看详情”打开只读文本窗口列出全部问题。问题修复并成功刷新后自动隐藏。
- 配置重载触发的选择变化会将 `selection_message` 写入状态行和日志；空清单时下拉为空、开始按钮禁用、状态/模型提示显示“模型清单为空，请在模型配置中添加 enabled = true 的模型”。
- “打开模型配置”用系统默认编辑器打开 `%APPDATA%\Voice2SRT\models.toml`；文件被删除时先通过刷新重新生成再打开。

### 2.6 下载对话框细节

- 阶段：`preparing` / `confirm` / `downloading` / `cancelling` / `error` / `closed`；每次下载流程一个实例，同一时刻仅一个对话框。
- 准备/下载总量未知时使用不确定进度条；已知时切换为确定进度条（0–100%）。
- 进度文本：
  - 当前行：`正在下载 i/n：<component_id>（p%）`
  - 字节行：`已下载 X / Y · 速度 · 预计剩余 T`（未知总量时省略 `/ Y` 与 ETA）
  - 消息行：`正在下载 …` / `正在校验文件…` 等事件消息。
- 取消中：取消按钮禁用并显示“正在取消…”；错误视图下取消会重建为取消确认文案；错误视图按钮为“取消 / 重试”。
- 对话框使用 `transient + grab_set`，但不调用 `wait_window`，事件泵保持运行；由控制器通过 `set_plan / show_downloading / update_progress / set_cancelling / set_error / close` 驱动。
- 对话框关闭请求（标题栏 X）等同“取消”。

### 2.7 输入输出控件

- 音频文件：只读 Entry + “选择音频…”文件对话框（过滤 `*.mp3 *.wav`）；未选音频点“开始生成”会提示并保持 IDLE。
- 输出目录：初始占位“默认：与音频文件同目录”；可选择目录，也可“恢复默认”；实际路径解析与覆盖确认沿用 M1 `prepare_output_target`。
- 标点复选框：默认值来自 `AppConfig.keep_punctuation_default`（默认勾选）；切换只更新状态提示，实际标点处理在 M6/M7 生效。
- 窗口关闭：IDLE 直接停止事件泵、关闭对话框、`controller.shutdown()` 并销毁；有任务进行中时先询问确认，确认后置取消、等待后台线程（最多 2 秒）再退出。

---

## 3. 测试结果

```text
.\.venv312\Scripts\python.exe -m pytest -m "not gpu" -q
295 passed in 11.75s
```

- M1/M2 原有 238 项测试全部通过。
- M3 新增 57 项测试（`tests/ui/`）：
  - `test_controller.py`（24）：初始状态；触发点 A 确认/进度/本地标签；规划失败显示大小未知；来源文案按配置顺序；确认取消回退；规划中取消忽略迟到事件；下载失败重试；失败取消；下载中取消（待执行任务被取消、不落盘）；触发点 B 下载后自动处理；输入校验；覆盖确认先于下载确认（拒绝/接受）；本地模型跳过下载直接处理；处理取消与错误恢复；触发点 B 取消确认不启动处理；触发点 B 失败重试后仍自动处理；下载期间配置删除模型不自动处理；仅改配置新增模型；禁用选中模型切换并提示；条目错误/致命错误条与恢复；空清单禁用开始与恢复；强制刷新且忙碌时忽略；关闭时取消并忽略迟到事件；无效 flow 操作。
  - `test_download_format.py`（26）：字节/ETA/速度/进度行格式化（已用/总量/速度/剩余时间、未知总量/速度、零速度）。
  - `test_queue_pump.py`（3）：`poll_now` 限量与异常隔离；`start/stop` 通过 `root.after` 实际处理事件；参数校验。
  - `test_tk_ui.py`（4，真实 Tk 根窗口，自动跳过无 Tk 环境）：初始控件/标签/按钮状态；本地标签、下拉热重载、错误条与空清单禁用开始；真实点击组合框事件 → 准备 → 确认（检查文本）→ 点击下载 → 进度事件/成功关闭 → `（本地）` → 选择另一缺失模型并点击确认框取消回退；占位处理期间按钮禁用与取消后恢复。
- 另执行 `create_window()` + 主事件循环自动关闭冒烟：启动/关闭正常（0.42 s）。

---

## 4. 真实窗口与占位任务冒烟记录（本机，2026-12-22）

环境说明：M0 的 uv 独立 CPython 3.12 不带可用的 Tcl/Tk 运行时（`tkinter` 可导入，但创建窗口报找不到 `init.tcl`）。M3 通过 `winget` 安装官方 python.org **Python 3.12.10**（Tk 8.6.15），用其重建 `.venv312`，复用 uv 缓存重装 106 个依赖；`scripts/setup_m0_env.ps1` 已改为要求带 Tk 的官方 3.12 并验证 `tk.Tk()` 可用。当前真实用户数据：M2 验证时安装的 `qwen3-asr-0.6b` 与共享对齐器仍为本地就绪，用户 `models.toml` 为默认模板。

自动化真实窗口检查（真实 `ModelManager` + 真实 `MainWindow` + 默认 `ThreadRunner` + 占位任务，截图位于 `artifacts/m3/`，该目录不入库）：

| 检查项 | 实际结果 |
|---|---|
| 启动标题与初始下拉 | 标题 `Voice2SRT`；下拉值为 `Qwen3-ASR-1.7B`、`Qwen3-ASR-0.6B（本地）`；默认选中 1.7B；模型提示“尚未下载，选择后将提示下载” |
| 选择本地 0.6B | 通过真实 `<<ComboboxSelected>>` 事件：下拉显示 `Qwen3-ASR-0.6B（本地）`，`selected_model_id=qwen3-asr-0.6b`，模型提示与状态行“本地模型已就绪，可离线使用”，无下载对话框 |
| 选择音频并点击“开始生成” | 设置 `samples/sample.mp3` 后点击开始：状态变 `processing`，输入/模型/刷新/开始/标点全部禁用，“取消”启用，进度条从 0 开始推进 |
| 占位处理运行中 | 截图 `m3_processing.png`：进度条约 80%，状态“模拟识别第 5/5 块”，日志含已选择模型、开始处理、模拟识别；窗口正常绘制、事件循环未阻塞 |
| 占位处理完成 | 状态回到 `idle`，进度 100%，状态/日志末行“模拟处理完成（真实字幕生成将在 M7 接入）”；截图 `m3_done.png` |
| 关闭 | 空闲状态关闭窗口正常退出，无残留 Tk 错误 |

说明：M3 的真实下载对话框（真实安装器 + 真实网络进度）不在本次截图冒烟中触发（避免再次下载 1.7B 约 4.4 GB）；真实安装器下载验证见 M2 报告，下载对话框的准备/确认/下载/取消/错误/重试状态由 24 项控制器测试与 4 项真实 Tk 测试覆盖。该对话框的鼠标拖拽/键盘交互建议在 M7 真机联调时再人工目视确认一次。

---

## 5. 与设计/计划的偏差与已知限制

1. **确认/进度合并为一个对话框**：设计 5.6/5.7 分别描述确认框与进度对话框；M3 使用单个 `DownloadDialog` 依次切换“准备 → 确认 → 进度 → 错误/重试”，已完成设计文档 v0.6 的同步说明，交互内容一致且避免窗口闪切。
2. **下载大小异步计算**：`ModelManager.estimate_download()` 只做元数据规划；下载前在后台线程执行，准备阶段显示不确定进度条。元数据失败不阻止确认，确认框显示“大小未知”。
3. **占位处理任务**：M3 的 PROCESSING 由 `placeholder_task.py` 驱动，不读取音频、不加载 ASR、不写 SRT；`打开输出目录` 保持禁用。M7 用真实流水线替换后启用。
4. **进度事件 100% 语义**：沿用 M2 安装器约定，下载/校验过程中可能出现 100% 事件；对话框以控制器关闭/错误事件作为阶段结束信号。
5. **Tk 测试环境**：真实 Tk 测试若无法创建窗口会自动跳过；本机已使用官方 Python 3.12.10 完整运行（4 项通过）。测试中对 Windows Tcl/Tk 初始化偶发瞬时失败做了最多 5 次重试，仅用于测试稳定性，不影响生产启动路径。
6. **真实下载取消按钮的线程边界**：下载中取消要等当前网络分块/请求返回后由安装器检查取消标志；对话框显示“正在取消…”并阻止重复操作，符合设计 5.8 的“当前分块结束后停止”。

---

## 6. 后续（M4 起）

- M4：FFmpeg 解码、Silero VAD、分块规划接入 `TranscriptionPipeline`。
- M5–M6：真实 ASR/对齐（独立子进程）与停顿断句/标点/排版。
- M7：用真实流水线替换 `AppController` 中的占位 `processing_work`；将 `on_open_output` 接入最近一次成功生成的 SRT；在真实下载/识别期间做一次人工窗口拖动与取消冒烟。
