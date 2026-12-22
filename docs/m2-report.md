# Voice2SRT M2 实施与验证报告

- 版本：v1.0
- 日期：2026-12-22
- 状态：**M2 已完成**
- 对应计划：[开发计划](development-plan.md) M2（T2.1–T2.6）
- 依据文档：[设计文档](design.md)（v0.5）、[模型选择评估](model-selection.md)（v0.4）、[M0 可行性验证报告](m0-feasibility.md)

---

## 1. 完成摘要

| 任务 | 状态 | 交付 |
|---|---|---|
| T2.1 默认配置与加载器 | 完成 | `resources/models.default.toml`、`voice2srt/models/catalog_loader.py`（解析、校验、Issue、不可变快照、默认项/排序、序列化） |
| T2.2 热重载与回退 | 完成 | `CatalogStore`（首次生成、内容指纹去重、强制重载、`models.last_good.toml`、致命错误三级回退） |
| T2.3 本地检测与选择协调 | 完成 | `voice2srt/models/manager.py`（`component_id + version` 检测、完整清单校验、共享对齐器、`（本地）` 标签、缺失组件、选择协调、revision-only 变更警告） |
| T2.4 模型安装器 | 完成 | `voice2srt/models/installer.py`、`sources.py`、`manifest.py`（ModelScope 首选、HF 备用且各用自身 repo/revision、重试/退避、Range 续传、SHA-256 校验、进度事件、取消、磁盘预检、暂存与原子提交、`complete.json`） |
| T2.5 工厂与假适配器 | 完成 | `voice2srt/models/adapters.py`（`qwen3_asr`、`qwen3_forced_aligner` 元数据注册表）、`voice2srt/models/fakes.py`（`FakeAsrAdapter`、`FakeAlignerAdapter`、`FakeInstaller`、`write_fake_component`） |
| T2.6 后端回归测试 | 完成 | `tests/models/` 100 项新增测试；全套 `pytest -m "not gpu"` **238 passed**；真实 ModelScope 安装验证成功 |

不依赖真实网络和权重的默认测试全部通过；真实 ModelScope 验证单独执行并记录于第 4 节。

---

## 2. 关键实现说明

### 2.1 配置格式与校验（T2.1）

- 默认模板 `resources/models.default.toml` 与设计 5.1 一致：三个组件（`qwen3-asr-1.7b`、`qwen3-asr-0.6b`、`qwen3-forced-aligner-0.6b`）使用 M0 实测修订组合，两个模型共用对齐器，默认推荐 `qwen3-asr-1.7b`。
- **TOML 细节**：含 `.` 的组件 ID 在表头必须加引号，例如 `[components."qwen3-asr-1.7b"]`；不加引号会被 TOML 解析为嵌套表。组件 ID 允许字母、数字、`.`、`-`、`_`（不能是 `.`/`..`）。模板、序列化器与设计文档已同步。
- 校验分层：
  - 致命错误抛 `ModelCatalogError`：TOML 语法、`schema_version` 缺失/类型错误/不支持、顶层未知字段、`components`/`models` 结构错误。
  - 条目错误只排除对应组件/模型并写入 `CatalogIssue`（含 `code`、`message`、`location`、`component_id`、`model_id`），不影响其他有效模型。
  - 警告不阻止加载：浮动 revision（`main`/`master`/`HEAD`/`latest`）、多个 `recommended=true`（取排序最前者）、启用模型重名。
- 模型校验：恰好 1 个 ASR；按 ASR 适配器能力要求（`qwen3_asr` 需要恰好 1 个对齐器；未来声明原生时间戳的适配器允许 0 或 1 个，不能超过 1 个）；组件引用必须存在、有效且不重复。
- 快照 `CatalogSnapshot` 为冻结 dataclass，`components` 使用 `MappingProxyType`；`enabled_models` 按 `sort_order` 稳定排序，`default_model_id` 优先推荐项，否则首个启用项，无启用模型时为 `None`。
- `serialize_catalog(snapshot)` 输出规范化 TOML（有效组件与模型，剔除无效条目），用于 `models.last_good.toml`，可无损往返解析。

### 2.2 生命周期、热重载与回退（T2.2）

`CatalogStore` 行为：

1. 首次加载时若用户 `models.toml` 不存在，从内置模板原子复制；已有用户文件永不覆盖。
2. 每次 `load()` 读取用户文件字节并计算 SHA-256；指纹未变且非 `force` 时直接返回缓存结果（`reloaded=False`，不重复解析）。
3. 解析成功（即使存在条目级错误）：更新当前有效快照，写入规范化 `models.last_good.toml`；写 `last_good` 失败只通过 `last_good_error` 报告，不阻断本次加载。
4. 致命错误时：优先保留内存中上一次有效快照；启动/无内存快照时读取 `models.last_good.toml`；再失败或损坏则只读使用内置模板。用户文件内容不被修改，状态带 `config_error` 与 `fallback_used=True`。
5. 修正文件后指纹变化，下一次 `load()` 自动恢复，无需重启。
6. 删除用户文件会按设计重新生成默认模板。

### 2.3 本地检测与选择协调（T2.3）

- 本地判定严格按 `<models_root>/<component_id>/<version>/complete.json`：
  - `complete.json` 可解析且 `component_id`、`version` 与配置一致；
  - 清单列出的每个文件存在且大小一致（快速扫描不重算 GB 级哈希；哈希在下载/校验阶段验证）；
  - 任一条件失败都不算本地，`ComponentLocalStatus.reason` 给出中文原因。
- 模型本地就绪 = 依赖组件全部本地就绪；共享对齐器只计一次；标签规则 `display_name + （本地）`。
- `missing_components(model_id)` 只返回缺失组件，保持模型 `components` 顺序，不重复包含已存在的共享对齐器。
- 选择协调：
  - 重载后原 `model_id` 仍启用则保持选中；
  - 被删除/禁用则切到 `default_model_id`，`ReloadResult.selection_message = "原选择已不在模型清单中，已切换为 X"`；
  - 无启用模型时选中为 `None`、`options == ()`、提示“模型清单为空，请在模型配置中添加 enabled = true 的模型”；
  - 首次加载选择默认模型；仅修改显示名/排序不改变选中（以 `model_id` 为准）。
- 每次 `reload()` 都会重扫本地文件，因此即使配置文本未变（`reloaded=False`），外部删除/新增文件也会更新“（本地）”标签。
- 仅修改来源 revision 而未更换 `version`：仍按 `version` 判为本地，但产生 `stale_local_version` 警告提醒维护者更新 `version`；更换 `version` 后自动变为缺失。

### 2.4 安装器（T2.4）

- **来源**：`ModelScopeSource`（`modelscope_hub.HubApi.list_repo_files` 获取路径/大小/SHA-256；官方文件接口直连下载，M0 已验证支持 Range）与 `HuggingFaceSource`（REST `?blobs=true` 获取大小与 LFS SHA-256；`/resolve/<revision>/<path>` 下载）。每个来源只使用 `models.toml` 中该来源自己的仓库与 revision。
- **回退顺序**：按 `DownloadConfig.source_order`（默认 ModelScope → Hugging Face）。元数据阶段或下载阶段失败都会尝试下一个已配置来源；未配置的来源不会被访问，也不会用其 revision 替代。仅配置一个来源时失败直接报该来源错误。
- **下载细节**：
  - 先 `build_plan()` 仅做元数据规划并得到总字节数；再检查磁盘：`free >= 缺失总大小 + reserve_mb`，不足抛 `InsufficientDiskSpaceError`（携带 `required_bytes`/`free_bytes`/`path`），不发起文件请求。
  - 单文件尝试 `1 + retries_per_source` 次；可重试：网络/流中断、HTTP 408/425/429/5xx、文件不完整、SHA-256 不匹配；不可重试（如 404）立即换源；重试间隔指数退避 `backoff * 2^(attempt-1)`。
  - `.part` 文件保留用于 Range 续传（`Range: bytes=<已有字节>-`，206 追加，200 重下）；校验失败删除 `.part` 并重试。
  - 每个文件流式写入并持续发送进度；下载完成写入最终文件名后，对全部文件再做大小 + SHA-256 二次校验。
  - 在暂存目录写 `complete.json`（`schema_version=1`、`component_id`、`version`、`source`、`repo`、`revision`、`completed_at`、`files[{path,size,sha256}]`），再原子提交到 `<models_root>/<component_id>/<version>/`；若旧目录存在，会先备份、提交成功后删除备份，提交失败自动恢复旧目录。
  - 取消或失败：删除本次暂存目录，不写完成标记、不触碰旧最终目录；`DownloadCancelled` 原样抛出。
  - 本地写入/提交失败归类为 `ModelDownloadError`，不会错误地回退到另一个来源。
- **进度事件**：`DownloadProgressEvent` 含组件序号/总数、组件内字节与总量、整体字节与总量、可选速度、消息；按 `progress_interval_s` 节流（测试中设为 0 以验证每个事件）。回调异常被忽略，避免 UI 回调缺陷破坏下载。
- **清单校验**：`manifest.py` 统一校验相对路径（拒绝绝对路径、`..`、反斜杠、盘符、非规范形式）、大小与 64 位 SHA-256、重复路径、非空文件列表、`schema_version=1`。

### 2.5 适配器注册表与假实现（T2.5）

- `AdapterInfo(name, kind, requires_aligner, description)`、`AdapterRegistry`；内置注册 `qwen3_asr`（ASR，需要对齐器）与 `qwen3_forced_aligner`（ALIGNER）。M5 将把具体引擎工厂挂到这些名称；新增架构只需注册一次。
- `FakeAsrAdapter` / `FakeAlignerAdapter` 实现 M1 的 `AsrEngine` / `ForcedAligner` 协议。
- `FakeInstaller` 实现 `ComponentInstaller`：可配置失败组件、是否真正写文件、进度事件；记录 `calls`/`events`；写入真实 `complete.json` 供 `ModelManager` 校验；取消/失败清理暂存目录。
- `write_fake_component()` 测试辅助：不经过安装器直接构造本地组件（可省略清单或伪造损坏状态）。

---

## 3. 测试结果

```text
.\.venv312\Scripts\python.exe -m pytest -m "not gpu" -q
238 passed in 11.33s
compileall → ok
```

- M1 原有 138 项测试全部保持通过。
- M2 新增 100 项测试，位于 `tests/models/`：
  - `test_manifest.py`：路径/哈希/清单校验与往返。
  - `test_catalog.py`：默认模板、排序/稳定排序、默认项、空清单、警告、条目级排除、适配器能力（含原生时间戳适配器）、致命错误、序列化往返、注册表操作。
  - `test_store.py`：首次生成、指纹去重、强制重载、热更新、条目错误与 `last_good` 规范化、内存回退、启动回退、损坏 `last_good`、`last_good` 写失败、模板缺失、删除后重建。
  - `test_manager.py`：标签与共享对齐器、缺失组件、增量下载与幂等、清单/文件损坏检测、revision-only 警告、version 变更、外部删除文件、仅改配置新增模型、改名/排序保持选择、禁用/删除后的选择切换与提示、空清单与恢复、条目错误与致命回退、“重启”读取 `last_good`、下载失败/取消/假成功校验。
  - `test_installer.py`：本地 HTTP 服务器覆盖规划、完整安装与清单、替换旧目录、多组件进度、元数据失败回退、两个来源各自 repo/revision、指数退避、截断响应 Range 续传、404 立即回退、503 重试耗尽回退、校验失败回退/清理、仅单源不回退、取消清理与旧目录保留、磁盘不足、提交失败恢复旧目录。
  - `test_fakes.py`：假识别/对齐适配器协议与行为。

---

## 4. 真实网络验证记录（2026-12-22）

### 4.1 真实 ModelScope 组件安装

命令：

```powershell
.\.venv312\Scripts\python.exe -X utf8 scripts\verify_m2_modelscope.py
```

结果：

| 项目 | 结果 |
|---|---|
| 用户配置首次生成 | `%APPDATA%\Voice2SRT\models.toml` 由默认模板生成 |
| 模型根目录 | `%LOCALAPPDATA%\Voice2SRT\models` |
| 安装目标模型 | 默认配置中的 `qwen3-asr-0.6b`（轻量模型，0.6B ASR + 共享对齐器） |
| 列表/规划 | `qwen3-asr-0.6b` 11 个文件、1,880,620,391 字节；`qwen3-forced-aligner-0.6b` 11 个文件、1,840,073,172 字节；合计 3,720,693,563 字节（约 3548 MiB） |
| 下载 | 两个组件均 `source=modelscope`；实测速率约 7–48 MiB/s；总耗时 **142.3 s** |
| 提交结果 | 两个组件均通过 SHA-256 二次校验并写入 `complete.json`；暂存目录清理 |
| 安装后标签 | `options after = [('qwen3-asr-1.7b', 'Qwen3-ASR-1.7B'), ('qwen3-asr-0.6b', 'Qwen3-ASR-0.6B（本地）')]` |
| 本地状态 | `qwen3-asr-0.6b` 与 `qwen3-forced-aligner-0.6b` 的 `ComponentLocalStatus.ready=True`，`local_warnings=[]` |
| 第二次运行 | 识别为已本地，`missing=[]`，无网络请求、无重复下载 |

> 该次验证在真实用户目录留下了已安装的 `qwen3-asr-0.6b`/对齐器组件与用户 `models.toml`，供 M3+ 直接使用；它们不进入仓库。

### 4.2 真实 Hugging Face 元数据探测

- `HuggingFaceSource.list_files("Qwen/Qwen3-ASR-0.6B", "5eb144179a02acc5e5ba31e748d22b0cf3e303b0")` 成功返回 10 个文件，总大小 1793.5 MiB，大文件 `model.safetensors` 的 LFS SHA-256 解析正确，耗时约 0.71 s。
- **未重复执行 HF 大文件真实下载**：M0 已记录本机网络下 HF 大文件下载长时间无进展；HF 下载失败/回退/各用自身 revision 的行为由本地 HTTP 服务器测试覆盖（503 重试耗尽回退、404 立即回退、校验失败回退、仅配置单源不回退）。M3 之前若需启用 HF 作为实际可用源，仍需在目标网络单独验证。

---

## 5. 对 M3 的交接接口

`ModelManager` 已提供 UI 所需的后端能力：

| 需求 | 接口/字段 |
|---|---|
| 下拉选项与“（本地）”标签 | `manager.options`（`ModelOption.id/display_name/label/is_local/recommended/sort_order`）、`manager.selected_model_id`、`manager.model_label(model_id)` |
| 打开下拉/刷新前重载 | `manager.reload(force=False)`；结果 `ReloadResult` 提供 `reloaded/config_error/fallback_used/errors/warnings/selection_changed/selection_message` |
| 仅重扫本地 | `manager.refresh_local()` |
| 选择模型 | `manager.select_model(model_id)`（允许非本地模型，抛 `ModelNotFoundError` 表示不可选） |
| 缺失组件与本地状态 | `manager.missing_components(model_id)`、`manager.component_status(component_id)`、`manager.is_model_local(model_id)` |
| 下载缺失组件 | `manager.download_model(model_id, cancel_event=..., progress_callback=...)` → `DownloadResult`；仅下缺失组件，完成后重扫并校验 |
| 错误/警告展示 | `manager.catalog_state.config_error`、`manager.last_reload`、`manager.errors`、`manager.warnings`、`manager.local_warnings` |
| 事件类型 | `DownloadProgressEvent`（进度对话框）、`ErrorEvent/CancelledEvent` 等已在 M1 `core/events.py` 定义 |

M3 还需要补齐的 UI 侧工作：确认对话框（取消时回退选择）、进度对话框（取消/重试）、事件泵、状态机、触发点 A/B 流程；下载大小预估可调用 `ModelInstaller.build_plan(missing)` 的 `InstallPlan.total_bytes`（会做元数据请求，耗时约 1 秒）或显示“大小未知”。

---

## 6. 已知限制与后续

1. 下载前大小预估尚未在 `ModelManager` 上暴露；当前通过 `build_plan` 可计算（M3 按需接入）。
2. 元数据列表请求本身不可中途取消（无分块回调）；文件下载阶段按块检查取消标志。默认读超时 10 s/30 s，避免无限挂起。
3. 进度事件在文件完成和组件完成时强制发送，校验期间会显示 100% 并提示“正在校验文件…”，最终提交成功后再次发送完成事件；M3 下载对话框不应把首次 100% 当作对话框关闭条件，而应等待完成/错误事件。
4. 不清理旧 `version` 目录；旧组件保留在磁盘上，不参与本地判定（设计 5.2）。备份目录仅在提交时短暂存在。
5. 默认模板与 M0 实测修订组合绑定；若后续更新修订，必须同步更换 `version`，否则本地检测无法区分新旧内容（只会给出 `stale_local_version` 警告）。
6. 真实 HF 大文件下载路径仍受 M0 所述本机网络限制；ModelScope 为本机主源。
