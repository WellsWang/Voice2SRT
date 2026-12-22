# Voice2SRT 验收记录（M8）

- 版本：v1.0
- 日期：2026-12-22
- 对应计划：[开发计划](development-plan.md) 第 5 节验收矩阵
- 详细实测报告：[M8 实施与验证报告](m8-report.md)

## 1. 验证基线

- 默认测试：`.\\.venv312\\Scripts\\python.exe -m pytest -m "not gpu" -q` → **515 passed, 1 deselected**（M1–M7 既有 514 项 + M8 内部标点拆分回归 1 项）。
- GPU/真实模型测试：`tests/gpu/test_qwen3_gpu.py`（M5 30 秒样例 0.6B/1.7B 独立子进程）通过；M7 真实 0.6B 主窗口 30 秒 E2E 19.55 s 写出 7 条字幕；M8 完整 `samples/sample.mp3` 0.6B（104.07 s，188 条）/ 1.7B（108.19 s，189 条）全部写出 SRT；27 条夹具真实批量运行；离线环境+不可用代理 3 条夹具通过。
- 真实数据/产物：`artifacts/m8/full_06b/`、`full_17b/`、`artifacts/m8/fixtures/`、`fixtures_06b.json`、`fixtures_17b.json`、`artifacts/m5/`、`artifacts/m6/`、`artifacts/m7/`（均在本地，不纳入 Git）。

## 2. FR-01–FR-10 验收矩阵

| 需求 | 验收场景 | 通过标准 | 验证证据（测试名/记录） | 状态 |
|---|---|---|---|---|
| FR-01 音频选择 | `.mp3`/`.wav`/大写扩展名、不支持类型、不存在、损坏/空文件 | 仅 MP3/WAV 进入流程；错误中文提示 | `tests/test_paths.py`、`tests/audio/test_decoder.py`、`tests/ui/test_controller.py::test_flow_b_validation_errors_do_not_touch_model_or_jobs`、`tests/ui/test_tk_ui.py`；M7 真机流程选择 `e2e_clip.wav` | **通过** |
| FR-02 本地识别 | 中文/英文/中英混说/数字；离线加载 | 本地目录 + 离线环境加载；文本人工核对 | 真实全量 `sample.mp3` 两模型（`full_06b.json`/`full_17b.json`）；27 条夹具 CER（0.6B 均值 0.1644/中位 0，1.7B 均值 0.0493/中位 0）；25 条语音对齐覆盖 100%；静音/噪声无语音；离线环境+不可用代理 3/3 通过；中英混说全量保留 `TTY`/`Teletype`。**合成 TTS 的省略号/电话读法等模型限制见 M8 报告；真人听测待人工签字** | **自动化通过（人工听测待签字）** |
| FR-03 时间轴同步 | 夹具 + 真实样例 + 人工标注 | 取首尾单元；无重叠/无漂移；人工偏差 p50≤100 ms、p95≤200 ms、\|平均偏差\|≤80 ms | `tests/subtitle/test_srt.py`、`test_segmenter.py`、`tests/subtitle/test_m6_flow.py`（首尾单元采样点/不平均）；全量 188/189 条 0 重叠、结束≤总时长、最长 6.0 s；夹具 SSML break 100/400/900 ms 对齐 gap 80/400/880 ms（误差 ≤20 ms）；M5 30 秒对齐 127 单元 147/147 覆盖、全局偏移验证。**人工逐词标注基准未提供，人工听测待签字** | **自动化/夹具通过（人工标注待签字）** |
| FR-04 语音断句 | 0.1/0.4/0.9 s 停顿夹具、真实样例 | 无停顿无标点；小停顿逗号；大停顿句号；数字/缩写内部不加标点 | `tests/subtitle/test_pauses.py`（6 项）、`test_segmenter.py::test_pause_fixture_sentence_clause_none_and_protected_numbers`、`test_m6_flow.py`；真实夹具实测 80/400/880 ms → NONE/CLAUSE/SENTENCE，VAD 占比 1.0；全量 0.6B/1.7B 按停顿重建句读并 6 s 拆条；`3.14`/`Mr.` 保护边界强制 NONE | **通过** |
| FR-05 标点开关 | 标点矩阵 + 开关切换 | 关闭后无句读逗号/句号；问号/感叹号/引号等保留；数字/缩写保留；条数与时间不变 | `tests/text/test_tokens.py`（49 项中保护矩阵）、`test_punctuation.py`（矩阵与开关）、`test_wrapper.py`、`tests/subtitle/test_segmenter.py`、`test_m6_flow.py`；25 条语音夹具开关前后条数/时间逐条一致；M6 真实 30 秒 7 条与 M8 全量回归 | **通过** |
| FR-06 输出目录 | 默认/自定义目录、目标已存在、无权限/失败 | 路径规则、覆盖前确认、取消不改旧文件、原子写出 | `tests/test_paths.py`、`tests/subtitle/test_srt.py`、`tests/pipeline/test_pipeline.py`（自定义目录、覆盖、写出失败保留旧文件）、`tests/ui/test_controller.py::test_start_overwrite_confirmation_happens_before_download_prompt`、`tests/ui/test_m7_integration.py`；全量 SRT 写在 `artifacts/m8/full_*/sample.srt`；M7 真机“打开输出目录”按钮启用与 Explorer 辅助函数单测。**真实资源管理器窗口定位待人工目视确认** | **通过（Explorer 界面待人工目视）** |
| FR-07 模型下拉与本地标识 | 干净目录、部分/完整下载、共享对齐器、外部删除文件 | 标签严格 `名称` / `名称（本地）`；按 `model_id` 选中 | `tests/models/test_manager.py`、`test_catalog.py`、`tests/ui/test_controller.py`、`tests/ui/test_tk_ui.py::test_local_label_dropdown_hot_reload_error_bar_and_empty_catalog`；M7 真机本地 0.6B 标签 | **通过** |
| FR-08 下载确认/进度/启用 | 触发点 A/B、取消、失败、校验、磁盘不足；真实下载一次 | 未确认不联网；进度可见；取消回退；失败重试；按触发点自动续跑 | `tests/models/test_installer.py`、`test_fakes.py`、`tests/ui/test_controller.py`（A/B/取消/重试/配置变化）、`tests/ui/test_m7_integration.py::test_flow_b_download_then_auto_continues_into_real_pipeline`；M2 真实 ModelScope 组件安装验证（`scripts/verify_m2_modelscope.py`，M2 报告） | **通过** |
| FR-09 界面响应 | 长音频/下载时操作窗口 | 可拖动、可取消、无未响应；后台线程不碰控件 | `tests/ui/test_queue_pump.py`、`tests/pipeline/test_pipeline.py` 取消/进度、`tests/ui/test_m7_integration.py` 取消流水线、M7 真实主窗口 30 秒 E2E（19.55 s 内进度/状态/日志持续更新，同步窗口事件循环，工作区清理、正常关闭）；M8 全量 17 分钟任务运行中无挂起/临时残留；后台线程仅 `queue.put` 的事件模型测试。**真实鼠标拖拽体验待人工目视** | **通过（鼠标拖动待人工目视）** |
| FR-10 模型清单配置化 | 运行中仅改 `models.toml` 新增/改名/调序/禁用/改 revision；错误配置 | 无需改代码/重启生效；错误分层；不崩溃、不误删、不联网 | `tests/models/test_catalog.py`、`test_manager.py`、`tests/ui/test_controller.py`、`tests/ui/test_tk_ui.py`（`postcommand` 热重载、改名/排序/禁用/空清单/错误条恢复） | **通过** |

## 3. 已知限制与人工验收清单（签字前确认）

1. **人工听测**：请试听/核对 `artifacts/m8/full_06b/sample.srt` 与 `full_17b/sample.srt`（首条/末条与关键中英混说/数字片段），确认断句自然度、标点风格与时间听感；自动化已核对结构、对齐覆盖、无重叠与夹具规则。
2. **人工时间标注误差**：如需正式 p50/p95/平均带符号偏差数值，请对 `sample.mp3` 若干片段人工标定词边界后计算；当前以首尾单元采样点、无漂移结构测试与 SSML 夹具 gap 误差 ≤20 ms 作为客观证据。
3. **数字策略豁免**：首版接受模型原生中文/阿拉伯数字形式（不启用 T6.7 ITN）；如产品要求全部阿拉伯数字，需按 T6.7 实现带字符映射 ITN 后重新验收数字矩阵。
4. **模型原生省略号**：两模型在合成夹具未输出 `……`/`...`，应用仅保留原生标点，不伪造；记录为模型限制（R3 后续可选改进）。
5. **真实鼠标拖拽/资源管理器窗口**：自动化以事件循环驱动与单测模拟覆盖，发布前请按 UI 手工清单目视确认。
6. **M9 打包交付（P1）**：未实施，不阻塞核心验收；当前交付形态为 `.venv312` 源码环境 + `main.py`。

## 4. 结论

- 核心功能需求 FR-01、FR-04～FR-08、FR-10 自动化与真实流程证据完整通过；FR-02/FR-03 的规则、离线加载、对齐覆盖与客观时间指标通过，人工听测/人工逐词标注项待人工签字；FR-06/FR-09 的真实鼠标/资源管理器交互待人工目视确认。无未声明的功能缺失或静默降级；数字中文形式豁免与省略号模型限制已明确记录。
