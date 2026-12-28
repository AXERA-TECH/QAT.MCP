# QAT.MCP S1–S7 知识路由

本文对应 `qat-axera` Practice `0.24.0` 和知识包 `1.14.0`。每次进入阶段时，MCP 自动查询阶段建议并记录 `trigger=stage_entered`。业务 CheckResult 登记为 `fail` 或 `error` 时记录 `trigger=check_failed`，通过且带 Finding 时记录 `trigger=finding`。知识 Checkpoint 的查询结果随 CheckResult 保存，并记录 `trigger=checkpoint`。知识用于查验和归因，Gate 依据登记的检查证据判定。 [Practice 蓝图](../qat_mcp/practice/practice.yaml) · [知识索引](../qat_mcp/practice/knowledge/index.yaml)

Agent 从 `qat_flow_status` 读取当前 Attempt 和 CheckResult，再指定 `workspace_id`，用 `qat_flow_history` 的 `after`、`limit` 分页读取历史事件。Agent 在返回结果中按 `attempt_id` 和 `source_check_id` 筛选对应的 `knowledge_routed` 事件。事件落盘在 workspace 的 `flow/events.jsonl`。`qat_flow_status.knowledge_refs` 展示最近一次查询的引用。`qat_knowledge_search` 只读检索条目摘要和建议，知识正文通过资源 `qat://knowledge/{id}` 读取。

旧条目迁移后，历史事件中的 ID、版本和摘要仍可用于审计。正文资源按当前知识包的 ID 查询，迁移后未登记的旧 ID 返回 `Unknown knowledge resource`。核对历史全文时使用当时实际归档的知识包。合并加载多个包时，`knowledge_pack.version` 为组合摘要，各包版本可从相应归档的索引核对。

各阶段的 `analyze_failure` 使用蓝图条件 `failure_knowledge_insufficient`。当对应失败事件的 `payload.needs_agent_analysis` 为 `true` 时，Agent 结合检查证据、Job 日志和上游 Handoff 自行归因。无命中或仅命中通用条目都会设置该标记。读取历史事件时，可从 `knowledge_refs[].reasons` 判断是否匹配具体的规则、Finding、症状或结构标签，对应 `rule_match`、`finding_match`、`symptom_match`、`structure_overlap`。 [阶段子流程](stages.md)

项目可在 CheckResult 的 `data.structure_tags`、`data.symptoms` 或 Finding 的同名字段提交结构和症状证据。下表的标签和症状触发以已登记证据为准。条目中的模型案例供定位和复验使用。 [标签与症状](../qat_mcp/practice/knowledge/tags.yaml)

## 1. S1 环境与工作区

| 知识路由 | 触发条件 | 查验与记录 |
| --- | --- | --- |
| 入场查询 | 创建 workspace 后进入 S1，或新 Attempt 进入 S1。MCP 自动查询。 | 查询 Python ABI、PyTorch CUDA 构建、执行机驱动及 AXNN 与 Pulsar2 版本。结合项目目标 opset 查验 PyTorch 导出器、ONNX、ORT 和转换工具链的兼容性。入场条目为 `stages.s1_env_setup.entry`，依赖和工具链 pin 分别使用独立问题条目。 |
| 失败与 Finding 查询 | 环境探测、依赖、工具链、数据集路径或项目入口等检查已登记失败，或某项检查通过并产生 Finding。 | 根据源 Checkpoint 和 Finding 查询对应知识。依赖版本不符、解释器不符和工具链 pin 不符都有预置查验项。 |
| `s1.failure_analysis` | 当前失败的路由事件标记 `needs_agent_analysis`。 | Agent 核对实际使用的解释器、依赖、驱动和工具链证据，定位原因后重跑受影响的检查。 |

## 2. S2 FP32 基线与模型验证

| 知识路由 | 触发条件 | 查验与记录 |
| --- | --- | --- |
| 入场查询 | S1 Gate 推进到 S2，或新 Attempt 进入 S2。MCP 自动查询。 | 提供部署 forward、原生 checkpoint 严格加载和模型 Contract 的查验建议。 |
| `s2.knowledge_scope` | 原生 FP32 `s2.baseline` 登记通过。MCP 自动运行 `s2.knowledge_route`，Agent 也可在基线证据有效时显式重跑。 | 使用原生结构证据和源码探查 RoPE，按实际信号查询量化范围建议。探查结果保存在 `data.structure_checks.rope`，知识检查绑定所用的 FP32 基线 CheckResult。 |
| 部署结构专题 | `s2.knowledge_route` 读取结构证据中的 `reparameterization` 或 `topk` 标签。结构 CheckResult 触发失败或 Finding 查询时，也可使用该检查所带标签。 | 重参数化条目查验训练态与部署态权重、严格加载和折叠等价性。TopK 条目区分部署后处理与训练 assignment，检查分数和索引边界。 |
| `s2.qat_scope_plan` | `s2.knowledge_route` 登记通过。MCP 自动生成计划，Agent 也可用当前有效的路由证据单独重跑。 | 从当前知识引用和 `qat_scope_proposals` 生成候选规划。无适用建议时采用项目的默认范围。S2 Handoff 的 `qat_scope_provenance` 记录冻结结果与规划来源。 |
| 失败与 Finding 查询 | 数据集、模型结构、基线、严格加载、等价性或 Float ONNX 预检等检查已登记失败，或某项检查通过并产生 Finding。 | 基线指标掉点或协议 Finding 触发 FP32 基线口径条目。Float ONNX 导出 Job 失败时，优先识别环境故障，其余失败登记 `s2_float_onnx_export_failed`。导出、opset、checker、ORT 和 Contract Finding 均可命中专门条目。可跳过的预检失败保留原检查和路由记录。 |
| `s2.failure_analysis` | 当前失败的路由事件标记 `needs_agent_analysis`。 | Agent 结合原生 FP32 模型、数据集、Contract 和失败证据分析。需要改造模型时进入 S2 的补丁与回归流程。 |

## 3. S3 PT2E 构图、量化配置与 PTQ

| 知识路由 | 触发条件 | 查验与记录 |
| --- | --- | --- |
| 入场查询与 `s3.knowledge_entry` | 进入 S3 时自动查询阶段建议。`s3.handoff_in` 通过后自动登记独立的入场知识 CheckResult。 | 查验权重和 Contract、设备放置、BN、dropout、observer、Q/DQ 边界及三图对齐。结构预检核对实际 ATen 算子和预期量化域的 QAT.axera 注解覆盖。后续按构图、量化配置、PTQ 的顺序检查。 |
| 失败与 Finding 查询 | readiness、结构预检、图导入、图对齐、量化配置、PTQ 等检查已登记失败，或某项检查通过并产生 Finding。 | 图对齐可按 Finding 命中 SPPF/C2f 串行依赖或 BN 超参漂移的查验。readiness 或图对齐提交 `dropout_probability_drift` 时查模式切换。PTQ 提交 `fake_quant_nonfinite` 时查首个非有限张量及实际校准输入。PT2E 运行时或工具链修复归 S3。 |
| 缺失 Q/DQ 专题 | `s3.structure_preflight`、`s3.graph_alignment`、`s3.quant_config` 或 `s3.ptq_baseline` 提交 `s3_structure_qdq_risk` 时命中 `structure.missing_qdq`。 | 结合 AXERA_QUANT_SPEC、QatScope、prepared 图注解和 convert 图定位缺口。确认 QAT.axera 缺少受支持算子或量化域的注解时，走 `s3.toolchain_patch`，在 workspace 候选快照修复后重验构图、量化配置与 PTQ，再用 S4 QuantONNX 结构检查复验。 |
| `s3.knowledge_route` | Agent 按蓝图的 `when` 条件判断上述六项中是否存在当前有效的失败或 Finding，并据此显式调用汇总。 | MCP 汇总当前有效的来源。`data.sources` 按检查列出源 CheckResult ID、原始路由结果和 `knowledge_route_event_id`。Agent 据此判断项目运行时、QAT.axera 工具链、量化配置或模型结构的修复归属。 |
| `analyze_failure` | 当前失败的路由事件标记 `needs_agent_analysis`。 | Agent 从失败的图、配置或校准证据定位原因。修复后，按变更影响重验相关的构图、量化配置和 PTQ 结果。 |

## 4. S4 QuantONNX 结构预检与 Smoke

| 知识路由 | 触发条件 | 查验与记录 |
| --- | --- | --- |
| 入场查询与 `s4.knowledge_entry` | 进入 S4 时自动查询阶段建议。`s4.handoff_in` 通过后自动登记独立的入场知识 CheckResult。 | 查询 QuantONNX 结构预检、ONNX readiness、Smoke、结构复检和 Pulsar2 试编译的查验项。 |
| `s4.deferred_findings` | `s4.handoff_in` 通过后自动登记。存在标记延后到 S4、状态仍有效且与 S3 Handoff 绑定一致的 Finding 时纳入候选。 | 复用该 S3 Finding 对应的知识引用和事件 ID，同时保留源 CheckResult 和修复归属。 |
| 失败与 Finding 查询 | `s4.structure`、`s4.readiness_onnx`、`s4.smoke`、`s4.structure_recheck` 或 `s4.pulsar2_compile` 等检查已登记失败，或某项检查通过并产生 Finding。 | `s4_missing_qdq`、`s4_cat_partition`、`s4_requant_nodes_remaining` 分别触发缺 Q/DQ、CAT 空分区和 requant 条目。`s4_smoke_loss_nonfinite` 或 `fake_quant_nonfinite` 症状提供 NaN/Inf 定位方法。模型源码死分支归 S2，annotator 或 observer 共享实现问题归 S3，导出与配置修复按 scope 处理。 |
| `s4.knowledge_route` | Agent 按蓝图的 `when` 条件判断结构预检、readiness、Smoke、复检或试编译中是否存在当前有效的失败或 Finding，并据此显式调用汇总。 | MCP 汇总当前有效的来源。`data.sources` 保存各源检查和原始路由，供选择导出修复、配置修复或跨阶段归因。 |
| `analyze_failure` | 当前失败的路由事件标记 `needs_agent_analysis`。 | Agent 核对 QuantONNX 违规节点、Smoke 权重和试编译日志，定位最先出现问题的环节。 |

## 5. S5 正式 QAT

| 知识路由 | 触发条件 | 查验与记录 |
| --- | --- | --- |
| 入场查询 | 进入 S5 时自动查询阶段建议。 | `stages.s5_qat.entry` 提供初始化权重、冻结量化配置、完整数据划分、候选选优和复评的查验项。 |
| `s5.knowledge_route` 与 `s5.train_advice` | 按蓝图在 Handoff 入站后、正式训练前由 Agent 显式调用。 | 通用默认值来自 `stages.s5_qat.entry`，模型族和项目知识可以覆盖，`[profile.training_config]` 的显式值优先。`s5.knowledge_route` 从全部适用条目收集参数并记录 `parameter_sources`，摘要仍受 `top_k` 限制。`s5.train_advice` 记录合并值、来源与冲突。正式训练入口引用 `{training_config}` 时，Job 使用合并后的配置快照，并在 `knowledge_provenance` 记录包与入选参数的条目版本。 |
| 失败与 Finding 查询 | 正式训练、候选选优、`best.pt` 登记或 QAT 复评等检查已登记失败，或某项检查通过并产生 Finding。 | 训练异常、选优失败、复评掉点分别路由到 `stages.s5_qat.training_failure`、`stages.s5_qat.best_selection`、`stages.s5_qat.metric_drop`。按故障核对学习率、batch、增强、observer 状态和逐轮曲线。项目提交 `dropout_probability_drift`、`fake_quant_nonfinite` 或 `topk_rank_instability` 时命中相应专题。YOLOv10s 后期退化和 TopK 排序抖动保留为未闭环案例。 |
| `s5.diagnose` | 当前失败需要归因时进入该子流程。事件标记 `needs_agent_analysis` 时执行 `analyze_failure`。当前检查失败且项目声明 `s5.diagnose` 能力时，可运行项目诊断入口。 | 归因就绪后用 `qat_flow_diagnose` 登记 `S5Diagnosis`。诊断保存该失败 CheckResult 的 `knowledge_refs` 和 `knowledge_route_event_id`，并提供适用的回退候选。 |

## 6. S6 最终导出、终检与 AXModel 转换

| 知识路由 | 触发条件 | 查验与记录 |
| --- | --- | --- |
| 入场查询与 `s6.knowledge_entry` | 进入 S6 时自动查询阶段建议。`s6.handoff_in` 通过后自动登记独立的入场知识 CheckResult。 | 查验 `best.pt`、冻结量化配置、最终 QuantONNX、输出 Contract、Pulsar2 配置与最终 AXModel 的绑定。生成配置时按当前 QuantONNX 核对节点名和 layer override。 |
| 失败与 Finding 查询 | 最终导出、输出 Contract、转换指标、结构终检、Pulsar2 配置或最终编译等检查已登记失败，或某项检查通过并产生 Finding。 | 训练分支或输出 Contract Finding 触发部署输出裁剪查验。`s6_reparameterization_not_fused` 回查部署图。`s6_pulsar2_config_invalid` 及编译 Finding 触发当前 ONNX 路径、哈希和特殊算子量化域的核对。生成配置与最终编译归 S6。 |
| `s6.knowledge_route` | Agent 按蓝图的 `when` 条件判断上述六项中是否存在当前有效的失败或 Finding，并据此显式调用汇总。 | MCP 汇总当前有效的来源。`data.sources` 保存源 CheckResult、原始路由结果与事件 ID，供判断问题来自最终导出、结构、配置还是编译。 |
| `analyze_failure` | 当前失败的路由事件标记 `needs_agent_analysis`。 | Agent 比较 S4 已验收的部署图与 S6 最终图，并依据失败证据判断重跑或回退归属。 |

## 7. S7 板端或仿真评测

| 知识路由 | 触发条件 | 查验与记录 |
| --- | --- | --- |
| 入场查询与 `s7.knowledge_route` | 进入 S7 时自动查询阶段建议。按蓝图，Agent 在 Handoff 入站后、选择评测模式前显式登记 `s7.knowledge_route`。 | 查验 S6 AXModel 的 SHA-256、设备、评测协议、输入预处理和输出映射。显式查询将默认查验项保存为独立 CheckResult。 |
| 失败与 Finding 查询 | 评测模式、板端结果或仿真结果等检查已登记失败，或某项检查通过并产生 Finding。 | 失败分别路由到模式选择、评测绑定或指标专题。精度差异先比较同一样本的 QuantONNX 与 AXModel 原始部署输出，再逐级核对 decode、NMS 和最终指标。性能差异核对 warmup、repeat、输入尺寸和 NPU mode。使用 S6 已交付的 AXModel 和 S2 登记的验证划分。 |
| `s7.diagnose` | 当前失败需要归因时进入该子流程。事件标记 `needs_agent_analysis` 时执行 `analyze_failure`。当前检查失败且项目声明 `s7.diagnose` 能力时，可运行项目诊断入口。 | 归因就绪后用 `qat_flow_diagnose` 登记 `S7Diagnosis`。诊断保存对应失败 CheckResult、知识引用、路由事件 ID，以及可用的 S3 PTQ 指标引用和回退候选。 |
