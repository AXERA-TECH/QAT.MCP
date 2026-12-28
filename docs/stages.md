# QAT.MCP S1–S7 子流程

各表按 `server/discover` 下发的 `qat-axera` Practice（0.24.0）注册顺序排列。诊断、补丁和重跑按表中的条件执行。S2–S7 的入口校验上游 Handoff 及证据是否仍然有效，各阶段出口校验本次适用的 Gate。Gate 通过后，MCP 将判定和 Handoff 写入工作区的 `flow/events.jsonl`。 [Practice 定义](../qat_mcp/practice/practice.yaml)

## S1 环境与工作区

| Subflow | 工作内容 |
| --- | --- |
| `s1.workspace_init` | 流程入口从项目配置取得项目、模型和源码路径。S1 是首个阶段，无上游 Handoff。缺少工作区时，根据源码状态创建隔离工作区，并登记工作区和源码状态。 |
| `s1.env_check` | 探测执行机的 GPU、驱动和 CUDA 兼容性，检查 QAT 与转换环境的依赖。依赖缺失或不兼容时按配置安装，默认由 uv 安装到工作区。Conda 使用配置的环境前缀。安装后复验环境并记录指纹。 |
| `s1.dataset_path_check` | 检查项目配置的数据集目录是否可读、可访问，登记检查结果。数据集路径和样本校验证据由 S2 登记。 |
| `s1.toolchain_check` | 校验本地 QAT.axera 源码及版本固定信息，查询 AXERA_QUANT_SPEC 的 GitHub HEAD 并记录与随包版本的差异。按本地固定版本验收，并检查 Pulsar2 和 AXNN 转换工具链。 |
| `s1.entrypoint_check` | 校验项目执行入口和清单。缺少必需入口时，用随包模板补齐后复检。 |
| `s1.failure_analysis` | 当前失败缺少匹配具体证据的知识时，由 Agent 结合 CheckResult 和相关日志定位原因。 |
| `s1.handoff_out` | 验证工作区、环境、数据集路径可读性、量化工具链、转换工具链和入口均通过。输出 S1 Handoff，交接源码状态、环境指纹、数据集路径检查、工具链和入口证据。 |

## S2 FP32 基线与模型验证

| Subflow | 工作内容 |
| --- | --- |
| `s2.handoff_in` | 接收 S1 Handoff，读取工作区和源码状态、环境指纹、工具链固定信息、入口清单及数据集路径检查结果，并校验交接证据。 |
| `s2.dataset_check` | 运行项目数据集检查，校验项目声明的数据集划分与样本，登记实际数据集路径、完整训练及验证划分的样本 ID 清单与验证协议。 |
| `s2.model_inspect` | 构建 FP32 模型并加载权重，检查模型变体、模块结构和连接约束。用样例输入执行 eager forward，核对 Contract 的输入输出数量、顺序、shape 和 dtype。 |
| `s2.baseline_eval` | 数据集和模型结构通过后，评估原始 FP32 模型，登记任何模型修改前的权重、指标和评估证据，供后续阶段引用。 |
| `s2.knowledge_scope` | 原生 FP32 基线通过后，默认执行知识路由和 RoPE 探查，记录结构信号、知识引用及量化范围建议。 |
| `s2.qat_scope_plan` | 根据默认范围和知识建议生成 QatScope 计划。无命中时使用默认范围，通常为全模型并排除已声明的前后处理。 |
| `s2.model_surgery` | 需要修改模型时，在隔离工作区准备、预览并签署导入补丁。对修改后的源码重跑结构检查、原 FP32 权重严格加载和输出等价性检查。 |
| `s2.qat_scope_freeze` | 结合当前模型结构校验并冻结量化范围，记录范围和规划来源。 |
| `s2.patch_baseline` | 补丁涉及语义变更时，单独登记修改后的 FP32 评估和人工确认，保留原生基线供比较。 |
| `s2.float_onnx_precheck` | 项目声明相应能力时，导出 opset 21 的 Float ONNX 并登记预检结果。允许在记录检查失败、导出失败或结果解析错误后跳过。 |
| `s2.failure_analysis` | 当前失败缺少匹配具体证据的知识时，由 Agent 结合模型、数据集和检查证据自行分析。 |
| `s2.handoff_out` | 验证 S1 交接、数据集、当前模型结构、原生 FP32 基线及冻结的 QatScope。存在模型补丁时校验严格加载和等价性，涉及语义变更时还校验经确认的补丁基线。已声明 Float ONNX 能力时，校验通过结果或允许跳过的记录。S2 Handoff 携带数据集与划分清单、FP32 基线、结构及范围证据。 |

## S3 PT2E 构图、量化配置与 PTQ

| Subflow | 工作内容 |
| --- | --- |
| `s3.handoff_check` | 执行 `s3.handoff_in` 检查。接收 S2 Handoff 中的数据集路径及校验证据、原生 FP32 指标及权重引用、模型结构与 Contract 证据、冻结的 QatScope。 |
| `s3.knowledge_entry` | 入场校验通过后，登记 PT2E 构图、对齐和 PTQ 的默认知识查验项。 |
| `s3.inspect` | 按能力诊断 BN、dropout、设备、observer、图追踪和可能阻碍 Q/DQ 插入的结构。先导入项目、构建模型、加载 FP32 权重并运行 eager forward，再执行 `export_for_training`、`prepare_qat_pt2e`，比较 eager、导出图和准备图的输出。 |
| `s3.knowledge_route` | 汇总 readiness、结构预检、图导入、图对齐、量化配置与 PTQ 的失败或 Finding，并关联源 CheckResult 和路由事件。缺少匹配具体证据的知识时由 Agent 自行分析。项目运行时源码修复使用 `framework_runtime`。PT2E 量化器和运行时配置修复的准备、预览及签署导入步骤分别带上 `scope=config` 和 `config_scope=pt2e_quantizer` 或 `runtime`。 |
| `s3.toolchain_patch` | Finding 指向 QAT.axera 工具链时，在工作区准备本地源码候选，核对修改与指纹，确认后登记工具链补丁。 |
| `s3.toolchain_revalidate` | 工具链补丁登记后，若原图导入证据已失效，使用新工具链重跑图导入，成功后重跑图对齐。后续重新校验量化配置和 PTQ。 |
| `s3.quant_ptq` | 图对齐后校验并冻结量化配置。PTQ 使用该配置和 PT2E 准备的图做校准，再转换并评估，登记 PTQ 指标、掉点及 warm start 所需证据，供后续阶段读取。 |
| `s3.handoff_out` | 验证 S2 交接、图导入、图对齐、冻结的量化配置及绑定同一配置的 PTQ 结果。指定的数值对齐 Finding 可按人工签署的例外处理。S3 Handoff 保留原生 FP32 和数据集证据，并附上量化配置及 PTQ 引用。 |

## S4 结构预检与 Smoke

| Subflow | 工作内容 |
| --- | --- |
| `s4.handoff_in` | 接收 S3 Handoff，取得 PT2E 构图与对齐证据、冻结的量化配置、PTQ 指标及权重引用，并沿交接链读取数据集路径和原生 FP32 基线。 |
| `s4.knowledge_entry` | 入场校验通过后，登记 QuantONNX 结构检查、Smoke 和试编译的默认知识查验项。 |
| `s4.deferred_findings` | 读取 S3 对应 Attempt 中延后到 S4 的 Finding，校验来源和有效性，登记候选修复归属及失效告警，供 S4 复查。 |
| `s4.export_precheck` | 使用 S3 冻结的量化配置导出预检 QuantONNX。登记部署图及结构检查结果，使用随包 AXERA_QUANT_SPEC 规则验收部署图。 |
| `s4.readiness` | 有预检结果且支持此能力时，诊断 QuantONNX 问题，包括失败的预检。MCP 默认诊断使用随包规范报告，项目可提供专用入口。 |
| `s4.knowledge_route` | 检查失败或发现 Finding 时，汇总与源证据关联的知识引用。缺少匹配具体证据的知识时由 Agent 自行分析。选定导出或配置修复后，准备、预览并签署导入补丁。 |
| `s4.smoke` | 结构预检通过后，使用同一量化配置执行短程 QAT，记录训练完成、有限 loss 和可加载的 Smoke checkpoint。 |
| `s4.recheck` | 用已登记的 Smoke checkpoint 和同一量化配置重新导出 QuantONNX，复检结构并登记实际试编译输入。 |
| `s4.pulsar2_preflight` | 使用结构复检通过的 QuantONNX 执行 Pulsar2 试编译，登记非空的试编译 AXModel 及其哈希。 |
| `s4.handoff_out` | 验证 S3 交接、预检结构、有限 loss 与可加载的 Smoke 权重、绑定该权重的结构复检，以及复检图的试编译证据和 AXModel。核对预检、Smoke 和复检绑定同一 S3 量化配置。S4 Handoff 交接这些结果并保留数据集、FP32 与 PTQ 引用。 |

## S5 正式 QAT

| Subflow | 工作内容 |
| --- | --- |
| `s5.handoff_in` | 接收 S4 Handoff 中的结构预检、Smoke checkpoint、复检及试编译证据。通过交接链取得数据集路径、原生 FP32 基线、S3 冻结的量化配置，以及 PTQ 指标、`warm_start` 和可用的 PTQ checkpoint 引用。 |
| `s5.knowledge_route` | 查询初始化权重、冻结配置、全量覆盖、候选选优和精度评估的内置知识。`s5.train_advice` 合并通用默认值、适用的知识建议和 Profile 显式值，登记配置、来源与冲突。 |
| `s5.formal_train` | 运行必需的正式 QAT，使用 S3 冻结量化配置，并按 PTQ 的 `warm_start` 选择 S3 PTQ 或 S2 FP32 初始化权重。入口引用 `{training_config}` 时传入 Job 的训练配置快照，并在 `s5.train_complete` 登记文件哈希。每轮覆盖完整训练集并记录实际样本。项目按原浮点训练的 epoch 或 step 保存频率产出 checkpoint 候选。 |
| `s5.select_best` | 项目支持时运行 `s5.best_selection` 检查。使用完整验证集为每个候选打分并记录实际样本，按项目声明的指标及优化方向确认最佳候选。同指标时，按候选记录的 epoch 或 step 优先选择训练进度较早的权重，两者齐备时先比 epoch 再比 step。`s5.best_checkpoint` 校验已登记 `best.pt` 与胜出候选的内容一致。 |
| `s5.evaluate` | 使用已登记的 `best.pt` 和同一份 S3 量化配置在完整验证集上运行 QAT 评估，记录样本覆盖、指标与产物绑定。 |
| `s5.diagnose` | 汇总正式训练、权重或精度失败的证据和对应知识引用。缺少匹配具体证据的知识时由 Agent 自行分析，归因就绪后调用 `qat_flow_diagnose` 登记 S5Diagnosis 和候选回退路径。 |
| `s5.handoff_out` | 验证 S4 交接、使用规定初始化权重与冻结配置完成正式训练、每轮训练与每次候选选优的样本覆盖、`best.pt` 与获胜候选哈希一致，以及 QAT 评估绑定该 `best.pt` 和同一配置并覆盖完整验证集。S5 Handoff 交接此 `best.pt` 的路径、哈希与 CheckResult 引用，评估指标可沿证据链取得。 |

## S6 导出、终检与最终 AXModel 转换

| Subflow | 工作内容 |
| --- | --- |
| `s6.handoff_in` | 接收 S5 Handoff 中已验证的 `best.pt`、正式训练与 QAT 评估证据，沿交接链读取 S3 冻结量化配置、PTQ 结果、数据集路径、原生 FP32 基线及模型 Contract。 |
| `s6.knowledge_entry` | 入场校验通过后，登记最终导出、终检和编译的默认知识查验项。 |
| `s6.export` | 使用 S5 的 `best.pt` 和 S3 冻结量化配置导出最终 QuantONNX，按 AXERA 量化规范验证部署图，登记产物及其输入绑定。 |
| `s6.final_checks` | 对同一最终 QuantONNX 校验输出 Contract、执行转换前的 `convert` 指标评估并完成结构终检。 |
| `s6.compile` | 为通过终检的 QuantONNX 生成并校验 Pulsar2 配置。绑定同一 ONNX 和配置执行最终编译，校验并登记非空 AXModel、文件路径、SHA-256 和转换证据。 |
| `s6.knowledge_route` | 当前检查失败或产生 Finding 时，按源证据查询知识。缺少匹配具体证据的知识时由 Agent 分析失败并判断修复或回退归属。 |
| `s6.handoff_out` | 验证 S5 交接、绑定 `best.pt` 和冻结配置的最终导出、输出 Contract、转换指标、结构终检、Pulsar2 配置和最终编译记录。核对最终 AXModel 及哈希与上游 ONNX、配置的绑定。S6 Handoff 与核心交付报告引用同一已登记 AXModel，交付状态为 `core_delivered`。 |

## S7 板端或仿真评测

| Subflow | 工作内容 |
| --- | --- |
| `s7.handoff_in` | 接收 S6 Handoff，读取已登记的最终 AXModel 路径和 SHA-256、最终 QuantONNX、Pulsar2 配置及编译证据，取得核心交付报告。沿交接链读取数据集、FP32、PTQ 与 QAT 评估证据。 |
| `s7.knowledge_route` | 查询板端或仿真的默认知识查验项。出现检查失败或 Finding 时，可回查与相应证据关联的知识引用。 |
| `s7.select_eval_mode` | 根据 Profile 的 `auto`、`board` 或 `simulation` 设置确定评测模式。自动模式优先板端，板端不可用时检查仿真能力。 |
| `s7.board_measure` | 选定板端时，登记外部测量的指标、设备、协议和证据文件。校验证据文件的哈希，确认被测模型的 SHA-256 与 S6 最终 AXModel 一致，核对 S2 完整验证集的样本覆盖与协议，并按 Profile 阈值判定。 |
| `s7.sim_measure` | 选定仿真时，用 AXNN 评测同一 S6 AXModel，登记仿真指标和产物绑定，核对 S2 完整验证集的样本覆盖与协议，并按 Profile 阈值判定。 |
| `s7.diagnose` | 针对评测阻塞或失败汇总证据与知识引用。缺少匹配具体证据的知识时由 Agent 自行分析，归因就绪后调用 `qat_flow_diagnose` 登记 S7Diagnosis 和候选回退路径。 |
| `s7.final_report` | 验证 S6 交接、所选模式及对应板端或仿真结果，核对评测绑定同一最终 AXModel、完整覆盖 S2 验证集、指标为有限数值并达到 Profile 阈值。通过后写入最终 Handoff 和 S7Report，记录 `board_verified` 或 `sim_verified`。报告引用 FP32 与 QAT 指标，评估协议一致时计算同名指标差值。Gate 通过前保持 `core_delivered`，评测视图记录 `not_run`、`blocked` 或 `failed`。 |
