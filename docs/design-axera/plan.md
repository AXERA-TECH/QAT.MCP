# AXERA QAT MCP 全量实现计划

状态为实施中。首批 stdio、workspace、Job 与证据 Gate 位于 `mcp-axera/`。默认通过通用 AXERA Adapter 接入项目，DEIMv2 的验证属于样例记录，项目经验后续纳入知识路由。小模型联调优先使用 `project/test.resNet` 与 `project/cifar-10-batches-py`。 [设计索引](README.md) · [安装和进度](../../README.md)

## 实施进度

| 范围 | 已验证 | 待验收 |
|---|---|---|
| S4 子流程 | 显式发布入场知识、延迟 Finding、预检、失败诊断、Smoke、复检、试编译和交接。结构预检与复检内置 AXERA_QUANT_SPEC，readiness 复用违规报告，试编译绑定已验证部署图。 | 通用补丁应用与 FindingStore 状态流转。 |
| S3 子流程 | 发布入场查验知识、失败诊断、图检查、QAT.axera 本地补丁登记与复验、量化配置与 PTQ、交接输出。工具链变更绑定前后指纹并使旧 S3 证据失效。 | 通用框架补丁、Finding 收件和跨运行的影响范围跟踪。 |
| 跨阶段回流 | Agent 可按当前证据预览和调用已发布的转移。Handoff 失效时可回到首个失效交接的生产阶段，保留此前有效的 Handoff。S1 环境指纹、S2 Contract 摘要和明确的 Job 环境异常已接入回流。需要人工确认的路径验证受信签名。 | 按 PatchBundle 选择性回滚、在同一 workspace 重建已失效的 pre-patch FP32 基线。 |
| 交付绑定与 S7 | S5 选择已登记的 PTQ 或 FP32 初始化权重，S6 强制绑定 best 权重、最终 ONNX 和编译配置，S7 板端及仿真绑定同一份 S6 AXModel。 | 真实项目及板端联验。 |
| 人工门禁与 PatchRecipe | Confirm、force、waive 绑定当前 Attempt 和证据。已注册的 diff 可生成计划、签名应用并回滚最新 PatchBundle。 | 多补丁的选择性撤销、FindingStore 状态联动。 |
| 大产物校验 | 单次 MCP 调用复用稳定文件的 SHA-256，Job 独立校验输入。 | 大模型实际耗时测量。 |
| 源码修复与 Job 隔离 | S2–S4 通过签名登记源码改动，保存前后源码快照并重启当前阶段的验收。S2 保留原生 FP32 基线。Job 默认从自身目录执行，关闭 workspace 后可启动新一轮。 | 规则驱动的 Patch 计划、应用与回滚。 |
| 知识路由 | v2 Markdown frontmatter、结构与模型族、项目及阶段分层、项目扩展、规则和 Finding 引用校验、结构证据驱动的 RoPE 探查、MCP 搜索与资源、路由事件与重启恢复。已提供项目知识包编写模板与 S4/S6 requant 条目。S5 训练建议采用 Profile 显式配置优先。S1–S7 蓝图发布失败路由缺少具体证据命中时的 Agent 自查步骤。 | 继续迁移 v2 第 10 节中的经验条目，补充知识快照，接入独立 Finding 历史与晋升提示。 |
| M0 | stdio discover、隔离 workspace、Job 轮询与取消、Host 重启后取回结果、事件重建、证据变更阻断 Gate。无首个提交的 Git 仓库可用 copy 隔离，保留 staged diff 和 untracked 清单。`advance` 可补跑缺失的同步内置断言，旧 seq 会阻断写入，业务 Job 仍由调用方显式启动。 | 人工签署、完整回流及故障窗口验收。 |
| M1 / 通用接入 | 默认 Adapter 支持类型化操作结果、必需产物登记、按 Checkpoint 依赖链引用产物和 SHA-256 校验。S1 支持固定入口模板、依赖导入与 GPU 运算检查，以及独立的 AXNN 解释器和 Pulsar2 版本检查。官方 AXNN 9.0 的 uv 启动器正文 pin 已验证可跨安装前缀。`qat_resolve_config` 和 float ONNX 条件门禁已通过 stdio 验证。 | PT2E/PTQ 证据专用校验。 |
| 样例 / ResNet18 S1–S3 | 使用正式 `qat-axera` Practice、默认 Adapter 和隔离 workspace，S1–S3 Gate 全部通过。CIFAR-10 全量 10,000 张测试图的 FP32 Top-1 为 94.74%、Top-5 为 99.53%。FP32 权重严格加载，eager 输出 FP32 `[1, 10]`。使用 256 张训练图校准，PTQ Top-1 为 94.66%、Top-5 为 99.52%，verdict 为 `acceptable`，并验证 PTQ 观察器可迁移至 QAT 图。 | S3 量化经验后续纳入知识路由。 |
| 样例 / ResNet18 S4–S7 | AXERA 结构、ORT、smoke 与重导出复检通过。使用本次运行单独配置的编译环境完成试编译和最终 AX650 编译。正式 QAT 全量 Top-1 94.70%，最终 QuantONNX 全量 ORT Top-1 94.72%。S7 仿真使用最终 AXModel，与同批 128 张图的 QuantONNX Top-1 预测 100% 一致。 | 板端实测待执行。 |
| 样例 / DEIMv2 S2 | 独立 S2 stdio 验证流程通过。实际 checkpoint 严格加载，三个关键模块和五个部署输出与契约一致。COCO train2017 118,287 张、val2017 5,000 张通过校验。val2017 全量 FP32 mAP50-95 为 42.9841，默认 QatScope 已冻结。 | float ONNX 数值复核为 `review_required`，训练与推理 Torch/ORT cosine 分别约 0.8310、0.9984。 |
| 样例 / DEIMv2 S3 | 独立 stdio 验证通过 graph import、训练图 PT2E 对齐（1,905 个节点）与量化配置检查。128 张 train2017 校准后的全量 PTQ mAP50-95 为 42.4881，比 FP32 低 0.4961 点，verdict 为 `acceptable`。 | 部署图准备路径另有 concat 注解异常。 |
| 样例 / DEIMv2 S4 | PTQ checkpoint 重建、ONNX 导出、ORT 参考图加载、五输出契约及 BN=0 通过。独立 smoke 训练完成 1 epoch、2 steps，loss 有限且 `qat_best.pt` 可读取。 | 该样例的 Pulsar2 输入图有 requant 及 AXERA 规范问题。重建 smoke 训练图即使严格加载权重，graph hash 也可能与训练时记录不一致。 |
| M2 后续 / M3–M4 / P1–P2 | 已有阶段定义和实现计划。 | 正式 QAT、最终 AXModel、评测及各分期扩展。 |

ResNet18 正式流程使用 A100、驱动 535.274.02、PyTorch 2.6.0+cu118 和 CPython 3.13.16。FP32、PTQ、QAT、QuantONNX、AXModel 和仿真结果由 MCP 按 Job 登记。

## 1. 交付范围

| 分期 | 交付内容 | 验收出口 |
|---|---|---|
| P0 | 可安装的 Python 产品包、stdio MCP、一个真实 AXERA Adapter、一套静态 `qat-axera` Practice、S1–S7、Job、证据、人工签署、恢复和交付报告 | L1、L2 通过。对真实 AXERA 项目完成 L3 验收，按实际结果记录 `core_delivered` 或 `sim_verified`。具备板卡时完成 L4，单独记录 `board_verified`。 |
| P1 | Streamable HTTP、MRTR、Prompts 与知识快照、规则生命周期与内容寻址、依赖指纹、完整恢复与幂等、第二个真实模型和更完整的 S7 性能评测 | 同一套业务契约经 stdio 和 HTTP 验证。第二个模型走通 S1–S7。切换规则版本、重放请求和重启均可从证据追溯。 |
| P2 | 远程执行与多机接管、鉴权与授权、多板卡批量评测、MCP Tasks 扩展 | 跨主机恢复、授权隔离、板卡结果聚合和 Tasks 互操作通过，交付结果可追溯到独立 run。 |

每个 MCP 运行绑定一个 Project 和一个 ModelSpec，在隔离 workspace 中执行。Agent 从 `server/discover` 取得流程并显式启动业务动作，MCP 以 Checkpoint、Gate 和 Handoff 校验推进。AXERA 规则和工具链调用由 Adapter 与 Practice 承担。开发和验收以 `docs/design-axera` 为准，协议和 SDK 行为按 MCP 规范核对。具体项目、模型和 CLI/API 用于验证接入，样例经验进入知识路由。`demo-*` 排除在实现与验收依据之外。 [定位](01-positioning.md) · [架构](02-architecture.md) · [分期](08-roadmap.md)

## 2. 实现前核对和决策

每项只阻塞依赖该契约的任务。核对结果记录已验证的版本、运行命令、最小样例、返回形态和具体差异。

| 事项 | 要完成的工作 | 依赖方 |
|---|---|---|
| MCP SDK 与 Host | 按官方规范和实际 Host 验证 `2026-07-28` 的 discover、工具和资源结构、`resultType`、`ttlMs` / `cacheScope`。实测完整 blueprint 和 resource 回退。锁定 SDK 及版本，记录所需的公开扩展点和客户端能力差异。 | M0 协议入口、P1 HTTP/MRTR、P2 Tasks |
| 首个真实项目和工具链 | 确定项目/commit、模型 variant、原始 FP32 checkpoint、数据集与校准 split、目标芯片、GPU、板卡与仿真环境。只读核对项目真实 CLI/API，记录 QAT.axera、AXERA_QUANT_SPEC、Torch/PT2E、ONNX、ORT、Pulsar2、AXNN 的 pin、输入输出和最小可运行调用。将模型路径和阈值放进 Project/Profile。 | M1–M3、L3/L4 |
| 源码状态和编辑收编 | 统一 workspace 模式、脏文件与未跟踪文件快照、symlink、入口 manifest 和 digest 排除规则。确认显式 `qat_patch_import` 与自动收编的取舍，以及 `in_place` 兼容入口的适用条件。建议 P0 先显式导入，便于准确保存 pre/post state 和 scope。 | M0 Workspace、M1 Patch、证据失效 |
| 人类签署 | 明确 P0 受信 CLI/通道身份、请求与证据绑定、token/nonce 有效期和一次性消耗。建议 stdio 返回结构化待签请求，经受信通道完成签署，P1 再接入 MRTR。验收包含伪造 signer、重复 nonce、证据更新后复用签名。 | M0 签署基础、M1–M3 路由 |
| Gate 与回流冲突 | 核对 S5 的 `t_s5_scope_to_s2` 与人工路由契约。建议将 QatScope 掉点作为诊断线索，走 `s5.diagnose` → 带 `diagnosis_id` 的人工确认 → S2。单独明确环境不可用、环境指纹漂移的全局回 S1 规则。核对 S3 `graph_alignment` 可 force 与 PTQ 前置条件的兼容性，确保采用例外时仍有真实通过的 quant config 和 PTQ 证据。统一 `skip`、`waive`、`force`、证据缺失及阶段重入的语义。 | M0 Gate/Transition、M1 S2/S3、M2 S5 |
| S2 结构和补丁回归 | 指定目标模型的部署入口、张量映射、关键模块约束、CPU/CUDA 适用范围和容差。将 `s2.model_structure`、strict load、等价性和条件性 patch baseline 写入可执行定义，明确各自 Gate 条件及证据失效范围。 | M1 S2、S3 Handoff 校验 |
| 领域规则、PTQ 和评测 | 列出 P0 静态规则及来源，确定 Finding code 对应的 producer、scope 与 repair_target。冻结校准样本量、固定列表或 seed、与评估集隔离、归因粒度、warm start 条件和独立 PTQ ONNX 的要求。确定 S4 smoke 初始化、S7 仿真指标及 S7 各模式的评测协议。 | M1 PTQ、M2–M3、L3/L4 |
| 知识能力分期 | P0 交付内置知识包、默认结构路由和搜索；P1 补充知识快照和 Prompt。知识只提供建议，Gate 读取 CheckResult 和证据。 | M1 QatScope、P1 知识快照 |

契约定稿前保留上述建议的待决状态。同步更新阶段 ID 及旧 ID 兼容映射、工具参数、Finding 注册表和验收样例，覆盖本表中影响到的接口。 [阶段定义](03-stages.md) · [PTQ 契约](04-ptq.md) · [MCP 接口](06-mcp.md) · [待决事项](08-roadmap.md#6-待解决问题)

## 3. 代码与数据落点

以下包、配置和测试路径相对于独立产品目录 `mcp-axera/`。

| 路径 | 交付内容 |
|---|---|
| `pyproject.toml`、`qat_mcp/server.py`、`qat_mcp/service.py` | Python 3.11+ 产品包。MCP 工具与资源由 `server.py` 通过 stdio 暴露，包括 `qat_knowledge_search` 和 `qat://knowledge/{id}`。`service.py` 装配配置、流程和业务调用。 |
| `qat_mcp/core/` | 类型化领域对象、文件存储、Workspace、Job、Artifact、Evidence、Patch、Finding、报告、审计和路径策略。模型运行环境由外部工具链与 Project pin 提供。 |
| `qat_mcp/sfc/` | Practice 加载和校验、Action/Checkpoint 调度绑定、Attempt、Gate、Handoff、Transition、事件与 Flow 投影。状态判定可用 fake Practice 单测。 |
| `qat_mcp/sfc/knowledge.py` | `KnowledgeRouter`。按阶段、模型、结构标签和 Finding 匹配知识，给 S2 QatScope、S5 训练和 S7 诊断提供建议，并将引用写入 `FlowContext.knowledge_refs`。Gate 继续依据 CheckResult 和证据判定。 |
| `qat_mcp/adapters/` | Adapter 接口和 AXERA 实现。实现 `describe`、能力与操作 schema、`plan_train/eval/export/test/convert`、结果解析和产物收集。按能力挂接 evaluator、结构规则、Pulsar2 配置和 PatchBinding。 |
| `qat_mcp/practice/` | `practice.yaml` 定义阶段、Checkpoint、Gate 和转移，同级目录包含 `finding-codes.yaml`、`training-config.yaml` 和 `templates/`。运行时由已校验的定义生成 discover blueprint。 |
| `qat_mcp/practice/knowledge/` | v2 的结构、模型族和项目层，及 AXERA 的 `stages/<stage-id>/` 层，包含 Markdown frontmatter、包索引和标签。P1 增加知识快照。 |
| `qat_mcp/adapters/vendor/` | 随包提供的 QAT.axera utilities、AXERA_QUANT_SPEC 验证器及规则。清单记录上游提交和文件 SHA-256，S1 默认校验母版。 |
| `tests/` | 单元、契约、集成与 E2E，按 L1–L4 组织执行环境。Fixture 含 manifest，真实大文件通过配置定位。 |

状态默认保存在源码相邻的 `<项目目录名>-qat`，可通过 `state_dir` 指定其他源码外路径。新 workspace 使用布局版本 2，将源码及入口清单、flow journal、attempt 证据、Job 输出和源码状态分别落盘。旧布局按原路径读取。独立产物索引、PatchBundle 和报告存储继续按里程碑实现。 [运行时布局](02-architecture.md#4-workspace) · [领域对象](05-domain.md)

## 4. P0 实现顺序

```mermaid
flowchart LR
    A["协议、工具链和契约核对"] --> B["M0 产品骨架与 SFC/Job/证据"]
    B --> C["M1 S1–S3 / workspace、FP32、PTQ"]
    C --> D["M2 S4–S6 / 结构、训练、最终 AXModel"]
    D --> E["M3 S7 / 仿真、板端与报告"]
    E --> F["M4 端到端恢复和发布验收"]
```

M0 起落盘 Attempt、EvidenceRef 和 GateVerdict。M1–M3 在每个真实阶段接入证据、确认与失败回流。M4 验证完整链路上的恢复和审计。

### M0 产品骨架与最小流程

- [ ] 建立安装及 stdio 启动入口，加载 Project/ModelSpec/Profile 和静态 Practice。对重复 ID、无效引用、未知 runner/tool、无效条件、阶段与回流规则冲突给出可操作的配置错误。
- [ ] 实现类型化 CheckResult、Attempt、EvidenceRef、GateVerdict、HandoffEnvelope、Decision 等领域对象和序列化。定义 SHA-256 的规范化输入及版本。创建进程与文件锁，明确 event seq 的写入顺序、投影重建和截断尾部的审计行为。
- [ ] 实现 Checkpoint/runner 注册、条件 Gate、合法状态转移、重试、新 Attempt、证据新鲜度和依赖失效。Gate 时复算证据 hash，区分 `pass`、`fail` 与 `undetermined`。校验 Handoff 的 hash、来源阶段、输入产物和指纹。保留历史证据。
- [ ] 实现 Workspace 创建/列表/关闭。处理 clean worktree、dirty copy/snapshot、非 Git copy，保留 dirty diff 和 pre-patch 源状态。校验允许的路径、symlink 实际目标、排除项和入口 manifest。QAT 执行动作缺 workspace 时自动建立，创建后仍校验当前阶段的前置条件。
- [ ] 实现 Job 的完整状态机、argv/环境构建、队列、项目/GPU 限额、独立进程组、分页日志、产物登记及取消。由独立执行端落盘退出码和结果，以便 Host 退出后查询。按 PID 和 starttime 识别进程，重启时接回活 Job、补登记已完成 Job、标记丢失 Job。
- [ ] 实现证据和审计入口、路径白名单、日志脱敏、确认请求与受信 signer。区分普通确认、语义签署、force 和 waive。签署绑定 workspace、Attempt、动作、规则版本及证据摘要。记录人工例外与原失败结论。waive 后由正常 Gate 流程决定推进。
- [ ] 用 fake Practice 打通 `server/discover` → 创建 workspace → 启动 Job → 查状态/日志 → 运行 Checkpoint → `qat_flow_advance` → 读取 Handoff。统一 `ok` / `flow` / `data` 与错误外壳，区分工具执行错误和检查结果失败。实现 `based_on_seq` 的并发校验。

**验收出口**

标准 Host 可发现并驱动最小流程。无业务证据时 `advance` 报告缺项，且 Job 数量不变。删除投影后可从事件重建。真实测试子进程能跨 Host 退出运行，状态、结果与取消可验证，原仓库内容保持完整。

### M1 AXERA Adapter 与 S1–S3

- [ ] 接入首个真实项目，冻结操作 schema 与 entrypoint roles。通过 Adapter 生成 argv、cwd、env keys、超时及预期输出，解析退出状态、指标和产物。注册真实 evaluator，保留原始结果与日志引用。
- [ ] **S1 环境与工作区**。`server/discover` 和 Practice 资源已提供七个有序子流程。先建 workspace，再由 `s1.env_probe` 检查目标机，`s1.env_deps` 给出依赖检查和 CUDA 构建来源，由 Agent 按结果安装。检查数据集路径、QAT.axera、Pulsar2 和项目入口。由固定模板补齐缺失的 eval、数据集校验、float ONNX opset 21 等入口，更新 manifest/hash。尚需完整实现 S1Handoff 专用字段及环境指纹失效传播。 [S1 依赖与安装](03-stages.md#35-axera-依赖与安装)
- [ ] **S2 FP32 模型与基线**。Blueprint 已发布命名子流程。数据和结构检查通过后执行全量 FP32 基线。已增加 advisory QatScope 规划，以及 float ONNX opset 21 导出报错后的证据登记与跳过。补丁后的前后证据绑定、回归门禁及 S2Handoff 专用字段仍待接入。
- [ ] **S2–S4 源码修复**。实现 Patch plan、apply、import、revert。验证 stage/scope、pre_state、路径、差异和 digest。Finding 记录修复目标、证据、状态和决定。语义补丁在 S2 应用或收编，以实际 pre-patch source state 为参照进行结构复检、严格加载、CPU/CUDA 等价性和适用的 patch baseline。框架补丁在 S3 应用，导出和配置补丁在 S4 应用。按 scope 使受影响结果失效。
- [ ] **S3 PT2E 与量化配置**。校验 S2Handoff，执行 Torch readiness 和模型量化图风险诊断，完成 eager 导入、`export_for_training`、`prepare_qat_pt2e` 和对齐。生成/解析 quant config，校验位宽、observer、scope、节点映射及 dry-run，冻结 config hash。将发现的源码语义问题通过 Finding 交回 S2。
- [ ] **S3 PTQ**。生成可复现的校准 manifest 并验证与评估集隔离。执行真实校准、转换和同口径评估，保存 checkpoint、指标、FP32 参考和 drop。根据 Profile 和产物可加载性判定 `acceptable` / `qat_required` / `failed` 与 warm start，记录归因和 EvidenceRef。PTQ/配置失败阻断 S3，S3Handoff 携带 PTQResult。

**验收出口**

真实模型从隔离 S1 工作区运行到 S3 PTQ，持有可复核的结构证据、FP32 基线和 PTQ 证据。用错误变体、补丁改动、校准集重叠、量化配置变化演示失败与精准失效。

### M2 S4–S6 与最终 AXModel

- [ ] **S4 结构、smoke 和试编译**。从通过校验的 S3 状态导出 precheck QuantONNX。运行 checker、ORT、BN/requant、QDQ 覆盖、输出契约等规则，对失败项记录 Finding 与证据。通过后运行 smoke 并确认 loss finite、checkpoint 可用。重导出并运行 `s4.structure_recheck`，把通过的 ONNX 引用及 SHA-256 交给 `qat_convert(purpose=preflight)` 执行 Pulsar2 试编译。S4Handoff 保留结构、试编译、smoke 和 PTQ 引用。
- [ ] **S5 正式 QAT**。校验 S4Handoff 的 PTQResult 与配置，按 warm start 选择 PTQ 或 FP32 checkpoint，记录来源与原因。即使 PTQ 可接受也执行正式训练。核验 epoch、loss 和候选 checkpoint，按 Profile 的 metric 与 tie-break 选择 best，完成同 FP32 口径的评估。落盘 S5BestSelection、训练配置与 S5Handoff。失败时生成 S5Diagnosis，按已定稿的路由规则处置。
- [ ] **S6 最终导出和终检**。从 S5 best 导出 QuantONNX，验证输出顺序、名称、dtype 和无训练分支，执行 convert 模式评估与结构终检。基于同一份最终 ONNX 生成并校验 `s6.pulsar2_config`，实际转换时核对配置和 ONNX hash。登记最终 AXModel、编译器版本、日志及 SHA-256，输出 S6Handoff。进入 S7 时投影为 `core_delivered`。

**验收出口**

真实项目完成 S1–S6，最终 AXModel 可以从 S6Handoff 回溯至 S5 best、最终 ONNX 与 Pulsar2 配置。验证 S4 与 S6 各自消费对应的 ONNX，配置或产物被替换时无法通过 Gate。

### M3 S7 评测、报告与完整 MCP 工具面

- [ ] **S7 评测**。实现 `auto` / `board` / `simulation` 模式选择与原因记录。板端以 `qat_checkpoint_record` 登记外部结果，仿真以 `qat_convert(purpose=simulate)` 执行。两条路径均绑定 S6 的 AXModel hash，校验设备、输入输出和评测协议、指标与容差。评测缺失时保持可解释的阻塞状态。
- [ ] **诊断与交付状态**。S7Diagnosis 直接引用 S3 PTQ 及 S2、S5、S6 指标，生成带证据的候选路由。带匹配的 diagnosis_id 和人工确认才允许执行相应人工路由。完成 CoreDeliveryReport、S7Report、S7Diagnosis 的存储和读取。S1–S6 完成、S7 未完成/blocked/failed 时返回 `core_delivered` 和 CoreDeliveryReport。S7 Gate 通过后生成对应仿真或板端报告。
- [ ] **Flow**。补齐 status、advance、retry、route、confirm、force、waive、run_subflow、history。验证 dry-run、旧 seq、失败诊断与重入，`allowed_actions` 按当前缺项、确认要求、工具注册和排序契约实时生成。
- [ ] **Action / Observation**。补齐 workspace/entrypoint、train/eval/export/test/convert、checkpoint、patch、Finding/artifact 登记、Job 状态/日志/取消、项目/profile/配置发现及各列表查询与报告。验证分页排序、错误码、stage/purpose 参数约束与 `wait` 上限。对长任务返回 `job_id`。
- [ ] **Resources / 只读模式**。提供 Practice、单 Stage、转移、Flow、Checkpoint、Job、Artifact 与交付报告资源。discover 回退指向同一份流程定义。只读模式注册只读调用，`record=false` 路径校验 evaluator 的真实副作用。只读 `allowed_actions` 与注册能力一致。按定稿分期交付 Prompt。

**验收出口**

Host 按 discover 蓝图完成全流程，P0 工具、资源和错误契约覆盖。用同一 AXModel 验证正确 hash、错误 hash、无评测能力及仿真/板端区分。L2 可完整重跑，真实结果按 L3/L4 分级记录。

### M4 恢复验证与 P0 发布

- [ ] 注入崩溃窗口，覆盖 Job 启动中、进程退出但未写事件、事件已写但投影未更新、Gate 写入与 Handoff 交接、已签但未消费、patch/导出部分完成。验证同一 workspace 恢复后事件 seq 连续、状态可重建，补写事件与异常都有审计。
- [ ] 运行路径/链接逃逸、并发 workspace/Job/patch、进程组取消、日志与错误脱敏、只读模式及证据篡改回归。检查签署失败、掉点、force、waive、回流和重试在报告中的显示。
- [ ] 从新环境安装产品并连接真实 Host，完成 L1–L3。按可用的板卡完成 L4。交付安装与启动配置、Project/Profile 示例、正常交付、失败诊断和恢复步骤。验收附件能定位到真实日志、命令、版本与产物。

验收记录同时列出已验证的交付状态和仍待验证的运行模式。P0 版本的工具、目录和配置与发布说明可以对应到验收时的 commit。

## 5. P1 扩展

1. **HTTP、MRTR 与环境操作**。基于 M3 MCP 契约加入 Streamable HTTP 和无状态 `server/discover`，验证资源缓存、支持的订阅能力、断线恢复和 Host 互操作。用 MRTR 承载待签输入，接入受信身份与审计。按 S1 设计加入声明式依赖安装入口，记录安装结果并更新环境指纹。
2. **规则与依赖版本**。基于已锁定的静态规则实现 `rule.*` 注册、验证、审批、启用、回滚与内容寻址 `rule_set_version`。把有效规则快照、工作区及模型、数据、工具链和配置的 `deps_fingerprint` 绑定到 CheckResult、Gate 和 Handoff。运行时按 Attempt 复现历史规则。
3. **完整恢复与幂等**。增强事件哈希链、迁移与修复流程，校验事件链、结果文件、产物和失效传播。实现 `idempotency_key` 记录及重放，覆盖请求重复、冲突参数、进程死亡和并发重启。相同请求返回原结果，同 key 异参返回明确冲突。
4. **Prompts 与知识快照**。在现有知识路由和搜索基础上保存可复现的版本快照，并接入独立 Finding。Prompt 引用当前 Practice 的工具、阶段和门禁。回归无匹配知识时的默认 QatScope，以及同一证据在不同知识版本下 Gate 结论一致。
5. **第二模型与性能**。按相同入口接入第二个 AXERA 模型/Adapter，全链路验证领域差异。完善 S7 指标和测量协议，按 Profile 记录 warmup、repeat、延迟分布和环境，比较同口径的实测结果。

**验收出口**

stdio、HTTP/MRTR 通过端到端契约。重启、规则变更和幂等重放均可复核。第二个模型完成真实工具链验收。 [P1 范围](08-roadmap.md#3-p1)

## 6. P2 扩展

1. **鉴权与授权**。在远程接口接入真实身份，授权范围包含项目、workspace、操作、受信 signer 和产物访问。验证拒绝跨范围的读写、取消、签署和 Job 接管，并保留主体审计。
2. **远程执行与接管**。为 Job 记录执行主机、环境、资源和所有权，支持远程日志、取消与故障接管。同步源码/输入及产物 manifest，核对 SHA-256。模拟执行端断连、重复完成和接管，校验副作用与事件一致。
3. **多板卡批量**。同一份最终 AXModel 分发到独立评测执行单元，分别记录板卡型号、NPU mode、驱动和协议，汇总通过、失败及缺失测量。聚合报告保留每条评测证据和 AXModel hash，兼容单板结果读取。
4. **MCP Tasks**。根据实际规范与 Host 能力将 Tasks 创建、状态、结果、取消和 TTL 映射到同一 Job 生命周期，验证 Tasks 客户端和 `job_id` 轮询客户端看到同一终态。
5. **多 Practice 需求评估**。路线图将多 Practice 并行列为有需求时再启用的工作。若纳入 P2，先确认跨 Practice 的状态和版本隔离，再增加独立 run 的并行验收场景。

**验收出口**

跨主机任务故障恢复和权限隔离可复现。真实多板结果可复核。Tasks 与现有 Job 工具保持一致。 [P2 范围](08-roadmap.md#4-p2)

## 7. 验收与完成定义

| 级别 | 执行环境 | 验收重点 |
|---|---|---|
| L1 | 常规开发机/CI | schema、依赖方向、Practice 校验、stage/purpose 参数、状态机、数字比较、证据和签署、路径安全、恢复。新工具具备类型输入/输出与契约测试。 |
| L2 | 可复现的小模型或 fake Adapter | 通过真实 MCP Host 调用链跑 S1–S7。覆盖 PTQ 两种通过 verdict、warm start/FP32、单阶段重试、S5/S7 人工回流、S2 结构变化、进程恢复、交付三类状态的适用分支。模拟结果标注执行来源。 |
| L3 | 真实 AXERA 工具链与模型 | 运行 S1–S6，核对实际生成的最终 AXModel，执行可用的 S7 仿真并记录结果。保存工具链版本、GPU 环境、真实数据、评估协议、PTQ/QAT/convert 指标、仿真结果及各产物 hash。 |
| L4 | 真实 AXERA 板卡 | 以 S6 最终 AXModel 完成真实 S7 评测，保存板卡型号、NPU mode、驱动、输入尺寸、warmup/repeat、精度/性能及绑定 hash。按可用设备记录实测或阻塞。 |

每个里程碑提交验收记录，包含代码 commit、Practice 版本、Profile 和规则、workspace/Attempt 标记、环境与源状态、测试命令、日志和产物 SHA-256，以及失败、阻塞、例外与恢复记录。阶段出口有 CheckResult、GateVerdict、Handoff 和可重建的事件。交付结论按 L1–L4 的实际证据签署。S1–S6 已完成且 S7 未通过时，记录 `core_delivered` 和 S7 实际状态。 [验收规范](07-verification.md)
