# 08 路线图、迁移与风险

- 状态：Draft v0.2
- 上级文档：[README.md](README.md)
- 相关：[01-positioning.md](01-positioning.md)、[03-stages.md](03-stages.md)

## 1. 分期总览

| 阶段 | 目标 | 不做 |
|---|---|---|
| P0 | S1–S7 核心链路、PTQ、证据、Job、恢复、人工确认 | 动态规则、图谱、完整哈希链、幂等重放、HTTP、多 Practice |
| P1 | HTTP/MRTR、Prompt/知识快照、`rule.*`、图谱、完整 reconcile | 多租户、计费、集群调度 |
| P2 | 远程多机、鉴权、多板卡批量、Tasks 扩展 | — |

## 2. P0

### 2.1 流程

```text
S1 环境与工作区
S2 FP32 模型结构检查、基线、QatScope、补丁回归验证
S3 构图、量化配置、PTQ
S4 结构、smoke、recheck、preflight
S5 正式 QAT
S6 final export、convert、结构、配置、最终 AXModel
S7 仿真/板端评测
```

### 2.2 运行时

- workspace 创建/复用/关闭；
- dirty 检查；
- digest；
- Job 独立进程组；
- 状态/日志/取消；
- Attempt；
- EvidenceRef / GateVerdict；
- Decision / TransitionRule / manual route；
- ReportStore（S7Report / CoreDeliveryReport / S7Diagnosis）；
- 基本 reconcile；
- 事件投影重建。

### 2.3 证据与门禁

- 证据 SHA-256；
- Gate 时复算；
- CheckResult 规则明细；
- FindingStore；
- force / waive / confirm；
- 审计。

### 2.4 领域

- AXERA Adapter；
- `qat-axera` Practice；
- PTQ baseline / PTQResult / S3→S4→S5 handoff；
- S5BestSelection；
- Pulsar2 config / final AXModel（S6）；
- S7 board/sim；
- S7Diagnosis / report 读取；
- 内置结构级、实践级知识，支持项目扩展和结构证据驱动的路由。

### 2.5 MCP

- stdio；
- Flow / Action / Observation；
- `qat_flow_confirm`；
- `qat_flow_force` / `qat_flow_waive`；
- `qat_workspace_*`；
- `qat_checkpoint_*`；
- `qat_patch_*`；
- `qat_job_*`。

### 2.6 P0 明确不做

```text
rule.* 动态脚本
知识图谱
完整 journal 哈希链
幂等重放
deps_fingerprint
HTTP / MRTR
多 Practice
多租户
集群调度
```

## 3. P1

- HTTP / MRTR；
- Prompt / 知识快照；
- `deps_fingerprint`；
- `rule.*` 生命周期；
- 内容寻址 `rule_set_version`；
- 图谱知识库 / `kb.search`；
- 完整 reconcile；
- 第二个模型/adapter；
- 更完整的 S7 性能评测。

## 4. P2

- 远程多机；
- 鉴权；
- 多板卡批量；
- Tasks 扩展；
- 多 Practice 并行（仅在确有需求时）。

## 5. reference S0–S9 映射

| reference | 目标 | 说明 |
|---|---|---|
| S0 float_baseline | S2 | 数据集、FP32、float ONNX、权重/等价性 |
| S1 quantizability_audit | S2 + S3 | S2 模型改写；S3 图审计/结构前瞻 |
| S2 quant_config_design | S3 | 配置生成、dry-run、hash |
| S3 ptq_baseline | S3 | PTQ 校准、评估、掉点归因 |
| S4 qat_training | S5 | 正式 QAT |
| S5 quant_onnx_export | S6 + S3/S4 | final + precheck + 对齐 |
| S6 qdq_compliance | S4 + S6 | 预检 + 终检 |
| S7 compile_config | S6 | 配置生成 + 最终 AXModel 转换 |
| S8 pulsar2_compile | S6 | 最终 AXModel 转换 |
| S9 board_eval | S7 | 板端/仿真评测 |

## 6. 待解决问题

1. **规则迁移**：reference 的 `syn.builtin.*` / `sem.adapted.*` 哪些进 P0。
2. **PTQ 校准集**：样本数、选择规则、zero-intersection 硬/软约束。
3. **S7 仿真指标**：只精度，还是含时延。

已决议：

- P0 通过 `qat_patch_import` 显式登记 Agent 编辑。操作者使用 Project 的 OpenSSH allowed signers 配置签署预览载荷。
- PTQ `acceptable` 不允许跳过 S5；S5 始终必跑。
- S7 Stage ID 采用 `s7_evaluate`；旧 `s7_board` / `s7_convert_eval` 仅作兼容映射。
- S6 负责最终 AXModel 转换；S7 只做 board/simulation 评测。
- P0 交付按 v2 契约组织的知识包、自动路由与显式搜索。P1 增加知识快照与 Prompt 集成。
- `core_delivered` 是 Flow/Delivery 状态；S7Report 只记录 `sim_verified` / `board_verified`；S1–S6 完成但 S7 未完成时生成 `CoreDeliveryReport`。
- S5 失败不自动回流；先 `s5.diagnose` 生成 `S5Diagnosis`，再带着 `diagnosis_id` 走 manual route（S2/S3/S4）。
- S7 失败先 `s7.diagnose`；再走 manual route（S2/S3/S4/S5/S6/S7）。
- S2 各 code 的 scope 由 S2 owner 复核。
- S6/S7 默认 scope 允许诊断后由 Finding 实例改写。
- severity 默认沿用检查点，仅 documented 例外覆盖。
- S2 不保存、不读取 PTQ 指标；S7 诊断直接读取 `s3.ptq_baseline` 的 PTQ metrics。
- S2 遇到环境不可用：`s2_env_unavailable` 或 `env_fingerprint_changed`，回 S1；指标/协议/checkpoint 问题留在 S2。

## 7. 迁移计划

### 7.1 从 design-v2 迁移

| design-v2 | 目标处理 |
|---|---|
| 02-scope | 改为 AXERA 专用定位 |
| 03-architecture | 保留分层，收敛到 AXERA |
| 04-sfc-engine | 保留，PTQ 相关状态/Attempt 增强 |
| 05-practice-qat | 改为 `qat-axera` S1–S7；PTQ S3 |
| 06-domain | 保留对象，增加 Attempt/EvidenceRef/GateVerdict |
| 06-mcp | 收敛为“init（`server/discover`）下发全流程 + MCP 工具箱 + `qat_flow_advance` 专司 Gate 验收推进”；增加 `qat_flow_confirm` |
| 08-runtime | 保留事件/Job/恢复；P0 基本 reconcile |
| 09-knowledge | 采用 v2 三层知识、结构化路由和搜索；知识保持 advisory |
| 10-security | 保留；human signer |
| 11-testing | 改为 L1–L4 |
| 12-roadmap | 改为 P0/P1/P2 |
| 13-interaction | 保留 Agent 循环；补充 confirm |
| 14-progress | 标记迁移状态 |
| 15-finding-codes | 保留；补 PTQ / QatScope 相关 code |

### 7.2 从 reference 迁移

- S0–S9 能力按第 5 节折叠；
- `rule.*` P1；
- journal 哈希链 P1；
- Attempt/EvidenceRef/GateVerdict P0；
- force/waive 语义 P0；
- PTQ S3。

## 8. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| PTQ 质量不稳定 | S5 初始化差 | 校准集隔离、attribution、human 确认 |
| 仿真冒充板端 | 交付误判 | 状态分层 + authoritative_source |
| Agent 自签 | 门禁失效 | human-only signer + nonce |
| 规则漂移 | 结果不可比 | 静态 Practice + 版本 |
| 事件/证据损坏 | 无法恢复 | 证据 hash + reconcile |
| 过度设计 | P0 延期 | D6 收敛 |
| PTQ 放 S3 导致 S3 过重 | 阶段变慢 | 明确 S3 Gate，S4 只做结构/smoke |

## 9. 里程碑建议

### M0：骨架

- SFC 引擎 + fake Practice；
- Workspace/Job/Event；
- 工具外壳。

### M1：S1–S3

- AXERA Adapter；
- S1/S2；
- S3 graph + quant config + PTQ。

### M2：S4–S6

- structure/smoke/recheck；
- QAT；
- final export/convert。

### M3：S7

- convert；
- sim/board；
- S7Report。

### M4：证据与确认

- Attempt/EvidenceRef/GateVerdict；
- confirm/force/waive；
- reconcile。

## 10. 相关文档

- [01-positioning.md](01-positioning.md)
- [03-stages.md](03-stages.md)
- [04-ptq.md](04-ptq.md)
- [07-verification.md](07-verification.md)
