# 01 定位、范围与决策

- 状态：Draft v0.2
- 日期：2026-12-02
- 上级文档：[README.md](README.md)

## 1. 产品定位

### 1.1 一句话

本产品是 **AXERA QAT 交付工具**：把 AXERA NPU 的 QAT 交付链路，封装成受控、可验收、可恢复的 MCP 工作流。

它不是：

- 多租户 QAT 平台；
- 多 Practice 并行框架；
- 通用模型压缩工具；
- 训练框架；
- 任意命令执行器。

它是：

- 单工具链（AXERA）的 QAT 流程控制器；
- 单模型单次运行；
- 以 S1–S7 为主干的阶段状态机；
- 以 Worker/Job 执行真实训练、评估、导出、转换；
- 以证据、Gate、人工确认保证交付可信度。

### 1.2 目标用户

| 用户 | 诉求 |
|---|---|
| 算法工程师 | 跑通 QAT、定位失败、拿到可交付 AXModel |
| 交付工程师 | 可复现、可审计、可解释的交付记录 |
| Agent | 在 MCP init（`server/discover`）时拿到完整 QAT 流程，作为调用者按 Stage 调工具箱推进，由 MCP 把关 Gate |
| 维护者 | 流程与领域解耦，能独立测试引擎和 adapter |

### 1.3 非目标

- 不做多租户、计费、集群调度；
- 不做 Web UI；
- 不做模型仓库；
- 不做自动模型结构搜索；
- 不实现新的量化算法；
- 不代表 AXERA 工具链本身；
- 不保证“模型一定正确”，只保证流程、证据和门禁可审计。

## 2. 范围

### 2.1 支持范围

```text
工具链：AXERA QAT.axera / AXERA_QUANT_SPEC / Pulsar2 / AXNN
流程：S1–S7
模型：每次运行一个模型、一个 variant
输入：Project source、checkpoint、dataset、quant config、Profile
输出：QAT checkpoint、QuantONNX、Pulsar2 配置、最终 AXModel（S6）、S7Report
```

### 2.2 外部依赖

```text
Python 3.11+
torch 2.6（由 Project/Practice 固定）
onnx / onnxruntime
QAT.axera
AXERA_QUANT_SPEC
pulsar2
axnn
```

具体版本由 Practice / Project / Profile pin，不在 core 中硬编码。

### 2.3 不进入 core 的内容

- Ultralytics / YOLO / ResNet / 其他模型名；
- `pulsar2` / `axnn` / `QAT.axera` 命令细节；
- `config-qat/` / `train_qat.py` / `eval.py` 等路径；
- AXERA 专用的量化规则、阈值、层名；
- 具体数据集格式。

这些内容在 `qat-axera` Practice、AXERA Adapter、Project 配置和 Agent 补丁中。

## 3. 六项决策

### D1 产品定位：AXERA 专用

**决策**：产品是 AXERA QAT 交付工具，不是通用多 Practice 平台。

理由：

- 当前真实需求、工具链和验收标准都围绕 AXERA；
- 过早通用化会让 core 承担不确定的抽象；
- 先在一个工具链上把流程、证据、恢复做扎实，再考虑扩展。

影响：

- 只维护 `qat-axera` 一套 Practice；
- AXERA 细节可以进入 Adapter/Practice，但不能进入 SFC 引擎；
- 新增模型 = 新增 Project/Adapter/Practice 配置，不是新增平台能力。

### D2 源码修改：workspace + Agent

**决策**：原仓库只读；S1 创建 workspace；Agent 在 workspace 内编辑；MCP 记录 digest / PatchBundle / 证据。

理由：

- 避免污染原仓库；
- 保留可回滚、可审计的源码状态；
- 允许 Agent 直接读代码、改代码、跑脚本；
- MCP 不替 Agent 编写业务源码，但可以应用已知白名单 recipe。

规则：

```text
原仓库只读
  -> workspace（worktree / copy / snapshot）
  -> Agent 编辑 / 运行
  -> MCP 复算 digest
  -> qat_patch_import 收编
  -> PatchBundle + evidence
```

### D3 PTQ 基线：放 S3

**决策**：PTQ baseline 是 S3 的正式检查点 `s3.ptq_baseline`，不是 S4，也不是可选诊断。

理由：

- PTQ 需要图对齐和量化配置已经可用；
- PTQ 指标决定 S5 的初始化（PTQ warm start 或 FP32）；
- PTQ 失败原因可以清晰路由：配置回 S3，结构回 S2/S3；
- 放在 S3 后，S4 的 smoke 可以基于已经验证的 PTQ 结果启动。

影响：

- S3 从“构图对齐”扩展为“构图对齐 + 配置 + PTQ”；
- S3 Gate 增加 `s3.quant_config` 与 `s3.ptq_baseline`；
- S5 初始化不再固定为 FP32；
- S5 正式 QAT 仍是必经阶段；PTQ `acceptable` 不能跳过 S5；
- S2 不新增 PTQ 指标；S7 诊断直接读取 S3 的 PTQ metrics，不经过 S2；
- S4 不再承载 PTQ。

详细契约见 [04-ptq.md](04-ptq.md)。

### D4 S7 评测语义：分层

**决策**：

```text
Flow / Delivery 状态：
  in_progress
  core_delivered     = S1–S6 完成（含最终 AXModel），S7 未完成/未通过
  sim_verified       = S6 AXModel + S7 仿真评测通过
  board_verified     = S6 AXModel + S7 真实板端通过

S7Report.final_status：
  sim_verified
  board_verified
```

`core_delivered` 不是 S7Report 的最终状态；它是 Flow/Delivery 状态。S1–S6 完成但 S7 未完成时：

```text
flow.delivery_status = core_delivered
S7Report 不生成
可生成 CoreDeliveryReport
```

理由：

- 仿真与板端置信度不同；
- “主机侧完成”与“真实硬件验证”不是同一件事；
- S7Report 只应记录已经完成的 S7 评测；
- `core_delivered` 不能被误读为 `sim_verified` / `board_verified`。

约束：

- `sim_verified` 不能写成 `board_verified`；
- 两者都必须绑定 AXModel SHA-256；
- 无硬件且无仿真时 S7 blocked，flow 保持 `core_delivered`，不生成 S7Report。

### D5 人工确认

**决策**：正常语义确认、`force`、`waive` 都由人签署；Agent 只能提议。

三种语义：

| 语义 | 工具 | 结果 |
|---|---|---|
| 正常确认 | `qat_flow_confirm` | 语义检查点签署 pass/fail |
| 强制跳过 | `qat_flow_force` | 跳过整段门禁，失败项保持 fail |
| 例外接受 | `qat_flow_waive` | 接受单个检查点不达标，不推进阶段 |

理由：

- 语义门禁不能只靠 `ok=true` 或 Agent 自报；
- Agent 自签会让门禁失去意义；
- force/waive 是人类的例外决策，不是 Agent 的跳过按钮。

### D6 P0 范围

**决策**：P0 先做核心链路、证据、Job、恢复；动态规则、图谱、完整哈希链、幂等重放后置。

P0：

```text
S1–S7 主干
workspace + Agent 编辑
Job / Checkpoint / Gate
Attempt / EvidenceRef / GateVerdict
证据 SHA-256
人工确认 / force / waive
基本 reconcile
AXERA Adapter
S3 PTQ
S6 最终 AXModel + S7 仿真/板端评测
stdio MCP
静态 Practice
```

P1：

```text
HTTP / MRTR
Prompt / 知识快照
deps_fingerprint
rule.*
图谱 / kb.search
内容寻址 rsv1
完整 reconcile
第二个模型 / adapter
```

P2：

```text
远程多机
鉴权
多板卡批量
Tasks 扩展
```

## 4. 与 reference / design-v2 的关系

### 4.1 reference 提供什么

- AXERA 10 段领域规格；
- QAT.axera / AXERA_QUANT_SPEC / Pulsar2 的规则和产物；
- PTQ baseline 的经验；
- QDQ 合规、编译配置、板端验收；
- 证据链、人工确认、验收纪律；
- 已跑通的 YOLO26n 真实链路。

### 4.2 design-v2 提供什么

- SFC 引擎；
- Practice/Adapter 分层；
- Workspace / PatchBundle；
- 事件溯源与 Flow 投影；
- `allowed_actions`；
- QatScope、Handoff、FindingStore；
- Agent 交互模型。

### 4.3 目标方案

```text
AXERA 专用产品
  + S1–S7 主干
  + reference 的领域能力
  + design-v2 的引擎与交互
  + PTQ 放 S3
```

不采用：

- reference 的 S0–S9 编号；
- design-v2 的多 Practice 通用平台目标；
- reference 的动态规则脚本（P0）；
- design-v2 的“所有源码修改必须经 MCP patch”的极端版本。

## 5. 运行边界

```text
1 project : 1 model : 1 MCP 运行
```

- 一个 MCP 进程只服务一个 AXERA QAT run；
- 同一 workspace 不并行多个模型；
- 多模型对比用多次独立运行组合；
- `qat_projects` 可以列出多个 Project，但每次 run 只选一个。

## 6. 分层边界

```text
MCP 接口层
  -> SFC 引擎
  -> 执行层
  -> AXERA Adapter
  -> qat-axera Practice
```

### 6.1 SFC 引擎

负责：

- Stage/Subflow/Checkpoint/Gate 定义加载，并在 MCP init（`server/discover`）下发完整流程蓝图；
- 状态机与事件；
- Gate 求值与阶段推进门禁（不代跑业务长任务）；
- Handoff 校验；
- Flow 投影；
- Transition 规则。

不负责：

- AXERA 命令；
- 模型/数据/工具链细节；
- 具体规则阈值。

### 6.2 AXERA Adapter

负责：

- `plan_train` / `plan_eval` / `plan_export` / `plan_test` / `plan_convert`；
- `parse_job_result`；
- `collect_artifacts`；
- evaluator 类检查；
- structure rules；
- patch bindings；
- config discovery。

### 6.3 Practice

负责：

- S1–S7 的 stage/subflow/checkpoint 定义；
- Gate 规则；
- transitions；
- patch scopes；
- knowledge tags；
- 固定模板与默认值。

### 6.4 Project

负责：

- 项目根、Python、adapter 类；
- entrypoints；
- ModelSpec；
- Profile；
- 数据集路径；
- 环境 key 名。

## 7. 术语

| 术语 | 含义 |
|---|---|
| S1–S7 | 目标七阶段主干 |
| reference S0–S9 | 参考十阶段，仅能力来源 |
| SFC | Stage Flow Controller |
| Practice | `qat-axera` 阶段/检查点/规则数据包 |
| Adapter | AXERA 项目接入代码 |
| workspace | 隔离执行目录 |
| Attempt | 一次阶段重入的冻结记录 |
| EvidenceRef | 证据引用 |
| GateVerdict | 阶段出口判定 |
| PatchBundle | 源码修改记录 |
| QatScope | 量化区域 |
| `core_delivered` | Flow/Delivery 状态：S1–S6 完成，S7 未完成/未通过 |
| `CoreDeliveryReport` | `core_delivered` 的交付报告；不含 S7 评测 |
| `sim_verified` | S7Report 状态：仿真链路通过 |
| `board_verified` | S7Report 状态：真实板端通过 |

## 8. 相关文档

- [02-architecture.md](02-architecture.md)
- [03-stages.md](03-stages.md)
- [04-ptq.md](04-ptq.md)
- [05-domain.md](05-domain.md)
- [06-mcp.md](06-mcp.md)
- [07-verification.md](07-verification.md)
- [08-roadmap.md](08-roadmap.md)
