# AXERA QAT MCP 设计（融合版）

- 状态：Draft v0.2
- 日期：2026-12-02
- 定位：AXERA QAT 交付工具
- 主流程：S1–S7 七阶段
- 关键决策：
  - AXERA 专用，不做多 Practice 通用平台；
  - PTQ baseline 放在 S3；
  - workspace + Agent 编辑 + MCP 证据/审计；
  - `core_delivered` 是 Flow/Delivery 状态；S7Report 只记录 `sim_verified` / `board_verified`；
  - 语义确认、`force`、`waive` 必须由人签署；
  - P0 先做核心链路、证据、Job、恢复。

## 文档索引

| 文档 | 内容 |
|---|---|
| [01-positioning.md](01-positioning.md) | 产品定位、范围、运行边界、与 reference/design-v2 的关系、六项决策 |
| [02-architecture.md](02-architecture.md) | 分层架构、SFC、Adapter、Practice、Workspace、Job、事件、证据、恢复 |
| [03-stages.md](03-stages.md) | S1–S7 各阶段 Subflow、Checkpoint、Gate、Handoff、回流 |
| [04-ptq.md](04-ptq.md) | S3 PTQ baseline：校准、评估、指标、verdict、warm start、失败路由 |
| [05-domain.md](05-domain.md) | 领域对象、字段、状态机、Handoff、QatScope、S7Report |
| [06-mcp.md](06-mcp.md) | MCP 工具、Resources、Prompts、确认机制、错误码、allowed_actions |
| [07-verification.md](07-verification.md) | L1–L4 测试、fixture、E2E、验收记录、Definition of Done |
| [08-roadmap.md](08-roadmap.md) | P0/P1/P2、里程碑、reference S0–S9 映射、风险、待决问题 |

## 1. 一句话

把 AXERA QAT 的交付链路，封装成**“MCP 工具箱 + Gate 门禁，Agent 在 init 获取全流程并逐 Stage 驱动”**的受控、可验收、可恢复七阶段 MCP 工作流：

```text
S1 环境与工作区
S2 基线与模型验证
S3 PT2E 构图、量化配置与 PTQ
S4 结构预检与 Smoke
S5 正式 QAT
S6 导出、终检与最终 AXModel 转换
S7 板端/仿真评测
```

PTQ 不是独立阶段，也不在 S4；它是 S3 的正式检查点 `s3.ptq_baseline`。

S6 产出最终 AXModel；S7 不再读取 Pulsar2 配置，也不做转换，只负责 board / simulation 评测。

## 2. 与 reference / design-v2 的关系

| 来源 | 采纳 |
|---|---|
| reference | AXERA 领域深度、PTQ、QDQ 合规、Pulsar2 配置、证据链、人工确认、验收纪律 |
| design-v2 | SFC 引擎、Practice/Adapter 分层、Workspace、PatchBundle、事件溯源、Flow 投影、Agent allowed_actions |
| 本文 | AXERA 专用定位；PTQ 放 S3；S7 分层状态；human-only 确认；P0 收敛 |

虽然产品是 AXERA 专用，仍保留引擎/Adapter/Practice 分层：

```text
MCP 接口层
  -> SFC 引擎
  -> 执行层（Workspace / Job / Artifact / Patch / Security）
  -> AXERA Adapter
  -> qat-axera Practice
```

约束：

- SFC 引擎不出现 `AXERA`、`QAT.axera`、`pulsar2`、`axnn`、`YOLO` 等字面量；
- AXERA 的模型、脚本、规则、工具链细节只在 Adapter / Practice；
- 当前只维护 `qat-axera` 一套 Practice，不为多 Practice 平台做扩展。

## 3. 运行边界

```text
1 project : 1 model : 1 MCP 运行
```

多模型对比通过多次独立运行组合，不在同一 run 内并行多个模型。

## 4. 关键原则

1. **Init 下发流程、Agent 逐 Stage 驱动、MCP 守门禁**：MCP 在初始化（`server/discover`）时把完整 S1–S7 流程定义返回给 Agent；Agent 作为调用者按 Stage 调用工具箱完成执行与修复，再通过 `qat_flow_advance` 由 MCP 校验 Gate 并推进阶段。
2. **S1–S7 是唯一主干**：reference 的 S0–S9 只作为能力来源，不恢复十阶段。
2. **PTQ 不能省**：`s3.ptq_baseline` 必须执行并留下证据；PTQ 指标决定 warm start 和后续策略。
3. **源码修改在 workspace**：原仓库只读；Agent 在 workspace 编辑；MCP 记录 digest / PatchBundle / 证据。
4. **知识是建议，不是门禁**：knowledge/no-knowledge 都不能替代 Checkpoint 和 Gate。
5. **人工确认是门禁的一部分**：正常确认、force、waive 语义分开；Agent 不能自签。
6. **S6 产出最终 AXModel，S7 只评测**：S6 负责导出、Pulsar2 配置和最终转换；S7 不读配置、不做转换。
7. **仿真不等于板端**：`sim_verified` 与 `board_verified` 分开记录。
8. **P0 先跑通再治理**：动态规则、图谱、完整哈希链、幂等重放后置。

## 5. 阅读顺序

首次阅读建议：

```text
01-positioning
  -> 02-architecture
  -> 03-stages
  -> 04-ptq
  -> 05-domain
  -> 06-mcp
  -> 07-verification
  -> 08-roadmap
```

实现时按：

```text
05-domain（对象/字段）
  -> 02-architecture（组件/存储）
  -> 03-stages（流程）
  -> 04-ptq（S3）
  -> 06-mcp（接口）
  -> 07-verification（验收）
```

## 6. 待决问题

见 [08-roadmap.md](08-roadmap.md) §6：

- reference 规则迁移范围；
- PTQ 校准集规则；
- S7 仿真指标范围。
