# 知识路由提交模板（客户 / 用户 / Agent 通用）

本目录提供标准化的 QAT.MCP 知识条目模板，供 **客户、开发者与 Coding Agent** 将真实项目中的排障经验、模型族 QAT 配方和通用结构改造方法沉淀到知识路由库。

> 完整字段与路由规则见 [编写知识条目](../../../knowledge-authoring.md) 与 [知识路由机制](../../knowledge-routing.md)。

## 1. 先选对目录与模板

| 模板文件 | 目标路径 | 适用范围 | 典型例子 |
|---|---|---|---|
| [structure.template.md](structure.template.md) | `qat_mcp/practice/knowledge/structure/<topic>.md` | 跨模型、可复用的结构/算子/量化域问题 | `Concat` 量级冲突、RoPE 折叠、BatchNorm 漂移、Requant |
| [practice.template.md](practice.template.md) | `qat_mcp/practice/knowledge/practices/<family>/entry.md` | 特定模型族的通用 QAT 配方与约束 | `ultralytics`（YOLO 系列）、`demucs`、Transformer / ViT |
| [project.template.md](project.template.md) | `<project-knowledge>/projects/<project-id>/<topic>.md` 或内置 `projects/` | 单一项目或客户业务的数据、部署契约与特定踩坑 | 某业务模型的定制预处理/后处理/输出契约 |
| [stage.template.md](stage.template.md) | `qat_mcp/practice/knowledge/stages/<stage-id>/<topic>.md` | 与模型无关的 S1–S7 阶段排障或验收方法 | S1 环境依赖、S5 选优、S7 评测口径 |

## 2. 三类角色的提交方式

### 方式 A：客户 / 非代码贡献者（通过 GitHub Issue）
1. 在仓库点击 **Issues → New Issue → 知识条目提交（Knowledge Submission）**（模板位于 [`.github/ISSUE_TEMPLATE/knowledge-submission.yml`](../../../.github/ISSUE_TEMPLATE/knowledge-submission.yml)）。
2. 按表单填写适用阶段、现象、根因、修复步骤与验证指标（可贴脱敏后的日志片段），维护者会整理合入知识包。

### 方式 B：开发者 / 用户（通过 Pull Request）
1. 从本目录复制对应模板到目标位置并重命名（如 `qat_mcp/practice/knowledge/structure/my_topic.md`）。
2. 填写 YAML frontmatter（保证 `id` 与相对路径一致、新条目 `version: 1`）与正文小节。
3. 在 [`qat_mcp/practice/knowledge/tags.yaml`](../../../qat_mcp/practice/knowledge/tags.yaml) 注册新增标签（若复用已有标签可跳过）。
4. 在 [`qat_mcp/practice/knowledge/index.yaml`](../../../qat_mcp/practice/knowledge/index.yaml) 注册新文件路径，并按语义化版本递增 `version`。
5. 运行本地校验并提 PR：
   ```bash
   uv run --locked mcp-axera knowledge lint
   uv run --locked pytest -q tests/test_knowledge.py
   ```

### 方式 C：Coding Agent 自动提炼与提交
在完成一次模型适配或排障后，可直接向 Agent 下达指令：

> 请根据本次 QAT 排障/适配记录，参考 `docs/templates/knowledge/` 中对应模板整理为知识路由条目：
> 1. 剥离本地路径、私有权重名与敏感业务数据；
> 2. 正确填写 `stages`、`checkpoints`、`findings`、`symptoms`、`structure_tags` / `practice_tags`；
> 3. 同步更新 `qat_mcp/practice/knowledge/tags.yaml` 与 `index.yaml`；
> 4. 运行 `uv run --locked mcp-axera knowledge lint` 与 `uv run --locked pytest -q tests/test_knowledge.py` 确认 0 warning、全部通过。

## 3. 提交前必查清单

- **脱敏**：不含本机绝对路径（如 `/home/...`）、内网 IP、Token、私有客户名或受限数据集内容。
- **单一主题**：问题条目聚焦单一故障主题，避免把多个不相关主题混在一个文件里（`knowledge lint` 会检查主题冲突）。
- **可独立执行**：正文包含「现象」「成因」「判断顺序」「修复」「验证」，让后续 Agent 或工程师仅凭条目就能复现排查并闭环验证。
- **通过校验**：`uv run --locked mcp-axera knowledge lint` 返回 `warnings: []`。
