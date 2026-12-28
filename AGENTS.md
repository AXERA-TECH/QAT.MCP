# QAT.MCP (`mcp-axera`) 协作约定

开始工作前，先核对相关阶段和公开工具契约。涉及项目执行行为时，查验目标项目的真实 CLI 或 API。变更工具接口、证据格式或阶段语义时，先明确契约，再同步实现、测试和文档。 [使用与工具契约](README.md) · [设计文档](docs/design-axera/README.md) · [阶段流程](docs/stages.md) · [Practice 定义](qat_mcp/practice/practice.yaml)

## 实现边界

- 每次运行绑定一个 Project 和一个 ModelSpec，由 Profile 指定本次交付配置。`core` 管理 workspace、Job 和证据，`sfc` 负责流程、Gate、Handoff 与事件。AXERA 命令、工具链和领域检查归 `adapters` 与 `qat-axera` Practice，具体训练、导出和评估由项目入口执行。核心层保持通用，模型参数、路径和阈值从项目配置解析。
- 通过 `server/discover` 发布流程和子流程。新增领域工具使用 `qat_` 前缀，提供结构化输入、参数校验、错误结果和测试。Job 由 Agent 显式启动，返回 `job_id`，通过 `qat_job_status` 和 `qat_job_logs` 查询。
- S1 管理工作区和依赖，S2 保存原生 FP32 基线并验证模型结构，S3 完成 PT2E 对齐、冻结量化配置和 PTQ。S4 验证 QuantONNX、Smoke 和试编译，S5 执行正式 QAT，S6 登记最终 AXModel，S7 评测 S6 交付的同一 AXModel。

## Workspace、Job 与验收

- 在隔离 workspace 执行训练、评估、导出和模型补丁。创建前检查源码状态，默认对干净 Git 源码使用 worktree，对 dirty 或非 Git 源码使用 copy 或 snapshot。保持原仓库只读，记录 workspace 实际源码状态。默认 uv 环境随 workspace 安装，Conda 使用明确配置的前缀。 [环境与工作区](README.md#s1-环境与工具链)
- 用 Checkpoint 登记 CheckResult 和产物，`qat_flow_advance` 校验证据、来源与 Gate 后生成 Handoff。S5 每轮训练覆盖 S2 声明的完整训练集，选优、`best.pt` 复评和 S7 评测覆盖完整验证集。S5 使用 S3 冻结的量化配置，S6 导出绑定 S5 选定的 `best.pt`。 [交付契约](README.md#交付产物与-s7-评测)
- 模型源码补丁在 S2 验证原权重严格加载与相对补丁前源码的输出等价性。框架运行时修复在 S3 验证，导出修复与其配置按 S4 scope 回归。按注册流程登记补丁和回退。需要人工确认的语义变更、`force`、`waive`、取消或清理按各工具的确认契约执行。
- Job 使用已校验的项目入口和 argv 数组，长任务与 Host 进程隔离。路径参数规范化并限制在授权目录。命令、结果和证据通过受信工具登记，日志及项目输出按数据处理。
- S1 检查 AXERA_QUANT_SPEC 的 GitHub HEAD 并记录与随包版本的差异。QAT.axera 使用本地固定源码。更新工具链母版时核对版本、许可证和文件哈希。 [工具链清单](qat_mcp/adapters/vendor/manifest.json)

## 知识条目

- 通用阶段建议放在 `stages/<stage-id>/`，结构专题放在 `structure/`，模型族约束放在 `practices/<模型族>/`，项目经验放在 `projects/<项目>/`。项目通过 `[model].practice_tags` 声明模型族标签。
- 入场条目通过阶段、子流程和 Checkpoint 匹配，步骤写在正文。问题条目以具体规则、Finding、症状或结构证据匹配，保持诊断步骤和验证方法可独立使用。历史路由引用按原样保留，正文资源从当前加载的知识包读取。 [知识路由](docs/knowledge-routing.md) · [条目编写指南](knowledge-authoring.md)

## 提交前验证

在仓库根目录（包含 `pyproject.toml`），使用锁定依赖运行回归测试、静态检查与知识包校验。涉及 QuantONNX、结构预检或交付链时，用带 ONNX 的测试命令覆盖相关入口。

```bash
uv run --locked pytest -q
uv run --locked --with onnx==1.19.1 pytest -q
uv run --locked ruff check .
uv run --locked mcp-axera knowledge lint
```
