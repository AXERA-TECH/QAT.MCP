# 02 架构与运行时

- 状态：Draft v0.2
- 上级文档：[README.md](README.md)
- 相关：[01-positioning.md](01-positioning.md)、[05-domain.md](05-domain.md)

## 1. 分层

```text
MCP 接口层
  -> SFC 引擎
  -> 执行层（Workspace / Job / Artifact / Patch / Security）
  -> AXERA Adapter
  -> qat-axera Practice
```

### 1.1 依赖方向

```text
MCP 接口层 -> SFC 引擎 -> 执行层 -> Adapter 接口
                                  -> Practice 数据
Adapter -> Practice 配置（只读）
Practice -X-> core 代码
```

约束：

- SFC 引擎不 import AXERA Adapter；
- 执行层不 import 具体模型或工具链；
- Adapter 只依赖 core 的接口与对象；
- Practice 是数据，不是可执行 Python。

### 1.2 为什么 AXERA 专用仍保留分层

- SFC 可以用 fake Practice 单元测试；
- AXERA 细节变化不影响状态机；
- 未来增加第二个 AXERA 工具链或模型族时，不需要重写引擎；
- 审计时能明确“这是流程问题、adapter 问题还是项目脚本问题”。

## 2. 组件

### 2.1 MCP 接口层

- Tools（工具箱 + Flow Gate）/ Resources / Prompts；
- Init 流程下发（`server/discover` 返回完整 S1–S7 流程定义，含 `qat://practice/{id}` 引用）；
- 统一响应外壳；
- MRTR / confirm / nonce；
- `flow` 投影；
- `allowed_actions`（当前 Stage 缺失门禁项的合法工具建议）；
- 只读模式。

接口契约见 [06-mcp.md](06-mcp.md)。

### 2.2 SFC 引擎

| 组件 | 职责 |
|---|---|
| DefinitionLoader | 加载 Practice、Stage、Subflow、Checkpoint、Gate、Transition，并生成 init 下发用的流程蓝图 |
| Controller | 校验 Stage entry、按需执行显式检查/Subflow、在 `advance` 时求值 Gate 并生成 Handoff 推进/回退，写事件（不隐式代跑业务动作） |
| GateCalculator | 聚合 CheckResult，求值 Gate |
| EventStore | 追加事件、分配 seq、基本完整性校验 |
| Projector | 从事件重建 FlowContext |
| TransitionEngine | 自动 TransitionRule；manual route 只由 `qat_flow_route` 调用 |
| DecisionManager | 写 Decision；校验 transition / diagnosis / signer |
| HandoffManager | 生成/校验 HandoffEnvelope |
| ReportManager | S7Report / CoreDeliveryReport / S7Diagnosis 归档与读取 |
| KnowledgeRouter | 路由知识，advisory，不参与 Gate |

### 2.3 执行层

| 组件 | 职责 |
|---|---|
| WorkspaceManager | 创建/复用/关闭 workspace；digest；manifest |
| JobManager | argv 启动、进程组、状态、日志、取消、reconcile |
| ArtifactStore | 产物登记、hash、路径校验 |
| PatchManager | patch plan/apply/revert/import；PatchBundle |
| EvidenceStore | EvidenceRef、GateVerdict、新鲜度 |
| AttemptManager | 阶段重入冻结目录 |
| PathPolicy | 白名单、realpath、symlink 检查 |
| Audit | 追加审计日志 |

### 2.4 AXERA Adapter

默认 Adapter 读取部署者提供的 Project 配置。模型专用 Adapter 可以通过受信 Python 包的 `qat_mcp.adapters` entry point 接入，由 Project 显式选择。MCP 调用参数仅选择已注册的领域动作。

AXERA Adapter 随包交付 QAT.axera 的量化 utilities 与 AXERA_QUANT_SPEC 的验证器、规则和源码。母版位于 `qat_mcp/adapters/vendor/`，记录上游提交、许可证和文件 SHA-256，供 S1 校验。项目可显式选择自带 pin 的工具链。Pulsar2 和 AXNN 按 S1 安装要求绑定到运行环境。

通用 Adapter 的操作可以在 `inputs` 中声明上游 Checkpoint ID 和 Job 内产物的相对路径。Adapter 在 Flow 已验证的 CheckResult 与 Handoff 中解析产物引用，将实际路径注入该操作的 argv 模板。Job 在启动和退出时校验这些文件的 SHA-256。模型类型、训练脚本、量化参数和样本协议由项目提供。

通用操作可用 `result_schema` 声明 `check.json` 的 `data` 字段契约（JSON Schema Draft 2020-12），并用 `required_artifacts` 声明通过时必须登记的 Job 相对路径。提交时将约束落盘，结果登记按该 Job 的约束校验。省略这些字段时沿用共享结果格式。

必须实现：

```python
class QatAdapter(Protocol):
    project_id: str
    def describe(self) -> Project: ...
    def capabilities(self) -> Sequence[str]: ...
    def operation_schemas(self) -> dict[str, dict[str, Any]]: ...
    def plan_train(self, req: TrainRequest) -> CommandPlan: ...
    def plan_eval(self, req: EvalRequest) -> CommandPlan: ...
    def plan_export(self, req: ExportRequest) -> CommandPlan: ...
    def plan_test(self, req: TestRequest) -> CommandPlan: ...
    def plan_convert(self, req: ConvertRequest) -> CommandPlan: ...
    def parse_job_result(self, job: Job) -> JobResult: ...
    def collect_artifacts(self, job: Job) -> Sequence[ArtifactCandidate]: ...
```

可选能力：

```text
SupportsWorkspace
SupportsCheckEvaluators
SupportsDiagnostics
SupportsStructurePreflight
SupportsPatchBindings
SupportsStructureRules
SupportsConfigDiscovery
SupportsPulsar2Config
```

### 2.5 Practice

内置 Practice 随交付包放在 `qat_mcp/practice/`。阶段、Checkpoint、Gate 和转移集中定义在 `practice.yaml`，流程 ID 为 `qat-axera`。

```text
qat_mcp/practice/
  practice.yaml
  finding-codes.yaml
  training-config.yaml
  knowledge/
  templates/
```

## 3. 状态与事件

### 3.1 事件

```python
@dataclass(frozen=True)
class FlowEvent:
    seq: int
    event_id: str
    at: str
    workspace_id: str
    kind: str
    stage: str | None
    subflow: str | None
    step: str | None
    payload: dict[str, Any]
    actor: Actor
    causation_id: str | None
```

事件类型：

```text
stage_entered / stage_exited
subflow_started / subflow_finished
step_started / step_finished
checkpoint_started / checkpoint_finished
checkpoint_invalidated
gate_evaluated
decision_recorded
finding_recorded
knowledge_routed
attempt_opened / attempt_closed
evidence_recorded
confirmation_recorded
waiver_recorded
note
```

### 3.2 真值与投影

```text
events.jsonl    # 真值，追加写
FlowContext     # 投影，可重建
state.json      # 投影缓存，可删除
```

规则：

- 所有状态变化先写事件；
- 投影不能成为第二事实源；
- 事件损坏时截断到最后一条有效事件，写 note + audit；
- P0 做 seq + 基本校验；完整哈希链 P1。

### 3.3 Attempt

每次阶段重入创建一个 Attempt：

```text
attempt_id
stage
attempt_no
opened_at
closed_at
status: open | completed | failed | superseded
base_revision
workspace_digest
handoff_id
```

用途：

- 隔离同一阶段多次重跑；
- 让 CheckResult、Evidence、Patch 归属于明确的尝试；
- 避免“重跑后旧证据混入新结论”。

## 4. Workspace

### 4.1 布局

```text
<state_dir>/
  server.json
  audit.jsonl
  locks/
  knowledge/index.json       # 已加载知识包的条目索引
  projects/<project-id>/env.json
  workspaces/<workspace_id>/
    workspace.json
    entrypoint-manifest.json
    flow/
      events.jsonl
      state.json
      flow.lock
    jobs/<job_id>/
      job.json
      job.log
      result.json
      <entrypoint outputs>
    artifacts.json
    patches/
      previews/<sha256>.diff
    toolchain/qat_axera/
      candidate/             # S3 本地 QAT.axera 候选源码
      versions/              # 登记后按补丁 ID 固定的源码快照
      patches/               # 前后指纹与变更文件
      active.json            # 当前快照绑定
    attempts/<attempt_id>/evidence/
    envs/
      qat/                   # uv 训练与导出环境
      axera/                 # uv 编译与仿真环境
    source/
      source-status.bin
      source.diff
      revisions/<source_digest>/
    patches/<patch_id>.json
    pkg/
```

`state_dir` 默认取源码根目录的相邻目录 `<项目目录名>-qat`。例如 `project/test.resNet` 的状态位于 `project/test.resNet-qat`。部署者可以在 Project TOML 显式设置其他状态目录。源码根目录及其子目录（包括 `tmp/`）不允许作为状态目录。

新 workspace 使用上述目录结构。早期 workspace 保留原有 journal、证据和 Job 路径，加载时兼容两种布局，既有 Handoff 的证据引用保持有效。

S1 默认由 Agent 用 uv 在当前 workspace 的 `envs/` 下安装。环境与 `pkg/` 同级，源码 digest 只计算 `pkg/`。使用 Conda 时，Project 直接配置已有 Conda 环境的解释器路径。

### 4.2 创建策略

| 条件 | 默认 |
|---|---|
| Git + clean | `git_worktree` |
| Git + dirty | `copy` 或 `snapshot` |
| 无 Git | `copy` |
| 显式 `git_worktree` + dirty | `source_dirty` |
| `in_place` | 仅显式确认 + 可回滚 |

### 4.3 digest

```text
digest = sha256(sorted("path\0sha256(content)"))
```

排除：

```text
.git/
runs/
缓存目录
大文件 symlink 目标
Practice workspace.exclude
```

记录时机：

- workspace 创建；
- patch 应用/回滚；
- 阶段进入；
- Action 结束。

校验时机：

- Gate 前；
- 写 Action 前；
- patch 前。

不一致：

```text
workspace_modified_outside_mcp
```

可选择 `qat_patch_import` 收编或还原。

## 5. Job

### 5.1 启动

- argv 数组，禁止 shell；
- `start_new_session=True`；
- 独立进程组；
- 默认在 Job 目录执行，项目入口使用 `{workspace}` 定位源码，用 `{job_dir}` 写出产物。依赖源码目录作为 cwd 的既有入口可在 Project TOML 中声明 `cwd = "workspace"`，仍需将产物写入 Job 目录；
- `cwd = "workspace"` 的 Job 在执行前和结束时比对源码清单。源码文件新增、删除或内容变化时，worker 将 Job 标为失败，并在 Job 日志记录变化的相对路径。结果登记仍校验当前工作区源码。
- stdout/stderr 写 `job.log`；
- `job.json` 记录 argv、cwd、env key、PID、PGID、start ticks。

### 5.2 状态

```text
created
queued
starting
running
cancelling
succeeded
failed
cancelled
lost
```

### 5.3 监控

- 轮询 PID + `/proc` starttime，防 PID 复用；
- 进程消失后读 `result.json`；
- 有结果 -> succeeded/failed；无结果 -> lost；
- Server 重启后 reconcile。

### 5.4 取消

```text
SIGTERM 进程组
  -> 等待 grace
  -> SIGKILL 进程组
```

取消不是回滚；已产生的产物保留并登记。

## 6. 并发与锁

| 锁 | 粒度 | 用途 |
|---|---|---|
| project lock | 一个 project | 防止同项目并发重任务 |
| workspace lock | 一个 workspace | 串行写事件/状态 |
| job lock | 一个 job | 状态更新 |
| patch lock | 一个 workspace | patch 串行 |

默认同一 GPU / 同一项目同时只跑一个重任务；排队策略可配置。

## 7. 证据与门禁

### 7.1 EvidenceRef

```text
evidence_id
kind
path
sha256
size
source: job | external | human
created_at
freshness: fresh | stale
```

### 7.2 GateVerdict

```text
verdict_id
stage
attempt
status: pass | fail | undetermined
required[]
failed[]
missing[]
rules_version
evidence_refs[]
created_at
```

### 7.3 ConfirmationRecord / Waiver

```text
ConfirmationRecord:
  confirmation_id
  checkpoints[]
  decisions[]
  signer
  reason
  evidence_hashes[]
  rule_version
  at

Waiver:
  waiver_id
  checkpoint
  reason
  acceptance
  signer
  evidence_refs[]
  at
```

约束：

- `undetermined` 不能算 pass；
- 缺证、待确认、规则未锁盘 -> `undetermined`；
- force 后失败项仍为 fail；
- waive 只接受单检查点，不推进阶段。

## 8. 失败与恢复

### 8.1 启动恢复

```text
1. 加载配置 / Practice / Adapter（fail fast）
2. 初始化 state_dir（schema migration）
3. 扫描 workspace：校验 workspace.json、manifest、事件链、重建投影
4. 扫描 attempts：关闭未完成 attempt 或标记 superseded
5. 扫描 jobs：reconcile
6. 校验 evidence / gate verdict
7. 重建队列
8. 接受请求
```

### 8.2 Job reconcile

| 状态 | 条件 | 动作 |
|---|---|---|
| running | PID 存活 + starttime 匹配 | 重新挂接 |
| running | PID 消失 | 读 result.json；无则 lost |
| starting | PID 存在 | 视为 running |
| starting | PID 不存在 | lost |
| cancelling | 进程存活 | 补 SIGKILL |
| cancelling | 进程消失 | cancelled |

### 8.3 事件修复

Job 完成但事件未写：

- 读 `job.json` / `result.json`；
- 补写 `checkpoint_finished` / `step_finished`；
- `actor=system`、`payload.recovered=true`；
- 写 audit，不静默修复。

## 9. 安全

- 无 `run_shell`；
- argv 数组；
- 路径白名单 / realpath / symlink 检查；
- env 只记录键名，不记录值；
- 日志脱敏；
- confirm / nonce；
- force / waive human-only；
- 工具返回内容视为不可信数据；
- 审计记录工具、参数摘要、结果状态。

## 10. P0 / P1 运行时差异

| 能力 | P0 | P1 |
|---|---|---|
| 事件 seq + 基本校验 | 是 | 是 |
| 完整哈希链 | 否 | 是 |
| 幂等重放 | 否 | 是 |
| Attempt | 是 | 是 |
| EvidenceRef / GateVerdict | 是 | 是 |
| 基本 reconcile | 是 | 完整 |
| HTTP / MRTR | 否 | 是 |
| 多 Practice | 否 | 否 |

## 11. 相关文档

- [03-stages.md](03-stages.md)
- [04-ptq.md](04-ptq.md)
- [05-domain.md](05-domain.md)
- [06-mcp.md](06-mcp.md)
- [07-verification.md](07-verification.md)
- [08-roadmap.md](08-roadmap.md)
