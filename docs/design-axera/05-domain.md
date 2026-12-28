# 05 领域对象与契约

- 状态：Draft v0.2
- 上级文档：[README.md](README.md)
- 相关：[02-architecture.md](02-architecture.md)、[03-stages.md](03-stages.md)、[06-mcp.md](06-mcp.md)

## 1. 对象全景

```text
Project
  └── ModelSpec / Profile / Adapter
        └── Workspace
              ├── Attempt
              ├── FlowEvent
              ├── Job ── Artifact / EvidenceRef
              ├── CheckResult
              ├── Finding
              ├── PatchBundle
              ├── GateVerdict
              ├── ConfirmationRecord / Waiver
              └── HandoffEnvelope ── next stage
```

## 2. Project

```python
@dataclass(frozen=True)
class Project:
    id: str
    name: str
    root: Path
    python: Path
    adapter: str
    practice: str
    entrypoints: dict[str, str]
    capabilities: tuple[str, ...]
    default_profile: str | None
    env_keys: tuple[str, ...]
    max_concurrent_heavy_jobs: int
```

规则：

- `root` 必须存在；
- `python` 必须可执行；
- `adapter` 必须实现 `QatAdapter`；
- `practice` 当前固定 `qat-axera`；
- 加载失败 fail fast。

## 3. ModelSpec

```python
@dataclass(frozen=True)
class ModelSpec:
    id: str
    family: str
    variant: str
    task: str
    config: dict[str, Any]
    checkpoint: Path | None
    input_spec: dict[str, Any]
    declared_tags: tuple[str, ...]
    expected_contract: Contract
    baseline: dict[str, Any] | None
```

规则：

- 一个 ModelSpec = 一个模型 variant；
- 一个 run 只使用一个 ModelSpec；
- 项目/Adapter 提供变体及适用的关键模块类型、连接约束，供 S2 对照实际 FP32 模型；样例输入来自 `input_spec`；
- `model_spec_hash` 进入 Handoff、CheckResult、PatchBundle；
- 多型号不支持同一 run 并行。

## 4. Practice / Profile

### 4.1 Practice

```text
practice.yaml
stages/s1.yaml ... s7.yaml
transitions.yaml
patch-scopes.yaml
finding-codes.yaml
knowledge/
templates/
```

Practice 是数据，不是代码。

### 4.2 Profile

```python
@dataclass(frozen=True)
class Profile:
    id: str
    required_metrics: tuple[str, ...]
    tolerances: dict[str, float]
    qat: dict[str, Any]
    ptq: dict[str, Any]
    evaluation: dict[str, Any]
    toolchain: dict[str, Any]
```

Profile 负责具体阈值和参数；core 不解释业务指标。

## 5. Workspace

```python
class WorkspaceMode(str, Enum):
    GIT_WORKTREE = "git_worktree"
    COPY = "copy"
    SNAPSHOT = "snapshot"
    IN_PLACE = "in_place"

@dataclass(frozen=True)
class SourceState:
    base_rev: str | None
    source_dirty: bool
    dirty_files: tuple[str, ...]
    dirty_diff_sha256: str | None
    snapshot_rev: str | None

@dataclass
class Workspace:
    workspace_id: str
    project: str
    mode: WorkspaceMode
    path: Path
    source: SourceState
    entrypoints: dict[str, EntrypointBinding]
    dataset_path: str | None
    env_fingerprint: str
    entrypoint_manifest: EntrypointManifest | None
    symlinks: tuple[str, ...]
    patch_bundles: list[str]
    status: Literal["active", "archived", "broken"]
    digest: str | None
    digest_updated_at: str | None
    created_at: str
    expires_at: str | None
```

规则：

- `path` 必须在 `state_dir` 下；
- `state_dir` 不得在 project root 内；
- 缺少 entrypoint 不阻塞创建，由 S1 补齐；
- digest 变化按越界修改处理。

## 6. Job / JobResult

```python
@dataclass
class Job:
    job_id: str
    project: str
    operation: str
    purpose: str | None
    stage: str | None
    workspace_id: str | None
    status: JobStatus
    argv: list[str]
    cwd: Path
    env_keys: list[str]
    pid: int | None
    pgid: int | None
    process_start_ticks: int | None
    exit_code: int | None
    started_at: str | None
    finished_at: str | None
    result: JobResult | None
    artifacts: list[str]
    error: ErrorInfo | None
    env_fingerprint: str | None
    metadata: dict[str, Any]
```

`JobStatus`：

```text
created / queued / starting / running / cancelling
succeeded / failed / cancelled / lost
```

规则：

- argv 数组；
- 禁止 shell；
- 独立进程组；
- stdout/stderr 写日志；
- 状态查询要校验 PID/starttime/result/artifacts。

## 7. CheckResult

```python
@dataclass
class CheckResult:
    check_id: str
    workspace_id: str
    attempt: int
    checkpoint_id: str
    status: Literal["pass", "fail", "skip", "error", "not_applicable"]
    severity: Literal["info", "warning", "error", "blocker"]
    blocking: bool
    rules: list[RuleResult]
    metrics: dict[str, Any]
    evidence: dict[str, Any]
    provenance: Literal["runner", "external"]
    started_at: str
    finished_at: str
```

规则：

- `status=pass` 才能作为 Gate 证据；
- `skip` / `not_applicable` 必须显式声明原因；
- `error` 默认按 blocking 处理；
- 结果绑定 `env_fingerprint` / `workspace_digest`；
- 指纹变化 -> stale。

## 8. Finding

`design-axera` 复用 `docs/design-v2/15-finding-codes.md` 作为 Finding code 注册表；
AXERA practice 新增 code 必须登记到该表或 practice-local registry，不允许只在 detailed 文档出现。
MCP 写入新 CheckResult 前根据内置及当前 Practice 的 `finding-codes.yaml` 校验 Finding code，并接受项目 Adapter 的私有 `adapter_*` 码。`agent_*` 属于 Agent 和人工记录。Job 返回未注册的 code 或 `agent_*` 时，MCP 记录 `status=error`，在证据的 `evidence.reason` 中写入 `unregistered_finding_code`，保留原 Job 证据。该 CheckResult 不登记 Finding。产物校验提供领域 Finding code，MCP 工具错误码用于描述调用失败。

```python
@dataclass(frozen=True)
class Finding:
    finding_id: str
    code: str
    severity: Literal["info", "warning", "error", "blocker"]
    source: Literal["runner", "external", "agent", "human"]
    scope: Literal["model_forward", "network_structure",
                   "framework_runtime", "export_pipeline", "config"] | None
    config_scope: Literal["pt2e_quantizer", "runtime", "export_convert"] | None
    repair_target: Literal["source", "pt2e_graph", "toolchain",
                           "export_pipeline", "config"] | None
    scope_reclassified_from: str | None
    repair_target_reclassified_from: str | None
    diagnosis_id: str | None
    origin_stage: str
    title: str
    detail: str
    model_id: str | None
    model_spec_hash: str | None
    handoff_id: str | None
    contract_revision: int | None
    graph_context: str | None
    source_mapping: Literal["mapped", "unmapped", "not_applicable"]
    location: Location | None
    evidence: dict[str, Any]
    symptoms: list[str]
    structure_tags: list[str]
    recommended_recipes: list[str]
    knowledge_refs: list[str]
    status: Literal["open", "planned", "applied", "verified", "dismissed"]
    dedupe_key: str
    semantic_change: bool
    deferred_to_stage: str | None
    verified_by: str | None
    verified_at: str | None
    dismissed_by: str | None
    dismiss_reason: str | None
    dismissed_at: str | None
    invalidated: bool
    invalidated_at: str | None
    invalidated_reason: str | None
    created_at: str
    updated_at: str
```

规则：

- `source=agent|human` 不能作为 Gate 证据；
- `severity=blocker` 只由 runner 产生；
- 非 patch Finding：`scope=None` / `repair_target=None`，状态只用 open/dismissed；
- 去重键包含 scope / repair_target / code / location / recipe；
- 失效用 `invalidated=true`，不删除。

## 9. PatchBundle

```python
@dataclass(frozen=True)
class PatchBundle:
    patch_bundle_id: str
    workspace_id: str
    scope: str
    config_scope: Literal["pt2e_quantizer", "runtime", "export_convert"] | None
    recipe_id: str | None
    binding_id: str | None
    pre_state: SourceState
    post_state: SourceState
    diff_path: Path
    patch_sha256: str
    semantic_change: bool
    contract_change: bool
    contract_revision_after: int | None
    finding_ids: list[str]
    checks: list[PatchCheck]
    status: Literal["proposed", "applied", "verified", "failed", "reverted"]
    origin: Literal["recipe", "agent", "out_of_band"]
    created_at: str
```

规则：

- `origin=recipe` 时 recipe/binding 必填；
- `origin=agent|out_of_band` 时 recipe/binding 为 null；
- `pre_state` 必须是真实应用前状态；
- `checks[]` 是验证状态唯一来源；
- `semantic_change` 决定是否 patch_baseline；
- `contract_change` 必须递增 contract revision。

## 10. Attempt

```python
@dataclass(frozen=True)
class Attempt:
    attempt_id: str
    stage: str
    attempt_no: int
    status: Literal["open", "completed", "failed", "superseded"]
    base_revision: str | None
    workspace_digest: str
    handoff_id: str | None
    opened_at: str
    closed_at: str | None
```

规则：

- 每次阶段重入创建新 Attempt；
- 旧 Attempt 标记 superseded；
- CheckResult / Evidence 必须归属 Attempt；
- GateVerdict 绑定 Attempt。

## 11. EvidenceRef / GateVerdict

```python
@dataclass(frozen=True)
class EvidenceRef:
    evidence_id: str
    kind: str
    path: Path
    sha256: str
    size: int
    source: Literal["job", "external", "human"]
    freshness: Literal["fresh", "stale"]
    created_at: str

@dataclass(frozen=True)
class GateVerdict:
    verdict_id: str
    stage: str
    attempt_id: str
    status: Literal["pass", "fail", "undetermined"]
    required: list[str]
    failed: list[str]
    missing: list[str]
    rule_version: str
    evidence_refs: list[str]
    created_at: str
```

规则：

- `undetermined` 不能算 pass；
- Gate 时复算证据 hash；
- 证据缺失/过期 -> undetermined；
- 失败项保持 fail，不因 force 改写。

## 12. ConfirmationRecord / Waiver

```python
@dataclass(frozen=True)
class ConfirmationRecord:
    confirmation_id: str
    checkpoints: list[str]
    decisions: dict[str, Literal["pass", "fail"]]
    signer: str
    reason: str
    evidence_hashes: list[str]
    rule_version: str
    at: str

@dataclass(frozen=True)
class Waiver:
    waiver_id: str
    checkpoint: str
    reason: str
    acceptance: dict[str, Any]
    signer: str
    evidence_refs: list[str]
    at: str
```

规则：

- signer 必须是人类/受信通道；
- Agent 只能提议；
- confirm / waive 都写 audit；
- waive 不推进阶段。

## 13. Artifact

```python
@dataclass(frozen=True)
class Artifact:
    artifact_id: str
    workspace_id: str
    job_id: str | None
    kind: Literal["checkpoint", "onnx", "onnx_slim", "axmodel",
                  "config", "metrics", "report", "log", "other"]
    path: Path
    size: int
    sha256: str | None
    origin: Literal["job", "external"]
    metadata: dict[str, Any]
    created_at: str
```

规则：

- 路径校验；
- `sha256=None` 不得用于绑定；
- external 只由 `qat_artifact_attach` 产生；
- 文件被替换 -> stale。

## 14. Contract

```python
@dataclass(frozen=True)
class Contract:
    schema_version: int
    revision: int
    contract_sha256: str
    expected_contract: ExpectedContract

@dataclass(frozen=True)
class ExpectedContract:
    schema_version: int
    task: str
    shape_policy: Literal["fixed", "symbolic", "derived"]
    inputs: list[TensorSpec]
    outputs: list[TensorSpec]
    meta: dict[str, Any]

@dataclass(frozen=True)
class TensorSpec:
    name: str
    index: int
    shape: list[int | str]
    dtype: str
    dynamic_axes: dict[str, str] | None
    role: str | None
```

规则：

- Contract 描述部署接口；
- 输出接口变化 -> revision 递增；
- contract 变化使 baseline / handoff / S3–S7 失效；
- S2 创建，S3/S4/S6 只能校验或显式 change。

## 15. QatScope

```python
@dataclass(frozen=True)
class QatScopeProposal:
    proposal_id: str
    knowledge_id: str
    knowledge_version: int
    applies_to: ScopeSelector
    include_modules: tuple[str, ...]
    exclude_modules: tuple[str, ...]
    exclude_roles: tuple[str, ...]
    forward_change: bool
    required_recipe: str | None
    priority: int
    reasons: tuple[str, ...]

@dataclass(frozen=True)
class QatScope:
    schema_version: int
    qat_scope_id: str
    model_id: str
    model_spec_hash: str
    source_state: SourceState
    include_modules: tuple[str, ...]
    exclude_modules: tuple[str, ...]
    exclude_roles: tuple[str, ...]
    forward_change: bool
    patch_bundle_id: str | None
    contract_revision: int
    scope_sha256: str
    scope_attempt: int
    selected_from: str | None
    candidates: tuple[str, ...]
    created_at: str
```

规则：

- QatScope 是量化过滤器，不是子模型；
- forward_change 需要 PatchBundle；
- 无 knowledge 时默认 full model，排除已声明 pre/post；
- 选择顺序：显式 > knowledge priority > 范围大 > id；
- 只在 scope 相关失败时缩小；
- scope 变化使 S3–S7 失效。

## 16. HandoffEnvelope

```python
@dataclass(frozen=True)
class HandoffEnvelope:
    schema_version: int
    handoff_id: str
    handoff_sha256: str
    stage: str
    project_id: str
    workspace_id: str
    source_state: SourceState
    workspace_digest: str
    env_fingerprint: str
    toolchain: ToolchainRef
    dataset: DatasetRef | None
    model: ModelRef | None
    checkpoint: CheckpointRef | None
    contract: Contract | None
    qat_scope: QatScope | None
    ptq: PTQResult | None
    best_selection: S5BestSelection | None
    lineage: list[str]
    payload: dict[str, Any]
    created_at: str
```

规则：

- 不可变；
- 下一阶段 `handoff_in` 校验 hash / model / checkpoint / contract / checks；
- 变化使旧 handoff invalidated；
- S2 携带 QatScope；S3 携带 PTQResult；S4 继续携带 PTQ 引用；S5 携带 best + best_selection；S6 携带 final。
- S2 的 `payload.model_structure` 携带当前 `s2.model_structure` 的 `check_id` 和 `evidence_refs`。S3 入口校验引用的新鲜度及其与 workspace、ModelSpec、checkpoint 和 Contract 的绑定。
- S2 的 `dataset` 引用带有 `validated_coverage` 的 `s2.dataset` CheckResult。该字段包含验证协议、清单路径与 SHA-256，以及两个划分各自的样本数和样本 ID 集合摘要。S5 和 S7 按同一 CheckResult 核对各自的实际覆盖。

## 17. DeliveryStatus 与 S7Report

`FlowContext.delivery_status`：

```text
in_progress
core_delivered
sim_verified
board_verified
```

规则：

- `core_delivered`：S1–S6 完成，S7 未完成/blocked；
- `sim_verified` / `board_verified`：S7 通过后写入；
- `core_delivered` 不生成 S7Report，生成 CoreDeliveryReport；
- S7Report 只记录已完成的 S7 评测。

```python
@dataclass(frozen=True)
class S7Report:
    schema_version: int
    report_id: str
    report_sha256: str
    stage: str
    s6_handoff_id: str
    requested_mode: Literal["auto", "board", "simulation"]
    resolved_mode: Literal["board", "simulation"]
    resolution_reason: str
    authoritative_source: Literal["board", "axnn_sim"]
    final_status: Literal["sim_verified", "board_verified"]
    axmodel: dict[str, Any]          # 来自 S6Handoff 的最终 AXModel
    conversion: dict[str, Any] | None # S6 转换报告引用
    evaluation: EvaluationReport
    metrics: dict[str, Any]
    validation_coverage: dict[str, Any] | None
    fp32_reference: dict[str, Any] | None
    qat_reference: dict[str, Any] | None
    comparisons: dict[str, Any]
    lineage: list[str]
    warnings: list[str]
    created_at: str
```

规则：

- `final_status` 只能取 `sim_verified` / `board_verified`；
- `axmodel` 必须来自 S6Handoff；S7 不重新转换；
- `conversion` 引用 S6 `s6.convert_axmodel` 的转换报告；
- `sim_verified` 不等于 `board_verified`；
- 两者都必须绑定 AXModel hash；
- 全量验收报告的 `validation_coverage` 包含 S2 CheckResult ID、评测清单路径与 SHA-256、验证样本数及其 ID 集合摘要。升级前的历史报告可以没有该字段。
- 无硬件无仿真时 S7 blocked，不生成 S7Report，flow 保持 `core_delivered`。

### 17.1 S7Diagnosis

S7 失败后生成诊断记录：

```python
@dataclass(frozen=True)
class S7Diagnosis:
    diagnosis_id: str
    s7_handoff_id: str
    failure_checkpoint: str
    failure_check_id: str
    category: Literal["s2", "s3", "s4", "s5", "s6", "s7"]
    ptq_metric_ref: str | None     # s3.ptq_baseline 的 check_id；S7 诊断直接读取
    evidence_refs: list[str]
    knowledge_refs: list[dict[str, Any]]
    knowledge_route_event_id: str | None
    candidate_transitions: list[str]
    recommended_transition: str | None
    analysis: dict[str, Any]
    created_by: str
    created_at: str
```

规则：

- S5 先通过 `s5.diagnose` 生成 `S5Diagnosis`，再走 manual route。
- S7 必须先诊断，再 `qat_flow_route`。
- `ptq_metric_ref` 指向 `s3.ptq_baseline`；S7 诊断直接读取 S3，不经过 S2。
- 诊断不是 Gate；它只提供候选路由。
- 路由需要 human confirm。

### 17.2 S5Diagnosis

```python
@dataclass(frozen=True)
class S5Diagnosis:
    diagnosis_id: str
    s5_handoff_id: str
    failure_checkpoint: str
    failure_check_id: str
    category: Literal["s2", "s3", "s4", "s5"]
    suspected_cause: Literal[
        "data", "baseline", "contract", "qat_scope",
        "ptq", "quant_config", "graph", "toolchain",
        "training_config", "checkpoint", "environment", "unknown"
    ]
    evidence_refs: list[str]
    knowledge_refs: list[dict[str, Any]]
    knowledge_route_event_id: str | None
    candidate_transitions: list[str]
    recommended_transition: str | None
    analysis: dict[str, Any]
    created_by: str
    created_at: str
```

规则：

- `category=s5` 表示留在 S5 修训练配置 / 脚本；
- `category=s2/s3/s4` 只能匹配对应的 manual route；
- S5 route 必须带 `diagnosis_id`，且类别匹配；
- `s5.diagnose` 是 info checkpoint，不进 Gate。

## 18. CoreDeliveryReport

当 S1–S6 完成但 S7 未完成/blocked：

```python
@dataclass(frozen=True)
class CoreDeliveryReport:
    schema_version: int
    report_id: str
    report_sha256: str
    s6_handoff_id: str
    delivery_status: Literal["core_delivered"]
    s7_status: Literal["not_run", "blocked", "failed"]
    artifacts: dict[str, str]      # best.pt / final ONNX / Pulsar2 config / final AXModel
    checks: list[str]              # S1–S6 GateVerdict / CheckResult
    warnings: list[str]            # 未做 S7 评测
    created_at: str
```

规则：

- 不是 S7Report；
- 不包含评测结论；
- 必须写 warning：`not_sim_verified` / `not_board_verified`；
- 不能用于冒充 `sim_verified` / `board_verified`。

## 19. 补充契约

### 19.1 TransitionRule

```python
@dataclass(frozen=True)
class TransitionRule:
    id: str
    from_stage: str
    on: Literal["gate_passed", "gate_failed", "checkpoint_failed",
                "handoff_invalidated", "handoff_probe_unavailable", "manual"]
    when: str | None
    to_stage: str
    priority: int
    manual: bool
    require_confirm: bool
    requires_diagnosis: bool
    diagnosis_category: str | None
    reason: str
```

规则：

- `manual=true` 不参与自动求值，只能由 `qat_flow_route` 调用；
- `on=manual` 时 `when` 可省略；
- `on=handoff_probe_unavailable` 必须由操作员签署，执行前重新检查探测仍不可用。
- S5/S7 的跨阶段路由必须是 manual；
- `requires_diagnosis=true` 时必须传 `diagnosis_id`；
- `diagnosis_category` 必须与 `S5Diagnosis.category` / `S7Diagnosis.category` 一致；
- 自动 route 与 manual route 都写 Decision。

### 19.2 Decision

```python
@dataclass(frozen=True)
class Decision:
    decision_id: str
    action: Literal["route", "retry", "confirm", "force", "waive", "skip"]
    from_stage: str | None
    to_stage: str | None
    transition_id: str | None
    diagnosis_id: str | None
    reason: str
    signer: str | None
    evidence_refs: list[str]
    at: str
```

规则：

- `route` 必须带 `transition_id`；
- S7 route 必须带 `diagnosis_id`；
- `force` / `waive` / `confirm` 必须有 signer；
- Decision 进入事件与审计。

### 19.3 PTQResult

```python
@dataclass(frozen=True)
class PTQResult:
    schema_version: int
    check_id: str
    quant_config_path: str
    quant_config_sha256: str
    calibration_manifest: dict[str, Any]
    ptq_metrics: dict[str, Any]
    fp32_reference: dict[str, Any]
    drop: dict[str, Any]
    ptq_checkpoint: str | None
    ptq_checkpoint_sha256: str | None
    verdict: Literal["acceptable", "qat_required", "failed"]
    warm_start: bool
    attribution: dict[str, Any]
```

规则：

- 由 `s3.ptq_baseline` 产生；
- S3Handoff / S4Handoff 必须携带或引用；
- `calibration_manifest.disjoint_from_eval=true` 是硬条件；
- S5 读取 `warm_start` / `ptq_checkpoint`。

### 19.4 S5BestSelection

```python
@dataclass(frozen=True)
class S5BestSelection:
    selected_checkpoint: str
    selected_metric: str
    direction: Literal["max", "min"]
    candidates: list[dict[str, Any]]
    tie_break: list[str]
    training_check_id: str
    selected_sha256: str
    relative_to_ptq: dict[str, Any] | None = None
    relative_to_fp32: dict[str, Any] | None = None
```

规则：

- `s5.best_checkpoint` 记录正式训练的 CheckResult ID 和选择结果，S5 Handoff 显式绑定 `best.pt`；
- candidates 至少包含 checkpoint、metric 以及可比较的 epoch 或全局 step；
- 按项目声明的指标和优化方向确定最优，指标相同时选较早 epoch，再按全局 step 选择；
- 与 PTQ / FP32 的对比可选，但推荐记录；
- 选择规则由 Practice/Profile 定义，MCP 记录证据。

### 19.5 FlowContext

```python
@dataclass(frozen=True)
class FlowContext:
    workspace_id: str
    practice: str
    current_stage: str
    stage_status: str
    attempt: int
    stages: dict[str, str]
    gate: dict[str, Any]
    blocked_reasons: list[dict[str, Any]]
    allowed_actions: list[dict[str, Any]]
    knowledge_refs: list[dict[str, Any]]
    patches: dict[str, Any]
    delivery_status: Literal["in_progress", "core_delivered",
                             "sim_verified", "board_verified"]
    last_seq: int
    updated_at: str
```

### 19.6 ReportRef

```python
@dataclass(frozen=True)
class ReportRef:
    report_id: str
    kind: Literal["s7", "core_delivery", "s7_diagnosis"]
    artifact_id: str
    sha256: str
    stage: str
    status: str
    created_at: str
```

规则：

- `s7` -> S7Report；
- `core_delivery` -> CoreDeliveryReport；
- `s7_diagnosis` -> S7Diagnosis；
- 通过 `qat://reports/{workspace_id}/...` 读取。

### 19.7 Actor / Signer

```python
@dataclass(frozen=True)
class Actor:
    type: Literal["agent", "human", "system"]
    id: str
    signer_token_id: str | None
```

规则：

- `force` / `waive` / `confirm` 的 `type` 必须是 `human`；
- `signer_token_id` 由 CLI/受信通道签发；
- MCP 通道只能发起请求，不能完成 human 签名；
- P0 可以使用固定身份 + 审计；P1 接入真实身份。

## 20. 统一响应

成功：

```json
{
  "ok": true,
  "flow": {},
  "data": {},
  "warnings": []
}
```

失败：

```json
{
  "ok": false,
  "flow": {},
  "error": {
    "code": "gate_blocked",
    "message": "...",
    "details": {},
    "retryable": true,
    "suggested": []
  }
}
```

判据：

- 执行失败 -> `ok=false`；
- 检查执行成功但结论失败 -> `ok=true`，结论在 flow/data；
- Gate 未通过 -> `ok=true` + `flow.gate.passed=false`。

## 21. 相关文档

- [03-stages.md](03-stages.md)
- [04-ptq.md](04-ptq.md)
- [06-mcp.md](06-mcp.md)
- [07-verification.md](07-verification.md)
