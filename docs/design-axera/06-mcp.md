# 06 MCP 接口

- 状态：Draft v0.2
- 上级文档：[README.md](README.md)
- 相关：[03-stages.md](03-stages.md)、[05-domain.md](05-domain.md)

## 1. 协议目标

优先按 MCP `2026-07-28` 设计：

- 无状态；
- 不使用 `initialize` 握手；
- 不使用 `Mcp-Session-Id`；
- 不使用 Sampling / Roots / Logging；
- 使用 `server/discover` 作为 init 入口暴露能力与**完整 QAT 流程**；
- 结果带 `resultType`；
- 资源带 `ttlMs` / `cacheScope`；
- 需要人机往返时使用 MRTR；
- 长任务使用 Tasks 扩展或 `job_id` 轮询。

SDK 是否完整支持以实现前验证为准；工具契约不依赖 SDK 内部细节。

### 1.1 MCP Init 流程下发（`server/discover`）

按“**MCP 为工具箱与门禁，Agent 为调用者**”的设计，Agent 在建立连接、调用 `server/discover`（MCP init）时即可拿到整套 QAT 流程定义，无需内置流程知识，也不必等报错再摸索：

Python MCP SDK 2.3.0 按协议模型序列化发现结果。标准字段使用 `supportedVersions`、`capabilities`、`resultType`、`ttlMs` 和 `cacheScope`。项目的流程扩展位于 `_meta["io.github.qat-mcp/discovery"]`。以下示例省略了其余阶段细节。

```json
{
  "supportedVersions": ["2026-07-28"],
  "capabilities": {"tools": {}, "resources": {}},
  "resultType": "complete",
  "ttlMs": 600000,
  "cacheScope": "private",
  "_meta": {
    "io.modelcontextprotocol/serverInfo": {"name": "mcp-axera", "version": "0.1.0"},
    "io.github.qat-mcp/discovery": {
      "bootstrap": {
        "tool": "qat_flow_start",
        "required_before": "qat_flow_advance",
        "alternatives": ["qat_workspace_create"]
      },
      "run_scope": "one project, one model, one MCP run",
      "practice": {
        "id": "qat-axera",
        "version": "0.2.0",
        "entry_stage": "s1_env_setup",
        "final_stages": ["s7_evaluate"],
        "resource_uri": "qat://practice/qat-axera"
      },
      "workflow": {
        "stage_order": [
          "s1_env_setup", "s2_baseline_validation", "s3_prepare_ptq",
          "s4_structure_smoke", "s5_qat", "s6_export_final", "s7_evaluate"
        ],
        "stages": [
          {
            "id": "s1_env_setup",
            "name": "环境与工作区",
            "entry": {"handoff_required": false},
            "subflows": [],
            "checkpoints": [],
            "gate": {"required": [], "allow_force": false, "human_confirm": []}
          }
        ],
        "transitions": []
      }
    }
  }
}
```

规则：

- `workflow.stages[]` 必须完整包含 S1–S7 每个 Stage 的 `entry`、`subflows`（含步骤及对应工具箱工具/检查点）、`checkpoints` 与 `gate`（必需检查点、`allow_force`、`human_confirm` 要求）；
- `subflows[].id` 和有序 `steps` 由 Practice 声明。MCP 步骤提供 `tool`，检查步骤同时提供 `checkpoint`。Agent 步骤提供 `action`，如 `install_dependencies` 或 `analyze_failure`。`when` 由 Agent 根据当前证据求值。Handoff 由显式调用 `qat_flow_advance` 生成。
- S2 使用同一蓝图结构。步骤的 `arguments` 提供固定工具参数，调用方按细分步骤补充当前 workspace 和 Job ID。FP32 基线由 `qat_eval(mode=float)` 启动，float ONNX 预检由 `qat_export(purpose=float_precheck, opset=21)` 启动。
- `workflow.transitions[]` 包含允许的阶段转移与回流规则（区分自动匹配与 `manual: true`）；
- 若客户端协议层无法在 `server/discover` 一次承载完整大 JSON，至少返回 `stage_order`、`gate` 摘要与 `practice.resource_uri`，Agent 在执行任何动作前读取 `qat://practice/{id}` 获取全量定义（两者等价）；
- Agent 拿到流程后，按当前 Stage 调用工具箱工具完成准备/训练/评估/导出/检查，再调用 `qat_flow_advance` 请求过 Gate 进入下一 Stage。

S1–S7 均发布 `action: analyze_failure` 和 `when: failure_knowledge_insufficient`。Agent 从 `qat_flow_status` 找到当前 Attempt 的失败 CheckResult，再从 `qat_flow_history` 获取 `trigger` 为 `check_failed`，且 `source_check_id`、`attempt_id` 与该检查一致的 `knowledge_routed` 事件。`payload.needs_agent_analysis` 为 `true` 时执行该动作。无结果或仅有通用条目时，该字段为 `true`。MCP 根据 `knowledge_refs[].reasons` 中的 `rule_match`、`finding_match`、`symptom_match`、`structure_overlap` 判断是否匹配具体失败证据。历史事件若缺少该字段，Agent 按相同规则读取 `reasons`。通用条目仍保存在结果中。

Agent 查看 CheckResult 的证据、关联 Job 的状态和日志、报告及上游 Handoff，给出可定位到证据的原因、待验证假设和下一步。S5/S7 的诊断子流程在归因就绪时调用 `qat_flow_diagnose`，登记失败检查、候选回退归属及证据。项目声明诊断入口时，Agent 可运行该入口以补充证据。修复后可重跑检查或请求重试，跨阶段回流仍按现有证据和确认规则办理。Gate 仍消费已登记的检查证据。

## 2. 工具分类

| 类别 | 语义 | 是否改流程状态 | 例子 |
|---|---|---|---|
| Flow（Gate 与推进） | 校验 Gate 并推进、回退、重试、确认 | 是 | `qat_flow_advance`、`qat_flow_confirm` |
| Action（工具箱） | 实际干活：建 workspace、跑训练/评估/导出/转换、打补丁、跑检查 | 是（产生 Job/CheckResult/PatchBundle） | `qat_workspace_create`、`qat_train`、`qat_checkpoint_run` |
| Observation（观测） | 只读：查询项目、状态、日志、产物、报告 | 否 | `qat_job_status`、`qat_findings` |

特例：

- `qat_checkpoint_run`：执行检查，属 Action，但不推进阶段；
- `qat_checkpoint_record`：注入外部结果，属 Action，仅 S7 使用。

## 3. 工具清单

### 3.1 Flow

```text
qat_flow_start
qat_flow_status
qat_flow_advance
qat_flow_retry
qat_flow_route
qat_flow_diagnose
qat_flow_confirm
qat_flow_force
qat_flow_waive
qat_flow_run_subflow
qat_flow_history
```

### 3.2 Action

```text
qat_workspace_create
qat_workspace_list
qat_workspace_close
qat_workspace_refresh
qat_entrypoint_scaffold
qat_entrypoint_status
qat_train
qat_eval
qat_export
qat_test
qat_convert
qat_quant_domain_profile
qat_error_profile
qat_checkpoint_run
qat_checkpoint_record
qat_patch_plan
qat_patch_apply
qat_patch_revert
qat_patch_import
qat_axera_toolchain_patch
qat_finding_record
qat_artifact_attach
qat_job_cancel
```

### 3.3 Observation

```text
qat_projects
qat_profiles
qat_resolve_config
qat_checkpoint_results
qat_findings
qat_job_status
qat_job_logs
qat_list_jobs
qat_list_artifacts
qat_list_reports
qat_get_report
qat_knowledge_search
```

## 4. 统一响应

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
- 检查成功但结论失败 -> `ok=true`；
- Gate 未通过 -> `ok=true` + `flow.gate.passed=false`。

## 5. Flow 工具契约

stdio 的人工门禁工具沿用回退使用的 OpenSSH 签名通道。预览载荷绑定当前 Attempt、流程序号、检查结果和证据哈希。提交签名时按当前状态重算。Force 只接受 Practice 明确标记的失败检查，其他必需证据仍须通过。Waive 记录到检查点，Confirm 记录人工结论。Runner 原判定保留在 CheckResult。

### 5.1 `qat_flow_status`

输入：

```text
workspace_id
rebuild?
include_checkpoint_results?
```

输出：完整 `FlowContext`。

### 5.2 `qat_flow_advance`

定位：**Stage Gate 验收与推进入口**（不代跑业务训练/评估/导出/转换动作）。Agent 通过工具箱完成当前 Stage 所需动作与检查后，调用本接口申请过 Gate 进入下一 Stage。

输入：

```text
workspace_id
run_assertion_checks?   # 默认 false；true 时仅允许补跑无副作用的同步断言类检查点（不触发 train/eval/export/convert Job）
idempotency_key?
based_on_seq?
```

行为：

1. 若当前阶段尚未进入，按 `entry`（含上一阶段 `HandoffEnvelope`）校验并进入；
2. 校验 `workspace_digest` 与当前 `Attempt` 新鲜度（若存在未登记越界修改，返回 `workspace_modified_outside_mcp`）；
3. 若 `run_assertion_checks=true`，仅执行 `gate.required` 中缺失且属于纯断言/内置校验的同步 Checkpoint；**不自动执行任何业务 Subflow（如 `qat_train`、`qat_eval`、`qat_export`、`qat_convert`、`qat_patch_apply`）**；
4. 校验所有 `gate.required` 项的 `CheckResult`、`EvidenceRef` hash/freshness 及必要的 `ConfirmationRecord`（human-only）；
5. 计算 `GateVerdict`：
   - **passed**：写 `gate_evaluated(passed)` + 生成当前阶段 `HandoffEnvelope` + `stage_exited`，推进到下一 Stage；
   - **blocked / missing / undetermined**：停留在当前 Stage，写 `gate_evaluated(failed|undetermined)`，在 `flow.blocked_reasons` 与 `flow.allowed_actions` 中精确列出缺失的检查点及应调用的工具箱工具。

返回：

```text
passed / blocked / confirmation_required
```

### 5.3 `qat_flow_retry`

输入：

```text
workspace_id
target: stage | subflow | checkpoint
reason
based_on_seq?
```

行为：

- 失效目标结果；
- 创建新 Attempt；
- 写 Decision；
- 不绕过 Gate。

### 5.4 `qat_flow_route`

输入：

```text
workspace_id
transition_id
dry_run?
reason
confirm?
signer
diagnosis_id?   # S5/S7 manual 必填
```

stdio 实现由 Agent 显式选择已发布的 transition。服务端根据当前 CheckResult、Finding 或诊断校验是否可执行。预览使用 `dry_run: true`，返回目标、会失效的 Handoff、保留的上游 Handoff、当前 `based_on_seq` 及待签名内容。需要人工确认的转移使用部署者配置的 `[project].route_allowed_signers` OpenSSH 公钥清单。执行时提供 `based_on_seq`、`confirm: true`、`signer`、`expires_at` 和 SSH 签名 `signer_token`，签名绑定预览中的项目、模型、工作区、阶段、理由、证据和流程序号。Agent 可提交签名，私钥由受信操作员持有。

`qat_flow_diagnose` 可在 S5/S7 将 Agent 的归因登记为诊断，输入为 `workspace_id`、`failure_checkpoint`、`category`、`suspected_cause` 和 `reason`。诊断绑定当前失败证据；确认前再次校验。回退创建新 Attempt，裁剪有效 Handoff 链，在事件中保留历史并写入 Decision。

行为：

- 校验 transition 存在；
- 校验 from/to；
- `manual: true` 的 transition 只允许通过 `qat_flow_route` 调用，不参与自动求值；
- 校验 `require_confirm`；
- 写 Decision；
- dry_run 只返回代价。

S5 / S7 的跨阶段路由：

```text
S5 -> S2 / S3 / S4
S7 -> S3（默认）
S7 -> S2（仅 dataset / baseline / contract / QatScope 例外）
S7 -> S4 / S5 / S6 / S7（按诊断）
```

都需要：

```text
transition_id
reason
confirm
signer
diagnosis_id（S5 / S7）
```

S5/S7 的 manual transition 必须带 `diagnosis_id`，且
`S5Diagnosis.category` / `S7Diagnosis.category` 必须与 transition 的
`diagnosis_category` 一致；否则返回 `invalid_argument`。

`allowed_actions` 在 S5/S7 失败时返回候选 manual transition，而不是自动推进。

### 5.5 `qat_flow_confirm`

用途：正常语义确认。

输入：

```text
workspace_id
checkpoints[]
decisions  # object mapping checkpoint to pass or fail
reason
dry_run?
based_on_seq?
confirm?
signer?
signer_token?
expires_at?
```

行为：

- 只接受人类/受信通道；
- 写 ConfirmationRecord；
- 更新 Gate 语义项；
- 不改变 runner 结果。

### 5.6 `qat_flow_force`

输入：

```text
workspace_id
checkpoints[]
reason
dry_run?
based_on_seq?
confirm?
signer?
signer_token?
expires_at?
```

行为：

- 对指定的可 force 检查点登记例外。其余门禁已齐时立即推进，否则保留在当前阶段，待补齐后调用 advance；
- 失败项保持 fail；
- 写 Decision + audit；
- Agent 不能自签。

### 5.7 `qat_flow_waive`

输入：

```text
workspace_id
checkpoints[]
reason
acceptance
dry_run?
based_on_seq?
confirm?
signer?
signer_token?
expires_at?
```

行为：

- 接受单检查点不达标；
- 不推进阶段；
- 写 Waiver；
- 其余 required 仍需通过。

### 5.8 `qat_flow_run_subflow`

定位：**可选的阶段内组合快捷工具**。默认由 Agent 直接调用工具箱逐项执行；当需要按 Practice 声明一次性执行当前 Stage 的某条 Subflow（例如诊断或一组关联检查）时，可调用本接口。

输入：

```text
workspace_id
subflow
params?
wait?
based_on_seq?
idempotency_key?
```

行为：

- 只执行当前 Stage 已声明的 Subflow；
- 不推进阶段；
- 不绕过 Gate（仍需调用 `qat_flow_advance` 验收推进）；
- 高风险 Step 仍走确认。

### 5.9 `qat_flow_history`

分页返回 FlowEvent。

## 6. Workspace / Entrypoint

### 6.1 `qat_workspace_create`

输入：

```text
project?
mode?  # auto / git_worktree / copy / snapshot / in_place
base_rev?
allow_dirty?
link_paths?
confirm?
options?
```

输出：

```text
workspace_id
path
mode
source
entrypoint_manifest
entrypoints
symlinks
warnings
```

失败：

```text
source_dirty
path_not_allowed
confirmation_required
workspace_create_failed
```

缺 entrypoint 不是创建失败条件。

### 6.1.1 `qat_workspace_close`

接收 `workspace_id` 和 `confirm: true`，关闭状态记录并释放 active workspace 槽位。存在进行中或排队 Job 时先处理 Job。关闭保留源码副本、环境、日志、证据和工作树，便于审计。

### 6.1.2 `qat_workspace_refresh`

接收 `workspace_id` 与可选 `reason`，在配置或 `.qat` 脚本更新后重新计算并刷新当前活跃 workspace 的源码 digest，避免触发误报的 `workspace_modified_outside_mcp`。

### 6.2 `qat_entrypoint_scaffold`

输入：

```text
workspace_id
roles?
```

行为：

- 只补缺失；
- 不覆盖已有；
- 模板固定版本；
- 更新 manifest；
- 自动重跑 `s1.entrypoints`；
- 失败返回 `environment_error`。

P0 使用 Practice 内置的 Python 模块入口模板。Project 的 `entrypoints` 指定 workspace 内的目标相对路径，`operations.args` 指定已配置的项目模块和参数。工具参数选择入口 role。MCP 将模板和更新后的源码指纹登记到 workspace，随后重新记录 `s1.entrypoints`。

### 6.3 `qat_entrypoint_status`

只读；返回 manifest、role、来源、模板版本、hash、in_sync、missing。

## 7. 执行类工具

Practice 为交付操作声明必需产物输入。Adapter 从通过校验的 CheckResult 或 Handoff 解析产物，并要求项目 argv 使用相应占位符或指向同一证据的已声明变量。Job 检查产物哈希，并记录实际输入。S7 板端结果也绑定同一份 S6 AXModel。

`s3.quant_config` 将可用的 JSON 或 YAML 配置登记为 Job 产物，可在结果的 `data.quant_config` 中声明相对 Job 目录的 `path` 和 `sha256`。只有一个候选配置文件时可由 Adapter 从证据中解析。S3 PTQ、S4 预检、Smoke 和复检、S5 正式训练与评估及 S6 最终导出的 `{quant_config}` 解析到当前冻结的配置，结果登记时再次核对 Job 使用的绑定。S4 复检的 `{smoke_checkpoint}` 解析到当前通过的 Smoke Job 权重。Practice 的 `artifact_outputs` 声明 Smoke 权重与试编译 AXModel 等必需产物，验收后记录在 CheckResult 的 `delivery_outputs`。

### 7.1 `qat_train` / `qat_eval` / `qat_export` / `qat_test`

S5 正式训练沿用原 FP32 工程的权重保存周期。结果的 `data.best_selection` 提供 `selected_metric`、`direction`（`max` 或 `min`）、`selected_checkpoint` 及 `candidates`。每项候选声明 Job 相对路径 `checkpoint`、数值 `metric`，以及统一的 `epoch` 或全局 `step`。在同一 epoch 内保留多个候选时同时提供 step。训练 Job 的 `artifacts` 至少登记选中的权重。后续 `s5.best_checkpoint` 将该权重登记为非空 `best.pt`，MCP 核对排名及字节哈希，Gate 和 S5 Handoff 绑定同一文件。

若项目在 `qat_train(purpose=smoke | formal)` 中启用动态 batch 真前向（`export_for_training(..., dynamic_shapes=...)`），其产出的 `smoke` 或 `best.pt` checkpoint 仍须兼容静态部署图（`strict=True` 加载），以供 `s4.structure_recheck`、`s5.qat_eval` 与 S6 `qat_export(purpose=final)` 使用。

共同字段：

```text
project?
workspace_id?
stage?
options?
wait?
overwrite?
force?
```

专有字段：

```text
qat_train: purpose = smoke | formal
qat_eval: mode = float | qat | convert | onnx
qat_export: purpose = float_precheck | precheck | final | pulsar2_config
qat_export: opset = 21（仅 float_precheck，可省略）
qat_test: samples / images
```

行为：

- 校验阶段入口与 Gate；
- 缺 workspace 时自动创建；
- 返回 job_id / stage / command / resolved_config / expected_outputs；
- `wait=true` 有上限。

### 7.2 `qat_convert`

用途：调用 Pulsar2/AXNN 做试编译、最终转换或仿真。

输入：

```text
workspace_id
runner = axnn | pulsar2
purpose = preflight | convert | simulate
onnx?        # purpose=preflight / convert
axmodel?     # purpose=simulate，来自 S6Handoff
config?      # purpose=preflight / convert
wait?
```

阶段边界：

```text
purpose=preflight -> S4 试编译，输入 s4.structure_recheck 通过的 QuantONNX
purpose=convert   -> S6 最终 AXModel
purpose=simulate  -> S7 仿真评测，输入 S6Handoff.axmodel
```

输出：job_id / command / expected_outputs。

### 7.3 `qat_quant_domain_profile`（S3 可选）

用途：在 S3 `s3.quant_config` 冻结前，对隔离 workspace 中的 FP32 模型执行真实样本激活采样，按 AXERA_QUANT_SPEC 全位宽域（激活 `U4`/`U8`/`S8`/`U16`/`S16`，权重 `S4`/`S8` per-channel symmetric）产出量化域推荐、`regional_configs` 草案与算子约束审计。

输入：

```text
workspace_id?
policy?: "accuracy_first" | "balanced" | "throughput_first"   # 默认 balanced
candidate_activation_domains?: ("U4" | "U8" | "S8" | "U16" | "S16")[]
candidate_weight_domains?: ("S4" | "S8")[]
signed_op_dtype?: "S8" | "S16" | "auto"                       # MatMul(act,act) / GridSample 对称域
softmax_matmul_policy?: "accuracy_first" | "performance_first"
num_samples?: integer (>= 1)
include_quantiles?: number[]                                  # (0, 1) 分位点列表
```

行为：

- 仅在 `s3_prepare_ptq` 可用；项目需在 `[operations."s3.quant_domain_profile"]` 配置入口，可通过 `{profile_request}` 占位符接收服务端写入的 `quant_domain_profile_request.json`（含 SHA-256 绑定）；
- 返回长任务 `job_id`；完成后经 `qat_checkpoint_run(checkpoint="s3.quant_domain_profile", job_id=...)` 登记为非阻断 CheckResult；
- Adapter 校验域合法性（权重仅 `S4`/`S8`、`U4` 仅允许 `Conv`/`ConvTranspose`/`Gemm`、`MatMul(act,act)` 与 `GridSample` 须对称 `S8`/`S16` 且 `zero_point==0`、fused linear `MatMul+Add` 跟随全局域），并生成 `profile_summary` 与 `advisory_warnings`。

### 7.4 `qat_error_profile`（S5 可选）

用途：在 S5 对指定 checkpoint 执行模型无关的误差画像与消融分析，为 `s5.diagnose` 与 `qat_flow_diagnose` 提供结构化证据。

输入：

```text
workspace_id?
checkpoint?: string                                           # 默认 "best"（或 latest / ptq / 相对路径）
granularity?: "op" | "layer" | "block" | "branch"             # 默认 layer
modes?: ("three_stage" | "local_vs_propagated" | "activation_range" | "qparam_audit" | "boundary_audit" | "ablation" | "host_device_split")[]
ablation_targets?: { key, action: "disable"|"clip_quantile"|"override_domain", quantile?, width_factor?, domain? }[]
group_ablation_targets?: { group_id, keys[], action, ... }[]  # 成本感知分组双向消融（含 MACs/cost_profile）
qparam_sources?: { key: "ptq_observer"|"lsq_learned"|"manual"|... }  # 可选量化参数来源标注
num_samples?: integer (>= 1)
mapping_file?: string                                         # workspace 相对路径，module -> block/branch 抽象标签
```

行为：

- 仅在 `s5_qat` 可用；项目需在 `[operations."s5.error_profile"]` 配置入口，可通过 `{profile_request}` 占位符接收服务端写入的 `error_profile_request.json`（含 SHA-256 绑定）；
- 返回长任务 `job_id`；完成后经 `qat_checkpoint_run(checkpoint="s5.error_profile", job_id=...)` 登记为非阻断 CheckResult；
- Adapter 校验 `reference_model.isolated` 与哈希绑定、计算三段式误差分解（权重漂移 `exact_float - fp32`、伪量化残差 `prepared - exact_float`、导出差 `converted - prepared`）、拆分 Host CPU/CUDA 差异、识别 `raw/q001` outlier 裁剪候选与标量常量 fake-quant 异常，并在 `profile_summary` 中汇总 `scale_floor_hits`（`scale <= eps` 命中审计，排除标量常量）、`qparam_source_summary`、`boundary_audit_summary`（未受保护高 bit 边界审计）与 `cost_aware_recommendations`（结合 MACs 占比的成本感知建议），同时审计 `U4`/`S8`/`S16` 域约束。

S4 的 `purpose=preflight` 使用 `runner=pulsar2`，并校验 QuantONNX 与结构复检证据的 SHA-256 一致。未指定配置时，Adapter 根据试编译输入解析配置。编译结果及日志供 `s4.pulsar2_compile` 验收，最终交付 AXModel 由 S6 生成。

S6 的 `purpose=convert` 必须使用 `s6.pulsar2_config` 产出的同一份配置与 sha256，不得在转换时重新生成。S7 不再调用 `purpose=convert`；它只消费 S6Handoff 的 AXModel。

`s6.convert_axmodel` 通过 `artifact_outputs: [axmodel]` 验收转换 Job 的输出。在 Job 结果的 `artifacts` 登记非空 `.axmodel`。有多个候选时，通过 `data.axmodel.path` 指明 Job 相对路径，可提供 `sha256` 供校验。通过后在 `delivery_outputs.axmodel` 记录路径和 SHA-256。

### 7.5 `qat_checkpoint_run`

输入：

```text
workspace_id
checkpoint
record?
params?
wait?
```

行为：

- 执行指定 Checkpoint；
- `record=false` 时只返回结果；
- 不推进阶段；
- 只允许当前阶段或声明 `cross_stage` 的诊断检查点。
- S2 通过 `qat_checkpoint_run(checkpoint="s2.model_structure")` 执行 FP32 模型结构检查。成功记录的 CheckResult 供 S2 Gate 使用。

### 7.6 `qat_checkpoint_record`

启用全量验收时，`coverage_manifest` 参数指定 `artifact_refs` 中登记的评测样本 JSON 清单。S7 比较样本数、实际 ID、验证协议及 S6 AXModel 绑定。

仅 S7；注入板端结果：

```text
workspace_id
checkpoint = s7.board_result
provenance = external
metrics
artifact_refs
device
protocol
axmodel_sha256
```

`artifact_refs` 每项包含相对 workspace 的 `artifacts/board/` 的 `path` 与 `sha256`。服务端同时核对 S6 交付的 AXModel 哈希、Profile 的设备和协议，以及指标阈值。

### 数据集覆盖证据

默认 Practice 的 `dataset_coverage` Checkpoint 使用下列证据。样本 ID 由项目提供，在各划分间唯一。覆盖核对与样本顺序无关，重复 ID 会被拒绝。

- `s2.dataset` 的 `data.dataset_manifest` 指向 `artifacts` 中的 Job 相对 JSON 文件，包含 `train` 和 `validation` 两个 ID 数组及 `validation_protocol`。MCP 检查划分互斥，计算各划分的数量和排序后 ID 数组的 SHA-256，并随 Handoff 提供引用。
- `s5.train_complete` 的 `data.coverage_manifest` 指向已登记的 JSON 文件，其中 `training` 按 `epoch` 记录 `sample_ids`，`selection` 按候选 `checkpoint` 记录 `sample_ids`。`data.epochs` 与覆盖的连续训练轮次一致，`data.protocol` 使用 S2 的验证协议。
- `s5.qat_eval` 和 `s7.sim_result` 的 `data.coverage_manifest` 指向已登记的 JSON 文件，包含实际评测的 `sample_ids`。结果同时提供 `data.metrics.samples` 和 `data.protocol`。板端使用相同格式的样本文件。
- `s5.train_advice` 与 `s5.train_complete` 在轮次显著低于知识建议值时可附加 `data.training_diagnostics`（如 `low_formal_epochs`）；`s5.train_complete` 可在 `data.training_config_actual` 记录实际生效的 `batch` 执行方式（真 `dynamic_batch` 或 `micro_batch` + `grad_accum_steps`），便于审计是否静默退化为 `batch=1`。
- `s5.qat_eval` 可附加 `data.baseline_comparison`（`{metric: {fp32, qat, drop}}`）；触发 `[profile.s7]`/`[profile.s5]` 阈值或 `max_drop_from_baseline` 告警时附加 `data.metric_warnings`、`data.diagnostic_hints` 与对应 Finding（默认 `[profile.s5].strict_metrics = false` 仅告警，设为 `true` 时置 `fail`）。
- 覆盖不符时记录失败 CheckResult 并阻断 Gate。已完成的历史运行可以读取原交付记录。升级后继续推进的运行需要按新契约补齐证据。

## 8. Patch 工具

### 8.1 `qat_patch_plan`

输入为 `workspace_id`、`recipe_ids`、`reason`。Recipe 由受信 Project TOML 注册，包含 `scope`、相对 Project TOML 的 `diff` 与可选的 `semantic_change`。计划绑定配方哈希、前后源码 digest 及回归检查，并生成候选快照。

### 8.2 `qat_patch_apply`

输入：

```text
workspace_id
plan_id
dry_run?
based_on_seq?
confirm?
signer?
signer_token?
expires_at?
```

行为：

- 校验 scope / pre_state / digest；
- 应用 patch；
- 写 PatchBundle；
- 按 scope 决定是否允许；
- 失败返回 `patch_conflict` / `patch_apply_failed`。

### 8.3 `qat_patch_revert`

输入 `workspace_id`、最新的 `patch_id` 和 `reason`。使用与 apply 相同的预览和签署参数。恢复该 PatchBundle 的前置源码快照，回到补丁归属阶段并使该阶段和下游证据失效。恢复到原生源码时允许重新建立 FP32 基线。

### 8.4 `qat_patch_import`

收编 Agent 在 workspace 的 `pkg/` 内完成的编辑。输入如下。

```text
workspace_id
action: prepare | preview | import
scope?
config_scope?: pt2e_quantizer | runtime | export_convert
semantic_change?
paths?
reason?
confirm?
based_on_seq?
expires_at?
signer?
signer_token?
```

- `prepare` 在编辑前确认源码快照可用，也可为已有 workspace 补建快照。
- `preview` 需要 `scope` 和 `reason`，返回完整变更路径、前后 digest 与 `signing_payload`。传入 `paths` 时必须覆盖全部改动。预览生成 workspace 相对路径 `patches/previews/<sha256>.diff`，统一 diff 的路径和 SHA-256 同时写入 `proposal.review_diff` 和签名载荷。对于非文本文件，预览提示二进制变更，由签名中的文件哈希绑定版本。Recipe apply 和 revert 的预览采用同一契约。
- `import` 重传预览输入与预览返回的 `based_on_seq`、`expires_at`，并提交 `confirm: true`、操作者身份和对原始载荷的 OpenSSH 签名，签名命名空间为 `qat-mcp-route`。
- 提交时重新生成 diff 摘要并核对预览文件。签署者根据 diff 和 scope 核对所保留的上游证据与所需回归。
- 登记后，PatchBundle 存入 `patches/`，当前阶段进入新 Attempt。仍有效的上游 Handoff 按原 ID 保留。
- S2 的模型补丁保留原生 FP32 基线，要求重新检查模型结构、strict load 和等价性。声明语义变更时加跑 `s2.patch_baseline`。等价性入口通过 `{pre_patch_source}` 读取补丁前源码。
- `scope=config` 的 `config_scope` 可取 `pt2e_quantizer`、`runtime` 或 `export_convert`。前两项归 S3，`export_convert` 归 S4。省略时沿用 S4 配置补丁的历史行为。该字段适用于导入及 Project 的 `patch_recipes`，随签名绑定并写入 PatchBundle。一个 recipe 计划使用同一个 scope 和 config_scope。

### 8.5 `qat_axera_toolchain_patch`

在 S3 的有效 S2 Handoff 下准备、检查和登记 workspace 内的本地 QAT.axera 源码。输入为 `workspace_id` 和 `action`。

| 动作 | 输入与结果 |
|---|---|
| `stage` | 从当前 QAT.axera 源码创建候选目录。返回工作区候选路径与指纹，保留已存在的编辑。 |
| `inspect` | 读取当前候选源码指纹，供审阅。 |
| `import` | 接收审阅的 `fingerprint` 与 `confirm: true`。登记源码快照，返回 patch ID、前后指纹和修改文件，并记录 `toolchain_patch_registered`。 |

导入后，S3 的旧 Job 结果无法用于新工具链，须重跑图导入、图对齐、量化配置和 PTQ。消费 QAT.axera 的业务入口用 `{qat_axera_root}` 接收当前快照路径。

## 9. 记录类工具

### 9.1 `qat_finding_record`

输入：

```text
workspace_id
code
severity = info | warning | error
scope?
title
detail
evidence?
symptoms?
structure_tags?
```

规则：

- 不接受 `blocker`；
- `source=agent|human`；
- 不参与 Gate；
- 命中转移时强制 confirm。

### 9.2 `qat_artifact_attach`

登记 MCP 之外产生的产物；路径校验；不修改文件。

## 10. Job 工具

```text
qat_job_status
qat_job_logs
qat_list_jobs
qat_job_cancel
```

规则：

- 日志分页/尾部；
- 取消需确认；
- 状态校验 PID/starttime/result/artifacts；
- Host 退出不杀 Job。

## 11. 观测类工具

```text
qat_projects
qat_profiles
qat_resolve_config
qat_checkpoint_results
qat_findings
qat_list_artifacts
qat_list_reports
qat_get_report
qat_knowledge_search
```

`qat_resolve_config` 读取 `workspace_id` 对应的当前量化配置，可选 `profile` 用于校验本次运行的 Profile。返回工作区相对路径、来源、Profile 与文件 SHA-256。默认 Adapter 从 Profile 的 `quant_config` 配置取路径，项目 Adapter 可提供项目声明的绑定。配置缺失返回 `config_not_found`。

知识目录、Markdown frontmatter、查询和排序采用 [v2 知识路由](../design-v2/09-knowledge.md)。[第 3 节](../design-v2/09-knowledge.md#3-文件格式) 是知识条目字段的定义，AXERA 使用相同字段名、类型和嵌套结构。MCP 默认加载内置结构级和阶段级知识，`[project].knowledge` 可增加 Markdown 知识包，也可读取旧版 YAML 条目。标准条目的关联规则由 Practice Checkpoint 的 `rules[].id` 声明，Finding 引用使用 Practice 同级的 `finding-codes.yaml` 注册表或 `agent_*`。Prompt 和 PatchRecipe 引用按第 9 节的级别报告 lint 结果，分别核对 Practice 同级的 `prompts/<prompt_id>.md` 和 `patch-recipes.yaml` 的 `recipes[].id`。`promote_to_rule` 使用 `<checkpoint>/<rule_id>`。基于运行历史的晋升提示随独立 Finding 记录接入。

`structure/` 放跨模型的结构专题，`practices/<模型族>/` 放模型族约束，`projects/<项目>/` 放项目经验。AXERA 扩展 `stages/<stage-id>/` 存放通用阶段入场与诊断条目，ID 为 `stages.<stage-id>.<name>`，`stages` 字段写该目录对应的阶段。目录层级表示适用范围，现行排序仍按 `priority` 与匹配分数。自动查询的 `practice_tags` 来自 Project TOML 的可选 `[model].practice_tags`，默认空数组。条目所用模型族标签在知识包 `tags.yaml` 的 `practices` 中登记。

入场条目放在 `stages/<stage-id>/entry.md`，用阶段、子流程和 Checkpoint 选择，查验顺序写在正文。问题条目围绕一类故障，按 v2 字段路由，正文包含现象、成因、判断顺序、修复、验证和相关材料。通用包 S5 入场条目以 `training_defaults` 提供核心默认值，模型族和项目条目可用 `suggested_parameters` 覆盖。`parameter_sources` 记录每个生效参数的条目和字段。训练配置快照及项目显式值的优先级见 [S5 训练配置](03-stages.md#731-训练配置)。Finding 注册表可用 `knowledge_topic` 填写诊断主题，共享同一根因的跨阶段代码可使用相同主题。lint 提示引用未登记主题的 Finding、混合多个已知主题、问题条目缺少诊断小节、参数字段夹带 `checkpoints`、核心训练参数不符合注册表或通用包使用扩展训练参数。

阶段进入、已登记的检查失败或 Finding，以及 S2 原生 FP32 基线通过后自动登记的 `s2.knowledge_route` 触发 `knowledge_routed`，最新引用从 `qat_flow_status` 获取。失败的检查若属于已声明的子流程，查询携带该子流程。显式 `qat_knowledge_search` 仅检索，返回条目版本、匹配原因和结构化建议。`suggested_parameters` 汇集参数建议，S5 查询可用 `training_defaults` 补充缺项，显式训练配置优先。`qat://knowledge/{id}` 提供 Markdown 正文，`qat://knowledge/index` 提供含标准条目 frontmatter 的索引。知识结果不计入 Gate。

历史路由事件保留当时的知识包标识和版本，以及命中条目的 ID、版本、摘要和匹配原因。`qat://knowledge/{id}` 解析当前已加载的条目 ID，迁移后未登记的旧 ID 返回 `-32602 Unknown knowledge resource`。旧 ID 供审计使用，核对历史全文时以当时实际归档的知识包为准。合并多个知识包时，事件中的 `knowledge_pack.version` 是各包标识和版本的组合摘要，当前索引的 `packs` 提供已加载包的独立版本。

`rules_version` 取自 Practice 蓝图指纹。知识目录、条目 ID 或知识包版本的变化独立于蓝图指纹，既有知识引用按原样保留。蓝图变化后，只有经验证仍满足新契约的旧蓝图指纹才加入 `compatible_evidence`。

`server/discover` 将 `s2.knowledge_scope` 和 `s2.qat_scope_plan` 发布为两个有序子流程，对应步骤和 Checkpoint 均标记 `auto_run: true`。原生基线通过后自动登记知识路由，知识路由通过后自动登记 QatScope 规划。Agent 可在 `qat_flow_status.checks` 读取两份结果。S2 内已有有效知识路由证据时，可用 `qat_checkpoint_run(checkpoint="s2.qat_scope_plan")` 单独重跑规划。

进入 S3 时发布入场知识，`s3.handoff_in` 通过后自动将默认查验建议登记为 `s3.knowledge_entry`。S3 检查失败或产生 Finding 时，`knowledge_routed.source_check_id` 关联源 CheckResult。显式运行 `s3.knowledge_route` 时，`data.sources` 保留当前有效的 readiness、结构预检、图导入、图对齐、量化配置和 PTQ 检查各自的路由结果、事件 ID 和 CheckResult ID。通过 `s3.handoff_out` 调用 `qat_flow_advance`，由 S3 Gate 决定是否生成 Handoff。

`s4.handoff_in` 通过后自动登记 `s4.knowledge_entry` 和 `s4.deferred_findings`。延迟 Finding 读取 S3 Handoff 对应的历史 CheckResult，并保留各候选的 `source_check_id`。 `s4.readiness_onnx` 可绑定当前 `s4.structure` 的结果与已登记诊断产物，支持结构失败后的检查。检查失败或产生 Finding 时自动路由，也可显式调用 `s4.knowledge_route` 汇总当前诊断。 `s4.handoff_out` 使用 `qat_flow_advance`。

通用 Adapter 在结构 Job 中自动生成 `qat-axera-quant-spec.json`，登记到 `s4.structure`、`s4.structure_recheck`、`s6.final_export` 和 `s6.structure` 的 `data.quant_spec` 及证据列表（默认 `spec_mode = "advisory"` 仅作参考，以 Pulsar2 试编译/转换为 Gate；显式配置 `[toolchain.axera_quant_spec] spec_mode = "strict"` 时作为强门禁）。自定义 readiness 的 argv 可用 `{quant_spec_report}` 读取已校验报告。试编译的 argv 可用 `{quant_onnx}` 接收复检登记的部署图，或者用已有的产物输入绑定引用同一图。

S3/S4/S6 诊断汇总复用源 CheckResult 触发的既有路由结果，S4 延迟 Finding 附带其 S3 源 CheckResult 的知识引用和路由事件 ID。S5/S7 诊断同样按失败 CheckResult 绑定原路由事件。没有对应事件时返回空引用。

S2 量化范围冻结入口可通过 `{qat_scope_plan}` 消费当前规划的 JSON 证据。Job 绑定规划 CheckResult 和文件 SHA-256，S2 Handoff 记录实际绑定的规划及其知识来源。已有入口继续使用项目配置，交接中可附带当时可用的规划建议。

分页：

```text
limit 默认 20，上限 100
cursor 不透明
排序固定 created_at 降序 + id 降序
```

`qat_list_reports`：

```text
输入：workspace_id / kind? / limit / cursor
输出：ReportRef[] / next_cursor
```

`qat_get_report`：

```text
输入：workspace_id / report_id
输出：S7Report | CoreDeliveryReport | S5Diagnosis | S7Diagnosis
```

已完成的 S7Report 通过 `qat_flow_status.delivery` 返回，含 `fp32_reference`、`qat_reference`、`convert_reference`（来自 `s6.convert_metrics`）及 `comparisons`（`fp32` / `qat` / `convert`）。当 `s7.sim_result` 或 `s7.board_result` 相对 S6 QuantONNX 退化超过阈值时，CheckResult 额外写入 `convert_comparison`、`metric_warnings`（`reason: s6_to_s7_backend_drift`）及 advisory `diagnostic_hints`（`backend_lut_or_compiler_drift`）。尚未完成 S7 时，`delivery` 返回核心报告的当前视图，`s7_status` 反映当前 Attempt，`report_sha256` 对应返回的内容。原始核心报告可从 S6 Handoff 的历史事件读取。

报告类型：

```text
s7
core_delivery
s5_diagnosis
s7_diagnosis
```

## 12. allowed_actions

Agent 在 init（`server/discover`）已持有完整流程；每次响应仍携带 `allowed_actions`，用于在运行期精确提示**当前 Stage 距离通过 Gate 还缺哪些工具箱动作，或阻塞时如何处置**：

```json
{
  "tool": "qat_eval",
  "kind": "required | recommended | alternative | diagnostic",
  "args_hint": {"workspace_id": "ws_...", "mode": "float"},
  "transition_id": null,
  "to_stage": null,
  "diagnosis_id": null,
  "reason": "s2.baseline 尚无结果，需先执行 FP32 评估",
  "requires_confirm": false
}
```

规则：

- 只有当当前 Stage 的 `gate.required` 全部满足（或仅余轻量断言检查且允许 `run_assertion_checks`）时，才把 `qat_flow_advance` 排为 `required` 首项；
- 若业务执行证据或确认尚缺失，优先提示对应工具箱动作（如 `qat_train` / `qat_eval` / `qat_export` / `qat_convert` / `qat_checkpoint_run` / `qat_flow_confirm`），而不是提示调用 `qat_flow_advance`。

S5/S7 失败时，候选 manual route 使用：

```json
{
  "tool": "qat_flow_route",
  "kind": "diagnostic",
  "args_hint": {
    "transition_id": "t_s7_manual_to_s3",
    "diagnosis_id": "s7d_...",
    "reason": "..."
  },
  "transition_id": "t_s7_manual_to_s3",
  "to_stage": "s3_prepare_ptq",
  "diagnosis_id": "s7d_...",
  "requires_confirm": true
}
```

排序：

1. required 按 Gate 顺序；
2. Flow > Action > Observation；
3. 工具名升序；
4. recommended / alternative / diagnostic 后置；
5. 最多 6 条。

## 13. 确认机制

| 档 | 适用 | 机制 |
|---|---|---|
| 参数确认 | 低风险写操作 | `confirm=true` |
| MRTR | 需要人类判断 | `input_required` |
| Nonce | 防重放 | `confirm_nonce` |
| 语义确认 | 语义检查点 | `qat_flow_confirm` + signer |
| force / waive | 例外 | human signer + nonce |

Agent 不能完成 human-only 签署。

P0 signer 规则：

```text
MCP 通道只发起 input_required 请求
人通过 CLI / 受信通道签署
签署返回 signer_token_id + nonce
MCP 校验 token 未过期 / 未重放
Decision / ConfirmationRecord 记录 signer / token_id / at
```

Agent 不得伪造 `signer` / `signer_token_id`；`force` / `waive` / `confirm`
的 Actor.type 必须是 `human`。

## 14. 错误码

```text
invalid_argument
project_not_found
profile_not_found
config_not_found
path_not_allowed
confirmation_required
nonce_expired
nonce_replayed
workspace_not_found
workspace_required
workspace_create_failed
source_dirty
workspace_source_mismatch
workspace_modified_outside_mcp
stale_context
no_progress
environment_error
entry_blocked
stage_gate_failed
gate_blocked
force_not_allowed
waive_not_allowed
needs_human_decision
scope_mismatch
patch_conflict
patch_apply_failed
unsupported_capability
practice_invalid
checkpoint_unknown
job_not_found
job_not_cancellable
job_busy
result_parse_failed
timeout
internal_error
```

## 15. 只读模式

`QAT_MCP_READ_ONLY=1`：

- 只注册只读工具；
- `qat_checkpoint_run` 允许 `record=false`；
- 不注册 train/eval/export/convert/patch/force/waive；
- `allowed_actions` 只含只读。

## 16. Prompts

```text
qat-start
qat-s2-validate
qat-s3-ptq
qat-s4-structure
qat-s5-train
qat-s6-deliver
qat-error-analysis
qat-debug-job
qat-handoff
```

Prompt 只返回步骤，不执行。其中 `qat-error-analysis`（参数 `workspace_id` 必填、`checkpoint` 可选）固化 `s5.qat_eval / s3.ptq_baseline / s2.baseline -> qat_error_profile -> 修复与重跑` 的排障工作流。

## 17. Resources

当前 stdio 实现暴露的 Resource / Template URI：

```text
qat://practice/{id}                      # 完整 S1–S7 流程定义（ttlMs=600000, cacheScope=private）
qat://practice/{id}/stages/{stage}       # 单个 Stage 定义（ttlMs=600000, cacheScope=private）
qat://flow/{workspace_id}                # 当前 Flow 状态快照（ttlMs=0, cacheScope=private）
qat://jobs/{job_id}                      # 指定 Job 状态（ttlMs=0, cacheScope=private）
qat://artifacts/{artifact_id}            # 指定产物元数据与校验和（ttlMs=0, cacheScope=private）
qat://reports/{workspace_id}/{kind}      # 交付/诊断报告（kind: s7 | core_delivery | s5_diagnosis | s7_diagnosis）
qat://knowledge/index                    # 知识包索引（ttlMs=600000, cacheScope=private）
qat://knowledge/{id}                     # 知识条目 Markdown 正文（ttlMs=600000, cacheScope=private）
```

> 注：`qat://practice/{id}/transitions` 与 `qat://checkpoints/{workspace_id}/{checkpoint}` 为规划项，当前转移规则已包含在 `qat://practice/{id}` 与 `server/discover` 中，检查点结果可通过 `qat_checkpoint_results` / `qat://flow/{workspace_id}` 读取。

## 18. P0 工具子集

P0 必须：

```text
flow: start / status / advance / retry / route / diagnose / confirm / force / waive / run_subflow / history
workspace: create / list / close / refresh
entrypoint: scaffold / status
action: train / eval / export / test / convert / quant_domain_profile / error_profile
checkpoint: run / record / results
patch: plan / apply / revert / import / axera_toolchain_patch
record: finding / artifact
job: status / logs / cancel / list
reports: list / get
```

P1：

```text
knowledge search
HTTP / MRTR
rule.*
```

## 19. 相关文档

- [03-stages.md](03-stages.md)
- [05-domain.md](05-domain.md)
- [07-verification.md](07-verification.md)
