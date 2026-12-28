# 07 测试与验收

- 状态：Draft v0.2
- 上级文档：[README.md](README.md)
- 相关：[03-stages.md](03-stages.md)、[04-ptq.md](04-ptq.md)

## 1. 分级

| 级别 | 目标 | 允许的结论 |
|---|---|---|
| L1 | 静态/单元/契约测试 | “代码符合契约” |
| L2 | 小模型 S1–S7 全链路 | “流程闭环可跑” |
| L3 | 真实 AXERA 模型 S1–S6（含最终 AXModel）+ S7 仿真 | “主机侧交付可用” |
| L4 | 真实板端 S7 | “板端验证通过” |

禁止：

- 用 L1/L2 结果声称 L4；
- 用 `sim_verified` 冒充 `board_verified`；
- 删除失败证据后重跑出“全绿”。

## 2. L1：单元与契约

### 2.1 SFC

- Stage 定义加载；
- Gate 求值；
- Transition 规则；
- 事件重放/投影；
- Handoff 校验；
- Attempt 生命周期；
- 失效传播；
- 知识路由不参与 Gate。

### 2.2 Workspace

- clean Git -> worktree；
- dirty -> copy/snapshot；
- 无 Git -> copy；
- `in_place` 确认；
- digest 计算/排除；
- symlink 逃逸；
- manifest/entrypoint；
- workspace 重建。

### 2.3 Job

- argv 数组；
- 独立进程组；
- PID/starttime；
- 退出码；
- 日志；
- 取消；
- reconcile；
- lost job。

### 2.4 Patch

- plan/preconditions；
- apply/revert；
- import；
- digest 校验；
- scope 校验；
- 越界修改；
- semantic_change；
- contract_change。

### 2.5 Evidence / Gate

- EvidenceRef hash；
- stale；
- GateVerdict；
- undetermined；
- force/waive；
- ConfirmationRecord；
- 审计。

### 2.6 Domain

- Workspace / Job / CheckResult / Finding / Artifact；
- Contract；
- QatScope；
- Handoff；
- S7Report。

## 3. L2：小模型全链路

### 3.1 场景

```text
S1 workspace + env
S2 dataset + FP32 model structure + FP32 baseline
S3 graph + quant config + PTQ
S4 structure + smoke + recheck + preflight
S5 QAT
S6 final export + convert + structure + config
S7 sim
```

### 3.2 必测

- no knowledge -> default QatScope；
- S2 正确变体和结构通过；错误变体、关键模块/连接不匹配、eager 张量签名不匹配时阻断全量基线与 Gate；
- 修改 `model_forward` 或网络结构后，旧结构证据失效；当前结构、strict load 和等价性检查均通过后才能推进；
- PTQ acceptable / qat_required / failed；
- PTQ calibration/eval 隔离；
- S5 warm start on/off；
- S4 smoke 失败回 S3/S4；
- S6 convert 掉点回 S4/S3/S2；
- S7 sim_verified；
- force/waive human-only；
- 事件重建；
- Server 重启恢复。

### 3.3 S3 PTQ 测试矩阵

```text
ptq_pass / acceptable / qat_required
calibration_empty / insufficient / polluted / wrong split
config_invalid / node_missing / bitwidth_mismatch
protocol_mismatch
metric_missing / parse_failed
ptq_checkpoint_missing / unloadable
warm_start_true / false / not_allowed
s3_gate_accepts_acceptable / rejects_failed
ptq_acceptable_still_requires_s5
```

### 3.4 S4 测试矩阵

```text
structure_pass / checker_fail / ort_fail / bn_fail / requant_fail / qdq_low
readiness_clean / missing_qdq / requant_source / cat / toolchain
smoke_pass / smoke_fail / loss_nonfinite / checkpoint_missing
recheck_pass / recheck_fail
pulsar2_pass / compile_fail / unsupported_op / config_invalid / recheck_onnx_hash_mismatch
```

### 3.5 S5 测试矩阵

```text
train_pass / train_fail / loss_nonfinite / epochs_incomplete
best_missing / best_unloadable
qat_eval_pass / metric_drop / protocol_mismatch / eval_fail
warm_start_ptq / warm_start_fp32
s5_mandatory_after_ptq_acceptable
s5_fail_stays_s5 / agent_self_check / manual_route_s2 / s3 / s4
manual_route_requires_confirm / no_auto_route
```

### 3.6 S6 测试矩阵

```text
final_export_pass / export_fail
output_contract_pass / order / name / dtype / training_branch
convert_pass / metric_drop / protocol_mismatch
structure_pass / fail
pulsar2_config_pass / node_missing / generate_fail
final_axmodel_pass / convert_fail / unsupported_op / hash_mismatch
```

### 3.7 S7 测试矩阵

```text
handoff_axmodel_pass / missing / hash_mismatch / wrong_lineage
board_result_pass / missing / protocol_mismatch / hash_mismatch / performance_fail
sim_result_pass / missing / protocol_mismatch / hash_mismatch / performance_fail
mode_auto_board / auto_sim / forced_board / forced_sim / none
sim_verified / board_verified
s7_fail_stays_s7 / s7_diagnose_s2_exception / s3_default / s4 / s5 / s6 / s7
s7_reads_s3_ptq_metrics / no_s2_ptq_ref
s7_manual_route_requires_diagnosis / confirm / no_auto_route
```

### 3.8 Delivery 状态测试

```text
s1_s6_pass -> flow.delivery_status=core_delivered
s7_not_run / blocked / failed -> 仍为 core_delivered
core_delivered -> 不生成 S7Report
core_delivered -> 生成 CoreDeliveryReport
core_delivered -> 不能写成 sim_verified / board_verified
```

## 4. L3：真实 AXERA 模型

### 4.1 目标

- 真实 `QAT.axera` / `AXERA_QUANT_SPEC`；
- 真实 Pulsar2 / AXNN；
- 真实数据集；
- 真实模型 checkpoint；
- S1–S6 完整（含最终 AXModel）；
- S7 只做仿真评测。

### 4.2 验收记录

每次记录：

```text
commit
env_fingerprint
dataset digest
model_spec_hash
checkpoint sha256
quant config sha256
PTQ metrics / verdict
S4/S5/S6 metrics
S6 convert log / AXModel hash
S7 sim metrics
command
evidence paths
```

### 4.3 结论

L3 通过只能写：

```text
core_delivered   # S1–S6 完成，S7 未完成/blocked
sim_verified     # S7 仿真通过
```

不能写 `board_verified`。`core_delivered` 是 Flow/Delivery 状态，不是 S7Report.final_status。

## 5. L4：真实板端

必须记录：

```text
板卡型号
NPU mode
驱动版本
工具链版本
输入尺寸
warmup / repeat
AXModel sha256
board metrics
protocol
```

结论：

```text
board_verified
```

## 6. Fixture 组织

```text
tests/
  fixtures/
    common/
      project.yaml
      practice.yaml
      model_spec.yaml
      contract_classification.json
      qat_scope_valid.json
    s1/
    s2/
    s3/
      ptq_acceptable.json
      ptq_qat_required.json
      ptq_failed.json
    s4/
    s5/
    s6/
    s7/
```

规则：

- fixture 不依赖真实项目路径；
- 每个 fixture 有 manifest；
- 负例必须带 error/finding code；
- 同一 scenario 不因实现变化改名。

## 7. E2E 场景

### 7.1 最小闭环

```text
fake model + fake adapter
  -> S1–S7
  -> PTQ acceptable
  -> sim_verified
```

### 7.2 真实小模型

```text
MNIST / 小 ResNet
  -> S1–S6
  -> S7 sim
```

### 7.3 真实 AXERA 模型

```text
YOLO26n 或 AXERA 目标模型
  -> S1–S6
  -> S7 sim
  -> L4 board
```

## 8. Definition of Done

一个阶段完成必须：

- Checkpoint 有结果；
- Gate 有 Verdict；
- 证据有 hash；
- Handoff 生成；
- 失败有 Finding/Decision；
- 事件可重建；
- 审计有记录。

一个交付完成必须：

- S1–S6 Gate 全通过；
- 以下任一成立：
  - S7 有 `sim_verified` / `board_verified`，S7Report 完整，AXModel hash 绑定；
  - 或 S7 未完成/blocked，flow 为 `core_delivered`，生成 CoreDeliveryReport 且明确未评测；
- 证据路径可访问；
- 失败/豁免有记录。

## 9. 补充契约测试

```text
TransitionRule / manual route / on=manual ignored by auto
Decision route / retry / confirm / force / waive / signer
S2 baseline env_unavailable -> S1
S2 env_fingerprint_changed -> S1
S2 metric_drop / protocol / checkpoint -> stay S2
S5 diagnose / S5Diagnosis category / manual route diagnosis_id
S5 manual route / no auto route / evidence refs
S5 category mismatch rejected / no diagnosis rejected
S7 diagnose / diagnosis_id / default S3 / S2 exception
PTQResult S3Handoff -> S4Handoff -> S5 warm_start
s5.best_selection candidates / tie_break / relative_to_ptq
Report list/get: s7 / core_delivery / s7_diagnosis
Agent signer rejected / nonce required / human signer accepted
Finding scope reclassified_from / diagnosis_id
```

## 10. 回归

每次修改以下内容必须回归：

- Stage/Gate/Transition；
- PTQ 逻辑；
- QatScope；
- Workspace/Patch；
- Job/恢复；
- 证据/确认；
- MCP 工具契约。

## 11. 相关文档

- [03-stages.md](03-stages.md)
- [04-ptq.md](04-ptq.md)
- [08-roadmap.md](08-roadmap.md)
