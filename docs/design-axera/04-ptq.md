# 04 S3 PTQ Baseline

- 状态：Draft v0.2
- 上级文档：[README.md](README.md)
- 相关：[03-stages.md](03-stages.md)、[05-domain.md](05-domain.md)

## 1. 为什么 PTQ 在 S3

PTQ 不是 S4 的可选诊断，也不是独立阶段。它是 S3 的正式检查点：

```text
S3:
  graph_alignment
    -> quant_config
    -> ptq_baseline
```

理由：

1. PTQ 需要已对齐的图和已确定的量化配置；
2. PTQ 指标决定 S5 初始化：PTQ warm start 或 FP32；
3. PTQ 失败可以按原因路由：配置/校准回 S3，结构回 S2/S3；
4. S4 的 smoke 可以基于 PTQ 结果启动，而不是临时插一个 PTQ 步骤；
5. 不新增第八阶段。

## 2. 位置

```text
S2  S2Handoff（FP32 checkpoint / Contract / QatScope）
  |
S3  handoff_in
    readiness_torch
    structure_preflight
    graph_import
    graph_alignment
    quant_config
    ptq_baseline
  |
S4  structure / smoke / recheck / pulsar2_compile
  |
S5  QAT（warm_start 决定 init）
```

## 3. 输入

```text
S2Handoff
  checkpoint（FP32）
  Contract
  QatScope
  baseline metrics / protocol

quant_config
  path
  sha256
  bit-width / observer / per-channel / scope
  node/layer mapping

calibration set
  split
  sample ids / count
  digest
  disjoint_from_eval

toolchain
  QAT.axera / AXERA_QUANT_SPEC / torch / onnx / ort
```

### 3.1 校准集要求

| 项 | 规则 |
|---|---|
| split | 默认 train，不允许 test/eval |
| 与评估集隔离 | `disjoint_from_eval=true` 是硬条件 |
| 样本数 | Practice/Profile 指定；必须记录 |
| 选择规则 | 固定 seed / 固定列表；记录 hash |
| 标签 | 校准不需要标签时可为空，但要声明 |
| 数据完整性 | 样本可读；不能静默跳过损坏样本 |
| 可复现 | 样本列表 + digest 进入 CheckResult |

校准集污染、样本缺失、样本数不足：

```text
ptq_verdict=failed
s3.ptq_baseline=fail
```

### 3.2 量化配置

`s3.quant_config` 负责：

- 生成或解析 quant config；
- 校验 bit-width / observer / per-channel / scope；
- dry-run；
- 记录 config path / sha256 / node mapping；
- 配置变化使 PTQ 及下游失效。

`s3.ptq_baseline` 必须通过 `{quant_config}` 或同一产物的输入别名消费 `s3.quant_config` 冻结的配置，结果保留该配置的绑定。

## 4. PTQ 执行

```text
1. 加载 S2 checkpoint
2. 应用 quant_config
3. 使用 PT2E 准备校准图
4. 运行 calibration
5. 用 convert_pt2e 转换，或在 prepared graph 中启用 fake quant
6. 运行评估（与 FP32 同口径）
7. 计算 drop / attribution
8. 生成 ptq_checkpoint + metrics
9. 判定 verdict / warm_start
```

### 4.1 评估口径

必须与 S2 FP32 baseline 一致：

```text
dataset split
preprocessing
input size
batch
decode / NMS
metric keys
```

口径不一致：

```text
s3.ptq_baseline=fail
evidence.reason=protocol_mismatch
```

### 4.2 指标

由 Contract / Profile / Practice 定义，例如：

```text
top1 / top5
mAP / mAP50
precision / recall
per-class metrics
latency（可选，S7 更权威）
```

MCP core 不认识具体指标名，只校验：

- 指标存在；
- 类型可比较；
- baseline 与 PTQ 口径一致；
- 容差来自 Profile。

## 5. 输出

```json
{
  "schema_version": 1,
  "checkpoint_id": "chk_...",
  "status": "pass",
  "quant_config": {
    "path": "...",
    "sha256": "..."
  },
  "calibration": {
    "split": "train",
    "sample_count": 512,
    "sample_sha256": "...",
    "disjoint_from_eval": true
  },
  "ptq_metrics": {},
  "fp32_reference": {
    "check_id": "chk_...",
    "metrics": {}
  },
  "drop": {},
  "verdict": "acceptable | qat_required | failed",
  "warm_start": true,
  "ptq_checkpoint": {
    "path": "...",
    "sha256": "..."
  },
  "attribution": {
    "kind": "config | calibration | structure | mixed | none",
    "detail": "..."
  },
  "evidence": {
    "log": "...",
    "calibration_manifest": "...",
    "ptq_onnx": "..."
  }
}
```

该输出在领域层对应 `PTQResult`（`05-domain.md` 19.3），
并写入 S3Handoff / S4Handoff，S5 通过 `warm_start` / `ptq_checkpoint` 消费。

指标交接使用已登记的 CheckResult。S2 起，Handoff 提供 `dataset` 和 `fp32_reference`，引用数据集校验与原生 FP32 基线的 CheckResult；S3 起增加 `ptq`，提供 `check_id`、`evidence_refs` 和项目已输出的 `ptq_metrics`。标准 Job 可在 `data.ptq_result.ptq_metrics` 或 `data.ptq_metrics` 提供指标，也可使用既有的 `metrics` 或 `ptq` 指标对象。后继阶段的 `handoff_in` 校验通过后返回相同的证据和指标。原生 FP32 数值来自 `s2.baseline`，修补后的基线继续单独保留。

通用 Adapter 从 `s2.dataset` Job 的 `{dataset}` 参数保存已传给项目的数据集路径。项目在结果中显式记录的 `dataset_path` 优先，历史证据有路径时沿用该路径。

## 6. verdict

### 6.1 `acceptable`

- PTQ 指标在 Profile 容差内；
- 校准与评估口径一致；
- PTQ checkpoint 可加载；
- 可以进入 S4/S5；
- `warm_start=true` 时 S5 可从 PTQ 初始化。

注意：`acceptable` 不等于“可以跳过 QAT”。无论 PTQ 是否 acceptable，**S5 正式 QAT 都必须执行**；不存在跳过 S5 的路径。

### 6.2 `qat_required`

- PTQ 可运行，但指标不足；
- 记录 drop / attribution；
- 进入 S4/S5 正式 QAT；
- 默认 `warm_start=true`（如果 PTQ checkpoint 可用且 Profile 允许）。

### 6.3 `failed`

- 校准失败；
- 指标解析失败；
- 校准集污染；
- 评估口径不一致；
- PTQ checkpoint 不可用；
- 配置/结构导致无法运行。

`failed` 阻断 S3，不能进入 S4。

## 7. warm start

```text
warm_start=true
  -> S5 init = ptq_checkpoint

warm_start=false
  -> S5 init = S2 FP32 checkpoint
```

决策依据：

- PTQ checkpoint 是否可加载；
- PTQ 是否引入不可恢复的结构/量化状态；
- Profile 是否允许；
- 人类是否接受。

S5 必须记录：

```text
init_checkpoint
init_source = ptq | fp32
warm_start_reason
```

## 8. Gate

```text
s3.ptq_baseline:
  status = pass
  evidence 完整
  calibration.disjoint_from_eval = true
  verdict != failed
```

`acceptable` / `qat_required` 都是 pass；两者都必须进入 S4/S5，区别在 warm start、attribution 和后续策略。S5 不可跳过。

## 9. 失败路由

| 失败 | 路由 |
|---|---|
| quant config 无效 / 节点不存在 | S3 `s3.quant_config` |
| 校准集污染 / 样本不足 | S3 `s3.ptq_baseline` 重跑 |
| 结构导致 PTQ 无法运行 | S3 `structure_preflight` / S2 `model_surgery` |
| 评估口径不一致 | S3 重跑，修 Profile/Protocol |
| PTQ 精度不足 | 进入 S5 QAT；是否 waive 由人确认 |
| PTQ 精度不可接受且 QAT 无望 | 人裁决：改 config / 改结构 / 放弃 |

## 10. 与 S4/S5/S6 的关系

### S2

S2 不保存、不读取 PTQ 指标，也不重新跑 PTQ。S7 诊断直接读取
`s3.ptq_baseline` 的 PTQ metrics；PTQ 修复回 S3。

### S4

- `s4.smoke` 可以使用 PTQ checkpoint；
- `s4.structure` 仍检查 QuantONNX 结构；
- PTQ 不是 S4 的 Gate；S4 不重新做 PTQ。

### S5

- S5 是必经阶段；`acceptable` / `qat_required` 都不能跳过；
- `warm_start=true` 从 PTQ 初始化；
- `warm_start=false` 从 FP32 初始化；
- `s5.qat_eval` 与 S2 baseline 同口径；
- S5 不重新跑 PTQ。

### S6

- S6 使用 S5 best；
- PTQ metrics 只作为 lineage/对比，不作为最终交付指标；
- S7Report 记录 fp32 / qat / evaluation 三组指标。

## 11. 失效

PTQ 结果在以下变化时失效：

- quant config 变化；
- calibration manifest 变化；
- model / checkpoint / Contract 变化；
- QatScope 变化；
- toolchain / env fingerprint 变化；
- S2 baseline 变化。

失效后：

```text
s3.ptq_baseline stale
  -> S4/S5/S6/S7 不可复用
  -> 重跑 S3
```

## 12. 测试矩阵

```text
ptq_pass / acceptable / qat_required
calibration_empty / insufficient / polluted / wrong split
config_invalid / node_missing / bitwidth_mismatch
protocol_mismatch
metric_missing / parse_failed
ptq_checkpoint_missing / unloadable
warm_start_true / false / not_allowed
s3_gate_accepts_acceptable / rejects_failed
```

## 13. 待决问题

1. PTQ 校准样本数默认值；由 Practice/Profile 定。
2. PTQ 是否要求导出独立 ONNX；P0 建议保留 checkpoint + metrics，ONNX 可选。
3. PTQ attribution 的自动化程度；P0 可先记录 config/calibration/structure 粗分类。
4. PTQ 与 S4 smoke 的 init 关系；是否所有 smoke 都从 PTQ 初始化。

## 14. 相关文档

- [03-stages.md](03-stages.md)
- [05-domain.md](05-domain.md)
- [07-verification.md](07-verification.md)
