---
id: stages.s5_qat.metric_drop
title: best.pt 复评失败或精度下降
version: 1
stages: [s5_qat]
checkpoints: [s5.qat_eval]
findings: [s5_qat_eval_failed, s5_metric_drop, s5_protocol_mismatch, s5_qat_scope_accuracy_drop]
symptoms: [qat_validation_drift]
---

## 现象

`best.pt` 复评失败、协议与 S2 不符，或者 QAT 验证指标较 FP32 和 PTQ 基线出现异常下降。

## 成因

权重、量化配置或验证协议可能失配。口径一致时，核查训练配置（如继承了不适合当前架构的 `sgd` / `observer_frozen=true` 默认值）、observer 收敛状态、量化范围、构图配置与 QDQ 边界。浮点对照也退化时，训练数据和优化策略同样是候选因素。

## 判断顺序

核对 `best.pt`、冻结配置、实际验证样本和协议。用同口径的 S2 FP32、S3 PTQ 与 S5 QAT 指标定位首个明显差异，并对比 Prepared（fake-quant）与 Converted（QuantONNX/导出后）输出（cos / MAE / max_abs）及逐轮曲线。若 `training_config` 沿用了默认的 `sgd` 或 `observer_frozen=true`，优先做优化器（`adamw` vs `sgd`）与 observer 冻结策略（不冻结或 `observer_freeze_epoch` 延迟冻结）消融，而非盲目增加 epoch。

## 修复

修正验证绑定或口径后重评；若 Prepared 与 Converted 差距大，排查 QDQ 边界与转换配置；若 Prepared 本身未恢复，按架构特点调整优化器与 observer 冻结策略后重新登记。仍有差异时，用原失败 CheckResult 登记归因，按证据定位到量化范围、构图配置或训练阶段。

## 验证

使用完整验证划分重新评估，确认覆盖、协议和 `best.pt` 绑定，并保存与基线可比的指标。

## 相关

[[stages.s5_qat.entry]]、[[stages.s5_qat.accuracy_tuning]]、[[stages.s5_qat.training_failure]]、[[structure.requant]]、[[structure.pulsar2_qdq_load]]。

拆分自 `practices.qat-axera.formal_training`。
