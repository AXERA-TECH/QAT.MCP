---
id: stages.s2_baseline_validation.float_onnx_precheck
title: Float ONNX opset 21 预检失败
version: 1
stages: [s2_baseline_validation]
checkpoints: [s2.float_onnx]
findings: [s2_float_onnx_export_failed, s2_float_onnx_opset_mismatch, s2_float_onnx_checker_failed, s2_float_onnx_ort_failed, s2_float_onnx_contract_mismatch]
---

## 现象

Float ONNX opset 21 导出、图检查、加载或部署 Contract 校验失败。

## 成因

与导出器支持、动态维度、特殊算子、输入配置或模型输出分支相关。

## 判断顺序

先区分导出进程退出、opset 不符、ONNX checker 拒绝、ORT 加载失败与输出契约差异。记录实际导出器和依赖版本、动态维度、特殊算子及相关输出分支。opset 21 预检有助于提前发现后续使用该 opset 的导出问题，例如 int16 Q/DQ 链路。

## 修复

有明确修复依据时修正导出入口并重试。保留原结果，按 S2 的可选预检规则记录跳过原因。

## 验证

预检再次执行时，用同一输入核对 eager 和 ONNX 输出的形状、布局与数值。按 S2 的可选预检规则保存失败及跳过原因，然后继续 PT2E 对齐和后续 QuantONNX 验收。

## 相关

[[stages.s2_baseline_validation.entry]]、[[stages.s1_env_setup.environment_mismatch]]。

迁移自 `practices.qat-axera.float_onnx_precheck`。
