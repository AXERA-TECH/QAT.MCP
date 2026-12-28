---
id: stages.s7_evaluate.evaluation_metrics
title: S7 板端或仿真指标未达到阈值
version: 1
stages: [s7_evaluate]
checkpoints: [s7.board_result, s7.sim_result]
findings: [s7_board_performance_fail, s7_sim_performance_fail]
---

## 现象

板端或仿真的精度、性能或预测一致率未达到 Profile 阈值。

## 成因

差异可能来自部署图执行、输入预处理和后处理，也可能来自不同设备模式或测量预热条件。

## 判断顺序

核对 S6 AXModel 绑定和验证协议后，对同一样本先比 S6 ONNX 与 S7 AXModel 的原始输出，再查 decode、NMS 与最终指标。性能差异核对 warmup、repeat、输入尺寸、NPU mode 和工具版本。结合 S2 FP32、S3 PTQ 与 S5 QAT 指标缩小归因范围。

## 修复

按首个偏差所在环节修正评测设置或登记跨阶段归因。诊断引用对应的失败 CheckResult。

## 验证

重新评测已交付的 AXModel，核对完整样本集、协议、指标阈值和设备测量条件。

## 相关

[[stages.s7_evaluate.entry]]、[[stages.s7_evaluate.evaluation_binding]]。

拆分自 `practices.qat-axera.evaluation_failures`。
