---
id: stages.s7_evaluate.entry
title: AXERA S7 板端与仿真入场查验
version: 1
stages: [s7_evaluate]
subflows: [s7.knowledge_route]
checkpoints: [s7.knowledge_route]
---

## 判断顺序

核对 S6 AXModel SHA-256、实际设备或仿真能力、评测协议、输入预处理和输出映射。核对 S2 验证划分和 Profile 阈值。测性能时记录 warmup、repeat、输入尺寸和 NPU mode。

## 验证

登记所选模式的评测证据和实际 AXModel 绑定，并核对验证集覆盖。

## 相关

[[stages.s7_evaluate.evaluation_binding]]、[[stages.s7_evaluate.evaluation_metrics]]。

拆分自 `practices.qat-axera.evaluation_failures`。
