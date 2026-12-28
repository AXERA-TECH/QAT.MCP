---
id: stages.s7_evaluate.evaluation_mode
title: S7 板端或仿真模式无法确定
version: 1
stages: [s7_evaluate]
checkpoints: [s7.select_eval_mode]
findings: [s7_evaluation_mode_unresolved]
---

## 现象

S7 无法根据 Profile 和可用能力确定评测模式。

## 成因

Profile 指定的设备或仿真入口当前不可用，或自动选择时两类能力都缺失。

## 判断顺序

核对请求的评测模式、设备可用性和项目声明的仿真能力。

## 修复

恢复请求模式的能力，或按项目配置选择可用的评测模式。

## 验证

重跑评测模式选择，登记实际使用模式与选择原因。

## 相关

AXERA 阶段设计 §9.1。

拆分自 `practices.qat-axera.evaluation_failures`。
