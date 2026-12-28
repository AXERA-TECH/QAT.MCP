---
id: structure.dropout
title: PT2E 模式切换后的 Dropout 概率漂移
version: 1
stages: [s3_prepare_ptq, s4_structure_smoke, s5_qat]
checkpoints: [s3.readiness_torch, s3.graph_alignment, s4.smoke, s5.train_complete, s5.qat_eval]
symptoms: [dropout_probability_drift]
---

## 现象

PT2E 模式切换后，Dropout 的概率或 training flag 与原模型不符，训练指标可能突然下降。

## 成因

模式切换或图重写可能替换 Dropout 节点并采用不同概率。

## 判断顺序

readiness 或训练检查报告 Dropout 概率漂移时，对比 eager、exported 和 prepared 图的 `p` 与 `training`。重点检查 `allow_exported_model_train_eval` 和 `move_exported_model_to_train` 前后的节点，确认模式切换是否重写了项目声明的概率。如果原模型的 `p=0` 被改写为 `0.5`，随机扰动可能在 TopK 或 Attention 路径中放大。

## 修复

在 S3 的运行时或训练 harness 中保持原模型的 Dropout 语义，并按受影响阶段回归。

## 验证

定位到训练 harness 或 PT2E 重写时，在 S3 修复运行时并重验对齐。记录训练及验证前 Dropout 的实际概率与模式，用 S4 Smoke 复现训练路径后再比较 S5 曲线。诊断时可用同一权重和输入对比开关 fake-quant 前后的结果。

## 相关

[[structure.batchnorm]]、[[stages.s5_qat.training_failure]]。
