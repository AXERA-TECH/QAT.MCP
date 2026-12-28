---
id: stages.s2_baseline_validation.baseline_protocol
title: 本地 FP32 基线与发布指标的口径核对
version: 1
stages: [s2_baseline_validation]
checkpoints: [s2.baseline]
findings: [s2_baseline_metric_drop, s2_baseline_protocol_mismatch]
---

## 现象

本地 FP32 指标与发布值偏离，或基线检查报告协议不一致。

## 成因

权重、模型变体、数据划分或前后处理中的任一差异都可能影响对比。

## 判断顺序

本地 FP32 与发布指标有差异时，先核对模型变体、结构配置、原始 checkpoint 及类别映射。再对照实际评估的数据划分、输入尺寸、预处理、后处理、评估参数和指标实现。带多种 head 或 end-to-end 开关的项目同时核对部署输出契约。

## 修复

统一模型和评估配置后重跑基线，记录与公开结果的已知口径差异。

## 验证

用固定的模型、权重和评估协议重新取得可复现的本地基线，记录与发布指标的口径差异。下游 PTQ、QAT 和交付评估引用同一口径的本地 FP32 证据。

## 相关

[[stages.s2_baseline_validation.entry]]、[[stages.s5_qat.metric_drop]]。

迁移自 `practices.qat-axera.fp32_baseline_protocol`。
