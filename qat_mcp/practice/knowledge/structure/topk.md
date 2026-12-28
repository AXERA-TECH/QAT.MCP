---
id: structure.topk
title: TopK 的部署边界与训练排序抖动
version: 1
stages: [s2_baseline_validation, s5_qat]
checkpoints: [s2.model_structure, s2.knowledge_route, s5.train_complete, s5.qat_eval]
structure_tags: [topk]
symptoms: [topk_rank_instability]
---

## 现象

量化后 TopK 分界附近候选交换排名，训练 assignment 或部署输出可能随之变化。

## 成因

接近的分数在量化后可能落到相同区间或发生相对顺序变化。

## 判断顺序

S2 发现 TopK 时，分别记录它在部署后处理和训练 assignment 中的用途，核对输出 Contract 以及分数与索引分支的量化范围。S5 若报告排序抖动，追踪量化前后的候选分数、分界处的分数间隔、实际被选中的索引集合和 loss 变化。

## 修复

结构或协议不符时按证据修复对应入口。训练排序抖动先通过对照实验验证归因。

## 验证

固定输入、权重和评估口径，对比浮点及 QAT 的候选集合。记录排序变化是否与梯度或验证异常同时出现。候选排序的变化用于验证归因假设，该机制仍待闭环。

## 相关

[[stages.s2_baseline_validation.entry]]、[[stages.s5_qat.metric_drop]]。
