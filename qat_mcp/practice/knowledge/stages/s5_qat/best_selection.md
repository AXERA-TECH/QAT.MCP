---
id: stages.s5_qat.best_selection
title: 正式 QAT 候选选优或 best.pt 验收失败
version: 1
stages: [s5_qat]
checkpoints: [s5.best_selection, s5.best_checkpoint]
findings: [s5_best_checkpoint_missing, s5_best_selection_invalid]
symptoms: [qat_best_selection_mismatch]
---

## 现象

候选选优结果与记录的指标、训练进度或 `best.pt` 哈希不一致，或者获胜权重缺失、无法加载。

## 成因

候选可能采用不同的验证划分、指标方向配置错误或平局时选择了较晚的权重。登记的 `best.pt` 也可能来自另一份训练结果。

## 判断顺序

核对每个候选的完整验证证据、指标方向和同分规则，再比较获胜候选与 `best.pt` 的文件哈希。

## 修复

基于同一验证协议重新确认胜出候选，登记同一份权重的 `best.pt`，并保存选优依据。

## 验证

确认登记的 `best.pt` 与获胜候选哈希一致，S5 复评和 S6 导出都引用这份权重。

## 相关

AXERA 阶段设计 §7.1、§7.4。

拆分自 `practices.qat-axera.formal_training`。
