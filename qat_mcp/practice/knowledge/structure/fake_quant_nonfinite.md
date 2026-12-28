---
id: structure.fake_quant_nonfinite
title: 校准、Smoke 或训练中的 fake-quant 非有限值
version: 1
stages: [s3_prepare_ptq, s4_structure_smoke, s5_qat]
checkpoints: [s3.ptq_baseline, s4.structure, s4.smoke, s4.structure_recheck, s5.train_complete]
symptoms: [fake_quant_nonfinite]
findings: [s4_smoke_loss_nonfinite]
---

## 现象

校准、Smoke 或训练出现 NaN、Inf 或非有限 loss。

## 成因

fake-quant 可能把小正数舍入为零，随后求逆、log 或 rsqrt 会产生非有限值。

## 判断顺序

遇到 `min nan should be less than max nan` 或非有限 loss 时，用固定输入定位首个 NaN 或 Inf，核对 fake-quant 前后的张量和 observer 统计。小正数被舍入成零后，位置编码的求逆、`inverse_sigmoid` 的 `log` 和 RMSNorm 的 `rsqrt` 都可能产生非有限值。全零 warmup 输入也可能使统计退化。

## 修复

按首个异常张量选择等价改写、输入修正或数值保护，检查改动对浮点语义的影响。

## 验证

先用同一输入切换 fake-quant 复现，再核对实际校准或 warmup 样本。按首个异常选择等价改写、输入修正或数值保护。调整 epsilon 或方差下限时，按 S2 的模型改造流程实测语义影响。重跑受影响的校准、Smoke 或正式训练，确认首个异常位置及最终 loss 恢复为有限值。

## 相关

[[stages.s3_prepare_ptq.entry]]、[[stages.s5_qat.training_failure]]。
