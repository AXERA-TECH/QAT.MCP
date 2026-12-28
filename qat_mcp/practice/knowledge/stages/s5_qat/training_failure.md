---
id: stages.s5_qat.training_failure
title: 正式 QAT 训练中断或 loss 异常
version: 1
stages: [s5_qat]
checkpoints: [s5.train_complete]
findings: [s5_train_failed, s5_loss_nonfinite, s5_epochs_incomplete]
symptoms: [qat_training_interrupted, qat_loss_nonfinite]
---

## 现象

正式训练异常退出、loss 变为 NaN/Inf、震荡或收敛缓慢，或登记的训练轮次与计划不符。

## 成因

初始化权重、冻结量化配置、训练状态或优化器设置可能失配。数据覆盖不足、学习率与 batch 配置不协调，或者量化产生非有限张量，也会造成异常。

## 判断顺序

定位首个异常 step，核对恢复权重、优化器和量化状态。样本覆盖失败时按轮次比较实际消费的 ID 和 S2 清单，检查 sampler、`drop_last` 与划分。loss 震荡或收敛平台化时核对实际增强、学习率、`batch`（是否误写 `batch_size` 或被训练脚本静默忽略退化为 `batch=1`）、优化器、weight decay 和验证时的 observer 状态。

## 修复

根据首个失败证据修正初始化、数据入口或训练配置。调参时固定其余变量，记录逐轮 loss 和验证指标。出现首个非有限张量时可进一步查找数值异常源。

## 验证

重跑 S5 正式训练，验证 loss 有限、轮次齐全，每轮训练和候选评估覆盖 S2 声明的划分。

## 相关

[[structure.fake_quant_nonfinite]]、[[stages.s5_qat.entry]]。

拆分自 `practices.qat-axera.formal_training`。
