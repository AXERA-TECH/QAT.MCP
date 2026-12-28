---
id: structure.training_branches
title: 最终 QuantONNX 残留训练分支与辅助输出
version: 1
stages: [s6_export_final]
checkpoints: [s6.final_export, s6.output_contract, s6.structure]
findings: [s6_training_branch_remaining, s6_output_contract_mismatch, s6_output_name_mismatch, s6_output_order_mismatch, s6_output_dtype_mismatch]
---

## 现象

最终图中仍有辅助 head、loss 路径或多余部署输出。

## 成因

训练态 forward 可能把辅助输出传给导出入口，或输出 selector 覆盖不足。

## 判断顺序

从输出契约反向定位图中仍可达的辅助 head、loss、监督输出和无用分支。核对部署 forward 的包装和输出 selector，例如从训练态的字典输出选择部署所需的 logits。排查重参数化分支时同时查验 S2 登记的部署图。

## 修复

按部署 Contract 在导出入口选择实际需要的输出，随后重新生成最终图。

## 验证

从已登记的 `best.pt` 与冻结量化配置重新导出，通过部署 wrapper 确定输出。对照浮点部署图逐项核对名称、数量、顺序、dtype 与 Q/DQ 边界，并重跑 S6 终检。

## 相关

[[structure.reparameterization]]、[[stages.s6_export_final.entry]]。
