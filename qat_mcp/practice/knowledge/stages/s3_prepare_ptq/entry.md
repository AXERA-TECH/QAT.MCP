---
id: stages.s3_prepare_ptq.entry
title: AXERA S3 入场查验
version: 3
stages: [s3_prepare_ptq]
subflows: [s3.knowledge_entry]
checkpoints: [s3.knowledge_entry, s3.quant_domain_profile]
---

## 判断顺序

登记顺序为 `s3.readiness_torch`、`s3.structure_preflight`、`s3.graph_import`、`s3.graph_alignment`。图对齐后（可选运行 `qat_quant_domain_profile` / `s3.quant_domain_profile` 采样 FP32 激活分布并推荐 `U4`/`S4`/`U8`/`S8`/`U16`/`S16` 量化域）再登记量化配置和 PTQ。

1. 核对 S2 交付的 checkpoint、部署输入和输出契约。检查参数、buffer 与输入设备，以及 BN、dropout、observer 的模式。
2. 从源码或 float 图排查 Q/DQ 边界风险，核对实际 ATen 算子和目标量化域是否有 QAT.axera 注解覆盖。保留图位置及源码映射。发现风险时，可用 `s3_structure_qdq_risk` 路由到 [[structure.missing_qdq]]。
3. 用相同 FP32 权重和输入验证 eager 到 export_for_training 的对齐，再验证关闭 observer 和 fake quant 后的 prepared 图。
4. 构图和量化配置通过后再执行 PTQ。涉及 QAT.axera 共用代码的修复需在新版工具链下重新登记图、配置和 PTQ 证据。

## 验证

检查各项的 CheckResult 是否能追溯到本次 S2 交付的模型以及当前工具链。

## 相关

- [[structure.bit_reduction]]
- 迁移自 `practices.qat-axera.pt2e_entry`。
