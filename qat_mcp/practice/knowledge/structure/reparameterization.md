---
id: structure.reparameterization
title: 重参数化结构的部署图与 QAT 准备
version: 1
stages: [s2_baseline_validation, s3_prepare_ptq, s6_export_final]
checkpoints: [s2.model_structure, s2.knowledge_route, s2.weight_load, s2.equivalence, s3.structure_preflight, s6.final_export, s6.structure]
structure_tags: [reparameterization]
findings: [s6_reparameterization_not_fused]
---

## 现象

部署图仍保留训练态多分支，或训练权重与折叠后部署模型的结构不一致。

## 成因

折叠会吸收分支 BN 并改变 Q/DQ 边界，训练权重与部署态权重需要按各自结构加载。

## 判断顺序

RepVGG、RepDWConv 等结构可能在训练时含多个分支，部署时则折叠为单分支。折叠会吸收分支 BN，并改变 fake-quant 边界和分支级 qparams。S2 先识别原生模型与部署浮点图的结构和权重来源，并判断项目提供的是训练态权重还是部署态权重。

## 修复

在 S2 核对并确定部署结构，随后从验收通过的浮点部署图重建 S3 构图与校准。

## 验证

涉及源码修复时，在 S2 保留补丁前基线，验证原 checkpoint 严格加载或显式权重映射、部署输出契约及折叠前后数值等价性。S3 使用验收后的部署浮点图重新 prepare、对齐和校准。S6 检查残留的重参数化训练分支及最终 Q/DQ 边界，记录对应的模型节点与原 S2 证据。

## 相关

[[stages.s2_baseline_validation.entry]]、[[stages.s3_prepare_ptq.entry]]。
