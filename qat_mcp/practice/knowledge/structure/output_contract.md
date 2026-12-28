---
id: structure.output_contract
title: PT2E 构图中的部署输出契约
version: 1
stages: [s3_prepare_ptq]
checkpoints: [s3.graph_import, s3.graph_alignment]
symptoms: [output_contract_broken]
findings: [s3_source_contract_mismatch, s3_export_for_training_contract_mismatch, s3_prepared_qat_contract_mismatch]
structure_tags: [graph-tracing]
---

## 现象

eager、exported 或 prepared 图的输出数量、顺序、形状或 dtype 与同一部署 Contract 不符。

## 成因

导出包装或重写可能改变输出结构，也可能使用了不同的输入规格或项目配置。

## 判断顺序

用 S2 的部署输入和 Contract 对照 eager、export_for_training 与 prepared 输出的名称、顺序、形状和 dtype。定位第一处差异，保留对应图和输入证据。

## 修复

在首个差异所在阶段修复部署入口或运行时，按 scope 登记变更。

## 验证

源模型的部署输出有变化时交由 S2 校验 Contract。PT2E 构图产生差异时，修复后重跑 S3 对齐并复验输出签名。

## 相关

AXERA 阶段设计 §4–5。

迁移自 `practices.qat-axera.output_contracts`。
