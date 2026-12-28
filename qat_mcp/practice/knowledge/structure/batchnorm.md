---
id: structure.batchnorm
title: PT2E BatchNorm 状态与超参数漂移
version: 4
stages: [s3_prepare_ptq]
checkpoints: [s3.readiness_torch, s3.graph_alignment]
structure_tags: [batchnorm]
symptoms: [bn_hyperparam_drift]
findings: [s3_bn_hyperparam_mismatch]
---

## 现象

导出、prepare 或模式切换后，BN 的超参数、运行统计或输出与 eager 出现差异。

## 成因

PT2E 重写可能用框架默认参数生成新的 BN 节点，或改变 BN 统计量的使用路径。

## 判断顺序

对比 eager、导出图及 prepared 图的 BatchNorm eps、momentum、training flag 和 running stats。检查偏差是否随 PT2E 重写或训练与评估模式切换出现。

分别在 `prepare_qat_pt2e`、`move_exported_model_to_eval`、`allow_exported_model_train_eval` 和 `convert_pt2e` 的前后检查 BN 节点。原模型使用非默认参数时，转换过程中生成的 BN 可能回退到框架默认值。以原模型的实际超参数作为参照，在关闭 observer 和 fake-quant 的条件下定位首次偏移。

## 修复

在 S3 修复运行时的 BN 重写，保留原模型的超参数与训练、评估模式。

## 验证

用相同权重与输入复测 prepared 和导出图的逐层对齐，确认评估路径采用预期的 running stats。

## 相关

[[structure.graph_tracing]]、[[stages.s3_prepare_ptq.entry]]。
