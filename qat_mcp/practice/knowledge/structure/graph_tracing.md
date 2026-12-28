---
id: structure.graph_tracing
title: PT2E 导出与 eager 数值对齐
version: 4
stages: [s3_prepare_ptq]
subflows: [s3.inspect]
checkpoints: [s3.graph_import, s3.graph_alignment]
structure_tags: [graph-tracing]
symptoms: [graph_numeric_drift]
findings: [s3_forward_failed, s3_export_for_training_failed, s3_eager_exported_mismatch, s3_prepared_exported_mismatch]
---

## 现象

在权重和输入一致时，eager 到 exported 或 exported 到 prepared 的数值差异从某模块开始放大。

## 成因

Python 控制流、可变状态或 PT2E 重写可能改变图的实际依赖。

## 判断顺序

用同一份权重、同一批输入对比 eager、export_for_training 和关闭 observer 与 fake quant 的 prepared 图。先复现第一处差异，再核对前向中的 Python 控制流、生成器、列表突变和可变状态。若差异只出现在 prepared 图，检查 PT2E 重写和模块状态。

在 SPPF 或 C2f 一类串行结构中，检查是否用 `extend` 消费一边读取 `y[-1]` 一边追加到同一列表的生成器。用图节点的输入关系核对各步是否依次消费上一轮输出。追踪图丢失串行依赖时，可在模型源码中改为显式中间变量或逐步 `append`。

## 修复

模型图依赖在 S2 显式表达并验证等价性。量化框架重写问题由 S3 修复并复验。

## 验证

记录首个偏差节点和相应的 graph context。PT2E 层修复后重跑 S3 对齐。定位到源模型 forward 语义时，将源码位置和证据交给 S2 复验。

## 相关

[[structure.output_contract]]、[[stages.s3_prepare_ptq.entry]]。
