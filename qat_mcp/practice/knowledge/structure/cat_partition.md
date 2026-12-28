---
id: structure.cat_partition
title: CAT annotator 的空输出分区
version: 1
stages: [s4_structure_smoke]
checkpoints: [s4.structure, s4.readiness_onnx, s4.structure_recheck]
findings: [s4_cat_partition]
---

## 现象

量化标注在 CAT 分区的输出节点为空时抛出 IndexError。

## 成因

无用分支可能使 CAT 分区没有消费者，也可能是 annotator 对空输出分区的处理不完整。

## 判断顺序

`_annotate_cat` 在处理 `output_nodes` 时触发 `IndexError`，先核对对应 CAT 分区是否为空、输出是否有消费者，以及导出的图是否保留了无用分支。再区分模型输出选择和量化器对空分区的处理。源码死分支归 S2 处理，annotator 缺少空分区保护时归 S3 的工具链修复。

## 修复

按定位结果在 S2 修复源码死分支，或在 S3 修复空分区处理。

## 验证

保留能复现的最小分区和原图位置。修复后重新 prepare、convert 并通过 S4 复检，确认有效 CAT 路径的输入输出 Q/DQ 和量化参数符合规范。

## 相关

[[structure.missing_qdq]]、[[stages.s4_structure_smoke.entry]]。
