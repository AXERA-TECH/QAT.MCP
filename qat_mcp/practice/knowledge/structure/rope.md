---
id: structure.rope
title: RoPE 的结构确认与折叠条件
version: 4
stages: [s2_baseline_validation]
checkpoints: [s2.knowledge_route]
structure_tags: [rope]
symptoms: [rope_detected, rope_candidate]
priority: 0
---

## 现象

旋转位置编码（RoPE）可能以显式算子、独立模块或内联的正弦、余弦与成对通道旋转出现在注意力路径中。

## 成因

RoPE 的旋转系数由位置决定。图中的位置输入、序列长度或缓存偏移会影响系数能否在编译时确定。

## 判断顺序

1. 登记原生 FP32 基线后，从该模型的部署 forward 图定位 Q、K 的旋转位置。源码或模块命名命中时，确认实际调用路径。
2. 检查 position IDs、序列长度、offset、缩放、旋转维度和交错布局。固定位置域下可评估预计算三角表或常量折叠。
3. 动态位置、动态长度或缓存偏移仍参与运行时计算时，保留相应输入依赖，并检查目标编译路径支持的等价表示。

## 修复

部署位置域固定时，可将已知位置对应的三角表预计算为常量。需要调整模型 forward 时，在 S2 登记并验证补丁。

## 验证

修改 forward 后重新检查模型结构，以原始浮点权重进行 strict load，并以修改前源码为参考执行 CPU/CUDA 前向等价性验证。验证覆盖目标位置范围、布局及边界位置。
语义变更时，单独记录改造后的任务指标与原生 FP32 基线的差值。

## 相关

- [[stages.s2_baseline_validation.entry]]
