---
id: structure.device_placement
title: 模型、张量与导出输入的设备放置
version: 2
stages: [s3_prepare_ptq]
checkpoints: [s3.readiness_torch, s3.graph_import, s3.graph_alignment]
structure_tags: [device-placement]
symptoms: [device_placement_mismatch]
findings: [s3_device_placement_mismatch]
---

## 现象

PT2E 导出或运行时报 CPU、CUDA 张量跨设备错误，或图输入与缓冲区所在设备不一致。

## 成因

参数、buffer 和示例输入可能分批迁移。前向中临时创建的 tensor 也可能落到默认设备。

## 判断顺序

核对输入、参数、buffer 和普通属性中的 Tensor 的实际设备。检查 checkpoint 加载、模型迁移和 forward 中创建张量的顺序，定位未注册的 buffer 或写死的设备选择。

## 修复

在 S3 校正导出和调用时的设备放置，模型 forward 中的源码调整由 S2 验证。

## 验证

在目标设备上重跑 eager、export_for_training 与 PT2E 对齐，并记录具体设备与失败位置。

## 相关

v2 S3 详细设计、AXERA 阶段设计 §5。
