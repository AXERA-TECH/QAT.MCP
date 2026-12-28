---
id: structure.pulsar2_config
title: Pulsar2 配置与当前 QuantONNX 的绑定
version: 1
stages: [s6_export_final]
checkpoints: [s6.pulsar2_config, s6.convert_axmodel]
findings: [s6_pulsar2_config_invalid, s6_convert_axmodel_failed, s6_convert_unsupported_op]
---

## 现象

配置引用的节点找不到，编译出现缺少 DequantizeLinear、额外 requant 或不支持的算子。

## 成因

Pulsar2 配置可能沿用另一个导出图的路径或 layer override，或者未覆盖实际量化域。

## 判断顺序

每次从本次登记的 `_slim.onnx` 核对并生成 Pulsar2 配置。节点名找不到、缺 DequantizeLinear 或出现额外 requant 时，先比较输入 ONNX 的路径、SHA-256 和 layer override 引用。逐项核对 Attention、MatMul、GridSample 的节点名及实际 Q/DQ 量化域，记录编译器报告的不支持节点和量化边界。

## 修复

用当前已验收的 ONNX 重新生成配置，核对特殊算子的节点名与量化域后重试编译。

## 验证

核对配置输入和所有 override 均对应当前导出图，使用已终检的 QuantONNX 与当前配置重新编译。登记实际配置和 AXModel 的引用及哈希，由 S7 评测已交付的模型。

## 相关

[[stages.s6_export_final.entry]]、[[structure.quant_spec]]。

迁移自 `practices.qat-axera.pulsar2_graph_config`。
