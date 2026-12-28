---
id: stages.s7_evaluate.evaluation_binding
title: S7 评测模型或协议绑定不符
version: 1
stages: [s7_evaluate]
checkpoints: [s7.board_result, s7.sim_result]
findings: [s7_board_axmodel_mismatch, s7_sim_axmodel_mismatch, s7_board_protocol_mismatch, s7_sim_protocol_mismatch]
---

## 现象

实际评测的 AXModel SHA-256 或评估协议与交付证据不符。

## 成因

评估入口可能读取了旧 AXModel，或采用了不同的样本划分、输入处理、输出映射或测量口径。

## 判断顺序

先比对 S6 Handoff 的 AXModel 哈希，再查 S2 验证样本和 S7 声明的评测协议。

## 修复

使用 S6 已登记的模型和约定的验证划分重新测量，并显式登记实际输入绑定及协议。

## 验证

用新结果核对模型、设备或仿真类型、完整样本覆盖及评测协议。

## 相关

AXERA 阶段设计 §9.2–9.3。

拆分自 `practices.qat-axera.evaluation_failures`。
