---
id: stages.s2_baseline_validation.entry
title: AXERA 部署模型的 FP32 结构检查
version: 1
stages: [s2_baseline_validation]
---

## 判断顺序

使用项目的部署 forward 和 ModelSpec 输入核对模块、输入和输出结构。保留实际覆盖的输入口径和图来源，用于解释内联算子的检查结果。

## 验证

核对 eager 输出与 Contract，并用原始 checkpoint 进行严格加载。需要修改结构时，保留修改前的源码与基线证据。

## 相关

迁移自 `practices.qat-axera.fp32_structure`。
