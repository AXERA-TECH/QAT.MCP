---
id: stages.s6_export_final.entry
title: AXERA S6 最终导出与编译入场检查
version: 1
stages: [s6_export_final]
subflows: [s6.knowledge_entry]
checkpoints: [s6.knowledge_entry]
---

## 判断顺序

登记顺序为 `s6.final_export`、`s6.output_contract`、`s6.convert_metrics`、`s6.structure`、`s6.pulsar2_config`、`s6.convert_axmodel`。

从 S5 Handoff 的 best checkpoint 导出最终 QuantONNX，确认部署图和外置数据均有哈希记录。终检、转换态评估与编译使用同一份图，Pulsar2 配置也须对应这份图。

按任务选择部署输出，检查辅助头、损失分支和中间输出是否进入导出图。根据当前 ONNX 生成 Pulsar2 配置并核对 layer override。

## 验证

检查输出名称、顺序、类型与 Contract 一致，并核对最终图的结构报告和转换态指标。编译完成后登记最终 AXModel 的 SHA-256，供 S7 评测绑定。

## 相关

迁移自 `practices.qat-axera.final_export_entry`。
