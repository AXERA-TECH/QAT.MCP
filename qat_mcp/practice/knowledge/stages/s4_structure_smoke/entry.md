---
id: stages.s4_structure_smoke.entry
title: AXERA S4 结构预检与 Smoke 入场查验
version: 1
stages: [s4_structure_smoke]
subflows: [s4.knowledge_entry]
checkpoints: [s4.knowledge_entry]
---

## 判断顺序

登记顺序为 `s4.structure`、`s4.readiness_onnx`、`s4.smoke`、`s4.structure_recheck`、`s4.pulsar2_compile`。

1. 核对 S3 交接中的 PTQ 结果、量化配置和初始化权重。S3 延迟 Finding 提供定位线索，按当前 QuantONNX 证据复核。
2. 用 ONNX checker、ORT 和 AXERA 结构规则核对部署图，包括 BN、requant、Q/DQ 覆盖及输出契约。定位结构异常时保留违规节点。
3. 结构通过后执行短程 QAT Smoke。确认 loss 有限且有可加载的 checkpoint，再用该 checkpoint 重导出。
4. 用复检通过的 QuantONNX 做 Pulsar2 试编译。若定位到 QAT.axera 实现问题，交由 S3 修复并重验。

## 验证

核对试编译输入与结构复检登记的 ONNX 哈希一致，交接时关联 Smoke checkpoint 和 S3 PTQ 证据。

## 相关

迁移自 `practices.qat-axera.quantonnx_entry`。
