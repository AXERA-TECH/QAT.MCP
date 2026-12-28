---
id: structure.fused_patterns
title: Fused Pattern（MatMul+Bias / Norm+Affine）与线性层 per-channel 例外
version: 1
stages: [s4_structure_smoke, s6_export_final]
checkpoints: [s4.structure, s4.structure_recheck, s6.structure]
findings: [s4_quant_spec_verify_failed, s6_quant_spec_verify_failed]
structure_tags: [quantization-domain, passive-op]
---

## 现象

线性层 `MatMul(activation, weight_per_channel) + Add(bias)`、`Conv + Add(bias)` 或 `InstanceNormalization/LayerNormalization + Mul + Add` 在 `AXERA_QUANT_SPEC` 逐算子模式匹配下报错（规则 `4`、`5`、`5.1`、`5.3`、`5.7`、`3.5`）。

## 成因

`AXERA_QUANT_SPEC` 按单算子独立 QDQ 边匹配，未内置识别融合线性层与 norm affine 单元：
- 把线性层 `MatMul` 与 `Add(bias)` 拆成两个独立算子，要求中间也插 QDQ 和 bias QDQ；
- 把 `MatMul(activation, weight_per_channel)` 误按 activation x activation 的注意力 `MatMul` 要求 per-tensor 量化。

## 判断顺序

1. 区分 `MatMul` 类型：`input[1]` 可追溯到常量权重 initializer 的属于带权重计算算子（与 `Conv`/`ConvTranspose`/`Gemm` 一致，**激活 per-tensor、权重 per-channel S8**），两侧均为 activation 的才是注意力 `MatMul`。
2. 区分 `Add` 类型：另一输入为常量 bias initializer 且广播匹配输出通道维的，属于融合 bias；两侧均为 activation 的才是残差 `Add`，必须保留独立 QDQ。

## 修复

1. 严格保持**激活 per-tensor、权重 per-channel S8** 的通用量化约定，禁止为绕过检查而把 `Linear`/`Conv` 等权重改为 per-tensor，也不要在 `MatMul` 与 `Add(bias)` 之间或常量权重 `Transpose` 后强插冗余 QDQ / `Identity`。
2. 通过 `fused_patterns.py` 与 `quant_spec_worker.py` 的 `data.fused_patterns`（如 `linear_weight`、`matmul_add_bias`、`conv_bias`、`norm_affine`）过滤融合内部规则违规，并将覆盖记录写入 `pattern_exceptions`。
3. 严禁静默忽略违规；`pattern_exceptions` 必须随 `check.json` 与 Handoff 呈现并由操作者签核确认。

## 验证

确认 `check.json` 中硬错误为 0，`pattern_exceptions` 仅覆盖严格匹配的融合节点，且经 Pulsar2 试编译与仿真/精度指标验证无退化。

## 相关

[[structure.quant_spec]]、[[structure.pulsar2_qdq_load]]、[[structure.missing_qdq]]。
