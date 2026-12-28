---
id: structure.requant
title: requant 的成因与修复
version: 3
stages: [s4_structure_smoke, s6_export_final]
checkpoints: [s4.structure, s4.readiness_onnx, s4.structure_recheck, s6.structure]
structure_tags: [requant, passive-op, quantization-domain]
symptoms: [requant_nodes_present, qparam_mismatch, qdq_chain_q_dq_q]
findings: [s4_requant_nodes_remaining, s4_requant_source]
---

## 现象

量化结构预检或导出图中出现 `_requant`，或者出现 Q→DQ→Q 且前后量化参数不同。

## 成因

1. **背靠背独立标注（最常见，且直接推高 QAT 训练显存）**：在 PT2E `prepare_qat_pt2e` 中，若相邻算子 `Op1 -> Op2` 同时标注了独立的 `output_qspec` 与 `input_qspec_map`（未使用 `SharedQuantizationSpec`），会直接在训练图中插入两个串联 `FusedMovingAvgObsFakeQuantize`，不仅成倍增加前向/反向 STE 显存与耗时，导出后还会形成 `DQ -> Q` 或 `DQ -> Identity -> Q` 背靠背重量化链。
2. **passive 算子两头加标注**：`clone`、`detach`、`permute`、`view`、`reshape`、`transpose`、`slice` 等 passive 算子前后 observer 独立时会产生不同量化参数；按规范应共享同一套 qparams，无需在每跳边界插入独立 Q/DQ。
3. **未融合细粒度原语展开**：如将原生支持的 `F.gelu` 展开为 `Mul -> Erf -> Add -> Mul -> Mul`，或 `InstanceNorm/LayerNorm + affine` 逐节点独立标注，会显著放大 `FakeQuantize`/QDQ 数量。
4. **跨域切换**：不同量化域的相邻算子（如 `U8`/`U16` 与 `MatMul` 要求的对称 `S8`/`S16`）或区域量化配置未命中时会触发重量化转换。

## 判断顺序

1. 先查看 `s4.structure` / `s6.structure` 返回的 `data.qdq_redundancy`（`qdq_node_ratio`、`dq_to_q_direct`、`dq_to_identity_to_q`、`passive_boundary_q`、`passive_chain_qdq`、`constant_foldable_ops`）与 `data.diagnostic_hints`，区分是 `qdq_repair` 导出补边还是 PT2E 训练图本身已插入过多 `FakeQuantize`。
2. 定位 requant 的输入、输出和前后算子，比较 dtype、scale、zero point，并确认逐张量或逐通道的量化口径。
3. 若前后算子应处于同一量化域，核对 `Op1 -> Op2` 是否误用独立 `QuantizationSpec`（应改用 `SharedQuantizationSpec` 或仅在单侧标注），以及 `reshape`/`transpose`/`slice`/`unsqueeze`/`expand` 等 passive 算子链是否违反 `AXERA_QUANT_SPEC` §6.6 在内部每跳插了 `FakeQuantize`/QDQ。
4. 若量化域不同，核对目标算子和 AXERA 量化规范（如 `MatMul` 仅允许对称 `S8`/`S16`）。沿 Attention 或 MatMul 子图查看是否重复切换，再判断是否可调整区域边界或全局改用 `S16`。

## 修复

1. **治本（PT2E 量化器侧，同步降低训练显存）**：
   - 对 `Transpose -> Unsqueeze -> Slice -> Expand -> Reshape` 等连续 passive 算子链，**不在每个 passive 跳点之间插入 `FakeQuantize`**（遵守 `AXERA_QUANT_SPEC` §6.6“被动传递子图内部不插入 Q/DQ”），仅在整条被动链出口进入下一个 `quant-only` 算子前保留 1 对 Q/DQ；
   - 相邻 `quant-only` 算子使用 `SharedQuantizationSpec` 或单侧标注，消除背靠背串联 `FakeQuantize`；
   - 将纯常量/位置编码子图预计算为静态 buffer，不进入 PT2E 量化图。
2. **跨域切换**：满足共享条件时共享 observer 或量化参数；需要跨域时，调整区域配置以减少重复切换，并保留目标算子实际要求的转换。

## 验证

重新执行 prepare、convert 和导出，在 S4 结构预检和 S6 结构终检中核对 requant、Q/DQ 覆盖与输出契约。涉及量化域修改时，按相同评估口径复测精度。

## 相关

[[structure.missing_qdq]]、[[structure.quant_spec]]、[[structure.concat_scale_conflict]]。
