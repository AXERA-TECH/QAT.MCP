---
id: structure.pt2e_op_replacements
title: PT2E / QuantONNX 通用算子替换与静态位置编码
version: 1
stages: [s2_baseline_validation, s3_prepare_ptq, s4_structure_smoke]
checkpoints: [s2.model_structure, s3.structure_preflight, s3.graph_import, s3.graph_alignment, s4.structure, s4.structure_recheck]
findings: [s3_structure_qdq_risk, s4_missing_qdq, s4_float_tail_remaining, s4_special_op_boundary]
structure_tags: [graph-tracing, quantization-domain]
---

## 现象

PyTorch 模型在 PT2E 构图或 dynamo ONNX 导出后，出现 `aten_glu`、`aten_special_erf`、融合注意力、`GroupNorm` 分解子图或动态 `Range` / `Shape` 节点，导致 PT2E annotator 无法注解内部算子、触发 `float_tail` 或缺失 Q/DQ 边界。

## 成因

1. `F.glu`、`F.multi_head_attention_forward`、`GroupNorm`、`F.gelu(approximate="none")` 在默认导出路径下会被拆解为非标准或隐式子图，PT2E 量化器无法直接识别内部乘加/非线性算子。
2. `forward()` 中动态调用 `torch.arange` + `sin`/`cos` 生成位置编码，会引入动态 `Range` 与浮点三角函数子图。
3. 注意力缩放使用 `Div(scores, math.sqrt(head_dim))` 时，若工具链未对 `Div` 第二输入加载量化参数，编译期会因常量缺少 scale 报错。

## 判断顺序

1. 在 S2/S3 导出图或 S4 `quant_spec` 中检索 `aten_glu`、`aten_special_erf`、未展开注意力、`Reshape -> InstanceNorm -> Reshape` 以及动态 `Range`/`Shape` 节点。
2. 核对量化粒度通用约定：**激活统一使用 per-tensor 量化，权重（Conv / ConvTranspose / Linear / Gemm 等常量权重算子）统一使用 per-channel S8 量化**；仅对两侧均为 activation 的 `MatMul`（如注意力 $QK^T$ / $AV$）配置 per-tensor（S8/S16）。

## 修复

在隔离 workspace 的导出/QAT 入口中应用等价算子替换（不修改原始训练源码语义）：
1. **`F.glu`（训练期保留、导出期拆解）**：标准 ONNX（opset 21）无 `GLU` 算子，`dynamo` 导出会生成自定义函数 `pkg.onnxscript.torch_lib::aten_glu`；但 `QAT.axera` 原生支持 `glu`（仅在外层输入/输出插 `FakeQuantize`），且 `AXERA_QUANT_SPEC` §6.3 要求 `GLU` Pattern（`Split -> Sigmoid -> Mul`）**内部不插 Q/DQ**。因此**不要在 PT2E `prepare` 之前替换为 `Slice + Sigmoid + Mul`**（否则会给内部节点逐个插入冗余 `FakeQuantize`/QDQ，推高训练显存并破坏 `Split` Pattern），而应**在 QAT 训练期保留原生 `F.glu`，仅在 `convert_pt2e` 之后、ONNX 导出前**拆解为 `torch.chunk(x, 2, dim=...)`（`Split`）+ `Sigmoid` + `Mul`。
2. **`F.multi_head_attention_forward`**：展开为显式 Q/K/V 线性投影 + `MatMul` + `Softmax`，注意力缩放使用乘法 `* (1.0 / math.sqrt(head_dim))` 替代 `Div`。
3. **精确 `F.gelu`（优先原生 `Gelu`，禁止 PT2E 前主动展开）**：标准 ONNX（opset 20+）、`AXERA_QUANT_SPEC` 与 Pulsar2（`AxQuantizedGelu`）均**原生支持 `Gelu` 算子**，且 `QAT.axera` 已有 `gelu` annotator（仅外层输入/输出 2 对 `FakeQuantize`）。**不要在 PT2E `prepare` 前主动展开为 `0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))`**（展开不仅会增加约 15 对/层的冗余 `FakeQuantize`/QDQ 推高训练显存，还可能在 Pulsar2 S16 下触发 `AxQuantizedErf` LUT 缺陷）。导出期应直接映射为标准 `Gelu` 节点（或确保无内部 Q/DQ 供 Pulsar2 前端融合回 `Gelu`）。
4. **`GroupNorm`（优先原生 `GroupNormalization`，避免过早拆解）**：标准 ONNX（opset 21）、`AXERA_QUANT_SPEC` 与 Pulsar2（`AxQuantizedGroupNorm`）均**原生支持 `GroupNormalization`**（data 输入/输出各 1 对 Q/DQ，affine 参数保持 FP32 不量化）。若模型使用自定义 `GroupNorm` 子类或 `native_group_norm` 导致 `QAT.axera` 默认 `_annotate_group_norm()` 报错，**优先在项目 Quantizer 中自注册兼容 `aten.group_norm.default` / `aten.native_group_norm.default` 的 `groupnorm` annotator 并直接导出 `GroupNormalization`**；仅在目标工具链版本明确不支持 `GroupNormalization` 时，才退化为 `InstanceNormalization + affine`（并配合 `norm_affine` pattern 过滤内部 Q/DQ）。
5. **动态位置编码与通用可折叠常量结构（预计算为静态 buffer）**：任何**所有输入均为静态常量/参数**的子图都应在模型加载或 `__init__` 阶段预计算并缓存为静态 `register_buffer`（或常量折叠），不在 `forward()` 中动态计算，也不为其插入 `FakeQuantize`/QDQ（可通过 S4/S6 `data.qdq_redundancy.constant_foldable_ops` 检查）。常见可折叠结构包括：
   - **位置编码 / 频率编码**：`ScaledEmbedding` / 2D 正余弦编码（如 `embedding * const -> Transpose -> Unsqueeze -> Expand`）、`RoPE`（`arange -> inv_freq -> Sin/Cos -> Cat/Stack`）、`RelativePositionBias` / `T5` bucket 查表（当输入长度/shape 静态固定时）；
   - **静态注意力掩码（Mask）**：`torch.triu` / `torch.tril` / `arange < arange` 生成的 causal mask 或固定 window mask（Transformer / Swin 等）；
   - **静态参考网格（Grid）**：`torch.meshgrid` / `linspace` 生成的 `GridSample` / `Resize` 参考坐标网格（DETR / Deformable-DETR / 特征对齐）；
   - **常量标量缩放链**：纯常量间的 `Mul`/`Add`/`Div`（如 `1.0 - mask`、`eps` 广播、固定缩放因子组合）。
6. **`SiLU` 与其余原生算子清单（`AXERA_QUANT_SPEC` 88 算子核对）**：
   - 全规范仅 **`GLU` 与 `SiLU`** 不在标准 ONNX 算子集中：`SiLU`（§6.2，`Sigmoid + Mul`）与 `GLU` 同理，**禁止在 PT2E `prepare` 前手写拆解为 `x * torch.sigmoid(x)`**，应保留原生 `F.silu` / `nn.SiLU` 走 `QAT.axera` `silu` annotator（无内部 Q/DQ）。
   - 其余 86 个算子（含 `LayerNormalization`、`GroupNormalization`、`Gelu`、`HardSwish`、`Mish`、`Elu`、`Softmax`、`LogSoftmax` 等）均为标准 ONNX 原生算子，**禁止为绕过 annotator 而在 PT2E 前拆解为细粒度子图**，缺匹配时应补齐 Quantizer annotator。
   - 规范明确不支持（§5.17）：`AffineGrid`、`GRU`、`LSTM`、动态 `Clip`、`ConvTranspose(group > 1)` 使用量化 bias（应改用 FP32 bias 或不量化 bias）。

## 验证

重跑 `s3.graph_alignment`（确认 eager 与导出图数值等价）以及 `s4.structure` / `s4.structure_recheck`（确认 float tail 消除且 `quant_spec` 无残余未注解算子）。

## 相关

[[structure.missing_qdq]]、[[structure.fused_patterns]]、[[structure.pulsar2_qdq_load]]。
