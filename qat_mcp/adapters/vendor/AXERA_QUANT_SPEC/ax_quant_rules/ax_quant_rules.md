# Axera Quantization Rules Reference

## 文档入口

本目录以 [ax quant spec](ax_quant_spec.md) 作为符合性规则的唯一来源。逐算子页面只对
统一规范进行展开，不从 producer 默认行为、当前实现或具体芯片推导额外规则。

- [ax quant spec 符合性规则](ax_quant_spec.md)
- [基础 QDQ 规则](ax_quant_spec.md#3-基础-qdq-规则)
- [AX Domain Operator Inventory](ax_inventory/index.md)：仅记录 ONNX→AX 映射资料，
  不参与 ax quant spec 符合性判定。

原 `pattern/` 下的文档已经移除。Pattern 规则集中维护在统一规范第 6 节；SiLU 和
GLU 的入口页面保留在 `op_spec/`，并明确标记为 Pattern。

当前 GLU 入口为 [GLU Pattern](op_spec/GLU.md)。GLU 由 `Split`、`Sigmoid` 和 `Mul`
共同构成，不将其中任一内部节点单独解释为完整 GLU，也不在 Pattern 内部插入 Q/DQ。

## 严重级与数值检查

检查结果使用 `error`、`warn` 和 `info`。只有 `error` 影响 ax quant spec 符合性。
`check_value` 默认为 `false`，命令行使用 `-c` / `--check-value` 开启，用于控制
`zero_point` 固定值/范围、bias scale、配对 Q/DQ 以及 `Split` 被动传递 Pattern
最终出口的 `scale`、`zero_point` 数值一致性检查；这些检查的严重级为 `warn`。完整定义见
[规则严重级与 `check_value`](ax_quant_spec.md#25-规则严重级与-check_value)。

## 基础 QDQ 规则入口

`QuantizeLinear` 和 `DequantizeLinear` 不作为两个独立的后端算子规则维护。二者共同
表达一条 Q/DQ 量化边，统一由 [基础 QDQ 规则](ax_quant_spec.md#3-基础-qdq-规则)
判定：

- `scale` 的 initializer 形式，以及 `scale`、`zero_point` 的类型、shape 和数值；
- 对称或非对称量化的 `zero_point` 数值约束；
- per-tensor、per-channel 粒度及 `axis`；
- Q/DQ 配对参数的结构一致性、整数类型一致性和可选数值一致性检查；
- Q 输出独占、DQ 输出分支共享及运行时激活来源；
- DQ-only 常量表示和 requantize `Identity`。

因此，本目录不为 `QuantizeLinear` 和 `DequantizeLinear` 维护独立 `op_spec` 页面。

## 规则定位索引

| 名称 | 规则定位 |
| ---- | -------- |
| [Abs](op_spec/Abs.md) | `non-quant-only` |
| [Add](op_spec/Add.md) | `量化或原生模式` |
| [And](op_spec/And.md) | `non-quant-only` |
| [ArgMax](op_spec/ArgMax.md) | `non-quant-only` |
| [ArgMin](op_spec/ArgMin.md) | `non-quant-only` |
| [AveragePool](op_spec/AveragePool.md) | `quant-only` |
| [BatchNormalization](op_spec/BatchNormalization.md) | `quant-only / 融合 Pattern` |
| [Cast](op_spec/Cast.md) | `non-quant-only` |
| [Ceil](op_spec/Ceil.md) | `non-quant-only` |
| [Clip](op_spec/Clip.md) | `quant-only / 分支局部融合尾` |
| [Concat](op_spec/Concat.md) | `量化或原生模式` |
| [Conv](op_spec/Conv.md) | `quant-only` |
| [ConvTranspose](op_spec/ConvTranspose.md) | `quant-only` |
| [Cos](op_spec/Cos.md) | `quant-only` |
| [CumSum](op_spec/CumSum.md) | `quant-only` |
| [DepthToSpace](op_spec/DepthToSpace.md) | `被动传递` |
| [Div](op_spec/Div.md) | `quant-only` |
| [Elu](op_spec/Elu.md) | `quant-only` |
| [Equal](op_spec/Equal.md) | `non-quant-only` |
| [Erf](op_spec/Erf.md) | `quant-only` |
| [Exp](op_spec/Exp.md) | `quant-only` |
| [Expand](op_spec/Expand.md) | `被动传递` |
| [Flatten](op_spec/Flatten.md) | `被动传递` |
| [Floor](op_spec/Floor.md) | `non-quant-only` |
| [GLU](op_spec/GLU.md) | `Pattern` |
| [Gather](op_spec/Gather.md) | `被动传递` |
| [GatherElements](op_spec/GatherElements.md) | `被动传递` |
| [GatherND](op_spec/GatherND.md) | `被动传递` |
| [Gelu](op_spec/Gelu.md) | `quant-only` |
| [Gemm](op_spec/Gemm.md) | `quant-only` |
| [GlobalAveragePool](op_spec/GlobalAveragePool.md) | `quant-only` |
| [GlobalMaxPool](op_spec/GlobalMaxPool.md) | `被动传递` |
| [Greater](op_spec/Greater.md) | `non-quant-only` |
| [GreaterOrEqual](op_spec/GreaterOrEqual.md) | `non-quant-only` |
| [GridSample](op_spec/GridSample.md) | `quant-only` |
| [GroupNormalization](op_spec/GroupNormalization.md) | `quant-only` |
| [HardSigmoid](op_spec/HardSigmoid.md) | `quant-only` |
| [HardSwish](op_spec/HardSwish.md) | `quant-only` |
| [Identity](op_spec/Identity.md) | `被动传递` |
| [InstanceNormalization](op_spec/InstanceNormalization.md) | `quant-only` |
| [LayerNormalization](op_spec/LayerNormalization.md) | `quant-only` |
| [LeakyRelu](op_spec/LeakyRelu.md) | `quant-only` |
| [Less](op_spec/Less.md) | `non-quant-only` |
| [LessOrEqual](op_spec/LessOrEqual.md) | `non-quant-only` |
| [Log](op_spec/Log.md) | `quant-only` |
| [LogSoftmax](op_spec/LogSoftmax.md) | `quant-only` |
| [LpNormalization](op_spec/LpNormalization.md) | `quant-only` |
| [MatMul](op_spec/MatMul.md) | `quant-only` |
| [Max](op_spec/Max.md) | `quant-only` |
| [MaxPool](op_spec/MaxPool.md) | `被动传递` |
| [Min](op_spec/Min.md) | `quant-only` |
| [Mish](op_spec/Mish.md) | `quant-only` |
| [Mul](op_spec/Mul.md) | `量化或原生模式` |
| [Neg](op_spec/Neg.md) | `non-quant-only` |
| [Not](op_spec/Not.md) | `non-quant-only` |
| [PRelu](op_spec/PRelu.md) | `quant-only` |
| [Pad](op_spec/Pad.md) | `量化或非量化模式` |
| [Pow](op_spec/Pow.md) | `quant-only` |
| [Reciprocal](op_spec/Reciprocal.md) | `quant-only` |
| [ReduceL2](op_spec/ReduceL2.md) | `quant-only` |
| [ReduceMax](op_spec/ReduceMax.md) | `被动传递` |
| [ReduceMean](op_spec/ReduceMean.md) | `quant-only` |
| [ReduceMin](op_spec/ReduceMin.md) | `被动传递` |
| [ReduceSum](op_spec/ReduceSum.md) | `quant-only` |
| [Relu](op_spec/Relu.md) | `quant-only / 分支局部融合尾` |
| [Reshape](op_spec/Reshape.md) | `被动传递` |
| [Resize](op_spec/Resize.md) | `被动传递` |
| [RoiAlign](op_spec/RoiAlign.md) | `quant-only` |
| [Round](op_spec/Round.md) | `non-quant-only` |
| [ScatterElements](op_spec/ScatterElements.md) | `quant-only` |
| [ScatterND](op_spec/ScatterND.md) | `quant-only` |
| [SiLU](op_spec/SiLU.md) | `Pattern` |
| [Sigmoid](op_spec/Sigmoid.md) | `quant-only` |
| [Sin](op_spec/Sin.md) | `quant-only` |
| [Slice](op_spec/Slice.md) | `被动传递` |
| [Softmax](op_spec/Softmax.md) | `quant-only` |
| [Softplus](op_spec/Softplus.md) | `quant-only` |
| [SpaceToDepth](op_spec/SpaceToDepth.md) | `被动传递` |
| [Split](op_spec/Split.md) | `被动传递` |
| [Sqrt](op_spec/Sqrt.md) | `quant-only` |
| [Squeeze](op_spec/Squeeze.md) | `被动传递` |
| [Sub](op_spec/Sub.md) | `量化或原生模式` |
| [Tanh](op_spec/Tanh.md) | `quant-only` |
| [Tile](op_spec/Tile.md) | `被动传递` |
| [TopK](op_spec/TopK.md) | `量化或非量化模式` |
| [Transpose](op_spec/Transpose.md) | `被动传递` |
| [Unsqueeze](op_spec/Unsqueeze.md) | `被动传递` |
| [Where](op_spec/Where.md) | `quant-only` |
