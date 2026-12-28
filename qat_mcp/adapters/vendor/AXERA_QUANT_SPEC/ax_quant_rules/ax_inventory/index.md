# AX Domain Operator Inventory

本页完整登记 AX-MODEL 快照中的算子类型，并将 AX 域映射资料与 ax quant spec 规则
分开。它是自包含的映射 inventory，不是 ax quant spec 的组成部分，也不参与模型
符合性判定。

口径：

- canonical `Ax*`：**165 / 165**，每个 OpType 在下表恰好出现一次；
- snapshot anomaly：**1 / 1**，即大小写异常的 `AXSnake`，单列在附录；
- canonical disposition：<!-- AX_INVENTORY_STATUS_SUMMARY -->（构建时从下表逐行计算，不冻结阶段性分布）。

状态含义：

- `confirmed`：存在足以确认 ONNX→AX 对应关系的映射、schema 或语义证据；这只证明映射关系，不定义 ax quant spec 的量化类型或 Q/DQ 位置。
- `candidate`：名称、schema 或现有页面存在候选关系，但当前证据不足以确认对应关系。
- `unresolved`：AX 自定义语义、来源冲突或缺少可验证的标准 ONNX 映射/分解。

`candidate` 和 `unresolved` 项只保留为映射记录，不据此新增算子或 Pattern 规则。

## Canonical AX OpTypes

| AX OpType | 状态 | ONNX 目标或候选 | 处置 |
| --------- | ---- | --------------- | ---- |
| `AxAbs` | `confirmed` | `Abs` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxAdd` | `confirmed` | `Add` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxAffineGrid` | `confirmed` | `AffineGrid` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxAllGather` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxAnd` | `confirmed` | `And` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxArgMax` | `confirmed` | `ArgMax` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxArgMin` | `confirmed` | `ArgMin` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxAvgPool` | `confirmed` | `AveragePool` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxBEVPoolV2` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxBlend` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxCast` | `confirmed` | `Cast` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxCeil` | `confirmed` | `Ceil` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxClip` | `confirmed` | `Clip` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxConcat` | `confirmed` | `Concat` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxConv` | `confirmed` | `Conv` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxConvTranspose` | `confirmed` | `ConvTranspose` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxCos` | `confirmed` | `Cos` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxCsc` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxCumSum` | `confirmed` | `CumSum` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxDepth2Space` | `confirmed` | `DepthToSpace` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxDequantizeLinear` | `confirmed` | `DequantizeLinear` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxDfDecode` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxDiv` | `confirmed` | `Div` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxDynamicClip` | `confirmed` | `Clip` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxDynamicQuantizedGRU` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxDynamicQuantizedLSTM` | `confirmed` | `LSTM` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxElu` | `confirmed` | `Elu` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxEqual` | `confirmed` | `Equal` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxErf` | `confirmed` | `Erf` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxExp` | `confirmed` | `Exp` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxExpand` | `confirmed` | `Expand` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxFloor` | `confirmed` | `Floor` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxFullyConnected` | `confirmed` | `Gemm` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGather` | `confirmed` | `Gather` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGatherElements` | `confirmed` | `GatherElements` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGatherND` | `confirmed` | `GatherND` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGelu` | `confirmed` | `Gelu` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGlobAvgPool` | `confirmed` | `GlobalAveragePool` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGlobMaxPool` | `confirmed` | `GlobalMaxPool` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGLU` | `confirmed` | `GLU` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGreater` | `confirmed` | `Greater` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGreaterOrEqual` | `confirmed` | `GreaterOrEqual` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGridSample` | `confirmed` | `GridSample` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGroupNorm` | `confirmed` | `GroupNormalization` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxGRU` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxHardSigmoid` | `confirmed` | `HardSigmoid` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxHardSwish` | `confirmed` | `HardSwish` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxIdentity` | `confirmed` | `Identity` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxInstanceNorm` | `confirmed` | `InstanceNormalization` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxLayerNorm` | `confirmed` | `LayerNormalization` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxLeakyRelu` | `confirmed` | `LeakyRelu` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxLess` | `confirmed` | `Less` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxLessOrEqual` | `confirmed` | `LessOrEqual` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxLog` | `confirmed` | `Log` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxLpNorm` | `confirmed` | `LpNormalization` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxLSTM` | `confirmed` | `LSTM` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxLut` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxMatMul` | `confirmed` | `MatMul` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxMax` | `confirmed` | `Max` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxMaxPool` | `confirmed` | `GlobalMaxPool/MaxPool` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxMin` | `confirmed` | `Min` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxMish` | `confirmed` | `Mish` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxMSDeformAttn` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxMul` | `confirmed` | `Mul` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxNeg` | `confirmed` | `Neg` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxNormalize` | `candidate` | `Normalize Pattern` | 保留为候选映射；不参与 ax quant spec 符合性判定。 |
| `AxNot` | `confirmed` | `Not` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxPad` | `confirmed` | `Pad` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxPow` | `confirmed` | `Pow` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxPPScatter` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxPRelu` | `confirmed` | `PRelu` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxProposal` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedAdd` | `confirmed` | `Add` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedAvgPool` | `confirmed` | `AveragePool/GlobalAveragePool` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedBEVPoolV2` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedConcat` | `confirmed` | `Concat` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedConv` | `confirmed` | `Conv` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedConvTranspose` | `confirmed` | `ConvTranspose` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedCorrelation` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedCos` | `confirmed` | `Cos` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedCumSum` | `confirmed` | `CumSum` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedDiv` | `confirmed` | `Div` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedElu` | `confirmed` | `Elu` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedErf` | `confirmed` | `Erf` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedExp` | `confirmed` | `Exp` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedFullyConnected` | `confirmed` | `Gemm` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedGelu` | `confirmed` | `Gelu` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedGlobAvgPool` | `confirmed` | `GlobalAveragePool` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedGLU` | `confirmed` | `GLU` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedGridSample` | `confirmed` | `GridSample` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedGroupNorm` | `confirmed` | `GroupNormalization` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedHardSigmoid` | `confirmed` | `HardSigmoid` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedHardSwish` | `confirmed` | `HardSwish` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedInstanceNorm` | `confirmed` | `InstanceNormalization` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedLayerNorm` | `confirmed` | `LayerNormalization` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedLeakyRelu` | `confirmed` | `LeakyRelu` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedLog` | `confirmed` | `Log` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedLogSoftmax` | `confirmed` | `LogSoftmax` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedLpNorm` | `confirmed` | `LpNormalization` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedMatMul` | `confirmed` | `MatMul` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedMish` | `confirmed` | `Mish` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedMSDeformAttn` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedMul` | `confirmed` | `Mul` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedNeg` | `confirmed` | `Neg` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedNormalize` | `candidate` | `Normalize Pattern` | 保留为候选映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedPow` | `confirmed` | `Pow` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedPRelu` | `confirmed` | `PRelu` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedReduceL2` | `confirmed` | `ReduceL2` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedReduceMean` | `confirmed` | `ReduceMean` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedReduceSum` | `confirmed` | `ReduceSum` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedRMSNorm` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedRoiAlign` | `confirmed` | `RoiAlign` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedRoPE` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedScatter` | `confirmed` | `ScatterElements` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedScatterND` | `confirmed` | `ScatterND` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSigmoid` | `confirmed` | `Sigmoid` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSilu` | `confirmed` | `SiLU` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSin` | `confirmed` | `Sin` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSnake` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSoftmax` | `confirmed` | `Softmax` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSoftplus` | `confirmed` | `Softplus` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSpatialTransformer` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSqrt` | `confirmed` | `Sqrt` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSub` | `confirmed` | `Sub` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSubMConv` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedSwish` | `candidate` | `Swish Pattern` | 保留为候选映射；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedTanh` | `confirmed` | `Tanh` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizedWhere` | `confirmed` | `Where` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxQuantizeLinear` | `confirmed` | `QuantizeLinear` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxReciprocal` | `confirmed` | `Reciprocal` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxReduceL2` | `confirmed` | `ReduceL2` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxReduceMax` | `confirmed` | `ReduceMax` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxReduceMean` | `confirmed` | `ReduceMean` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxReduceMin` | `confirmed` | `ReduceMin` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxReduceSum` | `confirmed` | `ReduceSum` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxRelu` | `confirmed` | `Relu` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxRemap` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxRequantizeLinear` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxReshape` | `confirmed` | `Flatten/Reshape/Squeeze/Unsqueeze` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxResize` | `confirmed` | `Resize` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxRMSNorm` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxRoiAlign` | `confirmed` | `RoiAlign` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxRoPE` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxRound` | `confirmed` | `Round` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxScatter` | `confirmed` | `ScatterElements` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxScatterND` | `confirmed` | `ScatterND` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSigmoid` | `confirmed` | `Sigmoid` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSilu` | `confirmed` | `SiLU` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSin` | `confirmed` | `Sin` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSlice` | `confirmed` | `Slice` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSoftmax` | `confirmed` | `Softmax` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSoftplus` | `confirmed` | `Softplus` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSpace2Depth` | `confirmed` | `SpaceToDepth` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSpatialTransformer` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxSplit` | `confirmed` | `Split` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSqrt` | `confirmed` | `Sqrt` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSub` | `confirmed` | `Sub` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxSwish` | `candidate` | `Swish Pattern` | 保留为候选映射；不参与 ax quant spec 符合性判定。 |
| `AxTanh` | `confirmed` | `Tanh` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxTile` | `confirmed` | `Tile` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxTopK` | `confirmed` | `TopK` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxTranspose` | `confirmed` | `Transpose` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |
| `AxWarp` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
| `AxWhere` | `confirmed` | `Where` | 映射关系记录于本 inventory；不参与 ax quant spec 符合性判定。 |

## Snapshot anomaly

| AX OpType | 状态 | ONNX 目标或候选 | 处置 |
| --------- | ---- | --------------- | ---- |
| `AXSnake` | `unresolved` | — | 未形成可验证的标准 ONNX 映射；不参与 ax quant spec 符合性判定。 |
