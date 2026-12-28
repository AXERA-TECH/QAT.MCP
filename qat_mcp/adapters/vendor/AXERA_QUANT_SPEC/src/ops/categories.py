"""Operator behavior categories from the ax quant spec (section 5.1)."""

PASSIVE_OPS = {
    "DepthToSpace",
    "Expand",
    "Flatten",
    "Gather",
    "Identity",
    "Reshape",
    "Slice",
    "SpaceToDepth",
    "Split",
    "Squeeze",
    "Transpose",
    "Unsqueeze",
    "MaxPool",
    "ReduceMax",
    "Resize",
    "Tile",
    "GatherElements",
    "GatherND",
    "ReduceMin",
    "GlobalMaxPool",
}

NON_QUANT_OPS = {
    "Abs",
    "Ceil",
    "Floor",
    "Neg",
    "Round",
    "And",
    "ArgMax",
    "ArgMin",
    "Cast",
    "Equal",
    "Greater",
    "GreaterOrEqual",
    "Less",
    "LessOrEqual",
    "Not",
}

UNSUPPORTED_OPS = {"AffineGrid", "GRU", "LSTM"}

QUANT_UNARY_OPS = {
    "Cos",
    "Elu",
    "Erf",
    "Exp",
    "HardSigmoid",
    "HardSwish",
    "Log",
    "Mish",
    "Sin",
    "Softplus",
    "Sqrt",
    "Tanh",
    "Reciprocal",
    "Sigmoid",
    "Gelu",
    "LeakyRelu",
    "Softmax",
    "AveragePool",
    "GlobalAveragePool",
    "LayerNormalization",
    "GroupNormalization",
    "InstanceNormalization",
    "BatchNormalization",
    "LogSoftmax",
    "LpNormalization",
    "CumSum",
    "ReduceL2",
    "ReduceMean",
    "ReduceSum",
}

QUANT_ARITHMETIC_OPS = {"Add", "Sub", "Mul", "Div", "Max", "Min"}

QUANT_SPECIAL_OPS = {
    "Conv",
    "ConvTranspose",
    "Gemm",
    "MatMul",
    "GridSample",
    "Pow",
    "PRelu",
    "RoiAlign",
    "ScatterElements",
    "ScatterND",
    "Where",
    "Relu",
    "Clip",
    "Concat",
    "Pad",
    "TopK",
}

SUPPORTED_OPS = (
    PASSIVE_OPS
    | NON_QUANT_OPS
    | UNSUPPORTED_OPS
    | QUANT_UNARY_OPS
    | QUANT_ARITHMETIC_OPS
    | QUANT_SPECIAL_OPS
    | {"QuantizeLinear", "DequantizeLinear", "Constant"}
)
