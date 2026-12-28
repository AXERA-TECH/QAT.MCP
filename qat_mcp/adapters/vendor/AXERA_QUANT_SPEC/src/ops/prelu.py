"""PRelu operator rule (ax quant spec section 5.8)."""

import onnx
from onnx import TensorProto

from verifier import Verifier

from .registry import register


@register("PRelu")
def check_prelu(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    v.require_quant_input(index, 0)
    v.require_quant_output(index)
    slope = v.initializers.get(node.input[1]) if len(node.input) > 1 else None
    if slope is None or slope.data_type != TensorProto.FLOAT:
        v.add(
            "error",
            "5.8",
            "PRelu slope must be an FP32 initializer.",
            v.label(index),
        )
