"""Pad operator rule (ax quant spec section 5.13)."""

import onnx
from onnx import TensorProto

from verifier import Verifier

from .registry import register


@register("Pad")
def check_pad(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    input_info = v.quant_info_from_dq_output(node.input[0])
    if input_info is not None:
        v.require_quant_output(index)
        output_info = v.quant_info_from_q_input(node.output[0])
        if (
            output_info is not None
            and not v.signatures_equal(input_info, output_info)
        ):
            v.add(
                "error",
                "5.13",
                "Quantized Pad must preserve complete quantization parameters.",
                v.label(index),
            )
        if len(node.input) > 2 and node.input[2]:
            initializer = v.initializers.get(node.input[2])
            if initializer is None or initializer.data_type != TensorProto.FLOAT:
                v.add(
                    "error",
                    "5.13",
                    "Pad constant_value must be an FP32 initializer.",
                    v.label(index),
                )
