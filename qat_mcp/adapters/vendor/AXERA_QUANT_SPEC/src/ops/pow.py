"""Pow operator rule (ax quant spec section 5.5)."""

import onnx

from verifier import Verifier

from .registry import register


@register("Pow")
def check_pow(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    v.require_quant_input(index, 0, "base")
    v.require_quant_output(index)
    if len(node.input) > 1 and node.input[1]:
        exponent_name = node.input[1]
        if v.quant_info_from_dq_output(exponent_name):
            v.add(
                "error",
                "5.5",
                "Pow exponent must not be quantized.",
                v.label(index),
            )
        if (
            exponent_name not in v.initializers
            and v.tensor_data(exponent_name).values is not None
        ):
            v.add(
                "error",
                "5.5",
                "A static Pow exponent must be a directly referenced initializer.",
                v.label(index),
            )
