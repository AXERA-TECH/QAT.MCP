"""Where operator rule (ax quant spec section 5.8)."""

import onnx
from onnx import TensorProto

from verifier import Verifier

from .registry import register


@register("Where")
def check_where(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    if (
        not node.input
        or v.value_types.get(node.input[0]) != TensorProto.BOOL
    ):
        v.add(
            "error",
            "5.8",
            "Where condition must use BOOL.",
            v.label(index),
        )
    v.require_quant_input(index, 1, "X")
    v.require_quant_input(index, 2, "Y")
    x_info = v.quant_info_from_dq_output(node.input[1])
    y_info = v.quant_info_from_dq_output(node.input[2])
    if (
        x_info is not None
        and y_info is not None
        and x_info.storage_type != y_info.storage_type
    ):
        v.add(
            "error",
            "5.8",
            "Where X and Y storage types must match.",
            v.label(index),
        )
    v.require_quant_output(index)
