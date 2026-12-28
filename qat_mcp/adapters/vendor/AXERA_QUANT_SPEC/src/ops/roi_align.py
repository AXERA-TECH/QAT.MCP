"""RoiAlign operator rule (ax quant spec section 5.8)."""

import onnx
from onnx import TensorProto

from model_data import INTEGER_TYPES
from verifier import Verifier

from .registry import register


@register("RoiAlign")
def check_roi_align(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    v.require_quant_input(index, 0, "feature")
    if (
        len(node.input) < 2
        or v.value_types.get(node.input[1]) != TensorProto.FLOAT
    ):
        v.add(
            "error",
            "5.8",
            "RoiAlign rois must use FP32.",
            v.label(index),
        )
    if (
        len(node.input) < 3
        or v.value_types.get(node.input[2]) not in INTEGER_TYPES
    ):
        v.add(
            "error",
            "5.8",
            "RoiAlign batch_indices must use a native integer type.",
            v.label(index),
        )
    v.require_quant_output(index)
