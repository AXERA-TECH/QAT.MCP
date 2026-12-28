"""MatMul operator rule (ax quant spec section 5.3)."""

import onnx
from onnx import TensorProto

from verifier import Verifier

from .registry import register


@register("MatMul")
def check_matmul(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    v.require_quant_input(index, 0)
    v.require_quant_input(index, 1)
    infos = [
        v.quant_info_from_dq_output(node.input[0]),
        v.quant_info_from_dq_output(node.input[1]),
    ]
    if all(item is not None for item in infos):
        storage_types = {item.storage_type for item in infos if item is not None}
        if storage_types not in ({TensorProto.INT8}, {TensorProto.INT16}):
            v.add(
                "error",
                "5.3",
                "MatMul inputs must both use S8 or both use S16.",
                v.label(index),
            )
        if any(item.granularity != "per-tensor" for item in infos if item is not None):
            v.add(
                "error",
                "5.3",
                "MatMul inputs must use per-tensor quantization.",
                v.label(index),
            )
        for item in infos:
            if item is not None:
                v.check_zero_point_zero(
                    item,
                    "5.3",
                    "Symmetric MatMul input zero_point should be zero.",
                    v.label(index),
                )
    v.require_quant_output(index)
