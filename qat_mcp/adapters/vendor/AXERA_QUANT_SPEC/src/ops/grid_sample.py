"""GridSample operator rule (ax quant spec section 5.4)."""

import onnx
from onnx import TensorProto

from verifier import Verifier

from .registry import register


@register("GridSample")
def check_grid_sample(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    v.require_quant_input(index, 0, "feature")
    feature_info = v.quant_info_from_dq_output(node.input[0])
    if feature_info is not None:
        if (
            feature_info.storage_type
            not in {TensorProto.INT8, TensorProto.INT16}
            or feature_info.granularity != "per-tensor"
        ):
            v.add(
                "error",
                "5.4",
                "GridSample feature must use per-tensor S8 or S16.",
                v.label(index),
            )
        v.check_zero_point_zero(
            feature_info,
            "5.4",
            "A symmetric GridSample feature zero_point should be zero.",
            v.label(index),
        )
    grid_name = node.input[1]
    grid_info = v.quant_info_from_dq_output(grid_name)
    if grid_info is not None:
        if (
            grid_info.storage_type != TensorProto.INT16
            or grid_info.granularity != "per-tensor"
        ):
            v.add(
                "error",
                "5.4",
                "A quantized grid must use per-tensor S16.",
                v.label(index),
            )
        v.check_zero_point_zero(
            grid_info,
            "5.4",
            "A symmetric S16 grid zero_point should be zero.",
            v.label(index),
        )
    elif v.value_types.get(grid_name) != TensorProto.FLOAT:
        v.add(
            "error",
            "5.4",
            "GridSample grid must use FP32 or symmetric per-tensor S16.",
            v.label(index),
        )
    v.require_quant_output(index)
