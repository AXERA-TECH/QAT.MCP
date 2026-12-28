"""Concat operator rule (ax quant spec section 5.12)."""

import onnx

from model_data import INTEGER_TYPES
from verifier import Verifier

from .registry import register


@register("Concat")
def check_concat(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    native_integer = all(
        v.value_types.get(name) in INTEGER_TYPES for name in node.input
    )
    if not native_integer:
        for input_index, _ in enumerate(node.input):
            v.require_quant_input(index, input_index)
        infos = [
            v.quant_info_from_dq_output(name) for name in node.input
        ]
        if all(item is not None for item in infos):
            storage_types = {
                item.storage_type for item in infos if item is not None
            }
            if len(storage_types) > 1:
                v.add(
                    "error",
                    "5.12",
                    "Concat input storage types must match.",
                    v.label(index),
                )
        v.require_quant_output(index)
