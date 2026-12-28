"""Relu operator rule (ax quant spec section 5.15)."""

import onnx

from verifier import Verifier

from ._shared import check_relu_or_clip
from .registry import register


@register("Relu")
def check_relu(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    check_relu_or_clip(v, index, node, True)
