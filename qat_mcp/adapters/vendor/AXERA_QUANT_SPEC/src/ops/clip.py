"""Clip operator rule (ax quant spec section 5.16)."""

import onnx

from verifier import Verifier

from ._shared import check_relu_or_clip
from .registry import register


@register("Clip")
def check_clip(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    check_relu_or_clip(v, index, node, False)
