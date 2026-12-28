"""TopK operator rule (ax quant spec section 5.14)."""

import onnx

from verifier import Verifier

from .registry import register


@register("TopK")
def check_top_k(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    input_info = v.quant_info_from_dq_output(node.input[0])
    if input_info is not None and node.output:
        values_output = node.output[0]
        if (
            v.consumers.get(values_output)
            or values_output in v.graph_outputs
        ):
            output_info = v.quant_info_from_q_input(values_output)
            if output_info is None or not v.signatures_equal(
                input_info, output_info
            ):
                v.add(
                    "error",
                    "5.14",
                    "TopK Values must preserve the complete X quantization parameters.",
                    v.label(index),
                )
