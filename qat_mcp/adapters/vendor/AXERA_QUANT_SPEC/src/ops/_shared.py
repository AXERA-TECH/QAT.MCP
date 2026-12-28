"""Shared rule handlers reused by multiple operator modules.

Every handler takes (verifier, node_index, node) and records findings through
the verifier. Logic mirrors the operator rule branches of the spec.
"""

from __future__ import annotations

import onnx
from onnx import TensorProto

from model_data import INTEGER_TYPES, get_attribute
from verifier import Verifier

from .categories import NON_QUANT_OPS, PASSIVE_OPS


def check_conv_bias(
    v: Verifier, index: int, node: onnx.NodeProto, representation_rule: str
) -> None:
    if len(node.input) > 2 and node.input[2]:
        bias_name = node.input[2]
        if bias_name in v.initializers:
            if v.initializers[bias_name].data_type != TensorProto.FLOAT:
                v.add(
                    "error",
                    representation_rule,
                    "A directly used bias initializer must use FP32.",
                    v.label(index),
                )
        elif not v.is_quantized_input(bias_name):
            v.add(
                "error",
                representation_rule,
                "bias must use an allowed FP32 or quantized representation.",
                v.label(index),
            )
    if (
        node.op_type == "ConvTranspose"
        and int(get_attribute(node, "group", 1)) > 1
        and len(node.input) > 2
        and v.quant_info_from_dq_output(node.input[2]) is not None
    ):
        v.add(
            "error",
            "4",
            "ConvTranspose with group > 1 cannot use quantized bias.",
            v.label(index),
        )


def check_conv_like(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    v.require_quant_input(index, 0, "activation input")
    v.require_quant_input(index, 1, "weight")
    check_conv_bias(v, index, node, "5.2")
    v.require_quant_output(index)
    if node.op_type == "Gemm":
        canonical = (
            int(get_attribute(node, "transA", 0)) == 0
            and int(get_attribute(node, "transB", 0)) == 1
            and float(get_attribute(node, "alpha", 1.0)) == 1.0
            and float(get_attribute(node, "beta", 1.0)) == 1.0
        )
        if not canonical:
            v.add(
                "error",
                "5.2",
                "Gemm must use canonical fully connected attributes.",
                v.label(index),
            )


def check_arithmetic(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    native_integer = node.op_type in {"Add", "Sub", "Mul"} and all(
        v.value_types.get(name) in INTEGER_TYPES
        for name in node.input
        if name
    )
    if not native_integer:
        for input_index, _ in enumerate(node.input):
            v.require_quant_input(index, input_index)
        v.require_quant_output(index)


def check_quant_unary(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    v.require_quant_input(index, 0)
    v.require_quant_output(index)


def check_norm_affine(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    check_quant_unary(v, index, node)
    for input_index in range(1, len(node.input)):
        name = node.input[input_index]
        if not name:
            continue
        initializer = v.initializers.get(name)
        if initializer is None or initializer.data_type != TensorProto.FLOAT:
            v.add(
                "error",
                "5.7",
                "Affine scale and bias must be FP32 initializers.",
                f"{v.label(index)} input[{input_index}]",
            )


def check_batch_normalization(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    check_quant_unary(v, index, node)
    for input_index in range(1, min(5, len(node.input))):
        initializer = v.initializers.get(node.input[input_index])
        if initializer is None or initializer.data_type != TensorProto.FLOAT:
            v.add(
                "error",
                "5.7",
                "BatchNormalization parameters must be FP32 initializers.",
                f"{v.label(index)} input[{input_index}]",
            )


def check_scatter(v: Verifier, index: int, node: onnx.NodeProto) -> None:
    v.require_quant_input(index, 0, "data")
    v.require_quant_input(index, 2, "updates")
    data_info = v.quant_info_from_dq_output(node.input[0])
    update_info = v.quant_info_from_dq_output(node.input[2])
    if (
        data_info is not None
        and update_info is not None
        and data_info.storage_type != update_info.storage_type
    ):
        v.add(
            "error",
            "5.8",
            "Scatter data and updates storage types must match.",
            v.label(index),
        )
    v.require_quant_output(index)


def check_relu_or_clip(v: Verifier, index: int, node: onnx.NodeProto, is_relu: bool) -> None:
    rule = "5.15" if is_relu else "5.16"
    name = "Relu" if is_relu else "Clip"
    input_info = v.quant_info_from_dq_output(node.input[0])
    output_info = v.quant_info_from_q_input(node.output[0])
    if output_info is None:
        v.add(
            "error",
            rule,
            f"{name} output must have a complete QDQ edge.",
            v.label(index),
        )
    if not is_relu:
        for input_index in (1, 2):
            if input_index < len(node.input) and node.input[input_index]:
                initializer = v.initializers.get(node.input[input_index])
                if initializer is None or initializer.data_type != TensorProto.FLOAT:
                    v.add(
                        "error",
                        rule,
                        "Clip min and max must be omitted or directly referenced FP32 initializers.",
                        f"{v.label(index)} input[{input_index}]",
                    )
    if input_info is None:
        producer = v.producers.get(node.input[0])
        invalid_upstream = (
            producer is None
            or producer[1].op_type
            in PASSIVE_OPS
            | NON_QUANT_OPS
            | {"QuantizeLinear", "DequantizeLinear"}
        )
        if invalid_upstream:
            v.add(
                "error",
                rule,
                f"{name} has no input QDQ and cannot be a local fusion tail.",
                v.label(index),
            )
        if (
            output_info is not None
            and output_info.storage_type == TensorProto.INT16
        ):
            v.add(
                "error",
                rule,
                f"{name} local fusion tail requires an asymmetric activation mode.",
                v.label(index),
            )
    if is_relu and output_info is not None:
        v.check_zero_point_zero(
            output_info,
            rule,
            "Relu output zero_point should be zero.",
            v.label(index),
        )
