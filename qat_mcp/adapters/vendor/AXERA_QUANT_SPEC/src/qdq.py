"""Sections 3 and 4: base QDQ rules and quantization role constraints."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

from onnx import TensorProto

from model_data import ACTIVATION_TYPES, QPARAM_TYPES, TYPE_NAMES, fp32, get_attribute
from ops.categories import PASSIVE_OPS
from verifier import Verifier


def u4_activation_terminals(
    v: Verifier, start: str
) -> List[Tuple[Optional[int], str, int]]:
    """Trace a U4 activation edge through passive ops to terminal consumers.

    Returns (node_index, op_type, input_index) terminals; node_index None marks
    the graph output.  Q/DQ consumers terminate the trace and are not returned.
    """

    terminals: List[Tuple[Optional[int], str, int]] = []
    stack = [start]
    visited: Set[str] = set()
    while stack:
        name = stack.pop()
        if name in visited:
            continue
        visited.add(name)
        if name in v.graph_outputs:
            terminals.append((None, "graph output", 0))
        for consumer_index, consumer, input_index in v.consumers.get(name, []):
            if consumer.op_type in {"QuantizeLinear", "DequantizeLinear"}:
                continue
            if consumer.op_type in PASSIVE_OPS and input_index == 0:
                stack.extend(output for output in consumer.output if output)
                continue
            terminals.append((consumer_index, consumer.op_type, input_index))
    return terminals


def dq_edge_is_isolated(v: Verifier, dq_index: int) -> bool:
    """A Q/DQ edge is isolated when it touches no operator or pattern data path.

    The downstream side is isolated when the DQ output has no consumer other
    than Q/DQ nodes (it only feeds a graph output or is unused).  The upstream
    side is isolated when walking the quantized data input through paired Q/DQ
    nodes never reaches a compute node (only graph inputs or initializers).
    Both sides must be isolated for the edge to be ownerless.
    """

    node = v.nodes[dq_index]
    output = node.output[0] if node.output else ""
    if any(
        consumer.op_type not in {"QuantizeLinear", "DequantizeLinear"}
        for _, consumer, _ in v.consumers.get(output, [])
    ):
        return False
    stack = [node.input[0]] if node.input else []
    visited: Set[str] = set()
    while stack:
        name = stack.pop()
        if not name or name in visited:
            continue
        visited.add(name)
        producer = v.producers.get(name)
        if producer is None:
            continue
        _, producer_node = producer
        if producer_node.op_type in {"QuantizeLinear", "DequantizeLinear"}:
            stack.extend(producer_node.input[:1])
        else:
            return False
    return True


def check_qdq(v: Verifier) -> None:
    for index, node in enumerate(v.nodes):
        if node.op_type not in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        info = v.quant_info(index)
        location = v.label(index)
        if info.scale_name not in v.initializers:
            v.add(
                "error",
                "3.1",
                "scale must be a directly referenced initializer.",
                location,
            )
        if info.zero_point_name is None:
            v.add(
                "error",
                "3.1",
                "zero_point must be explicitly present.",
                location,
            )
        if info.scale.data_type not in {None, TensorProto.FLOAT}:
            v.add("error", "3.1", "scale must use FP32.", location)
        if info.scale.values is not None and any(
            not math.isfinite(float(value)) or float(value) <= 0.0
            for value in info.scale.values
        ):
            v.add(
                "error",
                "3.1",
                "scale values must be finite and strictly positive.",
                location,
            )
        if info.storage_type is not None and info.storage_type not in QPARAM_TYPES:
            v.add(
                "error",
                "3.2",
                "zero_point uses an unsupported storage type.",
                location,
            )
        if info.granularity is None:
            v.add(
                "error",
                "3.3",
                "scale and zero_point do not form per-tensor or per-channel parameters.",
                location,
            )
        if info.granularity == "per-channel" and not info.axis_present:
            v.add(
                "error",
                "3.3",
                "Per-channel quantization must explicitly set axis.",
                location,
            )
        if (
            info.granularity == "per-channel"
            and info.axis_size is not None
            and info.scale.shape is not None
            and info.axis_size != info.scale.shape[0]
        ):
            v.add(
                "error",
                "2.2",
                "The per-channel parameter length does not match the data axis.",
                location,
            )
        v.check_zero_point_range(info, location)
        if node.op_type == "QuantizeLinear":
            input_type = v.value_types.get(node.input[0]) if node.input else None
            if input_type not in {None, TensorProto.FLOAT}:
                v.add(
                    "error",
                    "3.1",
                    "QuantizeLinear data input must use FP32.",
                    location,
                )
            output = node.output[0] if node.output else ""
            consumers = v.consumers.get(output, [])
            if output in v.graph_outputs:
                v.add(
                    "error",
                    "3.4",
                    "QuantizeLinear output cannot be a graph output.",
                    location,
                )
            if (
                len(consumers) != 1
                or consumers[0][1].op_type != "DequantizeLinear"
                or consumers[0][2] != 0
            ):
                names = ", ".join(v.label(item[0]) for item in consumers)
                names = names if names else "none"
                v.add(
                    "error",
                    "3.4",
                    f"Q output must have one paired DQ consumer; actual consumers: {names}.",
                    location,
                )
            else:
                dq_index = consumers[0][0]
                v.q_to_dq[index] = dq_index
        else:
            output = node.output[0] if node.output else ""
            declared_output_type = v.declared_value_types.get(output)
            if declared_output_type not in {None, TensorProto.FLOAT}:
                v.add(
                    "error",
                    "3.1",
                    "DequantizeLinear data output must be declared as FP32.",
                    location,
                )
            data_name = node.input[0] if node.input else ""
            producer = v.producers.get(data_name)
            valid_source = (
                data_name in v.initializers
                or (
                    producer is not None
                    and producer[1].op_type == "QuantizeLinear"
                )
            )
            if not valid_source:
                v.add(
                    "error",
                    "3.4",
                    "DQ integer data must come from a paired Q or an allowed initializer.",
                    location,
                )
            if not v.consumers.get(output) and output not in v.graph_outputs:
                v.add(
                    "error",
                    "2.3",
                    "DQ output has no rule owner.",
                    location,
                )
            elif dq_edge_is_isolated(v, index):
                v.add(
                    "error",
                    "2.3",
                    "The Q/DQ edge is not connected to any operator or pattern data path.",
                    location,
                )

    for q_index, dq_index in v.q_to_dq.items():
        q_info = v.quant_info(q_index)
        dq_info = v.quant_info(dq_index)
        location = f"{v.label(q_index)} -> {v.label(dq_index)}"
        if not v.signatures_structurally_equal(q_info, dq_info):
            v.add(
                "error",
                "3.4",
                "Paired Q and DQ parameter structures are not semantically identical.",
                location,
            )
            continue
        if not v.check_value:
            continue
        if (
            q_info.scale.values is not None
            and dq_info.scale.values is not None
            and q_info.scale.values != dq_info.scale.values
        ):
            v.add(
                "warn",
                "3.4",
                "Paired Q and DQ scale values are not identical.",
                location,
            )
        if (
            q_info.zero_point_name != dq_info.zero_point_name
            and q_info.zero_point.values is not None
            and dq_info.zero_point.values is not None
            and q_info.zero_point.values != dq_info.zero_point.values
        ):
            v.add(
                "warn",
                "3.4",
                "Paired Q and DQ zero_point values are not identical.",
                location,
            )

    for q_index, node in enumerate(v.nodes):
        if node.op_type != "QuantizeLinear" or q_index not in v.q_to_dq:
            continue
        producer = v.producers.get(node.input[0])
        if producer is None or producer[1].op_type != "DequantizeLinear":
            continue
        upstream = v.quant_info(producer[0])
        downstream = v.quant_info(v.q_to_dq[q_index])
        if not v.signatures_equal(upstream, downstream):
            v.add(
                "error",
                "3.5",
                "Different consecutive QDQ parameters require a requantize Identity.",
                f"{v.label(producer[0])} -> {v.label(q_index)}",
            )


def quant_roles(v: Verifier) -> Dict[int, str]:
    roles: Dict[int, str] = {}
    for index, node in enumerate(v.nodes):
        if node.op_type != "DequantizeLinear":
            continue
        output = node.output[0]
        detected: Set[str] = set()
        for _, consumer, input_index in v.consumers.get(output, []):
            if consumer.op_type in {"Conv", "ConvTranspose", "Gemm"}:
                if input_index == 1:
                    detected.add("weight")
                elif input_index == 2:
                    detected.add("bias")
                else:
                    detected.add("activation")
            else:
                detected.add("activation")
        if output in v.graph_outputs:
            detected.add("activation")
        if len(detected) > 1:
            v.add(
                "error",
                "2.3",
                "One DQ output is assigned to conflicting quantization roles.",
                v.label(index),
            )
        roles[index] = next(iter(detected), "activation")
    return roles


def check_quant_roles(v: Verifier) -> None:
    roles = quant_roles(v)
    for dq_index, role in roles.items():
        info = v.quant_info(dq_index)
        location = v.label(dq_index)
        storage_name = TYPE_NAMES.get(info.storage_type, str(info.storage_type))
        if role == "activation":
            if info.storage_type is not None and info.storage_type not in ACTIVATION_TYPES:
                v.add(
                    "error",
                    "4",
                    f"Activation storage type '{storage_name}' is not allowed.",
                    location,
                )
            if info.granularity not in {None, "per-tensor"}:
                v.add(
                    "error",
                    "4",
                    "Activation quantization must be per-tensor.",
                    location,
                )
            if info.storage_type == TensorProto.INT16:
                v.check_zero_point_zero(
                    info,
                    "4",
                    "Symmetric S16 activation zero_point should be zero.",
                    location,
                )
            if info.storage_type == TensorProto.UINT4:
                dq_node = v.nodes[dq_index]
                terminals = u4_activation_terminals(v, dq_node.output[0])
                invalid = [
                    label
                    for _, op_type, input_index in terminals
                    for label in [f"{op_type} input[{input_index}]" if op_type != "graph output" else op_type]
                    if op_type not in {"Conv", "ConvTranspose", "Gemm"} or input_index != 0
                ]
                if invalid:
                    v.add(
                        "error",
                        "4",
                        "U4 activation is only allowed for Conv, ConvTranspose, or Gemm activation inputs.",
                        f"{location} to {', '.join(invalid[:4])}",
                    )
                data_shape = v.data_shape_for_quant_node(dq_node)
                if data_shape:
                    channel = data_shape[1] if len(data_shape) >= 2 else data_shape[0]
                    if channel is not None and channel % 2 != 0:
                        v.add(
                            "error",
                            "4",
                            "U4 activation channel count must be even.",
                            location,
                        )
        elif role == "weight":
            if info.storage_type is not None and info.storage_type not in {
                TensorProto.INT4,
                TensorProto.INT8,
            }:
                v.add(
                    "error",
                    "4",
                    f"Weight storage type '{storage_name}' must be S4 or S8.",
                    location,
                )
            if info.granularity not in {None, "per-channel"}:
                v.add(
                    "error",
                    "4",
                    "Weight quantization must be per-channel.",
                    location,
                )
            v.check_zero_point_zero(
                info,
                "4",
                "Symmetric weight zero_point should be zero.",
                location,
            )
            for _, consumer, _ in v.consumers.get(
                v.nodes[dq_index].output[0], []
            ):
                expected_axis = 1 if consumer.op_type == "ConvTranspose" else 0
                if (
                    info.granularity == "per-channel"
                    and info.axis != expected_axis
                ):
                    v.add(
                        "error",
                        "3.3",
                        f"{consumer.op_type} weight axis must be {expected_axis}.",
                        location,
                    )
            if info.storage_type == TensorProto.INT4:
                weight_shape = v.data_shape_for_quant_node(v.nodes[dq_index])
                for _, consumer, _ in v.consumers.get(v.nodes[dq_index].output[0], []):
                    if not weight_shape:
                        continue
                    if consumer.op_type == "ConvTranspose":
                        group = int(get_attribute(consumer, "group", 1))
                        inner = weight_shape[1] if len(weight_shape) > 1 else None
                        oc = inner * group if inner is not None else None
                    else:
                        oc = weight_shape[0] if weight_shape else None
                    if oc is not None and oc % 2 != 0:
                        v.add(
                            "error",
                            "4",
                            "S4 weight output channel count must be even.",
                            location,
                        )
                        break
        else:
            if info.storage_type not in {None, TensorProto.INT32}:
                v.add(
                    "error",
                    "4",
                    f"Quantized bias storage type '{storage_name}' must be S32.",
                    location,
                )
            if info.granularity not in {None, "per-channel"}:
                v.add(
                    "error",
                    "4",
                    "Quantized bias must be per-channel.",
                    location,
                )
            v.check_zero_point_zero(
                info,
                "4",
                "Symmetric quantized bias zero_point should be zero.",
                location,
            )

    if not v.check_value:
        return
    for index, node in enumerate(v.nodes):
        if node.op_type not in {"Conv", "ConvTranspose", "Gemm"}:
            continue
        if len(node.input) < 3 or not node.input[2]:
            continue
        input_info = v.quant_info_from_dq_output(node.input[0])
        weight_info = v.quant_info_from_dq_output(node.input[1])
        bias_info = v.quant_info_from_dq_output(node.input[2])
        if input_info is None or weight_info is None or bias_info is None:
            continue
        scales = (
            input_info.scale.values,
            weight_info.scale.values,
            bias_info.scale.values,
        )
        if any(values is None for values in scales):
            continue
        input_scale = float(scales[0][0])
        expected = [
            fp32(fp32(input_scale) * fp32(float(value)))
            for value in scales[1]
        ]
        actual = [fp32(float(value)) for value in scales[2]]
        mismatch = len(expected) != len(actual)
        if not mismatch:
            mismatch = any(
                abs(left - right) > 1e-7 + 1e-5 * abs(right)
                for left, right in zip(actual, expected)
            )
        if mismatch:
            v.add(
                "warn",
                "4",
                "bias_scale differs from input_scale * weight_scale beyond the configured thresholds.",
                v.label(index),
            )
