"""Section 6: pattern detection (SiLU, GLU, Conv+BN) and boundary rules."""

from __future__ import annotations

from typing import Optional, Set, Tuple

from onnx import TensorProto

from model_data import Pattern
from ops._shared import check_conv_bias
from ops.categories import PASSIVE_OPS
from verifier import Verifier


def register_pattern(v: Verifier, candidate: Pattern) -> bool:
    candidate_nodes = set(candidate.nodes)
    overlaps = [
        pattern
        for pattern in v.patterns
        if candidate_nodes & set(pattern.nodes)
    ]
    if not overlaps:
        v.patterns.append(candidate)
        v.pattern_nodes.update(candidate_nodes)
        return True
    for pattern in overlaps:
        if (
            candidate.kind == pattern.kind
            and candidate_nodes == set(pattern.nodes)
        ):
            return False
    largest_existing = max(len(pattern.nodes) for pattern in overlaps)
    if largest_existing > len(candidate.nodes):
        return False
    if largest_existing == len(candidate.nodes):
        peer = next(
            pattern
            for pattern in overlaps
            if len(pattern.nodes) == largest_existing
        )
        v.add(
            "error",
            "6.1",
            "Overlapping maximum patterns do not have unique ownership.",
            f"{peer.kind} and {candidate.kind}",
        )
        return False
    v.patterns = [
        pattern for pattern in v.patterns if pattern not in overlaps
    ]
    v.patterns.append(candidate)
    v.pattern_nodes = {
        node_index
        for pattern in v.patterns
        for node_index in pattern.nodes
    }
    return True


def trace_projection_source(
    v: Verifier, tensor_name: str
) -> Optional[Tuple[int, Set[int]]]:
    current = tensor_name
    owned: Set[int] = set()
    visited: Set[str] = set()
    while current and current not in visited:
        visited.add(current)
        producer = v.producers.get(current)
        if producer is None:
            return None
        node_index, node = producer
        if node.op_type in PASSIVE_OPS and node.input:
            owned.add(node_index)
            current = node.input[0]
            continue
        if node.op_type == "Add":
            dynamic_inputs = [
                name for name in node.input if name not in v.initializers
            ]
            if len(dynamic_inputs) == 1:
                owned.add(node_index)
                current = dynamic_inputs[0]
                continue
        if node.op_type == "MatMul":
            owned.add(node_index)
            return node_index, owned
        return None
    return None


def pattern_outputs_are_internal(
    v: Verifier, owned: Set[int], terminal_output: str
) -> bool:
    for node_index in owned:
        for output in v.nodes[node_index].output:
            if not output or output == terminal_output:
                continue
            if any(
                consumer_index not in owned
                for consumer_index, _, _ in v.consumers.get(output, [])
            ):
                return False
    return True


def mark_patterns(v: Verifier) -> None:
    for sigmoid_index, sigmoid in enumerate(v.nodes):
        if sigmoid.op_type != "Sigmoid" or not sigmoid.output:
            continue
        output = sigmoid.output[0]
        consumers = v.consumers.get(output, [])
        if len(consumers) != 1 or consumers[0][1].op_type != "Mul":
            continue
        mul_index, mul, _ = consumers[0]
        source = sigmoid.input[0]
        if source in mul.input and output in mul.input:
            register_pattern(
                v,
                Pattern(
                    "SiLU",
                    [sigmoid_index, mul_index],
                    [source],
                    [mul.output[0]],
                ),
            )

    for split_index, split in enumerate(v.nodes):
        if split.op_type != "Split" or len(split.output) != 2:
            continue
        for gated in split.output:
            consumers = v.consumers.get(gated, [])
            if len(consumers) != 1 or consumers[0][1].op_type != "Sigmoid":
                continue
            sigmoid_index, sigmoid, _ = consumers[0]
            sigmoid_output = sigmoid.output[0]
            sigmoid_consumers = v.consumers.get(sigmoid_output, [])
            if (
                len(sigmoid_consumers) != 1
                or sigmoid_consumers[0][1].op_type != "Mul"
            ):
                continue
            mul_index, mul, _ = sigmoid_consumers[0]
            direct = [
                item
                for item in split.output
                if item != gated and item in mul.input
            ]
            if not direct or sigmoid_output not in mul.input:
                continue
            if len(v.consumers.get(direct[0], [])) != 1:
                continue
            owned = {split_index, sigmoid_index, mul_index}
            register_pattern(
                v,
                Pattern(
                    "GLU",
                    sorted(owned),
                    [split.input[0]],
                    [mul.output[0]],
                ),
            )

    for batch_index, batch_norm in enumerate(v.nodes):
        if batch_norm.op_type != "BatchNormalization" or not batch_norm.input:
            continue
        producer = v.producers.get(batch_norm.input[0])
        if producer is None or producer[1].op_type not in {
            "Conv",
            "ConvTranspose",
        }:
            continue
        conv_index, conv = producer
        if len(v.consumers.get(conv.output[0], [])) != 1:
            continue
        register_pattern(
            v,
            Pattern(
                f"{conv.op_type}+BatchNormalization",
                [conv_index, batch_index],
                list(conv.input),
                [batch_norm.output[0]],
            )
        )


def check_pattern_boundaries(v: Verifier) -> None:
    for pattern in v.patterns:
        if pattern.kind in {
            "Conv+BatchNormalization",
            "ConvTranspose+BatchNormalization",
        }:
            conv_index, batch_index = pattern.nodes
            conv = v.nodes[conv_index]
            batch_norm = v.nodes[batch_index]
            v.require_quant_input(conv_index, 0, "pattern activation input")
            v.require_quant_input(conv_index, 1, "pattern weight")
            check_conv_bias(v, conv_index, conv, "6.4")
            for input_index in range(1, min(5, len(batch_norm.input))):
                name = batch_norm.input[input_index]
                initializer = v.initializers.get(name)
                if initializer is None or initializer.data_type != TensorProto.FLOAT:
                    v.add(
                        "error",
                        "6.4",
                        "BatchNormalization parameters must be FP32 initializers.",
                        f"{v.label(batch_index)} input[{input_index}]",
                    )
            v.require_quant_output(batch_index)
            continue
        for input_index, input_name in enumerate(pattern.inputs):
            if not v.is_quantized_input(input_name):
                v.add(
                    "error",
                    "6",
                    f"{pattern.kind} pattern input must have a complete QDQ edge.",
                    f"{v.label(pattern.nodes[0])} input[{input_index}]",
                )
        if (
            not pattern.outputs
            or not pattern.outputs[0]
            or pattern.outputs[0] not in v.producers
        ):
            v.add(
                "error",
                "6.1",
                f"{pattern.kind} pattern has no valid output producer.",
                v.label(pattern.nodes[0]),
            )
            continue
        output_producer = v.producers[pattern.outputs[0]][0]
        v.require_quant_output(output_producer)
