"""Sections 5.10 and 5.11: passive subgraph and Split boundary checks."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from model_data import TYPE_NAMES, QuantInfo
from ops.categories import PASSIVE_OPS
from verifier import Verifier


def check_passive_subgraphs(v: Verifier) -> None:
    for index, node in enumerate(v.nodes):
        if node.op_type not in PASSIVE_OPS or index in v.pattern_nodes:
            continue
        if node.op_type == "Identity":
            input_info = v.quant_info_from_dq_output(node.input[0])
            output_info = v.quant_info_from_q_input(node.output[0])
            if (
                input_info is not None
                and output_info is not None
                and not v.signatures_equal(input_info, output_info)
            ):
                continue
        input_name = node.input[0] if node.input else ""
        origin = v.quant_info_from_dq_output(
            input_name
        ) or v.passive_origins.get(input_name)
        if origin is None:
            continue
        split_source = v.passive_split_sources.get(input_name)
        if node.op_type == "Split" and split_source is None:
            split_source = index
            v.split_inputs[index] = origin
        data_outputs = list(node.output)
        if node.op_type == "MaxPool" and len(data_outputs) > 1:
            data_outputs = data_outputs[:1]
        for output in data_outputs:
            if not output:
                continue
            v.passive_origins[output] = origin
            if split_source is not None:
                v.passive_split_sources[output] = split_source
            for consumer_index, consumer, input_index in v.consumers.get(
                output, []
            ):
                if consumer.op_type in PASSIVE_OPS and input_index == 0:
                    continue
                if consumer.op_type == "QuantizeLinear" and input_index == 0:
                    output_info = v.paired_quant_info(consumer_index)
                    location = (
                        f"{v.label(index)} -> {v.label(consumer_index)}"
                    )
                    if split_source is not None:
                        if output_info is not None:
                            v.split_boundaries[split_source].append(
                                (output_info, location)
                            )
                        continue
                    if (
                        output_info is not None
                        and not v.signatures_equal(origin, output_info)
                    ):
                        v.add(
                            "error",
                            "5.10",
                            "Passive output does not preserve complete quantization parameters.",
                            location,
                        )
                    continue
                v.add(
                    "error",
                    "5.10",
                    "A quantized passive output has no matching QDQ boundary.",
                    f"{v.label(index)} -> {v.label(consumer_index)}",
                )
            if output in v.graph_outputs:
                v.add(
                    "error",
                    "5.10",
                    "A quantized passive output reaches a graph output without QDQ.",
                    f"{v.label(index)} output",
                )
    check_split_boundary_values(v)


def check_split_boundary_values(v: Verifier) -> None:
    if not v.check_value:
        return
    for split_index, boundaries in v.split_boundaries.items():
        input_info = v.split_inputs[split_index]
        input_type = input_info.storage_type
        for output_info, location in boundaries:
            if output_info.storage_type != input_type:
                continue
            if (
                input_info.scale.values is None
                or input_info.zero_point.values is None
                or output_info.scale.values is None
                or output_info.zero_point.values is None
            ):
                v.add(
                    "warn",
                    "5.11",
                    "Split output and same-type input QDQ require statically known scale and zero_point values.",
                    location,
                )
            if (
                input_info.scale.values is not None
                and output_info.scale.values is not None
                and input_info.scale.values != output_info.scale.values
            ):
                v.add(
                    "warn",
                    "5.11",
                    "Split output QDQ scale differs from the same-type input QDQ scale.",
                    location,
                )
            if (
                input_info.zero_point.values is not None
                and output_info.zero_point.values is not None
                and input_info.zero_point.values
                != output_info.zero_point.values
            ):
                v.add(
                    "warn",
                    "5.11",
                    "Split output QDQ zero_point differs from the same-type input QDQ zero_point.",
                    location,
                )

        groups: Dict[Optional[int], List[Tuple[QuantInfo, str]]] = defaultdict(
            list
        )
        for output_info, location in boundaries:
            groups[output_info.storage_type].append((output_info, location))
        for storage_type, group in groups.items():
            if storage_type is None or len(group) < 2:
                continue
            type_name = TYPE_NAMES.get(storage_type, str(storage_type))
            group_location = (
                f"{v.label(split_index)} {type_name} outputs: "
                + "; ".join(location for _, location in group)
            )
            known_scales = [
                item
                for item in group
                if item[0].scale.values is not None
            ]
            known_zero_points = [
                item
                for item in group
                if item[0].zero_point.values is not None
            ]
            if (
                len(known_scales) != len(group)
                or len(known_zero_points) != len(group)
            ):
                v.add(
                    "warn",
                    "5.11",
                    "Same-type Split output QDQ pairs require statically known scale and zero_point values.",
                    group_location,
                )
            if len(known_scales) >= 2 and any(
                item.scale.values != known_scales[0][0].scale.values
                for item, _ in known_scales[1:]
            ):
                v.add(
                    "warn",
                    "5.11",
                    "Same-type Split output QDQ pairs have inconsistent scale values.",
                    group_location,
                )
            if len(known_zero_points) >= 2 and any(
                item.zero_point.values
                != known_zero_points[0][0].zero_point.values
                for item, _ in known_zero_points[1:]
            ):
                v.add(
                    "warn",
                    "5.11",
                    "Same-type Split output QDQ pairs have inconsistent zero_point values.",
                    group_location,
                )
