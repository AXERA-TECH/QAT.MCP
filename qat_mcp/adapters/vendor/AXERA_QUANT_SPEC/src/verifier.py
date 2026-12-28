"""Verifier core: graph state, tensor/quant metadata, and generic rule helpers.

The Verifier owns the indexed ONNX graph and exposes query helpers used by the
check layers (scope, qdq, patterns, operator rules, passive subgraphs). It does
not run any check phase itself; see pipeline.py for the check pipeline.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import onnx
from onnx import TensorProto, numpy_helper

from model_data import (
    CAST_FUNCTIONS,
    Finding,
    QuantInfo,
    TensorData,
    clean_text,
    get_attribute,
    tensor_shape,
)
from ops.categories import PASSIVE_OPS, QUANT_ARITHMETIC_OPS, QUANT_SPECIAL_OPS, QUANT_UNARY_OPS


class Verifier:
    def __init__(self, model: onnx.ModelProto, check_value: bool):
        self.model = model
        self.graph = model.graph
        self.nodes = list(self.graph.node)
        self.check_value = check_value
        self.initializers = {item.name: item for item in self.graph.initializer}
        self.graph_inputs = {item.name for item in self.graph.input}
        self.graph_outputs = {item.name for item in self.graph.output}
        self.producers: Dict[str, Tuple[int, onnx.NodeProto]] = {}
        self.consumers: Dict[str, List[Tuple[int, onnx.NodeProto, int]]] = defaultdict(list)
        self.declared_value_types: Dict[str, int] = {}
        self.value_types: Dict[str, int] = {}
        self.value_shapes: Dict[str, Tuple[Optional[int], ...]] = {}
        self.tensor_cache: Dict[str, TensorData] = {}
        self.tensor_in_progress: Set[str] = set()
        self.quant_cache: Dict[int, QuantInfo] = {}
        self.q_to_dq: Dict[int, int] = {}
        self.findings: List[Finding] = []
        self.pattern_nodes: Set[int] = set()
        self.patterns: List["Pattern"] = []
        self.passive_origins: Dict[str, QuantInfo] = {}
        self.passive_split_sources: Dict[str, int] = {}
        self.split_inputs: Dict[int, QuantInfo] = {}
        self.split_boundaries: Dict[int, List[Tuple[QuantInfo, str]]] = defaultdict(
            list
        )
        self._index_graph()
        self._collect_value_metadata()
        self._propagate_value_types()

    def _index_graph(self) -> None:
        for index, node in enumerate(self.nodes):
            for output in node.output:
                if output:
                    self.producers[output] = (index, node)
            for input_index, input_name in enumerate(node.input):
                if input_name:
                    self.consumers[input_name].append((index, node, input_index))

    def _collect_value_metadata(self) -> None:
        for name, initializer in self.initializers.items():
            self.value_types[name] = initializer.data_type
            self.value_shapes[name] = tuple(int(value) for value in initializer.dims)
        value_infos = list(self.graph.input) + list(self.graph.output) + list(self.graph.value_info)
        for value_info in value_infos:
            tensor_type = value_info.type.tensor_type
            if tensor_type.elem_type:
                self.declared_value_types[value_info.name] = tensor_type.elem_type
                self.value_types[value_info.name] = tensor_type.elem_type
                self.value_shapes[value_info.name] = tensor_shape(value_info)

    def _propagate_value_types(self) -> None:
        passthrough = PASSIVE_OPS | QUANT_ARITHMETIC_OPS | {
            "Concat",
            "Pad",
            "TopK",
            "Relu",
            "Clip",
        }
        for node in self.nodes:
            if not node.output:
                continue
            if node.op_type in {"TopK", "MaxPool"}:
                if node.input:
                    data_type = self.value_types.get(node.input[0])
                    if data_type and node.output[0]:
                        self.value_types.setdefault(node.output[0], data_type)
                if len(node.output) > 1 and node.output[1]:
                    self.value_types.setdefault(node.output[1], TensorProto.INT64)
                continue
            output_type = None
            if node.op_type == "Cast":
                output_type = int(get_attribute(node, "to", 0))
            elif node.op_type == "QuantizeLinear" and len(node.input) > 2:
                output_type = self.tensor_data(node.input[2]).data_type
            elif node.op_type == "DequantizeLinear":
                output_type = TensorProto.FLOAT
            elif node.op_type in passthrough and node.input:
                output_type = self.value_types.get(node.input[0])
            elif node.op_type in QUANT_UNARY_OPS | QUANT_SPECIAL_OPS:
                output_type = TensorProto.FLOAT
            if output_type:
                for output in node.output:
                    if output:
                        self.value_types.setdefault(output, output_type)
            if node.input:
                input_shape = self.value_shapes.get(node.input[0])
                if input_shape is not None and node.op_type in {"Cast", "Identity"}:
                    for output in node.output:
                        if output:
                            self.value_shapes.setdefault(output, input_shape)

    def add(self, severity: str, rule: str, message: str, location: str) -> None:
        self.findings.append(
            Finding(severity, rule, clean_text(message), clean_text(location))
        )

    def label(self, node_index: int) -> str:
        node = self.nodes[node_index]
        return node.name if node.name else f"{node.op_type}[{node_index}]"

    def tensor_data(self, name: str) -> TensorData:
        cached = self.tensor_cache.get(name)
        if cached is not None:
            return cached
        if name in self.tensor_in_progress:
            return TensorData(
                self.value_types.get(name),
                self.value_shapes.get(name),
                None,
            )
        self.tensor_in_progress.add(name)
        initializer = self.initializers.get(name)
        if initializer is not None:
            array = numpy_helper.to_array(initializer)
            data = TensorData(
                initializer.data_type,
                tuple(int(value) for value in initializer.dims),
                array.reshape(-1).tolist(),
            )
        else:
            producer = self.producers.get(name)
            if producer is not None and producer[1].op_type in {"Cast", "Identity"}:
                node = producer[1]
                source = self.tensor_data(node.input[0])
                if node.op_type == "Identity":
                    data = TensorData(source.data_type, source.shape, source.values)
                else:
                    target_type = int(get_attribute(node, "to", 0))
                    converter = CAST_FUNCTIONS.get(target_type)
                    values = None
                    if source.values is not None and converter is not None:
                        values = [converter(value) for value in source.values]
                    data = TensorData(target_type or None, source.shape, values)
            else:
                data = TensorData(
                    self.value_types.get(name),
                    self.value_shapes.get(name),
                    None,
                )
        self.tensor_in_progress.discard(name)
        self.tensor_cache[name] = data
        return data

    def data_shape_for_quant_node(self, node: onnx.NodeProto) -> Optional[Tuple[Optional[int], ...]]:
        data_name = node.input[0] if node.input else ""
        if node.op_type == "DequantizeLinear":
            producer = self.producers.get(data_name)
            if producer is not None and producer[1].op_type == "QuantizeLinear":
                data_name = producer[1].input[0]
        return self.tensor_data(data_name).shape

    def quant_info(self, node_index: int) -> QuantInfo:
        cached = self.quant_cache.get(node_index)
        if cached is not None:
            return cached
        node = self.nodes[node_index]
        scale_name = node.input[1] if len(node.input) > 1 and node.input[1] else None
        zero_point_name = node.input[2] if len(node.input) > 2 and node.input[2] else None
        scale = self.tensor_data(scale_name) if scale_name else TensorData(None, None, None)
        zero_point = (
            self.tensor_data(zero_point_name)
            if zero_point_name
            else TensorData(None, None, None)
        )
        axis_present = any(attribute.name == "axis" for attribute in node.attribute)
        axis = int(get_attribute(node, "axis", 1))
        data_shape = self.data_shape_for_quant_node(node)
        normalized_axis = axis
        if data_shape is not None and normalized_axis < 0:
            normalized_axis += len(data_shape)
        axis_size = None
        if data_shape is not None and 0 <= normalized_axis < len(data_shape):
            axis_size = data_shape[normalized_axis]
        granularity = None
        if scale.shape == () and zero_point.shape == ():
            granularity = "per-tensor"
        elif (
            scale.shape is not None
            and zero_point.shape is not None
            and len(scale.shape) == 1
            and len(zero_point.shape) == 1
            and scale.shape == zero_point.shape
            and scale.shape[0] is not None
        ):
            size = int(scale.shape[0])
            if size > 1:
                granularity = "per-channel"
            elif axis_present and axis_size == 1:
                granularity = "per-channel"
            else:
                granularity = "per-tensor"
        info = QuantInfo(
            node_index,
            node.op_type,
            scale_name,
            zero_point_name,
            scale,
            zero_point,
            axis_present,
            axis,
            normalized_axis,
            axis_size,
            granularity,
        )
        self.quant_cache[node_index] = info
        return info

    def tensor_structure_equal(self, left: TensorData, right: TensorData) -> bool:
        return left.shape == right.shape and left.data_type == right.data_type

    def tensor_values_equal(self, left: TensorData, right: TensorData) -> bool:
        if not self.tensor_structure_equal(left, right):
            return False
        if left.values is None or right.values is None:
            return False
        return left.values == right.values

    def signatures_structurally_equal(
        self, left: QuantInfo, right: QuantInfo
    ) -> bool:
        if left.storage_type != right.storage_type:
            return False
        if left.granularity != right.granularity:
            return False
        if (
            left.granularity == "per-channel"
            and left.normalized_axis != right.normalized_axis
        ):
            return False
        return self.tensor_structure_equal(
            left.scale, right.scale
        ) and self.tensor_structure_equal(left.zero_point, right.zero_point)

    def signatures_equal(self, left: QuantInfo, right: QuantInfo) -> bool:
        if not self.signatures_structurally_equal(left, right):
            return False
        scale_equal = self.tensor_values_equal(left.scale, right.scale)
        if left.zero_point_name == right.zero_point_name and left.zero_point_name is not None:
            zero_point_equal = True
        else:
            zero_point_equal = self.tensor_values_equal(left.zero_point, right.zero_point)
        return scale_equal and zero_point_equal

    def quant_info_from_dq_output(self, tensor_name: str) -> Optional[QuantInfo]:
        producer = self.producers.get(tensor_name)
        if producer is not None and producer[1].op_type == "DequantizeLinear":
            return self.quant_info(producer[0])
        return None

    def quant_info_from_q_input(self, tensor_name: str) -> Optional[QuantInfo]:
        for node_index, node, input_index in self.consumers.get(tensor_name, []):
            if node.op_type == "QuantizeLinear" and input_index == 0:
                dq_index = self.q_to_dq.get(node_index)
                if dq_index is not None:
                    return self.quant_info(dq_index)
        return None

    def paired_quant_info(self, q_index: int) -> Optional[QuantInfo]:
        dq_index = self.q_to_dq.get(q_index)
        return self.quant_info(dq_index) if dq_index is not None else None

    def is_quantized_input(self, tensor_name: str) -> bool:
        return self.quant_info_from_dq_output(tensor_name) is not None

    def all_zero(self, values: Optional[List[Any]]) -> bool:
        return values is not None and all(float(value) == 0.0 for value in values)

    def check_zero_point_range(self, info: QuantInfo, location: str) -> None:
        if not self.check_value or info.zero_point.values is None:
            return
        limits = {
            TensorProto.UINT4: (0, 15),
            TensorProto.INT4: (-8, 7),
            TensorProto.UINT8: (0, 255),
            TensorProto.INT8: (-128, 127),
            TensorProto.UINT16: (0, 65535),
            TensorProto.INT16: (-32768, 32767),
            TensorProto.INT32: (-2147483648, 2147483647),
        }
        limit = limits.get(info.storage_type)
        if limit is not None and any(
            int(value) < limit[0] or int(value) > limit[1]
            for value in info.zero_point.values
        ):
            self.add(
                "warn",
                "3.2",
                "zero_point contains a value outside the storage type range.",
                location,
            )

    def check_zero_point_zero(
        self,
        info: QuantInfo,
        rule: str,
        message: str,
        location: str,
    ) -> None:
        if self.check_value and info.zero_point.values is not None:
            if not self.all_zero(info.zero_point.values):
                self.add("warn", rule, message, location)

    def require_quant_input(
        self, node_index: int, input_index: int, role_name: str = "data input"
    ) -> None:
        node = self.nodes[node_index]
        if input_index >= len(node.input) or not node.input[input_index]:
            return
        input_name = node.input[input_index]
        if not self.is_quantized_input(input_name):
            producer = self.producers.get(input_name)
            source = (
                self.label(producer[0])
                if producer is not None
                else ("initializer" if input_name in self.initializers else "graph input")
            )
            self.add(
                "error",
                "5",
                f"{role_name} must come from a complete QDQ edge.",
                f"{self.label(node_index)} input[{input_index}] from {source}",
            )

    def require_quant_output(self, node_index: int, output_index: int = 0) -> None:
        node = self.nodes[node_index]
        if output_index >= len(node.output) or not node.output[output_index]:
            return
        output = node.output[output_index]
        if not self.consumers.get(output) and output not in self.graph_outputs:
            return
        invalid_destinations = []
        for consumer_index, consumer, input_index in self.consumers.get(output, []):
            if consumer.op_type == "QuantizeLinear" and input_index == 0:
                continue
            if consumer.op_type in {"Relu", "Clip"} and input_index == 0:
                continue
            invalid_destinations.append(self.label(consumer_index))
        if output in self.graph_outputs:
            invalid_destinations.append("graph output")
        if invalid_destinations:
            destinations = ", ".join(invalid_destinations[:4])
            if len(invalid_destinations) > 4:
                destinations += f", plus {len(invalid_destinations) - 4} more"
            self.add(
                "error",
                "5.1",
                "A used quantized output branch has no QDQ edge.",
                f"{self.label(node_index)} output[{output_index}] to {destinations}",
            )
        elif self.quant_info_from_q_input(output) is None and not any(
            consumer.op_type in {"Relu", "Clip"}
            for _, consumer, _ in self.consumers.get(output, [])
        ):
            self.add(
                "error",
                "5.1",
                "A used quantized output has no complete QDQ edge.",
                f"{self.label(node_index)} output[{output_index}]",
            )
