"""Shared data structures and small helpers for the ax quant spec verifier."""

from __future__ import annotations

import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import onnx
from onnx import TensorProto, numpy_helper

INTEGER_TYPES = {
    TensorProto.INT8,
    TensorProto.INT16,
    TensorProto.INT32,
    TensorProto.INT64,
    TensorProto.UINT8,
    TensorProto.UINT16,
    TensorProto.UINT32,
    TensorProto.UINT64,
}

QPARAM_TYPES = {
    TensorProto.UINT4,
    TensorProto.INT4,
    TensorProto.UINT8,
    TensorProto.INT8,
    TensorProto.UINT16,
    TensorProto.INT16,
    TensorProto.INT32,
}

ACTIVATION_TYPES = {
    TensorProto.UINT4,
    TensorProto.INT8,
    TensorProto.UINT8,
    TensorProto.INT16,
    TensorProto.UINT16,
}

TYPE_NAMES = {
    TensorProto.FLOAT: "FP32",
    TensorProto.UINT4: "U4",
    TensorProto.INT4: "S4",
    TensorProto.UINT8: "U8",
    TensorProto.INT8: "S8",
    TensorProto.UINT16: "U16",
    TensorProto.INT16: "S16",
    TensorProto.INT32: "S32",
}

CAST_FUNCTIONS = {
    TensorProto.FLOAT: float,
    TensorProto.DOUBLE: float,
    TensorProto.INT8: int,
    TensorProto.INT16: int,
    TensorProto.INT32: int,
    TensorProto.INT64: int,
    TensorProto.UINT8: int,
    TensorProto.UINT16: int,
    TensorProto.UINT32: int,
    TensorProto.UINT64: int,
    TensorProto.BOOL: bool,
}


@dataclass(frozen=True)
class Finding:
    severity: str
    rule: str
    message: str
    location: str


@dataclass
class TensorData:
    data_type: Optional[int]
    shape: Optional[Tuple[Optional[int], ...]]
    values: Optional[List[Any]]


@dataclass
class QuantInfo:
    node_index: int
    op_type: str
    scale_name: Optional[str]
    zero_point_name: Optional[str]
    scale: TensorData
    zero_point: TensorData
    axis_present: bool
    axis: int
    normalized_axis: int
    axis_size: Optional[int]
    granularity: Optional[str]

    @property
    def storage_type(self) -> Optional[int]:
        return self.zero_point.data_type


@dataclass
class Pattern:
    kind: str
    nodes: List[int]
    inputs: List[str]
    outputs: List[str]


def fp32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def get_attribute(node: onnx.NodeProto, name: str, default: Any = None) -> Any:
    for attribute in node.attribute:
        if attribute.name == name:
            return onnx.helper.get_attribute_value(attribute)
    return default


def tensor_shape(value_info: onnx.ValueInfoProto) -> Tuple[Optional[int], ...]:
    return tuple(
        int(dimension.dim_value) if dimension.HasField("dim_value") else None
        for dimension in value_info.type.tensor_type.shape.dim
    )


def clean_text(value: str) -> str:
    return value.replace("\n", " ").replace("\r", " ").replace("|", "/").strip()


def checker_result(model_path: Path) -> subprocess.CompletedProcess[str]:
    code = (
        "import onnx,sys;"
        "model=onnx.load(sys.argv[1]);"
        "onnx.checker.check_model(model)"
    )
    return subprocess.run(
        [sys.executable, "-c", code, str(model_path)],
        capture_output=True,
        text=True,
        check=False,
    )


def load_result(model_path: Path) -> subprocess.CompletedProcess[str]:
    code = "import onnx,sys;onnx.load(sys.argv[1])"
    return subprocess.run(
        [sys.executable, "-c", code, str(model_path)],
        capture_output=True,
        text=True,
        check=False,
    )


def subprocess_error(result: subprocess.CompletedProcess[str]) -> str:
    lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
    return clean_text(lines[-1]) if lines else "The ONNX subprocess failed."
