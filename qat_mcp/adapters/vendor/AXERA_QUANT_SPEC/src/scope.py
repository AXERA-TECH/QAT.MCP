"""Section 2: model scope checks (ONNX validity, coverage closure, constants)."""

from __future__ import annotations

import subprocess

from model_data import subprocess_error
from ops.categories import SUPPORTED_OPS, UNSUPPORTED_OPS
from qdq import dq_edge_is_isolated
from verifier import Verifier


def check_model_scope(v: Verifier, checker: subprocess.CompletedProcess[str]) -> None:
    if checker.returncode != 0:
        v.add("error", "2.2", subprocess_error(checker), "graph")
    has_qdq = any(
        node.op_type == "DequantizeLinear" and not dq_edge_is_isolated(v, index)
        for index, node in enumerate(v.nodes)
    )
    if not has_qdq:
        v.add(
            "error",
            "2.1",
            "The model has no QDQ edge owned by an operator rule or pattern.",
            "graph",
        )
    for index, node in enumerate(v.nodes):
        if node.domain not in {"", "ai.onnx"}:
            v.add(
                "error",
                "2.3",
                f"Operator domain '{node.domain}' is not covered by the spec.",
                v.label(index),
            )
        if node.op_type == "Constant":
            v.add(
                "error",
                "2.2",
                "Static constants must use initializers instead of Constant nodes.",
                v.label(index),
            )
        elif node.op_type not in SUPPORTED_OPS:
            v.add(
                "error",
                "2.3",
                f"Operator '{node.op_type}' is not covered by an operator rule or pattern.",
                v.label(index),
            )
        if node.op_type in UNSUPPORTED_OPS:
            v.add(
                "error",
                "5.17",
                f"Operator '{node.op_type}' is not accepted by the current spec.",
                v.label(index),
            )
    declared_names = {
        value_info.name
        for value_info in (
            list(v.graph.input) + list(v.graph.output) + list(v.graph.value_info)
        )
    }
    if not v.check_value:
        return
    for index, node in enumerate(v.nodes):
        for output in node.output:
            if not output or output in v.initializers or output in v.graph_outputs:
                continue
            if output not in declared_names:
                v.add(
                    "error",
                    "2.2",
                    f"Intermediate tensor '{output}' has no value_info declaration.",
                    v.label(index),
                )
                continue
            shape = v.value_shapes.get(output)
            if (
                v.declared_value_types.get(output) is None
                or shape is None
                or any(dim is None for dim in shape)
            ):
                v.add(
                    "error",
                    "2.2",
                    f"Intermediate tensor '{output}' lacks a complete dtype or shape declaration.",
                    v.label(index),
                )
