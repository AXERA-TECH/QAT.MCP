"""Generic AXERA QuantONNX graph normalization and QDQ repair helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper

from qat_mcp.adapters.fused_patterns import match_fused_patterns

PASSIVE_OPS = frozenset(
    {
        "Reshape",
        "Transpose",
        "Slice",
        "Squeeze",
        "Unsqueeze",
        "Expand",
        "Flatten",
        "Identity",
        "Gather",
        "Split",
        "Tile",
    }
)
QUANT_OPS = frozenset(
    {
        "Conv",
        "ConvTranspose",
        "Gemm",
        "MatMul",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Erf",
        "Sigmoid",
        "Softmax",
        "InstanceNormalization",
        "LayerNormalization",
        "Pad",
        "Relu",
        "Clip",
        "Concat",
    }
)


def _index(graph: onnx.GraphProto) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[Any]]]:
    inits = {item.name: item for item in graph.initializer}
    producers = {out: node for node in graph.node for out in node.output}
    consumers: dict[str, list[Any]] = {}
    for node in graph.node:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)
    return inits, producers, consumers


def _replace_nodes(graph: onnx.GraphProto, kept: list[onnx.NodeProto]) -> None:
    del graph.node[:]
    graph.node.extend(kept)


def unquantize_fused_linear_bias(model: onnx.ModelProto) -> int:
    """Unwrap Q/DQ on 1D bias initializers in fused MatMul + Add(bias) linear layers."""
    graph = model.graph
    inits, producers, consumers = _index(graph)
    removed: set[str] = set()
    unwrapped = 0
    for node in graph.node:
        if node.op_type != "Add" or len(node.input) < 2:
            continue
        mm_idx = next(
            (
                idx
                for idx in (0, 1)
                if (prod := producers.get(node.input[idx])) is not None
                and prod.op_type == "MatMul"
            ),
            None,
        )
        if mm_idx is None:
            continue
        bias_idx = 1 - mm_idx
        dq = producers.get(node.input[bias_idx])
        if dq is None or dq.op_type != "DequantizeLinear" or not dq.input:
            continue
        dq_src = dq.input[0]
        q_node = producers.get(dq_src)
        fp32_bias_name: str | None = None
        if (
            q_node is not None
            and q_node.op_type == "QuantizeLinear"
            and q_node.input
            and q_node.input[0] in inits
        ):
            fp32_bias_name = q_node.input[0]
            if len(consumers.get(dq.output[0], [])) <= 1:
                removed.add(dq.name)
                if len(consumers.get(q_node.output[0], [])) <= 1:
                    removed.add(q_node.name)
        elif dq_src in inits and len(dq.input) >= 2 and dq.input[1] in inits:
            q_arr = numpy_helper.to_array(inits[dq_src]).astype(np.float32)
            s_arr = numpy_helper.to_array(inits[dq.input[1]]).astype(np.float32)
            if len(dq.input) > 2 and dq.input[2] in inits:
                z_arr = numpy_helper.to_array(inits[dq.input[2]]).astype(np.float32)
                bias_arr = (q_arr - z_arr) * s_arr
            else:
                bias_arr = q_arr * s_arr
            fp32_bias_name = f"{dq_src}_fp32_bias"
            if fp32_bias_name not in inits:
                tensor = numpy_helper.from_array(bias_arr.astype(np.float32), fp32_bias_name)
                graph.initializer.append(tensor)
                inits[fp32_bias_name] = tensor
            if len(consumers.get(dq.output[0], [])) <= 1:
                removed.add(dq.name)
        if fp32_bias_name is not None:
            node.input[bias_idx] = fp32_bias_name
            unwrapped += 1
    if removed:
        _replace_nodes(graph, [n for n in graph.node if n.name not in removed])
    return unwrapped


def fold_initializer_quantize(model: onnx.ModelProto) -> int:
    """Fold QuantizeLinear(initializer) -> DequantizeLinear into quantized initializer -> DQ."""
    graph = model.graph
    inits, _, consumers = _index(graph)
    removed: set[str] = set()
    folded = 0
    for node in list(graph.node):
        if node.op_type != "QuantizeLinear":
            continue
        if not (
            node.input[0] in inits and node.input[1] in inits and len(node.input) > 2 and node.input[2] in inits
        ):
            continue
        c_list = consumers.get(node.output[0], [])
        if len(c_list) != 1 or c_list[0].op_type != "DequantizeLinear":
            continue
        dq = c_list[0]
        x = numpy_helper.to_array(inits[node.input[0]]).astype(np.float32)
        s = numpy_helper.to_array(inits[node.input[1]]).astype(np.float32)
        z = numpy_helper.to_array(inits[node.input[2]])
        axis = next((a.i for a in node.attribute if a.name == "axis"), None)
        s_b, z_b = s, z
        if axis is not None and s.ndim == 1 and x.ndim > 1:
            shape = [1] * x.ndim
            shape[axis] = -1
            s_b = s.reshape(shape)
            z_b = z.reshape(shape)
        info = np.iinfo(z.dtype)
        qx = np.clip(np.round(x / s_b) + z_b, info.min, info.max).astype(z.dtype)
        qname = f"{node.output[0]}_int"
        graph.initializer.append(numpy_helper.from_array(qx, qname))
        dq.input[0] = qname
        removed.add(node.name)
        folded += 1
    if removed:
        _replace_nodes(graph, [n for n in graph.node if n.name not in removed])
    return folded


def collapse_redundant_qdq(model: onnx.ModelProto) -> tuple[int, int]:
    """Remove Identity nodes and collapse Q1->DQ1 feeding only QuantizeLinear nodes."""
    graph = model.graph
    _, _, consumers = _index(graph)
    removed_ident: set[str] = set()
    for node in list(graph.node):
        if node.op_type == "Identity" and node.input and node.output:
            inp, out = node.input[0], node.output[0]
            for consumer in consumers.get(out, []):
                for idx, val in enumerate(consumer.input):
                    if val == out:
                        consumer.input[idx] = inp
            removed_ident.add(node.name)
    if removed_ident:
        _replace_nodes(graph, [n for n in graph.node if n.name not in removed_ident])

    collapsed = 0
    changed = True
    while changed:
        changed = False
        _, _, consumers = _index(graph)
        removed_qdq: set[str] = set()
        for node in list(graph.node):
            if node.op_type != "QuantizeLinear" or node.name in removed_qdq:
                continue
            dq_list = consumers.get(node.output[0], [])
            if len(dq_list) != 1 or dq_list[0].op_type != "DequantizeLinear":
                continue
            dq = dq_list[0]
            dq_cons = consumers.get(dq.output[0], [])
            if dq_cons and all(
                c.op_type == "QuantizeLinear" and c.input[0] == dq.output[0] for c in dq_cons
            ):
                for consumer in dq_cons:
                    consumer.input[0] = node.input[0]
                removed_qdq.add(node.name)
                removed_qdq.add(dq.name)
                changed = True
                collapsed += 1
        if removed_qdq:
            _replace_nodes(graph, [n for n in graph.node if n.name not in removed_qdq])
    return len(removed_ident), collapsed


def convert_const_div_to_mul(model: onnx.ModelProto) -> int:
    """Convert Div(x, quantized_constant) into Mul(x, 1 / constant) for Pulsar2 compatibility."""
    graph = model.graph
    inits, producers, _ = _index(graph)
    converted = 0
    for node in graph.node:
        if node.op_type != "Div" or len(node.input) < 2:
            continue
        p1 = producers.get(node.input[1])
        if p1 is not None and p1.op_type == "DequantizeLinear" and p1.input[0] in inits:
            q_arr = numpy_helper.to_array(inits[p1.input[0]]).astype(np.float32)
            s_arr = numpy_helper.to_array(inits[p1.input[1]]).astype(np.float32)
            z_arr = numpy_helper.to_array(inits[p1.input[2]]).astype(np.float32)
            val = (q_arr - z_arr) * s_arr
            if np.any(val == 0):
                continue
            inv = (1.0 / val).astype(np.float32)
            scale_val = float(np.abs(inv).max()) / 127.0
            if not scale_val or not np.isfinite(scale_val):
                scale_val = 1.0
            scale = np.array(scale_val, dtype=np.float32)
            zp = np.array(0, dtype=np.int8)
            qinv = np.clip(np.round(inv / scale), -128, 127).astype(np.int8)
            inits[p1.input[0]].CopyFrom(numpy_helper.from_array(qinv, p1.input[0]))
            inits[p1.input[1]].CopyFrom(numpy_helper.from_array(scale, p1.input[1]))
            inits[p1.input[2]].CopyFrom(numpy_helper.from_array(zp, p1.input[2]))
            node.op_type = "Mul"
            converted += 1
    return converted


def save_onnx_model(
    model: onnx.ModelProto, path: Path, *, external_data_threshold: int = 32 * 1024 * 1024
) -> None:
    """Save ONNX model, using a single external data file when model exceeds threshold."""
    data_path = path.with_suffix(path.suffix + ".data")
    if data_path.exists():
        data_path.unlink()
    use_external = model.ByteSize() > external_data_threshold
    onnx.save(
        model,
        str(path),
        save_as_external_data=use_external,
        all_tensors_to_one_file=True,
        location=data_path.name,
    )


def graph_stats(model: onnx.ModelProto) -> dict[str, int]:
    q_count = sum(1 for n in model.graph.node if n.op_type == "QuantizeLinear")
    dq_count = sum(1 for n in model.graph.node if n.op_type == "DequantizeLinear")
    return {
        "nodes": len(model.graph.node),
        "quantize_linear": q_count,
        "dequantize_linear": dq_count,
    }


def repair_quant_onnx(
    path: Path,
    *,
    patterns: list[str] | None = None,
    external_data_threshold: int = 32 * 1024 * 1024,
) -> dict[str, Any]:
    """Normalize QDQ boundaries on an exported QuantONNX model and return repair stats."""
    model = onnx.load(str(path))
    ident_removed, qdq_collapsed = collapse_redundant_qdq(model)
    unwrapped_bias = unquantize_fused_linear_bias(model)
    folded_q = fold_initializer_quantize(model)
    div_converted = convert_const_div_to_mul(model)
    pattern_matches = match_fused_patterns(model, patterns) if patterns else []
    model = onnx.shape_inference.infer_shapes(model)
    save_onnx_model(model, path, external_data_threshold=external_data_threshold)
    return {
        **graph_stats(model),
        "removed_identity": ident_removed,
        "collapsed_qdq": qdq_collapsed,
        "unquantized_linear_bias": unwrapped_bias,
        "folded_initializer_q": folded_q,
        "converted_div_to_mul": div_converted,
        "pattern_matches": len(pattern_matches),
    }


__all__ = [
    "PASSIVE_OPS",
    "QUANT_OPS",
    "collapse_redundant_qdq",
    "convert_const_div_to_mul",
    "fold_initializer_quantize",
    "graph_stats",
    "repair_quant_onnx",
    "save_onnx_model",
    "unquantize_fused_linear_bias",
]
