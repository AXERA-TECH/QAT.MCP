"""Fused operator patterns for AXERA QuantONNX graph repair and spec filtering."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FusedPattern:
    id: str
    head_ops: tuple[str, ...]
    inner_ops: tuple[str, ...]
    ignored_rules: tuple[str, ...]
    reason: str


BUILTIN_PATTERNS: dict[str, FusedPattern] = {
    "linear_weight": FusedPattern(
        id="linear_weight",
        head_ops=("MatMul",),
        inner_ops=(),
        ignored_rules=("4", "5", "5.3", "5.10"),
        reason="MatMul(activation, weight_initializer) is a linear layer with per-channel weight",
    ),
    "matmul_add_bias": FusedPattern(
        id="matmul_add_bias",
        head_ops=("MatMul",),
        inner_ops=("Add",),
        ignored_rules=("5", "5.1", "5.3", "3.5"),
        reason="MatMul + Add(bias) is a fused linear operator",
    ),
    "conv_bias": FusedPattern(
        id="conv_bias",
        head_ops=("Conv", "ConvTranspose"),
        inner_ops=("Add",),
        ignored_rules=("5", "5.1"),
        reason="Conv/ConvTranspose + Add(bias) is a fused convolution operator",
    ),
    "norm_affine": FusedPattern(
        id="norm_affine",
        head_ops=("InstanceNormalization", "LayerNormalization"),
        inner_ops=("Mul", "Add"),
        ignored_rules=("5", "5.1", "5.7", "3.5"),
        reason="Normalization + Mul + Add affine is a fused normalization unit",
    ),
}


def _index_graph(model: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[Any]]]:
    graph = model.graph
    inits = {item.name: item for item in graph.initializer}
    producers = {out: node for node in graph.node for out in node.output}
    consumers: dict[str, list[Any]] = {}
    for node in graph.node:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)
    return inits, producers, consumers


CONST_PATH_OPS = {
    "DequantizeLinear",
    "QuantizeLinear",
    "Transpose",
    "Reshape",
    "Slice",
    "Squeeze",
    "Unsqueeze",
    "Expand",
    "Flatten",
    "Identity",
}


def _is_const_source(name: str, inits: dict[str, Any], producers: dict[str, Any]) -> bool:
    seen: set[str] = set()
    current = name
    while current and current not in seen:
        seen.add(current)
        if current in inits:
            return True
        prod = producers.get(current)
        if prod is None:
            return False
        if prod.op_type == "Constant":
            return True
        if prod.op_type in CONST_PATH_OPS and prod.input:
            current = prod.input[0]
            continue
        return False
    return False


def _const_path_nodes(name: str, producers: dict[str, Any]) -> list[str]:
    nodes: list[str] = []
    seen: set[str] = set()
    current = name
    while current and current not in seen:
        seen.add(current)
        prod = producers.get(current)
        if prod is None or prod.op_type == "Constant":
            break
        nodes.append(prod.name)
        if prod.op_type in CONST_PATH_OPS and prod.input:
            current = prod.input[0]
            continue
        break
    return nodes


def _other_input(node: Any, known: str) -> str | None:
    others = [inp for inp in node.input if inp and inp != known]
    return others[0] if len(others) == 1 else None


def _match_linear_weight(
    node: Any, inits: dict[str, Any], producers: dict[str, Any]
) -> list[str] | None:
    if node.op_type != "MatMul" or len(node.input) < 2:
        return None
    if not _is_const_source(node.input[1], inits, producers):
        return None
    return [node.name, *_const_path_nodes(node.input[1], producers)]


def _match_bias_add(
    head: Any,
    inits: dict[str, Any],
    producers: dict[str, Any],
    consumers: dict[str, list[Any]],
) -> Any | None:
    if not head.output:
        return None
    out = head.output[0]
    cons = consumers.get(out, [])
    if len(cons) != 1 or cons[0].op_type != "Add":
        return None
    add_node = cons[0]
    other = _other_input(add_node, out)
    if other is None or not _is_const_source(other, inits, producers):
        return None
    return add_node


def _match_norm_affine(
    head: Any,
    inits: dict[str, Any],
    producers: dict[str, Any],
    consumers: dict[str, list[Any]],
) -> tuple[Any, Any] | None:
    if not head.output:
        return None
    cons1 = consumers.get(head.output[0], [])
    if len(cons1) != 1 or cons1[0].op_type != "Mul":
        return None
    mul_node = cons1[0]
    mul_other = _other_input(mul_node, head.output[0])
    if mul_other is None or not _is_const_source(mul_other, inits, producers):
        return None
    cons2 = consumers.get(mul_node.output[0], [])
    if len(cons2) != 1 or cons2[0].op_type != "Add":
        return None
    add_node = cons2[0]
    add_other = _other_input(add_node, mul_node.output[0])
    if add_other is None or not _is_const_source(add_other, inits, producers):
        return None
    return mul_node, add_node


def match_fused_patterns(
    model: Any, enabled: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    """Return strict structural matches for enabled fused patterns."""
    active = list(BUILTIN_PATTERNS) if enabled is None else [p for p in enabled if p in BUILTIN_PATTERNS]
    inits, producers, consumers = _index_graph(model)
    matches: list[dict[str, Any]] = []
    for node in model.graph.node:
        for pattern_id in active:
            pattern = BUILTIN_PATTERNS[pattern_id]
            if node.op_type not in pattern.head_ops:
                continue
            matched_nodes: list[str] | None = None
            if pattern_id == "linear_weight":
                matched_nodes = _match_linear_weight(node, inits, producers)
            elif pattern_id in {"matmul_add_bias", "conv_bias"}:
                add_node = _match_bias_add(node, inits, producers, consumers)
                if add_node is not None:
                    matched_nodes = [node.name, add_node.name]
            elif pattern_id == "norm_affine":
                affine = _match_norm_affine(node, inits, producers, consumers)
                if affine is not None:
                    matched_nodes = [node.name, affine[0].name, affine[1].name]
            if matched_nodes:
                matches.append(
                    {
                        "pattern": pattern.id,
                        "nodes": matched_nodes,
                        "ignored_rules": list(pattern.ignored_rules),
                        "reason": pattern.reason,
                    }
                )
    return matches


def _rule_matches(rule: str, ignored: set[str]) -> bool:
    cleaned = rule.strip()
    if cleaned in ignored:
        return True
    if cleaned.lower().startswith("rule "):
        cleaned = cleaned[5:].strip()
    return cleaned in ignored


def _location_matches(location: str, names: Iterable[str]) -> bool:
    for name in names:
        if not name:
            continue
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", location):
            return True
    return False


def filter_violations(
    violations: list[dict[str, Any]],
    matches: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter verifier violations covered by matched fused patterns."""
    remaining: list[dict[str, Any]] = []
    suppressed_by_match: dict[int, set[str]] = {}
    for item in violations:
        location = str(item.get("location") or "")
        rule = str(item.get("rule") or "")
        matched_idx = None
        for idx, match in enumerate(matches):
            if _location_matches(location, match["nodes"]) and _rule_matches(
                rule, set(match["ignored_rules"])
            ):
                matched_idx = idx
                break
        if matched_idx is not None:
            suppressed_by_match.setdefault(matched_idx, set()).add(rule)
        else:
            remaining.append(item)
    exceptions = [
        matches[idx] | {"suppressed_rules": sorted(rules)}
        for idx, rules in sorted(suppressed_by_match.items())
    ]
    return remaining, exceptions
