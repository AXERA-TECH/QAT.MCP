"""Section 5 dispatch: pattern boundaries first, then per-operator rule handlers.

Each supported quant operator owns a handler registered in ops/registry.py by
its module under ops/. Operators owned by a pattern, base QDQ nodes, passive,
non-quant-only, and unsupported operators are handled by their own layers.
"""

from __future__ import annotations

from ops.categories import NON_QUANT_OPS, PASSIVE_OPS, UNSUPPORTED_OPS
from ops.registry import get_rule
from patterns import check_pattern_boundaries
from verifier import Verifier


def check_operator_rules(v: Verifier) -> None:
    check_pattern_boundaries(v)
    for index, node in enumerate(v.nodes):
        operation = node.op_type
        if (
            index in v.pattern_nodes
            or operation in {"QuantizeLinear", "DequantizeLinear", "Constant"}
            or operation in PASSIVE_OPS
            or operation in NON_QUANT_OPS
            or operation in UNSUPPORTED_OPS
        ):
            continue
        handler = get_rule(operation)
        if handler is not None:
            handler(v, index, node)
