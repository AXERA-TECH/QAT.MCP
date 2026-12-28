"""Rule handler registry for per-operator checks (section 5).

Each module under ops/ registers the handler for its operator type via the
`register` decorator; operator_rules.py dispatches through `get_rule`.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import onnx

from verifier import Verifier

RuleHandler = Callable[[Verifier, int, onnx.NodeProto], None]

RULES: Dict[str, RuleHandler] = {}


def register(*op_types: str) -> Callable[[RuleHandler], RuleHandler]:
    def decorator(handler: RuleHandler) -> RuleHandler:
        for op_type in op_types:
            RULES[op_type] = handler
        return handler

    return decorator


def get_rule(op_type: str) -> Optional[RuleHandler]:
    return RULES.get(op_type)
