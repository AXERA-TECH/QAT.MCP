"""Per-operator rule modules.

Every operator type with its own section 5 rule owns a module here named
after the operator (conv.py, add.py, ...). Importing this package discovers
and imports all rule modules so their handlers register into ops.registry,
then validates that every quant operator category is covered.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from .categories import QUANT_ARITHMETIC_OPS, QUANT_SPECIAL_OPS, QUANT_UNARY_OPS
from .registry import RULES

_INFRASTRUCTURE = {"registry", "categories"}


def _discover_rule_modules() -> None:
    package_dir = str(Path(__file__).resolve().parent)
    module_names = sorted(
        info.name for info in pkgutil.iter_modules([package_dir])
    )
    for name in module_names:
        if name in _INFRASTRUCTURE or name.startswith("_"):
            continue
        importlib.import_module(f".{name}", __package__)


def _validate_registry() -> None:
    required = QUANT_UNARY_OPS | QUANT_ARITHMETIC_OPS | QUANT_SPECIAL_OPS
    missing = sorted(required - set(RULES))
    if missing:
        raise SystemExit(
            "ops registry is missing rule handlers for: " + ", ".join(missing)
        )


_discover_rule_modules()
_validate_registry()
