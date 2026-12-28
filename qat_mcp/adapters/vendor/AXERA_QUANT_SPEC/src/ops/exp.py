"""Exp operator rule (ax quant spec section 5)."""

from ._shared import check_quant_unary
from .registry import register

register("Exp")(check_quant_unary)
