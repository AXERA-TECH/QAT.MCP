"""ReduceL2 operator rule (ax quant spec section 5)."""

from ._shared import check_quant_unary
from .registry import register

register("ReduceL2")(check_quant_unary)
