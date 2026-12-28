"""Min operator rule (ax quant spec section 5)."""

from ._shared import check_arithmetic
from .registry import register

register("Min")(check_arithmetic)
