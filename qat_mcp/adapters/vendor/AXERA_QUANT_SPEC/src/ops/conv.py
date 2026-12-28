"""Conv operator rule (ax quant spec section 5)."""

from ._shared import check_conv_like
from .registry import register

register("Conv")(check_conv_like)
