"""ScatterND operator rule (ax quant spec section 5)."""

from ._shared import check_scatter
from .registry import register

register("ScatterND")(check_scatter)
