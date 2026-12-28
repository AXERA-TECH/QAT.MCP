"""GroupNormalization operator rule (ax quant spec section 5)."""

from ._shared import check_norm_affine
from .registry import register

register("GroupNormalization")(check_norm_affine)
