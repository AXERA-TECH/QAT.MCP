"""BatchNormalization operator rule (ax quant spec section 5)."""

from ._shared import check_batch_normalization
from .registry import register

register("BatchNormalization")(check_batch_normalization)
