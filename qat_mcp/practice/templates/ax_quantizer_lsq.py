"""Reference AXQuantizer with optional PyTorch PT2E LSQ (_LearnableFakeQuantize).

Place this module alongside ``QAT.axera/utils/ax_quantizer_utils.py`` (or add
``QAT.axera`` to ``PYTHONPATH``) when adapting a project for learnable-step-size
QAT (LSQ).  See ``lsq_conv_example.py`` in this directory for a minimal,
self-contained single-Conv2d end-to-end example.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, ClassVar

import torch
from torch.ao.quantization import (
    _DerivedObserverOrFakeQuantize,
    disable_observer,
    enable_fake_quant,
)
from torch.ao.quantization._learnable_fake_quantize import _LearnableFakeQuantize
from torch.ao.quantization.fake_quantize import (
    FakeQuantize,
    FusedMovingAvgObsFakeQuantize,
)
from torch.ao.quantization.observer import (
    HistogramObserver,
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
    PerChannelMinMaxObserver,
    PlaceholderObserver,
)
from torch.ao.quantization.quantizer import QuantizationSpec, Quantizer
from utils.ax_quantizer_utils import (  # type: ignore[import-not-found]
    OP_TO_ANNOTATOR,
    QuantizationConfig,
    _convert_scalars_to_attrs,
    annotate_bias,
    propagate_annotation,
)

__all__ = [
    "AXQuantizer",
    "clamp_lsq_scales",
    "copy_ptq_qparams_to_lsq",
    "disable_lsq_param_learning",
    "enable_lsq_param_learning",
    "freeze_activation_qparams",
    "get_quantization_config",
    "load_config",
    "split_lsq_optimizer_param_groups",
    "symmetrize_signed_activation_quantizers",
]

DEFAULT_ACT_EPS_8BIT = 2**-12
DEFAULT_ACT_EPS_16BIT = 2**-23
DEFAULT_WEIGHT_EPS = 2**-12

_DTYPE_MAP = {
    "U4": torch.uint8,
    "S4": torch.int8,
    "U8": torch.uint8,
    "S8": torch.int8,
    "U16": torch.uint16,
    "S16": torch.int16,
}


@dataclasses.dataclass
class DtypeConf:
    dtype: torch.dtype | None = None
    qmin: int | None = None
    qmax: int | None = None


@dataclasses.dataclass
class QuantConf:
    input_dtype: DtypeConf | None = None
    weight_dtype: DtypeConf | None = None
    output_dtype: DtypeConf | None = None


@dataclasses.dataclass
class QuantizerRegionalConf:
    module_names: list[str] | None = None
    module_type: str | None = None
    module_config: QuantizationConfig | None = None


def _default_act_eps(dconf: DtypeConf | None) -> float:
    if dconf is not None and dconf.dtype in (torch.uint16, torch.int16):
        return DEFAULT_ACT_EPS_16BIT
    return DEFAULT_ACT_EPS_8BIT


def get_quantization_config(
    is_symmetric: bool = False,
    is_qat: bool = True,
    is_dynamic: bool = False,
    quant_config: QuantConf | None = None,
    use_lsq: bool = True,
    *,
    activation_eps: float | None = None,
    weight_eps: float = DEFAULT_WEIGHT_EPS,
) -> QuantizationConfig:
    """Build AXERA QuantizationConfig with optional _LearnableFakeQuantize."""
    assert quant_config is not None
    act_qscheme = torch.per_tensor_symmetric if is_symmetric else torch.per_tensor_affine
    act_extra: dict[str, Any] = {}

    if is_qat:
        if is_dynamic:
            act_ctr: Any = FakeQuantize
            act_extra["observer"] = MovingAverageMinMaxObserver.with_args(averaging_constant=1)
        elif use_lsq:
            act_ctr = _LearnableFakeQuantize
            act_extra["observer"] = HistogramObserver
        else:
            act_ctr = FusedMovingAvgObsFakeQuantize
    else:
        if is_dynamic:
            act_ctr = PlaceholderObserver
        else:
            act_ctr = FakeQuantize
            act_extra["observer"] = HistogramObserver

    def _act_spec(dconf: DtypeConf | None) -> QuantizationSpec | None:
        if dconf is None:
            return None
        eps = _default_act_eps(dconf) if activation_eps is None else activation_eps
        return QuantizationSpec(
            dtype=dconf.dtype,
            quant_min=dconf.qmin,
            quant_max=dconf.qmax,
            qscheme=act_qscheme,
            is_dynamic=is_dynamic,
            observer_or_fake_quant_ctr=act_ctr.with_args(eps=eps, **act_extra),
        )

    input_qspec = _act_spec(quant_config.input_dtype)
    output_qspec = None if is_dynamic else _act_spec(quant_config.output_dtype)

    # Conv / Linear weights: per-channel symmetric on ch_axis=0
    weight_extra: dict[str, Any] = {"eps": weight_eps}
    if is_qat and use_lsq:
        weight_ctr: Any = _LearnableFakeQuantize
        weight_extra["observer"] = PerChannelMinMaxObserver
    elif is_qat:
        weight_ctr = FusedMovingAvgObsFakeQuantize
        weight_extra["observer"] = MovingAveragePerChannelMinMaxObserver
    else:
        weight_ctr = FakeQuantize
        weight_extra["observer"] = PerChannelMinMaxObserver

    weight_qspec = (
        QuantizationSpec(
            dtype=quant_config.weight_dtype.dtype,
            quant_min=quant_config.weight_dtype.qmin,
            quant_max=quant_config.weight_dtype.qmax,
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
            is_dynamic=False,
            observer_or_fake_quant_ctr=weight_ctr.with_args(**weight_extra),
        )
        if quant_config.weight_dtype is not None
        else None
    )

    # ConvTranspose weights: ch_axis=1 for observer; aligned with LSQ / EMA / PTQ
    trans_extra: dict[str, Any] = {"eps": weight_eps}
    if is_qat and use_lsq:
        trans_ctr: Any = _LearnableFakeQuantize
        trans_extra["observer"] = PerChannelMinMaxObserver.with_args(ch_axis=1)
    elif is_qat:
        trans_ctr = FusedMovingAvgObsFakeQuantize
        trans_extra["observer"] = MovingAveragePerChannelMinMaxObserver.with_args(ch_axis=1)
    else:
        trans_ctr = FakeQuantize
        trans_extra["observer"] = PerChannelMinMaxObserver.with_args(ch_axis=1)

    weight_trans_qspec = (
        QuantizationSpec(
            dtype=quant_config.weight_dtype.dtype,
            quant_min=quant_config.weight_dtype.qmin,
            quant_max=quant_config.weight_dtype.qmax,
            qscheme=torch.per_channel_symmetric,
            ch_axis=1,
            is_dynamic=False,
            observer_or_fake_quant_ctr=trans_ctr.with_args(**trans_extra),
        )
        if quant_config.weight_dtype is not None
        else None
    )

    return QuantizationConfig(
        input_qspec,
        output_qspec,
        weight_qspec,
        weight_trans_qspec,
        None,
        is_qat,
    )


def get_config(config: dict[str, Any]) -> tuple[bool, QuantConf]:
    is_symmetric = bool(config["is_symmetric"])
    if config["input"]["dtype"] == "FP32":
        return is_symmetric, QuantConf()

    input_dtype = DtypeConf(
        dtype=_DTYPE_MAP[config["input"]["dtype"]],
        qmin=config["input"]["qmin"],
        qmax=config["input"]["qmax"],
    )
    weight_dtype = (
        DtypeConf(
            dtype=_DTYPE_MAP[config["weight"]["dtype"]],
            qmin=config["weight"]["qmin"],
            qmax=config["weight"]["qmax"],
        )
        if "weight" in config
        else None
    )
    return is_symmetric, QuantConf(
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        output_dtype=input_dtype,
    )


def load_global_config(
    global_config: dict[str, Any],
    *,
    is_qat: bool = True,
    use_lsq: bool = True,
    activation_eps: float | None = None,
    weight_eps: float = DEFAULT_WEIGHT_EPS,
) -> QuantizationConfig:
    is_symmetric, quant_config = get_config(global_config)
    return get_quantization_config(
        is_symmetric=is_symmetric,
        is_qat=is_qat,
        quant_config=quant_config,
        use_lsq=use_lsq,
        activation_eps=activation_eps,
        weight_eps=weight_eps,
    )


def load_regional_config(
    regional_config: dict[str, Any],
    *,
    is_qat: bool = True,
    use_lsq: bool = True,
    activation_eps: float | None = None,
    weight_eps: float = DEFAULT_WEIGHT_EPS,
) -> QuantizerRegionalConf:
    is_symmetric, quant_config = get_config(regional_config["module_config"])
    module_config = get_quantization_config(
        is_symmetric=is_symmetric,
        is_qat=is_qat,
        quant_config=quant_config,
        use_lsq=use_lsq,
        activation_eps=activation_eps,
        weight_eps=weight_eps,
    )
    return QuantizerRegionalConf(
        module_names=regional_config.get("module_names"),
        module_type=regional_config["module_type"],
        module_config=module_config,
    )


def load_config(
    config_file: str,
    *,
    is_qat: bool = True,
    use_lsq: bool = True,
    activation_eps: float | None = None,
    weight_eps: float = DEFAULT_WEIGHT_EPS,
) -> tuple[QuantizationConfig, list[QuantizerRegionalConf]]:
    with open(config_file, encoding="utf-8") as handle:
        config = json.load(handle)
    global_qconfig = load_global_config(
        config["global_config"],
        is_qat=is_qat,
        use_lsq=use_lsq,
        activation_eps=activation_eps,
        weight_eps=weight_eps,
    )
    regional_qconfigs = [
        load_regional_config(
            item,
            is_qat=is_qat,
            use_lsq=use_lsq,
            activation_eps=activation_eps,
            weight_eps=weight_eps,
        )
        for item in config.get("regional_configs", [])
    ]
    return global_qconfig, regional_qconfigs


def _qparams_from_range(
    lo: float,
    hi: float,
    qmin: int,
    qmax: int,
    *,
    is_symmetric: bool,
    eps: float,
) -> tuple[float, float]:
    if is_symmetric:
        extent = max(abs(lo), abs(hi))
        denom = max(abs(qmax), 1)
        scale = max(extent / denom, eps)
        return scale, 0.0
    span = max(hi - lo, 0.0)
    scale = max(span / max(qmax - qmin, 1), eps)
    zp = float(round(qmin - lo / scale))
    zp = max(float(qmin), min(float(qmax), zp))
    return scale, zp


def copy_ptq_qparams_to_lsq(
    ptq_model: torch.fx.GraphModule,
    lsq_model: torch.fx.GraphModule,
    *,
    activation_range_margin: float = 1.0,
    use_raw_minmax_for_activation: bool = False,
    symmetrize_signed_activation: bool = False,
) -> None:
    """Initialize LSQ _LearnableFakeQuantize modules from a calibrated PTQ graph.

    For W8A16 models with heavy-tailed activations, setting
    ``use_raw_minmax_for_activation=True`` and ``activation_range_margin=1.5..2.0``
    avoids HistogramObserver tail truncation; setting
    ``symmetrize_signed_activation=True`` enforces ``zero_point=0`` on signed
    activations (e.g., S16 attention MatMul inputs).
    """
    ptq_nodes = list(ptq_model.graph.nodes)
    lsq_nodes = list(lsq_model.graph.nodes)
    if len(ptq_nodes) != len(lsq_nodes):
        raise ValueError("PTQ and LSQ graphs must have identical node structure.")

    for node_ptq, node_lsq in zip(ptq_nodes, lsq_nodes, strict=True):
        if node_ptq.op != "call_module" or not str(node_ptq.target).startswith(
            "activation_post_process"
        ):
            continue
        if node_ptq.target != node_lsq.target:
            raise ValueError(f"Mismatched observer node: {node_ptq.target} vs {node_lsq.target}")

        mod_ptq = ptq_model.get_submodule(str(node_ptq.target))
        mod_lsq = lsq_model.get_submodule(str(node_lsq.target))
        scale, zero_point = mod_ptq.calculate_qparams()
        is_scalar_act = (
            scale.numel() == 1 and not isinstance(mod_ptq, _DerivedObserverOrFakeQuantize)
        )

        with torch.no_grad():
            if not isinstance(mod_ptq, _DerivedObserverOrFakeQuantize):
                obs_ptq = mod_ptq.activation_post_process
                obs_lsq = mod_lsq.activation_post_process
                if use_raw_minmax_for_activation and is_scalar_act:
                    min_val, max_val = obs_ptq.min_val.clone(), obs_ptq.max_val.clone()
                elif isinstance(obs_ptq, HistogramObserver):
                    min_val, max_val = obs_ptq._non_linear_param_search()
                else:
                    min_val, max_val = obs_ptq.min_val, obs_ptq.max_val

                if is_scalar_act and (
                    use_raw_minmax_for_activation
                    or activation_range_margin != 1.0
                    or symmetrize_signed_activation
                ):
                    lo = float(min_val.item())
                    hi = float(max_val.item())
                    qmin = int(getattr(mod_lsq, "quant_min", 0))
                    qmax = int(getattr(mod_lsq, "quant_max", 255))
                    qscheme = getattr(obs_lsq, "qscheme", torch.per_tensor_affine)
                    is_sym = qscheme == torch.per_tensor_symmetric or (
                        symmetrize_signed_activation and qmin < 0
                    )
                    eps = float(getattr(mod_lsq, "eps", DEFAULT_ACT_EPS_16BIT))
                    if activation_range_margin != 1.0:
                        if is_sym:
                            extent = max(abs(lo), abs(hi)) * activation_range_margin
                            lo, hi = -extent, extent
                        else:
                            center = 0.5 * (lo + hi)
                            half = 0.5 * (hi - lo) * activation_range_margin
                            new_lo = center - half
                            new_hi = center + half
                            if lo >= 0.0:
                                new_lo = max(0.0, new_lo)
                            lo, hi = new_lo, new_hi
                    s_val, zp_val = _qparams_from_range(
                        lo, hi, qmin, qmax, is_symmetric=is_sym, eps=eps
                    )
                    scale = torch.tensor([s_val], dtype=scale.dtype, device=scale.device)
                    zero_point = torch.tensor(
                        [zp_val], dtype=zero_point.dtype, device=zero_point.device
                    )
                    min_val = torch.tensor(lo, dtype=min_val.dtype, device=min_val.device)
                    max_val = torch.tensor(hi, dtype=max_val.dtype, device=max_val.device)

                if obs_lsq.min_val.shape != min_val.shape:
                    obs_lsq.min_val.resize_(min_val.shape)
                if obs_lsq.max_val.shape != max_val.shape:
                    obs_lsq.max_val.resize_(max_val.shape)
                obs_lsq.min_val.copy_(min_val)
                obs_lsq.max_val.copy_(max_val)

            target_scale = scale.to(mod_lsq.scale.device, dtype=mod_lsq.scale.dtype)
            if mod_lsq.scale.shape != target_scale.shape:
                mod_lsq.scale = torch.nn.Parameter(
                    target_scale.clone(),
                    requires_grad=mod_lsq.scale.requires_grad,
                )
            else:
                mod_lsq.scale.copy_(target_scale)

            target_zp = zero_point.to(mod_lsq.zero_point.device, dtype=mod_lsq.zero_point.dtype)
            if mod_lsq.zero_point.shape != target_zp.shape:
                if isinstance(mod_lsq.zero_point, torch.nn.Parameter):
                    mod_lsq.zero_point = torch.nn.Parameter(
                        target_zp.clone(),
                        requires_grad=mod_lsq.zero_point.requires_grad,
                    )
                else:
                    mod_lsq.zero_point.resize_(target_zp.shape)
                    mod_lsq.zero_point.copy_(target_zp)
            else:
                mod_lsq.zero_point.copy_(target_zp)

    for node_lsq in lsq_nodes:
        if node_lsq.op == "call_module" and str(node_lsq.target).startswith(
            "activation_post_process"
        ):
            mod_lsq = lsq_model.get_submodule(str(node_lsq.target))
            if isinstance(mod_lsq, _DerivedObserverOrFakeQuantize):
                mod_lsq.calculate_qparams()


def freeze_activation_qparams(model: torch.nn.Module) -> int:
    """Freeze scalar per-tensor activation LSQ qparams while keeping weight scales learnable.

    Recommended for W8A16 QAT where 16-bit activation scales (~1e-5..1e-3) can
    drift or turn negative under fixed absolute optimizer step sizes.
    """
    frozen = 0
    for mod in model.modules():
        if isinstance(mod, _LearnableFakeQuantize) and mod.scale.numel() == 1:
            mod.scale.requires_grad_(False)
            if isinstance(mod.zero_point, torch.nn.Parameter):
                mod.zero_point.requires_grad_(False)
            frozen += 1
    return frozen


def symmetrize_signed_activation_quantizers(
    model: torch.nn.Module,
    *,
    only_symmetric_qscheme: bool = True,
) -> int:
    """Force zero_point=0 on symmetric signed scalar activation quantizers before export.

    AXERA_QUANT_SPEC requires S16 activations and MatMul/GridSample signed inputs
    (S8/S16) to be symmetric (zero_point == 0), while general S8 activations may
    be asymmetric. When ``only_symmetric_qscheme=True`` (default), this helper
    symmetrizes S16 quantizers (|qmax| > 128) and any signed quantizer configured
    with ``per_tensor_symmetric``, without altering intentionally asymmetric S8.
    """
    fixed = 0
    for mod in model.modules():
        if not isinstance(mod, (_LearnableFakeQuantize, FakeQuantize)):
            continue
        if mod.scale.numel() != 1:
            continue
        qmin = int(getattr(mod, "quant_min", 0))
        qmax = int(getattr(mod, "quant_max", 255))
        if qmin >= 0:
            continue
        obs = getattr(mod, "activation_post_process", None)
        qscheme = getattr(obs, "qscheme", getattr(mod, "qscheme", None))
        is_s16 = abs(qmax) > 128 or abs(qmin) > 128
        if only_symmetric_qscheme and not is_s16 and qscheme != torch.per_tensor_symmetric:
            continue
        zp_val = float(mod.zero_point.detach().reshape(-1)[0].item())
        if zp_val == 0.0:
            continue
        with torch.no_grad():
            s_val = abs(float(mod.scale.detach().reshape(-1)[0].item()))
            lo = (qmin - zp_val) * s_val
            hi = (qmax - zp_val) * s_val
            extent = max(abs(lo), abs(hi))
            eps = float(getattr(mod, "eps", DEFAULT_ACT_EPS_16BIT if is_s16 else DEFAULT_ACT_EPS_8BIT))
            new_scale = max(extent / max(abs(qmax), 1), eps)
            mod.scale.fill_(new_scale)
            mod.zero_point.zero_()
            fixed += 1
    return fixed


def clamp_lsq_scales(
    model: torch.nn.Module,
    initial_scales: dict[str, torch.Tensor] | None = None,
    *,
    floor_ratio: float = 0.8,
    min_scale: float = DEFAULT_ACT_EPS_16BIT,
) -> int:
    """Clamp _LearnableFakeQuantize scales to remain positive and above floor."""
    clamped = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not isinstance(mod, _LearnableFakeQuantize):
                continue
            floor = torch.full_like(mod.scale, min_scale)
            if initial_scales and name in initial_scales:
                ref = initial_scales[name].to(mod.scale.device, dtype=mod.scale.dtype).abs()
                floor = torch.maximum(floor, ref * floor_ratio)
            below = mod.scale < floor
            if bool(below.any()):
                mod.scale.copy_(torch.maximum(mod.scale, floor))
                clamped += 1
    return clamped


def enable_lsq_param_learning(
    model: torch.nn.Module,
    *,
    freeze_activation: bool = False,
) -> None:
    """Enable learnable scale gradients and freeze observer statistics."""

    def _enable(mod: torch.nn.Module) -> None:
        if isinstance(mod, _LearnableFakeQuantize):
            mod.enable_param_learning()

    model.apply(_enable)
    model.apply(enable_fake_quant)
    model.apply(disable_observer)
    if freeze_activation:
        freeze_activation_qparams(model)


def disable_lsq_param_learning(model: torch.nn.Module) -> None:
    """Disable learnable scale updates (e.g., before final export)."""

    def _disable(mod: torch.nn.Module) -> None:
        if isinstance(mod, _LearnableFakeQuantize):
            mod.toggle_qparam_learning(False)

    model.apply(_disable)
    model.apply(disable_observer)


def split_lsq_optimizer_param_groups(
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float = 0.0,
    scale_lr_ratio: float = 0.1,
    freeze_activation: bool = False,
    activation_scale_lr_ratio: float | None = None,
) -> list[dict[str, Any]]:
    """Separate LSQ scale parameters into zero-weight-decay, low-lr groups.

    When ``freeze_activation=True``, scalar per-tensor activation scales are
    frozen and only per-channel weight scales are placed in the LSQ group.
    When ``activation_scale_lr_ratio`` is set, scalar activation scales get
    their own parameter group distinct from weight scales.
    """
    if freeze_activation:
        freeze_activation_qparams(model)

    weight_lsq_params: list[torch.nn.Parameter] = []
    act_lsq_params: list[torch.nn.Parameter] = []
    lsq_param_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, _LearnableFakeQuantize):
            is_scalar_act = mod.scale.numel() == 1
            for param in mod.parameters():
                if param.requires_grad and id(param) not in lsq_param_ids:
                    if is_scalar_act and activation_scale_lr_ratio is not None:
                        act_lsq_params.append(param)
                    else:
                        weight_lsq_params.append(param)
                    lsq_param_ids.add(id(param))

    regular_params = [
        param
        for param in model.parameters()
        if param.requires_grad and id(param) not in lsq_param_ids
    ]
    groups: list[dict[str, Any]] = [
        {"params": regular_params, "lr": lr, "weight_decay": weight_decay},
    ]
    if weight_lsq_params:
        groups.append(
            {
                "params": weight_lsq_params,
                "lr": lr * scale_lr_ratio,
                "weight_decay": 0.0,
            }
        )
    if act_lsq_params and activation_scale_lr_ratio is not None:
        groups.append(
            {
                "params": act_lsq_params,
                "lr": lr * activation_scale_lr_ratio,
                "weight_decay": 0.0,
            }
        )
    return groups


class AXQuantizer(Quantizer):
    OPS: ClassVar[list[str]] = [
        "add",
        "avgpool2d",
        "concat",
        "conv",
        "convtranspose",
        "layernorm",
        "linear",
        "matmul",
        "mul",
        "gelu",
        "glu",
        "gridsample",
        "groupnorm",
        "silu",
        "softmax",
        "split",
        "sigmoid",
        "leaky_relu",
    ]

    def __init__(
        self,
        annotate_bias: bool = True,
        *,
        is_qat: bool = True,
        use_lsq: bool = True,
        signed_op_dtype: str = "S16",
    ) -> None:
        super().__init__()
        if signed_op_dtype not in ("S8", "S16"):
            raise ValueError("signed_op_dtype must be 'S8' or 'S16' per AXERA_QUANT_SPEC §5.3/§5.4")
        self._annotate_bias = annotate_bias
        self._is_qat = is_qat
        self._use_lsq = use_lsq
        self._signed_op_dtype = signed_op_dtype
        self.global_config: QuantizationConfig | None = None
        self.regional_configs: list[QuantizerRegionalConf] = []
        self.init_regional()

    def init_regional(self) -> AXQuantizer:
        # AXERA_QUANT_SPEC §5.3/§5.4: MatMul and GridSample inputs require symmetric S8 or S16.
        qmin, qmax = (-127, 127) if self._signed_op_dtype == "S8" else (-32767, 32767)
        for op_type in ("matmul", "gridsample"):
            self.regional_configs.append(
                load_regional_config(
                    {
                        "module_names": None,
                        "module_type": op_type,
                        "module_config": {
                            "is_symmetric": True,
                            "input": {
                                "dtype": self._signed_op_dtype,
                                "qmin": qmin,
                                "qmax": qmax,
                            },
                        },
                    },
                    is_qat=self._is_qat,
                    use_lsq=self._use_lsq,
                )
            )
        return self

    def set_global(self, global_config: QuantizationConfig) -> AXQuantizer:
        self.global_config = global_config
        return self

    def set_regional(self, regional_configs: list[QuantizerRegionalConf]) -> AXQuantizer:
        self.regional_configs.extend(regional_configs)
        return self

    def transform_for_annotation(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        return _convert_scalars_to_attrs(model)

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        assert self.global_config is not None
        for op in self.OPS:
            OP_TO_ANNOTATOR[op](model, self.global_config, is_global=True)
        propagate_annotation(model, self.global_config)

        for regional_config in self.regional_configs:
            module_type = regional_config.module_type
            if module_type not in self.OPS:
                continue
            OP_TO_ANNOTATOR[module_type](
                model,
                regional_config.module_config,
                regional_config.module_names,
                is_global=False,
            )

        if self._annotate_bias:
            annotate_bias(model)
        return model

    def validate(self, model: torch.fx.GraphModule) -> None:
        pass
