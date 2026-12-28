"""Minimal self-contained single-Conv2d PTQ -> LSQ QAT -> convert_pt2e example.

Demonstrates the exact PyTorch PT2E lifecycle required for learnable-step-size
quantization (LSQ) with ``_LearnableFakeQuantize``:
1. Calibrate a PTQ graph (``is_qat=False``) with Histogram / PerChannel observers.
2. Copy calibrated ``scale`` / ``zero_point`` / ``min_val`` / ``max_val`` into the
   LSQ graph (``is_qat=True``).
3. Call ``enable_param_learning()`` + ``enable_fake_quant`` + ``disable_observer``
   so observer statistics do not overwrite learned scales.
4. Separate ``_LearnableFakeQuantize`` parameters into an optimizer group with
   ``weight_decay=0.0`` and a smaller learning rate (``scale_lr_ratio * lr``).
5. Export via ``disable_observer`` + ``convert_pt2e(...)`` into standard Q/DQ ops.

In real AXERA projects, replace ``SingleConvLSQQuantizer`` with
``ax_quantizer_lsq.AXQuantizer`` (with ``QAT.axera`` on ``PYTHONPATH``).
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.ao.quantization import (
    _DerivedObserverOrFakeQuantize,
    allow_exported_model_train_eval,
    disable_observer,
    enable_fake_quant,
    enable_observer,
    move_exported_model_to_eval,
)
from torch.ao.quantization._learnable_fake_quantize import _LearnableFakeQuantize
from torch.ao.quantization.fake_quantize import FakeQuantize
from torch.ao.quantization.observer import HistogramObserver, PerChannelMinMaxObserver
from torch.ao.quantization.quantize_pt2e import convert_pt2e, prepare_qat_pt2e
from torch.ao.quantization.quantizer import QuantizationAnnotation, QuantizationSpec, Quantizer


class SingleConvNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv(x))


class SingleConvLSQQuantizer(Quantizer):
    """Minimal PT2E Quantizer for Conv2d demonstrating PTQ vs LSQ specs."""

    def __init__(self, *, is_qat: bool) -> None:
        super().__init__()
        self.is_qat = is_qat

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        act_ctr: Any = _LearnableFakeQuantize if self.is_qat else FakeQuantize
        w_ctr: Any = _LearnableFakeQuantize if self.is_qat else FakeQuantize

        act_spec = QuantizationSpec(
            dtype=torch.uint8,
            quant_min=0,
            quant_max=255,
            qscheme=torch.per_tensor_affine,
            observer_or_fake_quant_ctr=act_ctr.with_args(
                observer=HistogramObserver,
                eps=2**-12,
            ),
        )
        weight_spec = QuantizationSpec(
            dtype=torch.int8,
            quant_min=-128,
            quant_max=127,
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
            observer_or_fake_quant_ctr=w_ctr.with_args(
                observer=PerChannelMinMaxObserver,
                eps=2**-12,
            ),
        )

        for node in model.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.conv2d.default:
                x_node = node.args[0]
                w_node = node.args[1]
                node.meta["quantization_annotation"] = QuantizationAnnotation(
                    input_qspec_map={x_node: act_spec, w_node: weight_spec},
                    output_qspec=act_spec,
                    _annotated=True,
                )
        return model

    def validate(self, model: torch.fx.GraphModule) -> None:
        pass


def copy_ptq_qparams_to_lsq(
    ptq_model: torch.fx.GraphModule,
    lsq_model: torch.fx.GraphModule,
) -> None:
    for node_ptq, node_lsq in zip(ptq_model.graph.nodes, lsq_model.graph.nodes, strict=True):
        if node_ptq.op != "call_module" or not str(node_ptq.target).startswith(
            "activation_post_process"
        ):
            continue
        mod_ptq = ptq_model.get_submodule(str(node_ptq.target))
        mod_lsq = lsq_model.get_submodule(str(node_lsq.target))
        scale, zero_point = mod_ptq.calculate_qparams()
        with torch.no_grad():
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

            if not isinstance(mod_ptq, _DerivedObserverOrFakeQuantize):
                obs_ptq = mod_ptq.activation_post_process
                obs_lsq = mod_lsq.activation_post_process
                min_val, max_val = obs_ptq.min_val, obs_ptq.max_val
                if isinstance(obs_ptq, HistogramObserver):
                    min_val, max_val = obs_ptq._non_linear_param_search()
                if obs_lsq.min_val.shape != min_val.shape:
                    obs_lsq.min_val.resize_(min_val.shape)
                if obs_lsq.max_val.shape != max_val.shape:
                    obs_lsq.max_val.resize_(max_val.shape)
                obs_lsq.min_val.copy_(min_val)
                obs_lsq.max_val.copy_(max_val)


def freeze_activation_qparams(model: torch.nn.Module) -> int:
    frozen = 0
    for mod in model.modules():
        if isinstance(mod, _LearnableFakeQuantize) and mod.scale.numel() == 1:
            mod.scale.requires_grad_(False)
            if isinstance(mod.zero_point, torch.nn.Parameter):
                mod.zero_point.requires_grad_(False)
            frozen += 1
    return frozen


def enable_lsq_param_learning(model: torch.nn.Module, *, freeze_activation: bool = False) -> None:
    def _enable(mod: torch.nn.Module) -> None:
        if isinstance(mod, _LearnableFakeQuantize):
            mod.enable_param_learning()

    model.apply(_enable)
    model.apply(enable_fake_quant)
    model.apply(disable_observer)
    if freeze_activation:
        freeze_activation_qparams(model)


def split_lsq_optimizer_param_groups(
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float = 1e-4,
    scale_lr_ratio: float = 0.1,
    freeze_activation: bool = False,
) -> list[dict[str, Any]]:
    if freeze_activation:
        freeze_activation_qparams(model)
    lsq_params: list[torch.nn.Parameter] = []
    lsq_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, _LearnableFakeQuantize):
            for param in mod.parameters():
                if param.requires_grad and id(param) not in lsq_ids:
                    lsq_params.append(param)
                    lsq_ids.add(id(param))

    regular_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in lsq_ids
    ]
    groups: list[dict[str, Any]] = [
        {"params": regular_params, "lr": lr, "weight_decay": weight_decay},
    ]
    if lsq_params:
        groups.append({"params": lsq_params, "lr": lr * scale_lr_ratio, "weight_decay": 0.0})
    return groups


def run_single_conv_lsq_demo(
    steps: int = 3,
    *,
    freeze_activation: bool = False,
) -> dict[str, Any]:
    """Run PTQ calibration -> LSQ training -> convert_pt2e on a single Conv2d."""
    torch.manual_seed(0)
    float_model = SingleConvNet().eval()
    example_input = torch.randn(2, 3, 16, 16)

    # 1. Calibrate PTQ model
    ep_ptq = torch.export.export_for_training(copy.deepcopy(float_model), (example_input,))
    ptq_model = prepare_qat_pt2e(ep_ptq.module(), SingleConvLSQQuantizer(is_qat=False))
    move_exported_model_to_eval(ptq_model)
    allow_exported_model_train_eval(ptq_model)
    ptq_model.apply(enable_observer)
    with torch.no_grad():
        for _ in range(3):
            ptq_model(torch.randn(2, 3, 16, 16))

    # 2. Prepare LSQ model & copy PTQ qparams
    ep_lsq = torch.export.export_for_training(copy.deepcopy(float_model), (example_input,))
    lsq_model = prepare_qat_pt2e(ep_lsq.module(), SingleConvLSQQuantizer(is_qat=True))
    move_exported_model_to_eval(lsq_model)
    allow_exported_model_train_eval(lsq_model)
    copy_ptq_qparams_to_lsq(ptq_model, lsq_model)

    # 3. Enable learnable scales (and freeze observers; optionally freeze scalar activations)
    enable_lsq_param_learning(lsq_model, freeze_activation=freeze_activation)
    lsq_model.train()

    # 4. Separate LSQ scale parameters from weight_decay
    param_groups = split_lsq_optimizer_param_groups(
        lsq_model,
        lr=1e-2,
        weight_decay=1e-4,
        scale_lr_ratio=0.1,
        freeze_activation=freeze_activation,
    )
    optimizer = torch.optim.AdamW(param_groups)

    initial_scales = [
        mod.scale.detach().clone()
        for mod in lsq_model.modules()
        if isinstance(mod, _LearnableFakeQuantize)
    ]

    for _ in range(steps):
        optimizer.zero_grad()
        x = torch.randn(2, 3, 16, 16)
        with torch.no_grad():
            target = float_model(x)
        loss = F.mse_loss(lsq_model(x), target)
        loss.backward()
        optimizer.step()

    updated_scales = [
        mod.scale.detach().clone()
        for mod in lsq_model.modules()
        if isinstance(mod, _LearnableFakeQuantize)
    ]
    scale_changed = any(
        not torch.allclose(before, after)
        for before, after in zip(initial_scales, updated_scales, strict=True)
    )
    frozen_act_count = sum(
        1
        for mod in lsq_model.modules()
        if isinstance(mod, _LearnableFakeQuantize)
        and mod.scale.numel() == 1
        and not mod.scale.requires_grad
    )

    # 5. Convert to standard quantized graph (ready for torch.onnx.export(..., opset_version=21))
    lsq_model.apply(disable_observer)
    lsq_model.eval()
    quantized_model = convert_pt2e(copy.deepcopy(lsq_model))
    out = quantized_model(example_input)

    return {
        "lsq_module_count": len(initial_scales),
        "frozen_activation_modules": frozen_act_count,
        "optimizer_group_count": len(optimizer.param_groups),
        "scale_updated": scale_changed,
        "output_shape": tuple(out.shape),
    }


if __name__ == "__main__":
    summary = run_single_conv_lsq_demo()
    print(f"LSQ single-conv demo passed: {summary}")
