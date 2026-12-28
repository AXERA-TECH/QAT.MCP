"""Model-agnostic FP32 activation & quantization-domain profiler template for S3.

Copy or import this template in a project's ``s3.quant_domain_profile`` entrypoint to
sample real FP32 activations (never reverse-engineered from QuantONNX scales) and emit
a ``check.json`` payload compatible with ``qat_quant_domain_profile`` and
``qat_mcp.adapters.axera_profile.validate_quant_domain_profile``.

Supports the full AXERA_QUANT_SPEC domain matrix:
- Activations: ``U4`` (Conv/ConvTranspose/Gemm only), ``U8``, ``S8``, ``U16``, ``S16``
- Weights: per-channel symmetric ``S4`` or ``S8``
- Mandatory symmetric signed (``S8``/``S16``, ``zero_point == 0``) for
  activation-x-activation ``MatMul`` and ``GridSample`` feature inputs
- Fused linear ``MatMul(act, const_weight) + Add(bias)`` follows global activation domain
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn

__all__ = [
    "DOMAIN_SPECS",
    "SYMMETRIC_SIGNED_REQUIRED_OPS",
    "U4_ALLOWED_OPS",
    "profile_quant_domains",
    "run_demo",
    "simulate_domain_sqnr_db",
]

U4_ALLOWED_OPS: frozenset[str] = frozenset({"Conv", "ConvTranspose", "Gemm"})
SYMMETRIC_SIGNED_REQUIRED_OPS: frozenset[str] = frozenset({"MatMul", "GridSample"})

DOMAIN_SPECS: dict[str, dict[str, Any]] = {
    "U4": {"bits": 4, "signed": False, "qmin": 0, "qmax": 15, "symmetric": False},
    "U8": {"bits": 8, "signed": False, "qmin": 0, "qmax": 255, "symmetric": False},
    "S8": {"bits": 8, "signed": True, "qmin": -128, "qmax": 127, "symmetric": False},
    "U16": {"bits": 16, "signed": False, "qmin": 0, "qmax": 65535, "symmetric": False},
    "S16": {"bits": 16, "signed": True, "qmin": -32767, "qmax": 32767, "symmetric": True},
}

_MODULE_OP_MAP: tuple[tuple[type[nn.Module], str, bool], ...] = (
    (nn.ConvTranspose1d, "ConvTranspose", False),
    (nn.ConvTranspose2d, "ConvTranspose", False),
    (nn.ConvTranspose3d, "ConvTranspose", False),
    (nn.Conv1d, "Conv", False),
    (nn.Conv2d, "Conv", False),
    (nn.Conv3d, "Conv", False),
    (nn.Linear, "MatMul", True),  # Fused linear: follows global activation domain
    (nn.Softmax, "Softmax", False),
    (nn.LayerNorm, "LayerNormalization", False),
    (nn.GroupNorm, "GroupNormalization", False),
    (nn.BatchNorm1d, "BatchNormalization", False),
    (nn.BatchNorm2d, "BatchNormalization", False),
    (nn.GELU, "Gelu", False),
    (nn.ReLU, "Relu", False),
    (nn.SiLU, "Silu", False),
)


def _infer_op_type(module: nn.Module) -> tuple[str, bool]:
    for cls, op_type, is_fused_linear in _MODULE_OP_MAP:
        if isinstance(module, cls):
            return op_type, is_fused_linear
    return type(module).__name__, False


def _estimate_module_macs(
    module: nn.Module, inp: tuple[Any, ...], out: torch.Tensor
) -> int:
    """Estimate single-forward MACs for common weighted leaf modules (0 for elementwise/norm)."""
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        kernel_ops = math.prod(module.kernel_size)
        in_per_group = module.in_channels // max(module.groups, 1)
        return int(out.numel() * in_per_group * kernel_ops)
    if isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
        if inp and isinstance(inp[0], torch.Tensor):
            kernel_ops = math.prod(module.kernel_size)
            out_per_group = module.out_channels // max(module.groups, 1)
            return int(inp[0].numel() * out_per_group * kernel_ops)
        return 0
    if isinstance(module, nn.Linear):
        return int(out.numel() * module.in_features)
    return 0


def _recommended_eps(domain: str) -> float:
    return 2**-23 if DOMAIN_SPECS.get(domain, {}).get("bits", 8) >= 16 else 2**-12


def simulate_domain_sqnr_db(
    tensor: torch.Tensor,
    domain: str,
    *,
    force_symmetric: bool = False,
) -> tuple[float, float]:
    """Return ``(sqnr_db, step)`` for uniform quantization of ``tensor`` in ``domain``."""
    spec = DOMAIN_SPECS[domain]
    flat = tensor.detach().float().reshape(-1)
    if flat.numel() == 0:
        return float("inf"), 0.0
    lo = float(flat.min().item())
    hi = float(flat.max().item())
    sym = force_symmetric or bool(spec["symmetric"])
    eps = _recommended_eps(domain)
    if sym:
        extent = max(abs(lo), abs(hi))
        qmax = int(spec["qmax"])
        qmin = -qmax if domain == "S16" else -int(spec["qmax"])
        step = max(extent / max(qmax, 1), eps)
        q = torch.clamp(torch.round(flat / step), qmin, qmax)
        dq = q * step
    else:
        qmin, qmax = int(spec["qmin"]), int(spec["qmax"])
        step = max((hi - lo) / max(qmax - qmin, 1), eps)
        zp = max(float(qmin), min(float(qmax), float(round(qmin - lo / step))))
        q = torch.clamp(torch.round(flat / step + zp), qmin, qmax)
        dq = (q - zp) * step
    sig_power = float(torch.mean(flat * flat).item())
    err_power = float(torch.mean((flat - dq) ** 2).item())
    if err_power <= 1e-30:
        return 120.0, step
    sqnr = 10.0 * math.log10(max(sig_power, 1e-30) / err_power)
    return round(sqnr, 3), step


def _select_domain(
    *,
    lo: float,
    hi: float,
    non_neg_ratio: float,
    raw_to_q001_ratio: float,
    policy: str,
    candidates: list[str],
    op_type: str,
    is_fused_linear: bool,
    signed_op_dtype: str,
) -> tuple[str, bool]:
    requires_sym = op_type in SYMMETRIC_SIGNED_REQUIRED_OPS and not is_fused_linear
    legal = [
        dom
        for dom in candidates
        if dom in DOMAIN_SPECS
        and (dom != "U4" or op_type in U4_ALLOWED_OPS)
        and (not requires_sym or dom in ("S8", "S16"))
    ]
    if requires_sym:
        if signed_op_dtype in ("S8", "S16"):
            return signed_op_dtype, True
        if not legal:
            return ("S16" if policy == "accuracy_first" else "S8"), True
        if policy == "accuracy_first" and "S16" in legal:
            return "S16", True
        return legal[0], True

    if not legal:
        legal = ["U8"]

    is_nonneg = lo >= -1e-6 or non_neg_ratio >= 0.95
    if policy == "throughput_first":
        order = ("U4", "U8", "S8", "U16", "S16")
    elif policy == "accuracy_first" or (
        raw_to_q001_ratio >= 4.0 and ("U16" in legal or "S16" in legal)
    ):
        order = ("U16", "S16", "U8", "S8", "U4")
    else:
        order = ("U8", "S8", "U16", "S16", "U4")

    chosen = next((dom for dom in order if dom in legal), legal[0])
    if is_nonneg:
        if chosen == "S16" and "U16" in legal:
            chosen = "U16"
        elif chosen == "S8" and "U8" in legal:
            chosen = "U8"
    return chosen, bool(DOMAIN_SPECS[chosen]["symmetric"])


def _run_forward(model: nn.Module, batch: Any) -> Any:
    if isinstance(batch, dict):
        return model(**batch)
    if isinstance(batch, (tuple, list)):
        return model(*batch)
    return model(batch)


def profile_quant_domains(
    model: nn.Module,
    sample_iter: Iterable[Any],
    *,
    request: dict[str, Any] | None = None,
    op_type_map: dict[str, str] | None = None,
    fused_linear_names: set[str] | None = None,
    max_elements_per_tensor: int = 65536,
) -> dict[str, Any]:
    """Profile FP32 activations on real samples and produce a ``check.json`` payload."""
    req = request or {}
    policy = str(req.get("policy", "balanced"))
    act_candidates = list(req.get("candidate_activation_domains", ["U8", "S8", "U16", "S16"]))
    wt_candidates = list(req.get("candidate_weight_domains", ["S8"]))
    signed_op_dtype = str(req.get("signed_op_dtype", "auto"))
    softmax_policy = str(req.get("softmax_matmul_policy", "accuracy_first"))
    num_samples_limit = req.get("num_samples")
    quantiles = list(req.get("include_quantiles", [0.0001, 0.001, 0.01, 0.99, 0.999, 0.9999]))

    was_training = model.training
    model.eval()

    buffers: dict[str, list[torch.Tensor]] = {}
    meta: dict[str, tuple[str, bool]] = {}
    cost_meta: dict[str, tuple[int, int]] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(name: str):
        def _hook(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            tensor = out[0] if isinstance(out, (tuple, list)) and out else out
            if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
                return
            if name not in cost_meta:
                cost_meta[name] = (
                    _estimate_module_macs(mod, inp, tensor),
                    int(tensor.numel()),
                )
            flat = tensor.detach().float().reshape(-1)
            if flat.numel() == 0:
                return
            if flat.numel() > max_elements_per_tensor:
                stride = max(flat.numel() // max_elements_per_tensor, 1)
                flat = flat[::stride][:max_elements_per_tensor]
            buffers.setdefault(name, []).append(flat.cpu())

        return _hook

    for name, mod in model.named_modules():
        if not name or any(True for _ in mod.children()):
            continue
        inferred_op, inferred_fused = _infer_op_type(mod)
        op_type = (op_type_map or {}).get(name, inferred_op)
        is_fused = inferred_fused or (fused_linear_names is not None and name in fused_linear_names)
        meta[name] = (op_type, is_fused)
        handles.append(mod.register_forward_hook(_make_hook(name)))

    samples_run = 0
    try:
        with torch.no_grad():
            for batch in sample_iter:
                if num_samples_limit is not None and samples_run >= int(num_samples_limit):
                    break
                _run_forward(model, batch)
                samples_run += 1
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    weight_dtype = (
        "S4" if (policy == "throughput_first" and "S4" in wt_candidates) else wt_candidates[0]
    )
    if weight_dtype not in ("S4", "S8"):
        weight_dtype = "S8"

    # Choose global default activation domain (never U4 globally because U4 is op-restricted).
    non_u4_candidates = [d for d in act_candidates if d != "U4"] or ["U8"]
    if policy == "accuracy_first":
        global_act = next((d for d in ("U16", "S16", "U8", "S8") if d in non_u4_candidates), "U8")
    else:
        global_act = next((d for d in ("U8", "S8", "U16", "S16") if d in non_u4_candidates), "U8")

    activation_stats: list[dict[str, Any]] = []
    regional_configs: list[dict[str, Any]] = []

    for name, chunks in buffers.items():
        op_type, is_fused = meta[name]
        data = torch.cat(chunks, dim=0)
        lo = float(data.min().item())
        hi = float(data.max().item())
        non_neg_ratio = float((data >= 0).float().mean().item())
        q_tensor = torch.tensor(quantiles, dtype=torch.float32)
        q_vals = torch.quantile(data, q_tensor).tolist()
        q_map = {
            f"q{round(q * 10000):04d}": round(float(v), 6)
            for q, v in zip(quantiles, q_vals, strict=True)
        }
        q001 = q_map.get("q0010", lo)
        q999 = q_map.get("q9990", hi)
        raw_to_q001 = (hi - lo) / max(q999 - q001, 1e-12) if hi > lo else 1.0

        rec_dom, is_sym = _select_domain(
            lo=lo,
            hi=hi,
            non_neg_ratio=non_neg_ratio,
            raw_to_q001_ratio=raw_to_q001,
            policy=policy,
            candidates=act_candidates,
            op_type=op_type,
            is_fused_linear=is_fused,
            signed_op_dtype=signed_op_dtype,
        )

        candidate_sqnr: dict[str, float] = {}
        for dom in act_candidates:
            if dom not in DOMAIN_SPECS:
                continue
            if dom == "U4" and op_type not in U4_ALLOWED_OPS:
                continue
            sqnr_db, _ = simulate_domain_sqnr_db(
                data,
                dom,
                force_symmetric=(op_type in SYMMETRIC_SIGNED_REQUIRED_OPS and not is_fused),
            )
            candidate_sqnr[dom] = sqnr_db

        macs, act_elems = cost_meta.get(name, (0, 0))
        activation_stats.append(
            {
                "name": name,
                "op_type": op_type,
                "is_fused_linear": is_fused,
                "macs": macs,
                "activation_elements": act_elems,
                "min": round(lo, 6),
                "max": round(hi, 6),
                "span": round(hi - lo, 6),
                "max_abs": round(max(abs(lo), abs(hi)), 6),
                "non_negative_ratio": round(non_neg_ratio, 4),
                "raw_to_q001_ratio": round(raw_to_q001, 3),
                "quantiles": q_map,
                "candidate_sqnr_db": candidate_sqnr,
                "recommended_domain": rec_dom,
            }
        )

        if rec_dom != global_act or (op_type in SYMMETRIC_SIGNED_REQUIRED_OPS and not is_fused):
            regional_configs.append(
                {
                    "module_names": [name],
                    "op_type": op_type,
                    "is_fused_linear": is_fused,
                    "activation_dtype": rec_dom,
                    "is_symmetric": is_sym,
                    "weight_dtype": weight_dtype,
                }
            )

    return {
        "passed": True,
        "data": {
            "policy": policy,
            "softmax_matmul_policy": softmax_policy,
            "num_samples_profiled": samples_run,
            "global_config": {
                "activation_dtype": global_act,
                "is_symmetric": bool(DOMAIN_SPECS[global_act]["symmetric"]),
                "weight_dtype": weight_dtype,
                "activation_eps": _recommended_eps(global_act),
            },
            "regional_configs": regional_configs,
            "activation_stats": activation_stats,
        },
    }


def run_demo(output_path: Path | None = None) -> dict[str, Any]:
    """Run a self-contained smoke demo on a tiny Conv+ReLU+Linear+Softmax model."""
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 4),
        nn.Softmax(dim=-1),
    )
    samples = [torch.randn(2, 3, 8, 8) for _ in range(4)]
    result = profile_quant_domains(
        model,
        samples,
        request={
            "policy": "throughput_first",
            "candidate_activation_domains": ["U4", "U8", "S8", "U16", "S16"],
            "candidate_weight_domains": ["S4", "S8"],
            "num_samples": 4,
        },
    )
    if output_path is not None:
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
