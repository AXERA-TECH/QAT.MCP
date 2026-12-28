"""Model-agnostic S5 QAT error decomposition, outlier audit, and ablation template.

Copy or import this template in a project's ``s5.error_profile`` entrypoint to emit a
``check.json`` payload compatible with ``qat_error_profile`` and
``qat_mcp.adapters.axera_profile.validate_error_profile``.

Implements:
1. Reference FP32 model parameter-isolation check and SHA-256 weight binding
2. Three-stage decomposition: FP32 -> QAT exact float (FQ off) -> QAT prepared (FQ on) [-> Converted]
3. Local fake-quant noise vs activation range / quantile outlier audit (``raw_to_q001_ratio``)
4. Scalar-constant fake-quant detection and domain constraint inspection (U4/U8/S8/U16/S16)
5. Isolated same-checkpoint ablation (disable / quantile clip) without mutating the checkpoint
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.ao.quantization import disable_fake_quant, disable_observer, enable_fake_quant
from torch.ao.quantization._learnable_fake_quantize import _LearnableFakeQuantize
from torch.ao.quantization.fake_quantize import FakeQuantize, FusedMovingAvgObsFakeQuantize

__all__ = [
    "audit_prepared_graph_boundaries",
    "build_stable_quantizer_keys",
    "collect_local_fake_quant_stats",
    "evaluate_three_stage",
    "profile_qat_errors",
    "run_cost_aware_group_ablation",
    "run_demo",
    "run_isolated_ablation",
    "state_dict_sha256",
    "verify_reference_isolation",
]

_FQ_TYPES = (_LearnableFakeQuantize, FakeQuantize, FusedMovingAvgObsFakeQuantize)
_PASSIVE_OP_TOKENS = (
    "transpose",
    "permute",
    "reshape",
    "view",
    "contiguous",
    "squeeze",
    "unsqueeze",
    "clone",
    "slice",
    "select",
    "detach",
    "expand",
    "flatten",
)
_LOW_BIT_DOMAINS = frozenset({"U4", "U8", "S8"})
_HIGH_BIT_DOMAINS = frozenset({"U16", "S16"})


def verify_reference_isolation(fp32_model: nn.Module, qat_model: nn.Module) -> bool:
    """Return True iff ``fp32_model`` shares no parameter/buffer storage with ``qat_model``."""
    fp32_ptrs = {t.data_ptr() for t in fp32_model.parameters() if t.numel() > 0}
    fp32_ptrs.update(t.data_ptr() for t in fp32_model.buffers() if t.numel() > 0)
    qat_ptrs = {t.data_ptr() for t in qat_model.parameters() if t.numel() > 0}
    qat_ptrs.update(t.data_ptr() for t in qat_model.buffers() if t.numel() > 0)
    return fp32_ptrs.isdisjoint(qat_ptrs)


def state_dict_sha256(model: nn.Module) -> str:
    """Compute a deterministic SHA-256 fingerprint over a model's state_dict tensors."""
    hasher = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        hasher.update(name.encode("utf-8"))
        if isinstance(tensor, torch.Tensor):
            arr = tensor.detach().cpu().contiguous()
            hasher.update(str(arr.dtype).encode("utf-8"))
            hasher.update(str(tuple(arr.shape)).encode("utf-8"))
            hasher.update(arr.numpy().tobytes())
    return hasher.hexdigest()


def _infer_domain(qmin: int, qmax: int) -> str:
    if qmin >= 0:
        if qmax <= 15:
            return "U4"
        if qmax <= 255:
            return "U8"
        return "U16"
    if abs(qmax) <= 7 and abs(qmin) <= 8:
        return "S4"
    if abs(qmax) <= 128 and abs(qmin) <= 128:
        return "S8"
    return "S16"


def build_stable_quantizer_keys(prepared_model: nn.Module) -> dict[str, str]:
    """Map fake-quant module names to stable ``<producer_target>#<occurrence>`` keys."""
    if not hasattr(prepared_model, "graph"):
        return {
            name: name
            for name, mod in prepared_model.named_modules()
            if isinstance(mod, _FQ_TYPES)
        }
    counts: dict[str, int] = {}
    mapping: dict[str, str] = {}
    for node in prepared_model.graph.nodes:
        if node.op != "call_module" or not str(node.target).startswith("activation_post_process"):
            continue
        producer = "placeholder"
        if node.args and hasattr(node.args[0], "target"):
            producer = str(node.args[0].target)
        idx = counts.get(producer, 0)
        counts[producer] = idx + 1
        mapping[str(node.target)] = f"{producer}#{idx}"
    return mapping


def _best_module_path(node: Any) -> str:
    if getattr(node, "op", None) == "placeholder":
        return str(getattr(node, "name", ""))
    meta = getattr(node, "meta", None) or {}
    stack = meta.get("nn_module_stack") or {}
    vals: list[str] = []
    if isinstance(stack, dict):
        for val in stack.values():
            if not val:
                continue
            path = str(val[0]) if isinstance(val, (tuple, list)) else str(val)
            if path:
                vals.append(path)
    return max(vals, key=len) if vals else ""


def _is_passive_op(target_str: str) -> bool:
    low = target_str.lower()
    return any(tok in low for tok in _PASSIVE_OP_TOKENS)


def audit_prepared_graph_boundaries(prepared_model: nn.Module) -> dict[str, Any]:
    """Audit scalar activation FakeQuantize dtype coverage and low-bit -> high-bit boundaries.

    Detects cases where a low-bit quantizer (e.g. U8 on an upstream residual ``Add``/``Concat``)
    feeds a high-bit (U16/S16) block directly or through passive ops (``transpose``/``reshape``),
    which can silently bottleneck a 16-bit region.
    """
    if not hasattr(prepared_model, "graph"):
        return {
            "total_scalar_quantizers": 0,
            "domain_counts": {},
            "unprotected_highbit_boundaries": [],
        }

    key_map = build_stable_quantizer_keys(prepared_model)
    domain_counts: dict[str, int] = {}
    fq_node_info: dict[Any, dict[str, Any]] = {}

    for node in prepared_model.graph.nodes:
        if node.op != "call_module" or not str(node.target).startswith("activation_post_process"):
            continue
        t = str(node.target)
        mod = prepared_model.get_submodule(t)
        scale = getattr(mod, "scale", None)
        if scale is None:
            ap = getattr(mod, "activation_post_process", None)
            scale = getattr(ap, "scale", None)
        if scale is None or scale.numel() != 1:
            continue
        qmin = int(getattr(mod, "quant_min", 0))
        qmax = int(getattr(mod, "quant_max", 255))
        dom = _infer_domain(qmin, qmax)
        domain_counts[dom] = domain_counts.get(dom, 0) + 1

        # Walk upstream past chained quantizers to find the real producer op.
        prod = node.args[0] if node.args else None
        seen: set[Any] = set()
        while prod is not None and prod not in seen:
            seen.add(prod)
            if getattr(prod, "op", None) == "call_module" and str(prod.target).startswith(
                "activation_post_process"
            ):
                prod = prod.args[0] if prod.args else None
                continue
            break

        fq_node_info[node] = {
            "quantizer": t,
            "producer_key": key_map.get(t, t),
            "domain": dom,
            "producer_op": str(prod.target) if prod is not None else "placeholder",
            "producer_name": str(prod.name) if prod is not None else "",
            "producer_path": _best_module_path(prod) if prod is not None else "",
        }

    unprotected: list[dict[str, Any]] = []
    for node, info in fq_node_info.items():
        if info["domain"] not in _LOW_BIT_DOMAINS:
            continue
        # BFS forward through passive ops (depth <= 4) to see if a high-bit FQ immediately follows.
        queue: list[tuple[Any, list[str]]] = [(u, []) for u in getattr(node, "users", {})]
        visited: set[Any] = set()
        while queue:
            cur, via_ops = queue.pop(0)
            if cur in visited or len(via_ops) > 4:
                continue
            visited.add(cur)
            if cur in fq_node_info:
                c_info = fq_node_info[cur]
                if c_info["domain"] in _HIGH_BIT_DOMAINS:
                    unprotected.append(
                        {
                            "quantizer": info["quantizer"],
                            "producer_key": info["producer_key"],
                            "domain": info["domain"],
                            "producer_op": info["producer_op"],
                            "producer_name": info["producer_name"],
                            "producer_path": info["producer_path"],
                            "via_passive_ops": via_ops,
                            "consumer_quantizer": c_info["quantizer"],
                            "consumer_domain": c_info["domain"],
                            "consumer_path": c_info["producer_path"],
                        }
                    )
                continue
            cur_target = str(getattr(cur, "target", ""))
            if _is_passive_op(cur_target):
                for nxt in getattr(cur, "users", {}):
                    queue.append((nxt, [*via_ops, cur_target]))

    return {
        "total_scalar_quantizers": len(fq_node_info),
        "domain_counts": domain_counts,
        "unprotected_highbit_boundaries": unprotected,
    }


def _run_forward(model: nn.Module, batch: Any) -> Any:
    if isinstance(batch, dict):
        return model(**batch)
    if isinstance(batch, (tuple, list)):
        return model(*batch)
    return model(batch)


def evaluate_three_stage(
    fp32_model: nn.Module,
    qat_prepared_model: nn.Module,
    eval_fn: Callable[[nn.Module], float],
    *,
    converted_metric: float | None = None,
) -> dict[str, Any]:
    """Evaluate FP32 reference, QAT exact-float (FQ off), and QAT prepared (FQ on)."""
    fp32_model.eval()
    qat_prepared_model.eval()
    fp32_metric = float(eval_fn(fp32_model))

    qat_prepared_model.apply(disable_observer)
    qat_prepared_model.apply(disable_fake_quant)
    exact_float_metric = float(eval_fn(qat_prepared_model))

    qat_prepared_model.apply(enable_fake_quant)
    prepared_metric = float(eval_fn(qat_prepared_model))

    stages: dict[str, Any] = {
        "fp32_metric": fp32_metric,
        "qat_exact_float_metric": exact_float_metric,
        "qat_prepared_metric": prepared_metric,
    }
    if converted_metric is not None:
        stages["converted_metric"] = float(converted_metric)
    return stages


def collect_local_fake_quant_stats(
    prepared_model: nn.Module,
    sample_iter: Iterable[Any],
    *,
    quantiles: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.99, 0.999, 0.9999),
    max_samples: int | None = None,
    max_elements: int = 65536,
    qparam_sources: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Hook scalar activation FakeQuantize modules to collect local error and outlier stats."""
    was_training = prepared_model.training
    prepared_model.eval()
    key_map = build_stable_quantizer_keys(prepared_model)

    inputs_buf: dict[str, list[torch.Tensor]] = {}
    outputs_buf: dict[str, list[torch.Tensor]] = {}
    fq_mods: dict[str, nn.Module] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(name: str):
        def _hook(_mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            if not inp or not isinstance(inp[0], torch.Tensor) or not isinstance(out, torch.Tensor):
                return
            x = inp[0].detach().float().reshape(-1)
            y = out.detach().float().reshape(-1)
            if x.numel() == 0:
                return
            if x.numel() > max_elements:
                stride = max(x.numel() // max_elements, 1)
                x = x[::stride][:max_elements]
                y = y[::stride][:max_elements]
            inputs_buf.setdefault(name, []).append(x.cpu())
            outputs_buf.setdefault(name, []).append(y.cpu())

        return _hook

    for name, mod in prepared_model.named_modules():
        if isinstance(mod, _FQ_TYPES) and getattr(mod, "scale", torch.empty(0)).numel() == 1:
            fq_mods[name] = mod
            handles.append(mod.register_forward_hook(_make_hook(name)))

    samples_run = 0
    try:
        with torch.no_grad():
            for batch in sample_iter:
                if max_samples is not None and samples_run >= max_samples:
                    break
                _run_forward(prepared_model, batch)
                samples_run += 1
    finally:
        for h in handles:
            h.remove()
        prepared_model.train(was_training)

    report: list[dict[str, Any]] = []
    q_tensor = torch.tensor(list(quantiles), dtype=torch.float32)

    for name, mod in fq_mods.items():
        if name not in inputs_buf:
            continue
        x = torch.cat(inputs_buf[name], dim=0)
        y = torch.cat(outputs_buf[name], dim=0)
        qmin = int(getattr(mod, "quant_min", 0))
        qmax = int(getattr(mod, "quant_max", 255))
        scale = abs(float(mod.scale.detach().reshape(-1)[0].item()))
        zp = float(mod.zero_point.detach().reshape(-1)[0].item())
        qscheme = getattr(mod, "qscheme", None)
        is_symmetric = qscheme in (
            torch.per_tensor_symmetric,
            torch.per_channel_symmetric,
        )
        # Symmetric PT2E/LSQ FakeQuantize forces zero_point=0 in forward().
        # Report and use the effective range so asymmetric quantile-clip
        # ranges (e.g. Softmax [0, hi]) are not measured as if zero_point
        # were honoured.
        effective_zp = 0.0 if is_symmetric else zp
        symmetric_zp_mismatch = bool(is_symmetric and abs(zp) > 1e-6)
        domain = _infer_domain(qmin, qmax)

        lo_q = (qmin - effective_zp) * scale
        hi_q = (qmax - effective_zp) * scale
        clipped_mask = (x < lo_q) | (x > hi_q)
        clip_frac = float(clipped_mask.float().mean().item())

        err = y - x
        sig_power = float(torch.mean(x * x).item())
        err_power = float(torch.mean(err * err).item())
        sqnr_db = 120.0 if err_power <= 1e-30 else 10.0 * math.log10(max(sig_power, 1e-30) / err_power)
        rel_l2 = math.sqrt(err_power / max(sig_power, 1e-30))

        raw_min = float(x.min().item())
        raw_max = float(x.max().item())
        q_vals = torch.quantile(x, q_tensor).tolist()
        q_map = {
            f"q{round(q * 10000):04d}": round(float(v), 6)
            for q, v in zip(quantiles, q_vals, strict=True)
        }
        q001 = q_map.get("q0010", raw_min)
        q999 = q_map.get("q9990", raw_max)
        raw_to_q001 = (raw_max - raw_min) / max(q999 - q001, 1e-12) if raw_max > raw_min else 1.0

        std = float(x.std().item()) if x.numel() > 1 else 0.0
        is_scalar_constant = bool((raw_max - raw_min) <= 1e-12)

        obs = getattr(mod, "activation_post_process", None)
        raw_eps = getattr(obs, "eps", getattr(mod, "eps", None))
        observer_eps: float | None = None
        if isinstance(raw_eps, torch.Tensor) and raw_eps.numel() == 1:
            observer_eps = float(raw_eps.detach().item())
        elif isinstance(raw_eps, (int, float)) and not isinstance(raw_eps, bool):
            observer_eps = float(raw_eps)
        scale_floor_hit = bool(
            observer_eps is not None and observer_eps > 0.0 and scale <= observer_eps * 1.001
        )
        scale_to_eps_ratio = (
            round(scale / observer_eps, 6)
            if (observer_eps is not None and observer_eps > 0.0)
            else None
        )

        producer_key = key_map.get(name, name)
        qparam_source: str | None = None
        if isinstance(qparam_sources, dict):
            raw_src = qparam_sources.get(producer_key, qparam_sources.get(name))
            if isinstance(raw_src, str) and raw_src.strip():
                qparam_source = raw_src.strip()
        if qparam_source is None:
            attr_src = getattr(mod, "qparam_source", None)
            if isinstance(attr_src, str) and attr_src.strip():
                qparam_source = attr_src.strip()
            elif "learnable" in type(mod).__name__.lower():
                qparam_source = "lsq_learned"

        report.append(
            {
                "name": name,
                "producer_key": producer_key,
                "quantizer_role": "scalar_constant" if is_scalar_constant else "activation",
                "domain": domain,
                "qmin": qmin,
                "qmax": qmax,
                "scale": scale,
                "zero_point": zp,
                "qscheme": str(qscheme) if qscheme is not None else None,
                "is_symmetric": bool(is_symmetric),
                "effective_zero_point": round(effective_zp, 6),
                "symmetric_zero_point_mismatch": symmetric_zp_mismatch,
                "effective_qrange": [round(lo_q, 6), round(hi_q, 6)],
                "observer_eps": observer_eps,
                "scale_floor_hit": scale_floor_hit,
                "scale_to_eps_ratio": scale_to_eps_ratio,
                "qparam_source": qparam_source,
                "raw_min": round(raw_min, 6),
                "raw_max": round(raw_max, 6),
                "q001": q001,
                "q999": q999,
                "quantiles": q_map,
                "raw_to_q001_ratio": round(raw_to_q001, 3),
                "local_sqnr_db": round(sqnr_db, 3),
                "local_rel_l2": round(rel_l2, 6),
                "clip_frac": round(clip_frac, 6),
                "step_to_std_ratio": round(scale / max(std, 1e-12), 6) if std > 0 else 0.0,
                "is_scalar_constant": is_scalar_constant,
            }
        )

    report.sort(key=lambda item: item["local_rel_l2"], reverse=True)
    return report


def _is_symmetric_fq(mod: nn.Module) -> bool:
    if getattr(mod, "is_symmetric_quant", False):
        return True
    qscheme = getattr(mod, "qscheme", None)
    if qscheme in (torch.per_tensor_symmetric, torch.per_channel_symmetric):
        return True
    obs = getattr(mod, "activation_post_process", None)
    if obs is not None:
        obs_qs = getattr(obs, "qscheme", None)
        if obs_qs in (torch.per_tensor_symmetric, torch.per_channel_symmetric):
            return True
    return False


def _snapshot_fq_state(mod: nn.Module) -> dict[str, Any]:
    """Snapshot both top-level FakeQuantize and nested observer state (for FusedMovingAvgObsFakeQuantize)."""
    state: dict[str, Any] = {
        "fake_quant_enabled": mod.fake_quant_enabled.clone(),
        "observer_enabled": mod.observer_enabled.clone() if hasattr(mod, "observer_enabled") else None,
        "scale": mod.scale.detach().clone(),
        "zero_point": mod.zero_point.detach().clone(),
        "quant_min": int(getattr(mod, "quant_min", 0)),
        "quant_max": int(getattr(mod, "quant_max", 255)),
    }
    obs = getattr(mod, "activation_post_process", None)
    if obs is not None:
        state["obs_quant_min"] = getattr(obs, "quant_min", None)
        state["obs_quant_max"] = getattr(obs, "quant_max", None)
        if hasattr(obs, "min_val") and isinstance(obs.min_val, torch.Tensor):
            state["obs_min_val"] = obs.min_val.detach().clone()
        if hasattr(obs, "max_val") and isinstance(obs.max_val, torch.Tensor):
            state["obs_max_val"] = obs.max_val.detach().clone()
    return state


def _restore_fq_state(mod: nn.Module, state: dict[str, Any]) -> None:
    with torch.no_grad():
        mod.fake_quant_enabled.copy_(state["fake_quant_enabled"])
        if state["observer_enabled"] is not None and hasattr(mod, "observer_enabled"):
            mod.observer_enabled.copy_(state["observer_enabled"])
        mod.scale.copy_(state["scale"])
        mod.zero_point.copy_(state["zero_point"])
        if hasattr(mod, "quant_min"):
            mod.quant_min = state["quant_min"]
        if hasattr(mod, "quant_max"):
            mod.quant_max = state["quant_max"]
        obs = getattr(mod, "activation_post_process", None)
        if obs is not None:
            if state.get("obs_quant_min") is not None:
                obs.quant_min = state["obs_quant_min"]
            if state.get("obs_quant_max") is not None:
                obs.quant_max = state["obs_quant_max"]
            if "obs_min_val" in state:
                obs.min_val.copy_(state["obs_min_val"])
            if "obs_max_val" in state:
                obs.max_val.copy_(state["obs_max_val"])


def _apply_fq_action(
    mod: nn.Module,
    action: str,
    *,
    entry: dict[str, Any] | None = None,
    width_factor: float = 1.0,
) -> None:
    """Apply disable / clip_quantile / promote_16bit / demote_8bit with observer sync.

    Important for PT2E ``FusedMovingAvgObsFakeQuantize``: ``forward()`` reads
    ``activation_post_process.quant_min/max/min_val/max_val`` and ``is_symmetric_quant``,
    so mutating only top-level ``mod.quant_min/scale/zero_point`` is silently ignored unless
    the nested observer is synchronized and disabled during evaluation.
    """
    info = entry or {}
    is_sym = _is_symmetric_fq(mod)
    obs = getattr(mod, "activation_post_process", None)

    with torch.no_grad():
        if hasattr(mod, "observer_enabled"):
            mod.observer_enabled.fill_(0)

        if action == "disable":
            mod.fake_quant_enabled.fill_(0)
            return

        if action in ("promote_16bit", "demote_8bit"):
            if action == "promote_16bit":
                qmin, qmax = (-32767, 32767) if is_sym else (0, 65535)
                eps = 2**-23
            else:
                qmin, qmax = (-127, 127) if is_sym else (0, 255)
                eps = 2**-12

            # Recover calibrated min/max from observer if available, else range stats, else current qrange.
            lo: float | None = None
            hi: float | None = None
            if (
                obs is not None
                and hasattr(obs, "min_val")
                and hasattr(obs, "max_val")
                and obs.min_val.numel() == 1
                and torch.isfinite(obs.min_val).all()
                and torch.isfinite(obs.max_val).all()
            ):
                lo = float(obs.min_val.item())
                hi = float(obs.max_val.item())
            if lo is None or hi is None or hi < lo:
                if "raw_min" in info and "raw_max" in info:
                    lo, hi = float(info["raw_min"]), float(info["raw_max"])
                else:
                    cur_s = abs(float(mod.scale.detach().reshape(-1)[0].item()))
                    cur_zp = 0.0 if is_sym else float(mod.zero_point.detach().reshape(-1)[0].item())
                    lo = (int(getattr(mod, "quant_min", 0)) - cur_zp) * cur_s
                    hi = (int(getattr(mod, "quant_max", 255)) - cur_zp) * cur_s

            mod.quant_min = qmin
            mod.quant_max = qmax
            if obs is not None:
                obs.quant_min = qmin
                obs.quant_max = qmax
                if hasattr(obs, "min_val") and obs.min_val.numel() == 1:
                    obs.min_val.fill_(lo)
                if hasattr(obs, "max_val") and obs.max_val.numel() == 1:
                    obs.max_val.fill_(hi)

            if is_sym:
                extent = max(abs(lo), abs(hi))
                new_scale = max(extent / max(abs(qmax), 1), eps)
                new_zp = 0.0
            else:
                new_scale = max((hi - lo) / max(qmax - qmin, 1), eps)
                new_zp = max(float(qmin), min(float(qmax), float(round(qmin - lo / new_scale))))
            mod.scale.fill_(new_scale)
            mod.zero_point.fill_(new_zp)
            return

        if action == "clip_quantile":
            lo = float(info.get("q001", info.get("raw_min", -1.0)))
            hi = float(info.get("q999", info.get("raw_max", 1.0)))
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * width_factor
            lo, hi = mid - half, mid + half
            qmin = int(getattr(mod, "quant_min", 0))
            qmax = int(getattr(mod, "quant_max", 255))
            eps = 2**-23 if abs(qmax) > 255 else 2**-12
            if is_sym or (qmin < 0 and abs(qmax) > 128):
                extent = max(abs(lo), abs(hi))
                new_scale = max(extent / max(abs(qmax), 1), eps)
                new_zp = 0.0
            else:
                new_scale = max((hi - lo) / max(qmax - qmin, 1), eps)
                new_zp = max(float(qmin), min(float(qmax), float(round(qmin - lo / new_scale))))
            mod.scale.fill_(new_scale)
            mod.zero_point.fill_(new_zp)
            if obs is not None:
                if hasattr(obs, "min_val") and obs.min_val.numel() == 1:
                    obs.min_val.fill_(lo)
                if hasattr(obs, "max_val") and obs.max_val.numel() == 1:
                    obs.max_val.fill_(hi)


def run_isolated_ablation(
    prepared_model: nn.Module,
    eval_fn: Callable[[nn.Module], float],
    targets: list[dict[str, Any]],
    *,
    range_stats: list[dict[str, Any]] | None = None,
    base_metric: float | None = None,
) -> list[dict[str, Any]]:
    """Run isolated per-target disable, clip_quantile, or bitwidth ablations without mutating the model."""
    prepared_model.eval()
    baseline = float(eval_fn(prepared_model)) if base_metric is None else float(base_metric)
    key_map = build_stable_quantizer_keys(prepared_model)
    reverse_key_map = {v: k for k, v in key_map.items()}
    mods = dict(prepared_model.named_modules())
    stats_by_key = {
        item.get("producer_key", item.get("name", "")): item for item in (range_stats or [])
    }

    results: list[dict[str, Any]] = []
    for target in targets:
        key = str(target["key"])
        action = str(target["action"])
        mod_name = key if key in mods else reverse_key_map.get(key)
        mod = mods.get(mod_name) if mod_name else None
        if mod is None or not isinstance(mod, _FQ_TYPES):
            results.append({"key": key, "action": action, "status": "not_found"})
            continue

        snap = _snapshot_fq_state(mod)
        try:
            _apply_fq_action(
                mod,
                action,
                entry=stats_by_key.get(key, {}),
                width_factor=float(target.get("width_factor", 1.0)),
            )
            metric = float(eval_fn(prepared_model))
            results.append(
                {
                    "key": key,
                    "action": action,
                    "metric": metric,
                    "delta": round(metric - baseline, 6),
                    "status": "ok",
                }
            )
        finally:
            _restore_fq_state(mod, snap)

    results.sort(key=lambda item: item.get("delta", float("-inf")), reverse=True)
    return results


def run_cost_aware_group_ablation(
    prepared_model: nn.Module,
    eval_fn: Callable[[nn.Module], float],
    groups: list[dict[str, Any]],
    *,
    range_stats: list[dict[str, Any]] | None = None,
    base_metric: float | None = None,
) -> list[dict[str, Any]]:
    """Run bidirectional (promote_16bit / demote_8bit / disable) group ablations with MACs cost."""
    prepared_model.eval()
    baseline = float(eval_fn(prepared_model)) if base_metric is None else float(base_metric)
    key_map = build_stable_quantizer_keys(prepared_model)
    reverse_key_map = {v: k for k, v in key_map.items()}
    mods = dict(prepared_model.named_modules())
    stats_by_key = {
        item.get("producer_key", item.get("name", "")): item for item in (range_stats or [])
    }

    results: list[dict[str, Any]] = []
    for spec in groups:
        group_name = str(spec["group"])
        direction = str(spec.get("direction") or spec.get("action") or "promote_16bit")
        keys = [str(k) for k in spec.get("keys", [])]
        resolved: list[tuple[str, nn.Module]] = []
        for key in keys:
            mod_name = key if key in mods else reverse_key_map.get(key)
            mod = mods.get(mod_name) if mod_name else None
            if mod is not None and isinstance(mod, _FQ_TYPES):
                resolved.append((key, mod))
        if not resolved:
            results.append(
                {
                    "group": group_name,
                    "direction": direction,
                    "num_quantizers": 0,
                    "status": "not_found",
                }
            )
            continue

        snaps = [(mod, _snapshot_fq_state(mod)) for _, mod in resolved]
        try:
            for key, mod in resolved:
                _apply_fq_action(mod, direction, entry=stats_by_key.get(key, {}))
            metric = float(eval_fn(prepared_model))
            delta = round(metric - baseline, 6)
            entry_out: dict[str, Any] = {
                "group": group_name,
                "direction": direction,
                "num_quantizers": len(resolved),
                "metric": metric,
                "delta": delta,
                "status": "ok",
            }
            if "macs" in spec and spec["macs"] is not None:
                entry_out["macs"] = float(spec["macs"])
            results.append(entry_out)
        finally:
            for mod, snap in snaps:
                _restore_fq_state(mod, snap)

    results.sort(key=lambda item: item.get("delta", float("-inf")), reverse=True)
    return results


def profile_qat_errors(
    fp32_model: nn.Module,
    qat_prepared_model: nn.Module,
    sample_iter: Iterable[Any],
    eval_fn: Callable[[nn.Module], float],
    *,
    request: dict[str, Any] | None = None,
    converted_metric: float | None = None,
    host_device_split: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run S5 error profiling and produce a ``check.json`` payload."""
    req = request or {}
    modes = set(req.get("modes", ["three_stage", "local_vs_propagated", "activation_range"]))
    num_samples = req.get("num_samples")

    isolated = verify_reference_isolation(fp32_model, qat_prepared_model)
    ref_sha = state_dict_sha256(fp32_model)

    data: dict[str, Any] = {
        "granularity": str(req.get("granularity", "layer")),
        "reference_model": {"isolated": isolated, "sha256": ref_sha},
    }

    base_metric: float | None = None
    if "three_stage" in modes:
        three_stage = evaluate_three_stage(
            fp32_model, qat_prepared_model, eval_fn, converted_metric=converted_metric
        )
        data["three_stage"] = three_stage
        base_metric = three_stage["qat_prepared_metric"]

    if host_device_split is not None:
        data["host_device_split"] = host_device_split

    range_stats: list[dict[str, Any]] = []
    if "activation_range" in modes or "local_vs_propagated" in modes:
        raw_sources = req.get("qparam_sources")
        qparam_sources = raw_sources if isinstance(raw_sources, dict) else None
        range_stats = collect_local_fake_quant_stats(
            qat_prepared_model,
            sample_iter,
            max_samples=int(num_samples) if num_samples is not None else None,
            qparam_sources=qparam_sources,
        )
        data["activation_range_report"] = range_stats
        data["ranked_error_sources"] = [
            {
                "key": item["producer_key"],
                "domain": item["domain"],
                "local_rel_l2": item["local_rel_l2"],
                "local_sqnr_db": item["local_sqnr_db"],
                "clip_frac": item["clip_frac"],
            }
            for item in range_stats[:10]
        ]

    if "boundary_audit" in modes or hasattr(qat_prepared_model, "graph"):
        data["boundary_audit"] = audit_prepared_graph_boundaries(qat_prepared_model)

    ablation_targets = req.get("ablation_targets")
    if ("ablation" in modes or ablation_targets) and isinstance(ablation_targets, list):
        data["ablation_results"] = run_isolated_ablation(
            qat_prepared_model,
            eval_fn,
            ablation_targets,
            range_stats=range_stats,
            base_metric=base_metric,
        )

    group_targets = req.get("group_ablation_targets")
    if isinstance(group_targets, list) and group_targets:
        data["group_ablation_results"] = run_cost_aware_group_ablation(
            qat_prepared_model,
            eval_fn,
            group_targets,
            range_stats=range_stats,
            base_metric=base_metric,
        )

    return {"passed": True, "data": data}


def run_demo(output_path: Path | None = None) -> dict[str, Any]:
    """Run a self-contained smoke demo with isolated FP32 and fake-quantized models."""
    torch.manual_seed(0)
    fp32_model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 4),
    ).eval()

    qat_model = nn.Sequential(
        copy.deepcopy(fp32_model[0]),
        FakeQuantize(quant_min=0, quant_max=255, dtype=torch.quint8, qscheme=torch.per_tensor_affine),
        copy.deepcopy(fp32_model[1]),
        copy.deepcopy(fp32_model[2]),
        copy.deepcopy(fp32_model[3]),
        copy.deepcopy(fp32_model[4]),
    ).eval()

    samples = [torch.randn(2, 3, 8, 8) for _ in range(4)]
    with torch.no_grad():
        for batch in samples:
            qat_model(batch)
        # Simulate slight QAT weight drift.
        qat_model[0].weight.add_(0.01 * torch.randn_like(qat_model[0].weight))

    targets = [fp32_model(batch).detach() for batch in samples]

    def _neg_mse(model: nn.Module) -> float:
        total = 0.0
        with torch.no_grad():
            for batch, gt in zip(samples, targets, strict=True):
                total += float(torch.mean((model(batch) - gt) ** 2).item())
        return round(-total / len(samples), 6)

    result = profile_qat_errors(
        fp32_model,
        qat_model,
        samples,
        _neg_mse,
        request={
            "modes": ["three_stage", "activation_range", "ablation"],
            "ablation_targets": [{"key": "1", "action": "disable"}],
            "num_samples": 4,
        },
    )
    if output_path is not None:
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
