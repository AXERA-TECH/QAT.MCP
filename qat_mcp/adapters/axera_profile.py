"""Model-agnostic AXERA quantization-domain and S5 error profile validation helpers."""

from __future__ import annotations

import math
from typing import Any

AXERA_ACTIVATION_DOMAINS: tuple[str, ...] = ("U4", "U8", "S8", "U16", "S16")
AXERA_WEIGHT_DOMAINS: tuple[str, ...] = ("S4", "S8")
SIGNED_OP_DOMAINS: tuple[str, ...] = ("S8", "S16")
U4_ALLOWED_OPS: frozenset[str] = frozenset({"Conv", "ConvTranspose", "Gemm"})
SYMMETRIC_SIGNED_REQUIRED_OPS: frozenset[str] = frozenset({"MatMul", "GridSample"})

DOMAIN_SPECS: dict[str, dict[str, Any]] = {
    "U4": {"bits": 4, "signed": False, "qmin": 0, "qmax": 15, "default_qscheme": "per_tensor_affine"},
    "S4": {
        "bits": 4,
        "signed": True,
        "qmin": -7,
        "qmax": 7,
        "default_qscheme": "per_channel_symmetric",
    },
    "U8": {
        "bits": 8,
        "signed": False,
        "qmin": 0,
        "qmax": 255,
        "default_qscheme": "per_tensor_affine",
    },
    "S8": {
        "bits": 8,
        "signed": True,
        "qmin": -128,
        "qmax": 127,
        "default_qscheme": "per_tensor_affine",
    },
    "U16": {
        "bits": 16,
        "signed": False,
        "qmin": 0,
        "qmax": 65535,
        "default_qscheme": "per_tensor_affine",
    },
    "S16": {
        "bits": 16,
        "signed": True,
        "qmin": -32767,
        "qmax": 32767,
        "default_qscheme": "per_tensor_symmetric",
    },
}

RECOMMENDED_ACT_EPS_16BIT = 2**-23
RECOMMENDED_ACT_EPS_LOWBIT = 2**-12
OUTLIER_RATIO_THRESHOLD = 4.0


def recommended_activation_eps(domain: str) -> float:
    """Return recommended observer/LSQ eps for an AXERA activation domain."""
    spec = DOMAIN_SPECS.get(domain)
    if spec is not None and spec["bits"] >= 16:
        return RECOMMENDED_ACT_EPS_16BIT
    return RECOMMENDED_ACT_EPS_LOWBIT


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _domain_step(domain: str, lo: float, hi: float, *, symmetric: bool = False) -> float:
    spec = DOMAIN_SPECS[domain]
    if symmetric or domain == "S16":
        extent = max(abs(lo), abs(hi))
        denom = max(abs(int(spec["qmax"])), 1)
        return extent / denom
    span = max(hi - lo, 0.0)
    return span / max(int(spec["qmax"]) - int(spec["qmin"]), 1)


def recommend_activation_domain(
    stats: dict[str, Any],
    *,
    policy: str = "balanced",
    candidates: tuple[str, ...] = ("U8", "S8", "U16", "S16"),
    op_type: str = "",
    is_fused_linear: bool = False,
    signed_op_dtype: str = "auto",
) -> dict[str, Any]:
    """Recommend a legal AXERA activation domain from real FP32 activation statistics."""
    lo = _finite_number(stats.get("min"))
    hi = _finite_number(stats.get("max"))
    if lo is None or hi is None:
        return {
            "recommended_domain": None,
            "reason": "missing_finite_minmax",
            "candidates_evaluated": [],
        }

    requires_sym_signed = (
        op_type in SYMMETRIC_SIGNED_REQUIRED_OPS and not is_fused_linear
    )
    legal: list[str] = []
    for dom in candidates:
        if dom not in AXERA_ACTIVATION_DOMAINS:
            continue
        if dom == "U4" and op_type and op_type not in U4_ALLOWED_OPS:
            continue
        if requires_sym_signed and dom not in SIGNED_OP_DOMAINS:
            continue
        legal.append(dom)

    if requires_sym_signed:
        if signed_op_dtype in SIGNED_OP_DOMAINS:
            chosen = signed_op_dtype
        elif not legal:
            chosen = "S16" if policy == "accuracy_first" else "S8"
        else:
            chosen = "S16" if ("S16" in legal and policy == "accuracy_first") else legal[0]
            if policy == "balanced" and "S16" in legal and (hi - lo) > 0:
                span = max(hi - lo, 1e-12)
                max_abs = max(abs(lo), abs(hi))
                if max_abs / max(span / 255.0, 1e-12) > 127.0:
                    chosen = "S16"
        step = _domain_step(chosen, lo, hi, symmetric=True)
        return {
            "recommended_domain": chosen,
            "qscheme": "per_tensor_symmetric",
            "requires_symmetric_signed": True,
            "step": step,
            "recommended_eps": recommended_activation_eps(chosen),
            "candidates_evaluated": legal,
            "reason": f"{op_type}_requires_symmetric_signed",
        }

    if not legal:
        legal = ["U8"]

    non_neg_ratio = _finite_number(stats.get("non_negative_ratio"))
    if non_neg_ratio is None:
        non_neg_ratio = 1.0 if lo >= 0.0 else 0.0
    is_asymmetric_or_nonneg = lo >= -1e-6 or non_neg_ratio >= 0.95 or (
        hi > 0 and lo < 0 and abs(hi + lo) > 0.25 * (hi - lo)
    )

    if policy == "throughput_first":
        pref_order = ("U4", "U8", "S8", "U16", "S16")
    elif policy == "accuracy_first":
        pref_order = ("U16", "S16", "U8", "S8", "U4")
    else:
        # Balanced prefers 8-bit unless dynamic range or outlier ratio warrants 16-bit.
        ratio = _finite_number(stats.get("raw_to_q001_ratio")) or 1.0
        if ratio >= OUTLIER_RATIO_THRESHOLD and ("U16" in legal or "S16" in legal):
            pref_order = ("U16", "S16", "U8", "S8", "U4")
        else:
            pref_order = ("U8", "S8", "U16", "S16", "U4")

    # Prefer unsigned affine over symmetric signed at the same bitwidth when mostly non-negative.
    chosen = next((dom for dom in pref_order if dom in legal), legal[0])
    if is_asymmetric_or_nonneg:
        if chosen == "S16" and "U16" in legal:
            chosen = "U16"
        elif chosen == "S8" and "U8" in legal:
            chosen = "U8"

    qscheme = DOMAIN_SPECS[chosen]["default_qscheme"]
    step = _domain_step(chosen, lo, hi, symmetric=(qscheme == "per_tensor_symmetric"))
    return {
        "recommended_domain": chosen,
        "qscheme": qscheme,
        "requires_symmetric_signed": False,
        "step": step,
        "recommended_eps": recommended_activation_eps(chosen),
        "candidates_evaluated": legal,
        "reason": f"policy_{policy}",
    }


def validate_quant_domain_profile(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and enrich an s3.quant_domain_profile result against AXERA_QUANT_SPEC."""
    warnings: list[str] = []
    violations: list[dict[str, Any]] = []
    domain_counts: dict[str, int] = {}

    global_cfg = data.get("global_config")
    global_act: str | None = None
    global_weight: str | None = None
    if isinstance(global_cfg, dict):
        act_dom = global_cfg.get("activation_dtype") or global_cfg.get("input_dtype")
        wt_dom = global_cfg.get("weight_dtype")
        if isinstance(act_dom, str):
            global_act = act_dom
            if act_dom not in AXERA_ACTIVATION_DOMAINS:
                violations.append(
                    {
                        "rule": "invalid_activation_domain",
                        "location": "global_config",
                        "detail": f"Unsupported AXERA activation domain: {act_dom}",
                    }
                )
            elif act_dom == "U4":
                warnings.append(
                    "Global activation domain is U4; per AXERA_QUANT_SPEC, U4 activation is "
                    "only supported on Conv/ConvTranspose/Gemm and requires regional overrides "
                    "for all other operators."
                )
            if act_dom == "S16" and global_cfg.get("is_symmetric") is False:
                violations.append(
                    {
                        "rule": "s16_must_be_symmetric",
                        "location": "global_config",
                        "detail": "S16 activation must use symmetric quantization (zero_point == 0).",
                    }
                )
            eps = _finite_number(global_cfg.get("activation_eps"))
            if act_dom in ("U16", "S16") and eps is not None and eps > 2**-16:
                warnings.append(
                    f"Global {act_dom} activation_eps={eps} is larger than 2**-16; "
                    f"recommend {RECOMMENDED_ACT_EPS_16BIT} (2**-23) to avoid small-range clamping."
                )
        if isinstance(wt_dom, str):
            global_weight = wt_dom
            if wt_dom not in AXERA_WEIGHT_DOMAINS:
                violations.append(
                    {
                        "rule": "invalid_weight_domain",
                        "location": "global_config",
                        "detail": (
                            f"Unsupported AXERA weight domain: {wt_dom} "
                            "(only symmetric per-channel S4/S8 are supported)."
                        ),
                    }
                )

    regional = data.get("regional_configs")
    regional_list = regional if isinstance(regional, list) else []
    for idx, item in enumerate(regional_list):
        if not isinstance(item, dict):
            continue
        op_type = str(item.get("op_type") or item.get("module_type") or "")
        is_fused = bool(item.get("is_fused_linear", False))
        dom = item.get("activation_dtype") or item.get("input_dtype")
        if isinstance(dom, str):
            domain_counts[dom] = domain_counts.get(dom, 0) + 1
            if dom not in AXERA_ACTIVATION_DOMAINS:
                violations.append(
                    {
                        "rule": "invalid_activation_domain",
                        "location": f"regional_configs[{idx}]",
                        "detail": f"Unsupported activation domain {dom} for {op_type or 'region'}",
                    }
                )
            if dom == "U4" and op_type and op_type not in U4_ALLOWED_OPS:
                violations.append(
                    {
                        "rule": "u4_unsupported_op",
                        "location": f"regional_configs[{idx}]",
                        "detail": (
                            f"U4 activation is not allowed on {op_type}; "
                            f"allowed ops: {sorted(U4_ALLOWED_OPS)}."
                        ),
                    }
                )
            if (
                op_type in SYMMETRIC_SIGNED_REQUIRED_OPS
                and not is_fused
                and (dom not in SIGNED_OP_DOMAINS or item.get("is_symmetric") is False)
            ):
                violations.append(
                    {
                        "rule": "symmetric_signed_required",
                        "location": f"regional_configs[{idx}]",
                        "detail": (
                            f"{op_type} activation input requires symmetric S8 or S16 "
                            f"(zero_point == 0); got {dom}."
                        ),
                    }
                )
        wt = item.get("weight_dtype")
        if isinstance(wt, str) and wt not in AXERA_WEIGHT_DOMAINS:
            violations.append(
                {
                    "rule": "invalid_weight_domain",
                    "location": f"regional_configs[{idx}]",
                    "detail": f"Unsupported weight domain {wt} in regional_configs[{idx}].",
                }
            )

    stats = data.get("activation_stats")
    macs_by_domain: dict[str, float] = {}
    total_macs = 0.0
    if isinstance(stats, list):
        for entry in stats:
            if not isinstance(entry, dict):
                continue
            dom = entry.get("recommended_domain")
            if isinstance(dom, str):
                domain_counts[dom] = domain_counts.get(dom, 0) + 1
            macs_val = _finite_number(entry.get("macs"))
            if macs_val is not None and macs_val > 0:
                total_macs += macs_val
                dom_key = dom if isinstance(dom, str) else (global_act or "unknown")
                macs_by_domain[dom_key] = macs_by_domain.get(dom_key, 0.0) + macs_val

    if violations:
        warnings.append(
            f"Found {len(violations)} AXERA quantization domain constraint issue(s); "
            "review profile_summary.constraint_violations before freezing s3.quant_config."
        )

    summary: dict[str, Any] = {
        "global_activation_domain": global_act,
        "global_weight_domain": global_weight,
        "recommended_activation_eps": (
            recommended_activation_eps(global_act) if global_act else RECOMMENDED_ACT_EPS_LOWBIT
        ),
        "regional_config_count": len(regional_list),
        "domain_distribution": domain_counts,
        "constraint_violations": violations,
        "advisory_warnings": warnings,
    }
    if total_macs > 0:
        low_bit_macs = sum(
            val for dom, val in macs_by_domain.items() if dom in ("U4", "U8", "S8")
        )
        summary["cost_profile"] = {
            "total_macs": round(total_macs, 3),
            "macs_by_domain": {k: round(v, 3) for k, v in sorted(macs_by_domain.items())},
            "low_bit_macs_ratio": round(low_bit_macs / total_macs, 4),
        }
    return data | {"profile_summary": summary}


def validate_error_profile(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and enrich an s5.error_profile result with decomposition & outlier audits."""
    warnings: list[str] = []
    findings: list[dict[str, Any]] = []
    existing_findings = data.get("findings")
    if isinstance(existing_findings, list):
        findings.extend(
            item if isinstance(item, dict) else {"code": str(item)} for item in existing_findings
        )

    # 1. Reference model isolation & hash binding audit
    ref = data.get("reference_model")
    ref_isolated = True
    if isinstance(ref, dict):
        if ref.get("isolated") is False:
            ref_isolated = False
            msg = (
                "FP32 reference model was not isolated from the prepared/QAT model "
                "(shared parameters risk mutating FP32 reference weights)."
            )
            warnings.append(msg)
            findings.append({"code": "adapter_error_profile_ref_not_isolated", "message": msg})
        if not isinstance(ref.get("sha256"), str) or not ref["sha256"].strip():
            warnings.append(
                "Reference model sha256 is missing; bind the FP32 reference checkpoint hash "
                "to prevent mixing reference protocols."
            )

    # 2. Three-stage decomposition (weight drift vs fake-quant residual vs export/convert gap)
    decomposition: dict[str, Any] = {}
    stages = data.get("three_stage")
    if isinstance(stages, dict):
        fp32 = _finite_number(stages.get("fp32_metric"))
        exact = _finite_number(stages.get("qat_exact_float_metric"))
        prepared = _finite_number(stages.get("qat_prepared_metric"))
        converted = _finite_number(stages.get("converted_metric"))
        if fp32 is not None and exact is not None:
            decomposition["weight_drift_delta"] = round(exact - fp32, 6)
        if exact is not None and prepared is not None:
            decomposition["fake_quant_residual_delta"] = round(prepared - exact, 6)
        if prepared is not None and converted is not None:
            decomposition["prepared_converted_gap"] = round(converted - prepared, 6)
        if fp32 is not None and prepared is not None:
            decomposition["total_qat_delta"] = round(prepared - fp32, 6)

    # 3. Host CPU vs CUDA pre/postprocess split
    host_split = data.get("host_device_split")
    host_delta = None
    if isinstance(host_split, dict):
        host_delta = _finite_number(host_split.get("host_postprocess_delta"))
        if host_delta is not None and abs(host_delta) > 0.0:
            warnings.append(
                f"Host pre/postprocess CPU vs CUDA delta detected ({host_delta:+.6f}); "
                "treat as host numerical difference rather than model quantization error."
            )

    # 4. Activation range / outlier / scalar constant / domain / scale_floor / qparam_source audit
    outlier_candidates: list[dict[str, Any]] = []
    scalar_constant_warnings: list[dict[str, Any]] = []
    domain_warnings: list[str] = []
    scale_floor_hits: list[dict[str, Any]] = []
    qparam_source_counts: dict[str, int] = {}
    qparam_non_ptq: list[dict[str, Any]] = []
    total_range_entries = 0
    range_report = data.get("activation_range_report")
    if isinstance(range_report, list):
        for entry in range_report:
            if not isinstance(entry, dict):
                continue
            total_range_entries += 1
            key = str(entry.get("producer_key") or entry.get("key") or entry.get("name") or "")
            domain = str(entry.get("domain") or "")
            op_type = str(entry.get("op_type") or "")
            role = str(entry.get("quantizer_role") or "activation")

            ratio = _finite_number(entry.get("raw_to_q001_ratio"))
            if ratio is None:
                raw_min = _finite_number(entry.get("raw_min"))
                raw_max = _finite_number(entry.get("raw_max"))
                q_lo = _finite_number(entry.get("q001"))
                q_hi = _finite_number(entry.get("q999"))
                if (
                    raw_min is not None
                    and raw_max is not None
                    and q_lo is not None
                    and q_hi is not None
                ):
                    q_span = max(q_hi - q_lo, 1e-12)
                    ratio = (raw_max - raw_min) / q_span
            if ratio is not None and ratio >= OUTLIER_RATIO_THRESHOLD:
                outlier_candidates.append(
                    {
                        "key": key,
                        "op_type": op_type,
                        "quantizer_role": role,
                        "domain": domain,
                        "raw_to_q001_ratio": round(ratio, 3),
                    }
                )

            clip_frac = _finite_number(entry.get("clip_frac")) or 0.0
            if entry.get("is_scalar_constant") is True and clip_frac > 0.0:
                scalar_constant_warnings.append(
                    {
                        "key": key,
                        "op_type": op_type,
                        "clip_frac": round(clip_frac, 6),
                        "detail": (
                            "Scalar constant tensor is attached to an activation FakeQuantize "
                            "and being clipped; fold or exclude scalar constants from fake-quant."
                        ),
                    }
                )

            zp = _finite_number(entry.get("zero_point"))
            qscheme = str(entry.get("qscheme") or "")
            is_symmetric = entry.get("is_symmetric") is True or qscheme.endswith(
                ("per_tensor_symmetric", "per_channel_symmetric")
            )
            symmetric_zp_mismatch = (
                entry.get("symmetric_zero_point_mismatch") is True
                or (is_symmetric and zp is not None and abs(zp) > 1e-6)
            )
            if symmetric_zp_mismatch:
                domain_warnings.append(
                    f"{key or 'module'}: symmetric {domain or 'activation'} quantizer has "
                    f"non-zero zero_point={zp}; FakeQuantize forces zero_point=0 in forward, "
                    "so the effective range is centered at zero. Compute scale from "
                    "max(|lo|,|hi|)/qmax and zero_point=0 when applying quantile clips, "
                    "then symmetrize before export."
                )
            elif domain == "S16" and zp is not None and zp != 0.0:
                domain_warnings.append(
                    f"{key or 'module'}: S16 activation has non-zero zero_point={zp}; "
                    "symmetrize before export."
                )
            if domain == "U4" and op_type and op_type not in U4_ALLOWED_OPS:
                domain_warnings.append(
                    f"{key or 'module'}: U4 activation on {op_type} violates AXERA_QUANT_SPEC."
                )

            scale_val = _finite_number(entry.get("scale"))
            obs_eps = _finite_number(entry.get("observer_eps"))
            ratio_eps = _finite_number(entry.get("scale_to_eps_ratio"))
            if ratio_eps is None and scale_val is not None and obs_eps is not None and obs_eps > 0.0:
                ratio_eps = scale_val / obs_eps
            hit_floor = entry.get("scale_floor_hit") is True or (
                ratio_eps is not None and ratio_eps <= 1.001
            )
            if hit_floor and entry.get("is_scalar_constant") is not True:
                scale_floor_hits.append(
                    {
                        "key": key,
                        "domain": domain,
                        "scale": scale_val,
                        "observer_eps": obs_eps,
                        "scale_to_eps_ratio": round(ratio_eps, 6) if ratio_eps is not None else None,
                    }
                )

            qparam_source = entry.get("qparam_source")
            if isinstance(qparam_source, str) and qparam_source.strip():
                src = qparam_source.strip()
                qparam_source_counts[src] = qparam_source_counts.get(src, 0) + 1
                if src != "ptq":
                    qparam_non_ptq.append({"key": key, "domain": domain, "qparam_source": src})

    outlier_candidates.sort(key=lambda item: item["raw_to_q001_ratio"], reverse=True)
    if scalar_constant_warnings:
        warnings.append(
            f"Detected {len(scalar_constant_warnings)} clipped scalar-constant FakeQuantize "
            "module(s) (e.g., attention 1/sqrt(d)); exclude or fold constants."
        )
    if scale_floor_hits:
        hit_rate = len(scale_floor_hits) / max(total_range_entries, 1)
        warnings.append(
            f"Detected {len(scale_floor_hits)}/{total_range_entries} ({hit_rate:.1%}) "
            "activation quantizer(s) hitting observer eps scale floor; check observer eps, "
            "low-amplitude activations, or overly aggressive range clipping."
        )
    if qparam_source_counts and qparam_non_ptq:
        sources_desc = ", ".join(f"{k}={v}" for k, v in sorted(qparam_source_counts.items()))
        warnings.append(
            f"Non-PTQ qparam_source detected ({sources_desc}); audit whether histogram "
            "recalibration or LSQ scale updates intentionally overrode PTQ qparams."
        )
    warnings.extend(domain_warnings)

    # 5. Optional prepared-graph boundary quantizer audit & cost-aware group ablation
    boundary_audit = data.get("boundary_audit")
    unprotected_boundaries: list[dict[str, Any]] = []
    if isinstance(boundary_audit, dict):
        raw_ub = boundary_audit.get("unprotected_highbit_boundaries")
        if isinstance(raw_ub, list):
            unprotected_boundaries = [item for item in raw_ub if isinstance(item, dict)]
    elif isinstance(boundary_audit, list):
        unprotected_boundaries = [item for item in boundary_audit if isinstance(item, dict)]

    if unprotected_boundaries:
        sample_ops = sorted(
            {str(item.get("producer_op") or "op") for item in unprotected_boundaries[:8]}
        )
        warnings.append(
            f"Detected {len(unprotected_boundaries)} low-bit quantizer(s) feeding high-bit "
            f"blocks across boundary ops ({', '.join(sample_ops)}); explicitly include upstream "
            "residual/join producers (e.g. Add/Concat) in the 16-bit region so block inputs are "
            "not bottlenecked by an 8-bit boundary quantizer."
        )

    high_leverage_promote: list[dict[str, Any]] = []
    safe_to_demote: list[dict[str, Any]] = []
    group_ablations = data.get("group_ablation_results")
    if isinstance(group_ablations, list):
        for item in group_ablations:
            if not isinstance(item, dict):
                continue
            direction = str(item.get("direction") or item.get("action") or "")
            delta = _finite_number(item.get("delta"))
            if delta is None:
                continue
            macs_val = _finite_number(item.get("macs"))
            group_name = str(item.get("group") or item.get("key") or "")
            if direction in ("promote_16bit", "disable") and delta > 0.05:
                entry_rec: dict[str, Any] = {
                    "group": group_name,
                    "direction": direction,
                    "delta": round(delta, 6),
                    "macs": round(macs_val, 3) if macs_val is not None else None,
                    "zero_mac": bool(macs_val is not None and macs_val <= 0.0),
                }
                if macs_val is not None and macs_val > 0.0:
                    entry_rec["delta_per_gmac"] = round(delta / (macs_val / 1e9), 6)
                high_leverage_promote.append(entry_rec)
            elif direction == "demote_8bit" and delta >= -0.05 and (macs_val or 0.0) > 0.0:
                safe_to_demote.append(
                    {
                        "group": group_name,
                        "direction": direction,
                        "delta": round(delta, 6),
                        "macs": round(macs_val or 0.0, 3),
                    }
                )
        high_leverage_promote.sort(
            key=lambda x: (1 if x["zero_mac"] else 0, x["delta"]), reverse=True
        )
        safe_to_demote.sort(key=lambda x: x["macs"], reverse=True)

    # 6. Next-action hints
    next_actions: list[str] = []
    if not ref_isolated:
        next_actions.append("Rerun error profile with an isolated FP32 reference model instance.")
    if (
        "weight_drift_delta" in decomposition
        and "fake_quant_residual_delta" in decomposition
        and abs(decomposition["weight_drift_delta"])
        > abs(decomposition["fake_quant_residual_delta"])
    ):
        next_actions.append(
            "Weight drift dominates over fake-quant residual: inspect lr, distillation weight, "
            "observer/LSQ freeze schedule, or SWA window."
        )
    if (
        "prepared_converted_gap" in decomposition
        and abs(decomposition["prepared_converted_gap"]) > 0.05
    ):
        next_actions.append(
            "Prepared-to-Converted gap is significant: inspect export QDQ boundaries, "
            "S16/symmetric zero_point symmetrization, and bias unwrapping."
        )
    if outlier_candidates:
        next_actions.append(
            f"Evaluate isolated quantile-clipping ablation on top {min(len(outlier_candidates), 5)} "
            "outlier activation candidate(s) (keep softmax output and signed MatMul boundaries separate)."
        )
    if scale_floor_hits:
        next_actions.append(
            f"Inspect {len(scale_floor_hits)} quantizer(s) hitting observer eps scale floor "
            "and verify observer eps / activation amplitude before retraining."
        )
    if qparam_source_counts and qparam_non_ptq:
        next_actions.append(
            "Verify qparam_source provenance for non-PTQ quantizers (e.g. histogram_recalib / "
            "lsq_learned) against PTQ baseline before S6 export."
        )
    if unprotected_boundaries:
        next_actions.append(
            f"Audit {len(unprotected_boundaries)} low-bit -> high-bit boundary quantizer(s) and "
            "extend 16-bit regions to cover upstream residual/join producers before S5 retraining."
        )
    if high_leverage_promote:
        top_groups = ", ".join(item["group"] for item in high_leverage_promote[:3])
        next_actions.append(
            f"Prioritize promoting high-leverage low/zero-MAC group(s) ({top_groups}) to 16-bit "
            "(preserving symmetric S16 on MatMul/GridSample) before promoting heavy-MAC blocks."
        )
    if safe_to_demote:
        top_demote = ", ".join(item["group"] for item in safe_to_demote[:3])
        next_actions.append(
            f"Keep heavy-MAC low-sensitivity group(s) ({top_demote}) in 8-bit to maximize NPU "
            "speedup and preserve 8-bit nonlinear op behavior."
        )

    summary: dict[str, Any] = {
        "reference_isolated": ref_isolated,
        "three_stage_decomposition": decomposition,
        "host_postprocess_delta": host_delta,
        "outlier_clip_candidates": outlier_candidates,
        "scalar_constant_warnings": scalar_constant_warnings,
        "advisory_warnings": warnings,
        "next_actions": next_actions,
    }
    if scale_floor_hits:
        summary["scale_floor_hits"] = {
            "count": len(scale_floor_hits),
            "total_quantizers": total_range_entries,
            "hit_rate": round(len(scale_floor_hits) / max(total_range_entries, 1), 4),
            "samples": scale_floor_hits[:10],
        }
    if qparam_source_counts:
        summary["qparam_source_summary"] = {
            "counts": dict(sorted(qparam_source_counts.items())),
            "non_ptq_count": len(qparam_non_ptq),
            "sample_non_ptq": qparam_non_ptq[:10],
        }
    if unprotected_boundaries:
        summary["boundary_audit_summary"] = {
            "unprotected_highbit_boundary_count": len(unprotected_boundaries),
            "sample_boundaries": unprotected_boundaries[:10],
        }
    if high_leverage_promote or safe_to_demote:
        summary["cost_aware_recommendations"] = {
            "high_leverage_promote": high_leverage_promote[:10],
            "safe_to_demote": safe_to_demote[:10],
        }
    enriched = data | {"profile_summary": summary}
    if findings:
        enriched = enriched | {"findings": findings}
    return enriched
