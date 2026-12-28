"""Multi-input/multi-output QuantONNX export and validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import onnx

from qat_mcp.adapters.axera_quant_graph import graph_stats, repair_quant_onnx, save_onnx_model
from qat_mcp.adapters.fused_patterns import filter_violations, match_fused_patterns


def export_quant_onnx(
    module: Any,
    example_inputs: Any,
    *,
    input_names: list[str],
    output_names: list[str],
    path: Path,
    opset: int = 21,
    external_data_threshold: int = 32 * 1024 * 1024,
    patterns: list[str] | None = None,
) -> dict[str, Any]:
    """Export a PT2E converted module to ONNX opset 21 with external data and QDQ cleanup."""
    import torch

    torch.onnx.export(
        module,
        example_inputs,
        str(path),
        opset_version=opset,
        input_names=input_names,
        output_names=output_names,
        dynamo=True,
    )
    model = onnx.load(str(path))
    model = onnx.shape_inference.infer_shapes(model)
    save_onnx_model(model, path, external_data_threshold=external_data_threshold)
    stats = repair_quant_onnx(
        path,
        patterns=patterns,
        external_data_threshold=external_data_threshold,
    )
    return stats


def validate_quant_onnx(
    path: Path,
    *,
    verifier: Path | None = None,
    patterns: list[str] | None = None,
    check_value: bool = True,
) -> dict[str, Any]:
    """Run AXERA_QUANT_SPEC verification on a QuantONNX model with optional fused pattern filtering."""
    from qat_mcp.adapters.axera_vendor import bundle
    from qat_mcp.adapters.quant_spec_worker import bundled_findings

    model = onnx.load(str(path), load_external_data=False)
    resolved_verifier = verifier or (bundle("AXERA_QUANT_SPEC")[0] / "src" / "verify_qat_onnx.py")
    violations = bundled_findings(resolved_verifier, path) if check_value else []
    matches = match_fused_patterns(model, patterns) if patterns else []
    filtered, exceptions = (
        filter_violations(violations, matches) if patterns else (violations, [])
    )
    return {
        "ok": not any(item.get("severity") == "error" for item in filtered),
        "violations": filtered,
        "pattern_exceptions": exceptions,
        **graph_stats(model),
    }


__all__ = ["export_quant_onnx", "validate_quant_onnx"]
