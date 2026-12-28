"""Detached AXERA QuantONNX verification in the project Python environment."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile

REPORT = "qat-axera-quant-spec.json"


def file_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def job_file(folder: Path, name: str) -> Path:
    path = Path(name)
    if (
        path.is_absolute()
        or ".." in path.parts
        or not (folder / path).resolve().is_relative_to(folder)
    ):
        raise ValueError("Artifact must be relative to the job directory")
    return (folder / path).resolve()


def model_bindings(folder: Path, model_path: Path, declared: set[Path]) -> dict[str, str]:
    import onnx
    from onnx.external_data_helper import ExternalDataInfo, _get_all_tensors, uses_external_data

    model = onnx.load(model_path, load_external_data=False)
    paths = {model_path}
    for tensor in _get_all_tensors(model):
        if uses_external_data(tensor):
            name = ExternalDataInfo(tensor).location
            path = job_file(folder, (model_path.parent.relative_to(folder) / name).as_posix())
            if path not in declared:
                raise ValueError("External ONNX data must be declared as a job artifact")
            paths.add(path)
    return {path.relative_to(folder).as_posix(): file_hash(path) for path in sorted(paths)}


def bundled_findings(verifier: Path, model_path: Path) -> list[dict]:
    sys.path.insert(0, str(verifier.parent))
    import onnx
    from model_data import checker_result
    from pipeline import run_all_checks
    from verifier import Verifier

    model = onnx.load(model_path)
    return [
        asdict(item) for item in run_all_checks(Verifier(model, True), checker_result(model_path))
    ]


def external_findings(verifier: Path, model_path: Path) -> list[dict]:
    with TemporaryFile() as output:
        result = subprocess.run(
            [sys.executable, str(verifier), "-m", str(model_path), "-c"],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
        output.seek(max(0, output.tell() - 4096))
        detail = output.read().decode("utf-8", errors="replace")
    if result.returncode == 0:
        return []
    if result.returncode == 1:
        return [
            {
                "severity": "error",
                "rule": "quant_spec_verify",
                "message": detail,
                "location": "graph",
            }
        ]
    raise ValueError(f"Configured verifier returned exit code {result.returncode}")


def _apply_fused_patterns(
    model_path: Path, violations: list[dict], enabled: list[str]
) -> tuple[list[dict], list[dict]]:
    if not enabled or not violations:
        return violations, []
    import importlib.util

    import onnx

    spec = importlib.util.spec_from_file_location(
        "qat_mcp_fused_patterns", Path(__file__).with_name("fused_patterns.py")
    )
    if spec is None or spec.loader is None:
        return violations, []
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model = onnx.load(model_path, load_external_data=False)
    matches = module.match_fused_patterns(model, enabled)
    return module.filter_violations(violations, matches)


PASSIVE_QDQ_OPS = frozenset(
    {
        "Reshape",
        "Transpose",
        "Slice",
        "Squeeze",
        "Unsqueeze",
        "Expand",
        "Flatten",
        "Identity",
        "Gather",
        "Split",
        "Tile",
    }
)


def analyze_qdq_redundancy(model_path: Path) -> dict:
    """Compute advisory Q/DQ redundancy and quantization domain metrics on ONNX graph."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    from onnx.external_data_helper import uses_external_data

    model = onnx.load(model_path, load_external_data=False)
    graph = model.graph
    nodes = list(graph.node)
    total_nodes = len(nodes)
    dt_map = {
        2: "UINT8",
        3: "INT8",
        4: "UINT16",
        5: "INT16",
        6: "INT32",
        21: "UINT4",
        22: "INT4",
    }
    init_by_name = {init.name: init for init in graph.initializer}
    init_dtypes = {
        init.name: dt_map.get(init.data_type, str(init.data_type)) for init in graph.initializer
    }
    prod = {out: node for node in nodes for out in node.output}
    cons: dict[str, list] = {}
    for node in nodes:
        for inp in node.input:
            if inp:
                cons.setdefault(inp, []).append(node)

    def _is_nonzero_zp(init_name: str) -> bool:
        init = init_by_name.get(init_name)
        if init is None or uses_external_data(init):
            return False
        try:
            arr = numpy_helper.to_array(init)
            return bool(np.any(arr != 0))
        except Exception:  # noqa: BLE001
            return False

    q_count = 0
    dq_count = 0
    dq_to_q_direct = 0
    dq_to_identity_to_q = 0
    passive_boundary_q = 0
    passive_chain_qdq = 0
    fused_linear_bias_qdq = 0
    signed_s16_nonzero_zp = 0
    attention_matmul_count = 0
    attention_matmul_asymmetric_inputs = 0
    fused_linear_count = 0
    u4_unsupported_op_inputs = 0
    erf_count = 0
    instance_norm_count = 0
    dtype_counts: dict[str, int] = {}

    const_tensors: set[str] = set(init_dtypes) | {init.name for init in graph.initializer}
    constant_foldable_ops: list[str] = []

    for node in nodes:
        if node.op_type == "Add" and len(node.input) >= 2:
            mm_idx = next(
                (
                    idx
                    for idx in (0, 1)
                    if (p := prod.get(node.input[idx])) is not None and p.op_type == "MatMul"
                ),
                None,
            )
            if mm_idx is not None:
                bias_prod = prod.get(node.input[1 - mm_idx])
                if bias_prod is not None and bias_prod.op_type == "DequantizeLinear":
                    b_src = bias_prod.input[0] if bias_prod.input else ""
                    b_q = prod.get(b_src)
                    if b_src in init_dtypes or (
                        b_q is not None
                        and b_q.op_type == "QuantizeLinear"
                        and b_q.input
                        and b_q.input[0] in init_dtypes
                    ):
                        fused_linear_bias_qdq += 1
        if node.op_type in ("QuantizeLinear", "DequantizeLinear", "Identity"):
            if node.input and node.input[0] in const_tensors:
                const_tensors.update(o for o in node.output if o)
        elif node.input and all((not inp) or (inp in const_tensors) for inp in node.input):
            is_linear_weight_transpose = (
                node.op_type == "Transpose"
                and node.input[0] in prod
                and prod[node.input[0]].op_type == "DequantizeLinear"
                and len(prod[node.input[0]].input) > 1
                and any(a.name == "axis" for a in prod[node.input[0]].attribute)
            )
            if not is_linear_weight_transpose:
                constant_foldable_ops.append(node.op_type)
            const_tensors.update(o for o in node.output if o)

        if node.op_type == "Erf":
            erf_count += 1
        elif node.op_type == "InstanceNormalization":
            instance_norm_count += 1
        if node.op_type == "QuantizeLinear":
            q_count += 1
            if len(node.input) > 2:
                zp_name = node.input[2]
                dtype = init_dtypes.get(zp_name, "DYNAMIC")
                dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
                if dtype == "INT16" and _is_nonzero_zp(zp_name):
                    signed_s16_nonzero_zp += 1
            src = prod.get(node.input[0]) if node.input else None
            if src is not None and src.op_type in PASSIVE_QDQ_OPS:
                passive_boundary_q += 1
                q_out = node.output[0] if node.output else ""
                for dq in cons.get(q_out, []):
                    if dq.op_type == "DequantizeLinear" and dq.output and any(
                        c.op_type in PASSIVE_QDQ_OPS for c in cons.get(dq.output[0], [])
                    ):
                        passive_chain_qdq += 1
                        break
        elif node.op_type == "DequantizeLinear":
            dq_count += 1
            out = node.output[0] if node.output else ""
            for consumer in cons.get(out, []):
                if consumer.op_type == "QuantizeLinear" and consumer.input[0] == out:
                    dq_to_q_direct += 1
                elif consumer.op_type == "Identity" and consumer.output:
                    id_cons = cons.get(consumer.output[0], [])
                    if any(
                        c.op_type == "QuantizeLinear" and c.input[0] == consumer.output[0]
                        for c in id_cons
                    ):
                        dq_to_identity_to_q += 1

    def _trace_to_dq(tensor_name: str):
        cur = tensor_name
        seen: set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            p = prod.get(cur)
            if p is None:
                return None
            if p.op_type == "DequantizeLinear":
                return p
            if p.op_type in PASSIVE_QDQ_OPS and p.input:
                cur = p.input[0]
                continue
            return None
        return None

    def _is_const_branch(tensor_name: str) -> bool:
        if tensor_name in const_tensors:
            return True
        dq = _trace_to_dq(tensor_name)
        if dq is None or not dq.input:
            return False
        src = dq.input[0]
        if src in const_tensors:
            return True
        q_node = prod.get(src)
        return bool(
            q_node is not None
            and q_node.op_type == "QuantizeLinear"
            and q_node.input
            and q_node.input[0] in const_tensors
        )

    u4_allowed_ops = frozenset({"Conv", "ConvTranspose", "Gemm"})
    for node in nodes:
        if node.op_type == "DequantizeLinear" and len(node.input) > 2:
            dq_dtype = init_dtypes.get(node.input[2], "")
            if dq_dtype == "UINT4" and not _is_const_branch(node.input[0]) and node.output:
                for consumer in cons.get(node.output[0], []):
                    if (
                        consumer.op_type not in u4_allowed_ops
                        and consumer.op_type not in PASSIVE_QDQ_OPS
                        and consumer.op_type not in ("QuantizeLinear", "DequantizeLinear")
                    ):
                        u4_unsupported_op_inputs += 1
        if node.op_type != "MatMul" or len(node.input) < 2:
            continue
        in0_const = _is_const_branch(node.input[0])
        in1_const = _is_const_branch(node.input[1])
        if in0_const != in1_const:
            fused_linear_count += 1
            continue
        if in0_const and in1_const:
            continue
        attention_matmul_count += 1
        for inp in node.input[:2]:
            dq = _trace_to_dq(inp)
            if dq is None:
                continue
            zp_name = dq.input[2] if len(dq.input) > 2 else ""
            dtype = init_dtypes.get(zp_name, "")
            if dtype not in ("INT8", "INT16") or _is_nonzero_zp(zp_name):
                attention_matmul_asymmetric_inputs += 1

    qdq_node_ratio = round((q_count + dq_count) / total_nodes, 4) if total_nodes else 0.0
    warnings: list[str] = []
    back_to_back = dq_to_q_direct + dq_to_identity_to_q
    if back_to_back > 0:
        warnings.append(
            f"Detected {back_to_back} back-to-back Q/DQ chains "
            f"(DQ->Q={dq_to_q_direct}, DQ->Identity->Q={dq_to_identity_to_q}). "
            "Check PT2E QuantizationAnnotation for independent output_qspec + input_qspec_map "
            "without SharedQuantizationSpec, which creates duplicate FakeQuantize modules and "
            "inflates QAT training VRAM."
        )
    if q_count >= 20 and (qdq_node_ratio >= 0.6 or passive_boundary_q >= 10):
        warnings.append(
            f"High Q/DQ density ({q_count} Q/DQ pairs, {qdq_node_ratio:.1%} of graph nodes; "
            f"{passive_boundary_q} Q nodes after passive ops). Consider sharing quantization "
            "specs across passive ops and keeping native ops (e.g., F.gelu) fused where supported."
        )
    if erf_count > 0:
        warnings.append(
            f"Detected {erf_count} Erf node(s) (likely decomposed GELU). Standard ONNX "
            "opset 20+ and Pulsar2 natively support Gelu; keeping native F.gelu in PT2E "
            "and exporting standard Gelu avoids internal FakeQuantize/QDQ bloat and S16 Erf LUT issues."
        )
    if instance_norm_count >= 4:
        warnings.append(
            f"Detected {instance_norm_count} InstanceNormalization node(s) (check if decomposed "
            "from GroupNorm). Standard ONNX opset 21 and Pulsar2 natively support "
            "GroupNormalization; annotating aten.group_norm/native_group_norm directly avoids "
            "Reshape+InstanceNorm+Mul+Add Q/DQ bloat."
        )
    if passive_chain_qdq > 0:
        warnings.append(
            f"Detected {passive_chain_qdq} Q/DQ pair(s) inside passive-op chains "
            "(PassiveOp1 -> Q/DQ -> PassiveOp2). Per AXERA_QUANT_SPEC §6.6, passive chains "
            "must not insert internal Q/DQ; avoid attaching FakeQuantize on every passive hop "
            "in PT2E Quantizer and keep only one Q/DQ at the passive chain exit."
        )
    if constant_foldable_ops:
        sample_ops = ", ".join(sorted(set(constant_foldable_ops))[:5])
        warnings.append(
            f"Detected {len(constant_foldable_ops)} constant-only compute node(s) "
            f"({sample_ops}) that can be precomputed/folded as static buffers before PT2E "
            "prepare (e.g., positional embeddings, RoPE sin/cos, static masks, GridSample grids), "
            "eliminating unnecessary FakeQuantize/QDQ overhead."
        )
    if fused_linear_bias_qdq > 0:
        warnings.append(
            f"Detected {fused_linear_bias_qdq} fused MatMul+Add(bias) group(s) with no QDQ "
            "between MatMul and Add while bias goes through Q/DQ. Pulsar2 eliminate_dq_node() "
            "may drop the bias DQ; unwrap bias to a direct FP32 initializer via "
            "axera_quant_graph.repair_quant_onnx."
        )
    if signed_s16_nonzero_zp > 0:
        warnings.append(
            f"Detected {signed_s16_nonzero_zp} INT16 (S16) QuantizeLinear node(s) with non-zero "
            "zero_point. Pulsar2 AxQuantizedMatMul and signed S16 NPU paths require symmetric "
            "quantization (zero_point == 0); symmetrize signed activation quantizers before "
            "convert_pt2e/export (e.g., ax_quantizer_lsq.symmetrize_signed_activation_quantizers)."
        )
    if attention_matmul_asymmetric_inputs > 0:
        warnings.append(
            f"Detected {attention_matmul_asymmetric_inputs} activation-x-activation MatMul input "
            "edge(s) that are not symmetric signed (INT8/INT16 with zero_point == 0). Per "
            "AXERA_QUANT_SPEC §5.3 and Pulsar2 AxQuantizedMatMul, both activation inputs of "
            "MatMul must use symmetric S8/S16."
        )
    if u4_unsupported_op_inputs > 0:
        warnings.append(
            f"Detected {u4_unsupported_op_inputs} UINT4 (U4) activation input edge(s) feeding "
            "operator(s) outside Conv/ConvTranspose/Gemm. Per AXERA_QUANT_SPEC, U4 activation "
            "is only supported on Conv, ConvTranspose, and Gemm."
        )

    return {
        "total_nodes": total_nodes,
        "q_count": q_count,
        "dq_count": dq_count,
        "qdq_node_ratio": qdq_node_ratio,
        "dq_to_q_direct": dq_to_q_direct,
        "dq_to_identity_to_q": dq_to_identity_to_q,
        "passive_boundary_q": passive_boundary_q,
        "passive_chain_qdq": passive_chain_qdq,
        "fused_linear_bias_qdq": fused_linear_bias_qdq,
        "signed_s16_nonzero_zp": signed_s16_nonzero_zp,
        "attention_matmul_count": attention_matmul_count,
        "attention_matmul_asymmetric_inputs": attention_matmul_asymmetric_inputs,
        "fused_linear_count": fused_linear_count,
        "u4_unsupported_op_inputs": u4_unsupported_op_inputs,
        "constant_foldable_ops": len(constant_foldable_ops),
        "erf_count": erf_count,
        "instance_norm_count": instance_norm_count,
        "dtype_counts": dtype_counts,
        "warnings": warnings,
    }


def verify(
    folder: Path, project_result: Path, verifier: Path, revision: str, bundled: bool
) -> dict:
    report = {
        "available": True,
        "ok": None,
        "check_value": True,
        "commit": revision or None,
        "verifier": verifier.name,
        "verifier_sha256": file_hash(verifier),
        "violations": [],
    }
    result = json.loads(project_result.read_bytes())
    data = result.get("data", {})
    model = data.get("onnx") or {}
    if not isinstance(model, dict):
        raise TypeError("data.onnx must be an object")
    if any(
        values.get(key) is False
        for values in (data, model)
        for key in ("checker_ok", "ort_loadable")
    ):
        return report | {"skipped": "upstream_onnx_check_failed"}
    declared = {job_file(folder, name) for name in result.get("artifacts", [])}
    if model.get("path"):
        model_path = job_file(folder, model["path"])
        if model_path not in declared or model_path.suffix.lower() != ".onnx":
            raise ValueError("Deployment ONNX must be a declared job artifact")
    else:
        graphs = [path for path in declared if path.suffix.lower() == ".onnx"]
        if not graphs and result.get("passed") is False:
            return report | {"skipped": "export_failed_without_onnx"}
        if len(graphs) != 1:
            raise ValueError("Declare one deployment graph via data.onnx.path")
        model_path = graphs[0]
    bindings = model_bindings(folder, model_path, declared)
    relative = model_path.relative_to(folder).as_posix()
    if model.get("sha256") and model["sha256"] != bindings[relative]:
        raise ValueError("Deployment ONNX does not match the declared SHA-256")
    violations = (
        bundled_findings(verifier, model_path)
        if bundled
        else external_findings(verifier, model_path)
    )
    enabled_patterns = data.get("fused_patterns")
    pattern_exceptions: list[dict] = []
    if isinstance(enabled_patterns, list) and enabled_patterns:
        violations, pattern_exceptions = _apply_fused_patterns(
            model_path, violations, [str(item) for item in enabled_patterns]
        )
    qdq_redundancy = analyze_qdq_redundancy(model_path)
    if model_bindings(folder, model_path, declared) != bindings:
        raise ValueError("Deployment ONNX changed during verification")
    return report | {
        "ok": not any(item["severity"] == "error" for item in violations),
        "onnx": {"path": relative, "sha256": bindings[relative]},
        "inputs": bindings,
        "violations": violations,
        "pattern_exceptions": pattern_exceptions,
        "qdq_redundancy": qdq_redundancy,
    }


def main() -> None:
    if sys.argv[1] == "diagnose":
        structure = json.loads(Path(sys.argv[2]).read_bytes())
        report = structure.get("quant_spec", {})
        data = {
            "mode": "quant_spec_report",
            "checked": ["quant_spec_report"] if report else [],
            "quant_spec": report,
            "findings": structure.get("findings", []),
        }
        (Path(sys.argv[3]) / "check.json").write_text(
            json.dumps({"passed": True, "data": data}, ensure_ascii=False), encoding="utf-8"
        )
        return
    folder = Path(sys.argv[1]).resolve()
    output = folder / REPORT
    try:
        report = verify(
            folder,
            job_file(folder, sys.argv[2]),
            Path(sys.argv[3]),
            sys.argv[4],
            sys.argv[5] == "bundled",
        )
    except Exception as error:  # noqa: BLE001 - report failures from the verifier or ONNX loader
        traceback.print_exc(file=sys.stderr)
        report = {
            "available": True,
            "ok": False,
            "check_value": True,
            "violations": [],
            "error": "verifier_execution_failed",
            "error_type": type(error).__name__,
            "message": f"{type(error).__name__}: {error}"[:240],
        }
    with NamedTemporaryFile(dir=folder, mode="w", encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(report, handle, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
