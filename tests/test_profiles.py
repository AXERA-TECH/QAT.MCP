"""Unit and MCP contract tests for qat_quant_domain_profile, qat_error_profile, and U4/S4 rules."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from qat_mcp.adapters.axera_profile import (
    RECOMMENDED_ACT_EPS_16BIT,
    RECOMMENDED_ACT_EPS_LOWBIT,
    recommend_activation_domain,
    validate_error_profile,
    validate_quant_domain_profile,
)
from qat_mcp.adapters.quant_spec_worker import analyze_qdq_redundancy
from qat_mcp.core.config import Project
from qat_mcp.server import _tool_result, make_tools
from qat_mcp.service import Service


def test_recommend_activation_domain_full_axera_matrix():
    # Throughput-first allows U4 on Conv, but falls back to U8 on unsupported ops like Softmax.
    conv_rec = recommend_activation_domain(
        {"min": 0.0, "max": 6.0},
        policy="throughput_first",
        candidates=("U4", "U8", "S8"),
        op_type="Conv",
    )
    assert conv_rec["recommended_domain"] == "U4"
    assert conv_rec["recommended_eps"] == RECOMMENDED_ACT_EPS_LOWBIT

    softmax_rec = recommend_activation_domain(
        {"min": 0.0, "max": 1.0},
        policy="throughput_first",
        candidates=("U4", "U8", "S8"),
        op_type="Softmax",
    )
    assert softmax_rec["recommended_domain"] == "U8"

    # Attention MatMul (act x act) forces symmetric signed S8/S16, never unsigned.
    mm_rec = recommend_activation_domain(
        {"min": 0.0, "max": 1.0},
        policy="accuracy_first",
        candidates=("U8", "U16", "S8", "S16"),
        op_type="MatMul",
        is_fused_linear=False,
    )
    assert mm_rec["recommended_domain"] == "S16"
    assert mm_rec["qscheme"] == "per_tensor_symmetric"
    assert mm_rec["requires_symmetric_signed"] is True
    assert mm_rec["recommended_eps"] == RECOMMENDED_ACT_EPS_16BIT

    # Fused linear MatMul(act, const_weight) + Add(bias) follows global domain, not attention rule.
    lin_rec = recommend_activation_domain(
        {"min": 0.0, "max": 4.0},
        policy="accuracy_first",
        candidates=("U8", "U16", "S8", "S16"),
        op_type="MatMul",
        is_fused_linear=True,
    )
    assert lin_rec["recommended_domain"] == "U16"
    assert lin_rec["requires_symmetric_signed"] is False

    # GridSample also enforces symmetric signed S8 when signed_op_dtype="S8".
    gs_rec = recommend_activation_domain(
        {"min": -2.0, "max": 2.0},
        policy="balanced",
        candidates=("U8", "S8"),
        op_type="GridSample",
        signed_op_dtype="S8",
    )
    assert gs_rec["recommended_domain"] == "S8"
    assert gs_rec["qscheme"] == "per_tensor_symmetric"


def test_validate_quant_domain_profile_valid_and_invalid_constraints():
    # Valid W4A8 config with symmetric S8 MatMul and U4 on Conv.
    valid = validate_quant_domain_profile(
        {
            "global_config": {"activation_dtype": "U8", "weight_dtype": "S4"},
            "regional_configs": [
                {"op_type": "Conv", "activation_dtype": "U4", "weight_dtype": "S4"},
                {
                    "op_type": "MatMul",
                    "activation_dtype": "S8",
                    "is_symmetric": True,
                    "is_fused_linear": False,
                },
                {
                    "op_type": "MatMul",
                    "activation_dtype": "U8",
                    "is_fused_linear": True,
                },
            ],
        }
    )
    summary = valid["profile_summary"]
    assert summary["constraint_violations"] == []
    assert summary["global_activation_domain"] == "U8"
    assert summary["global_weight_domain"] == "S4"
    assert summary["recommended_activation_eps"] == RECOMMENDED_ACT_EPS_LOWBIT

    # Invalid: 16-bit weight, asymmetric S16, U4 on Softmax, U8 on attention MatMul.
    invalid = validate_quant_domain_profile(
        {
            "global_config": {
                "activation_dtype": "S16",
                "is_symmetric": False,
                "weight_dtype": "S16",
                "activation_eps": 2**-12,
            },
            "regional_configs": [
                {"op_type": "Softmax", "activation_dtype": "U4"},
                {"op_type": "MatMul", "activation_dtype": "U8", "is_fused_linear": False},
            ],
        }
    )
    rules = {item["rule"] for item in invalid["profile_summary"]["constraint_violations"]}
    assert rules == {
        "s16_must_be_symmetric",
        "invalid_weight_domain",
        "u4_unsupported_op",
        "symmetric_signed_required",
    }
    assert any("2**-23" in msg for msg in invalid["profile_summary"]["advisory_warnings"])


def test_validate_error_profile_decomposition_outliers_and_isolation():
    enriched = validate_error_profile(
        {
            "reference_model": {"isolated": False, "sha256": ""},
            "three_stage": {
                "fp32_metric": 4.0,
                "qat_exact_float_metric": 3.5,
                "qat_prepared_metric": 3.3,
                "converted_metric": 3.2,
            },
            "host_device_split": {"host_postprocess_delta": 0.0227},
            "activation_range_report": [
                {
                    "producer_key": "aten.conv2d.default#1",
                    "op_type": "Conv",
                    "domain": "U16",
                    "raw_min": -10.0,
                    "raw_max": 10.0,
                    "q001": -1.0,
                    "q999": 1.0,
                },
                {
                    "producer_key": "aten.mul.Tensor#3",
                    "op_type": "Mul",
                    "domain": "U8",
                    "is_scalar_constant": True,
                    "clip_frac": 1.0,
                },
                {
                    "producer_key": "aten.matmul.default#2",
                    "op_type": "MatMul",
                    "domain": "S16",
                    "zero_point": 4,
                },
                {
                    "producer_key": "aten.add.Tensor#5",
                    "op_type": "Add",
                    "domain": "U4",
                },
                {
                    "producer_key": "aten.dropout.default#8",
                    "op_type": "Dropout",
                    "domain": "S8",
                    "qscheme": "torch.per_tensor_symmetric",
                    "zero_point": -127.0,
                },
            ],
        }
    )
    summary = enriched["profile_summary"]
    assert summary["reference_isolated"] is False
    assert summary["three_stage_decomposition"] == {
        "weight_drift_delta": -0.5,
        "fake_quant_residual_delta": -0.2,
        "prepared_converted_gap": -0.1,
        "total_qat_delta": -0.7,
    }
    assert summary["host_postprocess_delta"] == pytest.approx(0.0227)
    assert len(summary["outlier_clip_candidates"]) == 1
    assert summary["outlier_clip_candidates"][0]["key"] == "aten.conv2d.default#1"
    assert summary["outlier_clip_candidates"][0]["raw_to_q001_ratio"] == pytest.approx(10.0)
    assert len(summary["scalar_constant_warnings"]) == 1
    assert any(
        f.get("code") == "adapter_error_profile_ref_not_isolated"
        for f in enriched.get("findings", [])
    )
    assert any("S16" in w for w in summary["advisory_warnings"])
    assert any("U4" in w for w in summary["advisory_warnings"])
    assert any(
        "symmetric S8" in w and "zero_point" in w for w in summary["advisory_warnings"]
    )
    assert len(summary["next_actions"]) >= 3


def test_analyze_qdq_detects_u4_on_unsupported_op(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    def _build_u4_model(consumer_op: str, path: Path) -> None:
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4, 4])
        scale = helper.make_tensor("s", TensorProto.FLOAT, [], [0.1])
        zp = helper.make_tensor("zp", TensorProto.UINT4, [], [0])
        q = helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["xq"])
        dq = helper.make_node("DequantizeLinear", ["xq", "s", "zp"], ["xdq"])
        if consumer_op == "Conv":
            w = helper.make_tensor("w", TensorProto.FLOAT, [4, 4, 1, 1], [0.1] * 16)
            op = helper.make_node("Conv", ["xdq", "w"], ["y"])
            inits = [scale, zp, w]
        else:
            b = helper.make_tensor("b", TensorProto.FLOAT, [1], [1.0])
            op = helper.make_node("Add", ["xdq", "b"], ["y"])
            inits = [scale, zp, b]
        graph = helper.make_graph([q, dq, op], f"u4_{consumer_op}", [x], [y], initializer=inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
        onnx.save(model, path)

    conv_path = tmp_path / "u4_conv.onnx"
    add_path = tmp_path / "u4_add.onnx"
    _build_u4_model("Conv", conv_path)
    _build_u4_model("Add", add_path)

    conv_stats = analyze_qdq_redundancy(conv_path)
    assert conv_stats["dtype_counts"].get("UINT4") == 1
    assert conv_stats["u4_unsupported_op_inputs"] == 0

    add_stats = analyze_qdq_redundancy(add_path)
    assert add_stats["dtype_counts"].get("UINT4") == 1
    assert add_stats["u4_unsupported_op_inputs"] == 1
    assert any("UINT4" in w for w in add_stats["warnings"])


def _write_profile_project(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    (source / "profile_op.py").write_text(
        "import json, pathlib, sys\n"
        "req = json.loads(pathlib.Path(sys.argv[1]).read_text())\n"
        "mode = sys.argv[2]\n"
        "if mode == 's3':\n"
        "    payload = {\n"
        "        'passed': True,\n"
        "        'data': {\n"
        "            'request_echo': req,\n"
        "            'global_config': {'activation_dtype': 'U8', 'weight_dtype': 'S8'},\n"
        "            'regional_configs': [\n"
        "                {'op_type': 'MatMul', 'activation_dtype': 'S8', 'is_symmetric': True}\n"
        "            ],\n"
        "        },\n"
        "    }\n"
        "else:\n"
        "    payload = {\n"
        "        'passed': True,\n"
        "        'data': {\n"
        "            'request_echo': req,\n"
        "            'reference_model': {'isolated': True, 'sha256': 'a' * 64},\n"
        "            'three_stage': {\n"
        "                'fp32_metric': 90.0,\n"
        "                'qat_exact_float_metric': 89.5,\n"
        "                'qat_prepared_metric': 89.2,\n"
        "            },\n"
        "            'activation_range_report': [\n"
        "                {\n"
        "                    'producer_key': 'aten.relu.default#0',\n"
        "                    'op_type': 'Relu',\n"
        "                    'domain': 'U8',\n"
        "                    'raw_min': 0.0,\n"
        "                    'raw_max': 20.0,\n"
        "                    'q001': 0.0,\n"
        "                    'q999': 2.0,\n"
        "                }\n"
        "            ],\n"
        "        },\n"
        "    }\n"
        "pathlib.Path('check.json').write_text(json.dumps(payload))\n"
    )
    (source / "mapping.json").write_text('{"layer1": {"block": "stem", "branch": "main"}}\n')
    practice_path = tmp_path / "practice.yaml"
    practice_path.write_text(
        "id: test-profiles\n"
        "version: '1'\n"
        "stages:\n"
        "  - id: s3_prepare_ptq\n"
        "    name: S3\n"
        "    checkpoints:\n"
        "      s3.quant_domain_profile: {operation: s3.quant_domain_profile, required: false}\n"
        "      s3.done: {runner: workspace, required: true}\n"
        "  - id: s5_qat\n"
        "    name: S5\n"
        "    checkpoints:\n"
        "      s5.error_profile: {operation: s5.error_profile, required: false}\n"
        "      s5.done: {runner: workspace, required: true}\n"
    )
    project_toml = tmp_path / "project.toml"
    project_toml.write_text(
        "[project]\n"
        "id = 'demo'\n"
        "root = 'source'\n"
        f"python = {sys.executable!r}\n"
        "state_dir = 'state'\n"
        "practice = 'practice.yaml'\n"
        "[model]\n"
        "id = 'demo-net'\n"
        "[profile]\n"
        "id = 'balanced'\n"
        "[entrypoints]\n"
        "profile = 'profile_op.py'\n"
        "[operations.'s3.quant_domain_profile']\n"
        "entrypoint = 'profile'\n"
        "args = ['{profile_request}', 's3']\n"
        "[operations.'s5.error_profile']\n"
        "entrypoint = 'profile'\n"
        "args = ['{profile_request}', 's5']\n"
    )
    return project_toml


def _wait_job(service: Service, job_id: str) -> dict:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        info = service.job_status(job_id)
        if info["status"] in {"succeeded", "failed", "cancelled"}:
            return info
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish in time")


def test_mcp_profile_tools_end_to_end_and_schema_validation(tmp_path):
    project = Project.load(_write_profile_project(tmp_path))
    service = Service(project)
    tools = make_tools(service)

    assert "qat_quant_domain_profile" in tools
    assert "qat_error_profile" in tools

    ws_resp = _tool_result(service, tools, "qat_workspace_create", {})
    assert ws_resp["ok"] is True
    ws_id = ws_resp["data"]["workspace_id"]

    # Invalid domain rejected by JSON schema.
    bad_domain = _tool_result(
        service,
        tools,
        "qat_quant_domain_profile",
        {"workspace_id": ws_id, "candidate_activation_domains": ["U32"]},
    )
    assert bad_domain["ok"] is False
    assert bad_domain["error"]["code"] == "invalid_argument"

    # Calling S5 tool while in S3 returns entry_blocked.
    wrong_stage = _tool_result(service, tools, "qat_error_profile", {"workspace_id": ws_id})
    assert wrong_stage["ok"] is False
    assert wrong_stage["error"]["code"] == "entry_blocked"

    # Run S3 quant_domain_profile end-to-end.
    s3_job = _tool_result(
        service,
        tools,
        "qat_quant_domain_profile",
        {
            "workspace_id": ws_id,
            "policy": "balanced",
            "candidate_activation_domains": ["U4", "U8", "S8"],
            "candidate_weight_domains": ["S4", "S8"],
            "signed_op_dtype": "S8",
            "num_samples": 8,
        },
    )
    assert s3_job["ok"] is True
    job_id = s3_job["data"]["job_id"]
    assert _wait_job(service, job_id)["status"] == "succeeded"

    s3_check = _tool_result(
        service,
        tools,
        "qat_checkpoint_run",
        {"workspace_id": ws_id, "checkpoint": "s3.quant_domain_profile", "job_id": job_id},
    )
    assert s3_check["ok"] is True
    assert s3_check["data"]["status"] == "pass"
    assert s3_check["data"]["data"]["request_echo"]["candidate_weight_domains"] == ["S4", "S8"]
    assert s3_check["data"]["data"]["profile_summary"]["constraint_violations"] == []

    # Advance to S5 and run qat_error_profile end-to-end.
    assert _tool_result(
        service, tools, "qat_checkpoint_run", {"workspace_id": ws_id, "checkpoint": "s3.done"}
    )["ok"]
    adv = _tool_result(service, tools, "qat_flow_advance", {"workspace_id": ws_id})
    assert adv["ok"] is True
    assert adv["flow"]["current_stage"] == "s5_qat"

    # Path traversal in mapping_file must be rejected.
    bad_map = _tool_result(
        service,
        tools,
        "qat_error_profile",
        {"workspace_id": ws_id, "mapping_file": "../outside.json"},
    )
    assert bad_map["ok"] is False
    assert bad_map["error"]["code"] == "invalid_argument"

    s5_job = _tool_result(
        service,
        tools,
        "qat_error_profile",
        {
            "workspace_id": ws_id,
            "checkpoint": "best",
            "granularity": "block",
            "modes": ["three_stage", "activation_range"],
            "mapping_file": "mapping.json",
            "ablation_targets": [
                {"key": "aten.relu.default#0", "action": "clip_quantile", "quantile": 0.001}
            ],
        },
    )
    assert s5_job["ok"] is True
    s5_job_id = s5_job["data"]["job_id"]
    assert _wait_job(service, s5_job_id)["status"] == "succeeded"

    s5_check = _tool_result(
        service,
        tools,
        "qat_checkpoint_run",
        {"workspace_id": ws_id, "checkpoint": "s5.error_profile", "job_id": s5_job_id},
    )
    assert s5_check["ok"] is True
    assert s5_check["data"]["status"] == "pass"
    summary = s5_check["data"]["data"]["profile_summary"]
    assert summary["reference_isolated"] is True
    assert summary["three_stage_decomposition"]["weight_drift_delta"] == -0.5
    assert summary["three_stage_decomposition"]["fake_quant_residual_delta"] == -0.3
    assert summary["outlier_clip_candidates"][0]["key"] == "aten.relu.default#0"


def test_validate_quant_domain_profile_cost_profile_summary():
    res = validate_quant_domain_profile(
        {
            "global_config": {"activation_dtype": "U8", "weight_dtype": "S8"},
            "activation_stats": [
                {"name": "ffn.linear1", "recommended_domain": "U8", "macs": 27_000_000_000},
                {"name": "decoder.0", "recommended_domain": "U16", "macs": 6_000_000_000},
                {"name": "residual_add", "recommended_domain": "U16", "macs": 0},
                {"name": "attn.matmul", "recommended_domain": "S8", "macs": 7_000_000_000},
            ],
        }
    )
    cost = res["profile_summary"]["cost_profile"]
    assert cost["total_macs"] == pytest.approx(40_000_000_000.0)
    assert cost["macs_by_domain"]["U8"] == pytest.approx(27_000_000_000.0)
    assert cost["macs_by_domain"]["S8"] == pytest.approx(7_000_000_000.0)
    assert cost["macs_by_domain"]["U16"] == pytest.approx(6_000_000_000.0)
    assert cost["low_bit_macs_ratio"] == pytest.approx(0.85)


def test_validate_error_profile_boundary_audit_and_cost_aware_ablation():
    enriched = validate_error_profile(
        {
            "reference_model": {"isolated": True, "sha256": "b" * 64},
            "boundary_audit": {
                "total_scalar_quantizers": 12,
                "domain_counts": {"U8": 8, "U16": 4},
                "unprotected_highbit_boundaries": [
                    {
                        "quantizer": "activation_post_process_10",
                        "domain": "U8",
                        "producer_op": "aten.add.Tensor",
                        "via_passive_ops": ["aten.transpose.int"],
                        "consumer_quantizer": "activation_post_process_11",
                        "consumer_domain": "U16",
                        "consumer_path": "block.norm_out",
                    }
                ],
            },
            "group_ablation_results": [
                {
                    "group": "residual_adds",
                    "direction": "promote_16bit",
                    "delta": 2.03,
                    "macs": 0.0,
                    "num_quantizers": 22,
                },
                {
                    "group": "heavy_block",
                    "direction": "promote_16bit",
                    "delta": 0.45,
                    "macs": 10_000_000_000.0,
                    "num_quantizers": 40,
                },
                {
                    "group": "ffn_linear",
                    "direction": "demote_8bit",
                    "delta": -0.014,
                    "macs": 27_158_000_000.0,
                    "num_quantizers": 20,
                },
                {
                    "group": "sensitive_decoder",
                    "direction": "demote_8bit",
                    "delta": -1.48,
                    "macs": 17_000_000_000.0,
                    "num_quantizers": 69,
                },
            ],
        }
    )
    summary = enriched["profile_summary"]
    assert summary["boundary_audit_summary"]["unprotected_highbit_boundary_count"] == 1
    assert any("boundary" in w.lower() for w in summary["advisory_warnings"])

    recs = summary["cost_aware_recommendations"]
    assert recs["high_leverage_promote"][0]["group"] == "residual_adds"
    assert recs["high_leverage_promote"][0]["zero_mac"] is True
    assert recs["high_leverage_promote"][1]["group"] == "heavy_block"
    assert recs["high_leverage_promote"][1]["delta_per_gmac"] == pytest.approx(0.045)

    assert len(recs["safe_to_demote"]) == 1
    assert recs["safe_to_demote"][0]["group"] == "ffn_linear"
    assert any("residual_adds" in act for act in summary["next_actions"])
    assert any("ffn_linear" in act for act in summary["next_actions"])


def test_validate_error_profile_scale_floor_and_qparam_source_audit():
    enriched = validate_error_profile(
        {
            "reference_model": {"isolated": True, "sha256": "c" * 64},
            "activation_range_report": [
                {
                    "producer_key": "aten.layer_norm.default#0",
                    "domain": "U16",
                    "scale": 1.1920928955078125e-07,
                    "observer_eps": 1.1920928955078125e-07,
                    "scale_floor_hit": True,
                    "scale_to_eps_ratio": 1.0,
                    "qparam_source": "lsq_learned",
                },
                {
                    "producer_key": "aten.conv2d.default#1",
                    "domain": "U8",
                    "scale": 1e-7,
                    "observer_eps": 1e-7,
                    "qparam_source": "histogram_recalib",
                },
                {
                    "producer_key": "aten.relu.default#2",
                    "domain": "U8",
                    "scale": 0.02,
                    "observer_eps": 1e-7,
                    "scale_floor_hit": False,
                    "qparam_source": "ptq",
                },
                {
                    "producer_key": "const_scale#3",
                    "domain": "U8",
                    "scale": 1e-7,
                    "observer_eps": 1e-7,
                    "scale_floor_hit": True,
                    "is_scalar_constant": True,
                    "qparam_source": "ptq",
                },
            ],
        }
    )
    summary = enriched["profile_summary"]
    floor = summary["scale_floor_hits"]
    assert floor["count"] == 2
    assert floor["total_quantizers"] == 4
    assert floor["hit_rate"] == pytest.approx(0.5)
    assert {item["key"] for item in floor["samples"]} == {
        "aten.layer_norm.default#0",
        "aten.conv2d.default#1",
    }

    qsrc = summary["qparam_source_summary"]
    assert qsrc["counts"] == {"histogram_recalib": 1, "lsq_learned": 1, "ptq": 2}
    assert qsrc["non_ptq_count"] == 2
    assert any("scale floor" in w for w in summary["advisory_warnings"])
    assert any("qparam_source" in w for w in summary["advisory_warnings"])
    assert any("scale floor" in act for act in summary["next_actions"])
    assert any("qparam_source" in act for act in summary["next_actions"])


def test_s7_metric_references_and_convert_gap_hint(tmp_path):
    service = Service(Project.load(_write_profile_project(tmp_path)))
    checks = {
        "s2.baseline": {
            "check_id": "chk_s2",
            "evidence_refs": ["e2"],
            "data": {"protocol": "val", "metrics": {"si_sdr": 4.0}},
        },
        "s5.qat_eval": {
            "check_id": "chk_s5",
            "evidence_refs": ["e5"],
            "data": {"protocol": "val", "metrics": {"si_sdr": 3.8}},
        },
        "s6.convert_metrics": {
            "check_id": "chk_s6",
            "evidence_refs": ["e6"],
            "data": {"protocol": "val", "metrics": {"si_sdr": 3.75}},
        },
    }
    eval_data = {"protocol": "val", "metrics": {"si_sdr": 3.4}}
    refs = service._s7_metric_references(checks, eval_data)
    assert refs["convert_reference"]["check_id"] == "chk_s6"
    assert refs["comparisons"]["convert"]["status"] == "compared"
    assert refs["comparisons"]["convert"]["delta"]["si_sdr"] == pytest.approx(-0.35)

    context = {
        "handoffs": [{"checks": [{"checkpoint": k, **v} for k, v in checks.items()]}],
        "checks": {},
    }
    annotated = service._annotate_s7_baseline_warnings(context, dict(eval_data))
    assert annotated["convert_comparison"]["checkpoint"] == "s6.convert_metrics"
    assert annotated["convert_comparison"]["delta"]["si_sdr"] == pytest.approx(-0.35)
    assert "backend_lut_or_compiler_drift" in annotated["diagnostic_hints"]
    assert any(w["reason"] == "s6_to_s7_backend_drift" for w in annotated["metric_warnings"])


def test_s6_quant_domain_drift_advisory(tmp_path):
    from qat_mcp.sfc.definition import Checkpoint

    service = Service(Project.load(_write_profile_project(tmp_path)))
    check = Checkpoint(
        id="s6.final_export",
        required=True,
        runner=None,
        operation="export.final",
        after=(),
    )

    s4_check = {
        "checkpoint": "s4.structure_recheck",
        "check_id": "chk_s4_recheck",
        "data": {"qdq_redundancy": {"dtype_counts": {"UINT8": 100, "INT8": 50, "UINT16": 20}}},
    }
    context = {"handoffs": [{"checks": [s4_check]}], "checks": {}}

    drifted = service._annotate_s6_quant_domain_drift(
        context,
        check,
        {"qdq_redundancy": {"dtype_counts": {"UINT8": 120, "INT8": 50}}},
    )
    drift = drifted["quant_domain_drift"]
    assert drift["drifted"] is True
    assert drift["s4_checkpoint"] == "s4.structure_recheck"
    assert drift["removed_dtypes"] == ["UINT16"]
    assert drift["delta"]["UINT8"] == 20
    assert "quant_domain_drift" in drifted["diagnostic_hints"]

    stable = service._annotate_s6_quant_domain_drift(
        context,
        check,
        {"qdq_redundancy": {"dtype_counts": {"UINT8": 100, "INT8": 50, "UINT16": 20}}},
    )
    assert stable["quant_domain_drift"]["drifted"] is False
    assert "diagnostic_hints" not in stable
