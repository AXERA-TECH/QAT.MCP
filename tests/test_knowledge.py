import re
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from qat_mcp.core.config import Project
from qat_mcp.core.store import DomainError, hash_value
from qat_mcp.service import PACKAGE_PRACTICE, RUNNERS, Service
from qat_mcp.sfc.definition import Practice
from qat_mcp.sfc.knowledge import KnowledgeCatalog, KnowledgeQuery, failure_needs_agent_analysis

DEFAULT_TRAINING = {
    "seed": 0,
    "optimizer": "sgd",
    "lr": 2e-5,
    "weight_decay": 0.0005,
    "lr_scheduler": "linear",
    "batch": 64,
    "epochs": 50,
    "early_stop_patience": None,
    "augment": False,
    "observer_frozen": True,
    "dropout_frozen": True,
    "qat_validate": True,
}


@pytest.mark.parametrize(
    ("stage", "checkpoint", "finding", "entry"),
    [
        (
            "s1_env_setup",
            "s1.env",
            "s1_env_declared_deps_mismatch",
            "stages.s1_env_setup.environment_mismatch",
        ),
        (
            "s2_baseline_validation",
            "s2.baseline",
            "s2_baseline_protocol_mismatch",
            "stages.s2_baseline_validation.baseline_protocol",
        ),
        (
            "s2_baseline_validation",
            "s2.float_onnx",
            "s2_float_onnx_ort_failed",
            "stages.s2_baseline_validation.float_onnx_precheck",
        ),
        (
            "s3_prepare_ptq",
            "s3.structure_preflight",
            "s3_structure_qdq_risk",
            "structure.missing_qdq",
        ),
        ("s3_prepare_ptq", "s3.graph_alignment", "s3_structure_qdq_risk", "structure.missing_qdq"),
        ("s3_prepare_ptq", "s3.quant_config", "s3_structure_qdq_risk", "structure.missing_qdq"),
        ("s3_prepare_ptq", "s3.ptq_baseline", "s3_structure_qdq_risk", "structure.missing_qdq"),
        ("s4_structure_smoke", "s4.readiness_onnx", "s4_cat_partition", "structure.cat_partition"),
        ("s4_structure_smoke", "s4.structure", "s4_missing_qdq", "structure.missing_qdq"),
        (
            "s4_structure_smoke",
            "s4.smoke",
            "s4_smoke_loss_nonfinite",
            "structure.fake_quant_nonfinite",
        ),
        ("s5_qat", "s5.train_complete", "s5_loss_nonfinite", "stages.s5_qat.training_failure"),
        (
            "s6_export_final",
            "s6.final_export",
            "s6_quant_spec_verify_failed",
            "structure.quant_spec",
        ),
        (
            "s6_export_final",
            "s6.output_contract",
            "s6_training_branch_remaining",
            "structure.training_branches",
        ),
        (
            "s6_export_final",
            "s6.structure",
            "s6_reparameterization_not_fused",
            "structure.reparameterization",
        ),
        (
            "s6_export_final",
            "s6.pulsar2_config",
            "s6_pulsar2_config_invalid",
            "structure.pulsar2_config",
        ),
        (
            "s7_evaluate",
            "s7.sim_result",
            "s7_sim_performance_fail",
            "stages.s7_evaluate.evaluation_metrics",
        ),
    ],
)
def test_default_knowledge_matches_stage_failure(stage, checkpoint, finding, entry):
    practice = Practice.load(PACKAGE_PRACTICE, RUNNERS)
    catalog = KnowledgeCatalog.load(PACKAGE_PRACTICE.parent / "knowledge", practice)
    result = catalog.route(KnowledgeQuery(stage=stage, checkpoint=checkpoint, findings=[finding]))
    assert result["knowledge_refs"][0]["id"] == entry
    assert f"finding_match:{finding}" in result["knowledge_refs"][0]["reasons"]
    assert not failure_needs_agent_analysis(result["knowledge_refs"])


@pytest.mark.parametrize(
    ("stage", "checkpoint", "selector", "value", "entry"),
    [
        (
            "s2_baseline_validation",
            "s2.knowledge_route",
            "structure_tags",
            "reparameterization",
            "reparameterization",
        ),
        ("s2_baseline_validation", "s2.knowledge_route", "structure_tags", "topk", "topk"),
        (
            "s3_prepare_ptq",
            "s3.readiness_torch",
            "symptoms",
            "dropout_probability_drift",
            "dropout",
        ),
        (
            "s3_prepare_ptq",
            "s3.ptq_baseline",
            "symptoms",
            "fake_quant_nonfinite",
            "fake_quant_nonfinite",
        ),
        ("s5_qat", "s5.train_complete", "symptoms", "dropout_probability_drift", "dropout"),
        ("s5_qat", "s5.train_complete", "symptoms", "fake_quant_nonfinite", "fake_quant_nonfinite"),
        ("s5_qat", "s5.train_complete", "symptoms", "topk_rank_instability", "topk"),
    ],
)
def test_knowledge_uses_structured_project_evidence(stage, checkpoint, selector, value, entry):
    practice = Practice.load(PACKAGE_PRACTICE, RUNNERS)
    catalog = KnowledgeCatalog.load(PACKAGE_PRACTICE.parent / "knowledge", practice)
    query = {"stage": stage, "checkpoint": checkpoint}
    generic = catalog.route(KnowledgeQuery(**query))
    assert f"structure.{entry}" not in {ref["id"] for ref in generic["knowledge_refs"]}
    assert failure_needs_agent_analysis(generic["knowledge_refs"])

    result = catalog.route(KnowledgeQuery(**query, **{selector: [value]}))
    assert result["knowledge_refs"][0]["id"] == f"structure.{entry}"
    assert not failure_needs_agent_analysis(result["knowledge_refs"])


def test_default_knowledge_has_s5_entry_guidance():
    practice = Practice.load(PACKAGE_PRACTICE, RUNNERS)
    catalog = KnowledgeCatalog.load(PACKAGE_PRACTICE.parent / "knowledge", practice)
    result = catalog.route(KnowledgeQuery(stage="s5_qat", checkpoint="s5.knowledge_route"))
    assert [ref["id"] for ref in result["knowledge_refs"]] == ["stages.s5_qat.entry"]
    assert not any(
        reason.startswith("practice_match:")
        for ref in result["knowledge_refs"]
        for reason in ref["reasons"]
    )
    assert result["suggested_parameters"] == DEFAULT_TRAINING
    assert result["parameter_sources"] == {
        key: {"entry": "stages.s5_qat.entry", "field": "training_defaults"}
        for key in DEFAULT_TRAINING
    }
    ranked = replace(
        catalog,
        entries=catalog.entries
        | {
            f"practices.fixture.entry_{index}": replace(
                catalog.entries["stages.s5_qat.entry"],
                id=f"practices.fixture.entry_{index}",
                metadata={"stages": ["s5_qat"], "practice_tags": ["fixture"], "priority": 10},
            )
            for index in range(6)
        },
    )
    family = ranked.route(
        KnowledgeQuery(stage="s5_qat", checkpoint="s5.knowledge_route", practice_tags=["fixture"])
    )
    assert len(family["knowledge_refs"]) == 5
    assert all(ref["id"].startswith("practices.fixture.") for ref in family["knowledge_refs"])
    assert family["suggested_parameters"] == DEFAULT_TRAINING
    assert family["parameter_sources"] == result["parameter_sources"]
    with_subflow = ranked.route(
        KnowledgeQuery(
            stage="s5_qat",
            subflow="s5.knowledge_route",
            checkpoint="s5.knowledge_route",
            practice_tags=["fixture"],
        )
    )
    assert with_subflow["knowledge_refs"] == family["knowledge_refs"]
    assert with_subflow["suggested_parameters"] == DEFAULT_TRAINING

    selected = catalog.route(
        KnowledgeQuery(
            stage="s5_qat", checkpoint="s5.best_checkpoint", findings=["s5_best_selection_invalid"]
        )
    )
    assert selected["knowledge_refs"][0]["id"] == "stages.s5_qat.best_selection"
    assert selected["knowledge_refs"][0]["snippet"].startswith("## 现象")
    failure_entry = catalog.entries["stages.s5_qat.training_failure"]
    with_failure_suggestion = replace(
        catalog,
        entries=catalog.entries
        | {
            failure_entry.id: replace(
                failure_entry,
                metadata=failure_entry.metadata | {"suggested_parameters": {"lr": 0.001}},
            )
        },
    )
    unrelated = with_failure_suggestion.route(
        KnowledgeQuery(
            stage="s5_qat", checkpoint="s5.train_complete", findings=["s5_resume_rejected"]
        )
    )
    assert failure_needs_agent_analysis(unrelated["knowledge_refs"])
    assert unrelated["suggested_parameters"] == {}
    matched = with_failure_suggestion.route(
        KnowledgeQuery(
            stage="s5_qat", checkpoint="s5.train_complete", findings=["s5_loss_nonfinite"]
        )
    )
    assert matched["suggested_parameters"] == {"lr": 0.001}


@pytest.fixture
def knowledge_project(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "practice.yaml").write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: s2_baseline_validation\n    name: Baseline\n    checkpoints:\n"
        "      s2.fixture: {runner: workspace, required: true, rules: [{id: source_rule}]}\n"
        "  - id: s5_qat\n    name: QAT\n    checkpoints:\n"
        "      s5.fixture: {runner: workspace, required: true}\n"
        "      s5.knowledge_route: {runner: knowledge, required: false}\n"
        "      s5.train_advice: {runner: train_advice, required: false}\n"
    )
    (tmp_path / "patch-recipes.yaml").write_text(
        "schema_version: 1\nrecipes: [{id: rotate, version: 1}]", encoding="utf-8"
    )
    (tmp_path / "finding-codes.yaml").write_text(
        "schema_version: 1\ncodes:\n"
        "  - {code: s2_env_unavailable, knowledge_topic: environment}\n"
        "  - {code: agent_rope_observed, knowledge_topic: environment}\n"
        "  - {code: adapter_no_topic}\n"
    )
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "inspect_rope.md").write_text("Verify the model graph.")
    project = tmp_path / "project.toml"
    project.write_text(
        "[project]\nid = 'fixture'\nroot = 'src'\npractice = 'practice.yaml'\nknowledge = 'knowledge'\n"
        "[model]\nid = 'fixture'\ntags = ['fixture-family']\nvariant = 'small'\n"
        "[profile]\nid = 'fixture'\n[profile.training_config]\nepochs = 8\n"
    )
    root = tmp_path / "knowledge"
    entry = root / "projects" / "fixture" / "rope.md"
    entry.parent.mkdir(parents=True)
    (root / "index.yaml").write_text(
        'pack_id: fixture-pack\nversion: "1.0.0"\nfiles:\n  - path: projects/fixture/rope.md\n'
    )
    (root / "tags.yaml").write_text(
        "models: [fixture-family]\nvariants: [small]\npractices: [fixture]\nprojects: [fixture]\n"
    )
    (root / "snippets").mkdir()
    (root / "snippets" / "validation.md").write_text("Reusable verification notes.")
    fields = {
        "id": "projects.fixture.rope",
        "title": "Fixture rotary embedding",
        "version": 3,
        "stages": ["s2_baseline_validation", "s5_qat"],
        "subflows": ["s2.fixture", "s5.knowledge_route"],
        "checkpoints": ["s2.fixture", "s5.knowledge_route"],
        "structure_tags": ["rope"],
        "model_tags": ["fixture-family"],
        "practice_tags": ["fixture"],
        "project_tags": ["fixture"],
        "symptoms": ["rope_candidate"],
        "rule_codes": ["source_rule"],
        "findings": ["s2_env_unavailable", "agent_rope_observed"],
        "recipes": ["rotate"],
        "suggested_parameters": {"batch": 4},
        "training_defaults": {"epochs": 50, "batch": 16, "lr": 1e-4},
        "qat_scope": {
            "include_modules": ["backbone"],
            "exclude_roles": ["postprocess"],
            "forward_change": True,
            "required_recipe": "rotate",
            "applies_to": {"model_tags": ["fixture-family"], "variants": ["small"]},
        },
        "prompt_id": "inspect_rope",
        "promote_to_rule": "s2.fixture/rope_confirmed",
        "priority": 5,
    }
    _write_entry(entry, fields)
    return project, entry, fields


def _write_entry(path: Path, fields: dict, body=None) -> None:
    if body is None:
        body = "## 现象\n输出变化。\n## 成因\n测试图重写。\n## 修复\n核对图输出。\n## 验证\n确认部署图输出。\n"
    path.write_text(
        "---\n" + yaml.safe_dump(fields) + "---\n" + body,
        encoding="utf-8",
    )


def test_v2_frontmatter_index_scope_and_training_advice(knowledge_project, monkeypatch):
    project, _, fields = knowledge_project
    service = Service(Project.load(project))
    entries = {item["id"]: item for item in service.knowledge.index()["entries"]}
    assert entries[fields["id"]]["frontmatter"] == fields
    assert service.knowledge.lint_warnings() == []

    result = service.knowledge_search(
        stage="s2_baseline_validation",
        checkpoint="s2.fixture",
        rule_codes=["source_rule"],
        findings=["s2_env_unavailable"],
    )
    assert result["knowledge_refs"][0]["version"] == 3
    assert {"rule_match:source_rule", "finding_match:s2_env_unavailable"} <= set(
        result["knowledge_refs"][0]["reasons"]
    )
    assert result["suggested_parameters"] == {"batch": 4}
    assert result["recommended_recipes"] == ["rotate"]
    (proposal,) = result["qat_scope_proposals"]
    assert re.fullmatch(r"qsp_[0-9a-f]{26}", proposal["proposal_id"])
    assert proposal["knowledge_id"] == fields["id"]
    assert proposal["exclude_modules"] == []
    assert proposal["required_recipe"] == "rotate"
    assert (
        service.adapter.select_qat_scope(
            service.adapter.qat_scope_plan(result["knowledge_refs"]),
            [proposal],
        )["selected_from"]
        == f"knowledge:{fields['id']}"
    )

    workspace = service.workspace_create()["workspace_id"]
    service.checkpoint_run(workspace, "s2.fixture")
    assert service.advance(workspace)["status"] == "passed"
    routed = service.checkpoint_run(workspace, "s5.knowledge_route")["data"]
    assert routed["suggested_parameters"] == DEFAULT_TRAINING | {"batch": 4, "lr": 1e-4}
    search = service.knowledge_search
    monkeypatch.setattr(service, "knowledge_search", lambda **query: search(**query, top_k=1))
    limited = service.checkpoint_run(workspace, "s5.knowledge_route", record=False)["data"]
    advice = service.checkpoint_run(workspace, "s5.train_advice")["data"]
    assert advice["suggested_training_config"] == DEFAULT_TRAINING | {
        "epochs": 8,
        "batch": 4,
        "lr": 1e-4,
    }
    assert {"parameter": "epochs", "suggested": 50, "selected": 8} in advice["conflicts"]
    assert advice["training_config_sha256"] == hash_value(advice["suggested_training_config"])
    assert advice["training_config_sources"]["batch"] == f"knowledge:{fields['id']}"
    assert advice["training_config_sources"]["lr"] == f"default:{fields['id']}"
    assert [ref["id"] for ref in advice["knowledge_refs"]] == [fields["id"]]
    origin = advice["knowledge_provenance"]
    assert origin == {
        "query_id": limited["query_id"],
        "knowledge_pack": service.knowledge.pack,
        "packs": service.knowledge.packs,
        "entry_versions": {fields["id"]: 3, "stages.s5_qat.entry": 1},
    }
    _, context = service.flow.checkpoint(workspace, "s5.train_advice")
    legacy = {key: value for key, value in advice.items() if key != "knowledge_provenance"}
    service.flow.record(workspace, "s5.train_advice", context["attempt_id"], "pass", legacy, [], {})
    _, context = service.flow.checkpoint(workspace, "s5.train_advice")
    assert service._formal_training_advice(context) == (advice, None)
    assert context["checks"]["s5.train_advice"]["data"] == legacy
    assert service.flow.status(workspace)["gate"]["required"] == ["s5.fixture"]


@pytest.mark.parametrize("setting", [None, 'epochs = "50"', 'optimizer = "rmsprop"', "seed = true"])
def test_profile_training_configuration_validates_types_and_records_sources(
    knowledge_project, setting
):
    project, _, _ = knowledge_project
    project.write_text(
        project.read_text()
        .replace("knowledge = 'knowledge'\n", "")
        .replace("epochs = 8", setting or "lr = 1e-4\nmosaic = false")
    )
    service = Service(Project.load(project))
    routed = service.knowledge_search(stage="s5_qat", checkpoint="s5.knowledge_route")
    if setting:
        with pytest.raises(DomainError, match="Invalid core training parameter") as exc:
            service.adapter.training_advice(routed, service.knowledge.training_schema)
        assert exc.value.code == "invalid_argument"
    else:
        advice = service.adapter.training_advice(routed, service.knowledge.training_schema)
        assert advice["suggested_training_config"] == DEFAULT_TRAINING | {
            "lr": 1e-4,
            "mosaic": False,
        }
        assert advice["training_config_extensions"] == ["mosaic"]
        assert advice["training_config_sources"] == dict.fromkeys(
            DEFAULT_TRAINING, "default:stages.s5_qat.entry"
        ) | {"lr": "profile", "mosaic": "profile"}
        assert advice["conflicts"] == [{"parameter": "lr", "suggested": 2e-5, "selected": 1e-4}]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("advice", "legacy field", "Unknown fields"),
        ("version", "3", "Invalid knowledge entry"),
        ("rule_codes", ["rule_typo"], "Unregistered rule_codes"),
        ("findings", ["s2_unknown"], "Unregistered Finding"),
        ("prompt_id", ["inspect_rope"], "Invalid prompt_id"),
        ("promote_to_rule", "s2.fixture", "Invalid promote_to_rule"),
        ("qat_scope", {"applies_to": {"variant": ["small"]}}, "Unknown fields"),
    ],
)
def test_invalid_v2_frontmatter(knowledge_project, field, value, message):
    project, entry, fields = knowledge_project
    _write_entry(entry, fields | {field: value})
    with pytest.raises(DomainError, match="Invalid knowledge catalog") as error:
        Service(Project.load(project))
    assert message in error.value.details["reason"]


def test_reference_lint_warns_without_rejecting_entry(knowledge_project):
    project, entry, fields = knowledge_project
    _write_entry(
        entry,
        fields
        | {
            "prompt_id": "missing_prompt",
            "recipes": ["missing_recipe"],
            "promote_to_rule": "s2.fixture/source_rule",
        },
    )
    warnings = Service(Project.load(project)).knowledge.lint_warnings()
    assert any("未注册 Prompt missing_prompt" in warning for warning in warnings)
    assert any("未注册 PatchRecipe missing_recipe" in warning for warning in warnings)
    assert any("晋升目标 s2.fixture/source_rule 已注册" in warning for warning in warnings)


@pytest.mark.parametrize("configured", [True, False])
def test_automatic_knowledge_route_uses_model_family(knowledge_project, configured):
    project, entry, _ = knowledge_project
    root = entry.parents[2]
    family = root / "practices/fixture/family.md"
    family.parent.mkdir(parents=True)
    _write_entry(
        family,
        {
            "id": "practices.fixture.family",
            "title": "Family constraints",
            "version": 1,
            "stages": ["s2_baseline_validation"],
            "practice_tags": ["fixture"],
        },
    )
    with (root / "index.yaml").open("a") as index:
        index.write("  - path: practices/fixture/family.md\n")
    if configured:
        project.write_text(
            project.read_text().replace("[model]", "[model]\npractice_tags = ['fixture']")
        )
    service = Service(Project.load(project))
    workspace = service.workspace_create()["workspace_id"]
    routed = service.flow.history(workspace, 0, 100)[-1]["payload"]
    assert routed["trigger"] == "stage_entered"
    family_refs = [
        ref for ref in routed["result"]["knowledge_refs"] if ref["id"] == "practices.fixture.family"
    ]
    if configured:
        (reference,) = family_refs
        assert "practice_match:fixture" in reference["reasons"]
    else:
        assert not family_refs
        assert all(
            not reason.startswith("practice_match:")
            for ref in routed["result"]["knowledge_refs"]
            for reason in ref["reasons"]
        )


@pytest.mark.parametrize("value", ['"fixture"', '["fixture", "fixture"]', '[" "]', "[1]"])
def test_invalid_project_practice_tags(knowledge_project, value):
    project, _, _ = knowledge_project
    project.write_text(project.read_text().replace("[model]", f"[model]\npractice_tags = {value}"))
    with pytest.raises(DomainError, match="model.practice_tags"):
        Project.load(project)


def test_stage_knowledge_requires_matching_directory(knowledge_project):
    project, entry, _ = knowledge_project
    root = entry.parents[2]
    misplaced = root / "stages/s5_qat/entry.md"
    misplaced.parent.mkdir(parents=True)
    _write_entry(
        misplaced,
        {
            "id": "stages.s5_qat.entry",
            "title": "Misplaced entry",
            "version": 1,
            "stages": ["s2_baseline_validation"],
        },
    )
    with (root / "index.yaml").open("a") as index:
        index.write("  - path: stages/s5_qat/entry.md\n")
    with pytest.raises(DomainError) as exc:
        Service(Project.load(project))
    assert "directory and stages selector disagree" in exc.value.details["reason"]


def test_knowledge_lint_warns_about_mixed_topics_missing_sections_and_parameter_misuse(
    knowledge_project,
):
    project, entry, fields = knowledge_project
    _write_entry(
        entry,
        fields
        | {
            "findings": ["s5_train_failed", "s5_best_selection_invalid", "adapter_no_topic"],
            "suggested_parameters": {"checkpoints": ["s5.fixture"]},
        },
        "## 验证\n确认结果。\n",
    )
    root = entry.parents[2]
    stage_entry = root / "stages/s5_qat/lint_fixture.md"
    stage_entry.parent.mkdir(parents=True)
    _write_entry(
        stage_entry,
        {
            "id": "stages.s5_qat.lint_fixture",
            "title": "Invalid core training parameters",
            "version": 1,
            "stages": ["s5_qat"],
            "training_defaults": {"epochs": "50", "mosaic": False},
            "suggested_parameters": {"optimizer": "rmsprop"},
        },
    )
    with (root / "index.yaml").open("a") as index:
        index.write("  - path: stages/s5_qat/lint_fixture.md\n")
    warnings = Service(Project.load(project)).knowledge.lint_warnings()
    assert any("Finding 混合多个诊断主题" in warning for warning in warnings)
    for section in ("现象", "成因", "修复"):
        assert any(f"缺少{section}小节" in warning for warning in warnings)
    assert any("suggested_parameters.checkpoints" in warning for warning in warnings)
    assert [warning for warning in warnings if "未登记 knowledge_topic" in warning] == [
        f"{fields['id']}: Finding adapter_no_topic 未登记 knowledge_topic"
    ]
    assert "stages.s5_qat.lint_fixture: training_defaults.epochs 不符合训练参数约束" in warnings
    assert "stages.s5_qat.lint_fixture: training_defaults.mosaic 未登记为核心训练参数" in warnings
    assert (
        "stages.s5_qat.lint_fixture: suggested_parameters.optimizer 不符合训练参数约束" in warnings
    )

    legacy = project.with_name("legacy.yaml")
    legacy.write_text(
        "- id: legacy.example\n  version: '1'\n  advice: Check the logs.\n"
        "  finding_codes: [s5_train_failed, adapter_no_topic]\n"
    )
    project.write_text(
        project.read_text().replace("knowledge = 'knowledge'", "knowledge = 'legacy.yaml'")
    )
    assert Service(Project.load(project)).knowledge.lint_warnings() == [
        "legacy.example: Finding adapter_no_topic 未登记 knowledge_topic"
    ]


def test_demucs_and_pulsar2_qdq_knowledge_routing():
    practice = Practice.load(PACKAGE_PRACTICE, RUNNERS)
    catalog = KnowledgeCatalog.load(PACKAGE_PRACTICE.parent / "knowledge", practice)
    assert catalog.lint_warnings() == []

    demucs_res = catalog.route(
        KnowledgeQuery(
            stage="s2_baseline_validation",
            checkpoint="s2.knowledge_route",
            practice_tags=["demucs"],
        )
    )
    assert any(item["id"] == "practices.demucs.entry" for item in demucs_res["knowledge_refs"])

    pulsar_res = catalog.route(
        KnowledgeQuery(
            stage="s4_structure_smoke",
            checkpoint="s4.pulsar2_compile",
            findings=["s4_pulsar2_compile_failed"],
            symptoms=["requant_nodes_present"],
        )
    )
    assert pulsar_res["knowledge_refs"][0]["id"] == "structure.pulsar2_qdq_load"

    fused_res = catalog.route(
        KnowledgeQuery(
            stage="s4_structure_smoke",
            checkpoint="s4.structure",
            findings=["s4_quant_spec_verify_failed"],
            structure_tags=["quantization-domain", "passive-op"],
        )
    )
    assert any(item["id"] == "structure.fused_patterns" for item in fused_res["knowledge_refs"])

    generic_op_res = catalog.route(
        KnowledgeQuery(
            stage="s4_structure_smoke",
            checkpoint="s4.structure",
            findings=["s4_special_op_boundary"],
            structure_tags=["graph-tracing", "quantization-domain"],
        )
    )
    assert any(
        item["id"] == "structure.pt2e_op_replacements" for item in generic_op_res["knowledge_refs"]
    )


def test_demucs_practice_overrides_s5_cnn_training_defaults():
    practice = Practice.load(PACKAGE_PRACTICE, RUNNERS)
    catalog = KnowledgeCatalog.load(PACKAGE_PRACTICE.parent / "knowledge", practice)
    routed = catalog.route(
        KnowledgeQuery(
            stage="s5_qat",
            checkpoint="s5.knowledge_route",
            practice_tags=["demucs"],
        )
    )
    assert routed["knowledge_refs"][0]["id"] == "practices.demucs.entry"
    assert routed["suggested_parameters"]["optimizer"] == "adamw"
    assert routed["suggested_parameters"]["observer_frozen"] is False
    assert routed["parameter_sources"]["optimizer"] == {
        "entry": "practices.demucs.entry",
        "field": "suggested_parameters",
    }
    assert routed["parameter_sources"]["observer_frozen"] == {
        "entry": "practices.demucs.entry",
        "field": "suggested_parameters",
    }
    assert routed["suggested_parameters"]["epochs"] == 50
    assert routed["parameter_sources"]["epochs"] == {
        "entry": "stages.s5_qat.entry",
        "field": "training_defaults",
    }


def test_accuracy_tuning_routes_on_s5_and_s7_metric_drops():
    practice = Practice.load(PACKAGE_PRACTICE, RUNNERS)
    catalog = KnowledgeCatalog.load(PACKAGE_PRACTICE.parent / "knowledge", practice)
    s5_routed = catalog.route(
        KnowledgeQuery(
            stage="s5_qat",
            checkpoint="s5.qat_eval",
            findings=["s5_metric_drop"],
        )
    )
    assert any(
        item["id"] == "stages.s5_qat.accuracy_tuning" for item in s5_routed["knowledge_refs"]
    )
    s5_symptom_routed = catalog.route(
        KnowledgeQuery(
            stage="s5_qat",
            checkpoint="s5.qat_eval",
            symptoms=["qat_validation_drift"],
        )
    )
    assert any(
        item["id"] == "stages.s5_qat.accuracy_tuning"
        for item in s5_symptom_routed["knowledge_refs"]
    )


def test_error_analysis_routes_on_s5_metric_drop_and_diagnose():
    practice = Practice.load(PACKAGE_PRACTICE, RUNNERS)
    catalog = KnowledgeCatalog.load(PACKAGE_PRACTICE.parent / "knowledge", practice)
    routed = catalog.route(
        KnowledgeQuery(
            stage="s5_qat",
            checkpoint="s5.diagnose",
            findings=["s5_metric_drop"],
        )
    )
    assert any(
        item["id"] == "stages.s5_qat.error_analysis" for item in routed["knowledge_refs"]
    )


def test_bit_reduction_knowledge_routes_generically_without_model_coupling():
    practice = Practice.load(PACKAGE_PRACTICE, RUNNERS)
    catalog = KnowledgeCatalog.load(PACKAGE_PRACTICE.parent / "knowledge", practice)
    entry = catalog.entries["structure.bit_reduction"]
    body = (PACKAGE_PRACTICE.parent / "knowledge" / entry.path).read_text(encoding="utf-8")
    assert "demucs" not in body.lower()
    for domain in ("U4", "S4", "U8", "S8", "U16", "S16"):
        assert domain in body
    routed = catalog.route(
        KnowledgeQuery(
            stage="s3_prepare_ptq",
            checkpoint="s3.quant_domain_profile",
            structure_tags=["quantization-domain"],
        )
    )
    assert any(
        item["id"] == "structure.bit_reduction"
        for item in routed["knowledge_refs"]
    )

