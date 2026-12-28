"""Application service shared by MCP tool and resource handlers."""

from __future__ import annotations

import base64
import hashlib
import importlib.resources as importlib_resources
import json
import os
import re
import shutil
import subprocess
from functools import lru_cache, partial
from importlib.metadata import entry_points
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry
from referencing.exceptions import Unresolvable

from qat_mcp.adapters.axera import SPEC_REPORT, ArtifactOutputError, AxeraAdapter, uses_quant_spec
from qat_mcp.adapters.axera_patch import ToolchainCandidate, ToolchainPatchRecord
from qat_mcp.adapters.axera_profile import (
    validate_error_profile,
    validate_quant_domain_profile,
)
from qat_mcp.adapters.axera_runtime import (
    classify_environment_failure,
    environment,
    environment_dependencies,
    environment_fingerprint,
    environment_probe,
)
from qat_mcp.adapters.dataset_coverage import (
    CoverageError,
    manifest,
    split_evidence,
    verify_coverage,
)
from qat_mcp.adapters.fp32_structure import inspect_fp32_structure
from qat_mcp.core.config import CONFIG_PATCH_SCOPES, Project
from qat_mcp.core.jobs import ACTIVE_STATES, JobManager
from qat_mcp.core.store import (
    DomainError,
    confined,
    encode,
    file_hash,
    hash_value,
    id_path,
    locked,
    new_id,
    now,
    read_json,
    write_json,
)
from qat_mcp.core.workspace import WorkspaceManager, digest
from qat_mcp.sfc.definition import Checkpoint, Practice
from qat_mcp.sfc.flow import CheckStatus, FlowEngine
from qat_mcp.sfc.knowledge import KnowledgeCatalog, KnowledgeQuery, KnowledgeRouteResult, strings

RUNNERS = {
    "workspace",
    "environment",
    "environment_probe",
    "environment_dependencies",
    "dataset_path",
    "entrypoints",
    "toolchain",
    "convert_toolchain",
    "handoff",
    "knowledge",
    "qat_scope_plan",
    "train_advice",
    "deferred_findings",
    "evaluation_mode",
    "external",
}
PACKAGE_PRACTICE = Path(__file__).parent / "practice" / "practice.yaml"
ENTRYPOINT_ROLES = {"eval", "dataset", "export_float_onnx"}
PATCH_STAGES = {
    "model_forward": "s2_baseline_validation",
    "network_structure": "s2_baseline_validation",
    "framework_runtime": "s3_prepare_ptq",
    "export_pipeline": "s4_structure_smoke",
    "config": "s4_structure_smoke",
}
S3_CONFIG_SCOPES = ("pt2e_quantizer", "runtime")
DIAGNOSTIC_CHECKS = {
    "s3.knowledge_route": (
        "s3.readiness_torch",
        "s3.structure_preflight",
        "s3.graph_import",
        "s3.graph_alignment",
        "s3.quant_config",
        "s3.ptq_baseline",
    ),
    "s4.knowledge_route": (
        "s4.structure",
        "s4.readiness_onnx",
        "s4.smoke",
        "s4.structure_recheck",
        "s4.pulsar2_compile",
    ),
    "s6.knowledge_route": (
        "s6.final_export",
        "s6.output_contract",
        "s6.convert_metrics",
        "s6.structure",
        "s6.pulsar2_config",
        "s6.convert_axmodel",
    ),
}
ASSERTION_RUNNERS = {
    "workspace",
    "dataset_path",
    "entrypoints",
    "handoff",
}


def load_adapter(project: Project) -> AxeraAdapter:
    if project.adapter == "axera":
        return AxeraAdapter(project)
    matches = tuple(entry_points(group="qat_mcp.adapters", name=project.adapter))
    if len(matches) != 1:
        raise DomainError(
            "invalid_argument", "Project adapter must resolve to one installed entry point"
        )
    try:
        adapter = matches[0].load()
    except (ImportError, AttributeError) as error:
        raise DomainError(
            "invalid_argument", "Project adapter entry point could not be loaded"
        ) from error
    if not isinstance(adapter, type) or not issubclass(adapter, AxeraAdapter):
        raise DomainError(
            "invalid_argument", "Project adapter must implement the AXERA adapter contract"
        )
    return adapter(project)


def numeric_metric(value: Any) -> bool:
    return type(value) is int or (type(value) is float and isfinite(value))


class Service:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.read_only = os.environ.get("QAT_MCP_READ_ONLY") == "1"
        self.adapter = load_adapter(project)
        default_practice = Practice.load(PACKAGE_PRACTICE, RUNNERS)
        self.practice = (
            Practice.load(project.practice, RUNNERS) if project.practice else default_practice
        )
        self.requires_frozen_quant_config = any(
            "quant_config" in check.artifact_inputs
            for stage in self.practice.stages
            for check in stage.checkpoints.values()
        )
        self.knowledge = KnowledgeCatalog.load(
            PACKAGE_PRACTICE.parent / "knowledge",
            default_practice,
            project.knowledge,
            self.practice,
        )
        self._bind_state_dir()
        self.workspaces = WorkspaceManager(project)
        self.jobs = JobManager(project.state_dir, read_only=self.read_only)
        self.flow = FlowEngine(
            self.workspaces,
            self.practice,
            frozenset(self.adapter.operations()),
            self._knowledge_route,
            builtin_check=self._run_builtin,
            check_is_current=self._check_uses_active_toolchain,
            checkpoint_inputs=self._checkpoint_inputs,
            handoff_payload=self._handoff_payload,
            delivery_view=self._delivery_view,
            finding_codes=self.knowledge.finding_codes,
        )
        if not self.read_only:
            folder = project.state_dir / "knowledge"
            folder.mkdir(exist_ok=True)
            with locked(folder / "index.lock"):
                index = folder / "index.json"
                current = self.knowledge.index()
                if not index.exists() or index.read_bytes() != encode(current) + b"\n":
                    write_json(index, current)
            self.jobs.recover()

    def _bind_state_dir(self) -> None:
        self.project.state_dir.mkdir(parents=True, exist_ok=True)
        path = self.project.state_dir / "server.json"
        config = {
            "root": str(self.project.root),
            "adapter": self.project.adapter,
            "model": self.project.model,
            "profile": self.project.profile,
        }
        legacy = {
            "schema_version": 1,
            "project": self.project.id,
            "binding": hash_value(config | {"python": str(self.project.python)}),
        }
        model = {key: value for key, value in self.project.model.items() if key != "contract"}
        identity = legacy | {"schema_version": 2, "binding": hash_value(config | {"model": model})}
        with locked(self.project.state_dir / ".binding.lock"):
            if path.exists():
                previous = read_json(path)
                if previous not in (identity, legacy):
                    raise DomainError(
                        "invalid_argument", "State directory belongs to a different run"
                    )
                if previous == legacy and not self.read_only:
                    write_json(path, identity)
            elif not self.read_only:
                write_json(path, identity)

    def _checkpoint_inputs(self, check: Checkpoint, workspace: Path) -> dict[str, str | None]:
        if check.runner == "environment":
            return {
                "env_fingerprint": environment_fingerprint(
                    self.project.python_for(workspace),
                    workspace,
                    cuda=True,
                    env_keys=self.project.env_keys,
                )
            }
        if check.runner == "convert_toolchain":
            return {
                "env_fingerprint": environment_fingerprint(
                    self.adapter.axnn_python(workspace), workspace, cuda=False
                )
            }
        if check.runner == "entrypoints":
            return {"entrypoint_manifest": hash_value(self.project.entrypoints)}
        if check.id in {"s2.model_structure", "s2.baseline", "s2.qat_scope", "s2.patch_baseline"}:
            return {"contract_revision": hash_value(self.project.model.get("contract"))}
        return {}

    def workspace_create(self, mode: str = "auto", reuse: bool = True) -> dict[str, Any]:
        workspace = self.workspaces.create(mode, reuse=reuse)
        flow = self.flow.open(workspace["workspace_id"])
        return workspace | {"digest": flow["workspace_digest"]}

    def workspace_list(self) -> list[dict[str, Any]]:
        return [
            workspace | {"digest": self.flow.source_digest(workspace["workspace_id"])}
            for workspace in self.workspaces.list()
        ]

    def _require_idle_workspace(self, workspace_id: str) -> None:
        if any(job["status"] in ACTIVE_STATES for job in self.jobs.list(workspace_id)):
            raise DomainError("job_busy", "Workspace still has running or queued jobs")

    def workspace_close(self, workspace_id: str, confirm: bool = False) -> dict[str, Any]:
        if not confirm:
            raise DomainError("confirmation_required", "Closing a workspace requires confirmation")
        workspace = self.flow.close(
            workspace_id, partial(self._require_idle_workspace, workspace_id)
        )
        return workspace | {"digest": self.flow.source_digest(workspace_id)}

    def workspace_refresh(self, workspace_id: str, reason: str = "") -> dict[str, Any]:
        self._require_idle_workspace(workspace_id)
        return self.flow.refresh_source(workspace_id, reason=reason)

    def patch_import(
        self,
        workspace_id: str,
        action: str,
        scope: str | None = None,
        semantic_change: bool = False,
        paths: list[str] | None = None,
        reason: str = "",
        based_on_seq: int | None = None,
        confirm: bool = False,
        signer: str | None = None,
        signer_token: str | None = None,
        expires_at: int | None = None,
        config_scope: str | None = None,
    ) -> dict[str, Any]:
        policy = self._patch_policy(scope, semantic_change, config_scope)
        if action != "prepare" and policy["stage"] is None:
            raise DomainError("invalid_argument", "Choose the scope of the source modification")
        return self.flow.patch_import(
            workspace_id,
            action,
            partial(self._require_idle_workspace, workspace_id),
            **policy,
            paths=paths,
            reason=reason,
            based_on_seq=based_on_seq,
            confirm=confirm,
            signer=signer,
            signer_token=signer_token,
            expires_at=expires_at,
        )

    @staticmethod
    def _patch_policy(
        scope: str | None, semantic_change: bool, config_scope: str | None = None
    ) -> dict[str, Any]:
        if config_scope is not None and (
            scope != "config" or config_scope not in CONFIG_PATCH_SCOPES
        ):
            raise DomainError(
                "invalid_argument",
                "Invalid config_scope for patch",
                allowed_config_scopes=CONFIG_PATCH_SCOPES,
            )
        stage = PATCH_STAGES.get(scope)
        if scope == "config" and config_scope in S3_CONFIG_SCOPES:
            stage = "s3_prepare_ptq"
        model_patch = scope in {"model_forward", "network_structure"}
        if semantic_change and not model_patch:
            raise DomainError("invalid_argument", "Semantic changes belong to a model patch in S2")
        regression = (
            ("s2.weight_load", "s2.model_structure", "s2.equivalence") if model_patch else ()
        )
        if semantic_change:
            regression += ("s2.patch_baseline",)
        return {
            "stage": stage,
            "scope": scope,
            "config_scope": config_scope,
            "semantic_change": semantic_change,
            "required_checks": regression,
            "baseline_checkpoint": "s2.baseline" if model_patch else None,
        }

    def patch_plan(self, workspace_id: str, recipe_ids: list[str], reason: str) -> dict[str, Any]:
        recipes = self.project.patch_recipes
        if (
            not recipe_ids
            or len(set(recipe_ids)) != len(recipe_ids)
            or set(recipe_ids) - recipes.keys()
            or not reason.strip()
        ):
            raise DomainError("invalid_argument", "Provide registered patch recipes and a reason")
        definitions = [recipes[code] for code in recipe_ids]
        scopes = {(item["scope"], item.get("config_scope")) for item in definitions}
        if len(scopes) != 1:
            raise DomainError(
                "invalid_argument", "A patch plan requires a common scope and config_scope"
            )
        scope, config_scope = scopes.pop()
        semantic_change = any(item.get("semantic_change", False) for item in definitions)
        policy = self._patch_policy(scope, semantic_change, config_scope)
        if policy["stage"] is None:
            raise DomainError("invalid_argument", "A patch plan requires one supported scope")
        status = self.flow.status(workspace_id)
        if status["current_stage"] != policy["stage"]:
            raise DomainError("entry_blocked", "Patch recipes belong to a different stage")
        before = self.patch_import(workspace_id, "prepare")["pre_state_digest"]
        folder = self.workspaces.folder(workspace_id)
        source = confined(folder, Path("source/revisions") / before)
        root = confined(folder, Path("patches/plans"))
        root.mkdir(parents=True, exist_ok=True)
        pins = {}
        try:
            with TemporaryDirectory(dir=root) as temporary:
                candidate = Path(temporary) / "pkg"
                shutil.copytree(source, candidate, symlinks=True)
                env = {
                    key: value for key, value in os.environ.items() if not key.startswith("GIT_")
                }
                env["GIT_CEILING_DIRECTORIES"] = str(candidate.parent.resolve())
                for code, definition in zip(recipe_ids, definitions, strict=True):
                    diff = Path(definition["diff"]).read_bytes()
                    result = subprocess.run(
                        ["git", "apply", "--whitespace=nowarn", "-"],
                        cwd=candidate,
                        env=env,
                        input=diff,
                        capture_output=True,
                        timeout=30,
                        check=False,
                    )
                    if result.returncode:
                        raise DomainError(
                            "patch_conflict", "Registered recipe cannot be applied", recipe_id=code
                        )
                    pins[code] = hashlib.sha256(diff).hexdigest()
                after = digest(candidate)
                if before == after:
                    raise DomainError("patch_conflict", "Recipe has no source content changes")
                self.workspaces.snapshot_source(folder, after, source=candidate)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise DomainError(
                "patch_apply_failed", "Could not prepare the registered recipe"
            ) from error
        plan_id = new_id("plan")
        plan = {
            "workspace_id": workspace_id,
            "plan_id": plan_id,
            "recipe_sha256": pins,
            "scope": scope,
            **({"config_scope": config_scope} if config_scope is not None else {}),
            "semantic_change": semantic_change,
            "reason": reason,
            "pre_state_digest": before,
            "post_state_digest": after,
            "required_checks": list(policy["required_checks"]),
        }
        write_json(id_path(root, plan_id, "plan").with_suffix(".json"), plan)
        return plan

    def patch_apply(
        self, workspace_id: str, plan_id: str, *, dry_run: bool = False, **approval: Any
    ) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        root = confined(folder, Path("patches/plans"))
        path = confined(root, id_path(root, plan_id, "plan").with_suffix(".json"))
        if not path.is_file():
            raise DomainError("invalid_argument", "Patch plan does not exist")
        plan = read_json(path)
        return self.flow.patch_import(
            workspace_id,
            "preview" if dry_run else "import",
            partial(self._require_idle_workspace, workspace_id),
            **self._patch_policy(plan["scope"], plan["semantic_change"], plan.get("config_scope")),
            reason=plan["reason"],
            prepared_revision=plan["post_state_digest"],
            expected_before=plan["pre_state_digest"],
            plan_id=plan_id,
            recipe_hashes=plan["recipe_sha256"],
            **approval,
        )

    def patch_revert(
        self,
        workspace_id: str,
        patch_id: str,
        reason: str,
        *,
        dry_run: bool = False,
        **approval: Any,
    ) -> dict[str, Any]:
        patch = self.flow.status(workspace_id)["source_patch"]
        if not patch or patch["patch_id"] != patch_id:
            raise DomainError("stale_context", "Rollback requires the latest registered patch")
        # Previously registered config patches outside the enum had S4 as their owner.
        config_scope = patch.get("config_scope")
        policy = self._patch_policy(
            patch["scope"],
            patch.get("semantic_change", False),
            config_scope if config_scope in CONFIG_PATCH_SCOPES else None,
        )
        return self.flow.patch_import(
            workspace_id,
            "preview" if dry_run else "import",
            partial(self._require_idle_workspace, workspace_id),
            **(policy | {"config_scope": config_scope}),
            reason=reason,
            prepared_revision=patch["pre_state_digest"],
            expected_before=patch["post_state_digest"],
            reverts_patch=patch_id,
            **approval,
        )

    def checkpoint_run(
        self,
        workspace_id: str,
        checkpoint: str,
        job_id: str | None = None,
        record: bool = True,
        *,
        profile_request: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        check, context = self.flow.checkpoint(workspace_id, checkpoint)
        if self.read_only and (record or check.runner not in {"workspace", "handoff", "knowledge"}):
            raise DomainError(
                "unsupported_capability", "Checkpoint is unavailable in read-only mode"
            )
        workspace = Path(self.workspaces.get(workspace_id)["path"])
        predecessors = {name: context["checks"][name] for name in check.after}
        bindings = {name: result["check_id"] for name, result in predecessors.items()}
        files: list[Path] = []
        file_pins: dict[Path, str] = {}
        status: CheckStatus
        if check.runner:
            if check.runner == "external":
                raise DomainError(
                    "entry_blocked", "Use qat_checkpoint_record for external evidence"
                )
            if job_id is not None:
                raise DomainError(
                    "invalid_argument", "A built-in checkpoint does not consume a job"
                )
            if check.runner == "knowledge":
                passed, data = (
                    True,
                    {} if record else self.flow.preview_knowledge(context, checkpoint),
                )
            else:
                passed, data = self._run_builtin(check.runner, workspace_id, workspace, context)
            status = "pass" if passed else "fail"
        elif job_id is None:
            if not record:
                raise DomainError(
                    "invalid_argument", "Job-backed check requires a recorded operation"
                )
            return self.flow.submit_checkpoint(
                workspace_id,
                checkpoint,
                lambda selected, current: self._submit(
                    workspace_id,
                    current,
                    selected,
                    workspace,
                    profile_request=profile_request,
                ),
            )
        else:
            job = self.jobs.get(job_id)
            if (
                job["workspace_id"] != workspace_id
                or job["stage"] != context["current_stage"]
                or job["attempt_id"] != context["attempt_id"]
                or job["operation"] != check.operation
            ):
                raise DomainError("invalid_argument", "Job is not evidence for this checkpoint")
            if job.get("check_bindings", {}) != bindings:
                raise DomainError("stale_context", "Job used different checkpoint prerequisites")
            if "input_fingerprints" in job and job["input_fingerprints"] != self._checkpoint_inputs(
                check, workspace
            ):
                raise DomainError(
                    "stale_context", "Job used different environment or Contract inputs"
                )
            if job["status"] in {"queued", "starting", "running", "cancelling"}:
                return {"job_id": job_id, "status": job["status"]}
            delivery_inputs = job["plan"].get("artifact_bindings", {})
            if checkpoint == "s2.qat_scope":
                scope_plan = self.flow.fresh_pass(context, "s2.qat_scope_plan")
                plan_binding = delivery_inputs.get("qat_scope_plan")
                if plan_binding and (
                    not scope_plan or plan_binding["check_id"] != scope_plan["check_id"]
                ):
                    raise DomainError("stale_context", "Job used a different QAT scope plan")
            if check.artifact_inputs:
                evidence = self._available_checks(context, check)
                for role in check.artifact_inputs:
                    binding, _ = self.adapter.delivery_artifact(role, evidence)
                    if delivery_inputs.get(role) != binding:
                        raise DomainError(
                            "stale_context", "Job used a different delivery input", role=role
                        )
            toolchain_binding = None
            toolchain_revision = None
            if context["current_stage"] == "s3_prepare_ptq":
                patch = self.adapter.toolchain_patch(workspace)
                toolchain_revision = patch.active()
                toolchain_binding = job["plan"].get("input_hashes", {}).get(str(patch.marker))
                if patch.binding(toolchain_revision).get(str(patch.marker)) != toolchain_binding:
                    raise DomainError("stale_context", "Job used a different QAT.axera revision")
            folder = self.jobs.folder(job_id)
            if job["status"] != "succeeded":
                status, data = (
                    "error",
                    {"job_id": job_id, "status": job["status"], "exit_code": job.get("exit_code")},
                )
                terminal_result = folder / "result.json"
                if check.skip_on_error and terminal_result.is_file():
                    files = [terminal_result]
                stage = context["current_stage"].split("_", 1)[0]
                if job["status"] == "failed" and stage in {"s2", "s3", "s4", "s5", "s6", "s7"}:
                    failure = classify_environment_failure(
                        self.jobs.log_tail(job_id), workspace=workspace
                    )
                    if failure:
                        finding = {"code": f"{stage}_env_unavailable", "reason": failure}
                        data = data | {"findings": [finding]}
                    elif check.id == "s2.float_onnx":
                        data["findings"] = [{"code": "s2_float_onnx_export_failed"}]
            else:
                result_path = confined(folder, Path(job["plan"]["result_file"]))
                try:
                    result_bytes = result_path.read_bytes()
                    result = json.loads(result_bytes)
                    if not isinstance(result, dict) or type(result.get("passed")) is not bool:
                        raise ValueError
                    reported_data = result.get("data", {})
                    declared_files = result.get("artifacts", [])
                    if not isinstance(reported_data, dict) or not isinstance(declared_files, list):
                        raise TypeError
                    # Validate that the original result can be persisted as deterministic JSON.
                    encode(reported_data)
                    status, data = self.flow.validate_checkpoint_findings(
                        "pass" if result["passed"] else "fail", {**reported_data, "job_id": job_id}
                    )
                    artifacts = {confined(folder, Path(item)) for item in declared_files}
                    if status == "pass":
                        schema = job["plan"].get("result_schema")
                        if schema is not None and not Draft202012Validator(
                            schema, registry=Registry()
                        ).is_valid(reported_data):
                            raise ValueError
                        required = {
                            confined(folder, Path(item))
                            for item in job["plan"].get("required_artifacts", ())
                        }
                        if not required.issubset(artifacts):
                            raise ValueError
                    files = [result_path, *sorted(artifacts - {result_path})]
                    if any(not item.is_file() for item in files):
                        raise ValueError
                except (OSError, TypeError, Unresolvable, ValueError) as error:
                    if not check.skip_on_error:
                        raise DomainError(
                            "result_parse_failed",
                            "Job did not produce valid check evidence",
                            job_id=job_id,
                        ) from error
                    status, data, files = (
                        "error",
                        {"job_id": job_id, "status": "result_parse_failed"},
                        [],
                    )
                else:
                    if check.dataset_coverage:
                        data.pop("validated_coverage", None)
                        if status == "pass":
                            status, data = self._check_dataset_coverage(
                                check, context, data, folder, artifacts - {result_path}, file_pins
                            )
                        file_pins[result_path] = hashlib.sha256(result_bytes).hexdigest()
                    if status != "error" and uses_quant_spec(
                        check.operation, check.artifact_inputs
                    ):
                        status, data, files = self._record_quant_spec(
                            job, folder, status, data, files
                        )
                    if status != "error" and check.id in {"s6.final_export", "s6.structure"}:
                        data = self._annotate_s6_quant_domain_drift(context, check, data)
                    if check.artifact_outputs and status == "pass":
                        try:
                            outputs = self.adapter.validate_outputs(
                                check.artifact_outputs, data, folder, artifacts - {result_path}
                            )
                            if best := outputs.get("best_checkpoint"):
                                selection = self.adapter.validate_best_selection(
                                    predecessors.get("s5.train_complete"), best
                                )
                                data = data | {"best_selection": selection}
                        except ArtifactOutputError as error:
                            findings = data.get("findings")
                            findings = findings if isinstance(findings, list) else []
                            data = data | {
                                "findings": [
                                    *findings,
                                    {"code": error.finding_code, "message": str(error)},
                                ],
                            }
                            status = "fail"
                        else:
                            data = data | {"delivery_outputs": outputs}
                            file_pins.update(
                                {
                                    folder / output["path"]: output["sha256"]
                                    for output in outputs.values()
                                }
                            )
                    if check.id == "s3.quant_domain_profile" and status != "error":
                        data = validate_quant_domain_profile(data)
                    if check.id == "s5.error_profile" and status != "error":
                        data = validate_error_profile(data)
                        status, data = self.flow.validate_checkpoint_findings(status, data)
                    if check.id == "s5.qat_eval" and status == "pass":
                        status, data = self._evaluate_s5_qat_metrics(context, status, data)
                    if check.id == "s7.sim_result" and check.artifact_inputs and status == "pass":
                        status = "pass" if self._passes_evaluation(data.get("metrics")) else "fail"
                        if status == "fail":
                            findings = data.get("findings", [])
                            findings = findings if isinstance(findings, list) else []
                            data["findings"] = [*findings, {"code": "s7_sim_performance_fail"}]
                        data = self._annotate_s7_baseline_warnings(context, data)
            if toolchain_revision is not None:
                data = data | {
                    "qat_axera_binding": toolchain_binding,
                    "qat_axera_fingerprint": toolchain_revision["fingerprint"],
                    "qat_axera_patch_id": toolchain_revision["patch_id"],
                }
            if check.artifact_inputs:
                data = data | {"delivery_inputs": delivery_inputs}
            if check.id == "s2.dataset" and (dataset_path := job["plan"].get("dataset_path")):
                data.setdefault("dataset_path", dataset_path)
            if check.id == "s5.train_complete":
                snapshot = job["plan"].get("training_config")
                data.pop("training_config", None)
                data["training_config_bound"] = snapshot is not None
                if snapshot is not None:
                    path = confined(folder, self.project.state_dir / snapshot["path"])
                    try:
                        current = file_hash(path)
                    except OSError as error:
                        raise DomainError(
                            "stale_context", "Training configuration snapshot is unavailable"
                        ) from error
                    if current != snapshot["sha256"]:
                        raise DomainError(
                            "stale_context", "Training configuration snapshot changed"
                        )
                    file_pins[path] = current
                    if path not in files:
                        files.append(path)
                    data["training_config"] = snapshot
                if status == "pass":
                    diagnostics = self._train_complete_diagnostics(context, folder, data, snapshot)
                    if diagnostics:
                        data["training_diagnostics"] = diagnostics
            if checkpoint == "s2.qat_scope":
                data = data | {
                    "qat_scope_provenance": self._scope_provenance(
                        context, scope_plan, plan_binding
                    )
                }
        if not record:
            status, data = self.flow.validate_checkpoint_findings(status, data)
            return {"checkpoint": checkpoint, "status": status, "data": data}
        return self.flow.record(
            workspace_id,
            checkpoint,
            context["attempt_id"],
            status,
            data,
            files,
            bindings,
            file_pins=file_pins,
        )

    def _check_dataset_coverage(
        self,
        check: Checkpoint,
        context: dict[str, Any],
        data: dict[str, Any],
        folder: Path,
        artifacts: set[Path],
        pins: dict[Path, str],
    ) -> tuple[CheckStatus, dict[str, Any]]:
        mode = check.dataset_coverage
        field = "dataset_manifest" if mode == "splits" else "coverage_manifest"
        try:
            document, path, sha256 = manifest(folder, data.get(field), artifacts)
            if path in pins and pins[path] != sha256:
                raise CoverageError("Sample manifest changed after its hash was declared")
            details = {
                "mode": mode,
                "path": path.relative_to(self.project.state_dir).as_posix(),
                "sha256": sha256,
            }
            if mode == "splits":
                details.update(split_evidence(document))
                for split in ("train", "validation"):
                    count = details[split]["samples"]
                    reported = data.get(f"{split}_samples", count)
                    if type(reported) is not int or reported != count:
                        raise CoverageError(
                            f"{split} sample count disagrees with the declared manifest"
                        )
                    data = data | {f"{split}_samples": count}
            else:
                dataset = self._incoming_checks(context).get("s2.dataset", {})
                splits = dataset.get("data", {}).get("validated_coverage", {})
                if splits.get("mode") != "splits":
                    raise CoverageError("Run S2 with a verified training and validation manifest")
                verify_coverage(mode, document, data, splits)
                if (
                    check.id == "s7.sim_result"
                    and self._evaluation_settings().get("protocol", data["protocol"])
                    != data["protocol"]
                ):
                    raise CoverageError("Simulation protocol differs from the Profile")
                details["dataset_check_id"] = dataset["check_id"]
                details["validation"] = splits["validation"]
                if mode == "training":
                    details["train"] = splits["train"]
                    details["epochs"] = data["epochs"]
            pins[path] = sha256
        except CoverageError as error:
            evidence = data.get("evidence")
            data = data | {
                "evidence": (evidence if isinstance(evidence, dict) else {})
                | {
                    "reason": "dataset_coverage_invalid",
                    "message": str(error),
                }
            }
            return "fail", data
        return "pass", data | {"validated_coverage": details}

    def _record_quant_spec(
        self, job: dict, folder: Path, status: CheckStatus, data: dict, files: list[Path]
    ) -> tuple[CheckStatus, dict, list[Path]]:
        if not job["plan"].get("postprocess_argv"):
            raise DomainError(
                "stale_context", "Rerun the job to register AXERA QuantONNX verification"
            )
        path = confined(folder, Path(SPEC_REPORT))
        try:
            report = read_json(path)
            checked_inputs = report.get("inputs", {})
            if report.get("ok") is True:
                graph = report["onnx"]
                if checked_inputs.get(graph["path"]) != graph["sha256"]:
                    raise ValueError("Missing verified graph binding")
            for name, checksum in checked_inputs.items():
                artifact = confined(folder, Path(name))
                if artifact not in files or file_hash(artifact) != checksum:
                    raise DomainError(
                        "stale_context", "QuantONNX artifact changed after verification"
                    )
        except (OSError, AttributeError, KeyError, TypeError, ValueError) as error:
            raise DomainError(
                "result_parse_failed", "Missing or invalid AXERA verifier report"
            ) from error
        spec_mode = (
            self.adapter.quant_spec_mode()
            if hasattr(self.adapter, "quant_spec_mode")
            else "advisory"
        )
        advisory = spec_mode != "strict"
        data = data | {"quant_spec": report, "quant_spec_mode": spec_mode}
        qdq_redundancy = report.get("qdq_redundancy")
        if isinstance(qdq_redundancy, dict) and qdq_redundancy:
            data = data | {"qdq_redundancy": qdq_redundancy}
            if qdq_redundancy.get("warnings"):
                existing_hints = data.get("diagnostic_hints", [])
                hints = list(existing_hints) if isinstance(existing_hints, list) else []
                for msg in qdq_redundancy["warnings"]:
                    if msg not in hints:
                        hints.append(msg)
                data = data | {"diagnostic_hints": hints}
        if report.get("error"):
            status = "error"
        elif not advisory and (report["ok"] is False or (report.get("skipped") and status == "pass")):
            status = "fail"
        if advisory:
            if report["ok"] is False and not report.get("error"):
                data = data | {
                    "quant_spec_advisory": {
                        "ok": False,
                        "violation_count": len(report.get("violations", [])),
                        "mode": spec_mode,
                    }
                }
        elif report["ok"] is False and not report.get("error"):
            violations = data.get("violations", [])
            findings = data.get("findings", [])
            data["violations"] = (violations if isinstance(violations, list) else []) + [
                {"rule_id": "quant_spec_verify", "report": SPEC_REPORT}
            ]
            findings = findings if isinstance(findings, list) else []
            stage = job["stage"].split("_", 1)[0]
            code = f"{stage}_quant_spec_verify_failed"
            matches = [
                (index, item)
                for index, item in enumerate(findings)
                if item == code or isinstance(item, dict) and item.get("code") == code
            ]
            default_finding = {"code": code}
            if stage == "s6":
                default_finding["scope"] = "export_pipeline"
            if not matches:
                data["findings"] = [*findings, default_finding]
            elif stage == "s6" and not any(
                isinstance(item, dict) and item.get("scope") for _, item in matches
            ):
                finding_index, existing = matches[0]
                finding = existing if isinstance(existing, dict) else {}
                data["findings"] = [
                    *findings[:finding_index],
                    finding | default_finding,
                    *findings[finding_index + 1 :],
                ]
            data["rule_codes"] = strings([*strings(data.get("rule_codes")), "quant_spec_verify"])
        return status, data, [*files, path] if path not in files else files

    @staticmethod
    def _incoming_checks(context: dict[str, Any]) -> dict[str, Any]:
        return {
            item["checkpoint"]: item
            for handoff in context["handoffs"]
            for item in handoff["checks"]
        }

    def _available_checks(self, context: dict[str, Any], check: Checkpoint) -> dict[str, Any]:
        predecessors = {name: context["checks"][name] for name in check.after}
        available = dict(predecessors)
        pending = list(predecessors.values())
        native = context["native_baseline"]
        native_checks = native["checks"] if native else {}
        while pending:
            prerequisite = pending.pop()
            historical = native_checks.get(prerequisite["checkpoint"], {})
            source = (
                native_checks
                if historical.get("check_id") == prerequisite["check_id"]
                else context["checks"]
            )
            for name in prerequisite.get("check_bindings", {}):
                if name not in available:
                    result = source[name]
                    available[name] = result
                    pending.append(result)
        return self._incoming_checks(context) | available

    def _submit(
        self,
        workspace_id: str,
        context: dict[str, Any],
        check: Checkpoint,
        workspace: Path,
        *,
        profile_request: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        evidence = self._available_checks(context, check)
        if check.id == "s2.qat_scope":
            plan = self.flow.fresh_pass(context, "s2.qat_scope_plan")
            if plan:
                evidence["s2.qat_scope_plan"] = plan
        patch = context["stage_patches"].get(context["current_stage"])
        return self.jobs.submit(
            workspace_id,
            context["current_stage"],
            check.operation,
            context["attempt_id"],
            lambda folder: self.adapter.plan(
                check.operation,
                workspace,
                folder,
                evidence,
                **({"source_patch": patch} if patch else {}),
                **({"artifact_inputs": check.artifact_inputs} if check.artifact_inputs else {}),
                **(
                    {"training_advice": lambda: self._formal_training_advice(context)}
                    if check.operation == "train.formal"
                    else {}
                ),
                **({"profile_request": profile_request} if profile_request is not None else {}),
            ),
            check_bindings={name: context["checks"][name]["check_id"] for name in check.after},
            input_fingerprints=self._checkpoint_inputs(check, workspace),
        )

    def _formal_training_advice(self, context: dict[str, Any]) -> tuple[dict, str | None]:
        advice = self.flow.fresh_pass(context, "s5.train_advice")
        if advice is not None and "knowledge_provenance" in advice["data"]:
            return advice["data"], advice["check_id"]
        return self._resolve_training_advice(context), None

    def _resolve_training_advice(self, context: dict[str, Any]) -> dict[str, Any]:
        routed = self.flow.preview_knowledge(context, "s5.knowledge_route")
        advice = self.adapter.training_advice(routed, self.knowledge.training_schema)
        entry_ids = {source["entry"] for source in routed["parameter_sources"].values()}
        diagnostics = []
        if diag := self._low_epoch_diagnostic(
            advice["suggested_training_config"].get("epochs"),
            routed["suggested_parameters"].get("epochs"),
        ):
            diagnostics.append(diag)
        extra = {"training_diagnostics": diagnostics} if diagnostics else {}
        return advice | extra | {
            "knowledge_provenance": {
                "query_id": routed["query_id"],
                "knowledge_pack": routed["knowledge_pack"],
                "packs": self.knowledge.packs,
                "entry_versions": {
                    entry_id: self.knowledge.entries[entry_id].version
                    for entry_id in sorted(entry_ids)
                },
            }
        }

    def execute(
        self,
        operation: str,
        workspace_id: str | None = None,
        *,
        profile_request: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if workspace_id is None:
            workspace_id = self.workspace_create()["workspace_id"]
        status = self.flow.status(workspace_id)
        stage = next(stage for stage in self.practice.stages if stage.id == status["current_stage"])
        check = next(
            (check for check in stage.checkpoints.values() if check.operation == operation), None
        )
        if check is None:
            raise DomainError("entry_blocked", "Operation is unavailable in the current stage")
        return self.checkpoint_run(workspace_id, check.id, profile_request=profile_request)

    def quant_domain_profile(
        self,
        workspace_id: str | None = None,
        policy: str = "balanced",
        candidate_activation_domains: list[str] | None = None,
        candidate_weight_domains: list[str] | None = None,
        signed_op_dtype: str = "auto",
        softmax_matmul_policy: str = "accuracy_first",
        num_samples: int | None = None,
        include_quantiles: list[float] | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "policy": policy,
            "candidate_activation_domains": (
                list(candidate_activation_domains)
                if candidate_activation_domains is not None
                else ["U8", "S8", "U16", "S16"]
            ),
            "candidate_weight_domains": (
                list(candidate_weight_domains)
                if candidate_weight_domains is not None
                else ["S8"]
            ),
            "signed_op_dtype": signed_op_dtype,
            "softmax_matmul_policy": softmax_matmul_policy,
            "include_quantiles": (
                list(include_quantiles)
                if include_quantiles is not None
                else [0.0001, 0.001, 0.01, 0.99, 0.999, 0.9999]
            ),
        }
        if num_samples is not None:
            request["num_samples"] = num_samples
        return self.execute(
            "s3.quant_domain_profile", workspace_id, profile_request=request
        )

    def error_profile(
        self,
        workspace_id: str | None = None,
        checkpoint: str = "best",
        granularity: str = "layer",
        modes: list[str] | None = None,
        ablation_targets: list[dict[str, Any]] | None = None,
        num_samples: int | None = None,
        mapping_file: str | None = None,
    ) -> dict[str, Any]:
        if workspace_id is None:
            workspace_id = self.workspace_create()["workspace_id"]
        if mapping_file is not None:
            workspace = Path(self.workspaces.get(workspace_id)["path"])
            candidate = Path(mapping_file)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise DomainError(
                    "invalid_argument", "mapping_file must be a path relative to the workspace"
                )
            confined(workspace, candidate)
        request: dict[str, Any] = {
            "checkpoint": checkpoint,
            "granularity": granularity,
            "modes": (
                list(modes)
                if modes is not None
                else ["three_stage", "local_vs_propagated", "activation_range"]
            ),
        }
        if ablation_targets is not None:
            request["ablation_targets"] = ablation_targets
        if num_samples is not None:
            request["num_samples"] = num_samples
        if mapping_file is not None:
            request["mapping_file"] = mapping_file
        return self.execute("s5.error_profile", workspace_id, profile_request=request)

    def _check_uses_active_toolchain(self, check: dict[str, Any]) -> bool:
        checkpoint = check["checkpoint"]
        definition = self.flow.checkpoints.get(checkpoint)
        if (
            definition
            and check["status"] == "pass"
            and any(
                roles and set(check["data"].get(field, {})) != set(roles)
                for field, roles in (
                    ("delivery_inputs", definition.artifact_inputs),
                    ("delivery_outputs", definition.artifact_outputs),
                )
            )
        ):
            return False
        if (
            checkpoint == "s3.quant_config"
            and self.requires_frozen_quant_config
            and check["status"] == "pass"
        ):
            try:
                self.adapter.delivery_artifact("quant_config", {checkpoint: check})
            except (DomainError, OSError, ValueError):
                return False
        if not checkpoint.startswith("s3.") or not check["data"].get("job_id"):
            return True
        workspace = self.workspaces.folder(check["workspace_id"]) / "pkg"
        patch = self.adapter.toolchain_patch(workspace)
        try:
            current = patch.binding(patch.active()).get(str(patch.marker))
        except (DomainError, OSError, ValueError):
            return False
        return current == check["data"].get("qat_axera_binding")

    def axera_toolchain_patch(
        self,
        workspace_id: str,
        action: str,
        fingerprint: str | None = None,
        confirm: bool = False,
    ) -> ToolchainCandidate | ToolchainPatchRecord:
        if action == "import":
            if not confirm:
                raise DomainError("confirmation_required", "Import requires explicit confirmation")
            if not fingerprint or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
                raise DomainError(
                    "invalid_argument", "Import requires the reviewed candidate fingerprint"
                )
            return self.flow.update_workspace(
                workspace_id,
                "s3_prepare_ptq",
                lambda workspace: self.adapter.toolchain_patch(workspace).adopt(fingerprint),
                event="toolchain_patch_registered",
            )
        if action not in {"stage", "inspect"}:
            raise DomainError("invalid_argument", "Unknown QAT.axera patch action")
        return self.flow.update_workspace(
            workspace_id,
            "s3_prepare_ptq",
            lambda workspace: self.adapter.toolchain_patch(workspace).candidate(action == "stage"),
        )

    def advance(
        self, workspace_id: str, based_on_seq: int | None = None, run_assertion_checks: bool = False
    ) -> dict[str, Any]:
        assertions = None
        if run_assertion_checks:
            workspace = Path(self.workspaces.get(workspace_id)["path"])
            assertions = {
                name: partial(self._run_builtin, name, workspace_id, workspace)
                for name in ASSERTION_RUNNERS
            }
        return self.flow.advance(workspace_id, based_on_seq, assertions)

    def retry(
        self, workspace_id: str, reason: str, based_on_seq: int | None = None
    ) -> dict[str, Any]:
        return self.flow.retry(workspace_id, reason, based_on_seq)

    def job_status(self, job_id: str) -> dict[str, Any]:
        return self.jobs.public(self.jobs.get(job_id))

    def entrypoint_status(self, workspace_id: str) -> dict[str, Any]:
        workspace = Path(self.workspaces.get(workspace_id)["path"])
        roles = self.adapter.entrypoints(workspace)
        missing = sorted(
            ENTRYPOINT_ROLES - {role for role, info in roles.items() if info["exists"]}
        )
        return {"roles": roles, "missing": missing}

    def entrypoint_scaffold(self, workspace_id: str, roles: list[str] | None = None) -> dict:
        selected = ENTRYPOINT_ROLES if roles is None else set(roles)
        if not selected.issubset(ENTRYPOINT_ROLES):
            raise DomainError("invalid_argument", "No fixed template for the requested role")
        entrypoints = {
            role: Path(self.project.entrypoints[role])
            for role in sorted(selected.intersection(self.project.entrypoints))
        }
        template = PACKAGE_PRACTICE.parent / "templates" / "module_entrypoint.py"
        created = self.flow.scaffold(workspace_id, entrypoints, template.read_bytes())
        check = self.checkpoint_run(workspace_id, "s1.entrypoints")
        return {"created": created, **check["data"]}

    def resolve_config(self, workspace_id: str, profile: str | None = None) -> dict[str, str]:
        if profile is not None and profile != self.project.profile["id"]:
            raise DomainError("profile_not_found", "Profile does not match the selected run")
        workspace = Path(self.workspaces.get(workspace_id)["path"])
        return self.adapter.resolve_quant_config(workspace)

    def job_cancel(self, job_id: str, confirm: bool = False) -> dict[str, Any]:
        if not confirm:
            raise DomainError(
                "confirmation_required", "Cancellation requires explicit confirmation"
            )
        return self.jobs.cancel(job_id)

    def _run_builtin(
        self, runner: str, workspace_id: str, workspace: Path, context: dict[str, Any]
    ) -> tuple[bool, dict[str, Any]]:
        if runner == "workspace":
            return workspace.is_dir(), {"workspace_id": workspace_id}
        if runner == "handoff":
            passed, data = self.flow.validate_handoff(workspace_id, context)
            if passed:
                data |= self._handoff_evidence(self._incoming_checks(context))
            return passed, data
        if runner == "evaluation_mode":
            settings = self._evaluation_settings()
            requested = settings.get("mode", "auto")
            board = settings.get("board_available", False)
            simulation = "simulate" in self.adapter.operations()
            if requested == "board" or (requested == "auto" and board):
                selected, reason = (
                    "board",
                    "board_requested" if requested == "board" else "board_available",
                )
            elif simulation:
                selected, reason = (
                    "simulation",
                    "simulation_requested" if requested == "simulation" else "simulation_available",
                )
            else:
                selected, reason = None, "evaluation_unavailable"
            return selected is not None, {
                "requested_mode": requested,
                "resolved_mode": selected,
                "resolution_reason": reason,
                **({"artifact_directory": "artifacts/board"} if selected == "board" else {}),
            }
        if runner == "deferred_findings":
            return True, self._s4_deferred_findings(context)
        if runner == "qat_scope_plan":
            knowledge = context["checks"].get("s2.knowledge_route")
            routed = (
                knowledge["data"]
                if knowledge is not None and "qat_scope_proposals" in knowledge["data"]
                else self.flow.preview_knowledge(context, "s2.knowledge_route")
            )
            plan = self.adapter.qat_scope_plan(routed["knowledge_refs"])
            return True, self.adapter.select_qat_scope(plan, routed["qat_scope_proposals"])
        if runner == "train_advice":
            return True, self._resolve_training_advice(context)
        if runner == "entrypoints":
            status = self.entrypoint_status(workspace_id)
            return not status["missing"], status
        if runner == "dataset_path":
            dataset = self.project.dataset
            readable = (
                dataset is not None and dataset.is_dir() and os.access(dataset, os.R_OK | os.X_OK)
            )
            return readable, {"readable": readable}
        if runner == "toolchain":
            return self.adapter.quant_toolchain(workspace)
        if runner == "convert_toolchain":
            return self.adapter.conversion_toolchain(workspace)
        if runner == "environment":
            return environment(self.project, workspace)
        if runner == "environment_probe":
            return environment_probe(self.project, workspace)
        if runner == "environment_dependencies":
            probe = context["checks"].get("s1.env_probe", {}).get("data", {})
            return environment_dependencies(
                self.project, workspace, self.adapter.axnn_python(workspace), probe
            )
        raise DomainError("unsupported_capability", "Unknown checkpoint runner")

    def _evaluation_settings(self) -> dict[str, Any]:
        settings = self.project.profile.get("s7", {})
        if (
            not isinstance(settings, dict)
            or settings.get("mode", "auto") not in ("auto", "board", "simulation")
            or type(settings.get("board_available", False)) is not bool
            or not isinstance(settings.get("minimum_metrics", {}), dict)
            or not isinstance(settings.get("maximum_metrics", {}), dict)
        ):
            raise DomainError("invalid_argument", "Invalid S7 evaluation profile")
        return settings

    def _passes_evaluation(self, metrics: Any) -> bool:
        settings = self._evaluation_settings()
        minimums = settings.get("minimum_metrics", {})
        maximums = settings.get("maximum_metrics", {})

        if any(not numeric_metric(value) for value in (*minimums.values(), *maximums.values())):
            raise DomainError("invalid_argument", "S7 thresholds must be finite numbers")
        if (
            not isinstance(metrics, dict)
            or not metrics
            or any(not numeric_metric(value) for value in metrics.values())
        ):
            raise DomainError(
                "result_parse_failed", "S7 requires finite numeric evaluation metrics"
            )
        if (minimums.keys() | maximums.keys()) - metrics.keys():
            raise DomainError("result_parse_failed", "S7 is missing required evaluation metrics")
        return all(metrics[name] >= threshold for name, threshold in minimums.items()) and all(
            metrics[name] <= threshold for name, threshold in maximums.items()
        )

    def _s5_evaluation_settings(self) -> dict[str, Any]:
        settings = self.project.profile.get("s5", {})
        if (
            not isinstance(settings, dict)
            or type(settings.get("strict_metrics", False)) is not bool
            or not isinstance(settings.get("minimum_metrics", {}), dict)
            or not isinstance(settings.get("maximum_metrics", {}), dict)
        ):
            raise DomainError("invalid_argument", "Invalid S5 evaluation profile")
        minimums = settings.get("minimum_metrics", {})
        maximums = settings.get("maximum_metrics", {})
        if any(not numeric_metric(value) for value in (*minimums.values(), *maximums.values())):
            raise DomainError("invalid_argument", "S5 thresholds must be finite numbers")
        max_drop = settings.get("max_drop_from_baseline", {})
        if isinstance(max_drop, dict):
            if any(not numeric_metric(v) or v < 0 for v in max_drop.values()):
                raise DomainError("invalid_argument", "S5 max_drop_from_baseline must be >= 0")
        elif not numeric_metric(max_drop) or max_drop < 0:
            raise DomainError("invalid_argument", "S5 max_drop_from_baseline must be >= 0")
        return settings

    @staticmethod
    def _low_epoch_diagnostic(selected_epochs: Any, suggested_epochs: Any) -> dict[str, Any] | None:
        if (
            type(selected_epochs) is not int
            or type(suggested_epochs) is not int
            or selected_epochs >= suggested_epochs
            or (selected_epochs > 5 and selected_epochs * 4 > suggested_epochs)
        ):
            return None
        return {
            "code": "low_formal_epochs",
            "selected_epochs": selected_epochs,
            "suggested_epochs": suggested_epochs,
            "message": (
                f"Formal QAT epochs={selected_epochs} is well below knowledge default "
                f"({suggested_epochs}). Do not assume increasing epochs alone will reach the target: "
                "first inspect observer convergence, QDQ boundaries, and Prepared vs Converted "
                "numerical differences (cos/MAE/max_abs) before extending training."
            ),
            "recommended_checks": [
                "observer_convergence_unverified",
                "prepared_converted_gap",
                "qdq_boundary_audit",
            ],
        }

    def _train_complete_diagnostics(
        self,
        context: dict[str, Any],
        folder: Path,
        data: dict[str, Any],
        snapshot: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        actual_epochs = data.get("epochs")
        if type(actual_epochs) is not int and isinstance(data.get("history"), list):
            actual_epochs = len(data["history"])
        if type(actual_epochs) is not int and isinstance(data.get("training_config_actual"), dict):
            actual_epochs = data["training_config_actual"].get("epochs")
        if type(actual_epochs) is not int and snapshot is not None:
            config = json.loads(confined(folder, self.project.state_dir / snapshot["path"]).read_text())
            actual_epochs = config.get("epochs")
        suggested_epochs = None
        if advice := context["checks"].get("s5.train_advice"):
            for conflict in advice.get("data", {}).get("conflicts", []):
                if conflict.get("parameter") == "epochs":
                    suggested_epochs = conflict.get("suggested")
                    break
            if type(suggested_epochs) is not int:
                suggested_epochs = advice.get("data", {}).get("suggested_training_config", {}).get("epochs")
        if type(suggested_epochs) is not int:
            try:
                routed = self.flow.preview_knowledge(context, "s5.knowledge_route")
                suggested_epochs = routed.get("suggested_parameters", {}).get("epochs")
            except DomainError:
                suggested_epochs = None
        if type(suggested_epochs) is not int:
            suggested_epochs = 50
        diag = self._low_epoch_diagnostic(actual_epochs, suggested_epochs)
        return [diag] if diag else []

    def _baseline_metrics(self, context: dict[str, Any]) -> dict[str, float]:
        baseline = self._incoming_checks(context).get("s2.baseline")
        if baseline is None and context.get("native_baseline"):
            baseline = context["native_baseline"].get("checks", {}).get("s2.baseline")
        metrics = baseline.get("data", {}).get("metrics") if isinstance(baseline, dict) else None
        if not isinstance(metrics, dict):
            return {}
        return {k: float(v) for k, v in metrics.items() if numeric_metric(v)}

    @staticmethod
    @lru_cache(maxsize=1)
    def _default_metric_tolerances() -> dict[str, dict[str, Any]]:
        path = importlib_resources.files("qat_mcp.practice").joinpath("metric-tolerances.yaml")
        if not path.is_file():
            return {}
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        raw = loaded.get("metrics", {})
        if not isinstance(raw, dict):
            return {}
        return {
            str(key).lower().replace("-", "_"): dict(val)
            for key, val in raw.items()
            if isinstance(val, dict) and numeric_metric(val.get("max_drop"))
        }

    def _compare_baseline_metrics(
        self,
        context: dict[str, Any],
        metrics: Any,
        max_drop: Any,
        *,
        stage_label: str,
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        baseline = self._baseline_metrics(context)
        if not isinstance(metrics, dict) or not baseline:
            return {}, []
        defaults = self._default_metric_tolerances()
        comparison: dict[str, dict[str, Any]] = {}
        warnings: list[dict[str, Any]] = []
        for name in sorted(baseline.keys() & metrics.keys()):
            if not numeric_metric(metrics[name]):
                continue
            default_spec = defaults.get(name.lower().replace("-", "_"))
            direction = (
                str(default_spec.get("direction", "higher_is_better"))
                if default_spec
                else "higher_is_better"
            )
            fp32_val = baseline[name]
            eval_val = float(metrics[name])
            drop = (eval_val - fp32_val) if direction == "lower_is_better" else (fp32_val - eval_val)
            if isinstance(max_drop, (int, float)):
                allowed: float | None = float(max_drop)
                source: str | None = "profile"
            elif isinstance(max_drop, dict) and name in max_drop:
                allowed = float(max_drop[name])
                source = "profile"
            elif default_spec is not None:
                allowed = float(default_spec["max_drop"])
                source = "practice_default"
            else:
                allowed = None
                source = None
            entry: dict[str, Any] = {
                "fp32": fp32_val,
                "qat": eval_val,
                "drop": drop,
                "direction": direction,
            }
            if allowed is not None and source is not None:
                entry["max_drop"] = allowed
                entry["tolerance_source"] = source
            comparison[name] = entry
            if allowed is not None and source is not None and drop > allowed:
                warnings.append(
                    {
                        "metric": name,
                        "reason": "exceeds_baseline_drop",
                        "actual": eval_val,
                        "fp32_baseline": fp32_val,
                        "drop": drop,
                        "max_drop": allowed,
                        "tolerance_source": source,
                        "direction": "drop_from_baseline",
                        "message": (
                            f"{stage_label} metric {name} dropped by {drop} from FP32 "
                            f"baseline {fp32_val} (max allowed {allowed}, source={source})"
                        ),
                    }
                )
        return comparison, warnings

    def _annotate_s6_quant_domain_drift(
        self, context: dict[str, Any], check: Checkpoint, data: dict[str, Any]
    ) -> dict[str, Any]:
        s6_qdq = data.get("qdq_redundancy")
        s6_counts_raw = s6_qdq.get("dtype_counts") if isinstance(s6_qdq, dict) else None
        if not isinstance(s6_counts_raw, dict) and check.id == "s6.structure":
            final_check = context["checks"].get("s6.final_export", {})
            final_qdq = final_check.get("data", {}).get("qdq_redundancy")
            if isinstance(final_qdq, dict):
                s6_counts_raw = final_qdq.get("dtype_counts")
        if not isinstance(s6_counts_raw, dict) or not s6_counts_raw:
            return data

        incoming = self._incoming_checks(context) | context["checks"]
        s4_name: str | None = None
        s4_check: dict[str, Any] | None = None
        s4_counts_raw: dict[str, Any] | None = None
        for candidate in ("s4.structure_recheck", "s4.structure"):
            found = incoming.get(candidate)
            if not isinstance(found, dict):
                continue
            qdq = found.get("data", {}).get("qdq_redundancy")
            counts = qdq.get("dtype_counts") if isinstance(qdq, dict) else None
            if isinstance(counts, dict) and counts:
                s4_name = candidate
                s4_check = found
                s4_counts_raw = counts
                break
        if s4_counts_raw is None or s4_check is None or s4_name is None:
            return data

        s4_counts = {
            str(k): int(v) for k, v in s4_counts_raw.items() if isinstance(v, int) and not isinstance(v, bool)
        }
        s6_counts = {
            str(k): int(v) for k, v in s6_counts_raw.items() if isinstance(v, int) and not isinstance(v, bool)
        }
        if not s4_counts or not s6_counts:
            return data

        all_keys = sorted(set(s4_counts) | set(s6_counts))
        delta = {key: s6_counts.get(key, 0) - s4_counts.get(key, 0) for key in all_keys}
        added_dtypes = [key for key in all_keys if s6_counts.get(key, 0) > 0 and s4_counts.get(key, 0) == 0]
        removed_dtypes = [key for key in all_keys if s4_counts.get(key, 0) > 0 and s6_counts.get(key, 0) == 0]
        total_s4 = sum(max(v, 0) for v in s4_counts.values())
        total_abs_delta = sum(abs(v) for v in delta.values())
        relative_drift = total_abs_delta / max(total_s4, 1)
        drifted = bool(added_dtypes or removed_dtypes or relative_drift >= 0.05)

        drift_report = {
            "drifted": drifted,
            "s4_checkpoint": s4_name,
            "s4_check_id": s4_check.get("check_id"),
            "s4_dtype_counts": s4_counts,
            "s6_dtype_counts": s6_counts,
            "delta": delta,
            "added_dtypes": added_dtypes,
            "removed_dtypes": removed_dtypes,
            "relative_drift": round(relative_drift, 4),
        }
        updated = data | {"quant_domain_drift": drift_report}
        if drifted:
            existing_hints = updated.get("diagnostic_hints", [])
            hints = list(existing_hints) if isinstance(existing_hints, list) else []
            summary_parts = [
                f"{k}:{s4_counts.get(k, 0)}->{s6_counts.get(k, 0)}"
                for k in all_keys
                if delta[k] != 0
            ]
            msg = (
                f"quant_domain_drift: S6 QuantONNX dtype_counts drifted from {s4_name} "
                f"({', '.join(summary_parts)}); verify export quantizer config, symmetrization, "
                "and QDQ repair did not silently alter quantization domains."
            )
            if "quant_domain_drift" not in hints:
                hints.append("quant_domain_drift")
            if msg not in hints:
                hints.append(msg)
            updated = updated | {"diagnostic_hints": hints}
        return updated

    def _compare_s7_convert_gap(
        self, context: dict[str, Any], metrics: Any
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if not isinstance(metrics, dict) or not metrics:
            return {}, []
        available = self._incoming_checks(context) | context["checks"]
        convert_check = available.get("s6.convert_metrics")
        if not isinstance(convert_check, dict):
            return {}, []
        convert_data = convert_check.get("data", {})
        source = convert_data.get("metrics")
        if not isinstance(source, dict):
            source = {key: convert_data[key] for key in metrics.keys() & convert_data.keys()}
        convert_metrics = {key: value for key, value in source.items() if numeric_metric(value)}
        if not convert_metrics:
            return {}, []

        s7_settings = self._evaluation_settings()
        s5_settings = self._s5_evaluation_settings()
        max_metrics = set(s7_settings.get("maximum_metrics", {})) | set(
            s5_settings.get("maximum_metrics", {})
        )
        deltas: dict[str, float] = {}
        warnings: list[dict[str, Any]] = []
        for name in sorted(metrics.keys() & convert_metrics.keys()):
            actual = metrics[name]
            ref = convert_metrics[name]
            if not numeric_metric(actual):
                continue
            delta = round(actual - ref, 6)
            deltas[name] = delta
            if name in max_metrics:
                degraded = delta > 0.05
            else:
                degraded = delta < -0.05
            if degraded:
                warnings.append(
                    {
                        "metric": name,
                        "reason": "s6_to_s7_backend_drift",
                        "s6_convert": ref,
                        "actual": actual,
                        "delta": delta,
                        "message": (
                            f"S7 metric {name}={actual} drifted from S6 QuantONNX "
                            f"s6.convert_metrics={ref} (delta={delta:+.6f}); "
                            "inspect NPU backend LUT approximation (e.g. 16-bit GELU/Erf/SiLU), "
                            "Pulsar2 normalized-graph parity, or cmodel per-op hybrid."
                        ),
                    }
                )
        if not deltas:
            return {}, []
        comparison = {
            "checkpoint": "s6.convert_metrics",
            "check_id": convert_check.get("check_id"),
            "s6_metrics": convert_metrics,
            "delta": deltas,
        }
        return comparison, warnings

    def _annotate_s7_baseline_warnings(
        self, context: dict[str, Any], data: dict[str, Any]
    ) -> dict[str, Any]:
        s5_settings = self._s5_evaluation_settings()
        max_drop = s5_settings.get("max_drop_from_baseline", {})
        comparison, warnings = self._compare_baseline_metrics(
            context, data.get("metrics"), max_drop, stage_label="S7"
        )
        if comparison:
            data = data | {"baseline_comparison": comparison}
        convert_comparison, convert_warnings = self._compare_s7_convert_gap(
            context, data.get("metrics")
        )
        if convert_comparison:
            data = data | {"convert_comparison": convert_comparison}
        if warnings or convert_warnings:
            existing_warnings = data.get("metric_warnings", [])
            merged_warnings = list(existing_warnings) if isinstance(existing_warnings, list) else []
            merged_warnings.extend(warnings)
            merged_warnings.extend(convert_warnings)
            existing_hints = data.get("diagnostic_hints", [])
            hints = list(existing_hints) if isinstance(existing_hints, list) else []
            if warnings:
                for hint in (
                    "observer_convergence_unverified",
                    "prepared_converted_gap",
                    "lsq_candidate_after_observer_tuning",
                ):
                    if hint not in hints:
                        hints.append(hint)
            if convert_warnings and "backend_lut_or_compiler_drift" not in hints:
                hints.append("backend_lut_or_compiler_drift")
            data = data | {"metric_warnings": merged_warnings, "diagnostic_hints": hints}
        return data

    def _evaluate_s5_qat_metrics(
        self, context: dict[str, Any], status: CheckStatus, data: dict[str, Any]
    ) -> tuple[CheckStatus, dict[str, Any]]:
        s5_settings = self._s5_evaluation_settings()
        s7_settings = self._evaluation_settings()
        minimums = s7_settings.get("minimum_metrics", {}) | s5_settings.get("minimum_metrics", {})
        maximums = s7_settings.get("maximum_metrics", {}) | s5_settings.get("maximum_metrics", {})
        if any(not numeric_metric(value) for value in (*minimums.values(), *maximums.values())):
            raise DomainError("invalid_argument", "S7 thresholds must be finite numbers")
        max_drop = s5_settings.get("max_drop_from_baseline", {})
        strict = s5_settings.get("strict_metrics", False)
        metrics = data.get("metrics")
        warnings: list[dict[str, Any]] = []
        finding_codes: list[str] = []
        if minimums or maximums or max_drop:
            if not isinstance(metrics, dict) or not metrics:
                warnings.append(
                    {
                        "reason": "missing_metrics",
                        "message": "S5 QAT evaluation did not report numeric metrics",
                    }
                )
                finding_codes.append("s5_qat_eval_failed")
            else:
                for name, threshold in minimums.items():
                    if name not in metrics or not numeric_metric(metrics[name]):
                        warnings.append(
                            {
                                "metric": name,
                                "reason": "missing_or_non_numeric",
                                "threshold": threshold,
                                "direction": "min",
                                "message": f"S5 QAT metric {name!r} is missing or non-numeric (minimum {threshold})",
                            }
                        )
                        finding_codes.append("s5_qat_eval_failed")
                    elif metrics[name] < threshold:
                        warnings.append(
                            {
                                "metric": name,
                                "reason": "below_minimum",
                                "actual": metrics[name],
                                "threshold": threshold,
                                "direction": "min",
                                "message": f"S5 QAT metric {name}={metrics[name]} is below minimum threshold {threshold}",
                            }
                        )
                        finding_codes.append("s5_metric_drop")
                for name, threshold in maximums.items():
                    if name not in metrics or not numeric_metric(metrics[name]):
                        warnings.append(
                            {
                                "metric": name,
                                "reason": "missing_or_non_numeric",
                                "threshold": threshold,
                                "direction": "max",
                                "message": f"S5 QAT metric {name!r} is missing or non-numeric (maximum {threshold})",
                            }
                        )
                        finding_codes.append("s5_qat_eval_failed")
                    elif metrics[name] > threshold:
                        warnings.append(
                            {
                                "metric": name,
                                "reason": "above_maximum",
                                "actual": metrics[name],
                                "threshold": threshold,
                                "direction": "max",
                                "message": f"S5 QAT metric {name}={metrics[name]} exceeds maximum threshold {threshold}",
                            }
                        )
                        finding_codes.append("s5_metric_drop")
        comparison, baseline_warnings = self._compare_baseline_metrics(
            context, metrics, max_drop, stage_label="S5 QAT"
        )
        if comparison:
            data = data | {"baseline_comparison": comparison}
        if baseline_warnings:
            warnings.extend(baseline_warnings)
            finding_codes.append("s5_metric_drop")
        if warnings:
            data = data | {"metric_warnings": warnings}
            hints = [
                "observer_convergence_unverified",
                "prepared_converted_gap",
                "qdq_boundary_audit",
                "lsq_candidate_after_observer_tuning",
            ]
            train_check = context["checks"].get("s5.train_complete", {})
            train_diags = train_check.get("data", {}).get("training_diagnostics", [])
            if any(item.get("code") == "low_formal_epochs" for item in train_diags if isinstance(item, dict)):
                hints.insert(0, "low_formal_epochs")
            data["diagnostic_hints"] = hints
            existing = data.get("findings", [])
            findings = list(existing) if isinstance(existing, list) else []
            existing_codes = {
                item.get("code") if isinstance(item, dict) else item for item in findings
            }
            summary = "; ".join(item["message"] for item in warnings)
            guidance = (
                "Do not blindly increase epochs: compare Prepared vs Converted outputs "
                "(cos/MAE/max_abs), verify observer convergence/freezing, and audit QDQ boundaries. "
                "If Prepared remains stalled after warm_start + delayed observer freezing and lr tuning, "
                "evaluate learnable-scale LSQ (practice/templates/ax_quantizer_lsq.py & lsq_conv_example.py)."
            )
            for code in dict.fromkeys(finding_codes):
                if code not in existing_codes:
                    findings.append({"code": code, "message": f"{summary}. {guidance}"})
            data["findings"] = findings
            if strict:
                status = "fail"
        return status, data

    def checkpoint_record(
        self,
        workspace_id: str,
        checkpoint: str,
        provenance: str,
        metrics: dict[str, float],
        artifact_refs: list[dict[str, str]],
        device: str,
        protocol: str,
        axmodel_sha256: str,
        coverage_manifest: str | None = None,
    ) -> dict[str, Any]:
        check, context = self.flow.checkpoint(workspace_id, checkpoint)
        if check.id != "s7.board_result" or check.runner != "external" or provenance != "external":
            raise DomainError("invalid_argument", "Only external S7 board evidence may be recorded")
        settings = self._evaluation_settings()
        if any(
            settings.get(key) not in (None, value) or not value.strip()
            for key, value in (("protocol", protocol), ("device", device))
        ):
            raise DomainError(
                "invalid_argument", "Board device or protocol does not match the Profile"
            )
        evidence = self._available_checks(context, check)
        binding, _ = self.adapter.delivery_artifact("axmodel", evidence)
        if binding["sha256"] != axmodel_sha256:
            raise DomainError("entry_blocked", "Board result must bind the delivered AXModel")
        workspace = self.workspaces.folder(workspace_id)
        folder = confined(workspace, Path("artifacts/board"))
        files = {}
        for item in artifact_refs:
            relative = Path(item["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise DomainError("path_not_allowed", "Board evidence requires a relative path")
            path = confined(folder, relative)
            if not path.is_file() or file_hash(path) != item["sha256"]:
                raise DomainError(
                    "entry_blocked", "Board evidence is missing or its checksum changed"
                )
            files[path] = item["sha256"]
        if not files:
            raise DomainError("invalid_argument", "Board evaluation requires an evidence artifact")
        data = {
            "provenance": provenance,
            "metrics": metrics,
            "device": device,
            "protocol": protocol,
            "delivery_inputs": {"axmodel": binding},
        }
        status: CheckStatus = "pass"
        if check.dataset_coverage:
            data["coverage_manifest"] = coverage_manifest
            status, data = self._check_dataset_coverage(
                check, context, data, folder, set(files), files
            )
        if status == "pass" and not self._passes_evaluation(metrics):
            status = "fail"
            data["findings"] = [{"code": "s7_board_performance_fail"}]
        data = self._annotate_s7_baseline_warnings(context, data)
        return self.flow.record(
            workspace_id,
            checkpoint,
            context["attempt_id"],
            status,
            data,
            list(files),
            {code: context["checks"][code]["check_id"] for code in check.after},
            file_pins=files,
        )

    def _scope_provenance(
        self, context: dict[str, Any], plan: dict | None, binding: dict | None = None
    ) -> dict[str, Any]:
        if plan is None:
            return {"plan_check_id": None, "plan_binding": None, "knowledge_refs": []}
        knowledge = context["checks"].get("s2.knowledge_route")
        event = (
            self.flow.knowledge_for_check(
                context, knowledge, context["current_stage"], "checkpoint"
            )
            if knowledge
            and knowledge["check_id"] == plan["check_bindings"].get("s2.knowledge_route")
            else None
        )
        return {
            "plan_check_id": plan["check_id"],
            "plan_binding": binding,
            "knowledge_check_id": plan["check_bindings"].get("s2.knowledge_route"),
            "knowledge_route_event_id": event["event_id"] if event else None,
            "knowledge_refs": plan["data"].get("knowledge_refs", []),
        }

    def _handoff_evidence(self, checks: dict[str, Any]) -> dict[str, Any]:
        evidence = {}
        for field, checkpoint in (
            ("dataset", "s2.dataset"),
            ("fp32_reference", "s2.baseline"),
        ):
            if check := checks.get(checkpoint):
                evidence[field] = {
                    "check_id": check["check_id"],
                    "evidence_refs": check["evidence_refs"],
                    "data": check["data"],
                }
        if ptq := checks.get("s3.ptq_baseline"):
            source = ptq["data"]
            result = source.get("ptq_result")
            if not isinstance(result, dict):
                result = source
            report = {
                "check_id": ptq["check_id"],
                "evidence_refs": ptq["evidence_refs"],
                **{key: result[key] for key in ("verdict", "warm_start", "drop") if key in result},
            }
            for key in ("ptq_metrics", "metrics", "ptq"):
                if isinstance(metrics := result.get(key, source.get(key)), dict):
                    report["ptq_metrics"] = metrics
                    break
            evidence["ptq"] = report
        if self.requires_frozen_quant_config and "s3.quant_config" in checks:
            binding, _ = self.adapter.delivery_artifact("quant_config", checks)
            evidence["quant_config"] = binding
        for role, producer in (
            ("best_checkpoint", "s5.best_checkpoint"),
            ("axmodel", "s6.convert_axmodel"),
        ):
            outputs = checks.get(producer, {}).get("data", {}).get("delivery_outputs", {})
            if role in outputs:
                binding, _ = self.adapter.delivery_artifact(role, checks)
                evidence[role] = binding
        return evidence

    @staticmethod
    def _delivery_view(
        context: dict[str, Any], gate: dict[str, Any], probe_unavailable: bool
    ) -> dict[str, Any]:
        report = context["delivery"]
        if context["current_stage"] != "s7_evaluate" or report["status"] != "core_delivered":
            return report
        evaluation = {"s7.board_result", "s7.sim_result"}
        if evaluation.intersection(gate["failed"]):
            status = "failed"
        elif not gate["passed"] and (
            probe_unavailable
            or gate["failed"]
            or context["last_blocked_attempt"] == context["attempt_id"]
            or evaluation.intersection(gate["missing"], context["checks"])
        ):
            status = "blocked"
        else:
            status = "not_run"
        if status == report["s7_status"]:
            return report
        view = report | {"s7_status": status}
        view.pop("report_sha256", None)
        return view | {"report_sha256": hash_value(view)}

    @staticmethod
    def _evaluation_protocol(data: dict[str, Any]) -> str | None:
        protocol = data.get("protocol", data.get("evaluation_protocol"))
        return protocol if isinstance(protocol, str) and protocol.strip() else None

    def _s7_metric_references(
        self, checks: dict[str, Any], evaluation: dict[str, Any]
    ) -> dict[str, Any]:
        metrics = evaluation["metrics"]
        protocol = self._evaluation_protocol(evaluation)
        references = {}
        comparisons = {}
        for name, checkpoint in (
            ("fp32", "s2.baseline"),
            ("qat", "s5.qat_eval"),
            ("convert", "s6.convert_metrics"),
        ):
            check = checks.get(checkpoint)
            if check is None:
                comparisons[name] = {"status": "unavailable", "reason": "missing_reference"}
                continue
            data = check["data"]
            source = data.get("metrics")
            if not isinstance(source, dict):
                source = {key: data[key] for key in metrics.keys() & data.keys()}
            reference_metrics = {
                key: value for key, value in source.items() if numeric_metric(value)
            }
            reference_protocol = self._evaluation_protocol(data)
            references[f"{name}_reference"] = {
                "check_id": check["check_id"],
                "evidence_refs": check["evidence_refs"],
                "protocol": reference_protocol,
                "metrics": reference_metrics,
            }
            if protocol is None or reference_protocol is None:
                comparisons[name] = {"status": "unavailable", "reason": "missing_protocol"}
                continue
            if protocol != reference_protocol:
                comparisons[name] = {"status": "unavailable", "reason": "protocol_mismatch"}
                continue
            deltas = {}
            for key in metrics.keys() & reference_metrics.keys():
                try:
                    delta = metrics[key] - reference_metrics[key]
                except OverflowError:
                    continue
                if numeric_metric(delta):
                    deltas[key] = delta
            comparisons[name] = (
                {"status": "compared", "delta": deltas}
                if deltas
                else {"status": "unavailable", "reason": "no_comparable_metrics"}
            )
        return references | {"comparisons": comparisons}

    def _handoff_payload(self, context: dict[str, Any]) -> dict[str, Any]:
        checks = context["checks"]
        lineage = [item["handoff_id"] for item in context["handoffs"]]
        incoming = self._incoming_checks(context)
        evidence = self._handoff_evidence(incoming | checks)
        if context["current_stage"] == "s2_baseline_validation" and (
            scope := checks.get("s2.qat_scope")
        ):
            provenance = scope["data"].get("qat_scope_provenance", {})
            if not provenance.get("plan_binding"):
                plan = self.flow.fresh_pass(context, "s2.qat_scope_plan")
                provenance = self._scope_provenance(context, plan)
            return evidence | {
                "qat_scope_provenance": {"scope_check_id": scope["check_id"], **provenance}
            }
        if context["current_stage"] == "s6_export_final" and checks.get(
            "s6.convert_axmodel", {}
        ).get("data", {}).get("delivery_inputs"):
            delivery_checks = (
                self._available_checks(context, self.flow.checkpoints["s6.convert_axmodel"])
                | checks
            )
            artifacts = {
                role: self.adapter.delivery_artifact(role, delivery_checks)[0]
                for role in ("best_checkpoint", "quant_onnx", "pulsar2_config", "axmodel")
            }
            report = {
                "report_id": new_id("report"),
                "schema_version": 1,
                "created_at": now(),
                "status": "core_delivered",
                "s7_status": "not_run",
                "artifacts": artifacts,
                "lineage": lineage,
                "checks": {code: result["check_id"] for code, result in delivery_checks.items()},
                "warnings": ["not_sim_verified", "not_board_verified"],
            }
            return evidence | {"delivery": report | {"report_sha256": hash_value(report)}}
        if context["current_stage"] == "s7_evaluate" and "s7.select_eval_mode" in checks:
            mode = checks["s7.select_eval_mode"]["data"]
            board = mode["resolved_mode"] == "board"
            evaluation = checks["s7.board_result" if board else "s7.sim_result"]
            data = evaluation["data"]
            report = mode | {
                "report_id": new_id("report"),
                "schema_version": 1,
                "created_at": now(),
                "s6_handoff_id": context["handoff"]["handoff_id"],
                "status": "board_verified" if board else "sim_verified",
                "final_status": "board_verified" if board else "sim_verified",
                "authoritative_source": "board" if board else "axnn_sim",
                "axmodel": data["delivery_inputs"]["axmodel"],
                "metrics": data["metrics"],
                "evaluation_check_id": evaluation["check_id"],
                "evaluation_evidence": evaluation["evidence_refs"],
                "evaluation_protocol": self._evaluation_protocol(data),
                **(
                    {"validation_coverage": data["validated_coverage"]}
                    if "validated_coverage" in data
                    else {}
                ),
                "device": data.get("device"),
                "lineage": lineage,
                "warnings": [] if board else ["not_board_verified"],
                **self._s7_metric_references(incoming, data),
            }
            return evidence | {"delivery": report | {"report_sha256": hash_value(report)}}
        return evidence

    def knowledge_search(self, **criteria: Any) -> KnowledgeRouteResult:
        return self.knowledge.route(KnowledgeQuery(**criteria))

    def _s4_deferred_findings(self, context: dict[str, Any]) -> dict[str, Any]:
        handoff = context["handoff"]
        candidates, warnings = [], []
        if handoff["stage"] != "s3_prepare_ptq":
            return {"candidates": candidates, "warnings": warnings}
        previous_id = handoff.get("previous_handoff_id")
        model = self.project.model
        contract = model.get("contract", {})
        for check, fresh in self.flow.handoff_check_history(
            context["workspace_id"], handoff["handoff_id"]
        ):
            data = check["data"]
            findings = data.get("findings", [])
            if not isinstance(findings, list):
                continue
            knowledge = self.flow.knowledge_for_check(
                context,
                check,
                handoff["stage"],
                "finding" if check["status"] == "pass" else "check_failed",
            )
            for finding in findings:
                if (
                    not isinstance(finding, dict)
                    or finding.get("deferred_to_stage") != "s4_structure_smoke"
                    or finding.get("status", "open") not in ("open", "planned", "applied")
                ):
                    continue
                expected = {
                    "origin_stage": handoff["stage"],
                    "workspace_digest": handoff["workspace_digest"],
                    "model_spec_hash": hash_value(model),
                    "contract_revision": data.get(
                        "contract_revision",
                        contract.get("revision") if isinstance(contract, dict) else None,
                    ),
                    "toolchain_fingerprint": data.get("qat_axera_fingerprint"),
                    "based_on_handoff_id": previous_id,
                }
                source = {"source_check_id": check["check_id"], "code": finding.get("code")}
                mismatches = [
                    key
                    for key, value in expected.items()
                    if key in finding and finding[key] != value
                ]
                if not fresh or mismatches or not isinstance(source["code"], str):
                    warnings.append(
                        {
                            **source,
                            "warning": "s4_deferred_finding_invalid",
                            "mismatches": mismatches,
                        }
                    )
                    continue
                scope = finding.get("scope")
                if scope in ("model_forward", "network_structure"):
                    owner = "s2_baseline_validation"
                elif scope == "framework_runtime" or (
                    scope == "config" and finding.get("config_scope") in S3_CONFIG_SCOPES
                ):
                    owner = "s3_prepare_ptq"
                elif scope in ("export_pipeline", "config"):
                    owner = "s4_structure_smoke"
                else:
                    warnings.append(
                        {
                            **source,
                            "warning": "s4_deferred_finding_invalid",
                            "mismatches": ["scope"],
                        }
                    )
                    continue
                candidates.append(
                    {
                        **source,
                        "owner_stage": owner,
                        "finding": finding,
                        "knowledge_refs": knowledge["payload"]["result"]["knowledge_refs"]
                        if knowledge
                        else [],
                        "knowledge_route_event_id": knowledge["event_id"] if knowledge else None,
                    }
                )
        return {"handoff_id": handoff["handoff_id"], "candidates": candidates, "warnings": warnings}

    def _knowledge_route(
        self,
        context: dict[str, Any],
        checkpoint: str | None,
        subflow: str | None,
        data: dict[str, Any],
    ) -> dict[str, Any]:
        checks = context["checks"]
        if checkpoint in DIAGNOSTIC_CHECKS:
            return self._diagnostic_knowledge(context, DIAGNOSTIC_CHECKS[checkpoint])
        baseline = checks.get("s2.baseline")
        structure = {}
        observed = {}
        if checkpoint == "s2.knowledge_route" and baseline and baseline["status"] == "pass":
            native = context["native_baseline"]
            folder = self.workspaces.folder(context["workspace_id"])
            workspace = folder / "pkg"
            if native:
                workspace = folder / "source" / "revisions" / native["workspace_digest"]
                if not workspace.is_dir() or digest(workspace) != native["workspace_digest"]:
                    raise DomainError(
                        "entry_blocked", "Native FP32 source snapshot is missing or stale"
                    )
                checks = native["checks"]
            structure = checks.get("s2.model_structure", {}).get("data", {})
            observed = inspect_fp32_structure(workspace, structure)
        raw_findings = data.get("findings")
        findings = (
            [item for item in raw_findings if isinstance(item, dict)]
            if isinstance(raw_findings, list)
            else []
        )
        rule = data.get("rule")
        result = self.knowledge_search(
            stage=context["current_stage"],
            checkpoint=checkpoint,
            subflow=subflow,
            structure_tags=strings(
                strings(observed.get("structure_tags"))
                + strings(structure.get("structure_tags"))
                + strings(data.get("structure_tags"))
                + [tag for item in findings for tag in strings(item.get("structure_tags"))]
            ),
            model_tags=strings(
                [self.project.model["id"], *strings(self.project.model.get("tags"))]
            ),
            practice_tags=strings(self.project.model.get("practice_tags")),
            project_tags=[self.project.id],
            symptoms=strings(
                strings(observed.get("symptoms"))
                + strings(data.get("symptoms"))
                + [tag for item in findings for tag in strings(item.get("symptoms"))]
            ),
            rule_codes=strings([rule, *strings(data.get("rule_codes"))]),
            findings=strings(strings(raw_findings) + [item.get("code") for item in findings]),
        )
        return dict(result, structure_checks=observed) if observed else dict(result)

    def _diagnostic_knowledge(
        self, context: dict[str, Any], checkpoints: tuple[str, ...]
    ) -> dict[str, Any]:
        sources = []
        references: dict[str, Any] = {}
        recipes: list[str] = []
        for checkpoint in checkpoints:
            check = context["checks"].get(checkpoint)
            if check is None or (check["status"] == "pass" and not check["data"].get("findings")):
                continue
            event = self.flow.knowledge_for_check(
                context,
                check,
                context["current_stage"],
                "finding" if check["status"] == "pass" else "check_failed",
            )
            result = event["payload"]["result"] if event else None
            sources.append(
                {
                    "checkpoint": checkpoint,
                    "check_id": check["check_id"],
                    "result": result,
                    "knowledge_route_event_id": event["event_id"] if event else None,
                }
            )
            if result is None:
                continue
            recipes.extend(result["recommended_recipes"])
            for ref in result["knowledge_refs"]:
                prior = references.get(ref["id"])
                if prior is None or ref["score"] > prior["score"]:
                    references[ref["id"]] = ref
        ranked = sorted(references.values(), key=lambda ref: (-ref["score"], ref["id"]))[:20]
        return {
            "query_id": hash_value({"pack": self.knowledge.pack, "sources": sources}),
            "knowledge_pack": self.knowledge.pack,
            "knowledge_refs": ranked,
            "recommended_recipes": list(dict.fromkeys(recipes)),
            "suggested_parameters": {},
            "parameter_sources": {},
            "qat_scope_proposals": [],
            "empty_reason": None if ranked else "no_match",
            "sources": sources,
        }

    def audit(self, tool_name: str, success: bool, error_code: str | None = None) -> None:
        path = self.project.state_dir / "audit.jsonl"
        event = {"at": now(), "tool": tool_name, "ok": success, "error_code": error_code}
        with locked(self.project.state_dir / ".audit.lock"), path.open("ab") as stream:
            stream.write(encode(event) + b"\n")

    def flow_start(self, project: str | None = None, mode: str = "auto") -> dict[str, Any]:
        if project is not None and project != self.project.id:
            raise DomainError("project_not_found", f"Unknown project: {project}", project=project)
        workspace = self.workspace_create(mode=mode)
        return workspace | {"stage": self.practice.stages[0].id}

    def run_subflow(
        self,
        workspace_id: str,
        subflow: str,
        params: dict[str, Any] | None = None,
        wait: bool = False,
        based_on_seq: int | None = None,
    ) -> dict[str, Any]:
        del params, wait  # reserved for future step parameter overrides / wait polling
        status = self.flow.status(workspace_id)
        if based_on_seq is not None and status["last_seq"] != based_on_seq:
            raise DomainError("stale_context", "Flow sequence changed")
        stage = next(s for s in self.practice.stages if s.id == status["current_stage"])
        steps = stage.subflows.get(subflow)
        if steps is None:
            raise DomainError(
                "invalid_argument",
                f"Unknown subflow {subflow} in stage {stage.id}",
                stage=stage.id,
                subflow=subflow,
            )
        self.flow.append_external_event(workspace_id, "subflow_started", subflow=subflow)
        executed: list[dict[str, Any]] = []
        for step in steps:
            if step.action is not None:
                executed.append(
                    {
                        "action": step.action,
                        "status": "skipped",
                        "reason": "requires_explicit_tool_call",
                    }
                )
                continue
            tool = step.tool
            if tool == "qat_checkpoint_run" and step.checkpoint:
                try:
                    result = self.checkpoint_run(workspace_id, step.checkpoint)
                except DomainError as error:
                    if error.code in {"entry_blocked", "unsupported_capability"}:
                        executed.append(
                            {
                                "tool": tool,
                                "checkpoint": step.checkpoint,
                                "status": "skipped",
                                "reason": error.code,
                            }
                        )
                        continue
                    raise
                executed.append(
                    {
                        "tool": tool,
                        "checkpoint": step.checkpoint,
                        "status": result.get("status"),
                        **({"job_id": result["job_id"]} if "job_id" in result else {}),
                    }
                )
                if "job_id" in result and result.get("status") in ACTIVE_STATES:
                    break
            elif tool == "qat_entrypoint_scaffold":
                scaffolded = self.entrypoint_scaffold(workspace_id)
                executed.append({"tool": tool, "status": "done", "result": scaffolded})
            elif tool in {"qat_eval", "qat_export", "qat_train", "qat_convert", "qat_test"}:
                args = dict(step.arguments or {})
                if tool == "qat_eval":
                    op = f"eval.{args.get('mode', 'float')}"
                elif tool == "qat_export":
                    op = f"export.{args.get('purpose', 'final')}"
                elif tool == "qat_train":
                    op = f"train.{args.get('purpose', 'formal')}"
                elif tool == "qat_convert":
                    purpose = args.get("purpose", "convert")
                    op = "simulate" if purpose == "simulate" else f"convert.{purpose}"
                else:
                    op = "test"
                try:
                    submitted = self.execute(op, workspace_id)
                except DomainError as error:
                    if error.code in {"entry_blocked", "unsupported_capability"}:
                        executed.append(
                            {
                                "tool": tool,
                                "operation": op,
                                "status": "skipped",
                                "reason": error.code,
                            }
                        )
                        continue
                    raise
                executed.append(
                    {
                        "tool": tool,
                        "operation": op,
                        "status": submitted.get("status"),
                        **({"job_id": submitted["job_id"]} if "job_id" in submitted else {}),
                    }
                )
                if "job_id" in submitted:
                    break
            elif tool == "qat_flow_advance":
                executed.append(
                    {
                        "tool": tool,
                        "status": "deferred",
                        "reason": "Use qat_flow_advance to evaluate Gate and advance stage",
                    }
                )
            else:
                executed.append(
                    {
                        "tool": tool,
                        "status": "skipped",
                        "reason": "requires_explicit_tool_call",
                    }
                )
        self.flow.append_external_event(
            workspace_id, "subflow_finished", subflow=subflow, steps=executed
        )
        return {
            "workspace_id": workspace_id,
            "stage": stage.id,
            "subflow": subflow,
            "steps": executed,
        }

    def finding_record(
        self,
        workspace_id: str,
        code: str,
        severity: str,
        title: str,
        detail: str,
        scope: str | None = None,
        evidence: dict[str, Any] | None = None,
        symptoms: list[str] | None = None,
        structure_tags: list[str] | None = None,
    ) -> dict[str, Any]:
        return self.flow.record_finding(
            workspace_id,
            code=code,
            severity=severity,
            scope=scope,
            title=title,
            detail=detail,
            evidence=evidence,
            symptoms=symptoms,
            structure_tags=structure_tags,
            source="agent",
        )

    @staticmethod
    def _paginate(
        items: list[dict[str, Any]], limit: int = 20, cursor: str | None = None
    ) -> tuple[list[dict[str, Any]], str | None]:
        offset = 0
        if cursor is not None:
            try:
                offset = int(base64.urlsafe_b64decode(cursor.encode("ascii")).decode("ascii"))
                if offset < 0:
                    raise ValueError
            except (ValueError, UnicodeDecodeError) as error:
                raise DomainError("invalid_argument", "Invalid pagination cursor") from error
        page = items[offset : offset + limit]
        next_offset = offset + len(page)
        next_cursor = (
            base64.urlsafe_b64encode(str(next_offset).encode("ascii")).decode("ascii")
            if next_offset < len(items)
            else None
        )
        return page, next_cursor

    def findings_list(
        self,
        workspace_id: str,
        scope: str | None = None,
        stage: str | None = None,
        code: str | None = None,
        source: str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        items = self.flow.list_findings(
            workspace_id, scope=scope, stage=stage, code=code, source=source
        )
        page, next_cursor = self._paginate(items, limit=limit, cursor=cursor)
        return {"items": page, "next_cursor": next_cursor}

    def artifact_attach(
        self,
        workspace_id: str,
        path: str,
        kind: str,
        note: str | None = None,
    ) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        raw = Path(path)
        candidate = raw if raw.is_absolute() else (folder / "pkg" / raw)
        resolved = candidate.resolve()
        allowed_roots = (
            folder.resolve(),
            self.project.state_dir.resolve(),
            self.project.root.resolve(),
        )
        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            raise DomainError(
                "path_not_allowed", "Artifact path must be inside workspace or allowed roots"
            )
        if not resolved.is_file():
            raise DomainError("invalid_argument", "Artifact path must point to an existing file")
        record = {
            "artifact_id": new_id("art"),
            "workspace_id": workspace_id,
            "job_id": None,
            "kind": kind,
            "path": str(resolved),
            "size": resolved.stat().st_size,
            "sha256": file_hash(resolved),
            "origin": "external",
            "note": note,
            "created_at": now(),
        }
        registry = folder / "artifacts.json"
        with locked(folder / ".artifacts.lock"):
            existing = read_json(registry) if registry.exists() else []
            if not isinstance(existing, list):
                existing = []
            existing.append(record)
            write_json(registry, existing)
        self.flow.append_external_event(workspace_id, "artifact_attached", artifact=record)
        return record

    def _collect_workspace_artifacts(self, workspace_id: str) -> list[dict[str, Any]]:
        folder = self.workspaces.folder(workspace_id)
        items: list[dict[str, Any]] = []
        registry = folder / "artifacts.json"
        if registry.is_file():
            attached = read_json(registry)
            if isinstance(attached, list):
                items.extend(entry for entry in attached if isinstance(entry, dict))
        for job_summary in self.jobs.list(workspace_id):
            job_id = job_summary["job_id"]
            job = self.jobs.get(job_id)
            job_dir = self.jobs.folder(job_id)
            check_path = job_dir / job["plan"]["result_file"]
            if not check_path.is_file():
                continue
            try:
                parsed = read_json(check_path)
            except (DomainError, OSError, ValueError):
                continue
            for name in parsed.get("artifacts", ()) if isinstance(parsed, dict) else ():
                if not isinstance(name, str):
                    continue
                target = (job_dir / name).resolve()
                if not target.is_relative_to(job_dir.resolve()) or not target.is_file():
                    continue
                suffix = target.suffix.lower()
                kind = (
                    "axmodel"
                    if suffix == ".axmodel"
                    else "onnx"
                    if suffix == ".onnx"
                    else "checkpoint"
                    if suffix in {".pt", ".pth", ".ckpt"}
                    else "config"
                    if suffix in {".json", ".yaml", ".yml"}
                    else "log"
                    if suffix == ".log"
                    else "other"
                )
                items.append(
                    {
                        "artifact_id": f"art_{hash_value({'job_id': job_id, 'path': str(target)})[:16]}",
                        "workspace_id": workspace_id,
                        "job_id": job_id,
                        "kind": kind,
                        "path": str(target),
                        "size": target.stat().st_size,
                        "sha256": file_hash(target),
                        "origin": "job",
                        "created_at": job.get("finished_at") or job.get("created_at") or "",
                    }
                )
        items.sort(
            key=lambda item: (str(item.get("created_at", "")), str(item.get("artifact_id", ""))),
            reverse=True,
        )
        return items

    def list_artifacts(
        self,
        workspace_id: str,
        kind: str | None = None,
        job_id: str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        items = self._collect_workspace_artifacts(workspace_id)
        if kind is not None:
            items = [item for item in items if item.get("kind") == kind]
        if job_id is not None:
            items = [item for item in items if item.get("job_id") == job_id]
        page, next_cursor = self._paginate(items, limit=limit, cursor=cursor)
        return {"items": page, "next_cursor": next_cursor}

    def get_artifact(self, artifact_id: str) -> dict[str, Any]:
        for workspace in self.workspaces.list():
            ws_id = workspace["workspace_id"]
            for item in self._collect_workspace_artifacts(ws_id):
                if item.get("artifact_id") == artifact_id:
                    return item
        raise DomainError("invalid_argument", f"Artifact not found: {artifact_id}")

    def _collect_reports(self, workspace_id: str) -> list[dict[str, Any]]:
        status = self.flow.status(workspace_id)
        folder = self.workspaces.folder(workspace_id)
        events = self.flow._events(folder)
        reports: list[dict[str, Any]] = []
        delivery = status.get("delivery") or {}
        delivery_status = status.get("delivery_status")
        if delivery_status in {"core_delivered", "sim_verified", "board_verified"}:
            kind = "core_delivery" if delivery_status == "core_delivered" else "s7"
            report_id = delivery.get("report_id") or f"rep_{kind}_{workspace_id}"
            reports.append(
                {
                    "report_id": report_id,
                    "kind": kind,
                    "stage": "s7_evaluate" if kind == "s7" else "s6_export_final",
                    "status": delivery_status,
                    "sha256": delivery.get("report_sha256") or hash_value(delivery),
                    "created_at": delivery.get("created_at") or status.get("updated_at") or "",
                    "payload": delivery,
                }
            )
        for event in events:
            if event["kind"] == "diagnosis_recorded":
                payload = event["payload"]
                stage = event.get("stage") or payload.get("stage") or ""
                kind = "s7_diagnosis" if stage == "s7_evaluate" else "s5_diagnosis"
                reports.append(
                    {
                        "report_id": payload["diagnosis_id"],
                        "kind": kind,
                        "stage": stage,
                        "status": payload.get("category", "recorded"),
                        "sha256": hash_value(payload),
                        "created_at": event.get("at", ""),
                        "payload": payload,
                    }
                )
        reports.sort(
            key=lambda item: (str(item.get("created_at", "")), str(item.get("report_id", ""))),
            reverse=True,
        )
        return reports

    def list_reports(
        self,
        workspace_id: str,
        kind: str | None = None,
        limit: int = 20,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        items = [
            {k: v for k, v in item.items() if k != "payload"}
            for item in self._collect_reports(workspace_id)
            if kind is None or item["kind"] == kind
        ]
        page, next_cursor = self._paginate(items, limit=limit, cursor=cursor)
        return {"items": page, "next_cursor": next_cursor}

    def get_report(self, workspace_id: str, report_id: str) -> dict[str, Any]:
        alias_map = {
            "s7": "s7",
            "core-delivery": "core_delivery",
            "core_delivery": "core_delivery",
            "s7-diagnosis": "s7_diagnosis",
            "s7_diagnosis": "s7_diagnosis",
            "s5-diagnosis": "s5_diagnosis",
            "s5_diagnosis": "s5_diagnosis",
        }
        target_kind = alias_map.get(report_id)
        for item in self._collect_reports(workspace_id):
            if item["report_id"] == report_id or (target_kind and item["kind"] == target_kind):
                return item["payload"] | {
                    "report_id": item["report_id"],
                    "kind": item["kind"],
                    "sha256": item["sha256"],
                }
        raise DomainError("invalid_argument", f"Report not found: {report_id}")
