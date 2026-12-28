"""AXERA project adapter using operator-pinned entrypoints."""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from string import Formatter
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from qat_mcp.core.config import Project, workspace_python
from qat_mcp.core.jobs import CommandPlan
from qat_mcp.core.store import (
    DomainError,
    confined,
    encode,
    file_hash,
    hash_value,
    id_path,
    read_json,
    write_json,
)
from qat_mcp.core.training_config import valid_training_parameter
from qat_mcp.core.workspace import digest as workspace_digest

from .axera_patch import AxeraToolchainPatch
from .axera_runtime import command
from .axera_vendor import bundle, quant_spec_upstream, verified
from .quant_spec_worker import REPORT as SPEC_REPORT

TOOLCHAIN_FIELDS = {"qat_axera_root", "axera_quant_spec", "pulsar2"}
CONTEXT_FIELDS = {
    "workspace",
    "job_dir",
    "dataset",
    "model_id",
    "profile_id",
    "pre_patch_source",
} | TOOLCHAIN_FIELDS
SPEC_OPERATIONS = {"export.precheck", "s4.structure_recheck"}
TRAINING_CONFIG_FILE = "training_config.json"
PROFILE_OPERATIONS = {
    "s3.quant_domain_profile": "quant_domain_profile_request.json",
    "s5.error_profile": "error_profile_request.json",
}
DELIVERY_ARTIFACTS = {
    "quant_config": ("s3.quant_config", "quant_config", (".json", ".yaml", ".yml")),
    "smoke_checkpoint": ("s4.smoke", "smoke_checkpoint", (".pt", ".pth", ".ckpt")),
    "preflight_axmodel": ("s4.pulsar2_compile", "preflight_axmodel", (".axmodel",)),
    "best_checkpoint": ("s5.best_checkpoint", "best_checkpoint", (".pt", ".pth", ".ckpt")),
    "quant_onnx": ("s6.final_export", "onnx", (".onnx",)),
    "pulsar2_config": ("s6.pulsar2_config", "pulsar2_config", (".json", ".yaml", ".yml")),
    "axmodel": ("s6.convert_axmodel", "axmodel", (".axmodel",)),
}


class ArtifactOutputError(DomainError):
    def __init__(self, finding_code: str, message: str, **details: Any) -> None:
        super().__init__("result_parse_failed", message, **details)
        self.finding_code = finding_code


def uses_quant_spec(operation: str | None, artifact_inputs: tuple[str, ...]) -> bool:
    return operation in SPEC_OPERATIONS or (operation == "export.final" and bool(artifact_inputs))


def relative_file(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path == Path("."):
        raise ValueError("Expected a path relative to the job directory")
    return path


def select_artifact(
    role: str, field: str, suffixes: tuple[str, ...], data: dict[str, Any], names: Iterable[str]
) -> tuple[str, str | None]:
    declared = data.get(field)
    expected = data.get(f"{field}_sha256")
    if expected is None:
        if role == "quant_config":
            expected = data.get("sha256")
        elif role == "preflight_axmodel":
            expected = data.get("axmodel_sha256")
    if isinstance(declared, dict):
        expected = declared.get("sha256", expected)
        declared = declared.get("path")
    if declared is None:
        candidates = [name for name in names if Path(name).suffix in suffixes]
        if len(candidates) == 1:
            declared = candidates[0]
    if not isinstance(declared, str) or Path(declared).suffix not in suffixes:
        raise DomainError(
            "entry_blocked", "Producer must identify the required artifact", role=role
        )
    try:
        return relative_file(declared).as_posix(), expected
    except ValueError as error:
        raise DomainError(
            "entry_blocked", "Producer supplied an invalid artifact path", role=role
        ) from error


def uv_launcher_hash(launcher: Path, interpreter: Path) -> str | None:
    """Hash the launcher body after checking the exact uv interpreter header."""
    python = os.fsencode(interpreter)
    with launcher.open("rb") as stream:
        header = stream.readline(4096)
        if header == b"#!/bin/sh\n":
            quoted = python.replace(b"'", b"'\"'\"'")
            wrapper = b"'''exec' '" + quoted + b'\' "$0" "$@"\n'
            if stream.readline(4096) != wrapper or stream.readline(4096) != b"' '''\n":
                return None
        elif header != b"#!" + python + b"\n" or any(byte in b" \t" for byte in python):
            return None
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Operation:
    entrypoint: str
    args: tuple[str, ...]
    inputs: dict[str, tuple[str, Path]]
    result_file: Path
    result_schema: dict[str, Any] | None
    required_artifacts: tuple[str, ...]
    cwd: str = "job"

    @classmethod
    def load(cls, name: str, data: dict[str, Any], entrypoints: dict[str, str]) -> Operation:
        role = data["entrypoint"]
        args = data.get("args", [])
        inputs = data.get("inputs", {})
        if role not in entrypoints or not isinstance(args, list) or not isinstance(inputs, dict):
            raise ValueError("Invalid operation entrypoint, args or inputs")
        bindings = {}
        for alias, binding in inputs.items():
            if (
                not alias.isidentifier()
                or alias in CONTEXT_FIELDS | {"opset"}
                or (name == "s2.qat_scope" and alias == "qat_scope_plan")
                or (name == "train.formal" and alias == "training_config")
                or (name in PROFILE_OPERATIONS and alias == "profile_request")
                or not isinstance(binding, dict)
                or set(binding) != {"checkpoint", "artifact"}
                or not isinstance(binding["checkpoint"], str)
                or not binding["checkpoint"]
            ):
                raise ValueError("Invalid artifact input declaration")
            bindings[alias] = binding["checkpoint"], relative_file(binding["artifact"])
        allowed = CONTEXT_FIELDS | bindings.keys() | DELIVERY_ARTIFACTS.keys() | {"init_checkpoint"}
        if name == "export.float_precheck":
            allowed.add("opset")
        if name == "s2.qat_scope":
            allowed.add("qat_scope_plan")
        if name == "s4.readiness_onnx":
            allowed.add("quant_spec_report")
        if name == "convert.preflight":
            allowed.add("quant_onnx")
        if name == "train.formal":
            allowed.add("training_config")
        if name in PROFILE_OPERATIONS:
            allowed.add("profile_request")
        for argument in args:
            if not isinstance(argument, str):
                raise TypeError("Operation arguments must be strings")
            for _, field, spec, conversion in Formatter().parse(argument):
                if field is not None and (field not in allowed or spec or conversion):
                    raise ValueError("Unknown operation argument placeholder")
        schema = data.get("result_schema")
        if schema is not None:
            if not isinstance(schema, dict):
                raise TypeError("result_schema must be a JSON Schema object")
            encode(schema)
            Draft202012Validator.check_schema(schema)
        artifacts = data.get("required_artifacts", [])
        if not isinstance(artifacts, list):
            raise TypeError("required_artifacts must be a list")
        artifacts = tuple(relative_file(item).as_posix() for item in artifacts)
        if len(set(artifacts)) != len(artifacts):
            raise ValueError("Duplicate required artifacts")
        result_file = relative_file(data.get("result_file", "check.json"))
        cwd = data.get("cwd", "job")
        if cwd not in ("job", "workspace"):
            raise ValueError("Expected job or workspace as operation cwd")
        return cls(role, tuple(args), bindings, result_file, schema, artifacts, cwd)


class AxeraAdapter:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.configured_operations: dict[str, Operation] = {}
        for name, operation in project.operations.items():
            try:
                self.configured_operations[name] = Operation.load(
                    name, operation, project.entrypoints
                )
            except (KeyError, SchemaError, TypeError, ValueError) as error:
                raise DomainError(
                    "invalid_argument",
                    "Invalid operation contract",
                    operation=name,
                ) from error

    def bound_artifact(
        self,
        checkpoint: dict[str, Any],
        name: str,
        expected_sha256: str | None = None,
        *,
        allow_failed: bool = False,
    ) -> tuple[Path, str]:
        if checkpoint.get("status") != "pass" and not (
            allow_failed and checkpoint.get("status") == "fail"
        ):
            raise DomainError("entry_blocked", "Upstream checkpoint has not passed")
        folder = self.artifact_job_folder(checkpoint)
        root = self.project.state_dir
        artifact = relative_file(name)
        key = ((folder / artifact).relative_to(root)).as_posix()
        pinned = next(
            (item["sha256"] for item in checkpoint.get("evidence_refs", []) if item["path"] == key),
            None,
        )
        if not pinned or (expected_sha256 is not None and pinned != expected_sha256):
            raise DomainError("entry_blocked", "Required artifact is not bound to the checkpoint")
        path = confined(folder, artifact)
        confined(self.project.state_dir, path)
        try:
            if not path.is_file() or file_hash(path) != pinned:
                raise DomainError("entry_blocked", "Required artifact is missing or stale")
        except OSError as error:
            raise DomainError("entry_blocked", "Required artifact is unreadable") from error
        return path, pinned

    def artifact_job_folder(self, checkpoint: dict[str, Any]) -> Path:
        job_id = checkpoint.get("data", {}).get("job_id")
        if not isinstance(job_id, str):
            raise DomainError("entry_blocked", "Required producer job evidence is missing")
        root = self.project.state_dir
        folder = id_path(root / "jobs", job_id, "job")
        workspace_id = checkpoint.get("workspace_id")
        if workspace_id and not (folder / "job.json").is_file():
            workspace = id_path(root / "workspaces", workspace_id, "ws")
            folder = id_path(workspace / "jobs", job_id, "job")
        return confined(root, folder)

    def delivery_artifact(
        self, role: str, checks: dict[str, Any]
    ) -> tuple[dict[str, str], dict[str, str]]:
        init_source = None
        if role == "init_checkpoint":
            ptq = checks.get("s3.ptq_baseline", {}).get("data", {})
            ptq = ptq.get("ptq_result", ptq)
            if (
                not isinstance(ptq, dict)
                or ptq.get("verdict") not in {"acceptable", "qat_required"}
                or type(ptq.get("warm_start")) is not bool
            ):
                raise DomainError(
                    "entry_blocked", "Formal QAT requires a recorded PTQ initialization decision"
                )
            init_source = "ptq" if ptq["warm_start"] else "fp32"
            producer = "s3.ptq_baseline" if ptq["warm_start"] else "s2.baseline"
            field, suffixes = f"{init_source}_checkpoint", (".pt", ".pth", ".ckpt")
        else:
            try:
                producer, field, suffixes = DELIVERY_ARTIFACTS[role]
            except KeyError as error:
                raise DomainError(
                    "practice_invalid", "Unknown delivery artifact role", role=role
                ) from error
        check = checks.get(producer, {})
        data = check.get("data", {})
        view = data.get("ptq_result", data) if producer == "s3.ptq_baseline" else data
        outputs = data.get("delivery_outputs")
        if isinstance(outputs, dict) and field in outputs:
            view = view | outputs
        folder = self.artifact_job_folder(check)
        refs = {
            str(path.relative_to(folder)): item["sha256"]
            for item in check.get("evidence_refs", [])
            if (path := confined(self.project.state_dir, Path(item["path"]))).is_relative_to(folder)
        }
        result_name = read_json(folder / "job.json")["plan"]["result_file"]
        declared, expected = select_artifact(
            role, field, suffixes, view, refs.keys() - {result_name}
        )
        if declared == result_name:
            raise DomainError(
                "entry_blocked", "The checkpoint result cannot fulfill an artifact role", role=role
            )
        path, checksum = self.bound_artifact(check, declared, expected)
        binding = {
            "checkpoint": producer,
            "check_id": check["check_id"],
            "path": str(path.relative_to(self.project.state_dir)),
            "sha256": checksum,
        }
        if init_source:
            binding["init_source"] = init_source
        if role == "quant_onnx":
            report = data.get("quant_spec", {})
            verified = report.get("inputs", {})
            strict = self.quant_spec_mode() == "strict"
            if (
                (strict and report.get("ok") is not True)
                or report.get("onnx") != {"path": declared, "sha256": checksum}
                or verified.get(declared) != checksum
                or any(refs.get(name) != pinned for name, pinned in verified.items())
            ):
                raise DomainError(
                    "entry_blocked", "Required final ONNX has no matching AXERA verification"
                )
            return binding, {str(folder / name): pinned for name, pinned in verified.items()}
        return binding, {str(path): checksum}

    def validate_outputs(
        self, roles: tuple[str, ...], data: dict[str, Any], folder: Path, artifacts: set[Path]
    ) -> dict[str, dict[str, str]]:
        if "smoke_checkpoint" in roles:
            selected = data.get("selected")
            loss = data.get("loss", selected.get("loss") if isinstance(selected, dict) else None)
            if type(loss) is not int and (type(loss) is not float or not isfinite(loss)):
                raise ArtifactOutputError(
                    "s4_smoke_loss_nonfinite", "Smoke must report a finite loss"
                )
            if data.get("checkpoint_loadable", data.get("strict_reload")) is not True:
                raise ArtifactOutputError(
                    "s4_smoke_failed", "Smoke must verify that its checkpoint loads"
                )
        if ("preflight_axmodel" in roles or "axmodel" in roles) and (
            type(data.get("exit_code", 0)) is not int or data.get("exit_code", 0) != 0
        ):
            code = (
                "s6_convert_axmodel_failed" if "axmodel" in roles else "s4_pulsar2_compile_failed"
            )
            raise ArtifactOutputError(code, "Compiler reported a failed exit")
        outputs = {}
        paths = {path.relative_to(folder).as_posix(): path for path in artifacts}
        for role in roles:
            definition = DELIVERY_ARTIFACTS.get(role)
            if definition is None:
                raise DomainError("practice_invalid", "Unknown output artifact role", role=role)
            _, field, suffixes = definition
            failure = {
                "smoke_checkpoint": "s4_smoke_checkpoint_missing",
                "preflight_axmodel": "s4_axmodel_missing",
                "best_checkpoint": "s5_best_checkpoint_missing",
                "axmodel": "s6_axmodel_missing",
            }.get(role, "artifact_output_invalid")
            names = ("best.pt",) if role == "best_checkpoint" else paths
            try:
                name, expected = select_artifact(role, field, suffixes, data, names)
            except DomainError as error:
                raise ArtifactOutputError(failure, str(error), role=role) from error
            path = paths.get(name)
            if role == "best_checkpoint" and name != "best.pt":
                raise ArtifactOutputError(
                    failure, "Register the selected training weights as best.pt", role=role
                )
            try:
                if path is None or not path.stat().st_size:
                    raise ArtifactOutputError(
                        failure, "Required output was not registered or is empty", role=role
                    )
                checksum = file_hash(path)
            except OSError as error:
                raise ArtifactOutputError(
                    failure, "Required output is unreadable", role=role
                ) from error
            if expected is not None and checksum != expected:
                code = "s6_axmodel_hash_mismatch" if role == "axmodel" else failure
                raise ArtifactOutputError(
                    code, "Required output hash does not match the result", role=role
                )
            outputs[role] = {"path": name, "sha256": checksum}
        return outputs

    def validate_best_selection(
        self, training: dict[str, Any] | None, best: dict[str, str]
    ) -> dict[str, Any]:
        code = "s5_best_selection_invalid"
        if training is None:
            raise ArtifactOutputError(code, "Best checkpoint requires formal training evidence")
        selection = training["data"].get("best_selection")
        if not isinstance(selection, dict):
            raise ArtifactOutputError(code, "Formal training must report its best selection")
        candidates = selection.get("candidates")
        metric, direction = selection.get("selected_metric"), selection.get("direction")
        if (
            not isinstance(metric, str)
            or not metric.strip()
            or direction not in ("min", "max")
            or not isinstance(candidates, list)
            or not candidates
            or any(not isinstance(candidate, dict) for candidate in candidates)
        ):
            raise ArtifactOutputError(
                code, "Best selection requires a metric, direction and candidates"
            )
        progress = [
            field
            for field in ("epoch", "step")
            if all(type(c.get(field)) is int and c[field] >= 0 for c in candidates)
        ]
        if not progress or any(
            field not in progress and any(field in c for c in candidates)
            for field in ("epoch", "step")
        ):
            raise ArtifactOutputError(
                code, "Best candidates must report consistent epoch or global step"
            )
        ranks = {}
        for candidate in candidates:
            name, score = candidate.get("checkpoint"), candidate.get("metric")
            try:
                if not isinstance(name, str) or relative_file(name).as_posix() != name:
                    raise ValueError
            except ValueError as error:
                raise ArtifactOutputError(
                    code, "Best candidate requires a job-relative checkpoint"
                ) from error
            if name in ranks or (
                type(score) is not int and (type(score) is not float or not isfinite(score))
            ):
                raise ArtifactOutputError(
                    code, "Best candidates require unique checkpoints and finite scores"
                )
            ranks[name] = (
                score if direction == "min" else -score,
                *(candidate[p] for p in progress),
            )
        selected = selection.get("selected_checkpoint")
        if not isinstance(selected, str) or ranks.get(selected) != min(ranks.values()):
            raise ArtifactOutputError(
                code, "Select the best metric and the earliest epoch or step on a tie"
            )
        try:
            _, checksum = self.bound_artifact(training, selected)
        except (DomainError, OSError) as error:
            raise ArtifactOutputError(
                code, "Selected weights must be registered by formal training"
            ) from error
        if checksum != best["sha256"]:
            raise ArtifactOutputError(code, "best.pt differs from the selected training weights")
        return {
            **selection,
            "tie_break": progress,
            "training_check_id": training["check_id"],
            "selected_sha256": checksum,
        }

    def plan(
        self,
        operation: str,
        workspace: Path,
        job_dir: Path,
        predecessors: dict[str, Any] | None = None,
        *,
        source_patch: dict[str, Any] | None = None,
        artifact_inputs: tuple[str, ...] = (),
        training_advice: Callable[[], tuple[dict, str | None]] | None = None,
        profile_request: dict[str, Any] | None = None,
    ) -> CommandPlan:
        configured = self.configured_operations.get(operation)
        if (
            configured is None
            and operation == "s4.readiness_onnx"
            and "export.precheck" in self.configured_operations
        ):
            check = (predecessors or {}).get("s4.structure", {})
            local = check["evidence_refs"][0]
            source = confined(self.project.state_dir, Path(local["path"]))
            return CommandPlan(
                [
                    sys.executable,
                    str(Path(__file__).with_name("quant_spec_worker.py")),
                    "diagnose",
                    str(source),
                    str(job_dir),
                ],
                str(job_dir),
                (),
                "check.json",
                input_hashes={str(source): local["sha256"]},
            )
        if configured is None:
            raise DomainError(
                "unsupported_capability",
                "Project does not configure this operation",
                operation=operation,
            )
        script = confined(workspace, Path(self.project.entrypoints[configured.entrypoint]))
        if not script.is_file():
            raise DomainError(
                "entry_blocked",
                "Configured project entrypoint is missing",
                entrypoint=configured.entrypoint,
            )
        values = {
            "workspace": str(workspace),
            "job_dir": str(job_dir),
            "dataset": str(self.project.dataset or ""),
            "model_id": self.project.model["id"],
            "profile_id": self.project.profile["id"],
        }
        referenced = {
            field for argument in configured.args for _, field, _, _ in Formatter().parse(argument)
        }
        if source_patch and operation == "s2.equivalence" and "pre_patch_source" not in referenced:
            raise DomainError("entry_blocked", "Equivalence must bind the pre-patch source")
        source_revisions = {}
        if "pre_patch_source" in referenced:
            if source_patch is None:
                raise DomainError("entry_blocked", "Operation requires a registered source patch")
            snapshot = confined(workspace.parent, Path(source_patch["pre_patch_source"]))
            expected = source_patch["pre_state_digest"]
            if not snapshot.is_dir() or workspace_digest(snapshot) != expected:
                raise DomainError("entry_blocked", "Pre-patch source snapshot is missing or stale")
            values["pre_patch_source"] = str(snapshot)
            source_revisions[str(snapshot)] = expected
        patch = self.toolchain_patch(workspace)
        revision = patch.active()
        if (
            revision
            and operation
            in {
                "s3.graph_alignment",
                "s3.quant_config",
                "s3.ptq_baseline",
                "train.smoke",
                "train.formal",
                "export.precheck",
                "export.final",
            }
            and "qat_axera_root" not in referenced
        ):
            raise DomainError(
                "entry_blocked",
                "Operation must bind the registered QAT.axera source",
                operation=operation,
            )
        input_hashes = patch.binding(revision)
        if operation in PROFILE_OPERATIONS and "profile_request" in referenced:
            req_name = PROFILE_OPERATIONS[operation]
            if configured.result_file == Path(req_name):
                raise DomainError(
                    "invalid_argument",
                    "Profile operation requires a distinct request input and result file",
                )
            req_path = job_dir / req_name
            write_json(req_path, profile_request or {})
            values["profile_request"] = str(req_path)
            input_hashes[str(req_path)] = file_hash(req_path)
        training_config = None
        if operation == "train.formal" and "training_config" in referenced:
            if training_advice is None or configured.result_file == Path(TRAINING_CONFIG_FILE):
                raise DomainError(
                    "invalid_argument",
                    "Formal training requires a distinct training configuration input and result file",
                )
            advice, advice_check_id = training_advice()
            path = job_dir / TRAINING_CONFIG_FILE
            write_json(path, advice["suggested_training_config"])
            checksum = file_hash(path)
            values["training_config"] = str(path)
            input_hashes[str(path)] = checksum
            training_config = {
                "path": path.relative_to(self.project.state_dir).as_posix(),
                "sha256": checksum,
                "sources": advice["training_config_sources"],
                "conflicts": advice["conflicts"],
                "advice_check_id": advice_check_id,
                "knowledge_provenance": advice["knowledge_provenance"],
            }
        structure = (predecessors or {}).get("s4.structure", {})
        if (
            operation == "s4.readiness_onnx"
            and "quant_spec_report" in referenced
            and "quant_spec_report" not in configured.inputs
        ):
            path, checksum = self.bound_artifact(structure, SPEC_REPORT, allow_failed=True)
            values["quant_spec_report"] = str(path)
            input_hashes[str(path)] = checksum
        if "qat_axera_root" in referenced:
            values["qat_axera_root"] = (
                str(patch.snapshot_root(revision)) if revision else self.qat_axera()["root"]
            )
        if "axera_quant_spec" in referenced:
            values["axera_quant_spec"] = self.quant_spec()["path"]
        if "pulsar2" in referenced:
            values["pulsar2"] = str(self.pulsar2_path(workspace))
        if "opset" in referenced:
            values["opset"] = "21"
        for alias, (checkpoint_id, artifact) in configured.inputs.items():
            checkpoint = (predecessors or {}).get(checkpoint_id, {})
            path, checksum = self.bound_artifact(
                checkpoint,
                artifact.as_posix(),
                allow_failed=operation == "s4.readiness_onnx" and checkpoint_id == "s4.structure",
            )
            values[alias] = str(path)
            input_hashes[str(path)] = checksum
        artifact_bindings = {}
        if operation == "s2.qat_scope" and "qat_scope_plan" in referenced:
            plan = (predecessors or {}).get("s2.qat_scope_plan")
            if not plan:
                raise DomainError("entry_blocked", "Run a current S2 QAT scope plan first")
            evidence = plan["evidence_refs"][0]
            path = confined(self.project.state_dir, Path(evidence["path"]))
            values["qat_scope_plan"] = str(path)
            input_hashes[str(path)] = evidence["sha256"]
            artifact_bindings["qat_scope_plan"] = {
                "check_id": plan["check_id"],
                "path": evidence["path"],
                "sha256": evidence["sha256"],
            }
        for role in artifact_inputs:
            binding, pins = self.delivery_artifact(role, predecessors or {})
            absolute = str(self.project.state_dir / binding["path"])
            if role in referenced and role not in configured.inputs:
                values[role] = absolute
            if (role == "quant_config" and role in referenced and values[role] != absolute) or (
                not any(values.get(field) == absolute for field in referenced)
            ):
                raise DomainError(
                    "entry_blocked", "Operation must bind its required artifact", role=role
                )
            artifact_bindings[role] = binding
            input_hashes.update(pins)
        if operation == "convert.preflight":
            recheck = (predecessors or {}).get("s4.structure_recheck", {})
            verified = recheck.get("data", {}).get("quant_spec", {})
            strict = self.quant_spec_mode() == "strict"
            if (
                isinstance(verified.get("onnx"), dict)
                and isinstance(verified.get("inputs"), dict)
                and (not strict or verified.get("ok") is True)
            ):
                graph = verified["onnx"]
                path, checksum = self.bound_artifact(recheck, graph["path"], graph["sha256"])
                if "quant_onnx" in referenced and "quant_onnx" not in configured.inputs:
                    values["quant_onnx"] = str(path)
                if not any(values.get(field) == str(path) for field in referenced):
                    raise DomainError(
                        "entry_blocked", "Trial compilation must bind the verified QuantONNX"
                    )
                input_hashes[str(path)] = checksum
                for name, digest in verified["inputs"].items():
                    if name != graph["path"]:
                        data_path, data_hash = self.bound_artifact(recheck, name, digest)
                        input_hashes[str(data_path)] = data_hash
        python = self.project.python_for(workspace)
        if not python.is_file() or not os.access(python, os.X_OK):
            raise DomainError("entry_blocked", "Project Python is unavailable; complete S1 setup")
        argv = [str(python), str(script)]
        argv.extend(argument.format_map(values) for argument in configured.args)
        postprocess = []
        if uses_quant_spec(operation, artifact_inputs):
            verifier, revision, bundled, pins = self._spec_verifier()
            input_hashes.update(pins)
            postprocess = [
                str(python),
                str(Path(__file__).with_name("quant_spec_worker.py")),
                str(job_dir),
                configured.result_file.as_posix(),
                str(verifier),
                revision,
                "bundled" if bundled else "external",
            ]
        return CommandPlan(
            argv,
            str(workspace if configured.cwd == "workspace" else job_dir),
            self.project.env_keys,
            configured.result_file.as_posix(),
            input_hashes=input_hashes,
            result_schema=configured.result_schema,
            required_artifacts=configured.required_artifacts,
            postprocess_argv=postprocess,
            workspace=str(workspace),
            source_revisions=source_revisions,
            artifact_bindings=artifact_bindings,
            dataset_path=values["dataset"] or None
            if operation == "s2.dataset" and "dataset" in referenced
            else None,
            training_config=training_config,
        )

    def operations(self) -> list[str]:
        operations = set(self.configured_operations)
        if "export.precheck" in operations:
            operations.add("s4.readiness_onnx")
        return sorted(operations)

    def qat_scope_plan(self, knowledge_refs: list[dict[str, Any]]) -> dict[str, Any]:
        explicit = self.project.profile.get("qat_scope", {})
        if not isinstance(explicit, dict):
            raise DomainError("invalid_argument", "Profile QAT scope must be a table")
        selectors = {}
        for field in ("include_modules", "exclude_modules", "exclude_roles"):
            entries = explicit.get(field, self.project.model.get(field, []))
            if not isinstance(entries, list) or any(
                not isinstance(entry, str) or not entry.strip() for entry in entries
            ):
                raise DomainError(
                    "invalid_argument", "QAT scope must use nonempty names", field=field
                )
            selectors[field] = list(dict.fromkeys(entries))
        forward_change = explicit.get("forward_change", False)
        recipe = explicit.get("required_recipe")
        if type(forward_change) is not bool or (
            recipe is not None and (not isinstance(recipe, str) or not recipe.strip())
        ):
            raise DomainError("invalid_argument", "Invalid QAT scope patch requirements")
        return {
            "model_id": self.project.model["id"],
            "mode": "selected_modules" if selectors["include_modules"] else "full",
            **selectors,
            "forward_change": forward_change,
            "required_recipe": recipe,
            "selected_from": "profile" if explicit else "model_defaults",
            "knowledge_refs": knowledge_refs,
        }

    def select_qat_scope(self, plan: dict[str, Any], proposals: list[dict[str, Any]]) -> dict:
        if not proposals:
            return plan | {"qat_scope_proposals": []}
        model_tags = self.project.model.get("tags")
        tags = {self.project.model["id"]}
        if isinstance(model_tags, list):
            tags.update(tag for tag in model_tags if isinstance(tag, str))
        variant = self.project.model.get("variant")
        applicable = [
            proposal
            for proposal in proposals
            if (
                not proposal["applies_to"].get("model_tags")
                or tags.intersection(proposal["applies_to"]["model_tags"])
            )
            and (
                not proposal["applies_to"].get("variants")
                or variant in proposal["applies_to"]["variants"]
            )
        ]
        plan = plan | {"qat_scope_proposals": applicable}
        if not applicable or plan.get("selected_from") != "model_defaults":
            return plan
        selected = min(
            applicable,
            key=lambda item: (
                -item["priority"],
                bool(item["include_modules"]),
                -len(item["include_modules"]),
                len(item["exclude_modules"]) + len(item["exclude_roles"]),
                item["knowledge_id"],
            ),
        )
        return plan | {
            "selected_from": f"knowledge:{selected['knowledge_id']}",
            "mode": "selected_modules" if selected["include_modules"] else "full",
            **{
                key: selected[key]
                for key in (
                    "include_modules",
                    "exclude_modules",
                    "exclude_roles",
                    "forward_change",
                    "required_recipe",
                )
            },
        }

    def training_advice(self, routed: dict[str, Any], schema: dict[str, dict]) -> dict[str, Any]:
        explicit = self.project.profile.get("training_config", {})
        if not isinstance(explicit, dict):
            raise DomainError("invalid_argument", "Profile training_config must be a table")
        for key, value in explicit.items():
            if key in schema and not valid_training_parameter(schema[key], value):
                raise DomainError(
                    "invalid_argument", "Invalid core training parameter", parameter=key
                )
        suggested = routed["suggested_parameters"]
        resolved = suggested | explicit
        overridden = [
            (conflict["parameter"], conflict["suggested"])
            for conflict in routed.get("parameter_conflicts", [])
        ]
        overridden.extend(
            (key, suggested[key]) for key in sorted(suggested.keys() & explicit.keys())
        )
        conflicts = []
        for key, value in overridden:
            if value != resolved[key]:
                conflict = {"parameter": key, "suggested": value, "selected": resolved[key]}
                if conflict not in conflicts:
                    conflicts.append(conflict)
        sources = {
            key: (
                ("default:" if origin["field"] == "training_defaults" else "knowledge:")
                + origin["entry"]
            )
            for key, origin in routed["parameter_sources"].items()
        }
        try:
            config_sha256 = hash_value(resolved)
        except (TypeError, ValueError) as error:
            raise DomainError(
                "invalid_argument", "Training configuration must contain JSON values"
            ) from error
        return {
            "knowledge_refs": routed["knowledge_refs"],
            "suggested_training_config": resolved,
            "training_config_sources": sources | dict.fromkeys(explicit, "profile"),
            "training_config_extensions": sorted(resolved.keys() - schema.keys()),
            "training_config_sha256": config_sha256,
            "conflicts": conflicts,
        }

    def quant_spec_mode(self) -> str:
        mode = (
            self.project.toolchain.get("axera_quant_spec", {}).get("spec_mode")
            or self.project.toolchain.get("axera_quant", {}).get("spec_mode")
            or "advisory"
        )
        return str(mode)

    def quant_spec(self) -> dict[str, str]:
        if "path" in self.project.toolchain.get("axera_quant_spec", {}):
            return self.project.toolchain["axera_quant_spec"]
        root, manifest = bundle("AXERA_QUANT_SPEC")
        return {
            "path": str(root / "verify_qat_onnx.py"),
            "sha256": manifest["files"]["verify_qat_onnx.py"],
        }

    def _spec_verifier(self) -> tuple[Path, str, bool, dict[str, str]]:
        if "path" in self.project.toolchain.get("axera_quant_spec", {}):
            pin = self.quant_spec()
            if not self.toolchain(("axera_quant_spec",))[0]:
                raise DomainError("entry_blocked", "Configured AXERA_QUANT_SPEC pin is invalid")
            return Path(pin["path"]), pin.get("revision", ""), False, {pin["path"]: pin["sha256"]}
        root, manifest = bundle("AXERA_QUANT_SPEC")
        pins = {
            str(confined(root, Path(name))): checksum
            for name, checksum in manifest["files"].items()
            if name.startswith("src/") and name.endswith(".py")
        }
        return root / "src/verify_qat_onnx.py", manifest["revision"], True, pins

    def qat_axera(self) -> dict[str, str]:
        if "qat_axera" in self.project.toolchain:
            return self.project.toolchain["qat_axera"]
        root, manifest = bundle("QAT.axera")
        return {"root": str(root), "revision": manifest["revision"]}

    def toolchain_patch(self, workspace: Path) -> AxeraToolchainPatch:
        return AxeraToolchainPatch(workspace, Path(self.qat_axera().get("root", "")))

    def quant_config_path(self, workspace: Path) -> tuple[Path, str]:
        configured = self.project.profile.get("quant_config")
        if not configured:
            raise DomainError("config_not_found", "Profile does not declare a quantization config")
        try:
            relative = relative_file(configured)
        except (TypeError, ValueError) as error:
            raise DomainError(
                "path_not_allowed", "Quantization config must be workspace-relative"
            ) from error
        return confined(workspace, relative), "profile"

    def resolve_quant_config(self, workspace: Path) -> dict[str, str]:
        path, source = self.quant_config_path(workspace)
        if not path.is_file():
            raise DomainError("config_not_found", "Quantization configuration file is missing")
        return {
            "path": path.relative_to(workspace.resolve()).as_posix(),
            "source": source,
            "profile": self.project.profile["id"],
            "sha256": file_hash(path),
        }

    def entrypoints(self, workspace: Path) -> dict[str, dict[str, Any]]:
        return {
            role: {"exists": path.is_file(), "sha256": file_hash(path) if path.is_file() else None}
            for role, name in self.project.entrypoints.items()
            for path in (confined(workspace, Path(name)),)
        }

    def toolchain(self, names: tuple[str, ...]) -> tuple[bool, dict[str, Any]]:
        availability: dict[str, bool] = {}
        for name in names:
            item = (
                self.quant_spec()
                if name == "axera_quant_spec"
                else self.project.toolchain.get(name, {})
            )
            path = Path(item.get("path", ""))
            pin = item.get("sha256")
            availability[name] = bool(
                path.is_absolute()
                and path.is_file()
                and pin
                and file_hash(path) == pin
                and (name == "axera_quant_spec" or os.access(path, os.X_OK))
            )
        return all(availability.values()), availability

    def quant_toolchain(self, workspace: Path) -> tuple[bool, dict[str, Any]]:
        spec_ok, details = self.toolchain(("axera_quant_spec",))
        details["axera_quant_spec_upstream"] = quant_spec_upstream(workspace)
        if "path" not in self.project.toolchain.get("axera_quant_spec", {}):
            spec_ok = spec_ok and verified("AXERA_QUANT_SPEC")
            details["axera_quant_spec"] = spec_ok
            details["axera_quant_spec_revision"] = bundle("AXERA_QUANT_SPEC")[1]["revision"]
        config = self.qat_axera()
        if "qat_axera" not in self.project.toolchain:
            matches = verified("QAT.axera")
            return spec_ok and matches, details | {
                "qat_axera": {"revision": config["revision"], "pinned": matches}
            }
        root = Path(config.get("root", "."))
        revision = None
        clean = False
        if root.is_absolute() and (root / "utils" / "ax_quantizer.py").is_file():
            command_prefix = ["git", "-C", str(root)]
            result = command([*command_prefix, "rev-parse", "--verify", "HEAD"], workspace)
            if result is not None and result.returncode == 0:
                revision = result.stdout.strip()
            status = command(
                [*command_prefix, "status", "--porcelain", "--untracked-files=no"], workspace
            )
            clean = status is not None and status.returncode == 0 and not status.stdout.strip()
        matches = bool(revision and config.get("revision") == revision and clean)
        return spec_ok and matches, details | {
            "qat_axera": {"revision": revision, "pinned": matches}
        }

    def axnn_python(self, workspace: Path) -> Path:
        configured = self.project.toolchain.get("axnn", {}).get("python")
        if configured:
            return Path(configured)
        return workspace_python(workspace, "axera")

    def pulsar2_path(self, workspace: Path) -> Path:
        configured = self.project.toolchain.get("pulsar2", {}).get("path")
        if configured:
            return Path(configured)
        return self.axnn_python(workspace).with_name("pulsar2")

    def conversion_toolchain(self, workspace: Path) -> tuple[bool, dict[str, Any]]:
        config = self.project.toolchain.get("pulsar2", {})
        pulsar2 = self.pulsar2_path(workspace)
        interpreter = self.axnn_python(workspace)
        pin_mode = None
        try:
            if pulsar2.is_absolute() and pulsar2.is_file() and os.access(pulsar2, os.X_OK):
                if (
                    not config.get("path")
                    and config.get("launcher_sha256")
                    and config["launcher_sha256"] == uv_launcher_hash(pulsar2, interpreter)
                ):
                    pin_mode = "launcher_sha256"
                elif config.get("sha256") and config["sha256"] == file_hash(pulsar2):
                    pin_mode = "sha256"
        except OSError:
            pass
        result = command([str(pulsar2), "version"], workspace) if pin_mode else None
        version = None
        if result is not None and result.returncode == 0:
            version = next(
                (
                    line.split(":", 1)[1].strip()
                    for line in result.stdout.splitlines()
                    if line.lower().startswith("version:")
                ),
                None,
            )
        axnn = command(
            [
                str(interpreter),
                "-c",
                (
                    "import axnn, sys; from importlib.metadata import version; "
                    "print(version('axnn') if sys.version_info[:2] == (3, 13) else '')"
                ),
            ],
            workspace,
        )
        axnn_version = axnn.stdout.strip() if axnn is not None and axnn.returncode == 0 else None
        return (
            version is not None and config.get("version") == version and axnn_version == "9.0",
            {
                "pulsar2_version": version,
                "pulsar2_path": str(pulsar2),
                "pulsar2_pinned": pin_mode is not None,
                "pulsar2_pin_mode": pin_mode,
                "pulsar2_exit_code": result.returncode if result is not None else None,
                "axnn_version": axnn_version,
                "axnn_python": str(interpreter),
            },
        )
