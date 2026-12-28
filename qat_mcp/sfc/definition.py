"""Validated declarative stage definitions and discovery projection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml

from qat_mcp.core.store import DomainError, hash_value

from .transitions import Route

STEP_TOOLS = {
    "qat_axera_toolchain_patch",
    "qat_patch_import",
    "qat_checkpoint_run",
    "qat_workspace_create",
    "qat_entrypoint_scaffold",
    "qat_flow_advance",
    "qat_flow_diagnose",
    "qat_eval",
    "qat_export",
    "qat_train",
    "qat_convert",
    "qat_quant_domain_profile",
    "qat_error_profile",
    "qat_checkpoint_record",
}
STEP_ACTIONS = {"install_dependencies", "analyze_failure"}


@dataclass(frozen=True)
class Checkpoint:
    id: str
    required: bool
    runner: str | None
    operation: str | None
    after: tuple[str, ...]
    required_when_operation: bool = False
    skip_on_failure: bool = False
    skip_on_error: bool = False
    rule_ids: tuple[str, ...] = ()
    auto_run: bool = False
    allow_failed_dependencies: bool = False
    artifact_inputs: tuple[str, ...] = ()
    required_when: tuple[str, str, str] | None = None
    forceable: bool = False
    waivable: bool = False
    human_confirm: bool = False
    exception_findings: tuple[str, ...] = ()
    artifact_outputs: tuple[str, ...] = ()
    dataset_coverage: str | None = None

    def has_dataset_coverage(self, result: dict[str, Any]) -> bool:
        coverage = result["data"].get("validated_coverage")
        return self.dataset_coverage is None or (
            isinstance(coverage, dict) and coverage.get("mode") == self.dataset_coverage
        )

    def enabled(self, checks: dict[str, Any]) -> bool:
        if self.required_when is None:
            return True
        code, field, value = self.required_when
        result = checks.get(code, {})
        return result.get("status") == "pass" and result.get("data", {}).get(field) == value

    def permits_exception(self, result: dict[str, Any]) -> bool:
        if result["status"] != "fail":
            return False
        if not self.exception_findings:
            return True
        data = result["data"]
        reported = data.get("findings", [])
        reported = reported if isinstance(reported, list) else []
        codes = [item.get("code") if isinstance(item, dict) else item for item in reported]
        if not codes:
            codes = [data.get("code") or data.get("rule")]
        return all(code in self.exception_findings for code in codes)

    def skip_reason(self, result: dict[str, Any]) -> str | None:
        if self.skip_on_failure and result["status"] == "fail":
            return "optional_preflight_failed"
        if (
            self.skip_on_error
            and result["status"] == "error"
            and result["data"].get("status") in {"failed", "result_parse_failed"}
        ):
            return "optional_preflight_error"
        return None


@dataclass(frozen=True)
class Step:
    tool: str | None = None
    checkpoint: str | None = None
    action: str | None = None
    when: str | None = None
    arguments: dict[str, str | int] | None = None

    def __post_init__(self) -> None:
        if self.action is not None:
            if self.tool is not None or self.action not in STEP_ACTIONS:
                raise ValueError("Invalid Agent step")
        elif self.tool not in STEP_TOOLS:
            raise ValueError(f"Unknown subflow tool {self.tool}")
        if (self.tool in {"qat_checkpoint_run", "qat_checkpoint_record"}) != (
            self.checkpoint is not None
        ):
            raise ValueError("Only checkpoint calls take a checkpoint reference")
        if self.when is not None and (not isinstance(self.when, str) or not self.when.strip()):
            raise ValueError("Subflow step condition must be a nonempty string")
        if self.arguments is not None and (
            self.tool is None
            or not isinstance(self.arguments, dict)
            or any(
                not isinstance(name, str) or type(value) not in {str, int}
                for name, value in self.arguments.items()
            )
        ):
            raise ValueError("Invalid subflow tool arguments")

    def blueprint(self, checkpoints: dict[str, Checkpoint]) -> dict[str, Any]:
        result = {"tool": self.tool} if self.tool else {"action": self.action}
        if self.checkpoint:
            check = checkpoints[self.checkpoint]
            result.update(checkpoint=self.checkpoint, operation=check.operation)
            if check.auto_run:
                result["auto_run"] = True
        if self.when:
            result["when"] = self.when
        if self.action == "analyze_failure":
            result["description"] = (
                "Read the current Attempt's failed CheckResult from qat_flow_status. "
                "Use qat_flow_history to find its knowledge_routed event with trigger "
                "check_failed and matching source_check_id and attempt_id. "
                + (
                    "If payload.needs_agent_analysis is true, or a historical event has no flag "
                    "and no rule_match, finding_match, symptom_match or structure_overlap in its "
                    "knowledge reference reasons, "
                    if self.when == "failure_knowledge_insufficient"
                    else "If result.empty_reason is no_match or pack_unavailable, "
                )
                + "inspect the check evidence, related Job status "
                "and logs, reports, and upstream Handoff when available. Identify the likely "
                "cause, evidence, and next verification step. Use the stage's existing repair, "
                "retry, or evidence-bound transition process as appropriate."
            )
        if self.tool == "qat_flow_diagnose":
            result["description"] = (
                "Register the Agent's diagnosis with workspace_id, the current failed "
                "failure_checkpoint, the supported category for the suspected cause, "
                "suspected_cause, and a reason tied to the observed evidence. If routing is "
                "needed, use the returned diagnosis_id with qat_flow_route."
            )
        if self.arguments is not None:
            result["arguments"] = self.arguments
        return result


@dataclass(frozen=True)
class Stage:
    id: str
    name: str
    checkpoints: dict[str, Checkpoint]
    subflows: dict[str, tuple[Step, ...]]

    def subflow_for(self, checkpoint: str | None) -> str | None:
        if checkpoint is None:
            return None
        return next(
            (
                code
                for code, steps in self.subflows.items()
                if any(step.checkpoint == checkpoint for step in steps)
            ),
            None,
        )

    def subflow_blueprint(self) -> list[dict[str, Any]]:
        return [
            {"id": code, "steps": [step.blueprint(self.checkpoints) for step in steps]}
            for code, steps in self.subflows.items()
        ]


@dataclass(frozen=True)
class Practice:
    id: str
    version: str
    stages: tuple[Stage, ...]
    compatible_evidence: tuple[str, ...] = ()
    source: Path | None = None
    routes: tuple[Route, ...] = ()

    @classmethod
    def load(cls, path: Path, runners: set[str]) -> Practice:
        try:
            raw = yaml.load(path.read_text(), Loader=UniqueKeyLoader)
            stages = []
            for item in raw["stages"]:
                checks = {}
                operations = set()
                for code, data in item["checkpoints"].items():
                    runner = data.get("runner")
                    operation = data.get("operation")
                    after = tuple(data.get("after", ()))
                    required = data["required"]
                    conditional = data.get("required_when_operation", False)
                    skippable = data.get("skip_on_failure", False)
                    skip_error = data.get("skip_on_error", False)
                    auto_run = data.get("auto_run", False)
                    allow_failed = data.get("allow_failed_dependencies", False)
                    inputs = data.get("artifact_inputs", [])
                    outputs = data.get("artifact_outputs", [])
                    coverage = data.get("dataset_coverage")
                    if coverage is not None and (
                        coverage not in ("splits", "training", "validation")
                        or not (operation or (coverage == "validation" and runner == "external"))
                    ):
                        raise ValueError(f"Invalid dataset coverage contract on checkpoint {code}")
                    condition = data.get("required_when")
                    approval_flags = tuple(
                        data.get(key, False) for key in ("forceable", "waivable", "human_confirm")
                    )
                    exception_findings = data.get("exception_findings", [])
                    if type(required) is not bool or bool(runner) == bool(operation):
                        raise ValueError(f"Invalid checkpoint {code}")
                    if (
                        type(conditional) is not bool
                        or type(skippable) is not bool
                        or type(skip_error) is not bool
                        or (conditional and (required or not operation))
                        or (skippable and not conditional)
                        or (skip_error and not skippable)
                    ):
                        raise ValueError(f"Invalid Gate condition on checkpoint {code}")
                    if runner and runner not in runners:
                        raise ValueError(f"Unknown runner {runner}")
                    if operation and (not isinstance(operation, str) or operation in operations):
                        raise ValueError(f"Invalid or repeated operation {operation}")
                    if any(predecessor not in checks for predecessor in after):
                        raise ValueError(f"Checkpoint {code} must refer to earlier checkpoints")
                    if (
                        any(
                            not isinstance(roles, list)
                            or any(
                                not isinstance(role, str) or not role.isidentifier()
                                for role in roles
                            )
                            or len(set(roles)) != len(roles)
                            for roles in (inputs, outputs)
                        )
                        or ((inputs or outputs) and not operation)
                        or any(type(value) is not bool for value in approval_flags)
                        or (any(approval_flags) and not operation)
                        or (any(approval_flags[:2]) and not required)
                        or not isinstance(exception_findings, list)
                        or any(not isinstance(code, str) or not code for code in exception_findings)
                        or (exception_findings and not any(approval_flags[:2]))
                    ):
                        raise ValueError(
                            f"Invalid artifact or approval contract on checkpoint {code}"
                        )
                    if condition is not None:
                        if (
                            required
                            or conditional
                            or not isinstance(condition, dict)
                            or set(condition) != {"checkpoint", "field", "equals"}
                            or any(
                                not isinstance(value, str) or not value
                                for value in condition.values()
                            )
                            or condition["checkpoint"] not in after
                            or not checks[condition["checkpoint"]].required
                        ):
                            raise ValueError(f"Invalid checkpoint condition on {code}")
                        condition = condition["checkpoint"], condition["field"], condition["equals"]
                    if any(checks[predecessor].required_when_operation for predecessor in after):
                        raise ValueError(f"Checkpoint {code} depends on a conditional check")
                    if type(auto_run) is not bool or (
                        auto_run and (required or not runner or len(after) != 1)
                    ):
                        raise ValueError(f"Invalid automatic checkpoint {code}")
                    if type(allow_failed) is not bool or (
                        allow_failed and (required or conditional or auto_run or not after)
                    ):
                        raise ValueError(f"Invalid diagnostic dependencies for checkpoint {code}")
                    rules = data.get("rules", [])
                    if not isinstance(rules, list):
                        raise TypeError(f"Invalid rules on checkpoint {code}")
                    rule_ids = tuple(rule["id"] for rule in rules)
                    if any(not isinstance(item, str) or not item.strip() for item in rule_ids):
                        raise ValueError(f"Invalid rule ID on checkpoint {code}")
                    if len(rule_ids) != len(set(rule_ids)):
                        raise ValueError(f"Duplicate rule ID on checkpoint {code}")
                    checks[code] = Checkpoint(
                        code,
                        required,
                        runner,
                        operation,
                        after,
                        conditional,
                        skippable,
                        skip_error,
                        rule_ids,
                        auto_run,
                        allow_failed,
                        tuple(inputs),
                        condition,
                        *approval_flags,
                        tuple(exception_findings),
                        artifact_outputs=tuple(outputs),
                        dataset_coverage=coverage,
                    )
                    operations.add(operation)
                if not checks or not any(check.required for check in checks.values()):
                    raise ValueError(f"Stage {item['id']} has no required checkpoints")
                raw_subflows = item.get("subflows")
                subflows = {code: (Step("qat_checkpoint_run", code),) for code in checks}
                if raw_subflows is not None:
                    subflows = {}
                    for code, steps in raw_subflows.items():
                        if (
                            not isinstance(code, str)
                            or not code
                            or not isinstance(steps, list)
                            or not steps
                        ):
                            raise ValueError("Subflow requires an ID and ordered steps")
                        subflows[code] = tuple(Step(**step) for step in steps)
                        if any(
                            step.checkpoint is not None and step.checkpoint not in checks
                            for step in subflows[code]
                        ):
                            raise ValueError(f"Invalid checkpoint reference in subflow {code}")
                    covered = {step.checkpoint for steps in subflows.values() for step in steps}
                    if not checks.keys() <= covered:
                        raise ValueError(f"Missing checkpoint steps in stage {item['id']}")
                stages.append(Stage(item["id"], item["name"], checks, subflows))
            stage_ids = [stage.id for stage in stages]
            if not stage_ids or len(set(stage_ids)) != len(stage_ids):
                raise ValueError("Duplicate or missing stage ids")
            check_ids = [code for stage in stages for code in stage.checkpoints]
            if len(set(check_ids)) != len(check_ids):
                raise ValueError("Checkpoint ids must be unique")
            compatible = tuple(raw.get("compatible_evidence", ()))
            if any(not re.fullmatch(r"[0-9a-f]{64}", item) for item in compatible):
                raise ValueError("Invalid compatible evidence fingerprint")
            routes = tuple(Route.load(item, stage_ids) for item in raw.get("routes", []))
            if len({route.id for route in routes}) != len(routes):
                raise ValueError("Duplicate route IDs")
            return cls(str(raw["id"]), str(raw["version"]), tuple(stages), compatible, path, routes)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, yaml.YAMLError) as error:
            raise DomainError(
                "practice_invalid", "Invalid practice definition", reason=str(error)
            ) from error

    def blueprint(self) -> dict[str, Any]:
        stage_ids = [stage.id for stage in self.stages]
        return {
            "stage_order": stage_ids,
            "stages": [
                {
                    "id": stage.id,
                    "name": stage.name,
                    "entry": {"handoff_required": index > 0},
                    "subflows": stage.subflow_blueprint(),
                    "checkpoints": [
                        {
                            "id": check.id,
                            "runner": check.runner,
                            "operation": check.operation,
                            "after": list(check.after),
                            "blocking": check.required,
                        }
                        | ({"auto_run": True} if check.auto_run else {})
                        | (
                            {"dataset_coverage": check.dataset_coverage}
                            if check.dataset_coverage
                            else {}
                        )
                        | (
                            {"artifact_inputs": list(check.artifact_inputs)}
                            if check.artifact_inputs
                            else {}
                        )
                        | (
                            {"artifact_outputs": list(check.artifact_outputs)}
                            if check.artifact_outputs
                            else {}
                        )
                        | (
                            {"exception_findings": list(check.exception_findings)}
                            if check.exception_findings
                            else {}
                        )
                        | (
                            {
                                "required_when": dict(
                                    zip(
                                        ("checkpoint", "field", "equals"),
                                        check.required_when,
                                        strict=True,
                                    )
                                )
                            }
                            if check.required_when
                            else {}
                        )
                        | (
                            {"allow_failed_dependencies": True}
                            if check.allow_failed_dependencies
                            else {}
                        )
                        for check in stage.checkpoints.values()
                    ],
                    "gate": {
                        "required": [
                            check.id for check in stage.checkpoints.values() if check.required
                        ],
                        "allow_force": any(check.forceable for check in stage.checkpoints.values()),
                        "human_confirm": [
                            check.id for check in stage.checkpoints.values() if check.human_confirm
                        ],
                    }
                    | (
                        {
                            key: [
                                check.id
                                for check in stage.checkpoints.values()
                                if getattr(check, attr)
                            ]
                            for key, attr in (("forceable", "forceable"), ("waivable", "waivable"))
                            if any(getattr(check, attr) for check in stage.checkpoints.values())
                        }
                    )
                    | (
                        {
                            "required_when": [
                                {
                                    "checkpoint": check.id,
                                    "operation_available": check.operation,
                                    "skip_on_failure": check.skip_on_failure,
                                }
                                | ({"skip_on_error": True} if check.skip_on_error else {})
                                for check in stage.checkpoints.values()
                                if check.required_when_operation
                            ],
                        }
                        if any(
                            check.required_when_operation for check in stage.checkpoints.values()
                        )
                        else {}
                    ),
                }
                for index, stage in enumerate(self.stages)
            ],
            "transitions": [
                {"id": f"{source}_to_{target}", "from": source, "to": target, "on": "gate_passed"}
                for source, target in pairwise(stage_ids)
            ]
            + [route.public() for route in self.routes],
        }

    @cached_property
    def fingerprint(self) -> str:
        return hash_value(self.blueprint())

    def accepts_evidence(self, fingerprint: str) -> bool:
        return fingerprint == self.fingerprint or fingerprint in self.compatible_evidence


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate YAML mapping keys before they can overwrite definitions."""


def _unique_mapping(loader: UniqueKeyLoader, node: yaml.MappingNode) -> dict:
    mapping = {}
    for key, value in node.value:
        name = loader.construct_object(key)
        if name in mapping:
            raise ValueError(f"Duplicate key {name}")
        mapping[name] = loader.construct_object(value)
    return mapping


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _unique_mapping,
)
