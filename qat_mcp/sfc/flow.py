"""Workspace-local event stream, checkpoint evidence, and gate evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

from qat_mcp.core.route_signing import APPROVAL_SECONDS, verify_route
from qat_mcp.core.store import (
    MISSING_INPUT_FINGERPRINT,
    DomainError,
    confined,
    encode,
    file_hash,
    hash_value,
    locked,
    new_id,
    now,
    read_json,
    write_bytes,
    write_json,
)
from qat_mcp.core.workspace import WorkspaceManager, digest, patch_review_diff, source_manifest

from .definition import Checkpoint, Practice, Stage
from .knowledge import failure_needs_agent_analysis
from .transitions import HANDOFF_PROBE_UNAVAILABLE, Route

CheckStatus = Literal["pass", "fail", "error"]
KnowledgeRoute = Callable[[dict[str, Any], str | None, str | None, dict[str, Any]], dict[str, Any]]
BuiltinCheck = Callable[[str, str, Path, dict[str, Any]], tuple[bool, dict[str, Any]]]
CheckpointInputs = Callable[[Checkpoint, Path], dict[str, str | None]]
HandoffPayload = Callable[[dict[str, Any]], dict[str, Any]]
DeliveryView = Callable[[dict[str, Any], dict[str, Any], bool], dict[str, Any]]
WorkspaceUpdate = TypeVar("WorkspaceUpdate", bound=Mapping[str, Any])
INPUT_UNAVAILABLE = "input_fingerprint_unavailable"


@dataclass(frozen=True)
class EvidenceRef:
    evidence_id: str
    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    checkpoint: str
    attempt_id: str
    status: CheckStatus
    workspace_digest: str
    rules_version: str
    data: dict[str, Any]
    evidence_refs: list[EvidenceRef]
    check_bindings: dict[str, str]
    workspace_id: str
    input_fingerprints: dict[str, str | None]


@dataclass(frozen=True)
class GateVerdict:
    status: str
    required: list[str]
    failed: list[str]
    missing: list[str]
    skipped: dict[str, str]
    exceptions: dict[str, str] = field(default_factory=dict)
    confirmation_required: list[str] = field(default_factory=list)


class FlowEngine:
    def __init__(
        self,
        workspaces: WorkspaceManager,
        practice: Practice,
        operations: frozenset[str] = frozenset(),
        knowledge_route: KnowledgeRoute | None = None,
        builtin_check: BuiltinCheck | None = None,
        check_is_current: Callable[[dict[str, Any]], bool] | None = None,
        checkpoint_inputs: CheckpointInputs | None = None,
        handoff_payload: HandoffPayload | None = None,
        delivery_view: DeliveryView | None = None,
        finding_codes: frozenset[str] | None = None,
    ) -> None:
        self.workspaces = workspaces
        self.practice = practice
        self.operations = operations
        self.knowledge_route = knowledge_route
        self.builtin_check = builtin_check
        self.check_is_current = check_is_current
        self.checkpoint_inputs = checkpoint_inputs
        self.handoff_payload = handoff_payload
        self.delivery_view = delivery_view
        self.finding_codes = finding_codes
        self.checkpoints = {
            code: check for stage in practice.stages for code, check in stage.checkpoints.items()
        }

    def _input_issue(self, check: dict[str, Any]) -> str | None:
        expected = check.get("input_fingerprints")
        if not expected or self.checkpoint_inputs is None:
            return None
        definition = self.checkpoints.get(check["checkpoint"])
        if definition is None:
            return None
        workspace = self.workspaces.folder(check["workspace_id"]) / "pkg"
        current = self.checkpoint_inputs(definition, workspace)
        if any(current.get(key) == MISSING_INPUT_FINGERPRINT for key in expected):
            return MISSING_INPUT_FINGERPRINT
        if any(current.get(key) is None for key in expected):
            return INPUT_UNAVAILABLE
        return next(
            (f"{key}_changed" for key, value in expected.items() if current.get(key) != value), None
        )

    def _events(self, folder: Path) -> list[dict[str, Any]]:
        path = self._journal(folder) / "events.jsonl"
        if not path.exists():
            return []
        items = []
        with path.open("rb") as handle:
            for line in handle:
                if not line.endswith(b"\n"):
                    raise DomainError("internal_error", "Flow journal contains an incomplete event")
                try:
                    item = json.loads(line)
                    if item["seq"] != len(items) + 1:
                        raise ValueError
                except (ValueError, KeyError, TypeError) as exception:
                    raise DomainError(
                        "internal_error", "Flow journal failed validation"
                    ) from exception
                items.append(item)
        return items

    def _append(
        self, folder: Path, events: list[dict[str, Any]], kind: str, **payload: Any
    ) -> dict[str, Any]:
        event = {
            "event_id": new_id("evt"),
            "seq": len(events) + 1,
            "at": now(),
            "kind": kind,
            "payload": payload,
        }
        with (self._journal(folder) / "events.jsonl").open("ab") as stream:
            stream.write(encode(event) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        events.append(event)
        return event

    @staticmethod
    def _journal(folder: Path) -> Path:
        if read_json(folder / "workspace.json").get("layout_version") == 2:
            return folder / "flow"
        return folder

    def _context(self, workspace_id: str, events: list[dict[str, Any]]) -> dict[str, Any]:
        context: dict[str, Any] = {
            "workspace_id": workspace_id,
            "stage_index": 0,
            "attempt_id": None,
            "attempt": 0,
            "stage_status": "active",
            "checks": {},
            "handoff": None,
            "handoffs": [],
            "knowledge_refs": [],
            "knowledge_by_check": {},
            "diagnosis": None,
            "approvals": {},
            "source_patch": None,
            "source_revision": None,
            "stage_patches": {},
            "retained_handoffs": {},
            "native_baseline": None,
            "last_seq": len(events),
            "last_blocked_attempt": None,
        }
        for event in events:
            data = event["payload"]
            if event["kind"] in {"stage_entered", "decision_recorded"}:
                if event["kind"] == "decision_recorded":
                    history = context["handoffs"][: data["stage_index"]]
                    context.update(handoffs=history, handoff=history[-1] if history else None)
                context.update(
                    stage_index=data["stage_index"],
                    attempt_id=data.get("reentry_attempt_id", data["attempt_id"]),
                    attempt=context["attempt"] + 1,
                    checks={},
                    knowledge_refs=[],
                    diagnosis=None,
                    approvals={},
                    stage_status="active",
                )
            elif event["kind"] == "diagnosis_recorded":
                context["diagnosis"] = data
            elif event["kind"] == "gate_approval_recorded":
                context["approvals"].update({code: data for code in data["checks"]})
            elif event["kind"] == "source_patch_registered":
                context["stage_patches"][data["bundle"]["stage"]] = data["bundle"]
                if "stage_index" in data:
                    history = context["handoffs"][: data["stage_index"]]
                    context.update(
                        stage_index=data["stage_index"],
                        stage_status="active",
                        handoffs=history,
                        handoff=history[-1] if history else None,
                    )
                context.update(
                    source_patch=data["bundle"],
                    source_revision=data["bundle"]["post_state_digest"],
                    native_baseline=data.get("native_baseline"),
                    retained_handoffs=data["retained_handoffs"],
                    attempt_id=data["attempt_id"],
                    attempt=context["attempt"] + 1,
                    checks={},
                    knowledge_refs=[],
                    diagnosis=None,
                    approvals={},
                )
            elif event["kind"] == "entrypoints_scaffolded" and "source_digest" in data:
                context["source_revision"] = data["source_digest"]
            elif event["kind"] == "workspace_refreshed" and "source_digest" in data:
                new_digest = data["source_digest"]
                prev_digest = data.get("previous_digest")
                context["source_revision"] = new_digest
                retained = dict(context.get("retained_handoffs", {}))
                for hof in context["handoffs"]:
                    hof_id = hof.get("handoff_id")
                    if hof_id and hof_id not in retained and "workspace_digest" in hof:
                        retained[hof_id] = hof["workspace_digest"]
                context["retained_handoffs"] = retained
                if prev_digest:
                    for item in context["checks"].values():
                        if item.get("workspace_digest") == prev_digest:
                            item["workspace_digest"] = new_digest
            elif event["kind"] == "checkpoint_finished":
                context["checks"][data["checkpoint"]] = data
                stage = self.practice.stages[context["stage_index"]]
                check = stage.checkpoints.get(data["checkpoint"])
                if (
                    check
                    and check.runner == "knowledge"
                    and "knowledge_refs" in data["data"]
                    and "query_id" not in data["data"]
                ):
                    context["knowledge_refs"] = data["data"]["knowledge_refs"]
            elif event["kind"] == "knowledge_routed":
                context["knowledge_refs"] = data["result"]["knowledge_refs"]
                source_id = data.get("source_check_id")
                if not source_id and data["trigger"] == "checkpoint":
                    check = context["checks"].get(data["checkpoint"])
                    if (
                        check
                        and check["attempt_id"] == data["attempt_id"]
                        and check["data"] == data["result"]
                    ):
                        source_id = check["check_id"]
                if source_id:
                    context["knowledge_by_check"][source_id] = event
            elif event["kind"] == "gate_evaluated":
                context["last_blocked_attempt"] = data["attempt_id"]
            elif event["kind"] == "gate_advanced":
                context["handoffs"].append(data["handoff"])
                context.update(
                    handoff=data["handoff"],
                    stage_index=data["stage_index"],
                    attempt_id=data["attempt_id"],
                    attempt=context["attempt"] + 1,
                    checks={},
                    knowledge_refs=[],
                    diagnosis=None,
                    approvals={},
                    stage_status=data["stage_status"],
                )
        stage = self.practice.stages[context["stage_index"]]
        context["current_stage"] = stage.id
        context["delivery"] = next(
            (item["delivery"] for item in reversed(context["handoffs"]) if "delivery" in item),
            {"status": "in_progress"},
        )
        reference = context["native_baseline"]
        if reference and stage.id == reference["stage"]:
            code = reference["checkpoint"]
            context["checks"][code] = reference["checks"][code]
        return context

    @staticmethod
    def knowledge_for_check(
        context: dict[str, Any], check: dict[str, Any], stage: str, trigger: str
    ) -> dict[str, Any] | None:
        event = context["knowledge_by_check"].get(check["check_id"])
        if event is not None:
            payload = event["payload"]
            if (
                payload["attempt_id"] == check["attempt_id"]
                and payload["stage"] == stage
                and payload["checkpoint"] == check["checkpoint"]
                and payload["trigger"] == trigger
            ):
                return event
        return None

    def fresh_pass(self, context: dict[str, Any], code: str) -> dict[str, Any] | None:
        checks = context["checks"]
        check = checks.get(code)
        if check and check["status"] == "pass":
            folder = self.workspaces.folder(context["workspace_id"])
            if self._fresh(
                check, digest(folder / "pkg"), checks, native=context["native_baseline"]
            ):
                return check
        return None

    def _route_knowledge(
        self,
        folder: Path,
        context: dict[str, Any],
        checkpoint: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.knowledge_route is None:
            raise DomainError("unsupported_capability", "Knowledge routing is unavailable")
        stage = self.practice.stages[context["stage_index"]]
        subflow = stage.subflow_for(checkpoint)
        checks = context["checks"]
        current_digest = digest(folder / "pkg") if checks else ""
        fresh = {
            code: check
            for code, check in checks.items()
            if self._fresh(check, current_digest, checks, native=context["native_baseline"])
        }
        return self.knowledge_route(context | {"checks": fresh}, checkpoint, subflow, data or {})

    def preview_knowledge(
        self, context: dict[str, Any], checkpoint: str | None = None
    ) -> dict[str, Any]:
        return self._route_knowledge(
            self.workspaces.folder(context["workspace_id"]), context, checkpoint
        )

    def _record_knowledge(
        self,
        folder: Path,
        events: list[dict[str, Any]],
        context: dict[str, Any],
        trigger: str,
        result: dict[str, Any],
        checkpoint: str | None = None,
        source_check_id: str | None = None,
    ) -> None:
        self._append(
            folder,
            events,
            "knowledge_routed",
            stage=context["current_stage"],
            attempt_id=context["attempt_id"],
            trigger=trigger,
            checkpoint=checkpoint,
            result=result,
            **({"source_check_id": source_check_id} if source_check_id else {}),
            **(
                {"needs_agent_analysis": failure_needs_agent_analysis(result["knowledge_refs"])}
                if trigger == "check_failed"
                else {}
            ),
        )

    def _route_stage_entry(
        self, folder: Path, events: list[dict[str, Any]], workspace_id: str
    ) -> None:
        if self.knowledge_route is not None:
            context = self._context(workspace_id, events)
            result = self._route_knowledge(folder, context)
            self._record_knowledge(folder, events, context, "stage_entered", result)
            native = context["native_baseline"]
            if (
                native
                and native["stage"] == context["current_stage"]
                and self._native_baseline_is_fresh(native)
            ):
                self._run_followups(folder, events, context, native["checkpoint"])

    def open(self, workspace_id: str) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            if not events:
                self._append(
                    folder, events, "stage_entered", stage_index=0, attempt_id=new_id("att")
                )
                self._route_stage_entry(folder, events, workspace_id)
            return self._snapshot(folder, self._context(workspace_id, events))

    def status(self, workspace_id: str) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            return self._snapshot(folder, self._context(workspace_id, self._events(folder)))

    def source_digest(self, workspace_id: str) -> str:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            context = self._context(workspace_id, self._events(folder))
            return context["source_revision"] or self.workspaces.get(workspace_id)["digest"]

    def history(self, workspace_id: str, after: int, limit: int) -> list[dict[str, Any]]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            return self._events(folder)[after : after + limit]

    def record_finding(
        self,
        workspace_id: str,
        *,
        code: str,
        severity: str,
        title: str,
        detail: str,
        scope: str | None = None,
        evidence: dict[str, Any] | None = None,
        symptoms: list[str] | None = None,
        structure_tags: list[str] | None = None,
        source: str = "agent",
    ) -> dict[str, Any]:
        if severity not in {"info", "warning", "error"}:
            raise DomainError("invalid_argument", "Recorded finding severity must be info, warning, or error")
        if not code.startswith("agent_") and (
            self.finding_codes is not None and code not in self.finding_codes
        ):
            raise DomainError(
                "invalid_argument",
                "Finding code must be registered or use the agent_ prefix",
                code=code,
            )
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            finding = {
                "finding_id": new_id("fnd"),
                "workspace_id": workspace_id,
                "stage": context["current_stage"],
                "attempt_id": context["attempt_id"],
                "code": code,
                "severity": severity,
                "source": source,
                "scope": scope,
                "title": title,
                "detail": detail,
                "evidence": dict(evidence or {}),
                "symptoms": list(symptoms or ()),
                "structure_tags": list(structure_tags or ()),
                "at": now(),
            }
            self._append(folder, events, "finding_recorded", **finding)
            return finding

    def list_findings(
        self,
        workspace_id: str,
        *,
        scope: str | None = None,
        stage: str | None = None,
        code: str | None = None,
        source: str | None = None,
    ) -> list[dict[str, Any]]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            items: list[dict[str, Any]] = []
            for event in events:
                if event["kind"] == "finding_recorded":
                    items.append(dict(event["payload"]))
            for check_id, check in context["checks"].items():
                for finding in check.get("data", {}).get("findings", ()):
                    if isinstance(finding, dict):
                        items.append(
                            {
                                "source": "runner",
                                "stage": context["current_stage"],
                                "checkpoint": check_id,
                                **finding,
                            }
                        )
            filtered = []
            for item in items:
                if scope is not None and item.get("scope") != scope:
                    continue
                if stage is not None and item.get("stage") != stage:
                    continue
                if code is not None and item.get("code") != code:
                    continue
                if source is not None and item.get("source") != source:
                    continue
                filtered.append(item)
            return list(reversed(filtered))

    def append_external_event(
        self, workspace_id: str, kind: str, **payload: Any
    ) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            return self._append(
                folder,
                events,
                kind,
                stage=context["current_stage"],
                attempt_id=context["attempt_id"],
                **payload,
            )

    def _fresh(
        self,
        check: dict[str, Any],
        current_digest: str,
        checks: dict[str, Any],
        seen: frozenset[str] = frozenset(),
        *,
        native: dict | None = None,
        accepted_failures: frozenset[str] = frozenset(),
    ) -> bool:
        if native and check["checkpoint"] == native["checkpoint"]:
            return check == native["checks"][
                native["checkpoint"]
            ] and self._native_baseline_is_fresh(native)
        identifier = check["check_id"]
        if (
            identifier in seen
            or check["workspace_digest"] != current_digest
            or not self.practice.accepts_evidence(check["rules_version"])
            or (self.check_is_current is not None and not self.check_is_current(check))
            or self._input_issue(check) is not None
        ):
            return False
        for code, check_id in check.get("check_bindings", {}).items():
            prerequisite = checks.get(code)
            if (
                prerequisite is None
                or prerequisite["check_id"] != check_id
                or (
                    prerequisite["status"] != "pass"
                    and prerequisite["check_id"] not in accepted_failures
                    and not any(
                        definition.allow_failed_dependencies and code in definition.after
                        for stage in self.practice.stages
                        if (definition := stage.checkpoints.get(check["checkpoint"])) is not None
                    )
                )
                or not self._fresh(
                    prerequisite,
                    current_digest,
                    checks,
                    seen | {identifier},
                    native=native,
                    accepted_failures=accepted_failures,
                )
            ):
                return False
        try:
            return all(
                file_hash(confined(self.workspaces.project.state_dir, Path(item["path"])))
                == item["sha256"]
                for item in check["evidence_refs"]
            )
        except (OSError, DomainError):
            return False

    def _required(
        self, stage: Stage, patch: dict | None = None, checks: dict[str, Any] | None = None
    ) -> list[str]:
        required = [
            check.id
            for check in stage.checkpoints.values()
            if check.required
            or (check.required_when_operation and check.operation in self.operations)
            or (check.required_when is not None and check.enabled(checks or {}))
        ]
        if patch and patch["stage"] == stage.id:
            required.extend(code for code in patch["required_checks"] if code not in required)
        return required

    def _native_baseline_is_fresh(self, reference: dict) -> bool:
        checks = reference["checks"]
        baseline = checks[reference["checkpoint"]]
        return (
            baseline["status"] == "pass"
            and all(
                self._input_issue(check) is None for check in reference.get("upstream_inputs", [])
            )
            and self._fresh(baseline, reference["workspace_digest"], checks)
        )

    def _current_approvals(self, stage: Stage, checks: dict, approvals: dict) -> dict[str, dict]:
        result = {}
        for code, approval in approvals.items():
            check, definition = checks.get(code), stage.checkpoints.get(code)
            if not check or not definition or not approval.get("signer"):
                continue
            policy = {
                "force": definition.forceable,
                "waive": definition.waivable,
                "confirm": definition.human_confirm,
            }
            if (
                policy.get(approval["action"])
                and (approval["action"] == "confirm" or definition.permits_exception(check))
                and self.practice.accepts_evidence(approval["rules_version"])
                and approval["attempt_id"] == check["attempt_id"]
                and approval["checks"][code]["check_id"] == check["check_id"]
                and approval["checks"][code]["evidence_hashes"]
                == [item["sha256"] for item in check["evidence_refs"]]
            ):
                result[code] = approval
        return result

    @staticmethod
    def _accepted_failures(approvals: dict) -> frozenset[str]:
        return frozenset(
            approval["checks"][code]["check_id"]
            for code, approval in approvals.items()
            if approval["action"] in {"force", "waive"}
        )

    def _verdict(
        self,
        folder: Path,
        context: dict[str, Any],
        *,
        current_digest: str | None = None,
        handoff_result: tuple[bool, dict[str, Any]] | None = None,
    ) -> GateVerdict:
        stage = self.practice.stages[context["stage_index"]]
        checks = context["checks"]
        current_digest = current_digest if current_digest is not None else digest(folder / "pkg")
        required = self._required(stage, context["stage_patches"].get(stage.id), checks)
        failed, missing = [], []
        skipped = {}
        exceptions = {}
        confirmation = []
        reference = context["native_baseline"]
        approvals = self._current_approvals(stage, checks, context["approvals"])
        accepted = self._accepted_failures(approvals)
        incoming_valid = (
            context["stage_index"] == 0
            or (
                handoff_result
                or self.validate_handoff(
                    context["workspace_id"], context, source_digest=current_digest
                )
            )[0]
        )
        for code in required:
            if (
                code not in checks
                or not self._fresh(
                    checks[code],
                    current_digest,
                    checks,
                    native=reference,
                    accepted_failures=accepted,
                )
                or (stage.checkpoints[code].runner == "handoff" and not incoming_valid)
                or (
                    checks[code]["status"] == "pass"
                    and not stage.checkpoints[code].has_dataset_coverage(checks[code])
                )
            ):
                missing.append(code)
            elif checks[code]["status"] != "pass":
                reason = stage.checkpoints[code].skip_reason(checks[code])
                if reason:
                    skipped[code] = reason
                else:
                    failed.append(code)
                    if checks[code]["check_id"] in accepted:
                        exceptions[code] = approvals[code]["action"]
            elif stage.checkpoints[code].human_confirm:
                approval = approvals.get(code)
                if not approval or approval["checks"][code]["decision"] != "pass":
                    confirmation.append(code)
        return GateVerdict(
            "fail"
            if set(failed) - exceptions.keys()
            else ("undetermined" if missing or confirmation or not incoming_valid else "pass"),
            required,
            failed,
            missing,
            skipped,
            exceptions,
            confirmation,
        )

    def _snapshot(self, folder: Path, context: dict[str, Any]) -> dict[str, Any]:
        metadata = self.workspaces.get(context["workspace_id"])
        closed = metadata["status"] == "closed"
        registered_digest = context["source_revision"] or metadata["digest"]
        route_actions = []
        current_digest = digest(folder / "pkg")
        source_changed = current_digest != registered_digest
        handoff_result = (
            self.validate_handoff(context["workspace_id"], context, source_digest=current_digest)
            if context["handoff"]
            else (False, {})
        )
        handoff_issue = handoff_result[1] if not handoff_result[0] else {}
        probe_unavailable = handoff_issue.get("reason") == INPUT_UNAVAILABLE
        invalidation = {} if probe_unavailable else handoff_issue
        if context["stage_status"] == "completed":
            gate = {
                "status": "undetermined" if handoff_issue else "pass",
                "required": [],
                "failed": [],
                "missing": [],
                "skipped": {},
                "passed": not handoff_issue,
            }
            actions = []
        else:
            verdict = self._verdict(
                folder, context, current_digest=current_digest, handoff_result=handoff_result
            )
            gate = asdict(verdict) | {"passed": verdict.status == "pass"}
            actions = [
                {
                    "tool": (
                        "qat_checkpoint_record"
                        if self.checkpoints[code].runner == "external"
                        else "qat_checkpoint_run"
                    ),
                    "kind": "required",
                    "args_hint": {"workspace_id": context["workspace_id"], "checkpoint": code},
                }
                for code in (
                    verdict.missing
                    + [code for code in verdict.failed if code not in verdict.exceptions]
                )[:6]
            ]
            if verdict.confirmation_required:
                actions.insert(
                    0,
                    {
                        "tool": "qat_flow_confirm",
                        "kind": "required",
                        "args_hint": {
                            "workspace_id": context["workspace_id"],
                            "checkpoints": verdict.confirmation_required,
                            "dry_run": True,
                        },
                    },
                )
            for action, permission in (("force", "forceable"), ("waive", "waivable")):
                eligible = [
                    code
                    for code in verdict.failed
                    if code not in verdict.exceptions
                    and getattr(self.checkpoints[code], permission)
                    and self.checkpoints[code].permits_exception(context["checks"][code])
                ]
                if eligible:
                    actions.append(
                        {
                            "tool": f"qat_flow_{action}",
                            "kind": "diagnostic",
                            "requires_confirm": True,
                            "args_hint": {
                                "workspace_id": context["workspace_id"],
                                "checkpoints": eligible,
                                "dry_run": True,
                            },
                        }
                    )
            if gate["passed"]:
                actions = [
                    {
                        "tool": "qat_flow_advance",
                        "kind": "required",
                        "args_hint": {"workspace_id": context["workspace_id"]},
                    }
                ]
        if not source_changed and not closed:
            route_actions = [
                {
                    "tool": "qat_flow_route",
                    "kind": "diagnostic",
                    "args_hint": {
                        "workspace_id": context["workspace_id"],
                        "transition_id": route.id,
                        **(
                            {"diagnosis_id": context["diagnosis"]["diagnosis_id"]}
                            if route.category
                            else {}
                        ),
                        **({"dry_run": True} if route.on == HANDOFF_PROBE_UNAVAILABLE else {}),
                    },
                    "to_stage": route.target,
                    "requires_confirm": route.confirm,
                }
                for route, _ in self._route_candidates(
                    folder, context, handoff_result=handoff_result
                )
            ]
        actions = route_actions if invalidation and route_actions else (actions + route_actions)[:6]
        if source_changed:
            stage = self.practice.stages[context["stage_index"]]
            workspace_args = {"workspace_id": context["workspace_id"]}
            actions = [
                {
                    "tool": "qat_workspace_close",
                    "kind": "diagnostic",
                    "args_hint": workspace_args,
                }
            ]
            if any(
                step.tool == "qat_patch_import"
                for steps in stage.subflows.values()
                for step in steps
            ):
                actions.insert(
                    0,
                    {
                        "tool": "qat_patch_import",
                        "kind": "diagnostic",
                        "args_hint": workspace_args | {"action": "preview"},
                    },
                )
        reference = context["native_baseline"]
        native_stale = (
            not source_changed
            and not handoff_issue
            and reference
            and reference["stage"] == context["current_stage"]
            and not self._native_baseline_is_fresh(reference)
        )
        if native_stale:
            actions = [
                {
                    "tool": "qat_workspace_close",
                    "kind": "diagnostic",
                    "args_hint": {"workspace_id": context["workspace_id"]},
                }
            ]
            patch = context["source_patch"]
            if patch and patch["pre_state_digest"] == reference["workspace_digest"]:
                actions.insert(
                    0,
                    {
                        "tool": "qat_patch_revert",
                        "kind": "diagnostic",
                        "requires_confirm": True,
                        "args_hint": {
                            "workspace_id": context["workspace_id"],
                            "patch_id": patch["patch_id"],
                            "dry_run": True,
                        },
                    },
                )
        delivery = context["delivery"]
        if invalidation:
            delivery = {"status": "in_progress"}
        elif self.delivery_view is not None:
            delivery = self.delivery_view(context, gate, probe_unavailable)
        return {
            **{
                key: value
                for key, value in context.items()
                if key
                not in {
                    "stage_index",
                    "handoff",
                    "handoffs",
                    "stage_patches",
                    "retained_handoffs",
                    "native_baseline",
                    "source_revision",
                    "delivery",
                    "knowledge_by_check",
                    "last_blocked_attempt",
                }
            },
            "workspace_status": metadata["status"],
            "workspace_digest": registered_digest,
            "practice": self.practice.id,
            "delivery": delivery,
            "delivery_status": delivery["status"],
            "gate": gate,
            "blocked_reasons": [
                {"code": "missing_evidence", "checkpoint": code} for code in gate["missing"]
            ]
            + [{"code": "check_failed", "checkpoint": code} for code in gate["failed"]]
            + ([{"code": "handoff_invalidated", **invalidation}] if invalidation else [])
            + (
                [
                    {
                        "code": INPUT_UNAVAILABLE,
                        **handoff_issue,
                        "retryable": True,
                        "hint": "Check the configured Python and GPU driver, then retry the probe",
                    }
                ]
                if probe_unavailable
                else []
            )
            + ([{"code": "native_baseline_invalidated"}] if native_stale else [])
            + ([{"code": "workspace_modified_outside_mcp"}] if source_changed else []),
            "allowed_actions": [] if closed else (route_actions if probe_unavailable else actions),
            "route_candidates": [] if closed else route_actions,
        }

    def checkpoint(self, workspace_id: str, code: str) -> tuple[Checkpoint, dict[str, Any]]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            context = self._context(workspace_id, self._events(folder))
            return self._resolve_check(folder, context, code), context

    def submit_checkpoint(
        self,
        workspace_id: str,
        code: str,
        submit: Callable[[Checkpoint, dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            context = self._context(workspace_id, self._events(folder))
            return submit(self._resolve_check(folder, context, code), context)

    def update_workspace(
        self,
        workspace_id: str,
        stage: str,
        operation: Callable[[Path], WorkspaceUpdate],
        event: str | None = None,
    ) -> WorkspaceUpdate:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            self._require_active_source(folder, context)
            if (
                context["current_stage"] != stage
                or not self.validate_handoff(workspace_id, context)[0]
            ):
                raise DomainError(
                    "entry_blocked",
                    "Workspace operation requires an active stage and valid handoff",
                )
            result = operation(folder / "pkg")
            if event:
                payload = dict(result, stage=stage, attempt_id=context["attempt_id"])
                if not any(item["kind"] == event and item["payload"] == payload for item in events):
                    self._append(folder, events, event, **payload)
            return result

    def _resolve_check(self, folder: Path, context: dict[str, Any], code: str) -> Checkpoint:
        self._require_active_source(folder, context)
        stage = self.practice.stages[context["stage_index"]]
        check = stage.checkpoints.get(code)
        if check is None:
            raise DomainError(
                "checkpoint_unknown", "Checkpoint is unavailable in the current stage"
            )
        if not check.enabled(context["checks"]):
            raise DomainError("entry_blocked", "Checkpoint is unavailable in the selected mode")
        reference = context["native_baseline"]
        if reference and code == reference["checkpoint"]:
            raise DomainError("entry_blocked", "This checkpoint preserves the original baseline")
        if context["stage_index"] > 0:
            valid, details = self.validate_handoff(context["workspace_id"], context)
            if details.get("reason") == INPUT_UNAVAILABLE:
                raise DomainError(
                    "entry_blocked", "Retry after the input probe recovers", **details
                )
            if check.runner != "handoff" and not valid:
                raise DomainError("entry_blocked", "Incoming handoff is missing or stale")
        current_digest = digest(folder / "pkg")
        accepted = self._accepted_failures(
            self._current_approvals(stage, context["checks"], context["approvals"])
        )
        for predecessor in check.after:
            result = context["checks"].get(predecessor)
            if (
                result is None
                or (
                    result["status"] != "pass"
                    and result["check_id"] not in accepted
                    and not check.allow_failed_dependencies
                )
                or not self._fresh(
                    result,
                    current_digest,
                    context["checks"],
                    native=reference,
                    accepted_failures=accepted,
                )
            ):
                raise DomainError(
                    "entry_blocked",
                    "Checkpoint prerequisite is missing or stale",
                    checkpoint=predecessor,
                )
        return check

    def handoff_check_history(
        self, workspace_id: str, handoff_id: str
    ) -> list[tuple[dict[str, Any], bool]]:
        """Read the exact producer state before a handoff, including diagnostic checks."""
        folder = self.workspaces.folder(workspace_id)
        events = self._events(folder)
        for index, event in enumerate(events):
            if (
                event["kind"] == "gate_advanced"
                and event["payload"]["handoff"]["handoff_id"] == handoff_id
            ):
                prior = self._context(workspace_id, events[:index])
                current = self._context(workspace_id, events)
                checks = prior["checks"]
                current_digest = digest(folder / "pkg")
                if current_digest == current["source_revision"]:
                    current_digest = current["retained_handoffs"].get(handoff_id, current_digest)
                return [
                    (
                        check,
                        self._fresh(check, current_digest, checks, native=prior["native_baseline"]),
                    )
                    for check in checks.values()
                ]
        return []

    def _require_active_source(
        self, folder: Path, context: dict[str, Any], *, allow_completed: bool = False
    ) -> None:
        metadata = self.workspaces.get(context["workspace_id"])
        if (context["stage_status"] == "completed" and not allow_completed) or metadata[
            "status"
        ] != "active":
            raise DomainError("entry_blocked", "Workspace flow is closed")
        expected = context["source_revision"] or metadata["digest"]
        if expected != digest(folder / "pkg"):
            raise DomainError("workspace_modified_outside_mcp", "Workspace source digest changed")

    def scaffold(
        self, workspace_id: str, entrypoints: dict[str, Path], template: bytes
    ) -> list[str]:
        folder = self.workspaces.folder(workspace_id)
        workspace = folder / "pkg"
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            self._resolve_check(folder, context, "s1.entrypoints")
            targets = {role: confined(workspace, path) for role, path in entrypoints.items()}
            created: set[Path] = set()
            try:
                for target in targets.values():
                    if target.is_file():
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as handle:
                        created.add(target)
                        handle.write(template)
                if created:
                    source_digest = digest(workspace)
                    self.workspaces.snapshot_source(folder, source_digest)
            except (OSError, DomainError) as error:
                for target in created:
                    target.unlink(missing_ok=True)
                raise DomainError("environment_error", "Could not scaffold entrypoints") from error
            roles = sorted(role for role, target in targets.items() if target in created)
            if roles:
                self._append(
                    folder,
                    events,
                    "entrypoints_scaffolded",
                    roles=roles,
                    source_digest=source_digest,
                )
            return roles

    def refresh_source(self, workspace_id: str, reason: str = "") -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        workspace = folder / "pkg"
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            metadata = self.workspaces.get(workspace_id)
            if context["stage_status"] == "completed" or metadata["status"] != "active":
                raise DomainError("entry_blocked", "Workspace flow is closed")
            previous_digest = context["source_revision"] or metadata["digest"]
            source_digest = digest(workspace)
            self.workspaces.snapshot_source(folder, source_digest)
            self._append(
                folder,
                events,
                "workspace_refreshed",
                source_digest=source_digest,
                previous_digest=previous_digest,
                reason=reason,
            )
            return {
                "workspace_id": workspace_id,
                "digest": source_digest,
                "previous_digest": previous_digest,
                "changed": source_digest != previous_digest,
            }

    def record(
        self,
        workspace_id: str,
        code: str,
        attempt_id: str,
        status: CheckStatus,
        data: dict[str, Any],
        files: list[Path],
        check_bindings: dict[str, str],
        *,
        file_pins: dict[Path, str] | None = None,
    ) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            check = self._resolve_check(folder, context, code)
            if context["attempt_id"] != attempt_id:
                raise DomainError("stale_context", "Checkpoint belongs to a previous attempt")
            if check_bindings != {
                name: context["checks"][name]["check_id"] for name in check.after
            }:
                raise DomainError(
                    "stale_context", "Checkpoint prerequisites changed during execution"
                )
            return self._record(
                folder,
                events,
                context,
                check,
                status,
                data,
                files,
                file_pins=file_pins,
            )

    def validate_checkpoint_findings(
        self, status: CheckStatus, data: dict[str, Any]
    ) -> tuple[CheckStatus, dict[str, Any]]:
        if self.finding_codes is None or "findings" not in data:
            return status, data
        findings = data["findings"]
        if not isinstance(findings, list):
            reason = {"reason": "invalid_findings"}
        else:
            for index, finding in enumerate(findings):
                code = finding.get("code") if isinstance(finding, dict) else finding
                if (
                    isinstance(code, str)
                    and not code.startswith("agent_")
                    and (
                        code in self.finding_codes
                        or (code.startswith("adapter_") and code != "adapter_")
                    )
                ):
                    continue
                reason = {"reason": "unregistered_finding_code", "finding_index": index}
                break
            else:
                return status, data
        clean = {
            key: value
            for key, value in data.items()
            if key not in {"findings", "code", "rule", "delivery_outputs"}
        }
        evidence = data.get("evidence")
        clean["evidence"] = (evidence if isinstance(evidence, dict) else {}) | reason
        clean["status"] = "result_parse_failed"
        return "error", clean

    def _record(
        self,
        folder: Path,
        events: list[dict[str, Any]],
        context: dict[str, Any],
        check: Checkpoint,
        status: CheckStatus,
        data: dict[str, Any],
        files: list[Path],
        *,
        file_pins: dict[Path, str] | None = None,
    ) -> dict[str, Any]:
        if check.runner == "knowledge" and self.knowledge_route is not None:
            data = self._route_knowledge(folder, context, check.id)
        status, data = self.validate_checkpoint_findings(status, data)
        inputs = {}
        if status == "pass" and self.checkpoint_inputs is not None:
            inputs = self.checkpoint_inputs(check, folder / "pkg")
            if MISSING_INPUT_FINGERPRINT in inputs.values():
                status, data, inputs = "error", data | {"code": MISSING_INPUT_FINGERPRINT}, {}
            elif None in inputs.values():
                status, data = "error", data | {"code": INPUT_UNAVAILABLE}
        root = self.workspaces.project.state_dir
        check_id = new_id("chk")
        evidence_folder = folder / "evidence"
        if self._journal(folder) != folder:
            evidence_folder = folder / "attempts" / context["attempt_id"] / "evidence"
        evidence_folder.mkdir(parents=True, exist_ok=True)
        local = evidence_folder / f"{check_id}.json"
        write_json(local, data)
        if check.runner == "entrypoints" and self._journal(folder) != folder:
            manifest = folder / "entrypoint-manifest.json"
            write_json(manifest, data)
            files = [manifest, *files]
        evidence = []
        for path in [local, *files]:
            absolute = confined(root, path)
            checksum = file_hash(absolute)
            if file_pins and absolute in file_pins and file_pins[absolute] != checksum:
                raise DomainError("stale_context", "External evidence changed during registration")
            evidence.append(
                EvidenceRef(
                    new_id("evd"),
                    str(absolute.relative_to(root)),
                    checksum,
                    absolute.stat().st_size,
                )
            )
        result = asdict(
            CheckResult(
                check_id,
                check.id,
                context["attempt_id"],
                status,
                digest(folder / "pkg"),
                self.practice.fingerprint,
                data,
                evidence,
                {name: context["checks"][name]["check_id"] for name in check.after},
                context["workspace_id"],
                inputs,
            )
        )
        self._append(folder, events, "checkpoint_finished", **result)
        if self.knowledge_route is not None:
            if check.runner == "knowledge":
                self._record_knowledge(
                    folder,
                    events,
                    context,
                    "checkpoint",
                    data,
                    check.id,
                    source_check_id=result["check_id"],
                )
            elif status != "pass" or data.get("findings"):
                trigger = "check_failed" if status != "pass" else "finding"
                updated = context | {"checks": context["checks"] | {check.id: result}}
                routed = self._route_knowledge(folder, updated, check.id, data)
                self._record_knowledge(
                    folder,
                    events,
                    context,
                    trigger,
                    routed,
                    check.id,
                    source_check_id=result["check_id"],
                )
        if status == "pass":
            self._run_followups(folder, events, context, check.id)
        return result

    def _run_followups(
        self, folder: Path, events: list[dict[str, Any]], context: dict[str, Any], checkpoint: str
    ) -> None:
        stage = self.practice.stages[context["stage_index"]]
        workspace_id = context["workspace_id"]
        for check in stage.checkpoints.values():
            if not check.auto_run or check.after != (checkpoint,):
                continue
            updated = self._context(workspace_id, events)
            status: CheckStatus
            if check.runner == "knowledge" and self.knowledge_route is not None:
                status, data = "pass", {}
            elif self.builtin_check is not None and check.runner is not None:
                try:
                    passed, data = self.builtin_check(
                        check.runner, workspace_id, folder / "pkg", updated
                    )
                    status = "pass" if passed else "fail"
                except DomainError as error:
                    status, data = (
                        "error",
                        {
                            "error": {
                                "code": error.code,
                                "message": str(error),
                                "details": error.details,
                            }
                        },
                    )
            else:
                continue
            self._record(folder, events, updated, check, status, data, [])

    def advance(
        self,
        workspace_id: str,
        based_on_seq: int | None,
        assertions: dict[str, Callable[[dict[str, Any]], tuple[bool, dict[str, Any]]]]
        | None = None,
    ) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            self._require_active_source(folder, context)
            if based_on_seq is not None and context["last_seq"] != based_on_seq:
                raise DomainError("stale_context", "Flow sequence changed")
            verdict = self._verdict(folder, context)
            if assertions:
                stage = self.practice.stages[context["stage_index"]]
                for code in verdict.missing:
                    runner = stage.checkpoints[code].runner
                    assertion = assertions.get(runner) if runner else None
                    if assertion is None:
                        continue
                    try:
                        check = self._resolve_check(folder, context, code)
                    except DomainError as error:
                        if error.code != "entry_blocked":
                            raise
                        continue
                    passed, data = assertion(context)
                    self._require_active_source(folder, context)
                    context["checks"][code] = self._record(
                        folder, events, context, check, "pass" if passed else "fail", data, []
                    )
                verdict = self._verdict(folder, context)
            return self._finish_gate(folder, events, context, verdict)

    def _finish_gate(
        self,
        folder: Path,
        events: list[dict[str, Any]],
        context: dict[str, Any],
        verdict: GateVerdict,
    ) -> dict[str, Any]:
        workspace_id = context["workspace_id"]
        if verdict.status != "pass":
            self._append(
                folder,
                events,
                "gate_evaluated",
                stage=context["current_stage"],
                attempt_id=context["attempt_id"],
                **asdict(verdict),
            )
            return {"status": "blocked"}
        index = context["stage_index"]
        final = index + 1 == len(self.practice.stages)
        included = set(verdict.required)
        pending = list(verdict.required)
        reference = context["native_baseline"]
        while pending:
            source = pending.pop()
            if reference and source == reference["checkpoint"]:
                continue
            for dependency in context["checks"][source].get("check_bindings", {}):
                if dependency not in included:
                    included.add(dependency)
                    pending.append(dependency)
        handoff = {
            "handoff_id": new_id("hof"),
            "workspace_id": workspace_id,
            "stage": context["current_stage"],
            "attempt_id": context["attempt_id"],
            "workspace_digest": digest(folder / "pkg"),
            "rules_version": self.practice.fingerprint,
            "skipped": verdict.skipped,
            "previous_handoff_id": (context["handoff"] or {}).get("handoff_id"),
            "checks": [result for code, result in context["checks"].items() if code in included],
        }
        approvals = self._current_approvals(
            self.practice.stages[index], context["checks"], context["approvals"]
        )
        if approvals:
            handoff["approvals"] = {
                code: approval for code, approval in approvals.items() if code in included
            }
        patch = context["stage_patches"].get(context["current_stage"])
        if patch:
            handoff["source_patch"] = patch
        if reference and context["current_stage"] == reference["stage"]:
            handoff["native_baseline"] = reference
        if self.handoff_payload is not None:
            handoff |= self.handoff_payload(context)
        handoff["sha256"] = hash_value(handoff)
        self._append(
            folder,
            events,
            "gate_advanced",
            handoff=handoff,
            gate=asdict(verdict),
            stage_index=index if final else index + 1,
            attempt_id=new_id("att"),
            stage_status="completed" if final else "active",
        )
        if not final:
            self._route_stage_entry(folder, events, workspace_id)
        return {"status": "passed", "handoff": handoff}

    def gate_approval(
        self,
        action: str,
        workspace_id: str,
        checkpoints: list[str],
        reason: str,
        *,
        decisions: dict[str, str] | None = None,
        acceptance: str | None = None,
        dry_run: bool = False,
        based_on_seq: int | None = None,
        confirm: bool = False,
        signer: str | None = None,
        signer_token: str | None = None,
        expires_at: int | None = None,
    ) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            self._require_active_source(folder, context)
            if based_on_seq is not None and context["last_seq"] != based_on_seq:
                raise DomainError("stale_context", "Flow sequence changed")
            if context["stage_index"] and not self.validate_handoff(workspace_id, context)[0]:
                raise DomainError(
                    "entry_blocked", "Recover the incoming handoff before approving checks"
                )
            decision_map = decisions or {}
            if (
                not checkpoints
                or len(set(checkpoints)) != len(checkpoints)
                or not reason.strip()
                or (
                    action == "confirm"
                    and (
                        set(decision_map) != set(checkpoints)
                        or not set(decision_map.values()) <= {"pass", "fail"}
                    )
                )
                or (action != "confirm" and decision_map)
                or (action == "waive" and not (acceptance or "").strip())
            ):
                raise DomainError(
                    "invalid_argument",
                    "Approval requires checkpoints, reason and decisions where applicable",
                )
            stage = self.practice.stages[context["stage_index"]]
            checks = context["checks"]
            required = self._required(stage, context["stage_patches"].get(stage.id), checks)
            accepted = self._accepted_failures(
                self._current_approvals(stage, checks, context["approvals"])
            )
            expected_status = "pass" if action == "confirm" else "fail"
            permission = {"confirm": "human_confirm", "force": "forceable", "waive": "waivable"}[
                action
            ]
            current_digest = digest(folder / "pkg")
            selected = {}
            for code in sorted(checkpoints):
                result = checks.get(code)
                if (
                    code not in required
                    or not getattr(stage.checkpoints[code], permission)
                    or not result
                    or result["status"] != expected_status
                    or (
                        action != "confirm"
                        and not stage.checkpoints[code].permits_exception(result)
                    )
                    or not self._fresh(
                        result,
                        current_digest,
                        checks,
                        native=context["native_baseline"],
                        accepted_failures=accepted,
                    )
                ):
                    raise DomainError(
                        f"{action}_not_allowed",
                        "Checkpoint has no eligible current evidence",
                        checkpoint=code,
                    )
                selected[code] = {
                    "check_id": result["check_id"],
                    "status": result["status"],
                    "evidence_hashes": [item["sha256"] for item in result["evidence_refs"]],
                    **({"decision": decision_map[code]} if action == "confirm" else {}),
                }
            project = self.workspaces.project
            proposal = {
                "action": action,
                "project_id": project.id,
                "model_id": project.model["id"],
                "workspace_id": workspace_id,
                "stage": stage.id,
                "attempt_id": context["attempt_id"],
                "reason": reason,
                "acceptance": acceptance,
                "checks": selected,
                "rules_version": self.practice.fingerprint,
                "based_on_seq": context["last_seq"],
                "workspace_digest": current_digest,
                "expires_at": expires_at
                if expires_at is not None
                else int(time.time()) + APPROVAL_SECONDS,
            }
            if dry_run:
                return {
                    "status": "preview",
                    "proposal": proposal,
                    "signing_payload": encode(proposal).decode("utf-8"),
                }
            if not confirm or based_on_seq is None or expires_at is None:
                raise DomainError("confirmation_required", "Use the signed gate approval preview")
            approval = verify_route(project.route_allowed_signers, proposal, signer, signer_token)
            decision = (
                proposal
                | approval
                | {
                    "approval_id": new_id("apv"),
                    "actor": {"type": "human"},
                    "at": now(),
                }
            )
            self._append(folder, events, "gate_approval_recorded", **decision)
            if action == "force":
                context = self._context(workspace_id, events)
                verdict = self._verdict(folder, context)
                if verdict.status == "pass":
                    return self._finish_gate(folder, events, context, verdict) | {
                        "approval": decision
                    }
            return {"status": "recorded", "approval": decision}

    def validate_handoff(
        self, workspace_id: str, context: dict[str, Any], *, source_digest: str | None = None
    ) -> tuple[bool, dict[str, Any]]:
        folder = self.workspaces.folder(workspace_id)
        handoff = context["handoff"]
        if not handoff or (context["stage_index"] == 0 and context["stage_status"] != "completed"):
            return False, {"reason": "handoff_missing"}
        current_digest = source_digest if source_digest is not None else digest(folder / "pkg")
        retained = context.get("retained_handoffs", {})
        if current_digest != context["source_revision"]:
            retained = {}
        history = context["handoffs"]
        if len(history) != context["stage_index"] + (context["stage_status"] == "completed"):
            return False, {"reason": "handoff_lineage_missing"}
        previous_id = None
        for index, item in enumerate(history):
            incoming = dict(item)
            expected_sha = incoming.pop("sha256")
            previous_checks = {check["checkpoint"]: check for check in incoming["checks"]}
            stage = self.practice.stages[index]
            required = self._required(stage, incoming.get("source_patch"), previous_checks)
            accepted_digest = retained.get(item["handoff_id"], current_digest)
            native = incoming.get("native_baseline")
            skipped = incoming.get("skipped", {})
            approvals = self._current_approvals(
                stage, previous_checks, incoming.get("approvals", {})
            )
            accepted = self._accepted_failures(approvals)
            missing_coverage = {
                code
                for code in required
                if context["stage_status"] != "completed"
                and code in previous_checks
                and previous_checks[code]["status"] == "pass"
                and not stage.checkpoints[code].has_dataset_coverage(previous_checks[code])
            }
            passed = (
                hash_value(incoming) == expected_sha
                and incoming["workspace_id"] == workspace_id
                and incoming["stage"] == stage.id
                and incoming.get("previous_handoff_id", previous_id) == previous_id
                and self.practice.accepts_evidence(incoming["rules_version"])
                and incoming["workspace_digest"] == accepted_digest
                and not missing_coverage
                and all(
                    code in previous_checks
                    and (
                        previous_checks[code]["status"] == "pass"
                        or (
                            previous_checks[code]["status"] == "fail"
                            and previous_checks[code]["check_id"] in accepted
                        )
                        or (
                            code in skipped
                            and skipped[code]
                            == stage.checkpoints[code].skip_reason(previous_checks[code])
                        )
                    )
                    and (
                        not stage.checkpoints[code].human_confirm
                        or (
                            code in approvals
                            and approvals[code]["checks"][code].get("decision") == "pass"
                        )
                    )
                    for code in required
                )
                and all(
                    self._fresh(
                        check,
                        accepted_digest,
                        previous_checks,
                        native=native,
                        accepted_failures=accepted,
                    )
                    for check in previous_checks.values()
                )
            )
            if not passed:
                causes = [
                    cause
                    for check in previous_checks.values()
                    if (cause := self._input_issue(check))
                ]
                cause = (
                    MISSING_INPUT_FINGERPRINT
                    if MISSING_INPUT_FINGERPRINT in causes
                    else next(
                        iter(causes),
                        "dataset_coverage_required" if missing_coverage else "evidence_changed",
                    )
                )
                return False, {
                    "reason": INPUT_UNAVAILABLE if cause == INPUT_UNAVAILABLE else "stale_handoff",
                    "cause": cause,
                    "handoff_id": item["handoff_id"],
                    "handoff_stage": stage.id,
                }
            previous_id = item["handoff_id"]
        return True, {"handoff_id": handoff["handoff_id"]}

    def retry(self, workspace_id: str, reason: str, based_on_seq: int | None) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            self._require_active_source(folder, context)
            if based_on_seq is not None and context["last_seq"] != based_on_seq:
                raise DomainError("stale_context", "Flow sequence changed")
            self._append(
                folder,
                events,
                "stage_entered",
                stage_index=context["stage_index"],
                attempt_id=new_id("att"),
                reason=reason,
                supersedes=context["attempt_id"],
            )
            self._route_stage_entry(folder, events, workspace_id)
            return self._snapshot(folder, self._context(workspace_id, events))

    def _route_candidates(
        self,
        folder: Path,
        context: dict[str, Any],
        *,
        handoff_result: tuple[bool, dict[str, Any]] | None = None,
    ) -> list[tuple[Route, list[str]]]:
        stage = context["current_stage"]
        completed = context["stage_status"] == "completed"
        stage_ids = [item.id for item in self.practice.stages]
        allowed_targets = stage_ids[: context["stage_index"] + 1]
        rules = [
            route
            for route in self.practice.routes
            if route.source in {stage, "*"}
            and route.target in allowed_targets
            and (not completed or route.on in {"handoff_invalidated", HANDOFF_PROBE_UNAVAILABLE})
            and not (route.source == "*" and route.target == stage and not completed)
        ]
        if not rules:
            return []
        valid, details = handoff_result or self.validate_handoff(context["workspace_id"], context)
        if details.get("reason") == INPUT_UNAVAILABLE:
            return [
                (route, [details["handoff_id"]])
                for route in rules
                if route.on == HANDOFF_PROBE_UNAVAILABLE
                and route.target == details["handoff_stage"]
            ]
        if not valid and "handoff_stage" in details:
            return [
                (route, [details["handoff_id"]])
                for route in rules
                if route.on == "handoff_invalidated" and route.target == details["handoff_stage"]
            ]
        if completed:
            return []
        checks = context["checks"]
        current_digest = digest(folder / "pkg")
        fresh = [check for check in checks.values() if self._fresh(check, current_digest, checks)]
        failed = {check["check_id"] for check in fresh if check["status"] != "pass"}
        diagnosis = context["diagnosis"]
        candidates = []
        for route in rules:
            if route.category:
                if (
                    diagnosis
                    and diagnosis["category"] == route.category
                    and (
                        checks.get(diagnosis["failure_checkpoint"], {}).get("check_id")
                        == diagnosis["failure_check_id"]
                        in failed
                    )
                ):
                    candidates.append((route, [diagnosis["failure_check_id"]]))
                continue
            if route.on in {"handoff_invalidated", HANDOFF_PROBE_UNAVAILABLE}:
                continue
            gate_failed = (
                set(self._verdict(folder, context).failed) if route.on == "gate_failed" else None
            )
            matched = []
            for check in fresh:
                if gate_failed is not None and check["checkpoint"] not in gate_failed:
                    continue
                findings = check["data"].get("findings")
                findings = findings if isinstance(findings, list) else []
                if check["check_id"] in failed:
                    findings = [*findings, check["data"].get("rule"), check["data"].get("code")]
                if any(route.matches(item) for item in findings) and (
                    route.scopes or route.config_scopes or check["check_id"] in failed
                ):
                    matched.append(check["check_id"])
            if matched:
                candidates.append((route, sorted(matched)))
        return candidates

    def diagnose(
        self,
        workspace_id: str,
        failure_checkpoint: str,
        category: str,
        suspected_cause: str,
        reason: str,
    ) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            self._require_active_source(folder, context)
            stage = context["current_stage"]
            routes = [
                route.id
                for route in self.practice.routes
                if route.source == stage and route.category == category
            ]
            if not routes and not (stage.startswith("s5_") and category == "s5"):
                raise DomainError(
                    "invalid_argument", "Diagnosis category is unavailable in this stage"
                )
            if (
                stage.startswith("s7_")
                and category == "s2"
                and suspected_cause
                not in {
                    "dataset",
                    "data",
                    "baseline",
                    "contract",
                    "qat_scope",
                }
            ):
                raise DomainError(
                    "invalid_argument", "S7 can route to S2 only for S2 input or scope issues"
                )
            checks = context["checks"]
            check = checks.get(failure_checkpoint)
            if (
                not check
                or check["status"] == "pass"
                or not self._fresh(check, digest(folder / "pkg"), checks)
            ):
                raise DomainError(
                    "entry_blocked", "Diagnosis requires current failed checkpoint evidence"
                )
            if not reason.strip() or not suspected_cause.strip():
                raise DomainError("invalid_argument", "Diagnosis requires a cause and reason")
            stage_prefix = stage.split("_")[0]
            diagnosis = {
                "diagnosis_id": new_id(f"{stage_prefix}d"),
                f"{stage_prefix}_handoff_id": (context["handoff"] or {}).get("handoff_id"),
                "failure_checkpoint": failure_checkpoint,
                "failure_check_id": check["check_id"],
                "category": category,
                "suspected_cause": suspected_cause,
                "analysis": {"reason": reason},
                "evidence_refs": [ref["evidence_id"] for ref in check["evidence_refs"]],
                "candidate_transitions": routes,
                "recommended_transition": routes[0] if routes else None,
                "created_by": "agent",
                "created_at": now(),
            }
            if stage_prefix in {"s5", "s7"}:
                knowledge = self.knowledge_for_check(context, check, stage, "check_failed")
                diagnosis["knowledge_refs"] = (
                    knowledge["payload"]["result"]["knowledge_refs"] if knowledge else []
                )
                diagnosis["knowledge_route_event_id"] = knowledge["event_id"] if knowledge else None
            if stage_prefix == "s7":
                diagnosis["ptq_metric_ref"] = next(
                    (
                        item["check_id"]
                        for handoff in context["handoffs"]
                        for item in handoff["checks"]
                        if item["checkpoint"] == "s3.ptq_baseline"
                    ),
                    None,
                )
            self._append(folder, events, "diagnosis_recorded", **diagnosis)
            return diagnosis

    def route(
        self,
        workspace_id: str,
        transition_id: str,
        reason: str,
        *,
        dry_run: bool = False,
        diagnosis_id: str | None = None,
        based_on_seq: int | None = None,
        confirm: bool = False,
        signer: str | None = None,
        signer_token: str | None = None,
        expires_at: int | None = None,
    ) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            events = self._events(folder)
            context = self._context(workspace_id, events)
            self._require_active_source(folder, context, allow_completed=True)
            if not reason.strip():
                raise DomainError("invalid_argument", "Route requires a reason")
            if based_on_seq is not None and based_on_seq != context["last_seq"]:
                raise DomainError("stale_context", "Flow sequence changed")
            rule = next((item for item in self.practice.routes if item.id == transition_id), None)
            if rule is None or rule.source not in {"*", context["current_stage"]}:
                raise DomainError(
                    "invalid_argument", "Transition is unavailable in the current stage"
                )
            diagnosis = context["diagnosis"]
            if rule.category and (
                not diagnosis
                or diagnosis["diagnosis_id"] != diagnosis_id
                or diagnosis["category"] != rule.category
            ):
                raise DomainError("invalid_argument", "Transition requires a matching diagnosis")
            handoff_result = self.validate_handoff(workspace_id, context)
            if (
                handoff_result[1].get("reason") == INPUT_UNAVAILABLE
                and rule.on != HANDOFF_PROBE_UNAVAILABLE
            ):
                raise DomainError(
                    "entry_blocked", "Retry after the input probe recovers", **handoff_result[1]
                )
            matched = next(
                (
                    evidence
                    for candidate, evidence in self._route_candidates(
                        folder, context, handoff_result=handoff_result
                    )
                    if candidate == rule
                ),
                None,
            )
            if matched is None:
                raise DomainError("entry_blocked", "Transition conditions have no current evidence")
            stages = [stage.id for stage in self.practice.stages]
            target = stages.index(rule.target)
            keep = context["handoffs"][:target]
            if (
                keep
                and not self.validate_handoff(
                    workspace_id,
                    context
                    | {
                        "stage_index": target,
                        "stage_status": "active",
                        "handoff": keep[-1],
                        "handoffs": keep,
                    },
                )[0]
            ):
                raise DomainError("entry_blocked", "Target stage has a stale incoming handoff")
            project = self.workspaces.project
            if (
                not dry_run
                and rule.confirm
                and (not confirm or based_on_seq is None or expires_at is None)
            ):
                raise DomainError("confirmation_required", "Use the signed route preview")
            proposal = {
                "action": "route",
                "project_id": project.id,
                "model_id": project.model["id"],
                "workspace_id": workspace_id,
                "attempt_id": context["attempt_id"],
                "from_stage": context["current_stage"],
                "to_stage": rule.target,
                "transition_id": rule.id,
                "reason": reason,
                "diagnosis_id": diagnosis_id if rule.category else None,
                "based_on_seq": context["last_seq"],
                "evidence_ids": matched,
                **(
                    {"handoff_invalidation": handoff_result[1]}
                    if rule.on == "handoff_invalidated"
                    else {}
                ),
                **(
                    {"handoff_probe": handoff_result[1]}
                    if rule.on == HANDOFF_PROBE_UNAVAILABLE
                    else {}
                ),
                "kept_handoff_ids": [item["handoff_id"] for item in keep],
                "invalidated_handoff_ids": [
                    item["handoff_id"] for item in context["handoffs"][target:]
                ],
                "expires_at": (
                    expires_at if expires_at is not None else int(time.time()) + APPROVAL_SECONDS
                )
                if rule.confirm
                else None,
            }
            if dry_run:
                return {
                    "status": "preview",
                    "requires_confirm": rule.confirm,
                    "proposal": proposal,
                    **(
                        {"signing_payload": encode(proposal).decode("utf-8")}
                        if rule.confirm
                        else {}
                    ),
                }
            approval = (
                verify_route(project.route_allowed_signers, proposal, signer, signer_token)
                if rule.confirm
                else {}
            )
            decision = {
                "decision_id": new_id("dec"),
                **proposal,
                **approval,
                "actor": {"type": "human" if approval else "agent"},
            }
            self._append(
                folder,
                events,
                "decision_recorded",
                **decision,
                stage_index=target,
                supersedes=context["attempt_id"],
                reentry_attempt_id=new_id("att"),
            )
            self._route_stage_entry(folder, events, workspace_id)
            return {"status": "routed", "decision": decision}

    def patch_import(
        self,
        workspace_id: str,
        action: str,
        assert_idle: Callable[[], None],
        *,
        stage: str | None = None,
        scope: str | None = None,
        config_scope: str | None = None,
        semantic_change: bool = False,
        required_checks: tuple[str, ...] = (),
        baseline_checkpoint: str | None = None,
        paths: list[str] | None = None,
        reason: str = "",
        based_on_seq: int | None = None,
        confirm: bool = False,
        signer: str | None = None,
        signer_token: str | None = None,
        expires_at: int | None = None,
        prepared_revision: str | None = None,
        plan_id: str | None = None,
        expected_before: str | None = None,
        reverts_patch: str | None = None,
        recipe_hashes: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        workspace = folder / "pkg"
        with locked(self._journal(folder) / "flow.lock"):
            assert_idle()
            events = self._events(folder)
            context = self._context(workspace_id, events)
            metadata = self.workspaces.get(workspace_id)
            if metadata["status"] != "active" or (
                context["stage_status"] != "active" and not reverts_patch
            ):
                raise DomainError("entry_blocked", "Source changes require an active workspace")
            before = context["source_revision"] or metadata["digest"]
            if action == "prepare":
                self.workspaces.snapshot_source(folder, before)
                return {"status": "prepared", "pre_state_digest": before}
            if expected_before is not None and before != expected_before:
                raise DomainError(
                    "stale_context", "Registered source changed since the patch was planned"
                )
            revert_lineage = {}
            if reverts_patch:
                previous = context["source_patch"]
                if (
                    not previous
                    or previous["patch_id"] != reverts_patch
                    or previous["pre_state_digest"] != prepared_revision
                    or previous["stage"] != stage
                ):
                    raise DomainError(
                        "stale_context", "Rollback requires the latest registered patch"
                    )
                stage_index = next(
                    i for i, item in enumerate(self.practice.stages) if item.id == stage
                )
                if stage_index > context["stage_index"]:
                    raise DomainError(
                        "entry_blocked", "Reach the patch owner stage before rollback"
                    )
                keep = context["handoffs"][:stage_index]
                revert_lineage = {
                    "from_stage": context["current_stage"],
                    "invalidated_handoff_ids": [
                        item["handoff_id"] for item in context["handoffs"][stage_index:]
                    ],
                }
                context = context | {
                    "current_stage": stage,
                    "stage_index": stage_index,
                    "stage_status": "active",
                    "handoffs": keep,
                    "handoff": keep[-1] if keep else None,
                }
            if stage != context["current_stage"] or not reason.strip():
                raise DomainError(
                    "invalid_argument", "Patch scope does not match this stage or reason is missing"
                )
            if based_on_seq is not None and based_on_seq != context["last_seq"]:
                raise DomainError("stale_context", "Flow sequence changed")
            snapshot = confined(folder, Path("source/revisions") / before)
            if not snapshot.is_dir() or digest(snapshot) != before:
                raise DomainError("entry_blocked", "Original source snapshot is missing or stale")
            if (
                context["handoffs"]
                and not self.validate_handoff(workspace_id, context, source_digest=before)[0]
            ):
                raise DomainError(
                    "entry_blocked", "Incoming handoff must be valid before importing source"
                )
            candidate = workspace
            if prepared_revision:
                candidate = confined(folder, Path("source/revisions") / prepared_revision)
                if not candidate.is_dir() or digest(candidate) != prepared_revision:
                    raise DomainError(
                        "stale_context", "Planned source snapshot is missing or changed"
                    )
            old_files, new_files = source_manifest(snapshot), source_manifest(candidate)
            after = hash_value(sorted(new_files.items()))
            changed = sorted(
                name
                for name in old_files.keys() | new_files.keys()
                if old_files.get(name) != new_files.get(name)
            )
            if not changed or (paths is not None and set(paths) != set(changed)):
                raise DomainError(
                    "invalid_argument", "Reviewed paths must describe all source changes"
                )
            for name in changed:
                if (snapshot / name).is_symlink() or (candidate / name).is_symlink():
                    raise DomainError(
                        "path_not_allowed", "Source import cannot change linked assets"
                    )
                confined(workspace, Path(name))
            checks = context["checks"]
            native = context["native_baseline"]
            restored_native = bool(
                reverts_patch
                and native
                and native["stage"] == stage
                and native["workspace_digest"] == after
            )
            if restored_native:
                native = None
            if native and not self._native_baseline_is_fresh(native):
                raise DomainError("entry_blocked", "Native FP32 baseline evidence is stale")
            if baseline_checkpoint and native is None and not restored_native:
                baseline_checks = {}
                pending = [baseline_checkpoint]
                while pending:
                    code = pending.pop()
                    if code in checks and code not in baseline_checks:
                        baseline_checks[code] = checks[code]
                        pending.extend(checks[code].get("check_bindings", {}))
                native = {
                    "stage": stage,
                    "checkpoint": baseline_checkpoint,
                    "workspace_digest": before,
                    "checks": baseline_checks,
                    "upstream_inputs": [
                        {
                            "checkpoint": result["checkpoint"],
                            "workspace_id": result["workspace_id"],
                            "input_fingerprints": result["input_fingerprints"],
                        }
                        for handoff in context["handoffs"]
                        for result in handoff["checks"]
                        if result.get("input_fingerprints")
                    ],
                }
                if baseline_checkpoint not in baseline_checks or not self._native_baseline_is_fresh(
                    native
                ):
                    raise DomainError(
                        "entry_blocked", "Register the native FP32 baseline before editing"
                    )
            regression = () if restored_native else required_checks
            stage_patch = context["stage_patches"].get(stage)
            if stage_patch and not restored_native:
                regression = tuple(dict.fromkeys([*stage_patch["required_checks"], *regression]))
            definition = self.practice.stages[context["stage_index"]]
            if any(
                code not in definition.checkpoints
                or (
                    definition.checkpoints[code].operation is not None
                    and definition.checkpoints[code].operation not in self.operations
                )
                for code in regression
            ):
                raise DomainError(
                    "entry_blocked", "Project must configure all required patch checks"
                )
            changes = [
                {"path": name, "before": old_files.get(name), "after": new_files.get(name)}
                for name in changed
            ]
            diff = patch_review_diff(snapshot, candidate, changes)
            diff_sha256 = hashlib.sha256(diff).hexdigest()
            diff_path = Path("patches/previews") / f"{diff_sha256}.diff"
            review_file = confined(folder, diff_path)
            if review_file != folder / diff_path:
                raise DomainError("path_not_allowed", "Patch review requires a workspace file")
            project = self.workspaces.project
            proposal = {
                "action": "patch_revert"
                if reverts_patch
                else "patch_apply"
                if plan_id
                else "patch_import",
                **({"plan_id": plan_id} if plan_id else {}),
                **({"recipe_sha256": recipe_hashes} if recipe_hashes else {}),
                **({"reverts_patch": reverts_patch} if reverts_patch else {}),
                **revert_lineage,
                "project_id": project.id,
                "model_id": project.model["id"],
                "workspace_id": workspace_id,
                "stage": stage,
                "attempt_id": context["attempt_id"],
                "scope": scope,
                **({"config_scope": config_scope} if config_scope is not None else {}),
                "reason": reason,
                "based_on_seq": context["last_seq"],
                "semantic_change": semantic_change,
                "pre_state_digest": before,
                "post_state_digest": after,
                "changed_paths": changed,
                "required_checks": list(regression),
                "changes": changes,
                "review_diff": {"path": diff_path.as_posix(), "sha256": diff_sha256},
                "retained_handoff_ids": [item["handoff_id"] for item in context["handoffs"]],
                "retained_baseline_check_id": native["checks"][native["checkpoint"]]["check_id"]
                if native
                else None,
                "expires_at": expires_at
                if expires_at is not None
                else int(time.time()) + APPROVAL_SECONDS,
            }
            if action == "preview":
                review_file.parent.mkdir(parents=True, exist_ok=True)
                write_bytes(review_file, diff)
                return {
                    "status": "preview",
                    "proposal": proposal,
                    "signing_payload": encode(proposal).decode("utf-8"),
                }
            if action != "import" or not confirm or based_on_seq is None or expires_at is None:
                raise DomainError(
                    "confirmation_required", "Source import requires the signed preview"
                )
            approval = verify_route(project.route_allowed_signers, proposal, signer, signer_token)
            if not review_file.is_file() or file_hash(review_file) != diff_sha256:
                raise DomainError("stale_context", "Patch review changed. Generate a new preview")
            if prepared_revision:
                self.workspaces.install_revision(folder, before, after, proposal["changes"])
            else:
                self.workspaces.snapshot_source(folder, after)
            bundle = {
                **proposal,
                **approval,
                "patch_id": new_id("patch"),
                "pre_patch_source": snapshot.relative_to(folder).as_posix(),
            }
            directory = confined(folder, Path("patches"))
            directory.mkdir(exist_ok=True)
            write_json(directory / f"{bundle['patch_id']}.json", bundle)
            self._append(
                folder,
                events,
                "source_patch_registered",
                bundle=bundle,
                native_baseline=native,
                retained_handoffs={
                    item["handoff_id"]: item["workspace_digest"] for item in context["handoffs"]
                },
                attempt_id=new_id("att"),
                **({"stage_index": context["stage_index"]} if reverts_patch else {}),
            )
            self._route_stage_entry(folder, events, workspace_id)
            return {"status": "imported", "bundle": bundle}

    def close(self, workspace_id: str, assert_idle: Callable[[], None]) -> dict[str, Any]:
        folder = self.workspaces.folder(workspace_id)
        with locked(self._journal(folder) / "flow.lock"):
            assert_idle()
            return self.workspaces.close(workspace_id)
