"""stdio entry point and published MCP schema."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import anyio
from jsonschema import Draft202012Validator
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError
from mcp.types import version

from qat_mcp.adapters.axera_runtime import environment_fingerprint_request
from qat_mcp.core.config import CONFIG_PATCH_SCOPES, Project
from qat_mcp.core.store import DomainError, file_hash_request
from qat_mcp.service import PACKAGE_PRACTICE, RUNNERS, Service
from qat_mcp.sfc.definition import Practice
from qat_mcp.sfc.knowledge import WEIGHTS, KnowledgeCatalog

SERVER_VERSION = "0.1.0"
PROTOCOL_VERSION = "2026-07-28"
DISCOVERY_META = "io.github.qat-mcp/discovery"
STRING = {"type": "string", "minLength": 1}
BOOLEAN = {"type": "boolean"}
WORKSPACE = {"workspace_id": STRING}
JOB = {"job_id": STRING}
SEQ = {"type": "integer", "minimum": 0}
LIMIT = {"type": "integer", "minimum": 1, "maximum": 100}
KNOWLEDGE_INDEX = "qat://knowledge/index"
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tool:
    schema: types.Tool
    call: Callable[..., Any]
    writes: bool


def make_tools(service: Service) -> dict[str, Tool]:
    tools: dict[str, Tool] = {}

    def add(
        name: str,
        description: str,
        call: Callable[..., Any],
        properties=None,
        required=(),
        writes: bool = False,
    ) -> None:
        if service.read_only and writes:
            return
        tool = types.Tool(
            name=name,
            description=description,
            input_schema={
                "type": "object",
                "properties": properties or {},
                "required": list(required),
                "additionalProperties": False,
            },
            output_schema={
                "type": "object",
                "required": ["ok", "flow"],
                "properties": {
                    "ok": {"type": "boolean"},
                    "flow": {"type": ["object", "null"]},
                    "data": {},
                    "warnings": {"type": "array"},
                    "error": {"type": "object"},
                },
            },
            annotations=types.ToolAnnotations(read_only_hint=not writes),
        )
        tools[name] = Tool(tool, call, writes)

    add(
        "qat_projects",
        "Describe the configured project",
        lambda: [service.project.public() | {"capabilities": service.adapter.operations()}],
    )
    add(
        "qat_profiles",
        "Describe the selected profile",
        lambda: [{"id": service.project.profile["id"]}],
    )
    add(
        "qat_knowledge_search",
        "Search advisory knowledge by stage, structural evidence, or text",
        service.knowledge_search,
        {
            **{name: STRING for name in ("stage", "subflow", "checkpoint", "text")},
            **{name: {"type": "array", "items": STRING} for name in WEIGHTS},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
        },
    )
    add(
        "qat_workspace_create",
        "Create or reuse an isolated workspace",
        service.workspace_create,
        {"mode": {"enum": ["auto", "git_worktree", "copy", "snapshot"]}, "reuse": BOOLEAN},
        writes=True,
    )
    add(
        "qat_flow_start",
        "Bootstrap a QAT flow by creating an isolated workspace and returning the initial FlowContext",
        service.flow_start,
        {
            "project": STRING,
            "mode": {"enum": ["auto", "git_worktree", "copy", "snapshot"]},
        },
        writes=True,
    )
    add("qat_workspace_list", "List workspaces", service.workspace_list)
    add(
        "qat_workspace_close",
        "Close the workspace and allow a new one to be created",
        service.workspace_close,
        {**WORKSPACE, "confirm": BOOLEAN},
        WORKSPACE,
        writes=True,
    )
    add(
        "qat_workspace_refresh",
        "Refresh the active workspace source digest after config or .qat updates",
        service.workspace_refresh,
        {**WORKSPACE, "reason": STRING},
        WORKSPACE,
        writes=True,
    )
    add(
        "qat_patch_import",
        "Prepare a source revision, preview edits, or register edits with operator approval",
        service.patch_import,
        {
            **WORKSPACE,
            "action": {"enum": ["prepare", "preview", "import"]},
            "scope": {
                "enum": [
                    "model_forward",
                    "network_structure",
                    "framework_runtime",
                    "export_pipeline",
                    "config",
                ]
            },
            "config_scope": {"enum": list(CONFIG_PATCH_SCOPES)},
            "semantic_change": BOOLEAN,
            "paths": {"type": "array", "items": STRING, "uniqueItems": True},
            "reason": STRING,
            "based_on_seq": SEQ,
            "confirm": BOOLEAN,
            "signer": STRING,
            "signer_token": STRING,
            "expires_at": {"type": "integer", "minimum": 1},
        },
        ("workspace_id", "action"),
        writes=True,
    )
    signed = {
        **WORKSPACE,
        "dry_run": BOOLEAN,
        "based_on_seq": SEQ,
        "confirm": BOOLEAN,
        "signer": STRING,
        "signer_token": {"type": "string", "minLength": 1, "maxLength": 8192},
        "expires_at": SEQ,
    }
    add(
        "qat_patch_plan",
        "Prepare a candidate from registered source recipes",
        service.patch_plan,
        {
            **WORKSPACE,
            "recipe_ids": {"type": "array", "items": STRING, "minItems": 1, "uniqueItems": True},
            "reason": STRING,
        },
        ("workspace_id", "recipe_ids", "reason"),
        writes=True,
    )
    add(
        "qat_patch_apply",
        "Preview or apply a signed source recipe plan",
        service.patch_apply,
        {**signed, "plan_id": STRING},
        ("workspace_id", "plan_id"),
        writes=True,
    )
    add(
        "qat_patch_revert",
        "Preview or roll back the latest registered source patch",
        service.patch_revert,
        {**signed, "patch_id": STRING, "reason": STRING},
        ("workspace_id", "patch_id", "reason"),
        writes=True,
    )
    add(
        "qat_flow_status",
        "Read the current flow and gate",
        service.flow.status,
        WORKSPACE,
        WORKSPACE,
    )
    add(
        "qat_entrypoint_status",
        "Inspect project entrypoint bindings and missing roles",
        service.entrypoint_status,
        WORKSPACE,
        WORKSPACE,
    )
    add(
        "qat_axera_toolchain_patch",
        "Stage, inspect, or confirm a workspace-local QAT.axera source snapshot in S3",
        service.axera_toolchain_patch,
        {
            **WORKSPACE,
            "action": {"enum": ["stage", "inspect", "import"]},
            "fingerprint": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "confirm": BOOLEAN,
        },
        ("workspace_id", "action"),
        writes=True,
    )
    add(
        "qat_entrypoint_scaffold",
        "Create missing configured S1 entrypoints from the fixed Practice template",
        service.entrypoint_scaffold,
        {**WORKSPACE, "roles": {"type": "array", "items": STRING, "uniqueItems": True}},
        WORKSPACE,
        writes=True,
    )
    add(
        "qat_resolve_config",
        "Resolve the run's quantization configuration and checksum",
        service.resolve_config,
        {**WORKSPACE, "profile": STRING},
        WORKSPACE,
    )
    add(
        "qat_flow_history",
        "Read flow events after a sequence",
        lambda workspace_id, after=0, limit=20: service.flow.history(workspace_id, after, limit),
        {**WORKSPACE, "after": SEQ, "limit": LIMIT},
        WORKSPACE,
    )
    add(
        "qat_flow_advance",
        "Evaluate evidence and advance the current stage",
        service.advance,
        {**WORKSPACE, "based_on_seq": SEQ, "run_assertion_checks": BOOLEAN},
        WORKSPACE,
        writes=True,
    )
    add(
        "qat_flow_retry",
        "Start a fresh attempt of the current stage",
        service.retry,
        {**WORKSPACE, "reason": STRING, "based_on_seq": SEQ},
        ("workspace_id", "reason"),
        writes=True,
    )
    add(
        "qat_flow_run_subflow",
        "Execute a declared subflow inside the current stage without advancing or bypassing Gate",
        service.run_subflow,
        {
            **WORKSPACE,
            "subflow": STRING,
            "params": {"type": "object"},
            "wait": BOOLEAN,
            "based_on_seq": SEQ,
        },
        ("workspace_id", "subflow"),
        writes=True,
    )
    for action in ("confirm", "force", "waive"):
        add(
            f"qat_flow_{action}",
            f"Preview or register a signed {action} decision on current checkpoint evidence",
            partial(service.flow.gate_approval, action),
            {
                **signed,
                "checkpoints": {
                    "type": "array",
                    "items": STRING,
                    "minItems": 1,
                    "uniqueItems": True,
                },
                "reason": STRING,
                "decisions": {"type": "object", "additionalProperties": {"enum": ["pass", "fail"]}},
                "acceptance": STRING,
            },
            ("workspace_id", "checkpoints", "reason"),
            writes=True,
        )
    if service.practice.routes:
        add(
            "qat_flow_diagnose",
            "Register an S5 or S7 diagnosis against current failed checkpoint evidence",
            service.flow.diagnose,
            {
                **WORKSPACE,
                "failure_checkpoint": STRING,
                "category": {"enum": ["s2", "s3", "s4", "s5", "s6", "s7"]},
                "suspected_cause": STRING,
                "reason": STRING,
            },
            ("workspace_id", "failure_checkpoint", "category", "suspected_cause", "reason"),
            writes=True,
        )
        add(
            "qat_flow_route",
            "Preview or execute an evidence-bound stage transition",
            service.flow.route,
            {
                **WORKSPACE,
                "transition_id": STRING,
                "reason": STRING,
                "dry_run": BOOLEAN,
                "diagnosis_id": STRING,
                "based_on_seq": SEQ,
                "confirm": BOOLEAN,
                "signer": STRING,
                "signer_token": {"type": "string", "minLength": 1, "maxLength": 8192},
                "expires_at": SEQ,
            },
            ("workspace_id", "transition_id", "reason"),
            writes=True,
        )
    if service.read_only:
        add(
            "qat_checkpoint_run",
            "Preview a side-effect-free built-in assertion",
            lambda workspace_id, checkpoint, record=False: service.checkpoint_run(
                workspace_id, checkpoint, record=record
            ),
            {**WORKSPACE, "checkpoint": STRING, "record": {"const": False}},
            ("workspace_id", "checkpoint"),
        )
    else:
        add(
            "qat_checkpoint_run",
            "Run a checkpoint or validate its completed project job",
            service.checkpoint_run,
            {**WORKSPACE, **JOB, "checkpoint": STRING, "record": BOOLEAN},
            ("workspace_id", "checkpoint"),
            writes=True,
        )
        checksum = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
        add(
            "qat_checkpoint_record",
            "Register an external S7 board measurement bound to the delivered AXModel",
            service.checkpoint_record,
            {
                **WORKSPACE,
                "checkpoint": {"const": "s7.board_result"},
                "provenance": {"const": "external"},
                "metrics": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": {"type": "number"},
                },
                "artifact_refs": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": True,
                    "items": {
                        "type": "object",
                        "properties": {"path": STRING, "sha256": checksum},
                        "required": ["path", "sha256"],
                        "additionalProperties": False,
                    },
                },
                "device": STRING,
                "protocol": STRING,
                "axmodel_sha256": checksum,
                "coverage_manifest": STRING,
            },
            (
                "workspace_id",
                "checkpoint",
                "provenance",
                "metrics",
                "artifact_refs",
                "device",
                "protocol",
                "axmodel_sha256",
            ),
            writes=True,
        )
    add(
        "qat_checkpoint_results",
        "Read checkpoint results from the current attempt",
        lambda workspace_id: service.flow.status(workspace_id)["checks"],
        WORKSPACE,
        WORKSPACE,
    )
    add("qat_job_status", "Inspect a configured project job", service.job_status, JOB, JOB)
    add(
        "qat_job_logs",
        "Read bounded log output from a byte offset",
        lambda job_id, offset=0, limit=16384: service.jobs.logs(job_id, offset, limit),
        {**JOB, "offset": SEQ, "limit": {"type": "integer", "minimum": 1, "maximum": 65536}},
        JOB,
    )
    add("qat_list_jobs", "List jobs for the current project", service.jobs.list, WORKSPACE)
    add(
        "qat_job_cancel",
        "Cancel a job after confirmation",
        service.job_cancel,
        {**JOB, "confirm": BOOLEAN},
        JOB,
        writes=True,
    )

    def add_operation(name: str, parameter: str, operations: dict[str, str]) -> None:
        def invoke(workspace_id: str | None = None, **arguments: str) -> dict[str, Any]:
            return service.execute(operations[arguments[parameter]], workspace_id)

        add(
            f"qat_{name}",
            f"Start a configured {name} operation",
            invoke,
            {**WORKSPACE, parameter: {"enum": list(operations)}},
            (parameter,),
            writes=True,
        )

    add_operation("train", "purpose", {"smoke": "train.smoke", "formal": "train.formal"})
    add_operation(
        "eval", "mode", {"float": "eval.float", "qat": "eval.qat", "convert": "eval.convert"}
    )
    export_purposes = ["float_precheck", "precheck", "final", "pulsar2_config"]

    def export(
        purpose: str, workspace_id: str | None = None, opset: int | None = None
    ) -> dict[str, Any]:
        if opset is not None and purpose != "float_precheck":
            raise DomainError("invalid_argument", "Only float precheck accepts the opset argument")
        return service.execute(f"export.{purpose}", workspace_id)

    add(
        "qat_export",
        "Start a configured export operation",
        export,
        {**WORKSPACE, "purpose": {"enum": export_purposes}, "opset": {"const": 21}},
        ("purpose",),
        writes=True,
    )
    add_operation(
        "convert",
        "purpose",
        {
            "preflight": "convert.preflight",
            "convert": "convert.final",
            "simulate": "simulate",
        },
    )
    add(
        "qat_test",
        "Start a configured sample test operation",
        lambda workspace_id=None, samples=None, images=None: service.execute("test", workspace_id),
        {
            **WORKSPACE,
            "samples": {"type": "array", "items": STRING},
            "images": {"type": "array", "items": STRING},
        },
        writes=True,
    )
    add(
        "qat_quant_domain_profile",
        "Profile FP32 activations on real samples in S3 to recommend AXERA U4/S4/U8/S8/U16/S16 domains",
        service.quant_domain_profile,
        {
            **WORKSPACE,
            "policy": {"enum": ["accuracy_first", "balanced", "throughput_first"]},
            "candidate_activation_domains": {
                "type": "array",
                "items": {"enum": ["U4", "U8", "S8", "U16", "S16"]},
                "minItems": 1,
                "uniqueItems": True,
            },
            "candidate_weight_domains": {
                "type": "array",
                "items": {"enum": ["S4", "S8"]},
                "minItems": 1,
                "uniqueItems": True,
            },
            "signed_op_dtype": {"enum": ["S8", "S16", "auto"]},
            "softmax_matmul_policy": {"enum": ["accuracy_first", "performance_first"]},
            "num_samples": {"type": "integer", "minimum": 1},
            "include_quantiles": {
                "type": "array",
                "items": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                "minItems": 1,
                "uniqueItems": True,
            },
        },
        writes=True,
    )
    add(
        "qat_error_profile",
        "Run isolated S5 error decomposition, outlier/constant audit, and same-checkpoint ablation",
        service.error_profile,
        {
            **WORKSPACE,
            "checkpoint": STRING,
            "granularity": {"enum": ["op", "layer", "block", "branch"]},
            "modes": {
                "type": "array",
                "items": {
                    "enum": [
                        "three_stage",
                        "local_vs_propagated",
                        "activation_range",
                        "qparam_audit",
                        "ablation",
                        "host_device_split",
                    ]
                },
                "minItems": 1,
                "uniqueItems": True,
            },
            "ablation_targets": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "key": STRING,
                        "action": {"enum": ["disable", "clip_quantile", "override_domain"]},
                        "quantile": {
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "exclusiveMaximum": 1,
                        },
                        "width_factor": {"type": "number", "exclusiveMinimum": 0},
                        "domain": {"enum": ["U4", "U8", "S8", "U16", "S16", "FP32"]},
                    },
                    "required": ["key", "action"],
                    "additionalProperties": False,
                },
            },
            "num_samples": {"type": "integer", "minimum": 1},
            "mapping_file": STRING,
        },
        writes=True,
    )
    add(
        "qat_finding_record",
        "Record an agent or human observation finding (advisory, never Gate evidence)",
        service.finding_record,
        {
            **WORKSPACE,
            "code": STRING,
            "severity": {"enum": ["info", "warning", "error"]},
            "scope": {
                "enum": [
                    "model_forward",
                    "network_structure",
                    "framework_runtime",
                    "export_pipeline",
                    "config",
                ]
            },
            "title": STRING,
            "detail": STRING,
            "evidence": {"type": "object"},
            "symptoms": {"type": "array", "items": STRING},
            "structure_tags": {"type": "array", "items": STRING},
        },
        ("workspace_id", "code", "severity", "title", "detail"),
        writes=True,
    )
    add(
        "qat_findings",
        "Query findings for a workspace from checks and recorded observations",
        service.findings_list,
        {
            **WORKSPACE,
            "scope": STRING,
            "stage": STRING,
            "code": STRING,
            "source": {"enum": ["runner", "external", "agent", "human"]},
            "limit": LIMIT,
            "cursor": STRING,
        },
        WORKSPACE,
    )
    add(
        "qat_artifact_attach",
        "Attach an externally produced file inside allowed roots as an Artifact",
        service.artifact_attach,
        {
            **WORKSPACE,
            "path": STRING,
            "kind": {
                "enum": [
                    "checkpoint",
                    "onnx",
                    "onnx_slim",
                    "axmodel",
                    "config",
                    "metrics",
                    "report",
                    "log",
                    "other",
                ]
            },
            "note": STRING,
        },
        ("workspace_id", "path", "kind"),
        writes=True,
    )
    add(
        "qat_list_artifacts",
        "List registered artifacts for a workspace",
        service.list_artifacts,
        {**WORKSPACE, "kind": STRING, "job_id": STRING, "limit": LIMIT, "cursor": STRING},
        WORKSPACE,
    )
    add(
        "qat_list_reports",
        "List delivery and diagnosis reports for a workspace",
        service.list_reports,
        {
            **WORKSPACE,
            "kind": {"enum": ["s7", "core_delivery", "s7_diagnosis", "s5_diagnosis"]},
            "limit": LIMIT,
            "cursor": STRING,
        },
        WORKSPACE,
    )
    add(
        "qat_get_report",
        "Read a delivery or diagnosis report by report_id or kind alias",
        service.get_report,
        {**WORKSPACE, "report_id": STRING},
        ("workspace_id", "report_id"),
    )
    return tools


@environment_fingerprint_request()
@file_hash_request()
def _tool_result(service: Service, registry: dict[str, Tool], name: str, args: dict) -> dict:
    workspace_id = args.get("workspace_id")
    tool = registry.get(name)
    try:
        if tool is None:
            raise DomainError("unsupported_capability", "Tool is not registered")
        validation = next(Draft202012Validator(tool.schema.input_schema).iter_errors(args), None)
        if validation:
            details = {"reason": "invalid_query"} if name == "qat_knowledge_search" else {}
            raise DomainError(
                "invalid_argument", "Tool arguments do not match its schema", **details
            )
        data = tool.call(**args)
        if isinstance(data, dict):
            workspace_id = workspace_id or data.get("workspace_id")
        response = {"ok": True, "data": data, "warnings": []}
    except DomainError as error:
        details = dict(error.details)
        suggested: list[str] = []
        if (
            error.code == "workspace_not_found"
            and name == "qat_flow_advance"
            and not service.workspace_list()
        ):
            details["bootstrap"] = {
                "tool": "qat_flow_start",
                "alternatives": ["qat_workspace_create"],
            }
            suggested = ["qat_flow_start", "qat_workspace_create"]
        response = {
            "ok": False,
            "error": {
                "code": error.code,
                "message": str(error),
                "details": details,
                "retryable": error.code in {"job_busy", "entry_blocked", "stale_context"},
                "suggested": suggested,
            },
        }
    except Exception:
        LOGGER.exception("Tool execution failed: %s", name)
        response = {
            "ok": False,
            "error": {
                "code": "internal_error",
                "message": "Tool execution failed",
                "details": {},
                "retryable": False,
                "suggested": [],
            },
        }
    flow = None
    if isinstance(workspace_id, str):
        try:
            flow = service.flow.status(workspace_id)
            if service.read_only:
                flow["allowed_actions"] = []
        except DomainError:
            pass
    response["flow"] = flow
    if not service.read_only:
        service.audit(name, response["ok"], response.get("error", {}).get("code"))
    return response


def create_server(service: Service) -> Server:
    registry = make_tools(service)
    practice_uri = f"qat://practice/{service.practice.id}"

    async def list_tools(_ctx, _params):
        return types.ListToolsResult(
            tools=[tool.schema for tool in registry.values()], ttl_ms=600000, cache_scope="private"
        )

    async def call_tool(_ctx, params):
        response = await anyio.to_thread.run_sync(
            _tool_result, service, registry, params.name, params.arguments or {}
        )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(response, ensure_ascii=False))],
            structured_content=response,
            is_error=not response["ok"],
        )

    async def list_resources(_ctx, _params):
        blueprint = service.practice.blueprint()
        return types.ListResourcesResult(
            resources=[
                types.Resource(
                    uri=practice_uri, name=service.practice.id, mime_type="application/json"
                ),
                types.Resource(
                    uri=f"{practice_uri}/transitions",
                    name=f"{service.practice.id} transitions",
                    mime_type="application/json",
                ),
                *[
                    types.Resource(
                        uri=f"{practice_uri}/stages/{stage['id']}",
                        name=f"{stage['id']}: {stage['name']}",
                        mime_type="application/json",
                    )
                    for stage in blueprint["stages"]
                ],
                types.Resource(
                    uri=KNOWLEDGE_INDEX, name="Knowledge index", mime_type="application/json"
                ),
                *[
                    types.Resource(
                        uri=f"qat://knowledge/{entry.id}",
                        name=entry.title,
                        mime_type="text/markdown",
                    )
                    for entry in sorted(
                        service.knowledge.entries.values(), key=lambda entry: entry.id
                    )
                ],
            ],
            ttl_ms=600000,
            cache_scope="private",
        )

    async def list_resource_templates(_ctx, _params):
        return types.ListResourceTemplatesResult(
            resource_templates=[
                types.ResourceTemplate(
                    uri_template="qat://practice/{id}/stages/{stage}",
                    name="practice-stage",
                    mime_type="application/json",
                ),
                types.ResourceTemplate(
                    uri_template="qat://flow/{workspace_id}",
                    name="flow",
                    mime_type="application/json",
                ),
                types.ResourceTemplate(
                    uri_template="qat://jobs/{job_id}",
                    name="job",
                    mime_type="application/json",
                ),
                types.ResourceTemplate(
                    uri_template="qat://artifacts/{artifact_id}",
                    name="artifact",
                    mime_type="application/json",
                ),
                types.ResourceTemplate(
                    uri_template="qat://reports/{workspace_id}/{kind}",
                    name="report",
                    mime_type="application/json",
                ),
                types.ResourceTemplate(
                    uri_template="qat://knowledge/{id}",
                    name="knowledge-entry",
                    mime_type="text/markdown",
                ),
            ]
        )

    async def read_resource(_ctx, params):
        uri = str(params.uri)
        parsed = urlsplit(uri)
        mime_type = "application/json"
        if uri == practice_uri:
            payload = service.practice.blueprint()
            ttl_ms = 600000
        elif uri == f"{practice_uri}/transitions":
            payload = service.practice.blueprint()["transitions"]
            ttl_ms = 600000
        elif uri.startswith(f"{practice_uri}/stages/"):
            stage_id = unquote(uri.removeprefix(f"{practice_uri}/stages/"))
            stage_payload = next(
                (s for s in service.practice.blueprint()["stages"] if s["id"] == stage_id), None
            )
            if stage_payload is None:
                raise MCPError(types.ErrorData(code=-32602, message="Unknown stage resource"))
            payload = stage_payload
            ttl_ms = 600000
        elif uri == KNOWLEDGE_INDEX:
            payload = service.knowledge.index()
            ttl_ms = 600000
        elif parsed.scheme == "qat" and parsed.netloc == "knowledge":
            entry = service.knowledge.entries.get(unquote(parsed.path.removeprefix("/")))
            if entry is None or parsed.query or parsed.fragment:
                raise MCPError(types.ErrorData(code=-32602, message="Unknown knowledge resource"))
            payload = entry.body
            mime_type = "text/markdown"
            ttl_ms = 600000
        elif parsed.scheme == "qat" and parsed.netloc == "flow":
            try:
                payload = await anyio.to_thread.run_sync(
                    environment_fingerprint_request()(file_hash_request()(service.flow.status)),
                    parsed.path.strip("/"),
                )
            except DomainError as error:
                raise MCPError(types.ErrorData(code=-32602, message=str(error))) from error
            if service.read_only:
                payload["allowed_actions"] = []
            ttl_ms = 0
        elif parsed.scheme == "qat" and parsed.netloc == "jobs":
            try:
                payload = await anyio.to_thread.run_sync(
                    service.job_status, parsed.path.strip("/")
                )
            except DomainError as error:
                raise MCPError(types.ErrorData(code=-32602, message=str(error))) from error
            ttl_ms = 0
        elif parsed.scheme == "qat" and parsed.netloc == "artifacts":
            try:
                payload = await anyio.to_thread.run_sync(
                    service.get_artifact, parsed.path.strip("/")
                )
            except DomainError as error:
                raise MCPError(types.ErrorData(code=-32602, message=str(error))) from error
            ttl_ms = 0
        elif parsed.scheme == "qat" and parsed.netloc == "reports":
            parts = [part for part in parsed.path.strip("/").split("/") if part]
            if len(parts) != 2:
                raise MCPError(types.ErrorData(code=-32602, message="Invalid report resource URI"))
            try:
                payload = await anyio.to_thread.run_sync(service.get_report, parts[0], parts[1])
            except DomainError as error:
                raise MCPError(types.ErrorData(code=-32602, message=str(error))) from error
            ttl_ms = 0
        else:
            raise MCPError(types.ErrorData(code=-32602, message="Unknown resource"))
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=uri,
                    text=payload
                    if mime_type == "text/markdown"
                    else json.dumps(payload, ensure_ascii=False),
                    mime_type=mime_type,
                )
            ],
            ttl_ms=ttl_ms,
            cache_scope="private",
        )

    prompts_spec: dict[str, tuple[str, tuple[tuple[str, bool], ...], Callable[[dict[str, str]], str]]] = {
        "qat-start": (
            "Start AXERA QAT from S1: bootstrap workspace, verify env, dataset path, toolchain and entrypoints.",
            (("project", False), ("model", False), ("data", False)),
            lambda a: (
                f"Start AXERA QAT (project={a.get('project', service.project.id)}, "
                f"model={a.get('model', service.project.model['id'])}, data={a.get('data', 'configured')}).\n"
                "1. Call qat_flow_start to create an isolated workspace and receive workspace_id + initial FlowContext.\n"
                "2. Run S1 checkpoints via qat_checkpoint_run (s1.workspace, s1.env_probe, s1.env_deps, s1.env, "
                "s1.dataset_path, s1.toolchain, s1.convert_toolchain, s1.entrypoints).\n"
                "3. If entrypoints are missing, call qat_entrypoint_scaffold and re-run s1.entrypoints.\n"
                "4. Call qat_flow_advance to verify S1 Gate and enter S2."
            ),
        ),
        "qat-s2-validate": (
            "Run S2 dataset validation, FP32 baseline, QatScope freeze, and model surgery checks.",
            (("workspace_id", True), ("finding_ids", False)),
            lambda a: (
                f"Validate S2 baseline for workspace {a['workspace_id']} (findings={a.get('finding_ids', 'none')}).\n"
                "1. Run s2.handoff_in, s2.dataset, and s2.model_structure via qat_checkpoint_run.\n"
                "2. Run qat_eval(mode='float') and register s2.baseline.\n"
                "3. If model_forward/network_structure edits are needed, use qat_patch_import (prepare/preview/import) "
                "and verify s2.weight_load, s2.model_structure, s2.equivalence.\n"
                "4. Freeze s2.qat_scope, optionally run qat_export(purpose='float_precheck', opset=21), then qat_flow_advance."
            ),
        ),
        "qat-s3-ptq": (
            "Run S3 PT2E graph alignment, quant config freeze, and mandatory PTQ baseline.",
            (("workspace_id", True), ("quant_config", False)),
            lambda a: (
                f"Run S3 PT2E & PTQ for workspace {a['workspace_id']} (quant_config={a.get('quant_config', 'resolved')}).\n"
                "1. Check s3.handoff_in, s3.readiness_torch, s3.structure_preflight, s3.graph_import, s3.graph_alignment.\n"
                "2. For framework_runtime/config(pt2e_quantizer|runtime) fixes use qat_patch_import; "
                "for QAT.axera fixes use qat_axera_toolchain_patch.\n"
                "3. Freeze s3.quant_config and run mandatory s3.ptq_baseline, then qat_flow_advance."
            ),
        ),
        "qat-s4-structure": (
            "Run S4 QuantONNX structure precheck, smoke training, recheck, and Pulsar2 preflight.",
            (("workspace_id", True), ("quant_config", False)),
            lambda a: (
                f"Run S4 structure & smoke for workspace {a['workspace_id']} (quant_config={a.get('quant_config', 'S3 frozen')}).\n"
                "1. Check s4.handoff_in, call qat_export(purpose='precheck') and register s4.structure.\n"
                "2. Run qat_train(purpose='smoke'), register s4.smoke and s4.structure_recheck.\n"
                "3. Call qat_convert(purpose='preflight'), register s4.pulsar2_compile, then qat_flow_advance."
            ),
        ),
        "qat-s5-train": (
            "Run S5 formal QAT training, best checkpoint selection, and QAT evaluation.",
            (("workspace_id", True), ("profile", False)),
            lambda a: (
                f"Run S5 formal QAT for workspace {a['workspace_id']} (profile={a.get('profile', 'default')}).\n"
                "1. Verify s5.handoff_in and review s5.train_advice.\n"
                "2. Call qat_train(purpose='formal'), register s5.train_complete, s5.best_selection, s5.best_checkpoint.\n"
                "3. Call qat_eval(mode='qat'), register s5.qat_eval, then qat_flow_advance (or qat_flow_diagnose on failure)."
            ),
        ),
        "qat-s6-deliver": (
            "Run S6 final QuantONNX export, convert eval, structure check, Pulsar2 config, and AXModel conversion.",
            (("workspace_id", True), ("onnx", False)),
            lambda a: (
                f"Deliver S6 AXModel for workspace {a['workspace_id']} (onnx={a.get('onnx', 'final_export')}).\n"
                "1. Check s6.handoff_in, call qat_export(purpose='final') and register s6.final_export.\n"
                "2. Verify s6.output_contract, qat_eval(mode='convert') -> s6.convert_metrics, and s6.structure.\n"
                "3. Call qat_export(purpose='pulsar2_config') -> s6.pulsar2_config, then qat_convert(purpose='convert') -> s6.convert_axmodel, and qat_flow_advance."
            ),
        ),
        "qat-error-analysis": (
            "Diagnose QAT accuracy gaps with three-stage decomposition, boundary/range audit, and cost-aware ablation.",
            (("workspace_id", True), ("checkpoint", False)),
            lambda a: (
                f"Run structured QAT error analysis for workspace {a['workspace_id']} "
                f"(checkpoint={a.get('checkpoint', 's5.best_checkpoint')}).\n"
                "1. Inspect s5.qat_eval, s3.ptq_baseline, and s2.baseline via qat_checkpoint_results.\n"
                "2. Call qat_error_profile with modes=['three_stage', 'local_vs_propagated', "
                "'activation_range', 'boundary_audit', 'ablation'] and optional group_ablation_targets / qparam_sources "
                "(ensuring FP32 reference model isolation and host CPU/CUDA split checks).\n"
                "3. Review profile_summary (three_stage_decomposition, outlier_clip_candidates, "
                "scale_floor_hits, qparam_source_summary, boundary_audit_summary, cost_aware_recommendations).\n"
                "4. Apply targeted fixes (observer/LSQ schedule, quantile clipping, symmetric zero_point, "
                "boundary 16-bit coverage, or bit-width budget reallocation) and re-run affected S3/S4/S5 checkpoints."
            ),
        ),
        "qat-debug-job": (
            "Inspect a failed or running QAT job via status, bounded logs, and findings.",
            (("job_id", True),),
            lambda a: (
                f"Debug job {a['job_id']}.\n"
                "1. Call qat_job_status(job_id) to check exit_code, status, and bound artifacts.\n"
                "2. Call qat_job_logs(job_id, offset=0) in pages to read stdout/stderr without flooding context.\n"
                "3. Check qat_checkpoint_results and qat_findings for the workspace, then consult qat_knowledge_search."
            ),
        ),
        "qat-handoff": (
            "Summarize current delivery status, artifacts, patches, and open findings for handoff.",
            (("workspace_id", True),),
            lambda a: (
                f"Prepare handoff summary for workspace {a['workspace_id']}.\n"
                "1. Call qat_flow_status, qat_list_artifacts, qat_list_reports, and qat_findings.\n"
                "2. Summarize current_stage, delivery_status, bound AXModel/ONNX SHA-256, applied patches, and any open/waived items."
            ),
        ),
    }

    async def list_prompts(_ctx, _params):
        return types.ListPromptsResult(
            prompts=[
                types.Prompt(
                    name=name,
                    description=desc,
                    arguments=[
                        types.PromptArgument(name=arg_name, required=req)
                        for arg_name, req in args_spec
                    ],
                )
                for name, (desc, args_spec, _) in prompts_spec.items()
            ]
        )

    async def get_prompt(_ctx, params):
        entry = prompts_spec.get(params.name)
        if entry is None:
            raise MCPError(types.ErrorData(code=-32602, message=f"Unknown prompt: {params.name}"))
        desc, args_spec, builder = entry
        provided = dict(params.arguments or {})
        missing = [arg_name for arg_name, req in args_spec if req and not provided.get(arg_name)]
        if missing:
            raise MCPError(
                types.ErrorData(code=-32602, message=f"Missing required arguments: {', '.join(missing)}")
            )
        return types.GetPromptResult(
            description=desc,
            messages=[
                types.PromptMessage(
                    role="user",
                    content=types.TextContent(type="text", text=builder(provided)),
                )
            ],
        )

    server = Server(
        "mcp-axera",
        version=SERVER_VERSION,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_resources=list_resources,
        on_list_resource_templates=list_resource_templates,
        on_read_resource=read_resource,
        on_list_prompts=list_prompts,
        on_get_prompt=get_prompt,
    )

    async def discover(ctx, _params):
        return types.DiscoverResult(
            supported_versions=[PROTOCOL_VERSION],
            capabilities=server.get_capabilities(protocol_version=ctx.protocol_version),
            ttl_ms=600000,
            cache_scope="private",
            meta={
                DISCOVERY_META: {
                    "bootstrap": {
                        "tool": "qat_flow_start",
                        "required_before": "qat_flow_advance",
                        "alternatives": ["qat_workspace_create"],
                    },
                    "practice": {
                        "id": service.practice.id,
                        "version": service.practice.version,
                        "entry_stage": service.practice.stages[0].id,
                        "final_stages": [service.practice.stages[-1].id],
                        "resource_uri": practice_uri,
                    },
                    "workflow": service.practice.blueprint(),
                    "run_scope": "one project, one model, one MCP run",
                    "knowledge_index": KNOWLEDGE_INDEX,
                },
            },
        )

    server.add_request_handler("server/discover", types.RequestParams, discover)
    return server


async def run_stdio(service: Service) -> None:
    server = create_server(service)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    if sys.argv[1:3] == ["knowledge", "lint"]:
        parser = argparse.ArgumentParser(prog="mcp-axera knowledge lint")
        parser.add_argument("--project", type=Path, help="Also validate a trusted project pack")
        args = parser.parse_args(sys.argv[3:])
        try:
            default = Practice.load(PACKAGE_PRACTICE, RUNNERS)
            project = Project.load(args.project) if args.project else None
            practice = (
                Practice.load(project.practice, RUNNERS)
                if project and project.practice
                else default
            )
            catalog = KnowledgeCatalog.load(
                PACKAGE_PRACTICE.parent / "knowledge",
                default,
                project.knowledge if project else None,
                practice,
            )
        except DomainError as error:
            parser.exit(2, f"{error.code}: {error} {error.details.get('reason', '')}\n")
        print(
            json.dumps(catalog.index() | {"warnings": catalog.lint_warnings()}, ensure_ascii=False)
        )
        return
    parser = argparse.ArgumentParser(prog="mcp-axera")
    parser.add_argument("--project", type=Path, required=True, help="Trusted project TOML file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    if version.LATEST_MODERN_VERSION != PROTOCOL_VERSION:
        parser.exit(2, "Pinned MCP SDK does not match the configured protocol version\n")
    try:
        service = Service(Project.load(args.project))
    except DomainError as error:
        parser.exit(2, f"{error.code}: {error}\n")
    anyio.run(run_stdio, service)


if __name__ == "__main__":
    main()
