from __future__ import annotations

import hashlib
import json
import select
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from qat_mcp.adapters import axera, axera_runtime, axera_vendor
from qat_mcp.core.config import Project
from qat_mcp.core.jobs import CommandPlan
from qat_mcp.core.store import (
    MISSING_INPUT_FINGERPRINT,
    DomainError,
    file_hash,
    file_hash_request,
    hash_value,
)
from qat_mcp.core.workspace import WorkspaceManager
from qat_mcp.service import PACKAGE_PRACTICE, Service

META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
}


def sign_preview(key, preview, payload):
    payload.write_bytes(preview["signing_payload"].encode())
    subprocess.run(
        ["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", "qat-mcp-route", str(payload)],
        check=True,
        capture_output=True,
    )
    return {
        "confirm": True,
        "signer": "operator",
        "signer_token": payload.with_suffix(".sig").read_text(),
        "expires_at": preview["proposal"]["expires_at"],
        "based_on_seq": preview["proposal"]["based_on_seq"],
    }


@pytest.fixture
def trusted_operator(project_file):
    key = project_file.parent / "operator"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    key.with_name("allowed_signers").write_text("operator " + key.with_suffix(".pub").read_text())
    project_file.write_text(
        project_file.read_text().replace(
            "[model]", 'route_allowed_signers = "allowed_signers"\n[model]'
        )
    )
    return key


@pytest.fixture
def project_file(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    (source / "work.py").write_text(
        "import json, pathlib, sys, time\n"
        "root = pathlib.Path(sys.argv[1])\n"
        "for attempt in range(400):\n"
        "    if (root / 'release').exists():\n"
        "        break\n"
        "    time.sleep(0.025)\n"
        "else:\n"
        "    sys.exit(2)\n"
        "print('worker complete')\n"
        "pathlib.Path('artifact.txt').write_text('worker output')\n"
        "(root / 'check.json').write_text(json.dumps({"
        "'passed': True, 'data': {'rows': 1}, 'artifacts': ['artifact.txt']}))\n"
    )
    (tmp_path / "practice.yaml").write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: first\n    name: Preparation\n    checkpoints:\n"
        "      prepare.workspace: {runner: workspace, required: true}\n"
        "  - id: second\n    name: Execution\n    checkpoints:\n"
        "      finish.handoff: {runner: handoff, required: true}\n"
        "      finish.operation: {operation: fixture, required: true, after: [finish.handoff]}\n"
    )
    project = tmp_path / "project.toml"
    project.write_text(
        "[project]\nid = 'fixture'\nroot = 'source'\nstate_dir = 'state'\n"
        f"python = '{sys.executable}'\npractice = 'practice.yaml'\n"
        "[model]\nid = 'fixture'\n[profile]\nid = 'fixture'\n"
        "[entrypoints]\nwork = 'work.py'\n"
        "[operations.fixture]\nentrypoint = 'work'\nargs = ['{job_dir}']\n"
    )
    return project


def test_workspace_defaults_to_a_sibling_of_source(project_file):
    project_file.write_text(project_file.read_text().replace("state_dir = 'state'\n", ""))
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()
    folder = Path(workspace["path"]).parent
    assert folder.parent == project_file.parent / "source-qat" / "workspaces"
    assert (folder / "flow" / "events.jsonl").is_file()
    check = service.checkpoint_run(workspace["workspace_id"], "prepare.workspace")
    evidence = folder / "attempts" / check["attempt_id"] / "evidence" / f"{check['check_id']}.json"
    assert evidence.is_file()
    assert not (service.project.root / "workspaces").exists()
    project_file.write_text(
        project_file.read_text().replace(
            "root = 'source'", "root = 'source'\nstate_dir = 'source/tmp/source-qat'"
        )
    )
    with pytest.raises(DomainError, match="Invalid project configuration"):
        Project.load(project_file)


@pytest.mark.parametrize("finding_code", ["project_fixture_finding", "adapter_fixture_finding"])
def test_checkpoint_validates_finding_codes(project_file, finding_code):
    root = project_file.parent
    practice = root / "practice.yaml"
    practice.write_text(
        practice.read_text().replace(
            "operation: fixture, required: true",
            "operation: fixture, required: true, artifact_outputs: [pulsar2_config]",
        )
    )
    (root / "source/work.py").write_text(
        "import json, pathlib, sys\n"
        f"result = {{'passed': True, 'data': {{'findings': [{finding_code!r}]}}}}\n"
        "(pathlib.Path(sys.argv[1]) / 'check.json').write_text(json.dumps(result))\n"
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]
    service.checkpoint_run(workspace, "prepare.workspace")
    assert service.advance(workspace)["status"] == "passed"
    service.checkpoint_run(workspace, "finish.handoff")
    job_id = service.checkpoint_run(workspace, "finish.operation")["job_id"]
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    if finding_code == "project_fixture_finding":
        preview = service.checkpoint_run(workspace, "finish.operation", job_id, record=False)
        rejected = service.checkpoint_run(workspace, "finish.operation", job_id)
        assert preview["data"] == rejected["data"]
        assert rejected["status"] == "error"
        assert rejected["data"]["evidence"]["reason"] == "unregistered_finding_code"
        assert "findings" not in rejected["data"]
        assert service.flow.status(workspace)["checks"]["finish.operation"] == rejected
        assert len(rejected["evidence_refs"]) == 2
        assert service.advance(workspace)["status"] == "blocked"

        (root / "finding-codes.yaml").write_text(
            "schema_version: 1\ncodes: [{code: project_fixture_finding}]\n"
        )
        service = Service(Project.load(project_file))
    recorded = service.checkpoint_run(workspace, "finish.operation", job_id)
    assert recorded["status"] == "fail"
    project_finding, output_finding = recorded["data"]["findings"]
    assert project_finding == finding_code
    assert output_finding["code"] == "artifact_output_invalid"


@pytest.mark.parametrize("modifies_source", [False, True])
def test_workspace_cwd_reports_source_changes_when_job_ends(project_file, modifies_source):
    project_file.write_text(project_file.read_text() + '\ncwd = "workspace"\n')
    root = project_file.parent / "source"
    (root / "settings.py").write_text("enabled = False\n")
    (root / "obsolete.py").write_text("old = True\n")
    (root / "work.py").write_text(
        "import pathlib, sys\n"
        + (
            "pathlib.Path('settings.py').write_text('enabled = True\\n')\n"
            "pathlib.Path('obsolete.py').unlink()\n"
            "pathlib.Path('added.py').touch()\n"
            if modifies_source
            else ""
        )
        + "(pathlib.Path(sys.argv[1]) / 'check.json').write_text('{\"passed\": true}')\n"
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]
    service.checkpoint_run(workspace, "prepare.workspace")
    assert service.advance(workspace)["status"] == "passed"
    service.checkpoint_run(workspace, "finish.handoff")
    job_id = service.checkpoint_run(workspace, "finish.operation")["job_id"]
    job = wait_for_job(service, job_id)
    log = service.jobs.log_tail(job_id)
    if modifies_source:
        assert job["status"] == "failed"
        assert job["exit_code"] == 2
        assert "workspace_modified_outside_mcp" in log
        assert all(f'"{name}"' in log for name in ("added.py", "obsolete.py", "settings.py"))
        with pytest.raises(DomainError) as rejected:
            service.checkpoint_run(workspace, "finish.operation", job_id)
        assert rejected.value.code == "workspace_modified_outside_mcp"
        assert (root / "settings.py").read_text() == "enabled = False\n"
        assert (root / "obsolete.py").is_file()
    else:
        assert job["status"] == "succeeded"
        assert "workspace_modified_outside_mcp" not in log
        assert service.checkpoint_run(workspace, "finish.operation", job_id)["status"] == "pass"


def test_uv_defaults_use_workspace_environment(project_file):
    project_file.write_text(project_file.read_text().replace(f"python = '{sys.executable}'\n", ""))
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()
    identifier = workspace["workspace_id"]
    pkg = Path(workspace["path"])
    qat_python = pkg.parent / "envs" / "qat" / "bin" / "python"
    axera_python = pkg.parent / "envs" / "axera" / "bin" / "python"
    assert service.project.python_for(pkg) == qat_python
    assert service.adapter.axnn_python(pkg) == axera_python
    assert service.adapter.pulsar2_path(pkg) == axera_python.with_name("pulsar2")
    service.checkpoint_run(identifier, "prepare.workspace")
    service.advance(identifier)
    service.checkpoint_run(identifier, "finish.handoff")
    with pytest.raises(DomainError, match="Project Python is unavailable"):
        service.checkpoint_run(identifier, "finish.operation")
    qat_python.parent.mkdir(parents=True)
    qat_python.symlink_to(sys.executable)
    job_id = service.checkpoint_run(identifier, "finish.operation")["job_id"]
    folder = service.jobs.folder(job_id)
    assert json.loads((folder / "job.json").read_text())["plan"]["argv"][0] == str(qat_python)
    (folder / "release").touch()
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    assert service.checkpoint_run(identifier, "finish.operation", job_id=job_id)["status"] == "pass"


def test_conda_uses_configured_prefixes(project_file):
    conda_dir = project_file.parent / "conda" / "envs"
    training = conda_dir / "training" / "bin" / "python"
    compiler = conda_dir / "compiler" / "bin" / "python"
    for path in (training, compiler):
        path.parent.mkdir(parents=True)
        path.symlink_to(sys.executable)
    project_file.write_text(
        project_file.read_text().replace(f"python = '{sys.executable}'", f"python = '{training}'")
        + f"\n[toolchain.axnn]\npython = '{compiler}'\n"
    )
    service = Service(Project.load(project_file))
    pkg = Path(service.workspace_create()["path"])
    assert service.project.python_for(pkg) == training
    assert service.adapter.axnn_python(pkg) == compiler
    assert service.adapter.pulsar2_path(pkg) == compiler.with_name("pulsar2")


def test_pulsar2_launcher_pin_survives_uv_prefix_changes(project_file, tmp_path, monkeypatch):
    body = b"# -*- coding: utf-8 -*-\nfrom axnn.pulsar2_entry import pulsar2\n"
    checksum = hashlib.sha256(body).hexdigest()
    project_file.write_text(
        project_file.read_text()
        + f'\n[toolchain.pulsar2]\nversion = "9.0"\nlauncher_sha256 = "{checksum}"\n'
    )
    service = Service(Project.load(project_file))

    def version(argv, cwd):
        output = "Version: 9.0\n" if argv[-1] == "version" else "9.0\n"
        return subprocess.CompletedProcess(argv, 0, stdout=output)

    monkeypatch.setattr(axera, "command", version)
    full_hashes = set()
    for workspace in (tmp_path / "first" / "pkg", tmp_path / "second with spaces" / "pkg"):
        workspace.mkdir(parents=True)
        launcher = service.adapter.pulsar2_path(workspace)
        interpreter = service.adapter.axnn_python(workspace)
        launcher.parent.mkdir(parents=True)
        header = f"#!{interpreter}\n"
        if " " in interpreter.as_posix():
            header = "#!/bin/sh\n" + f"'''exec' '{interpreter}' \"$0\" \"$@\"\n' '''\n"
        launcher.write_bytes(header.encode() + body)
        launcher.chmod(0o700)
        full_hashes.add(hashlib.sha256(launcher.read_bytes()).hexdigest())
        passed, report = service.adapter.conversion_toolchain(workspace)
        assert passed and report["pulsar2_pin_mode"] == "launcher_sha256"
    assert len(full_hashes) == 2
    launcher.write_bytes(b"#!/usr/bin/python\n" + body)
    assert not service.adapter.conversion_toolchain(workspace)[0]
    launcher.write_bytes(header.encode() + body + b"# modified\n")
    assert not service.adapter.conversion_toolchain(workspace)[0]
    legacy_config = service.project.toolchain["pulsar2"]
    legacy_config["path"] = str(launcher)
    assert not service.adapter.conversion_toolchain(workspace)[0]
    legacy_config["sha256"] = hashlib.sha256(launcher.read_bytes()).hexdigest()
    assert service.adapter.conversion_toolchain(workspace)[1]["pulsar2_pin_mode"] == "sha256"


@pytest.mark.parametrize("status", ["up_to_date", "different", "unavailable"])
def test_s1_verifies_bundled_toolchain_and_checks_spec_upstream(project_file, monkeypatch, status):
    manifest = axera_vendor.bundle("AXERA_QUANT_SPEC")[1]
    head = {"up_to_date": manifest["revision"], "different": "f" * 40, "unavailable": None}[status]
    queries = []

    def remote(argv, cwd, *, timeout):
        queries.append(argv)
        assert cwd.is_dir() and timeout == 5
        if head is None:
            return None
        return subprocess.CompletedProcess(argv, 0, stdout=f"{head}\tHEAD\n")

    monkeypatch.setattr(axera_vendor, "command", remote)
    practice = project_file.parent / "practice.yaml"
    practice.write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: s1_env_setup\n    name: Setup\n    checkpoints:\n"
        "      s1.toolchain: {runner: toolchain, required: true}\n"
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]
    result = service.checkpoint_run(workspace, "s1.toolchain")
    assert result["status"] == "pass"
    evidence = result["data"]
    assert evidence["qat_axera"]["pinned"]
    assert len(evidence["qat_axera"]["revision"]) == 40
    assert evidence["axera_quant_spec_upstream"] == {
        "bundled_revision": manifest["revision"],
        "github_head": head,
        "status": status,
    }
    assert len(queries) == 1
    assert queries[0][-3:] == ["ls-remote", manifest["upstream"] + ".git", "HEAD"]
    assert Path(service.adapter.quant_spec()["path"]).is_file()
    assert (Path(service.adapter.qat_axera()["root"]) / "utils" / "ax_quantizer.py").is_file()


class Client:
    def __init__(self, project: Path) -> None:
        self.seq = 0
        self.process = subprocess.Popen(
            [sys.executable, "-m", "qat_mcp.server", "--project", str(project)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

    def send(self, method: str, **params):
        self.seq += 1
        rpc = {
            "jsonrpc": "2.0",
            "id": self.seq,
            "method": method,
            "params": {"_meta": META, **params},
        }
        self.process.stdin.write(json.dumps(rpc).encode() + b"\n")
        ready, _, _ = select.select([self.process.stdout], [], [], 10)
        assert ready, f"Timed out calling {method}"
        raw = self.process.stdout.readline()
        assert raw, self.process.stderr.read().decode()
        reply = json.loads(raw)
        assert reply["id"] == self.seq and "error" not in reply, reply
        return reply["result"]

    def tool(self, name: str, **args):
        return self.send("tools/call", name=name, arguments=args)["structuredContent"]

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=10)
        for stream in (self.process.stdout, self.process.stderr):
            stream.close()


def test_discover_publishes_named_subflows(project_file):
    project_file.write_text(project_file.read_text().replace("practice = 'practice.yaml'\n", ""))
    client = Client(project_file)
    try:
        discovery = client.send("server/discover")["_meta"]["io.github.qat-mcp/discovery"]
        workflow = discovery["workflow"]
        s1 = workflow["stages"][0]
        grouped = {subflow["id"]: subflow["steps"] for subflow in s1["subflows"]}
        assert list(grouped) == [
            "s1.workspace_init",
            "s1.env_check",
            "s1.dataset_path_check",
            "s1.toolchain_check",
            "s1.entrypoint_check",
            "s1.failure_analysis",
            "s1.handoff_out",
        ]
        assert [step.get("checkpoint") for step in grouped["s1.env_check"]] == [
            "s1.env_probe",
            "s1.env_deps",
            None,
            "s1.env",
        ]
        assert grouped["s1.env_check"][2]["action"] == "install_dependencies"
        assert grouped["s1.handoff_out"] == [{"tool": "qat_flow_advance"}]
        assert "s1.env_deps" not in s1["gate"]["required"]
        s2 = workflow["stages"][1]
        s2_grouped = {subflow["id"]: subflow["steps"] for subflow in s2["subflows"]}
        assert list(s2_grouped) == [
            "s2.handoff_in",
            "s2.dataset_check",
            "s2.model_inspect",
            "s2.baseline_eval",
            "s2.knowledge_scope",
            "s2.qat_scope_plan",
            "s2.model_surgery",
            "s2.qat_scope_freeze",
            "s2.patch_baseline",
            "s2.float_onnx_precheck",
            "s2.failure_analysis",
            "s2.handoff_out",
        ]
        assert s2_grouped["s2.baseline_eval"][0]["arguments"] == {"mode": "float"}
        s2_checks = {check["id"]: check for check in s2["checkpoints"]}
        assert s2_checks["s2.knowledge_route"]["after"] == ["s2.baseline"]
        assert s2_checks["s2.knowledge_route"]["auto_run"]
        assert s2_checks["s2.qat_scope_plan"]["after"] == ["s2.knowledge_route"]
        assert s2_checks["s2.qat_scope_plan"]["auto_run"]
        for subflow, checkpoint in (
            ("s2.knowledge_scope", "s2.knowledge_route"),
            ("s2.qat_scope_plan", "s2.qat_scope_plan"),
        ):
            (step,) = s2_grouped[subflow]
            assert step["checkpoint"] == checkpoint
            assert step["auto_run"]
        assert s2_grouped["s2.float_onnx_precheck"][0]["arguments"] == {
            "purpose": "float_precheck",
            "opset": 21,
        }
        assert s2["gate"]["required_when"][0]["skip_on_error"]
        s3 = workflow["stages"][2]
        s3_grouped = {subflow["id"]: subflow["steps"] for subflow in s3["subflows"]}
        assert list(s3_grouped) == [
            "s3.handoff_check",
            "s3.knowledge_entry",
            "s3.inspect",
            "s3.knowledge_route",
            "s3.toolchain_patch",
            "s3.toolchain_revalidate",
            "s3.quant_domain_profile",
            "s3.quant_ptq",
            "s3.handoff_out",
        ]
        assert [step["checkpoint"] for step in s3_grouped["s3.inspect"]] == [
            "s3.readiness_torch",
            "s3.structure_preflight",
            "s3.graph_import",
            "s3.graph_alignment",
        ]
        assert s3_grouped["s3.knowledge_route"][0]["when"] == (
            "s3_inspection_quant_config_or_ptq_failed_or_has_findings"
        )
        config_steps = [
            step["arguments"]
            for step in s3_grouped["s3.knowledge_route"]
            if step.get("arguments", {}).get("scope") == "config"
        ]
        assert config_steps == [
            {"action": action, "scope": "config", "config_scope": scope}
            for scope in ("pt2e_quantizer", "runtime")
            for action in ("prepare", "preview", "import")
        ]
        tool = next(
            item
            for item in client.send("tools/list")["tools"]
            if item["name"] == "qat_patch_import"
        )
        assert tool["inputSchema"]["properties"]["config_scope"]["enum"] == [
            "pt2e_quantizer",
            "runtime",
            "export_convert",
        ]
        invalid_config = client.tool(
            "qat_patch_import",
            workspace_id="unused",
            action="prepare",
            scope="config",
            config_scope="pt2e_quantizr",
        )
        assert invalid_config["error"]["code"] == "invalid_argument"
        assert [step["checkpoint"] for step in s3_grouped["s3.quant_ptq"]] == [
            "s3.quant_config",
            "s3.ptq_baseline",
        ]
        assert s3_grouped["s3.handoff_out"] == [{"tool": "qat_flow_advance"}]
        s4 = workflow["stages"][3]
        s4_grouped = {subflow["id"]: subflow["steps"] for subflow in s4["subflows"]}
        assert list(s4_grouped) == [
            "s4.handoff_in",
            "s4.knowledge_entry",
            "s4.deferred_findings",
            "s4.export_precheck",
            "s4.readiness",
            "s4.knowledge_route",
            "s4.smoke",
            "s4.recheck",
            "s4.pulsar2_preflight",
            "s4.handoff_out",
        ]
        assert s4_grouped["s4.knowledge_entry"][0]["auto_run"]
        assert s4_grouped["s4.deferred_findings"][0]["auto_run"]
        assert s4_grouped["s4.handoff_out"] == [{"tool": "qat_flow_advance"}]
        s6 = workflow["stages"][5]
        s6_grouped = {subflow["id"]: subflow["steps"] for subflow in s6["subflows"]}
        assert list(s6_grouped) == [
            "s6.handoff_in",
            "s6.knowledge_entry",
            "s6.export",
            "s6.final_checks",
            "s6.compile",
            "s6.knowledge_route",
            "s6.handoff_out",
        ]
        assert s6_grouped["s6.knowledge_entry"][0]["auto_run"]
        assert s6_grouped["s6.knowledge_route"][0]["when"] == "s6_check_failed_or_has_findings"
        assert not {"s6.knowledge_entry", "s6.knowledge_route"} & set(s6["gate"]["required"])
        assert s3_grouped["s3.knowledge_entry"][0]["auto_run"]
        assert all(
            step["tool"] == "qat_axera_toolchain_patch" for step in s3_grouped["s3.toolchain_patch"]
        )
        assert [step["checkpoint"] for step in s3_grouped["s3.toolchain_revalidate"]] == [
            "s3.graph_import",
            "s3.graph_alignment",
        ]
        fallback_subflows = [
            "s1.failure_analysis",
            "s2.failure_analysis",
            "s3.knowledge_route",
            "s4.knowledge_route",
            "s5.diagnose",
            "s6.knowledge_route",
            "s7.diagnose",
        ]
        for stage, expected_subflow in zip(workflow["stages"], fallback_subflows, strict=True):
            ((subflow_id, fallback),) = [
                (subflow["id"], step)
                for subflow in stage["subflows"]
                for step in subflow["steps"]
                if step.get("action") == "analyze_failure"
            ]
            assert subflow_id == expected_subflow
            assert fallback["when"] == "failure_knowledge_insufficient"
            assert {"tool", "checkpoint", "auto_run"}.isdisjoint(fallback)
            assert "qat_flow_history" in fallback["description"]
            assert "source_check_id and attempt_id" in fallback["description"]
            assert "payload.needs_agent_analysis" in fallback["description"]
            assert subflow_id not in stage["gate"]["required"]
        for index, prefix in [(4, "s5"), (6, "s7")]:
            subflow = next(
                group
                for group in workflow["stages"][index]["subflows"]
                if group["id"] == f"{prefix}.diagnose"
            )
            _, optional, register = subflow["steps"]
            assert optional["when"] == f"current_check_failed and capability('{prefix}.diagnose')"
            assert register["tool"] == "qat_flow_diagnose"
            assert register["when"] == "failure_diagnosis_ready"
            assert "failure_checkpoint" in register["description"]
            assert "diagnosis_id" in register["description"]
        resource = client.send("resources/read", uri=discovery["practice"]["resource_uri"])
        assert json.loads(resource["contents"][0]["text"]) == workflow

        workspace_id = client.tool("qat_workspace_create")["data"]["workspace_id"]
        ws = {"workspace_id": workspace_id}
        failed = client.tool("qat_checkpoint_run", checkpoint="s1.dataset_path", **ws)["data"]
        assert failed["status"] == "fail"
        flow = client.tool("qat_flow_status", **ws)["data"]
        route = client.tool("qat_flow_history", **ws)["data"][-1]
        assert route["kind"] == "knowledge_routed"
        assert route["payload"]["trigger"] == "check_failed"
        assert route["payload"]["source_check_id"] == failed["check_id"]
        assert route["payload"]["attempt_id"] == flow["attempt_id"] == failed["attempt_id"]
        assert route["payload"]["result"]["empty_reason"] == "no_match"
        assert route["payload"]["needs_agent_analysis"] is True
        assert "s1.dataset_path" in flow["gate"]["failed"]
    finally:
        client.close()


@pytest.mark.parametrize(
    ("exit_code", "finding", "environment_error"),
    [
        (1, None, False),
        (1, None, True),
        (0, None, False),
        (0, "missing_registration", False),
        (0, "agent_rope", False),
    ],
)
def test_float_onnx_export_error_is_recorded_and_skipped(
    project_file, exit_code, finding, environment_error
):
    source = project_file.parent / "source" / "export.py"
    if finding:
        behavior = (
            "pathlib.Path('check.json').write_text(json.dumps("
            f"{{'passed': True, 'data': {{'findings': ['adapter_valid', {finding!r}]}}}}))\n"
        )
    elif environment_error:
        behavior = "raise ModuleNotFoundError(\"No module named 'onnx'\")\n"
    else:
        behavior = f"sys.exit({exit_code})\n"
    source.write_text("import json, pathlib, sys\nassert sys.argv[1:] == ['21']\n" + behavior)
    project_file.write_text(
        project_file.read_text().replace(
            "work = 'work.py'", "work = 'work.py'\nexport = 'export.py'"
        )
        + '\n[operations."export.float_precheck"]\nentrypoint = "export"\nargs = ["{opset}"]\n'
    )
    practice = project_file.parent / "practice.yaml"
    practice.write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: s2_baseline_validation\n    name: Baseline\n    checkpoints:\n"
        "      s2.baseline: { runner: workspace, required: true }\n"
        "      s2.float_onnx:\n        operation: export.float_precheck\n        required: false\n"
        "        required_when_operation: true\n        skip_on_failure: true\n        skip_on_error: true\n"
        "  - id: s3_prepare_ptq\n    name: PTQ\n    checkpoints:\n"
        "      s3.handoff_in: { runner: handoff, required: true }\n"
    )
    client = Client(project_file)
    try:
        workspace_id = client.tool("qat_workspace_create")["data"]["workspace_id"]
        ws = {"workspace_id": workspace_id}
        assert client.tool("qat_checkpoint_run", checkpoint="s2.baseline", **ws)["ok"]
        assert client.tool("qat_flow_advance", **ws)["data"]["status"] == "blocked"
        assert (
            client.tool("qat_export", purpose="float_precheck", opset=22, **ws)["error"]["code"]
            == "invalid_argument"
        )
        job = client.tool("qat_export", purpose="float_precheck", opset=21, **ws)["data"]
        for _ in range(160):
            status = client.tool("qat_job_status", job_id=job["job_id"])["data"]
            if status["status"] in {"failed", "succeeded"}:
                break
            time.sleep(0.025)
        assert status["exit_code"] == exit_code
        recorded = client.tool(
            "qat_checkpoint_run", checkpoint="s2.float_onnx", job_id=job["job_id"], **ws
        )
        assert recorded["data"]["status"] == "error"
        assert recorded["data"]["data"]["status"] == (
            "failed" if exit_code else "result_parse_failed"
        )
        if finding:
            assert recorded["data"]["data"]["evidence"] == {
                "reason": "unregistered_finding_code",
                "finding_index": 1,
            }
            assert "findings" not in recorded["data"]["data"]
        routed = client.tool("qat_flow_history", **ws)["data"][-1]["payload"]
        assert routed["source_check_id"] == recorded["data"]["check_id"]
        assert routed["attempt_id"] == recorded["data"]["attempt_id"]
        assert routed["trigger"] == "check_failed"
        (reference,) = routed["result"]["knowledge_refs"]
        if exit_code and not environment_error:
            assert recorded["data"]["data"]["findings"] == [{"code": "s2_float_onnx_export_failed"}]
            assert reference["id"] == "stages.s2_baseline_validation.float_onnx_precheck"
            assert "finding_match:s2_float_onnx_export_failed" in reference["reasons"]
            assert routed["needs_agent_analysis"] is False
        else:
            if environment_error:
                assert recorded["data"]["data"]["findings"] == [
                    {"code": "s2_env_unavailable", "reason": "missing_module"}
                ]
            assert reference["id"] == "stages.s2_baseline_validation.entry"
            assert routed["needs_agent_analysis"] is True
        assert routed["result"]["empty_reason"] is None
        advanced = client.tool("qat_flow_advance", **ws)["data"]
        assert advanced["status"] == "passed"
        assert advanced["handoff"]["skipped"] == {"s2.float_onnx": "optional_preflight_error"}
        assert advanced["handoff"]["checks"][-1] == recorded["data"]
        assert (
            client.tool("qat_checkpoint_run", checkpoint="s3.handoff_in", **ws)["data"]["status"]
            == "pass"
        )
    finally:
        client.close()


@pytest.mark.parametrize("valid_scope", [True, False])
def test_s2_scope_plan_reports_profile_choices_without_affecting_gate(project_file, valid_scope):
    includes = '["features"]' if valid_scope else "1"
    settings = project_file.read_text().replace(
        "[entrypoints]",
        f"[profile.qat_scope]\ninclude_modules = {includes}\n"
        'forward_change = true\nrequired_recipe = "project_recipe"\n[entrypoints]',
    )
    project_file.write_text(settings)
    practice = project_file.parent / "practice.yaml"
    practice.write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: s2_baseline_validation\n    name: Baseline\n    checkpoints:\n"
        "      s2.baseline: { runner: workspace, required: true }\n"
        "      s2.knowledge_route: { runner: knowledge, required: false, after: [s2.baseline], auto_run: true }\n"
        "      s2.qat_scope_plan: { runner: qat_scope_plan, required: false, after: [s2.knowledge_route], auto_run: true }\n"
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]
    assert service.checkpoint_run(workspace, "s2.baseline")["status"] == "pass"
    flow = service.flow.status(workspace)
    plan = flow["checks"]["s2.qat_scope_plan"]
    if valid_scope:
        assert plan["status"] == "pass"
        assert plan["data"]["include_modules"] == ["features"]
        assert plan["data"]["forward_change"]
        assert plan["data"]["required_recipe"] == "project_recipe"
    else:
        assert plan["status"] == "error"
        assert plan["data"]["error"]["code"] == "invalid_argument"
    assert flow["gate"]["required"] == ["s2.baseline"]
    assert flow["gate"]["passed"]


@pytest.mark.parametrize(
    ("evidence", "source", "status"),
    [
        ({"graph_operators": ["onnx::RotaryEmbedding"]}, "", "detected"),
        ({}, "def forward(x, cos, sin):\n    return x * cos + rotate_half(x) * sin\n", "candidate"),
        ({"graph_operators": ["aten.conv2d.default"], "graph_complete": True}, "", "not_detected"),
        (
            {"modules": {"backbone": "ConvNet"}},
            "# apply_rotary_emb(q, k)\n",
            "insufficient_evidence",
        ),
    ],
)
def test_s2_default_structure_knowledge(project_file, evidence, source, status):
    # Exercise the generic adapter with the real S2 checkpoint IDs and a minimal S1.
    service = Service(Project.load(project_file))
    definition = service.knowledge.index()
    s2 = PACKAGE_PRACTICE.read_text().split("  - id: s2_baseline_validation", 1)[1]
    s2 = s2.split("  - id: s3_prepare_ptq", 1)[0]
    practice = project_file.parent / "practice.yaml"
    practice.write_text(
        practice.read_text().split("  - id: second", 1)[0] + "  - id: s2_baseline_validation" + s2
    )
    (service.project.root / "network.py").write_text(source)
    (service.project.root / "work.py").write_text(
        "import json, pathlib, sys\n"
        "operation = sys.argv[2]\n"
        "folder = pathlib.Path(sys.argv[1])\n"
        f"data = {evidence!r} if operation == 'structure' else {{}}\n"
        "if operation == 'native': data = {'top1': 0.95}\n"
        "if operation == 'patched': data = {'top1': 0.90}\n"
        "artifacts = []\n"
        "if operation == 'dataset':\n"
        "    (folder / 'splits.json').write_text(json.dumps({'train': ['t'], 'validation': ['v'], 'validation_protocol': 'fixture'}))\n"
        "    data['dataset_manifest'] = 'splits.json'\n"
        "    artifacts.append('splits.json')\n"
        "(folder / 'check.json').write_text(json.dumps({'passed': True, 'data': data, 'artifacts': artifacts}))\n"
    )
    project_file.write_text(
        project_file.read_text().split("[operations.fixture]", 1)[0]
        + "".join(
            f'[operations."{operation}"]\nentrypoint = "work"\nargs = ["{{job_dir}}", "{tag}"]\n'
            for operation, tag in (
                ("s2.model_structure", "structure"),
                ("s2.dataset", "dataset"),
                ("eval.float", "native"),
                ("s2.patch_baseline", "patched"),
            )
        )
    )
    client = Client(project_file)
    try:
        resource = client.send("resources/read", uri="qat://knowledge/index")
        assert json.loads(resource["contents"][0]["text"]) == definition
        resource = client.send("resources/read", uri="qat://knowledge/structure.rope")
        assert "strict load" in resource["contents"][0]["text"]
        ws = {"workspace_id": client.tool("qat_workspace_create")["data"]["workspace_id"]}
        client.tool("qat_checkpoint_run", checkpoint="prepare.workspace", **ws)
        entered = client.tool("qat_flow_advance", **ws)
        assert entered["flow"]["knowledge_refs"][0]["id"] == "stages.s2_baseline_validation.entry"

        def register(checkpoint, job_id=None):
            if job_id is None:
                job_id = client.tool("qat_checkpoint_run", checkpoint=checkpoint, **ws)["data"][
                    "job_id"
                ]
            for _ in range(100):
                if client.tool("qat_job_status", job_id=job_id)["data"]["status"] == "succeeded":
                    break
                time.sleep(0.03)
            result = client.tool("qat_checkpoint_run", checkpoint=checkpoint, job_id=job_id, **ws)
            assert result["data"]["status"] == "pass"
            return result

        model = register("s2.model_structure")
        assert "structure_checks" not in model["data"]["data"]
        assert "s2.knowledge_route" not in model["flow"]["checks"]
        assert {item["id"] for item in model["flow"]["knowledge_refs"]} == {
            "stages.s2_baseline_validation.entry"
        }
        for checkpoint in ("s2.knowledge_route", "s2.qat_scope_plan"):
            blocked = client.tool("qat_checkpoint_run", checkpoint=checkpoint, **ws)
            assert blocked["error"]["code"] == "entry_blocked"

        register("s2.dataset")
        native = client.tool("qat_eval", mode="float", **ws)["data"]["job_id"]
        recorded = register("s2.baseline", native)
        route = recorded["flow"]["checks"]["s2.knowledge_route"]
        assert route["check_bindings"] == {"s2.baseline": recorded["data"]["check_id"]}
        plan = recorded["flow"]["checks"]["s2.qat_scope_plan"]
        assert plan["check_bindings"] == {"s2.knowledge_route": route["check_id"]}
        assert plan["status"] == "pass"
        assert plan["data"]["mode"] == "full"
        assert plan["data"]["selected_from"] == "model_defaults"
        assert route["data"]["structure_checks"]["rope"]["status"] == status
        assert recorded["data"]["data"]["top1"] == 0.95
        assert "structure_checks" not in recorded["data"]["data"]
        refs = recorded["flow"]["knowledge_refs"]
        assert ("structure.rope" in [item["id"] for item in refs]) == (
            status in {"detected", "candidate"}
        )
        assert "s2.knowledge_route" not in recorded["flow"]["gate"]["required"]
        assert "s2.model_structure" not in recorded["flow"]["gate"]["missing"]
        events = client.tool("qat_flow_history", **ws)["data"]
        assert [(item["kind"], item["payload"]["checkpoint"]) for item in events[-4:]] == [
            ("checkpoint_finished", "s2.baseline"),
            ("checkpoint_finished", "s2.knowledge_route"),
            ("knowledge_routed", "s2.knowledge_route"),
            ("checkpoint_finished", "s2.qat_scope_plan"),
        ]
        preview = client.tool(
            "qat_checkpoint_run", checkpoint="s2.knowledge_route", record=False, **ws
        )
        assert [item["id"] for item in preview["data"]["data"]["knowledge_refs"]] == [
            item["id"] for item in refs
        ]
        search = client.tool("qat_knowledge_search", structure_tags=["rope"], model_tags=["other"])
        assert search["data"]["knowledge_refs"][0]["id"] == "structure.rope"
        assert search["data"]["knowledge_refs"][0]["reasons"] == ["structure_overlap:rope"]
        assert client.tool("qat_knowledge_search", top_k=21)["error"]["code"] == "invalid_argument"
        assert client.tool("qat_flow_history", **ws)["data"] == events
        if status == "detected":
            replanned = client.tool("qat_checkpoint_run", checkpoint="s2.qat_scope_plan", **ws)
            assert replanned["data"]["status"] == "pass"
            assert replanned["data"]["check_id"] != plan["check_id"]
            assert replanned["flow"]["checks"]["s2.knowledge_route"] == route
            assert replanned["flow"]["checks"]["s2.baseline"] == recorded["data"]
            plan = replanned["data"]
            patched = register("s2.patch_baseline")
            assert patched["data"]["data"]["top1"] == 0.90
            assert patched["flow"]["checks"]["s2.baseline"] == recorded["data"]
    finally:
        client.close()
    restarted = Service(Project.load(project_file))
    restored = restarted.flow.status(ws["workspace_id"])
    assert restored["knowledge_refs"] == refs
    assert restored["checks"]["s2.qat_scope_plan"] == plan


def test_s3_routes_failed_alignment_and_hands_ptq_to_s4(project_file):
    practice = project_file.parent / "practice.yaml"
    s3 = PACKAGE_PRACTICE.read_text().split("  - id: s3_prepare_ptq", 1)[1]
    s3 = s3.split("  - id: s4_structure_smoke", 1)[0]
    practice.write_text(
        practice.read_text().split("  - id: second", 1)[0]
        + "  - id: s3_prepare_ptq"
        + s3
        + "  - id: s4_structure_smoke\n    name: Smoke\n    checkpoints:\n"
        + "      s4.handoff_in: {runner: handoff, required: true}\n"
    )
    source = project_file.parent / "source"
    (source / "work.py").write_text(
        "import json, pathlib, sys\n"
        "folder, operation = pathlib.Path(sys.argv[1]), sys.argv[2]\n"
        "passed = True\n"
        "if operation in {'alignment', 'config', 'ptq'}:\n"
        "    intent = folder.parent / (operation + '_attempted')\n"
        "    passed = intent.exists()\n"
        "    intent.touch()\n"
        "data = {} if passed or operation != 'alignment' else {'findings': [{'code': 's3_bn_hyperparam_mismatch',"
        " 'scope': 'framework_runtime', 'repair_target': 'pt2e_graph'}]}\n"
        "artifacts = []\n"
        "if operation == 'config':\n"
        "    (folder / 'quant.json').write_text('{}')\n"
        "    artifacts = ['quant.json']\n"
        "if operation == 'ptq':\n"
        "    assert pathlib.Path(sys.argv[3]).read_text() == '{}'\n"
        "    data = {'verdict': 'acceptable', 'warm_start': False}\n"
        "(folder / 'check.json').write_text(json.dumps(dict(passed=passed, data=data, artifacts=artifacts)))\n"
    )
    project_file.write_text(
        project_file.read_text().split("[operations.fixture]", 1)[0]
        + "".join(
            f'[operations."s3.{name}"]\nentrypoint = "work"\n'
            + "args = "
            + json.dumps(["{job_dir}", task] + (["{quant_config}"] if task == "ptq" else []))
            + "\n"
            for name, task in (
                ("graph_import", "import"),
                ("graph_alignment", "alignment"),
                ("quant_config", "config"),
                ("ptq_baseline", "ptq"),
            )
        )
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]
    service.checkpoint_run(workspace, "prepare.workspace")
    assert service.advance(workspace)["status"] == "passed"
    assert (
        service.flow.status(workspace)["knowledge_refs"][0]["id"] == "stages.s3_prepare_ptq.entry"
    )
    service.checkpoint_run(workspace, "s3.handoff_in")
    entry = service.flow.status(workspace)["checks"]["s3.knowledge_entry"]
    assert entry["data"]["suggested_parameters"] == {}
    assert "s3.knowledge_route" not in service.flow.status(workspace)["checks"]

    def run(checkpoint):
        job_id = service.checkpoint_run(workspace, checkpoint)["job_id"]
        assert wait_for_job(service, job_id)["status"] == "succeeded"
        return service.checkpoint_run(workspace, checkpoint, job_id)

    assert run("s3.graph_import")["status"] == "pass"
    failed = run("s3.graph_alignment")
    assert failed["status"] == "fail"
    event = service.flow.history(workspace, 0, 100)[-1]
    assert event["kind"] == "knowledge_routed"
    assert event["payload"]["source_check_id"] == failed["check_id"]
    assert event["payload"]["result"]["knowledge_refs"][0]["id"] == "structure.batchnorm"
    assert event["payload"]["needs_agent_analysis"] is False
    diagnose = service.checkpoint_run(workspace, "s3.knowledge_route")["data"]
    assert diagnose["sources"][0]["check_id"] == failed["check_id"]
    assert diagnose["sources"][0]["knowledge_route_event_id"] == event["event_id"]
    assert diagnose["sources"][0]["result"] == event["payload"]["result"]
    assert diagnose["knowledge_refs"][0]["id"] == "structure.batchnorm"
    assert service.advance(workspace)["status"] == "blocked"

    assert run("s3.graph_alignment")["status"] == "pass"
    assert service.checkpoint_run(workspace, "s3.knowledge_route")["data"]["sources"] == []
    for checkpoint in ("s3.quant_config", "s3.ptq_baseline"):
        failure = run(checkpoint)
        assert failure["status"] == "fail"
        event = service.flow.history(workspace, 0, 100)[-1]
        (source,) = service.checkpoint_run(workspace, "s3.knowledge_route")["data"]["sources"]
        assert source == {
            "checkpoint": checkpoint,
            "check_id": failure["check_id"],
            "knowledge_route_event_id": event["event_id"],
            "result": event["payload"]["result"],
        }
        assert run(checkpoint)["status"] == "pass"
        assert service.checkpoint_run(workspace, "s3.knowledge_route")["data"]["sources"] == []
    checks = service.flow.status(workspace)["checks"]
    config, ptq = checks["s3.quant_config"], checks["s3.ptq_baseline"]
    assert ptq["data"]["delivery_inputs"]["quant_config"]["check_id"] == config["check_id"]
    advanced = service.advance(workspace)
    assert advanced["status"] == "passed"
    handoff = advanced["handoff"]
    assert handoff["stage"] == "s3_prepare_ptq"
    assert ptq in handoff["checks"]
    assert service.checkpoint_run(workspace, "s4.handoff_in")["status"] == "pass"


def test_s3_toolchain_patch_invalidates_old_jobs_and_revalidates(project_file):
    practice = project_file.parent / "practice.yaml"
    s3 = PACKAGE_PRACTICE.read_text().split("  - id: s3_prepare_ptq", 1)[1]
    practice.write_text(
        practice.read_text().split("  - id: second", 1)[0]
        + "  - id: s3_prepare_ptq"
        + s3.split("  - id: s4_structure_smoke", 1)[0]
    )
    (project_file.parent / "source/work.py").write_text(
        "import json, pathlib, sys\n"
        "out, root = map(pathlib.Path, sys.argv[1:3])\n"
        "operation = sys.argv[3]\n"
        "text = (root / 'utils/ax_quantizer.py').read_text()\n"
        "artifacts = []\n"
        "if operation == 's3.quant_config':\n"
        "    (out / 'quant.json').write_text(json.dumps({'text': text}))\n"
        "    artifacts = ['quant.json']\n"
        "if operation == 's3.ptq_baseline':\n"
        "    assert json.loads(pathlib.Path(sys.argv[4]).read_text())['text'] == text\n"
        "(out / 'check.json').write_text(json.dumps(dict(passed=True, data={'text': text}, artifacts=artifacts)))\n"
    )
    local = project_file.parent / "qat-axera"
    quantizer = local / "utils/ax_quantizer.py"
    quantizer.parent.mkdir(parents=True)
    quantizer.write_text("# initial\n")
    project_file.write_text(
        project_file.read_text()
        + f'\n[toolchain.qat_axera]\nroot = "{local}"\n'
        + "".join(
            f'[operations."{operation}"]\nentrypoint = "work"\n'
            + "args = "
            + json.dumps(
                ["{job_dir}", "{qat_axera_root}", operation]
                + (["{quant_config}"] if operation == "s3.ptq_baseline" else [])
            )
            + "\n"
            for operation in (
                "s3.graph_import",
                "s3.graph_alignment",
                "s3.quant_config",
                "s3.ptq_baseline",
            )
        )
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]
    service.checkpoint_run(workspace, "prepare.workspace")
    incoming = service.advance(workspace)["handoff"]
    service.checkpoint_run(workspace, "s3.handoff_in")

    def job(checkpoint):
        job_id = service.checkpoint_run(workspace, checkpoint)["job_id"]
        assert wait_for_job(service, job_id)["status"] == "succeeded"
        return job_id

    checkpoints = ("s3.graph_import", "s3.graph_alignment", "s3.quant_config", "s3.ptq_baseline")
    old_jobs = {}
    for checkpoint in checkpoints:
        old_jobs[checkpoint] = job(checkpoint)
        assert (
            service.checkpoint_run(workspace, checkpoint, old_jobs[checkpoint])["status"] == "pass"
        )
    assert service.flow.status(workspace)["gate"]["passed"]
    candidate = service.axera_toolchain_patch(workspace, "stage")
    (Path(candidate["path"]) / "utils/ax_quantizer.py").write_text("# adjusted\n")
    with pytest.raises(DomainError, match="changed since review"):
        service.axera_toolchain_patch(workspace, "import", candidate["fingerprint"], confirm=True)
    inspected = service.axera_toolchain_patch(workspace, "inspect")
    with pytest.raises(DomainError, match="explicit confirmation"):
        service.axera_toolchain_patch(workspace, "import", inspected["fingerprint"])
    registered = service.axera_toolchain_patch(
        workspace, "import", inspected["fingerprint"], confirm=True
    )
    assert (
        service.axera_toolchain_patch(workspace, "import", inspected["fingerprint"], confirm=True)
        == registered
    )
    assert registered["previous_fingerprint"] == candidate["fingerprint"]
    assert registered["changed_files"] == ["utils/ax_quantizer.py"]
    assert quantizer.read_text() == "# initial\n"
    assert set(service.flow.status(workspace)["gate"]["missing"]) == set(checkpoints)
    with pytest.raises(DomainError, match="different QAT.axera revision"):
        service.checkpoint_run(workspace, checkpoints[0], old_jobs[checkpoints[0]])
    service = Service(Project.load(project_file))
    assert set(service.flow.status(workspace)["gate"]["missing"]) == set(checkpoints)
    for checkpoint in checkpoints:
        result = service.checkpoint_run(workspace, checkpoint, job(checkpoint))
        assert result["data"]["text"] == "# adjusted\n"
        assert result["data"]["qat_axera_fingerprint"] == registered["fingerprint"]
    event = service.flow.history(workspace, 0, 100)
    assert sum(item["kind"] == "toolchain_patch_registered" for item in event) == 1
    assert service.flow.status(workspace)["gate"]["passed"]
    advanced = service.advance(workspace)
    assert advanced["status"] == "passed"
    assert advanced["handoff"]["previous_handoff_id"] == incoming["handoff_id"]


def test_project_knowledge_extends_default_pack(project_file):
    project_file.write_text(
        project_file.read_text().replace("[model]", "knowledge = 'catalog'\n[model]")
    )
    catalog = project_file.parent / "catalog"
    notes = catalog / "projects/fixture/rope.md"
    notes.parent.mkdir(parents=True)
    (catalog / "index.yaml").write_text(
        'pack_id: fixture-knowledge\nversion: "1.0"\nfiles: [{path: projects/fixture/rope.md}]\n'
    )
    (catalog / "tags.yaml").write_text("projects: [fixture]\n")
    (project_file.parent / "finding-codes.yaml").write_text(
        "schema_version: 1\ncodes: [{code: adapter_review_rope}]\n"
    )
    notes.write_text(
        "---\nid: projects.fixture.rope\ntitle: Fixture RoPE\nversion: 1\n"
        "structure_tags: [rope]\nproject_tags: [fixture]\n"
        "findings: [agent_review_rope, adapter_review_rope]\n"
        "---\n## 验证\nCheck the fixture output.\n"
    )
    service = Service(Project.load(project_file))
    query = {
        "structure_tags": ["rope"],
        "project_tags": ["fixture"],
        "findings": ["agent_review_rope"],
        "model_tags": ["unrelated-model"],
    }
    result = service.knowledge_search(**query)
    assert result == service.knowledge_search(**query)
    assert [ref["id"] for ref in result["knowledge_refs"]] == [
        "projects.fixture.rope",
        "structure.rope",
    ]
    assert "finding_match:agent_review_rope" in result["knowledge_refs"][0]["reasons"]
    assert (service.project.state_dir / "knowledge/index.json").is_file()
    (service.project.root / "work.py").write_text(
        "import json, pathlib, sys\n"
        "data = {'findings': [{'code': 'adapter_review_rope', 'structure_tags': ['rope']}]}\n"
        "(pathlib.Path(sys.argv[1]) / 'check.json').write_text("
        "json.dumps({'passed': False, 'data': data}))\n"
    )
    workspace = service.workspace_create()["workspace_id"]
    service.checkpoint_run(workspace, "prepare.workspace")
    assert service.advance(workspace)["status"] == "passed"
    service.checkpoint_run(workspace, "finish.handoff")
    job_id = service.checkpoint_run(workspace, "finish.operation")["job_id"]
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    assert service.checkpoint_run(workspace, "finish.operation", job_id)["status"] == "fail"
    event = service.flow.history(workspace, 0, 100)[-1]
    assert event["kind"] == "knowledge_routed"
    assert event["payload"]["trigger"] == "check_failed"
    assert (
        "finding_match:adapter_review_rope"
        in event["payload"]["result"]["knowledge_refs"][0]["reasons"]
    )
    assert service.flow.status(workspace)["gate"]["failed"] == ["finish.operation"]
    notes.with_name("unlisted.md").write_text("Unlisted")
    with pytest.raises(DomainError, match="Invalid knowledge catalog"):
        Service(Project.load(project_file))


@pytest.mark.parametrize(
    ("pin", "expected", "suggested"),
    [("2.6.0+cu118", "cu118", None), ("2.6.0+cu124", None, None), (None, None, "cu118")],
)
def test_s1_env_deps_reports_installation_inputs(
    project_file, monkeypatch, pin, expected, suggested
):
    settings = project_file.read_text().replace("practice = 'practice.yaml'\n", "")
    if pin:
        settings = settings.replace("[entrypoints]", f"torch_version = '{pin}'\n[entrypoints]")
    project_file.write_text(settings)

    def probe_command(argv, cwd, **kwargs):
        if argv[0] == "nvidia-smi":
            output = (
                "<nvidia_smi_log><driver_version>535.274.02</driver_version>"
                "<cuda_version>12.2</cuda_version>"
                "<gpu id='01:00.0'><product_name>A100</product_name></gpu></nvidia_smi_log>"
            )
        elif argv[2] == axera_runtime.PACKAGE_VERSIONS:
            output = json.dumps({"torch": "2.6.0+cu118", "onnx": "1.20.1"})
        else:
            output = json.dumps({"version": "3.13.16", "abi": "cpython-313-x86_64-linux-gnu"})
        return subprocess.CompletedProcess(argv, 0, stdout=output)

    monkeypatch.setattr(axera_runtime, "command", probe_command)
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]
    probe = service.checkpoint_run(workspace, "s1.env_probe")
    result = service.checkpoint_run(workspace, "s1.env_deps")
    assert probe["data"]["python"]["abi"] == "cpython-313-x86_64-linux-gnu"
    assert result["status"] == "fail"
    assert result["data"]["cuda_max"] == "12.2"
    assert result["data"]["torch_cuda_selected"] == expected
    assert result["data"]["torch_cuda_suggested"] == suggested
    assert "onnxruntime" in result["data"]["missing"]
    assert "onnx" in result["data"]["version_mismatches"]
    assert "axnn" in result["data"]["compiler"]["missing"]
    assert "s1.env_deps" not in service.flow.status(workspace)["gate"]["required"]


def test_stdio_gates_jobs_and_restart(project_file):
    client = Client(project_file)
    try:
        discovery = client.send("server/discover")
        assert discovery["supportedVersions"] == ["2026-07-28"]
        assert discovery["resultType"] == "complete"
        discovery = discovery["_meta"]["io.github.qat-mcp/discovery"]
        assert discovery["workflow"]["stage_order"] == ["first", "second"]
        resource = client.send("resources/read", uri=discovery["practice"]["resource_uri"])
        assert json.loads(resource["contents"][0]["text"]) == discovery["workflow"]
        tools = client.send("tools/list")
        assert any(tool["name"] == "qat_checkpoint_run" for tool in tools["tools"])
        assert any(tool["name"] == "qat_axera_toolchain_patch" for tool in tools["tools"])
        assert client.tool("qat_projects")["data"][0]["id"] == "fixture"
        assert client.tool("qat_profiles")["data"] == [{"id": "fixture"}]
        workspace = client.tool("qat_workspace_create")["data"]
        ws = {"workspace_id": workspace["workspace_id"]}
        assert client.tool("qat_workspace_list")["data"] == [workspace]
        entrypoints = client.tool("qat_entrypoint_status", **ws)["data"]
        assert entrypoints["missing"] == ["dataset", "eval", "export_float_onnx"]
        assert entrypoints["roles"]["work"]["exists"]
        assert client.tool("qat_flow_status", **ws)["data"]["current_stage"] == "first"
        assert client.tool("qat_flow_history", **ws)["data"][0]["kind"] == "stage_entered"
        for tool, args in (
            ("qat_train", {"purpose": "formal"}),
            ("qat_eval", {"mode": "float"}),
            ("qat_export", {"purpose": "final"}),
            ("qat_convert", {"purpose": "convert"}),
        ):
            assert client.tool(tool, **args, **ws)["error"]["code"] == "entry_blocked"
        blocked = client.tool("qat_flow_advance", **ws)
        assert blocked["ok"] and blocked["data"]["status"] == "blocked"
        assert client.tool("qat_list_jobs")["data"] == []
        stale = client.tool("qat_flow_advance", run_assertion_checks=True, based_on_seq=0, **ws)
        assert stale["error"]["code"] == "stale_context"
        assert stale["flow"]["checks"] == {}
        next_stage = client.tool(
            "qat_flow_advance",
            run_assertion_checks=True,
            based_on_seq=blocked["flow"]["last_seq"],
            **ws,
        )
        assert next_stage["flow"]["current_stage"] == "second"
        blocked = client.tool("qat_flow_advance", run_assertion_checks=True, **ws)
        assert blocked["flow"]["checks"]["finish.handoff"]["status"] == "pass"
        assert blocked["flow"]["gate"]["missing"] == ["finish.operation"]
        assert client.tool("qat_list_jobs")["data"] == []
        created = client.tool("qat_checkpoint_run", checkpoint="finish.operation", **ws)
        job_id = created["data"]["job_id"]
        assert (
            client.tool("qat_job_cancel", job_id=job_id)["error"]["code"] == "confirmation_required"
        )
    finally:
        client.close()

    job_dir = Path(workspace["path"]).parent / "jobs" / job_id
    assert not (job_dir / "result.json").exists()
    (job_dir / "release").touch()
    client = Client(project_file)
    try:
        for _ in range(100):
            job = client.tool("qat_job_status", job_id=job_id)["data"]
            if job["status"] != "running":
                break
            time.sleep(0.05)
        assert job["status"] == "succeeded", job
        assert "worker complete" in client.tool("qat_job_logs", job_id=job_id)["data"]["text"]
        checked = client.tool(
            "qat_checkpoint_run", checkpoint="finish.operation", job_id=job_id, **ws
        )
        assert checked["data"]["status"] == "pass"
        assert len(checked["data"]["evidence_refs"]) == 3
        assert checked["flow"]["gate"]["passed"]
        assert (
            client.tool("qat_checkpoint_results", **ws)["data"]["finish.operation"]["status"]
            == "pass"
        )
        evidence = Path(workspace["path"]).parent / "jobs" / job_id / "artifact.txt"
        evidence.write_text("changed")
        stale = client.tool("qat_flow_advance", **ws)
        assert stale["data"]["status"] == "blocked"
        assert stale["flow"]["gate"]["missing"] == ["finish.operation"]
        retried = client.tool("qat_flow_retry", reason="Repeat stage", **ws)
        assert retried["flow"]["attempt_id"] != checked["flow"]["attempt_id"]
    finally:
        client.close()


def test_clean_and_dirty_git_workspaces(project_file):
    project = Project.load(project_file)
    source = project.root
    subprocess.run(["git", "init", "-q", source], check=True)
    subprocess.run(["git", "-C", source, "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            source,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.test",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    manager = WorkspaceManager(project)
    clean = manager.create()
    assert clean["mode"] == "git_worktree"
    assert Path(clean["path"], "work.py").is_file()

    # Separate state directories model two independent runs.
    settings = project_file.read_text().replace("state_dir = 'state'", "state_dir = 'dirty'")
    project_file.write_text(settings)
    source.joinpath("new.py").write_text("print('uncommitted')\n")
    source.joinpath("work.py").write_text("print('modified')\n")
    manager = WorkspaceManager(Project.load(project_file))
    with pytest.raises(DomainError, match="clean Git"):
        manager.create("git_worktree")
    dirty = manager.create()
    assert dirty["mode"] == "copy"
    assert dirty["source"]["dirty_diff_sha256"]
    assert Path(dirty["path"], "new.py").read_text() == "print('uncommitted')\n"
    assert Path(dirty["path"], "work.py").read_text() == "print('modified')\n"


def test_workspace_copies_unborn_git_source(project_file):
    project = Project.load(project_file)
    source = project.root
    subprocess.run(["git", "init", "-q", source], check=True)
    subprocess.run(["git", "-C", source, "add", "work.py"], check=True)
    source.joinpath("new.py").write_text("print('untracked')\n")
    manager = WorkspaceManager(project)
    workspace = manager.create()
    assert workspace["mode"] == "copy"
    assert workspace["source"]["base_rev"] is None
    assert workspace["source"]["source_dirty"]
    journal = manager.folder(workspace["workspace_id"])
    assert "new file mode" in (journal / "source" / "source.diff").read_text()
    assert b"?? new.py" in (journal / "source" / "source-status.bin").read_bytes()
    assert Path(workspace["path"], "new.py").is_file()


def test_project_keeps_virtual_environment_executable(project_file):
    interpreter = project_file.parent / "env" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    settings = project_file.read_text().replace(
        f"python = '{sys.executable}'", "python = 'env/bin/python'"
    )
    project_file.write_text(settings)
    assert Project.load(project_file).python == interpreter


def test_resolve_quant_config_in_stdio(project_file):
    source = project_file.parent / "source"
    config = source / "quant.json"
    config.write_text('{"bits": 8}\n')
    settings = project_file.read_text().replace(
        "[profile]\nid = 'fixture'", "[profile]\nid = 'fixture'\nquant_config = 'quant.json'"
    )
    project_file.write_text(settings)
    client = Client(project_file)
    try:
        workspace = client.tool("qat_workspace_create")["data"]
        ws = {"workspace_id": workspace["workspace_id"]}
        result = client.tool("qat_resolve_config", profile="fixture", **ws)
        assert result["data"] == {
            "path": "quant.json",
            "profile": "fixture",
            "source": "profile",
            "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        }
        assert client.tool("qat_resolve_config", profile="other", **ws)["error"]["code"] == (
            "profile_not_found"
        )
        copy = Path(workspace["path"], "quant.json")
        copy.unlink()
        assert client.tool("qat_resolve_config", **ws)["error"]["code"] == "config_not_found"
        copy.symlink_to(config)
        assert client.tool("qat_resolve_config", **ws)["error"]["code"] == "path_not_allowed"
    finally:
        client.close()


def test_scaffold_installs_fixed_missing_entrypoints_in_workspace(project_file):
    project_file.write_text(
        project_file.read_text().replace(
            "work = 'work.py'",
            "work = 'work.py'\neval = 'work.py'\ndataset = '.qat/dataset.py'\n"
            "export_float_onnx = '.qat/export.py'",
        )
    )
    practice = project_file.parent / "practice.yaml"
    practice.write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: s1_env_setup\n    name: Setup\n    checkpoints:\n"
        "      s1.entrypoints: {runner: entrypoints, required: true}\n"
    )
    client = Client(project_file)
    try:
        workspace = client.tool("qat_workspace_create")["data"]
        options = {"workspace_id": workspace["workspace_id"]}
        assert (
            client.tool("qat_checkpoint_run", checkpoint="s1.entrypoints", **options)["data"][
                "status"
            ]
            == "fail"
        )
        result = client.tool("qat_entrypoint_scaffold", **options)
        assert result["data"]["created"] == ["dataset", "export_float_onnx"]
        assert result["flow"]["gate"]["passed"]
        assert client.tool("qat_entrypoint_scaffold", **options)["data"]["created"] == []
        source = project_file.parent / "source"
        assert not (source / ".qat").exists()
        assert (Path(workspace["path"]) / "work.py").read_bytes() == (
            source / "work.py"
        ).read_bytes()
    finally:
        client.close()


def test_stale_sequence_and_changed_source(project_file):
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()
    ws_id = workspace["workspace_id"]
    initial = service.flow.status(ws_id)["last_seq"]
    service.checkpoint_run(ws_id, "prepare.workspace")
    with pytest.raises(DomainError, match="sequence changed"):
        service.advance(ws_id, initial)
    Path(workspace["path"], "work.py").write_text("external change\n")
    with pytest.raises(DomainError, match="digest changed"):
        service.advance(ws_id)


def test_job_and_gate_track_exact_prerequisite(project_file):
    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]
    service.checkpoint_run(ws_id, "prepare.workspace")
    service.advance(ws_id)
    service.checkpoint_run(ws_id, "finish.handoff")
    job_id = service.checkpoint_run(ws_id, "finish.operation")["job_id"]
    (service.jobs.folder(job_id) / "release").touch()
    for _ in range(100):
        if service.job_status(job_id)["status"] == "succeeded":
            break
        time.sleep(0.025)
    original = service.checkpoint_run(ws_id, "finish.operation", job_id=job_id)
    assert original["status"] == "pass"
    assert service.flow.status(ws_id)["gate"]["passed"]

    service.checkpoint_run(ws_id, "finish.handoff")
    assert not service.flow.status(ws_id)["gate"]["passed"]
    with pytest.raises(DomainError, match="different checkpoint prerequisites"):
        service.checkpoint_run(ws_id, "finish.operation", job_id=job_id)


def test_handoff_validation_preserves_earlier_stage_evidence(project_file):
    path = project_file.parent / "practice.yaml"
    path.write_text(
        path.read_text()
        + "  - id: third\n    name: Review\n    checkpoints:\n"
        + "      review.handoff: {runner: handoff, required: true}\n"
    )
    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]
    first = service.checkpoint_run(ws_id, "prepare.workspace")
    service.advance(ws_id)
    service.checkpoint_run(ws_id, "finish.handoff")
    job_id = service.checkpoint_run(ws_id, "finish.operation")["job_id"]
    (service.jobs.folder(job_id) / "release").touch()
    for _ in range(100):
        if service.job_status(job_id)["status"] == "succeeded":
            break
        time.sleep(0.025)
    service.checkpoint_run(ws_id, "finish.operation", job_id=job_id)
    assert service.advance(ws_id)["status"] == "passed"
    assert service.checkpoint_run(ws_id, "review.handoff")["status"] == "pass"

    first_evidence = service.project.state_dir / first["evidence_refs"][0]["path"]
    first_evidence.write_text("{}")
    assert service.flow.status(ws_id)["gate"]["missing"] == ["review.handoff"]
    assert service.checkpoint_run(ws_id, "review.handoff")["status"] == "fail"


def wait_for_job(service, job_id):
    for _ in range(160):
        status = service.job_status(job_id)
        if status["status"] not in {"queued", "starting", "running", "cancelling"}:
            return status
        time.sleep(0.025)
    pytest.fail(f"Timed out waiting for {job_id}")


@pytest.fixture
def recovery_service(project_file, monkeypatch):
    path = project_file.parent / "practice.yaml"
    path.write_text(
        """id: fixture
version: '1'
stages:
  - id: s1_env_setup
    name: Setup
    checkpoints:
      s1.env: {runner: environment, required: true}
  - id: s2_baseline_validation
    name: Baseline
    checkpoints:
      s2.handoff_in: {runner: handoff, required: true}
      s2.baseline: {operation: fixture, required: true, after: [s2.handoff_in]}
  - id: s3_prepare_ptq
    name: Prepare
    checkpoints:
      s3.handoff_in: {runner: handoff, required: true}
routes:
  - {id: stale_s1, from: "*", to: s1_env_setup, "on": handoff_invalidated}
  - {id: stale_s2, from: "*", to: s2_baseline_validation, "on": handoff_invalidated}
  - {id: recover_s1, from: "*", to: s1_env_setup, "on": handoff_probe_unavailable, require_confirm: true}
  - {id: env_failure, from: "*", to: s1_env_setup, "on": checkpoint_failed, finding_codes: [s2_env_unavailable]}
"""
    )
    project_file.write_text(
        project_file.read_text().replace("[profile]", "[model.contract]\nrevision = 1\n[profile]")
    )
    state = {"fingerprint": "one"}
    monkeypatch.setattr("qat_mcp.service.environment", lambda project, workspace: (True, {}))
    monkeypatch.setattr(
        "qat_mcp.service.environment_fingerprint",
        lambda python, workspace, cuda, **kwargs: state["fingerprint"],
    )
    service = Service(Project.load(project_file))
    workspace_id = service.workspace_create()["workspace_id"]
    check = service.checkpoint_run(workspace_id, "s1.env")
    assert check["input_fingerprints"] == {"env_fingerprint": "one"}
    handoff = service.advance(workspace_id)["handoff"]
    assert service.checkpoint_run(workspace_id, "s2.handoff_in")["status"] == "pass"
    return service, workspace_id, handoff, state


@pytest.mark.parametrize(
    "change", ["evidence", "contract", "environment", "completed", "missing_python"]
)
def test_handoff_invalidation_routes_to_evidence_producer(recovery_service, project_file, change):
    service, ws_id, s1, state = recovery_service
    job_id = service.checkpoint_run(ws_id, "s2.baseline")["job_id"]
    (service.jobs.folder(job_id) / "release").touch()
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    result = service.checkpoint_run(ws_id, "s2.baseline", job_id)
    s2 = service.advance(ws_id)["handoff"]
    assert service.checkpoint_run(ws_id, "s3.handoff_in")["status"] == "pass"
    if change in {"evidence", "completed"}:
        if change == "completed":
            assert service.advance(ws_id)["status"] == "passed"
        evidence = service.project.state_dir / result["evidence_refs"][0]["path"]
        evidence.unlink()
    elif change == "contract":
        project_file.write_text(project_file.read_text().replace("revision = 1", "revision = 2"))
        service = Service(Project.load(project_file))
    else:
        state["fingerprint"] = MISSING_INPUT_FINGERPRINT if change == "missing_python" else "two"

    target = s1 if change in {"environment", "missing_python"} else s2
    transition = "stale_s1" if target == s1 else "stale_s2"
    status = service.flow.status(ws_id)
    assert not status["gate"]["passed"]
    assert status["allowed_actions"] == status["route_candidates"]
    invalidation = next(
        item for item in status["blocked_reasons"] if item["code"] == "handoff_invalidated"
    )
    assert invalidation["handoff_id"] == target["handoff_id"]
    assert invalidation["cause"] == {
        "environment": "env_fingerprint_changed",
        "contract": "contract_revision_changed",
        "missing_python": MISSING_INPUT_FINGERPRINT,
    }.get(change, "evidence_changed")
    proposal = service.flow.route(ws_id, transition, "Revalidate affected inputs", dry_run=True)[
        "proposal"
    ]
    assert proposal["handoff_invalidation"]["cause"] == invalidation["cause"]
    assert proposal["kept_handoff_ids"] == ([] if target == s1 else [s1["handoff_id"]])
    decision = service.flow.route(ws_id, transition, "Revalidate affected inputs")["decision"]
    assert decision["to_stage"] == target["stage"]
    if target == s2:
        assert service.checkpoint_run(ws_id, "s2.handoff_in")["status"] == "pass"
    else:
        if change == "missing_python":
            failed = service.checkpoint_run(ws_id, "s1.env")
            assert (
                failed["status"] == "error" and failed["data"]["code"] == MISSING_INPUT_FINGERPRINT
            )
            state["fingerprint"] = "two"
        assert service.checkpoint_run(ws_id, "s1.env")["input_fingerprints"] == {
            "env_fingerprint": "two"
        }


@pytest.mark.parametrize("completed", [False, True])
def test_dataset_coverage_upgrade_preserves_history_and_requires_active_s2_redo(
    recovery_service, project_file, completed
):
    service, ws_id, _, _ = recovery_service
    job_id = service.checkpoint_run(ws_id, "s2.baseline")["job_id"]
    (service.jobs.folder(job_id) / "release").touch()
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    service.checkpoint_run(ws_id, "s2.baseline", job_id)
    handoff = service.advance(ws_id)["handoff"]
    assert service.checkpoint_run(ws_id, "s3.handoff_in")["status"] == "pass"
    if completed:
        assert service.advance(ws_id)["status"] == "passed"

    path = project_file.parent / "practice.yaml"
    path.write_text(
        path.read_text()
        .replace("version: '1'", f"version: '2'\ncompatible_evidence: [{handoff['rules_version']}]")
        .replace(
            "s2.baseline: {operation: fixture,",
            "s2.baseline: {operation: fixture, dataset_coverage: splits,",
        )
    )
    upgraded = Service(Project.load(project_file))
    status = upgraded.flow.status(ws_id)
    if completed:
        assert status["gate"]["passed"]
    else:
        reason = next(
            item for item in status["blocked_reasons"] if item["code"] == "handoff_invalidated"
        )
        assert reason["handoff_id"] == handoff["handoff_id"]
        assert reason["cause"] == "dataset_coverage_required"
        assert (
            upgraded.flow.route(ws_id, "stale_s2", "Register full dataset evidence", dry_run=True)[
                "proposal"
            ]["handoff_invalidation"]["cause"]
            == "dataset_coverage_required"
        )


def test_unavailable_fingerprint_blocks_without_invalidating_handoff(recovery_service):
    service, ws_id, handoff, state = recovery_service
    job_id = service.checkpoint_run(ws_id, "s2.baseline")["job_id"]
    (service.jobs.folder(job_id) / "release").touch()
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    baseline = service.checkpoint_run(ws_id, "s2.baseline", job_id)
    ready = service.flow.status(ws_id)
    assert ready["gate"]["passed"]

    state["fingerprint"] = None
    blocked = service.flow.status(ws_id)
    assert blocked["gate"]["status"] == "undetermined"
    (candidate,) = blocked["allowed_actions"]
    assert blocked["route_candidates"] == [candidate]
    assert candidate["requires_confirm"]
    assert candidate["args_hint"]["transition_id"] == "recover_s1"
    assert candidate["args_hint"]["dry_run"]
    assert not any(item["code"] == "handoff_invalidated" for item in blocked["blocked_reasons"])
    reason = next(
        item
        for item in blocked["blocked_reasons"]
        if item["code"] == "input_fingerprint_unavailable"
    )
    assert reason["retryable"] and reason["handoff_id"] == handoff["handoff_id"]
    with pytest.raises(DomainError, match="Retry after the input probe recovers"):
        service.checkpoint_run(ws_id, "s2.handoff_in")
    with pytest.raises(DomainError, match="Retry after the input probe recovers"):
        service.flow.route(ws_id, "stale_s1", "Premature rollback")
    with pytest.raises(DomainError, match="signed route preview"):
        service.flow.route(ws_id, "recover_s1", "Repair persistent probe failure")
    assert service.advance(ws_id)["status"] == "blocked"

    state["fingerprint"] = "one"
    recovered = service.flow.status(ws_id)
    assert recovered["attempt_id"] == ready["attempt_id"]
    assert recovered["checks"]["s2.baseline"] == baseline
    assert recovered["gate"]["passed"]
    assert service.advance(ws_id)["handoff"]["previous_handoff_id"] == handoff["handoff_id"]


def test_signed_probe_recovery_rechecks_the_current_evidence(
    recovery_service, trusted_operator, project_file, tmp_path
):
    _, workspace, s1, state = recovery_service
    service = Service(Project.load(project_file))
    state["fingerprint"] = None
    reason = "Repair the unavailable GPU driver"
    preview = service.flow.route(workspace, "recover_s1", reason, dry_run=True)
    assert preview["proposal"]["handoff_probe"]["handoff_id"] == s1["handoff_id"]
    approval = sign_preview(trusted_operator, preview, tmp_path / "probe-recovery")
    state["fingerprint"] = "one"
    with pytest.raises(DomainError, match="no current evidence"):
        service.flow.route(workspace, "recover_s1", reason, **approval)
    state["fingerprint"] = None
    result = service.flow.route(workspace, "recover_s1", reason, **approval)
    assert result["decision"]["actor"]["type"] == "human"
    assert result["decision"]["invalidated_handoff_ids"] == [s1["handoff_id"]]
    assert service.flow.status(workspace)["current_stage"] == "s1_env_setup"


@pytest.mark.parametrize("module", ["torch", "fixture_project_module"])
def test_failed_job_routes_only_declared_environment_module(recovery_service, monkeypatch, module):
    service, ws_id, _, _ = recovery_service

    plan = service.adapter.plan

    def fail(operation, workspace, job_dir, predecessors):
        return replace(
            plan(operation, workspace, job_dir, predecessors),
            argv=[
                sys.executable,
                "-c",
                f"raise ModuleNotFoundError(\"No module named '{module}'\")",
            ],
        )

    monkeypatch.setattr(service.adapter, "plan", fail)
    job_id = service.checkpoint_run(ws_id, "s2.baseline")["job_id"]
    assert wait_for_job(service, job_id)["status"] == "failed"
    result = service.checkpoint_run(ws_id, "s2.baseline", job_id)
    assert module not in json.dumps(result["data"])
    if module == "fixture_project_module":
        assert "findings" not in result["data"]
        assert service.flow.status(ws_id)["route_candidates"] == []
        return
    assert result["data"]["findings"] == [
        {"code": "s2_env_unavailable", "reason": "missing_module"}
    ]
    (candidate,) = service.flow.status(ws_id)["route_candidates"]
    assert candidate["args_hint"]["transition_id"] == "env_failure"
    assert (
        service.flow.route(ws_id, "env_failure", "Environment import failed")["decision"][
            "to_stage"
        ]
        == "s1_env_setup"
    )


@pytest.mark.parametrize(
    ("log", "reason"),
    [
        (
            "ImportError: libtorch.so: cannot open shared object file: No such file",
            "missing_shared_lib",
        ),
        (
            "ValueError: numpy.dtype size changed, may indicate binary incompatibility",
            "abi_mismatch",
        ),
        ("RuntimeError: CUDA driver initialization failed", "init_failed"),
        ("ImportError: requires version 3.0", "version_mismatch"),
        ("ImportError: cannot import name 'Model' from 'network'", None),
        ("ModuleNotFoundError: No module named 'torch.local_extension'", None),
        ("ImportError: caught earlier\nValueError: bad checkpoint", None),
    ],
)
def test_classify_environment_failure(log, reason):
    assert axera_runtime.classify_environment_failure(log) == reason


def test_missing_module_can_be_project_source(tmp_path):
    (tmp_path / "src" / "onnx").mkdir(parents=True)
    log = "ModuleNotFoundError: No module named 'onnx'"
    assert axera_runtime.classify_environment_failure(log) == "missing_module"
    assert axera_runtime.classify_environment_failure(log, workspace=tmp_path) is None


def test_cuda_fingerprint_requires_successful_driver_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(axera_runtime, "python_report", lambda *args: {"abi": "fixture"})
    python = Path(sys.executable)
    good = subprocess.CompletedProcess([], 0, stdout="GPU-fixture, driver-fixture\n")
    for driver in (None, subprocess.CompletedProcess([], 1, stdout=""), good):
        monkeypatch.setattr(axera_runtime, "command", lambda *args, result=driver, **kwargs: result)
        fingerprint = axera_runtime.environment_fingerprint(python, tmp_path, cuda=True)
        assert bool(fingerprint) == (driver is good)


def test_cuda_fingerprint_uses_job_visibility(tmp_path, monkeypatch):
    monkeypatch.setattr(axera_runtime, "python_report", lambda *args: {"abi": "fixture"})
    gpu = subprocess.CompletedProcess([], 0, stdout="GPU-fixture, driver-fixture\n")
    monkeypatch.setattr(axera_runtime, "command", lambda *args, **kwargs: gpu)
    python = Path(sys.executable)
    env_keys = ("CUDA_VISIBLE_DEVICES",)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    default = axera_runtime.environment_fingerprint(python, tmp_path, cuda=True)
    with axera_runtime.environment_fingerprint_request():
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        assert axera_runtime.environment_fingerprint(python, tmp_path, cuda=True) == default
        gpu_zero = axera_runtime.environment_fingerprint(
            python, tmp_path, cuda=True, env_keys=env_keys
        )
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        assert axera_runtime.environment_fingerprint(python, tmp_path, cuda=True) == default
        assert (
            axera_runtime.environment_fingerprint(python, tmp_path, cuda=True, env_keys=env_keys)
            != gpu_zero
        )


def test_environment_fingerprint_observes_installed_version(tmp_path):
    prefix = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(prefix)], check=True)
    site_packages = next(prefix.glob("lib/python*/site-packages"))
    distribution = site_packages / "fixture.dist-info"
    distribution.mkdir()
    metadata = distribution / "METADATA"
    metadata.write_text("Name: fixture\nVersion: 1\n")
    python = prefix / "bin/python"
    before = axera_runtime.environment_fingerprint(python, tmp_path, cuda=False)
    assert before
    assert before == axera_runtime.environment_fingerprint(python, tmp_path, cuda=False)
    metadata.write_text("Name: fixture\nVersion: 2\n")
    after = axera_runtime.environment_fingerprint(python, tmp_path, cuda=False)
    assert after and after != before
    python.unlink()
    assert (
        axera_runtime.environment_fingerprint(python, tmp_path, cuda=False)
        == MISSING_INPUT_FINGERPRINT
    )


def test_signed_model_patch_preserves_native_baseline(project_file, tmp_path):
    from shutil import which

    ssh_keygen = which("ssh-keygen")
    if ssh_keygen is None:
        pytest.skip("OpenSSH is required for patch signature verification")
    key = tmp_path / "operator"
    subprocess.run([ssh_keygen, "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    (tmp_path / "allowed_signers").write_text("operator " + key.with_suffix(".pub").read_text())
    s2 = (
        PACKAGE_PRACTICE.read_text()
        .split("  - id: s2_baseline_validation", 1)[1]
        .split("  - id: s3_prepare_ptq", 1)[0]
    )
    s2 = s2.replace(
        "s2.equivalence, required: false}",
        "s2.equivalence, required: false, after: [s2.baseline, s2.model_structure]}",
    )
    practice = tmp_path / "practice.yaml"
    practice.write_text(
        practice.read_text().split("  - id: second", 1)[0]
        + "  - id: s2_baseline_validation"
        + s2
        + "  - id: s3_prepare_ptq\n    name: S3\n    checkpoints:\n"
        + "      s3.handoff_in: {runner: handoff, required: true}\n"
        + 'routes:\n  - {id: stale_s2, from: "*", to: s2_baseline_validation, "on": handoff_invalidated}\n'
    )
    (tmp_path / "source" / "model.py").write_text("# native")
    (tmp_path / "source" / "work.py").write_text(
        "import json, pathlib, sys\n"
        "task = sys.argv[1]\n"
        "if task == 's2.equivalence':\n"
        "    assert (pathlib.Path(sys.argv[2]) / 'model.py').read_text() == '# native'\n"
        "    assert (pathlib.Path(__file__).parent / 'model.py').read_text() == '# patched'\n"
        "if task == 's2.qat_scope':\n"
        "    plan = json.loads(pathlib.Path(sys.argv[2]).read_text())\n"
        "    assert plan['mode'] == 'full'\n"
        "data, artifacts = {'task': task}, []\n"
        "if task == 's2.dataset':\n"
        "    pathlib.Path('splits.json').write_text(json.dumps({'train': ['t'], 'validation': ['v'], 'validation_protocol': 'fixture'}))\n"
        "    data['dataset_manifest'] = 'splits.json'\n"
        "    artifacts.append('splits.json')\n"
        "pathlib.Path('check.json').write_text(json.dumps({'passed': True, 'data': data, 'artifacts': artifacts}))\n"
    )
    operations = (
        "s2.dataset",
        "s2.model_structure",
        "eval.float",
        "s2.qat_scope",
        "s2.weight_load",
        "s2.equivalence",
        "s2.patch_baseline",
    )
    project_file.write_text(
        project_file.read_text()
        .split("[operations.fixture]", 1)[0]
        .replace("[model]", 'route_allowed_signers = "allowed_signers"\n[model]')
        + "".join(
            f'[operations."{operation}"]\nentrypoint = "work"\nargs = '
            + json.dumps(
                [operation]
                + {
                    "s2.equivalence": ["{pre_patch_source}"],
                    "s2.qat_scope": ["{qat_scope_plan}"],
                }.get(operation, [])
            )
            + "\n"
            for operation in operations
        )
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()
    ws_id = workspace["workspace_id"]

    def register(checkpoint):
        job_id = service.checkpoint_run(ws_id, checkpoint)["job_id"]
        assert wait_for_job(service, job_id)["status"] == "succeeded"
        return service.checkpoint_run(ws_id, checkpoint, job_id)

    service.checkpoint_run(ws_id, "prepare.workspace")
    s1 = service.advance(ws_id)["handoff"]
    register("s2.dataset")
    register("s2.model_structure")
    baseline = register("s2.baseline")
    old_job = service.checkpoint_run(ws_id, "s2.model_structure")["job_id"]
    assert wait_for_job(service, old_job)["status"] == "succeeded"
    pkg = Path(workspace["path"])
    assert not (pkg / "check.json").exists()
    (pkg / "model.py").write_text("# patched")
    assert (tmp_path / "source" / "model.py").read_text() == "# native"
    args = {
        "workspace_id": ws_id,
        "scope": "model_forward",
        "reason": "Model behavior changed",
        "semantic_change": True,
    }
    client = Client(project_file)
    try:
        preview = client.tool("qat_patch_import", action="preview", **args)["data"]
        proposal = preview["proposal"]
        assert proposal["changed_paths"] == ["model.py"]
        review = proposal["review_diff"]
        review_file = pkg.parent / review["path"]
        assert "-# native" in review_file.read_text()
        assert "+# patched" in review_file.read_text()
        assert review["sha256"] == file_hash(review_file)
        assert review == json.loads(preview["signing_payload"])["review_diff"]
        payload = tmp_path / "patch-proposal"
        payload.write_bytes(preview["signing_payload"].encode())
        subprocess.run(
            [ssh_keygen, "-Y", "sign", "-f", str(key), "-n", "qat-mcp-route", str(payload)],
            check=True,
            capture_output=True,
        )
        signed = args | {
            "action": "import",
            "confirm": True,
            "signer": "operator",
            "signer_token": payload.with_suffix(".sig").read_text(),
            "expires_at": proposal["expires_at"],
            "based_on_seq": proposal["based_on_seq"],
        }
        assert (
            client.tool("qat_patch_import", **(signed | {"semantic_change": False}))["error"][
                "code"
            ]
            == "confirmation_required"
        )
        (pkg / "model.py").write_text("# edited after signing")
        assert client.tool("qat_patch_import", **signed)["error"]["code"] == "confirmation_required"
        (pkg / "model.py").write_text("# patched")
        review_file.write_text("changed since preview")
        assert client.tool("qat_patch_import", **signed)["error"]["code"] == "stale_context"
        refreshed = client.tool(
            "qat_patch_import", action="preview", expires_at=proposal["expires_at"], **args
        )["data"]
        assert refreshed["signing_payload"] == preview["signing_payload"]
        imported = client.tool("qat_patch_import", **signed)
        bundle = imported["data"]["bundle"]
        assert bundle["review_diff"] == review
        assert (pkg.parent / "patches" / f"{bundle['patch_id']}.json").is_file()
        assert imported["flow"]["checks"]["s2.baseline"]["check_id"] == baseline["check_id"]
        assert imported["flow"]["checks"]["s2.qat_scope_plan"]["status"] == "pass"
        assert client.tool("qat_patch_import", **signed)["error"]["code"] == "stale_context"
        old = client.tool(
            "qat_checkpoint_run",
            workspace_id=ws_id,
            checkpoint="s2.model_structure",
            job_id=old_job,
        )
        assert old["error"]["code"] == "invalid_argument"
    finally:
        client.close()

    service = Service(Project.load(project_file))
    assert service.workspace_list()[0]["digest"] == bundle["post_state_digest"]
    assert service.checkpoint_run(ws_id, "s2.handoff_in")["status"] == "pass"
    for checkpoint in (
        "s2.model_structure",
        "s2.weight_load",
        "s2.equivalence",
        "s2.dataset",
        "s2.qat_scope",
    ):
        register(checkpoint)
    assert service.flow.status(ws_id)["gate"]["missing"] == ["s2.patch_baseline"]
    register("s2.patch_baseline")
    assert service.advance(ws_id)["status"] == "blocked"
    confirmation = {
        "checkpoints": ["s2.patch_baseline"],
        "reason": "Reviewed semantic regression",
        "decisions": {"s2.patch_baseline": "pass"},
    }
    preview = service.flow.gate_approval("confirm", ws_id, dry_run=True, **confirmation)
    service.flow.gate_approval(
        "confirm", ws_id, **confirmation, **sign_preview(key, preview, tmp_path / "confirm")
    )
    handoff = service.advance(ws_id)["handoff"]
    assert handoff["previous_handoff_id"] == s1["handoff_id"]
    assert baseline in handoff["checks"]
    provenance = handoff["qat_scope_provenance"]
    assert provenance["plan_binding"]["check_id"] == provenance["plan_check_id"]
    source_event = next(
        event
        for event in service.flow.history(ws_id, 0, 100)
        if event["event_id"] == provenance["knowledge_route_event_id"]
    )
    assert source_event["payload"]["source_check_id"] == provenance["knowledge_check_id"]
    assert provenance["knowledge_refs"] == source_event["payload"]["result"]["knowledge_refs"]
    assert service.checkpoint_run(ws_id, "s3.handoff_in")["status"] == "pass"
    project_file.write_text(
        project_file.read_text().replace("[profile]", "[model.contract]\nrevision = 2\n[profile]")
    )
    service = Service(Project.load(project_file))
    service.flow.route(ws_id, "stale_s2", "Contract revised")
    status = service.flow.status(ws_id)
    assert {"code": "native_baseline_invalidated"} in status["blocked_reasons"]
    assert [action["tool"] for action in status["allowed_actions"]] == [
        "qat_patch_revert",
        "qat_workspace_close",
    ]
    preview = service.patch_revert(ws_id, bundle["patch_id"], "Restore native source", dry_run=True)
    service.patch_revert(
        ws_id,
        bundle["patch_id"],
        "Restore native source",
        **sign_preview(key, preview, tmp_path / "restore-native"),
    )
    assert (pkg / "model.py").read_text() == "# native"
    assert "s2.baseline" in service.flow.status(ws_id)["gate"]["missing"]


def test_workspace_close_releases_active_slot(project_file):
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()
    ws_id = workspace["workspace_id"]
    service.checkpoint_run(ws_id, "prepare.workspace")
    service.advance(ws_id)
    service.checkpoint_run(ws_id, "finish.handoff")
    job_id = service.checkpoint_run(ws_id, "finish.operation")["job_id"]
    with pytest.raises(DomainError, match="requires confirmation"):
        service.workspace_close(ws_id)
    with pytest.raises(DomainError, match="running or queued"):
        service.workspace_close(ws_id, confirm=True)
    job_dir = service.jobs.folder(job_id)
    (job_dir / "release").touch()
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    pkg = Path(workspace["path"])
    assert (job_dir / "artifact.txt").is_file()
    assert not (pkg / "artifact.txt").exists()
    service.checkpoint_run(ws_id, "finish.operation", job_id)
    (pkg / "unexpected-output").touch()
    assert service.workspace_close(ws_id, confirm=True)["status"] == "closed"
    assert service.flow.status(ws_id)["allowed_actions"] == []
    assert service.workspace_create()["workspace_id"] != ws_id
    assert (pkg / "unexpected-output").is_file()


@pytest.mark.parametrize("invalid", [None, "data", "artifact"])
def test_operation_result_contract_is_enforced(project_file, invalid):
    project_file.write_text(
        project_file.read_text() + 'result_schema = {type = "object", required = ["rows"], '
        'properties = {rows = {type = "integer"}}}\n' + 'required_artifacts = ["artifact.txt"]\n'
    )
    source = project_file.parent / "source" / "work.py"
    if invalid == "data":
        source.write_text(source.read_text().replace("'rows': 1", "'rows': 'one'"))
    elif invalid == "artifact":
        source.write_text(source.read_text().replace("['artifact.txt']", "[]"))
    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]
    service.checkpoint_run(ws_id, "prepare.workspace")
    service.advance(ws_id)
    service.checkpoint_run(ws_id, "finish.handoff")
    job = service.checkpoint_run(ws_id, "finish.operation")
    job_id = job["job_id"]
    (service.jobs.folder(job_id) / "release").touch()
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    if invalid is None:
        assert service.checkpoint_run(ws_id, "finish.operation", job_id=job_id)["status"] == "pass"
    else:
        with pytest.raises(DomainError) as error:
            service.checkpoint_run(ws_id, "finish.operation", job_id=job_id)
        assert error.value.code == "result_parse_failed"
        assert service.flow.status(ws_id)["gate"]["missing"] == ["finish.operation"]


@pytest.mark.parametrize("enabled", [False, True])
def test_conditional_gate_preserves_failed_preflight_evidence(project_file, enabled):
    practice = project_file.parent / "practice.yaml"
    practice.write_text(
        practice.read_text().replace(
            "  - id: second\n",
            "      prepare.preflight:\n"
            "        operation: preflight\n"
            "        required: false\n"
            "        required_when_operation: true\n"
            "        skip_on_failure: true\n"
            "  - id: second\n",
        )
    )
    if enabled:
        project_file.write_text(
            project_file.read_text()
            + "\n[operations.preflight]\nentrypoint = 'work'\nargs = ['{job_dir}']\n"
        )
        source = project_file.parent / "source" / "work.py"
        source.write_text(source.read_text().replace("'passed': True", "'passed': False"))

    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]
    service.checkpoint_run(ws_id, "prepare.workspace")
    if enabled:
        assert service.advance(ws_id)["status"] == "blocked"
        assert service.flow.status(ws_id)["gate"]["missing"] == ["prepare.preflight"]
        stopped = service.checkpoint_run(ws_id, "prepare.preflight")["job_id"]
        assert service.job_cancel(stopped, confirm=True)["status"] == "cancelled"
        assert (
            service.checkpoint_run(ws_id, "prepare.preflight", job_id=stopped)["status"] == "error"
        )
        assert service.advance(ws_id)["status"] == "blocked"
        job_id = service.checkpoint_run(ws_id, "prepare.preflight")["job_id"]
        (service.jobs.folder(job_id) / "release").touch()
        assert wait_for_job(service, job_id)["status"] == "succeeded"
        assert service.checkpoint_run(ws_id, "prepare.preflight", job_id=job_id)["status"] == "fail"
    advanced = service.advance(ws_id)
    assert advanced["status"] == "passed"
    skipped = advanced["handoff"]["skipped"]
    assert skipped == ({"prepare.preflight": "optional_preflight_failed"} if enabled else {})
    assert service.checkpoint_run(ws_id, "finish.handoff")["status"] == "pass"
    if enabled:
        assert advanced["handoff"]["checks"][-1]["status"] == "fail"
        (service.jobs.folder(job_id) / "artifact.txt").write_text("tampered")
        assert service.checkpoint_run(ws_id, "finish.handoff")["status"] == "fail"


@pytest.mark.parametrize("same_stage", [False, True])
def test_generic_adapter_consumes_a_bound_artifact(project_file, same_stage):
    practice_path = project_file.parent / "practice.yaml"
    predecessor = (
        "      next.verify: {runner: workspace, required: true, after: [source.record]}\n"
        "      next.record: {operation: consume, required: true, after: [next.verify]}\n"
        if same_stage
        else "  - id: consumes\n    name: Consumer\n    checkpoints:\n"
        "      next.record: {operation: consume, required: true}\n"
    )
    practice_path.write_text(
        "id: generic-fixture\nversion: '1'\nstages:\n"
        "  - id: produces\n    name: Producer\n    checkpoints:\n"
        "      source.record: {operation: fixture, required: true}\n" + predecessor
    )
    project_file.write_text(
        project_file.read_text().replace(
            "work = 'work.py'", "work = 'work.py'\nconsumer = 'consume.py'"
        )
        + "\n[operations.consume]\nentrypoint = 'consumer'\nargs = ['{source_artifact}', '{job_dir}']\n"
        + "[operations.consume.inputs.source_artifact]\ncheckpoint = 'source.record'\n"
        + "artifact = 'artifact.txt'\n"
    )
    consumer = project_file.parent / "source" / "consume.py"
    consumer.write_text(
        "import json, pathlib, sys\n"
        "data = pathlib.Path(sys.argv[1]).read_text()\n"
        "output = pathlib.Path(sys.argv[2]) / 'check.json'\n"
        "output.write_text(json.dumps({'passed': True, 'data': {'value': data}}))\n"
    )
    service = Service(Project.load(project_file))
    ws = service.workspace_create()
    ws_id = ws["workspace_id"]
    job_id = service.checkpoint_run(ws_id, "source.record")["job_id"]
    source_job = service.jobs.folder(job_id)
    (source_job / "release").touch()
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    assert service.checkpoint_run(ws_id, "source.record", job_id=job_id)["status"] == "pass"
    if same_stage:
        assert service.checkpoint_run(ws_id, "next.verify")["status"] == "pass"
    else:
        assert service.advance(ws_id)["status"] == "passed"

    consumer_job = service.checkpoint_run(ws_id, "next.record")["job_id"]
    assert wait_for_job(service, consumer_job)["status"] == "succeeded"
    report = service.checkpoint_run(ws_id, "next.record", job_id=consumer_job)
    assert report["data"]["value"] == "worker output"

    # Keep a real job running so the next consumer is queued with the original digest.
    blocker = service.jobs.submit(
        ws_id,
        "consumes",
        "blocker",
        "fixture",
        lambda folder: CommandPlan(
            [sys.executable, str(Path(ws["path"]) / "work.py"), str(folder)],
            ws["path"],
            (),
            "check.json",
        ),
    )
    queued = service.checkpoint_run(ws_id, "next.record")
    assert queued["status"] == "queued"
    (source_job / "artifact.txt").write_text("changed while queued")
    (service.jobs.folder(blocker["job_id"]) / "release").touch()
    assert wait_for_job(service, queued["job_id"])["status"] == "failed"
    assert not (service.jobs.folder(queued["job_id"]) / "check.json").exists()
    assert "bound input artifact changed" in service.jobs.logs(queued["job_id"], 0, 1024)["text"]


def test_only_configured_asset_may_leave_source(project_file):
    project = Project.load(project_file)
    asset_dir = project_file.parent / "external"
    asset_dir.mkdir()
    checkpoint = asset_dir / "weight.pt"
    checkpoint.write_bytes(b"checkpoint")
    (project.root / "weight.pt").symlink_to(checkpoint)
    with pytest.raises(DomainError, match="allowed directory"):
        WorkspaceManager(project).create()

    project_file.write_text(
        project_file.read_text().replace(
            "[model]",
            "asset_roots = ['external']\nlink_paths = ['weight.pt']\n[model]",
        )
    )
    metadata = WorkspaceManager(Project.load(project_file)).create()
    link = Path(metadata["path"]) / "weight.pt"
    assert link.is_symlink() and link.resolve() == checkpoint


def test_read_only_stdio_does_not_append_events(project_file, monkeypatch):
    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]
    initial = service.flow.history(ws_id, 0, 100)
    monkeypatch.setenv("QAT_MCP_READ_ONLY", "1")
    client = Client(project_file)
    try:
        tools = client.send("tools/list")["tools"]
        names = {tool["name"] for tool in tools}
        assert "qat_checkpoint_run" in names and "qat_flow_advance" not in names
        preview = client.tool(
            "qat_checkpoint_run", workspace_id=ws_id, checkpoint="prepare.workspace"
        )
        assert preview["data"]["status"] == "pass"
        assert preview["flow"]["allowed_actions"] == []
    finally:
        client.close()
    assert service.flow.history(ws_id, 0, 100) == initial


def test_queue_and_cancel_detached_jobs(project_file):
    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]
    service.checkpoint_run(ws_id, "prepare.workspace")
    service.advance(ws_id)
    service.checkpoint_run(ws_id, "finish.handoff")
    first = service.checkpoint_run(ws_id, "finish.operation")
    second = service.checkpoint_run(ws_id, "finish.operation")
    assert first["status"] == "running"
    assert second["status"] == "queued"
    service.job_cancel(second["job_id"], confirm=True)
    service.job_cancel(first["job_id"], confirm=True)
    assert service.job_status(first["job_id"])["status"] == "cancelled"
    assert service.job_status(second["job_id"])["status"] == "cancelled"


def test_signed_route_rebuilds_handoff_lineage_and_rejects_old_jobs(project_file, tmp_path):
    import shutil

    ssh_keygen = shutil.which("ssh-keygen")
    if ssh_keygen is None:
        pytest.skip("OpenSSH is required for route signature verification")
    key = tmp_path / "operator"
    subprocess.run(
        [ssh_keygen, "-q", "-t", "ed25519", "-N", "", "-f", str(key)],
        check=True,
        capture_output=True,
    )
    (tmp_path / "allowed_signers").write_text("operator " + key.with_suffix(".pub").read_text())
    project_file.write_text(
        project_file.read_text().replace(
            "[model]", 'route_allowed_signers = "allowed_signers"\nknowledge = "catalog"\n[model]'
        )
    )
    catalog = tmp_path / "catalog"
    note = catalog / "projects/fixture/training.md"
    note.parent.mkdir(parents=True)
    (catalog / "index.yaml").write_text(
        'pack_id: fixture-knowledge\nversion: "1.0"\nfiles: [{path: projects/fixture/training.md}]\n'
    )
    (catalog / "tags.yaml").write_text("projects: [fixture]\n")
    note.write_text(
        "---\nid: projects.fixture.training\ntitle: Training failure\nversion: 1\n"
        "findings: [s5_train_failed]\n---\nCheck the failed training evidence.\n"
    )
    directory = project_file.parent / "source"
    (directory / "work.py").write_text(
        "import json, pathlib, sys\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "data = {'findings': ['s5_train_failed']}\n"
        "(out / 'check.json').write_text(json.dumps({'passed': False, 'data': data}))\n"
    )
    (tmp_path / "practice.yaml").write_text(
        """id: fixture
version: '1'
stages:
  - id: s1_env_setup
    name: S1
    checkpoints:
      s1.workspace: {runner: workspace, required: true}
  - id: s2_baseline_validation
    name: S2
    checkpoints:
      s2.handoff_in: {runner: handoff, required: true}
  - id: s3_prepare_ptq
    name: S3
    checkpoints:
      s3.handoff_in: {runner: handoff, required: true}
  - id: s4_structure_smoke
    name: S4
    checkpoints:
      s4.handoff_in: {runner: handoff, required: true}
  - id: s5_qat
    name: S5
    checkpoints:
      s5.handoff_in: {runner: handoff, required: true}
      s5.train_complete: {operation: fixture, required: true}
      s5.knowledge_route: {runner: knowledge, required: false}
routes:
  - {id: t_s5_manual_to_s3, from: s5_qat, to: s3_prepare_ptq, "on": manual, diagnosis_category: s3, require_confirm: true}
  - {id: t_s5_manual_to_s4, from: s5_qat, to: s4_structure_smoke, "on": manual, diagnosis_category: s4, require_confirm: true}
"""
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]
    handoffs = []
    for checkpoint in ("s1.workspace", "s2.handoff_in", "s3.handoff_in", "s4.handoff_in"):
        assert service.checkpoint_run(workspace, checkpoint)["status"] == "pass"
        handoffs.append(service.advance(workspace)["handoff"]["handoff_id"])
    job_id = service.checkpoint_run(workspace, "s5.train_complete")["job_id"]
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    failure = service.checkpoint_run(workspace, "s5.train_complete", job_id)
    routed_failure = service.flow.history(workspace, 0, 100)[-1]
    failure_refs = routed_failure["payload"]["result"]["knowledge_refs"]
    assert routed_failure["payload"]["source_check_id"] == failure["check_id"]
    assert {entry["id"] for entry in failure_refs} == {
        "stages.s5_qat.training_failure",
        "projects.fixture.training",
    }
    assert routed_failure["payload"]["needs_agent_analysis"] is False
    service.checkpoint_run(workspace, "s5.knowledge_route")
    assert service.flow.status(workspace)["knowledge_refs"] != failure_refs
    client = Client(project_file)
    ws = {"workspace_id": workspace}
    try:
        assert client.tool("qat_flow_advance", **ws)["data"]["status"] == "blocked"
        diagnosis = client.tool(
            "qat_flow_diagnose",
            failure_checkpoint="s5.train_complete",
            category="s3",
            suspected_cause="toolchain",
            reason="Reproduce under the revised quantizer",
            **ws,
        )["data"]
        assert diagnosis["knowledge_refs"] == failure_refs
        assert diagnosis["knowledge_route_event_id"] == routed_failure["event_id"]
        assert Service(Project.load(project_file)).flow.status(workspace)["diagnosis"] == diagnosis
        common = {
            **ws,
            "diagnosis_id": diagnosis["diagnosis_id"],
            "reason": "Verify the revised quantizer",
        }
        assert (
            client.tool(
                "qat_flow_route",
                transition_id="t_s5_manual_to_s4",
                dry_run=True,
                **common,
            )["error"]["code"]
            == "invalid_argument"
        )
        request = common | {"transition_id": "t_s5_manual_to_s3"}
        preview = client.tool("qat_flow_route", dry_run=True, **request)["data"]
        proposal = preview["proposal"]
        assert proposal["evidence_ids"] == [failure["check_id"]]
        assert proposal["kept_handoff_ids"] == handoffs[:2]
        assert proposal["invalidated_handoff_ids"] == handoffs[2:]
        assert (
            client.tool("qat_flow_route", confirm=True, **request)["error"]["code"]
            == "confirmation_required"
        )
        payload = tmp_path / "proposal"
        payload.write_bytes(preview["signing_payload"].encode())
        subprocess.run(
            [ssh_keygen, "-Y", "sign", "-f", str(key), "-n", "qat-mcp-route", str(payload)],
            check=True,
            capture_output=True,
        )
        signed = request | {
            "confirm": True,
            "signer": "operator",
            "signer_token": payload.with_suffix(".sig").read_text(),
            "expires_at": proposal["expires_at"],
            "based_on_seq": proposal["based_on_seq"],
        }
        assert (
            client.tool("qat_flow_route", **(signed | {"reason": "tampered"}))["error"]["code"]
            == "confirmation_required"
        )
        routed = client.tool("qat_flow_route", **signed)
        assert routed["data"]["decision"]["signer"] == "operator"
        assert routed["flow"]["current_stage"] == "s3_prepare_ptq"
        assert routed["flow"]["attempt_id"] != failure["attempt_id"]
        assert routed["flow"]["checks"] == {}
        assert client.tool("qat_flow_route", **signed)["error"]["code"] == "stale_context"
    finally:
        client.close()

    service = Service(Project.load(project_file))
    assert service.flow.status(workspace)["current_stage"] == "s3_prepare_ptq"
    assert service.checkpoint_run(workspace, "s3.handoff_in")["status"] == "pass"
    new_s3 = service.advance(workspace)["handoff"]
    assert new_s3["previous_handoff_id"] == handoffs[1]
    assert new_s3["handoff_id"] != handoffs[2]
    assert service.checkpoint_run(workspace, "s4.handoff_in")["status"] == "pass"
    assert service.advance(workspace)["status"] == "passed"
    with pytest.raises(DomainError, match="Job is not evidence"):
        service.checkpoint_run(workspace, "s5.train_complete", job_id)


def test_finding_route_stays_blocked_until_agent_calls_it(project_file, tmp_path):
    (tmp_path / "practice.yaml").write_text(
        """id: fixture
version: '1'
stages:
  - id: s3_prepare_ptq
    name: S3
    checkpoints:
      s3.fixture: {runner: workspace, required: true}
  - id: s4_structure_smoke
    name: S4
    checkpoints:
      s4.fixture: {operation: fixture, required: true}
routes:
  - {id: t_s4_runtime_to_s3, from: s4_structure_smoke, to: s3_prepare_ptq, "on": checkpoint_failed, finding_scopes: [framework_runtime]}
"""
    )
    (tmp_path / "source/work.py").write_text(
        "import json, pathlib, sys\n"
        "document = {'passed': False, 'data': {'findings': ["
        "{'code': 's3_bn_hyperparam_mismatch', 'scope': 'framework_runtime'}]}}\n"
        "(pathlib.Path(sys.argv[1]) / 'check.json').write_text(json.dumps(document))\n"
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]
    service.checkpoint_run(workspace, "s3.fixture")
    assert service.advance(workspace)["status"] == "passed"
    with pytest.raises(DomainError, match="no current evidence"):
        service.flow.route(workspace, "t_s4_runtime_to_s3", "Check runtime")
    job = service.checkpoint_run(workspace, "s4.fixture")["job_id"]
    assert wait_for_job(service, job)["status"] == "succeeded"
    service.checkpoint_run(workspace, "s4.fixture", job)
    assert service.advance(workspace)["status"] == "blocked"
    blocked = service.flow.status(workspace)
    assert blocked["current_stage"] == "s4_structure_smoke"
    assert blocked["route_candidates"][0]["to_stage"] == "s3_prepare_ptq"
    routed = service.flow.route(workspace, "t_s4_runtime_to_s3", "Check runtime")
    assert routed["decision"]["actor"]["type"] == "agent"
    assert service.flow.status(workspace)["current_stage"] == "s3_prepare_ptq"


def small_quantonnx_graphs(onnx):
    helper = onnx.helper
    float32, uint8 = onnx.TensorProto.FLOAT, onnx.TensorProto.UINT8
    x, y, z = (helper.make_tensor_value_info(name, float32, [1]) for name in ("x", "y", "z"))
    invalid = helper.make_graph([helper.make_node("Identity", ["x"], ["z"])], "fp32", [x], [z])
    nodes, intermediates = [], []
    for prefix, input_name, output_name in (("x", "x", "xd"), ("y", "y", "yd"), ("z", "sum", "z")):
        quantized = prefix + "q"
        nodes.extend(
            [
                helper.make_node("QuantizeLinear", [input_name, "scale", "zp"], [quantized]),
                helper.make_node("DequantizeLinear", [quantized, "scale", "zp"], [output_name]),
            ]
        )
        intermediates.append(helper.make_tensor_value_info(quantized, uint8, [1]))
    nodes.insert(4, helper.make_node("Add", ["xd", "yd"], ["sum"]))
    intermediates.extend(
        helper.make_tensor_value_info(name, float32, [1]) for name in ("xd", "yd", "sum")
    )
    valid = helper.make_graph(
        nodes,
        "qdq",
        [x, y],
        [z],
        [
            helper.make_tensor("scale", float32, [], [0.1]),
            helper.make_tensor("zp", uint8, [], [0]),
        ],
        value_info=intermediates,
    )
    return valid, invalid


@pytest.mark.parametrize("declared_finding", [False, True])
def test_s6_invalid_final_export_routes_to_s4(project_file, declared_finding):
    onnx = pytest.importorskip("onnx")
    _, invalid = small_quantonnx_graphs(onnx)
    source = project_file.with_name("source")
    onnx.save(
        onnx.helper.make_model(invalid, opset_imports=[onnx.helper.make_opsetid("", 21)]),
        source / "invalid.onnx",
    )
    (source / "work.py").write_text(
        "import json, shutil, sys\n"
        "from pathlib import Path\n"
        "data = {}\n"
        "if sys.argv[1] == 'seed':\n"
        "    Path('best.pt').write_text('best')\n"
        "    artifact = 'best.pt'\n"
        "elif sys.argv[1] == 'quant_config':\n"
        "    Path('quant.json').write_text('{}')\n"
        "    artifact = 'quant.json'\n"
        "else:\n"
        "    assert Path(sys.argv[2]).read_text() == 'best'\n"
        "    assert Path(sys.argv[3]).read_text() == '{}'\n"
        "    artifact = 'final.onnx'\n"
        "    shutil.copyfile(Path(__file__).with_name('invalid.onnx'), artifact)\n"
        f"    if {declared_finding!r}: data['findings'] = ['s6_quant_spec_verify_failed']\n"
        "Path('check.json').write_text(json.dumps(dict(passed=True, data=data, artifacts=[artifact])))\n"
    )
    practice = PACKAGE_PRACTICE.read_text()
    s6 = practice.split("  - id: s6_export_final\n", 1)[1].split("  - id: s7_evaluate\n", 1)[0]
    routes = [line for line in practice.splitlines() if "id: t_s6_to_s4," in line]
    project_file.with_name("practice.yaml").write_text(
        """id: fixture
version: '1'
stages:
  - id: s3_prepare_ptq
    name: PTQ
    checkpoints:
      s3.quant_config: {operation: s3.quant_config, required: true}
  - id: s4_structure_smoke
    name: Smoke
    checkpoints:
      s4.workspace: {runner: workspace, required: true}
  - id: s5_qat
    name: Train
    checkpoints:
      s5.best_checkpoint: {operation: fixture, required: true}
"""
        + "  - id: s6_export_final\n"
        + s6
        + "routes:\n"
        + "\n".join(routes)
        + "\n"
    )
    project_file.write_text(
        project_file.read_text().replace("args = ['{job_dir}']", "args = ['seed']")
        + '\n[toolchain.axera_quant_spec]\nspec_mode = "strict"\n'
        + '\n[operations."s3.quant_config"]\nentrypoint = "work"\nargs = ["quant_config"]\n'
        + '\n[operations."export.final"]\nentrypoint = "work"\n'
        + 'args = ["export", "{best_checkpoint}", "{quant_config}"]\n'
    )
    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]
    config_job = service.checkpoint_run(ws_id, "s3.quant_config")["job_id"]
    assert wait_for_job(service, config_job)["status"] == "succeeded"
    assert service.checkpoint_run(ws_id, "s3.quant_config", config_job)["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"
    service.checkpoint_run(ws_id, "s4.workspace")
    assert service.advance(ws_id)["status"] == "passed"
    seed = service.checkpoint_run(ws_id, "s5.best_checkpoint")["job_id"]
    assert wait_for_job(service, seed)["status"] == "succeeded"
    assert service.checkpoint_run(ws_id, "s5.best_checkpoint", seed)["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"
    assert service.checkpoint_run(ws_id, "s6.handoff_in")["status"] == "pass"
    entry = service.flow.status(ws_id)["checks"]["s6.knowledge_entry"]["data"]
    assert entry["knowledge_refs"][0]["id"] == "stages.s6_export_final.entry"
    export = service.checkpoint_run(ws_id, "s6.final_export")["job_id"]
    assert wait_for_job(service, export)["status"] == "succeeded"
    failed = service.checkpoint_run(ws_id, "s6.final_export", export)
    assert failed["status"] == "fail"
    assert failed["data"]["findings"] == [
        {"code": "s6_quant_spec_verify_failed", "scope": "export_pipeline"}
    ]
    event = service.flow.history(ws_id, 0, 100)[-1]
    assert event["payload"]["source_check_id"] == failed["check_id"]
    summary = service.checkpoint_run(ws_id, "s6.knowledge_route")["data"]
    assert summary["sources"][0]["knowledge_route_event_id"] == event["event_id"]
    assert summary["sources"][0]["result"] == event["payload"]["result"]
    assert summary["knowledge_refs"][0]["id"] == "structure.quant_spec"
    (candidate,) = service.flow.status(ws_id)["route_candidates"]
    assert candidate["args_hint"]["transition_id"] == "t_s6_to_s4"
    assert candidate["to_stage"] == "s4_structure_smoke"
    routed = service.flow.route(ws_id, "t_s6_to_s4", "Review the invalid deployment graph")
    assert routed["decision"]["evidence_ids"] == [failed["check_id"]]
    assert service.flow.status(ws_id)["current_stage"] == "s4_structure_smoke"


@pytest.mark.parametrize("custom_readiness", [False, True])
def test_s4_runs_entry_diagnostics_and_handoff(project_file, custom_readiness, trusted_operator):
    onnx = pytest.importorskip("onnx")
    helper = onnx.helper
    source = project_file.parent / "source"
    valid, invalid = small_quantonnx_graphs(onnx)
    for name, graph in (("valid", valid), ("invalid", invalid)):
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
        onnx.save(model, source / f"{name}.onnx")

    practice = project_file.parent / "practice.yaml"
    definition = PACKAGE_PRACTICE.read_text()
    s4 = definition.split("  - id: s4_structure_smoke", 1)[1]
    s4 = s4.split("  - id: s5_qat", 1)[0]
    routes = [
        line
        for line in definition.splitlines()
        if "id: t_s4_runtime_to_s3," in line or "id: t_s4_export_to_s4," in line
    ]
    practice.write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: s3_prepare_ptq\n    name: S3\n    checkpoints:\n"
        "      s3.fixture: {runner: workspace, required: true}\n"
        "      s3.structure_preflight: {operation: fixture, required: false}\n"
        "      s3.quant_config: {operation: s3.quant_config, required: true}\n"
        "  - id: s4_structure_smoke"
        + s4
        + "  - id: s5_qat\n    name: S5\n    checkpoints:\n"
        + "      s5.handoff_in: {runner: handoff, required: true}\n"
        + 'routes:\n  - {id: stale_s3, from: "*", to: s3_prepare_ptq, "on": handoff_invalidated}\n'
        + "\n".join(routes)
        + "\n"
    )
    (project_file.parent / "source/work.py").write_text(
        "import hashlib, json, pathlib, shutil, sys\n"
        "folder, op = pathlib.Path(sys.argv[1]), sys.argv[2]\n"
        "source_root = pathlib.Path(__file__).parent\n"
        "data, artifacts, passed = {}, [], True\n"
        "if op == 'deferred':\n"
        "    finding = {'code': 's3_export_pipeline_contract_mismatch', "
        "'scope': 'export_pipeline', 'deferred_to_stage': 's4_structure_smoke'}\n"
        "    data = {'findings': [finding, dict(finding, workspace_digest='old')]}\n"
        "if op == 'quant_config':\n"
        "    config = folder / 'quant.json'\n"
        "    config.write_text(json.dumps({'revision': folder.name}))\n"
        "    sha256 = hashlib.sha256(config.read_bytes()).hexdigest()\n"
        "    data = {'sha256': sha256}\n"
        "    artifacts = ['quant.json']\n"
        "if op == 'structure':\n"
        "    marker = folder.parent / 'precheck_seen'\n"
        "    source = 'valid.onnx' if marker.exists() else 'invalid.onnx'\n"
        "    shutil.copyfile(source_root / source, folder / 'precheck.onnx')\n"
        "    shutil.copyfile(source_root / 'invalid.onnx', folder / 'ort_reference.onnx')\n"
        "    marker.touch()\n"
        "    data = {'onnx': {'path': 'precheck.onnx'}}\n"
        "    if source == 'invalid.onnx':\n"
        "        data['findings'] = [{'code': 's4_requant_source', 'scope': 'config',\n"
        "                             'config_scope': 'pt2e_quantizer'}]\n"
        "    artifacts = ['precheck.onnx', 'ort_reference.onnx']\n"
        "if op == 'readiness':\n"
        "    spec = json.loads(pathlib.Path(sys.argv[3]).read_text())\n"
        "    assert spec['ok'] is False and spec['violations'][0]['rule'] == '2.1'\n"
        "    data = {'findings': ['s4_requant_source']}\n"
        "if op == 'smoke':\n"
        "    marker = folder.parent / 'smoke_seen'\n"
        "    data = {'selected': {'loss': 0.25}, 'strict_reload': True}\n"
        "    if marker.exists():\n"
        "        (folder / 'smoke.pt').write_text('smoke checkpoint')\n"
        "        artifacts = ['smoke.pt']\n"
        f"    elif {custom_readiness!r}:\n"
        "        data['selected']['loss'] = None\n"
        "    marker.touch()\n"
        "if op == 'recheck':\n"
        "    assert pathlib.Path(sys.argv[4]).read_text() == 'smoke checkpoint'\n"
        "    shutil.copyfile(source_root / 'valid.onnx', folder / 'rechecked.onnx')\n"
        "    artifacts = ['rechecked.onnx']\n"
        "if op == 'compile':\n"
        "    assert pathlib.Path(sys.argv[3]).read_bytes() == (source_root / 'valid.onnx').read_bytes()\n"
        "    marker = folder.parent / 'compile_seen'\n"
        "    data = {'exit_code': 0}\n"
        "    if marker.exists():\n"
        "        (folder / 'trial.axmodel').write_text('trial axmodel')\n"
        "        artifacts = ['trial.axmodel']\n"
        "    marker.touch()\n"
        "if op in ('structure', 'smoke', 'recheck'):\n"
        "    config = pathlib.Path(sys.argv[3])\n"
        "    assert json.loads(config.read_text())['revision'] == config.parent.name\n"
        "(folder / 'check.json').write_text(json.dumps(dict(passed=passed, data=data, artifacts=artifacts)))\n"
    )
    argument = "frozen" if custom_readiness else "quant_config"
    project_file.write_text(
        project_file.read_text().replace("args = ['{job_dir}']", 'args = ["{job_dir}", "deferred"]')
        + '[operations."s3.quant_config"]\nentrypoint = "work"\n'
        + 'args = ["{job_dir}", "quant_config"]\n'
        + "".join(
            f'[operations."{operation}"]\nentrypoint = "work"\n'
            + "args = "
            + json.dumps(
                ["{job_dir}", task, f"{{{argument}}}"]
                + (["{smoke_checkpoint}"] if task == "recheck" else [])
            )
            + "\n"
            + (
                f'[operations."{operation}".inputs.frozen]\n'
                'checkpoint = "s3.quant_config"\nartifact = "quant.json"\n'
                if custom_readiness
                else ""
            )
            for operation, task in (
                ("export.precheck", "structure"),
                ("train.smoke", "smoke"),
                ("s4.structure_recheck", "recheck"),
            )
        )
        + (
            '[operations."s4.readiness_onnx"]\nentrypoint = "work"\n'
            'args = ["{job_dir}", "readiness", "{quant_spec_report}"]\n'
            if custom_readiness
            else ""
        )
        + '[operations."convert.preflight"]\nentrypoint = "work"\n'
        + 'args = ["{job_dir}", "compile", "{quant_onnx}"]\n'
        + '[toolchain.axera_quant_spec]\nspec_mode = "strict"\n'
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]

    def register(checkpoint, job_id=None):
        if job_id is None:
            job_id = service.checkpoint_run(workspace, checkpoint)["job_id"]
        assert wait_for_job(service, job_id)["status"] == "succeeded"
        return service.checkpoint_run(workspace, checkpoint, job_id)

    producer = register("s3.structure_preflight")
    source_event = service.flow.history(workspace, 0, 100)[-1]
    assert source_event["payload"]["source_check_id"] == producer["check_id"]
    service.checkpoint_run(workspace, "s3.fixture")
    config = register("s3.quant_config")
    handoff = service.advance(workspace)["handoff"]
    assert producer not in handoff["checks"]
    binding = handoff["quant_config"]
    assert binding["check_id"] == config["check_id"]
    assert binding["sha256"] == config["data"]["sha256"]
    entry = service.checkpoint_run(workspace, "s4.handoff_in")
    assert entry["status"] == "pass"
    assert entry["data"]["quant_config"] == binding
    checks = service.flow.status(workspace)["checks"]
    assert (
        checks["s4.knowledge_entry"]["data"]["knowledge_refs"][0]["id"]
        == "stages.s4_structure_smoke.entry"
    )
    deferred = checks["s4.deferred_findings"]["data"]
    (candidate,) = deferred["candidates"]
    assert candidate["source_check_id"] == producer["check_id"]
    assert candidate["knowledge_route_event_id"] == source_event["event_id"]
    assert candidate["knowledge_refs"] == source_event["payload"]["result"]["knowledge_refs"]
    assert candidate["owner_stage"] == "s4_structure_smoke"
    assert deferred["warnings"][0]["warning"] == "s4_deferred_finding_invalid"

    with pytest.raises(DomainError, match="prerequisite"):
        service.checkpoint_run(workspace, "s4.readiness_onnx")
    operations = service.adapter.configured_operations
    precheck = operations["export.precheck"]
    operations["export.precheck"] = replace(
        precheck, args=("{job_dir}", "structure", "project-local-config.json"), inputs={}
    )
    with pytest.raises(DomainError, match="required artifact"):
        service.checkpoint_run(workspace, "s4.structure")
    operations["export.precheck"] = precheck
    failed = register("s4.structure")
    assert failed["status"] == "fail"
    (candidate,) = service.flow.status(workspace)["route_candidates"]
    assert candidate["args_hint"]["transition_id"] == "t_s4_runtime_to_s3"
    report = failed["data"]["quant_spec"]
    assert report["onnx"]["path"] == "precheck.onnx"
    assert report["ok"] is False
    assert any(issue["rule"] == "2.1" for issue in report["violations"])
    with pytest.raises(DomainError, match="prerequisite"):
        service.checkpoint_run(workspace, "s4.smoke")
    diagnosis = register("s4.readiness_onnx")
    assert diagnosis["status"] == "pass"
    if not custom_readiness:
        assert diagnosis["data"]["quant_spec"] == report
    routed = service.checkpoint_run(workspace, "s4.knowledge_route")["data"]
    assert "structure.quant_spec" in {item["id"] for item in routed["knowledge_refs"]}
    assert any(item["check_id"] == diagnosis["check_id"] for item in routed["sources"])
    assert service.advance(workspace)["status"] == "blocked"

    reason = "Repair the PT2E quantizer configuration"
    service.flow.route(workspace, "t_s4_runtime_to_s3", reason)
    assert service.flow.status(workspace)["current_stage"] == "s3_prepare_ptq"
    payload = project_file.parent / "quantizer-approval"
    if custom_readiness:
        scope = {"scope": "config", "config_scope": "pt2e_quantizer", "reason": reason}
        service.patch_import(workspace, "prepare", **scope)
        package = Path(service.workspaces.get(workspace)["path"])
        (package / "quantizer.toml").write_text("enabled = true\n")
        with pytest.raises(DomainError, match="Patch scope does not match"):
            service.patch_import(workspace, "preview", scope="config", reason=reason)
        preview = service.patch_import(workspace, "preview", **scope)
        approval = sign_preview(trusted_operator, preview, payload)
        with pytest.raises(DomainError, match="signature"):
            service.patch_import(
                workspace, "import", **(scope | {"config_scope": "runtime"}), **approval
            )
        patched = service.patch_import(workspace, "import", **scope, **approval)
    else:
        diff = project_file.parent / "quantizer.diff"
        diff.write_text(
            "diff --git a/quantizer.toml b/quantizer.toml\nnew file mode 100644\n"
            "--- /dev/null\n+++ b/quantizer.toml\n@@ -0,0 +1 @@\n+enabled = true\n"
        )
        with project_file.open("a") as stream:
            stream.write(
                '\n[patch_recipes.quantizer]\nscope = "config"\n'
                'config_scope = "pt2e_quantizr"\ndiff = "quantizer.diff"\n'
            )
        with pytest.raises(DomainError, match="Invalid config_scope for patch recipe"):
            Project.load(project_file)
        project_file.write_text(project_file.read_text().replace("pt2e_quantizr", "pt2e_quantizer"))
        service = Service(Project.load(project_file))
        plan = service.patch_plan(workspace, ["quantizer"], reason)
        assert plan["config_scope"] == "pt2e_quantizer"
        preview = service.patch_apply(workspace, plan["plan_id"], dry_run=True)
        approval = sign_preview(trusted_operator, preview, payload)
        patched = service.patch_apply(workspace, plan["plan_id"], **approval)
    assert (
        preview["proposal"]["config_scope"] == patched["bundle"]["config_scope"] == "pt2e_quantizer"
    )
    assert patched["bundle"]["stage"] == "s3_prepare_ptq"
    assert service.advance(workspace)["status"] == "blocked"
    service.checkpoint_run(workspace, "s3.fixture")
    config = register("s3.quant_config")
    new_handoff = service.advance(workspace)["handoff"]
    assert new_handoff["handoff_id"] != handoff["handoff_id"]
    binding = new_handoff["quant_config"]
    assert binding["check_id"] == config["check_id"]
    assert service.checkpoint_run(workspace, "s4.handoff_in")["status"] == "pass"

    exported = service.checkpoint_run(workspace, "s4.structure")["job_id"]
    assert wait_for_job(service, exported)["status"] == "succeeded"
    exported_model = service.jobs.folder(exported) / "precheck.onnx"
    verified_bytes = exported_model.read_bytes()
    exported_model.write_bytes(b"changed after verification")
    with pytest.raises(DomainError, match="changed after verification"):
        service.checkpoint_run(workspace, "s4.structure", exported)
    exported_model.write_bytes(verified_bytes)
    structure = service.checkpoint_run(workspace, "s4.structure", exported)
    assert structure["status"] == "pass"
    assert structure["data"]["delivery_inputs"]["quant_config"] == binding
    failed_smoke = register("s4.smoke")
    assert failed_smoke["status"] == "fail"
    assert failed_smoke["data"]["findings"][0]["code"] == (
        "s4_smoke_loss_nonfinite" if custom_readiness else "s4_smoke_checkpoint_missing"
    )
    with pytest.raises(DomainError, match="prerequisite"):
        service.checkpoint_run(workspace, "s4.structure_recheck")
    smoke = register("s4.smoke")
    assert smoke["status"] == "pass"
    assert smoke["data"]["delivery_inputs"]["quant_config"] == binding
    recheck = register("s4.structure_recheck")
    assert recheck["status"] == "pass"
    assert recheck["data"]["delivery_inputs"]["quant_config"] == binding
    weight = recheck["data"]["delivery_inputs"]["smoke_checkpoint"]
    assert weight["check_id"] == smoke["check_id"]
    assert weight["sha256"] == smoke["data"]["delivery_outputs"]["smoke_checkpoint"]["sha256"]
    failed_compile = register("s4.pulsar2_compile")
    assert failed_compile["status"] == "fail"
    assert failed_compile["data"]["findings"][0]["code"] == "s4_axmodel_missing"
    assert service.advance(workspace)["status"] == "blocked"
    compiled = register("s4.pulsar2_compile")
    assert compiled["status"] == "pass"
    assert compiled["data"]["delivery_outputs"]["preflight_axmodel"]["path"] == "trial.axmodel"
    renewed = service.checkpoint_run(workspace, "s4.knowledge_route")["data"]
    assert renewed["sources"] == []
    advanced = service.advance(workspace)
    assert advanced["status"] == "passed"
    assert advanced["handoff"]["quant_config"] == binding
    assert {item["checkpoint"] for item in advanced["handoff"]["checks"]} == {
        "s4.handoff_in",
        "s4.structure",
        "s4.smoke",
        "s4.structure_recheck",
        "s4.pulsar2_compile",
    }
    s5_entry = service.checkpoint_run(workspace, "s5.handoff_in")
    assert s5_entry["status"] == "pass"
    assert s5_entry["data"]["quant_config"] == binding

    if not custom_readiness:
        path = service.project.state_dir / binding["path"]
        path.write_text('{"revision": "changed after handoff"}')
        decision = service.flow.route(workspace, "stale_s3", "Re-freeze the changed configuration")
        assert decision["decision"]["to_stage"] == "s3_prepare_ptq"
        service.checkpoint_run(workspace, "s3.fixture")
        new_config = register("s3.quant_config")
        updated = service.advance(workspace)["handoff"]["quant_config"]
        assert updated["check_id"] == new_config["check_id"] != binding["check_id"]
        assert updated["sha256"] != binding["sha256"]
        assert service.checkpoint_run(workspace, "s4.handoff_in")["data"]["quant_config"] == updated
        with pytest.raises(DomainError, match="Job is not evidence"):
            service.checkpoint_run(workspace, "s4.structure", exported)
        renewed = register("s4.structure")
        assert renewed["status"] == "pass"
        assert renewed["data"]["delivery_inputs"]["quant_config"] == updated


@pytest.mark.parametrize("action", ["waive", "force"])
def test_signed_gate_exception_preserves_fail_and_other_checks(
    project_file, trusted_operator, action
):
    project_file.with_name("practice.yaml").write_text("""
id: fixture
version: "1"
stages:
  - id: s3_prepare_ptq
    name: PT2E
    checkpoints:
      s3.graph_alignment: {operation: fixture, required: true, forceable: true, waivable: true}
      s3.ptq_baseline: {runner: workspace, required: true, after: [s3.graph_alignment]}
  - id: downstream
    name: Verify
    checkpoints:
      downstream.handoff: {runner: handoff, required: true}
""")
    project_file.with_name("source").joinpath("work.py").write_text(
        "from pathlib import Path\nPath('check.json').write_text('{\"passed\":false}')\n"
    )
    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]
    job_id = service.checkpoint_run(ws_id, "s3.graph_alignment")["job_id"]
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    failed = service.checkpoint_run(ws_id, "s3.graph_alignment", job_id)
    with pytest.raises(DomainError, match="prerequisite"):
        service.checkpoint_run(ws_id, "s3.ptq_baseline")
    args = {"checkpoints": ["s3.graph_alignment"], "reason": "Reviewed residual"}
    if action == "waive":
        args["acceptance"] = "Retain the failed alignment report"
    preview = service.flow.gate_approval(action, ws_id, dry_run=True, **args)
    signed = sign_preview(trusted_operator, preview, trusted_operator.with_name("proposal"))
    with pytest.raises(DomainError, match="signature did not match"):
        service.flow.gate_approval(action, ws_id, **(args | {"reason": "Changed"}), **signed)
    assert service.flow.gate_approval(action, ws_id, **args, **signed)["status"] == "recorded"
    gate = service.flow.status(ws_id)["gate"]
    assert gate["exceptions"] == {"s3.graph_alignment": action}
    assert gate["failed"] == ["s3.graph_alignment"]
    assert gate["missing"] == ["s3.ptq_baseline"]
    assert service.advance(ws_id)["status"] == "blocked"
    service.checkpoint_run(ws_id, "s3.ptq_baseline")
    handoff = service.advance(ws_id)["handoff"]
    assert failed in handoff["checks"] and failed["status"] == "fail"
    assert handoff["approvals"]["s3.graph_alignment"]["actor"] == {"type": "human"}
    assert service.checkpoint_run(ws_id, "downstream.handoff")["status"] == "pass"


def test_registered_recipe_plan_apply_and_revert(project_file, trusted_operator):
    project_file.with_name("practice.yaml").write_text("""
id: fixture
version: "1"
stages:
  - id: s3_prepare_ptq
    name: PT2E
    checkpoints:
      s3.workspace: {runner: workspace, required: true}
  - id: downstream
    name: Verify
    checkpoints:
      downstream.handoff: {runner: handoff, required: true}
""")
    source = project_file.with_name("source")
    (source / "model.py").write_text("value = 1\n")
    project_file.with_name("recipe.diff").write_text(
        "diff --git a/model.py b/model.py\n--- a/model.py\n+++ b/model.py\n"
        "@@ -1 +1 @@\n-value = 1\n+value = 2\n"
    )
    project_file.write_text(
        project_file.read_text()
        + """
[patch_recipes.adjust]
scope = "framework_runtime"
diff = "recipe.diff"
"""
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()
    ws_id, pkg = workspace["workspace_id"], Path(workspace["path"])
    plan = service.patch_plan(ws_id, ["adjust"], "Update runtime")
    assert (pkg / "model.py").read_text() == "value = 1\n"
    preview = service.patch_apply(ws_id, plan["plan_id"], dry_run=True)
    signed = sign_preview(trusted_operator, preview, source.parent / "recipe-apply")
    applied = service.patch_apply(ws_id, plan["plan_id"], **signed)["bundle"]
    assert (pkg / "model.py").read_text() == "value = 2\n"
    assert (source / "model.py").read_text() == "value = 1\n"
    service.checkpoint_run(ws_id, "s3.workspace")
    service.advance(ws_id)
    assert service.checkpoint_run(ws_id, "downstream.handoff")["status"] == "pass"
    preview = service.patch_revert(ws_id, applied["patch_id"], "Revert runtime", dry_run=True)
    signed = sign_preview(trusted_operator, preview, source.parent / "recipe-revert")
    reverted = service.patch_revert(ws_id, applied["patch_id"], "Revert runtime", **signed)[
        "bundle"
    ]
    assert reverted["reverts_patch"] == applied["patch_id"]
    assert (pkg / "model.py").read_text() == "value = 1\n"
    flow = service.flow.status(ws_id)
    assert flow["current_stage"] == "s3_prepare_ptq"
    assert flow["checks"] == {}


def test_request_hash_cache_rechecks_changed_files_and_request_boundaries(tmp_path, monkeypatch):
    import os
    import time

    from qat_mcp.core import store

    original = hashlib.file_digest
    reads = []

    def count(handle, algorithm):
        reads.append(handle.name)
        return original(handle, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", count)
    path = tmp_path / "artifact"
    path.write_bytes(b"old")
    original_stat = path.stat()
    # The stable-cache branch uses an older file. A newly written file bypasses it.
    instant = time.time_ns()
    monkeypatch.setattr(store.time, "time_ns", lambda: instant + 2_000_000_000)
    with file_hash_request():
        first = file_hash(path)
        assert file_hash(path) == first
        assert len(reads) == 1
        monkeypatch.setattr(store.time, "time_ns", lambda: instant)
        path.write_bytes(b"new")
        os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        assert file_hash(path) != first
        assert len(reads) == 2
    with file_hash_request():
        assert file_hash(path) != first
        assert len(reads) == 3


@pytest.mark.parametrize(("board", "warm_start"), [(True, True), (False, False)])
def test_delivery_binds_weight_graph_config_and_axmodel(project_file, board, warm_start):
    final_stages = (
        PACKAGE_PRACTICE.read_text().split("  - id: s5_qat\n", 1)[1].split("\nroutes:", 1)[0]
    )
    project_file.with_name("practice.yaml").write_text(
        """
id: fixture
version: "1"
stages:
  - id: s2_baseline_validation
    name: Baseline
    checkpoints:
      s2.dataset: {operation: s2.dataset, required: true, dataset_coverage: splits}
      s2.baseline: {operation: eval.float, required: true}
  - id: s3_prepare_ptq
    name: PTQ
    checkpoints:
      s3.quant_config: {operation: s3.quant_config, required: true}
      s3.ptq_baseline: {operation: s3.ptq_baseline, required: true, after: [s3.quant_config], artifact_inputs: [quant_config]}
  - id: s4_structure_smoke
    name: Smoke
    checkpoints:
      s4.handoff_in: {runner: handoff, required: true}
      s4.workspace: {runner: workspace, required: true}
"""
        + "  - id: s5_qat\n"
        + final_stages
        + '\nroutes:\n  - {id: refresh_config, from: "*", to: s3_prepare_ptq, "on": handoff_invalidated}\n'
        + '  - {id: review_s7, from: s7_evaluate, to: s7_evaluate, "on": manual, diagnosis_category: s7, require_confirm: true}\n'
    )
    source = project_file.with_name("source")
    dataset_dir = project_file.with_name("fixture-dataset")
    dataset_dir.mkdir()
    onnx = pytest.importorskip("onnx")
    import numpy as np

    graph, _ = small_quantonnx_graphs(onnx)
    graph.initializer[0].CopyFrom(
        onnx.numpy_helper.from_array(np.array(0.1, dtype=np.float32), name="scale")
    )
    onnx.save(
        onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)]),
        source / "reference.onnx",
        save_as_external_data=True,
        location="weights.data",
        size_threshold=0,
    )
    source.joinpath("work.py").write_text(
        "from pathlib import Path\nimport json, shutil, sys\n"
        "kind, *inputs = sys.argv[1:]\n"
        f"warm = {warm_start!r}\n"
        "expected = {\n"
        f"    's2.dataset': [{str(dataset_dir)!r}],\n"
        "    's3.ptq_baseline': ['quant'],\n"
        "    'train.formal': ['ptq', 'quant', 'training'] if warm else ['fp32', 'quant'],\n"
        "    's5.best_checkpoint': ['best'],\n"
        "    'export.final': ['best', 'quant'], 'eval.qat': ['best', 'quant'],\n"
        "    's6.output_contract': ['onnx'], 'eval.convert': ['onnx'], 's6.structure': ['onnx'],\n"
        "    'export.pulsar2_config': ['onnx'], 'convert.final': ['onnx', 'config'], 'simulate': ['axmodel'],\n"
        "}\n"
        "reference = Path(__file__).with_name('reference.onnx')\n"
        "def identify(path):\n"
        "    path = Path(path)\n"
        "    if path.is_dir():\n"
        "        return str(path)\n"
        "    if path.suffix == '.onnx':\n"
        "        assert path.read_bytes() == reference.read_bytes()\n"
        "        return 'onnx'\n"
        "    if path.name == 'quant.json':\n"
        "        assert json.loads(path.read_text())['revision'] == path.parent.name\n"
        "        return 'quant'\n"
        "    if path.name == 'training_config.json':\n"
        "        assert path.parent == Path.cwd()\n"
        "        config = json.loads(path.read_text())\n"
        "        assert config['lr'] == 0.0001 and config['epochs'] == 50 and config['mosaic'] is False\n"
        "        return 'training'\n"
        "    return path.read_text()\n"
        "assert [identify(path) for path in inputs] == expected.get(kind, [])\n"
        "artifacts = []\n"
        "outputs = {'eval.float': ('base.pt', 'fp32'), 's3.ptq_baseline': ('ptq.pt', 'ptq'),\n"
        "   's3.quant_config': ('quant.json', json.dumps({'revision': Path.cwd().name})),\n"
        "   's5.best_checkpoint': ('best.pt', 'best'), 'export.final': ('final.onnx', 'onnx'),\n"
        "   'export.pulsar2_config': ('pulsar2.json', 'config'), 'convert.final': ('release.axmodel','axmodel')}\n"
        "if kind in outputs:\n"
        "    name, body = outputs[kind]\n"
        "    if kind == 'export.final':\n"
        "        shutil.copyfile(reference, name)\n"
        "        shutil.copyfile(reference.with_name('weights.data'), 'weights.data')\n"
        "        artifacts.append('weights.data')\n"
        "    else:\n"
        "        Path(name).write_text(body)\n"
        "    artifacts.append(name)\n"
        "data = {'metrics': {'accuracy': 0.9}}\n"
        "def evidence(field, filename, document):\n"
        "    Path(filename).write_text(json.dumps(document))\n"
        "    artifacts.append(filename)\n"
        "    data[field] = filename\n"
        "train, val = ['t1', 't2'], ['v1', 'v2']\n"
        "if kind == 'eval.float':\n"
        "    data.update(protocol='test-v1')\n"
        "if kind == 'eval.qat':\n"
        "    data = {'metrics': {'accuracy': 0.875, 'samples': 2}, 'protocol': 'test-v1'}\n"
        "    evidence('coverage_manifest', 'samples.json', {'sample_ids': val})\n"
        "if kind == 'simulate':\n"
        "    data.update(protocol='test-v1', metrics={'accuracy': 0.9, 'samples': 2})\n"
        "    seen = Path.cwd().parent / 'sim_coverage_seen'\n"
        "    evidence('coverage_manifest', 'samples.json', {'sample_ids': val if seen.exists() else val[:1]})\n"
        "    seen.touch()\n"
        "if kind == 'train.formal':\n"
        "    if warm:\n"
        "        data['training_config_actual'] = {'lr': json.loads(Path(inputs[-1]).read_text())['lr']}\n"
        "    root = Path.cwd().parent\n"
        "    seen = root / 'trained_once'\n"
        "    early = {'epoch': 2, 'step': 8} if warm else {'step': 8}\n"
        "    late = {'epoch': 4, 'step': 16} if warm else {'step': 16}\n"
        "    Path('early.pt').write_text('best')\n"
        "    Path('late.pt').write_text('late')\n"
        "    artifacts = ['early.pt', 'late.pt']\n"
        "    data['best_selection'] = {\n"
        "        'selected_metric': 'accuracy' if warm else 'loss',\n"
        "        'direction': 'max' if warm else 'min',\n"
        "        'selected_checkpoint': 'early.pt' if seen.exists() else 'late.pt',\n"
        "        'candidates': [dict(late, checkpoint='late.pt', metric=0.9),\n"
        "                       dict(early, checkpoint='early.pt', metric=0.9)],\n"
        "    }\n"
        "    data.update(epochs=4, protocol='test-v1')\n"
        "    incomplete = (root / 'incomplete_selection').exists()\n"
        "    evidence('coverage_manifest', 'coverage.json', {\n"
        "        'training': [dict(epoch=epoch, sample_ids=train) for epoch in range(1, 5)],\n"
        "        'selection': [dict(checkpoint='early.pt', sample_ids=val),\n"
        "                       dict(checkpoint='late.pt', sample_ids=val[:1] if incomplete else val)]})\n"
        "    if not incomplete:\n"
        "        seen.touch()\n"
        "if kind == 's5.best_checkpoint':\n"
        "    seen = Path.cwd().parent / 'best_checks'\n"
        "    count = int(seen.read_text()) if seen.exists() else 0\n"
        "    if count == 0:\n"
        "        artifacts = []\n"
        "    if count == 2:\n"
        "        Path('best.pt').write_text('different weights')\n"
        "    seen.write_text(str(count + 1))\n"
        "if kind == 's2.dataset':\n"
        "    data = {'split': 'test'}\n"
        "    evidence('dataset_manifest', 'splits.json', {'train': train, 'validation': val, 'validation_protocol': 'test-v1'})\n"
        "if kind == 's3.ptq_baseline':\n"
        "    ptq = dict(verdict='acceptable' if warm else 'qat_required', warm_start=warm)\n"
        "    if warm:\n"
        "        data = {'ptq_result': dict(ptq, ptq_metrics={'accuracy': 0.89})}\n"
        "    else:\n"
        "        data = dict(ptq, ptq={'accuracy': 0.89})\n"
        "if kind == 'convert.final':\n"
        "    seen = Path.cwd().parent / 'axmodel_checks'\n"
        "    count = int(seen.read_text()) if seen.exists() else 0\n"
        "    if count == 0:\n"
        "        artifacts = []\n"
        "    elif count == 1:\n"
        "        Path('release.axmodel').write_bytes(b'')\n"
        "    elif count == 2:\n"
        "        data['axmodel_sha256'] = '0' * 64\n"
        "    seen.write_text(str(count + 1))\n"
        "Path('check.json').write_text(json.dumps(dict(passed=True, data=data, artifacts=artifacts)))\n"
    )
    options = {
        "s2.dataset": ["{dataset}"],
        "eval.float": [],
        "s3.quant_config": [],
        "s3.ptq_baseline": ["{quant_config}"],
        "train.formal": ["{init_checkpoint}", "{quant_config}"]
        + (["{training_config}"] if warm_start else []),
        "s5.best_checkpoint": ["{selected_weights}"],
        "eval.qat": ["{best_checkpoint}", "{quant_config}" if warm_start else "{frozen_config}"],
        "export.final": ["{best_checkpoint}", "{quant_config}"],
        "s6.output_contract": ["{quant_onnx}"],
        "eval.convert": ["{quant_onnx}"],
        "s6.structure": ["{quant_onnx}"],
        "export.pulsar2_config": ["{quant_onnx}"],
        "convert.final": ["{quant_onnx}", "{pulsar2_config}"],
        "simulate": ["{axmodel}"],
    }
    project_file.write_text(
        project_file.read_text()
        .split("[operations.fixture]", 1)[0]
        .replace("root = 'source'\n", "root = 'source'\ndataset = 'fixture-dataset'\n")
        + ("\n[profile.training_config]\nlr = 0.0001\nmosaic = false\n" if warm_start else "")
        + f'\n[profile.s7]\nmode = "auto"\nboard_available = {str(board).lower()}\nprotocol = "test-v1"\n'
        + "[profile.s7.minimum_metrics]\naccuracy = 0.8\n"
        + "".join(
            f'[operations."{op}"]\nentrypoint = "work"\nargs = {json.dumps([op, *args])}\n'
            for op, args in options.items()
        )
        + (
            '[operations."eval.qat".inputs.frozen_config]\n'
            'checkpoint = "s3.quant_config"\nartifact = "quant.json"\n'
            if not warm_start
            else ""
        )
        + '[operations."s5.best_checkpoint".inputs.selected_weights]\n'
        + 'checkpoint = "s5.train_complete"\nartifact = "early.pt"\n'
    )
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()
    ws_id = workspace["workspace_id"]

    def run(checkpoint, status="pass"):
        job_id = service.checkpoint_run(ws_id, checkpoint)["job_id"]
        assert wait_for_job(service, job_id)["status"] == "succeeded", service.jobs.logs(
            job_id, 0, 2048
        )
        result = service.checkpoint_run(ws_id, checkpoint, job_id)
        assert result["status"] == status, result
        return result

    dataset = run("s2.dataset")
    baseline = run("s2.baseline")
    s2 = service.advance(ws_id)["handoff"]
    assert s2["dataset"]["check_id"] == dataset["check_id"]
    assert s2["dataset"]["data"]["dataset_path"] == str(dataset_dir)
    assert s2["fp32_reference"]["check_id"] == baseline["check_id"]
    assert s2["fp32_reference"]["data"]["metrics"] == {"accuracy": 0.9}
    run("s3.quant_config")
    ptq = run("s3.ptq_baseline")
    s3 = service.advance(ws_id)["handoff"]
    original_config = s3["quant_config"]
    if not warm_start:
        (service.project.state_dir / original_config["path"]).write_text("{}")
        service.flow.route(ws_id, "refresh_config", "Freeze the updated quantization configuration")
        run("s3.quant_config")
        ptq = run("s3.ptq_baseline")
        s3 = service.advance(ws_id)["handoff"]
        assert s3["quant_config"]["sha256"] != original_config["sha256"]
        assert s3["quant_config"]["check_id"] != original_config["check_id"]
    config_binding = s3["quant_config"]
    assert ptq["data"]["delivery_inputs"]["quant_config"] == config_binding
    assert s3["ptq"]["check_id"] == ptq["check_id"]
    assert s3["ptq"]["ptq_metrics"] == {"accuracy": 0.89}
    summary = {key: s3[key] for key in ("dataset", "fp32_reference", "ptq", "quant_config")}
    assert summary["dataset"] == s2["dataset"]
    assert summary["fp32_reference"] == s2["fp32_reference"]
    s4_input = service.checkpoint_run(ws_id, "s4.handoff_in")["data"]
    assert s4_input.pop("handoff_id") == s3["handoff_id"]
    assert s4_input == summary
    service.checkpoint_run(ws_id, "s4.workspace")
    s4 = service.advance(ws_id)["handoff"]
    assert {key: s4[key] for key in summary} == summary
    s5_input = service.checkpoint_run(ws_id, "s5.handoff_in")["data"]
    assert s5_input.pop("handoff_id") == s4["handoff_id"]
    assert s5_input == summary
    marker = Path(workspace["path"]).parent / "jobs" / "incomplete_selection"
    marker.touch()
    incomplete = run("s5.train_complete", "fail")
    assert incomplete["data"]["evidence"]["reason"] == "dataset_coverage_invalid"
    if warm_start:
        fallback = incomplete["data"]["training_config"]
        assert fallback["advice_check_id"] is None
        pack = service.knowledge.pack
        entry_id = "stages.s5_qat.entry"
        entry = service.knowledge.entries[entry_id]
        assert fallback["knowledge_provenance"] == {
            "query_id": service.knowledge_search(
                stage="s5_qat",
                subflow="s5.knowledge_route",
                checkpoint="s5.knowledge_route",
                project_tags=[service.project.id],
                model_tags=[service.project.model["id"]],
            )["query_id"],
            "knowledge_pack": pack,
            "packs": [pack],
            "entry_versions": {entry_id: entry.version},
        }
    assert service.advance(ws_id)["status"] == "blocked"
    marker.unlink()
    if warm_start:
        advice = service.checkpoint_run(ws_id, "s5.train_advice")
        assert advice["status"] == "pass"
        job_id = service.checkpoint_run(ws_id, "s5.train_complete")["job_id"]
        assert wait_for_job(service, job_id)["status"] == "succeeded"
        snapshot = service.jobs.folder(job_id) / "training_config.json"
        original = snapshot.read_bytes()
        snapshot.write_bytes(b"{}")
        with pytest.raises(DomainError) as changed:
            service.checkpoint_run(ws_id, "s5.train_complete", job_id)
        assert changed.value.code == "stale_context"
        snapshot.write_bytes(original)
        new_pack = pack | {"version": "2.0.0"}
        service.knowledge = replace(
            service.knowledge,
            pack=new_pack,
            packs=[new_pack],
            entries=service.knowledge.entries | {entry_id: replace(entry, version=2)},
        )
        updated_advice = service.checkpoint_run(ws_id, "s5.train_advice")
        assert updated_advice["check_id"] != advice["check_id"]
        revised = updated_advice["data"]["knowledge_provenance"]
        assert revised["knowledge_pack"] == new_pack
        assert revised["entry_versions"] == {entry_id: 2}
        trained = service.checkpoint_run(ws_id, "s5.train_complete", job_id)
        assert trained["status"] == "pass"
    else:
        trained = run("s5.train_complete")
    training_data = trained["data"]
    training_plan = service.jobs.get(training_data["job_id"])["plan"]
    assert training_data["training_config_bound"] is warm_start
    if warm_start:
        binding = training_data["training_config"]
        snapshot = service.project.state_dir / binding["path"]
        assert binding["advice_check_id"] == advice["check_id"]
        assert (
            binding["sha256"] == file_hash(snapshot) == training_plan["input_hashes"][str(snapshot)]
        )
        assert json.loads(snapshot.read_text()) == advice["data"]["suggested_training_config"]
        assert (
            hash_value(json.loads(snapshot.read_text())) == advice["data"]["training_config_sha256"]
        )
        assert binding["sources"] == advice["data"]["training_config_sources"]
        assert binding["conflicts"] == advice["data"]["conflicts"]
        assert binding["knowledge_provenance"] == advice["data"]["knowledge_provenance"]
        assert binding["knowledge_provenance"] == fallback["knowledge_provenance"]
        assert binding["knowledge_provenance"] != revised
        assert binding == training_plan["training_config"]
        assert training_data["training_config_actual"] == {"lr": 0.0001}
        assert any(
            ref["path"] == binding["path"] and ref["sha256"] == binding["sha256"]
            for ref in trained["evidence_refs"]
        )
    else:
        assert training_plan["training_config"] is None
        assert "training_config" not in training_data
        assert not (service.jobs.folder(training_data["job_id"]) / "training_config.json").exists()
    assert trained["data"]["validated_coverage"]["dataset_check_id"] == dataset["check_id"]
    assert trained["data"]["delivery_inputs"]["quant_config"] == config_binding
    assert trained["data"]["delivery_inputs"]["init_checkpoint"]["init_source"] == (
        "ptq" if warm_start else "fp32"
    )
    missing_best = run("s5.best_checkpoint", "fail")
    assert missing_best["data"]["findings"][0]["code"] == "s5_best_checkpoint_missing"
    later_best = run("s5.best_checkpoint", "fail")
    assert "earliest epoch or step" in later_best["data"]["findings"][0]["message"]
    assert service.advance(ws_id)["status"] == "blocked"
    run("s5.train_complete")
    wrong_best = run("s5.best_checkpoint", "fail")
    assert "differs from" in wrong_best["data"]["findings"][0]["message"]
    best = run("s5.best_checkpoint")
    assert best["data"]["best_selection"]["selected_checkpoint"] == "early.pt"
    operations = service.adapter.configured_operations
    evaluation = operations["eval.qat"]
    operations["eval.qat"] = replace(
        evaluation,
        args=("eval.qat", "{best_checkpoint}", "{workspace}/local-quant.json"),
        inputs={},
    )
    with pytest.raises(DomainError, match="required artifact") as blocked:
        service.checkpoint_run(ws_id, "s5.qat_eval")
    assert blocked.value.details["role"] == "quant_config"
    operations["eval.qat"] = evaluation
    evaluated = run("s5.qat_eval")
    bindings = evaluated["data"]["delivery_inputs"]
    assert bindings["quant_config"] == config_binding
    assert bindings["best_checkpoint"]["check_id"] == best["check_id"]
    s5 = service.advance(ws_id)["handoff"]
    best_binding = s5["best_checkpoint"]
    assert best_binding == bindings["best_checkpoint"]
    assert best_binding["path"].endswith("/best.pt")
    summary["best_checkpoint"] = best_binding
    assert "s5.best_selection" not in {check["checkpoint"] for check in s5["checks"]}
    assert {key: s5[key] for key in summary} == summary
    s6_input = service.checkpoint_run(ws_id, "s6.handoff_in")["data"]
    assert s6_input.pop("handoff_id") == s5["handoff_id"]
    assert s6_input == summary
    adapter = service.adapter
    original = adapter.configured_operations["export.final"]
    adapter.configured_operations["export.final"] = replace(original, args=("export.final",))
    with pytest.raises(DomainError, match="required artifact"):
        service.checkpoint_run(ws_id, "s6.final_export")
    adapter.configured_operations["export.final"] = original
    export = run("s6.final_export")
    assert export["data"]["delivery_inputs"]["best_checkpoint"] == best_binding
    assert export["data"]["delivery_inputs"]["quant_config"] == config_binding
    assert "weights.data" in export["data"]["quant_spec"]["inputs"]
    for code in (
        "s6.output_contract",
        "s6.convert_metrics",
        "s6.structure",
        "s6.pulsar2_config",
    ):
        result = run(code)
        assert result["data"]["delivery_inputs"]["quant_onnx"]["check_id"] == export["check_id"]
    for finding in ("s6_axmodel_missing", "s6_axmodel_missing", "s6_axmodel_hash_mismatch"):
        failed = run("s6.convert_axmodel", "fail")
        assert failed["data"]["findings"][0]["code"] == finding
        assert service.advance(ws_id)["status"] == "blocked"
    compiled = run("s6.convert_axmodel")
    output = compiled["data"]["delivery_outputs"]["axmodel"]
    axmodel = service.jobs.folder(compiled["data"]["job_id"]) / output["path"]
    assert output["path"] == "release.axmodel"
    assert output["sha256"] == file_hash(axmodel)
    plan = service.jobs.get(compiled["data"]["job_id"])["plan"]
    weights = service.jobs.folder(export["data"]["job_id"]) / "weights.data"
    assert plan["input_hashes"][str(weights)] == file_hash(weights)
    s6 = service.advance(ws_id)["handoff"]
    delivery = s6["delivery"]
    assert s6["axmodel"] == delivery["artifacts"]["axmodel"]
    assert s6["axmodel"]["check_id"] == compiled["check_id"]
    assert s6["axmodel"]["sha256"] == output["sha256"]
    assert delivery["status"] == "core_delivered"
    assert service.flow.status(ws_id)["delivery_status"] == "core_delivered"
    assert service.flow.status(ws_id)["delivery"]["s7_status"] == "not_run"
    s7_input = service.checkpoint_run(ws_id, "s7.handoff_in")["data"]
    assert s7_input.pop("handoff_id") == s6["handoff_id"]
    assert s7_input == summary | {"axmodel": s6["axmodel"]}
    mode = service.checkpoint_run(ws_id, "s7.select_eval_mode")
    assert mode["data"]["resolved_mode"] == ("board" if board else "simulation")
    assert service.advance(ws_id)["status"] == "blocked"
    pending = service.flow.status(ws_id)["delivery"]
    assert pending["s7_status"] == "blocked"
    assert pending["report_id"] == delivery["report_id"]
    assert pending["report_sha256"] == hash_value(
        {key: value for key, value in pending.items() if key != "report_sha256"}
    )
    assert delivery["s7_status"] == "not_run"
    if board:
        with pytest.raises(DomainError, match="selected mode"):
            service.checkpoint_run(ws_id, "s7.sim_result")
        board_dir = Path(workspace["path"]).parent / "artifacts/board"
        board_dir.mkdir(parents=True)
        artifact = board_dir / "report.json"
        artifact.write_text('{"sample_ids": ["v1", "v2"]}')
        params = {
            "workspace_id": ws_id,
            "checkpoint": "s7.board_result",
            "provenance": "external",
            "metrics": {"accuracy": 0.9, "samples": 2},
            "device": "AX650",
            "protocol": "test-v1",
            "artifact_refs": [{"path": artifact.name, "sha256": file_hash(artifact)}],
            "coverage_manifest": artifact.name,
        }
        with pytest.raises(DomainError, match="delivered AXModel"):
            service.checkpoint_record(**params, axmodel_sha256="0" * 64)
        measured = delivery["artifacts"]["axmodel"]["sha256"]
        subset = board_dir / "subset.json"
        subset.write_text('{"sample_ids": ["v1"]}')
        failed = service.checkpoint_record(
            **(
                params
                | {
                    "coverage_manifest": subset.name,
                    "artifact_refs": [{"path": subset.name, "sha256": file_hash(subset)}],
                }
            ),
            axmodel_sha256=measured,
        )
        assert failed["data"]["evidence"]["reason"] == "dataset_coverage_invalid"
        assert service.advance(ws_id)["status"] == "blocked"
        failed = service.checkpoint_record(
            **(params | {"metrics": {"accuracy": 0.7, "samples": 2}}), axmodel_sha256=measured
        )
        assert failed["status"] == "fail"
        source_event = service.flow.history(ws_id, 0, 100)[-1]
        service.checkpoint_run(ws_id, "s7.knowledge_route")
        diagnosis = service.flow.diagnose(
            ws_id, "s7.board_result", "s7", "evaluation_protocol", "Check the board evaluation"
        )
        assert diagnosis["failure_check_id"] == failed["check_id"]
        assert diagnosis["knowledge_route_event_id"] == source_event["event_id"]
        assert diagnosis["knowledge_refs"] == source_event["payload"]["result"]["knowledge_refs"]
        assert "stages.s7_evaluate.evaluation_metrics" in {
            item["id"] for item in diagnosis["knowledge_refs"]
        }
        assert service.advance(ws_id)["status"] == "blocked"
        assert service.flow.status(ws_id)["delivery_status"] == "core_delivered"
        assert (
            Service(Project.load(project_file)).flow.status(ws_id)["delivery"]["s7_status"]
            == "failed"
        )
        retried = service.retry(ws_id, "Repeat the board measurement")
        assert retried["delivery"] == delivery
        assert service.checkpoint_run(ws_id, "s7.handoff_in")["status"] == "pass"
        assert service.checkpoint_run(ws_id, "s7.select_eval_mode")["status"] == "pass"
        checkpoint = service.checkpoint_record(**params, axmodel_sha256=measured)
        assert checkpoint["status"] == "pass"
    else:
        partial = run("s7.sim_result", "fail")
        assert partial["data"]["evidence"]["reason"] == "dataset_coverage_invalid"
        assert service.advance(ws_id)["status"] == "blocked"
        run("s7.sim_result")
    report = service.advance(ws_id)["handoff"]["delivery"]
    assert report["status"] == ("board_verified" if board else "sim_verified")
    assert report["axmodel"] == delivery["artifacts"]["axmodel"]
    assert report["fp32_reference"]["check_id"] == baseline["check_id"]
    assert report["fp32_reference"]["evidence_refs"] == baseline["evidence_refs"]
    assert report["fp32_reference"]["metrics"] == {"accuracy": 0.9}
    assert report["qat_reference"]["check_id"] == evaluated["check_id"]
    assert report["qat_reference"]["metrics"] == {"accuracy": 0.875, "samples": 2}
    assert report["validation_coverage"]["dataset_check_id"] == dataset["check_id"]
    assert report["comparisons"]["fp32"] == {"status": "compared", "delta": {"accuracy": 0.0}}
    assert report["comparisons"]["qat"]["delta"]["accuracy"] == pytest.approx(0.025)
    assert (
        Service(Project.load(project_file)).flow.status(ws_id)["delivery_status"]
        == report["status"]
    )
    weights = service.jobs.folder(export["data"]["job_id"]) / "weights.data"
    weights.write_bytes(b"changed")
    assert (
        Service(Project.load(project_file)).flow.status(ws_id)["delivery_status"] == "in_progress"
    )


def test_quant_spec_worker_hashes_without_file_digest_and_reports_errors(
    tmp_path, monkeypatch, capsys
):
    import hashlib

    from qat_mcp.adapters import quant_spec_worker

    sample = tmp_path / "model.onnx"
    sample.write_bytes(b"onnx-bytes" * 16)
    expected = hashlib.sha256(sample.read_bytes()).hexdigest()
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    assert quant_spec_worker.file_hash(sample) == expected

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "check.json").write_text("{}\n", encoding="utf-8")

    def boom(*args, **kwargs):
        raise AttributeError("simulated 3.10 failure")

    monkeypatch.setattr(quant_spec_worker, "verify", boom)
    monkeypatch.setattr(
        sys,
        "argv",
        ["quant_spec_worker.py", str(job_dir), "check.json", "verifier.py", "rev", "bundled"],
    )
    quant_spec_worker.main()
    report = json.loads((job_dir / quant_spec_worker.REPORT).read_text(encoding="utf-8"))
    assert report["error"] == "verifier_execution_failed"
    assert report["error_type"] == "AttributeError"
    assert report["message"] == "AttributeError: simulated 3.10 failure"
    assert "AttributeError: simulated 3.10 failure" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("runtime_torch", "cuda_version", "expected_ok"),
    [("2.6.0+cu124", "12.4", True), ("2.6.0+cu118", "11.8", False)],
)
def test_s1_env_and_deps_handle_torch_metadata_without_local_tag(
    project_file, monkeypatch, runtime_torch, cuda_version, expected_ok
):
    settings = project_file.read_text().replace("practice = 'practice.yaml'\n", "")
    settings = settings.replace("[entrypoints]", "torch_version = '2.6.0+cu124'\n[entrypoints]")
    project_file.write_text(settings)

    def probe_command(argv, cwd, **kwargs):
        if argv[0] == "nvidia-smi":
            if "--query-gpu=uuid,driver_version" in argv:
                output = "GPU-0, 550.54.14\n"
            elif "--query-gpu=driver_version" in argv:
                output = "550.54.14\n"
            else:
                output = (
                    "<nvidia_smi_log><driver_version>550.54.14</driver_version>"
                    "<cuda_version>12.4</cuda_version>"
                    "<gpu id='01:00.0'><product_name>A100</product_name></gpu></nvidia_smi_log>"
                )
        elif argv[2] == axera_runtime.PACKAGE_VERSIONS:
            if "axnn" in argv[3:]:
                output = json.dumps(
                    {
                        "axnn": "9.0",
                        "onnx": "1.19.1",
                        "onnxruntime": "1.21.0",
                        "onnx-ir": "0.1.15",
                        "onnxscript": "0.6.2",
                    }
                )
            else:
                output = json.dumps(
                    {
                        "torch": "2.6.0",
                        "onnxruntime": "1.21.0",
                        "onnx-simplifier": "0.4.36",
                        "onnx": "1.19.1",
                        "onnx-ir": "0.1.15",
                        "onnxscript": "0.6.2",
                        "onnx-graphsurgeon": "0.5.6",
                        "onnxslim": "0.1.98",
                    }
                )
        elif argv[2] == axera_runtime.PROBE:
            output = json.dumps(
                {
                    "python": "3.10.12",
                    "implementation": "CPython",
                    "system": "Linux",
                    "machine": "x86_64",
                    "packages": {
                        "torch": "2.6.0",
                        "onnxruntime": "1.21.0",
                        "onnx-simplifier": "0.4.36",
                        "onnx": "1.19.1",
                        "onnx-ir": "0.1.15",
                        "onnxscript": "0.6.2",
                        "onnx-graphsurgeon": "0.5.6",
                        "onnxslim": "0.1.98",
                    },
                    "errors": {},
                    "torch_version": runtime_torch,
                    "cuda": {
                        "available": True,
                        "version": cuda_version,
                        "device": "A100",
                        "operation_passed": True,
                    },
                }
            )
        elif argv[2] == axera_runtime.ENVIRONMENT_IDENTITY:
            output = json.dumps(
                {"python": "3.10.12", "prefix": "/tmp/qat", "abi": "cpython-310", "packages": []}
            )
        elif "torch.version" in argv[2]:
            output = json.dumps({"version": runtime_torch, "cuda": cuda_version})
        else:
            output = json.dumps({"version": "3.10.12", "abi": "cpython-310-x86_64-linux-gnu"})
        return subprocess.CompletedProcess(argv, 0, stdout=output)

    monkeypatch.setattr(axera_runtime, "command", probe_command)
    service = Service(Project.load(project_file))
    workspace = service.workspace_create()["workspace_id"]
    deps = service.checkpoint_run(workspace, "s1.env_deps")
    env = service.checkpoint_run(workspace, "s1.env")
    assert ("torch" not in deps["data"]["version_mismatches"]) is expected_ok
    assert env["data"]["torch_build_ok"] is expected_ok
    assert (env["status"] == "pass") is expected_ok


def test_p0_bootstrap_subflow_records_resources_and_prompts(project_file, tmp_path):
    practice_path = project_file.parent / "practice.yaml"
    practice_path.write_text(
        practice_path.read_text().replace(
            "    checkpoints:\n      prepare.workspace: {runner: workspace, required: true}\n",
            "    subflows:\n"
            "      first.work:\n"
            "        - {tool: qat_checkpoint_run, checkpoint: prepare.workspace}\n"
            "    checkpoints:\n"
            "      prepare.workspace: {runner: workspace, required: true}\n",
        ),
        encoding="utf-8",
    )
    client = Client(project_file)
    try:
        discovery = client.send("server/discover")
        meta = discovery["_meta"]["io.github.qat-mcp/discovery"]
        assert meta["bootstrap"]["tool"] == "qat_flow_start"
        assert meta["bootstrap"]["required_before"] == "qat_flow_advance"

        tools = client.send("tools/list")
        tool_names = {tool["name"] for tool in tools["tools"]}
        for expected_tool in (
            "qat_flow_start",
            "qat_flow_run_subflow",
            "qat_finding_record",
            "qat_findings",
            "qat_artifact_attach",
            "qat_list_artifacts",
            "qat_list_reports",
            "qat_get_report",
            "qat_test",
        ):
            assert expected_tool in tool_names

        # Fresh project calling qat_flow_advance before bootstrap returns actionable guidance
        no_ws = client.tool("qat_flow_advance", workspace_id="ws_00000000000000000000000000000000")
        assert not no_ws["ok"]
        assert no_ws["error"]["code"] == "workspace_not_found"
        assert no_ws["error"]["details"]["bootstrap"]["tool"] == "qat_flow_start"
        assert no_ws["error"]["suggested"] == ["qat_flow_start", "qat_workspace_create"]

        # Bootstrap via qat_flow_start
        started = client.tool("qat_flow_start", project="fixture")
        assert started["ok"]
        ws_id = started["data"]["workspace_id"]
        assert started["flow"]["current_stage"] == "first"

        # Unknown project rejected
        bad_proj = client.tool("qat_flow_start", project="other")
        assert not bad_proj["ok"]
        assert bad_proj["error"]["code"] == "project_not_found"

        # Run subflow in current stage without advancing
        sub = client.tool("qat_flow_run_subflow", workspace_id=ws_id, subflow="first.work")
        assert sub["ok"]
        assert sub["data"]["subflow"] == "first.work"
        assert sub["flow"]["current_stage"] == "first"
        assert sub["flow"]["checks"]["prepare.workspace"]["status"] == "pass"

        bad_sub = client.tool("qat_flow_run_subflow", workspace_id=ws_id, subflow="unknown.sf")
        assert not bad_sub["ok"]
        assert bad_sub["error"]["code"] == "invalid_argument"

        # Record and query findings (blocker rejected by schema)
        bad_sev = client.tool(
            "qat_finding_record",
            workspace_id=ws_id,
            code="agent_note",
            severity="blocker",
            title="Invalid",
            detail="Blocker not allowed",
        )
        assert not bad_sev["ok"]
        assert bad_sev["error"]["code"] == "invalid_argument"

        rec = client.tool(
            "qat_finding_record",
            workspace_id=ws_id,
            code="agent_note",
            severity="warning",
            scope="config",
            title="Manual check",
            detail="Observed quantizer setting",
        )
        assert rec["ok"]
        listed_findings = client.tool("qat_findings", workspace_id=ws_id, source="agent")
        assert listed_findings["ok"]
        assert len(listed_findings["data"]["items"]) == 1
        assert listed_findings["data"]["items"][0]["code"] == "agent_note"

        # Attach artifact inside workspace, reject outside allowed roots
        ws_dir = Path(started["data"]["path"])
        sample = ws_dir / "note.txt"
        sample.write_text("artifact-content", encoding="utf-8")
        outside = tmp_path / "outside.txt"
        outside.write_text("escape", encoding="utf-8")

        bad_art = client.tool(
            "qat_artifact_attach", workspace_id=ws_id, path=str(outside), kind="other"
        )
        assert not bad_art["ok"]
        assert bad_art["error"]["code"] == "path_not_allowed"

        attached = client.tool(
            "qat_artifact_attach",
            workspace_id=ws_id,
            path="note.txt",
            kind="report",
            note="attached note",
        )
        assert attached["ok"]
        art_id = attached["data"]["artifact_id"]
        art_list = client.tool("qat_list_artifacts", workspace_id=ws_id)
        assert art_list["ok"]
        assert any(item["artifact_id"] == art_id for item in art_list["data"]["items"])

        art_res = client.send("resources/read", uri=f"qat://artifacts/{art_id}")
        assert json.loads(art_res["contents"][0]["text"])["artifact_id"] == art_id

        # Practice stage & transitions resources
        stage_res = client.send("resources/read", uri="qat://practice/fixture/stages/first")
        assert json.loads(stage_res["contents"][0]["text"])["id"] == "first"
        trans_res = client.send("resources/read", uri="qat://practice/fixture/transitions")
        assert isinstance(json.loads(trans_res["contents"][0]["text"]), list)

        # Prompts list & get
        prompts = client.send("prompts/list")
        prompt_names = {p["name"] for p in prompts["prompts"]}
        for expected_prompt in (
            "qat-start",
            "qat-s2-validate",
            "qat-s3-ptq",
            "qat-s4-structure",
            "qat-s5-train",
            "qat-s6-deliver",
            "qat-error-analysis",
            "qat-debug-job",
            "qat-handoff",
        ):
            assert expected_prompt in prompt_names
        got_prompt = client.send("prompts/get", name="qat-start", arguments={"project": "fixture"})
        assert "qat_flow_start" in got_prompt["messages"][0]["content"]["text"]
    finally:
        client.close()


def test_workspace_reuse_refresh_and_launcher_sha256_priority(project_file):
    client = Client(project_file)
    try:
        created = client.tool("qat_workspace_create")
        assert created["ok"]
        assert not created["data"].get("reused")
        ws_id = created["data"]["workspace_id"]

        reused = client.tool("qat_workspace_create", reuse=True)
        assert reused["ok"]
        assert reused["data"]["reused"] is True
        assert reused["data"]["workspace_id"] == ws_id

        blocked = client.tool("qat_workspace_create", reuse=False)
        assert not blocked["ok"]
        assert blocked["error"]["code"] == "job_busy"

        pkg_dir = Path(created["data"]["path"])
        (pkg_dir / "config_note.txt").write_text("v1", encoding="utf-8")
        stale = client.tool("qat_checkpoint_run", workspace_id=ws_id, checkpoint="prepare.workspace")
        assert not stale["ok"]
        assert stale["error"]["code"] == "workspace_modified_outside_mcp"

        refreshed = client.tool(
            "qat_workspace_refresh", workspace_id=ws_id, reason="updated config_note"
        )
        assert refreshed["ok"]
        assert refreshed["data"]["changed"] is True

        ready = client.tool("qat_checkpoint_run", workspace_id=ws_id, checkpoint="prepare.workspace")
        assert ready["ok"]
    finally:
        client.close()

    # launcher_sha256 takes priority when both sha256 (stale) and launcher_sha256 (valid) are set
    service = Service(Project.load(project_file))
    ws_info = service.workspace_create()
    pkg = Path(ws_info["path"])
    interpreter = service.adapter.axnn_python(pkg)
    interpreter.parent.mkdir(parents=True, exist_ok=True)
    interpreter.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    interpreter.chmod(0o755)
    pulsar2 = interpreter.with_name("pulsar2")
    pulsar2.write_text(f"#!{interpreter}\nimport sys\nprint('version: 9.0')\n", encoding="utf-8")
    pulsar2.chmod(0o755)
    from qat_mcp.adapters.axera import uv_launcher_hash

    l_hash = uv_launcher_hash(pulsar2, interpreter)
    project_file.write_text(
        project_file.read_text()
        + f'\n[toolchain.pulsar2]\nversion = "9.0"\nsha256 = "0000"\nlauncher_sha256 = "{l_hash}"\n',
        encoding="utf-8",
    )
    reloaded = Service(Project.load(project_file))
    _, report = reloaded.adapter.conversion_toolchain(pkg)
    assert report["pulsar2_pin_mode"] == "launcher_sha256"


def test_fused_patterns_and_quant_graph_repair(tmp_path):
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    from qat_mcp.adapters.axera_quant_graph import repair_quant_onnx
    from qat_mcp.adapters.fused_patterns import filter_violations, match_fused_patterns

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    w = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), "w")
    b = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), "b")
    s_w = numpy_helper.from_array(np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float32), "s_w")
    z_w = numpy_helper.from_array(np.array([0, 0, 0, 0], dtype=np.int8), "z_w")
    s_a = numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s_a")
    z_a = numpy_helper.from_array(np.array(0, dtype=np.int8), "z_a")
    div_c = numpy_helper.from_array(np.array(2.0, dtype=np.float32), "div_c")

    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s_a", "z_a"], ["x_q"], name="Q_x"),
        helper.make_node("DequantizeLinear", ["x_q", "s_a", "z_a"], ["x_dq"], name="DQ_x"),
        helper.make_node("Identity", ["x_dq"], ["x_id"], name="Ident_x"),
        helper.make_node("QuantizeLinear", ["x_id", "s_a", "z_a"], ["x_q2"], name="Q_x2"),
        helper.make_node("DequantizeLinear", ["x_q2", "s_a", "z_a"], ["x_dq2"], name="DQ_x2"),
        helper.make_node("QuantizeLinear", ["w", "s_w", "z_w"], ["w_q"], name="Q_w", axis=1),
        helper.make_node("DequantizeLinear", ["w_q", "s_w", "z_w"], ["w_dq"], name="DQ_w", axis=1),
        helper.make_node("MatMul", ["x_dq2", "w_dq"], ["mm_out"], name="MM_0"),
        helper.make_node("Add", ["mm_out", "b"], ["add_out"], name="Add_0"),
        helper.make_node("QuantizeLinear", ["div_c", "s_a", "z_a"], ["dc_q"], name="Q_dc"),
        helper.make_node("DequantizeLinear", ["dc_q", "s_a", "z_a"], ["dc_dq"], name="DQ_dc"),
        helper.make_node("Div", ["add_out", "dc_dq"], ["y"], name="Div_0"),
    ]
    graph = helper.make_graph(
        nodes, "fused_test", [x], [y], initializer=[w, b, s_w, z_w, s_a, z_a, div_c]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model_path = tmp_path / "model.onnx"
    onnx.save(model, str(model_path))

    matches = match_fused_patterns(model, ["linear_weight", "matmul_add_bias"])
    assert {m["pattern"] for m in matches} == {"linear_weight", "matmul_add_bias"}
    violations = [
        {"severity": "error", "rule": "5.3", "location": "MM_0", "message": "per-channel"},
        {"severity": "error", "rule": "5", "location": "Add_0", "message": "missing qdq"},
        {"severity": "error", "rule": "5", "location": "Other_0", "message": "keep"},
    ]
    remaining, exceptions = filter_violations(violations, matches)
    assert len(remaining) == 1
    assert remaining[0]["location"] == "Other_0"
    assert len(exceptions) == 2

    stats = repair_quant_onnx(model_path, patterns=["linear_weight", "matmul_add_bias"])
    assert stats["removed_identity"] == 1
    assert stats["collapsed_qdq"] == 1
    assert stats["folded_initializer_q"] == 2
    assert stats["converted_div_to_mul"] == 1

    from qat_mcp.adapters.axera_export import validate_quant_onnx

    validated = validate_quant_onnx(
        model_path,
        patterns=["linear_weight", "matmul_add_bias"],
        check_value=False,
    )
    assert validated["ok"] is True
    assert validated["nodes"] == stats["nodes"]


def test_quant_spec_advisory_by_default_pulsar2_is_gate(project_file):
    onnx = pytest.importorskip("onnx")
    _, invalid = small_quantonnx_graphs(onnx)
    source = project_file.parent / "source"
    onnx.save(
        onnx.helper.make_model(invalid, opset_imports=[onnx.helper.make_opsetid("", 21)]),
        source / "invalid.onnx",
    )
    (source / "work.py").write_text(
        "import json, pathlib, shutil, sys\n"
        "folder = pathlib.Path(sys.argv[1])\n"
        "op = sys.argv[2]\n"
        "source_root = pathlib.Path(__file__).parent\n"
        "passed, data, artifacts = True, {}, []\n"
        "if op == 'quant_config':\n"
        "    (folder / 'quant.json').write_text('{}')\n"
        "    artifacts = ['quant.json']\n"
        "elif op in ('structure', 'recheck', 'final_export'):\n"
        "    name = {'structure': 'precheck.onnx', 'recheck': 'recheck.onnx', 'final_export': 'final.onnx'}[op]\n"
        "    shutil.copyfile(source_root / 'invalid.onnx', folder / name)\n"
        "    artifacts = [name]\n"
        "elif op == 'smoke':\n"
        "    (folder / 'smoke.pt').write_text('smoke')\n"
        "    data = {'loss': 0.1, 'checkpoint_loadable': True}\n"
        "    artifacts = ['smoke.pt']\n"
        "elif op == 'preflight':\n"
        "    assert pathlib.Path(sys.argv[3]).read_bytes() == (source_root / 'invalid.onnx').read_bytes()\n"
        "    if sys.argv[4] == 'fail':\n"
        "        passed, data = False, {'exit_code': 1}\n"
        "    else:\n"
        "        (folder / 'trial.axmodel').write_text('trial')\n"
        "        data, artifacts = {'exit_code': 0}, ['trial.axmodel']\n"
        "elif op == 'best':\n"
        "    (folder / 'best.pt').write_text('best')\n"
        "    artifacts = ['best.pt']\n"
        "elif op == 'pulsar2_config':\n"
        "    (folder / 'build.json').write_text('{}')\n"
        "    artifacts = ['build.json']\n"
        "elif op == 'convert_axmodel':\n"
        "    assert pathlib.Path(sys.argv[3]).read_bytes() == (source_root / 'invalid.onnx').read_bytes()\n"
        "    (folder / 'release.axmodel').write_text('release')\n"
        "    data, artifacts = {'exit_code': 0}, ['release.axmodel']\n"
        "(folder / 'check.json').write_text(json.dumps(dict(passed=passed, data=data, artifacts=artifacts)))\n"
    )
    project_file.parent.joinpath("practice.yaml").write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: s3_prepare_ptq\n    name: S3\n    checkpoints:\n"
        "      s3.quant_config: {operation: s3.quant_config, required: true}\n"
        "  - id: s4_structure_smoke\n    name: S4\n    checkpoints:\n"
        "      s4.structure: {operation: export.precheck, required: true, artifact_inputs: [quant_config]}\n"
        "      s4.smoke: {operation: train.smoke, required: true, after: [s4.structure], artifact_inputs: [quant_config]}\n"
        "      s4.structure_recheck: {operation: s4.structure_recheck, required: true, after: [s4.smoke], artifact_inputs: [quant_config, smoke_checkpoint]}\n"
        "      s4.pulsar2_compile: {operation: convert.preflight, required: true, after: [s4.structure_recheck]}\n"
        "  - id: s5_qat\n    name: S5\n    checkpoints:\n"
        "      s5.best_checkpoint: {operation: s5.best_checkpoint, required: true}\n"
        "  - id: s6_export_final\n    name: S6\n    checkpoints:\n"
        "      s6.final_export: {operation: export.final, required: true, artifact_inputs: [best_checkpoint, quant_config]}\n"
        "      s6.structure: {operation: s6.structure, required: true, after: [s6.final_export], artifact_inputs: [quant_onnx]}\n"
        "      s6.pulsar2_config: {operation: export.pulsar2_config, required: true, after: [s6.structure], artifact_inputs: [quant_onnx]}\n"
        "      s6.convert_axmodel: {operation: convert.axmodel, required: true, after: [s6.pulsar2_config], artifact_inputs: [quant_onnx, pulsar2_config]}\n"
    )
    project_file.write_text(
        project_file.read_text().replace("args = ['{job_dir}']", "args = ['{job_dir}', 'unused']")
        + '[operations."s3.quant_config"]\nentrypoint = "work"\nargs = ["{job_dir}", "quant_config"]\n'
        + '[operations."export.precheck"]\nentrypoint = "work"\nargs = ["{job_dir}", "structure", "{quant_config}"]\n'
        + '[operations."train.smoke"]\nentrypoint = "work"\nargs = ["{job_dir}", "smoke", "{quant_config}"]\n'
        + '[operations."s4.structure_recheck"]\nentrypoint = "work"\nargs = ["{job_dir}", "recheck", "{quant_config}", "{smoke_checkpoint}"]\n'
        + '[operations."convert.preflight"]\nentrypoint = "work"\nargs = ["{job_dir}", "preflight", "{quant_onnx}", "pass"]\n'
        + '[operations."s5.best_checkpoint"]\nentrypoint = "work"\nargs = ["{job_dir}", "best"]\n'
        + '[operations."export.final"]\nentrypoint = "work"\nargs = ["{job_dir}", "final_export", "{best_checkpoint}", "{quant_config}"]\n'
        + '[operations."s6.structure"]\nentrypoint = "work"\nargs = ["{job_dir}", "structure", "{quant_onnx}"]\n'
        + '[operations."export.pulsar2_config"]\nentrypoint = "work"\nargs = ["{job_dir}", "pulsar2_config", "{quant_onnx}"]\n'
        + '[operations."convert.axmodel"]\nentrypoint = "work"\nargs = ["{job_dir}", "convert_axmodel", "{quant_onnx}", "{pulsar2_config}"]\n'
    )
    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]

    def run(cp):
        job_id = service.checkpoint_run(ws_id, cp)["job_id"]
        assert wait_for_job(service, job_id)["status"] == "succeeded"
        return service.checkpoint_run(ws_id, cp, job_id)

    assert run("s3.quant_config")["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"

    s4_struct = run("s4.structure")
    assert s4_struct["status"] == "pass"
    assert s4_struct["data"]["quant_spec"]["ok"] is False
    assert s4_struct["data"]["quant_spec_mode"] == "advisory"
    assert s4_struct["data"]["quant_spec_advisory"]["ok"] is False

    assert run("s4.smoke")["status"] == "pass"
    s4_recheck = run("s4.structure_recheck")
    assert s4_recheck["status"] == "pass"
    assert s4_recheck["data"]["quant_spec"]["ok"] is False

    preflight_op = service.adapter.configured_operations["convert.preflight"]
    service.adapter.configured_operations["convert.preflight"] = replace(
        preflight_op, args=("{job_dir}", "preflight", "{quant_onnx}", "fail")
    )
    assert run("s4.pulsar2_compile")["status"] == "fail"
    assert service.advance(ws_id)["status"] == "blocked"

    service.adapter.configured_operations["convert.preflight"] = preflight_op
    assert run("s4.pulsar2_compile")["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"

    assert run("s5.best_checkpoint")["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"

    s6_export = run("s6.final_export")
    assert s6_export["status"] == "pass"
    assert s6_export["data"]["quant_spec"]["ok"] is False
    assert s6_export["data"]["quant_spec_mode"] == "advisory"

    assert run("s6.structure")["status"] == "pass"
    assert run("s6.pulsar2_config")["status"] == "pass"
    assert run("s6.convert_axmodel")["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"


def test_workspace_refresh_preserves_prior_handoffs(project_file):
    (project_file.parent / "source" / "work.py").write_text(
        "import json, pathlib, sys\n"
        "root = pathlib.Path(sys.argv[1])\n"
        "(root / 'artifact.txt').write_text('ok')\n"
        "(root / 'check.json').write_text(json.dumps({'passed': True, 'data': {}, 'artifacts': ['artifact.txt']}))\n",
        encoding="utf-8",
    )
    project_file.parent.joinpath("practice.yaml").write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: s1_env_setup\n    name: S1\n    checkpoints:\n"
        "      prepare.workspace: {runner: workspace, required: true}\n"
        "  - id: s2_validate_fp32\n    name: S2\n    checkpoints:\n"
        "      s2.handoff_in: {runner: handoff, required: true}\n"
        "      s2.work: {operation: fixture, required: true, after: [s2.handoff_in]}\n"
        "  - id: s3_prepare_ptq\n    name: S3\n    checkpoints:\n"
        "      s3.handoff_in: {runner: handoff, required: true}\n",
        encoding="utf-8",
    )
    service = Service(Project.load(project_file))
    ws = service.workspace_create()
    ws_id = ws["workspace_id"]
    pkg_dir = Path(ws["path"])

    assert service.checkpoint_run(ws_id, "prepare.workspace")["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"

    assert service.checkpoint_run(ws_id, "s2.handoff_in")["status"] == "pass"
    job_id = service.checkpoint_run(ws_id, "s2.work")["job_id"]
    assert wait_for_job(service, job_id)["status"] == "succeeded"
    assert service.checkpoint_run(ws_id, "s2.work", job_id)["status"] == "pass"

    (pkg_dir / "config_note.txt").write_text("updated", encoding="utf-8")
    refreshed = service.workspace_refresh(ws_id, reason="update config")
    assert refreshed["changed"] is True

    advanced = service.advance(ws_id)
    assert advanced["status"] == "passed"
    assert service.checkpoint_run(ws_id, "s3.handoff_in")["status"] == "pass"


@pytest.mark.parametrize("strict", [False, True])
def test_s5_qat_eval_metric_warnings_and_low_epoch_diagnostics(project_file, strict):
    (project_file.parent / "source" / "work.py").write_text(
        "import json, pathlib, sys\n"
        "root = pathlib.Path(sys.argv[1])\n"
        "kind = sys.argv[2]\n"
        "data = {}\n"
        "artifacts = []\n"
        "if kind == 'eval.float':\n"
        "    data = {'metrics': {'si_sdr': 4.0}, 'protocol': 'test-v1'}\n"
        "elif kind == 'train.formal':\n"
        "    pathlib.Path('best.pt').write_text('ckpt')\n"
        "    artifacts = ['best.pt']\n"
        "    data = {'epochs': 1, 'history': [{'epoch': 1, 'loss': 0.06}]}\n"
        "elif kind == 'eval.qat':\n"
        "    qat_val = float(sys.argv[3])\n"
        "    data = {'metrics': {'si_sdr': qat_val}, 'protocol': 'test-v1'}\n"
        "(root / 'check.json').write_text(json.dumps({'passed': True, 'data': data, 'artifacts': artifacts}))\n",
        encoding="utf-8",
    )
    project_file.parent.joinpath("practice.yaml").write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: s1_env_setup\n    name: S1\n    checkpoints:\n"
        "      prepare.workspace: {runner: workspace, required: true}\n"
        "  - id: s2_validate_fp32\n    name: S2\n    checkpoints:\n"
        "      s2.handoff_in: {runner: handoff, required: true}\n"
        "      s2.baseline: {operation: eval.float, required: true, after: [s2.handoff_in]}\n"
        "  - id: s5_qat\n    name: S5\n    checkpoints:\n"
        "      s5.handoff_in: {runner: handoff, required: true}\n"
        "      s5.train_advice: {runner: train_advice, required: false}\n"
        "      s5.train_complete: {operation: train.formal, required: true, after: [s5.handoff_in]}\n"
        "      s5.qat_eval: {operation: eval.qat, required: true, after: [s5.train_complete]}\n"
        "  - id: s6_export_final\n    name: S6\n    checkpoints:\n"
        "      s6.handoff_in: {runner: handoff, required: true}\n",
        encoding="utf-8",
    )
    s5_block = (
        "\n[profile.s5]\nstrict_metrics = true\nmax_drop_from_baseline = { si_sdr = 1.0 }\n"
        if strict
        else ""
    )
    project_file.write_text(
        project_file.read_text(encoding="utf-8")
        + "\n[profile.training_config]\nepochs = 1\n"
        + "\n[profile.s7.minimum_metrics]\nsi_sdr = 0.0\n"
        + s5_block
        + "\n[operations.\"eval.float\"]\nentrypoint = \"work\"\nargs = [\"{job_dir}\", \"eval.float\"]\n"
        + "\n[operations.\"train.formal\"]\nentrypoint = \"work\"\nargs = [\"{job_dir}\", \"train.formal\"]\n"
        + f'\n[operations."eval.qat"]\nentrypoint = "work"\nargs = ["{{job_dir}}", "eval.qat", "{"1.5" if strict else "-7.1"}"]\n',
        encoding="utf-8",
    )
    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]

    def run(cp: str):
        out = service.checkpoint_run(ws_id, cp)
        if "job_id" in out:
            assert wait_for_job(service, out["job_id"])["status"] == "succeeded"
            return service.checkpoint_run(ws_id, cp, out["job_id"])
        return out

    assert run("prepare.workspace")["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"
    assert run("s2.handoff_in")["status"] == "pass"
    assert run("s2.baseline")["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"
    assert run("s5.handoff_in")["status"] == "pass"

    advice = run("s5.train_advice")
    assert advice["status"] == "pass"
    advice_diags = advice["data"]["training_diagnostics"]
    assert advice_diags[0]["code"] == "low_formal_epochs"
    assert advice_diags[0]["selected_epochs"] == 1
    assert advice_diags[0]["suggested_epochs"] == 50
    assert "observer" in advice_diags[0]["message"].lower()
    assert "prepared vs converted" in advice_diags[0]["message"].lower()

    trained = run("s5.train_complete")
    assert trained["status"] == "pass"
    assert trained["data"]["training_diagnostics"][0]["code"] == "low_formal_epochs"

    evaluated = run("s5.qat_eval")

    assert evaluated["status"] == ("fail" if strict else "pass")
    ev_data = evaluated["data"]
    assert ev_data["findings"][0]["code"] == "s5_metric_drop"
    assert "do not blindly increase epochs" in ev_data["findings"][0]["message"].lower()
    assert ev_data["diagnostic_hints"][0] == "low_formal_epochs"
    assert "observer_convergence_unverified" in ev_data["diagnostic_hints"]
    assert "prepared_converted_gap" in ev_data["diagnostic_hints"]
    assert "lsq_candidate_after_observer_tuning" in ev_data["diagnostic_hints"]
    assert "lsq_conv_example.py" in ev_data["findings"][0]["message"]
    if strict:
        assert ev_data["metric_warnings"][0]["reason"] == "exceeds_baseline_drop"
        assert ev_data["baseline_comparison"]["si_sdr"]["drop"] == pytest.approx(2.5)
        assert service.advance(ws_id)["status"] == "blocked"
    else:
        assert ev_data["metric_warnings"][0]["reason"] == "below_minimum"
        assert ev_data["baseline_comparison"]["si_sdr"]["drop"] == pytest.approx(11.1)
        assert service.advance(ws_id)["status"] == "passed"


def test_qdq_redundancy_diagnostics_and_advisory_hints(tmp_path):
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    from qat_mcp.adapters import quant_spec_worker
    from qat_mcp.service import Service

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    s = numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s")
    z = numpy_helper.from_array(np.array(0, dtype=np.int16), "z")
    c = numpy_helper.from_array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), "c")
    shape = numpy_helper.from_array(np.array([1, 4], dtype=np.int64), "shape")
    nodes = [
        helper.make_node("Transpose", ["c"], ["c_t"]),
        helper.make_node("Reshape", ["x", "shape"], ["r_out"]),
        helper.make_node("QuantizeLinear", ["r_out", "s", "z"], ["q1"]),
        helper.make_node("DequantizeLinear", ["q1", "s", "z"], ["dq1"]),
        helper.make_node("QuantizeLinear", ["dq1", "s", "z"], ["q2"]),
        helper.make_node("DequantizeLinear", ["q2", "s", "z"], ["dq2"]),
        helper.make_node("Identity", ["dq2"], ["id1"]),
        helper.make_node("QuantizeLinear", ["id1", "s", "z"], ["q3"]),
        helper.make_node("DequantizeLinear", ["q3", "s", "z"], ["dq3"]),
        helper.make_node("Transpose", ["dq3"], ["t_out"]),
        helper.make_node("Mul", ["t_out", "c_t"], ["m_out"]),
        helper.make_node("Erf", ["m_out"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes, "qdq_redundancy_test", [x], [y], initializer=[s, z, c, shape]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model_path = tmp_path / "redundant.onnx"
    onnx.save(model, str(model_path))

    diag = quant_spec_worker.analyze_qdq_redundancy(model_path)
    assert diag["total_nodes"] == 12
    assert diag["q_count"] == 3
    assert diag["dq_count"] == 3
    assert diag["dq_to_q_direct"] == 1
    assert diag["dq_to_identity_to_q"] == 1
    assert diag["passive_boundary_q"] == 2
    assert diag["passive_chain_qdq"] == 1
    assert diag["constant_foldable_ops"] == 1
    assert diag["erf_count"] == 1
    assert diag["instance_norm_count"] == 0
    assert diag["dtype_counts"] == {"INT16": 3}
    assert len(diag["warnings"]) == 4

    model_digest = quant_spec_worker.file_hash(model_path)
    report = {
        "available": True,
        "ok": True,
        "onnx": {"path": "redundant.onnx", "sha256": model_digest},
        "inputs": {"redundant.onnx": model_digest},
        "violations": [],
        "qdq_redundancy": diag,
    }
    (tmp_path / quant_spec_worker.REPORT).write_text(json.dumps(report), encoding="utf-8")

    svc = object.__new__(Service)
    svc.adapter = None
    job = {"stage": "s4_structure_smoke", "plan": {"postprocess_argv": ["worker"]}}
    status, data, _ = svc._record_quant_spec(job, tmp_path, "pass", {}, [model_path])
    assert status == "pass"
    assert data["qdq_redundancy"] == diag
    assert data["diagnostic_hints"] == diag["warnings"]


def test_unquantize_fused_linear_bias_and_detection(tmp_path):
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    from qat_mcp.adapters import quant_spec_worker
    from qat_mcp.adapters.axera_quant_graph import repair_quant_onnx

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    w = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), "w")
    b = numpy_helper.from_array(np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32), "b")
    s_w = numpy_helper.from_array(np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float32), "s_w")
    z_w = numpy_helper.from_array(np.array([0, 0, 0, 0], dtype=np.int8), "z_w")
    s_a = numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s_a")
    z_a = numpy_helper.from_array(np.array(0, dtype=np.int16), "z_a")
    s_b = numpy_helper.from_array(np.array(0.01, dtype=np.float32), "s_b")
    z_b = numpy_helper.from_array(np.array(0, dtype=np.int8), "z_b")

    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s_a", "z_a"], ["x_q"], name="Q_x"),
        helper.make_node("DequantizeLinear", ["x_q", "s_a", "z_a"], ["x_dq"], name="DQ_x"),
        helper.make_node("QuantizeLinear", ["w", "s_w", "z_w"], ["w_q"], name="Q_w", axis=1),
        helper.make_node("DequantizeLinear", ["w_q", "s_w", "z_w"], ["w_dq"], name="DQ_w", axis=1),
        helper.make_node("MatMul", ["x_dq", "w_dq"], ["mm_out"], name="MM_0"),
        helper.make_node("QuantizeLinear", ["b", "s_b", "z_b"], ["b_q"], name="Q_b"),
        helper.make_node("DequantizeLinear", ["b_q", "s_b", "z_b"], ["b_dq"], name="DQ_b"),
        helper.make_node("Add", ["mm_out", "b_dq"], ["add_out"], name="Add_0"),
        helper.make_node("QuantizeLinear", ["add_out", "s_a", "z_a"], ["y_q"], name="Q_y"),
        helper.make_node("DequantizeLinear", ["y_q", "s_a", "z_a"], ["y"], name="DQ_y"),
    ]
    graph = helper.make_graph(
        nodes, "linear_bias_test", [x], [y], initializer=[w, b, s_w, z_w, s_a, z_a, s_b, z_b]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model_path = tmp_path / "linear_bias.onnx"
    onnx.save(model, str(model_path))

    before = quant_spec_worker.analyze_qdq_redundancy(model_path)
    assert before["fused_linear_bias_qdq"] == 1
    assert any("fused MatMul+Add(bias)" in msg for msg in before["warnings"])

    stats = repair_quant_onnx(model_path, patterns=["linear_weight", "matmul_add_bias"])
    assert stats["unquantized_linear_bias"] == 1

    after = quant_spec_worker.analyze_qdq_redundancy(model_path)
    assert after["fused_linear_bias_qdq"] == 0


def test_lsq_templates_present_and_valid():
    import ast
    import importlib.resources as res

    templates_dir = res.files("qat_mcp.practice").joinpath("templates")
    lsq_quantizer = templates_dir.joinpath("ax_quantizer_lsq.py")
    lsq_example = templates_dir.joinpath("lsq_conv_example.py")
    assert lsq_quantizer.is_file()
    assert lsq_example.is_file()

    quant_src = lsq_quantizer.read_text(encoding="utf-8")
    ex_src = lsq_example.read_text(encoding="utf-8")
    ast.parse(quant_src)
    ast.parse(ex_src)
    for symbol in (
        "AXQuantizer",
        "copy_ptq_qparams_to_lsq",
        "enable_lsq_param_learning",
        "split_lsq_optimizer_param_groups",
        "_LearnableFakeQuantize",
    ):
        assert symbol in quant_src
    assert "run_single_conv_lsq_demo" in ex_src

    try:
        import torch  # noqa: F401
    except ImportError:
        return

    from qat_mcp.practice.templates.lsq_conv_example import run_single_conv_lsq_demo

    summary = run_single_conv_lsq_demo(steps=2)
    assert summary["lsq_module_count"] >= 2
    assert summary["optimizer_group_count"] == 2
    assert summary["scale_updated"] is True
    assert summary["output_shape"] == (2, 8, 16, 16)


def test_s5_default_practice_metric_tolerance_triggers_lsq_hint_without_profile_s5(project_file):
    (project_file.parent / "source" / "work.py").write_text(
        "import json, pathlib, sys\n"
        "root = pathlib.Path(sys.argv[1])\n"
        "kind = sys.argv[2]\n"
        "data = {}\n"
        "if kind == 'baseline':\n"
        "    data = {'metrics': {'si_sdr': 4.029173}, 'protocol': 'p'}\n"
        "elif kind == 'train.formal':\n"
        "    data = {'epochs': 50, 'history': [{'epoch': 50, 'loss': 0.02}]}\n"
        "elif kind == 'eval.qat':\n"
        "    data = {'metrics': {'si_sdr': 3.231958}, 'protocol': 'p'}\n"
        "(root / 'check.json').write_text(json.dumps({'passed': True, 'data': data, 'artifacts': []}))\n",
        encoding="utf-8",
    )
    project_file.parent.joinpath("practice.yaml").write_text(
        "id: fixture\nversion: '1'\nstages:\n"
        "  - id: s1_env_setup\n    name: S1\n    checkpoints:\n"
        "      prepare.workspace: {runner: workspace, required: true}\n"
        "  - id: s2_validate_fp32\n    name: S2\n    checkpoints:\n"
        "      s2.handoff_in: {runner: handoff, required: true}\n"
        "      s2.baseline: {operation: eval.float, required: true, after: [s2.handoff_in]}\n"
        "  - id: s5_qat\n    name: S5\n    checkpoints:\n"
        "      s5.handoff_in: {runner: handoff, required: true}\n"
        "      s5.train_complete: {operation: train.formal, required: true, after: [s5.handoff_in]}\n"
        "      s5.qat_eval: {operation: eval.qat, required: true, after: [s5.train_complete]}\n",
        encoding="utf-8",
    )
    project_file.write_text(
        project_file.read_text(encoding="utf-8")
        + "\n[profile.s7.minimum_metrics]\nsi_sdr = 0.0\n"
        + '\n[operations."eval.float"]\nentrypoint = "work"\nargs = ["{job_dir}", "baseline"]\n'
        + '\n[operations."train.formal"]\nentrypoint = "work"\nargs = ["{job_dir}", "train.formal"]\n'
        + '\n[operations."eval.qat"]\nentrypoint = "work"\nargs = ["{job_dir}", "eval.qat"]\n',
        encoding="utf-8",
    )
    service = Service(Project.load(project_file))
    ws_id = service.workspace_create()["workspace_id"]

    def run(cp: str):
        out = service.checkpoint_run(ws_id, cp)
        if "job_id" in out:
            assert wait_for_job(service, out["job_id"])["status"] == "succeeded"
            return service.checkpoint_run(ws_id, cp, out["job_id"])
        return out

    assert run("prepare.workspace")["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"
    assert run("s2.handoff_in")["status"] == "pass"
    assert run("s2.baseline")["status"] == "pass"
    assert service.advance(ws_id)["status"] == "passed"
    assert run("s5.handoff_in")["status"] == "pass"
    assert run("s5.train_complete")["status"] == "pass"

    evaluated = run("s5.qat_eval")
    assert evaluated["status"] == "pass"
    ev_data = evaluated["data"]
    assert ev_data["baseline_comparison"]["si_sdr"]["drop"] == pytest.approx(0.797215, abs=1e-5)
    assert ev_data["baseline_comparison"]["si_sdr"]["tolerance_source"] == "practice_default"
    assert ev_data["metric_warnings"][0]["max_drop"] == 0.5
    assert ev_data["metric_warnings"][0]["tolerance_source"] == "practice_default"
    assert "lsq_candidate_after_observer_tuning" in ev_data["diagnostic_hints"]
    assert ev_data["findings"][0]["code"] == "s5_metric_drop"


def test_analyze_qdq_detects_signed_s16_nonzero_zp_and_attention_matmul(tmp_path):
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    from qat_mcp.adapters.quant_spec_worker import analyze_qdq_redundancy

    inits = [
        numpy_helper.from_array(np.array(0.01, dtype=np.float32), "s_s16"),
        numpy_helper.from_array(np.array(-12, dtype=np.int16), "zp_s16_nonzero"),
        numpy_helper.from_array(np.array(0.01, dtype=np.float32), "s_u16"),
        numpy_helper.from_array(np.array(100, dtype=np.uint16), "zp_u16"),
        numpy_helper.from_array(np.ones((4, 4), dtype=np.int8), "w_int8"),
        numpy_helper.from_array(np.array(0.02, dtype=np.float32), "s_w"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "zp_w"),
        numpy_helper.from_array(np.zeros((4,), dtype=np.float32), "bias_fp32"),
    ]
    nodes = [
        # Attention MatMul: both inputs are activations (one INT16 nonzero zp, one UINT16)
        helper.make_node("QuantizeLinear", ["x", "s_s16", "zp_s16_nonzero"], ["qx"]),
        helper.make_node("DequantizeLinear", ["qx", "s_s16", "zp_s16_nonzero"], ["dqx"]),
        helper.make_node("QuantizeLinear", ["y", "s_u16", "zp_u16"], ["qy"]),
        helper.make_node("DequantizeLinear", ["qy", "s_u16", "zp_u16"], ["dqy"]),
        helper.make_node("MatMul", ["dqx", "dqy"], ["attn_out"]),
        # Fused linear: activation UINT16 x const INT8 weight + FP32 bias (should NOT flag MatMul)
        helper.make_node("DequantizeLinear", ["w_int8", "s_w", "zp_w"], ["dqw"]),
        helper.make_node("MatMul", ["dqy", "dqw"], ["lin_mm"]),
        helper.make_node("Add", ["lin_mm", "bias_fp32"], ["lin_out"]),
    ]
    graph = helper.make_graph(
        nodes,
        "s16_domain_check",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4]),
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4]),
        ],
        [
            helper.make_tensor_value_info("attn_out", TensorProto.FLOAT, [1, 4, 4]),
            helper.make_tensor_value_info("lin_out", TensorProto.FLOAT, [1, 4, 4]),
        ],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model_path = tmp_path / "domain_check.onnx"
    onnx.save(model, str(model_path))

    stats = analyze_qdq_redundancy(model_path)
    assert stats["signed_s16_nonzero_zp"] == 1
    assert stats["attention_matmul_count"] == 1
    assert stats["attention_matmul_asymmetric_inputs"] == 2
    assert stats["fused_linear_count"] == 1
    assert any("INT16 (S16)" in msg and "zero_point" in msg for msg in stats["warnings"])
    assert any("activation-x-activation MatMul" in msg for msg in stats["warnings"])

    lsq_src = (
        Path(__file__).resolve().parents[1]
        / "qat_mcp"
        / "practice"
        / "templates"
        / "ax_quantizer_lsq.py"
    ).read_text(encoding="utf-8")
    for symbol in (
        "freeze_activation_qparams",
        "symmetrize_signed_activation_quantizers",
        "clamp_lsq_scales",
    ):
        assert f"def {symbol}(" in lsq_src

