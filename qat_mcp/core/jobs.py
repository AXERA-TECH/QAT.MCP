"""Process-group jobs that keep their result when the MCP host disconnects."""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .store import DomainError, confined, id_path, locked, new_id, now, read_json, write_json

ACTIVE_STATES = {"queued", "starting", "running", "cancelling"}
LOGGER = logging.getLogger(__name__)


def job_environment(keys: tuple[str, ...] | list[str]) -> dict[str, str]:
    names = {"PATH", "SYSTEMROOT", "LANG", "LC_ALL", *keys}
    return {name: os.environ[name] for name in names if name in os.environ}


@dataclass(frozen=True)
class CommandPlan:
    argv: list[str]
    cwd: str
    env_keys: tuple[str, ...]
    result_file: str | None = None
    input_hashes: dict[str, str] = field(default_factory=dict)
    result_schema: dict[str, Any] | None = None
    required_artifacts: tuple[str, ...] = ()
    postprocess_argv: list[str] = field(default_factory=list)
    workspace: str | None = None
    source_revisions: dict[str, str] = field(default_factory=dict)
    artifact_bindings: dict[str, dict[str, str]] = field(default_factory=dict)
    dataset_path: str | None = None
    training_config: dict[str, Any] | None = None


def process_start(pid: int) -> int | None:
    try:
        tail = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return None if tail[0] in {"Z", "X"} else int(tail[19])
    except (OSError, IndexError, ValueError):
        return None


class JobManager:
    def __init__(self, state_dir: Path, read_only: bool = False) -> None:
        self.state_dir = state_dir
        self.root = state_dir / "jobs"
        legacy_lock = self.root / ".lock"
        self.lock = legacy_lock if legacy_lock.exists() else state_dir / "locks" / "jobs.lock"
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        self.children: dict[int, subprocess.Popen] = {}
        self.read_only = read_only

    def folder(self, job_id: str) -> Path:
        legacy = id_path(self.root, job_id, "job")
        if (legacy / "job.json").is_file():
            return confined(self.state_dir, legacy)
        for path in (self.state_dir / "workspaces").glob(f"ws_*/jobs/{job_id}/job.json"):
            return confined(self.state_dir, path.parent)
        raise DomainError("job_not_found", "Job does not exist")

    def _load(self, folder: Path) -> dict[str, Any]:
        path = folder / "job.json"
        job = read_json(path)
        pid = job.get("pid")
        if pid in self.children and self.children[pid].poll() is not None:
            del self.children[pid]
        result_path = folder / "result.json"
        if job["status"] in ACTIVE_STATES - {"queued"}:
            if result_path.exists():
                result = read_json(result_path)
                status = "cancelled" if job["status"] == "cancelling" else result["status"]
                job.update(status=status, exit_code=result["exit_code"], finished_at=result["at"])
            elif pid is None and (folder / "worker.json").exists():
                worker = read_json(folder / "worker.json")
                job.update(
                    pid=worker["pid"], process_start=worker["process_start"], status="running"
                )
            elif (
                pid is None
                and job["status"] == "starting"
                and (datetime.now(UTC) - datetime.fromisoformat(job["started_at"])).total_seconds()
                < 5
            ):
                return job
            elif pid is None or process_start(pid) != job.get("process_start"):
                status = "cancelled" if job["status"] == "cancelling" else "lost"
                job.update(status=status, finished_at=now())
            else:
                return job
            if not self.read_only:
                write_json(path, job)
        return job

    def _start(self, folder: Path, job: dict[str, Any]) -> dict[str, Any]:
        path = folder / "job.json"
        job.update(status="starting", started_at=now())
        write_json(path, job)
        try:
            with (folder / "job.log").open("ab") as log:
                worker = subprocess.Popen(
                    [sys.executable, "-m", "qat_mcp.core.worker", str(folder)],
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        except OSError:
            job.update(status="failed", finished_at=now())
        else:
            self.children[worker.pid] = worker
            job.update(pid=worker.pid, process_start=process_start(worker.pid), status="running")
        write_json(path, job)
        return job

    def submit(
        self,
        workspace_id: str,
        stage: str,
        operation: str,
        attempt_id: str,
        make_plan: Callable[[Path], CommandPlan],
        *,
        check_bindings: dict[str, str] | None = None,
        input_fingerprints: dict[str, str | None] | None = None,
    ) -> dict[str, Any]:
        with locked(self.lock):
            existing = self._reconcile()
            job_id = new_id("job")
            workspace = id_path(self.state_dir / "workspaces", workspace_id, "ws")
            metadata = read_json(workspace / "workspace.json")
            if metadata["status"] != "active":
                raise DomainError("entry_blocked", "Workspace is closed")
            root = workspace / "jobs" if metadata.get("layout_version") == 2 else self.root
            root = confined(self.state_dir, root)
            root.mkdir(exist_ok=True)
            folder = root / job_id
            folder.mkdir(mode=0o700)
            try:
                plan = make_plan(folder)
                job = {
                    "job_id": job_id,
                    "workspace_id": workspace_id,
                    "stage": stage,
                    "attempt_id": attempt_id,
                    "check_bindings": check_bindings or {},
                    "input_fingerprints": input_fingerprints or {},
                    "operation": operation,
                    "status": "queued",
                    "created_at": now(),
                    "pid": None,
                    "exit_code": None,
                    "plan": asdict(plan),
                }
                write_json(folder / "job.json", job)
            except Exception:
                shutil.rmtree(folder)
                raise
            if not any(item["status"] in ACTIVE_STATES for item in existing):
                self._start(folder, job)
            return self.public(job)

    def _reconcile(self) -> list[dict[str, Any]]:
        files = [
            *self.root.glob("job_*/job.json"),
            *(self.state_dir / "workspaces").glob("ws_*/jobs/job_*/job.json"),
        ]
        jobs = [(self._load(confined(self.state_dir, path.parent)), path.parent) for path in files]
        jobs.sort(key=lambda item: (item[0]["created_at"], item[0]["job_id"]))
        if not self.read_only and not any(
            job["status"] in ACTIVE_STATES - {"queued"} for job, _ in jobs
        ):
            queued = next(((job, path) for job, path in jobs if job["status"] == "queued"), None)
            if queued:
                job, path = queued
                self._start(path, job)
        return [job for job, _ in jobs]

    def recover(self) -> None:
        with locked(self.lock):
            self._reconcile()

    def get(self, job_id: str) -> dict[str, Any]:
        with locked(self.lock):
            folder = self.folder(job_id)
            self._reconcile()
            return self._load(folder)

    def list(self, workspace_id: str | None = None) -> list[dict[str, Any]]:
        with locked(self.lock):
            jobs = self._reconcile()
            return [
                self.public(job)
                for job in reversed(jobs)
                if workspace_id is None or job["workspace_id"] == workspace_id
            ]

    def logs(self, job_id: str, offset: int, limit: int) -> dict[str, Any]:
        folder = self.folder(job_id)
        log = folder / "job.log"
        try:
            with log.open("rb") as handle:
                handle.seek(offset)
                data = handle.read(limit)
                return {"text": data.decode(errors="replace"), "next_offset": handle.tell()}
        except FileNotFoundError:
            return {"text": "", "next_offset": offset}

    def log_tail(self, job_id: str) -> str:
        log = confined(self.folder(job_id), Path("job.log"))
        try:
            with log.open("rb") as handle:
                size = handle.seek(0, os.SEEK_END)
                handle.seek(max(0, size - 16384))
                return handle.read(16384).decode(errors="replace")
        except OSError:
            return ""

    def cancel(self, job_id: str, grace: float = 2) -> dict[str, Any]:
        with locked(self.lock):
            folder = self.folder(job_id)
            job = self._load(folder)
            if job["status"] == "queued":
                job.update(status="cancelled", finished_at=now())
                write_json(folder / "job.json", job)
                return self.public(job)
            pid = job.get("pid")
            start = job.get("process_start")
            if job["status"] not in ACTIVE_STATES or not pid or not start:
                raise DomainError("job_not_cancellable", "Job is no longer active")
            if process_start(pid) != start:
                raise DomainError("job_not_cancellable", "Job process is no longer available")
            job["status"] = "cancelling"
            write_json(folder / "job.json", job)
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                return self.public(self._load(folder))
            deadline = time.monotonic() + grace
            while process_start(pid) == start and time.monotonic() < deadline:
                time.sleep(0.025)
            # Check the group even if its leader exited after SIGTERM.
            try:
                if os.getpgid(pid) == pid and process_start(pid) not in {None, start}:
                    LOGGER.warning("Skipped cancellation of a reused process identity")
                else:
                    os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            return self.public(self._load(folder))

    @staticmethod
    def public(job: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in job.items() if key not in {"plan", "process_start"}}
