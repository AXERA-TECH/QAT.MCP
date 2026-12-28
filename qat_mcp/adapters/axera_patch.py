"""Workspace-local QAT.axera source snapshots used by S3."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from qat_mcp.core.store import (
    DomainError,
    confined,
    encode,
    file_hash,
    hash_value,
    id_path,
    now,
    read_json,
    write_json,
)
from qat_mcp.core.workspace import EXCLUDED_DIRS

EXCLUDED = EXCLUDED_DIRS | {"AXERA_QUANT_SPEC", "build", "dist"}
QUANTIZER = "utils/ax_quantizer.py"


class ToolchainCandidate(TypedDict):
    path: str
    fingerprint: str


class ToolchainPatchRecord(TypedDict):
    patch_id: str
    scope: str
    repair_target: str
    previous_fingerprint: str
    fingerprint: str
    changed_files: list[str]
    registered_at: str


class ToolchainSnapshot(ToolchainPatchRecord):
    files: dict[str, str]


class AxeraToolchainPatch:
    def __init__(self, workspace: Path, base: Path) -> None:
        self.root = confined(workspace.parent, Path("toolchain/qat_axera"))
        self.base = base
        self.marker = _local_path(self.root, "active.json")

    def active(self) -> ToolchainSnapshot | None:
        return read_json(self.marker) if self.marker.is_file() else None

    def snapshot_root(self, revision: ToolchainSnapshot) -> Path:
        directory = _local_path(self.root, "versions")
        name = id_path(directory, revision["patch_id"], "qap").name
        return _local_path(directory, name)

    def binding(self, revision: ToolchainSnapshot | None) -> dict[str, str]:
        if revision is None:
            return {}
        path = self.snapshot_root(revision)
        if _source_files(path) != revision["files"]:
            raise DomainError("toolchain_source_changed", "Registered QAT.axera snapshot changed")
        marker_hash = hashlib.sha256(encode(revision) + b"\n").hexdigest()
        return {
            str(self.marker): marker_hash,
            **{str(path / name): sha for name, sha in revision["files"].items()},
        }

    def candidate(self, prepare: bool = False) -> ToolchainCandidate:
        revision = self.active()
        source = self.snapshot_root(revision) if revision else self.base
        candidate = _local_path(self.root, "candidate")
        if prepare and not candidate.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            files = _source_files(source)
            with TemporaryDirectory(dir=self.root) as scratch:
                staged = Path(scratch) / "source"
                _copy_sources(source, files, staged)
                staged.rename(candidate)
        files = _source_files(candidate)
        return {"path": str(candidate), "fingerprint": hash_value(files)}

    def adopt(self, expected: str) -> ToolchainPatchRecord:
        candidate = _local_path(self.root, "candidate")
        previous = self.active()
        before = previous["files"] if previous else _source_files(self.base)
        if previous:
            self.binding(previous)
        after = _source_files(candidate)
        fingerprint = hash_value(after)
        if fingerprint != expected:
            raise DomainError("stale_context", "QAT.axera candidate changed since review")
        if previous and previous["fingerprint"] == fingerprint:
            return {key: value for key, value in previous.items() if key != "files"}
        if before == after:
            raise DomainError("invalid_argument", "QAT.axera candidate has no source changes")
        # Including the previous patch ID distinguishes A → B → A from an earlier use of A.
        patch_id = "qap_" + hash_value([previous and previous["patch_id"], fingerprint])[:32]
        payload: ToolchainSnapshot = {
            "patch_id": patch_id,
            "scope": "framework_runtime",
            "repair_target": "toolchain",
            "previous_fingerprint": hash_value(before),
            "fingerprint": fingerprint,
            "changed_files": sorted(
                name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
            ),
            "files": after,
            "registered_at": now(),
        }
        target = self.snapshot_root(payload)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if _source_files(target) != after:
                raise DomainError("toolchain_source_changed", "Existing QAT.axera snapshot changed")
        else:
            with TemporaryDirectory(dir=target.parent) as scratch:
                staged = Path(scratch) / "source"
                _copy_sources(candidate, after, staged)
                staged.rename(target)
        records = _local_path(self.root, "patches")
        records.mkdir(exist_ok=True)
        write_json(records / f"{patch_id}.json", payload)
        write_json(self.marker, payload)
        return {key: value for key, value in payload.items() if key != "files"}


def _local_path(root: Path, name: str) -> Path:
    path = root / name
    if path.is_symlink():
        raise DomainError("path_not_allowed", "QAT.axera workspace paths must not be symlinks")
    return confined(root, path)


def _source_files(root: Path) -> dict[str, str]:
    if not root.is_absolute() or not root.is_dir() or not (root / QUANTIZER).is_file():
        raise DomainError(
            "entry_blocked", "A local QAT.axera source tree with the AXERA quantizer is required"
        )
    files = {}
    try:
        for directory, dirs, names in os.walk(root):
            dirs[:] = [name for name in dirs if name not in EXCLUDED]
            here = Path(directory)
            if any((here / name).is_symlink() for name in dirs):
                raise DomainError(
                    "path_not_allowed", "QAT.axera source directories must be local files"
                )
            for name in names:
                if name in EXCLUDED or name.endswith(".pyc"):
                    continue
                path = here / name
                if path.is_symlink() or not path.is_file():
                    raise DomainError(
                        "path_not_allowed", "QAT.axera source files must be regular files"
                    )
                files[path.relative_to(root).as_posix()] = file_hash(path)
    except OSError as error:
        raise DomainError("result_parse_failed", "Cannot read QAT.axera source files") from error
    return files


def _copy_sources(source: Path, files: dict[str, str], target: Path) -> None:
    for name in files:
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, path)
    if _source_files(target) != files:
        raise DomainError("stale_context", "QAT.axera source changed while creating its snapshot")
