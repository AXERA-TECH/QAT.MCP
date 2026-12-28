"""Isolated source workspaces and their source fingerprints."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from difflib import unified_diff
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .config import Project
from .store import (
    DomainError,
    confined,
    file_hash,
    hash_value,
    id_path,
    locked,
    new_id,
    now,
    read_json,
    write_json,
)

EXCLUDED_DIRS = {".git", ".venv", "__pycache__", "runs", ".pytest_cache", ".ruff_cache"}


def _git(root: Path, *args: str, allow_missing: bool = False) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(root), *args], input=b"", capture_output=True, check=False, timeout=90
    )
    if allow_missing and completed.returncode == 1:
        return b""
    if completed.returncode:
        raise DomainError("workspace_create_failed", "Git workspace operation failed")
    return completed.stdout


def workspace_files(root: Path):
    for directory, subdirs, files in os.walk(root):
        here = Path(directory)
        links = [item for item in subdirs if (here / item).is_symlink()]
        subdirs[:] = [item for item in subdirs if item not in EXCLUDED_DIRS and item not in links]
        for name in (*files, *links):
            if name != ".git":
                yield here / name


def source_manifest(root: Path) -> dict[str, str]:
    return {
        item.relative_to(root).as_posix(): os.readlink(item)
        if item.is_symlink()
        else file_hash(item)
        for item in workspace_files(root)
        if item.is_symlink() or item.is_file()
    }


def digest(root: Path) -> str:
    return hash_value(sorted(source_manifest(root).items()))


def patch_review_diff(before: Path, after: Path, changes: list[dict[str, str | None]]) -> bytes:
    review = []
    for change in changes:
        path = Path(change["path"])
        contents = []
        labels = []
        for root, side, prefix in ((before, "before", "a"), (after, "after", "b")):
            checksum = change[side]
            if checksum is None:
                contents.append(b"")
                labels.append("/dev/null")
                continue
            try:
                content = confined(root, path).read_bytes()
            except OSError as error:
                raise DomainError("stale_context", "Patch source could not be read") from error
            if hashlib.sha256(content).hexdigest() != checksum:
                raise DomainError("stale_context", "Source changed while preparing patch review")
            contents.append(content)
            label = f"{prefix}/{path.as_posix()}"
            labels.append(json.dumps(label, ensure_ascii=False))
        try:
            old, new = (content.decode("utf-8") for content in contents)
        except UnicodeDecodeError:
            old = new = "\0"
        if "\0" in old or "\0" in new:
            review.append(f"Binary files {labels[0]} and {labels[1]} differ\n")
            continue
        if not old and not new:
            review.append(f"Empty file change from {labels[0]} to {labels[1]}\n")
            continue
        for line in unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True), *labels
        ):
            review.append(
                line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            )
    return "".join(review).encode("utf-8")


class WorkspaceManager:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.root = project.state_dir / "workspaces"
        self.root.mkdir(parents=True, exist_ok=True)

    def folder(self, workspace_id: str) -> Path:
        path = id_path(self.root, workspace_id, "ws")
        if not (path / "workspace.json").is_file():
            raise DomainError("workspace_not_found", "Workspace does not exist")
        return path

    def get(self, workspace_id: str) -> dict[str, Any]:
        return read_json(self.folder(workspace_id) / "workspace.json")

    def list(self) -> list[dict[str, Any]]:
        return [read_json(path) for path in sorted(self.root.glob("ws_*/workspace.json"))]

    def snapshot_source(self, folder: Path, checksum: str, *, source: Path | None = None) -> Path:
        target = confined(folder, Path("source/revisions") / checksum)
        if target.exists():
            if digest(target) != checksum:
                raise DomainError("stale_context", "Source revision snapshot changed")
            return target
        checkout = source if source is not None else folder / "pkg"
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as scratch:
            staged = Path(scratch) / "pkg"
            staged.mkdir()
            for item in workspace_files(checkout):
                destination = staged / item.relative_to(checkout)
                destination.parent.mkdir(parents=True, exist_ok=True)
                if item.is_symlink():
                    destination.symlink_to(os.readlink(item))
                elif item.is_file():
                    shutil.copy2(item, destination)
            if digest(staged) != checksum or digest(checkout) != checksum:
                raise DomainError("stale_context", "Workspace changed while capturing source")
            staged.rename(target)
        return target

    def install_revision(
        self, folder: Path, before: str, after: str, changes: list[dict[str, Any]]
    ) -> None:
        """Install authorized files. A retry can finish a partially installed revision."""
        checkout = folder / "pkg"
        original = confined(folder, Path("source/revisions") / before)
        revision = confined(folder, Path("source/revisions") / after)
        current = source_manifest(checkout)
        expected = source_manifest(original)
        for change in changes:
            name = change["path"]
            if current.get(name) not in (change["before"], change["after"]):
                raise DomainError("stale_context", "Source changed since the patch was planned")
            if change["before"] is None:
                current.pop(name, None)
            else:
                current[name] = change["before"]
        if current != expected:
            raise DomainError("stale_context", "Unrelated source changes must be resolved first")
        for change in changes:
            path = Path(change["path"])
            target = confined(checkout, path)
            if target != checkout / path or (target.exists() and not target.is_file()):
                raise DomainError(
                    "path_not_allowed", "Patch can only replace ordinary source files"
                )
            if change["after"] is None:
                target.unlink(missing_ok=True)
            elif not target.is_file() or file_hash(target) != change["after"]:
                target.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=target.parent) as temporary:
                    staged = Path(temporary) / "file"
                    shutil.copy2(revision / path, staged)
                    staged.replace(target)
        if digest(checkout) != after:
            raise DomainError(
                "stale_context", "Patched workspace does not match the signed revision"
            )

    def close(self, workspace_id: str) -> dict[str, Any]:
        with locked(self.root / ".creation.lock"):
            folder = self.folder(workspace_id)
            metadata = self.get(workspace_id)
            if metadata["status"] != "closed":
                metadata.update(status="closed", closed_at=now())
                write_json(folder / "workspace.json", metadata)
            return metadata

    def create(self, mode: str = "auto", *, reuse: bool = True) -> dict[str, Any]:
        with locked(self.root / ".creation.lock"):
            active = [item for item in self.list() if item["status"] == "active"]
            if active:
                if reuse and mode in {"auto", active[0]["mode"]}:
                    return active[0] | {"reused": True}
                raise DomainError("job_busy", "An active workspace already exists")
            return self._create(mode)

    def _create(self, mode: str) -> dict[str, Any]:
        source = self.project.root
        has_git = (source / ".git").exists()
        status = (
            _git(source, "status", "--porcelain=v1", "-z", "--untracked-files=all")
            if has_git
            else b""
        )
        revision = None
        if has_git:
            commit = _git(source, "rev-parse", "--verify", "--quiet", "HEAD", allow_missing=True)
            revision = commit.decode().strip() or None
        if mode == "auto":
            mode = (
                "git_worktree"
                if revision and not status and not self.project.link_paths
                else "copy"
            )
        if mode not in {"git_worktree", "copy", "snapshot"}:
            raise DomainError("invalid_argument", "Unsupported workspace mode")
        if mode == "git_worktree" and (not revision or status):
            raise DomainError("source_dirty", "Worktree requires a clean Git project with a commit")
        if mode == "git_worktree" and self.project.link_paths:
            raise DomainError("invalid_argument", "Linked assets require a copy or snapshot")

        workspace_id = new_id("ws")
        folder = self.root / workspace_id
        checkout = folder / "pkg"
        folder.mkdir(mode=0o700)
        try:
            (folder / "flow").mkdir()
            if mode == "git_worktree":
                _git(source, "worktree", "add", "--detach", str(checkout), revision)
                for path in workspace_files(checkout):
                    if path.is_symlink():
                        confined(checkout, path.relative_to(checkout))
            else:
                checkout.mkdir()
                self._copy(checkout, has_git)
            dirty_diff = None
            if has_git and status:
                baseline = (
                    revision
                    or _git(source, "hash-object", "-t", "tree", "--stdin").decode().strip()
                )
                source_state = folder / "source"
                source_state.mkdir()
                (source_state / "source-status.bin").write_bytes(status)
                diff = source_state / "source.diff"
                diff.write_bytes(_git(source, "diff", "--binary", baseline))
                dirty_diff = file_hash(diff)
            metadata = {
                "workspace_id": workspace_id,
                "project": self.project.id,
                "path": str(checkout),
                "mode": mode,
                "layout_version": 2,
                "status": "active",
                "source": {
                    "base_rev": revision,
                    "source_dirty": bool(status),
                    "dirty_diff_sha256": dirty_diff,
                    "symlinks": list(self.project.link_paths),
                },
                "digest": digest(checkout),
                "created_at": now(),
            }
            self.snapshot_source(folder, metadata["digest"])
            write_json(folder / "workspace.json", metadata)
            return metadata
        except BaseException:
            if mode == "git_worktree" and checkout.exists():
                _git(source, "worktree", "remove", "--force", str(checkout))
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def _copy(self, checkout: Path, has_git: bool) -> None:
        source = self.project.root
        linked = set(self.project.link_paths)
        if has_git:
            result = _git(source, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
            relatives = {Path(os.fsdecode(item)) for item in result.split(b"\0") if item}
        else:
            relatives = {item.relative_to(source) for item in workspace_files(source)}
        asset_paths = {Path(item) for item in linked}
        for relative in sorted(relatives | asset_paths):
            if any(asset in relative.parents for asset in asset_paths):
                continue
            original = source / relative
            target = checkout / relative
            confined(checkout, relative.parent)
            if relative in asset_paths:
                resolved = self.project.linked_asset(relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(resolved, target_is_directory=resolved.is_dir())
                continue
            if not original.exists() and not original.is_symlink():
                continue
            resolved = confined(source, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            if original.is_symlink():
                relative_target = checkout / resolved.relative_to(source)
                target.symlink_to(os.path.relpath(relative_target, target.parent))
            elif original.is_file():
                shutil.copy2(original, target)
