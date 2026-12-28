"""Small filesystem storage primitives shared by runtime components."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_file_hashes: ContextVar[dict | None] = ContextVar("file_hashes", default=None)
CACHE_MIN_AGE_NS = 1_000_000_000
MISSING_INPUT_FINGERPRINT = "input_fingerprint_missing"


class DomainError(Exception):
    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def now() -> str:
    return datetime.now(UTC).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def id_path(root: Path, identifier: str, prefix: str) -> Path:
    if not re.fullmatch(rf"{prefix}_[0-9a-f]{{32}}", identifier):
        raise DomainError("invalid_argument", f"Invalid {prefix} id")
    return root / identifier


def confined(root: Path, path: Path) -> Path:
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise DomainError("path_not_allowed", "Path falls outside the allowed directory")
    return resolved


def encode(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def hash_value(value: Any) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


@contextmanager
def file_hash_request():
    token = _file_hashes.set({})
    try:
        yield
    finally:
        _file_hashes.reset(token)


def _file_identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _cacheable(identity: tuple[int, ...]) -> bool:
    # Consecutive writes can share a filesystem timestamp, including ctime.
    return identity[-1] < time.time_ns() - CACHE_MIN_AGE_NS


def file_hash(path: Path) -> str:
    cache = _file_hashes.get()
    if cache is not None:
        key = _file_identity(path.stat())
        if _cacheable(key) and key in cache:
            return cache[key]
    with path.open("rb") as handle:
        before = _file_identity(os.fstat(handle.fileno()))
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        if before != _file_identity(os.fstat(handle.fileno())) or before != _file_identity(
            path.stat()
        ):
            raise OSError("File changed during checksum calculation")
    if cache is not None and _cacheable(before):
        cache[before] = checksum
    return checksum


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write_json(path: Path, value: Any) -> None:
    write_bytes(path, encode(value) + b"\n")


def write_bytes(path: Path, payload: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def locked(path: Path) -> Iterator[None]:
    with path.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
