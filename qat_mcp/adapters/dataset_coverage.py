"""Validate coverage reported by project entrypoints against the S2 sample manifest."""

import hashlib
import json
from pathlib import Path
from typing import Any

from qat_mcp.core.store import DomainError, confined, hash_value


class CoverageError(ValueError):
    """The checkpoint did not provide valid full-split evidence."""


def manifest(root: Path, name: Any, artifacts: set[Path]) -> tuple[dict, Path, str]:
    if not isinstance(name, str) or not name:
        raise CoverageError("A sample manifest must be declared")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise CoverageError("Manifest path must be relative to its evidence directory")
    try:
        path = confined(root, relative)
        if path not in artifacts:
            raise CoverageError("Sample manifest must be a registered artifact")
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, DomainError, UnicodeError, json.JSONDecodeError) as error:
        raise CoverageError("Sample manifest is unreadable or invalid JSON") from error
    if not isinstance(value, dict):
        raise CoverageError("Sample manifest must be a JSON object")
    return value, path, hashlib.sha256(raw).hexdigest()


def sample_ids(values: Any, label: str) -> set[str]:
    if (
        not isinstance(values, list)
        or not values
        or any(not isinstance(item, str) or not item.strip() for item in values)
    ):
        raise CoverageError(f"{label} requires nonempty string sample IDs")
    unique = set(values)
    if len(unique) != len(values):
        raise CoverageError(f"{label} contains duplicate sample IDs")
    return unique


def split_evidence(document: dict) -> dict:
    train = sample_ids(document.get("train"), "Training split")
    validation = sample_ids(document.get("validation"), "Validation split")
    if train & validation:
        raise CoverageError("Training and validation splits overlap")
    protocol = document.get("validation_protocol")
    if not isinstance(protocol, str) or not protocol.strip():
        raise CoverageError("Validation protocol is required")
    return {
        "validation_protocol": protocol,
        **{
            name: {"samples": len(ids), "sha256": hash_value(sorted(ids))}
            for name, ids in (("train", train), ("validation", validation))
        },
    }


def full_split(values: Any, expected: dict, label: str) -> None:
    ids = sample_ids(values, label)
    if len(ids) != expected["samples"] or hash_value(sorted(ids)) != expected["sha256"]:
        raise CoverageError(f"{label} does not match the complete declared split")


def indexed_rows(rows: Any, field: str, key_type: type, label: str) -> dict:
    if not isinstance(rows, list) or not rows:
        raise CoverageError(f"{label} requires evidence for each {field}")
    indexed = {}
    for row in rows:
        key = row.get(field) if isinstance(row, dict) else None
        if type(key) is not key_type or key in indexed:
            raise CoverageError(f"{label} requires unique {field} values")
        indexed[key] = row
    return indexed


def verify_coverage(mode: str, document: dict, data: dict, splits: dict) -> None:
    if data.get("protocol") != splits["validation_protocol"]:
        raise CoverageError("Evaluation protocol differs from the declared validation protocol")
    validation = splits["validation"]
    if mode == "validation":
        full_split(document.get("sample_ids"), validation, "Evaluation")
        metrics = data.get("metrics")
        samples = metrics.get("samples") if isinstance(metrics, dict) else None
        if type(samples) is not int or samples != validation["samples"]:
            raise CoverageError("Evaluation metrics must report the verified sample count")
        return

    training = indexed_rows(document.get("training"), "epoch", int, "Training")
    epochs = data.get("epochs")
    if (
        type(epochs) is not int
        or epochs != len(training)
        or sorted(training) != list(range(1, len(training) + 1))
    ):
        raise CoverageError("Training coverage must include consecutive epochs starting at 1")
    for epoch, row in training.items():
        full_split(row.get("sample_ids"), splits["train"], f"Training epoch {epoch}")
    selection = data.get("best_selection")
    candidates = indexed_rows(
        selection.get("candidates") if isinstance(selection, dict) else None,
        "checkpoint",
        str,
        "Candidate selection",
    )
    scored = indexed_rows(document.get("selection"), "checkpoint", str, "Validation")
    if scored.keys() != candidates.keys():
        raise CoverageError("Validation coverage must match the reported checkpoint candidates")
    for index, row in enumerate(scored.values(), 1):
        full_split(row.get("sample_ids"), validation, f"Candidate {index} validation")
