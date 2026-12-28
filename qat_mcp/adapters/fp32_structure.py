"""Advisory structure checks shared by AXERA project adapters."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from qat_mcp.core.workspace import workspace_files

ROTARY_NAME = re.compile(
    r"rotary|(?:^|[._])rope(?:$|[._]|embedding|position|layer|module)", re.IGNORECASE
)
ROTARY_OPS = {
    "rotaryembedding",
    "rotary_embedding",
    "rotary_position_embedding",
    "apply_rotary_emb",
    "apply_rotary_pos_emb",
    "rotary_pos_emb",
    "rope",
}


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _inline_rotation(node: ast.AST) -> bool:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub)):
        return False
    if not all(
        isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult)
        for term in (node.left, node.right)
    ):
        return False
    names = {_name(part).lower() for part in ast.walk(node)}
    return (
        any(re.search(r"(?:^|_)cos(?:$|_)", name) for name in names)
        and any(re.search(r"(?:^|_)sin(?:$|_)", name) for name in names)
        and (
            bool(names & {"rotate_half", "rotate_every_two"})
            or (
                bool(names & {"cat", "concat", "concatenate", "stack"})
                and any(isinstance(part, ast.USub) for part in ast.walk(node))
            )
        )
    )


def _source_candidates(workspace: Path) -> tuple[list[dict[str, Any]], int]:
    candidates = []
    scanned = 0
    paths = sorted(path for path in workspace_files(workspace) if path.suffix == ".py")
    for path in paths[:1000]:
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 512 * 1024:
                continue
            tree = ast.parse(path.read_bytes())
        except (OSError, ValueError, SyntaxError, RecursionError):
            continue
        scanned += 1
        for node in ast.walk(tree):
            named_rotary_call = isinstance(node, ast.Call) and ROTARY_NAME.search(_name(node.func))
            if named_rotary_call or _inline_rotation(node):
                candidates.append(
                    {
                        "source": "workspace_python",
                        "path": path.relative_to(workspace).as_posix(),
                        "line": node.lineno,
                    }
                )
                break
        if len(candidates) >= 8:
            break
    return candidates, scanned


def inspect_fp32_structure(workspace: Path, data: dict[str, Any]) -> dict[str, Any]:
    """Report RoPE signals without changing the project structure verdict."""
    operators = data.get("graph_operators")
    operators = (
        sorted({op for op in operators if isinstance(op, str) and op})
        if isinstance(operators, list)
        else []
    )
    # Accept names qualified by an ONNX domain or a torch namespace/overload.
    names = {part for op in operators for part in re.split(r"[.:]+", op.casefold())}
    confirmed = sorted(names & ROTARY_OPS)
    evidence: list[dict[str, Any]] = [{"source": "fp32_graph", "operator": op} for op in confirmed]
    modules = data.get("modules")
    if isinstance(modules, dict):
        evidence.extend(
            {"source": "fp32_modules", "module": name, "type": label}
            for name, label in sorted(modules.items())
            if isinstance(label, str) and (ROTARY_NAME.search(label) or ROTARY_NAME.search(name))
        )
    if (
        {"cos", "sin", "mul"} <= names
        and names & {"add", "sub"}
        and names & {"cat", "concat", "stack"}
    ):
        evidence.append({"source": "fp32_graph", "pattern": "trigonometric_rotation_candidate"})
    scanned = 0
    if not evidence:
        evidence, scanned = _source_candidates(workspace)
    complete = bool(operators) and data.get("graph_complete") is True
    if confirmed:
        status = "detected"
    elif evidence:
        status = "candidate"
    elif complete:
        status = "not_detected"
    else:
        status = "insufficient_evidence"
    symptoms = {"detected": "rope_detected", "candidate": "rope_candidate"}
    return {
        "rope": {
            "status": status,
            "evidence": evidence[:20],
            "coverage": {
                "graph_complete": complete,
                "graph_operator_count": len(operators),
                "workspace_python_files_parsed": scanned,
            },
        },
        "structure_tags": ["rope"] if evidence else [],
        "symptoms": [symptoms[status]] if status in symptoms else [],
    }
