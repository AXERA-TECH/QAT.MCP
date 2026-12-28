"""Source snapshots shipped with the AXERA adapter."""

import re
from pathlib import Path

from qat_mcp.core.store import confined, file_hash, read_json

from .axera_runtime import command

ROOT = Path(__file__).parent / "vendor"


def bundle(name: str) -> tuple[Path, dict]:
    return ROOT / name, read_json(ROOT / "manifest.json")[name]


def verified(name: str) -> bool:
    root, manifest = bundle(name)
    try:
        return all(
            file_hash(confined(root, Path(path))) == digest
            for path, digest in manifest["files"].items()
        )
    except OSError:
        return False


def quant_spec_upstream(workspace: Path) -> dict[str, str | None]:
    _, manifest = bundle("AXERA_QUANT_SPEC")
    local = manifest["revision"]
    result = command(
        [
            "git",
            "-c",
            "credential.interactive=false",
            "ls-remote",
            manifest["upstream"] + ".git",
            "HEAD",
        ],
        workspace,
        timeout=5,
    )
    remote = None
    if result is not None and result.returncode == 0:
        match = re.fullmatch(r"([0-9a-f]{40})\s+HEAD", result.stdout.strip())
        if match:
            remote = match[1]
    status = "unavailable" if remote is None else "up_to_date" if remote == local else "different"
    return {"bundled_revision": local, "github_head": remote, "status": status}
