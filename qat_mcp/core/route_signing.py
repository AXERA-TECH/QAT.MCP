"""Verify an operator's detached signature over a route proposal."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .store import DomainError, encode, hash_value

NAMESPACE = "qat-mcp-route"
APPROVAL_SECONDS = 600


def verify_route(
    allowed_signers: Path | None,
    proposal: dict[str, Any],
    signer: str | None,
    signature: str | None,
) -> dict[str, str]:
    if not signer or not re.fullmatch(r"[\w@.+-]{1,128}", signer) or not signature:
        raise DomainError("confirmation_required", "An operator signature is required")
    if not (0 < proposal["expires_at"] - int(time.time()) <= APPROVAL_SECONDS):
        raise DomainError(
            "confirmation_required", "Route approval expired or has an invalid deadline"
        )
    if allowed_signers is None or not allowed_signers.is_file():
        raise DomainError("unsupported_capability", "Trusted route signers are not configured")
    if len(signature) > 8192 or not signature.startswith("-----BEGIN SSH SIGNATURE-----"):
        raise DomainError("confirmation_required", "Invalid route signature")
    try:
        with TemporaryDirectory(prefix="qat-route-") as directory:
            auth = Path(directory) / "approval.sig"
            auth.write_text(signature, encoding="utf-8")
            result = subprocess.run(
                [
                    "ssh-keygen",
                    "-Y",
                    "verify",
                    "-f",
                    str(allowed_signers),
                    "-I",
                    signer,
                    "-n",
                    NAMESPACE,
                    "-s",
                    str(auth),
                ],
                input=encode(proposal),
                capture_output=True,
                timeout=5,
                check=False,
            )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DomainError(
            "unsupported_capability", "SSH signature verification is unavailable"
        ) from error
    if result.returncode:
        raise DomainError("confirmation_required", "Route signature did not match this proposal")
    return {"signer": signer, "signer_token_id": hash_value(signature)}
