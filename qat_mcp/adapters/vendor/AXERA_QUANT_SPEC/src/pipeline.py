"""Check pipeline: runs every check layer in spec order and collects findings."""

from __future__ import annotations

import subprocess
from typing import List

from model_data import Finding
from operator_rules import check_operator_rules
from passive import check_passive_subgraphs
from patterns import mark_patterns
from qdq import check_qdq, check_quant_roles
from scope import check_model_scope
from verifier import Verifier


def run_all_checks(
    v: Verifier, checker: subprocess.CompletedProcess[str]
) -> List[Finding]:
    check_model_scope(v, checker)
    check_qdq(v)
    check_quant_roles(v)
    mark_patterns(v)
    check_operator_rules(v)
    check_passive_subgraphs(v)
    return v.findings
