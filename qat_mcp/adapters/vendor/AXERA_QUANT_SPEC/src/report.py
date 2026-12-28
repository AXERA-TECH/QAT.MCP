"""Console report rendering. Output format is frozen; do not change."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import onnx
from rich.console import Console
from rich.table import Table

from model_data import Finding, Pattern


def grouped_findings(findings: Sequence[Finding]) -> List[Tuple[str, str, int, str, str]]:
    groups: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    for finding in findings:
        groups[(finding.severity, finding.rule, finding.message)].append(
            finding.location
        )
    severity_order = {"error": 0, "warn": 1, "info": 2}

    def rule_sort_key(rule: str) -> Tuple[Tuple[int, Any], ...]:
        return tuple(
            (0, int(part)) if part.isdigit() else (1, part)
            for part in re.split(r"(\d+)", rule)
            if part
        )

    rows = []
    for (severity, rule, message), locations in sorted(
        groups.items(),
        key=lambda item: (
            severity_order.get(item[0][0], 9),
            rule_sort_key(item[0][1]),
            item[0][2],
        ),
    ):
        examples = "; ".join(locations[:4])
        if len(locations) > 4:
            examples += f"; plus {len(locations) - 4} more"
        rows.append((severity, rule, len(locations), message, examples))
    return rows


def severity_style(severity: str) -> str:
    return {
        "error": "bold red",
        "warn": "bold yellow",
        "info": "cyan",
    }.get(severity, "white")


def print_finding_table(
    console: Console,
    title: str,
    severity: str,
    rows: Sequence[Tuple[str, str, int, str, str]],
) -> None:
    table = Table(
        title=title,
        title_style=severity_style(severity),
        header_style="bold",
    )
    table.add_column("Rule", no_wrap=True)
    table.add_column("Count", justify="right", no_wrap=True)
    table.add_column("Reason", ratio=3)
    table.add_column("Locations", ratio=2)
    matching_rows = [row for row in rows if row[0] == severity]
    if not matching_rows:
        return
    for _, rule, count, message, locations in matching_rows:
        table.add_row(rule, str(count), message, locations)
    console.print(table)


def print_report(
    console: Console,
    model_path: Path,
    model: onnx.ModelProto,
    check_value: bool,
    findings: Sequence[Finding],
    patterns: Sequence[Pattern],
) -> bool:
    counts = Counter(finding.severity for finding in findings)
    compliant = counts["error"] == 0
    summary = Table(title="QAT ONNX Verification", show_header=False)
    summary.add_column("Field", style="bold cyan", no_wrap=True)
    summary.add_column("Value")
    summary.add_row("Model", str(model_path))
    summary.add_row("check_value", str(check_value).lower())
    summary.add_row("Errors", str(counts["error"]))
    summary.add_row("Warnings", str(counts["warn"]))
    summary.add_row("Info", str(counts["info"]))
    summary.add_row("Nodes", str(len(model.graph.node)))
    summary.add_row(
        "Q / DQ",
        f"{sum(node.op_type == 'QuantizeLinear' for node in model.graph.node)} / "
        f"{sum(node.op_type == 'DequantizeLinear' for node in model.graph.node)}",
    )
    pattern_counts = Counter(pattern.kind for pattern in patterns)
    summary.add_row(
        "Patterns",
        ", ".join(f"{name} x {count}" for name, count in sorted(pattern_counts.items()))
        if pattern_counts
        else "none",
    )
    console.print(summary)

    operator_table = Table(title="Operator Statistics", header_style="bold")
    operator_table.add_column("Operator")
    operator_table.add_column("Count", justify="right")
    operator_counts = Counter(node.op_type for node in model.graph.node)
    for name, count in sorted(operator_counts.items()):
        operator_table.add_row(name, str(count))
    console.print(operator_table)

    rows = grouped_findings(findings)
    print_finding_table(console, "Errors", "error", rows)
    print_finding_table(console, "Warnings", "warn", rows)
    if any(row[0] == "info" for row in rows):
        print_finding_table(console, "Information", "info", rows)
    console.print(
        "[bold green]CHECK PASS[/bold green]"
        if compliant
        else "[bold red]CHECK FAILED[/bold red]"
    )
    return compliant


def print_load_failure(console: Console, model_path: Path, message: str) -> None:
    summary = Table(title="QAT ONNX Verification", show_header=False)
    summary.add_column("Field", style="bold cyan", no_wrap=True)
    summary.add_column("Value")
    summary.add_row("Model", str(model_path))
    summary.add_row("Status", "[red]LOAD FAILED[/red]")
    summary.add_row("Reason", message)
    console.print(summary)
    console.print("[bold red]CHECK FAILED[/bold red]")
