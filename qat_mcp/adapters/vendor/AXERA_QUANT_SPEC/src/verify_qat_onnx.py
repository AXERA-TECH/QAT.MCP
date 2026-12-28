#!/usr/bin/env python3
"""Verify an ONNX QDQ model against the repository ax quant spec."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from rich.console import Console

from model_data import checker_result, load_result, subprocess_error
from pipeline import run_all_checks
from report import print_load_failure, print_report
from verifier import Verifier


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify an ONNX QDQ model against the repository ax quant spec."
    )
    parser.add_argument(
        "-m",
        "--model",
        required=True,
        type=Path,
        help="Path to the ONNX model.",
    )
    parser.add_argument(
        "-c",
        "--check-value",
        action="store_true",
        help="Enable QDQ pair, zero_point, and bias scale value checks.",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    console = Console()
    model_path = arguments.model.expanduser()
    if not model_path.is_file():
        print_load_failure(console, model_path, "The model file does not exist.")
        return 2
    load_check = load_result(model_path)
    if load_check.returncode != 0:
        print_load_failure(console, model_path, subprocess_error(load_check))
        return 2
    model = onnx.load(model_path)
    checker = checker_result(model_path)
    verifier = Verifier(model, arguments.check_value)
    findings = run_all_checks(verifier, checker)
    compliant = print_report(
        console,
        model_path,
        model,
        arguments.check_value,
        findings,
        verifier.patterns,
    )
    return 0 if compliant else 1


if __name__ == "__main__":
    raise SystemExit(main())
