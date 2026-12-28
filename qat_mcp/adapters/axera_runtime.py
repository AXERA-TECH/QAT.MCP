"""Probes run by the target AXERA environment's interpreter."""

from __future__ import annotations

import json
import platform
import re
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

from qat_mcp.core.config import Project
from qat_mcp.core.jobs import job_environment
from qat_mcp.core.store import MISSING_INPUT_FINGERPRINT, hash_value

DEPENDENCIES = {
    "torch": ("torch", "==2.6.0"),
    "onnxruntime": ("onnxruntime", "==1.21.0"),
    "onnx-simplifier": ("onnxsim", ""),
    "onnx": ("onnx", ">=1.16,<1.20.0"),
    "onnx-ir": ("onnx_ir", "<0.1.16"),
    "onnxscript": ("onnxscript", "==0.6.2"),
    "onnx-graphsurgeon": ("onnx_graphsurgeon", ""),
    "onnxslim": ("onnxslim", ""),
}
CUDA_BUILDS = {"cu118": (11, 8), "cu124": (12, 4), "cu126": (12, 6)}

PROBE = """
import importlib
import json
import platform
import sys
from importlib.metadata import version

report = {"python": platform.python_version(), "implementation": platform.python_implementation(),
          "system": platform.system(), "machine": platform.machine(), "packages": {}, "errors": {}}
for dependency in sys.argv[2:]:
    distribution, module = dependency.split(":", 1)
    try:
        report["packages"][distribution] = version(distribution)
        importlib.import_module(module)
    except Exception as error:
        report["errors"][distribution] = type(error).__name__
report["cuda"] = {"available": False, "operation_passed": False}
try:
    import torch
    report["torch_version"] = getattr(torch, "__version__", None)
    cuda = report["cuda"]
    cuda.update(version=torch.version.cuda, available=torch.cuda.is_available())
    device = sys.argv[1]
    if cuda["available"] and torch.device(device).type == "cuda":
        cuda["device"] = torch.cuda.get_device_name(device)
        cuda["operation_passed"] = (torch.ones(2, device=device) + 1).sum().item() == 4
except Exception as error:
    report["errors"]["cuda"] = type(error).__name__
print(json.dumps(report))
"""

PACKAGE_VERSIONS = """
import json
import sys
from importlib.metadata import distributions

names = set(sys.argv[1:])
print(json.dumps({d.metadata["Name"].lower().replace("_", "-"): d.version
                  for d in distributions()
                  if d.metadata["Name"].lower().replace("_", "-") in names}))
"""

ENVIRONMENT_IDENTITY = """
import json
import sys
import sysconfig
from importlib.metadata import distributions

packages = sorted(
    (name.lower().replace("_", "-"), d.version)
    for d in distributions()
    if (name := d.metadata.get("Name")) and d.version
)
print(json.dumps({"python": sys.version, "prefix": sys.prefix,
                  "abi": sysconfig.get_config_var("SOABI"), "packages": packages}))
"""

_environment_cache: ContextVar[dict | None] = ContextVar("environment_cache", default=None)
_EXCEPTION_LINE = re.compile(
    r"^([\w.]*(?:Error|Exception)|KeyboardInterrupt|SystemExit)(?::[ \t]*(.*))?$",
    re.MULTILINE,
)
_MISSING_MODULE = re.compile(r"""No module named ['"]([\w.]+)['"]""")
_ENVIRONMENT_MODULES = {module for module, _ in DEPENDENCIES.values()} | {"axnn"}


@contextmanager
def environment_fingerprint_request():
    token = _environment_cache.set({})
    try:
        yield
    finally:
        _environment_cache.reset(token)


def environment_fingerprint(
    python: Path, workspace: Path, *, cuda: bool, env_keys: tuple[str, ...] = ()
) -> str | None:
    visible_devices = job_environment(env_keys).get("CUDA_VISIBLE_DEVICES") if cuda else None
    cache = _environment_cache.get()
    key = (python, workspace, cuda, visible_devices)
    if cache is None:
        return _environment_fingerprint(python, workspace, cuda, visible_devices)
    if key not in cache:
        cache[key] = _environment_fingerprint(python, workspace, cuda, visible_devices)
    return cache[key]


def _environment_fingerprint(
    python: Path, workspace: Path, cuda: bool, visible_devices: str | None
) -> str | None:
    try:
        executable = python.resolve(strict=True)
        stat = executable.stat()
    except (FileNotFoundError, NotADirectoryError):
        return MISSING_INPUT_FINGERPRINT
    except (OSError, RuntimeError):
        return None
    report = python_report(python, workspace, ENVIRONMENT_IDENTITY, ())
    if report is None:
        return None
    identity = {
        "report": report,
        "python": str(python),
        "executable": str(executable),
        "stat": [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns],
    }
    if cuda:
        driver = command(
            ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
            workspace,
            timeout=5,
        )
        if driver is None or driver.returncode or not driver.stdout.strip():
            return None
        identity["gpu_driver"] = sorted(driver.stdout.splitlines())
        identity["visible_devices"] = visible_devices
    return hash_value(identity)


def classify_environment_failure(log_tail: str, *, workspace: Path | None = None) -> str | None:
    exceptions = _EXCEPTION_LINE.findall(log_tail)
    if not exceptions:
        return None
    kind, message = exceptions[-1]
    kind = kind.rsplit(".", 1)[-1]
    if kind == "ModuleNotFoundError":
        match = _MISSING_MODULE.fullmatch(message.strip())
        if match is None or (module := match[1]) not in _ENVIRONMENT_MODULES:
            return None
        if workspace is not None and any(
            (root / f"{module}.py").exists() or (root / module).is_dir()
            for root in (workspace, workspace / "src")
        ):
            return None
        return "missing_module"
    message = message.lower()
    if any(
        text in message
        for text in (
            "undefined symbol",
            "wrong elf class",
            "numpy.dtype size changed",
            "binary incompatibility",
        )
    ):
        return "abi_mismatch"
    if any(
        text in message
        for text in (
            "cannot open shared object file",
            "dll load failed",
            "image not found in dyld",
        )
    ):
        return "missing_shared_lib"
    if kind in {"ImportError", "RuntimeError"} and (
        "compiled against" in message
        or "requires version" in message
        or "version mismatch" in message
    ):
        return "version_mismatch"
    if kind == "RuntimeError" and any(
        text in message
        for text in (
            "cuda initialization",
            "cuda driver initialization failed",
            "no nvidia driver",
            "cuda driver version is insufficient",
            "cannot re-initialize cuda",
            "cuda error: initialization error",
        )
    ):
        return "init_failed"
    return None


def command(
    argv: list[str], cwd: Path, *, timeout: int = 120, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def python_report(
    python: Path,
    workspace: Path,
    script: str,
    args: Iterable[str],
    *,
    env: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    result = command([str(python), "-c", script, *args], workspace, env=env)
    if result is None or result.returncode:
        return None
    try:
        report = json.loads(result.stdout.splitlines()[-1])
        return report if isinstance(report, dict) else None
    except (IndexError, ValueError):
        return None


def environment_probe(project: Project, workspace: Path) -> tuple[bool, dict[str, Any]]:
    python = project.python_for(workspace)
    result = command(["nvidia-smi", "-q", "-x"], workspace, timeout=5)
    gpu_info: dict[str, Any] = {"driver_version": None, "cuda_max": None, "gpus": []}
    if result is not None and result.returncode == 0:
        try:
            driver = ET.fromstring(result.stdout)
        except ET.ParseError:
            driver = None
        if driver is not None:
            gpu_info = {
                "driver_version": driver.findtext("driver_version"),
                "cuda_max": driver.findtext("cuda_version"),
                "gpus": [
                    {"name": gpu.findtext("product_name"), "pci_bus_id": gpu.get("id")}
                    for gpu in driver.findall("gpu")
                ],
            }
    python_info = python_report(
        python,
        workspace,
        "import json, platform, sysconfig; "
        "print(json.dumps({'version': platform.python_version(), 'abi': sysconfig.get_config_var('SOABI')}))",
        (),
    )
    report = gpu_info | {
        "system": platform.system(),
        "machine": platform.machine(),
        "python_path": str(python),
        "python": python_info,
        "install_mode": "uv" if project.python is None else "configured",
    }
    return bool(gpu_info["cuda_max"] and gpu_info["gpus"]), report


def _base_version(raw: str | None) -> str | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return Version(raw).base_version
    except InvalidVersion:
        return None


def _torch_build_matches(
    expected: str | None,
    metadata_version: str | None,
    runtime_version: str | None,
    cuda_version: str | None,
) -> bool:
    if not expected:
        return False
    expected_base = _base_version(expected)
    installed_base = _base_version(metadata_version)
    if expected_base is None or installed_base != expected_base:
        return False
    pinned = re.fullmatch(r"2\.6\.0\+(cu118|cu124|cu126)", expected)
    if pinned is None:
        return metadata_version == expected
    tag = pinned[1]
    major, minor = CUDA_BUILDS[tag]
    expected_cuda = f"{major}.{minor}"
    if isinstance(metadata_version, str) and "+" in metadata_version and metadata_version != expected:
        return False
    if isinstance(runtime_version, str) and "+" in runtime_version and runtime_version != expected:
        return False
    if cuda_version is not None:
        return isinstance(cuda_version, str) and (
            cuda_version == expected_cuda or cuda_version.startswith(f"{expected_cuda}.")
        )
    return isinstance(metadata_version, str) and metadata_version == expected


def environment_dependencies(
    project: Project, workspace: Path, compiler_python: Path, probe: dict[str, Any]
) -> tuple[bool, dict[str, Any]]:
    if "cuda_max" not in probe:
        _, probe = environment_probe(project, workspace)
    expected = project.profile.get("torch_version")
    pinned = (
        re.fullmatch(r"2\.6\.0\+(cu118|cu124|cu126)", expected)
        if isinstance(expected, str)
        else None
    )
    cuda = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)?", probe["cuda_max"] or "")
    limit = tuple(map(int, cuda.groups())) if cuda else ()
    candidates = [tag for tag, version in CUDA_BUILDS.items() if version <= limit]
    selected = pinned[1] if pinned and pinned[1] in candidates else None
    suggested = candidates[-1] if candidates and expected is None else None
    python = project.python_for(workspace)
    installed = python_report(python, workspace, PACKAGE_VERSIONS, DEPENDENCIES) or {}
    missing = [name for name in DEPENDENCIES if name not in installed]
    mismatches = [
        name
        for name, (_, pin) in DEPENDENCIES.items()
        if name in installed and installed[name] not in SpecifierSet(pin)
    ]
    if expected and "torch" in installed and "torch" not in mismatches:
        metadata_torch = installed["torch"]
        runtime_torch = None
        torch_cuda = None
        if "+" not in metadata_torch and pinned is not None:
            torch_info = python_report(
                python,
                workspace,
                "import json, torch; print(json.dumps({'version': getattr(torch, '__version__', None), "
                "'cuda': getattr(torch.version, 'cuda', None)}))",
                (),
            )
            if torch_info is not None:
                runtime_torch = torch_info.get("version")
                torch_cuda = torch_info.get("cuda")
        if not _torch_build_matches(expected, metadata_torch, runtime_torch, torch_cuda):
            mismatches.append("torch")
    build = selected or suggested
    compiler_requirements = {"axnn": "==9.0"} | {
        name: DEPENDENCIES[name][1] for name in ("onnx", "onnxruntime", "onnx-ir", "onnxscript")
    }
    compiler_packages = (
        python_report(compiler_python, workspace, PACKAGE_VERSIONS, compiler_requirements) or {}
    )
    compiler_missing = [name for name in compiler_requirements if name not in compiler_packages]
    compiler_mismatches = [
        name
        for name, pin in compiler_requirements.items()
        if name in compiler_packages and compiler_packages[name] not in SpecifierSet(pin)
    ]
    return bool(
        selected and not (missing or mismatches or compiler_missing or compiler_mismatches)
    ), {
        "python_path": str(python),
        "requirements": [name + pin for name, (_, pin) in DEPENDENCIES.items()],
        "installed": installed,
        "missing": missing,
        "version_mismatches": mismatches,
        "torch_version_expected": expected,
        "cuda_max": probe["cuda_max"],
        "torch_cuda_candidates": candidates,
        "torch_cuda_selected": selected,
        "torch_cuda_suggested": suggested,
        "torch_index_url": f"https://download.pytorch.org/whl/{build}" if build else None,
        "compiler": {
            "python_path": str(compiler_python),
            "requirements": [name + pin for name, pin in compiler_requirements.items()],
            "installed": compiler_packages,
            "missing": compiler_missing,
            "version_mismatches": compiler_mismatches,
        },
    }


def environment(project: Project, workspace: Path) -> tuple[bool, dict[str, Any]]:
    device = project.profile.get("device", "cuda:0")
    python = project.python_for(workspace)
    args = [device, *(f"{name}:{module}" for name, (module, _) in DEPENDENCIES.items())]
    report = python_report(python, workspace, PROBE, args, env=job_environment(project.env_keys))
    if report is None:
        return False, {"reason": "environment_probe_failed", "python_path": str(python)}
    expected_torch = project.profile.get("torch_version")
    report["python_path"] = str(python)
    packages = report["packages"]
    report["version_mismatches"] = [
        name
        for name, (_, spec) in DEPENDENCIES.items()
        if packages.get(name, "") not in SpecifierSet(spec)
    ]
    report["torch_version_expected"] = expected_torch
    torch_build_ok = _torch_build_matches(
        expected_torch,
        packages.get("torch"),
        report.get("torch_version"),
        report["cuda"].get("version"),
    )
    report["torch_build_ok"] = torch_build_ok
    driver = command(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], workspace
    )
    if driver is not None and driver.returncode == 0:
        report["driver_versions"] = sorted(set(driver.stdout.splitlines()))
    return (
        report["system"] == "Linux"
        and report["machine"] == "x86_64"
        and not report["errors"]
        and not report["version_mismatches"]
        and torch_build_ok
        and report["cuda"]["operation_passed"],
        report,
    )
