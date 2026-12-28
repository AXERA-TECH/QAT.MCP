"""Detached worker entry point."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .jobs import job_environment, process_start
from .store import file_hash, file_hash_request, now, read_json, write_json
from .workspace import digest, source_manifest


def inputs_match(expected: dict[str, str]) -> bool:
    try:
        return all(file_hash(Path(path)) == digest for path, digest in expected.items())
    except OSError:
        return False


@file_hash_request()
def main() -> None:
    folder = Path(sys.argv[1])
    plan = read_json(folder / "job.json")["plan"]
    pid = os.getpid()
    write_json(folder / "worker.json", {"pid": pid, "process_start": process_start(pid)})
    env = job_environment(plan["env_keys"])
    if plan.get("workspace"):
        env["QAT_MCP_WORKSPACE"] = plan["workspace"]
    input_hashes = plan.get("input_hashes", {})
    source_revisions = plan.get("source_revisions", {})
    workspace = Path(plan["cwd"]) if plan.get("workspace") == plan["cwd"] else None

    def bindings_match() -> bool:
        try:
            return inputs_match(input_hashes) and all(
                Path(path).is_dir() and digest(Path(path)) == checksum
                for path, checksum in source_revisions.items()
            )
        except OSError:
            return False

    if not bindings_match():
        print("A bound input artifact changed before execution", file=sys.stderr)
        exit_code = 2
    else:
        original_source = None
        try:
            if workspace is not None:
                original_source = source_manifest(workspace)
        except OSError:
            print("Could not read workspace source before execution", file=sys.stderr)
            exit_code = 2
        else:
            try:
                completed = subprocess.run(
                    plan["argv"], cwd=plan["cwd"], env=env, stdin=subprocess.DEVNULL, check=False
                )
                exit_code = completed.returncode
                if exit_code == 0 and plan.get("postprocess_argv") and bindings_match():
                    exit_code = subprocess.run(
                        plan["postprocess_argv"],
                        cwd=plan["cwd"],
                        env=env,
                        stdin=subprocess.DEVNULL,
                        check=False,
                    ).returncode
            except OSError:
                print("Could not start the configured project entrypoint", file=sys.stderr)
                exit_code = -1
        if original_source is not None and workspace is not None:
            try:
                current_source = source_manifest(workspace)
            except OSError:
                print("Could not verify workspace source after execution", file=sys.stderr)
                exit_code = exit_code or 2
            else:
                changed = sorted(
                    name
                    for name in original_source.keys() | current_source.keys()
                    if original_source.get(name) != current_source.get(name)
                )
                if changed:
                    print(
                        "workspace_modified_outside_mcp: workspace source changed during execution",
                        file=sys.stderr,
                    )
                    for name in changed:
                        print(f"  {json.dumps(name, ensure_ascii=False)}", file=sys.stderr)
                    exit_code = exit_code or 2
        if exit_code == 0 and not bindings_match():
            print("A bound input artifact changed during execution", file=sys.stderr)
            exit_code = 2
    write_json(
        folder / "result.json",
        {
            "status": "succeeded" if exit_code == 0 else "failed",
            "exit_code": exit_code,
            "at": now(),
        },
    )


if __name__ == "__main__":
    main()
