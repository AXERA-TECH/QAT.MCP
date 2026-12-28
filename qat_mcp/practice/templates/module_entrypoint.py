"""Launch the project module pinned by the adapter operation."""

import os
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    module = sys.argv.pop(1)
    if not all(part.isidentifier() for part in module.split(".")):
        raise SystemExit("Invalid project module")
    sys.path.insert(0, os.environ.get("QAT_MCP_WORKSPACE", str(Path.cwd())))
    runpy.run_module(module, run_name="__main__", alter_sys=True)
