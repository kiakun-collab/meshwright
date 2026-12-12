# SPDX-License-Identifier: Apache-2.0
"""Blender entry point that calls ``module.func(*args)``: ``-- <module> <func> [args...]``.

Used by :func:`meshwright.blender.runner.run_module` so library functions can run
inside Blender without ``--python-expr``.
"""

import importlib
import json
import os
import sys
import time
from pathlib import Path


def _write_timing(startup_ms, exec_ms):
    timing_path = os.environ.get("MESHWRIGHT_TIMING_PATH")
    if not timing_path:
        return
    try:
        Path(timing_path).write_text(
            json.dumps({"startup": startup_ms, "load": 0, "exec": exec_ms}), encoding="utf-8"
        )
    except OSError:
        pass


def main(argv):
    started = time.monotonic_ns()
    start_env = os.environ.get("MESHWRIGHT_BLENDER_START_NS")
    startup_ms = max(0, (started - int(start_env)) // 1_000_000) if start_env else 0
    if "--" not in argv:
        raise SystemExit("usage: _module_entry.py -- <module> <func> [args...]")
    rest = argv[argv.index("--") + 1:]
    if len(rest) < 2:
        raise SystemExit("usage: _module_entry.py -- <module> <func> [args...]")
    module_name, func_name, *func_args = rest
    fn = getattr(importlib.import_module(module_name), func_name)
    try:
        result = fn(*func_args)
    finally:
        _write_timing(startup_ms, max(0, (time.monotonic_ns() - started) // 1_000_000))
    if isinstance(result, int) and not isinstance(result, bool) and result:
        raise SystemExit(result)


if __name__ == "__main__":
    main(sys.argv)
