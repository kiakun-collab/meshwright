# SPDX-License-Identifier: GPL-3.0-or-later
"""Standard skeleton and JSON/timing helpers for Blender scripts."""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from meshwright.errors import CheckError
from meshwright.result import EXIT_BLOCKED, EXIT_ERROR, EXIT_OK, status_to_exit_code


def parse_script_args(argv: list[str] | None = None) -> list[str]:
    args = sys.argv if argv is None else argv
    if "--" not in args:
        return []
    return list(args[args.index("--") + 1 :])


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays, mathutils objects and Paths into JSON types."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    # numpy scalar / ndarray or mathutils Vector/Quaternion/Matrix/Euler
    if hasattr(value, "tolist") and callable(value.tolist):
        return to_jsonable(value.tolist())
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    if hasattr(value, "__iter__"):
        return [to_jsonable(v) for v in value]
    return str(value)


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def require_non_empty(items: Any, label: str, code: str = "EMPTY_SELECTION") -> list[Any]:
    seq = list(items) if items is not None else []
    if not seq:
        raise CheckError(code, f"{label} must not be empty", "blocked")
    return seq


class TimingRecorder:
    """Record startup / load / exec / render timings and publish to MESHWRIGHT_TIMING_PATH."""

    def __init__(self) -> None:
        self.started_ns = time.monotonic_ns()
        start_env = os.environ.get("MESHWRIGHT_BLENDER_START_NS")
        self.startup_ms = (
            max(0, (self.started_ns - int(start_env)) // 1_000_000) if start_env else 0
        )
        self.loaded_ns: int | None = None
        self.render_ms = 0

    def mark_loaded(self) -> None:
        self.loaded_ns = time.monotonic_ns()

    def add_render_ms(self, ms: int) -> None:
        self.render_ms += max(0, int(ms))

    def finish(self) -> dict[str, int]:
        end_ns = time.monotonic_ns()
        load_ms = ((self.loaded_ns or end_ns) - self.started_ns) // 1_000_000
        exec_ms = max(0, (end_ns - (self.loaded_ns or end_ns)) // 1_000_000 - self.render_ms)
        timings = {
            "startup": self.startup_ms,
            "load": load_ms,
            "exec": exec_ms,
            "render": self.render_ms,
        }
        timing_path = os.environ.get("MESHWRIGHT_TIMING_PATH")
        if timing_path:
            try:
                Path(timing_path).write_text(json.dumps(timings), encoding="utf-8")
            except OSError:
                pass
        return timings


def run_guarded(
    fn: Callable[[list[str], TimingRecorder], dict[str, Any] | None],
    *,
    result_path_index: int | None = None,
    argv: list[str] | None = None,
) -> int:
    """Run a Blender script entrypoint with standardized CheckError / Exception handling."""
    args = parse_script_args(argv)
    timer = TimingRecorder()
    payload: dict[str, Any]
    exit_code = EXIT_OK
    try:
        out = fn(args, timer)
        payload = {"status": "ok", **(out or {})}
    except CheckError as exc:
        status = "blocked" if exc.status in ("blocked", "fail", "incomplete", "stale") else "error"
        payload = {
            "status": status,
            "code": exc.code,
            "error": str(exc),
        }
        exit_code = EXIT_BLOCKED if status == "blocked" else status_to_exit_code(status)
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        payload = {
            "status": "error",
            "code": type(exc).__name__,
            "error": str(exc),
        }
        exit_code = EXIT_ERROR
    payload["timing_ms"] = timer.finish()
    if result_path_index is not None and 0 <= result_path_index < len(args):
        write_json(args[result_path_index], payload)
    return exit_code
