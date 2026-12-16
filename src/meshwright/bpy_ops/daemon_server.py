# SPDX-License-Identifier: GPL-3.0-or-later
"""Persistent warm headless Blender 5.x worker speaking JSON-lines over localhost TCP.

Eliminates the ~1.5-2.0s Blender cold start and redundant .blend reloads between
consecutive ``mw scene`` calls so interactive scene editing runs in milliseconds
(matching or beating GUI-bound Blender MCP servers without viewport redraw overhead).
"""

from __future__ import annotations

import json
import os
import socket
import time
import traceback
from pathlib import Path
from typing import Any

from meshwright.bpy_ops.io_formats import save_blend
from meshwright.bpy_ops.scene_engine import run_pipeline
from meshwright.bpy_ops.scene_ops import cleanup_checkpoints
from meshwright.bpy_ops.script_skeleton import parse_script_args, to_jsonable
from meshwright.errors import CheckError

_READ_ONLY_OPS = frozenset(
    {
        "scene.info",
        "spatial.bounds",
        "spatial.clash",
        "spatial.clearance",
        "spatial.visibility",
        "look.at",
        "look.sheet",
        "look.turntable",
        "session.checkpoint",
        "session.checkpoints",
    }
)


def _file_sig(path: Path) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
        return (str(path.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _write_state_atomic(state_path: Path, payload: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, state_path)


def serve(state_path: Path, idle_timeout: float, token: str) -> int:
    import bpy

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(1.0)
    host, port = srv.getsockname()

    started_at = time.time()
    last_activity = time.monotonic()
    loaded_sig: tuple[str, int, int] | None = None
    scene_dirty = False
    requests_served = 0
    total_exec_ms = 0

    state_info = {
        "pid": os.getpid(),
        "host": host,
        "port": port,
        "token": token,
        "blender_version": bpy.app.version_string.split()[0],
        "blender_path": bpy.app.binary_path,
        "started_at": started_at,
        "idle_timeout": float(idle_timeout),
    }
    _write_state_atomic(state_path, state_info)

    running = True
    try:
        while running:
            if idle_timeout > 0 and (time.monotonic() - last_activity) >= idle_timeout:
                break
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break

            last_activity = time.monotonic()
            with conn:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                rfile = conn.makefile("r", encoding="utf-8")
                wfile = conn.makefile("w", encoding="utf-8")
                raw_line = rfile.readline()
                if not raw_line:
                    continue
                try:
                    req = json.loads(raw_line)
                except ValueError as exc:
                    wfile.write(json.dumps({"status": "error", "code": "BAD_JSON", "error": str(exc)}) + "\n")
                    wfile.flush()
                    continue

                if req.get("token") != token:
                    wfile.write(
                        json.dumps({"status": "blocked", "code": "UNAUTHORIZED", "error": "Invalid token"}) + "\n"
                    )
                    wfile.flush()
                    continue

                action = req.get("action", "exec")
                if action == "ping":
                    avg_ms = round(total_exec_ms / requests_served, 2) if requests_served else 0.0
                    resp = {
                        "status": "ok",
                        "running": True,
                        "pid": os.getpid(),
                        "port": port,
                        "blender_version": state_info["blender_version"],
                        "blender_path": state_info["blender_path"],
                        "loaded_blend": loaded_sig[0] if loaded_sig else None,
                        "dirty": scene_dirty,
                        "requests_served": requests_served,
                        "avg_exec_ms": avg_ms,
                        "uptime_s": round(time.time() - started_at, 1),
                    }
                    wfile.write(json.dumps(resp, ensure_ascii=False) + "\n")
                    wfile.flush()
                    continue

                if action == "shutdown":
                    wfile.write(json.dumps({"status": "ok", "stopped": True}) + "\n")
                    wfile.flush()
                    running = False
                    continue

                if action != "exec":
                    wfile.write(json.dumps({"status": "blocked", "code": "UNKNOWN_ACTION", "error": action}) + "\n")
                    wfile.flush()
                    continue

                t0 = time.monotonic_ns()
                load_ms = 0
                cache_hit = False
                resp: dict[str, Any]
                try:
                    ops = req.get("ops") or []
                    blend_raw = req.get("blend_file")
                    in_session = bool(req.get("session", False))
                    save_out = req.get("save_out")
                    pack_res = bool(req.get("pack_resources", False))
                    compress = bool(req.get("compress", False))

                    t_load0 = time.monotonic_ns()
                    if in_session:
                        cache_hit = True
                    elif blend_raw:
                        bpath = Path(blend_raw).expanduser().resolve()
                        sig = _file_sig(bpath)
                        if sig is None:
                            raise CheckError("BLEND_NOT_FOUND", f"Blend file not found: {bpath}", "blocked")
                        if loaded_sig == sig and not scene_dirty:
                            cache_hit = True
                        else:
                            bpy.ops.wm.open_mainfile(filepath=str(bpath))
                            loaded_sig = sig
                            scene_dirty = False
                    else:
                        first_op = ops[0].get("op") if ops and isinstance(ops[0], dict) else None
                        already_clears = first_op == "scene.new" or (
                            first_op == "io.import" and bool(ops[0].get("clear_scene"))
                        )
                        if not already_clears:
                            bpy.ops.wm.read_homefile(use_empty=False, use_factory_startup=True)
                        loaded_sig = None
                        scene_dirty = False
                    load_ms = max(0, (time.monotonic_ns() - t_load0) // 1_000_000)

                    steps = run_pipeline(ops)
                    if any(s["op"] not in _READ_ONLY_OPS for s in steps):
                        scene_dirty = True

                    if save_out:
                        t_save0 = time.monotonic_ns()
                        save_res = save_blend(save_out, pack_resources=pack_res, compress=compress)
                        save_ms = max(0, (time.monotonic_ns() - t_save0) // 1_000_000)
                        steps.append(
                            {"index": len(steps), "op": "io.save_blend", "elapsed_ms": save_ms, "result": save_res}
                        )
                        saved_sig = _file_sig(Path(save_res["path"]))
                        if saved_sig is not None:
                            loaded_sig = saved_sig
                            scene_dirty = False
                    else:
                        # Update cache if the last op was itself io.save_blend.
                        if steps and steps[-1]["op"] == "io.save_blend":
                            saved_sig = _file_sig(Path(steps[-1]["result"]["path"]))
                            if saved_sig is not None:
                                loaded_sig = saved_sig
                                scene_dirty = False

                    total_ms = max(0, (time.monotonic_ns() - t0) // 1_000_000)
                    requests_served += 1
                    total_exec_ms += total_ms
                    resp = {
                        "status": "ok",
                        "daemon": True,
                        "cache_hit": cache_hit,
                        "blender_version": state_info["blender_version"],
                        "steps_executed": len(steps),
                        "steps": to_jsonable(steps),
                        "timing_ms": {
                            "startup": 0,
                            "load": load_ms,
                            "exec": max(0, total_ms - load_ms),
                            "render": 0,
                            "total": total_ms,
                        },
                    }
                except CheckError as exc:
                    status = "blocked" if exc.status in ("blocked", "fail", "incomplete", "stale") else "error"
                    resp = {
                        "status": status,
                        "daemon": True,
                        "blender_version": state_info["blender_version"],
                        "code": exc.code,
                        "error": str(exc),
                        "timing_ms": {"startup": 0, "load": load_ms, "exec": 0, "render": 0},
                    }
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    resp = {
                        "status": "error",
                        "daemon": True,
                        "blender_version": state_info["blender_version"],
                        "code": type(exc).__name__,
                        "error": str(exc),
                        "timing_ms": {"startup": 0, "load": load_ms, "exec": 0, "render": 0},
                    }

                wfile.write(json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n")
                wfile.flush()
    finally:
        cleanup_checkpoints()
        srv.close()
        try:
            if state_path.is_file():
                cur = json.loads(state_path.read_text(encoding="utf-8"))
                if cur.get("pid") == os.getpid():
                    state_path.unlink(missing_ok=True)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    cli_args = parse_script_args()
    if len(cli_args) < 3:
        raise SystemExit(2)
    raise SystemExit(serve(Path(cli_args[0]), float(cli_args[1]), cli_args[2]))
