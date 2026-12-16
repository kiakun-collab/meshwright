# SPDX-License-Identifier: Apache-2.0
"""Client and lifecycle manager for the warm persistent headless Blender worker.

Keeps one headless Blender 5.x process alive on ``127.0.0.1`` with an ephemeral port,
token authentication and idle auto-shutdown so repeated ``mw scene`` commands run in
milliseconds instead of paying a ~1.5-2.0s Blender startup every time.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from meshwright.blender.runner import (
    BOOTSTRAP,
    PACKAGE_DIR,
    _cache_dir,
    check_environment,
    gpu_lock,
    resolve_blender_binary,
)
from meshwright.result import EXIT_BLOCKED, EXIT_ERROR, EXIT_OK, status_to_exit_code

DAEMON_SCRIPT = PACKAGE_DIR / "bpy_ops" / "daemon_server.py"
DEFAULT_IDLE_TIMEOUT = 300.0


def default_daemon_state_path() -> Path:
    env = os.environ.get("MESHWRIGHT_DAEMON_STATE", "").strip()
    return Path(env).expanduser() if env else _cache_dir() / "scene_daemon.json"


def _read_state(state_path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and "port" in data and "token" in data else None
    except (OSError, ValueError):
        return None


def _rpc(state: dict[str, Any], payload: dict[str, Any], *, timeout: float = 600.0) -> dict[str, Any]:
    msg = dict(payload)
    msg["token"] = state["token"]
    with socket.create_connection((state.get("host", "127.0.0.1"), int(state["port"])), timeout=min(5.0, timeout)) as s:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(timeout)
        s.sendall((json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            buf = s.recv(65536)
            if not buf:
                break
            chunks.append(buf)
            if b"\n" in buf:
                break
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        raise ConnectionError("Daemon closed connection without sending a response")
    return json.loads(raw.splitlines()[0])


def daemon_status(state_path: Path | None = None) -> dict[str, Any]:
    """Ping the warm Blender worker and return its status (or ``running: False``)."""
    sp = state_path or default_daemon_state_path()
    state = _read_state(sp)
    if state is None:
        return {"running": False, "state_path": str(sp)}
    try:
        resp = _rpc(state, {"action": "ping"}, timeout=2.0)
        resp["state_path"] = str(sp)
        return resp
    except (OSError, ValueError):
        sp.unlink(missing_ok=True)
        return {"running": False, "state_path": str(sp)}


def stop_daemon(state_path: Path | None = None) -> dict[str, Any]:
    """Gracefully shut down the warm Blender worker if running."""
    sp = state_path or default_daemon_state_path()
    state = _read_state(sp)
    if state is None:
        return {"stopped": False, "reason": "not running"}
    try:
        _rpc(state, {"action": "shutdown"}, timeout=3.0)
    except (OSError, ValueError):
        pass
    deadline = time.monotonic() + 3.0
    while sp.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    sp.unlink(missing_ok=True)
    return {"stopped": True, "pid": state.get("pid")}


def start_daemon(
    *,
    blender_bin: str | Path | None = None,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    blend_file: str | Path | None = None,
    state_path: Path | None = None,
    startup_timeout: float = 20.0,
) -> dict[str, Any]:
    """Start (or reuse) a warm persistent headless Blender worker."""
    sp = state_path or default_daemon_state_path()
    binary = resolve_blender_binary(blender_bin)
    ok, err_code, err_detail, binary, version = check_environment(binary)
    if not ok:
        return {"ok": False, "status": "blocked", "code": err_code, "error": err_detail}

    if blend_file is not None:
        resolved_blend = Path(blend_file).expanduser().resolve()
        if not resolved_blend.is_file():
            return {
                "ok": False,
                "status": "blocked",
                "code": "BLEND_NOT_FOUND",
                "error": f"Blend file not found: {resolved_blend}",
            }

    existing = daemon_status(sp)
    if existing.get("running"):
        if blend_file is not None:
            load_code, load_env = exec_via_daemon([], blend_file=blend_file, state_path=sp, auto_start=False)
            if load_code != EXIT_OK:
                return {
                    "ok": False,
                    "status": load_env.get("status", "error"),
                    "code": load_env.get("code", "BLEND_LOAD_FAILED"),
                    "error": load_env.get("error", f"Failed to load {blend_file}"),
                }
            existing = daemon_status(sp)
        return {"ok": True, "reused": True, **existing}

    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.unlink(missing_ok=True)
    log_path = sp.with_suffix(".log")
    token = secrets.token_hex(16)

    cmd = [
        str(binary),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(BOOTSTRAP),
        "--python",
        str(DAEMON_SCRIPT),
        "--",
        str(sp),
        str(float(idle_timeout)),
        token,
    ]
    child_env = dict(os.environ)
    child_env["MESHWRIGHT_PACKAGE_DIR"] = str(PACKAGE_DIR)

    popen_kw: dict[str, Any] = {
        "env": child_env,
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        popen_kw["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
        )
    else:
        popen_kw["start_new_session"] = True

    with log_path.open("wb") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, **popen_kw)

    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if log_path.is_file() else ""
            return {
                "ok": False,
                "status": "error",
                "code": "DAEMON_START_FAILED",
                "error": f"Blender daemon exited early ({proc.returncode}): {tail}",
            }
        state = _read_state(sp)
        if state is not None and state.get("token") == token:
            try:
                info = _rpc(state, {"action": "ping"}, timeout=2.0)
                if info.get("running"):
                    if blend_file is not None:
                        load_code, load_env = exec_via_daemon(
                            [], blend_file=blend_file, state_path=sp, auto_start=False
                        )
                        if load_code != EXIT_OK:
                            return {
                                "ok": False,
                                "status": load_env.get("status", "error"),
                                "code": load_env.get("code", "BLEND_LOAD_FAILED"),
                                "error": load_env.get("error", f"Failed to load {blend_file}"),
                            }
                        info = _rpc(state, {"action": "ping"}, timeout=2.0)
                    return {"ok": True, "reused": False, "log_path": str(log_path), "state_path": str(sp), **info}
            except (OSError, ValueError):
                pass
        time.sleep(0.03)

    return {
        "ok": False,
        "status": "error",
        "code": "DAEMON_START_TIMEOUT",
        "error": f"Blender daemon did not become ready within {startup_timeout}s (log: {log_path})",
    }


def exec_via_daemon(
    ops: list[dict[str, Any]],
    *,
    blend_file: str | Path | None = None,
    session: bool = False,
    save_out: str | Path | None = None,
    pack_resources: bool = False,
    compress: bool = False,
    timeout: float = 600.0,
    use_gpu: bool = False,
    blender_bin: str | Path | None = None,
    auto_start: bool = True,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    state_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Execute declarative scene ops on the warm headless Blender daemon."""
    sp = state_path or default_daemon_state_path()
    state = _read_state(sp)
    if state is None:
        if not auto_start:
            return EXIT_BLOCKED, {"status": "blocked", "code": "DAEMON_NOT_RUNNING", "error": "Daemon is not running"}
        started = start_daemon(blender_bin=blender_bin, idle_timeout=idle_timeout, state_path=sp)
        if not started.get("ok"):
            code = EXIT_BLOCKED if started.get("status") == "blocked" else EXIT_ERROR
            return code, started
        state = _read_state(sp)
        if state is None:
            return EXIT_ERROR, {"status": "error", "code": "DAEMON_STATE_MISSING", "error": "Daemon state disappeared"}

    req = {
        "action": "exec",
        "ops": ops,
        "blend_file": str(Path(blend_file).expanduser().resolve()) if blend_file is not None else None,
        "session": bool(session),
        "save_out": str(Path(save_out).expanduser().resolve()) if save_out is not None else None,
        "pack_resources": bool(pack_resources),
        "compress": bool(compress),
    }

    def _call(st: dict[str, Any]) -> dict[str, Any]:
        if use_gpu:
            with gpu_lock():
                return _rpc(st, req, timeout=timeout)
        return _rpc(st, req, timeout=timeout)

    try:
        resp = _call(state)
    except (OSError, ValueError):
        # Daemon died or expired between state read and connect: restart once if auto_start is enabled.
        sp.unlink(missing_ok=True)
        if not auto_start:
            return EXIT_ERROR, {"status": "error", "code": "DAEMON_DISCONNECTED", "error": "Daemon disconnected"}
        started = start_daemon(blender_bin=blender_bin, idle_timeout=idle_timeout, state_path=sp)
        if not started.get("ok"):
            code = EXIT_BLOCKED if started.get("status") == "blocked" else EXIT_ERROR
            return code, started
        state = _read_state(sp)
        if state is None:
            return EXIT_ERROR, {"status": "error", "code": "DAEMON_STATE_MISSING", "error": "Daemon state disappeared"}
        try:
            resp = _call(state)
        except (OSError, ValueError) as exc:
            return EXIT_ERROR, {"status": "error", "code": "DAEMON_RPC_FAILED", "error": str(exc)}

    status = resp.get("status", "error")
    exit_code = EXIT_OK if status == "ok" else status_to_exit_code(status)
    return exit_code, resp
