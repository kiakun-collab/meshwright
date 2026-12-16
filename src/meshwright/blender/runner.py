# SPDX-License-Identifier: Apache-2.0
"""One headless entry point for Blender: environment checks, timeout, logs, exit codes.

Why a single entry point:

* Agents that call ``blender -b --python-expr ...`` directly produce unreviewable,
  unrepeatable runs. Here every run is a script *file*, hashed and logged.
* Gate failures (exit 2/3 from the script, or a custom ``check_gate_status``) are
  reported as ``blocked``; crashes as ``error``; hangs as ``timeout`` after the whole
  process group is killed. Callers never have to parse Blender's console to tell
  them apart.
* Every run is appended to a usage log, so ad-hoc scripts that get re-run often can
  be found and promoted into a library (``mw blender usage``).

Configuration (all optional):

=============================  ==============================================
``MESHWRIGHT_BLENDER``         Blender executable (else ``blender`` on PATH, else
                               the usual install location for the platform)
``MESHWRIGHT_BLENDER_MIN``     minimum Blender version, default ``5.0``
``MESHWRIGHT_BLENDER_DEPS``    extra directory appended to Blender's ``sys.path``
                               (binary wheels built for Blender's Python)
``MESHWRIGHT_GPU_LOCK``        lock file shared by runs that pass ``use_gpu=True``
``MESHWRIGHT_USAGE_LOG``       JSONL usage log path
``MESHWRIGHT_LIBRARY_DIRS``    ``os.pathsep``-separated dirs whose scripts count as
                               "library" (not ad hoc) in the usage log
=============================  ==============================================
"""

from __future__ import annotations

import hashlib
import json
import os
import plistlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from meshwright.result import EXIT_BLOCKED, EXIT_ERROR, status_to_exit_code

PACKAGE_DIR = Path(__file__).resolve().parents[1]
BOOTSTRAP = Path(__file__).resolve().parent / "_bootstrap.py"
MODULE_ENTRY = Path(__file__).resolve().parent / "_module_entry.py"
DEFAULT_MIN_VERSION = "5.0"
DEFAULT_TIMEOUT = 600.0

_PLATFORM_DEFAULTS = {
    "darwin": ["/Applications/Blender.app/Contents/MacOS/Blender"],
    "win32": [r"C:\Program Files\Blender Foundation\Blender\blender.exe"],
    "linux": ["/usr/bin/blender", "/snap/bin/blender"],
}

_VERSION_CACHE: dict[tuple[str, int], str | None] = {}
_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    return (Path(base).expanduser() if base else Path.home() / ".cache") / "meshwright"


def default_usage_log() -> Path:
    env = os.environ.get("MESHWRIGHT_USAGE_LOG", "").strip()
    return Path(env).expanduser() if env else _cache_dir() / "blender_script_usage.jsonl"


def default_gpu_lock() -> Path:
    env = os.environ.get("MESHWRIGHT_GPU_LOCK", "").strip()
    return Path(env).expanduser() if env else Path(tempfile.gettempdir()) / "meshwright_gpu.lock"


@dataclass
class BlenderRunResult:
    status: str
    returncode: int | None
    exit_code: int
    reason_code: str = ""
    reason_detail: str = ""
    log_path: str = ""
    stdout_tail: str = ""
    timing_ms: dict[str, int] = field(
        default_factory=lambda: {"startup": 0, "load": 0, "exec": 0, "render": 0, "total": 0}
    )
    blender_version: str = ""
    blender_path: str = ""
    script_path: str = ""
    script_sha256: str = ""
    gpu_lock_wait_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _windows_blender_candidates() -> list[Path]:
    """Discover installed Blender binaries on Windows, newest version first.

    Official Windows installers create versioned directories such as
    ``C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe``.
    """
    roots: list[Path] = []
    for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
        val = os.environ.get(env_key, "").strip()
        if val:
            roots.append(Path(val) / "Blender Foundation")
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        roots.append(Path(local_app) / "Programs" / "Blender Foundation")

    versioned: list[tuple[tuple[int, ...], Path]] = []
    seen: set[Path] = set()
    for root in dict.fromkeys(roots):
        if not root.is_dir():
            continue
        try:
            entries = list(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir() or not entry.name.lower().startswith("blender"):
                continue
            exe = entry / "blender.exe"
            if exe.is_file() and exe not in seen:
                seen.add(exe)
                versioned.append((_version_tuple(entry.name), exe))

    versioned.sort(key=lambda item: item[0], reverse=True)
    candidates = [exe for _, exe in versioned]
    for env_key in ("ProgramFiles(x86)", "ProgramFiles"):
        val = os.environ.get(env_key, "").strip()
        if not val:
            continue
        steam = Path(val) / "Steam" / "steamapps" / "common" / "Blender" / "blender.exe"
        if steam.is_file() and steam not in seen:
            seen.add(steam)
            candidates.append(steam)
    return candidates


def _platform_default_candidates() -> list[Path]:
    if sys.platform == "win32":
        discovered = _windows_blender_candidates()
        for raw in _PLATFORM_DEFAULTS["win32"]:
            p = Path(raw)
            if p not in discovered:
                discovered.append(p)
        return discovered
    key = "linux" if sys.platform.startswith("linux") else sys.platform
    return [Path(c) for c in _PLATFORM_DEFAULTS.get(key, [])]


@contextmanager
def gpu_lock(path: Path | None = None):
    """Serialize GPU-heavy runs across processes (POSIX ``flock``, Windows ``msvcrt``)."""
    target = path or default_gpu_lock()
    target.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import msvcrt

        with open(target, "a+b") as lock:
            lock.seek(0, os.SEEK_END)
            if lock.tell() == 0:
                lock.write(b"\0")
                lock.flush()
            while True:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            try:
                yield
            finally:
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        return
    import fcntl

    with open(target, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def resolve_blender_binary(explicit: str | Path | None = None) -> Path:
    """Explicit argument, then ``MESHWRIGHT_BLENDER``, then PATH, then platform defaults."""
    if explicit is not None:
        return Path(explicit).expanduser()
    env_path = os.environ.get("MESHWRIGHT_BLENDER", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    found = shutil.which("blender")
    if found:
        return Path(found)
    for candidate in _platform_default_candidates():
        if candidate.is_file():
            return candidate
    return Path("blender")


def _version_cache_path() -> Path:
    return _cache_dir() / "blender_version_cache.json"


def _read_disk_version(key: str) -> str | None:
    try:
        data = json.loads(_version_cache_path().read_text(encoding="utf-8"))
        val = data.get(key)
        return val if isinstance(val, str) and val else None
    except (OSError, ValueError, TypeError):
        return None


def _write_disk_version(key: str, version: str) -> None:
    path = _version_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data[key] = version
        path.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass


def detect_blender_version(binary: Path) -> str | None:
    """Return the Blender version string (e.g. ``'5.2.2'``); cached in memory and on disk by path, mtime and size."""
    resolved = binary.resolve() if binary.exists() else binary
    try:
        st = resolved.stat()
        mtime, size = st.st_mtime_ns, st.st_size
    except OSError:
        return None
    cache_key = (str(resolved), mtime)
    if cache_key in _VERSION_CACHE:
        return _VERSION_CACHE[cache_key]

    disk_key = f"{resolved}|{mtime}|{size}"
    cached = _read_disk_version(disk_key)
    if cached is not None:
        _VERSION_CACHE[cache_key] = cached
        return cached

    version: str | None = None
    info = resolved.parent.parent / "Info.plist"  # macOS app bundle fast path
    if info.is_file():
        try:
            with info.open("rb") as stream:
                val = plistlib.load(stream).get("CFBundleShortVersionString")
                if isinstance(val, str) and val.strip():
                    version = val.strip()
        except Exception:
            version = None

    if version is None and os.access(resolved, os.X_OK):
        try:
            proc = subprocess.run(
                [str(resolved), "--version"],
                capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL,
            )
            m = re.search(r"Blender\s+(\d+\.\d+(?:\.\d+)?)", proc.stdout)
            if m:
                version = m.group(1)
        except Exception:
            version = None

    _VERSION_CACHE[cache_key] = version
    if version is not None:
        _write_disk_version(disk_key, version)
    return version


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", text)[:3])


def _deps_dir(explicit: str | Path | None) -> Path | None:
    if explicit is not None:
        return Path(explicit).expanduser()
    env = os.environ.get("MESHWRIGHT_BLENDER_DEPS", "").strip()
    return Path(env).expanduser() if env else None


def check_environment(
    binary: str | Path | None = None,
    *,
    min_version: str | None = None,
    allow_version_mismatch: bool = False,
    deps_dir: str | Path | None = None,
    require_deps: bool = False,
) -> tuple[bool, str | None, str, Path, str]:
    """Validate the Blender binary, its version and (optionally) the deps directory.

    ``binary`` and ``deps_dir`` default to the same resolution :func:`run_script` uses
    (``MESHWRIGHT_BLENDER`` / PATH, ``MESHWRIGHT_BLENDER_DEPS``).
    Returns ``(ok, reason_code, reason_detail, binary, version)``.
    """
    binary = resolve_blender_binary(binary)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        return (False, "BLENDER_NOT_FOUND",
                f"Blender executable not found: {binary} (set MESHWRIGHT_BLENDER or put blender on PATH)",
                binary, "")

    version = detect_blender_version(binary) or ""
    minimum = min_version or os.environ.get("MESHWRIGHT_BLENDER_MIN", "").strip() or DEFAULT_MIN_VERSION
    if not allow_version_mismatch and (not version or _version_tuple(version) < _version_tuple(minimum)):
        return (False, "BLENDER_VERSION_MISMATCH",
                f"Blender {minimum} or newer is required, found {version or 'unknown'} ({binary})",
                binary, version)

    if require_deps:
        deps_dir = _deps_dir(deps_dir)
        has_content = deps_dir is not None and deps_dir.is_dir() and next(os.scandir(deps_dir), None) is not None
        if not has_content:
            return (False, "BLENDER_DEPS_MISSING",
                    f"Blender dependency directory is missing or empty: {deps_dir} (set MESHWRIGHT_BLENDER_DEPS)",
                    binary, version)

    return True, None, "", binary, version


def _script_sha256(path: Path) -> str:
    try:
        st = path.stat()
    except OSError:
        return ""
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _SHA_CACHE.get(key)
    if cached is not None:
        return cached
    with path.open("rb") as f:
        digest_hex = hashlib.file_digest(f, "sha256").hexdigest()
    _SHA_CACHE[key] = digest_hex
    return digest_hex


def _library_dirs() -> list[Path]:
    dirs = [PACKAGE_DIR]
    for item in os.environ.get("MESHWRIGHT_LIBRARY_DIRS", "").split(os.pathsep):
        if item.strip():
            dirs.append(Path(item).expanduser().resolve())
    return dirs


def _is_library_script(script_path: Path) -> bool:
    resolved = script_path.resolve()
    return any(resolved.is_relative_to(d) for d in _library_dirs())


def _append_usage_log(script_path: Path, script_sha256: str, status: str, blender_version: str,
                      log_path: str, usage_log: Path | None = None) -> None:
    target = usage_log or default_usage_log()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "script_path": str(script_path),
            "script_sha256": script_sha256,
            "in_library": _is_library_script(script_path),
            "status": status,
            "blender_version": blender_version,
            "log_path": log_path,
        }
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _read_tail(path: Path, limit: int = 4000) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="replace")
        return data[-limit:] if len(data) > limit else data
    except OSError:
        return ""


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        # Terminate Blender and any child processes it spawned (e.g. subprocess workers).
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True, timeout=15, stdin=subprocess.DEVNULL, check=False,
            )
        except Exception:
            pass
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        return
    # SIGTERM first so Blender can exit cleanly, then SIGKILL the whole group anyway:
    # children that ignore SIGTERM (or outlive Blender) must not survive the timeout.
    # The group id stays valid while any member is alive, even after Blender is reaped.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=5.0 if sig == signal.SIGTERM else 10.0)
        except subprocess.TimeoutExpired:
            continue


def run_script(
    script: str | Path,
    args: tuple[Any, ...] | list[Any] = (),
    *,
    blend_file: str | Path | None = None,
    out_dir: str | Path | None = None,
    log_path: str | Path | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    use_gpu: bool = False,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    extra_blender_args: tuple[str, ...] | list[str] = (),
    min_version: str | None = None,
    allow_version_mismatch: bool = False,
    deps_dir: str | Path | None = None,
    require_deps: bool = False,
    blender_bin: str | Path | None = None,
    usage_log: str | Path | None = None,
    check_gate_status: Callable[[int, Path], tuple[str, str] | None] | None = None,
) -> BlenderRunResult:
    """Run a Blender Python script file headless and classify the outcome.

    The script receives ``args`` after ``--`` and can ``import meshwright`` (including
    ``meshwright.bpy_ops``) without any ``sys.path`` handling. Exit codes 2 and 3
    from the script mean "blocked by a gate" and "nothing to do".
    """
    wall_start = time.monotonic_ns()
    script_path = Path(script).resolve()
    sha = _script_sha256(script_path)
    usage_path = Path(usage_log) if usage_log is not None else None

    for arg in extra_blender_args:
        if str(arg) == "--python-expr" or str(arg).startswith("--python-expr="):
            return BlenderRunResult(
                status="blocked", returncode=None, exit_code=EXIT_BLOCKED,
                reason_code="PYTHON_EXPR_FORBIDDEN",
                reason_detail="--python-expr is not allowed; write the code to a script file and run that",
                script_path=str(script_path), script_sha256=sha,
            )

    if not script_path.is_file():
        return BlenderRunResult(
            status="error", returncode=None, exit_code=EXIT_ERROR,
            reason_code="SCRIPT_NOT_FOUND", reason_detail=f"Blender script not found: {script_path}",
            script_path=str(script_path),
        )

    resolved_blend: Path | None = None
    if blend_file is not None:
        resolved_blend = Path(blend_file).expanduser().resolve()
        if not resolved_blend.is_file():
            return BlenderRunResult(
                status="blocked", returncode=None, exit_code=EXIT_BLOCKED,
                reason_code="BLEND_NOT_FOUND",
                reason_detail=f"Blend file not found: {resolved_blend}",
                script_path=str(script_path), script_sha256=sha,
            )

    binary = resolve_blender_binary(blender_bin)
    deps = _deps_dir(deps_dir)
    ok, err_code, err_detail, binary, version = check_environment(
        binary, min_version=min_version, allow_version_mismatch=allow_version_mismatch,
        deps_dir=deps, require_deps=require_deps,
    )
    if not ok:
        return BlenderRunResult(
            status="blocked", returncode=None, exit_code=EXIT_BLOCKED,
            reason_code=err_code or "ENVIRONMENT_BLOCKED", reason_detail=err_detail,
            blender_version=version, blender_path=str(binary),
            script_path=str(script_path), script_sha256=sha,
        )

    if log_path is not None:
        resolved_log = Path(log_path).resolve()
        resolved_log.parent.mkdir(parents=True, exist_ok=True)
    elif out_dir is not None:
        out_p = Path(out_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        resolved_log = out_p / f"blender_{script_path.stem}.log"
    else:
        tmp_dir = Path(tempfile.gettempdir()) / "meshwright_blender_logs"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        resolved_log = tmp_dir / f"blender_{script_path.stem}_{os.getpid()}_{wall_start}.log"

    cmd = [
        str(binary),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code", "1",
        *[str(x) for x in extra_blender_args],
        *([str(resolved_blend)] if resolved_blend is not None else []),
        "--python", str(BOOTSTRAP),
        "--python", str(script_path),
        "--",
        *[str(a) for a in args],
    ]

    timing_fd, timing_tmp = tempfile.mkstemp(prefix="meshwright-timing-", suffix=".json")
    os.close(timing_fd)
    timing_file = Path(timing_tmp)
    child_env = dict(os.environ if env is None else env)
    child_env["MESHWRIGHT_TIMING_PATH"] = str(timing_file)
    child_env["MESHWRIGHT_PACKAGE_DIR"] = str(PACKAGE_DIR)
    if deps is not None:
        child_env["MESHWRIGHT_BLENDER_DEPS"] = str(deps)

    gpu_wait = 0.0
    returncode: int | None = None
    timed_out = False
    timing_ms = {"startup": 0, "load": 0, "exec": 0, "render": 0, "total": 0}

    try:
        wait_start = time.monotonic()
        with gpu_lock() if use_gpu else nullcontext():
            if use_gpu:
                gpu_wait = round(time.monotonic() - wait_start, 3)
            child_env["MESHWRIGHT_BLENDER_START_NS"] = str(time.monotonic_ns())
            with resolved_log.open("wb") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(cwd) if cwd is not None else None,
                    env=child_env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=os.name != "nt",
                )
                try:
                    returncode = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill_process_tree(proc)
                    returncode = proc.returncode
        if timing_file.is_file():
            try:
                raw_t = json.loads(timing_file.read_text(encoding="utf-8") or "{}")
                for key in ("startup", "load", "exec", "render"):
                    if key in raw_t:
                        timing_ms[key] = int(raw_t[key])
            except (OSError, ValueError, TypeError):
                pass
    finally:
        timing_file.unlink(missing_ok=True)

    total_ms = max(0, (time.monotonic_ns() - wall_start) // 1_000_000)
    timing_ms["total"] = total_ms
    if timing_ms["exec"] == 0 and not timed_out:
        timing_ms["exec"] = max(0, total_ms - timing_ms["startup"] - timing_ms["load"])

    tail = _read_tail(resolved_log)
    reason_code = ""
    reason_detail = ""
    if timed_out:
        status = "timeout"
        reason_code = "BLENDER_TIMEOUT"
        reason_detail = f"Blender ran longer than {timeout}s; the process group was killed (log: {resolved_log})"
    else:
        rc = returncode if returncode is not None else 1
        gate = check_gate_status(rc, resolved_log) if check_gate_status else None
        if gate is not None:
            status = "blocked"
            reason_code, reason_detail = gate
        elif rc in (2, 3):
            status = "blocked"
            reason_code = "GATE_BLOCKED" if rc == 2 else "NOT_NEEDED"
            reason_detail = f"The script stopped at a gate (exit={rc}, log={resolved_log})"
        elif rc == 0:
            status = "ok"
        else:
            status = "error"
            reason_code = "BLENDER_FAILED"
            reason_detail = f"Blender exited abnormally (exit={rc}, log={resolved_log})"

    _append_usage_log(script_path, sha, status, version, str(resolved_log), usage_path)

    return BlenderRunResult(
        status=status,
        returncode=returncode,
        exit_code=status_to_exit_code(status, not_needed=(returncode == 3 and status == "blocked")),
        reason_code=reason_code,
        reason_detail=reason_detail,
        log_path=str(resolved_log),
        stdout_tail=tail,
        timing_ms=timing_ms,
        blender_version=version,
        blender_path=str(binary),
        script_path=str(script_path),
        script_sha256=sha,
        gpu_lock_wait_s=gpu_wait,
    )


def run_module(module_name: str, func_name: str, args: tuple[Any, ...] | list[Any] = (),
               **kwargs: Any) -> BlenderRunResult:
    """Run ``module_name.func_name(*args)`` inside Blender (no ``--python-expr`` needed)."""
    return run_script(MODULE_ENTRY, [module_name, func_name, *args], **kwargs)
