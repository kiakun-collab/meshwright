# SPDX-License-Identifier: Apache-2.0
"""Tests for the headless Blender runner, static checks, usage log and ``mw blender``.

Tests that need no Blender use small fake ``blender`` shell scripts. Tests marked
``blender`` run the real executable and are skipped when none qualifies.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from meshwright.blender import runner, static_check, usage
from meshwright.cli.main import main as mw_main
from meshwright.result import EXIT_BLOCKED, EXIT_ERROR, EXIT_NOT_NEEDED, EXIT_OK, EXIT_TIMEOUT

_ENV_OK, _, _ENV_REASON, _, _ = runner.check_environment()
requires_blender = pytest.mark.skipif(not _ENV_OK, reason=_ENV_REASON or "a Blender 5.x executable is required")
HUMANOID = Path(__file__).resolve().parent / "data" / "humanoid.glb"

# Built at runtime so this file never contains the flag the static check bans.
PYTHON_EXPR = "--python" + "-expr"


def _pid_is_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _fake_blender(tmp_path: Path, version: str = "5.2.2", name: str = "fake_blender") -> Path:
    """A small executable that answers ``--version`` and otherwise records its argv and env.

    Exit status comes from ``FAKE_EXIT`` (default 0).
    """
    if os.name == "nt":
        helper = tmp_path / f"_{name}_impl.py"
        helper.write_text(
            "import os, sys\n"
            "from pathlib import Path\n"
            "argv = sys.argv[1:]\n"
            "if argv and argv[0] == '--version':\n"
            f"    print('Blender {version}')\n"
            "    sys.exit(0)\n"
            "d = Path(__file__).resolve().parent\n"
            "(d / 'argv.txt').write_text('\\n'.join(argv) + '\\n', encoding='utf-8')\n"
            "env_lines = [f'{k}={v}' for k, v in os.environ.items()]\n"
            "(d / 'env.txt').write_text('\\n'.join(env_lines) + '\\n', encoding='utf-8')\n"
            "print('FAKE_BLENDER_RAN')\n"
            "sys.exit(int(os.environ.get('FAKE_EXIT', '0')))\n",
            encoding="utf-8",
        )
        cmd_name = name if name.lower().endswith(".cmd") else f"{name}.cmd"
        fake = tmp_path / cmd_name
        fake.write_text(f'@echo off\r\n"{sys.executable}" "{helper}" %*\r\n', encoding="utf-8")
        return fake

    fake = tmp_path / name
    fake.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f"  echo 'Blender {version}'\n"
        "  exit 0\n"
        "fi\n"
        'dir=$(dirname "$0")\n'
        'printf \'%s\\n\' "$@" > "$dir/argv.txt"\n'
        'env > "$dir/env.txt"\n'
        "echo FAKE_BLENDER_RAN\n"
        'exit "${FAKE_EXIT:-0}"\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    return fake


def _script(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- environment


def test_environment_checks_version_and_deps(tmp_path, monkeypatch):
    monkeypatch.delenv("MESHWRIGHT_BLENDER_MIN", raising=False)
    monkeypatch.delenv("MESHWRIGHT_BLENDER_DEPS", raising=False)
    old = _fake_blender(tmp_path, version="4.2.0")
    deps = tmp_path / "deps"
    deps.mkdir()
    (deps / "marker.txt").write_text("ok", encoding="utf-8")

    ok, code, detail, binary, version = runner.check_environment(old, require_deps=True, deps_dir=deps)
    assert not ok and code == "BLENDER_VERSION_MISMATCH"
    assert "4.2.0" in detail and version == "4.2.0" and binary == old

    ok, code, _, _, _ = runner.check_environment(old, require_deps=True, allow_version_mismatch=True, deps_dir=deps)
    assert ok and code is None

    ok, code, _, _, _ = runner.check_environment(old, min_version="4.1")
    assert ok and code is None

    monkeypatch.setenv("MESHWRIGHT_BLENDER_MIN", "4.0")
    ok, _, _, _, _ = runner.check_environment(old)
    assert ok
    monkeypatch.delenv("MESHWRIGHT_BLENDER_MIN")

    ok, code, _, _, _ = runner.check_environment(
        old, require_deps=True, allow_version_mismatch=True, deps_dir=tmp_path / "missing_deps"
    )
    assert not ok and code == "BLENDER_DEPS_MISSING"

    empty = tmp_path / "empty_deps"
    empty.mkdir()
    ok, code, _, _, _ = runner.check_environment(old, require_deps=True, allow_version_mismatch=True, deps_dir=empty)
    assert not ok and code == "BLENDER_DEPS_MISSING"

    # The deps directory falls back to MESHWRIGHT_BLENDER_DEPS, as in run_script.
    monkeypatch.setenv("MESHWRIGHT_BLENDER_DEPS", str(deps))
    ok, code, _, _, _ = runner.check_environment(old, require_deps=True, allow_version_mismatch=True)
    assert ok and code is None

    current = _fake_blender(tmp_path, version="5.2.2", name="fake_blender_new")
    ok, code, _, _, version = runner.check_environment(current)
    assert ok and version == "5.2.2"


def test_environment_reports_missing_binary(tmp_path):
    ok, code, detail, binary, version = runner.check_environment(tmp_path / "no_such_blender")
    assert not ok and code == "BLENDER_NOT_FOUND"
    assert "MESHWRIGHT_BLENDER" in detail and version == ""
    assert binary == tmp_path / "no_such_blender"


def test_resolve_blender_binary_order(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    on_path = _fake_blender(bin_dir, name="blender")
    monkeypatch.delenv("MESHWRIGHT_BLENDER", raising=False)
    monkeypatch.setenv("PATH", str(bin_dir))
    assert runner.resolve_blender_binary().resolve() == on_path.resolve()

    from_env = tmp_path / "env_blender"
    monkeypatch.setenv("MESHWRIGHT_BLENDER", str(from_env))
    assert runner.resolve_blender_binary() == from_env

    explicit = tmp_path / "explicit_blender"
    assert runner.resolve_blender_binary(explicit) == explicit
    assert runner.resolve_blender_binary(str(explicit)) == explicit

    # Blank env values are ignored; with nothing on PATH the platform default (or a bare name) is used.
    monkeypatch.setenv("MESHWRIGHT_BLENDER", "  ")
    monkeypatch.setenv("PATH", str(tmp_path / "empty_path"))
    fallback = runner.resolve_blender_binary()
    assert fallback in runner._platform_default_candidates() or fallback == Path("blender")


def test_windows_blender_candidates_prefers_newest_version(tmp_path, monkeypatch):
    pf = tmp_path / "Program Files"
    for folder in ("Blender", "Blender 4.5", "Blender 5.2", "Blender 5.3"):
        exe = pf / "Blender Foundation" / folder / "blender.exe"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"")
    monkeypatch.setenv("ProgramFiles", str(pf))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "missing_x86"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "missing_local"))

    found = runner._windows_blender_candidates()
    assert [p.parent.name for p in found] == ["Blender 5.3", "Blender 5.2", "Blender 4.5", "Blender"]


# --------------------------------------------------------------------------- run_script without Blender


def test_python_expr_blocked_without_spawning(tmp_path):
    dummy = _script(tmp_path, "ok.py", "print('hi')\n")
    missing = tmp_path / "never_spawned"
    for extra in ([PYTHON_EXPR, "print(1)"], [f"{PYTHON_EXPR}=print(1)"]):
        res = runner.run_script(dummy, extra_blender_args=extra, blender_bin=missing,
                                usage_log=tmp_path / "usage.jsonl")
        assert res.status == "blocked"
        assert res.exit_code == EXIT_BLOCKED
        assert res.reason_code == "PYTHON_EXPR_FORBIDDEN"
        assert res.returncode is None
    assert not (tmp_path / "usage.jsonl").exists()


def test_missing_script_and_missing_blender(tmp_path):
    res = runner.run_script(tmp_path / "nope.py", blender_bin=tmp_path / "missing")
    assert res.status == "error" and res.reason_code == "SCRIPT_NOT_FOUND" and res.exit_code == EXIT_ERROR

    script = _script(tmp_path, "s.py", "print('x')\n")
    res = runner.run_script(script, blend_file=tmp_path / "missing.blend", blender_bin=tmp_path / "missing",
                            usage_log=tmp_path / "usage.jsonl")
    assert res.status == "blocked" and res.reason_code == "BLEND_NOT_FOUND" and res.exit_code == EXIT_BLOCKED
    assert not (tmp_path / "usage.jsonl").exists()

    res = runner.run_script(script, blender_bin=tmp_path / "missing", usage_log=tmp_path / "usage.jsonl")
    assert res.status == "blocked" and res.reason_code == "BLENDER_NOT_FOUND" and res.exit_code == EXIT_BLOCKED
    assert res.script_sha256 and res.returncode is None


def test_run_script_command_line_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("MESHWRIGHT_BLENDER_DEPS", raising=False)
    fake = _fake_blender(tmp_path)
    script = _script(tmp_path, "edit.py", "print('x')\n")
    blend = tmp_path / "scene.blend"
    blend.write_bytes(b"BLENDER")
    deps = tmp_path / "deps"
    deps.mkdir()
    res = runner.run_script(
        script, ["in.glb", 42], blend_file=blend, out_dir=tmp_path / "out", blender_bin=fake, deps_dir=deps,
        extra_blender_args=["-t", "2"], usage_log=tmp_path / "usage.jsonl",
    )
    assert res.status == "ok" and res.exit_code == EXIT_OK and res.returncode == 0
    assert res.blender_version == "5.2.2" and res.blender_path == str(fake)
    assert Path(res.log_path) == (tmp_path / "out" / "blender_edit.log").resolve()
    assert "FAKE_BLENDER_RAN" in Path(res.log_path).read_text(encoding="utf-8")

    argv = (tmp_path / "argv.txt").read_text(encoding="utf-8").splitlines()
    assert argv[:4] == ["--background", "--factory-startup", "--disable-autoexec", "--python-exit-code"]
    assert argv[argv.index("-t") + 1] == "2"
    assert argv[argv.index("--python") - 1] == str(blend.resolve())
    tail = argv[argv.index("--python"):]
    assert tail == ["--python", str(runner.BOOTSTRAP), "--python", str(script.resolve()), "--", "in.glb", "42"]

    env = dict(line.split("=", 1) for line in (tmp_path / "env.txt").read_text(encoding="utf-8").splitlines()
               if "=" in line)
    assert env["MESHWRIGHT_PACKAGE_DIR"] == str(runner.PACKAGE_DIR)
    assert env["MESHWRIGHT_BLENDER_DEPS"] == str(deps)
    assert env["MESHWRIGHT_TIMING_PATH"] and int(env["MESHWRIGHT_BLENDER_START_NS"]) > 0
    assert not Path(env["MESHWRIGHT_TIMING_PATH"]).exists(), "the timing temp file must be removed"

    rows = [json.loads(line) for line in (tmp_path / "usage.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["status"] == "ok" and rows[-1]["script_path"] == str(script.resolve())
    assert rows[-1]["script_sha256"] == res.script_sha256 and rows[-1]["in_library"] is False


@pytest.mark.parametrize(
    ("fake_exit", "status", "reason", "exit_code"),
    [
        ("0", "ok", "", EXIT_OK),
        ("1", "error", "BLENDER_FAILED", EXIT_ERROR),
        ("2", "blocked", "GATE_BLOCKED", EXIT_BLOCKED),
        ("3", "blocked", "NOT_NEEDED", EXIT_NOT_NEEDED),
    ],
)
def test_exit_status_classification(tmp_path, fake_exit, status, reason, exit_code):
    fake = _fake_blender(tmp_path)
    script = _script(tmp_path, "s.py", "pass\n")
    res = runner.run_script(script, out_dir=tmp_path, blender_bin=fake, usage_log=tmp_path / "u.jsonl",
                            env={**os.environ, "FAKE_EXIT": fake_exit})
    assert (res.status, res.reason_code, res.exit_code) == (status, reason, exit_code)
    assert res.returncode == int(fake_exit)


def test_custom_gate_status_and_gpu_lock(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("MESHWRIGHT_GPU_LOCK", str(tmp_path / "gpu.lock"))
    fake = _fake_blender(tmp_path)
    script = _script(tmp_path, "s.py", "pass\n")
    seen: list[tuple[int, Path]] = []

    def gate(rc: int, log: Path) -> tuple[str, str] | None:
        seen.append((rc, log))
        if "FAKE_BLENDER_RAN" in log.read_text(encoding="utf-8"):
            return "CUSTOM_GATE", "log says no"
        return None

    res = runner.run_script(script, out_dir=tmp_path, blender_bin=fake, use_gpu=True,
                            usage_log=tmp_path / "u.jsonl", check_gate_status=gate)
    assert res.status == "blocked" and res.reason_code == "CUSTOM_GATE" and res.exit_code == EXIT_BLOCKED
    assert seen and seen[0][0] == 0
    assert (tmp_path / "gpu.lock").exists() and res.gpu_lock_wait_s >= 0.0

    # Verify cross-process exclusion works on both POSIX and Windows.
    other = tmp_path / "other.lock"
    child_code = (
        "import time\n"
        "from pathlib import Path\n"
        "from meshwright.blender.runner import gpu_lock\n"
        f"with gpu_lock(Path({str(other)!r})):\n"
        "    print(f'ACQUIRED {time.monotonic():.4f}', flush=True)\n"
    )
    with runner.gpu_lock(other):
        proc = subprocess.Popen([sys.executable, "-c", child_code], stdout=subprocess.PIPE, text=True)
        time.sleep(0.35)
        assert proc.poll() is None, "second process acquired GPU lock while parent still held it"
        release_t = time.monotonic()
    out, _ = proc.communicate(timeout=10)
    assert proc.returncode == 0
    acquired_t = float(out.strip().split()[-1])
    assert acquired_t >= release_t - 0.05


# --------------------------------------------------------------------------- usage log


def test_summarize_usage_groups_and_filters(tmp_path):
    log = tmp_path / "usage.jsonl"
    rows = [
        {"ts": "2026-01-01 00:00:01", "script_path": "/w/a.py", "script_sha256": "h1", "in_library": False,
         "status": "ok"},
        {"ts": "2026-01-01 00:00:02", "script_path": "/w/a.py", "script_sha256": "h2", "in_library": False,
         "status": "error"},
        {"ts": "2026-01-01 00:00:03", "script_path": "/w/a.py", "script_sha256": "h2", "in_library": False,
         "status": "ok"},
        {"ts": "2026-01-01 00:00:04", "script_path": "/w/b.py", "script_sha256": "h3", "in_library": False,
         "status": "ok"},
        {"ts": "2026-01-01 00:00:05", "script_path": "/lib/c.py", "script_sha256": "h4", "in_library": True,
         "status": "ok"},
        {"ts": "2026-01-01 00:00:06", "script_path": "/lib/c.py", "script_sha256": "h4", "in_library": True,
         "status": "ok"},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n\nnot json\n", encoding="utf-8")

    out = usage.summarize_usage(log, min_uses=2)
    assert [c["script_path"] for c in out] == ["/w/a.py"]
    a = out[0]
    assert a["count"] == 3 and a["sha256_variants"] == ["h1", "h2"]
    assert a["statuses"] == {"error": 1, "ok": 2} and a["last_ts"] == "2026-01-01 00:00:03"

    with_lib = usage.summarize_usage(log, min_uses=2, include_library=True)
    assert [c["script_path"] for c in with_lib] == ["/w/a.py", "/lib/c.py"]
    assert len(usage.summarize_usage(log, min_uses=1)) == 2
    assert usage.summarize_usage(tmp_path / "missing.jsonl") == []


def test_default_usage_log_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MESHWRIGHT_USAGE_LOG", str(tmp_path / "x.jsonl"))
    assert runner.default_usage_log() == tmp_path / "x.jsonl"
    monkeypatch.delenv("MESHWRIGHT_USAGE_LOG")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert runner.default_usage_log() == tmp_path / "cache" / "meshwright" / "blender_script_usage.jsonl"


def test_library_dirs_mark_scripts_as_library(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    lib.mkdir()
    script = _script(lib, "tool.py", "pass\n")
    assert not runner._is_library_script(script)
    monkeypatch.setenv("MESHWRIGHT_LIBRARY_DIRS", os.pathsep.join(["", str(lib)]))
    assert runner._is_library_script(script)
    assert runner._is_library_script(runner.MODULE_ENTRY)


# --------------------------------------------------------------------------- static check


def test_static_check_passes_template():
    template = runner.PACKAGE_DIR / "bpy_ops" / "_template.py"
    report = static_check.run_static_check([template], run_pyright=False)
    assert report["ok"], report
    assert report["pattern_findings"] == []
    assert report["pyright"] == {"ok": True, "skipped": True, "output": "disabled"}


def test_static_check_catches_each_rule(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text(
        '"""Docstrings may mention BLENDER_EEVEE_NEXT and act.fcurves without a finding."""\n'
        "import bpy\n"
        "bpy.context.scene.render.engine = 'BLENDER_EEVEE_NEXT'\n"
        "bpy.ops.export_scene.gltf(filepath='a.glb', export_image_format='PNG')\n"
        "def f(act, obj, action):\n"
        "    obj.data.use_auto_smooth = True\n"
        "    override = bpy.context.copy()\n"
        f"    cmd = ['blender', '{PYTHON_EXPR}', 'print(1)']\n"
        "    first = action.fcurves[0]\n"
        "    allowed = act.fcurves  # meshwright: allow\n"
        "    # act.fcurves in a comment is fine\n"
        "    return act.fcurves, override, cmd, first, allowed\n",
        encoding="utf-8",
    )
    report = static_check.run_static_check([bad], run_ruff=False, run_pyright=False)
    found = sorted((f["code"], f["line"]) for f in report["pattern_findings"])
    assert found == [
        ("BL5-001", 3),
        ("BL5-002", 4),
        ("BL5-003", 6),
        ("BL5-004", 7),
        ("BL5-005", 8),
        ("BL5-006", 9),
        ("BL5-006", 12),
    ]
    assert not report["ok"]
    assert report["ruff"]["skipped"] and report["pyright"]["skipped"]


def test_static_check_syntax_and_read_errors(tmp_path):
    broken = _script(tmp_path, "broken.py", "def f(:\n")
    report = static_check.run_static_check([broken, tmp_path / "missing.py"], run_ruff=False, run_pyright=False)
    assert {f["code"] for f in report["pattern_findings"]} == {"SYNTAX_ERROR", "READ_FAILED"}
    assert not report["ok"]


def test_static_check_runs_ruff_when_available(tmp_path):
    if static_check._tool("ruff") is None:
        pytest.skip("ruff is not installed")
    unused = _script(tmp_path, "unused.py", "import os\n")
    report = static_check.run_static_check([unused], run_pyright=False)
    assert report["pattern_findings"] == []
    assert not report["ruff"]["skipped"] and not report["ruff"]["ok"]
    assert "F401" in report["ruff"]["output"] and not report["ok"]


# --------------------------------------------------------------------------- CLI


def test_cli_blender_new_and_check(tmp_path, capsys):
    target = tmp_path / "scripts" / "my_edit.py"
    assert mw_main(["blender", "new", str(target)]) == EXIT_OK
    assert target.read_text(encoding="utf-8") == (runner.PACKAGE_DIR / "bpy_ops" / "_template.py").read_text(
        encoding="utf-8"
    )
    assert "created" in capsys.readouterr().out

    assert mw_main(["blender", "new", str(target)]) == EXIT_BLOCKED
    assert "already exists" in capsys.readouterr().err

    assert mw_main(["blender", "check", "--no-pyright", str(target)]) == EXIT_OK
    assert "static check: PASS" in capsys.readouterr().out

    bad = _script(tmp_path, "bad.py", "import bpy\nbpy.context.scene.render.engine = 'BLENDER_EEVEE_NEXT'\n")
    assert mw_main(["blender", "check", "--no-ruff", "--no-pyright", str(bad)]) == EXIT_BLOCKED
    out = capsys.readouterr().out
    assert "[BL5-001]" in out and "static check: FAIL" in out

    assert mw_main(["blender", "check", "--json", "--no-ruff", "--no-pyright", str(bad)]) == EXIT_BLOCKED
    report = json.loads(capsys.readouterr().out)
    assert report["pattern_findings"][0]["code"] == "BL5-001"


def test_cli_blender_doctor(tmp_path, capsys):
    old = _fake_blender(tmp_path, version="4.2.0")
    assert mw_main(["blender", "doctor", "--blender", str(old)]) == EXIT_BLOCKED
    info = json.loads(capsys.readouterr().out)
    assert info["ok"] is False and info["code"] == "BLENDER_VERSION_MISMATCH" and info["version"] == "4.2.0"

    assert mw_main(["blender", "doctor", "--blender", str(old), "--min-version", "4.0"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["ok"] is True

    assert mw_main(["blender", "doctor", "--blender", str(tmp_path / "missing")]) == EXIT_BLOCKED
    assert json.loads(capsys.readouterr().out)["code"] == "BLENDER_NOT_FOUND"


def test_cli_blender_usage(tmp_path, capsys):
    log = tmp_path / "usage.jsonl"
    row = {"ts": "t", "script_path": "/w/a.py", "script_sha256": "h", "in_library": False, "status": "ok"}
    log.write_text((json.dumps(row) + "\n") * 3, encoding="utf-8")
    assert mw_main(["blender", "usage", "--log", str(log)]) == EXIT_OK
    assert "[3x] /w/a.py" in capsys.readouterr().out
    assert mw_main(["blender", "usage", "--log", str(log), "--json", "--min-uses", "4"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out) == []


def test_cli_rejects_passthrough_outside_run(tmp_path):
    with pytest.raises(SystemExit):
        mw_main(["blender", "check", str(tmp_path / "x.py"), "--", "extra"])


# --------------------------------------------------------------------------- real Blender


@pytest.mark.blender
@requires_blender
def test_script_can_import_meshwright_without_host_site_packages(tmp_path):
    out = tmp_path / "probe.json"
    probe = _script(
        tmp_path,
        "probe.py",
        "import json, sys\n"
        "import numpy\n"
        "import meshwright\n"
        "import meshwright.bpy_ops as ops\n"
        "from meshwright.glb import read\n"
        "from meshwright.bpy_ops.script_skeleton import parse_script_args\n"
        "args = parse_script_args()\n"
        "json.dump({'args': args, 'pkg': meshwright.__file__, 'ops': ops.__file__, 'read': read.__file__,\n"
        "           'numpy': numpy.__file__, 'has_export': hasattr(ops, 'export_glb'),\n"
        "           'sys_path': sys.path}, open(args[0], 'w'))\n",
    )
    res = runner.run_script(probe, [str(out), "second arg"], out_dir=tmp_path, usage_log=tmp_path / "u.jsonl")
    assert res.status == "ok", res.stdout_tail
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["args"] == [str(out), "second arg"]
    assert Path(data["pkg"]).parent == runner.PACKAGE_DIR
    assert Path(data["ops"]).parent == runner.PACKAGE_DIR / "bpy_ops"
    assert Path(data["read"]).parent == runner.PACKAGE_DIR / "glb"
    assert data["has_export"]
    # Blender's own NumPy must win; the host environment's site-packages must not leak in.
    host_prefix = str(Path(sys.prefix).resolve())
    assert not str(Path(data["numpy"]).resolve()).startswith(host_prefix)
    assert not any(p and str(Path(p).resolve()).startswith(host_prefix) for p in data["sys_path"])


@pytest.mark.blender
@requires_blender
def test_timeout_kills_process_group(tmp_path):
    pid_file = tmp_path / "child.pid"
    hang = _script(
        tmp_path,
        "hang.py",
        "import subprocess, sys, time\n"
        "child = 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'\n"
        "p = subprocess.Popen([sys.executable, '-c', child])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(120)\n",
    )
    t0 = time.monotonic()
    res = runner.run_script(hang, out_dir=tmp_path, timeout=8.0, usage_log=tmp_path / "usage.jsonl")
    elapsed = time.monotonic() - t0
    assert res.status == "timeout"
    assert res.exit_code == EXIT_TIMEOUT
    assert res.reason_code == "BLENDER_TIMEOUT"
    assert elapsed < 30.0
    assert pid_file.is_file(), f"the hang script never started its child:\n{res.stdout_tail}"

    # The grandchild ignores SIGTERM; it must still be gone (killed with the group/tree).
    child_pid = int(pid_file.read_text().strip())
    deadline = time.monotonic() + 5.0
    while True:
        if not _pid_is_alive(child_pid):
            break
        if time.monotonic() > deadline:
            try:
                os.kill(child_pid, 9)
            except OSError:
                pass
            pytest.fail("a process started by the timed-out script survived the process-group kill")
        time.sleep(0.1)

    row = json.loads((tmp_path / "usage.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["status"] == "timeout"


@pytest.mark.blender
@requires_blender
def test_blocked_vs_error_separation_and_logs(tmp_path):
    gate = _script(tmp_path, "gate_block.py", "import sys\nprint('GATE_DENIED')\nsys.exit(2)\n")
    res = runner.run_script(gate, out_dir=tmp_path, usage_log=tmp_path / "usage.jsonl")
    assert res.status == "blocked" and res.exit_code == EXIT_BLOCKED and res.reason_code == "GATE_BLOCKED"
    assert "GATE_DENIED" in Path(res.log_path).read_text(encoding="utf-8")

    skip = _script(tmp_path, "nothing.py", "import sys\nsys.exit(3)\n")
    res = runner.run_script(skip, out_dir=tmp_path, usage_log=tmp_path / "usage.jsonl")
    assert res.status == "blocked" and res.exit_code == EXIT_NOT_NEEDED and res.reason_code == "NOT_NEEDED"

    crash = _script(tmp_path, "crash.py", "raise RuntimeError('boom-runner-test')\n")
    res = runner.run_script(crash, out_dir=tmp_path, usage_log=tmp_path / "usage.jsonl")
    assert res.status == "error" and res.exit_code == EXIT_ERROR and res.reason_code == "BLENDER_FAILED"
    assert "boom-runner-test" in Path(res.log_path).read_text(encoding="utf-8")
    assert "boom-runner-test" in res.stdout_tail

    explicit_log = tmp_path / "logs" / "explicit.log"
    ok = _script(tmp_path, "fine.py", "print('FINE')\n")
    res = runner.run_script(ok, log_path=explicit_log, usage_log=tmp_path / "usage.jsonl")
    assert res.status == "ok" and res.log_path == str(explicit_log.resolve())
    assert "FINE" in explicit_log.read_text(encoding="utf-8")
    assert res.timing_ms["total"] > 0


@pytest.mark.blender
@requires_blender
def test_usage_log_and_promotion_report(tmp_path):
    adhoc = _script(tmp_path, "adhoc_helper.py", "print('ADHOC_OK')\n")
    log = tmp_path / "usage.jsonl"
    for _ in range(2):
        res = runner.run_script(adhoc, out_dir=tmp_path, usage_log=log)
        assert res.status == "ok"
    candidates = usage.summarize_usage(log, min_uses=2)
    assert len(candidates) == 1
    assert candidates[0]["script_path"] == str(adhoc.resolve())
    assert candidates[0]["count"] == 2 and candidates[0]["statuses"] == {"ok": 2}


@pytest.mark.blender
@requires_blender
def test_run_module(tmp_path):
    mods = tmp_path / "mods"
    mods.mkdir()
    (mods / "mw_probe_module.py").write_text(
        "from pathlib import Path\n"
        "def write(path, text):\n"
        "    import bpy\n"
        "    Path(path).write_text(text + ' ' + bpy.app.version_string.split()[0])\n"
        "def refuse():\n"
        "    return 2\n",
        encoding="utf-8",
    )
    log = tmp_path / "usage.jsonl"
    target = tmp_path / "written.txt"
    res = runner.run_module("mw_probe_module", "write", [str(target), "hello"], deps_dir=mods,
                            out_dir=tmp_path, usage_log=log)
    assert res.status == "ok", res.stdout_tail
    assert target.read_text(encoding="utf-8").startswith("hello 5.")
    assert res.timing_ms["exec"] >= 0

    res = runner.run_module("mw_probe_module", "refuse", deps_dir=mods, out_dir=tmp_path, usage_log=log)
    assert res.status == "blocked" and res.exit_code == EXIT_BLOCKED

    res = runner.run_module("meshwright.result", "status_to_exit_code", ["timeout"], out_dir=tmp_path,
                            usage_log=log)
    assert res.status == "error" and res.returncode == EXIT_TIMEOUT

    res = runner.run_module("mw_probe_module", "missing_function", deps_dir=mods, out_dir=tmp_path,
                            usage_log=log)
    assert res.status == "error" and "missing_function" in res.stdout_tail

    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert rows and all(row["in_library"] for row in rows)


@pytest.mark.blender
@requires_blender
def test_cli_blender_run_and_doctor(tmp_path, capsys):
    script = _script(
        tmp_path,
        "echo_args.py",
        "import sys\nfrom meshwright.bpy_ops.script_skeleton import parse_script_args\n"
        "print('ARGS=' + '|'.join(parse_script_args()))\n",
    )
    code = mw_main(["blender", "run", str(script), "--out-dir", str(tmp_path), "--print-log", "--", "a", "b c"])
    out = capsys.readouterr().out
    assert code == EXIT_OK
    assert "ARGS=a|b c" in out
    summary = json.loads(out.strip().splitlines()[-1])
    assert summary["status"] == "ok" and "stdout_tail" not in summary

    crash = _script(tmp_path, "crash.py", "raise RuntimeError('cli-boom')\n")
    assert mw_main(["blender", "run", str(crash), "--out-dir", str(tmp_path)]) == EXIT_ERROR
    err = capsys.readouterr().err
    assert "BLENDER_FAILED" in err and "cli-boom" in err

    assert mw_main(["blender", "doctor"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # --blend opens an existing .blend file before executing the script.
    blend_path = tmp_path / "marker.blend"
    make_blend = _script(
        tmp_path,
        "make_blend.py",
        "import bpy\n"
        "from meshwright.bpy_ops.script_skeleton import parse_script_args\n"
        "bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)\n"
        "bpy.ops.mesh.primitive_cube_add()\n"
        "bpy.context.active_object.name = 'MW_MARKER_CUBE'\n"
        "bpy.ops.wm.save_as_mainfile(filepath=parse_script_args()[0])\n",
    )
    assert mw_main(["blender", "run", str(make_blend), "--out-dir", str(tmp_path), "--", str(blend_path)]) == EXIT_OK
    capsys.readouterr()
    check_blend = _script(
        tmp_path,
        "check_blend.py",
        "import bpy\n"
        "assert 'MW_MARKER_CUBE' in bpy.data.objects, list(bpy.data.objects.keys())\n"
        "print('FOUND_MARKER_CUBE')\n",
    )
    assert mw_main([
        "blender", "run", str(check_blend), "--blend", str(blend_path),
        "--out-dir", str(tmp_path), "--print-log",
    ]) == EXIT_OK
    assert "FOUND_MARKER_CUBE" in capsys.readouterr().out


@pytest.mark.blender
@requires_blender
def test_template_round_trips_static_humanoid(tmp_path):
    """The unmodified ``mw blender new`` template is a working no-op edit.

    The fixture's animation clips are stripped first: Blender's exporter resamples clips and
    adds rest-pose channels, which the template's strict fingerprint check reports (and
    should report) as an animation change.
    """
    from meshwright.glb.read import read_glb

    from build import write_glb

    doc, binary = read_glb(HUMANOID)
    doc.pop("animations")
    static = write_glb(tmp_path / "static.glb", doc, binary)

    script = tmp_path / "noop_edit.py"
    assert mw_main(["blender", "new", str(script)]) == EXIT_OK
    out_glb, result = tmp_path / "out.glb", tmp_path / "result.json"
    res = runner.run_script(script, [str(static), str(out_glb), str(result)], out_dir=tmp_path,
                            usage_log=tmp_path / "u.jsonl")
    payload = json.loads(result.read_text(encoding="utf-8")) if result.is_file() else {}
    assert res.status == "ok", f"{payload}\n{res.stdout_tail}"
    assert payload["status"] == "ok" and out_glb.is_file()
    assert len(payload["meshes"]) == 2
    assert set(payload["timing_ms"]) == {"startup", "load", "exec", "render"}
