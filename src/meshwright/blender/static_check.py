# SPDX-License-Identifier: Apache-2.0
"""Static checks for Blender scripts: removed-API patterns, plus ruff and pyright if installed.

Models are trained mostly on Blender 2.8–4.x code. The pattern rules below catch the
calls that were removed or changed in Blender 4.1–5.x and fail at runtime only after
a slow Blender start. pyright needs ``fake-bpy-module`` in the same environment to
type-check ``bpy`` usage (``pip install "meshwright[bpy-stubs]"``).

Silence a single line with a trailing ``# meshwright: allow``.
"""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

ALLOW_MARK = "meshwright: allow"

BANNED_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "BL5-001",
        re.compile(r"""["']BLENDER_EEVEE_""" + r"""NEXT["']"""),
        "Blender 5.0+ renamed the engine back to 'BLENDER_EEVEE'",
    ),
    (
        "BL5-002",
        re.compile(r"""export_image_format\s*=\s*["']P""" + r"""NG["']"""),
        "Blender 5.x glTF export_image_format accepts only AUTO/JPEG/WEBP/NONE",
    ),
    (
        "BL5-003",
        re.compile(r"""\.use_auto_""" + r"""smooth\b"""),
        "use_auto_smooth was removed in Blender 4.1 (use the Smooth by Angle modifier)",
    ),
    (
        "BL5-004",
        re.compile(r"""bpy\.context\.co""" + r"""py\s*\("""),
        "Dict context overrides were removed; use bpy.context.temp_override(...)",
    ),
    (
        "BL5-005",
        re.compile(r"""--python-""" + r"""expr\b"""),  # meshwright: allow
        "Do not pass code inline; write a script file and run it with `mw blender run`",
    ),
    (
        "BL5-006",
        re.compile(r"""\b(?:act|action)\.fc""" + r"""urves\b"""),
        "Action.fcurves was removed in Blender 5.0; use meshwright.bpy_ops.actions or channelbag.fcurves",
    ),
    (
        "BL5-007",
        re.compile(r"""CompositorNodeCompo""" + r"""site\b"""),
        "CompositorNodeComposite was removed in Blender 5.0; use scene.compositing_node_group + NodeGroupOutput",
    ),
)


def _docstring_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            doc = node.body[0]
            lines.update(range(doc.lineno, (doc.end_lineno or doc.lineno) + 1))
    return lines


def check_banned_patterns(paths: list[Path]) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            findings.append({"code": "READ_FAILED", "file": str(path), "line": 0, "message": str(exc)})
            continue
        try:
            skip_lines = _docstring_lines(ast.parse(text))
        except SyntaxError as exc:
            findings.append({"code": "SYNTAX_ERROR", "file": str(path), "line": exc.lineno or 0,
                             "message": str(exc)})
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if lineno in skip_lines or stripped.startswith("#") or ALLOW_MARK in line:
                continue
            for code, pattern, message in BANNED_RULES:
                if pattern.search(line):
                    findings.append({"code": code, "file": str(path), "line": lineno, "message": message})
    return findings


def _tool(name: str) -> str | None:
    # Look next to the running interpreter first: in a virtualenv that is the venv's
    # bin/Scripts dir. Do not resolve symlinks before that lookup; a venv's python is
    # usually a symlink to the base interpreter, whose dir lacks the venv's tools.
    exe = Path(sys.executable)
    for directory in dict.fromkeys((exe.parent, exe.resolve().parent)):
        found = shutil.which(name, path=str(directory))
        if found:
            return found
    return shutil.which(name)


def _run_tool(argv: list[str], cwd: Path) -> dict[str, object]:
    proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)
    return {"ok": proc.returncode == 0, "skipped": False, "output": (proc.stdout + proc.stderr).strip()}


def run_static_check(paths: list[str | Path], *, run_ruff: bool = True,
                     run_pyright: bool = True) -> dict[str, object]:
    """Return ``{"ok", "pattern_findings", "ruff", "pyright"}``. Missing tools are reported as skipped."""
    resolved = [Path(p).resolve() for p in paths]
    cwd = resolved[0].parent if resolved else Path.cwd()
    report: dict[str, object] = {"pattern_findings": check_banned_patterns(resolved)}
    for name, enabled, argv in (
        ("ruff", run_ruff, ["check", "--no-cache"]),
        ("pyright", run_pyright, []),
    ):
        exe = _tool(name) if enabled else None
        if not enabled or not resolved:
            report[name] = {"ok": True, "skipped": True, "output": "disabled"}
        elif exe is None:
            report[name] = {"ok": True, "skipped": True, "output": f"{name} is not installed"}
        else:
            report[name] = _run_tool([exe, *argv, *map(str, resolved)], cwd)
    report["ok"] = (not report["pattern_findings"]) and all(
        report[name]["ok"] for name in ("ruff", "pyright")  # type: ignore[index]
    )
    return report
