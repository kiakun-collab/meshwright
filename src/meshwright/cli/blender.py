# SPDX-License-Identifier: Apache-2.0
"""``mw blender``: run, check, scaffold and audit headless Blender scripts."""

import json
import shutil
import sys
from pathlib import Path

from meshwright.result import EXIT_BLOCKED, EXIT_OK

TEMPLATE = Path(__file__).resolve().parents[1] / "bpy_ops" / "_template.py"


def add_arguments(parser):
    parser.description = "Run, check, scaffold and audit headless Blender scripts."
    sub = parser.add_subparsers(dest="action", required=True, metavar="ACTION")

    run = sub.add_parser("run", help="run a script file in background Blender",
                         description="Run a Blender script file headless. Arguments after -- go to the script.")
    run.add_argument("script", type=Path)
    run.add_argument("--blend", type=Path, help="open this .blend file before running the script")
    run.add_argument("--timeout", type=float, default=600.0, help="seconds (default 600)")
    run.add_argument("--out-dir", type=Path, help="directory for blender_<script>.log")
    run.add_argument("--log", type=Path, help="explicit log path")
    run.add_argument("--gpu", action="store_true", help="hold the shared GPU lock while running")
    run.add_argument("--threads", type=int, help="pass -t N to Blender")
    run.add_argument("--blender", type=Path, help="Blender executable (else MESHWRIGHT_BLENDER, PATH)")
    run.add_argument("--min-version", help="minimum Blender version (default 5.0)")
    run.add_argument("--allow-version-mismatch", action="store_true")
    run.add_argument("--print-log", action="store_true", help="print the full Blender log afterwards")
    run.add_argument("script_args", nargs="*", help="arguments for the script (put them after --)")

    check = sub.add_parser("check", help="static checks: removed Blender APIs, ruff, pyright")
    check.add_argument("files", nargs="+", type=Path)
    check.add_argument("--json", action="store_true", help="print the full JSON report")
    check.add_argument("--no-ruff", action="store_true")
    check.add_argument("--no-pyright", action="store_true")

    new = sub.add_parser("new", help="create a script from the guarded template")
    new.add_argument("path", type=Path)

    usage = sub.add_parser("usage", help="list ad-hoc scripts that were run repeatedly")
    usage.add_argument("--min-uses", type=int, default=2)
    usage.add_argument("--log", type=Path, help="usage log (default: MESHWRIGHT_USAGE_LOG or ~/.cache)")
    usage.add_argument("--include-library", action="store_true")
    usage.add_argument("--json", action="store_true")

    doctor = sub.add_parser("doctor", help="show which Blender would be used and whether it qualifies")
    doctor.add_argument("--blender", type=Path)
    doctor.add_argument("--min-version")


def _run(args):
    from meshwright.blender.runner import run_script

    extra = ["-t", str(args.threads)] if args.threads else []
    res = run_script(
        args.script, args.script_args, blend_file=args.blend, out_dir=args.out_dir, log_path=args.log,
        timeout=args.timeout, use_gpu=args.gpu, extra_blender_args=extra, blender_bin=args.blender,
        min_version=args.min_version, allow_version_mismatch=args.allow_version_mismatch,
    )
    if args.print_log and res.log_path and Path(res.log_path).is_file():
        sys.stdout.write(Path(res.log_path).read_text(encoding="utf-8", errors="replace"))
    summary = {k: v for k, v in res.to_dict().items() if k != "stdout_tail"}
    print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
    if res.status != "ok":
        print(f"{res.status}  {res.reason_code}: {res.reason_detail}", file=sys.stderr)
        tail = res.stdout_tail.strip().splitlines()[-15:]
        if tail and not args.print_log:
            print("last log lines:\n  " + "\n  ".join(tail), file=sys.stderr)
    return res.exit_code


def _check(args):
    from meshwright.blender.static_check import run_static_check

    report = run_static_check(args.files, run_ruff=not args.no_ruff, run_pyright=not args.no_pyright)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for f in report["pattern_findings"]:
            print(f"[{f['code']}] {f['file']}:{f['line']} {f['message']}")
        for tool in ("ruff", "pyright"):
            item = report[tool]
            if item["skipped"]:
                print(f"[{tool}] skipped: {item['output']}")
            elif item["output"] and not item["ok"]:
                print(f"[{tool}]\n{item['output']}")
        print("static check:", "PASS" if report["ok"] else "FAIL")
    return EXIT_OK if report["ok"] else EXIT_BLOCKED


def _new(args):
    if args.path.exists():
        print(f"blocked  {args.path} already exists; choose a new path", file=sys.stderr)
        return EXIT_BLOCKED
    args.path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TEMPLATE, args.path)
    print(f"created  {args.path}\nnext     edit the TODOs, then: mw blender check {args.path}")
    return EXIT_OK


def _usage(args):
    from meshwright.blender.usage import summarize_usage

    rows = summarize_usage(args.log, min_uses=args.min_uses, include_library=args.include_library)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    elif not rows:
        print(f"No ad-hoc script was run {args.min_uses} or more times.")
    else:
        for row in rows:
            print(f"[{row['count']}x] {row['script_path']} "
                  f"(last {row['last_ts']}, {len(row['sha256_variants'])} versions, {row['statuses']})")
    return EXIT_OK


def _doctor(args):
    from meshwright.blender.runner import check_environment, resolve_blender_binary

    ok, code, detail, binary, version = check_environment(
        resolve_blender_binary(args.blender), min_version=args.min_version
    )
    print(json.dumps({"ok": ok, "blender": str(binary), "version": version, "code": code, "detail": detail}))
    return EXIT_OK if ok else EXIT_BLOCKED


def main(args):
    return {"run": _run, "check": _check, "new": _new, "usage": _usage, "doctor": _doctor}[args.action](args)
