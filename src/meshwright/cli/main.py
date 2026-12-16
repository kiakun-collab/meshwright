# SPDX-License-Identifier: Apache-2.0
"""Command-line entry point: ``meshwright`` (alias ``mw``)."""

import argparse
import json
import sys
from pathlib import Path

from meshwright import __version__
from meshwright.result import EXIT_BLOCKED, EXIT_OK

DESCRIPTION = """Guarded, receipted 3D asset edits and full Blender 5.x scene automation for AI agents.

  mw q MODEL.glb [TOPIC]        read-only query (bones, tracks, weights, morphs, ...)
  mw diff A.glb B.glb           what changed between two GLBs, channel by channel
  mw inspect MODEL.glb          one-shot health summary (influences, VRAM, tangents)
  mw edit OPERATION ...         change one channel; writes model.glb + receipt.json
  mw scene ACTION ...           declarative Blender 5.x grammar (80 verbs: spatial, look, presets, camera, render, ...)
  mw mcp [--blend FILE]         ultra-thin stdio MCP server (3-15ms RPC directly on the warm headless Blender daemon)
  mw blender run|check|new ...  run Blender headless through one guarded entry point

Exit codes: 0 ok/warn, 1 error, 2 blocked (fix the input), 3 nothing to do, 124 timeout.
"""


def _diff_arguments(parser):
    parser.description = "Compare two GLBs channel by channel (independent of BIN layout)."
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--out", type=Path, help="write the full report here; print only a summary")


def _diff(args):
    from meshwright.cli.q import envelope
    from meshwright.glb.diff import compare
    from meshwright.jsonio import write

    report = compare(args.before, args.after)
    if args.out:
        write(args.out, report)
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "changed_channels": report["changed_channels"],
                    "counts": {k: v for k, v in report["counts"].items() if v},
                }
            )
        )
    else:
        print(json.dumps(envelope(report, diff=True), ensure_ascii=False, separators=(",", ":")))
    return EXIT_OK


def _inspect_arguments(parser):
    parser.description = "Summarize a GLB: meshes, influences, double-sided closed meshes, VRAM, animations."
    parser.add_argument("file", type=Path)


def _inspect(args):
    from meshwright.glb.read import summarize

    print(json.dumps(summarize(args.file), ensure_ascii=False, separators=(",", ":")))
    return EXIT_OK


def build_parser():
    from meshwright.cli import blender, edit, mcp_server, q, scene

    parser = argparse.ArgumentParser(
        prog="mw", description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"meshwright {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, help_text, add, handler in (
        ("q", "read-only query of a GLB or JSON file", q.add_arguments, q.main),
        ("diff", "compare two GLBs channel by channel", _diff_arguments, _diff),
        ("inspect", "summarize a GLB", _inspect_arguments, _inspect),
        ("edit", "guarded GLB edits with receipts", edit.add_arguments, edit.main),
        (
            "scene",
            "declarative Blender 5.x scene grammar (80 verbs: spatial, look, presets, camera, render, anim, IO)",
            scene.add_arguments,
            scene.main,
        ),
        (
            "mcp",
            "ultra-thin stdio MCP server backed by the warm headless Blender daemon (3-15 ms/call)",
            mcp_server.add_arguments,
            mcp_server.main,
        ),
        ("blender", "headless Blender: run, check, new, usage, doctor", blender.add_arguments, blender.main),
    ):
        p = sub.add_parser(name, help=help_text)
        add(p)
        p.set_defaults(handler=handler)
    return parser


def main(argv=None):
    from meshwright.errors import CheckError

    argv = list(sys.argv[1:] if argv is None else argv)
    # `mw blender run script.py -- a b`: keep everything after -- for the script.
    passthrough = []
    if "--" in argv:
        cut = argv.index("--")
        argv, passthrough = argv[:cut], argv[cut + 1 :]
    args = build_parser().parse_args(argv)
    if passthrough:
        if getattr(args, "action", None) != "run":
            build_parser().error("arguments after -- are only accepted by `mw blender run`")
        args.script_args = [*args.script_args, *passthrough]
    try:
        return args.handler(args)
    except CheckError as exc:
        print(f"blocked  {exc.code} {exc}", file=sys.stderr)
        return EXIT_BLOCKED
    except (FileNotFoundError, IsADirectoryError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"blocked  {type(exc).__name__} {exc}", file=sys.stderr)
        return EXIT_BLOCKED


if __name__ == "__main__":
    sys.exit(main())
