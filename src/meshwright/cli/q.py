# SPDX-License-Identifier: Apache-2.0
"""Read-only queries over GLB files and JSON results. In process, no Blender."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from meshwright.errors import CheckError
from meshwright.jsonio import read, write
from meshwright.result import EXIT_BLOCKED, EXIT_ERROR, EXIT_OK

TOPICS = ("meshes", "bones", "tracks", "weights", "morphs", "materials", "textures", "bbox")
EXAMPLES = """
GLB (no topic: meshes, animations and bone count; bbox is in mesh-local space)
  mw q model.glb bones --match RightArm
  mw q model.glb tracks --clip walk --match Hips --channel rotation --time 0.25
  mw q model.glb weights --mesh Body --by bone --match Arm
  mw q model.glb morphs --mesh Face
  mw q model.glb --diff edited.glb --out changes.json
JSON files (pick a path, then filter rows, then pick fields)
  mw q report.json --path metrics --items --where status=fail --fields key,value
  mw q receipt.json --fields status,changed_channels
  mw q report.json --issues
Output is one line of JSON: count is the number of rows or keys, truncated says
whether the preview was shortened (use --full or --out for everything).
"""


def add_arguments(parser):
    parser.allow_abbrev = False
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.description = "Read-only query of a GLB or JSON file; --diff compares two GLBs by channel."
    parser.epilog = EXAMPLES
    parser.add_argument("file", type=Path)
    parser.add_argument("topic", choices=TOPICS, nargs="?")
    glb = parser.add_argument_group("GLB")
    glb.add_argument("--diff", type=Path, help="compare with another GLB, channel by channel")
    glb.add_argument("--mesh", help="mesh name, node name or mesh index")
    glb.add_argument("--match", help="case-insensitive substring of a bone, track node or morph name")
    glb.add_argument("--by", choices=("mesh", "bone"), help="group weight statistics (default: mesh)")
    glb.add_argument("--clip", help="animation name")
    glb.add_argument("--channel", choices=("rotation", "translation", "scale", "weights"))
    glb.add_argument("--time", type=float, help="sample tracks at this time in seconds (rotations are xyzw)")
    data = parser.add_argument_group("JSON selection (also applies to GLB results)")
    data.add_argument("--path", help="dotted path; list indices start at 0, -1 is the last item")
    data.add_argument("--items", action="store_true", help="turn an object keyed by name into rows with a 'key' field")
    data.add_argument("--where", action="append", default=[], metavar="FIELD=VALUE",
                      help="keep rows where FIELD equals VALUE (JSON literal or string); repeatable")
    data.add_argument("--fields", help="comma-separated field paths to keep")
    data.add_argument("--count", help="comma-separated list/object fields to count, output as FIELD_count")
    mode = data.add_mutually_exclusive_group()
    mode.add_argument("--keys", action="store_true", help="list the keys of an object")
    mode.add_argument("--issues", action="store_true", help="summarize an 'issues' list by severity and code")
    parser.add_argument("--full", action="store_true", help="print the full result instead of a preview")
    parser.add_argument("--out", type=Path, help="write the full result to a JSON file; print only its path")


def lookup(value, path):
    if isinstance(value, dict) and path in value:
        return value[path]
    try:
        for part in path.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise ValueError(f"No field or index {path}") from exc
    return value


def _predicate(condition):
    path, sep, expected = condition.partition("=")
    if not sep or not path:
        raise ValueError("--where needs FIELD=VALUE")
    try:
        expected = json.loads(expected)
    except json.JSONDecodeError:
        pass

    def matches(row):
        try:
            value = lookup(row, path)
        except ValueError:
            return False
        return value == expected and isinstance(value, bool) == isinstance(expected, bool)

    return matches


def select(data, *, path=None, items=False, where=(), fields=None, count=None,
           issues=False, keys=False):
    """Select from decoded JSON or GLB query results. No expression evaluation."""
    if path:
        data = lookup(data, path)
    if items:
        if not isinstance(data, dict):
            raise ValueError("--items needs an object keyed by name")
        data = [{"key": k, **(v if isinstance(v, dict) and "key" not in v else {"value": v})}
                for k, v in data.items()]
    if issues and isinstance(data, dict):
        data = lookup(data, "issues")
    for condition in where:
        if not isinstance(data, list):
            raise TypeError("--where needs a list; expand an object with --items first")
        data = list(filter(_predicate(condition), data))
    if issues:
        if not isinstance(data, list):
            raise ValueError("issues should be a list")
        rows = [r if isinstance(r, dict) else {"code": str(r)} for r in data]
        data = {"total": len(rows), **{
            "by_" + key: dict(Counter(r.get(key, "unknown") for r in rows))
            for key in ("severity", "code")
        }}
    if keys:
        if not isinstance(data, dict):
            raise ValueError("--keys needs an object")
        data = list(data)
    if not (fields or count):
        return data

    def project(row):
        result = {k: lookup(row, k) for k in fields.split(",")} if fields else {}
        if count:
            for k in count.split(","):
                value = lookup(row, k)
                if not isinstance(value, (list, dict)):
                    raise TypeError(f"{k} is not a list or object and cannot be counted")
                result[k + "_count"] = len(value)
        return result

    return [project(r) for r in data] if isinstance(data, list) else project(data)


def query(file, topic=None, *, diff=None, mesh=None, match=None, by=None,
          clip=None, channel=None, time=None, **selection):
    file = Path(file)
    options = {"mesh": mesh, "match": match, "by": by, "clip": clip, "channel": channel, "time": time}
    if diff:
        if topic or any(x is not None for x in options.values()):
            raise ValueError("--diff compares every channel; narrow the result with --path channels.tracks etc.")
        from meshwright.glb.diff import compare
        data = compare(file, Path(diff))
    elif file.suffix.lower() == ".glb":
        from meshwright.glb.query import query_glb
        data = query_glb(file, topic, **options)
    elif topic or any(x is not None for x in options.values()):
        raise ValueError("Model topics need a .glb file")
    else:
        data = read(file)
    return select(data, **selection)


def envelope(result, full=False, *, diff=False):
    """Keep previews small even for nested geometry buffers. Never truncate the file."""
    truncated = False
    budget = 180

    def preview(value, limit=12):
        nonlocal truncated, budget
        if isinstance(value, (dict, list)):
            obj = isinstance(value, dict)
            pairs = value.items() if obj else enumerate(value)
            out = {}
            for k, v in pairs:
                if budget <= 0 or len(out) >= limit:
                    truncated = True
                    break
                out[k] = preview(v, 20 if isinstance(v, dict) else 12)
            return out if obj else list(out.values())
        budget -= 1
        if isinstance(value, str) and len(value) > 240:
            truncated = True
            return value[:240] + "…"
        return value

    count = len(result) if isinstance(result, (dict, list)) else 1
    if diff and not full and isinstance(result, dict) and "channels" in result:
        groups = result["channels"]
        result = {**result, "channels": {k: rows[:3] for k, rows in groups.items()}}
        truncated = any(len(rows) > 3 for rows in groups.values())
    output = result if full else preview(result, 20 if isinstance(result, dict) else 12)
    return {"count": count, "truncated": truncated, "result": output}


def main(args):
    try:
        if args.out and args.out.exists() and any(
            p and args.out.samefile(p) for p in (args.file, args.diff)
        ):
            raise ValueError("--out must not overwrite an input file")
        options = {k: v for k, v in vars(args).items() if k not in ("command", "handler", "full", "out")}
        result = envelope(query(**options), args.full or args.out is not None,
                          diff=bool(args.diff and not args.path))
        if args.out:
            write(args.out, result)
            result = {"out": str(args.out), "count": result["count"]}
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        return EXIT_OK
    except (CheckError, ValueError, KeyError, IndexError, TypeError, FileNotFoundError) as exc:
        code = exc.code + " " if isinstance(exc, CheckError) else ""
        print(f"blocked  query failed; check the input or the filters. {code}{exc}", file=sys.stderr)
        return EXIT_BLOCKED
    except OSError as exc:
        print(f"error  read/write failed. {exc}", file=sys.stderr)
        return EXIT_ERROR
