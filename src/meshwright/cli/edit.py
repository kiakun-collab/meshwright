# SPDX-License-Identifier: Apache-2.0
"""``mw edit``: guarded GLB edits that write a new file plus a receipt.

Each operation declares which channels it may change. The edit is staged in memory,
written to ``<out>/model.glb`` only after a read-back check, then compared with the
input channel by channel. If anything outside the declared channels changed, the
output is removed and the receipt says why.
"""

import argparse
import sys
from pathlib import Path
from time import perf_counter

from meshwright.errors import CheckError
from meshwright.jsonio import read
from meshwright.receipt import hashes, output_available, write_receipt
from meshwright.result import status_to_exit_code


def _keys(spec, required, optional, label):
    if not isinstance(spec, dict):
        raise CheckError("INVALID_SPEC", f"{label}: the spec must be a JSON object", "blocked")
    missing = [k for k in required if k not in spec]
    unknown = sorted(set(spec) - set(required) - set(optional))
    if missing or unknown:
        raise CheckError("INVALID_SPEC", f"{label}: missing {missing}, unknown {unknown}", "blocked")
    return spec


def _weights(edit, spec):
    _keys(spec, ["mesh"], ["primitive", "columns", "joints", "weights", "normalize"], "weights")
    edit.set_weights(**spec)


def _add_bone(edit, spec):
    _keys(spec, ["bones"], ["skin"], "add-bone")
    for bone in spec["bones"]:
        _keys(bone, ["name", "parent"], ["translation", "rotation", "scale", "inverse_bind_matrix"], "bone")
    edit.add_bone(**spec)


_TRACK_REQUIRED = ["animation", "node", "path", "times", "values"]
_TRACK_OPTIONAL = ["interpolation", "create", "reuse_sampler"]


def _track(edit, spec):
    tracks = spec["tracks"] if isinstance(spec, dict) and set(spec) == {"tracks"} else [spec]
    for track in tracks:
        edit.write_track(**_keys(track, _TRACK_REQUIRED, _TRACK_OPTIONAL, "track"))


def _zero_morph(edit, spec):
    edit.zero_morph(**_keys(spec, ["mesh", "target"], ["primitive"], "zero-morph"))


# name -> (channels it may change, apply function, help, spec example)
OPERATIONS = {
    "weights": (("weights",), _weights, "replace skin weights, or set per-bone weight columns",
                '{"mesh": "Body", "columns": {"Spine": 0.25}, "normalize": true}'),
    "add-bone": (("bones",), _add_bone, "append bones to a skin (parents before children)",
                 '{"skin": 0, "bones": [{"name": "Tail1", "parent": "Hips", "translation": [0, 0.1, -0.1]}]}'),
    "track": (("tracks",), _track, "write or replace animation tracks",
              '{"animation": "idle", "node": "Head", "path": "rotation", "times": [0, 1], '
              '"values": [[0, 0, 0, 1], [0, 0.1, 0, 0.995]]}'),
    "zero-morph": (("morphs",), _zero_morph, "zero the POSITION deltas of one morph target",
                   '{"mesh": "Face", "target": "smile"}'),
}


def add_arguments(parser):
    parser.description = __doc__.split("\n\n")[0].strip("`")
    sub = parser.add_subparsers(dest="operation", required=True, metavar="OPERATION")
    for name, (channels, _, text, example) in OPERATIONS.items():
        p = sub.add_parser(name, help=text, description=f"{text}. May change: {', '.join(channels)}.",
                           epilog=f"spec example:\n  {example}",
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument("input", type=Path, help="source .glb (never modified)")
        p.add_argument("--spec", type=Path, required=True, help="operation parameters as JSON")
        p.add_argument("--out", type=Path, required=True,
                       help="new or empty directory; receives model.glb and receipt.json")


def run(operation, source, spec_path, out):
    """Apply one operation. Returns the receipt dict. Raises nothing for input problems."""
    from meshwright.glb.diff import compare
    from meshwright.glb.edit import Edit

    started = perf_counter()
    channels, apply, _, _ = OPERATIONS[operation]
    command = f"edit {operation}"
    out = Path(out)
    if not output_available(out, command):
        raise CheckError("OUTPUT_NOT_EMPTY", f"--out must be a new or empty directory: {out}", "blocked")
    receipt_path = out / "receipt.json"
    destination = out / "model.glb"
    inputs = [p for p in (source, spec_path) if Path(p).is_file()]
    status, warnings, changed, metrics, outputs = "ok", [], [], {}, {}
    input_hashes = hashes(inputs)
    try:
        if not Path(source).is_file():
            raise CheckError("MISSING_INPUT", f"Input GLB not found: {source}", "blocked")
        try:
            spec = read(spec_path)
        except (OSError, ValueError) as exc:
            raise CheckError("INVALID_SPEC", f"Cannot read spec {spec_path}: {exc}", "blocked") from exc
        edit = Edit(source)
        try:
            apply(edit, spec)
        except CheckError as exc:
            raise CheckError(exc.code, exc, "blocked") from exc
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise CheckError("INVALID_SPEC", f"{type(exc).__name__}: {exc}", "blocked") from exc
        out.mkdir(parents=True, exist_ok=True)
        edit.write(destination)
        report = compare(Path(source), destination)
        changed = report["changed_channels"]
        metrics = {"changed_records": {k: v for k, v in report["counts"].items() if v}}
        undeclared = sorted(set(changed) - set(channels))
        if undeclared:
            destination.unlink(missing_ok=True)
            raise CheckError("UNDECLARED_CHANNEL_CHANGE",
                             f"Channels changed outside {list(channels)}: {undeclared}; output removed", "error")
        if not changed:
            warnings.append("The edit produced no channel change")
        outputs = hashes([destination])
    except CheckError as exc:
        status = "blocked" if exc.status in ("blocked", "fail", "incomplete") else "error"
        warnings.append(f"{exc.code} {exc}")
    out.mkdir(parents=True, exist_ok=True)
    return write_receipt(
        receipt_path, command=command, started=started, status=None if status == "ok" else status,
        input_sha256=input_hashes, output_sha256=outputs,
        allowed_channels=channels, changed_channels=changed, metrics=metrics, warnings=warnings,
    )


def main(args):
    try:
        receipt = run(args.operation, args.input, args.spec, args.out)
    except CheckError as exc:
        print(f"blocked  {exc.code} {exc}", file=sys.stderr)
        return status_to_exit_code("blocked")
    status = receipt["status"]
    stream = sys.stdout if status in ("ok", "warn") else sys.stderr
    allowed = ", ".join(receipt["allowed_channels"])
    if receipt["output_sha256"]:
        changed = ", ".join(receipt["changed_channels"]) or "nothing"
        print(f"{status}  edit {args.operation}: changed {changed} (allowed: {allowed}) "
              f"in {receipt['elapsed_ms']} ms", file=stream)
    else:
        print(f"{status}  edit {args.operation}: nothing written (allowed: {allowed})", file=stream)
    if receipt["output_sha256"]:
        print(f"model    {args.out / 'model.glb'}", file=stream)
    print(f"receipt  {args.out / 'receipt.json'}", file=stream)
    for warning in receipt["warnings"][:5]:
        print(f"note     {warning}", file=stream)
    return status_to_exit_code(status)
