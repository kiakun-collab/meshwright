# SPDX-License-Identifier: Apache-2.0
"""Receipts: a small, stable record written next to every produced artifact.

A receipt answers "what did this command read, what did it write, what was it
allowed to change, and what did it actually change" without re-running anything.
Schema: ``meshwright-receipt/1``.
"""

from pathlib import Path
from time import perf_counter

from meshwright.jsonio import digest, read, write

SCHEMA = "meshwright-receipt/1"


def hashes(paths):
    """Capture SHA-256 at the point of use, before editing inputs or publishing outputs."""
    return {str(Path(path).resolve()): digest(path) for path in paths}


def output_available(directory, command):
    """True if ``directory`` is missing, empty, or holds only a failed receipt of ``command``.

    A blocked attempt only writes a receipt, so the corrected command may reuse the path.
    Anything else in the directory is protected.
    """
    directory = Path(directory)
    if not directory.exists():
        return True
    if not directory.is_dir():
        return False
    entries = list(directory.iterdir())
    if not entries:
        return True
    if entries != [directory / "receipt.json"] or not entries[0].is_file():
        return False
    try:
        previous = read(entries[0])
    except ValueError:
        return False
    return (isinstance(previous, dict) and previous.get("schema") == SCHEMA
            and previous.get("command") == command and previous.get("status") in ("blocked", "error"))


def write_receipt(
    path, *, command, started, input_sha256, output_sha256, allowed_channels,
    changed_channels, metrics, warnings=(), status=None,
):
    """Write ``receipt.json``. ``started`` is a ``time.perf_counter()`` value."""
    warnings = list(warnings)
    receipt = {
        "schema": SCHEMA,
        "command": command,
        "status": status or ("warn" if warnings else "ok"),
        "input_sha256": input_sha256,
        "output_sha256": output_sha256,
        "allowed_channels": list(allowed_channels),
        "changed_channels": list(changed_channels),
        "metrics": metrics,
        "warnings": warnings,
        "elapsed_ms": round((perf_counter() - started) * 1000),
    }
    write(path, receipt)
    return receipt
