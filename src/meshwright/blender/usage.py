# SPDX-License-Identifier: Apache-2.0
"""Find ad-hoc Blender scripts that keep being re-run: candidates for a shared library."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from meshwright.blender.runner import default_usage_log


def summarize_usage(log_path: str | Path | None = None, *, min_uses: int = 2,
                    include_library: bool = False) -> list[dict[str, Any]]:
    target = Path(log_path).expanduser() if log_path is not None else default_usage_log()
    if not target.is_file():
        return []

    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "hashes": set(), "statuses": [], "last_ts": "", "in_library": False}
    )
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not include_library and row.get("in_library", False):
            continue
        spath = str(row.get("script_path", ""))
        if not spath:
            continue
        entry = grouped[spath]
        entry["count"] += 1
        if row.get("script_sha256"):
            entry["hashes"].add(row["script_sha256"])
        entry["statuses"].append(row.get("status", ""))
        entry["last_ts"] = str(row.get("ts", entry["last_ts"]))
        entry["in_library"] = bool(row.get("in_library", False))

    candidates = [
        {
            "script_path": spath,
            "count": info["count"],
            "sha256_variants": sorted(info["hashes"]),
            "statuses": dict(sorted({s: info["statuses"].count(s) for s in info["statuses"]}.items())),
            "last_ts": info["last_ts"],
            "in_library": info["in_library"],
        }
        for spath, info in grouped.items()
        if info["count"] >= min_uses
    ]
    candidates.sort(key=lambda item: (-item["count"], item["script_path"]))
    return candidates
