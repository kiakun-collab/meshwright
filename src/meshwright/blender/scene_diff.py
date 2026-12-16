# SPDX-License-Identifier: Apache-2.0
"""Channel-by-channel structural comparison of two Blender scene snapshots (``mw scene diff``)."""

from __future__ import annotations

from typing import Any

_FLOAT_TOL = 1e-4


def _equal(a: Any, b: Any, tol: float = _FLOAT_TOL) -> bool:
    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_equal(a[k], b[k], tol) for k in a)
    return a == b


def _diff_named_list(before: list[dict[str, Any]], after: list[dict[str, Any]], *, key: str = "name") -> dict[str, Any]:
    bm = {str(item[key]): item for item in before}
    am = {str(item[key]): item for item in after}
    added = sorted(set(am) - set(bm))
    removed = sorted(set(bm) - set(am))
    modified: list[dict[str, Any]] = []
    for name in sorted(set(bm) & set(am)):
        b_item, a_item = bm[name], am[name]
        changes = {}
        for field in sorted(set(b_item) | set(a_item)):
            if not _equal(b_item.get(field), a_item.get(field)):
                changes[field] = {"before": b_item.get(field), "after": a_item.get(field)}
        if changes:
            modified.append({"name": name, "changes": changes})
    return {"added": added, "removed": removed, "modified": modified}


def _diff_dict(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    changes = {}
    for field in sorted(set(before) | set(after)):
        if not _equal(before.get(field), after.get(field)):
            changes[field] = {"before": before.get(field), "after": after.get(field)}
    return changes


def compare_scene_infos(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compare two ``scene.info`` payloads and classify changes by channel."""
    channels: dict[str, Any] = {}
    counts: dict[str, int] = {}

    for ch in ("objects", "cameras", "lights", "collections", "markers"):
        d = _diff_named_list(before.get(ch, []), after.get(ch, []))
        n = len(d["added"]) + len(d["removed"]) + len(d["modified"])
        counts[ch] = n
        if n:
            channels[ch] = d

    # Materials is a list of names
    b_mats = set(before.get("materials", []))
    a_mats = set(after.get("materials", []))
    mat_added = sorted(a_mats - b_mats)
    mat_removed = sorted(b_mats - a_mats)
    counts["materials"] = len(mat_added) + len(mat_removed)
    if counts["materials"]:
        channels["materials"] = {"added": mat_added, "removed": mat_removed}

    for ch in ("render", "timeline"):
        d = _diff_dict(before.get(ch, {}), after.get(ch, {}))
        counts[ch] = len(d)
        if d:
            channels[ch] = d

    meta_changes = {}
    for k in ("active_camera", "world", "compositor"):
        if before.get(k) != after.get(k):
            meta_changes[k] = {"before": before.get(k), "after": after.get(k)}
    counts["scene"] = len(meta_changes)
    if meta_changes:
        channels["scene"] = meta_changes

    changed_channels = [ch for ch, n in counts.items() if n > 0]
    return {
        "same": not changed_channels,
        "changed_channels": changed_channels,
        "counts": counts,
        "diff": channels,
    }
