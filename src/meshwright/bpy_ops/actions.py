# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x slotted Action and channelbag helpers (replaces removed action.fcurves)."""

from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np

from meshwright.errors import CheckError


def ensure_action_channelbag(
    target_id: Any,
    action_name: str,
    *,
    layer_name: str = "Layer",
) -> tuple[Any, Any, Any]:
    """Create or reuse a Blender 5.x slotted Action, bind it to target_id, and return (action, slot, channelbag)."""
    import bpy
    from bpy_extras import anim_utils

    anim = target_id.animation_data_create()
    action = bpy.data.actions.get(action_name) or bpy.data.actions.new(action_name)
    anim.action = action

    id_type = target_id.id_type
    slot = next(
        (s for s in action.slots if s.target_id_type == id_type and s.name_display == target_id.name),
        None,
    )
    if slot is None:
        slot = action.slots.new(id_type=id_type, name=target_id.name)
    anim.action_slot = slot

    channelbag = anim_utils.action_ensure_channelbag_for_slot(action, slot)
    if not action.layers:
        layer = action.layers.new(layer_name)
        layer.strips.new(type="KEYFRAME")
    return action, slot, channelbag


def write_fcurve(
    action: Any,
    slot: Any,
    data_path: str,
    array_index: int,
    frames: list[float] | np.ndarray,
    values: list[float] | np.ndarray,
    *,
    group_name: str | None = None,
    interpolation: Literal["CONSTANT", "LINEAR", "BEZIER"] = "LINEAR",
) -> Any:
    """Write keyframes into a Blender 5.x channelbag FCurve."""
    from bpy_extras import anim_utils

    fr = np.asarray(frames, dtype=np.float64).ravel()
    va = np.asarray(values, dtype=np.float64).ravel()
    if len(fr) == 0 or len(fr) != len(va):
        raise CheckError(
            "INVALID_KEYFRAMES",
            f"Invalid keyframe array lengths: frames={len(fr)}, values={len(va)}",
            "blocked",
        )

    channelbag = anim_utils.action_ensure_channelbag_for_slot(action, slot)
    kwargs: dict[str, Any] = {"index": int(array_index)}
    if group_name:
        kwargs["group_name"] = group_name
    curve = channelbag.fcurves.ensure(data_path, **kwargs)

    if len(curve.keyframe_points):
        curve.keyframe_points.clear()
    curve.keyframe_points.add(len(fr))
    flat = np.column_stack((fr, va)).ravel()
    curve.keyframe_points.foreach_set("co", flat.astype(np.float32))
    for kp in curve.keyframe_points:
        cast("Any", kp).interpolation = interpolation
    curve.update()
    return curve


def read_fcurve(
    action: Any,
    slot: Any,
    data_path: str,
    array_index: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Read (frames, values) from a Blender 5.x channelbag FCurve."""
    from bpy_extras import anim_utils

    channelbag = anim_utils.action_get_channelbag_for_slot(action, slot)
    if channelbag is None:
        raise CheckError(
            "MISSING_CHANNELBAG", f"{action.name} has no channelbag for slot {slot.name_display}", "blocked"
        )
    curve = channelbag.fcurves.find(data_path, index=int(array_index))
    if curve is None:
        raise CheckError("MISSING_FCURVE", f"Missing F-curve {data_path}[{array_index}]", "blocked")
    n = len(curve.keyframe_points)
    buf = np.empty(n * 2, dtype=np.float32)
    curve.keyframe_points.foreach_get("co", buf)
    pts = buf.reshape(n, 2)
    return pts[:, 0].copy(), pts[:, 1].copy()


def list_fcurves(action: Any, slot: Any | None = None) -> list[dict[str, Any]]:
    """Summarize FCurves on an Action (for one slot or all slots)."""
    from bpy_extras import anim_utils

    slots = [slot] if slot is not None else list(action.slots)
    summary: list[dict[str, Any]] = []
    for s in slots:
        cbag = anim_utils.action_get_channelbag_for_slot(action, s)
        if cbag is None:
            continue
        for fc in cbag.fcurves:
            summary.append(
                {
                    "slot": s.name_display,
                    "data_path": fc.data_path,
                    "array_index": fc.array_index,
                    "group": fc.group.name if fc.group else None,
                    "keys": len(fc.keyframe_points),
                }
            )
    return summary
