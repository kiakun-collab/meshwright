# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x custom-normal inspection, clearing and verified recalculation."""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from meshwright.errors import CheckError


def has_custom_normals(mesh_obj: Any) -> bool:
    return bool(getattr(mesh_obj.data, "has_custom_normals", False))


def clear_custom_normals(mesh_obj: Any) -> bool:
    """Explicitly clear custom split normals so Blender 5.x exposes recalculated vertex normals."""
    import bpy

    if mesh_obj.type != "MESH":
        raise CheckError("INVALID_OBJECT_TYPE", f"{mesh_obj.name} is not a MESH", "blocked")
    if not has_custom_normals(mesh_obj):
        return False

    prev_mode = mesh_obj.mode
    if prev_mode != "OBJECT":
        with cast("Any", bpy.context.temp_override(active_object=mesh_obj, object=mesh_obj)):
            bpy.ops.object.mode_set(mode="OBJECT")

    with cast(
        "Any",
        bpy.context.temp_override(
            active_object=mesh_obj,
            object=mesh_obj,
            selected_objects=[mesh_obj],
            selected_editable_objects=[mesh_obj],
        ),
    ):
        res = cast("set[str]", bpy.ops.mesh.customdata_custom_splitnormals_clear())
        if "FINISHED" not in res:
            raise CheckError("CLEAR_NORMALS_FAILED", f"Clearing custom normals failed: {res}", "error")

    mesh_obj.data.update()
    if has_custom_normals(mesh_obj):
        raise CheckError(
            "CLEAR_NORMALS_FAILED", f"{mesh_obj.name} still reports custom normals after clearing", "error"
        )
    return True


def _expected_vertex_normals(mesh: Any) -> np.ndarray:
    n_verts = len(mesh.vertices)
    coords = np.empty(n_verts * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape(n_verts, 3)

    accum = np.zeros((n_verts, 3), dtype=np.float64)
    for poly in mesh.polygons:
        v_ids = list(poly.vertices)
        if len(v_ids) < 3:
            continue
        # Area-weighted polygon normal via Newell / cross sum matches Blender smooth vertex normals.
        poly_n = np.zeros(3, dtype=np.float64)
        p0 = coords[v_ids[0]]
        for i in range(1, len(v_ids) - 1):
            poly_n += np.cross(coords[v_ids[i]] - p0, coords[v_ids[i + 1]] - p0)
        for vid in v_ids:
            accum[vid] += poly_n
    norms = np.linalg.norm(accum, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, accum / np.maximum(norms, 1e-12), 0.0)
    return safe


def recalculate_normals(
    mesh_obj: Any,
    *,
    inside: bool = False,
    clear_custom: bool = True,
    verify: bool = True,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Clear custom normals (optional), recalculate face normals via bmesh, and verify readback."""
    import bmesh
    import bpy

    if mesh_obj.type != "MESH":
        raise CheckError("INVALID_OBJECT_TYPE", f"{mesh_obj.name} is not a MESH", "blocked")

    cleared = False
    if clear_custom:
        cleared = clear_custom_normals(mesh_obj)

    if mesh_obj.mode != "OBJECT":
        with cast("Any", bpy.context.temp_override(active_object=mesh_obj, object=mesh_obj)):
            bpy.ops.object.mode_set(mode="OBJECT")

    bm = bmesh.new()
    geom_normals: np.ndarray | None = None
    try:
        bm.from_mesh(mesh_obj.data)
        if bm.faces:
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            if inside:
                bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()
        bm.verts.ensure_lookup_table()
        geom_normals = np.array([(v.normal.x, v.normal.y, v.normal.z) for v in bm.verts], dtype=np.float64)
        bm.to_mesh(mesh_obj.data)
    finally:
        bm.free()

    mesh_obj.data.update()
    bpy.context.view_layer.update()

    n_verts = len(mesh_obj.data.vertices)
    readback = np.empty(n_verts * 3, dtype=np.float32)
    mesh_obj.data.vertices.foreach_get("normal", readback)
    readback_vec = readback.reshape(n_verts, 3).astype(np.float64)

    max_diff = 0.0
    if verify and n_verts > 0 and len(mesh_obj.data.polygons) > 0:
        if has_custom_normals(mesh_obj):
            raise CheckError(
                "CUSTOM_NORMALS_STILL_PRESENT",
                f"{mesh_obj.name} still has custom normals; recalculation had no effect",
                "blocked",
            )
        if geom_normals is not None and len(geom_normals) == n_verts:
            expected = geom_normals
        else:
            expected = _expected_vertex_normals(mesh_obj.data)
        # Compare vertices that belong to at least one polygon.
        valid = np.linalg.norm(expected, axis=1) > 1e-8
        if np.any(valid):
            max_diff = float(np.max(np.linalg.norm(readback_vec[valid] - expected[valid], axis=1)))
            if max_diff > tol:
                raise CheckError(
                    "NORMAL_RECALC_MISMATCH",
                    f"{mesh_obj.name}: read-back vertex normals differ from the recalculation "
                    f"by {max_diff:.6f} > {tol}",
                    "blocked",
                )

    return {
        "mesh": mesh_obj.name,
        "cleared_custom_normals": cleared,
        "has_custom_normals": has_custom_normals(mesh_obj),
        "vertices": n_verts,
        "max_readback_diff": max_diff,
    }
