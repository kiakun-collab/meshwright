# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x spatial awareness: world bounds, relational placement, BVH clash/clearance, camera visibility."""

from __future__ import annotations

import math
from typing import Any

from meshwright.bpy_ops.camera import _resolve_camera
from meshwright.bpy_ops.objects import _require_object, _vec3, aim_object
from meshwright.errors import CheckError


def _resolve_objects(spec: list[str] | str | None, *, mesh_only: bool = False) -> list[Any]:
    import bpy

    if spec is None:
        objs = list(bpy.context.scene.objects)
    else:
        names = [spec] if isinstance(spec, str) else list(spec)
        objs = []
        seen: set[int] = set()
        for item in names:
            if item in bpy.data.objects:
                o = bpy.data.objects[item]
                if id(o) not in seen:
                    seen.add(id(o))
                    objs.append(o)
            elif item in bpy.data.collections:
                for o in bpy.data.collections[item].all_objects:
                    if id(o) not in seen:
                        seen.add(id(o))
                        objs.append(o)
            else:
                raise CheckError("OBJECT_NOT_FOUND", f"Object or collection not found: {item}", "blocked")
    if mesh_only:
        objs = [o for o in objs if o.type == "MESH"]
    return objs


def _world_bbox(obj: Any) -> dict[str, Any]:
    from mathutils import Vector

    if obj.bound_box:
        pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    else:
        pts = [obj.matrix_world.translation.copy()]
    mn = [min(p[i] for p in pts) for i in range(3)]
    mx = [max(p[i] for p in pts) for i in range(3)]
    ctr = [(mn[i] + mx[i]) * 0.5 for i in range(3)]
    size = [mx[i] - mn[i] for i in range(3)]
    return {
        "min": [round(v, 5) for v in mn],
        "max": [round(v, 5) for v in mx],
        "center": [round(v, 5) for v in ctr],
        "size": [round(v, 5) for v in size],
        "bottom_z": round(mn[2], 5),
        "top_z": round(mx[2], 5),
    }


def _group_bbox(objs: list[Any]) -> dict[str, Any]:
    boxes = [_world_bbox(o) for o in objs]
    mn = [min(b["min"][i] for b in boxes) for i in range(3)]
    mx = [max(b["max"][i] for b in boxes) for i in range(3)]
    ctr = [(mn[i] + mx[i]) * 0.5 for i in range(3)]
    size = [mx[i] - mn[i] for i in range(3)]
    return {
        "min": [round(v, 5) for v in mn],
        "max": [round(v, 5) for v in mx],
        "center": [round(v, 5) for v in ctr],
        "size": [round(v, 5) for v in size],
        "bottom_z": round(mn[2], 5),
        "top_z": round(mx[2], 5),
    }


def _aabb_overlap(a: dict[str, Any], b: dict[str, Any], margin: float = 0.0) -> bool:
    for i in range(3):
        if a["max"][i] + margin < b["min"][i] or b["max"][i] + margin < a["min"][i]:
            return False
    return True


def _eval_bvh(obj: Any, depsgraph: Any):
    import bmesh
    from mathutils.bvhtree import BVHTree

    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(eval_obj.matrix_world)
        bvh = BVHTree.FromBMesh(bm)
    finally:
        bm.free()
        eval_obj.to_mesh_clear()
    return bvh


def _eval_world_verts(obj: Any, depsgraph: Any) -> list[Any]:
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    mat = eval_obj.matrix_world
    try:
        pts = [mat @ v.co for v in mesh.vertices]
    finally:
        eval_obj.to_mesh_clear()
    return pts


def spatial_bounds(
    objects: list[str] | str | None = None,
    *,
    mesh_only: bool = False,
) -> dict[str, Any]:
    """Return world-space bounding boxes, centers, sizes and bottom/top Z for objects or collections."""
    import bpy

    bpy.context.view_layer.update()
    targets = _resolve_objects(objects, mesh_only=mesh_only)
    if not targets:
        raise CheckError("EMPTY_SELECTION", "No matching objects found", "blocked")
    items = [{"name": o.name, "type": o.type, **_world_bbox(o)} for o in targets]
    return {
        "count": len(items),
        "combined": _group_bbox(targets),
        "objects": items,
    }


def spatial_place(
    name: str,
    *,
    on_top_of: str | None = None,
    snap_to_floor: float | bool | None = None,
    relative_to: str | None = None,
    align: list[str] | str | None = None,
    offset: list[float] | tuple[float, float, float] | None = None,
    gap: float = 0.0,
    face_target: list[float] | tuple[float, float, float] | str | None = None,
) -> dict[str, Any]:
    """Place an object relationally: on_top_of, snapped to a floor Z, or aligned/offset to a reference."""
    import bpy
    from mathutils import Vector

    obj = _require_object(name)
    bpy.context.view_layer.update()
    ob = _world_bbox(obj)

    ref_name = on_top_of or relative_to
    dx = dy = dz = 0.0
    if ref_name is not None:
        ref_objs = _resolve_objects(ref_name)
        rb = _group_bbox(ref_objs)

        align_tokens: list[str] = []
        if isinstance(align, str):
            align_tokens = [t.strip().lower() for t in align.split(",") if t.strip()]
        elif isinstance(align, list):
            align_tokens = [str(t).strip().lower() for t in align if str(t).strip()]
        elif on_top_of is not None:
            align_tokens = ["center"]

        # Default X/Y positioning relative to ref_box based on align tokens.
        for tok in align_tokens:
            if tok == "center":
                dx = rb["center"][0] - ob["center"][0]
                dy = rb["center"][1] - ob["center"][1]
            elif tok == "center_x":
                dx = rb["center"][0] - ob["center"][0]
            elif tok == "center_y":
                dy = rb["center"][1] - ob["center"][1]
            elif tok in ("left", "-x"):
                dx = rb["min"][0] - ob["min"][0]
            elif tok in ("right", "+x"):
                dx = rb["max"][0] - ob["max"][0]
            elif tok in ("outside_left", "left_of"):
                dx = (rb["min"][0] - float(gap)) - ob["max"][0]
            elif tok in ("outside_right", "right_of"):
                dx = (rb["max"][0] + float(gap)) - ob["min"][0]
            elif tok in ("front", "-y"):
                dy = rb["min"][1] - ob["min"][1]
            elif tok in ("back", "+y"):
                dy = rb["max"][1] - ob["max"][1]
            elif tok in ("in_front_of", "outside_front"):
                dy = (rb["min"][1] - float(gap)) - ob["max"][1]
            elif tok in ("behind", "outside_back"):
                dy = (rb["max"][1] + float(gap)) - ob["min"][1]
            else:
                raise CheckError(
                    "INVALID_ALIGN",
                    f"Unsupported align token '{tok}' (use center, center_x, center_y, left, right, "
                    "front, back, left_of, right_of, in_front_of, behind)",
                    "blocked",
                )

        if on_top_of is not None:
            dz = (rb["top_z"] + float(gap)) - ob["bottom_z"]
        elif relative_to is not None and not align_tokens:
            dx = rb["center"][0] - ob["center"][0]
            dy = rb["center"][1] - ob["center"][1]
            dz = rb["center"][2] - ob["center"][2]

    if snap_to_floor is not None and snap_to_floor is not False:
        floor_z = 0.0 if snap_to_floor is True else float(snap_to_floor)
        dz = floor_z - ob["bottom_z"]

    if offset is not None:
        ox, oy, oz = _vec3(offset, "offset")
        dx += ox
        dy += oy
        dz += oz

    obj.location = obj.location + Vector((dx, dy, dz))

    if face_target is not None:
        bpy.context.view_layer.update()
        if obj.type in ("CAMERA", "LIGHT"):
            aim_object(obj.name, face_target, track_axis="-Z", up_axis="Y")
        else:
            # Rotate horizontally around Z so local -Y faces the target.
            tgt_pos = (
                _require_object(face_target).matrix_world.translation
                if isinstance(face_target, str)
                else Vector(_vec3(face_target, "face_target"))
            )
            delta = tgt_pos - obj.matrix_world.translation
            if delta.xy.length > 1e-6:
                yaw = math.atan2(delta.x, -delta.y)
                obj.rotation_euler = (obj.rotation_euler[0], obj.rotation_euler[1], yaw)

    bpy.context.view_layer.update()
    final_box = _world_bbox(obj)
    return {
        "name": obj.name,
        "location": [round(float(v), 5) for v in obj.location],
        "bounds": final_box,
    }


def spatial_clash(
    group_a: list[str] | str | None = None,
    group_b: list[str] | str | None = None,
    *,
    tolerance: float = 1e-4,
    ignore_parents: bool = True,
) -> dict[str, Any]:
    """Detect exact mesh-to-mesh overlaps/intersections using evaluated BVHTrees."""
    import bpy

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    objs_a = _resolve_objects(group_a, mesh_only=True)
    if not objs_a:
        raise CheckError("EMPTY_SELECTION", "group_a resolved to no mesh objects", "blocked")

    if group_b is None:
        pairs = [(objs_a[i], objs_a[j]) for i in range(len(objs_a)) for j in range(i + 1, len(objs_a))]
    else:
        objs_b = _resolve_objects(group_b, mesh_only=True)
        if not objs_b:
            raise CheckError("EMPTY_SELECTION", "group_b resolved to no mesh objects", "blocked")
        pairs = [(a, b) for a in objs_a for b in objs_b if a != b]

    boxes: dict[int, dict[str, Any]] = {}
    bvhs: dict[int, Any] = {}

    def _box(o: Any) -> dict[str, Any]:
        if id(o) not in boxes:
            boxes[id(o)] = _world_bbox(o)
        return boxes[id(o)]

    def _bvh(o: Any) -> Any:
        if id(o) not in bvhs:
            bvhs[id(o)] = _eval_bvh(o, depsgraph)
        return bvhs[id(o)]

    clashes = []
    checked = 0
    for a, b in pairs:
        if ignore_parents and (a.parent == b or b.parent == a):
            continue
        checked += 1
        if not _aabb_overlap(_box(a), _box(b), margin=-float(tolerance)):
            continue
        overlap = _bvh(a).overlap(_bvh(b))
        if overlap:
            clashes.append(
                {
                    "object_a": a.name,
                    "object_b": b.name,
                    "overlapping_face_pairs": len(overlap),
                }
            )

    return {
        "verdict": "PASS" if not clashes else "FAIL",
        "checked_pairs": checked,
        "clash_count": len(clashes),
        "clashes": clashes,
    }


def spatial_clearance(object_a: str, object_b: str) -> dict[str, Any]:
    """Measure exact surface-to-surface distance, overlap and vertical gap between two mesh objects."""
    import bpy

    a = _require_object(object_a)
    b = _require_object(object_b)
    if a.type != "MESH" or b.type != "MESH":
        raise CheckError("NOT_A_MESH", "spatial.clearance requires two MESH objects", "blocked")

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    box_a = _world_bbox(a)
    box_b = _world_bbox(b)
    bvh_a = _eval_bvh(a, depsgraph)
    bvh_b = _eval_bvh(b, depsgraph)

    overlap = bvh_a.overlap(bvh_b)
    if overlap:
        min_dist = 0.0
    else:
        verts_a = _eval_world_verts(a, depsgraph)
        verts_b = _eval_world_verts(b, depsgraph)
        min_dist = float("inf")
        for p in verts_a:
            _, _, _, d = bvh_b.find_nearest(p)
            if d is not None and d < min_dist:
                min_dist = float(d)
        for p in verts_b:
            _, _, _, d = bvh_a.find_nearest(p)
            if d is not None and d < min_dist:
                min_dist = float(d)
        if not math.isfinite(min_dist):
            min_dist = 0.0

    center_delta = [round(box_a["center"][i] - box_b["center"][i], 5) for i in range(3)]
    return {
        "object_a": a.name,
        "object_b": b.name,
        "intersecting": bool(overlap),
        "overlapping_face_pairs": len(overlap),
        "min_distance": round(min_dist, 5),
        "vertical_gap_a_above_b": round(box_a["bottom_z"] - box_b["top_z"], 5),
        "center_delta": center_delta,
    }


def spatial_visibility(
    objects: list[str] | str | None = None,
    *,
    camera: str | None = None,
    check_occlusion: bool = True,
) -> dict[str, Any]:
    """Check whether objects are inside a camera's frustum, their screen coverage, and ray-cast occlusion."""
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    sc = bpy.context.scene
    cam = _resolve_camera(camera)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cam_pos = cam.matrix_world.translation.copy()

    targets = _resolve_objects(objects, mesh_only=True)
    if not targets:
        raise CheckError("EMPTY_SELECTION", "No mesh objects found to check visibility", "blocked")

    items = []
    for obj in targets:
        if obj.hide_render:
            items.append({"name": obj.name, "visible": False, "in_frame": False, "reason": "hide_render"})
            continue
        corners = (
            [obj.matrix_world @ Vector(c) for c in obj.bound_box]
            if obj.bound_box
            else [obj.matrix_world.translation.copy()]
        )
        center = sum(corners, Vector((0.0, 0.0, 0.0))) / len(corners)
        samples = [center, *corners]

        ndc = [world_to_camera_view(sc, cam, p) for p in samples]
        in_pts = [(p, c) for p, c in zip(samples, ndc) if c.z > 0.0 and 0.0 <= c.x <= 1.0 and 0.0 <= c.y <= 1.0]
        in_frame = len(in_pts) > 0
        fully_in_frame = len(in_pts) == len(samples)

        front_pts = [c for c in ndc if c.z > 0.0]
        if front_pts:
            u0 = max(0.0, min(1.0, min(c.x for c in front_pts)))
            u1 = max(0.0, min(1.0, max(c.x for c in front_pts)))
            v0 = max(0.0, min(1.0, min(c.y for c in front_pts)))
            v1 = max(0.0, min(1.0, max(c.y for c in front_pts)))
            coverage = round(max(0.0, u1 - u0) * max(0.0, v1 - v0), 4)
            screen_bbox = [round(u0, 4), round(v0, 4), round(u1, 4), round(v1, 4)]
        else:
            coverage = 0.0
            screen_bbox = None

        occluded = False
        blockers: set[str] = set()
        unblocked = 0
        if check_occlusion and in_pts:
            for world_p, _ in in_pts:
                vec = world_p - cam_pos
                dist = vec.length
                if dist < 1e-5:
                    unblocked += 1
                    continue
                hit, _loc, _norm, _idx, hit_obj, _mat = sc.ray_cast(
                    depsgraph, cam_pos, vec / dist, distance=dist + 1e-3
                )
                if not hit or hit_obj == obj or (hit_obj is not None and hit_obj.parent == obj):
                    unblocked += 1
                elif hit_obj is not None:
                    blockers.add(hit_obj.name)
            occluded = unblocked == 0
        visible = in_frame and (not occluded)

        items.append(
            {
                "name": obj.name,
                "visible": visible,
                "in_frame": in_frame,
                "fully_in_frame": fully_in_frame,
                "occluded": occluded,
                "unblocked_samples": unblocked if check_occlusion else len(in_pts),
                "total_in_frame_samples": len(in_pts),
                "blockers": sorted(blockers),
                "screen_bbox": screen_bbox,
                "frame_coverage": coverage,
            }
        )

    return {
        "camera": cam.name,
        "visible_count": sum(1 for i in items if i["visible"]),
        "total": len(items),
        "objects": items,
    }
