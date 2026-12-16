# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x object creation, transform, aim, hierarchy, visibility and shading helpers."""

from __future__ import annotations

import math
from typing import Any

from meshwright.errors import CheckError


def _require_object(name: str):
    import bpy

    obj = bpy.data.objects.get(name)
    if obj is None:
        raise CheckError("OBJECT_NOT_FOUND", f"Object not found: {name}", "blocked")
    return obj


def _link_to_collection(obj: Any, collection_name: str | None) -> None:
    import bpy

    if collection_name is None:
        return
    col = bpy.data.collections.get(collection_name)
    if col is None:
        col = bpy.data.collections.new(collection_name)
        bpy.context.scene.collection.children.link(col)
    for old in list(obj.users_collection):
        old.objects.unlink(obj)
    col.objects.link(obj)


def _select_objects(objs: list[Any], active: Any = None) -> dict[str, Any]:
    """Select exactly ``objs`` and set ``view_layer.objects.active`` for headless Blender ops."""
    import bpy

    vl = bpy.context.view_layer
    wanted = set(objs)
    for o in vl.objects:
        o.select_set(o in wanted)
    act = active if active is not None else (objs[0] if objs else None)
    vl.objects.active = act
    override: dict[str, Any] = {
        "active_object": act,
        "object": act,
        "selected_objects": list(objs),
        "selected_editable_objects": list(objs),
    }
    screen = getattr(bpy.context, "screen", None)
    if screen is not None:
        area = next((a for a in screen.areas if a.type == "VIEW_3D"), None)
        if area is not None:
            override["area"] = area
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if region is not None:
                override["region"] = region
    return override


def _vec3(val: Any, label: str) -> tuple[float, float, float]:
    if isinstance(val, (str, bytes)) or not hasattr(val, "__len__") or len(val) != 3:
        raise CheckError("INVALID_VECTOR", f"{label} must be a 3-element list [x, y, z]", "blocked")
    return (float(val[0]), float(val[1]), float(val[2]))


def create_object(
    kind: str,
    *,
    name: str | None = None,
    location: list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_deg: list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: list[float] | tuple[float, float, float] | float = (1.0, 1.0, 1.0),
    collection: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a primitive mesh, empty, text or curve object and verify it exists."""
    import bpy

    loc = _vec3(location, "location")
    rot_rad = tuple(math.radians(a) for a in _vec3(rotation_deg, "rotation_deg"))
    scl = (float(scale), float(scale), float(scale)) if isinstance(scale, (int, float)) else _vec3(scale, "scale")
    kw = dict(params or {})
    k = kind.lower()

    if k == "cube":
        bpy.ops.mesh.primitive_cube_add(size=float(kw.get("size", 2.0)), location=loc, rotation=rot_rad)
    elif k in ("sphere", "uv_sphere"):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=int(kw.get("segments", 32)),
            ring_count=int(kw.get("ring_count", 16)),
            radius=float(kw.get("radius", 1.0)),
            location=loc,
            rotation=rot_rad,
        )
    elif k == "ico_sphere":
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=int(kw.get("subdivisions", 2)),
            radius=float(kw.get("radius", 1.0)),
            location=loc,
            rotation=rot_rad,
        )
    elif k == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=int(kw.get("vertices", 32)),
            radius=float(kw.get("radius", 1.0)),
            depth=float(kw.get("depth", 2.0)),
            location=loc,
            rotation=rot_rad,
        )
    elif k == "cone":
        bpy.ops.mesh.primitive_cone_add(
            vertices=int(kw.get("vertices", 32)),
            radius1=float(kw.get("radius1", 1.0)),
            radius2=float(kw.get("radius2", 0.0)),
            depth=float(kw.get("depth", 2.0)),
            location=loc,
            rotation=rot_rad,
        )
    elif k == "torus":
        bpy.ops.mesh.primitive_torus_add(
            major_segments=int(kw.get("major_segments", 48)),
            minor_segments=int(kw.get("minor_segments", 12)),
            major_radius=float(kw.get("major_radius", 1.0)),
            minor_radius=float(kw.get("minor_radius", 0.25)),
            location=loc,
            rotation=rot_rad,
        )
    elif k == "plane":
        bpy.ops.mesh.primitive_plane_add(size=float(kw.get("size", 2.0)), location=loc, rotation=rot_rad)
    elif k == "grid":
        bpy.ops.mesh.primitive_grid_add(
            x_subdivisions=int(kw.get("x_subdivisions", 10)),
            y_subdivisions=int(kw.get("y_subdivisions", 10)),
            size=float(kw.get("size", 2.0)),
            location=loc,
            rotation=rot_rad,
        )
    elif k == "circle":
        bpy.ops.mesh.primitive_circle_add(
            vertices=int(kw.get("vertices", 32)),
            radius=float(kw.get("radius", 1.0)),
            fill_type=str(kw.get("fill_type", "NOTHING")),
            location=loc,
            rotation=rot_rad,
        )
    elif k == "monkey":
        bpy.ops.mesh.primitive_monkey_add(size=float(kw.get("size", 2.0)), location=loc, rotation=rot_rad)
    elif k == "empty":
        bpy.ops.object.empty_add(
            type=str(kw.get("display_type", "PLAIN_AXES")).upper(),
            radius=float(kw.get("radius", 1.0)),
            location=loc,
            rotation=rot_rad,
        )
    elif k == "text":
        bpy.ops.object.text_add(location=loc, rotation=rot_rad)
        txt = bpy.context.active_object
        if "body" in kw:
            txt.data.body = str(kw["body"])
        if "extrude" in kw:
            txt.data.extrude = float(kw["extrude"])
        if "bevel_depth" in kw:
            txt.data.bevel_depth = float(kw["bevel_depth"])
        if "align_x" in kw:
            txt.data.align_x = str(kw["align_x"]).upper()
    elif k == "curve_bezier":
        if "points" in kw:
            pts = kw["points"]
            if not isinstance(pts, (list, tuple)) or len(pts) < 2:
                raise CheckError("INVALID_CURVE_POINTS", "points must contain at least 2 coordinates", "blocked")
            cd = bpy.data.curves.new(name or "BezierCurve", type="CURVE")
            cd.dimensions = "3D"
            sp = cd.splines.new("BEZIER")
            if len(pts) > 1:
                sp.bezier_points.add(len(pts) - 1)
            for idx, pt in enumerate(pts):
                bp = sp.bezier_points[idx]
                bp.co = _vec3(pt, f"points[{idx}]")
                bp.handle_left_type = "AUTO"
                bp.handle_right_type = "AUTO"
            cur = bpy.data.objects.new(name or "BezierCurve", cd)
            cur.location = loc
            cur.rotation_euler = rot_rad
            bpy.context.scene.collection.objects.link(cur)
            bpy.context.view_layer.objects.active = cur
        else:
            bpy.ops.curve.primitive_bezier_curve_add(location=loc, rotation=rot_rad)
            cur = bpy.context.active_object
        if "bevel_depth" in kw:
            cur.data.bevel_depth = float(kw["bevel_depth"])
    elif k == "curve_path":
        if "points" in kw:
            pts = kw["points"]
            if not isinstance(pts, (list, tuple)) or len(pts) < 2:
                raise CheckError("INVALID_CURVE_POINTS", "points must contain at least 2 coordinates", "blocked")
            cd = bpy.data.curves.new(name or "NurbsPath", type="CURVE")
            cd.dimensions = "3D"
            sp = cd.splines.new("NURBS")
            if len(pts) > 1:
                sp.points.add(len(pts) - 1)
            for idx, pt in enumerate(pts):
                x, y, z = _vec3(pt, f"points[{idx}]")
                sp.points[idx].co = (x, y, z, 1.0)
            sp.use_endpoint_u = True
            sp.order_u = min(4, len(pts))
            cur = bpy.data.objects.new(name or "NurbsPath", cd)
            cur.location = loc
            cur.rotation_euler = rot_rad
            bpy.context.scene.collection.objects.link(cur)
            bpy.context.view_layer.objects.active = cur
        else:
            bpy.ops.curve.primitive_nurbs_path_add(location=loc, rotation=rot_rad)
            cur = bpy.context.active_object
        if "bevel_depth" in kw:
            cur.data.bevel_depth = float(kw["bevel_depth"])
    else:
        raise CheckError(
            "INVALID_OBJECT_KIND",
            f"Unsupported kind '{kind}'. Supported: cube, sphere, ico_sphere, cylinder, cone, torus, "
            "plane, grid, circle, monkey, empty, text, curve_bezier, curve_path",
            "blocked",
        )

    obj = bpy.context.active_object
    if obj is None:
        raise CheckError("CREATE_FAILED", f"Failed to create object of kind '{kind}'", "error")
    if name:
        obj.name = name
    obj.scale = scl
    _link_to_collection(obj, collection)
    return {
        "name": obj.name,
        "type": obj.type,
        "location": [round(float(v), 5) for v in obj.location],
        "rotation_deg": [round(math.degrees(float(v)), 3) for v in obj.rotation_euler],
        "scale": [round(float(v), 5) for v in obj.scale],
    }


def transform_object(
    name: str,
    *,
    location: list[float] | tuple[float, float, float] | None = None,
    rotation_deg: list[float] | tuple[float, float, float] | None = None,
    rotation_euler: list[float] | tuple[float, float, float] | None = None,
    rotation_quat: list[float] | tuple[float, float, float, float] | None = None,
    scale: list[float] | tuple[float, float, float] | float | None = None,
    mode: str = "set",
) -> dict[str, Any]:
    """Set or offset an object's location, rotation and scale, then read back."""
    from mathutils import Euler, Quaternion, Vector

    obj = _require_object(name)
    if mode not in ("set", "delta"):
        raise CheckError("INVALID_MODE", "mode must be 'set' or 'delta'", "blocked")

    if location is not None:
        v = Vector(_vec3(location, "location"))
        obj.location = v if mode == "set" else obj.location + v

    if rotation_quat is not None:
        if len(rotation_quat) != 4:
            raise CheckError("INVALID_QUATERNION", "rotation_quat must be [w, x, y, z]", "blocked")
        q = Quaternion(tuple(float(x) for x in rotation_quat)).normalized()
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = q if mode == "set" else (q @ obj.rotation_quaternion).normalized()
    elif rotation_deg is not None or rotation_euler is not None:
        rad = (
            tuple(math.radians(a) for a in _vec3(rotation_deg, "rotation_deg"))
            if rotation_deg is not None
            else _vec3(rotation_euler, "rotation_euler")
        )
        if obj.rotation_mode == "QUATERNION":
            q = Euler(rad, "XYZ").to_quaternion()
            obj.rotation_quaternion = q if mode == "set" else (q @ obj.rotation_quaternion).normalized()
        else:
            if mode == "set":
                obj.rotation_euler = Euler(rad, obj.rotation_mode)
            else:
                obj.rotation_euler = Euler(
                    (obj.rotation_euler[0] + rad[0], obj.rotation_euler[1] + rad[1], obj.rotation_euler[2] + rad[2]),
                    obj.rotation_mode,
                )

    if scale is not None:
        s = (float(scale), float(scale), float(scale)) if isinstance(scale, (int, float)) else _vec3(scale, "scale")
        if mode == "set":
            obj.scale = s
        else:
            obj.scale = (obj.scale[0] * s[0], obj.scale[1] * s[1], obj.scale[2] * s[2])

    return {
        "name": obj.name,
        "location": [round(float(v), 5) for v in obj.location],
        "rotation_deg": [round(math.degrees(float(v)), 3) for v in obj.rotation_euler],
        "scale": [round(float(v), 5) for v in obj.scale],
    }


def aim_object(
    name: str,
    target: list[float] | tuple[float, float, float] | str,
    *,
    track_axis: str = "-Z",
    up_axis: str = "Y",
) -> dict[str, Any]:
    """Point an object (camera, light or mesh) directly at a world coordinate or another object."""
    import bpy
    from mathutils import Vector

    bpy.context.view_layer.update()
    obj = _require_object(name)
    if isinstance(target, str):
        tgt_obj = _require_object(target)
        tgt_pos = tgt_obj.matrix_world.translation.copy()
    else:
        tgt_pos = Vector(_vec3(target, "target"))

    direction = tgt_pos - obj.matrix_world.translation
    if direction.length < 1e-6:
        raise CheckError("DEGENERATE_AIM", f"{name} is already at target position {list(tgt_pos)}", "blocked")
    quat = direction.to_track_quat(track_axis, up_axis)
    if obj.rotation_mode == "QUATERNION":
        obj.rotation_quaternion = quat
    else:
        obj.rotation_euler = quat.to_euler(obj.rotation_mode)
    bpy.context.view_layer.update()
    return {
        "name": obj.name,
        "target": [round(float(v), 5) for v in tgt_pos],
        "rotation_deg": [round(math.degrees(float(v)), 3) for v in obj.rotation_euler],
    }


def parent_object(child: str, parent: str, *, keep_transform: bool = True) -> dict[str, Any]:
    """Set an object's parent."""
    import bpy

    c = _require_object(child)
    p = _require_object(parent)
    if c == p:
        raise CheckError("SELF_PARENT", f"Cannot parent {child} to itself", "blocked")
    bpy.context.view_layer.update()
    world_mat = c.matrix_world.copy()
    c.parent = p
    if keep_transform:
        c.matrix_parent_inverse = p.matrix_world.inverted()
        c.matrix_world = world_mat
    bpy.context.view_layer.update()
    return {"child": c.name, "parent": p.name}


def unparent_object(child: str, *, keep_transform: bool = True) -> dict[str, Any]:
    """Clear an object's parent."""
    import bpy

    c = _require_object(child)
    bpy.context.view_layer.update()
    world_mat = c.matrix_world.copy()
    c.parent = None
    if keep_transform:
        c.matrix_world = world_mat
    bpy.context.view_layer.update()
    return {"child": c.name, "parent": None}


def duplicate_object(
    name: str,
    *,
    new_name: str | None = None,
    linked: bool = False,
    location: list[float] | tuple[float, float, float] | None = None,
    collection: str | None = None,
) -> dict[str, Any]:
    """Duplicate an object (deep or linked data copy)."""
    src = _require_object(name)
    dup = src.copy()
    if not linked and src.data is not None:
        dup.data = src.data.copy()
    if new_name:
        dup.name = new_name
    for col in src.users_collection:
        col.objects.link(dup)
    if collection is not None:
        _link_to_collection(dup, collection)
    if location is not None:
        dup.location = _vec3(location, "location")
    return {"source": src.name, "name": dup.name, "linked": bool(linked)}


def delete_objects(names: list[str] | str) -> dict[str, Any]:
    """Delete one or more objects from the blend file."""
    import bpy

    targets = [names] if isinstance(names, str) else list(names)
    removed = []
    for n in targets:
        obj = _require_object(n)
        bpy.data.objects.remove(obj, do_unlink=True)
        removed.append(n)
    return {"deleted": removed}


def rename_object(name: str, new_name: str) -> dict[str, Any]:
    """Rename an object."""
    obj = _require_object(name)
    obj.name = new_name
    return {"old_name": name, "name": obj.name}


def set_visibility(
    name: str,
    *,
    viewport: bool | None = None,
    render: bool | None = None,
) -> dict[str, Any]:
    """Control viewport and render visibility of an object."""
    obj = _require_object(name)
    if viewport is not None:
        obj.hide_viewport = not bool(viewport)
        obj.hide_set(not bool(viewport))
    if render is not None:
        obj.hide_render = not bool(render)
    return {"name": obj.name, "viewport": not obj.hide_viewport, "render": not obj.hide_render}


def apply_transform(
    name: str,
    *,
    location: bool = False,
    rotation: bool = True,
    scale: bool = True,
) -> dict[str, Any]:
    """Apply object transforms using Blender 5.x temp_override."""
    import bpy

    obj = _require_object(name)
    with bpy.context.temp_override(
        active_object=obj, object=obj, selected_objects=[obj], selected_editable_objects=[obj]
    ):
        bpy.ops.object.transform_apply(location=bool(location), rotation=bool(rotation), scale=bool(scale))
    return {
        "name": obj.name,
        "location": [round(float(v), 5) for v in obj.location],
        "rotation_deg": [round(math.degrees(float(v)), 3) for v in obj.rotation_euler],
        "scale": [round(float(v), 5) for v in obj.scale],
    }


def set_origin(
    name: str,
    *,
    origin_type: str = "ORIGIN_GEOMETRY",
    center: str = "MEDIAN",
) -> dict[str, Any]:
    """Set object origin (ORIGIN_GEOMETRY, ORIGIN_CENTER_OF_MASS, ORIGIN_CENTER_OF_VOLUME, ORIGIN_CURSOR)."""
    import bpy

    obj = _require_object(name)
    with bpy.context.temp_override(
        active_object=obj, object=obj, selected_objects=[obj], selected_editable_objects=[obj]
    ):
        bpy.ops.object.origin_set(type=origin_type.upper(), center=center.upper())
    return {"name": obj.name, "location": [round(float(v), 5) for v in obj.location]}


def set_shading(name: str, *, smooth: bool = True) -> dict[str, Any]:
    """Set smooth or flat polygon shading on a mesh object."""
    obj = _require_object(name)
    if obj.type != "MESH":
        raise CheckError("NOT_A_MESH", f"Object is not a mesh: {name}", "blocked")
    val = bool(smooth)
    for poly in obj.data.polygons:
        poly.use_smooth = val
    return {"name": obj.name, "smooth": val, "polygons": len(obj.data.polygons)}
