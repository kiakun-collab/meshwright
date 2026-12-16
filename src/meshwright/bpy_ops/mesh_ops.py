# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x headless-safe BMesh modeling, topology, join, conversion and UV projection helpers."""

from __future__ import annotations

import math
from typing import Any

from meshwright.bpy_ops.objects import _require_object, _vec3
from meshwright.errors import CheckError


def _require_mesh(name: str):
    obj = _require_object(name)
    if obj.type != "MESH":
        raise CheckError("NOT_A_MESH", f"Object is not a mesh: {name}", "blocked")
    return obj


def edit_mesh(
    name: str,
    action: str,
    *,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a headless-safe BMesh modeling operation and report before/after topology counts."""
    import bmesh
    from mathutils import Matrix, Vector

    obj = _require_mesh(name)
    kw = dict(params or {})
    mesh = obj.data
    before = {"verts": len(mesh.vertices), "edges": len(mesh.edges), "faces": len(mesh.polygons)}

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        act = action.lower()

        if act == "subdivide":
            bmesh.ops.subdivide_edges(
                bm,
                edges=list(bm.edges),
                cuts=int(kw.get("cuts", 1)),
                use_grid_fill=bool(kw.get("use_grid_fill", True)),
                smooth=float(kw.get("smooth", 0.0)),
            )
        elif act == "bevel":
            geom = list(bm.edges) if kw.get("affect", "EDGES").upper() == "EDGES" else list(bm.verts)
            bmesh.ops.bevel(
                bm,
                geom=geom,
                offset=float(kw.get("offset", 0.05)),
                segments=int(kw.get("segments", 2)),
                profile=float(kw.get("profile", 0.5)),
                affect=str(kw.get("affect", "EDGES")).upper(),
                clamp_overlap=bool(kw.get("clamp_overlap", True)),
            )
        elif act == "extrude_faces":
            res = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
            verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
            delta = Vector(_vec3(kw.get("offset", (0.0, 0.0, 0.2)), "offset"))
            bmesh.ops.translate(bm, verts=verts, vec=delta)
        elif act == "inset_faces":
            bmesh.ops.inset_individual(
                bm,
                faces=list(bm.faces),
                thickness=float(kw.get("thickness", 0.05)),
                depth=float(kw.get("depth", 0.0)),
            )
        elif act == "merge_by_distance":
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=float(kw.get("distance", 0.001)))
        elif act == "triangulate":
            bmesh.ops.triangulate(bm, faces=list(bm.faces))
        elif act == "tris_to_quads":
            bmesh.ops.join_triangles(
                bm,
                faces=list(bm.faces),
                angle_face_threshold=math.radians(float(kw.get("max_angle_deg", 40.0))),
                angle_shape_threshold=math.radians(float(kw.get("max_shape_deg", 40.0))),
            )
        elif act == "poke":
            bmesh.ops.poke(bm, faces=list(bm.faces), offset=float(kw.get("offset", 0.0)))
        elif act == "flip_normals":
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        elif act == "recalc_normals":
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        elif act == "fill_holes":
            bmesh.ops.holes_fill(bm, edges=list(bm.edges), sides=int(kw.get("sides", 0)))
        elif act == "smooth_vertices":
            for _ in range(int(kw.get("iterations", 1))):
                bmesh.ops.smooth_vert(
                    bm,
                    verts=list(bm.verts),
                    factor=float(kw.get("factor", 0.5)),
                    use_axis_x=True,
                    use_axis_y=True,
                    use_axis_z=True,
                )
        elif act == "scale_mesh":
            s = kw.get("scale", (1.0, 1.0, 1.0))
            sv = (float(s), float(s), float(s)) if isinstance(s, (int, float)) else _vec3(s, "scale")
            bmesh.ops.scale(bm, vec=Vector(sv), verts=list(bm.verts))
        elif act == "translate_mesh":
            tv = Vector(_vec3(kw.get("offset", (0.0, 0.0, 0.0)), "offset"))
            bmesh.ops.translate(bm, vec=tv, verts=list(bm.verts))
        elif act == "transform_mesh":
            rot = kw.get("rotation_deg", (0.0, 0.0, 0.0))
            rx, ry, rz = (math.radians(a) for a in _vec3(rot, "rotation_deg"))
            mat = Matrix.Rotation(rz, 4, "Z") @ Matrix.Rotation(ry, 4, "Y") @ Matrix.Rotation(rx, 4, "X")
            bmesh.ops.transform(bm, matrix=mat, verts=list(bm.verts))
        else:
            raise CheckError(
                "INVALID_MESH_OP",
                f"Unsupported mesh action '{action}'. Supported: subdivide, bevel, extrude_faces, inset_faces, "
                "merge_by_distance, triangulate, tris_to_quads, poke, flip_normals, recalc_normals, "
                "fill_holes, smooth_vertices, scale_mesh, translate_mesh, transform_mesh",
                "blocked",
            )

        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()

    after = {"verts": len(mesh.vertices), "edges": len(mesh.edges), "faces": len(mesh.polygons)}
    return {"name": obj.name, "action": action, "before": before, "after": after}


def join_meshes(names: list[str], *, target: str | None = None) -> dict[str, Any]:
    """Join multiple mesh objects into one."""
    import bpy

    if len(names) < 2:
        raise CheckError("INVALID_SELECTION", "join_meshes requires at least 2 mesh names", "blocked")
    objs = [_require_mesh(n) for n in names]
    active = _require_mesh(target) if target else objs[0]
    if active not in objs:
        objs.insert(0, active)
    with bpy.context.temp_override(
        active_object=active,
        object=active,
        selected_objects=objs,
        selected_editable_objects=objs,
    ):
        bpy.ops.object.join()
    return {
        "name": active.name,
        "verts": len(active.data.vertices),
        "faces": len(active.data.polygons),
    }


def convert_to_mesh(name: str) -> dict[str, Any]:
    """Convert a CURVE, FONT (text), SURFACE or META object into a MESH."""
    import bpy

    obj = _require_object(name)
    if obj.type == "MESH":
        return {"name": obj.name, "type": "MESH", "verts": len(obj.data.vertices)}
    with bpy.context.temp_override(
        active_object=obj,
        object=obj,
        selected_objects=[obj],
        selected_editable_objects=[obj],
    ):
        bpy.ops.object.convert(target="MESH")
    if obj.type != "MESH":
        raise CheckError("CONVERT_FAILED", f"Failed to convert {name} to MESH", "error")
    return {"name": obj.name, "type": obj.type, "verts": len(obj.data.vertices), "faces": len(obj.data.polygons)}


def _headless_mesh_edit_context(obj: Any):
    """Select only ``obj`` as active in view_layer and return an override dict (with VIEW_3D if present)."""
    import bpy

    vl = bpy.context.view_layer
    for o in vl.objects:
        o.select_set(o == obj)
    vl.objects.active = obj
    override: dict[str, Any] = {
        "active_object": obj,
        "object": obj,
        "selected_objects": [obj],
        "selected_editable_objects": [obj],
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


def uv_project(
    name: str,
    *,
    method: str = "smart",
    angle_limit_deg: float = 66.0,
    island_margin: float = 0.02,
    cube_size: float = 1.0,
) -> dict[str, Any]:
    """Generate UVs for a mesh object (smart, cube, cylinder, sphere, or unwrap)."""
    import bpy

    obj = _require_mesh(name)
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")

    m = method.lower()
    override = _headless_mesh_edit_context(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        with bpy.context.temp_override(**override):
            if m == "smart":
                bpy.ops.uv.smart_project(
                    angle_limit=math.radians(float(angle_limit_deg)),
                    island_margin=float(island_margin),
                )
            elif m == "cube":
                bpy.ops.uv.cube_project(cube_size=float(cube_size))
            elif m == "cylinder":
                bpy.ops.uv.cylinder_project()
            elif m == "sphere":
                bpy.ops.uv.sphere_project()
            elif m == "unwrap":
                bpy.ops.uv.unwrap(margin=float(island_margin))
            else:
                raise CheckError("INVALID_UV_METHOD", f"Unsupported UV method: {method}", "blocked")
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    return {"name": obj.name, "method": m, "uv_layers": [u.name for u in obj.data.uv_layers]}


def separate_loose(name: str) -> dict[str, Any]:
    """Separate disconnected mesh islands into individual objects."""
    import bpy

    obj = _require_mesh(name)
    before = set(bpy.data.objects.keys())
    _headless_mesh_edit_context(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.separate(type="LOOSE")
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    created = sorted(set(bpy.data.objects.keys()) - before)
    return {"source": obj.name, "parts": [obj.name, *created]}
