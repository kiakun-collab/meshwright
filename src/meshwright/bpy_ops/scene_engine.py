# SPDX-License-Identifier: GPL-3.0-or-later
"""Declarative Blender 5.x scene verb registry and single-session pipeline runner.

Powers ``mw scene apply`` and every ``mw scene <verb>`` CLI command, covering all core
Blender domains except Video Sequence Editor (VSE): scene/collections, objects, BMesh
modeling & UVs, modifiers & Geometry Nodes, cameras & cinematography, lighting & world,
materials & shader graphs, rigging/poses/constraints/keyframes, physics, rendering &
compositor, and multi-format I/O.
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any, Callable

from meshwright.bpy_ops import (
    camera,
    io_formats,
    lighting,
    look,
    materials,
    mesh_ops,
    modifiers,
    normals,
    objects,
    physics,
    presets,
    rendering,
    rig_anim,
    scene_ops,
    spatial,
)
from meshwright.bpy_ops.script_skeleton import TimingRecorder, run_guarded
from meshwright.errors import CheckError


def _normals_clear(object_name: str) -> dict[str, Any]:
    obj = objects._require_object(object_name)
    cleared = normals.clear_custom_normals(obj)
    return {"object": obj.name, "cleared": bool(cleared)}


def _normals_recalc(object_name: str, *, inside: bool = False) -> dict[str, Any]:
    obj = objects._require_object(object_name)
    res = normals.recalculate_normals(obj, inside=inside)
    return {"object": obj.name, **res}


# verb_name -> (category, function, one-line summary)
VERBS: dict[str, tuple[str, Callable[..., Any], str]] = {
    # Scene, collections, timeline, markers, library append
    "scene.new": ("scene", scene_ops.scene_new, "Reset to an empty factory scene"),
    "scene.info": (
        "scene",
        scene_ops.scene_info,
        "Inspect objects, cameras, lights, materials, timeline and render settings",
    ),
    "scene.units": ("scene", scene_ops.scene_units, "Configure scene unit system and scale"),
    "scene.timeline": ("scene", scene_ops.scene_timeline, "Set frame_start, frame_end, frame_current, fps, frame_step"),
    "scene.marker": (
        "scene",
        scene_ops.scene_marker,
        "Create/update/remove a timeline marker (optionally bound to a camera)",
    ),
    "scene.append": (
        "scene",
        scene_ops.scene_append,
        "Append or link collections/objects/materials/node_groups from another .blend",
    ),
    "collection.create": ("scene", scene_ops.collection_create, "Create or reuse a collection"),
    "collection.link": ("scene", scene_ops.collection_link, "Move or link an object into a collection"),
    "collection.visibility": (
        "scene",
        scene_ops.collection_visibility,
        "Show/hide a collection in viewport and/or render",
    ),
    # Objects & hierarchy
    "object.create": ("object", objects.create_object, "Create primitive mesh, empty, text or curve"),
    "object.transform": ("object", objects.transform_object, "Set or offset location, rotation and scale"),
    "object.aim": ("object", objects.aim_object, "Point an object/camera/light at a coordinate or target object"),
    "object.parent": ("object", objects.parent_object, "Parent an object to another"),
    "object.unparent": ("object", objects.unparent_object, "Clear an object's parent"),
    "object.duplicate": ("object", objects.duplicate_object, "Duplicate an object (deep or linked)"),
    "object.delete": ("object", objects.delete_objects, "Delete one or more objects"),
    "object.rename": ("object", objects.rename_object, "Rename an object"),
    "object.visibility": ("object", objects.set_visibility, "Show/hide an object in viewport and/or render"),
    "object.apply_transform": ("object", objects.apply_transform, "Apply object location/rotation/scale"),
    "object.origin": ("object", objects.set_origin, "Set object origin (geometry, mass, volume, cursor)"),
    "object.shade": ("object", objects.set_shading, "Set smooth or flat shading on a mesh"),
    # Mesh modeling, topology, normals & UV
    "mesh.edit": (
        "mesh",
        mesh_ops.edit_mesh,
        "BMesh edit: subdivide, bevel, extrude_faces, inset_faces, merge_by_distance, triangulate, ...",
    ),
    "mesh.join": ("mesh", mesh_ops.join_meshes, "Join multiple meshes into one"),
    "mesh.convert": ("mesh", mesh_ops.convert_to_mesh, "Convert curve/text/surface to mesh"),
    "mesh.uv_project": ("mesh", mesh_ops.uv_project, "Generate UVs (smart, cube, cylinder, sphere, unwrap)"),
    "mesh.separate_loose": ("mesh", mesh_ops.separate_loose, "Separate disconnected mesh islands"),
    "mesh.clear_custom_normals": ("mesh", _normals_clear, "Clear custom split normals with read-back check"),
    "mesh.recalc_normals": ("mesh", _normals_recalc, "Recalculate mesh normals with read-back check"),
    # Modifiers & Geometry Nodes
    "modifier.add": (
        "modifier",
        modifiers.add_modifier,
        "Add any Blender modifier (SUBSURF, BEVEL, SOLIDIFY, BOOLEAN, MIRROR, ARRAY, ...)",
    ),
    "modifier.set": ("modifier", modifiers.set_modifier, "Update properties on an existing modifier"),
    "modifier.apply": ("modifier", modifiers.apply_modifier, "Apply a modifier to an object"),
    "modifier.remove": ("modifier", modifiers.remove_modifier, "Remove a modifier"),
    "modifier.geonodes": ("modifier", modifiers.set_geonodes, "Attach/build a Geometry Nodes modifier and set inputs"),
    # Cameras & cinematography
    "camera.create": ("camera", camera.create_camera, "Create a camera with lens/FOV, aim, DOF and activate"),
    "camera.set": ("camera", camera.configure_camera, "Update camera transform, aim, lens/FOV, clipping or DOF"),
    "camera.move": (
        "camera",
        camera.move_camera,
        "Cinematography move: location/delta, dolly/truck/pedestal, pan/tilt/roll, orbit",
    ),
    "camera.activate": ("camera", camera.activate_camera, "Set active scene camera"),
    "camera.frame": ("camera", camera.frame_objects, "Auto-frame one or more objects/collections"),
    # Lighting & world
    "light.create": (
        "lighting",
        lighting.create_light,
        "Create POINT/SUN/SPOT/AREA light (supports Kelvin color temperature)",
    ),
    "light.set": ("lighting", lighting.configure_light, "Modify light position, aim, energy, color/Kelvin or shape"),
    "world.set": (
        "lighting",
        lighting.configure_world,
        "Set world background color, HDRI environment texture and volume fog",
    ),
    # Materials & shader graphs
    "material.create": (
        "material",
        materials.create_material,
        "Create/update Principled BSDF material with optional PBR textures",
    ),
    "material.assign": ("material", materials.assign_material, "Assign a material to an object or slot"),
    "material.nodes": ("material", materials.build_shader_graph, "Build an arbitrary declarative Shader Node graph"),
    # Rigging, poses, constraints & animation
    "armature.create": ("animation", rig_anim.create_armature, "Create an armature and edit-bone hierarchy"),
    "armature.pose": ("animation", rig_anim.pose_bone, "Pose a bone (location, rotation_deg/quat, scale)"),
    "armature.bind": ("animation", rig_anim.bind_armature, "Bind mesh to armature (automatic/envelope/empty weights)"),
    "constraint.add": (
        "animation",
        rig_anim.add_constraint,
        "Add object or pose-bone constraint (TRACK_TO, IK, FOLLOW_PATH, ...)",
    ),
    "constraint.remove": ("animation", rig_anim.remove_constraint, "Remove object or pose-bone constraint"),
    "keyframe.set": (
        "animation",
        rig_anim.set_keyframes,
        "Insert Blender 5.x slotted-action keyframes on object/data/bone",
    ),
    "shape_key.set": ("animation", rig_anim.set_shape_key_value, "Set and optionally keyframe a shape key value"),
    # Physics
    "physics.rigidbody": ("physics", physics.add_rigidbody, "Add ACTIVE/PASSIVE rigid body"),
    "physics.cloth": ("physics", physics.add_cloth, "Add Cloth simulation modifier"),
    "physics.collision": ("physics", physics.add_collision, "Add Collision modifier"),
    "physics.force_field": (
        "physics",
        physics.add_force_field,
        "Create a physics force field (WIND, FORCE, TURBULENCE, ...)",
    ),
    "physics.bake": ("physics", physics.bake_physics, "Evaluate/bake physics across a frame range"),
    # Rendering, baking & compositor
    "render.settings": (
        "render",
        rendering.configure_render,
        "Configure EEVEE/Cycles GPU/Workbench, samples, color management and output format",
    ),
    "render.still": ("render", rendering.render_still, "Render a single frame to PNG/EXR/JPEG"),
    "render.animation": ("render", rendering.render_animation, "Render a frame sequence across a range"),
    "render.multiview": ("render", rendering.render_multiview, "Render stills from multiple (or all) scene cameras"),
    "render.bake": (
        "render",
        rendering.bake_texture,
        "Cycles texture bake (COMBINED, NORMAL, AO, DIFFUSE, ROUGHNESS, ...)",
    ),
    "compositor.set": (
        "render",
        rendering.configure_compositor,
        "Build a Blender 5.x compositor node graph (compositing_node_group)",
    ),
    # Multi-format I/O
    "io.import": ("io", io_formats.import_asset, "Import GLB/glTF, FBX, OBJ, STL, PLY, USD, Alembic or BLEND"),
    "io.export": ("io", io_formats.export_asset, "Export GLB/glTF, FBX, OBJ, STL, PLY, USD, Alembic or BLEND"),
    "io.save_blend": ("io", io_formats.save_blend, "Save .blend (optionally packing external resources)"),
    # Spatial awareness & relational placement
    "spatial.bounds": (
        "spatial",
        spatial.spatial_bounds,
        "World AABB, center, size and bottom/top Z for objects or collections",
    ),
    "spatial.place": (
        "spatial",
        spatial.spatial_place,
        "Relational placement: on_top_of, snap_to_floor, relative_to, align, gap, face_target",
    ),
    "spatial.clash": ("spatial", spatial.spatial_clash, "Exact evaluated BVH mesh-to-mesh overlap/clash check"),
    "spatial.clearance": (
        "spatial",
        spatial.spatial_clearance,
        "Exact surface-to-surface minimum distance and vertical gap between two meshes",
    ),
    "spatial.visibility": (
        "spatial",
        spatial.spatial_visibility,
        "Camera frustum coverage and ray-cast occlusion check for objects",
    ),
    # Fast visual inspection & contact sheets
    "look.at": (
        "look",
        look.look_at,
        "Non-destructive temp-camera still aimed at any object, collection or coordinate",
    ),
    "look.sheet": (
        "look",
        look.look_sheet,
        "Single labeled contact-sheet PNG of scene cameras or multi-angle views around a target",
    ),
    "look.turntable": (
        "look",
        look.look_turntable,
        "360-degree evenly spaced turntable contact-sheet PNG around a target",
    ),
    # In-session transactional checkpoints
    "session.checkpoint": ("session", scene_ops.session_checkpoint, "Save an instant named in-session snapshot"),
    "session.rollback": ("session", scene_ops.session_rollback, "Restore a previously saved named checkpoint"),
    "session.checkpoints": (
        "session",
        scene_ops.session_checkpoints,
        "List active named checkpoints in the current session",
    ),
    # High-level film & studio macros
    "light.rig": (
        "preset",
        presets.light_rig,
        "One-step studio/film lighting rig (three_point, top_chiaroscuro, rim_silhouette, softbox_studio, ...)",
    ),
    "camera.rig": (
        "preset",
        presets.camera_rig,
        "One-step animated camera rig (dolly_shot, orbit_shot, pan_sweep, ots_pair, follow_path)",
    ),
    "material.preset": (
        "preset",
        presets.material_preset,
        "One-step procedural PBR material (concrete, brushed_metal, dark_basalt, frosted_glass, ...)",
    ),
    "object.scatter": (
        "preset",
        presets.object_scatter,
        "Array or scatter object duplicates (grid, stack, circle, curve, surface)",
    ),
}


def verb_catalog() -> list[dict[str, Any]]:
    """Return metadata (verb, category, summary, required/optional params) for every registered verb."""
    rows = []
    for name, (cat, fn, summary) in VERBS.items():
        sig = inspect.signature(fn)
        required, optional = [], []
        for pname, param in sig.parameters.items():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                optional.append("**kwargs")
            elif param.default is inspect.Parameter.empty:
                required.append(pname)
            else:
                optional.append(pname)
        rows.append(
            {
                "op": name,
                "category": cat,
                "summary": summary,
                "required": required,
                "optional": optional,
            }
        )
    return rows


def dispatch_op(step: dict[str, Any], index: int = 0) -> dict[str, Any]:
    """Execute one declarative operation dict ``{"op": "...", ...params}`` with timing and checks."""
    if not isinstance(step, dict) or "op" not in step:
        raise CheckError("INVALID_OP", f"Step #{index} must be an object with an 'op' field", "blocked")
    op_name = str(step["op"])
    entry = VERBS.get(op_name)
    if entry is None:
        raise CheckError(
            "UNKNOWN_OP",
            f"Step #{index}: unknown op '{op_name}'. Run `mw scene verbs` to list all supported verbs.",
            "blocked",
        )
    _, fn, _ = entry
    kwargs = {k: v for k, v in step.items() if k != "op"}
    t0 = time.monotonic_ns()
    try:
        res = fn(**kwargs)
    except TypeError as exc:
        raise CheckError("INVALID_OP_ARGS", f"Step #{index} ({op_name}): {exc}", "blocked") from exc
    elapsed_ms = max(0, (time.monotonic_ns() - t0) // 1_000_000)
    return {"index": index, "op": op_name, "elapsed_ms": elapsed_ms, "result": res}


def run_pipeline(ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run a sequence of declarative scene operations in order."""
    if not isinstance(ops, list):
        raise CheckError(
            "INVALID_SPEC", "Pipeline spec must be a list of operation objects or {'ops': [...]}", "blocked"
        )
    results = []
    for idx, step in enumerate(ops):
        results.append(dispatch_op(step, idx))
    return results


def _execute(args: list[str], timer: TimingRecorder) -> dict[str, Any]:
    if len(args) < 2:
        raise ValueError("usage: scene_engine.py -- <spec.json> <result.json>")
    spec_path = Path(args[0])
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        ops = raw
    elif isinstance(raw, dict) and "ops" in raw:
        ops = raw["ops"]
    else:
        raise CheckError("INVALID_SPEC", "Spec JSON must be a list of ops or {'ops': [...]}", "blocked")
    timer.mark_loaded()
    steps = run_pipeline(ops)
    return {"steps_executed": len(steps), "steps": steps}


if __name__ == "__main__":
    raise SystemExit(run_guarded(_execute, result_path_index=1))
