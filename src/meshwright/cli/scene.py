# SPDX-License-Identifier: Apache-2.0
"""``mw scene``: declarative full-Blender CLI (camera, render, objects, lights, materials, modifiers, anim, physics).

Every command compiles into a list of verified verbs executed inside a single guarded
Blender 5.x session via ``meshwright.blender.runner.run_script`` (excluding VSE editing).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from meshwright.blender.daemon import (
    DEFAULT_IDLE_TIMEOUT,
    daemon_status,
    exec_via_daemon,
    start_daemon,
    stop_daemon,
)
from meshwright.blender.runner import run_script
from meshwright.blender.scene_diff import compare_scene_infos
from meshwright.errors import CheckError
from meshwright.result import EXIT_BLOCKED, EXIT_ERROR, EXIT_OK

SCENE_ENGINE = Path(__file__).resolve().parents[1] / "bpy_ops" / "scene_engine.py"

# Static catalog (Apache-2.0 side, no bpy import) kept in sync with bpy_ops/scene_engine.py.
VERB_CATALOG: tuple[dict[str, Any], ...] = (
    # Scene & collections
    {
        "op": "scene.new",
        "category": "scene",
        "summary": "Reset to an empty factory scene",
        "required": [],
        "optional": ["clear"],
    },
    {
        "op": "scene.info",
        "category": "scene",
        "summary": "Inspect objects, cameras, lights, materials, timeline and render settings",
        "required": [],
        "optional": ["detailed"],
    },
    {
        "op": "scene.units",
        "category": "scene",
        "summary": "Configure scene unit system and scale",
        "required": [],
        "optional": ["system", "scale_length", "length_unit"],
    },
    {
        "op": "scene.timeline",
        "category": "scene",
        "summary": "Set frame_start, frame_end, frame_current, fps, frame_step",
        "required": [],
        "optional": ["frame_start", "frame_end", "frame_current", "fps", "frame_step"],
    },
    {
        "op": "scene.marker",
        "category": "scene",
        "summary": "Create/update/remove a timeline marker (optionally bound to a camera)",
        "required": ["name"],
        "optional": ["frame", "camera", "remove"],
    },
    {
        "op": "scene.append",
        "category": "scene",
        "summary": "Append or link collections/objects/materials/node_groups from another .blend",
        "required": ["blend_path", "data_type", "names"],
        "optional": ["link", "link_to_scene"],
    },
    {
        "op": "collection.create",
        "category": "scene",
        "summary": "Create or reuse a collection",
        "required": ["name"],
        "optional": ["parent"],
    },
    {
        "op": "collection.link",
        "category": "scene",
        "summary": "Move or link an object into a collection",
        "required": ["object_name", "collection_name"],
        "optional": ["move"],
    },
    {
        "op": "collection.visibility",
        "category": "scene",
        "summary": "Show/hide a collection in viewport and/or render",
        "required": ["name"],
        "optional": ["viewport", "render"],
    },
    # Objects & hierarchy
    {
        "op": "object.create",
        "category": "object",
        "summary": "Create primitive mesh, empty, text or curve",
        "required": ["kind"],
        "optional": ["name", "location", "rotation_deg", "scale", "collection", "params"],
    },
    {
        "op": "object.transform",
        "category": "object",
        "summary": "Set or offset location, rotation and scale",
        "required": ["name"],
        "optional": ["location", "rotation_deg", "rotation_euler", "rotation_quat", "scale", "mode"],
    },
    {
        "op": "object.aim",
        "category": "object",
        "summary": "Point an object/camera/light at a coordinate or target object",
        "required": ["name", "target"],
        "optional": ["track_axis", "up_axis"],
    },
    {
        "op": "object.parent",
        "category": "object",
        "summary": "Parent an object to another",
        "required": ["child", "parent"],
        "optional": ["keep_transform"],
    },
    {
        "op": "object.unparent",
        "category": "object",
        "summary": "Clear an object's parent",
        "required": ["child"],
        "optional": ["keep_transform"],
    },
    {
        "op": "object.duplicate",
        "category": "object",
        "summary": "Duplicate an object (deep or linked)",
        "required": ["name"],
        "optional": ["new_name", "linked", "location", "collection"],
    },
    {
        "op": "object.delete",
        "category": "object",
        "summary": "Delete one or more objects",
        "required": ["names"],
        "optional": [],
    },
    {
        "op": "object.rename",
        "category": "object",
        "summary": "Rename an object",
        "required": ["name", "new_name"],
        "optional": [],
    },
    {
        "op": "object.visibility",
        "category": "object",
        "summary": "Show/hide an object in viewport and/or render",
        "required": ["name"],
        "optional": ["viewport", "render"],
    },
    {
        "op": "object.apply_transform",
        "category": "object",
        "summary": "Apply object location/rotation/scale",
        "required": ["name"],
        "optional": ["location", "rotation", "scale"],
    },
    {
        "op": "object.origin",
        "category": "object",
        "summary": "Set object origin (geometry, mass, volume, cursor)",
        "required": ["name"],
        "optional": ["origin_type", "center"],
    },
    {
        "op": "object.shade",
        "category": "object",
        "summary": "Set smooth or flat shading on a mesh",
        "required": ["name"],
        "optional": ["smooth"],
    },
    # Mesh modeling & UV
    {
        "op": "mesh.edit",
        "category": "mesh",
        "summary": "BMesh edit: subdivide, bevel, extrude_faces, inset_faces, merge_by_distance, triangulate, ...",
        "required": ["name", "action"],
        "optional": ["params"],
    },
    {
        "op": "mesh.join",
        "category": "mesh",
        "summary": "Join multiple meshes into one",
        "required": ["names"],
        "optional": ["target"],
    },
    {
        "op": "mesh.convert",
        "category": "mesh",
        "summary": "Convert curve/text/surface to mesh",
        "required": ["name"],
        "optional": [],
    },
    {
        "op": "mesh.uv_project",
        "category": "mesh",
        "summary": "Generate UVs (smart, cube, cylinder, sphere, unwrap)",
        "required": ["name"],
        "optional": ["method", "angle_limit_deg", "island_margin", "cube_size"],
    },
    {
        "op": "mesh.separate_loose",
        "category": "mesh",
        "summary": "Separate disconnected mesh islands",
        "required": ["name"],
        "optional": [],
    },
    {
        "op": "mesh.clear_custom_normals",
        "category": "mesh",
        "summary": "Clear custom split normals with read-back check",
        "required": ["object_name"],
        "optional": [],
    },
    {
        "op": "mesh.recalc_normals",
        "category": "mesh",
        "summary": "Recalculate mesh normals with read-back check",
        "required": ["object_name"],
        "optional": ["inside"],
    },
    # Modifiers & Geometry Nodes
    {
        "op": "modifier.add",
        "category": "modifier",
        "summary": "Add any Blender modifier (SUBSURF, BEVEL, SOLIDIFY, BOOLEAN, MIRROR, ARRAY, ...)",
        "required": ["object_name", "mod_type"],
        "optional": ["name", "props", "apply"],
    },
    {
        "op": "modifier.set",
        "category": "modifier",
        "summary": "Update properties on an existing modifier",
        "required": ["object_name", "name", "props"],
        "optional": [],
    },
    {
        "op": "modifier.apply",
        "category": "modifier",
        "summary": "Apply a modifier to an object",
        "required": ["object_name", "name"],
        "optional": [],
    },
    {
        "op": "modifier.remove",
        "category": "modifier",
        "summary": "Remove a modifier",
        "required": ["object_name", "name"],
        "optional": [],
    },
    {
        "op": "modifier.geonodes",
        "category": "modifier",
        "summary": "Attach/build a Geometry Nodes modifier and set inputs",
        "required": ["object_name"],
        "optional": ["modifier_name", "node_group", "inputs", "nodes", "links"],
    },
    # Cameras & cinematography
    {
        "op": "camera.create",
        "category": "camera",
        "summary": "Create a camera with lens/FOV, aim, DOF and activate",
        "required": [],
        "optional": [
            "name",
            "location",
            "rotation_deg",
            "aim",
            "lens",
            "fov_deg",
            "sensor_width",
            "clip_start",
            "clip_end",
            "cam_type",
            "ortho_scale",
            "shift_x",
            "shift_y",
            "dof",
            "activate",
            "collection",
        ],
    },
    {
        "op": "camera.set",
        "category": "camera",
        "summary": "Update camera transform, aim, lens/FOV, clipping or DOF",
        "required": [],
        "optional": [
            "name",
            "location",
            "rotation_deg",
            "aim",
            "lens",
            "fov_deg",
            "sensor_width",
            "clip_start",
            "clip_end",
            "cam_type",
            "ortho_scale",
            "shift_x",
            "shift_y",
            "dof",
            "activate",
        ],
    },
    {
        "op": "camera.move",
        "category": "camera",
        "summary": "Cinematography move: location/delta, dolly/truck/pedestal, pan/tilt/roll, orbit",
        "required": [],
        "optional": [
            "name",
            "location",
            "delta",
            "dolly",
            "truck",
            "pedestal",
            "pan_deg",
            "tilt_deg",
            "roll_deg",
            "aim",
            "orbit_target",
            "orbit_azimuth_deg",
            "orbit_elevation_deg",
            "orbit_distance",
        ],
    },
    {
        "op": "camera.activate",
        "category": "camera",
        "summary": "Set active scene camera",
        "required": ["name"],
        "optional": [],
    },
    {
        "op": "camera.frame",
        "category": "camera",
        "summary": "Auto-frame one or more objects/collections",
        "required": ["objects"],
        "optional": ["name", "direction", "margin", "lens"],
    },
    # Lighting & world
    {
        "op": "light.create",
        "category": "lighting",
        "summary": "Create POINT/SUN/SPOT/AREA light (supports Kelvin color temperature)",
        "required": [],
        "optional": [
            "name",
            "light_type",
            "location",
            "rotation_deg",
            "aim",
            "energy",
            "color",
            "kelvin",
            "size",
            "size_y",
            "radius",
            "angle_deg",
            "spot_size_deg",
            "spot_blend",
            "use_shadow",
            "collection",
        ],
    },
    {
        "op": "light.set",
        "category": "lighting",
        "summary": "Modify light position, aim, energy, color/Kelvin or shape",
        "required": ["name"],
        "optional": [
            "light_type",
            "location",
            "rotation_deg",
            "aim",
            "energy",
            "color",
            "kelvin",
            "size",
            "size_y",
            "radius",
            "angle_deg",
            "spot_size_deg",
            "spot_blend",
            "use_shadow",
        ],
    },
    {
        "op": "world.set",
        "category": "lighting",
        "summary": "Set world background color, HDRI environment texture and volume fog",
        "required": [],
        "optional": [
            "name",
            "color",
            "strength",
            "hdri_path",
            "hdri_rotation_deg",
            "volume_density",
            "volume_color",
            "volume_anisotropy",
        ],
    },
    # Materials & shader graphs
    {
        "op": "material.create",
        "category": "material",
        "summary": "Create/update Principled BSDF material with optional PBR textures",
        "required": ["name"],
        "optional": [
            "base_color",
            "metallic",
            "roughness",
            "ior",
            "alpha",
            "subsurface_weight",
            "specular_ior_level",
            "transmission_weight",
            "coat_weight",
            "coat_roughness",
            "sheen_weight",
            "emission_color",
            "emission_strength",
            "textures",
            "overwrite",
        ],
    },
    {
        "op": "material.assign",
        "category": "material",
        "summary": "Assign a material to an object or slot",
        "required": ["object_name", "material_name"],
        "optional": ["slot_index", "clear_slots"],
    },
    {
        "op": "material.nodes",
        "category": "material",
        "summary": "Build an arbitrary declarative Shader Node graph",
        "required": ["material_name", "nodes", "links"],
        "optional": ["clear"],
    },
    # Rigging, poses, constraints & animation
    {
        "op": "armature.create",
        "category": "animation",
        "summary": "Create an armature and edit-bone hierarchy",
        "required": ["name", "bones"],
        "optional": ["location", "collection"],
    },
    {
        "op": "armature.pose",
        "category": "animation",
        "summary": "Pose a bone (location, rotation_deg/quat, scale)",
        "required": ["armature_name", "bone_name"],
        "optional": ["location", "rotation_deg", "rotation_quat", "scale", "mode"],
    },
    {
        "op": "armature.bind",
        "category": "animation",
        "summary": "Bind mesh to armature (automatic/envelope/empty weights)",
        "required": ["mesh_name", "armature_name"],
        "optional": ["method"],
    },
    {
        "op": "constraint.add",
        "category": "animation",
        "summary": "Add object or pose-bone constraint (TRACK_TO, IK, FOLLOW_PATH, ...)",
        "required": ["object_name", "constraint_type"],
        "optional": ["name", "bone", "target", "subtarget", "props"],
    },
    {
        "op": "constraint.remove",
        "category": "animation",
        "summary": "Remove object or pose-bone constraint",
        "required": ["object_name", "name"],
        "optional": ["bone"],
    },
    {
        "op": "keyframe.set",
        "category": "animation",
        "summary": "Insert Blender 5.x slotted-action keyframes on object/data/bone",
        "required": ["target", "data_path", "keyframes"],
        "optional": ["bone", "interpolation"],
    },
    {
        "op": "shape_key.set",
        "category": "animation",
        "summary": "Set and optionally keyframe a shape key value",
        "required": ["object_name", "key_name", "value"],
        "optional": ["frame"],
    },
    # Physics
    {
        "op": "physics.rigidbody",
        "category": "physics",
        "summary": "Add ACTIVE/PASSIVE rigid body",
        "required": ["object_name"],
        "optional": ["body_type", "mass", "friction", "restitution", "collision_shape", "kinematic"],
    },
    {
        "op": "physics.cloth",
        "category": "physics",
        "summary": "Add Cloth simulation modifier",
        "required": ["object_name"],
        "optional": ["quality", "mass", "tension_stiffness", "bending_stiffness", "use_collision", "pin_group"],
    },
    {
        "op": "physics.collision",
        "category": "physics",
        "summary": "Add Collision modifier",
        "required": ["object_name"],
        "optional": ["damping", "friction", "thickness_outer"],
    },
    {
        "op": "physics.force_field",
        "category": "physics",
        "summary": "Create a physics force field (WIND, FORCE, TURBULENCE, ...)",
        "required": [],
        "optional": ["name", "field_type", "location", "rotation_deg", "strength", "flow", "noise", "collection"],
    },
    {
        "op": "physics.bake",
        "category": "physics",
        "summary": "Evaluate/bake physics across a frame range",
        "required": [],
        "optional": ["frame_start", "frame_end"],
    },
    # Rendering, baking & compositor
    {
        "op": "render.settings",
        "category": "render",
        "summary": "Configure EEVEE/Cycles GPU/Workbench, samples, color management and output format",
        "required": [],
        "optional": [
            "engine",
            "device",
            "width",
            "height",
            "percentage",
            "samples",
            "denoise",
            "denoiser",
            "max_bounces",
            "transparent",
            "view_transform",
            "look",
            "exposure",
            "gamma",
            "file_format",
            "color_mode",
            "color_depth",
            "workbench_lighting",
            "workbench_color_type",
        ],
    },
    {
        "op": "render.still",
        "category": "render",
        "summary": "Render a single frame to PNG/EXR/JPEG",
        "required": ["output_path"],
        "optional": ["frame", "camera", "**render_kwargs"],
    },
    {
        "op": "render.animation",
        "category": "render",
        "summary": "Render a frame sequence across a range",
        "required": ["output_dir"],
        "optional": ["frame_start", "frame_end", "frame_step", "camera", "prefix", "**render_kwargs"],
    },
    {
        "op": "render.multiview",
        "category": "render",
        "summary": "Render stills from multiple (or all) scene cameras",
        "required": ["output_dir"],
        "optional": ["cameras", "frame", "**render_kwargs"],
    },
    {
        "op": "render.bake",
        "category": "render",
        "summary": "Cycles texture bake (COMBINED, NORMAL, AO, DIFFUSE, ROUGHNESS, ...)",
        "required": ["object_name", "output_path"],
        "optional": ["bake_type", "width", "height", "samples", "margin", "normal_space", "device"],
    },
    {
        "op": "compositor.set",
        "category": "render",
        "summary": "Build a Blender 5.x compositor node graph (compositing_node_group)",
        "required": ["nodes", "links"],
        "optional": ["clear", "group_name"],
    },
    # Multi-format I/O
    {
        "op": "io.import",
        "category": "io",
        "summary": "Import GLB/glTF, FBX, OBJ, STL, PLY, USD, Alembic or BLEND",
        "required": ["path"],
        "optional": ["fmt", "clear_scene", "options"],
    },
    {
        "op": "io.export",
        "category": "io",
        "summary": "Export GLB/glTF, FBX, OBJ, STL, PLY, USD, Alembic or BLEND",
        "required": ["path"],
        "optional": ["fmt", "objects", "options"],
    },
    {
        "op": "io.save_blend",
        "category": "io",
        "summary": "Save .blend (optionally packing external resources)",
        "required": ["path"],
        "optional": ["pack_resources", "compress"],
    },
    # Spatial awareness & relational placement
    {
        "op": "spatial.bounds",
        "category": "spatial",
        "summary": "World AABB, center, size and bottom/top Z for objects or collections",
        "required": [],
        "optional": ["objects", "mesh_only"],
    },
    {
        "op": "spatial.place",
        "category": "spatial",
        "summary": "Relational placement: on_top_of, snap_to_floor, relative_to, align, gap, face_target",
        "required": ["name"],
        "optional": ["on_top_of", "snap_to_floor", "relative_to", "align", "offset", "gap", "face_target"],
    },
    {
        "op": "spatial.clash",
        "category": "spatial",
        "summary": "Exact evaluated BVH mesh-to-mesh overlap/clash check",
        "required": [],
        "optional": ["group_a", "group_b", "tolerance", "ignore_parents"],
    },
    {
        "op": "spatial.clearance",
        "category": "spatial",
        "summary": "Exact surface-to-surface minimum distance and vertical gap between two meshes",
        "required": ["object_a", "object_b"],
        "optional": [],
    },
    {
        "op": "spatial.visibility",
        "category": "spatial",
        "summary": "Camera frustum coverage and ray-cast occlusion check for objects",
        "required": [],
        "optional": ["objects", "camera", "check_occlusion"],
    },
    # Fast visual inspection & contact sheets
    {
        "op": "look.at",
        "category": "look",
        "summary": "Non-destructive temp-camera still aimed at any object, collection or coordinate",
        "required": ["target", "output_path"],
        "optional": ["mode", "direction", "lens", "margin", "width", "height", "samples", "frame"],
    },
    {
        "op": "look.sheet",
        "category": "look",
        "summary": "Single labeled contact-sheet PNG of scene cameras or multi-angle views around a target",
        "required": ["output_path"],
        "optional": [
            "cameras",
            "target",
            "views",
            "mode",
            "tile_width",
            "tile_height",
            "cols",
            "lens",
            "margin",
            "samples",
            "frame",
            "labels",
        ],
    },
    {
        "op": "look.turntable",
        "category": "look",
        "summary": "360-degree evenly spaced turntable contact-sheet PNG around a target",
        "required": ["target", "output_path"],
        "optional": [
            "count",
            "elevation_deg",
            "mode",
            "tile_width",
            "tile_height",
            "lens",
            "margin",
            "samples",
            "frame",
            "labels",
        ],
    },
    # In-session transactional checkpoints
    {
        "op": "session.checkpoint",
        "category": "session",
        "summary": "Save an instant named in-session snapshot",
        "required": [],
        "optional": ["name"],
    },
    {
        "op": "session.rollback",
        "category": "session",
        "summary": "Restore a previously saved named checkpoint",
        "required": [],
        "optional": ["name"],
    },
    {
        "op": "session.checkpoints",
        "category": "session",
        "summary": "List active named checkpoints in the current session",
        "required": [],
        "optional": [],
    },
    # High-level film & studio macros
    {
        "op": "light.rig",
        "category": "preset",
        "summary": "One-step studio/film lighting rig (three_point, top_chiaroscuro, rim_silhouette, ...)",
        "required": [],
        "optional": ["preset", "target", "intensity", "kelvin", "collection", "clear_existing"],
    },
    {
        "op": "camera.rig",
        "category": "preset",
        "summary": "One-step animated camera rig (dolly_shot, orbit_shot, pan_sweep, ots_pair, follow_path)",
        "required": ["preset", "target"],
        "optional": ["name", "frame_start", "frame_end", "lens", "distance", "elevation_deg", "activate", "params"],
    },
    {
        "op": "material.preset",
        "category": "preset",
        "summary": "One-step procedural PBR material (concrete, brushed_metal, dark_basalt, frosted_glass, ...)",
        "required": ["preset"],
        "optional": ["name", "object_name", "color", "scale", "roughness", "emission_strength"],
    },
    {
        "op": "object.scatter",
        "category": "preset",
        "summary": "Array or scatter object duplicates (grid, stack, circle, curve, surface)",
        "required": ["source"],
        "optional": [
            "mode",
            "count",
            "prefix",
            "linked",
            "collection",
            "center",
            "spacing",
            "radius",
            "height_step",
            "curve_object",
            "on_surface",
            "seed",
            "align_to_center",
            "random_rotation_z",
            "random_scale",
        ],
    },
)


def _add_runner_flags(parser) -> None:
    parser.add_argument("--blender", type=Path, help="Blender executable (else MESHWRIGHT_BLENDER, PATH, auto-detect)")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds (default 600)")
    parser.add_argument("--gpu", action="store_true", help="hold the shared GPU lock while running")
    parser.add_argument("--out-dir", type=Path, help="directory for Blender execution log (one-shot mode)")
    parser.add_argument("--session", action="store_true", help="run on the warm daemon's in-memory scene (no reload)")
    parser.add_argument(
        "--no-daemon", action="store_true", help="spawn a fresh one-shot Blender instead of reusing the warm daemon"
    )


def _parse_target(raw: str | None) -> list[float] | str | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) == 3:
        try:
            return [float(x) for x in parts]
        except ValueError:
            pass
    return raw


def _parse_color(raw: str | None) -> Any:
    if raw is None:
        return None
    if raw.startswith("#"):
        return raw
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) in (3, 4):
        return [float(x) for x in parts]
    raise CheckError("INVALID_COLOR", f"Color must be #RRGGBB or r,g,b(,a), got '{raw}'", "blocked")


def _parse_json_arg(raw: str | None, label: str) -> Any:
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise CheckError("INVALID_JSON", f"{label}: invalid JSON ({exc})", "blocked") from exc


def _resolve_blend_and_session(blend_arg: Path | None, session_flag: bool) -> tuple[Path | None, bool]:
    if blend_arg is not None and str(blend_arg) == "-":
        return None, True
    return blend_arg, bool(session_flag)


def _execute_ops(
    ops: list[dict[str, Any]],
    *,
    blend_file: Path | None = None,
    session: bool = False,
    save_out: Path | None = None,
    pack_resources: bool = False,
    compress: bool = False,
    receipt_path: Path | None = None,
    blender_bin: Path | None = None,
    timeout: float = 600.0,
    use_gpu: bool = False,
    out_dir: Path | None = None,
    no_daemon: bool = False,
) -> tuple[int, dict[str, Any]]:
    blend_file, session = _resolve_blend_and_session(blend_file, session)
    use_daemon = not no_daemon and os.environ.get("MESHWRIGHT_NO_DAEMON", "").strip() not in ("1", "true", "yes")
    if session and not use_daemon:
        raise CheckError(
            "SESSION_REQUIRES_DAEMON", "--session / '-' requires the warm daemon (omit --no-daemon)", "blocked"
        )

    if use_daemon:
        code, envelope = exec_via_daemon(
            ops,
            blend_file=blend_file,
            session=session,
            save_out=save_out,
            pack_resources=pack_resources,
            compress=compress,
            timeout=timeout,
            use_gpu=use_gpu,
            blender_bin=blender_bin,
        )
        if receipt_path is not None:
            rp = Path(receipt_path).expanduser().resolve()
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(envelope, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            envelope["receipt"] = str(rp)
        if code != EXIT_OK:
            msg = envelope.get("error", "")
            err_code = envelope.get("code", "")
            print(f"{envelope.get('status', 'error')}  {err_code}: {msg}", file=sys.stderr)
        return code, envelope

    pipeline = list(ops)
    if save_out is not None:
        pipeline.append(
            {
                "op": "io.save_blend",
                "path": str(save_out),
                "pack_resources": bool(pack_resources),
                "compress": bool(compress),
            }
        )

    with tempfile.TemporaryDirectory(prefix="meshwright_scene_") as tmp:
        tmp_dir = Path(tmp)
        spec_file = tmp_dir / "spec.json"
        result_file = tmp_dir / "result.json"
        spec_file.write_text(json.dumps({"ops": pipeline}, ensure_ascii=False, indent=2), encoding="utf-8")

        run_res = run_script(
            SCENE_ENGINE,
            [str(spec_file), str(result_file)],
            blend_file=blend_file,
            out_dir=out_dir,
            timeout=timeout,
            use_gpu=use_gpu,
            blender_bin=blender_bin,
        )
        payload = json.loads(result_file.read_text(encoding="utf-8")) if result_file.is_file() else {}

    envelope = {
        "status": payload.get("status", run_res.status),
        "blender_version": run_res.blender_version,
        "log_path": run_res.log_path,
        "timing_ms": payload.get("timing_ms", run_res.timing_ms),
    }
    if "steps" in payload:
        envelope["steps_executed"] = payload["steps_executed"]
        envelope["steps"] = payload["steps"]
    if run_res.status != "ok" or payload.get("status") not in (None, "ok"):
        envelope["code"] = payload.get("code", run_res.reason_code)
        envelope["error"] = payload.get("error", run_res.reason_detail)
    if receipt_path is not None:
        rp = Path(receipt_path).expanduser().resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(envelope, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        envelope["receipt"] = str(rp)

    if run_res.exit_code != EXIT_OK:
        msg = envelope.get("error") or run_res.reason_detail
        code = envelope.get("code") or run_res.reason_code
        print(f"{envelope['status']}  {code}: {msg}", file=sys.stderr)
        if run_res.status == "error" and run_res.stdout_tail:
            tail = run_res.stdout_tail.strip().splitlines()[-12:]
            print("last log lines:\n  " + "\n  ".join(tail), file=sys.stderr)
    return run_res.exit_code, envelope


def add_arguments(parser) -> None:
    parser.description = (
        "Declarative Blender 5.x scene grammar covering cameras, rendering, objects, modeling, "
        "modifiers/Geometry Nodes, lighting/world, materials/nodes, rigging/animation, physics and I/O "
        "(everything except VSE editing)."
    )
    sub = parser.add_subparsers(dest="action", required=True, metavar="ACTION")

    # 1. verbs
    verbs = sub.add_parser("verbs", help="list all supported declarative Blender verbs and parameters")
    verbs.add_argument(
        "--category",
        help="filter by category (scene, object, mesh, modifier, camera, lighting, material, animation, physics, ...)",
    )
    verbs.add_argument("--json", action="store_true")

    # 2. info
    info = sub.add_parser("info", help="inspect a .blend file (or '-' for the warm daemon's in-memory scene)")
    info.add_argument("blend", nargs="?", type=Path, help=".blend file or '-' for live session")
    info.add_argument("--detailed", action="store_true", help="include world bounding boxes for every object")
    info.add_argument("--out", type=Path, help="write full JSON report to this file")
    _add_runner_flags(info)

    # 3. apply (declarative multi-step pipeline)
    ap = sub.add_parser("apply", help="run a multi-step declarative JSON spec in one Blender session")
    ap.add_argument("blend", nargs="?", type=Path, help="optional input .blend (omit to start from an empty scene)")
    ap.add_argument("--spec", type=Path, required=True, help="JSON file containing a list of ops or {'ops': [...]}")
    ap.add_argument("--out", type=Path, help="save modified scene to this .blend path")
    ap.add_argument("--pack", action="store_true", help="pack external images into the saved .blend")
    ap.add_argument("--receipt", type=Path, help="write full step-by-step execution receipt JSON here")
    _add_runner_flags(ap)

    # 4. camera shortcut
    cam = sub.add_parser("camera", help="create, move, aim, orbit, frame, or configure a camera")
    cam.add_argument("blend", nargs="?", type=Path, help="optional input .blend")
    cam.add_argument("--name", help="camera name (default: active camera, or 'Camera' with --create)")
    cam.add_argument("--create", action="store_true", help="create a new camera instead of modifying an existing one")
    cam.add_argument("--location", type=float, nargs=3, metavar=("X", "Y", "Z"))
    cam.add_argument("--delta", type=float, nargs=3, metavar=("DX", "DY", "DZ"))
    cam.add_argument("--rotation-deg", type=float, nargs=3, metavar=("RX", "RY", "RZ"))
    cam.add_argument("--aim", help="aim at 'x,y,z' or an object name")
    cam.add_argument("--dolly", type=float, default=0.0, help="move forward(+) / backward(-) along camera sightline")
    cam.add_argument("--truck", type=float, default=0.0, help="move right(+) / left(-) along camera local X")
    cam.add_argument("--pedestal", type=float, default=0.0, help="move up(+) / down(-) along camera local Y")
    cam.add_argument("--pan", type=float, default=0.0, help="yaw around world Z in degrees")
    cam.add_argument("--tilt", type=float, default=0.0, help="pitch around camera local X in degrees")
    cam.add_argument("--roll", type=float, default=0.0, help="roll around camera sightline in degrees")
    cam.add_argument("--orbit-target", help="orbit around 'x,y,z' or an object name")
    cam.add_argument("--orbit-azimuth", type=float, default=0.0, help="orbit horizontal angle delta in degrees")
    cam.add_argument("--orbit-elevation", type=float, default=0.0, help="orbit vertical angle delta in degrees")
    cam.add_argument("--orbit-distance", type=float, help="set orbit radius in metres")
    cam.add_argument("--lens", type=float, help="focal length in mm")
    cam.add_argument("--fov", type=float, help="horizontal field of view in degrees")
    cam.add_argument("--cam-type", choices=("PERSP", "ORTHO", "PANO"))
    cam.add_argument("--ortho-scale", type=float)
    cam.add_argument("--dof-target", help="focus object name (enables DOF)")
    cam.add_argument("--dof-distance", type=float, help="focus distance in metres (enables DOF)")
    cam.add_argument("--fstop", type=float, help="DOF aperture f-stop")
    cam.add_argument("--frame", nargs="+", help="auto-frame these objects or collections")
    cam.add_argument("--frame-margin", type=float, default=1.25)
    cam.add_argument("--activate", action="store_true", help="set as active scene camera")
    cam.add_argument("--out", type=Path, help="save modified .blend")
    cam.add_argument("--render", type=Path, help="render a preview still right after moving the camera")
    cam.add_argument("--engine", choices=("eevee", "cycles", "workbench"))
    cam.add_argument("--width", type=int)
    cam.add_argument("--height", type=int)
    cam.add_argument("--samples", type=int)
    _add_runner_flags(cam)

    # 5. render shortcut
    ren = sub.add_parser("render", help="render a still, animation sequence, or all cameras (EEVEE/Cycles/Workbench)")
    ren.add_argument("blend", type=Path)
    ren.add_argument(
        "--out", type=Path, required=True, help="output image path (still) or directory (animation/all-cameras)"
    )
    ren.add_argument("--engine", choices=("eevee", "cycles", "workbench"))
    ren.add_argument("--device", default="AUTO", help="Cycles device: AUTO, OPTIX, CUDA, HIP, METAL, ONEAPI, CPU")
    ren.add_argument("--camera", help="camera name to render from")
    ren.add_argument("--all-cameras", action="store_true", help="render every camera in the scene into --out dir")
    ren.add_argument("--frame", type=int, help="single frame to render")
    ren.add_argument("--start", type=int, help="animation start frame")
    ren.add_argument("--end", type=int, help="animation end frame")
    ren.add_argument("--step", type=int, default=1, help="animation frame step")
    ren.add_argument("--width", type=int)
    ren.add_argument("--height", type=int)
    ren.add_argument("--percentage", type=int)
    ren.add_argument("--samples", type=int)
    ren.add_argument("--denoise", action="store_true", default=None)
    ren.add_argument("--no-denoise", dest="denoise", action="store_false")
    ren.add_argument("--transparent", action="store_true", default=None)
    ren.add_argument("--view-transform", help="e.g. AgX, Standard")
    ren.add_argument("--look", help="e.g. 'AgX - Medium High Contrast'")
    ren.add_argument("--exposure", type=float)
    _add_runner_flags(ren)

    # 6. object shortcut
    obj = sub.add_parser("object", help="create, transform, aim, parent, duplicate, delete, shade or hide objects")
    obj.add_argument("blend", nargs="?", type=Path, help="optional input .blend")
    obj.add_argument(
        "op", choices=("create", "transform", "aim", "parent", "duplicate", "delete", "visibility", "apply", "shade")
    )
    obj.add_argument("--name", help="target or new object name")
    obj.add_argument("--kind", help="primitive kind for create (cube, sphere, cylinder, plane, empty, text, ...)")
    obj.add_argument("--location", type=float, nargs=3, metavar=("X", "Y", "Z"))
    obj.add_argument("--rotation-deg", type=float, nargs=3, metavar=("RX", "RY", "RZ"))
    obj.add_argument("--scale", type=float, nargs=3, metavar=("SX", "SY", "SZ"))
    obj.add_argument("--mode", choices=("set", "delta"), default="set")
    obj.add_argument("--target", help="aim target ('x,y,z' or object name) or parent name")
    obj.add_argument("--new-name", help="new name for duplicate")
    obj.add_argument("--linked", action="store_true")
    obj.add_argument("--smooth", action="store_true", default=True)
    obj.add_argument("--flat", dest="smooth", action="store_false")
    obj.add_argument("--viewport", choices=("show", "hide"))
    obj.add_argument("--render-vis", choices=("show", "hide"))
    obj.add_argument("--collection")
    obj.add_argument("--params", help="extra JSON dict for create")
    obj.add_argument("--out", type=Path, help="save modified .blend (optional with --session / '-')")
    _add_runner_flags(obj)

    # 7. light shortcut
    lt = sub.add_parser("light", help="create/edit lights (with Kelvin color temperature) or configure world/HDRI/fog")
    lt.add_argument("blend", nargs="?", type=Path)
    lt.add_argument("op", choices=("create", "set", "world"))
    lt.add_argument("--name", default="Light")
    lt.add_argument("--type", dest="light_type", choices=("POINT", "SUN", "SPOT", "AREA"))
    lt.add_argument("--location", type=float, nargs=3, metavar=("X", "Y", "Z"))
    lt.add_argument("--aim", help="aim at 'x,y,z' or object name")
    lt.add_argument("--energy", type=float)
    lt.add_argument("--color", help="#RRGGBB or r,g,b")
    lt.add_argument("--kelvin", type=float, help="color temperature in Kelvin (e.g. 4800, 5600)")
    lt.add_argument("--size", type=float)
    lt.add_argument("--size-y", type=float)
    lt.add_argument("--strength", type=float, help="world background strength")
    lt.add_argument("--hdri", type=Path, help="world HDRI image path")
    lt.add_argument("--hdri-rotation", type=float, default=0.0)
    lt.add_argument("--volume-density", type=float, help="world volume scatter density")
    lt.add_argument("--out", type=Path, help="save modified .blend (optional with --session / '-')")
    _add_runner_flags(lt)

    # 8. material shortcut
    mat = sub.add_parser("material", help="create Principled BSDF materials (with PBR textures) and assign them")
    mat.add_argument("blend", type=Path)
    mat.add_argument("op", choices=("create", "assign"))
    mat.add_argument("--name", required=True, help="material name")
    mat.add_argument("--object", dest="object_name", help="object to assign the material to")
    mat.add_argument("--color", help="base_color as #RRGGBB or r,g,b(,a)")
    mat.add_argument("--metallic", type=float)
    mat.add_argument("--roughness", type=float)
    mat.add_argument("--emission-color")
    mat.add_argument("--emission-strength", type=float)
    mat.add_argument("--textures", help='JSON map e.g. \'{"base_color":"a.png","normal":"n.png"}\'')
    mat.add_argument("--slot", type=int)
    mat.add_argument("--out", type=Path, help="save modified .blend (optional with --session / '-')")
    _add_runner_flags(mat)

    # 9. modifier shortcut
    mod = sub.add_parser("modifier", help="add, apply or remove Blender modifiers")
    mod.add_argument("blend", type=Path)
    mod.add_argument("op", choices=("add", "apply", "remove"))
    mod.add_argument("--object", dest="object_name", required=True)
    mod.add_argument(
        "--type", dest="mod_type", help="modifier type (SUBSURF, BEVEL, SOLIDIFY, BOOLEAN, MIRROR, ARRAY, ...)"
    )
    mod.add_argument("--name", help="modifier name")
    mod.add_argument("--props", help="JSON dict of modifier properties")
    mod.add_argument("--apply-now", action="store_true", help="apply immediately after adding")
    mod.add_argument("--out", type=Path, help="save modified .blend (optional with --session / '-')")
    _add_runner_flags(mod)

    # 10. animate shortcut
    ani = sub.add_parser("animate", help="timeline, keyframes, bone posing, constraints and camera markers")
    ani.add_argument("blend", type=Path)
    ani.add_argument("op", choices=("timeline", "keyframe", "pose", "constraint", "marker"))
    ani.add_argument("--start", type=int)
    ani.add_argument("--end", type=int)
    ani.add_argument("--frame", type=int)
    ani.add_argument("--fps", type=float)
    ani.add_argument("--target", help="object/armature name")
    ani.add_argument("--bone", help="pose bone name")
    ani.add_argument("--path", dest="data_path", help="animatable data_path e.g. location, rotation_deg, data.lens")
    ani.add_argument("--keys", help='JSON list e.g. \'[{"frame":1,"value":[0,0,0]},{"frame":24,"value":[2,0,0]}]\'')
    ani.add_argument("--interpolation", choices=("BEZIER", "LINEAR", "CONSTANT"))
    ani.add_argument("--rotation-deg", type=float, nargs=3, metavar=("RX", "RY", "RZ"))
    ani.add_argument("--location", type=float, nargs=3, metavar=("X", "Y", "Z"))
    ani.add_argument("--constraint-type", help="e.g. TRACK_TO, FOLLOW_PATH, IK, COPY_TRANSFORMS")
    ani.add_argument("--constraint-target", help="constraint target object name")
    ani.add_argument("--name", help="marker or constraint name")
    ani.add_argument("--camera", help="camera to bind to marker")
    ani.add_argument("--out", type=Path, help="save modified .blend (optional with --session / '-')")
    _add_runner_flags(ani)

    # 11. convert shortcut
    conv = sub.add_parser(
        "convert", help="convert between 3D formats (BLEND, GLB, glTF, FBX, OBJ, STL, PLY, USD, Alembic)"
    )
    conv.add_argument("input", type=Path)
    conv.add_argument("output", type=Path)
    conv.add_argument("--objects", nargs="+", help="export only these object names")
    conv.add_argument("--pack", action="store_true", help="pack resources when saving .blend")
    _add_runner_flags(conv)

    # 12. save (checkpoint the warm daemon's in-memory scene to .blend)
    sv = sub.add_parser("save", help="save the warm daemon's in-memory scene to a .blend file")
    sv.add_argument("out", type=Path)
    sv.add_argument("--pack", action="store_true", help="pack external images into the .blend")
    sv.add_argument("--compress", action="store_true", help="enable .blend zstd compression")
    _add_runner_flags(sv)

    # 13. daemon management
    dm = sub.add_parser("daemon", help="manage the persistent warm headless Blender worker (start/status/stop)")
    dm.add_argument("op", choices=("start", "status", "stop"))
    dm.add_argument("--blend", type=Path, help="preload this .blend into memory on start")
    dm.add_argument("--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT, help="idle auto-exit seconds")
    dm.add_argument("--blender", type=Path, help="Blender executable")

    # 14. place (relational spatial placement)
    pl = sub.add_parser("place", help="relationally place an object (on_top_of, snap_floor, align, offset, face)")
    pl.add_argument("blend", nargs="?", type=Path, help=".blend file or '-' for live session")
    pl.add_argument("--name", required=True, help="object to move")
    pl.add_argument("--on-top-of", help="place directly on top of this object/collection")
    pl.add_argument(
        "--snap-floor", type=float, nargs="?", const=0.0, help="snap bottom Z to floor height (default 0.0)"
    )
    pl.add_argument("--relative-to", help="align/offset relative to this object/collection")
    pl.add_argument("--align", help="comma-separated align tokens (center, left, right, front, back, left_of, ...)")
    pl.add_argument("--offset", type=float, nargs=3, metavar=("DX", "DY", "DZ"))
    pl.add_argument("--gap", type=float, default=0.0, help="clearance gap in metres")
    pl.add_argument("--face", help="face this object name or 'x,y,z' coordinate")
    pl.add_argument("--out", type=Path, help="save modified .blend (optional with --session / '-')")
    _add_runner_flags(pl)

    # 15. check (spatial bounds, clash, clearance, camera visibility)
    chk = sub.add_parser("check", help="spatial inspection: bounds, BVH clash, clearance, camera visibility")
    chk.add_argument("blend", nargs="?", type=Path, help=".blend file or '-' for live session")
    chk.add_argument("op", choices=("bounds", "clash", "clearance", "visibility"))
    chk.add_argument("--objects", nargs="+", help="objects or collections to inspect (group A for clash)")
    chk.add_argument("--against", nargs="+", help="group B objects/collections for clash")
    chk.add_argument("--a", dest="obj_a", help="first object for clearance")
    chk.add_argument("--b", dest="obj_b", help="second object for clearance")
    chk.add_argument("--camera", help="camera name for visibility check (default: active camera)")
    chk.add_argument("--no-occlusion", action="store_true", help="skip ray-cast occlusion test in visibility")
    chk.add_argument("--tolerance", type=float, default=1e-4, help="AABB tolerance for clash")
    _add_runner_flags(chk)

    # 16. look (fast non-destructive visual inspection & contact sheets)
    lk = sub.add_parser("look", help="fast inspection stills, multi-camera/multi-angle contact sheets and turntables")
    lk.add_argument("blend", nargs="?", type=Path, help=".blend file or '-' for live session")
    lk.add_argument("--out", type=Path, required=True, help="output PNG path")
    lk.add_argument("--target", nargs="+", help="target object(s), collection(s), or 'x,y,z'")
    lk.add_argument("--cameras", nargs="+", help="cameras for contact sheet")
    lk.add_argument("--sheet", action="store_true", help="render a labeled multi-view contact sheet")
    lk.add_argument("--views", nargs="+", help="preset views for --sheet --target (front, side, top, iso, back, left)")
    lk.add_argument(
        "--turntable", type=int, help="render an N-angle 360-degree turntable contact sheet around --target"
    )
    lk.add_argument("--elevation", type=float, default=22.0, help="turntable camera elevation in degrees")
    lk.add_argument("--mode", default="material", choices=("material", "clay", "wireframe", "eevee", "plate"))
    lk.add_argument("--direction", type=float, nargs=3, metavar=("DX", "DY", "DZ"))
    lk.add_argument("--lens", type=float, default=50.0)
    lk.add_argument("--margin", type=float, default=1.25)
    lk.add_argument("--width", type=int, help="image or tile width")
    lk.add_argument("--height", type=int, help="image or tile height")
    lk.add_argument("--cols", type=int, help="contact sheet columns")
    lk.add_argument("--samples", type=int, default=16)
    lk.add_argument("--frame", type=int)
    lk.add_argument("--no-labels", action="store_true")
    _add_runner_flags(lk)

    # 17. checkpoint & rollback
    cp = sub.add_parser("checkpoint", help="save (or list) named instant in-session snapshots in the warm daemon")
    cp.add_argument("name", nargs="?", default="default", help="checkpoint name (default: 'default')")
    cp.add_argument("--list", action="store_true", help="list active checkpoints instead of saving")
    _add_runner_flags(cp)

    rb = sub.add_parser("rollback", help="restore a named checkpoint in the warm daemon")
    rb.add_argument("name", nargs="?", default="default", help="checkpoint name to restore")
    _add_runner_flags(rb)

    # 18. diff (channel-by-channel structural comparison of two .blend files)
    df = sub.add_parser("diff", help="compare two .blend files structurally (objects, cameras, lights, materials, ...)")
    df.add_argument("before", type=Path)
    df.add_argument("after", type=Path)
    df.add_argument("--detailed", action="store_true", help="include world bounding boxes in comparison")
    df.add_argument("--out", type=Path, help="write full diff JSON to this path")
    _add_runner_flags(df)

    # 19. preset (one-step high-level film & studio macros)
    pr = sub.add_parser(
        "preset", help="high-level macros: light rig, camera rig, procedural material preset, object scatter"
    )
    pr.add_argument("blend", nargs="?", type=Path, help=".blend file or '-' for live session")
    pr.add_argument("kind", choices=("light", "camera", "material", "scatter"))
    pr.add_argument(
        "--preset",
        dest="preset_name",
        help="preset name (e.g. three_point, top_chiaroscuro, orbit_shot, concrete, grid)",
    )
    pr.add_argument("--target", nargs="+", help="target object(s) or 'x,y,z'")
    pr.add_argument("--source", help="source object name for scatter")
    pr.add_argument("--object", dest="object_name", help="object to assign material preset to")
    pr.add_argument("--name", help="name for created camera or material")
    pr.add_argument("--color", help="#RRGGBB or r,g,b override")
    pr.add_argument("--kelvin", type=float)
    pr.add_argument("--intensity", type=float, default=1.0)
    pr.add_argument("--lens", type=float, default=50.0)
    pr.add_argument("--start", type=int, default=1)
    pr.add_argument("--end", type=int, default=48)
    pr.add_argument("--count", type=int, default=4)
    pr.add_argument("--radius", type=float, default=2.0)
    pr.add_argument("--spacing", type=float, default=1.5)
    pr.add_argument("--params", help="extra JSON dict of preset options")
    pr.add_argument("--out", type=Path, help="save modified .blend (optional with --session / '-')")
    _add_runner_flags(pr)

    # 20. repl (streaming JSONL pipe directly to warm daemon, zero per-call Python spawn)
    rp = sub.add_parser("repl", help="stream JSONL op requests on stdin -> stdout against the warm headless daemon")
    rp.add_argument("--blend", type=Path, help="preload this .blend into memory on startup")
    rp.add_argument("--blender", type=Path, help="Blender executable")
    rp.add_argument("--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT)
    rp.add_argument("--stop-on-exit", action="store_true", help="shut down the warm daemon when stdin closes")


def _cmd_verbs(args) -> int:
    rows = [r for r in VERB_CATALOG if not args.category or r["category"] == args.category.lower()]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        current_cat = None
        for r in rows:
            if r["category"] != current_cat:
                current_cat = r["category"]
                print(f"\n[{current_cat}]")
            req = ", ".join(r["required"]) or "-"
            print(f"  {r['op']:26s} req=({req})  {r['summary']}")
        print(
            f"\nTotal: {len(rows)} verbs. Run `mw scene apply --spec ops.json` to execute any sequence in one session."
        )
    return EXIT_OK


def _cmd_info(args) -> int:
    in_session = args.session or args.blend is None or str(args.blend) == "-"
    code, env = _execute_ops(
        [{"op": "scene.info", "detailed": bool(args.detailed)}],
        blend_file=args.blend,
        session=in_session,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    if code == EXIT_OK and env.get("steps"):
        info = env["steps"][0]["result"]
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(
                json.dumps(
                    {"out": str(args.out), "counts": info["counts"], "active_camera": info["active_camera"]},
                    ensure_ascii=False,
                )
            )
        else:
            print(json.dumps(info, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_apply(args) -> int:
    if not args.spec.is_file():
        raise CheckError("SPEC_NOT_FOUND", f"Spec file not found: {args.spec}", "blocked")
    raw = json.loads(args.spec.read_text(encoding="utf-8"))
    ops = raw if isinstance(raw, list) else raw.get("ops") if isinstance(raw, dict) else None
    if not isinstance(ops, list):
        raise CheckError("INVALID_SPEC", "Spec JSON must be a list of ops or {'ops': [...]}", "blocked")
    code, env = _execute_ops(
        ops,
        blend_file=args.blend,
        session=args.session,
        save_out=args.out,
        pack_resources=args.pack,
        receipt_path=args.receipt,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_camera(args) -> int:
    ops: list[dict[str, Any]] = []
    dof = None
    if args.dof_target is not None or args.dof_distance is not None or args.fstop is not None:
        dof = {"enabled": True}
        if args.dof_target is not None:
            dof["focus_object"] = args.dof_target
        if args.dof_distance is not None:
            dof["focus_distance"] = args.dof_distance
        if args.fstop is not None:
            dof["fstop"] = args.fstop

    if args.create:
        step: dict[str, Any] = {"op": "camera.create", "name": args.name or "Camera", "activate": True}
        if args.location:
            step["location"] = args.location
        if args.rotation_deg:
            step["rotation_deg"] = args.rotation_deg
        if args.aim:
            step["aim"] = _parse_target(args.aim)
        if args.lens is not None:
            step["lens"] = args.lens
        if args.fov is not None:
            step["fov_deg"] = args.fov
        if args.cam_type:
            step["cam_type"] = args.cam_type
        if args.ortho_scale is not None:
            step["ortho_scale"] = args.ortho_scale
        if dof:
            step["dof"] = dof
        ops.append(step)
    else:
        cfg: dict[str, Any] = {"op": "camera.set"}
        if args.name:
            cfg["name"] = args.name
        if args.rotation_deg:
            cfg["rotation_deg"] = args.rotation_deg
        if args.lens is not None:
            cfg["lens"] = args.lens
        if args.fov is not None:
            cfg["fov_deg"] = args.fov
        if args.cam_type:
            cfg["cam_type"] = args.cam_type
        if args.ortho_scale is not None:
            cfg["ortho_scale"] = args.ortho_scale
        if dof:
            cfg["dof"] = dof
        if args.activate:
            cfg["activate"] = True
        if len(cfg) > (2 if args.name else 1):
            ops.append(cfg)

    has_move = any(
        [
            args.location and not args.create,
            args.delta,
            args.dolly,
            args.truck,
            args.pedestal,
            args.pan,
            args.tilt,
            args.roll,
            args.orbit_target,
            args.aim and not args.create,
        ]
    )
    if has_move:
        mv: dict[str, Any] = {
            "op": "camera.move",
            "dolly": args.dolly,
            "truck": args.truck,
            "pedestal": args.pedestal,
            "pan_deg": args.pan,
            "tilt_deg": args.tilt,
            "roll_deg": args.roll,
        }
        if args.name:
            mv["name"] = args.name
        if args.location and not args.create:
            mv["location"] = args.location
        if args.delta:
            mv["delta"] = args.delta
        if args.orbit_target:
            mv["orbit_target"] = _parse_target(args.orbit_target)
            mv["orbit_azimuth_deg"] = args.orbit_azimuth
            mv["orbit_elevation_deg"] = args.orbit_elevation
            if args.orbit_distance is not None:
                mv["orbit_distance"] = args.orbit_distance
        if args.aim and not args.create:
            mv["aim"] = _parse_target(args.aim)
        ops.append(mv)

    if args.frame:
        fr: dict[str, Any] = {"op": "camera.frame", "objects": args.frame, "margin": args.frame_margin}
        if args.name:
            fr["name"] = args.name
        if args.lens is not None:
            fr["lens"] = args.lens
        ops.append(fr)

    if args.render:
        rstep: dict[str, Any] = {"op": "render.still", "output_path": str(args.render)}
        if args.name:
            rstep["camera"] = args.name
        if args.engine:
            rstep["engine"] = args.engine
        if args.width:
            rstep["width"] = args.width
        if args.height:
            rstep["height"] = args.height
        if args.samples:
            rstep["samples"] = args.samples
        ops.append(rstep)

    if not ops:
        raise CheckError(
            "EMPTY_CAMERA_OP", "Specify at least one camera change, --create, --frame or --render", "blocked"
        )

    code, env = _execute_ops(
        ops,
        blend_file=args.blend,
        session=args.session,
        save_out=args.out,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu or bool(args.render),
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_render(args) -> int:
    rkw: dict[str, Any] = {}
    for k, v in (
        ("engine", args.engine),
        ("device", args.device),
        ("width", args.width),
        ("height", args.height),
        ("percentage", args.percentage),
        ("samples", args.samples),
        ("denoise", args.denoise),
        ("transparent", args.transparent),
        ("view_transform", args.view_transform),
        ("look", args.look),
        ("exposure", args.exposure),
    ):
        if v is not None:
            rkw[k] = v

    if args.all_cameras:
        step = {"op": "render.multiview", "output_dir": str(args.out), **rkw}
        if args.frame is not None:
            step["frame"] = args.frame
    elif args.start is not None or args.end is not None:
        step = {"op": "render.animation", "output_dir": str(args.out), "frame_step": args.step, **rkw}
        if args.start is not None:
            step["frame_start"] = args.start
        if args.end is not None:
            step["frame_end"] = args.end
        if args.camera:
            step["camera"] = args.camera
    else:
        step = {"op": "render.still", "output_path": str(args.out), **rkw}
        if args.frame is not None:
            step["frame"] = args.frame
        if args.camera:
            step["camera"] = args.camera

    code, env = _execute_ops(
        [step],
        blend_file=args.blend,
        session=args.session,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu or (args.engine in (None, "cycles", "eevee")),
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_object(args) -> int:
    op = args.op
    if op == "create":
        if not args.kind:
            raise CheckError("MISSING_KIND", "--kind is required for object create", "blocked")
        step: dict[str, Any] = {"op": "object.create", "kind": args.kind}
        if args.name:
            step["name"] = args.name
        if args.location:
            step["location"] = args.location
        if args.rotation_deg:
            step["rotation_deg"] = args.rotation_deg
        if args.scale:
            step["scale"] = args.scale
        if args.collection:
            step["collection"] = args.collection
        if args.params:
            step["params"] = _parse_json_arg(args.params, "--params")
    elif op == "transform":
        if not args.name:
            raise CheckError("MISSING_NAME", "--name is required", "blocked")
        step = {"op": "object.transform", "name": args.name, "mode": args.mode}
        if args.location:
            step["location"] = args.location
        if args.rotation_deg:
            step["rotation_deg"] = args.rotation_deg
        if args.scale:
            step["scale"] = args.scale
    elif op == "aim":
        if not args.name or not args.target:
            raise CheckError("MISSING_ARGS", "--name and --target are required for aim", "blocked")
        step = {"op": "object.aim", "name": args.name, "target": _parse_target(args.target)}
    elif op == "parent":
        if not args.name or not args.target:
            raise CheckError("MISSING_ARGS", "--name (child) and --target (parent) are required", "blocked")
        step = {"op": "object.parent", "child": args.name, "parent": args.target}
    elif op == "duplicate":
        if not args.name:
            raise CheckError("MISSING_NAME", "--name is required", "blocked")
        step = {"op": "object.duplicate", "name": args.name, "linked": args.linked}
        if args.new_name:
            step["new_name"] = args.new_name
        if args.location:
            step["location"] = args.location
        if args.collection:
            step["collection"] = args.collection
    elif op == "delete":
        if not args.name:
            raise CheckError("MISSING_NAME", "--name is required", "blocked")
        step = {"op": "object.delete", "names": [n.strip() for n in args.name.split(",")]}
    elif op == "visibility":
        if not args.name:
            raise CheckError("MISSING_NAME", "--name is required", "blocked")
        step = {"op": "object.visibility", "name": args.name}
        if args.viewport:
            step["viewport"] = args.viewport == "show"
        if args.render_vis:
            step["render"] = args.render_vis == "show"
    elif op == "apply":
        if not args.name:
            raise CheckError("MISSING_NAME", "--name is required", "blocked")
        step = {"op": "object.apply_transform", "name": args.name}
    else:  # shade
        if not args.name:
            raise CheckError("MISSING_NAME", "--name is required", "blocked")
        step = {"op": "object.shade", "name": args.name, "smooth": args.smooth}

    if args.out is None and not (args.session or (args.blend is not None and str(args.blend) == "-")):
        raise CheckError("MISSING_OUT", "--out is required unless using --session or '-'", "blocked")
    code, env = _execute_ops(
        [step],
        blend_file=args.blend,
        session=args.session,
        save_out=args.out,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_light(args) -> int:
    if args.op == "world":
        step: dict[str, Any] = {"op": "world.set"}
        if args.color:
            step["color"] = _parse_color(args.color)[:3]
        if args.strength is not None:
            step["strength"] = args.strength
        if args.hdri:
            step["hdri_path"] = str(args.hdri)
            step["hdri_rotation_deg"] = args.hdri_rotation
        if args.volume_density is not None:
            step["volume_density"] = args.volume_density
    else:
        step = {"op": f"light.{args.op}", "name": args.name}
        if args.light_type:
            step["light_type"] = args.light_type
        if args.location:
            step["location"] = args.location
        if args.aim:
            step["aim"] = _parse_target(args.aim)
        if args.energy is not None:
            step["energy"] = args.energy
        if args.color:
            step["color"] = _parse_color(args.color)[:3]
        if args.kelvin is not None:
            step["kelvin"] = args.kelvin
        if args.size is not None:
            step["size"] = args.size
        if args.size_y is not None:
            step["size_y"] = args.size_y

    if args.out is None and not (args.session or (args.blend is not None and str(args.blend) == "-")):
        raise CheckError("MISSING_OUT", "--out is required unless using --session or '-'", "blocked")
    code, env = _execute_ops(
        [step],
        blend_file=args.blend,
        session=args.session,
        save_out=args.out,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_material(args) -> int:
    ops: list[dict[str, Any]] = []
    if args.op == "create":
        step: dict[str, Any] = {"op": "material.create", "name": args.name}
        if args.color:
            step["base_color"] = _parse_color(args.color)
        if args.metallic is not None:
            step["metallic"] = args.metallic
        if args.roughness is not None:
            step["roughness"] = args.roughness
        if args.emission_color:
            step["emission_color"] = _parse_color(args.emission_color)
        if args.emission_strength is not None:
            step["emission_strength"] = args.emission_strength
        if args.textures:
            step["textures"] = _parse_json_arg(args.textures, "--textures")
        ops.append(step)
        if args.object_name:
            assign = {"op": "material.assign", "object_name": args.object_name, "material_name": args.name}
            if args.slot is not None:
                assign["slot_index"] = args.slot
            ops.append(assign)
    else:
        if not args.object_name:
            raise CheckError("MISSING_OBJECT", "--object is required for material assign", "blocked")
        assign = {"op": "material.assign", "object_name": args.object_name, "material_name": args.name}
        if args.slot is not None:
            assign["slot_index"] = args.slot
        ops.append(assign)

    if args.out is None and not (args.session or (args.blend is not None and str(args.blend) == "-")):
        raise CheckError("MISSING_OUT", "--out is required unless using --session or '-'", "blocked")
    code, env = _execute_ops(
        ops,
        blend_file=args.blend,
        session=args.session,
        save_out=args.out,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_modifier(args) -> int:
    if args.op == "add":
        if not args.mod_type:
            raise CheckError("MISSING_TYPE", "--type is required for modifier add", "blocked")
        step: dict[str, Any] = {
            "op": "modifier.add",
            "object_name": args.object_name,
            "mod_type": args.mod_type,
            "apply": bool(args.apply_now),
        }
        if args.name:
            step["name"] = args.name
        if args.props:
            step["props"] = _parse_json_arg(args.props, "--props")
    else:
        if not args.name:
            raise CheckError("MISSING_NAME", "--name is required for modifier apply/remove", "blocked")
        step = {"op": f"modifier.{args.op}", "object_name": args.object_name, "name": args.name}

    if args.out is None and not (args.session or (args.blend is not None and str(args.blend) == "-")):
        raise CheckError("MISSING_OUT", "--out is required unless using --session or '-'", "blocked")
    code, env = _execute_ops(
        [step],
        blend_file=args.blend,
        session=args.session,
        save_out=args.out,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_animate(args) -> int:
    op = args.op
    if op == "timeline":
        step: dict[str, Any] = {"op": "scene.timeline"}
        if args.start is not None:
            step["frame_start"] = args.start
        if args.end is not None:
            step["frame_end"] = args.end
        if args.frame is not None:
            step["frame_current"] = args.frame
        if args.fps is not None:
            step["fps"] = args.fps
    elif op == "keyframe":
        if not args.target or not args.data_path or not args.keys:
            raise CheckError("MISSING_ARGS", "--target, --path and --keys are required", "blocked")
        step = {
            "op": "keyframe.set",
            "target": args.target,
            "data_path": args.data_path,
            "keyframes": _parse_json_arg(args.keys, "--keys"),
        }
        if args.bone:
            step["bone"] = args.bone
        if args.interpolation:
            step["interpolation"] = args.interpolation
    elif op == "pose":
        if not args.target or not args.bone:
            raise CheckError("MISSING_ARGS", "--target (armature) and --bone are required", "blocked")
        step = {"op": "armature.pose", "armature_name": args.target, "bone_name": args.bone}
        if args.location:
            step["location"] = args.location
        if args.rotation_deg:
            step["rotation_deg"] = args.rotation_deg
    elif op == "constraint":
        if not args.target or not args.constraint_type:
            raise CheckError("MISSING_ARGS", "--target and --constraint-type are required", "blocked")
        step = {"op": "constraint.add", "object_name": args.target, "constraint_type": args.constraint_type}
        if args.name:
            step["name"] = args.name
        if args.bone:
            step["bone"] = args.bone
        if args.constraint_target:
            step["target"] = args.constraint_target
    else:  # marker
        if not args.name or args.frame is None:
            raise CheckError("MISSING_ARGS", "--name and --frame are required for marker", "blocked")
        step = {"op": "scene.marker", "name": args.name, "frame": args.frame}
        if args.camera:
            step["camera"] = args.camera

    if args.out is None and not (args.session or (args.blend is not None and str(args.blend) == "-")):
        raise CheckError("MISSING_OUT", "--out is required unless using --session or '-'", "blocked")
    code, env = _execute_ops(
        [step],
        blend_file=args.blend,
        session=args.session,
        save_out=args.out,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_convert(args) -> int:
    src = Path(args.input).expanduser().resolve()
    dst = Path(args.output).expanduser().resolve()
    if not src.is_file():
        raise CheckError("INPUT_NOT_FOUND", f"Input file not found: {src}", "blocked")

    ops: list[dict[str, Any]] = []
    blend_in = src if src.suffix.lower() == ".blend" else None
    if blend_in is None:
        ops.append({"op": "io.import", "path": str(src), "clear_scene": True})

    if dst.suffix.lower() == ".blend":
        ops.append({"op": "io.save_blend", "path": str(dst), "pack_resources": bool(args.pack)})
    else:
        exp: dict[str, Any] = {"op": "io.export", "path": str(dst)}
        if args.objects:
            exp["objects"] = args.objects
        ops.append(exp)

    code, env = _execute_ops(
        ops,
        blend_file=blend_in,
        session=args.session,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_save(args) -> int:
    code, env = _execute_ops(
        [],
        session=True,
        save_out=args.out,
        pack_resources=args.pack,
        compress=args.compress,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_daemon(args) -> int:
    if args.op == "status":
        res = daemon_status()
        print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
        return EXIT_OK
    if args.op == "stop":
        res = stop_daemon()
        print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
        return EXIT_OK
    res = start_daemon(blender_bin=args.blender, idle_timeout=args.idle_timeout, blend_file=args.blend)
    print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
    return EXIT_OK if res.get("ok") else EXIT_BLOCKED


def _cmd_place(args) -> int:
    in_session = args.session or args.blend is None or str(args.blend) == "-"
    if args.out is None and not in_session:
        raise CheckError("MISSING_OUT", "--out is required unless using --session or '-'", "blocked")
    step: dict[str, Any] = {"op": "spatial.place", "name": args.name, "gap": args.gap}
    if args.on_top_of is not None:
        step["on_top_of"] = args.on_top_of
    if args.snap_floor is not None:
        step["snap_to_floor"] = args.snap_floor
    if args.relative_to is not None:
        step["relative_to"] = args.relative_to
    if args.align is not None:
        step["align"] = args.align
    if args.offset is not None:
        step["offset"] = args.offset
    if args.face is not None:
        step["face_target"] = _parse_target(args.face)

    code, env = _execute_ops(
        [step],
        blend_file=args.blend,
        session=in_session,
        save_out=args.out,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_check(args) -> int:
    in_session = args.session or args.blend is None or str(args.blend) == "-"
    op = args.op
    if op == "bounds":
        step: dict[str, Any] = {"op": "spatial.bounds"}
        if args.objects:
            step["objects"] = args.objects
    elif op == "clash":
        step = {"op": "spatial.clash", "tolerance": args.tolerance}
        if args.objects:
            step["group_a"] = args.objects
        if args.against:
            step["group_b"] = args.against
    elif op == "clearance":
        if not args.obj_a or not args.obj_b:
            raise CheckError("MISSING_ARGS", "--a and --b are required for clearance", "blocked")
        step = {"op": "spatial.clearance", "object_a": args.obj_a, "object_b": args.obj_b}
    else:  # visibility
        step = {"op": "spatial.visibility", "check_occlusion": not args.no_occlusion}
        if args.objects:
            step["objects"] = args.objects
        if args.camera:
            step["camera"] = args.camera

    code, env = _execute_ops(
        [step],
        blend_file=args.blend,
        session=in_session,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    if code == EXIT_OK and env.get("steps"):
        print(json.dumps(env["steps"][0]["result"], ensure_ascii=False, separators=(",", ":")))
    else:
        print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_look(args) -> int:
    in_session = args.session or args.blend is None or str(args.blend) == "-"
    target: Any = None
    if args.target:
        target = _parse_target(args.target[0]) if len(args.target) == 1 else list(args.target)

    if args.turntable:
        if target is None:
            raise CheckError("MISSING_TARGET", "--target is required for --turntable", "blocked")
        step: dict[str, Any] = {
            "op": "look.turntable",
            "target": target,
            "output_path": str(args.out),
            "count": args.turntable,
            "elevation_deg": args.elevation,
            "mode": args.mode,
            "lens": args.lens,
            "margin": args.margin,
            "samples": args.samples,
            "labels": not args.no_labels,
        }
        if args.width:
            step["tile_width"] = args.width
        if args.height:
            step["tile_height"] = args.height
        if args.frame is not None:
            step["frame"] = args.frame
    elif args.sheet or args.cameras or (target is None):
        step = {
            "op": "look.sheet",
            "output_path": str(args.out),
            "mode": args.mode,
            "lens": args.lens,
            "margin": args.margin,
            "samples": args.samples,
            "labels": not args.no_labels,
        }
        if args.cameras:
            step["cameras"] = args.cameras
        if target is not None:
            step["target"] = target
        if args.views:
            step["views"] = args.views
        if args.width:
            step["tile_width"] = args.width
        if args.height:
            step["tile_height"] = args.height
        if args.cols:
            step["cols"] = args.cols
        if args.frame is not None:
            step["frame"] = args.frame
    else:
        step = {
            "op": "look.at",
            "target": target,
            "output_path": str(args.out),
            "mode": args.mode,
            "lens": args.lens,
            "margin": args.margin,
            "samples": args.samples,
        }
        if args.direction:
            step["direction"] = args.direction
        if args.width:
            step["width"] = args.width
        if args.height:
            step["height"] = args.height
        if args.frame is not None:
            step["frame"] = args.frame

    code, env = _execute_ops(
        [step],
        blend_file=args.blend,
        session=in_session,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu or args.mode in ("plate", "eevee"),
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_checkpoint(args) -> int:
    op = {"op": "session.checkpoints"} if args.list else {"op": "session.checkpoint", "name": args.name}
    code, env = _execute_ops(
        [op],
        session=True,
        blender_bin=args.blender,
        timeout=args.timeout,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_rollback(args) -> int:
    code, env = _execute_ops(
        [{"op": "session.rollback", "name": args.name}],
        session=True,
        blender_bin=args.blender,
        timeout=args.timeout,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_diff(args) -> int:
    code_a, env_a = _execute_ops(
        [{"op": "scene.info", "detailed": bool(args.detailed)}],
        blend_file=args.before,
        blender_bin=args.blender,
        timeout=args.timeout,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    if code_a != EXIT_OK:
        return code_a
    code_b, env_b = _execute_ops(
        [{"op": "scene.info", "detailed": bool(args.detailed)}],
        blend_file=args.after,
        blender_bin=args.blender,
        timeout=args.timeout,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    if code_b != EXIT_OK:
        return code_b
    report = compare_scene_infos(env_a["steps"][0]["result"], env_b["steps"][0]["result"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "same": report["same"],
                    "changed_channels": report["changed_channels"],
                    "counts": {k: v for k, v in report["counts"].items() if v},
                },
                ensure_ascii=False,
            )
        )
    else:
        print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
    return EXIT_OK


def _cmd_preset(args) -> int:
    in_session = args.session or args.blend is None or str(args.blend) == "-"
    if args.out is None and not in_session:
        raise CheckError("MISSING_OUT", "--out is required unless using --session or '-'", "blocked")
    extra = _parse_json_arg(args.params, "--params")
    if extra is None:
        extra = {}
    elif not isinstance(extra, dict):
        raise CheckError("INVALID_PARAMS", "--params must be a JSON object", "blocked")
    target: Any = None
    if args.target:
        target = _parse_target(args.target[0]) if len(args.target) == 1 else list(args.target)

    if args.kind == "light":
        step: dict[str, Any] = {
            "op": "light.rig",
            "preset": args.preset_name or "three_point",
            "intensity": args.intensity,
            **extra,
        }
        if target is not None:
            step["target"] = target
        if args.kelvin is not None:
            step["kelvin"] = args.kelvin
    elif args.kind == "camera":
        if not args.preset_name or target is None:
            raise CheckError("MISSING_ARGS", "--preset and --target are required for camera preset", "blocked")
        step = {
            "op": "camera.rig",
            "preset": args.preset_name,
            "target": target,
            "frame_start": args.start,
            "frame_end": args.end,
            "lens": args.lens,
            "params": extra,
        }
        if args.name:
            step["name"] = args.name
    elif args.kind == "material":
        if not args.preset_name:
            raise CheckError("MISSING_PRESET", "--preset is required for material preset", "blocked")
        step = {"op": "material.preset", "preset": args.preset_name, **extra}
        if args.name:
            step["name"] = args.name
        if args.object_name:
            step["object_name"] = args.object_name
        if args.color:
            step["color"] = _parse_color(args.color)
    else:  # scatter
        if not args.source:
            raise CheckError("MISSING_SOURCE", "--source is required for scatter", "blocked")
        step = {
            "op": "object.scatter",
            "source": args.source,
            "mode": args.preset_name or "grid",
            "count": args.count,
            "radius": args.radius,
            "spacing": args.spacing,
            **extra,
        }

    code, env = _execute_ops(
        [step],
        blend_file=args.blend,
        session=in_session,
        save_out=args.out,
        blender_bin=args.blender,
        timeout=args.timeout,
        use_gpu=args.gpu,
        out_dir=args.out_dir,
        no_daemon=args.no_daemon,
    )
    print(json.dumps(env, ensure_ascii=False, separators=(",", ":")))
    return code


def _cmd_repl(args) -> int:
    started = start_daemon(blender_bin=args.blender, idle_timeout=args.idle_timeout, blend_file=args.blend)
    if not started.get("ok"):
        print(
            f"{started.get('status', 'error')}  {started.get('code', 'DAEMON_ERROR')} {started.get('error', '')}",
            file=sys.stderr,
        )
        return EXIT_BLOCKED if started.get("status") == "blocked" else EXIT_ERROR
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError as exc:
                print(json.dumps({"status": "blocked", "code": "INVALID_JSON", "error": str(exc)}), flush=True)
                continue
            if isinstance(req, list):
                ops, bf, in_session, save_out, use_gpu = req, None, True, None, False
            elif isinstance(req, dict) and "op" in req:
                ops, bf, in_session, save_out, use_gpu = [req], None, True, None, False
            elif isinstance(req, dict):
                ops = req.get("ops") or []
                bf = req.get("blend_file")
                in_session = bool(req.get("session", bf is None))
                save_out = req.get("save_out")
                use_gpu = bool(req.get("use_gpu", False))
            else:
                print(
                    json.dumps({"status": "blocked", "code": "INVALID_SPEC", "error": "Expected JSON object or list"}),
                    flush=True,
                )
                continue
            _, env = exec_via_daemon(
                ops,
                blend_file=bf,
                session=in_session,
                save_out=save_out,
                use_gpu=use_gpu,
                blender_bin=args.blender,
                idle_timeout=args.idle_timeout,
            )
            print(json.dumps(env, ensure_ascii=False, separators=(",", ":")), flush=True)
    finally:
        if getattr(args, "stop_on_exit", False):
            stop_daemon()
    return EXIT_OK


def main(args) -> int:
    dispatch = {
        "verbs": _cmd_verbs,
        "info": _cmd_info,
        "apply": _cmd_apply,
        "camera": _cmd_camera,
        "render": _cmd_render,
        "object": _cmd_object,
        "light": _cmd_light,
        "material": _cmd_material,
        "modifier": _cmd_modifier,
        "animate": _cmd_animate,
        "convert": _cmd_convert,
        "save": _cmd_save,
        "daemon": _cmd_daemon,
        "place": _cmd_place,
        "check": _cmd_check,
        "look": _cmd_look,
        "checkpoint": _cmd_checkpoint,
        "rollback": _cmd_rollback,
        "diff": _cmd_diff,
        "preset": _cmd_preset,
        "repl": _cmd_repl,
    }
    try:
        return dispatch[args.action](args)
    except CheckError as exc:
        print(f"blocked  {exc.code} {exc}", file=sys.stderr)
        return EXIT_BLOCKED
