# SPDX-License-Identifier: GPL-3.0-or-later
"""High-level Blender 5.x film & studio presets: light.rig, camera.rig, material.preset and object.scatter."""

from __future__ import annotations

import math
import random
from typing import Any

from meshwright.bpy_ops.camera import create_camera
from meshwright.bpy_ops.lighting import configure_world, create_light
from meshwright.bpy_ops.materials import _rgba, assign_material, build_shader_graph, create_material
from meshwright.bpy_ops.objects import (
    _link_to_collection,
    _require_object,
    _vec3,
    create_object,
    duplicate_object,
    parent_object,
)
from meshwright.bpy_ops.rig_anim import add_constraint, set_keyframes
from meshwright.bpy_ops.scene_ops import scene_marker
from meshwright.bpy_ops.spatial import _group_bbox, _resolve_objects, _world_bbox
from meshwright.errors import CheckError

_VALID_LIGHT_PRESETS = ("three_point", "top_chiaroscuro", "rim_silhouette", "softbox_studio", "daylight_sun")
_VALID_CAMERA_PRESETS = ("dolly_shot", "orbit_shot", "pan_sweep", "ots_pair", "follow_path")


def _resolve_target_bounds(target: Any) -> tuple[tuple[float, float, float], float]:
    import bpy
    from mathutils import Vector

    bpy.context.view_layer.update()
    if target is None:
        objs = _resolve_objects(None, mesh_only=True)
        if not objs:
            return (0.0, 0.0, 0.0), 1.5
        box = _group_bbox(objs)
        return tuple(box["center"]), max(0.5, Vector(box["size"]).length * 0.5)
    if isinstance(target, (list, tuple)) and len(target) == 3 and all(isinstance(x, (int, float)) for x in target):
        return _vec3(target, "target"), 1.5
    objs = _resolve_objects(target)
    if not objs:
        raise CheckError("EMPTY_SELECTION", "No target objects found for preset rig", "blocked")
    box = _group_bbox(objs)
    return tuple(box["center"]), max(0.3, Vector(box["size"]).length * 0.5)


def light_rig(
    preset: str = "three_point",
    *,
    target: Any = None,
    intensity: float = 1.0,
    kelvin: float | None = None,
    collection: str | None = "Lighting",
    clear_existing: bool = False,
) -> dict[str, Any]:
    """Build a complete production lighting rig auto-scaled to the target bounding box.

    Presets: ``three_point``, ``top_chiaroscuro``, ``rim_silhouette``, ``softbox_studio``, ``daylight_sun``.
    """
    import bpy

    p = preset.lower()
    if p not in _VALID_LIGHT_PRESETS:
        raise CheckError(
            "INVALID_LIGHT_PRESET",
            f"Unknown light.rig preset '{preset}' (use {', '.join(_VALID_LIGHT_PRESETS)})",
            "blocked",
        )

    (cx, cy, cz), radius = _resolve_target_bounds(target)

    if clear_existing:
        for obj in [o for o in list(bpy.context.scene.objects) if o.type == "LIGHT"]:
            bpy.data.objects.remove(obj, do_unlink=True)

    center = [cx, cy, cz]
    dist = max(2.0, radius * 2.6)
    # Inverse-square power scaling so small props and 6m rooms both expose cleanly.
    power_scale = float(intensity) * (dist / 3.0) ** 2
    created: list[dict[str, Any]] = []

    if p == "three_point":
        created.append(
            create_light(
                "Rig_Key",
                light_type="AREA",
                location=[cx + dist * 0.75, cy - dist * 0.85, cz + dist * 0.75],
                aim=center,
                energy=260.0 * power_scale,
                kelvin=kelvin or 5200.0,
                size=radius * 1.4,
                collection=collection,
            )
        )
        created.append(
            create_light(
                "Rig_Fill",
                light_type="AREA",
                location=[cx - dist * 0.9, cy - dist * 0.65, cz + dist * 0.35],
                aim=center,
                energy=95.0 * power_scale,
                kelvin=6200.0,
                size=radius * 2.0,
                collection=collection,
            )
        )
        created.append(
            create_light(
                "Rig_Rim",
                light_type="SPOT",
                location=[cx - dist * 0.45, cy + dist * 0.95, cz + dist * 0.85],
                aim=center,
                energy=220.0 * power_scale,
                kelvin=6500.0,
                spot_size_deg=48.0,
                spot_blend=0.35,
                collection=collection,
            )
        )
    elif p == "top_chiaroscuro":
        # Low-key dark-cyan overhead softbox + crushed obsidian world (cinema thriller aesthetic).
        created.append(
            create_light(
                "Rig_OverheadKey",
                light_type="AREA",
                location=[cx, cy, cz + dist * 0.95],
                aim=center,
                energy=320.0 * power_scale,
                kelvin=kelvin,
                color=None if kelvin is not None else [0.68, 0.94, 1.0],
                size=radius * 1.2,
                size_y=radius * 0.45,
                collection=collection,
            )
        )
        created.append(
            create_light(
                "Rig_EdgeRim",
                light_type="AREA",
                location=[cx, cy + dist * 0.9, cz + dist * 0.65],
                aim=center,
                energy=90.0 * power_scale,
                color=[0.42, 0.78, 0.85],
                size=radius * 1.6,
                size_y=radius * 0.35,
                collection=collection,
            )
        )
        configure_world(color=[0.003, 0.006, 0.007], strength=0.4)
    elif p == "rim_silhouette":
        created.append(
            create_light(
                "Rig_BackRim",
                light_type="AREA",
                location=[cx, cy + dist * 0.95, cz + dist * 0.5],
                aim=center,
                energy=420.0 * power_scale,
                kelvin=kelvin or 5600.0,
                size=radius * 1.8,
                size_y=radius * 0.6,
                collection=collection,
            )
        )
        created.append(
            create_light(
                "Rig_FaintFill",
                light_type="AREA",
                location=[cx, cy - dist * 1.1, cz + dist * 0.25],
                aim=center,
                energy=25.0 * power_scale,
                kelvin=4800.0,
                size=radius * 2.5,
                collection=collection,
            )
        )
        configure_world(color=[0.002, 0.004, 0.005], strength=0.2)
    elif p == "softbox_studio":
        for side, tag, mult in ((1.0, "Right", 1.0), (-1.0, "Left", 0.85)):
            created.append(
                create_light(
                    f"Rig_Softbox_{tag}",
                    light_type="AREA",
                    location=[cx + side * dist * 0.85, cy - dist * 0.6, cz + dist * 0.65],
                    aim=center,
                    energy=220.0 * mult * power_scale,
                    kelvin=kelvin or 5600.0,
                    size=radius * 2.2,
                    collection=collection,
                )
            )
        created.append(
            create_light(
                "Rig_TopFill",
                light_type="AREA",
                location=[cx, cy, cz + dist * 1.1],
                aim=center,
                energy=120.0 * power_scale,
                kelvin=kelvin or 5600.0,
                size=radius * 2.6,
                collection=collection,
            )
        )
        configure_world(color=[0.08, 0.09, 0.1], strength=0.6)
    elif p == "daylight_sun":
        created.append(
            create_light(
                "Rig_Sun",
                light_type="SUN",
                location=[cx + dist, cy - dist, cz + dist * 1.5],
                aim=center,
                energy=4.0 * float(intensity),
                kelvin=kelvin or 5600.0,
                angle_deg=1.5,
                collection=collection,
            )
        )
        configure_world(color=[0.18, 0.28, 0.45], strength=0.7)
    else:
        raise CheckError(
            "INVALID_LIGHT_PRESET",
            f"Unknown light.rig preset '{preset}' (use three_point, top_chiaroscuro, rim_silhouette, "
            "softbox_studio, or daylight_sun)",
            "blocked",
        )

    return {
        "preset": p,
        "target_center": [round(v, 4) for v in center],
        "target_radius": round(radius, 4),
        "lights": [lt["name"] for lt in created],
    }


def camera_rig(
    preset: str,
    target: Any,
    *,
    name: str = "RigCam",
    frame_start: int = 1,
    frame_end: int = 48,
    lens: float = 50.0,
    distance: float | None = None,
    elevation_deg: float = 18.0,
    activate: bool = True,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate an animated cinematography camera rig in one call.

    Presets: ``dolly_shot``, ``orbit_shot``, ``pan_sweep``, ``ots_pair``, ``follow_path``.
    """
    import bpy
    from mathutils import Vector

    kw = dict(params or {})
    p = preset.lower()
    if p not in _VALID_CAMERA_PRESETS:
        raise CheckError(
            "INVALID_CAMERA_PRESET",
            f"Unknown camera.rig preset '{preset}' (use {', '.join(_VALID_CAMERA_PRESETS)})",
            "blocked",
        )
    f0, f1 = int(frame_start), int(frame_end)
    if f1 <= f0:
        raise CheckError("INVALID_FRAME_RANGE", f"frame_end ({f1}) must be > frame_start ({f0})", "blocked")

    if p == "ots_pair":
        if not isinstance(target, list) or len(target) != 2:
            raise CheckError("INVALID_OTS_TARGET", "ots_pair requires target=[actor_a, actor_b]", "blocked")
        pa = Vector(_resolve_target_bounds(target[0])[0])
        pb = Vector(_resolve_target_bounds(target[1])[0])
        axis = pb - pa
        if axis.length < 1e-4:
            raise CheckError("DEGENERATE_OTS", "The two OTS targets are at the same location", "blocked")
        fwd = axis.normalized()
        side = Vector((-fwd.y, fwd.x, 0.0))
        if side.length < 1e-4:
            side = Vector((1.0, 0.0, 0.0))
        else:
            side.normalize()
        # Keep both cameras on the same side of the 180-degree line!
        side_sign = -1.0 if kw.get("flip_side") else 1.0
        shoulder_back = float(kw.get("shoulder_back", max(0.7, axis.length * 0.35)))
        shoulder_offset = float(kw.get("shoulder_offset", max(0.35, axis.length * 0.16))) * side_sign
        eye_height = float(kw.get("height_offset", 0.05))
        ots_lens = float(kw.get("lens", 75.0 if lens == 50.0 else lens))

        pos_a = pa - fwd * shoulder_back + side * shoulder_offset + Vector((0.0, 0.0, eye_height))
        pos_b = pb + fwd * shoulder_back + side * shoulder_offset + Vector((0.0, 0.0, eye_height))
        cam_a = create_camera(f"{name}_A_to_B", location=list(pos_a), aim=list(pb), lens=ots_lens, activate=activate)
        cam_b = create_camera(f"{name}_B_to_A", location=list(pos_b), aim=list(pa), lens=ots_lens, activate=False)
        markers = []
        if kw.get("markers", True):
            mid = f0 + (f1 - f0) // 2
            scene_marker(f"{name}_ShotA", frame=f0, camera=cam_a["name"])
            scene_marker(f"{name}_ShotB", frame=mid, camera=cam_b["name"])
            markers = [f"{name}_ShotA@{f0}", f"{name}_ShotB@{mid}"]
        return {"preset": p, "cameras": [cam_a["name"], cam_b["name"]], "lens": ots_lens, "markers": markers}

    center_t, radius = _resolve_target_bounds(target)
    center = Vector(center_t)
    dist = float(distance) if distance is not None else max(2.2, radius * 3.0)
    el = math.radians(float(elevation_deg))
    interp = str(kw.get("interpolation", "BEZIER")).upper()

    if p == "dolly_shot":
        aim_empty = create_object("empty", name=f"{name}_Target", location=list(center))["name"]
        dir_v = Vector(_vec3(kw.get("direction", (0.0, -1.0, math.tan(el))), "direction")).normalized()
        d_start = float(kw.get("start_distance", dist * 1.25))
        d_end = float(kw.get("end_distance", dist * 0.75))
        p0 = center + dir_v * d_start
        p1 = center + dir_v * d_end
        cam = create_camera(name, location=list(p0), aim=list(center), lens=lens, activate=activate)
        add_constraint(
            cam["name"],
            "TRACK_TO",
            target=aim_empty,
            props={"track_axis": "TRACK_NEGATIVE_Z", "up_axis": "UP_Y"},
        )
        set_keyframes(
            cam["name"],
            "location",
            [{"frame": f0, "value": list(p0)}, {"frame": f1, "value": list(p1)}],
            interpolation=interp,
        )
        return {
            "preset": p,
            "camera": cam["name"],
            "target_empty": aim_empty,
            "frames": [f0, f1],
            "distances": [round(d_start, 3), round(d_end, 3)],
        }

    if p == "orbit_shot":
        aim_empty = create_object("empty", name=f"{name}_Target", location=list(center))["name"]
        angle_deg = float(kw.get("angle_deg", 360.0))
        start_az = math.radians(float(kw.get("start_azimuth_deg", -90.0)))
        cam_pos = center + Vector(
            (dist * math.cos(el) * math.cos(start_az), dist * math.cos(el) * math.sin(start_az), dist * math.sin(el))
        )
        cam = create_camera(name, location=list(cam_pos), aim=list(center), lens=lens, activate=activate)
        parent_object(cam["name"], aim_empty, keep_transform=True)
        add_constraint(
            cam["name"],
            "TRACK_TO",
            target=aim_empty,
            props={"track_axis": "TRACK_NEGATIVE_Z", "up_axis": "UP_Y"},
        )
        set_keyframes(
            aim_empty,
            "rotation_deg",
            [{"frame": f0, "value": [0.0, 0.0, 0.0]}, {"frame": f1, "value": [0.0, 0.0, angle_deg]}],
            interpolation=str(kw.get("interpolation", "LINEAR")).upper(),
        )
        return {
            "preset": p,
            "camera": cam["name"],
            "pivot": aim_empty,
            "frames": [f0, f1],
            "angle_deg": angle_deg,
        }

    if p == "pan_sweep":
        sweep_deg = float(kw.get("sweep_deg", 35.0))
        dir_v = Vector(_vec3(kw.get("direction", (0.0, -1.0, math.tan(el))), "direction")).normalized()
        cam_pos = center + dir_v * dist
        cam = create_camera(name, location=list(cam_pos), aim=list(center), lens=lens, activate=activate)
        cam_obj = _require_object(cam["name"])
        rx, ry, rz = (math.degrees(a) for a in cam_obj.rotation_euler)
        half = sweep_deg * 0.5
        set_keyframes(
            cam["name"],
            "rotation_deg",
            [{"frame": f0, "value": [rx, ry, rz - half]}, {"frame": f1, "value": [rx, ry, rz + half]}],
            interpolation=interp,
        )
        return {"preset": p, "camera": cam["name"], "frames": [f0, f1], "sweep_deg": sweep_deg}

    if p == "follow_path":
        aim_empty = create_object("empty", name=f"{name}_Target", location=list(center))["name"]
        path_name = kw.get("path_object")
        if path_name:
            _require_object(str(path_name))
        else:
            # Build a smooth 3-point arc path around the target.
            pts = [
                list(center + Vector((-dist * 0.7, -dist * 0.9, dist * math.sin(el)))),
                list(center + Vector((0.0, -dist, dist * math.sin(el) * 1.1))),
                list(center + Vector((dist * 0.7, -dist * 0.9, dist * math.sin(el)))),
            ]
            path_name = create_object("curve_path", name=f"{name}_Path", params={"points": pts})["name"]
        cam = create_camera(
            name,
            location=[0.0, 0.0, 0.0],
            rotation_deg=[0.0, 0.0, 0.0],
            lens=lens,
            activate=activate,
        )
        con = add_constraint(
            cam["name"],
            "FOLLOW_PATH",
            name="FollowPath",
            target=str(path_name),
            props={"use_fixed_location": True},
        )
        add_constraint(
            cam["name"],
            "TRACK_TO",
            target=aim_empty,
            props={"track_axis": "TRACK_NEGATIVE_Z", "up_axis": "UP_Y"},
        )
        cam_obj = _require_object(cam["name"])
        fp = cam_obj.constraints[con["name"]]
        fp.offset_factor = 0.0
        fp.keyframe_insert(data_path="offset_factor", frame=f0)
        fp.offset_factor = 1.0
        fp.keyframe_insert(data_path="offset_factor", frame=f1)
        # Apply requested interpolation to the constraint F-curve (Blender 5.x slotted action).
        act = cam_obj.animation_data.action if cam_obj.animation_data else None
        if act is not None:
            for layer in getattr(act, "layers", ()):
                for strip in getattr(layer, "strips", ()):
                    for bag in getattr(strip, "channelbags", ()):
                        for fc in bag.fcurves:
                            if "offset_factor" in fc.data_path:
                                for kp in fc.keyframe_points:
                                    kp.interpolation = interp
        bpy.context.view_layer.update()
        return {
            "preset": p,
            "camera": cam["name"],
            "path_object": str(path_name),
            "target_empty": aim_empty,
            "frames": [f0, f1],
        }

    raise CheckError(
        "INVALID_CAMERA_PRESET",
        f"Unknown camera.rig preset '{preset}' (use dolly_shot, orbit_shot, pan_sweep, ots_pair, or follow_path)",
        "blocked",
    )


def material_preset(
    preset: str,
    *,
    name: str | None = None,
    object_name: str | None = None,
    color: Any = None,
    scale: float = 1.0,
    roughness: float | None = None,
    emission_strength: float | None = None,
) -> dict[str, Any]:
    """Create a procedural PBR production material preset (and optionally assign it to an object).

    Presets: ``concrete``, ``brushed_metal``, ``dark_basalt``, ``frosted_glass``, ``matte_paint``,
    ``emissive_strip``, ``chrome``, ``ceramic``, ``wood``, ``crimson_chip``.
    """
    p = preset.lower()
    mat_name = name or f"Mat_{p}"
    sc = float(scale)

    if p == "concrete":
        res = build_shader_graph(
            mat_name,
            nodes=[
                {"id": "out", "type": "ShaderNodeOutputMaterial"},
                {
                    "id": "bsdf",
                    "type": "ShaderNodeBsdfPrincipled",
                    "inputs": {"Roughness": roughness if roughness is not None else 0.78},
                },
                {"id": "tc", "type": "ShaderNodeTexCoord"},
                {
                    "id": "noise",
                    "type": "ShaderNodeTexNoise",
                    "inputs": {"Scale": 4.5 * sc, "Detail": 8.0, "Roughness": 0.65},
                },
                {"id": "ramp", "type": "ShaderNodeValToRGB"},
                {"id": "bump", "type": "ShaderNodeBump", "inputs": {"Strength": 0.18, "Distance": 0.02}},
            ],
            links=[
                {"from_node": "tc", "from_socket": "Object", "to_node": "noise", "to_socket": "Vector"},
                {"from_node": "noise", "from_socket": "Fac", "to_node": "ramp", "to_socket": "Fac"},
                {"from_node": "ramp", "from_socket": "Color", "to_node": "bsdf", "to_socket": "Base Color"},
                {"from_node": "noise", "from_socket": "Fac", "to_node": "bump", "to_socket": "Height"},
                {"from_node": "bump", "from_socket": "Normal", "to_node": "bsdf", "to_socket": "Normal"},
                {"from_node": "bsdf", "from_socket": "BSDF", "to_node": "out", "to_socket": "Surface"},
            ],
        )
        import bpy

        ramp = bpy.data.materials[mat_name].node_tree.nodes["ramp"].color_ramp
        if color is not None:
            r, g, b, _a = _rgba(color, "color")
            ramp.elements[0].position, ramp.elements[0].color = 0.28, (r * 0.55, g * 0.55, b * 0.55, 1.0)
            ramp.elements[1].position, ramp.elements[1].color = (
                0.74,
                (min(1.0, r * 1.25), min(1.0, g * 1.25), min(1.0, b * 1.25), 1.0),
            )
        else:
            ramp.elements[0].position, ramp.elements[0].color = 0.28, (0.045, 0.058, 0.062, 1.0)
            ramp.elements[1].position, ramp.elements[1].color = 0.74, (0.12, 0.145, 0.15, 1.0)
    elif p == "brushed_metal":
        bm_max = float(roughness) if roughness is not None else 0.34
        bm_min = min(0.16, bm_max * 0.5)
        res = build_shader_graph(
            mat_name,
            nodes=[
                {"id": "out", "type": "ShaderNodeOutputMaterial"},
                {
                    "id": "bsdf",
                    "type": "ShaderNodeBsdfPrincipled",
                    "inputs": {"Base Color": color or "#8C9699", "Metallic": 0.95},
                },
                {"id": "tc", "type": "ShaderNodeTexCoord"},
                {"id": "map", "type": "ShaderNodeMapping", "inputs": {"Scale": [1.0 * sc, 24.0 * sc, 1.0 * sc]}},
                {"id": "noise", "type": "ShaderNodeTexNoise", "inputs": {"Scale": 12.0, "Detail": 6.0}},
                {
                    "id": "mr",
                    "type": "ShaderNodeMapRange",
                    "inputs": {"To Min": bm_min, "To Max": bm_max},
                },
                {"id": "bump", "type": "ShaderNodeBump", "inputs": {"Strength": 0.06, "Distance": 0.004}},
            ],
            links=[
                {"from_node": "tc", "from_socket": "Object", "to_node": "map", "to_socket": "Vector"},
                {"from_node": "map", "from_socket": "Vector", "to_node": "noise", "to_socket": "Vector"},
                {"from_node": "noise", "from_socket": "Fac", "to_node": "mr", "to_socket": "Value"},
                {"from_node": "mr", "from_socket": "Result", "to_node": "bsdf", "to_socket": "Roughness"},
                {"from_node": "noise", "from_socket": "Fac", "to_node": "bump", "to_socket": "Height"},
                {"from_node": "bump", "from_socket": "Normal", "to_node": "bsdf", "to_socket": "Normal"},
                {"from_node": "bsdf", "from_socket": "BSDF", "to_node": "out", "to_socket": "Surface"},
            ],
        )
    elif p == "dark_basalt":
        res = create_material(
            mat_name,
            base_color=color or "#1A2426",
            metallic=0.25,
            roughness=roughness if roughness is not None else 0.42,
            specular_ior_level=0.55,
        )
    elif p == "frosted_glass":
        res = create_material(
            mat_name,
            base_color=color or "#E8F4F5",
            metallic=0.0,
            roughness=roughness if roughness is not None else 0.18,
            ior=1.5,
            transmission_weight=0.92,
        )
    elif p == "matte_paint":
        res = create_material(
            mat_name,
            base_color=color or "#3A4A4D",
            metallic=0.0,
            roughness=roughness if roughness is not None else 0.68,
        )
    elif p == "emissive_strip":
        res = create_material(
            mat_name,
            base_color=color or "#E0FFFB",
            roughness=roughness if roughness is not None else 0.2,
            emission_color=color or "#D6FFF9",
            emission_strength=emission_strength if emission_strength is not None else 8.0,
        )
    elif p == "chrome":
        res = create_material(
            mat_name,
            base_color=color or "#E5E8EA",
            metallic=1.0,
            roughness=roughness if roughness is not None else 0.04,
        )
    elif p == "ceramic":
        res = create_material(
            mat_name,
            base_color=color or "#D8D4CC",
            metallic=0.0,
            roughness=roughness if roughness is not None else 0.22,
            coat_weight=0.65,
            coat_roughness=0.08,
        )
    elif p == "wood":
        res = build_shader_graph(
            mat_name,
            nodes=[
                {"id": "out", "type": "ShaderNodeOutputMaterial"},
                {
                    "id": "bsdf",
                    "type": "ShaderNodeBsdfPrincipled",
                    "inputs": {"Roughness": roughness if roughness is not None else 0.45},
                },
                {"id": "tc", "type": "ShaderNodeTexCoord"},
                {
                    "id": "wave",
                    "type": "ShaderNodeTexWave",
                    "inputs": {"Scale": 3.5 * sc, "Distortion": 6.0, "Detail": 4.0},
                },
                {"id": "ramp", "type": "ShaderNodeValToRGB"},
                {"id": "bump", "type": "ShaderNodeBump", "inputs": {"Strength": 0.1, "Distance": 0.01}},
            ],
            links=[
                {"from_node": "tc", "from_socket": "Object", "to_node": "wave", "to_socket": "Vector"},
                {"from_node": "wave", "from_socket": "Fac", "to_node": "ramp", "to_socket": "Fac"},
                {"from_node": "ramp", "from_socket": "Color", "to_node": "bsdf", "to_socket": "Base Color"},
                {"from_node": "wave", "from_socket": "Fac", "to_node": "bump", "to_socket": "Height"},
                {"from_node": "bump", "from_socket": "Normal", "to_node": "bsdf", "to_socket": "Normal"},
                {"from_node": "bsdf", "from_socket": "BSDF", "to_node": "out", "to_socket": "Surface"},
            ],
        )
        import bpy

        ramp = bpy.data.materials[mat_name].node_tree.nodes["ramp"].color_ramp
        if color is not None:
            r, g, b, _a = _rgba(color, "color")
            ramp.elements[0].position, ramp.elements[0].color = 0.2, (r * 0.45, g * 0.45, b * 0.45, 1.0)
            ramp.elements[1].position, ramp.elements[1].color = (
                0.8,
                (min(1.0, r * 1.15), min(1.0, g * 1.15), min(1.0, b * 1.15), 1.0),
            )
        else:
            ramp.elements[0].position, ramp.elements[0].color = 0.2, (0.09, 0.045, 0.02, 1.0)
            ramp.elements[1].position, ramp.elements[1].color = 0.8, (0.28, 0.15, 0.07, 1.0)
    elif p == "crimson_chip":
        res = create_material(
            mat_name,
            base_color=color or "#5C0A14",
            metallic=0.85,
            roughness=roughness if roughness is not None else 0.28,
            coat_weight=0.35,
        )
    else:
        raise CheckError(
            "INVALID_MATERIAL_PRESET",
            f"Unknown material.preset '{preset}' (use concrete, brushed_metal, dark_basalt, frosted_glass, "
            "matte_paint, emissive_strip, chrome, ceramic, wood, or crimson_chip)",
            "blocked",
        )

    assigned = None
    if object_name is not None:
        assign_material(object_name, mat_name)
        assigned = object_name
    return {"preset": p, "material": mat_name, "assigned_to": assigned, "details": res}


def object_scatter(
    source: str,
    *,
    mode: str = "grid",
    count: int | list[int] = 4,
    prefix: str | None = None,
    linked: bool = True,
    collection: str | None = None,
    center: list[float] | tuple[float, float, float] | None = None,
    spacing: list[float] | tuple[float, float] | float = 1.5,
    radius: float = 2.0,
    height_step: float | None = None,
    curve_object: str | None = None,
    on_surface: str | None = None,
    seed: int = 42,
    align_to_center: bool = False,
    random_rotation_z: bool = False,
    random_scale: list[float] | tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Scatter or array duplicates of an object (grid, stack, circle, curve, or surface)."""
    import bpy
    from mathutils import Vector

    src_obj = _require_object(source)
    bpy.context.view_layer.update()
    src_box = _world_bbox(src_obj)
    ctr = Vector(_vec3(center, "center")) if center is not None else Vector(src_box["center"])
    tag = prefix or f"{src_obj.name}_{mode.lower()}"
    rng = random.Random(int(seed))
    m = mode.lower()

    placements: list[tuple[Vector, float | None]] = []  # (world_loc, optional_yaw_rad)
    if m == "grid":
        if isinstance(count, list) and len(count) == 2:
            nx, ny = max(1, int(count[0])), max(1, int(count[1]))
        else:
            n = max(1, int(count))
            nx = max(1, round(math.sqrt(n)))
            ny = math.ceil(n / nx)
        sx, sy = (
            (float(spacing), float(spacing))
            if isinstance(spacing, (int, float))
            else (float(spacing[0]), float(spacing[1]))
        )
        ox = ctr.x - (nx - 1) * sx * 0.5
        oy = ctr.y - (ny - 1) * sy * 0.5
        for ix in range(nx):
            for iy in range(ny):
                placements.append((Vector((ox + ix * sx, oy + iy * sy, ctr.z)), None))
    elif m == "stack":
        n = max(1, int(count[0] if isinstance(count, list) else count))
        step_z = float(height_step) if height_step is not None else max(1e-4, float(src_box["size"][2]))
        base_loc = src_obj.location.copy()
        for i in range(1, n + 1):
            placements.append((Vector((base_loc.x, base_loc.y, base_loc.z + i * step_z)), None))
    elif m == "circle":
        n = max(1, int(count[0] if isinstance(count, list) else count))
        r = float(radius)
        for i in range(n):
            ang = 2.0 * math.pi * i / n
            pos = Vector((ctr.x + r * math.cos(ang), ctr.y + r * math.sin(ang), ctr.z))
            yaw = math.atan2(ctr.x - pos.x, -(ctr.y - pos.y)) if align_to_center else None
            placements.append((pos, yaw))
    elif m == "curve":
        if not curve_object:
            raise CheckError("MISSING_CURVE", "curve_object is required for mode='curve'", "blocked")
        cur_obj = _require_object(curve_object)
        if cur_obj.type != "CURVE":
            raise CheckError("NOT_A_CURVE", f"Object is not a curve: {curve_object}", "blocked")
        n = max(2, int(count[0] if isinstance(count, list) else count))
        sp = cur_obj.data.splines[0]
        raw_pts = (
            [cur_obj.matrix_world @ bp.co for bp in sp.bezier_points]
            if sp.type == "BEZIER"
            else [cur_obj.matrix_world @ Vector(pt.co[:3]) for pt in sp.points]
        )
        if len(raw_pts) < 2:
            raise CheckError("DEGENERATE_CURVE", f"Curve {curve_object} has fewer than 2 points", "blocked")
        seg_lens = [(raw_pts[i + 1] - raw_pts[i]).length for i in range(len(raw_pts) - 1)]
        total_len = sum(seg_lens) or 1.0
        for i in range(n):
            target_d = total_len * i / (n - 1)
            acc = 0.0
            pos = raw_pts[-1]
            for j, sl in enumerate(seg_lens):
                if acc + sl >= target_d or j == len(seg_lens) - 1:
                    u = (target_d - acc) / sl if sl > 1e-6 else 0.0
                    pos = raw_pts[j].lerp(raw_pts[j + 1], max(0.0, min(1.0, u)))
                    break
                acc += sl
            placements.append((pos, None))
    elif m == "surface":
        if not on_surface:
            raise CheckError("MISSING_SURFACE", "on_surface is required for mode='surface'", "blocked")
        surf_obj = _require_object(on_surface)
        if surf_obj.type != "MESH":
            raise CheckError("NOT_A_MESH", f"on_surface must be a MESH: {on_surface}", "blocked")
        surf_box = _world_bbox(surf_obj)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        sc = bpy.context.scene
        n = max(1, int(count[0] if isinstance(count, list) else count))
        attempts = 0
        while len(placements) < n and attempts < n * 12:
            attempts += 1
            rx = rng.uniform(surf_box["min"][0], surf_box["max"][0])
            ry = rng.uniform(surf_box["min"][1], surf_box["max"][1])
            origin = Vector((rx, ry, surf_box["top_z"] + 1.0))
            hit, loc, _norm, _idx, hit_obj, _mat = sc.ray_cast(depsgraph, origin, Vector((0.0, 0.0, -1.0)))
            if hit and hit_obj == surf_obj:
                placements.append((Vector((loc.x, loc.y, loc.z)), None))
    else:
        raise CheckError(
            "INVALID_SCATTER_MODE",
            f"Unsupported scatter mode '{mode}' (use grid, stack, circle, curve, surface)",
            "blocked",
        )

    created_names: list[str] = []
    for idx, (pos, yaw) in enumerate(placements):
        dup = duplicate_object(
            src_obj.name, new_name=f"{tag}_{idx:02d}", linked=linked, location=list(pos), collection=collection
        )
        obj = _require_object(dup["name"])
        if yaw is not None:
            obj.rotation_euler = (obj.rotation_euler[0], obj.rotation_euler[1], yaw)
        elif random_rotation_z:
            obj.rotation_euler = (obj.rotation_euler[0], obj.rotation_euler[1], rng.uniform(0.0, 2.0 * math.pi))
        if random_scale is not None and len(random_scale) == 2:
            sf = rng.uniform(float(random_scale[0]), float(random_scale[1]))
            obj.scale = (obj.scale[0] * sf, obj.scale[1] * sf, obj.scale[2] * sf)
        if m == "surface":
            bpy.context.view_layer.update()
            placed_box = _world_bbox(obj)
            obj.location.z += float(pos.z) - float(placed_box["bottom_z"])
        _link_to_collection(obj, collection)
        created_names.append(obj.name)

    bpy.context.view_layer.update()
    return {"source": src_obj.name, "mode": m, "count": len(created_names), "created": created_names}
