# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x camera creation, cinematography moves (dolly/truck/pedestal/pan/tilt/roll/orbit) and framing."""

from __future__ import annotations

import math
from typing import Any

from meshwright.bpy_ops.objects import _link_to_collection, _require_object, _vec3, aim_object
from meshwright.errors import CheckError


def _resolve_camera(name: str | None):
    import bpy

    if name is None:
        cam = bpy.context.scene.camera
        if cam is None:
            raise CheckError("MISSING_CAMERA", "Scene has no active camera; pass name or create one first", "blocked")
        return cam
    obj = _require_object(name)
    if obj.type != "CAMERA":
        raise CheckError("NOT_A_CAMERA", f"Object is not a camera: {name}", "blocked")
    return obj


def _camera_summary(cam_obj: Any) -> dict[str, Any]:
    import bpy

    cam = cam_obj.data
    return {
        "name": cam_obj.name,
        "active": bpy.context.scene.camera == cam_obj,
        "type": cam.type,
        "location": [round(float(v), 5) for v in cam_obj.location],
        "rotation_deg": [round(math.degrees(float(v)), 3) for v in cam_obj.rotation_euler],
        "lens": round(float(cam.lens), 3),
        "fov_deg": round(math.degrees(float(cam.angle_x)), 3),
        "sensor_width": round(float(cam.sensor_width), 3),
        "clip_start": float(cam.clip_start),
        "clip_end": float(cam.clip_end),
        "dof": {
            "enabled": bool(cam.dof.use_dof),
            "focus_object": cam.dof.focus_object.name if cam.dof.focus_object else None,
            "focus_distance": round(float(cam.dof.focus_distance), 4),
            "fstop": round(float(cam.dof.aperture_fstop), 3),
        },
    }


def _apply_camera_data(
    cam_obj: Any,
    *,
    lens: float | None = None,
    fov_deg: float | None = None,
    sensor_width: float | None = None,
    clip_start: float | None = None,
    clip_end: float | None = None,
    cam_type: str | None = None,
    ortho_scale: float | None = None,
    shift_x: float | None = None,
    shift_y: float | None = None,
    dof: dict[str, Any] | None = None,
) -> None:
    cam = cam_obj.data
    if cam_type is not None:
        ct = cam_type.upper()
        if ct not in ("PERSP", "ORTHO", "PANO"):
            raise CheckError("INVALID_CAMERA_TYPE", "cam_type must be PERSP, ORTHO, or PANO", "blocked")
        cam.type = ct
    if sensor_width is not None:
        cam.sensor_width = float(sensor_width)
    if fov_deg is not None:
        if not (0.5 < float(fov_deg) < 179.0):
            raise CheckError("INVALID_FOV", f"fov_deg must be in (0.5, 179), got {fov_deg}", "blocked")
        cam.sensor_fit = "HORIZONTAL"
        cam.lens = float(cam.sensor_width) / (2.0 * math.tan(math.radians(float(fov_deg) * 0.5)))
    elif lens is not None:
        if float(lens) <= 0:
            raise CheckError("INVALID_LENS", "lens must be > 0", "blocked")
        cam.lens = float(lens)
    if ortho_scale is not None:
        cam.ortho_scale = float(ortho_scale)
    if clip_start is not None:
        cam.clip_start = float(clip_start)
    if clip_end is not None:
        cam.clip_end = float(clip_end)
    if shift_x is not None:
        cam.shift_x = float(shift_x)
    if shift_y is not None:
        cam.shift_y = float(shift_y)
    if dof is not None:
        cam.dof.use_dof = bool(dof.get("enabled", True))
        if "focus_object" in dof:
            fo = dof["focus_object"]
            cam.dof.focus_object = None if fo is None else _require_object(fo)
        if "focus_distance" in dof and dof["focus_distance"] is not None:
            cam.dof.focus_distance = float(dof["focus_distance"])
        if "fstop" in dof and dof["fstop"] is not None:
            cam.dof.aperture_fstop = float(dof["fstop"])


def create_camera(
    name: str = "Camera",
    *,
    location: list[float] | tuple[float, float, float] = (0.0, -5.0, 2.0),
    rotation_deg: list[float] | tuple[float, float, float] | None = None,
    aim: list[float] | tuple[float, float, float] | str | None = None,
    lens: float = 50.0,
    fov_deg: float | None = None,
    sensor_width: float = 36.0,
    clip_start: float = 0.1,
    clip_end: float = 1000.0,
    cam_type: str = "PERSP",
    ortho_scale: float = 6.0,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    dof: dict[str, Any] | None = None,
    activate: bool = True,
    collection: str | None = None,
) -> dict[str, Any]:
    """Create a camera, position/aim it, configure lens/DOF and optionally activate it."""
    import bpy

    cam_data = bpy.data.cameras.new(name)
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    _link_to_collection(cam_obj, collection)

    cam_obj.location = _vec3(location, "location")
    if rotation_deg is not None:
        cam_obj.rotation_euler = tuple(math.radians(a) for a in _vec3(rotation_deg, "rotation_deg"))
    elif aim is not None:
        bpy.context.view_layer.update()
        aim_object(cam_obj.name, aim, track_axis="-Z", up_axis="Y")
    else:
        bpy.context.view_layer.update()
        aim_object(cam_obj.name, (0.0, 0.0, 0.0), track_axis="-Z", up_axis="Y")

    _apply_camera_data(
        cam_obj,
        lens=lens,
        fov_deg=fov_deg,
        sensor_width=sensor_width,
        clip_start=clip_start,
        clip_end=clip_end,
        cam_type=cam_type,
        ortho_scale=ortho_scale,
        shift_x=shift_x,
        shift_y=shift_y,
        dof=dof,
    )
    if activate:
        bpy.context.scene.camera = cam_obj
    return _camera_summary(cam_obj)


def configure_camera(
    name: str | None = None,
    *,
    location: list[float] | tuple[float, float, float] | None = None,
    rotation_deg: list[float] | tuple[float, float, float] | None = None,
    aim: list[float] | tuple[float, float, float] | str | None = None,
    lens: float | None = None,
    fov_deg: float | None = None,
    sensor_width: float | None = None,
    clip_start: float | None = None,
    clip_end: float | None = None,
    cam_type: str | None = None,
    ortho_scale: float | None = None,
    shift_x: float | None = None,
    shift_y: float | None = None,
    dof: dict[str, Any] | None = None,
    activate: bool | None = None,
) -> dict[str, Any]:
    """Update an existing camera's transform, aim, lens, sensor, clipping or DOF."""
    import bpy

    cam_obj = _resolve_camera(name)
    if location is not None:
        cam_obj.location = _vec3(location, "location")
    if rotation_deg is not None:
        cam_obj.rotation_euler = tuple(math.radians(a) for a in _vec3(rotation_deg, "rotation_deg"))
    if aim is not None:
        bpy.context.view_layer.update()
        aim_object(cam_obj.name, aim, track_axis="-Z", up_axis="Y")
    _apply_camera_data(
        cam_obj,
        lens=lens,
        fov_deg=fov_deg,
        sensor_width=sensor_width,
        clip_start=clip_start,
        clip_end=clip_end,
        cam_type=cam_type,
        ortho_scale=ortho_scale,
        shift_x=shift_x,
        shift_y=shift_y,
        dof=dof,
    )
    if activate is True:
        bpy.context.scene.camera = cam_obj
    return _camera_summary(cam_obj)


def move_camera(
    name: str | None = None,
    *,
    location: list[float] | tuple[float, float, float] | None = None,
    delta: list[float] | tuple[float, float, float] | None = None,
    dolly: float = 0.0,
    truck: float = 0.0,
    pedestal: float = 0.0,
    pan_deg: float = 0.0,
    tilt_deg: float = 0.0,
    roll_deg: float = 0.0,
    aim: list[float] | tuple[float, float, float] | str | None = None,
    orbit_target: list[float] | tuple[float, float, float] | str | None = None,
    orbit_azimuth_deg: float = 0.0,
    orbit_elevation_deg: float = 0.0,
    orbit_distance: float | None = None,
) -> dict[str, Any]:
    """Move a camera using world coordinates, local camera axes (dolly/truck/pedestal/pan/tilt/roll) or orbit."""
    import bpy
    from mathutils import Quaternion, Vector

    cam_obj = _resolve_camera(name)
    bpy.context.view_layer.update()

    if location is not None:
        cam_obj.location = Vector(_vec3(location, "location"))
    if delta is not None:
        cam_obj.location = cam_obj.location + Vector(_vec3(delta, "delta"))

    # Local camera axes: -Z forward (dolly > 0 moves forward), +X right (truck > 0 moves right), +Y up (pedestal).
    if dolly or truck or pedestal:
        rot = cam_obj.matrix_world.to_quaternion()
        forward = rot @ Vector((0.0, 0.0, -1.0))
        right = rot @ Vector((1.0, 0.0, 0.0))
        up = rot @ Vector((0.0, 1.0, 0.0))
        cam_obj.location = cam_obj.location + forward * float(dolly) + right * float(truck) + up * float(pedestal)

    # Orbit around a point or object, preserving aim onto the orbit pivot.
    if orbit_target is not None:
        pivot = (
            _require_object(orbit_target).matrix_world.translation.copy()
            if isinstance(orbit_target, str)
            else Vector(_vec3(orbit_target, "orbit_target"))
        )
        offset = cam_obj.location - pivot
        dist = offset.length if offset.length > 1e-6 else 5.0
        if orbit_distance is not None:
            dist = max(1e-4, float(orbit_distance))
        az = math.atan2(offset.y, offset.x) + math.radians(float(orbit_azimuth_deg))
        horiz = math.hypot(offset.x, offset.y)
        el = math.atan2(offset.z, horiz) + math.radians(float(orbit_elevation_deg))
        el = max(-math.pi * 0.495, min(math.pi * 0.495, el))
        cam_obj.location = pivot + Vector(
            (
                dist * math.cos(el) * math.cos(az),
                dist * math.cos(el) * math.sin(az),
                dist * math.sin(el),
            )
        )
        bpy.context.view_layer.update()
        aim_object(cam_obj.name, pivot, track_axis="-Z", up_axis="Y")

    # Apply camera-local pan (world Z yaw), tilt (camera local X pitch), roll (camera local -Z roll).
    if pan_deg or tilt_deg or roll_deg:
        bpy.context.view_layer.update()
        q = cam_obj.matrix_world.to_quaternion()
        if pan_deg:
            q = Quaternion(Vector((0.0, 0.0, 1.0)), math.radians(float(pan_deg))) @ q
        if tilt_deg:
            q = q @ Quaternion(Vector((1.0, 0.0, 0.0)), math.radians(float(tilt_deg)))
        if roll_deg:
            q = q @ Quaternion(Vector((0.0, 0.0, -1.0)), math.radians(float(roll_deg)))
        if cam_obj.rotation_mode == "QUATERNION":
            cam_obj.rotation_quaternion = q.normalized()
        else:
            cam_obj.rotation_euler = q.to_euler(cam_obj.rotation_mode)

    if aim is not None:
        bpy.context.view_layer.update()
        aim_object(cam_obj.name, aim, track_axis="-Z", up_axis="Y")

    return _camera_summary(cam_obj)


def activate_camera(name: str) -> dict[str, Any]:
    """Set the active scene camera."""
    import bpy

    cam_obj = _resolve_camera(name)
    bpy.context.scene.camera = cam_obj
    return _camera_summary(cam_obj)


def frame_objects(
    objects: list[str] | str,
    *,
    name: str | None = None,
    direction: list[float] | tuple[float, float, float] = (-0.6, -0.8, 0.45),
    margin: float = 1.25,
    lens: float | None = None,
) -> dict[str, Any]:
    """Position a camera to cleanly frame one or more objects (or a collection name)."""
    import bpy
    from mathutils import Vector

    cam_obj = _resolve_camera(name)
    names = [objects] if isinstance(objects, str) else list(objects)
    targets = []
    for item in names:
        if item in bpy.data.objects:
            targets.append(bpy.data.objects[item])
        elif item in bpy.data.collections:
            targets.extend(bpy.data.collections[item].all_objects)
        else:
            raise CheckError("OBJECT_NOT_FOUND", f"Object or collection not found: {item}", "blocked")
    if not targets:
        raise CheckError("EMPTY_SELECTION", "No objects found to frame", "blocked")

    bpy.context.view_layer.update()
    pts = []
    for obj in targets:
        if obj.bound_box:
            pts.extend(obj.matrix_world @ Vector(c) for c in obj.bound_box)
        else:
            pts.append(obj.matrix_world.translation.copy())

    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    center = (mn + mx) * 0.5
    radius = max(0.05, (mx - mn).length * 0.5)

    if lens is not None:
        cam_obj.data.lens = float(lens)
    fov = min(float(cam_obj.data.angle_x), float(cam_obj.data.angle_y))
    dist = (radius * float(margin)) / max(0.05, math.sin(fov * 0.5))

    d = Vector(_vec3(direction, "direction"))
    if d.length < 1e-6:
        raise CheckError("INVALID_DIRECTION", "direction must be non-zero", "blocked")
    cam_obj.location = center + d.normalized() * dist
    bpy.context.view_layer.update()
    aim_object(cam_obj.name, center, track_axis="-Z", up_axis="Y")
    return _camera_summary(cam_obj)
