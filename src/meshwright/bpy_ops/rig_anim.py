# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x armatures, posing, skin binding, constraints, slotted-action keyframes and shape keys."""

from __future__ import annotations

import math
from typing import Any

from meshwright.bpy_ops.objects import _link_to_collection, _require_object, _select_objects, _vec3
from meshwright.errors import CheckError


def create_armature(
    name: str,
    bones: list[dict[str, Any]],
    *,
    location: list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    collection: str | None = None,
) -> dict[str, Any]:
    """Create an armature object and build its edit-bone hierarchy."""
    import bpy

    if not bones:
        raise CheckError("EMPTY_BONES", "bones list must not be empty", "blocked")
    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    _link_to_collection(arm_obj, collection)
    arm_obj.location = _vec3(location, "location")

    override = _select_objects([arm_obj], arm_obj)
    with bpy.context.temp_override(**override):
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            ebones = arm_data.edit_bones
            for idx, bspec in enumerate(bones):
                bname = bspec.get("name")
                if not bname:
                    raise CheckError("INVALID_BONE_SPEC", f"bones[{idx}] missing 'name'", "blocked")
                eb = ebones.new(str(bname))
                parent_name = bspec.get("parent")
                if parent_name:
                    par = ebones.get(str(parent_name))
                    if par is None:
                        raise CheckError("PARENT_BONE_NOT_FOUND", f"Parent bone not found: {parent_name}", "blocked")
                    eb.parent = par
                    eb.head = _vec3(bspec["head"], "head") if "head" in bspec else par.tail.copy()
                    eb.use_connect = bool(bspec.get("use_connect", "head" not in bspec))
                else:
                    eb.head = _vec3(bspec.get("head", (0.0, 0.0, 0.0)), "head")
                eb.tail = _vec3(bspec.get("tail", (eb.head[0], eb.head[1], eb.head[2] + 0.25)), "tail")
                if "roll_deg" in bspec:
                    eb.roll = math.radians(float(bspec["roll_deg"]))
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

    return {"name": arm_obj.name, "bones": [b.name for b in arm_data.bones]}


def pose_bone(
    armature_name: str,
    bone_name: str,
    *,
    location: list[float] | tuple[float, float, float] | None = None,
    rotation_deg: list[float] | tuple[float, float, float] | None = None,
    rotation_quat: list[float] | tuple[float, float, float, float] | None = None,
    scale: list[float] | tuple[float, float, float] | float | None = None,
    mode: str = "set",
) -> dict[str, Any]:
    """Pose a bone on an armature (set or delta transform)."""
    from mathutils import Euler, Quaternion, Vector

    arm = _require_object(armature_name)
    if arm.type != "ARMATURE":
        raise CheckError("NOT_AN_ARMATURE", f"Object is not an armature: {armature_name}", "blocked")
    pb = arm.pose.bones.get(bone_name)
    if pb is None:
        raise CheckError("BONE_NOT_FOUND", f"Pose bone '{bone_name}' not found on {armature_name}", "blocked")

    if location is not None:
        v = Vector(_vec3(location, "location"))
        pb.location = v if mode == "set" else pb.location + v
    if rotation_quat is not None:
        if len(rotation_quat) != 4:
            raise CheckError("INVALID_QUATERNION", "rotation_quat must be [w, x, y, z]", "blocked")
        q = Quaternion(tuple(float(x) for x in rotation_quat)).normalized()
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = q if mode == "set" else (q @ pb.rotation_quaternion).normalized()
    elif rotation_deg is not None:
        rad = tuple(math.radians(a) for a in _vec3(rotation_deg, "rotation_deg"))
        if pb.rotation_mode == "QUATERNION":
            q = Euler(rad, "XYZ").to_quaternion()
            pb.rotation_quaternion = q if mode == "set" else (q @ pb.rotation_quaternion).normalized()
        else:
            if mode == "set":
                pb.rotation_euler = Euler(rad, pb.rotation_mode)
            else:
                pb.rotation_euler = Euler(
                    (pb.rotation_euler[0] + rad[0], pb.rotation_euler[1] + rad[1], pb.rotation_euler[2] + rad[2]),
                    pb.rotation_mode,
                )
    if scale is not None:
        s = (float(scale), float(scale), float(scale)) if isinstance(scale, (int, float)) else _vec3(scale, "scale")
        pb.scale = s if mode == "set" else (pb.scale[0] * s[0], pb.scale[1] * s[1], pb.scale[2] * s[2])

    return {
        "armature": arm.name,
        "bone": pb.name,
        "location": [round(float(v), 5) for v in pb.location],
        "rotation_mode": pb.rotation_mode,
        "rotation_quaternion": [round(float(v), 5) for v in pb.rotation_quaternion],
    }


def bind_armature(
    mesh_name: str,
    armature_name: str,
    *,
    method: str = "automatic",
) -> dict[str, Any]:
    """Parent a mesh to an armature with automatic, envelope or empty weights."""
    import bpy

    mesh_obj = _require_object(mesh_name)
    arm_obj = _require_object(armature_name)
    if mesh_obj.type != "MESH":
        raise CheckError("NOT_A_MESH", f"Object is not a mesh: {mesh_name}", "blocked")
    if arm_obj.type != "ARMATURE":
        raise CheckError("NOT_AN_ARMATURE", f"Object is not an armature: {armature_name}", "blocked")

    type_map = {
        "automatic": "ARMATURE_AUTO",
        "envelope": "ARMATURE_ENVELOPE",
        "empty": "ARMATURE_NAME",
    }
    ptype = type_map.get(method.lower())
    if ptype is None:
        raise CheckError("INVALID_BIND_METHOD", f"method must be one of {sorted(type_map)}", "blocked")

    override = _select_objects([mesh_obj, arm_obj], arm_obj)
    with bpy.context.temp_override(**override):
        bpy.ops.object.parent_set(type=ptype)

    return {
        "mesh": mesh_obj.name,
        "armature": arm_obj.name,
        "method": method.lower(),
        "vertex_groups": [g.name for g in mesh_obj.vertex_groups],
    }


def add_constraint(
    object_name: str,
    constraint_type: str,
    *,
    name: str | None = None,
    bone: str | None = None,
    target: str | None = None,
    subtarget: str | None = None,
    props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add an object or pose-bone constraint (TRACK_TO, DAMPED_TRACK, COPY_TRANSFORMS, FOLLOW_PATH, IK, ...)."""
    obj = _require_object(object_name)
    owner: Any = obj
    if bone is not None:
        if obj.type != "ARMATURE":
            raise CheckError("NOT_AN_ARMATURE", f"bone specified but {object_name} is not an armature", "blocked")
        owner = obj.pose.bones.get(bone)
        if owner is None:
            raise CheckError("BONE_NOT_FOUND", f"Pose bone '{bone}' not found on {object_name}", "blocked")

    ctype = constraint_type.upper()
    try:
        con = owner.constraints.new(type=ctype)
    except TypeError as exc:
        raise CheckError(
            "INVALID_CONSTRAINT_TYPE", f"Unsupported constraint '{constraint_type}': {exc}", "blocked"
        ) from exc
    if name:
        con.name = name
    if target is not None and hasattr(con, "target"):
        con.target = _require_object(target)
    if subtarget is not None and hasattr(con, "subtarget"):
        con.subtarget = str(subtarget)
    for key, val in (props or {}).items():
        if not hasattr(con, key):
            raise CheckError("INVALID_CONSTRAINT_PROP", f"Constraint {ctype} has no attribute '{key}'", "blocked")
        setattr(con, key, val)

    return {
        "object": obj.name,
        "bone": bone,
        "name": con.name,
        "type": con.type,
        "target": con.target.name if getattr(con, "target", None) else None,
    }


def remove_constraint(object_name: str, name: str, *, bone: str | None = None) -> dict[str, Any]:
    """Remove an object or pose-bone constraint."""
    obj = _require_object(object_name)
    owner: Any = obj.pose.bones.get(bone) if bone else obj
    if owner is None:
        raise CheckError("BONE_NOT_FOUND", f"Pose bone '{bone}' not found on {object_name}", "blocked")
    con = owner.constraints.get(name)
    if con is None:
        raise CheckError("CONSTRAINT_NOT_FOUND", f"Constraint '{name}' not found", "blocked")
    owner.constraints.remove(con)
    return {"object": obj.name, "bone": bone, "removed": name}


def set_keyframes(
    target: str,
    data_path: str,
    keyframes: list[dict[str, Any]],
    *,
    bone: str | None = None,
    interpolation: str | None = None,
) -> dict[str, Any]:
    """Insert keyframes on an object, camera/light data, or pose bone using Blender 5.x slotted actions.

    Each entry in ``keyframes`` is ``{"frame": 1, "value": ...}``.
    ``data_path`` may start with ``data.`` (e.g. ``data.lens`` or ``data.energy``) to animate the object's data block.
    """
    from mathutils import Euler

    if not keyframes:
        raise CheckError("EMPTY_KEYFRAMES", "keyframes list must not be empty", "blocked")
    obj = _require_object(target)

    # Determine which datablock/struct receives setattr + keyframe_insert.
    if bone is not None:
        if obj.type != "ARMATURE":
            raise CheckError("NOT_AN_ARMATURE", f"{target} is not an armature", "blocked")
        struct: Any = obj.pose.bones.get(bone)
        if struct is None:
            raise CheckError("BONE_NOT_FOUND", f"Pose bone '{bone}' not found on {target}", "blocked")
        attr = data_path
        anim_owner: Any = obj
    elif data_path.startswith("data."):
        struct = obj.data
        attr = data_path[len("data.") :]
        anim_owner = obj.data
    else:
        struct = obj
        attr = data_path
        anim_owner = obj

    is_deg = attr == "rotation_deg"
    rot_mode = getattr(struct, "rotation_mode", "XYZ")
    if is_deg:
        actual_attr = "rotation_quaternion" if rot_mode == "QUATERNION" else "rotation_euler"
    else:
        actual_attr = attr
    if not hasattr(struct, actual_attr):
        raise CheckError("INVALID_DATA_PATH", f"{target} has no animatable property '{data_path}'", "blocked")

    frames_written: list[float] = []
    for entry in keyframes:
        if "frame" not in entry or "value" not in entry:
            raise CheckError("INVALID_KEYFRAME", "Each keyframe needs 'frame' and 'value'", "blocked")
        frame = float(entry["frame"])
        val = entry["value"]
        if is_deg:
            rad = tuple(math.radians(float(a)) for a in val)
            if actual_attr == "rotation_quaternion":
                setattr(struct, actual_attr, Euler(rad, "XYZ").to_quaternion())
            else:
                setattr(struct, actual_attr, Euler(rad, rot_mode))
        elif actual_attr == "rotation_quaternion":
            struct.rotation_mode = "QUATERNION"
            setattr(struct, actual_attr, tuple(float(x) for x in val))
        else:
            setattr(struct, actual_attr, tuple(float(x) for x in val) if isinstance(val, list) else val)
        struct.keyframe_insert(data_path=actual_attr, frame=frame)
        frames_written.append(frame)

    if interpolation is not None:
        from bpy_extras import anim_utils

        interp = interpolation.upper()
        ad = getattr(anim_owner, "animation_data", None)
        if ad and ad.action and ad.action_slot:
            bag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)
            if bag is not None:
                full_path = f'pose.bones["{bone}"].{actual_attr}' if bone else actual_attr
                for fc in bag.fcurves:
                    if fc.data_path == full_path:
                        for kp in fc.keyframe_points:
                            kp.interpolation = interp

    return {
        "target": obj.name,
        "bone": bone,
        "data_path": data_path,
        "frames": frames_written,
        "interpolation": interpolation.upper() if interpolation else None,
    }


def set_shape_key_value(
    object_name: str,
    key_name: str,
    value: float,
    *,
    frame: float | None = None,
) -> dict[str, Any]:
    """Set (and optionally keyframe) a shape key's evaluation value."""
    obj = _require_object(object_name)
    sk = getattr(obj.data, "shape_keys", None)
    if sk is None or key_name not in sk.key_blocks:
        raise CheckError("SHAPE_KEY_NOT_FOUND", f"Shape key '{key_name}' not found on {object_name}", "blocked")
    kb = sk.key_blocks[key_name]
    kb.value = float(value)
    if frame is not None:
        kb.keyframe_insert(data_path="value", frame=float(frame))
    return {"object": obj.name, "shape_key": kb.name, "value": round(float(kb.value), 5), "frame": frame}
