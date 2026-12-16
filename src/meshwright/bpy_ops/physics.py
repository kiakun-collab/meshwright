# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x physics setup (rigid body, cloth, collision, force fields) and cache baking."""

from __future__ import annotations

import math
from typing import Any

from meshwright.bpy_ops.objects import _link_to_collection, _require_object, _select_objects, _vec3
from meshwright.errors import CheckError


def add_rigidbody(
    object_name: str,
    *,
    body_type: str = "ACTIVE",
    mass: float = 1.0,
    friction: float = 0.5,
    restitution: float = 0.0,
    collision_shape: str = "CONVEX_HULL",
    kinematic: bool = False,
) -> dict[str, Any]:
    """Attach a rigid body physics simulation to an object."""
    import bpy

    obj = _require_object(object_name)
    bt = body_type.upper()
    if bt not in ("ACTIVE", "PASSIVE"):
        raise CheckError("INVALID_BODY_TYPE", "body_type must be ACTIVE or PASSIVE", "blocked")
    override = _select_objects([obj], obj)
    with bpy.context.temp_override(**override):
        bpy.ops.rigidbody.object_add(type=bt)
    rb = obj.rigid_body
    if rb is None:
        raise CheckError("PHYSICS_FAILED", f"Failed to add rigid body to {object_name}", "error")
    rb.mass = float(mass)
    rb.friction = float(friction)
    rb.restitution = float(restitution)
    rb.collision_shape = collision_shape.upper()
    rb.kinematic = bool(kinematic)
    return {
        "object": obj.name,
        "type": rb.type,
        "mass": float(rb.mass),
        "collision_shape": rb.collision_shape,
    }


def add_cloth(
    object_name: str,
    *,
    quality: int = 5,
    mass: float = 0.3,
    tension_stiffness: float | None = None,
    bending_stiffness: float | None = None,
    use_collision: bool = True,
    pin_group: str | None = None,
) -> dict[str, Any]:
    """Add and configure a Cloth modifier on a mesh object."""
    obj = _require_object(object_name)
    if obj.type != "MESH":
        raise CheckError("NOT_A_MESH", f"Cloth requires a MESH object, got {obj.type}", "blocked")
    mod = next((m for m in obj.modifiers if m.type == "CLOTH"), None) or obj.modifiers.new("Cloth", "CLOTH")
    mod.settings.quality = int(quality)
    mod.settings.mass = float(mass)
    if tension_stiffness is not None:
        mod.settings.tension_stiffness = float(tension_stiffness)
    if bending_stiffness is not None:
        mod.settings.bending_stiffness = float(bending_stiffness)
    if pin_group is not None:
        mod.settings.vertex_group_mass = str(pin_group)
    mod.collision_settings.use_collision = bool(use_collision)
    return {"object": obj.name, "modifier": mod.name, "quality": int(mod.settings.quality)}


def add_collision(
    object_name: str,
    *,
    damping: float = 0.1,
    friction: float = 0.5,
    thickness_outer: float = 0.02,
) -> dict[str, Any]:
    """Add a Collision modifier to a mesh object."""
    obj = _require_object(object_name)
    if obj.type != "MESH":
        raise CheckError("NOT_A_MESH", f"Collision requires a MESH object, got {obj.type}", "blocked")
    mod = next((m for m in obj.modifiers if m.type == "COLLISION"), None) or obj.modifiers.new("Collision", "COLLISION")
    col = obj.collision
    col.damping = float(damping)
    col.cloth_friction = float(friction)
    col.thickness_outer = float(thickness_outer)
    return {"object": obj.name, "modifier": mod.name}


def add_force_field(
    name: str = "ForceField",
    *,
    field_type: str = "WIND",
    location: list[float] | tuple[float, float, float] = (0.0, 0.0, 2.0),
    rotation_deg: list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    strength: float = 10.0,
    flow: float = 0.0,
    noise: float = 0.0,
    collection: str | None = None,
) -> dict[str, Any]:
    """Create a physics force field (FORCE, WIND, VORTEX, MAGNETIC, HARMONIC, TURBULENCE, DRAG, ...)."""
    import bpy

    loc = _vec3(location, "location")
    rot = tuple(math.radians(a) for a in _vec3(rotation_deg, "rotation_deg"))
    ft = field_type.upper()
    bpy.ops.object.effector_add(type=ft, location=loc, rotation=rot)
    obj = bpy.context.active_object
    if obj is None or obj.field is None:
        raise CheckError("PHYSICS_FAILED", f"Failed to create force field '{ft}'", "error")
    obj.name = name
    obj.field.strength = float(strength)
    obj.field.flow = float(flow)
    obj.field.noise = float(noise)
    _link_to_collection(obj, collection)
    return {"name": obj.name, "field_type": obj.field.type, "strength": float(obj.field.strength)}


def bake_physics(
    *,
    frame_start: int | None = None,
    frame_end: int | None = None,
) -> dict[str, Any]:
    """Bake physics caches across the frame range (rigid body world + point caches)."""
    import bpy

    sc = bpy.context.scene
    start = int(frame_start) if frame_start is not None else int(sc.frame_start)
    end = int(frame_end) if frame_end is not None else int(sc.frame_end)
    if end < start:
        raise CheckError("INVALID_FRAME_RANGE", f"frame_end ({end}) < frame_start ({start})", "blocked")

    if sc.rigidbody_world is not None and sc.rigidbody_world.point_cache is not None:
        sc.rigidbody_world.point_cache.frame_start = start
        sc.rigidbody_world.point_cache.frame_end = end
    # Stepping frames evaluates rigid bodies, cloth and particle caches reliably in headless mode.
    for fr in range(start, end + 1):
        sc.frame_set(fr)
    return {"frame_start": start, "frame_end": end, "frames_evaluated": end - start + 1}
