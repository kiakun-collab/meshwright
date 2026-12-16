# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x lighting (POINT/SUN/SPOT/AREA + Kelvin color temperature) and world/HDRI/volume helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from meshwright.bpy_ops.objects import _link_to_collection, _require_object, _vec3, aim_object
from meshwright.errors import CheckError


def kelvin_to_rgb(kelvin: float) -> tuple[float, float, float]:
    """Convert color temperature in Kelvin (1000K-40000K) to linear RGB (0..1)."""
    t = max(1000.0, min(40000.0, float(kelvin))) / 100.0
    if t <= 66.0:
        r = 1.0
        g = max(0.0, min(1.0, (99.4708025861 * math.log(t) - 161.1195681661) / 255.0))
        b = 0.0 if t <= 19.0 else max(0.0, min(1.0, (138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0))
    else:
        r = max(0.0, min(1.0, (329.698727446 * ((t - 60.0) ** -0.1332047592)) / 255.0))
        g = max(0.0, min(1.0, (288.1221695283 * ((t - 60.0) ** -0.0755148492)) / 255.0))
        b = 1.0

    # Convert sRGB approximation to linear for Blender light color.
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (round(_lin(r), 5), round(_lin(g), 5), round(_lin(b), 5))


def _light_summary(obj: Any) -> dict[str, Any]:
    lt = obj.data
    return {
        "name": obj.name,
        "light_type": lt.type,
        "location": [round(float(v), 5) for v in obj.location],
        "rotation_deg": [round(math.degrees(float(v)), 3) for v in obj.rotation_euler],
        "energy": round(float(lt.energy), 4),
        "color": [round(float(c), 4) for c in lt.color],
        "use_shadow": bool(lt.use_shadow),
    }


def _apply_light_props(
    obj: Any,
    *,
    light_type: str | None = None,
    energy: float | None = None,
    color: list[float] | tuple[float, float, float] | None = None,
    kelvin: float | None = None,
    size: float | None = None,
    size_y: float | None = None,
    radius: float | None = None,
    angle_deg: float | None = None,
    spot_size_deg: float | None = None,
    spot_blend: float | None = None,
    use_shadow: bool | None = None,
) -> None:
    lt = obj.data
    if light_type is not None:
        t = light_type.upper()
        if t not in ("POINT", "SUN", "SPOT", "AREA"):
            raise CheckError("INVALID_LIGHT_TYPE", "light_type must be POINT, SUN, SPOT, or AREA", "blocked")
        lt.type = t
    if energy is not None:
        lt.energy = float(energy)
    if kelvin is not None:
        lt.color = kelvin_to_rgb(kelvin)
    elif color is not None:
        lt.color = _vec3(color, "color")
    if use_shadow is not None:
        lt.use_shadow = bool(use_shadow)

    if lt.type == "AREA":
        if size is not None:
            lt.size = float(size)
        if size_y is not None:
            lt.shape = "RECTANGLE"
            lt.size_y = float(size_y)
    elif lt.type in ("POINT", "SPOT"):
        if radius is not None:
            lt.shadow_soft_size = float(radius)
        if lt.type == "SPOT":
            if spot_size_deg is not None:
                lt.spot_size = math.radians(float(spot_size_deg))
            if spot_blend is not None:
                lt.spot_blend = float(spot_blend)
    elif lt.type == "SUN" and angle_deg is not None:
        lt.angle = math.radians(float(angle_deg))


def create_light(
    name: str = "Light",
    *,
    light_type: str = "AREA",
    location: list[float] | tuple[float, float, float] = (0.0, 0.0, 4.0),
    rotation_deg: list[float] | tuple[float, float, float] | None = None,
    aim: list[float] | tuple[float, float, float] | str | None = None,
    energy: float = 100.0,
    color: list[float] | tuple[float, float, float] | None = None,
    kelvin: float | None = None,
    size: float | None = None,
    size_y: float | None = None,
    radius: float | None = None,
    angle_deg: float | None = None,
    spot_size_deg: float | None = None,
    spot_blend: float | None = None,
    use_shadow: bool = True,
    collection: str | None = None,
) -> dict[str, Any]:
    """Create a POINT, SUN, SPOT or AREA light."""
    import bpy

    t = light_type.upper()
    if t not in ("POINT", "SUN", "SPOT", "AREA"):
        raise CheckError("INVALID_LIGHT_TYPE", "light_type must be POINT, SUN, SPOT, or AREA", "blocked")
    lt_data = bpy.data.lights.new(name=name, type=t)
    lt_obj = bpy.data.objects.new(name=name, object_data=lt_data)
    bpy.context.scene.collection.objects.link(lt_obj)
    _link_to_collection(lt_obj, collection)

    lt_obj.location = _vec3(location, "location")
    if rotation_deg is not None:
        lt_obj.rotation_euler = tuple(math.radians(a) for a in _vec3(rotation_deg, "rotation_deg"))
    elif aim is not None:
        bpy.context.view_layer.update()
        aim_object(lt_obj.name, aim, track_axis="-Z", up_axis="Y")

    _apply_light_props(
        lt_obj,
        energy=energy,
        color=color,
        kelvin=kelvin,
        size=size,
        size_y=size_y,
        radius=radius,
        angle_deg=angle_deg,
        spot_size_deg=spot_size_deg,
        spot_blend=spot_blend,
        use_shadow=use_shadow,
    )
    return _light_summary(lt_obj)


def configure_light(
    name: str,
    *,
    light_type: str | None = None,
    location: list[float] | tuple[float, float, float] | None = None,
    rotation_deg: list[float] | tuple[float, float, float] | None = None,
    aim: list[float] | tuple[float, float, float] | str | None = None,
    energy: float | None = None,
    color: list[float] | tuple[float, float, float] | None = None,
    kelvin: float | None = None,
    size: float | None = None,
    size_y: float | None = None,
    radius: float | None = None,
    angle_deg: float | None = None,
    spot_size_deg: float | None = None,
    spot_blend: float | None = None,
    use_shadow: bool | None = None,
) -> dict[str, Any]:
    """Modify an existing light's position, aim, energy, color/kelvin and shape."""
    import bpy

    obj = _require_object(name)
    if obj.type != "LIGHT":
        raise CheckError("NOT_A_LIGHT", f"Object is not a light: {name}", "blocked")
    if location is not None:
        obj.location = _vec3(location, "location")
    if rotation_deg is not None:
        obj.rotation_euler = tuple(math.radians(a) for a in _vec3(rotation_deg, "rotation_deg"))
    if aim is not None:
        bpy.context.view_layer.update()
        aim_object(obj.name, aim, track_axis="-Z", up_axis="Y")
    _apply_light_props(
        obj,
        light_type=light_type,
        energy=energy,
        color=color,
        kelvin=kelvin,
        size=size,
        size_y=size_y,
        radius=radius,
        angle_deg=angle_deg,
        spot_size_deg=spot_size_deg,
        spot_blend=spot_blend,
        use_shadow=use_shadow,
    )
    return _light_summary(obj)


def configure_world(
    *,
    name: str | None = None,
    color: list[float] | tuple[float, float, float] | None = None,
    strength: float | None = None,
    hdri_path: str | Path | None = None,
    hdri_rotation_deg: float = 0.0,
    volume_density: float | None = None,
    volume_color: list[float] | tuple[float, float, float] | None = None,
    volume_anisotropy: float = 0.0,
) -> dict[str, Any]:
    """Configure scene world background color, HDRI environment texture and optional volume scatter."""
    import bpy

    sc = bpy.context.scene
    if name is not None:
        world = bpy.data.worlds.get(name) or bpy.data.worlds.new(name)
        sc.world = world
    elif sc.world is None:
        sc.world = bpy.data.worlds.new("World")
    world = sc.world
    if hasattr(world, "use_nodes"):
        world.use_nodes = True
    nt = world.node_tree
    nodes, links = nt.nodes, nt.links

    out = next((n for n in nodes if n.type == "OUTPUT_WORLD"), None)
    if out is None:
        out = nodes.new("ShaderNodeOutputWorld")
    bg = next((n for n in nodes if n.type == "BACKGROUND"), None)
    if bg is None:
        bg = nodes.new("ShaderNodeBackground")
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    if color is not None:
        r, g, b = _vec3(color, "color")
        bg.inputs["Color"].default_value = (r, g, b, 1.0)
    if strength is not None:
        bg.inputs["Strength"].default_value = float(strength)

    if hdri_path is not None:
        hp = Path(hdri_path).expanduser().resolve()
        if not hp.is_file():
            raise CheckError("HDRI_NOT_FOUND", f"HDRI image not found: {hp}", "blocked")
        tex_coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(float(hdri_rotation_deg)))
        env = nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hp), check_existing=True)
        links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        links.new(env.outputs["Color"], bg.inputs["Color"])

    if volume_density is not None:
        if float(volume_density) <= 0.0:
            for lk in list(out.inputs["Volume"].links):
                links.remove(lk)
        else:
            vol = next((n for n in nodes if n.type == "VOLUME_SCATTER"), None) or nodes.new("ShaderNodeVolumeScatter")
            vol.inputs["Density"].default_value = float(volume_density)
            vol.inputs["Anisotropy"].default_value = float(volume_anisotropy)
            if volume_color is not None:
                vr, vg, vb = _vec3(volume_color, "volume_color")
                vol.inputs["Color"].default_value = (vr, vg, vb, 1.0)
            links.new(vol.outputs["Volume"], out.inputs["Volume"])

    return {
        "world": world.name,
        "strength": round(float(bg.inputs["Strength"].default_value), 4),
        "hdri": str(Path(hdri_path).resolve()) if hdri_path else None,
        "volume_density": float(volume_density) if volume_density is not None else None,
    }
