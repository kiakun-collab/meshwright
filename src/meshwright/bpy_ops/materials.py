# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x Principled BSDF materials, PBR texture hookups and generic shader node graphs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from meshwright.bpy_ops.objects import _require_object
from meshwright.errors import CheckError

_BSDF_MAP = {
    "base_color": "Base Color",
    "metallic": "Metallic",
    "roughness": "Roughness",
    "ior": "IOR",
    "alpha": "Alpha",
    "subsurface_weight": "Subsurface Weight",
    "specular_ior_level": "Specular IOR Level",
    "transmission_weight": "Transmission Weight",
    "coat_weight": "Coat Weight",
    "coat_roughness": "Coat Roughness",
    "sheen_weight": "Sheen Weight",
    "emission_color": "Emission Color",
    "emission_strength": "Emission Strength",
}


def _rgba(val: Any, label: str) -> tuple[float, float, float, float]:
    if isinstance(val, str):
        h = val.lstrip("#")
        if len(h) == 6:
            r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
            # Convert sRGB hex to linear.
            lin = tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b))
            return (lin[0], lin[1], lin[2], 1.0)
        raise CheckError("INVALID_COLOR", f"{label}: invalid hex color '{val}'", "blocked")
    if isinstance(val, (list, tuple)) and len(val) in (3, 4):
        nums = [float(x) for x in val]
        return (nums[0], nums[1], nums[2], nums[3] if len(nums) == 4 else 1.0)
    raise CheckError("INVALID_COLOR", f"{label} must be #RRGGBB or [r, g, b(, a)]", "blocked")


def _load_image_node(nt: Any, path: str | Path, *, non_color: bool = False):
    import bpy

    img_path = Path(path).expanduser().resolve()
    if not img_path.is_file():
        raise CheckError("TEXTURE_NOT_FOUND", f"Texture file not found: {img_path}", "blocked")
    node = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(img_path), check_existing=True)
    if non_color and hasattr(img, "colorspace_settings"):
        img.colorspace_settings.name = "Non-Color"
    node.image = img
    return node


def create_material(
    name: str,
    *,
    base_color: Any = None,
    metallic: float | None = None,
    roughness: float | None = None,
    ior: float | None = None,
    alpha: float | None = None,
    subsurface_weight: float | None = None,
    specular_ior_level: float | None = None,
    transmission_weight: float | None = None,
    coat_weight: float | None = None,
    coat_roughness: float | None = None,
    sheen_weight: float | None = None,
    emission_color: Any = None,
    emission_strength: float | None = None,
    textures: dict[str, str] | None = None,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Create or update a Principled BSDF material with optional PBR image textures."""
    import bpy

    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    elif overwrite and mat.node_tree is not None:
        mat.node_tree.nodes.clear()

    if hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
    if not out.inputs["Surface"].is_linked:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    values = {
        "base_color": base_color,
        "metallic": metallic,
        "roughness": roughness,
        "ior": ior,
        "alpha": alpha,
        "subsurface_weight": subsurface_weight,
        "specular_ior_level": specular_ior_level,
        "transmission_weight": transmission_weight,
        "coat_weight": coat_weight,
        "coat_roughness": coat_roughness,
        "sheen_weight": sheen_weight,
        "emission_color": emission_color,
        "emission_strength": emission_strength,
    }
    for key, val in values.items():
        if val is None:
            continue
        sock_name = _BSDF_MAP[key]
        sock = bsdf.inputs.get(sock_name)
        if sock is None:
            continue
        if key in ("base_color", "emission_color"):
            sock.default_value = _rgba(val, key)
        else:
            sock.default_value = float(val)

    attached_textures: list[str] = []
    for channel, tex_path in (textures or {}).items():
        ch = channel.lower()
        if ch in ("base_color", "albedo", "diffuse"):
            img_node = _load_image_node(nt, tex_path, non_color=False)
            nt.links.new(img_node.outputs["Color"], bsdf.inputs["Base Color"])
        elif ch == "emission":
            img_node = _load_image_node(nt, tex_path, non_color=False)
            nt.links.new(img_node.outputs["Color"], bsdf.inputs["Emission Color"])
        elif ch in ("roughness", "metallic", "alpha"):
            img_node = _load_image_node(nt, tex_path, non_color=True)
            nt.links.new(img_node.outputs["Color"], bsdf.inputs[_BSDF_MAP[ch]])
        elif ch == "normal":
            img_node = _load_image_node(nt, tex_path, non_color=True)
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(img_node.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        elif ch == "bump":
            img_node = _load_image_node(nt, tex_path, non_color=True)
            bump = nt.nodes.new("ShaderNodeBump")
            nt.links.new(img_node.outputs["Color"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        else:
            raise CheckError("INVALID_TEXTURE_CHANNEL", f"Unsupported texture channel: {channel}", "blocked")
        attached_textures.append(ch)

    return {
        "name": mat.name,
        "nodes": len(nt.nodes),
        "textures": attached_textures,
    }


def assign_material(
    object_name: str,
    material_name: str,
    *,
    slot_index: int | None = None,
    clear_slots: bool = False,
) -> dict[str, Any]:
    """Assign a material to an object (or replace a specific material slot)."""
    import bpy

    obj = _require_object(object_name)
    if not hasattr(obj.data, "materials"):
        raise CheckError(
            "NO_MATERIAL_SLOTS", f"Object {object_name} ({obj.type}) does not support materials", "blocked"
        )
    mat = bpy.data.materials.get(material_name)
    if mat is None:
        raise CheckError("MATERIAL_NOT_FOUND", f"Material not found: {material_name}", "blocked")

    mats = obj.data.materials
    if clear_slots:
        mats.clear()
    if slot_index is None:
        if len(mats) == 0:
            mats.append(mat)
        else:
            mats[0] = mat
    else:
        idx = int(slot_index)
        while len(mats) <= idx:
            mats.append(None)
        mats[idx] = mat
    return {"object": obj.name, "materials": [m.name if m else None for m in mats]}


def _set_socket_value(sock: Any, val: Any) -> None:
    if isinstance(val, str) and val.startswith("#"):
        sock.default_value = _rgba(val, sock.name)
    elif isinstance(val, (list, tuple)):
        if len(val) == 3 and hasattr(sock, "default_value") and len(sock.default_value) == 4:
            sock.default_value = (float(val[0]), float(val[1]), float(val[2]), 1.0)
        else:
            sock.default_value = tuple(float(x) for x in val)
    else:
        sock.default_value = val


def build_node_tree(
    nt: Any,
    nodes_spec: list[dict[str, Any]],
    links_spec: list[dict[str, Any]],
    *,
    clear: bool = True,
) -> dict[str, Any]:
    """Declaratively build any Blender node tree (Shader, World, Compositor or Geometry)."""
    import bpy

    if clear:
        nt.nodes.clear()
    created: dict[str, Any] = {}
    for idx, item in enumerate(nodes_spec):
        ntype = item.get("type")
        if not ntype:
            raise CheckError("INVALID_NODE_SPEC", f"nodes[{idx}] is missing 'type'", "blocked")
        alias = str(item.get("id") or item.get("name") or f"node_{idx}")
        try:
            node = nt.nodes.new(ntype)
        except RuntimeError as exc:
            raise CheckError("INVALID_NODE_TYPE", f"Unknown node type '{ntype}': {exc}", "blocked") from exc
        node.name = alias
        if "label" in item:
            node.label = str(item["label"])
        if "location" in item:
            node.location = (float(item["location"][0]), float(item["location"][1]))
        if "image" in item and hasattr(node, "image"):
            ip = Path(item["image"]).expanduser().resolve()
            if not ip.is_file():
                raise CheckError("IMAGE_NOT_FOUND", f"Node image not found: {ip}", "blocked")
            img = bpy.data.images.load(str(ip), check_existing=True)
            if item.get("colorspace") and hasattr(img, "colorspace_settings"):
                img.colorspace_settings.name = str(item["colorspace"])
            node.image = img
        for prop_k, prop_v in (item.get("props") or {}).items():
            if not hasattr(node, prop_k):
                raise CheckError("INVALID_NODE_PROP", f"{ntype} has no attribute '{prop_k}'", "blocked")
            setattr(node, prop_k, prop_v)
        for in_k, in_v in (item.get("inputs") or {}).items():
            sock = node.inputs[in_k] if isinstance(in_k, int) else node.inputs.get(str(in_k))
            if sock is None:
                raise CheckError("INVALID_SOCKET", f"Node '{alias}' ({ntype}) has no input '{in_k}'", "blocked")
            _set_socket_value(sock, in_v)
        created[alias] = node

    linked_count = 0
    for idx, lk in enumerate(links_spec):
        from_id = str(lk.get("from_node", ""))
        to_id = str(lk.get("to_node", ""))
        from_node = created.get(from_id) or nt.nodes.get(from_id)
        to_node = created.get(to_id) or nt.nodes.get(to_id)
        if from_node is None or to_node is None:
            raise CheckError("NODE_NOT_FOUND", f"links[{idx}]: unknown node '{from_id}' -> '{to_id}'", "blocked")
        fs = lk.get("from_socket", 0)
        ts = lk.get("to_socket", 0)
        out_sock = from_node.outputs[fs] if isinstance(fs, int) else from_node.outputs.get(str(fs))
        in_sock = to_node.inputs[ts] if isinstance(ts, int) else to_node.inputs.get(str(ts))
        if out_sock is None or in_sock is None:
            raise CheckError("SOCKET_NOT_FOUND", f"links[{idx}]: socket {from_id}.{fs} -> {to_id}.{ts}", "blocked")
        nt.links.new(out_sock, in_sock)
        linked_count += 1

    return {"nodes": list(created.keys()), "links": linked_count}


def build_shader_graph(
    material_name: str,
    nodes: list[dict[str, Any]],
    links: list[dict[str, Any]],
    *,
    clear: bool = True,
) -> dict[str, Any]:
    """Build a declarative shader node graph on a material (creates it if absent)."""
    import bpy

    mat = bpy.data.materials.get(material_name) or bpy.data.materials.new(name=material_name)
    if hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    res = build_node_tree(mat.node_tree, nodes, links, clear=clear)
    return {"material": mat.name, **res}
