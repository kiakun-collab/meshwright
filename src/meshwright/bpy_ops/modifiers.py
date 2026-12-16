# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x modifier stack and Geometry Nodes helpers with read-back checks."""

from __future__ import annotations

from typing import Any

from meshwright.bpy_ops.objects import _require_object
from meshwright.errors import CheckError


def _assign_modifier_props(mod: Any, props: dict[str, Any]) -> None:
    import bpy

    for key, val in props.items():
        if not hasattr(mod, key):
            raise CheckError("INVALID_MODIFIER_PROP", f"Modifier {mod.type} has no attribute '{key}'", "blocked")
        # Resolve object/collection/node_group names automatically when property expects a datablock.
        rna_prop = mod.bl_rna.properties.get(key)
        if rna_prop is not None and rna_prop.type == "POINTER" and isinstance(val, str):
            fixed = getattr(rna_prop, "fixed_type", None)
            fixed_name = fixed.identifier if fixed else ""
            if fixed_name == "Object":
                val = _require_object(val)
            elif fixed_name == "Collection":
                col = bpy.data.collections.get(val)
                if col is None:
                    raise CheckError("COLLECTION_NOT_FOUND", f"Collection not found: {val}", "blocked")
                val = col
            elif fixed_name in ("NodeTree", "GeometryNodeTree"):
                ng = bpy.data.node_groups.get(val)
                if ng is None:
                    raise CheckError("NODE_GROUP_NOT_FOUND", f"Node group not found: {val}", "blocked")
                val = ng
        setattr(mod, key, val)


def add_modifier(
    object_name: str,
    mod_type: str,
    *,
    name: str | None = None,
    props: dict[str, Any] | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Add any Blender modifier (SUBSURF, BEVEL, SOLIDIFY, BOOLEAN, MIRROR, ARRAY, NODES, ...) and set props."""
    obj = _require_object(object_name)
    mtype = mod_type.upper()
    mname = name or mtype.title()
    try:
        mod = obj.modifiers.new(name=mname, type=mtype)
    except TypeError as exc:
        raise CheckError("INVALID_MODIFIER_TYPE", f"Unsupported modifier type '{mod_type}': {exc}", "blocked") from exc
    if mod is None:
        raise CheckError("MODIFIER_FAILED", f"Object {object_name} ({obj.type}) refused modifier {mtype}", "blocked")
    if props:
        _assign_modifier_props(mod, props)
    actual_name = mod.name
    if apply:
        return apply_modifier(object_name, actual_name)
    return {
        "object": obj.name,
        "name": actual_name,
        "type": mod.type,
        "applied": False,
        "modifiers": [m.name for m in obj.modifiers],
    }


def set_modifier(object_name: str, name: str, props: dict[str, Any]) -> dict[str, Any]:
    """Update properties on an existing modifier."""
    obj = _require_object(object_name)
    mod = obj.modifiers.get(name)
    if mod is None:
        raise CheckError("MODIFIER_NOT_FOUND", f"Modifier '{name}' not found on {object_name}", "blocked")
    _assign_modifier_props(mod, props)
    return {"object": obj.name, "name": mod.name, "type": mod.type}


def apply_modifier(object_name: str, name: str) -> dict[str, Any]:
    """Apply a modifier to an object using Blender 5.x temp_override."""
    import bpy

    obj = _require_object(object_name)
    mod = obj.modifiers.get(name)
    if mod is None:
        raise CheckError("MODIFIER_NOT_FOUND", f"Modifier '{name}' not found on {object_name}", "blocked")
    mtype = mod.type
    with bpy.context.temp_override(
        active_object=obj,
        object=obj,
        selected_objects=[obj],
        selected_editable_objects=[obj],
    ):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    return {
        "object": obj.name,
        "name": name,
        "type": mtype,
        "applied": True,
        "modifiers": [m.name for m in obj.modifiers],
    }


def remove_modifier(object_name: str, name: str) -> dict[str, Any]:
    """Remove a modifier from an object."""
    obj = _require_object(object_name)
    mod = obj.modifiers.get(name)
    if mod is None:
        raise CheckError("MODIFIER_NOT_FOUND", f"Modifier '{name}' not found on {object_name}", "blocked")
    obj.modifiers.remove(mod)
    return {"object": obj.name, "removed": name, "modifiers": [m.name for m in obj.modifiers]}


def set_geonodes(
    object_name: str,
    *,
    modifier_name: str = "GeometryNodes",
    node_group: str | None = None,
    inputs: dict[str, Any] | None = None,
    nodes: list[dict[str, Any]] | None = None,
    links: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Attach/configure a Geometry Nodes modifier, optionally building its node group and setting inputs."""
    import bpy

    from meshwright.bpy_ops.materials import build_node_tree

    obj = _require_object(object_name)
    mod = obj.modifiers.get(modifier_name)
    if mod is None:
        mod = obj.modifiers.new(name=modifier_name, type="NODES")
    elif mod.type != "NODES":
        raise CheckError("NOT_GEONODES", f"Modifier '{modifier_name}' on {object_name} is {mod.type}", "blocked")

    if node_group is not None:
        ng = bpy.data.node_groups.get(node_group)
        if ng is None:
            ng = bpy.data.node_groups.new(node_group, "GeometryNodeTree")
            ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
            ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
            gi = ng.nodes.new("NodeGroupInput")
            go = ng.nodes.new("NodeGroupOutput")
            ng.links.new(gi.outputs["Geometry"], go.inputs["Geometry"])
        mod.node_group = ng
    elif mod.node_group is None:
        ng = bpy.data.node_groups.new(f"{obj.name}_GeoNodes", "GeometryNodeTree")
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gi = ng.nodes.new("NodeGroupInput")
        go = ng.nodes.new("NodeGroupOutput")
        ng.links.new(gi.outputs["Geometry"], go.inputs["Geometry"])
        mod.node_group = ng

    ng = mod.node_group
    if nodes is not None:
        build_node_tree(ng, nodes, links or [], clear=True)

    set_inputs: list[str] = []
    if inputs:
        # Map interface input socket name -> identifier (e.g. Socket_2).
        name_to_id = {}
        for item in ng.interface.items_tree:
            if getattr(item, "in_out", None) == "INPUT":
                name_to_id[item.name] = item.identifier
        for key, val in inputs.items():
            ident = name_to_id.get(key, key)
            if ident not in mod.keys():
                raise CheckError(
                    "GEONODES_INPUT_NOT_FOUND",
                    f"Geometry Nodes input '{key}' not found on {ng.name} (available: {sorted(name_to_id)})",
                    "blocked",
                )
            mod[ident] = val
            set_inputs.append(key)

    return {
        "object": obj.name,
        "modifier": mod.name,
        "node_group": ng.name,
        "inputs_set": set_inputs,
    }
