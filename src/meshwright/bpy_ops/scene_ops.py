# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x scene, collection, timeline, marker and library-append helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from meshwright.errors import CheckError


def _require_collection(name: str):
    import bpy

    col = bpy.data.collections.get(name)
    if col is None:
        raise CheckError("COLLECTION_NOT_FOUND", f"Collection not found: {name}", "blocked")
    return col


def _require_object(name: str):
    import bpy

    obj = bpy.data.objects.get(name)
    if obj is None:
        raise CheckError("OBJECT_NOT_FOUND", f"Object not found: {name}", "blocked")
    return obj


def scene_new(*, clear: bool = True) -> dict[str, Any]:
    """Reset to an empty factory scene (or create a fresh empty scene)."""
    import bpy

    if clear:
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
    sc = bpy.context.scene
    return {"scene": sc.name, "objects": len(sc.objects)}


def scene_info(*, detailed: bool = False) -> dict[str, Any]:
    """Return a structured overview of the active Blender scene."""
    import bpy
    from mathutils import Vector

    sc = bpy.context.scene
    if detailed:
        bpy.context.view_layer.update()
    objects = []
    cameras = []
    lights = []
    for obj in sc.objects:
        entry: dict[str, Any] = {
            "name": obj.name,
            "type": obj.type,
            "location": [round(float(v), 5) for v in obj.location],
            "rotation_euler": [round(float(v), 5) for v in obj.rotation_euler],
            "scale": [round(float(v), 5) for v in obj.scale],
            "parent": obj.parent.name if obj.parent else None,
            "collections": [c.name for c in obj.users_collection],
            "hide_viewport": bool(obj.hide_viewport),
            "hide_render": bool(obj.hide_render),
        }
        if obj.modifiers:
            entry["modifiers"] = [{"name": m.name, "type": m.type} for m in obj.modifiers]
        if obj.constraints:
            entry["constraints"] = [{"name": c.name, "type": c.type} for c in obj.constraints]
        if getattr(obj.data, "materials", None):
            entry["materials"] = [m.name if m else None for m in obj.data.materials]
        if detailed and obj.bound_box:
            pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
            entry["world_bbox"] = {
                "min": [round(min(p[i] for p in pts), 5) for i in range(3)],
                "max": [round(max(p[i] for p in pts), 5) for i in range(3)],
            }
        objects.append(entry)
        if obj.type == "CAMERA":
            cam = obj.data
            cameras.append(
                {
                    "name": obj.name,
                    "active": sc.camera == obj,
                    "type": cam.type,
                    "lens": round(float(cam.lens), 3),
                    "sensor_width": round(float(cam.sensor_width), 3),
                    "clip_start": float(cam.clip_start),
                    "clip_end": float(cam.clip_end),
                    "dof": bool(cam.dof.use_dof),
                    "location": entry["location"],
                }
            )
        elif obj.type == "LIGHT":
            lt = obj.data
            lights.append(
                {
                    "name": obj.name,
                    "light_type": lt.type,
                    "energy": round(float(lt.energy), 4),
                    "color": [round(float(c), 4) for c in lt.color],
                    "location": entry["location"],
                }
            )

    collections = [
        {
            "name": col.name,
            "objects": len(col.objects),
            "children": [c.name for c in col.children],
            "hide_viewport": bool(col.hide_viewport),
            "hide_render": bool(col.hide_render),
        }
        for col in bpy.data.collections
    ]

    markers = [
        {
            "name": m.name,
            "frame": int(m.frame),
            "camera": m.camera.name if m.camera else None,
        }
        for m in sc.timeline_markers
    ]

    return {
        "blender_version": bpy.app.version_string,
        "filepath": bpy.data.filepath,
        "scene": sc.name,
        "render": {
            "engine": sc.render.engine,
            "resolution_x": int(sc.render.resolution_x),
            "resolution_y": int(sc.render.resolution_y),
            "resolution_percentage": int(sc.render.resolution_percentage),
            "file_format": sc.render.image_settings.file_format,
            "film_transparent": bool(sc.render.film_transparent),
            "view_transform": sc.view_settings.view_transform,
            "look": sc.view_settings.look,
            "exposure": round(float(sc.view_settings.exposure), 4),
        },
        "timeline": {
            "frame_start": int(sc.frame_start),
            "frame_end": int(sc.frame_end),
            "frame_current": int(sc.frame_current),
            "frame_step": int(sc.frame_step),
            "fps": float(sc.render.fps) / float(sc.render.fps_base or 1.0),
        },
        "active_camera": sc.camera.name if sc.camera else None,
        "world": sc.world.name if sc.world else None,
        "compositor": sc.compositing_node_group.name if getattr(sc, "compositing_node_group", None) else None,
        "counts": {
            "objects": len(objects),
            "cameras": len(cameras),
            "lights": len(lights),
            "materials": len(bpy.data.materials),
            "collections": len(collections),
            "actions": len(bpy.data.actions),
        },
        "cameras": cameras,
        "lights": lights,
        "materials": [m.name for m in bpy.data.materials],
        "collections": collections,
        "markers": markers,
        "objects": objects,
    }


def scene_units(
    *,
    system: str = "METRIC",
    scale_length: float = 1.0,
    length_unit: str | None = None,
) -> dict[str, Any]:
    """Configure scene unit settings."""
    import bpy

    us = bpy.context.scene.unit_settings
    valid_systems = {"NONE", "METRIC", "IMPERIAL"}
    sys_up = system.upper()
    if sys_up not in valid_systems:
        raise CheckError("INVALID_UNIT_SYSTEM", f"system must be one of {sorted(valid_systems)}", "blocked")
    us.system = sys_up
    us.scale_length = float(scale_length)
    if length_unit is not None:
        us.length_unit = length_unit.upper()
    return {"system": us.system, "scale_length": float(us.scale_length), "length_unit": us.length_unit}


def scene_timeline(
    *,
    frame_start: int | None = None,
    frame_end: int | None = None,
    frame_current: int | None = None,
    fps: float | None = None,
    frame_step: int | None = None,
) -> dict[str, Any]:
    """Configure scene timeline range, current frame and FPS."""
    import bpy

    sc = bpy.context.scene
    if frame_start is not None:
        sc.frame_start = int(frame_start)
    if frame_end is not None:
        sc.frame_end = int(frame_end)
    if sc.frame_end < sc.frame_start:
        raise CheckError(
            "INVALID_FRAME_RANGE", f"frame_end ({sc.frame_end}) < frame_start ({sc.frame_start})", "blocked"
        )
    if frame_step is not None:
        if int(frame_step) < 1:
            raise CheckError("INVALID_FRAME_STEP", "frame_step must be >= 1", "blocked")
        sc.frame_step = int(frame_step)
    if fps is not None:
        if float(fps) <= 0:
            raise CheckError("INVALID_FPS", "fps must be > 0", "blocked")
        int_fps = max(1, round(float(fps)))
        sc.render.fps = int_fps
        sc.render.fps_base = float(int_fps) / float(fps)
    if frame_current is not None:
        sc.frame_set(int(frame_current))
    return {
        "frame_start": int(sc.frame_start),
        "frame_end": int(sc.frame_end),
        "frame_current": int(sc.frame_current),
        "frame_step": int(sc.frame_step),
        "fps": round(float(sc.render.fps) / float(sc.render.fps_base or 1.0), 4),
    }


def scene_marker(
    name: str,
    frame: int | None = None,
    *,
    camera: str | None = None,
    remove: bool = False,
) -> dict[str, Any]:
    """Create, update or remove a timeline marker (optionally bound to a camera)."""
    import bpy

    sc = bpy.context.scene
    existing = sc.timeline_markers.get(name)
    if remove:
        if existing is None:
            raise CheckError("MARKER_NOT_FOUND", f"Marker not found: {name}", "blocked")
        sc.timeline_markers.remove(existing)
        return {"removed": name}
    if frame is None:
        raise CheckError("MISSING_FRAME", "frame is required when creating/updating a marker", "blocked")
    marker = existing or sc.timeline_markers.new(name, frame=int(frame))
    marker.frame = int(frame)
    if camera is not None:
        cam_obj = _require_object(camera)
        if cam_obj.type != "CAMERA":
            raise CheckError("NOT_A_CAMERA", f"Object is not a camera: {camera}", "blocked")
        marker.camera = cam_obj
    return {
        "name": marker.name,
        "frame": int(marker.frame),
        "camera": marker.camera.name if marker.camera else None,
    }


def collection_create(name: str, *, parent: str | None = None) -> dict[str, Any]:
    """Create (or reuse) a collection and link it under the scene root or parent collection."""
    import bpy

    col = bpy.data.collections.get(name)
    created = col is None
    if col is None:
        col = bpy.data.collections.new(name)
    target_parent = bpy.context.scene.collection if parent is None else _require_collection(parent)
    if col.name not in target_parent.children:
        target_parent.children.link(col)
    return {"name": col.name, "parent": target_parent.name, "created": created}


def collection_link(object_name: str, collection_name: str, *, move: bool = True) -> dict[str, Any]:
    """Link or move an object into a collection."""
    obj = _require_object(object_name)
    col = _require_collection(collection_name)
    if move:
        for old in list(obj.users_collection):
            if old != col:
                old.objects.unlink(obj)
    if obj.name not in col.objects:
        col.objects.link(obj)
    return {"object": obj.name, "collections": [c.name for c in obj.users_collection]}


def collection_visibility(
    name: str,
    *,
    viewport: bool | None = None,
    render: bool | None = None,
) -> dict[str, Any]:
    """Show or hide a collection in viewport and/or render."""
    col = _require_collection(name)
    if viewport is not None:
        col.hide_viewport = not bool(viewport)
    if render is not None:
        col.hide_render = not bool(render)
    return {
        "name": col.name,
        "viewport": not col.hide_viewport,
        "render": not col.hide_render,
    }


def scene_append(
    blend_path: str | Path,
    data_type: str,
    names: list[str] | str,
    *,
    link: bool = False,
    link_to_scene: bool = True,
) -> dict[str, Any]:
    """Append or link data blocks (collections, objects, materials, node_groups, actions, worlds) from a .blend."""
    import bpy

    src = Path(blend_path).expanduser().resolve()
    if not src.is_file():
        raise CheckError("BLEND_NOT_FOUND", f"Source .blend not found: {src}", "blocked")
    valid_types = {"collections", "objects", "materials", "node_groups", "actions", "worlds", "meshes"}
    if data_type not in valid_types:
        raise CheckError("INVALID_DATA_TYPE", f"data_type must be one of {sorted(valid_types)}", "blocked")
    want_names = [names] if isinstance(names, str) else list(names)
    if not want_names:
        raise CheckError("EMPTY_SELECTION", "names must not be empty", "blocked")

    loaded: list[Any] = []
    with bpy.data.libraries.load(str(src), link=link) as (data_from, data_to):
        avail = set(getattr(data_from, data_type))
        missing = [n for n in want_names if n not in avail]
        if missing:
            raise CheckError("DATABLOCK_NOT_FOUND", f"Not found in {src} ({data_type}): {missing}", "blocked")
        setattr(data_to, data_type, want_names)
    loaded = [item for item in getattr(data_to, data_type) if item is not None]

    sc = bpy.context.scene
    if link_to_scene:
        if data_type == "collections":
            for col in loaded:
                if col.name not in sc.collection.children:
                    sc.collection.children.link(col)
        elif data_type == "objects":
            for obj in loaded:
                if obj.name not in sc.collection.objects:
                    sc.collection.objects.link(obj)

    return {
        "source": str(src),
        "data_type": data_type,
        "link": bool(link),
        "loaded": [item.name for item in loaded],
    }


# Session-scoped checkpoint store (survives across RPC calls inside the warm daemon).
_CHECKPOINT_DIR: Path | None = None
_CHECKPOINTS: dict[str, dict[str, Any]] = {}


def _checkpoint_root() -> Path:
    import os
    import tempfile

    global _CHECKPOINT_DIR
    if _CHECKPOINT_DIR is None or not _CHECKPOINT_DIR.is_dir():
        _CHECKPOINT_DIR = Path(tempfile.mkdtemp(prefix=f"mw_ckpt_{os.getpid()}_"))
    return _CHECKPOINT_DIR


def cleanup_checkpoints() -> None:
    """Delete temporary checkpoint files created in this Blender process."""
    import shutil

    global _CHECKPOINT_DIR
    _CHECKPOINTS.clear()
    if _CHECKPOINT_DIR is not None and _CHECKPOINT_DIR.is_dir():
        shutil.rmtree(_CHECKPOINT_DIR, ignore_errors=True)
    _CHECKPOINT_DIR = None


def session_checkpoint(name: str = "default") -> dict[str, Any]:
    """Save an instant uncompressed in-session snapshot that can be restored with ``session.rollback``."""
    import time

    import bpy

    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(name)).strip("_") or "default"
    dst = _checkpoint_root() / f"{safe}.blend"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(dst), compress=False, copy=True)
    if not dst.is_file() or dst.stat().st_size == 0:
        raise CheckError("CHECKPOINT_FAILED", f"Failed to write checkpoint '{name}'", "error")
    meta = {
        "name": str(name),
        "path": str(dst),
        "bytes": dst.stat().st_size,
        "objects": len(bpy.context.scene.objects),
        "active_camera": bpy.context.scene.camera.name if bpy.context.scene.camera else None,
        "timestamp": round(time.time(), 3),
    }
    _CHECKPOINTS[str(name)] = meta
    return dict(meta)


def session_rollback(name: str = "default") -> dict[str, Any]:
    """Restore a previously saved named checkpoint into the live Blender session."""
    import bpy

    meta = _CHECKPOINTS.get(str(name))
    if meta is None or not Path(meta["path"]).is_file():
        avail = sorted(_CHECKPOINTS.keys())
        raise CheckError("CHECKPOINT_NOT_FOUND", f"Checkpoint '{name}' not found (available: {avail})", "blocked")
    bpy.ops.wm.open_mainfile(filepath=meta["path"])
    return {
        "restored": str(name),
        "objects": len(bpy.context.scene.objects),
        "active_camera": bpy.context.scene.camera.name if bpy.context.scene.camera else None,
    }


def session_checkpoints() -> dict[str, Any]:
    """List all active named checkpoints in the current session."""
    rows = [
        {"name": k, "objects": v["objects"], "bytes": v["bytes"], "timestamp": v["timestamp"]}
        for k, v in _CHECKPOINTS.items()
        if not k.startswith("__mw_internal_") and Path(v["path"]).is_file()
    ]
    return {"count": len(rows), "checkpoints": rows}
