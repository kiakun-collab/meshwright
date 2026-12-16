# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x multi-format asset import/export (GLB, FBX, OBJ, STL, PLY, USD, Alembic, BLEND)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from meshwright.bpy_ops.objects import _require_object, _select_objects
from meshwright.errors import CheckError

_EXT_TO_FMT = {
    ".glb": "glb",
    ".gltf": "gltf",
    ".fbx": "fbx",
    ".obj": "obj",
    ".stl": "stl",
    ".ply": "ply",
    ".usd": "usd",
    ".usda": "usd",
    ".usdc": "usd",
    ".usdz": "usd",
    ".abc": "alembic",
    ".blend": "blend",
}


def _detect_format(path: Path, fmt: str | None) -> str:
    if fmt:
        return fmt.lower().lstrip(".")
    detected = _EXT_TO_FMT.get(path.suffix.lower())
    if detected is None:
        raise CheckError(
            "UNSUPPORTED_FORMAT",
            f"Cannot infer 3D format from '{path.suffix}'. Supported: {sorted(_EXT_TO_FMT)}",
            "blocked",
        )
    return detected


def import_asset(
    path: str | Path,
    *,
    fmt: str | None = None,
    clear_scene: bool = False,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Import a 3D asset (GLB/glTF, FBX, OBJ, STL, PLY, USD, Alembic or BLEND)."""
    import bpy

    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise CheckError("INPUT_NOT_FOUND", f"Asset not found: {src}", "blocked")
    kind = _detect_format(src, fmt)
    kw = dict(options or {})

    if clear_scene and kind != "blend":
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)

    before = set(bpy.data.objects.keys())
    if kind == "blend":
        bpy.ops.wm.open_mainfile(filepath=str(src))
        return {"path": str(src), "format": "blend", "objects": list(bpy.data.objects.keys())}
    if kind in ("glb", "gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src), **kw)
    elif kind == "fbx":
        if hasattr(bpy.ops.wm, "fbx_import"):
            bpy.ops.wm.fbx_import(filepath=str(src), **kw)
        else:
            bpy.ops.import_scene.fbx(filepath=str(src), **kw)
    elif kind == "obj":
        bpy.ops.wm.obj_import(filepath=str(src), **kw)
    elif kind == "stl":
        bpy.ops.wm.stl_import(filepath=str(src), **kw)
    elif kind == "ply":
        bpy.ops.wm.ply_import(filepath=str(src), **kw)
    elif kind == "usd":
        bpy.ops.wm.usd_import(filepath=str(src), **kw)
    elif kind == "alembic":
        bpy.ops.wm.alembic_import(filepath=str(src), **kw)
    else:
        raise CheckError("UNSUPPORTED_FORMAT", f"Unsupported import format: {kind}", "blocked")

    created = sorted(set(bpy.data.objects.keys()) - before)
    return {"path": str(src), "format": kind, "imported": created, "count": len(created)}


def export_asset(
    path: str | Path,
    *,
    fmt: str | None = None,
    objects: list[str] | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export the scene (or selected objects) to GLB/glTF, FBX, OBJ, STL, PLY, USD, Alembic or BLEND."""
    import bpy

    dst = Path(path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    kind = _detect_format(dst, fmt)
    kw = dict(options or {})

    if kind == "blend":
        return save_blend(
            dst, pack_resources=bool(kw.get("pack_resources", False)), compress=bool(kw.get("compress", False))
        )

    sel_objs = [_require_object(n) for n in objects] if objects else None
    use_sel = sel_objs is not None

    def _run_export() -> None:
        if kind in ("glb", "gltf"):
            export_fmt = "GLB" if kind == "glb" else "GLTF_SEPARATE"
            bpy.ops.export_scene.gltf(
                filepath=str(dst),
                export_format=kw.pop("export_format", export_fmt),
                use_selection=use_sel,
                **kw,
            )
        elif kind == "fbx":
            bpy.ops.export_scene.fbx(filepath=str(dst), use_selection=use_sel, **kw)
        elif kind == "obj":
            bpy.ops.wm.obj_export(filepath=str(dst), export_selected_objects=use_sel, **kw)
        elif kind == "stl":
            bpy.ops.wm.stl_export(filepath=str(dst), export_selected_objects=use_sel, **kw)
        elif kind == "ply":
            bpy.ops.wm.ply_export(filepath=str(dst), export_selected_objects=use_sel, **kw)
        elif kind == "usd":
            bpy.ops.wm.usd_export(filepath=str(dst), selected_objects_only=use_sel, **kw)
        elif kind == "alembic":
            bpy.ops.wm.alembic_export(filepath=str(dst), selected=use_sel, **kw)
        else:
            raise CheckError("UNSUPPORTED_FORMAT", f"Unsupported export format: {kind}", "blocked")

    if sel_objs is not None:
        override = _select_objects(sel_objs, sel_objs[0])
        with bpy.context.temp_override(**override):
            _run_export()
    else:
        _run_export()

    if not dst.is_file() or dst.stat().st_size == 0:
        raise CheckError("EXPORT_FAILED", f"Export wrote no output file: {dst}", "error")
    return {"path": str(dst), "format": kind, "bytes": dst.stat().st_size}


def save_blend(
    path: str | Path,
    *,
    pack_resources: bool = False,
    compress: bool = False,
) -> dict[str, Any]:
    """Save the current Blender scene to a .blend file (optionally packing external textures)."""
    import bpy

    dst = Path(path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if pack_resources:
        bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(dst), compress=bool(compress))
    if not dst.is_file() or dst.stat().st_size == 0:
        raise CheckError("SAVE_FAILED", f"Failed to write .blend file: {dst}", "error")
    return {"path": str(dst), "format": "blend", "bytes": dst.stat().st_size, "packed": bool(pack_resources)}
