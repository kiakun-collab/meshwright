# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x zero-dependency visual inspection: look.at, multi-view contact sheets (look.sheet) and turntables."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from meshwright.bpy_ops.camera import _resolve_camera
from meshwright.bpy_ops.objects import _vec3, aim_object
from meshwright.bpy_ops.render_preview import _write_rgba_png
from meshwright.bpy_ops.rendering import _enable_cycles_device
from meshwright.bpy_ops.spatial import _group_bbox, _resolve_objects
from meshwright.errors import CheckError

# Minimal 5x7 uppercase/digit/symbol bitmap font for zero-dependency HUD labels on contact sheets.
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "/": ("00001", "00010", "00100", "00100", "01000", "10000", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}

_PRESET_VIEW_DIRS: dict[str, tuple[float, float, float]] = {
    "front": (0.0, -1.0, 0.08),
    "back": (0.0, 1.0, 0.08),
    "right": (1.0, 0.0, 0.08),
    "left": (-1.0, 0.0, 0.08),
    "side": (1.0, 0.0, 0.08),
    "top": (0.0, -0.05, 1.0),
    "iso": (-0.65, -0.75, 0.48),
    "iso_back": (0.65, 0.75, 0.48),
}


def _draw_label(canvas: np.ndarray, x: int, y: int, text: str, *, scale: int = 2) -> None:
    h, w, _ = canvas.shape
    cleaned = "".join(ch if ch in _FONT_5X7 else " " for ch in text.upper())
    label = " ".join(cleaned.split())[:32] or "VIEW"
    pad = 4
    box_w = len(label) * 6 * scale + pad * 2
    box_h = 7 * scale + pad * 2
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x0 + box_w), min(h, y0 + box_h)
    if x1 <= x0 or y1 <= y0:
        return
    # Semi-opaque obsidian bar
    canvas[y0:y1, x0:x1, :3] = (canvas[y0:y1, x0:x1, :3].astype(np.uint16) // 3 + 6).astype(np.uint8)
    canvas[y0:y1, x0:x1, 3] = 255
    cx = x0 + pad
    cy = y0 + pad
    for ch in label:
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, row in enumerate(glyph):
            for col_idx, bit in enumerate(row):
                if bit == "1":
                    px0 = cx + col_idx * scale
                    py0 = cy + row_idx * scale
                    px1 = min(w, px0 + scale)
                    py1 = min(h, py0 + scale)
                    if px0 < w and py0 < h:
                        canvas[py0:py1, px0:px1] = (235, 248, 245, 255)
        cx += 6 * scale


def _load_png_rgba_u8(path: Path) -> np.ndarray:
    import bpy

    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))
        # Blender stores pixels bottom-to-top; flip vertically for standard top-to-bottom PNG layout.
        arr = arr[::-1, :, :]
        return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    finally:
        bpy.data.images.remove(img)


def _save_render_state(scene: Any) -> dict[str, Any]:
    sh = scene.display.shading
    return {
        "engine": scene.render.engine,
        "res_x": scene.render.resolution_x,
        "res_y": scene.render.resolution_y,
        "res_pct": scene.render.resolution_percentage,
        "filepath": scene.render.filepath,
        "media_type": scene.render.image_settings.media_type,
        "file_format": scene.render.image_settings.file_format,
        "color_mode": scene.render.image_settings.color_mode,
        "camera": scene.camera,
        "exposure": scene.view_settings.exposure,
        "marker_cameras": [(m, m.camera) for m in scene.timeline_markers if m.camera is not None],
        "wb_light": sh.light,
        "wb_color": sh.color_type,
        "wb_cavity": sh.show_cavity,
        "wb_xray": sh.show_xray,
        "cycles_samples": scene.cycles.samples if hasattr(scene, "cycles") else None,
        "eevee_samples": scene.eevee.taa_render_samples
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples")
        else None,
    }


def _restore_render_state(scene: Any, st: dict[str, Any]) -> None:
    scene.render.engine = st["engine"]
    scene.render.resolution_x = st["res_x"]
    scene.render.resolution_y = st["res_y"]
    scene.render.resolution_percentage = st["res_pct"]
    scene.render.filepath = st["filepath"]
    scene.render.image_settings.media_type = st["media_type"]
    scene.render.image_settings.file_format = st["file_format"]
    scene.render.image_settings.color_mode = st["color_mode"]
    scene.camera = st["camera"]
    scene.view_settings.exposure = st["exposure"]
    for marker, cam in st["marker_cameras"]:
        marker.camera = cam
    sh = scene.display.shading
    sh.light = st["wb_light"]
    sh.color_type = st["wb_color"]
    sh.show_cavity = st["wb_cavity"]
    sh.show_xray = st["wb_xray"]
    if st["cycles_samples"] is not None and hasattr(scene, "cycles"):
        scene.cycles.samples = st["cycles_samples"]
    if st["eevee_samples"] is not None and hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = st["eevee_samples"]


def _configure_look_mode(scene: Any, mode: str, width: int, height: int, samples: int) -> None:
    m = mode.lower()
    # Unbind timeline-marker cameras temporarily so Blender renders our chosen inspection camera.
    for marker in scene.timeline_markers:
        if marker.camera is not None:
            marker.camera = None
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    if m in ("material", "clay", "wireframe"):
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.view_settings.exposure = 0.0
        sh = scene.display.shading
        sh.light = "STUDIO"
        sh.show_cavity = True
        if m == "material":
            sh.color_type = "MATERIAL"
            sh.show_xray = False
        elif m == "clay":
            sh.color_type = "SINGLE"
            sh.show_xray = False
        else:
            sh.color_type = "OBJECT"
            sh.show_xray = True
    elif m == "eevee":
        scene.render.engine = "BLENDER_EEVEE"
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = int(samples)
    elif m in ("plate", "cycles"):
        scene.render.engine = "CYCLES"
        _enable_cycles_device(scene, "AUTO")
        scene.cycles.samples = int(samples)
        scene.cycles.use_denoising = True
    else:
        raise CheckError(
            "INVALID_LOOK_MODE",
            f"Unsupported look mode '{mode}' (use material, clay, wireframe, eevee, or plate)",
            "blocked",
        )


def _target_center_and_radius(target: Any) -> tuple[Any, float]:
    from mathutils import Vector

    if isinstance(target, (list, tuple)) and len(target) == 3 and all(isinstance(x, (int, float)) for x in target):
        return Vector(_vec3(target, "target")), 1.2
    objs = _resolve_objects(target)
    if not objs:
        raise CheckError("EMPTY_SELECTION", "No target objects found to inspect", "blocked")
    box = _group_bbox(objs)
    center = Vector(box["center"])
    radius = max(0.15, Vector(box["size"]).length * 0.5)
    return center, radius


def _spawn_temp_camera(
    name: str, center: Any, direction: tuple[float, float, float], radius: float, lens: float, margin: float
):
    import bpy
    from mathutils import Vector

    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = float(lens)
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    fov = min(float(cam_data.angle_x), float(cam_data.angle_y))
    dist = (radius * float(margin)) / max(0.05, math.sin(fov * 0.5))
    d = Vector(direction)
    if d.length < 1e-6:
        raise CheckError("INVALID_DIRECTION", "direction must be non-zero", "blocked")
    cam_obj.location = center + d.normalized() * dist
    bpy.context.view_layer.update()
    aim_object(cam_obj.name, center, track_axis="-Z", up_axis="Y")
    return cam_obj


def _cleanup_temp_camera(cam_obj: Any) -> None:
    import bpy

    cam_data = cam_obj.data
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    if cam_data is not None and cam_data.users == 0:
        bpy.data.cameras.remove(cam_data)


def look_at(
    target: list[float] | tuple[float, float, float] | list[str] | str,
    output_path: str | Path,
    *,
    mode: str = "material",
    direction: list[float] | tuple[float, float, float] = (-0.6, -0.8, 0.45),
    lens: float = 50.0,
    margin: float = 1.25,
    width: int = 640,
    height: int = 360,
    samples: int = 16,
    frame: int | None = None,
) -> dict[str, Any]:
    """Render a non-destructive inspection still aimed at any object, collection or coordinate."""
    import bpy

    sc = bpy.context.scene
    saved = _save_render_state(sc)
    prev_frame = sc.frame_current
    temp_cam = None
    try:
        if frame is not None:
            sc.frame_set(int(frame))
        bpy.context.view_layer.update()
        center, radius = _target_center_and_radius(target)
        _configure_look_mode(sc, mode, width, height, samples)
        temp_cam = _spawn_temp_camera("__mw_look_cam", center, _vec3(direction, "direction"), radius, lens, margin)
        sc.camera = temp_cam
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        sc.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
    finally:
        _restore_render_state(sc, saved)
        if frame is not None:
            sc.frame_set(prev_frame)
        if temp_cam is not None:
            _cleanup_temp_camera(temp_cam)

    if not out.is_file() or out.stat().st_size == 0:
        raise CheckError("RENDER_FAILED", f"look.at wrote no image: {out}", "error")
    return {"path": str(out), "bytes": out.stat().st_size, "mode": mode.lower(), "resolution": [width, height]}


def look_sheet(
    output_path: str | Path,
    *,
    cameras: list[str] | None = None,
    target: list[float] | tuple[float, float, float] | list[str] | str | None = None,
    views: list[str] | None = None,
    mode: str = "material",
    tile_width: int = 480,
    tile_height: int = 270,
    cols: int | None = None,
    lens: float = 50.0,
    margin: float = 1.25,
    samples: int = 16,
    frame: int | None = None,
    labels: bool = True,
) -> dict[str, Any]:
    """Render a single labeled contact sheet PNG from scene cameras OR auto multi-angle views around a target."""
    import bpy

    sc = bpy.context.scene
    saved = _save_render_state(sc)
    prev_frame = sc.frame_current
    temp_cams: list[Any] = []
    tiles: list[tuple[str, np.ndarray]] = []

    try:
        if frame is not None:
            sc.frame_set(int(frame))
        bpy.context.view_layer.update()
        _configure_look_mode(sc, mode, tile_width, tile_height, samples)

        shot_plan: list[tuple[str, Any]] = []
        if target is not None:
            center, radius = _target_center_and_radius(target)
            view_list = views or ["front", "side", "top", "iso"]
            for vname in view_list:
                key = vname.lower()
                if key not in _PRESET_VIEW_DIRS:
                    raise CheckError(
                        "INVALID_VIEW",
                        f"Unknown view '{vname}' (supported: {sorted(_PRESET_VIEW_DIRS)})",
                        "blocked",
                    )
                cam_obj = _spawn_temp_camera(f"__mw_sheet_{key}", center, _PRESET_VIEW_DIRS[key], radius, lens, margin)
                temp_cams.append(cam_obj)
                shot_plan.append((vname, cam_obj))
        else:
            cam_names = cameras or [o.name for o in sc.objects if o.type == "CAMERA"]
            if not cam_names:
                raise CheckError(
                    "MISSING_CAMERA", "No cameras in scene; pass target=... for auto multi-angle views", "blocked"
                )
            for cname in cam_names:
                shot_plan.append((cname, _resolve_camera(cname)))

        with tempfile.TemporaryDirectory(prefix="mw_sheet_") as tmp:
            tmp_dir = Path(tmp)
            for idx, (label, cam_obj) in enumerate(shot_plan):
                sc.camera = cam_obj
                tile_path = tmp_dir / f"tile_{idx:02d}.png"
                sc.render.filepath = str(tile_path)
                bpy.ops.render.render(write_still=True)
                if not tile_path.is_file():
                    raise CheckError("RENDER_FAILED", f"Failed to render sheet tile '{label}'", "error")
                tiles.append((label, _load_png_rgba_u8(tile_path)))
    finally:
        _restore_render_state(sc, saved)
        if frame is not None:
            sc.frame_set(prev_frame)
        for cam_obj in temp_cams:
            _cleanup_temp_camera(cam_obj)

    count = len(tiles)
    ncols = int(cols) if cols else (2 if count <= 4 else 3)
    nrows = math.ceil(count / ncols)
    pad = 4
    th, tw, _ = tiles[0][1].shape
    canvas_w = ncols * tw + (ncols + 1) * pad
    canvas_h = nrows * th + (nrows + 1) * pad
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    canvas[:, :, :3] = (10, 14, 16)
    canvas[:, :, 3] = 255

    for idx, (label, arr) in enumerate(tiles):
        r, c = divmod(idx, ncols)
        y0 = pad + r * (th + pad)
        x0 = pad + c * (tw + pad)
        canvas[y0 : y0 + th, x0 : x0 + tw] = arr
        if labels:
            _draw_label(canvas, x0 + 6, y0 + 6, label, scale=2 if tw >= 320 else 1)

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_rgba_png(out, canvas)
    return {
        "path": str(out),
        "bytes": out.stat().st_size,
        "mode": mode.lower(),
        "tiles": [lbl for lbl, _ in tiles],
        "grid": [nrows, ncols],
        "resolution": [canvas_w, canvas_h],
    }


def look_turntable(
    target: list[float] | tuple[float, float, float] | list[str] | str,
    output_path: str | Path,
    *,
    count: int = 6,
    elevation_deg: float = 22.0,
    mode: str = "material",
    tile_width: int = 384,
    tile_height: int = 216,
    lens: float = 50.0,
    margin: float = 1.25,
    samples: int = 16,
    frame: int | None = None,
    labels: bool = True,
) -> dict[str, Any]:
    """Render an evenly spaced 360-degree turntable contact sheet around a target object or collection."""
    import bpy

    n = max(2, min(16, int(count)))
    sc = bpy.context.scene
    saved = _save_render_state(sc)
    prev_frame = sc.frame_current
    temp_cams: list[Any] = []
    tiles: list[tuple[str, np.ndarray]] = []

    try:
        if frame is not None:
            sc.frame_set(int(frame))
        bpy.context.view_layer.update()
        center, radius = _target_center_and_radius(target)
        _configure_look_mode(sc, mode, tile_width, tile_height, samples)

        el = math.radians(float(elevation_deg))
        with tempfile.TemporaryDirectory(prefix="mw_turn_") as tmp:
            tmp_dir = Path(tmp)
            for i in range(n):
                deg = round(360.0 * i / n)
                az = math.radians(deg - 90.0)
                direction = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
                cam_obj = _spawn_temp_camera(f"__mw_turn_{deg}", center, direction, radius, lens, margin)
                temp_cams.append(cam_obj)
                sc.camera = cam_obj
                tp = tmp_dir / f"t_{i:02d}.png"
                sc.render.filepath = str(tp)
                bpy.ops.render.render(write_still=True)
                tiles.append((f"{deg}DEG", _load_png_rgba_u8(tp)))
    finally:
        _restore_render_state(sc, saved)
        if frame is not None:
            sc.frame_set(prev_frame)
        for cam_obj in temp_cams:
            _cleanup_temp_camera(cam_obj)

    ncols = 2 if n <= 4 else (3 if n <= 9 else 4)
    nrows = math.ceil(n / ncols)
    pad = 4
    th, tw, _ = tiles[0][1].shape
    canvas_w = ncols * tw + (ncols + 1) * pad
    canvas_h = nrows * th + (nrows + 1) * pad
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    canvas[:, :, :3] = (10, 14, 16)
    canvas[:, :, 3] = 255
    for idx, (label, arr) in enumerate(tiles):
        r, c = divmod(idx, ncols)
        y0 = pad + r * (th + pad)
        x0 = pad + c * (tw + pad)
        canvas[y0 : y0 + th, x0 : x0 + tw] = arr
        if labels:
            _draw_label(canvas, x0 + 6, y0 + 6, label, scale=2 if tw >= 320 else 1)

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_rgba_png(out, canvas)
    return {
        "path": str(out),
        "bytes": out.stat().st_size,
        "mode": mode.lower(),
        "angles": [lbl for lbl, _ in tiles],
        "grid": [nrows, ncols],
        "resolution": [canvas_w, canvas_h],
    }
