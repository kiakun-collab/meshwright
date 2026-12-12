# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x EEVEE preview rendering and double-sRGB-safe image helpers."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any, cast

import numpy as np

from meshwright.errors import CheckError


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def _write_rgba_png(path: Path, rgba: np.ndarray) -> None:
    h, w, _ = rgba.shape
    raw_rows = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_rows))
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def configure_eevee(
    scene: Any,
    *,
    width: int = 512,
    height: int = 512,
    samples: int = 16,
    view_transform: str = "Standard",
    file_format: str = "PNG",
) -> None:
    """Configure Blender 5.x EEVEE and ImageFormatSettings (media_type before file_format)."""
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = int(samples)
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = file_format
    scene.render.image_settings.color_mode = "RGBA"
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = view_transform


def render_preview(
    output_path: str | Path,
    *,
    width: int = 512,
    height: int = 512,
    samples: int = 16,
    view_transform: str = "Standard",
) -> Path:
    """Render current scene camera to PNG using EEVEE (Blender 5.x)."""
    import bpy

    scene = bpy.context.scene
    if scene.camera is None:
        raise CheckError("MISSING_CAMERA", "The scene has no active camera", "blocked")
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    configure_eevee(
        scene,
        width=width,
        height=height,
        samples=samples,
        view_transform=view_transform,
    )
    scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    if not out.is_file():
        raise CheckError("RENDER_FAILED", f"No preview image was written: {out}", "error")
    return out


def write_srgb_byte_image(
    name: str,
    rgb_or_rgba_u8: np.ndarray,
    out_png_path: str | Path,
) -> Path:
    """Write an 8-bit sRGB image via Blender without double-sRGB gamma shift."""
    import bpy

    arr = np.asarray(rgb_or_rgba_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise CheckError("INVALID_IMAGE_ARRAY", f"Expected (H,W,3|4) uint8, got {arr.shape}", "blocked")
    h, w, c = arr.shape
    rgba = (
        np.concatenate([arr, np.full((h, w, 1), 255, dtype=np.uint8)], axis=2)
        if c == 3
        else arr
    )

    out = Path(out_png_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_rgba_png(out, rgba)
    img = bpy.data.images.load(str(out), check_existing=False)
    try:
        img.name = name
        cast("Any", img.colorspace_settings).name = "sRGB"
        img.pack()
        img.filepath_raw = str(out)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    return out
