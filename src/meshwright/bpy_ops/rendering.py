# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x rendering (EEVEE/Cycles GPU/Workbench), multiview, animation, baking and compositor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from meshwright.bpy_ops.camera import _resolve_camera
from meshwright.bpy_ops.materials import build_node_tree
from meshwright.bpy_ops.objects import _require_object, _select_objects
from meshwright.errors import CheckError

_ENGINE_ALIASES = {
    "eevee": "BLENDER_EEVEE",
    "blender_eevee": "BLENDER_EEVEE",
    "cycles": "CYCLES",
    "workbench": "BLENDER_WORKBENCH",
    "blender_workbench": "BLENDER_WORKBENCH",
}


_CYCLES_DEVICE_CACHE: dict[str, str] = {}


def _enable_cycles_device(scene: Any, device: str = "AUTO") -> str:
    import bpy

    dev = device.upper()
    if dev == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    cached = _CYCLES_DEVICE_CACHE.get(dev)
    if cached is not None:
        scene.cycles.device = "CPU" if cached == "CPU" else "GPU"
        scene.render.use_persistent_data = True
        return cached
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.refresh_devices()
        priority = ["OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"] if dev == "AUTO" else [dev]
        for backend in priority:
            matching = [d for d in prefs.devices if d.type == backend]
            if matching:
                prefs.compute_device_type = backend
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                scene.render.use_persistent_data = True
                _CYCLES_DEVICE_CACHE[dev] = backend
                return backend
    except Exception:
        pass
    scene.cycles.device = "CPU"
    _CYCLES_DEVICE_CACHE[dev] = "CPU"
    return "CPU"


def configure_render(
    *,
    engine: str | None = None,
    device: str = "AUTO",
    width: int | None = None,
    height: int | None = None,
    percentage: int | None = None,
    samples: int | None = None,
    denoise: bool | None = None,
    denoiser: str | None = None,
    max_bounces: int | None = None,
    transparent: bool | None = None,
    view_transform: str | None = None,
    look: str | None = None,
    exposure: float | None = None,
    gamma: float | None = None,
    file_format: str | None = None,
    color_mode: str | None = None,
    color_depth: str | None = None,
    workbench_lighting: str | None = None,
    workbench_color_type: str | None = None,
) -> dict[str, Any]:
    """Configure Blender 5.x render engine, GPU acceleration, color management and image output."""
    import bpy

    sc = bpy.context.scene
    active_backend = "CPU"
    if engine is not None:
        eng = _ENGINE_ALIASES.get(engine.lower())
        if eng is None:
            raise CheckError(
                "INVALID_ENGINE", f"Unsupported engine '{engine}' (use eevee, cycles, or workbench)", "blocked"
            )
        sc.render.engine = eng

    if sc.render.engine == "CYCLES":
        active_backend = _enable_cycles_device(sc, device)
        if samples is not None:
            sc.cycles.samples = int(samples)
        if denoise is not None:
            sc.cycles.use_denoising = bool(denoise)
        if denoiser is not None:
            sc.cycles.denoiser = denoiser.upper()
        if max_bounces is not None:
            sc.cycles.max_bounces = int(max_bounces)
    elif sc.render.engine == "BLENDER_EEVEE":
        if samples is not None and hasattr(sc, "eevee") and hasattr(sc.eevee, "taa_render_samples"):
            sc.eevee.taa_render_samples = int(samples)
    elif sc.render.engine == "BLENDER_WORKBENCH":
        if workbench_lighting is not None:
            sc.display.shading.light = workbench_lighting.upper()
        if workbench_color_type is not None:
            sc.display.shading.color_type = workbench_color_type.upper()

    if width is not None:
        sc.render.resolution_x = int(width)
    if height is not None:
        sc.render.resolution_y = int(height)
    if percentage is not None:
        sc.render.resolution_percentage = int(percentage)
    if transparent is not None:
        sc.render.film_transparent = bool(transparent)
    if view_transform is not None:
        sc.view_settings.view_transform = str(view_transform)
    if look is not None:
        sc.view_settings.look = str(look)
    if exposure is not None:
        sc.view_settings.exposure = float(exposure)
    if gamma is not None:
        sc.view_settings.gamma = float(gamma)

    if file_format is not None:
        sc.render.image_settings.media_type = "IMAGE"
        sc.render.image_settings.file_format = file_format.upper()
    if color_mode is not None:
        sc.render.image_settings.color_mode = color_mode.upper()
    if color_depth is not None:
        sc.render.image_settings.color_depth = str(color_depth)

    return {
        "engine": sc.render.engine,
        "device": active_backend if sc.render.engine == "CYCLES" else "GPU/EEVEE",
        "resolution": [int(sc.render.resolution_x), int(sc.render.resolution_y)],
        "percentage": int(sc.render.resolution_percentage),
        "file_format": sc.render.image_settings.file_format,
        "view_transform": sc.view_settings.view_transform,
        "exposure": round(float(sc.view_settings.exposure), 4),
    }


def render_still(
    output_path: str | Path,
    *,
    frame: int | None = None,
    camera: str | None = None,
    **render_kwargs: Any,
) -> dict[str, Any]:
    """Render a single frame to disk and verify the output file exists and is non-empty."""
    import bpy

    sc = bpy.context.scene
    if render_kwargs:
        configure_render(**render_kwargs)
    prev_cam = sc.camera
    saved_markers: list[tuple[Any, Any]] = []
    if camera is not None:
        sc.camera = _resolve_camera(camera)
        for marker in sc.timeline_markers:
            if marker.camera is not None:
                saved_markers.append((marker, marker.camera))
                marker.camera = None
    if sc.camera is None:
        raise CheckError("MISSING_CAMERA", "Scene has no active camera to render", "blocked")
    if frame is not None:
        sc.frame_set(int(frame))

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Match image format to suffix when file_format wasn't explicitly set.
    if "file_format" not in render_kwargs:
        ext_map = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".exr": "OPEN_EXR", ".tif": "TIFF", ".tiff": "TIFF"}
        fmt = ext_map.get(out.suffix.lower())
        if fmt:
            sc.render.image_settings.media_type = "IMAGE"
            sc.render.image_settings.file_format = fmt
    sc.render.filepath = str(out)
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        for marker, mcam in saved_markers:
            marker.camera = mcam
        if camera is not None:
            sc.camera = prev_cam

    if not out.is_file() or out.stat().st_size == 0:
        raise CheckError("RENDER_FAILED", f"Render produced no output file: {out}", "error")
    return {
        "path": str(out),
        "bytes": out.stat().st_size,
        "frame": int(sc.frame_current),
        "camera": (camera or sc.camera.name),
        "engine": sc.render.engine,
    }


def render_animation(
    output_dir: str | Path,
    *,
    frame_start: int | None = None,
    frame_end: int | None = None,
    frame_step: int = 1,
    camera: str | None = None,
    prefix: str = "frame_",
    **render_kwargs: Any,
) -> dict[str, Any]:
    """Render an image sequence across [frame_start, frame_end] and verify every frame file."""
    import bpy

    sc = bpy.context.scene
    if render_kwargs:
        configure_render(**render_kwargs)
    start = int(frame_start) if frame_start is not None else int(sc.frame_start)
    end = int(frame_end) if frame_end is not None else int(sc.frame_end)
    step = max(1, int(frame_step))
    if end < start:
        raise CheckError("INVALID_FRAME_RANGE", f"frame_end ({end}) < frame_start ({start})", "blocked")

    ext_for = {"PNG": ".png", "JPEG": ".jpg", "OPEN_EXR": ".exr", "TIFF": ".tif"}
    ext = ext_for.get(sc.render.image_settings.file_format, ".png")
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    for fr in range(start, end + 1, step):
        target = out_root / f"{prefix}{fr:04d}{ext}"
        res = render_still(target, frame=fr, camera=camera)
        written.append(res["path"])
    return {
        "output_dir": str(out_root),
        "frames": len(written),
        "frame_start": start,
        "frame_end": end,
        "frame_step": step,
        "files": written,
    }


def render_multiview(
    output_dir: str | Path,
    *,
    cameras: list[str] | None = None,
    frame: int | None = None,
    **render_kwargs: Any,
) -> dict[str, Any]:
    """Render one still per camera into output_dir (defaults to all cameras in the scene)."""
    import bpy

    sc = bpy.context.scene
    cam_names = cameras or [o.name for o in sc.objects if o.type == "CAMERA"]
    if not cam_names:
        raise CheckError("MISSING_CAMERA", "No cameras found in the scene", "blocked")
    if render_kwargs:
        configure_render(**render_kwargs)
    ext_for = {"PNG": ".png", "JPEG": ".jpg", "OPEN_EXR": ".exr", "TIFF": ".tif"}
    ext = ext_for.get(sc.render.image_settings.file_format, ".png")
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, str] = {}
    for cname in cam_names:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in cname).strip("_") or "cam"
        res = render_still(out_root / f"{safe}{ext}", frame=frame, camera=cname)
        outputs[cname] = res["path"]
    return {"output_dir": str(out_root), "renders": outputs}


def bake_texture(
    object_name: str,
    output_path: str | Path,
    *,
    bake_type: str = "COMBINED",
    width: int = 1024,
    height: int = 1024,
    samples: int = 16,
    margin: int = 4,
    normal_space: str = "TANGENT",
    device: str = "AUTO",
) -> dict[str, Any]:
    """Bake a Cycles texture map (COMBINED, DIFFUSE, NORMAL, AO, ROUGHNESS, EMIT, SHADOW, UV) to PNG/EXR."""
    import bpy

    obj = _require_object(object_name)
    if obj.type != "MESH":
        raise CheckError("NOT_A_MESH", f"Bake requires a MESH object: {object_name}", "blocked")
    if not obj.data.uv_layers:
        raise CheckError("MISSING_UV", f"Object {object_name} has no UV map; run mesh.uv_project first", "blocked")
    if not obj.data.materials:
        raise CheckError("MISSING_MATERIAL", f"Object {object_name} has no material to bake into", "blocked")

    sc = bpy.context.scene
    prev_engine = sc.render.engine
    sc.render.engine = "CYCLES"
    _enable_cycles_device(sc, device)
    sc.cycles.samples = int(samples)
    sc.render.bake.margin = int(margin)
    sc.render.bake.normal_space = normal_space.upper()

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    img = bpy.data.images.new(name=f"mw_bake_{obj.name}", width=int(width), height=int(height), alpha=True)

    temp_nodes: list[tuple[Any, Any]] = []
    try:
        for mat in obj.data.materials:
            if mat is None:
                continue
            if hasattr(mat, "use_nodes"):
                mat.use_nodes = True
            nt = mat.node_tree
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = img
            for n in nt.nodes:
                n.select = False
            node.select = True
            nt.nodes.active = node
            temp_nodes.append((nt, node))

        override = _select_objects([obj], obj)
        with bpy.context.temp_override(**override):
            bpy.ops.object.bake(type=bake_type.upper())

        img.filepath_raw = str(out)
        img.file_format = "OPEN_EXR" if out.suffix.lower() == ".exr" else "PNG"
        img.save()
    finally:
        for nt, node in temp_nodes:
            nt.nodes.remove(node)
        bpy.data.images.remove(img)
        sc.render.engine = prev_engine

    if not out.is_file() or out.stat().st_size == 0:
        raise CheckError("BAKE_FAILED", f"Texture bake wrote no output: {out}", "error")
    return {"object": obj.name, "bake_type": bake_type.upper(), "path": str(out), "bytes": out.stat().st_size}


def configure_compositor(
    nodes: list[dict[str, Any]],
    links: list[dict[str, Any]],
    *,
    clear: bool = True,
    group_name: str = "MeshwrightCompositor",
) -> dict[str, Any]:
    """Configure Blender 5.x compositor via ``scene.compositing_node_group`` and ``NodeGroupOutput``."""
    import bpy

    sc = bpy.context.scene
    if hasattr(sc, "compositing_node_group"):
        ng = sc.compositing_node_group
        if ng is None or clear:
            ng = bpy.data.node_groups.get(group_name)
            if ng is None:
                ng = bpy.data.node_groups.new(group_name, "CompositorNodeTree")
            has_img_out = any(
                getattr(it, "in_out", None) == "OUTPUT" and it.name == "Image" for it in ng.interface.items_tree
            )
            if not has_img_out:
                ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            sc.compositing_node_group = ng
        res = build_node_tree(ng, nodes, links, clear=clear)
        return {"compositor": ng.name, **res}
    raise CheckError("UNSUPPORTED_BLENDER", "Blender 5.x scene.compositing_node_group is required", "blocked")
