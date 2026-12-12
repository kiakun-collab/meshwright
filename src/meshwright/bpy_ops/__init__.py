# SPDX-License-Identifier: GPL-3.0-or-later
"""Verified Blender 5.x bpy helpers with read-back assertions. Import only inside Blender."""

from meshwright.bpy_ops.actions import (
    ensure_action_channelbag,
    list_fcurves,
    read_fcurve,
    write_fcurve,
)
from meshwright.bpy_ops.bvh_cache import BVHCache
from meshwright.bpy_ops.io_glb import (
    ExportResult,
    ImportResult,
    compare_fingerprints,
    export_glb,
    glb_fingerprint,
    import_glb,
    normalize_triangles,
)
from meshwright.bpy_ops.normals import (
    clear_custom_normals,
    has_custom_normals,
    recalculate_normals,
)
from meshwright.bpy_ops.render_preview import (
    configure_eevee,
    render_preview,
    write_srgb_byte_image,
)
from meshwright.bpy_ops.script_skeleton import (
    TimingRecorder,
    parse_script_args,
    require_non_empty,
    run_guarded,
    to_jsonable,
    write_json,
)
from meshwright.bpy_ops.shape_keys import (
    ensure_basis,
    list_shape_keys,
    read_shape_key,
    remove_shape_key,
    write_shape_key,
)
from meshwright.bpy_ops.weights import (
    normalize_and_limit,
    read_weights,
    write_weights,
)

__all__ = [
    "BVHCache",
    "ExportResult",
    "ImportResult",
    "TimingRecorder",
    "clear_custom_normals",
    "compare_fingerprints",
    "configure_eevee",
    "ensure_action_channelbag",
    "ensure_basis",
    "export_glb",
    "glb_fingerprint",
    "has_custom_normals",
    "import_glb",
    "list_fcurves",
    "list_shape_keys",
    "normalize_and_limit",
    "normalize_triangles",
    "parse_script_args",
    "read_fcurve",
    "read_shape_key",
    "read_weights",
    "recalculate_normals",
    "remove_shape_key",
    "render_preview",
    "require_non_empty",
    "run_guarded",
    "to_jsonable",
    "write_fcurve",
    "write_json",
    "write_shape_key",
    "write_srgb_byte_image",
    "write_weights",
]
