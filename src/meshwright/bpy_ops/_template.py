# SPDX-License-Identifier: GPL-3.0-or-later
"""TODO: one line on what this Blender script does.

Run it with:  mw blender run this_script.py -- <in.glb> <out.glb> <result.json>
Check it with: mw blender check this_script.py
Never run it with --python-expr or a heredoc.
"""

from __future__ import annotations

from pathlib import Path

from meshwright.bpy_ops.io_glb import export_glb, glb_fingerprint, import_glb
from meshwright.bpy_ops.script_skeleton import (
    TimingRecorder,
    require_non_empty,
    run_guarded,
)


def _execute(args: list[str], timer: TimingRecorder) -> dict[str, object]:
    if len(args) < 3:
        raise ValueError("usage: script.py -- <in.glb> <out.glb> <result.json>")
    src_glb, dst_glb = Path(args[0]), Path(args[1])

    source_fp = glb_fingerprint(src_glb)
    # clear_scene=True starts from an empty factory scene.
    imported = import_glb(
        src_glb, merge_vertices=False, clear_scene=True, verify_vertex_order=False
    )
    timer.mark_loaded()

    meshes = require_non_empty(imported.meshes, "imported meshes")
    # TODO: your edit goes here (add `import bpy` at the top if you need it).
    # Prefer meshwright.bpy_ops helpers: they read back what they wrote and
    # raise CheckError instead of failing silently.

    export_res = export_glb(
        dst_glb,
        objects=[*imported.armatures, *meshes],
        source_fingerprint=source_fp,
        verify_readback=True,
    )
    return {"meshes": [m.name for m in meshes], "out_glb": str(export_res.path)}


if __name__ == "__main__":
    # Writes {"status", ..., "timing_ms"} to args[2].
    # Exit 0 ok, 2 blocked, 1 error.
    raise SystemExit(run_guarded(_execute, result_path_index=2))
