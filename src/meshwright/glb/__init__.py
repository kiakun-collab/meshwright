# SPDX-License-Identifier: Apache-2.0
"""Read, query, compare and edit packed glTF 2.0 (.glb) files without a DCC.

Pure Python + NumPy. Also importable from Blender's bundled Python.
"""

from meshwright.glb.diff import compare
from meshwright.glb.edit import Edit, add_bone, fingerprint, roundtrip, set_weights, write_track, zero_morph
from meshwright.glb.query import query_glb
from meshwright.glb.read import accessor, read_glb, strip_bad_tangents, summarize

__all__ = [
    "Edit",
    "accessor",
    "add_bone",
    "compare",
    "fingerprint",
    "query_glb",
    "read_glb",
    "roundtrip",
    "set_weights",
    "strip_bad_tangents",
    "summarize",
    "write_track",
    "zero_morph",
]
