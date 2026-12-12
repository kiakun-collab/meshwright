# SPDX-License-Identifier: GPL-3.0-or-later
"""Round-trip tests for ``meshwright.bpy_ops``, run inside real Blender through the runner.

Each Blender test writes a small script built from ``_run_in_blender``'s body, runs it
with :func:`meshwright.blender.runner.run_script` and reads back the JSON it returns.
A few pure-Python helpers of ``io_glb`` are tested on the host without Blender.
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from meshwright.blender import runner
from meshwright.bpy_ops.io_glb import compare_fingerprints, glb_fingerprint, normalize_triangles
from meshwright.glb.read import read_glb

from build import write_glb

DATA = Path(__file__).resolve().parent / "data"
HUMANOID = DATA / "humanoid.glb"
PACKED = DATA / "packed.glb"

_ENV_OK, _, _ENV_REASON, _, _ = runner.check_environment()
requires_blender = pytest.mark.skipif(not _ENV_OK, reason=_ENV_REASON or "a Blender 5.x executable is required")


def _run_in_blender(tmp_path: Path, name: str, body: str, *, use_gpu: bool = False) -> dict:
    """Run ``body`` as the body of ``_run(args, timer)`` inside Blender; return its JSON result.

    ``work`` (the test's tmp_path) is in scope; the body must ``return`` a dict.
    """
    script = tmp_path / f"{name}.py"
    out_json = tmp_path / f"{name}_out.json"
    indented = "\n".join("    " + line if line else "" for line in body.strip("\n").splitlines())
    script.write_text(
        "from __future__ import annotations\n"
        "from pathlib import Path\n"
        "from meshwright.bpy_ops.script_skeleton import TimingRecorder, run_guarded\n"
        "def _run(args: list[str], timer: TimingRecorder) -> dict:\n"
        f"    work = Path({str(tmp_path)!r})\n"
        f"{indented}\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(run_guarded(_run, result_path_index=0))\n",
        encoding="utf-8",
    )
    res = runner.run_script(script, [str(out_json)], out_dir=tmp_path, use_gpu=use_gpu,
                            usage_log=tmp_path / "usage.jsonl")
    payload = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    assert res.status == "ok", f"{res.reason_code} {res.reason_detail}\n{payload}\n{res.stdout_tail}"
    return payload


def _static_humanoid(tmp_path: Path) -> Path:
    """The humanoid fixture without animation clips (see test_humanoid_import_export_round_trip)."""
    doc, binary = read_glb(HUMANOID)
    doc.pop("animations")
    return write_glb(tmp_path / "humanoid_static.glb", doc, binary)


def _decode_png(path: Path) -> np.ndarray:
    """Minimal decoder for 8-bit, non-interlaced RGB/RGBA PNGs (avoids a Pillow dependency)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, header = 8, b"", None
    while pos < len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        chunk = data[pos + 8 : pos + 8 + length]
        if tag == b"IHDR":
            header = struct.unpack(">IIBBBBB", chunk)
        elif tag == b"IDAT":
            idat += chunk
        pos += 12 + length
    assert header is not None
    width, height, depth, color_type, _, _, interlace = header
    assert depth == 8 and interlace == 0 and color_type in (2, 6), header
    channels = 3 if color_type == 2 else 4
    raw = zlib.decompress(idat)
    stride = width * channels
    out = np.zeros((height, stride), dtype=np.int32)
    prev = np.zeros(stride, dtype=np.int32)
    for y in range(height):
        start = y * (stride + 1)
        kind = raw[start]
        line = np.frombuffer(raw[start + 1 : start + 1 + stride], dtype=np.uint8).astype(np.int32)
        cur = np.zeros(stride, dtype=np.int32)
        for x in range(stride):
            left = cur[x - channels] if x >= channels else 0
            up = prev[x]
            up_left = prev[x - channels] if x >= channels else 0
            if kind == 0:
                pred = 0
            elif kind == 1:
                pred = left
            elif kind == 2:
                pred = up
            elif kind == 3:
                pred = (left + up) // 2
            else:
                p = left + up - up_left
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - up_left)
                pred = left if pa <= pb and pa <= pc else (up if pb <= pc else up_left)
            cur[x] = (line[x] + pred) & 0xFF
        out[y] = cur
        prev = cur
    return out.reshape(height, width, channels).astype(np.uint8)


# --------------------------------------------------------------------------- host-side io_glb helpers


def test_triangle_order_normalization():
    _, sha_a = normalize_triangles([0, 1, 2, 2, 3, 0])
    _, sha_b = normalize_triangles([3, 0, 2, 1, 2, 0])  # reordered triangles + cyclic rotation, same winding
    _, sha_flipped = normalize_triangles([0, 2, 1, 2, 3, 0])  # reversed winding must differ
    assert sha_a == sha_b
    assert sha_a != sha_flipped

    def fp(sha):
        prim = {"vertices": 4, "triangles": 2, "norm_tris_sha256": sha, "uv_sets": {}, "target_count": 0,
                "target_pos_sha256": [], "material": None}
        return {"meshes": [{"name": "M", "morph_names": [], "primitives": [prim]}],
                "skins": [], "materials": [], "images": [], "animations": {}}

    assert compare_fingerprints(fp(sha_a), fp(sha_b)) == []
    assert compare_fingerprints(fp(sha_a), fp(sha_flipped)) == ["M[0] normalized triangles mismatch"]
    assert compare_fingerprints(fp(sha_a), fp(sha_flipped), allow_changes=["triangles"]) == []


def test_fingerprint_of_fixtures():
    fp = glb_fingerprint(HUMANOID)
    assert [m["name"] for m in fp["meshes"]] == ["Body", "Head"]
    head = fp["meshes"][1]
    assert head["morph_names"] == ["smile"] and head["primitives"][0]["target_count"] == 1
    assert fp["skins"][0]["joint_count"] == 22
    assert set(fp["animations"]) == {"walk", "idle"}
    assert fp["images"][0]["size"] == [4, 4] and fp["images"][0]["colorspaces"] == ["sRGB"]
    assert compare_fingerprints(fp, glb_fingerprint(HUMANOID)) == []
    json.dumps(fp)  # fingerprints travel in JSON results

    packed = glb_fingerprint(PACKED)
    assert packed["meshes"] and compare_fingerprints(packed, glb_fingerprint(PACKED)) == []


def test_fingerprint_compare_tolerates_round_off_but_not_edits(tmp_path):
    doc, binary = read_glb(HUMANOID)
    binary = bytearray(binary)
    head = doc["meshes"][1]["primitives"][0]
    target = doc["accessors"][head["targets"][0]["POSITION"]]
    view = doc["bufferViews"][target["bufferView"]]
    start = view.get("byteOffset", 0) + target.get("byteOffset", 0)
    values = np.frombuffer(bytes(binary[start : start + target["count"] * 12]), dtype="<f4").reshape(-1, 3)
    before = glb_fingerprint(HUMANOID)

    noisy = values + np.float32(2e-8) * np.sign(values)
    binary[start : start + noisy.nbytes] = noisy.astype("<f4").tobytes()
    after_noise = glb_fingerprint(write_glb(tmp_path / "noise.glb", doc, bytes(binary)))
    assert after_noise["meshes"][1]["primitives"][0]["target_pos_sha256"] != \
        before["meshes"][1]["primitives"][0]["target_pos_sha256"]
    assert compare_fingerprints(before, after_noise) == []

    edited = values.copy()
    moved = int(np.argmax(np.abs(edited).sum(axis=1)))
    edited[moved] *= 0.5
    binary[start : start + edited.nbytes] = edited.astype("<f4").tobytes()
    after_edit = glb_fingerprint(write_glb(tmp_path / "edit.glb", doc, bytes(binary)))
    assert compare_fingerprints(before, after_edit) == ["Head[0] morph target displacements mismatch"]
    assert compare_fingerprints(before, after_edit, allow_changes=["shape_keys"]) == []

    # Swapping two rows keeps every column sum but must still be caught.
    swapped = values.copy()
    nonzero = np.flatnonzero(np.abs(values).sum(axis=1) > 0)
    zero = np.flatnonzero(np.abs(values).sum(axis=1) == 0)
    swapped[[nonzero[0], zero[0]]] = swapped[[zero[0], nonzero[0]]]
    binary[start : start + swapped.nbytes] = swapped.astype("<f4").tobytes()
    after_swap = glb_fingerprint(write_glb(tmp_path / "swap.glb", doc, bytes(binary)))
    assert compare_fingerprints(before, after_swap) == ["Head[0] morph target displacements mismatch"]


def test_fingerprint_compare_ignores_joint_order():
    fp = glb_fingerprint(HUMANOID)
    reordered = json.loads(json.dumps(fp))
    reordered["skins"][0]["joint_names"].reverse()
    assert compare_fingerprints(fp, reordered) == []
    renamed = json.loads(json.dumps(fp))
    renamed["skins"][0]["joint_names"][0] = "Pelvis"
    assert compare_fingerprints(fp, renamed)[0].startswith("skins mismatch")


# --------------------------------------------------------------------------- inside Blender


@pytest.mark.blender
@requires_blender
def test_5x_enums_and_deleted_apis(tmp_path):
    data = _run_in_blender(
        tmp_path,
        "enums_5x",
        """
import bpy
import numpy as np
from mathutils import Vector
from meshwright.bpy_ops.io_glb import export_glb
from meshwright.errors import CheckError

bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
scene = bpy.context.scene
try:
    scene.render.engine = "BLENDER_EEVEE_NEXT"  # meshwright: allow
    raise AssertionError("the EEVEE Next engine id should be rejected in Blender 5.x")
except TypeError:
    pass
scene.render.engine = "BLENDER_EEVEE"
scene.render.image_settings.media_type = "IMAGE"
scene.render.image_settings.file_format = "PNG"

bpy.ops.mesh.primitive_cube_add(size=1.0)
cube = bpy.context.object
assert not hasattr(cube.data, "use_auto_smooth")  # meshwright: allow
act = bpy.data.actions.new("CheckAct")
assert not hasattr(act, "fcurves")  # meshwright: allow

v = Vector((1.0, 2.0, 3.0))
try:
    v += np.array([1.0, 0.0, 0.0])
    raise AssertionError("Vector += ndarray should fail")
except (AttributeError, TypeError):
    pass

try:
    export_glb(work / "bad.glb", objects=[cube], export_image_format="PNG")  # meshwright: allow
    raise AssertionError("export_image_format='PNG' should be blocked")
except CheckError as exc:
    assert exc.code == "INVALID_EXPORT_ENUM" and exc.status == "blocked"

res = export_glb(work / "ok.glb", objects=[cube], export_image_format="AUTO")
return {"version": bpy.app.version_string, "meshes": len(res.fingerprint["meshes"])}
""",
    )
    assert data["status"] == "ok" and data["meshes"] == 1
    assert data["version"].startswith("5.")


@pytest.mark.blender
@requires_blender
def test_import_glb_merge_vertices_and_reorder_detection(tmp_path):
    # Non-indexed quad: 2 triangles sharing a diagonal -> 6 split vertices, 4 unique positions.
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="<f4").tobytes()
    uv = np.array([[0, 0], [1, 0], [0, 1], [0, 0], [1, 1], [0, 1]], dtype="<f4").tobytes()
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "QuadSplit"}],
        "meshes": [{"name": "QuadSplit", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}}]}],
        "buffers": [{"byteLength": len(pos) + len(uv)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
            {"buffer": 0, "byteOffset": len(pos), "byteLength": len(uv)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 6, "type": "VEC2"},
        ],
    }
    split_glb = write_glb(tmp_path / "quad_split.glb", doc, pos + uv)

    data = _run_in_blender(
        tmp_path,
        "merge_vertices",
        f"""
import bpy
import numpy as np
from meshwright.glb import read as glb_inspect
from meshwright.bpy_ops.io_glb import _gltf_positions_in_blender_space, _match_vertex_order, export_glb, import_glb

glb_path = {str(split_glb)!r}
imp_nomerge = import_glb(glb_path, merge_vertices=False, clear_scene=True, verify_vertex_order=True)
m0 = imp_nomerge.meshes[0]
nomerge_verts = len(m0.data.vertices)
assert nomerge_verts == 6
assert not imp_nomerge.has_reordering
assert imp_nomerge.vertex_maps[m0.name] == list(range(6))

imp_merge = import_glb(glb_path, merge_vertices=True, clear_scene=True, verify_vertex_order=True)
m1 = imp_merge.meshes[0]
merge_verts = len(m1.data.vertices)
assert merge_verts == 4
assert imp_merge.has_reordering

# Deliberate reorder: swap the coordinates of vertex 0 and vertex 1 in Blender.
bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
bpy.ops.mesh.primitive_plane_add(size=2.0)
plane = bpy.context.object
plane.name = "Plane"
plane_glb = work / "plane.glb"
export_glb(plane_glb, objects=[plane], verify_readback=True)

imp_plane = import_glb(plane_glb, merge_vertices=False, clear_scene=True, verify_vertex_order=True)
pm = imp_plane.meshes[0]
assert not imp_plane.has_reordering
c0 = pm.data.vertices[0].co.copy()
c1 = pm.data.vertices[1].co.copy()
pm.data.vertices[0].co = c1
pm.data.vertices[1].co = c0
doc, binary = glb_inspect.read_glb(plane_glb)
src_pos = _gltf_positions_in_blender_space(doc, binary, 0)
dst_pos = np.array([list(v.co) for v in pm.data.vertices], dtype=np.float64)
reordered_map = _match_vertex_order(src_pos, dst_pos)
assert reordered_map[0] == 1 and reordered_map[1] == 0

return {{"nomerge_verts": nomerge_verts, "merge_verts": merge_verts, "reordered_map": reordered_map}}
""",
    )
    assert data["nomerge_verts"] == 6 and data["merge_verts"] == 4
    assert data["reordered_map"][:2] == [1, 0]


@pytest.mark.blender
@requires_blender
def test_custom_normals_clear_recalc_and_readback(tmp_path):
    data = _run_in_blender(
        tmp_path,
        "custom_normals",
        """
import bpy
import bmesh
from meshwright.bpy_ops.io_glb import export_glb, import_glb
from meshwright.bpy_ops.normals import has_custom_normals, recalculate_normals

bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
bpy.ops.mesh.primitive_cube_add(size=1.0)
cube = bpy.context.object
cube.data.normals_split_custom_set_from_vertices([(0.0, 0.0, 1.0)] * len(cube.data.vertices))
glb_path = work / "custom_normals.glb"
export_glb(glb_path, objects=[cube], verify_readback=True)

imp = import_glb(glb_path, merge_vertices=True, clear_scene=True, verify_vertex_order=False)
obj = imp.meshes[0]
assert has_custom_normals(obj)

# Without clearing custom normals, a bmesh recalculation leaves the stale (0, 0, 1) vertex normals.
bm = bmesh.new()
bm.from_mesh(obj.data)
bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
bm.to_mesh(obj.data)
bm.free()
assert abs(obj.data.vertices[0].normal.z - 1.0) < 1e-4

info = recalculate_normals(obj, clear_custom=True, verify=True)
assert not info["has_custom_normals"]
assert info["cleared_custom_normals"]
assert info["max_readback_diff"] < 1e-3
return info
""",
    )
    assert data["cleared_custom_normals"] and not data["has_custom_normals"]


@pytest.mark.blender
@requires_blender
def test_shape_keys_weights_and_actions_roundtrip(tmp_path):
    data = _run_in_blender(
        tmp_path,
        "sk_weights_actions",
        """
import bpy
import numpy as np
from meshwright.bpy_ops.actions import ensure_action_channelbag, list_fcurves, read_fcurve, write_fcurve
from meshwright.bpy_ops.io_glb import export_glb, import_glb
from meshwright.bpy_ops.shape_keys import ensure_basis, list_shape_keys, read_shape_key, remove_shape_key
from meshwright.bpy_ops.shape_keys import write_shape_key
from meshwright.bpy_ops.weights import normalize_and_limit, read_weights, write_weights
from meshwright.errors import CheckError

bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
bpy.ops.object.armature_add()
arm = bpy.context.object
arm.name = "TestRig"
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.data.edit_bones
eb[0].name = "Bone0"
for i in range(1, 6):
    b = eb.new(f"Bone{i}")
    b.head = (0, 0, i * 0.1)
    b.tail = (0, 0, (i + 1) * 0.1)
    b.parent = eb[f"Bone{i - 1}"]
bpy.ops.object.mode_set(mode="OBJECT")

bpy.ops.mesh.primitive_cube_add(size=1.0)
mesh_obj = bpy.context.object
mesh_obj.name = "TestMesh"
mesh_obj.parent = arm
mod = mesh_obj.modifiers.new("Armature", "ARMATURE")
mod.object = arm

# 1. Shape keys
ensure_basis(mesh_obj)
n = len(mesh_obj.data.vertices)
deltas = np.zeros((n, 3), dtype=np.float32)
deltas[:, 2] = 0.05
write_shape_key(mesh_obj, "corr_test", deltas, value=0.0, verify=True)
assert list_shape_keys(mesh_obj) == ["Basis", "corr_test"]
assert float(np.max(np.abs(read_shape_key(mesh_obj, "corr_test") - deltas))) < 1e-5
try:
    write_shape_key(mesh_obj, "Basis", deltas)
    raise AssertionError("overwriting Basis must be blocked")
except CheckError as exc:
    assert exc.code == "CANNOT_OVERWRITE_BASIS"
try:
    write_shape_key(mesh_obj, "bad_dims", deltas[:-1])
    raise AssertionError("wrong delta shape must be blocked")
except CheckError as exc:
    assert exc.code == "SHAPE_KEY_DIM_MISMATCH"

# 2. Weights: 6 bones -> limit 4 + normalize, and emptying a group is blocked
raw_w = {f"Bone{i}": np.full(n, float(i + 1), dtype=np.float32) for i in range(6)}
w_res = write_weights(mesh_obj, raw_w, max_influences=4, normalize=True, verify=True)
assert w_res["max_influences_cap"] == 4
got_w = read_weights(mesh_obj)
mat = np.column_stack([got_w[f"Bone{i}"] for i in range(6)])
assert np.all(np.count_nonzero(mat > 1e-6, axis=1) <= 4)
assert np.allclose(mat.sum(axis=1), 1.0, atol=1e-4)

try:
    write_weights(mesh_obj, {"Bone5": np.zeros(n, dtype=np.float32)})
    raise AssertionError("Emptying a non-empty vertex group must be blocked")
except CheckError as exc:
    assert exc.code == "EMPTY_VERTEX_GROUP_BLOCKED" and exc.status == "blocked"
assert np.any(read_weights(mesh_obj, ["Bone5"])["Bone5"] > 0.1)

normalize_and_limit(mesh_obj, max_influences=4)

# 3. Blender 5.x slotted Action / channelbag
act, slot, _ = ensure_action_channelbag(arm, "Idle")
write_fcurve(act, slot, 'pose.bones["Bone0"].location', 1, [1, 10], [0.0, 0.25], group_name="Bone0")
fr, va = read_fcurve(act, slot, 'pose.bones["Bone0"].location', 1)
assert len(fr) == 2 and abs(float(va[1]) - 0.25) < 1e-5
assert len(list_fcurves(act, slot)) == 1
try:
    read_fcurve(act, slot, 'pose.bones["Bone0"].location', 2)
    raise AssertionError("a missing F-curve must raise")
except CheckError as exc:
    assert exc.code == "MISSING_FCURVE"

# 4. Export and read back the fingerprint
glb_path = work / "rigged.glb"
exp = export_glb(glb_path, objects=[arm, mesh_obj], export_animation_mode="ACTIONS", verify_readback=True)
assert exp.fingerprint["meshes"][0]["morph_names"] == ["corr_test"]
assert exp.fingerprint["skins"][0]["joint_count"] == 6
assert "Idle" in exp.fingerprint["animations"]

# Removing the shape key must make the readback check against the old fingerprint fail.
assert remove_shape_key(mesh_obj, "corr_test")
try:
    export_glb(work / "rigged_mismatch.glb", objects=[arm, mesh_obj], source_fingerprint=exp.fingerprint,
               verify_readback=True)
    raise AssertionError("Mismatch against source_fingerprint must fail readback")
except CheckError as exc:
    assert exc.code == "EXPORT_READBACK_MISMATCH"

# Re-import
imp = import_glb(glb_path, merge_vertices=False, clear_scene=True, verify_vertex_order=False)
assert len(imp.meshes) == 1 and len(imp.armatures) == 1
return {"joints": exp.fingerprint["skins"][0]["joint_count"], "morphs": exp.fingerprint["meshes"][0]["morph_names"]}
""",
    )
    assert data["joints"] == 6 and data["morphs"] == ["corr_test"]


@pytest.mark.blender
@requires_blender
def test_humanoid_import_export_round_trip(tmp_path):
    """Import the humanoid fixture, edit one morph through shape_keys, export with the fingerprint check.

    Animation clips are stripped first: Blender resamples clips and adds rest-pose channels on
    export, which the strict check reports as an animation change.
    """
    static = _static_humanoid(tmp_path)
    data = _run_in_blender(
        tmp_path,
        "humanoid_round_trip",
        f"""
import numpy as np
from meshwright.bpy_ops.io_glb import export_glb, glb_fingerprint, import_glb
from meshwright.bpy_ops.shape_keys import list_shape_keys, read_shape_key, write_shape_key
from meshwright.errors import CheckError

src = Path({str(static)!r})
source_fp = glb_fingerprint(src)
imp = import_glb(src, merge_vertices=False, clear_scene=True, verify_vertex_order=True)
assert not imp.has_reordering, imp.reordered_meshes
assert len(imp.armatures) == 1 and len(imp.meshes) == 2
head = next(m for m in imp.meshes if m.data.shape_keys)
assert list_shape_keys(head) == ["Basis", "smile"]

same = export_glb(work / "same.glb", objects=[*imp.armatures, *imp.meshes], source_fingerprint=source_fp)

smile = read_shape_key(head, "smile")
write_shape_key(head, "smile", smile * 2.0)
try:
    export_glb(work / "edited_blocked.glb", objects=[*imp.armatures, *imp.meshes], source_fingerprint=source_fp)
    raise AssertionError("an unannounced morph change must be blocked")
except CheckError as exc:
    assert exc.code == "EXPORT_READBACK_MISMATCH" and "morph target" in str(exc)
edited = export_glb(work / "edited.glb", objects=[*imp.armatures, *imp.meshes], source_fingerprint=source_fp,
                    allow_changes=["shape_keys"])
return {{
    "meshes": [m["name"] for m in same.fingerprint["meshes"]],
    "joints": same.fingerprint["skins"][0]["joint_count"],
    "smile_max": float(np.abs(smile).max()),
    "edited": str(edited.path),
}}
""",
    )
    assert sorted(data["meshes"]) == ["Body", "Head"]
    assert data["joints"] == 22 and data["smile_max"] > 0.0
    before = glb_fingerprint(_static_humanoid(tmp_path))
    after = glb_fingerprint(Path(data["edited"]))
    assert compare_fingerprints(before, after) == ["Head[0] morph target displacements mismatch"]


@pytest.mark.blender
@requires_blender
def test_srgb_byte_image_no_double_encoding(tmp_path):
    skin_rgb = np.array([254, 174, 101], dtype=np.uint8)
    out_png = tmp_path / "skin_srgb.png"
    data = _run_in_blender(
        tmp_path,
        "srgb_check",
        """
import numpy as np
from meshwright.bpy_ops.render_preview import write_srgb_byte_image

skin_rgb = np.array([254, 174, 101], dtype=np.uint8)
arr = np.broadcast_to(skin_rgb, (4, 4, 3)).copy()
out_png = work / "skin_srgb.png"
write_srgb_byte_image("SkinSwatch", arr, out_png)
return {"out_png": str(out_png)}
""",
    )
    assert Path(data["out_png"]) == out_png.resolve() and out_png.is_file()
    got = _decode_png(out_png)[..., :3].astype(int)
    max_diff = int(np.max(np.abs(got - skin_rgb.astype(int))))
    assert max_diff <= 1, f"Double sRGB shift detected: got {got[0, 0].tolist()} vs {skin_rgb.tolist()}"


@pytest.mark.blender
@requires_blender
def test_bvh_cache_reuse_and_eevee_render_preview(tmp_path):
    data = _run_in_blender(
        tmp_path,
        "bvh_and_eevee",
        """
import bpy
from mathutils import Vector
from meshwright.bpy_ops.bvh_cache import BVHCache
from meshwright.bpy_ops.render_preview import render_preview
from meshwright.errors import CheckError

bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
bpy.ops.mesh.primitive_cube_add(size=1.0)
cube = bpy.context.object

cache = BVHCache()
loc1, _, _, d1 = cache.find_nearest(cube, Vector((2.0, 0.0, 0.0)), world_space=True)
loc2, _, _, d2 = cache.find_nearest(cube, Vector((0.0, 2.0, 0.0)), world_space=True)
hit_loc, _, _, _ = cache.ray_cast(cube, Vector((3.0, 0.0, 0.0)), Vector((-1.0, 0.0, 0.0)), world_space=True)
assert cache.misses == 1 and cache.hits == 2
assert loc1 is not None and loc2 is not None and hit_loc is not None and d1 > 1.0 and d2 > 1.0
assert abs(hit_loc.x - 0.5) < 1e-5

try:
    render_preview(work / "no_camera.png", width=16, height=16, samples=1)
    raise AssertionError("rendering without a camera must be blocked")
except CheckError as exc:
    assert exc.code == "MISSING_CAMERA"

bpy.ops.object.camera_add(location=(3.0, -3.0, 2.0))
cam = bpy.context.object
cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.scene.camera = cam
bpy.ops.object.light_add(type="SUN", location=(2.0, -2.0, 4.0))

preview_png = render_preview(work / "eevee_preview.png", width=64, height=64, samples=4)
assert preview_png.is_file() and preview_png.stat().st_size > 100
return {"hits": cache.hits, "misses": cache.misses, "png": str(preview_png)}
""",
        use_gpu=True,
    )
    assert data["misses"] == 1 and data["hits"] == 2
    png = _decode_png(Path(data["png"]))
    assert png.shape[:2] == (64, 64)
    assert png[..., :3].std() > 1.0, "the preview render is a flat image"
