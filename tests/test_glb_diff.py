# SPDX-License-Identifier: Apache-2.0
"""Semantic GLB comparison: by channel and name, independent of BIN layout."""

import json

import numpy as np

from meshwright.glb.diff import compare
from meshwright.glb.edit import Edit, write_track
from meshwright.glb.read import accessor, read_glb

from build import write_glb
from conftest import HUMANOID, PACKED


def test_identical_files_have_no_changes():
    report = compare(HUMANOID, HUMANOID)
    assert report["changed_channels"] == []
    json.dumps(report, allow_nan=False)


def test_added_bone_and_track_touch_only_bones_and_tracks(tmp_path):
    edit = Edit(HUMANOID)
    (tail,) = edit.add_bone(bones=[{"name": "Tail", "parent": "Hips", "translation": [0, 0, -0.12]}])
    edit.write_track(animation="walk", node=tail, path="rotation", times=[0, 1],
                     values=[[0, 0, 0, 1], [0, 0, 0, 1]])
    out = edit.write(tmp_path / "tail.glb")
    report = compare(HUMANOID, out)
    assert report["changed_channels"] == ["bones", "tracks"]
    (bone,) = report["channels"]["bones"]
    assert (bone["name"], bone["change"]) == ("Tail", "added")
    (track,) = report["channels"]["tracks"]
    assert (track["animation"], track["node"], track["change"]) == ("walk", "Tail", "added")


def test_weight_column_change_reports_only_affected_vertices_and_bones(tmp_path):
    doc, blob = read_glb(HUMANOID)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    joints = accessor(doc, blob, attrs["JOINTS_0"], normalized=False)[:, 0]
    names = [doc["nodes"][j]["name"] for j in doc["skins"][0]["joints"]]
    forearm = (joints == names.index("LeftForeArm")).astype(float)
    upper = (joints == names.index("LeftArm")).astype(float)
    edit = Edit(HUMANOID)
    # A column replaces that bone's weight on every vertex, so keep the upper arm at 1.
    edit.set_weights(mesh="Body", columns={"LeftArm": upper + forearm * 0.25})
    out = edit.write(tmp_path / "blend.glb")
    report = compare(HUMANOID, out)
    assert report["changed_channels"] == ["weights"]
    (row,) = report["channels"]["weights"]
    assert row["vertices"] == int(forearm.sum()) == 24
    assert set(row["bones"]) == {"LeftArm", "LeftForeArm"}
    assert row["bbox"]["min"][0] > 0  # left side only (+X)


def test_repacking_reordered_skin_and_influence_slots_are_equivalent(tmp_path):
    assert compare(PACKED, PACKED)["changed_channels"] == []
    doc, blob = read_glb(PACKED)
    raw = bytearray(blob)
    doc["animations"][0]["channels"].reverse()
    doc["skins"][0]["joints"].reverse()
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    for key in ("JOINTS_0", "WEIGHTS_0"):
        index = attrs[key]
        values = accessor(doc, blob, index, normalized=False)[:, ::-1]
        if key == "JOINTS_0":
            values = 1 - values
        view = doc["bufferViews"][doc["accessors"][index]["bufferView"]]
        start = view["byteOffset"]
        raw[start : start + view["byteLength"]] = values.tobytes()
    for view in doc["bufferViews"]:
        view["byteOffset"] += 4
    doc["buffers"][0]["byteLength"] += 4
    repacked = tmp_path / "repacked.glb"
    write_glb(repacked, doc, bytes(4) + raw)
    assert compare(PACKED, repacked)["changed_channels"] == []


def test_tracks_compare_times_values_and_interpolation_independently(tmp_path):
    output = tmp_path / "track.glb"
    write_track(PACKED, output, animation="idle", node="Forearm", path="translation",
                times=[0, 0.5], values=[[0, 0, 0], [3, 0, 0]], interpolation="STEP")
    report = compare(PACKED, output)
    assert report["changed_channels"] == ["tracks"]
    (track,) = report["channels"]["tracks"]
    assert track["node"] == "Forearm" and track["change"] == "modified"
    assert track["fields"]["values"] == {"first": 1, "last": 1, "rows": 1, "max_abs": 2.0}
    assert track["fields"]["times"]["max_abs"] == 0.5
    assert track["fields"]["interpolation"] == {"before": "LINEAR", "after": "STEP"}


def test_named_texture_binding_follows_reordered_references(tmp_path):
    doc, blob = read_glb(PACKED)
    doc["textures"] = [{"name": label, "source": 0} for label in ("base", "normal")]
    material = doc["materials"][0]
    material["normalTexture"]["index"] = 1
    before, after = tmp_path / "before.glb", tmp_path / "after.glb"
    write_glb(before, doc, blob)
    doc["textures"].reverse()
    write_glb(after, doc, blob)
    assert compare(before, after)["changed_channels"] == ["materials"]
    material["normalTexture"]["index"] = 0
    material["pbrMetallicRoughness"]["baseColorTexture"]["index"] = 1
    write_glb(after, doc, blob)
    assert compare(before, after)["changed_channels"] == []


def test_geometry_material_and_texture_changes_are_separate(tmp_path):
    edit = Edit(PACKED)
    doc = edit.doc
    primitive = doc["meshes"][0]["primitives"][0]
    attrs = primitive["attributes"]
    attrs["TEXCOORD_0"] = edit.append([[0, 0], [1, 0], [0, 1]], "VEC2")
    attrs["POSITION"], attrs["NORMAL"] = attrs["NORMAL"], attrs["POSITION"]
    primitive["targets"][0]["POSITION"] = attrs["POSITION"]
    doc["nodes"][1]["translation"] = [0, 1, 0]
    doc["materials"][0]["doubleSided"] = True
    doc["images"][0] = {
        "uri": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="  # noqa: E501
    }
    path = tmp_path / "changed.glb"
    write_glb(path, *edit.snapshot())
    result = compare(PACKED, path)
    assert set(result["changed_channels"]) == {
        "vertices", "normals", "uv", "morphs", "bones", "materials", "textures",
    }
    channels = result["channels"]
    for key in ("vertices", "normals", "uv", "morphs"):
        assert [row["primitive"] for row in channels[key]] == [0]
    assert channels["uv"][0]["change"] == "added"
    assert compare(path, PACKED)["channels"]["uv"][0]["change"] == "removed"
    assert channels["bones"][0]["name"] == "Forearm"
    assert "doubleSided" in channels["materials"][0]["fields"]
    assert "sha256" in channels["textures"][0]["fields"]


def test_diff_ignores_float_noise_free_roundtrip(tmp_path):
    out = Edit(HUMANOID).write(tmp_path / "same.glb")
    assert out.read_bytes() == HUMANOID.read_bytes()
    assert np.array_equal(*(read_glb(p)[1] for p in (HUMANOID, out)))
