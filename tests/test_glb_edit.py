# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from meshwright.errors import CheckError
from meshwright.glb import edit as glb_edit
from meshwright.glb.read import _chunks, accessor, read_glb

from build import write_glb

FIXTURE = Path(__file__).parent / "data" / "packed.glb"


class GlbEditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "edited.glb"

    def check_error(self, code, operation, *args, **kwargs):
        with self.assertRaises(CheckError) as raised:
            operation(*args, **kwargs)
        self.assertEqual(raised.exception.code, code)

    def test_inspect_fingerprints_geometry_tracks_and_texture_use(self):
        info = glb_edit.fingerprint(FIXTURE)
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["nodes"][1]["parent"], 0)
        self.assertEqual(info["meshes"][0]["morph_names"], ["corr_idle", "keep"])
        self.assertEqual(info["meshes"][0]["primitives"][0]["vertices"], 3)
        self.assertEqual(info["skins"][0]["joints"], [0, 1])
        self.assertEqual(len(info["animations"][0]["tracks"]), 2)
        self.assertEqual([item["color_space_rgb"] for item in info["material_texture_slots"][0]],
                         ["sRGB", "linear"])
        self.assertEqual(len(info["images"][0]["sha256"]), 64)
        self.assertEqual(info["accessors"][5]["sha256"], info["accessors"][6]["sha256"])

    def test_inspect_rejects_bad_header(self):
        self.output.write_bytes(b"not a GLB")
        self.check_error("INVALID_GLB", glb_edit.fingerprint, self.output)

    def test_roundtrip_keeps_json_padding_binary_and_unknown_chunk(self):
        glb_edit.roundtrip(FIXTURE, self.output)
        self.assertEqual(FIXTURE.read_bytes(), self.output.read_bytes())
        self.check_error("OUTPUT_OVERWRITES_INPUT", glb_edit.roundtrip, FIXTURE, FIXTURE)

    def test_column_update_reads_normalized_integer_weights(self):
        glb_edit.set_weights(FIXTURE, self.output, mesh="Robe", columns={"Root": 0, "Forearm": [1, 2, 3]})
        after, blob = read_glb(self.output)
        first, second = after["meshes"][0]["primitives"]
        joints = accessor(after, blob, first["attributes"]["JOINTS_0"])
        weights = accessor(after, blob, first["attributes"]["WEIGHTS_0"])
        np.testing.assert_array_equal(joints[weights > 0], [1, 1, 1])
        np.testing.assert_array_equal(weights.sum(axis=1), np.ones(3))
        self.assertEqual(second, read_glb(FIXTURE)[0]["meshes"][0]["primitives"][1])

    def test_weight_rows_keep_four_strongest_and_renormalize(self):
        bones = [{"name": f"Extra{i}", "parent": 0} for i in range(4)]
        glb_edit.add_bone(FIXTURE, self.output, bones=bones)
        result = self.output.with_name("weights.glb")
        glb_edit.set_weights(self.output, result, mesh="Cloth", joints=[list(range(6))] * 3,
                             weights=[[1, 2, 3, 4, 5, 6]] * 3)
        after, blob = read_glb(result)
        attrs = after["meshes"][0]["primitives"][0]["attributes"]
        np.testing.assert_array_equal(accessor(after, blob, attrs["JOINTS_0"]), [[5, 4, 3, 2]] * 3)
        np.testing.assert_allclose(accessor(after, blob, attrs["WEIGHTS_0"]),
                                   [[6 / 18, 5 / 18, 4 / 18, 3 / 18]] * 3)

    def test_weights_reject_all_zero_and_preserve_existing_destination(self):
        self.output.write_bytes(b"previous output")
        self.check_error("ZERO_VERTEX_WEIGHTS", glb_edit.set_weights, FIXTURE, self.output,
                         mesh=0, columns={"Root": 0, "Forearm": 0})
        self.assertEqual(self.output.read_bytes(), b"previous output")

    def test_bones_support_implicit_bind_and_new_parent(self):
        glb_edit.add_bone(FIXTURE, self.output, bones=[
            {"name": "Tip", "parent": "Forearm", "translation": [2, 0, 0]},
            {"name": "Tip child", "parent": "Tip", "translation": [0, 3, 0]},
        ])
        d, blob = read_glb(self.output)
        self.assertEqual(d["nodes"][1]["children"], [3])
        self.assertEqual(d["nodes"][3]["children"], [4])
        self.assertEqual(d["skins"][0]["joints"], [0, 1, 3, 4])
        matrices = accessor(d, blob, d["skins"][0]["inverseBindMatrices"])
        np.testing.assert_array_equal(matrices[:, 12:15], [[0, 0, 0], [0, 0, 0], [-2, 0, 0], [-2, -3, 0]])

    def test_bones_reject_duplicate_names_and_missing_parent(self):
        for name, parent, code in [
            ("Root", "Forearm", "DUPLICATE_BONE"), ("Tip", "Missing", "MISSING_TARGET"),
        ]:
            with self.subTest(code=code):
                self.check_error(code, glb_edit.add_bone, FIXTURE, self.output,
                                 bones=[{"name": name, "parent": parent}])
                self.assertFalse(self.output.exists())

    def test_track_replacement_keeps_other_channel_using_shared_sampler(self):
        glb_edit.write_track(FIXTURE, self.output, animation="idle", node="Root", path="translation",
                             times=[0, 1], values=[[0, 0, 0], [0, 1, 0]])
        d, blob = read_glb(self.output)
        clip = d["animations"][0]
        first, second = clip["channels"]
        self.assertEqual((first["sampler"], second["sampler"]), (1, 0))
        self.assertEqual(clip["samplers"][1]["extras"], {"version": 1})
        self.assertEqual(clip["samplers"][1]["input"], clip["samplers"][0]["input"])
        np.testing.assert_array_equal(accessor(d, blob, clip["samplers"][1]["output"]),
                                      [[0, 0, 0], [0, 1, 0]])

    def test_track_can_reuse_sampler_or_create_cubic_clip(self):
        glb_edit.write_track(FIXTURE, self.output, animation="idle", node="Forearm", path="translation",
                             times=[0, 1], values=[[0, 0, 0], [1, 0, 0]])
        self.assertEqual(self.output.read_bytes(), FIXTURE.read_bytes())
        result = self.output.with_name("cubic.glb")
        glb_edit.write_track(self.output, result, animation="new", node="Root", path="rotation",
                             times=[0, 2], values=[[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]] * 2,
                             interpolation="CUBICSPLINE", create=True)
        d, binary = read_glb(result)
        sampler = d["animations"][1]["samplers"][0]
        self.assertEqual(sampler["interpolation"], "CUBICSPLINE")
        self.assertEqual(accessor(d, binary, sampler["output"]).shape, (6, 4))

    def test_track_rejects_mismatched_frame_counts_and_repeated_times(self):
        self.check_error("INVALID_VALUES", glb_edit.write_track, FIXTURE, self.output,
                         animation=0, node=0, path="scale", times=[0, 1], values=[[1, 1, 1]])
        self.check_error("INVALID_FRAME_TIMES", glb_edit.write_track, FIXTURE, self.output,
                         animation=0, node=0, path="scale", times=[0, 0], values=[[1, 1, 1]] * 2)
        self.assertFalse(self.output.exists())

    def test_batch_reuses_staged_time_and_applies_bones_to_multiple_skins(self):
        doc, blob = read_glb(FIXTURE)
        doc["skins"].append({"joints": [0, 1]})
        source = self.output.with_name("two_skins.glb")
        write_glb(source, doc, blob)
        editor = glb_edit.Edit(source)
        bone, = editor.add_bone(skin=[0, 1], bones=[{"name": "Tip", "parent": "Forearm"}])
        for node in (bone, 0):
            editor.write_track(animation="idle", node=node, path="rotation",
                               times=[0, 2], values=[[0, 0, 0, 1]] * 2)
        editor.write_track(animation="idle", node="Robe", path="weights",
                           times=[0, 2], values=[[0, 0.5], [0, 0.25]])
        editor.set_weights(mesh="Robe", columns={"Tip": 0.2})
        editor.write(self.output)
        doc, blob = read_glb(self.output)
        self.assertEqual([skin["joints"] for skin in doc["skins"]], [[0, 1, bone]] * 2)
        clip = doc["animations"][0]
        added = [clip["samplers"][row["sampler"]] for row in clip["channels"][2:]]
        self.assertEqual(len({sampler["input"] for sampler in added}), 1)
        self.assertEqual(added[0], added[1])
        np.testing.assert_array_equal(accessor(doc, blob, added[2]["output"]).ravel(), [0, .5, 0, .25])

    def test_zero_sparse_target_of_only_one_primitive(self):
        glb_edit.zero_morph(FIXTURE, self.output, mesh="Robe", target="corr_idle", primitive=0)
        d, blob = read_glb(self.output)
        a, b = d["meshes"][0]["primitives"]
        first, second = a["targets"][0]["POSITION"], b["targets"][0]["POSITION"]
        np.testing.assert_array_equal(accessor(d, blob, first), np.zeros((3, 3)))
        np.testing.assert_array_equal(accessor(d, blob, second)[1], [1, 2, 3])
        self.assertEqual(d["accessors"][first]["extras"], {"tag": "sparse"})
        self.assertEqual(d["accessors"][first]["min"], [0, 0, 0])
        self.assertEqual(_chunks(self.output)[1][1], _chunks(FIXTURE)[1][1])

    def test_zero_strided_target_preserves_stride_and_shared_view(self):
        glb_edit.zero_morph(FIXTURE, self.output, mesh=0, target="keep")
        d, blob = read_glb(self.output)
        first = d["meshes"][0]["primitives"][0]
        target, normal = first["targets"][1]["POSITION"], first["attributes"]["NORMAL"]
        self.assertEqual(d["bufferViews"][d["accessors"][target]["bufferView"]]["byteStride"], 24)
        np.testing.assert_array_equal(accessor(d, blob, target), np.zeros((3, 3)))
        np.testing.assert_array_equal(accessor(d, blob, normal)[0], [9, 8, 7])

    def test_zero_morph_rejects_unknown_name(self):
        self.check_error("MISSING_TARGET", glb_edit.zero_morph, FIXTURE, self.output,
                         mesh=0, target="typo")
        self.assertFalse(self.output.exists())

    def test_readback_rejects_altered_chunks_and_publishes_nothing(self):
        def corrupted(path):
            chunks = _chunks(path)
            if Path(path) != FIXTURE:
                kind, blob = chunks[1]
                chunks[1] = (kind, bytes([blob[0] ^ 1]) + blob[1:])
            return chunks

        self.output.write_bytes(b"previous output")
        with patch.object(glb_edit, "_chunks", side_effect=corrupted):
            self.check_error("GLB_READBACK_MISMATCH", glb_edit.zero_morph, FIXTURE, self.output,
                             mesh=0, target="corr_idle")
        self.assertEqual(self.output.read_bytes(), b"previous output")
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])


if __name__ == "__main__":
    unittest.main()
