# SPDX-License-Identifier: Apache-2.0
"""`mw q` through the real parser: GLB topics, JSON selection, previews, errors."""

import json

import pytest

from meshwright.cli.main import main
from meshwright.cli.q import query
from meshwright.glb.edit import write_track
from meshwright.jsonio import read, write
from meshwright.result import EXIT_BLOCKED, EXIT_OK

from conftest import HUMANOID, PACKED


@pytest.fixture
def run(capsys):
    def invoke(*args):
        assert main(["q", *map(str, args)]) == EXIT_OK
        output = capsys.readouterr().out
        assert len(output.splitlines()) == 1
        return json.loads(output)

    return invoke


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "report.json"
    write(path, {
        "status": "warn",
        "metrics": {
            "triangles": {"value": 216, "status": "pass"},
            "influences": {"value": 5, "status": "fail"},
            "uv_sets": {"value": 1, "status": "pass"},
        },
        "issues": [
            {"code": "OVER_4_INFLUENCES", "severity": "warn"},
            {"code": "OVER_4_INFLUENCES", "severity": "warn"},
            {"code": "MISSING_UV", "severity": "fail"},
        ],
    })
    return path


def test_overview_lists_meshes_clips_and_bones(run):
    result = run(HUMANOID)["result"]
    assert result["bones"] == 22
    assert [a["name"] for a in result["animations"]] == ["walk", "idle"]
    assert [m["mesh"] for m in result["meshes"]] == ["Body", "Head"]


def test_bones_match_and_rest_position(run):
    (arm,) = run(HUMANOID, "bones", "--match", "leftforearm")["result"]
    assert arm["parent"] == "LeftArm"
    assert arm["rest_world"] == pytest.approx([0.43, 1.41, 0.0], abs=1e-6)


def test_track_sampled_between_keys(run):
    (track,) = run(HUMANOID, "tracks", "--clip", "walk", "--match", "LeftUpLeg", "--time", "0.25")["result"]
    assert track["keys"] == 25 and track["interpolation"] == "LINEAR"
    assert track["value"] == pytest.approx([0.21644, 0, 0, 0.97630], abs=1e-4)  # 25 degrees about X


def test_interpolates_packed_fixture():
    assert query(PACKED, "tracks", match="Forearm", time=0.25, path="0.value") == [0.25, 0, 0]


def test_cubic_morph_track_keeps_both_components(tmp_path):
    path = tmp_path / "morph.glb"
    write_track(PACKED, path, animation="idle", node="Robe", path="weights", times=[0, 1],
                interpolation="CUBICSPLINE",
                values=[[0, 0], [1, 0], [0, 1], [0, 0], [0, 1], [0, 0]])
    assert query(path, "tracks", channel="weights", time=0.5, path="0.value") == pytest.approx([0.5, 0.625])


def test_weights_by_mesh_and_by_bone(run):
    (body,) = run(HUMANOID, "weights", "--mesh", "BodyMesh")["result"]
    assert body["vertices"] == 408 and body["max_influences"] == 1 and body["unweighted"] == 0
    rows = run(HUMANOID, "weights", "--mesh", "Body", "--by", "bone", "--match", "Left",
               "--where", "vertices=24", "--fields", "bone")["result"]
    assert [r["bone"] for r in rows] == ["LeftArm", "LeftForeArm", "LeftHand", "LeftUpLeg", "LeftLeg", "LeftFoot"]


def test_shapes_textures_bounds_and_materials(run):
    assert run(PACKED, "morphs", "--mesh", "Robe", "--match", "idle")["result"][0]["name"] == "corr_idle"
    assert run(PACKED, "bbox")["result"][0]["size"] == [1, 1, 0]
    assert run(PACKED, "materials")["result"][0]["normalTexture"]["index"] == 0
    assert run(PACKED, "textures")["result"]["images"][0]["size"] == [1, 1]
    assert run(HUMANOID, "textures")["result"]["images"][0]["size"] == [4, 4]
    assert query(PACKED, "weights", path="0.vertices") == 6


def test_json_paths_items_where_fields_and_keys(run, report):
    rows = run(report, "--path", "metrics", "--items", "--where", "status=fail", "--fields", "key,value")["result"]
    assert rows == [{"key": "influences", "value": 5}]
    assert run(report, "--path", "metrics", "--keys")["result"] == ["triangles", "influences", "uv_sets"]
    assert run(report, "--path", "issues.-1.code")["result"] == "MISSING_UV"
    assert run(report, "--fields", "status", "--count", "issues")["result"] == {"status": "warn", "issues_count": 3}


def test_issue_summary(run, report):
    result = run(report, "--issues")["result"]
    assert result == {"total": 3, "by_severity": {"warn": 2, "fail": 1},
                      "by_code": {"OVER_4_INFLUENCES": 2, "MISSING_UV": 1}}


def test_diff_preview_and_full_output(run, tmp_path):
    changed = tmp_path / "changed.glb"
    times = [i / 24 for i in range(25)]
    write_track(HUMANOID, changed, animation="walk", node="Head", path="rotation", times=times,
                values=[[0, 0, 0, 1]] * 25, create=False)
    preview = run(HUMANOID, "--diff", changed)
    assert preview["result"]["changed_channels"] == ["tracks"]
    out = tmp_path / "channels.json"
    run(HUMANOID, "--diff", changed, "--out", out)
    assert read(out) == run(HUMANOID, "--diff", changed, "--full")
    assert read(out)["result"]["channels"]["tracks"][0]["node"] == "Head"


def test_preview_truncates_but_out_keeps_everything(run, tmp_path):
    preview = run(HUMANOID, "bones")
    assert preview["count"] == 22 and preview["truncated"] and len(preview["result"]) == 12
    out = tmp_path / "bones.json"
    assert run(HUMANOID, "bones", "--out", out) == {"out": str(out), "count": 22}
    assert len(read(out)["result"]) == 22


def test_bad_path_and_input_overwrite_are_blocked(tmp_path, capsys, report):
    alias = tmp_path / "alias.json"
    alias.symlink_to(report)
    before = report.read_bytes()
    for flag, value in (("--path", "missing"), ("--out", alias), ("--out", report)):
        assert main(["q", str(report), flag, str(value)]) == EXIT_BLOCKED
        assert "blocked" in capsys.readouterr().err
    assert report.read_bytes() == before and alias.is_symlink()


def test_topic_options_are_validated(capsys):
    assert main(["q", str(HUMANOID), "bones", "--clip", "walk"]) == EXIT_BLOCKED
    assert "--clip" in capsys.readouterr().err
    assert main(["q", str(HUMANOID), "bones", "--diff", str(HUMANOID)]) == EXIT_BLOCKED
