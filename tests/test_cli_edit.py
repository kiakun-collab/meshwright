# SPDX-License-Identifier: Apache-2.0
"""`mw edit`: declared channels, receipts, protected outputs, blocked inputs."""

import json

import pytest

from meshwright.cli import edit as edit_cli
from meshwright.cli.main import main
from meshwright.jsonio import digest, read
from meshwright.receipt import SCHEMA
from meshwright.result import EXIT_BLOCKED, EXIT_ERROR, EXIT_OK

from conftest import HUMANOID


def spec(tmp_path, name, value):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(value))
    return path


def test_add_bone_writes_model_and_receipt(tmp_path):
    bone = spec(tmp_path, "bone", {"bones": [{"name": "Tail", "parent": "Hips", "translation": [0, 0, -0.12]}]})
    out = tmp_path / "out"
    assert main(["edit", "add-bone", str(HUMANOID), "--spec", str(bone), "--out", str(out)]) == EXIT_OK
    receipt = read(out / "receipt.json")
    assert receipt["schema"] == SCHEMA and receipt["status"] == "ok"
    assert receipt["allowed_channels"] == ["bones"] and receipt["changed_channels"] == ["bones"]
    assert receipt["input_sha256"][str(HUMANOID.resolve())] == digest(HUMANOID)
    assert receipt["output_sha256"] == {str((out / "model.glb").resolve()): digest(out / "model.glb")}
    assert receipt["metrics"] == {"changed_records": {"bones": 1}}


def test_multiple_tracks_in_one_spec(tmp_path):
    times = [0, 0.5, 1]
    still = [[0, 0, 0, 1]] * 3
    tracks = spec(tmp_path, "tracks", {"tracks": [
        {"animation": "idle", "node": "Head", "path": "rotation", "times": times, "values": still},
        {"animation": "wave", "node": "RightArm", "path": "rotation", "times": times, "values": still,
         "create": True},
    ]})
    out = tmp_path / "out"
    assert main(["edit", "track", str(HUMANOID), "--spec", str(tracks), "--out", str(out)]) == EXIT_OK
    assert read(out / "receipt.json")["metrics"]["changed_records"] == {"tracks": 2}


def test_zero_morph_and_weights(tmp_path):
    out = tmp_path / "morph"
    morph = spec(tmp_path, "morph", {"mesh": "Head", "target": "smile"})
    assert main(["edit", "zero-morph", str(HUMANOID), "--spec", str(morph), "--out", str(out)]) == EXIT_OK
    assert read(out / "receipt.json")["changed_channels"] == ["morphs"]
    out = tmp_path / "weights"
    weights = spec(tmp_path, "weights", {"mesh": "Head", "columns": {"Neck": 0.5}})
    assert main(["edit", "weights", str(HUMANOID), "--spec", str(weights), "--out", str(out)]) == EXIT_OK
    assert read(out / "receipt.json")["changed_channels"] == ["weights"]


@pytest.mark.parametrize("value, code", [
    ({"bones": [{"name": "Hips", "parent": "Spine"}]}, "DUPLICATE_BONE"),
    ({"bones": [{"name": "Tail", "parent": "Nope"}]}, "MISSING_TARGET"),
    ({"bones": [{"name": "Tail", "parent": "Hips", "colour": 1}]}, "INVALID_SPEC"),
])
def test_bad_specs_are_blocked_with_receipt_and_no_model(tmp_path, capsys, value, code):
    out = tmp_path / "out"
    assert main(["edit", "add-bone", str(HUMANOID), "--spec", str(spec(tmp_path, "s", value)),
                 "--out", str(out)]) == EXIT_BLOCKED
    receipt = read(out / "receipt.json")
    assert receipt["status"] == "blocked" and receipt["output_sha256"] == {}
    assert receipt["warnings"][0].startswith(code)
    assert not (out / "model.glb").exists()
    assert "nothing written" in capsys.readouterr().err


def test_failed_attempt_can_reuse_its_directory_but_other_content_is_protected(tmp_path):
    out = tmp_path / "out"
    bad = spec(tmp_path, "bad", {"bones": [{"name": "Hips", "parent": "Spine"}]})
    good = spec(tmp_path, "good", {"bones": [{"name": "Tail", "parent": "Hips"}]})
    assert main(["edit", "add-bone", str(HUMANOID), "--spec", str(bad), "--out", str(out)]) == EXIT_BLOCKED
    assert main(["edit", "add-bone", str(HUMANOID), "--spec", str(good), "--out", str(out)]) == EXIT_OK
    before = (out / "model.glb").read_bytes()
    assert main(["edit", "add-bone", str(HUMANOID), "--spec", str(good), "--out", str(out)]) == EXIT_BLOCKED
    assert (out / "model.glb").read_bytes() == before


def test_undeclared_channel_change_removes_output(tmp_path, monkeypatch):
    def sneaky(edit, spec):
        edit.doc["materials"][0]["doubleSided"] = True
        edit.allow("materials", 0, "doubleSided")

    monkeypatch.setitem(edit_cli.OPERATIONS, "weights", (("weights",), sneaky, "", ""))
    out = tmp_path / "out"
    result = main(["edit", "weights", str(HUMANOID), "--spec", str(spec(tmp_path, "s", {})), "--out", str(out)])
    assert result == EXIT_ERROR
    receipt = read(out / "receipt.json")
    assert receipt["status"] == "error" and receipt["changed_channels"] == ["materials"]
    assert receipt["warnings"][0].startswith("UNDECLARED_CHANNEL_CHANGE")
    assert not (out / "model.glb").exists()


def test_missing_input_is_blocked(tmp_path):
    bone = spec(tmp_path, "bone", {"bones": [{"name": "Tail", "parent": "Hips"}]})
    assert main(["edit", "add-bone", str(tmp_path / "nope.glb"), "--spec", str(bone),
                 "--out", str(tmp_path / "out")]) == EXIT_BLOCKED


def test_diff_and_inspect_commands(tmp_path, capsys):
    assert main(["diff", str(HUMANOID), str(HUMANOID)]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["result"]["changed_channels"] == []
    assert main(["inspect", str(HUMANOID)]) == EXIT_OK
    summary = json.loads(capsys.readouterr().out)
    assert summary["triangles"] == 216 and summary["max_bone_influences"] == 1
    assert main(["diff", str(HUMANOID), str(tmp_path / "missing.glb")]) == EXIT_BLOCKED
