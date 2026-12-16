# SPDX-License-Identifier: Apache-2.0
"""Tests for ``mw scene`` declarative Blender grammar across all 11 domains (excluding VSE)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from meshwright.blender import runner, static_check
from meshwright.cli.main import main as mw_main
from meshwright.cli.scene import VERB_CATALOG
from meshwright.result import EXIT_BLOCKED, EXIT_OK

_ENV_OK, _, _ENV_REASON, _, _ = runner.check_environment()
requires_blender = pytest.mark.skipif(not _ENV_OK, reason=_ENV_REASON or "a Blender 5.x executable is required")


@pytest.fixture(autouse=True)
def _isolated_daemon_state(tmp_path, monkeypatch):
    from meshwright.blender.daemon import stop_daemon

    state_file = tmp_path / "test_scene_daemon.json"
    monkeypatch.setenv("MESHWRIGHT_DAEMON_STATE", str(state_file))
    yield
    stop_daemon(state_file)


def test_verb_catalog_matches_scene_engine():
    from meshwright.bpy_ops.scene_engine import VERBS

    cli_ops = [r["op"] for r in VERB_CATALOG]
    engine_ops = list(VERBS.keys())
    assert cli_ops == engine_ops
    assert len(cli_ops) >= 60


def test_cli_scene_verbs_listing(capsys):
    assert mw_main(["scene", "verbs"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "camera.move" in out and "render.still" in out and "compositor.set" in out

    assert mw_main(["scene", "verbs", "--category", "camera", "--json"]) == EXIT_OK
    rows = json.loads(capsys.readouterr().out)
    assert [r["op"] for r in rows] == ["camera.create", "camera.set", "camera.move", "camera.activate", "camera.frame"]


def test_static_check_catches_bl5_007_compositor(tmp_path):
    bad = tmp_path / "old_comp.py"
    bad.write_text("import bpy\nnode = tree.nodes.new('CompositorNodeComposite')\n", encoding="utf-8")
    report = static_check.run_static_check([bad], run_ruff=False, run_pyright=False)
    assert not report["ok"]
    assert [(f["code"], f["line"]) for f in report["pattern_findings"]] == [("BL5-007", 2)]


def test_scene_engine_passes_static_check():
    bpy_ops_dir = runner.PACKAGE_DIR / "bpy_ops"
    py_files = sorted(bpy_ops_dir.glob("*.py"))
    report = static_check.run_static_check(py_files, run_ruff=False, run_pyright=False)
    assert report["ok"], report["pattern_findings"]


@pytest.mark.blender
@requires_blender
def test_scene_apply_full_domain_pipeline(tmp_path, capsys):
    """End-to-end single-session pipeline exercising objects, BMesh, modifiers, GeoNodes,
    materials/nodes, lighting/Kelvin/world, camera moves, rigging/keyframes, physics,
    compositor, EEVEE/Cycles rendering, multiview, animation, texture bake and multi-format IO."""
    blend_out = tmp_path / "full_scene.blend"
    still_eevee = tmp_path / "still_eevee.png"
    still_cycles = tmp_path / "still_cycles.png"
    multiview_dir = tmp_path / "multiview"
    anim_dir = tmp_path / "anim"
    bake_png = tmp_path / "bake_diffuse.png"
    out_glb = tmp_path / "export.glb"
    out_obj = tmp_path / "export.obj"
    out_stl = tmp_path / "export.stl"
    receipt_json = tmp_path / "receipt.json"

    ops = [
        {"op": "scene.new"},
        {"op": "scene.units", "system": "METRIC", "scale_length": 1.0, "length_unit": "METERS"},
        {"op": "scene.timeline", "frame_start": 1, "frame_end": 12, "frame_current": 1, "fps": 24},
        {"op": "collection.create", "name": "Props"},
        {"op": "collection.create", "name": "Studio"},
        # Objects & hierarchy
        {
            "op": "object.create",
            "kind": "plane",
            "name": "Floor",
            "location": [0, 0, 0],
            "params": {"size": 12},
            "collection": "Studio",
        },
        {"op": "object.create", "kind": "cube", "name": "HeroCube", "location": [0, 0, 1.0], "collection": "Props"},
        {
            "op": "object.create",
            "kind": "sphere",
            "name": "Cutter",
            "location": [0.6, 0, 1.4],
            "params": {"radius": 0.4},
            "collection": "Props",
        },
        {
            "op": "object.create",
            "kind": "text",
            "name": "TitleText",
            "location": [0, 2.5, 1.2],
            "params": {"body": "MW", "extrude": 0.08},
        },
        {"op": "object.create", "kind": "empty", "name": "RigRoot", "location": [0, 0, 0]},
        {"op": "object.parent", "child": "HeroCube", "parent": "RigRoot"},
        {"op": "object.duplicate", "name": "HeroCube", "new_name": "FallBox", "location": [-2.2, 0, 3.0]},
        {"op": "object.unparent", "child": "FallBox"},
        # BMesh modeling, UV & conversion
        {"op": "mesh.edit", "name": "HeroCube", "action": "bevel", "params": {"offset": 0.08, "segments": 2}},
        {"op": "mesh.uv_project", "name": "HeroCube", "method": "smart"},
        {"op": "mesh.convert", "name": "TitleText"},
        {"op": "object.shade", "name": "HeroCube", "smooth": True},
        # Modifiers & Geometry Nodes
        {
            "op": "modifier.add",
            "object_name": "HeroCube",
            "mod_type": "BOOLEAN",
            "name": "Cut",
            "props": {"operation": "DIFFERENCE", "object": "Cutter"},
            "apply": True,
        },
        {"op": "object.delete", "names": ["Cutter"]},
        {"op": "modifier.add", "object_name": "Floor", "mod_type": "SOLIDIFY", "props": {"thickness": 0.05}},
        {"op": "modifier.geonodes", "object_name": "TitleText", "node_group": "MW_PassThrough"},
        # Materials & Shader Node Graph
        {"op": "material.create", "name": "HeroMat", "base_color": "#2A6B6E", "metallic": 0.4, "roughness": 0.35},
        {"op": "material.assign", "object_name": "HeroCube", "material_name": "HeroMat"},
        {
            "op": "material.nodes",
            "material_name": "FloorProc",
            "nodes": [
                {"id": "out", "type": "ShaderNodeOutputMaterial"},
                {"id": "bsdf", "type": "ShaderNodeBsdfPrincipled", "inputs": {"Roughness": 0.6}},
                {"id": "noise", "type": "ShaderNodeTexNoise", "inputs": {"Scale": 4.0}},
                {"id": "ramp", "type": "ShaderNodeValToRGB"},
            ],
            "links": [
                {"from_node": "noise", "from_socket": "Fac", "to_node": "ramp", "to_socket": "Fac"},
                {"from_node": "ramp", "from_socket": "Color", "to_node": "bsdf", "to_socket": "Base Color"},
                {"from_node": "bsdf", "from_socket": "BSDF", "to_node": "out", "to_socket": "Surface"},
            ],
        },
        {"op": "material.assign", "object_name": "Floor", "material_name": "FloorProc"},
        # Lighting (Kelvin) & World
        {
            "op": "light.create",
            "name": "KeyLight",
            "light_type": "AREA",
            "location": [3.0, -3.0, 4.0],
            "aim": "HeroCube",
            "energy": 350,
            "kelvin": 4800,
            "size": 2.0,
            "collection": "Studio",
        },
        {"op": "light.set", "name": "KeyLight", "energy": 420},
        {"op": "world.set", "color": [0.02, 0.04, 0.05], "strength": 0.8},
        # Cameras & cinematography moves
        {
            "op": "camera.create",
            "name": "MainCam",
            "location": [0, -6.0, 2.2],
            "aim": "HeroCube",
            "fov_deg": 45.0,
            "dof": {"enabled": True, "focus_object": "HeroCube", "fstop": 2.8},
        },
        {"op": "camera.move", "name": "MainCam", "dolly": 0.8, "truck": 0.4, "pedestal": 0.2, "aim": "HeroCube"},
        {
            "op": "camera.move",
            "name": "MainCam",
            "orbit_target": "HeroCube",
            "orbit_azimuth_deg": 20.0,
            "orbit_elevation_deg": 5.0,
        },
        {
            "op": "camera.create",
            "name": "TopCam",
            "location": [0, 0, 8.0],
            "aim": [0, 0, 0],
            "cam_type": "ORTHO",
            "ortho_scale": 8.0,
            "activate": False,
        },
        {"op": "scene.marker", "name": "Shot01", "frame": 1, "camera": "MainCam"},
        {"op": "scene.marker", "name": "Shot02", "frame": 6, "camera": "TopCam"},
        # Armature, posing, constraint & Blender 5.x slotted-action keyframes
        {
            "op": "armature.create",
            "name": "TestRig",
            "bones": [
                {"name": "Root", "head": [0, 0, 0], "tail": [0, 0, 0.5]},
                {"name": "Tip", "parent": "Root", "tail": [0, 0, 1.0]},
            ],
            "location": [2.2, 0, 0],
        },
        {"op": "armature.pose", "armature_name": "TestRig", "bone_name": "Tip", "rotation_deg": [0, 25, 0]},
        {
            "op": "constraint.add",
            "object_name": "TopCam",
            "constraint_type": "TRACK_TO",
            "target": "HeroCube",
            "props": {"track_axis": "TRACK_NEGATIVE_Z", "up_axis": "UP_Y"},
        },
        {
            "op": "keyframe.set",
            "target": "HeroCube",
            "data_path": "rotation_deg",
            "keyframes": [{"frame": 1, "value": [0, 0, 0]}, {"frame": 10, "value": [0, 0, 90]}],
            "interpolation": "LINEAR",
        },
        {
            "op": "keyframe.set",
            "target": "MainCam",
            "data_path": "data.lens",
            "keyframes": [{"frame": 1, "value": 35.0}, {"frame": 10, "value": 50.0}],
        },
        {
            "op": "keyframe.set",
            "target": "TestRig",
            "bone": "Tip",
            "data_path": "rotation_deg",
            "keyframes": [{"frame": 1, "value": [0, 0, 0]}, {"frame": 10, "value": [0, 45, 0]}],
        },
        # Physics
        {"op": "physics.rigidbody", "object_name": "Floor", "body_type": "PASSIVE"},
        {"op": "physics.rigidbody", "object_name": "FallBox", "body_type": "ACTIVE", "mass": 2.0},
        {"op": "physics.collision", "object_name": "Floor"},
        {"op": "physics.force_field", "name": "Wind", "field_type": "WIND", "strength": 5.0},
        {"op": "physics.bake", "frame_start": 1, "frame_end": 10},
        # Blender 5.x Compositor
        {
            "op": "compositor.set",
            "nodes": [
                {"id": "rl", "type": "CompositorNodeRLayers"},
                {"id": "glare", "type": "CompositorNodeGlare"},
                {"id": "out", "type": "NodeGroupOutput"},
            ],
            "links": [
                {"from_node": "rl", "from_socket": "Image", "to_node": "glare", "to_socket": "Image"},
                {"from_node": "glare", "from_socket": "Image", "to_node": "out", "to_socket": "Image"},
            ],
        },
        # Rendering (EEVEE, Cycles, Multiview, Animation, Cycles Texture Bake)
        {
            "op": "render.still",
            "output_path": str(still_eevee),
            "engine": "eevee",
            "width": 160,
            "height": 90,
            "samples": 4,
            "frame": 1,
        },
        {
            "op": "render.still",
            "output_path": str(still_cycles),
            "engine": "cycles",
            "width": 160,
            "height": 90,
            "samples": 4,
            "denoise": True,
            "view_transform": "AgX",
            "exposure": -0.5,
            "frame": 5,
        },
        {
            "op": "render.multiview",
            "output_dir": str(multiview_dir),
            "engine": "workbench",
            "width": 128,
            "height": 72,
            "frame": 1,
        },
        {
            "op": "render.animation",
            "output_dir": str(anim_dir),
            "frame_start": 1,
            "frame_end": 3,
            "frame_step": 2,
            "engine": "workbench",
            "width": 128,
            "height": 72,
        },
        {
            "op": "render.bake",
            "object_name": "HeroCube",
            "output_path": str(bake_png),
            "bake_type": "DIFFUSE",
            "width": 128,
            "height": 128,
            "samples": 4,
        },
        # Multi-format exports
        {"op": "io.export", "path": str(out_glb), "objects": ["HeroCube"]},
        {"op": "io.export", "path": str(out_obj), "objects": ["HeroCube"]},
        {"op": "io.export", "path": str(out_stl), "objects": ["HeroCube"]},
    ]
    spec_path = tmp_path / "pipeline.json"
    spec_path.write_text(json.dumps({"ops": ops}, indent=2), encoding="utf-8")

    code = mw_main(
        [
            "scene",
            "apply",
            "--spec",
            str(spec_path),
            "--out",
            str(blend_out),
            "--receipt",
            str(receipt_json),
            "--out-dir",
            str(tmp_path / "logs"),
        ]
    )
    raw_out = capsys.readouterr().out
    assert code == EXIT_OK, raw_out
    env = json.loads(raw_out.strip().splitlines()[-1])
    assert env["status"] == "ok" and env["steps_executed"] == len(ops) + 1
    assert receipt_json.is_file()
    for path in (blend_out, still_eevee, still_cycles, bake_png, out_glb, out_obj, out_stl):
        assert path.is_file() and path.stat().st_size > 0, f"Missing output: {path}"
    assert len(list(multiview_dir.glob("*.png"))) == 2
    assert len(list(anim_dir.glob("*.png"))) == 2


@pytest.mark.blender
@requires_blender
def test_scene_cli_shortcuts_camera_render_convert_and_info(tmp_path, capsys):
    """Verify high-frequency CLI shortcuts: object, light, camera (create/move/frame/render),
    render, info, convert and blocked error handling."""
    b1 = tmp_path / "s1.blend"
    b2 = tmp_path / "s2.blend"
    b3 = tmp_path / "s3.blend"
    b4 = tmp_path / "s4.blend"
    preview = tmp_path / "cam_preview.png"
    final_png = tmp_path / "final.png"
    converted_glb = tmp_path / "cube.glb"
    converted_obj = tmp_path / "cube.obj"

    assert (
        mw_main(
            [
                "scene",
                "object",
                "create",
                "--kind",
                "cube",
                "--name",
                "Box",
                "--location",
                "0",
                "0",
                "1",
                "--out",
                str(b1),
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()

    assert (
        mw_main(
            [
                "scene",
                "light",
                str(b1),
                "create",
                "--name",
                "SunKey",
                "--type",
                "SUN",
                "--kelvin",
                "5600",
                "--energy",
                "3",
                "--out",
                str(b2),
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()

    assert (
        mw_main(
            [
                "scene",
                "camera",
                str(b2),
                "--create",
                "--name",
                "ShotCam",
                "--frame",
                "Box",
                "--lens",
                "50",
                "--out",
                str(b3),
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()

    assert (
        mw_main(
            [
                "scene",
                "camera",
                str(b3),
                "--name",
                "ShotCam",
                "--dolly",
                "0.5",
                "--pan",
                "10",
                "--aim",
                "Box",
                "--out",
                str(b4),
                "--render",
                str(preview),
                "--engine",
                "workbench",
                "--width",
                "160",
                "--height",
                "90",
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()
    assert b4.is_file() and preview.is_file() and preview.stat().st_size > 0

    assert (
        mw_main(
            [
                "scene",
                "render",
                str(b4),
                "--out",
                str(final_png),
                "--engine",
                "eevee",
                "--width",
                "160",
                "--height",
                "90",
                "--samples",
                "4",
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()
    assert final_png.is_file() and final_png.stat().st_size > 0

    assert mw_main(["scene", "info", str(b4), "--detailed"]) == EXIT_OK
    info = json.loads(capsys.readouterr().out)
    assert info["active_camera"] == "ShotCam"
    assert any(lt["name"] == "SunKey" for lt in info["lights"])
    assert any(o["name"] == "Box" and "world_bbox" in o for o in info["objects"])

    # Convert .blend -> .glb -> .obj
    assert mw_main(["scene", "convert", str(b4), str(converted_glb), "--objects", "Box"]) == EXIT_OK
    capsys.readouterr()
    assert converted_glb.is_file() and converted_glb.stat().st_size > 0

    assert mw_main(["scene", "convert", str(converted_glb), str(converted_obj)]) == EXIT_OK
    capsys.readouterr()
    assert converted_obj.is_file() and converted_obj.stat().st_size > 0

    # Blocked error on unknown object
    assert (
        mw_main(
            [
                "scene",
                "object",
                str(b4),
                "transform",
                "--name",
                "NoSuchObj",
                "--location",
                "1",
                "2",
                "3",
                "--out",
                str(tmp_path / "nope.blend"),
            ]
        )
        == EXIT_BLOCKED
    )
    capsys.readouterr()


@pytest.mark.blender
@requires_blender
def test_warm_daemon_session_cache_and_shape_keys(tmp_path, monkeypatch, capsys):
    """Verify persistent warm Blender daemon: start, in-memory '-' session, save, cache hit, shape_key and stop."""
    from meshwright.blender.daemon import exec_via_daemon, stop_daemon

    state_file = tmp_path / "daemon.json"
    monkeypatch.setenv("MESHWRIGHT_DAEMON_STATE", str(state_file))
    humanoid = Path(__file__).resolve().parent / "data" / "humanoid.glb"
    saved = tmp_path / "session_out.blend"

    try:
        assert mw_main(["scene", "daemon", "start", "--idle-timeout", "60"]) == EXIT_OK
        started = json.loads(capsys.readouterr().out)
        assert started["ok"] and started["running"]

        # Build & mutate purely in RAM via '-' session (no disk I/O between steps).
        assert mw_main(["scene", "object", "-", "create", "--kind", "cube", "--name", "WarmBox"]) == EXIT_OK
        capsys.readouterr()
        assert mw_main(["scene", "camera", "-", "--create", "--name", "WarmCam", "--frame", "WarmBox"]) == EXIT_OK
        capsys.readouterr()
        assert mw_main(["scene", "camera", "-", "--dolly", "0.25", "--pan", "5"]) == EXIT_OK
        move_env = json.loads(capsys.readouterr().out)
        assert move_env["daemon"] is True and move_env["cache_hit"] is True

        assert mw_main(["scene", "save", str(saved)]) == EXIT_OK
        capsys.readouterr()
        assert saved.is_file() and saved.stat().st_size > 0

        # Subsequent file-backed command on the exact file we just saved hits the in-memory cache (0ms load).
        assert mw_main(["scene", "info", str(saved)]) == EXIT_OK
        info = json.loads(capsys.readouterr().out)
        assert info["active_camera"] == "WarmCam"

        # Verify shape_key.set on imported humanoid.glb (`Head` mesh).
        code, env = exec_via_daemon(
            [
                {"op": "io.import", "path": str(humanoid), "clear_scene": True},
                {"op": "shape_key.set", "object_name": "Head", "key_name": "smile", "value": 0.6, "frame": 1},
            ]
        )
        assert code == EXIT_OK and env["steps"][1]["result"]["value"] == 0.6

        assert mw_main(["scene", "daemon", "status"]) == EXIT_OK
        st = json.loads(capsys.readouterr().out)
        assert st["running"] and st["requests_served"] >= 5

        assert mw_main(["scene", "daemon", "stop"]) == EXIT_OK
        assert json.loads(capsys.readouterr().out)["stopped"] is True
    finally:
        stop_daemon(state_file)


def test_scene_diff_unit():
    from meshwright.blender.scene_diff import compare_scene_infos

    base = {
        "active_camera": "CamA",
        "world": "World",
        "compositor": None,
        "render": {"engine": "BLENDER_EEVEE", "exposure": 0.0},
        "timeline": {"frame_start": 1, "frame_end": 100, "fps": 24.0},
        "materials": ["MatA"],
        "collections": [{"name": "Col", "objects": 1}],
        "markers": [],
        "cameras": [{"name": "CamA", "lens": 50.0}],
        "lights": [{"name": "Sun", "energy": 3.0}],
        "objects": [{"name": "Cube", "location": [0.0, 0.0, 1.0]}],
    }
    # Tiny float noise is ignored.
    almost = json.loads(json.dumps(base))
    almost["objects"][0]["location"][2] = 1.00001
    assert compare_scene_infos(base, almost)["same"] is True

    # Real edits are reported channel-by-channel.
    changed = json.loads(json.dumps(base))
    changed["objects"][0]["location"] = [1.5, 0.0, 1.0]
    changed["objects"].append({"name": "Sphere", "location": [0.0, 0.0, 0.0]})
    changed["cameras"][0]["lens"] = 35.0
    changed["materials"].append("MatB")
    rep = compare_scene_infos(base, changed)
    assert rep["same"] is False
    assert set(rep["changed_channels"]) == {"objects", "cameras", "materials"}
    assert rep["diff"]["objects"]["added"] == ["Sphere"]
    assert rep["diff"]["objects"]["modified"][0]["name"] == "Cube"
    assert rep["diff"]["cameras"]["modified"][0]["changes"]["lens"] == {"before": 50.0, "after": 35.0}


@pytest.mark.blender
@requires_blender
def test_spatial_place_clash_clearance_visibility_and_look_sheets(tmp_path, capsys):
    """Verify relational placement, BVH clash/clearance, occlusion visibility and non-destructive look sheets."""
    s_blend = tmp_path / "spatial.blend"
    look_single = tmp_path / "look_at.png"
    look_4view = tmp_path / "look_4view.png"
    look_cams = tmp_path / "look_cams.png"
    look_turn = tmp_path / "look_turn.png"

    ops = [
        {"op": "scene.new"},
        {"op": "object.create", "kind": "cube", "name": "Table", "location": [0, 0, 0.5], "scale": [1.5, 1.0, 0.5]},
        {"op": "object.create", "kind": "cube", "name": "Cup", "location": [5, 5, 5], "scale": [0.2, 0.2, 0.2]},
        {"op": "object.create", "kind": "cube", "name": "SideBox", "location": [5, 5, 5], "scale": [0.3, 0.3, 0.3]},
        {"op": "object.create", "kind": "cube", "name": "Wall", "location": [0, -2.5, 1.0], "scale": [2.0, 0.1, 2.0]},
        {
            "op": "object.create",
            "kind": "cube",
            "name": "HiddenTarget",
            "location": [0, 0, 1.2],
            "scale": [0.2, 0.2, 0.2],
        },
        {
            "op": "object.create",
            "kind": "cube",
            "name": "BehindCam",
            "location": [0, -10.0, 1.0],
            "scale": [0.2, 0.2, 0.2],
        },
        {"op": "camera.create", "name": "FrontCam", "location": [0, -5.0, 1.2], "aim": [0, 0, 1.0], "lens": 50.0},
        {
            "op": "camera.create",
            "name": "TopCam",
            "location": [0, 0, 6.0],
            "aim": [0, 0, 0.5],
            "lens": 35.0,
            "activate": False,
        },
        # Place Cup flush on top of Table (top_z = 1.0 -> Cup bottom_z must become 1.0)
        {"op": "spatial.place", "name": "Cup", "on_top_of": "Table", "align": "center", "gap": 0.02},
        # Place SideBox on floor (z=0), 0.25m to the right of Table
        {
            "op": "spatial.place",
            "name": "SideBox",
            "relative_to": "Table",
            "align": "right_of,center_y",
            "snap_to_floor": True,
            "gap": 0.25,
        },
        {"op": "io.save_blend", "path": str(s_blend)},
    ]
    spec = tmp_path / "spatial.json"
    spec.write_text(json.dumps({"ops": ops}), encoding="utf-8")
    assert mw_main(["scene", "apply", "--spec", str(spec)]) == EXIT_OK
    res_env = json.loads(capsys.readouterr().out)
    cup_bounds = res_env["steps"][9]["result"]["bounds"]
    side_bounds = res_env["steps"][10]["result"]["bounds"]
    assert abs(cup_bounds["bottom_z"] - 1.02) < 1e-3
    assert abs(side_bounds["bottom_z"] - 0.0) < 1e-3

    # Clearance between Cup and Table should be ~0.02m and non-intersecting
    assert mw_main(["scene", "check", str(s_blend), "clearance", "--a", "Cup", "--b", "Table"]) == EXIT_OK
    clr = json.loads(capsys.readouterr().out)
    assert clr["intersecting"] is False
    assert abs(clr["vertical_gap_a_above_b"] - 0.02) < 1e-3
    assert abs(clr["min_distance"] - 0.02) < 1e-2

    # Clash check: Cup vs Table -> PASS; push Cup into Table -> FAIL
    assert mw_main(["scene", "check", str(s_blend), "clash", "--objects", "Cup", "--against", "Table"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS"

    assert (
        mw_main(
            ["scene", "object", "-", "transform", "--name", "Cup", "--location", "0", "0", "-0.2", "--mode", "delta"]
        )
        == EXIT_OK
    )
    capsys.readouterr()
    assert mw_main(["scene", "check", "-", "clash", "--objects", "Cup", "--against", "Table"]) == EXIT_OK
    clash = json.loads(capsys.readouterr().out)
    assert clash["verdict"] == "FAIL" and clash["clash_count"] == 1

    # Visibility check from FrontCam: Wall visible, HiddenTarget occluded by Wall, BehindCam out of frame
    assert (
        mw_main(
            [
                "scene",
                "check",
                str(s_blend),
                "visibility",
                "--objects",
                "Wall",
                "HiddenTarget",
                "BehindCam",
                "--camera",
                "FrontCam",
            ]
        )
        == EXIT_OK
    )
    vis_by_name = {o["name"]: o for o in json.loads(capsys.readouterr().out)["objects"]}
    assert vis_by_name["Wall"]["visible"] is True
    assert vis_by_name["HiddenTarget"]["occluded"] is True and "Wall" in vis_by_name["HiddenTarget"]["blockers"]
    assert vis_by_name["BehindCam"]["in_frame"] is False

    # Look verbs: look.at, look.sheet (4-view target + multi-camera), look.turntable (4-angle)
    assert (
        mw_main(
            [
                "scene",
                "look",
                str(s_blend),
                "--target",
                "Table",
                "--out",
                str(look_single),
                "--mode",
                "clay",
                "--width",
                "240",
                "--height",
                "135",
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()
    assert (
        mw_main(
            [
                "scene",
                "look",
                str(s_blend),
                "--target",
                "Table",
                "--sheet",
                "--out",
                str(look_4view),
                "--mode",
                "material",
                "--width",
                "200",
                "--height",
                "120",
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()
    assert (
        mw_main(
            [
                "scene",
                "look",
                str(s_blend),
                "--cameras",
                "FrontCam",
                "TopCam",
                "--out",
                str(look_cams),
                "--mode",
                "wireframe",
                "--width",
                "200",
                "--height",
                "120",
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()
    assert (
        mw_main(
            [
                "scene",
                "look",
                str(s_blend),
                "--target",
                "Table",
                "--turntable",
                "4",
                "--out",
                str(look_turn),
                "--width",
                "180",
                "--height",
                "100",
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()

    for img in (look_single, look_4view, look_cams, look_turn):
        assert img.is_file() and img.stat().st_size > 0, f"Missing look image: {img}"

    # Verify look verbs left ZERO temporary cameras behind.
    assert mw_main(["scene", "info", "-"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["counts"]["cameras"] == 2


@pytest.mark.blender
@requires_blender
def test_checkpoint_rollback_and_blend_diff(tmp_path, capsys):
    """Verify instant named session checkpoints, rollback, and structural ``mw scene diff``."""
    before_b = tmp_path / "before.blend"
    after_b = tmp_path / "after.blend"
    diff_json = tmp_path / "diff.json"

    assert mw_main(["scene", "daemon", "start", "--idle-timeout", "60"]) == EXIT_OK
    capsys.readouterr()
    assert mw_main(["scene", "object", "-", "create", "--kind", "cube", "--name", "Anchor"]) == EXIT_OK
    capsys.readouterr()
    assert mw_main(["scene", "camera", "-", "--create", "--name", "MainCam", "--lens", "50"]) == EXIT_OK
    capsys.readouterr()
    assert mw_main(["scene", "save", str(before_b)]) == EXIT_OK
    capsys.readouterr()

    # Save checkpoint, make destructive changes, diff against before.blend, then roll back!
    assert mw_main(["scene", "checkpoint", "v1"]) == EXIT_OK
    capsys.readouterr()
    assert mw_main(["scene", "object", "-", "create", "--kind", "sphere", "--name", "TempSphere"]) == EXIT_OK
    capsys.readouterr()
    assert mw_main(["scene", "camera", "-", "--name", "MainCam", "--lens", "35"]) == EXIT_OK
    capsys.readouterr()
    assert mw_main(["scene", "save", str(after_b)]) == EXIT_OK
    capsys.readouterr()

    assert mw_main(["scene", "diff", str(before_b), str(after_b), "--out", str(diff_json)]) == EXIT_OK
    diff_summary = json.loads(capsys.readouterr().out)
    assert diff_summary["same"] is False
    assert "objects" in diff_summary["changed_channels"] and "cameras" in diff_summary["changed_channels"]
    full_diff = json.loads(diff_json.read_text(encoding="utf-8"))
    assert full_diff["diff"]["objects"]["added"] == ["TempSphere"]

    # Roll back to checkpoint 'v1': TempSphere must vanish and MainCam lens must return to 50mm.
    assert mw_main(["scene", "rollback", "v1"]) == EXIT_OK
    capsys.readouterr()
    assert mw_main(["scene", "info", "-"]) == EXIT_OK
    restored = json.loads(capsys.readouterr().out)
    obj_names = {o["name"] for o in restored["objects"]}
    assert "Anchor" in obj_names and "TempSphere" not in obj_names
    cam_lens = next(c["lens"] for c in restored["cameras"] if c["name"] == "MainCam")
    assert abs(cam_lens - 50.0) < 1e-3


def test_mcp_protocol_handshake_and_glb_query():
    """Verify MCP JSON-RPC 2.0 handshake, tools/list, Content-Length framing, scene_verbs and glb_query."""
    import io

    from meshwright.cli import mcp_server

    humanoid = Path(__file__).resolve().parent / "data" / "humanoid.glb"
    init = mcp_server.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
    )
    assert init is not None and init["result"]["serverInfo"]["name"] == "meshwright"
    assert mcp_server.handle_jsonrpc({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert mcp_server.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {},
    }

    listed = mcp_server.handle_jsonrpc({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    tool_names = [t["name"] for t in listed["result"]["tools"]]
    assert len(tool_names) == 9 and "scene_apply" in tool_names and "glb_query" in tool_names

    verbs_resp = mcp_server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "scene_verbs", "arguments": {"category": "preset"}},
        }
    )
    assert verbs_resp["result"]["isError"] is False
    verbs_data = json.loads(verbs_resp["result"]["content"][0]["text"])
    assert [v["op"] for v in verbs_data["verbs"]] == ["light.rig", "camera.rig", "material.preset", "object.scatter"]

    glb_resp = mcp_server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "glb_query", "arguments": {"path": str(humanoid), "topic": "morphs"}},
        }
    )
    assert glb_resp["result"]["isError"] is False
    assert json.loads(glb_resp["result"]["content"][0]["text"])[0]["name"] == "smile"

    # Verify both newline-delimited and Content-Length framing round-trips.
    buf = io.BytesIO()
    mcp_server._write_message(buf, {"jsonrpc": "2.0", "id": 9, "method": "ping"}, framed=True)
    buf.seek(0)
    msg, framed = mcp_server._read_message(buf)
    assert framed is True and msg["id"] == 9


@pytest.mark.blender
@requires_blender
def test_tier2_presets_light_camera_material_scatter(tmp_path, capsys):
    """Exercise all high-level film/studio macros in live Blender 5.3 (light, camera, material, scatter)."""
    preview = tmp_path / "preset_studio.png"
    ops = [
        {"op": "scene.new"},
        {"op": "object.create", "kind": "plane", "name": "Floor", "location": [0, 0, 0], "params": {"size": 10}},
        {"op": "object.create", "kind": "cube", "name": "Table", "location": [0, 0, 0.4], "scale": [1.5, 0.8, 0.4]},
        {
            "op": "object.create",
            "kind": "cylinder",
            "name": "Chip",
            "location": [0, 0, 0.82],
            "scale": [0.05, 0.05, 0.01],
        },
        {"op": "object.create", "kind": "cube", "name": "ActorA", "location": [-1.2, 0, 1.0], "scale": [0.2, 0.2, 0.5]},
        {"op": "object.create", "kind": "cube", "name": "ActorB", "location": [1.2, 0, 1.0], "scale": [0.2, 0.2, 0.5]},
        {
            "op": "object.create",
            "kind": "curve_path",
            "name": "Rail",
            "location": [0, -3, 1.5],
            "params": {"points": [[-2, 0, 0], [0, 0.5, 0], [2, 0, 0]]},
        },
        # All 10 material.preset styles
        {"op": "material.preset", "preset": "concrete", "object_name": "Floor"},
        {"op": "material.preset", "preset": "dark_basalt", "object_name": "Table"},
        {"op": "material.preset", "preset": "crimson_chip", "object_name": "Chip"},
        {"op": "material.preset", "preset": "brushed_metal"},
        {"op": "material.preset", "preset": "frosted_glass"},
        {"op": "material.preset", "preset": "matte_paint"},
        {"op": "material.preset", "preset": "emissive_strip"},
        {"op": "material.preset", "preset": "chrome"},
        {"op": "material.preset", "preset": "ceramic"},
        {"op": "material.preset", "preset": "wood"},
        # All 5 object.scatter modes
        {"op": "object.scatter", "source": "Chip", "mode": "stack", "count": 10, "prefix": "ChipStack"},
        {
            "op": "object.scatter",
            "source": "Chip",
            "mode": "grid",
            "count": [2, 2],
            "spacing": 0.4,
            "prefix": "GridChip",
        },
        {
            "op": "object.scatter",
            "source": "Chip",
            "mode": "circle",
            "count": 4,
            "radius": 1.8,
            "align_to_center": True,
            "prefix": "RingChip",
        },
        {
            "op": "object.scatter",
            "source": "Chip",
            "mode": "curve",
            "count": 3,
            "curve_object": "Rail",
            "prefix": "CurveChip",
        },
        {
            "op": "object.scatter",
            "source": "Chip",
            "mode": "surface",
            "count": 4,
            "on_surface": "Table",
            "random_rotation_z": True,
            "random_scale": [0.9, 1.1],
            "prefix": "SurfChip",
        },
        # All 5 light.rig presets
        {"op": "light.rig", "preset": "three_point", "target": "Table", "clear_existing": True},
        {"op": "light.rig", "preset": "rim_silhouette", "target": "Table", "clear_existing": True},
        {"op": "light.rig", "preset": "softbox_studio", "target": "Table", "clear_existing": True},
        {"op": "light.rig", "preset": "daylight_sun", "target": "Table", "clear_existing": True},
        {"op": "light.rig", "preset": "top_chiaroscuro", "target": "Table", "clear_existing": True},
        # All 5 camera.rig presets
        {
            "op": "camera.rig",
            "preset": "dolly_shot",
            "target": "Table",
            "name": "DollyCam",
            "frame_start": 1,
            "frame_end": 24,
        },
        {
            "op": "camera.rig",
            "preset": "orbit_shot",
            "target": "Table",
            "name": "OrbitCam",
            "frame_start": 1,
            "frame_end": 24,
            "activate": False,
        },
        {
            "op": "camera.rig",
            "preset": "pan_sweep",
            "target": "Table",
            "name": "PanCam",
            "frame_start": 1,
            "frame_end": 24,
            "activate": False,
        },
        {
            "op": "camera.rig",
            "preset": "ots_pair",
            "target": ["ActorA", "ActorB"],
            "name": "OTS",
            "frame_start": 1,
            "frame_end": 24,
            "activate": False,
        },
        {
            "op": "camera.rig",
            "preset": "follow_path",
            "target": "Table",
            "name": "PathCam",
            "frame_start": 1,
            "frame_end": 24,
            "activate": False,
        },
        # Render a quick preview of the final studio scene
        {
            "op": "look.sheet",
            "cameras": ["DollyCam", "OTS_A_to_B", "OTS_B_to_A", "OrbitCam"],
            "output_path": str(preview),
            "mode": "material",
            "tile_width": 200,
            "tile_height": 120,
        },
    ]
    spec = tmp_path / "presets.json"
    spec.write_text(json.dumps({"ops": ops}), encoding="utf-8")
    assert mw_main(["scene", "apply", "--spec", str(spec)]) == EXIT_OK
    env = json.loads(capsys.readouterr().out)
    assert env["status"] == "ok" and env["steps_executed"] == len(ops)
    assert preview.is_file() and preview.stat().st_size > 0


@pytest.mark.blender
@requires_blender
def test_mcp_stdio_live_blender_and_repl(tmp_path):
    """Spawn real ``mw mcp`` and ``mw scene repl`` stdio subprocesses against live Blender 5.3."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "MESHWRIGHT_DAEMON_STATE": str(tmp_path / "mcp_daemon.json")}
    look_png = tmp_path / "mcp_look.png"

    # 1. Test `mw mcp --stop-on-exit` over real stdin/stdout JSON-RPC 2.0
    proc = subprocess.Popen(
        [sys.executable, "-m", "meshwright", "mcp", "--stop-on-exit", "--idle-timeout", "60"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdin and proc.stdout

    def send(req: dict) -> dict:
        proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
        proc.stdin.flush()
        line = proc.stdout.readline().decode("utf-8")
        return json.loads(line)

    try:
        r_init = send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert r_init["result"]["serverInfo"]["name"] == "meshwright"
        r_apply = send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "scene_apply",
                    "arguments": {
                        "ops": [
                            {"op": "scene.new"},
                            {"op": "object.create", "kind": "cube", "name": "McpCube", "location": [0, 0, 1]},
                            {"op": "material.preset", "preset": "dark_basalt", "object_name": "McpCube"},
                            {"op": "light.rig", "preset": "top_chiaroscuro", "target": "McpCube"},
                            {"op": "camera.create", "name": "McpCam", "location": [0, -4, 1.5], "aim": "McpCube"},
                        ]
                    },
                },
            }
        )
        assert r_apply["result"]["isError"] is False

        r_cam = send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "scene_camera", "arguments": {"dolly": 0.4, "pan_deg": 12}},
            }
        )
        assert r_cam["result"]["isError"] is False

        r_look = send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "scene_look",
                    "arguments": {
                        "kind": "at",
                        "target": "McpCube",
                        "output_path": str(look_png),
                        "width": 160,
                        "height": 90,
                    },
                },
            }
        )
        assert r_look["result"]["isError"] is False
        assert look_png.is_file() and look_png.stat().st_size > 0
    finally:
        proc.stdin.close()
        proc.wait(timeout=15)
    assert proc.returncode == 0

    # 2. Test `mw scene repl` streaming JSONL pipe
    repl_env = {**os.environ, "MESHWRIGHT_DAEMON_STATE": str(tmp_path / "repl_daemon.json")}
    repl_in = (
        json.dumps({"op": "scene.new"})
        + "\n"
        + json.dumps({"op": "object.create", "kind": "cube", "name": "ReplBox"})
        + "\n"
        + json.dumps({"op": "scene.info"})
        + "\n"
    )
    p_repl = subprocess.run(
        [sys.executable, "-m", "meshwright", "scene", "repl", "--idle-timeout", "30"],
        input=repl_in,
        capture_output=True,
        text=True,
        env=repl_env,
        timeout=30,
    )
    assert p_repl.returncode == 0, p_repl.stderr
    lines = [json.loads(ln) for ln in p_repl.stdout.strip().splitlines()]
    assert len(lines) == 3 and all(ln["status"] == "ok" for ln in lines)
    assert any(o["name"] == "ReplBox" for o in lines[2]["steps"][0]["result"]["objects"])
    from meshwright.blender.daemon import stop_daemon

    stop_daemon(tmp_path / "repl_daemon.json")
