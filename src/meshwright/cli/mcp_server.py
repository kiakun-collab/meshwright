# SPDX-License-Identifier: Apache-2.0
"""``mw mcp``: ultra-thin zero-dependency MCP stdio server backed by the warm headless Blender daemon.

Unlike traditional Blender MCP servers that require agents to write raw ``bpy`` code and
block the GUI viewport thread, ``mw mcp`` exposes 9 high-leverage structured tools covering
all 80 verified Blender 5.x verbs plus in-process GLB queries—running in 3-15 ms over
localhost TCP against a warm headless Blender worker with zero Python/Blender spawn overhead.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from meshwright import __version__
from meshwright.blender.daemon import (
    DEFAULT_IDLE_TIMEOUT,
    daemon_status,
    exec_via_daemon,
    start_daemon,
    stop_daemon,
)
from meshwright.blender.scene_diff import compare_scene_infos
from meshwright.cli.scene import VERB_CATALOG
from meshwright.result import EXIT_BLOCKED, EXIT_ERROR, EXIT_OK

PROTOCOL_VERSION = "2024-11-05"

TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "scene_verbs",
        "description": (
            "List all 80 verified Blender 5.x declarative verbs (spatial, look, preset, camera, render, "
            "objects, modeling, modifiers, lighting, materials, rigging/animation, physics, session, IO). "
            "Instant (0ms, no Blender call)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Optional category filter: scene, object, mesh, modifier, camera, lighting, "
                    "material, animation, physics, render, io, spatial, look, session, preset",
                },
            },
        },
    },
    {
        "name": "scene_info",
        "description": (
            "Inspect the warm in-memory Blender scene (or a .blend file): "
            "objects, cameras, lights, materials, timeline and render settings."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "blend_file": {
                    "type": "string",
                    "description": "Optional .blend path; omit to inspect the live in-memory session.",
                },
                "detailed": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include world bounding boxes for every object.",
                },
            },
        },
    },
    {
        "name": "scene_apply",
        "description": (
            "Execute one or more declarative Blender 5.x verbs in a single 3-15ms RPC against the warm headless "
            "Blender worker. Use `scene_verbs` to discover all 80 verbs (including light.rig, camera.rig, "
            "material.preset, object.scatter, spatial.place, look.sheet, render.still, etc.)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ops": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": 'Ordered list of verb objects, e.g. [{"op": "camera.move", "dolly": 0.5}]',
                },
                "blend_file": {
                    "type": "string",
                    "description": "Optional .blend to load (cached in RAM if unchanged).",
                },
                "session": {
                    "type": "boolean",
                    "default": True,
                    "description": "Operate on the live in-memory scene when blend_file is omitted.",
                },
                "save_out": {"type": "string", "description": "Optional .blend output path to save after ops succeed."},
                "pack_resources": {"type": "boolean", "default": False},
                "use_gpu": {"type": "boolean", "default": False},
            },
            "required": ["ops"],
        },
    },
    {
        "name": "scene_camera",
        "description": (
            "Fast camera move/create/aim/dolly/truck/pedestal/pan/tilt/roll/orbit/frame/DOF "
            "on the warm scene, optionally rendering a preview."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "create": {"type": "boolean", "default": False},
                "location": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "delta": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "aim": {"description": "Target object name or [x, y, z]"},
                "dolly": {"type": "number", "default": 0.0},
                "truck": {"type": "number", "default": 0.0},
                "pedestal": {"type": "number", "default": 0.0},
                "pan_deg": {"type": "number", "default": 0.0},
                "tilt_deg": {"type": "number", "default": 0.0},
                "roll_deg": {"type": "number", "default": 0.0},
                "orbit_target": {"description": "Orbit pivot object name or [x, y, z]"},
                "orbit_azimuth_deg": {"type": "number", "default": 0.0},
                "orbit_elevation_deg": {"type": "number", "default": 0.0},
                "orbit_distance": {"type": "number"},
                "lens": {"type": "number"},
                "fov_deg": {"type": "number"},
                "dof": {
                    "type": "object",
                    "description": "Depth of field settings: {enabled, focus_object, focus_distance, fstop}",
                },
                "frame_objects": {"type": "array", "items": {"type": "string"}},
                "render_out": {"type": "string", "description": "Optional PNG path to render right after moving."},
                "engine": {"type": "string", "enum": ["eevee", "cycles", "workbench"]},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "samples": {"type": "integer"},
                "blend_file": {"type": "string"},
            },
        },
    },
    {
        "name": "scene_place",
        "description": (
            "Relationally place an object (on_top_of, snap_to_floor, relative_to, align, gap, "
            "offset, face_target) with zero manual coordinate math."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "on_top_of": {"type": "string"},
                "snap_to_floor": {"description": "true (z=0) or numeric floor height"},
                "relative_to": {"type": "string"},
                "align": {"description": "center, left, right, front, back, left_of, right_of, in_front_of, behind"},
                "offset": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "gap": {"type": "number", "default": 0.0},
                "face_target": {"description": "Object name or [x, y, z]"},
                "blend_file": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "scene_check",
        "description": (
            "Run spatial checks on the scene: bounds, exact BVH clash, surface clearance, "
            "or camera frustum/ray-cast occlusion visibility."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "check": {"type": "string", "enum": ["bounds", "clash", "clearance", "visibility"]},
                "objects": {"description": "Object/collection name or list (group_a for clash)"},
                "against": {"description": "group_b object/collection for clash"},
                "object_a": {"type": "string"},
                "object_b": {"type": "string"},
                "camera": {"type": "string"},
                "check_occlusion": {"type": "boolean", "default": True},
                "blend_file": {"type": "string"},
            },
            "required": ["check"],
        },
    },
    {
        "name": "scene_look",
        "description": (
            "Fast non-destructive visual inspection: single aimed still (`at`), "
            "labeled multi-camera/4-view contact sheet (`sheet`), or 360-degree `turntable` PNG."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["at", "sheet", "turntable"], "default": "sheet"},
                "output_path": {"type": "string"},
                "target": {"description": "Object(s), collection(s), or [x, y, z]"},
                "cameras": {"type": "array", "items": {"type": "string"}},
                "views": {"type": "array", "items": {"type": "string"}},
                "count": {"type": "integer", "default": 6},
                "mode": {
                    "type": "string",
                    "enum": ["material", "clay", "wireframe", "eevee", "plate"],
                    "default": "material",
                },
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "samples": {"type": "integer", "default": 16},
                "frame": {"type": "integer"},
                "blend_file": {"type": "string"},
            },
            "required": ["output_path"],
        },
    },
    {
        "name": "scene_checkpoint",
        "description": (
            "Manage transactional in-session checkpoints (save, rollback, list), "
            "save the session to .blend, or diff two .blend files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["save", "rollback", "list", "save_blend", "diff"]},
                "name": {"type": "string", "default": "default"},
                "out_path": {"type": "string", "description": "Output .blend path for action='save_blend'"},
                "before_blend": {"type": "string", "description": "Before .blend path for action='diff'"},
                "after_blend": {"type": "string", "description": "After .blend path for action='diff'"},
                "pack_resources": {"type": "boolean", "default": False},
            },
            "required": ["action"],
        },
    },
    {
        "name": "glb_query",
        "description": (
            "Millisecond in-process read-only query of a GLB file (overview, bones, tracks, "
            "weights, morphs, materials, textures, bbox) without starting Blender."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "topic": {
                    "type": "string",
                    "enum": [
                        "overview",
                        "meshes",
                        "bones",
                        "tracks",
                        "weights",
                        "morphs",
                        "materials",
                        "textures",
                        "bbox",
                    ],
                    "default": "overview",
                },
                "match": {"type": "string"},
                "clip": {"type": "string"},
                "mesh": {"type": "string"},
            },
            "required": ["path"],
        },
    },
)


def _call_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    blender_bin: Path | None = None,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
) -> tuple[bool, Any]:
    args = dict(arguments or {})

    if name == "scene_verbs":
        cat = args.get("category")
        rows = [r for r in VERB_CATALOG if not cat or r["category"] == str(cat).lower()]
        return False, {"count": len(rows), "verbs": rows}

    if name == "glb_query":
        from meshwright.glb.query import query_glb

        glb_path = Path(args["path"]).expanduser().resolve()
        if not glb_path.is_file():
            return True, {"error": f"GLB not found: {glb_path}"}
        topic = str(args.get("topic", "overview")).lower()
        q_topic = None if topic == "overview" else topic
        return False, query_glb(
            glb_path,
            q_topic,
            mesh=args.get("mesh"),
            match=args.get("match"),
            clip=args.get("clip"),
        )

    if name == "scene_info":
        bf = args.get("blend_file")
        code, env = exec_via_daemon(
            [{"op": "scene.info", "detailed": bool(args.get("detailed", False))}],
            blend_file=bf,
            session=bf is None,
            blender_bin=blender_bin,
            idle_timeout=idle_timeout,
        )
        return code != EXIT_OK, env["steps"][0]["result"] if code == EXIT_OK and env.get("steps") else env

    if name == "scene_apply":
        bf = args.get("blend_file")
        in_session = bool(args.get("session", True)) if bf is None else False
        code, env = exec_via_daemon(
            list(args.get("ops") or []),
            blend_file=bf,
            session=in_session,
            save_out=args.get("save_out"),
            pack_resources=bool(args.get("pack_resources", False)),
            use_gpu=bool(args.get("use_gpu", False)),
            blender_bin=blender_bin,
            idle_timeout=idle_timeout,
        )
        return code != EXIT_OK, env

    if name == "scene_camera":
        bf = args.get("blend_file")
        ops: list[dict[str, Any]] = []
        rel_mv_keys = (
            "delta",
            "dolly",
            "truck",
            "pedestal",
            "pan_deg",
            "tilt_deg",
            "roll_deg",
            "orbit_target",
            "orbit_azimuth_deg",
            "orbit_elevation_deg",
            "orbit_distance",
        )
        if args.get("create"):
            step: dict[str, Any] = {"op": "camera.create", "name": args.get("name") or "Camera", "activate": True}
            for k in ("location", "aim", "lens", "fov_deg", "dof"):
                if k in args:
                    step[k] = args[k]
            ops.append(step)
            rel_mv = {k: args[k] for k in rel_mv_keys if k in args}
            if rel_mv:
                ops.append({"op": "camera.move", "name": step["name"], **rel_mv})
        else:
            if any(k in args for k in ("lens", "fov_deg", "dof")):
                cfg = {"op": "camera.set", **{k: args[k] for k in ("name", "lens", "fov_deg", "dof") if k in args}}
                ops.append(cfg)
            mv_keys = ("name", "location", "aim", *rel_mv_keys)
            mv = {k: args[k] for k in mv_keys if k in args}
            if mv and set(mv) != {"name"}:
                ops.append({"op": "camera.move", **mv})
        if args.get("frame_objects"):
            fr: dict[str, Any] = {"op": "camera.frame", "objects": args["frame_objects"]}
            if args.get("name"):
                fr["name"] = args["name"]
            if args.get("lens") is not None:
                fr["lens"] = args["lens"]
            ops.append(fr)
        if args.get("render_out"):
            rstep: dict[str, Any] = {"op": "render.still", "output_path": args["render_out"]}
            for k in ("engine", "width", "height", "samples"):
                if k in args:
                    rstep[k] = args[k]
            if args.get("name"):
                rstep["camera"] = args["name"]
            ops.append(rstep)
        if not ops:
            return True, {"error": "Specify at least one camera parameter, create=true, frame_objects, or render_out"}
        code, env = exec_via_daemon(
            ops,
            blend_file=bf,
            session=bf is None,
            use_gpu=bool(args.get("render_out")),
            blender_bin=blender_bin,
            idle_timeout=idle_timeout,
        )
        return code != EXIT_OK, env

    if name == "scene_place":
        bf = args.pop("blend_file", None)
        code, env = exec_via_daemon(
            [{"op": "spatial.place", **args}],
            blend_file=bf,
            session=bf is None,
            blender_bin=blender_bin,
            idle_timeout=idle_timeout,
        )
        return code != EXIT_OK, env["steps"][0]["result"] if code == EXIT_OK and env.get("steps") else env

    if name == "scene_check":
        bf = args.get("blend_file")
        kind = str(args.get("check", "")).lower()
        if kind == "bounds":
            step = {"op": "spatial.bounds", **({"objects": args["objects"]} if "objects" in args else {})}
        elif kind == "clash":
            step = {"op": "spatial.clash"}
            if "objects" in args:
                step["group_a"] = args["objects"]
            if "against" in args:
                step["group_b"] = args["against"]
        elif kind == "clearance":
            step = {"op": "spatial.clearance", "object_a": args["object_a"], "object_b": args["object_b"]}
        elif kind == "visibility":
            step = {"op": "spatial.visibility", "check_occlusion": bool(args.get("check_occlusion", True))}
            if "objects" in args:
                step["objects"] = args["objects"]
            if "camera" in args:
                step["camera"] = args["camera"]
        else:
            return True, {
                "error": f"Unknown check '{kind}' (use bounds, clash, clearance, or visibility)",
            }
        code, env = exec_via_daemon(
            [step],
            blend_file=bf,
            session=bf is None,
            blender_bin=blender_bin,
            idle_timeout=idle_timeout,
        )
        return code != EXIT_OK, env["steps"][0]["result"] if code == EXIT_OK and env.get("steps") else env

    if name == "scene_look":
        bf = args.get("blend_file")
        kind = str(args.get("kind", "sheet")).lower()
        if kind == "at":
            step = {"op": "look.at", "target": args["target"], "output_path": args["output_path"]}
            for k in ("mode", "width", "height", "samples", "frame"):
                if k in args:
                    step[k] = args[k]
        elif kind == "turntable":
            step = {"op": "look.turntable", "target": args["target"], "output_path": args["output_path"]}
            for k in ("count", "mode", "samples", "frame"):
                if k in args:
                    step[k] = args[k]
            if "width" in args:
                step["tile_width"] = args["width"]
            if "height" in args:
                step["tile_height"] = args["height"]
        elif kind == "sheet":
            step = {"op": "look.sheet", "output_path": args["output_path"]}
            for k in ("target", "cameras", "views", "mode", "samples", "frame"):
                if k in args:
                    step[k] = args[k]
            if "width" in args:
                step["tile_width"] = args["width"]
            if "height" in args:
                step["tile_height"] = args["height"]
        else:
            return True, {"error": f"Unknown look kind '{kind}' (use at, sheet, or turntable)"}
        code, env = exec_via_daemon(
            [step],
            blend_file=bf,
            session=bf is None,
            use_gpu=args.get("mode") in ("plate", "eevee"),
            blender_bin=blender_bin,
            idle_timeout=idle_timeout,
        )
        return code != EXIT_OK, env["steps"][0]["result"] if code == EXIT_OK and env.get("steps") else env

    if name == "scene_checkpoint":
        act = str(args.get("action", "")).lower()
        if act == "diff":
            had_session = bool(daemon_status().get("running"))
            backup_name = "__mw_internal_diff_backup__"
            backed_up = False
            if had_session:
                bc, _ = exec_via_daemon(
                    [{"op": "session.checkpoint", "name": backup_name}],
                    session=True,
                    auto_start=False,
                    blender_bin=blender_bin,
                    idle_timeout=idle_timeout,
                )
                backed_up = bc == EXIT_OK
            try:
                c1, e1 = exec_via_daemon(
                    [{"op": "scene.info", "detailed": True}],
                    blend_file=args["before_blend"],
                    blender_bin=blender_bin,
                    idle_timeout=idle_timeout,
                )
                if c1 != EXIT_OK:
                    return True, e1
                c2, e2 = exec_via_daemon(
                    [{"op": "scene.info", "detailed": True}],
                    blend_file=args["after_blend"],
                    blender_bin=blender_bin,
                    idle_timeout=idle_timeout,
                )
                if c2 != EXIT_OK:
                    return True, e2
                return False, compare_scene_infos(e1["steps"][0]["result"], e2["steps"][0]["result"])
            finally:
                if backed_up:
                    exec_via_daemon(
                        [{"op": "session.rollback", "name": backup_name}],
                        session=True,
                        auto_start=False,
                        blender_bin=blender_bin,
                        idle_timeout=idle_timeout,
                    )
        if act == "save_blend":
            code, env = exec_via_daemon(
                [],
                session=True,
                save_out=args["out_path"],
                pack_resources=bool(args.get("pack_resources", False)),
                blender_bin=blender_bin,
                idle_timeout=idle_timeout,
            )
            return code != EXIT_OK, env
        op_map = {
            "save": {"op": "session.checkpoint", "name": args.get("name", "default")},
            "rollback": {"op": "session.rollback", "name": args.get("name", "default")},
            "list": {"op": "session.checkpoints"},
        }
        if act not in op_map:
            return True, {"error": f"Unknown checkpoint action: {act}"}
        code, env = exec_via_daemon([op_map[act]], session=True, blender_bin=blender_bin, idle_timeout=idle_timeout)
        return code != EXIT_OK, env["steps"][0]["result"] if code == EXIT_OK and env.get("steps") else env

    return True, {"error": f"Unknown tool: {name}"}


class _FrameParseError(ValueError):
    def __init__(self, message: str, *, framed: bool) -> None:
        super().__init__(message)
        self.framed = framed


def handle_jsonrpc(
    req: Any,
    *,
    blender_bin: Path | None = None,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
) -> dict[str, Any] | None:
    """Process one MCP JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
    if not isinstance(req, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
        }

    method = req.get("method")
    is_notification = "id" not in req
    req_id = req.get("id")
    if is_notification or (isinstance(method, str) and method.startswith("notifications/")):
        return None

    raw_params = req.get("params")
    if raw_params is not None and not isinstance(raw_params, dict):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
        }
    params = raw_params or {}

    if method == "initialize":
        client_ver = params.get("protocolVersion") or PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_ver,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "meshwright", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": list(TOOLS)}}
    if method == "tools/call":
        tname = str(params.get("name", ""))
        raw_targs = params.get("arguments")
        if raw_targs is not None and not isinstance(raw_targs, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: tool arguments must be a JSON object"},
            }
        targs = raw_targs or {}
        try:
            is_err, data = _call_tool(tname, targs, blender_bin=blender_bin, idle_timeout=idle_timeout)
        except Exception as exc:  # noqa: BLE001
            is_err, data = True, {"error": f"{type(exc).__name__}: {exc}"}
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}],
                "isError": is_err,
            },
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_message(stream) -> tuple[Any, bool]:
    """Read either a newline-delimited JSON-RPC message or a Content-Length framed message.

    Returns ``(message_or_none, used_content_length_framing)``.
    """
    while True:
        line = stream.readline()
        if not line:
            return None, False
        text = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
        stripped = text.strip()
        if not stripped:
            continue
        if ":" in stripped and not stripped.startswith(("{", "[", '"')):
            headers: dict[str, str] = {}
            cur = stripped
            while True:
                key, sep, val = cur.partition(":")
                if sep:
                    headers[key.strip().lower()] = val.strip()
                nxt = stream.readline()
                if not nxt:
                    break
                nxt_text = nxt.decode("utf-8", errors="replace") if isinstance(nxt, bytes) else nxt
                cur = nxt_text.strip()
                if not cur:
                    break
            if "content-length" not in headers:
                raise _FrameParseError("Missing Content-Length header", framed=True)
            try:
                length = int(headers["content-length"])
            except ValueError as exc:
                raise _FrameParseError(f"Invalid Content-Length: {exc}", framed=True) from exc
            if length < 0:
                raise _FrameParseError(f"Negative Content-Length: {length}", framed=True)
            body = stream.read(length)
            if isinstance(body, bytes):
                body = body.decode("utf-8", errors="replace")
            try:
                return json.loads(body), True
            except ValueError as exc:
                raise _FrameParseError(str(exc), framed=True) from exc
        try:
            return json.loads(stripped), False
        except ValueError as exc:
            raise _FrameParseError(str(exc), framed=False) from exc


def _write_message(stream, msg: dict[str, Any], *, framed: bool) -> None:
    raw = json.dumps(msg, ensure_ascii=False, separators=(",", ":"))
    if framed:
        payload = raw.encode("utf-8")
        header = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
        stream.write(header + payload)
    else:
        stream.write((raw + "\n").encode("utf-8"))
    stream.flush()


def add_arguments(parser) -> None:
    parser.description = (
        "Run meshwright as an ultra-thin stdio MCP server backed by the warm headless Blender 5.x daemon "
        "(3-15 ms per call, zero external dependencies, 9 structured tools covering all 80 verbs)."
    )
    parser.add_argument("--blend", type=Path, help="optional .blend to preload into the warm daemon on startup")
    parser.add_argument("--blender", type=Path, help="Blender executable")
    parser.add_argument(
        "--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT, help="daemon idle timeout in seconds"
    )
    parser.add_argument(
        "--prewarm", action="store_true", help="start the warm Blender daemon immediately on MCP startup"
    )
    parser.add_argument("--stop-on-exit", action="store_true", help="shut down the warm daemon when MCP stdin closes")


def main(args) -> int:
    if args.prewarm or args.blend is not None:
        started = start_daemon(blender_bin=args.blender, idle_timeout=args.idle_timeout, blend_file=args.blend)
        if not started.get("ok"):
            print(
                f"{started.get('status', 'error')}  {started.get('code', 'DAEMON_ERROR')} {started.get('error', '')}",
                file=sys.stderr,
            )
            return EXIT_BLOCKED if started.get("status") == "blocked" else EXIT_ERROR

    in_stream = sys.stdin.buffer
    out_stream = sys.stdout.buffer
    last_framed = False
    try:
        while True:
            try:
                req, framed = _read_message(in_stream)
            except _FrameParseError as exc:
                use_framed = exc.framed or last_framed
                _write_message(
                    out_stream,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                    framed=use_framed,
                )
                continue
            if req is None:
                break
            last_framed = framed
            try:
                resp = handle_jsonrpc(req, blender_bin=args.blender, idle_timeout=args.idle_timeout)
            except Exception as exc:  # noqa: BLE001
                req_id = req.get("id") if isinstance(req, dict) else None
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": f"Internal error: {type(exc).__name__}: {exc}"},
                }
            if resp is not None:
                _write_message(out_stream, resp, framed=framed)
    finally:
        if args.stop_on_exit:
            stop_daemon()
    return EXIT_OK
