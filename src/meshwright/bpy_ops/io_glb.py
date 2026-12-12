# SPDX-License-Identifier: GPL-3.0-or-later
"""Verified glTF/GLB import, export, triangle-order normalization and readback fingerprint."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from meshwright.errors import CheckError
from meshwright.glb import read as glb_inspect

VALID_EXPORT_IMAGE_FORMATS = ("AUTO", "JPEG", "WEBP", "NONE")
VALID_EXPORT_MATERIALS = ("EXPORT", "PLACEHOLDER", "NONE")


def _detect_image_mode(raw: bytes) -> str:
    if len(raw) >= 26 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        color_type = struct.unpack_from(">B", raw, 25)[0]
        return {0: "L", 2: "RGB", 3: "P", 4: "LA", 6: "RGBA"}.get(color_type, "")
    if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
        return "RGB"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "RGBA"
    return ""


@dataclass
class ImportResult:
    path: Path
    merge_vertices: bool
    objects: list[Any] = field(default_factory=list)
    meshes: list[Any] = field(default_factory=list)
    armatures: list[Any] = field(default_factory=list)
    vertex_maps: dict[str, list[int | None]] = field(default_factory=dict)
    reordered_meshes: dict[str, str] = field(default_factory=dict)

    @property
    def has_reordering(self) -> bool:
        return bool(self.reordered_meshes)


@dataclass
class ExportResult:
    path: Path
    fingerprint: dict[str, Any]
    diffs: list[str] = field(default_factory=list)


def normalize_triangles(indices_flat: np.ndarray | list[int]) -> tuple[list[tuple[int, int, int]], str]:
    """Rotate each directed triangle tuple so its smallest vertex index is first, then sort."""
    arr = np.asarray(indices_flat, dtype=np.int64).ravel()
    tris: list[tuple[int, int, int]] = []
    for k in range(0, len(arr) - 2, 3):
        a, b, c = int(arr[k]), int(arr[k + 1]), int(arr[k + 2])
        m = min(a, b, c)
        if m == a:
            tris.append((a, b, c))
        elif m == b:
            tris.append((b, c, a))
        else:
            tris.append((c, a, b))
    tris.sort()
    digest = hashlib.sha256(json.dumps(tris, separators=(",", ":")).encode("utf-8")).hexdigest()
    return tris, digest


def _array_signature(values: np.ndarray) -> list[float]:
    """Round-off tolerant summary of a float array: ``[n, col sums..., weighted col sums..., abs sum, max abs]``.

    The per-row weights make the signature sensitive to row reordering. Used next to the
    exact SHA-256 so data that only differs by float32 round-off (for example morph deltas
    recomputed by Blender as ``(basis + delta) - basis``) still compares equal.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr.reshape(len(arr), -1) if arr.ndim else arr.reshape(0, 1)
    n = len(arr)
    weights = 1.0 + np.modf(np.arange(n, dtype=np.float64) * 0.6180339887498949)[0]
    return [
        float(n),
        *(float(v) for v in arr.sum(axis=0)),
        *(float(v) for v in weights @ arr),
        float(np.abs(arr).sum()),
        float(np.abs(arr).max()) if arr.size else 0.0,
    ]


def _signatures_close(a: list[float] | None, b: list[float] | None, atol: float = 1e-5) -> bool:
    if not a or not b or len(a) != len(b) or a[0] != b[0]:
        return False
    tol = atol * (1.0 + float(np.sqrt(a[0])))
    return all(abs(x - y) <= tol for x, y in zip(a[1:], b[1:]))


def _arrays_match(sha_a: str, sha_b: str, sig_a: list[float] | None, sig_b: list[float] | None) -> bool:
    return sha_a == sha_b or _signatures_close(sig_a, sig_b)


def _expected_colorspace_by_texture(doc: dict[str, Any]) -> dict[int, set[str]]:
    tex_spaces: dict[int, set[str]] = {}
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        for slot, space in (
            (pbr.get("baseColorTexture"), "sRGB"),
            (mat.get("emissiveTexture"), "sRGB"),
            (mat.get("normalTexture"), "Non-Color"),
            (pbr.get("metallicRoughnessTexture"), "Non-Color"),
            (mat.get("occlusionTexture"), "Non-Color"),
        ):
            if slot and "index" in slot:
                tex_spaces.setdefault(int(slot["index"]), set()).add(space)
    return tex_spaces


def glb_fingerprint(path: str | Path) -> dict[str, Any]:
    """Read back a GLB file without Blender and return a deterministic structural/data fingerprint."""
    src = Path(path)
    doc, binary = glb_inspect.read_glb(src)
    accessors = doc.get("accessors", [])
    nodes = doc.get("nodes", [])

    meshes: list[dict[str, Any]] = []
    for mi, mesh in enumerate(doc.get("meshes", [])):
        morph_names = list(mesh.get("extras", {}).get("targetNames", []))
        prims: list[dict[str, Any]] = []
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            pos_idx = attrs.get("POSITION")
            vert_count = int(accessors[pos_idx]["count"]) if pos_idx is not None else 0
            if "indices" in prim:
                idx_arr = glb_inspect.accessor(doc, binary, prim["indices"], normalized=False).astype(np.int64).ravel()
            else:
                idx_arr = np.arange(vert_count, dtype=np.int64)
            tris, norm_tris_sha = normalize_triangles(idx_arr)

            uv_sets: dict[str, str] = {}
            uv_signatures: dict[str, list[float]] = {}
            for attr_name in sorted(k for k in attrs if k.startswith("TEXCOORD_")):
                uv_vals = glb_inspect.accessor(doc, binary, attrs[attr_name]).astype(np.float32)
                uv_sets[attr_name] = hashlib.sha256(uv_vals.tobytes()).hexdigest()
                uv_signatures[attr_name] = _array_signature(uv_vals)

            targets: list[str] = []
            target_signatures: list[list[float] | None] = []
            for t in prim.get("targets", []):
                t_pos = t.get("POSITION")
                if t_pos is not None:
                    t_vals = glb_inspect.accessor(doc, binary, t_pos).astype(np.float32)
                    targets.append(hashlib.sha256(t_vals.tobytes()).hexdigest())
                    target_signatures.append(_array_signature(t_vals))
                else:
                    targets.append("")
                    target_signatures.append(None)

            prims.append(
                {
                    "vertices": vert_count,
                    "triangles": len(tris),
                    "norm_tris_sha256": norm_tris_sha,
                    "uv_sets": uv_sets,
                    "uv_signatures": uv_signatures,
                    "target_count": len(prim.get("targets", [])),
                    "target_pos_sha256": targets,
                    "target_pos_signatures": target_signatures,
                    "material": prim.get("material"),
                }
            )
        meshes.append(
            {
                "name": mesh.get("name", f"mesh_{mi}"),
                "morph_names": morph_names,
                "primitives": prims,
            }
        )

    skins: list[dict[str, Any]] = []
    for si, skin in enumerate(doc.get("skins", [])):
        joint_indices = skin.get("joints", [])
        joint_names = [nodes[j].get("name", f"node_{j}") for j in joint_indices]
        skins.append(
            {
                "name": skin.get("name", f"skin_{si}"),
                "joint_count": len(joint_indices),
                "joint_names": joint_names,
            }
        )

    tex_spaces = _expected_colorspace_by_texture(doc)
    images: list[dict[str, Any]] = []
    for ii, img in enumerate(doc.get("images", [])):
        raw = glb_inspect.image_bytes(doc, binary, ii, src)
        img_sha = hashlib.sha256(raw).hexdigest()
        size = glb_inspect.image_size(raw)
        mode = _detect_image_mode(raw)
        expected_spaces: set[str] = set()
        for ti, tex in enumerate(doc.get("textures", [])):
            img_idx = tex.get("source")
            if img_idx == ii:
                expected_spaces.update(tex_spaces.get(ti, ()))
        images.append(
            {
                "index": ii,
                "name": img.get("name", f"image_{ii}"),
                "size": list(size),
                "mode": mode,
                "sha256": img_sha,
                "colorspaces": sorted(expected_spaces),
            }
        )

    materials = [
        {"name": mat.get("name", f"mat_{mi}")}
        for mi, mat in enumerate(doc.get("materials", []))
    ]

    animations: dict[str, Any] = {}
    for ai, anim in enumerate(doc.get("animations", [])):
        tracks = []
        for ch in anim.get("channels", []):
            sampler = anim["samplers"][ch["sampler"]]
            node_idx = ch["target"].get("node")
            node_name = nodes[node_idx].get("name", f"node_{node_idx}") if node_idx is not None else ""
            tracks.append(
                {
                    "node": node_name,
                    "path": ch["target"].get("path", ""),
                    "keys": int(accessors[sampler["input"]]["count"]),
                }
            )
        tracks.sort(key=lambda t: (t["node"], t["path"], t["keys"]))
        animations[anim.get("name", f"anim_{ai}")] = tracks

    return {
        "meshes": meshes,
        "skins": skins,
        "materials": materials,
        "images": images,
        "animations": animations,
    }


def _uv_sets_match(bp: dict[str, Any], ap: dict[str, Any]) -> bool:
    b_uv, a_uv = bp.get("uv_sets", {}), ap.get("uv_sets", {})
    if set(b_uv) != set(a_uv):
        return False
    b_sig, a_sig = bp.get("uv_signatures", {}), ap.get("uv_signatures", {})
    return all(_arrays_match(b_uv[k], a_uv[k], b_sig.get(k), a_sig.get(k)) for k in b_uv)


def _targets_match(bp: dict[str, Any], ap: dict[str, Any]) -> bool:
    b_sha, a_sha = bp.get("target_pos_sha256", []), ap.get("target_pos_sha256", [])
    if len(b_sha) != len(a_sha):
        return False
    b_sig = bp.get("target_pos_signatures") or [None] * len(b_sha)
    a_sig = ap.get("target_pos_signatures") or [None] * len(a_sha)
    return all(_arrays_match(*item) for item in zip(b_sha, a_sha, b_sig, a_sig))


def _skin_key(skin: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": skin.get("name"),
        "joint_count": skin.get("joint_count"),
        "joint_names": sorted(skin.get("joint_names", [])),
    }


def compare_fingerprints(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    allow_changes: tuple[str, ...] | list[str] = (),
) -> list[str]:
    """Compare two GLB fingerprints.

    Normalized triangles absorb Blender's face-index reordering; UVs and morph targets
    compare equal when they differ only by float32 round-off; skin joint order is ignored
    (the exporter may reorder joints and remaps ``JOINTS_n`` to match).
    """
    allowed = set(allow_changes)
    diffs: list[str] = []

    if "meshes" not in allowed:
        b_meshes, a_meshes = before.get("meshes", []), after.get("meshes", [])
        if len(b_meshes) != len(a_meshes):
            diffs.append(f"mesh count {len(b_meshes)} != {len(a_meshes)}")
        else:
            for bm, am in zip(b_meshes, a_meshes):
                if "shape_keys" not in allowed and bm["morph_names"] != am["morph_names"]:
                    diffs.append(f"{bm['name']} morph_names {bm['morph_names']} != {am['morph_names']}")
                if len(bm["primitives"]) != len(am["primitives"]):
                    diffs.append(f"{bm['name']} primitive count {len(bm['primitives'])} != {len(am['primitives'])}")
                    continue
                for pi, (bp, ap) in enumerate(zip(bm["primitives"], am["primitives"])):
                    if "vertices" not in allowed and bp["vertices"] != ap["vertices"]:
                        diffs.append(f"{bm['name']}[{pi}] vertices {bp['vertices']} != {ap['vertices']}")
                    if "triangles" not in allowed:
                        if bp["triangles"] != ap["triangles"]:
                            diffs.append(f"{bm['name']}[{pi}] triangles {bp['triangles']} != {ap['triangles']}")
                        elif bp["norm_tris_sha256"] != ap["norm_tris_sha256"]:
                            diffs.append(f"{bm['name']}[{pi}] normalized triangles mismatch")
                    if "uvs" not in allowed and not _uv_sets_match(bp, ap):
                        diffs.append(f"{bm['name']}[{pi}] UV sets/hashes mismatch")
                    if "shape_keys" not in allowed and not _targets_match(bp, ap):
                        diffs.append(f"{bm['name']}[{pi}] morph target displacements mismatch")

    if "skins" not in allowed and "bones" not in allowed:
        b_skins = [_skin_key(s) for s in before.get("skins", [])]
        a_skins = [_skin_key(s) for s in after.get("skins", [])]
        if b_skins != a_skins:
            diffs.append(f"skins mismatch: {b_skins} != {a_skins}")

    if "materials" not in allowed and len(before.get("materials", [])) != len(after.get("materials", [])):
        diffs.append(f"material count {len(before.get('materials', []))} != {len(after.get('materials', []))}")

    if "images" not in allowed:
        b_imgs, a_imgs = before.get("images", []), after.get("images", [])
        if len(b_imgs) != len(a_imgs):
            diffs.append(f"image count {len(b_imgs)} != {len(a_imgs)}")
        else:
            for bi, ai in zip(b_imgs, a_imgs):
                if bi["size"] != ai["size"] or bi["colorspaces"] != ai["colorspaces"]:
                    diffs.append(f"image {bi['index']} metadata mismatch: {bi} != {ai}")

    if "animations" not in allowed and before.get("animations") != after.get("animations"):
        diffs.append("animations mismatch")

    return diffs


def _gltf_positions_in_blender_space(doc: dict[str, Any], binary: bytes, mesh_index: int) -> np.ndarray:
    mesh = doc["meshes"][mesh_index]
    chunks = []
    for prim in mesh.get("primitives", []):
        pos_idx = prim.get("attributes", {}).get("POSITION")
        if pos_idx is None:
            continue
        xyz = glb_inspect.accessor(doc, binary, pos_idx).astype(np.float64)
        # glTF (x, y, z) -> Blender (x, -z, y)
        bl_xyz = np.column_stack((xyz[:, 0], -xyz[:, 2], xyz[:, 1]))
        chunks.append(bl_xyz)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), dtype=np.float64)


def _match_vertex_order(src_pos: np.ndarray, dst_pos: np.ndarray, tol: float = 1e-4) -> list[int | None]:
    if len(src_pos) == 0 or len(dst_pos) == 0:
        return [None] * len(dst_pos)
    scale = 1.0 / tol
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for idx, p in enumerate(src_pos):
        key = (round(p[0] * scale), round(p[1] * scale), round(p[2] * scale))
        buckets.setdefault(key, []).append(idx)

    tol_sq = tol * tol
    used: set[int] = set()
    mapping: list[int | None] = []
    for i, p in enumerate(dst_pos):
        if i < len(src_pos) and i not in used and float(np.sum((src_pos[i] - p) ** 2)) <= tol_sq:
            used.add(i)
            mapping.append(i)
            continue
        cx, cy, cz = round(p[0] * scale), round(p[1] * scale), round(p[2] * scale)
        matched: int | None = None
        best_dist = tol_sq + 1e-18
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cand_list = buckets.get((cx + dx, cy + dy, cz + dz))
                    if not cand_list:
                        continue
                    for ci in cand_list:
                        if ci in used:
                            continue
                        d2 = float(np.sum((src_pos[ci] - p) ** 2))
                        if d2 < best_dist:
                            best_dist = d2
                            matched = ci
        if matched is not None:
            used.add(matched)
        mapping.append(matched)
    return mapping


def import_glb(
    path: str | Path,
    *,
    merge_vertices: bool = False,
    clear_scene: bool = False,
    verify_vertex_order: bool = True,
    compute_vertex_map: bool = True,
) -> ImportResult:
    """Import a GLB with explicit merge_vertices and build vertex mapping against the source file."""
    import bpy

    src = Path(path).resolve()
    if not src.is_file():
        raise CheckError("MISSING_GLB", f"GLB not found: {src}", "blocked")

    if clear_scene:
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)

    old_objs = set(bpy.context.scene.objects)
    res = cast("set[str]", bpy.ops.import_scene.gltf(filepath=str(src), merge_vertices=bool(merge_vertices)))
    if "FINISHED" not in res:
        raise CheckError("GLTF_IMPORT_FAILED", f"Importing {src} failed: {res}", "error")
    bpy.context.view_layer.update()

    new_objs = [o for o in bpy.context.scene.objects if o not in old_objs]
    armatures = [o for o in new_objs if o.type == "ARMATURE"]
    bone_shapes = {
        pb.custom_shape
        for arm in armatures
        for pb in arm.pose.bones
        if pb.custom_shape is not None
    }
    meshes = [o for o in new_objs if o.type == "MESH" and o not in bone_shapes]

    vertex_maps: dict[str, list[int | None]] = {}
    reordered: dict[str, str] = {}

    if compute_vertex_map or verify_vertex_order:
        doc, binary = glb_inspect.read_glb(src)
        src_meshes = doc.get("meshes", [])
        used_indices: set[int] = set()

        for obj in meshes:
            mesh_idx = None
            for idx, sm in enumerate(src_meshes):
                if idx not in used_indices and sm.get("name") == obj.name:
                    mesh_idx = idx
                    break
            if mesh_idx is None:
                for idx, _sm in enumerate(src_meshes):
                    if idx not in used_indices:
                        mesh_idx = idx
                        break
            if mesh_idx is None:
                continue
            used_indices.add(mesh_idx)
            src_pos = _gltf_positions_in_blender_space(doc, binary, mesh_idx)
            mesh_data = cast("Any", obj.data)
            n_verts = len(mesh_data.vertices)
            flat = np.empty(n_verts * 3, dtype=np.float32)
            mesh_data.vertices.foreach_get("co", flat)
            dst_pos = flat.reshape(n_verts, 3).astype(np.float64)
            vmap = _match_vertex_order(src_pos, dst_pos)
            vertex_maps[obj.name] = vmap

            if verify_vertex_order:
                if len(src_pos) != n_verts:
                    reordered[obj.name] = f"vertex count changed {len(src_pos)} -> {n_verts}"
                elif any(vmap[i] != i for i in range(n_verts)):
                    moved = [
                        i
                        for i in range(n_verts)
                        if vmap[i] is None or not np.allclose(src_pos[i], dst_pos[i], atol=1e-4)
                    ]
                    if moved:
                        reordered[obj.name] = (
                            f"reordered {len(moved)}/{n_verts} vertices (first={moved[0]}->{vmap[moved[0]]})"
                        )

    return ImportResult(
        path=src,
        merge_vertices=bool(merge_vertices),
        objects=new_objs,
        meshes=meshes,
        armatures=armatures,
        vertex_maps=vertex_maps,
        reordered_meshes=reordered,
    )


def _scene_expectation(objects: list[Any]) -> dict[str, Any]:
    meshes = [o for o in objects if o.type == "MESH"]
    armatures = [o for o in objects if o.type == "ARMATURE"]
    mesh_info = []
    for obj in meshes:
        sk = obj.data.shape_keys
        morph_names = [kb.name for kb in sk.key_blocks[1:]] if sk and len(sk.key_blocks) > 1 else []
        uv_names = [uv.name for uv in obj.data.uv_layers]
        mesh_info.append(
            {
                "name": obj.name,
                "mesh_name": obj.data.name,
                "vertices": len(obj.data.vertices),
                "morph_names": morph_names,
                "uv_count": len(uv_names),
            }
        )
    bone_counts = [len(arm.data.bones) for arm in armatures]
    tex_colorspace_issues: list[str] = []
    seen_mats = set()
    for obj in meshes:
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.name in seen_mats or not mat.node_tree:
                continue
            seen_mats.add(mat.name)
            for node in mat.node_tree.nodes:
                if node.type != "TEX_IMAGE" or not getattr(node, "image", None):
                    continue
                cs = getattr(node.image.colorspace_settings, "name", "")
                targets = set()
                for out in node.outputs:
                    for link in out.links:
                        targets.add((link.to_node.type, link.to_socket.name))
                label = f"{mat.name}:{node.image.name}"
                color_slot = any(s in ("Base Color", "Emission Color", "Emission") for _, s in targets)
                if color_slot and cs and "sRGB" not in cs:
                    tex_colorspace_issues.append(f"{label} color slot uses {cs!r}, expected sRGB")
                if (
                    any(tn == "NORMAL_MAP" or s in ("Roughness", "Metallic", "Normal") for tn, s in targets)
                    and cs
                    and cs not in ("Non-Color", "Linear Rec.709", "Raw")
                ):
                    tex_colorspace_issues.append(f"{label} data slot uses {cs!r}, expected Non-Color")
    return {
        "meshes": mesh_info,
        "bone_counts": bone_counts,
        "tex_colorspace_issues": tex_colorspace_issues,
    }


def _check_scene_vs_readback(scene_info: dict[str, Any], readback: dict[str, Any]) -> list[str]:
    issues: list[str] = list(scene_info.get("tex_colorspace_issues", []))
    rb_meshes = {m["name"]: m for m in readback.get("meshes", [])}
    for sm in scene_info["meshes"]:
        # glTF meshes are named after the Blender mesh datablock, not the object.
        rm = rb_meshes.get(sm.get("mesh_name", sm["name"])) or rb_meshes.get(sm["name"])
        if rm is None and len(scene_info["meshes"]) == 1 and len(readback.get("meshes", [])) == 1:
            rm = readback["meshes"][0]
        if rm is None:
            issues.append(f"exported GLB missing mesh {sm['name']}")
            continue
        if sm["morph_names"] != rm["morph_names"]:
            issues.append(f"{sm['name']} shape keys mismatch: {sm['morph_names']} != {rm['morph_names']}")
        rb_uv_max = max((len(p["uv_sets"]) for p in rm["primitives"]), default=0)
        if sm["uv_count"] and rb_uv_max != sm["uv_count"]:
            issues.append(f"{sm['name']} UV layer count {sm['uv_count']} != {rb_uv_max}")
        rb_verts = sum(p["vertices"] for p in rm["primitives"])
        if rb_verts < sm["vertices"]:
            issues.append(f"{sm['name']} readback vertices {rb_verts} < blender {sm['vertices']}")

    rb_skin_counts = [s["joint_count"] for s in readback.get("skins", [])]
    for bc in scene_info["bone_counts"]:
        if rb_skin_counts and all(sc > bc for sc in rb_skin_counts):
            issues.append(f"readback skin joints {rb_skin_counts} exceed armature bones {bc}")
    return issues


def export_glb(
    path: str | Path,
    *,
    objects: list[Any] | None = None,
    source_fingerprint: dict[str, Any] | None = None,
    allow_changes: tuple[str, ...] | list[str] = (),
    export_image_format: Literal["AUTO", "JPEG", "WEBP", "NONE"] = "AUTO",
    export_materials: Literal["EXPORT", "PLACEHOLDER", "NONE"] = "EXPORT",
    export_all_influences: bool = False,
    export_apply: bool = False,
    export_skins: bool = True,
    export_morph: bool = True,
    export_morph_normal: bool = False,
    export_animations: bool = True,
    export_animation_mode: Literal["ACTIONS", "ACTIVE_ACTIONS", "BROADCAST", "NLA_TRACKS", "SCENE"] = "ACTIONS",
    export_nla_strips: bool = False,
    verify_readback: bool = True,
) -> ExportResult:
    """Export selected (or scene) objects to GLB with Blender 5.x enum checks and readback verification."""
    import bpy

    if export_image_format not in VALID_EXPORT_IMAGE_FORMATS:
        raise CheckError(
            "INVALID_EXPORT_ENUM",
            f"Blender 5.x export_image_format accepts only {VALID_EXPORT_IMAGE_FORMATS}, got {export_image_format!r}",
            "blocked",
        )
    if export_materials not in VALID_EXPORT_MATERIALS:
        raise CheckError(
            "INVALID_EXPORT_ENUM",
            f"export_materials accepts only {VALID_EXPORT_MATERIALS}, got {export_materials!r}",
            "blocked",
        )

    dst = Path(path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    target_objs = list(objects) if objects is not None else list(bpy.context.scene.objects)
    if not target_objs:
        raise CheckError("EMPTY_EXPORT", "Nothing to export", "blocked")

    bpy.ops.object.select_all(action="DESELECT")
    for obj in target_objs:
        obj.select_set(True)
    arm = next((o for o in target_objs if o.type == "ARMATURE"), None)
    bpy.context.view_layer.objects.active = arm or target_objs[0]

    scene_info = _scene_expectation(target_objs)

    res = cast(
        "set[str]",
        bpy.ops.export_scene.gltf(
            filepath=str(dst),
            export_format="GLB",
            use_selection=True,
            export_texcoords=True,
            export_image_format=export_image_format,
            export_materials=export_materials,
            export_all_influences=export_all_influences,
            export_apply=export_apply,
            export_skins=export_skins,
            export_morph=export_morph,
            export_morph_normal=export_morph_normal,
            export_animations=export_animations,
            export_animation_mode=export_animation_mode,
            export_nla_strips=export_nla_strips,
        ),
    )
    if "FINISHED" not in res or not dst.is_file():
        raise CheckError("GLTF_EXPORT_FAILED", f"Exporting {dst} failed: {res}", "error")

    fp = glb_fingerprint(dst)
    diffs: list[str] = []
    if verify_readback:
        diffs.extend(_check_scene_vs_readback(scene_info, fp))
        if source_fingerprint is not None:
            diffs.extend(compare_fingerprints(source_fingerprint, fp, allow_changes=allow_changes))
        if diffs:
            raise CheckError(
                "EXPORT_READBACK_MISMATCH",
                "Export read-back check failed: " + "; ".join(diffs),
                "blocked",
            )
    return ExportResult(path=dst, fingerprint=fp, diffs=diffs)
