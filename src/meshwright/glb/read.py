# SPDX-License-Identifier: Apache-2.0
"""Read GLB 2.0 without a DCC roundtrip; repairs only detach bad attributes.

The original BIN and any extension chunks remain byte-for-byte identical. Accessor
reads honor byteStride and sparse overlays, so inspections do not rely on exporter
layout. This module runs in external Python and Blender's bundled Python.
"""

import base64
import io
import json
import math
import struct
from hashlib import sha256
from pathlib import Path

import numpy as np

from meshwright.errors import CheckError

_COMPONENT = {
    5120: "i1",
    5121: "u1",
    5122: "<i2",
    5123: "<u2",
    5125: "<u4",
    5126: "<f4",
}
_WIDTH = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _chunks(path):
    data = Path(path).read_bytes()
    if len(data) < 20 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise CheckError("INVALID_GLB", f"Invalid GLB 2 header: {path}", "fail")
    chunks, offset = [], 12
    while offset < len(data):
        if offset + 8 > len(data):
            raise CheckError("INVALID_GLB", "Truncated chunk header", "fail")
        size, kind = struct.unpack_from("<I4s", data, offset)
        offset += 8
        if size % 4 or offset + size > len(data):
            raise CheckError("INVALID_GLB", "Invalid chunk length", "fail")
        chunks.append((kind, data[offset : offset + size]))
        offset += size
    if not chunks or chunks[0][0] != b"JSON":
        raise CheckError("INVALID_GLB", "JSON must be first chunk", "fail")
    return chunks


def read_glb(path):
    chunks = _chunks(path)
    doc = json.loads(chunks[0][1])
    binary = next((data for kind, data in chunks if kind == b"BIN\0"), b"")
    for buffer in doc.get("buffers", []):
        if buffer.get("uri"):
            raise CheckError("EXTERNAL_BUFFER_UNSUPPORTED", str(path))
        if buffer.get("byteLength", 0) > len(binary):
            raise CheckError("INVALID_GLB", "BIN shorter than buffer", "fail")
    return doc, binary


def _array(doc, binary, view_index, offset, dtype, count, width=1, columns=None):
    view = doc["bufferViews"][view_index]
    if view.get("buffer", 0) != 0:
        raise CheckError("EXTERNAL_BUFFER_UNSUPPORTED", f"bufferView {view_index}")
    size = np.dtype(dtype).itemsize
    column_stride = (columns * size + 3) // 4 * 4 if columns else None
    packed = columns * column_stride if columns else size * width
    used = packed - (column_stride - columns * size) if columns else packed
    stride = view.get("byteStride", packed)
    needed = (count - 1) * stride + used if count else 0
    start = view.get("byteOffset", 0) + offset
    if (
        offset < 0
        or needed + offset > view["byteLength"]
        or start + needed > len(binary)
    ):
        raise CheckError(
            "INVALID_ACCESSOR", f"bufferView {view_index} out of range", "fail"
        )
    if columns:
        return np.ndarray(
            (count, columns, columns), dtype=dtype, buffer=binary, offset=start,
            strides=(stride, column_stride, size),
        ).reshape(count, width).copy()
    return np.ndarray(
        (count, width), dtype=dtype, buffer=binary, offset=start, strides=(stride, size)
    ).copy()


def accessor(doc, binary, index, normalized=True, *, padded_matrices=False):
    spec = doc["accessors"][index]
    dtype, width = _COMPONENT[spec["componentType"]], _WIDTH[spec["type"]]
    columns = None
    if spec["type"] in ("MAT2", "MAT3") and np.dtype(dtype).itemsize < 4:
        if not padded_matrices:
            raise CheckError("UNSUPPORTED_ACCESSOR", "Padded integer MAT2/MAT3")
        columns = int(spec["type"][-1])
    values = (
        _array(
            doc,
            binary,
            spec["bufferView"],
            spec.get("byteOffset", 0),
            dtype,
            spec["count"],
            width,
            columns,
        )
        if "bufferView" in spec
        else np.zeros((spec["count"], width), dtype=dtype)
    )
    if "sparse" in spec:
        sparse = spec["sparse"]
        ids, vals = sparse["indices"], sparse["values"]
        indices = _array(
            doc,
            binary,
            ids["bufferView"],
            ids.get("byteOffset", 0),
            _COMPONENT[ids["componentType"]],
            sparse["count"],
        ).ravel()
        if len(indices) and (
            indices.max() >= spec["count"] or len(np.unique(indices)) != len(indices)
        ):
            raise CheckError("INVALID_ACCESSOR", "Invalid sparse indices", "fail")
        values[indices] = _array(
            doc,
            binary,
            vals["bufferView"],
            vals.get("byteOffset", 0),
            dtype,
            sparse["count"],
            width,
            columns,
        )
    if normalized and spec.get("normalized") and spec["componentType"] != 5126:
        info = np.iinfo(dtype)
        values = values.astype(float) / info.max
        if info.min < 0:
            values = np.maximum(values, -1)
    return values


def image_bytes(doc, binary, index, source=None):
    item = doc["images"][index]
    if "bufferView" in item:
        view = doc["bufferViews"][item["bufferView"]]
        start = view.get("byteOffset", 0)
        return binary[start : start + view["byteLength"]]
    uri = item.get("uri", "")
    if uri.startswith("data:") and ";base64," in uri:
        return base64.b64decode(uri.split(",", 1)[1])
    if source and uri and "://" not in uri:
        path = (Path(source).parent / uri).resolve()
        return path.read_bytes()
    raise CheckError("MISSING_IMAGE", f"image {index}")


def image_size(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return list(struct.unpack_from(">II", data, 16))
    if data[:2] == b"\xff\xd8":
        offset = 2
        while offset + 4 <= len(data):
            if data[offset] != 255:
                offset += 1
                continue
            marker = data[offset + 1]
            offset += 2
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                continue
            size = struct.unpack_from(">H", data, offset)[0]
            if marker in (
                0xC0,
                0xC1,
                0xC2,
                0xC3,
                0xC5,
                0xC6,
                0xC7,
                0xC9,
                0xCA,
                0xCB,
                0xCD,
                0xCE,
                0xCF,
            ):
                h, w = struct.unpack_from(">HH", data, offset + 3)
                return [w, h]
            if size < 2:
                break
            offset += size
    try:
        from PIL import Image

        return list(Image.open(io.BytesIO(data)).size)
    except (ImportError, OSError) as exc:
        raise CheckError(
            "IMAGE_SIZE_UNREADABLE", "Unsupported or corrupted packed texture"
        ) from exc


def tangent_defects(doc, binary):
    defects = []
    for mi, mesh in enumerate(doc.get("meshes", [])):
        for pi, primitive in enumerate(mesh.get("primitives", [])):
            index = primitive.get("attributes", {}).get("TANGENT")
            if index is None:
                continue
            spec = doc["accessors"][index]
            rows = accessor(doc, binary, index)
            invalid_type = spec["type"] != "VEC4" or spec["componentType"] != 5126
            finite = np.isfinite(rows).all(axis=1)
            zero = np.linalg.norm(np.nan_to_num(rows[:, :3]), axis=1) < 1e-12
            bad_w = (
                np.abs(np.abs(rows[:, 3]) - 1) > 1e-4
                if rows.shape[1] == 4
                else np.ones(len(rows), bool)
            )
            bad = ~finite | zero | bad_w
            if invalid_type or bad.any():
                defects.append(
                    {
                        "mesh": mi,
                        "primitive": pi,
                        "accessor": index,
                        "invalid_type": invalid_type,
                        "bad_rows": int(bad.sum()),
                        "rows": len(rows),
                        "non_finite_rows": int((~finite).sum()),
                        "zero_rows": int(zero.sum()),
                    }
                )
    return defects


def strip_bad_tangents(source, destination):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise CheckError("OUTPUT_OVERWRITES_INPUT", source, "fail")
    chunks = _chunks(source)
    doc, binary = read_glb(source)
    removed = tangent_defects(doc, binary)
    for row in removed:
        del doc["meshes"][row["mesh"]]["primitives"][row["primitive"]]["attributes"][
            "TANGENT"
        ]
    encoded = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    chunks[0] = (b"JSON", encoded)
    payload = b"".join(
        struct.pack("<I4s", len(data), kind) + data for kind, data in chunks
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(
        struct.pack("<4sII", b"glTF", 2, len(payload) + 12) + payload
    )
    _, after = read_glb(destination)
    if after != binary:
        raise CheckError("BIN_CHANGED", destination, "fail")
    return {
        "removed": removed,
        "stripped_bad_tangents": len(removed),
        "bin_sha256": sha256(binary).hexdigest(),
        "bin_sha256_preserved": True,
    }


def _closed_primitive(doc, binary, primitive):
    """Count boundary edges after welding UV and normal splits by position."""
    positions = accessor(doc, binary, primitive["attributes"]["POSITION"])
    _, weld = np.unique(
        np.rint(positions.astype(float) * 1e6), axis=0, return_inverse=True
    )
    weld = weld.ravel()
    if "indices" in primitive:
        weld = weld[
            accessor(doc, binary, primitive["indices"], normalized=False).ravel()
        ]
    mode = primitive.get("mode", 4)
    if mode == 4:
        faces = weld.reshape(-1, 3)
    elif mode == 5:
        faces = np.column_stack((weld[:-2], weld[1:-1], weld[2:]))
    else:  # TRIANGLE_FAN
        faces = np.column_stack((np.full(len(weld) - 2, weld[0]), weld[1:-1], weld[2:]))
    # Triangle strips can use zero-area triangles to join separate strips.
    faces = faces[
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    ]
    if not len(faces):
        return False
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return not np.any(counts == 1)


def summarize(path):
    doc, binary = read_glb(path)
    meshes, uv_counts, triangles = [], [], 0
    max_influences = over_four = 0
    double_sided_closed = []
    for mi, mesh in enumerate(doc.get("meshes", [])):
        primitives = []
        for primitive in mesh.get("primitives", []):
            attrs = primitive.get("attributes", {})
            if "POSITION" not in attrs:
                raise CheckError("EMPTY_SAMPLE", f"mesh {mi} missing POSITION")
            vertices = doc["accessors"][attrs["POSITION"]]["count"]
            count = (
                doc["accessors"][primitive["indices"]]["count"]
                if "indices" in primitive
                else vertices
            )
            mode = primitive.get("mode", 4)
            faces = (
                count // 3 if mode == 4 else max(0, count - 2) if mode in (5, 6) else 0
            )
            weights = [v for key, v in attrs.items() if key.startswith("WEIGHTS_")]
            if weights:
                influence_counts = sum(
                    np.count_nonzero(accessor(doc, binary, index) > 1e-6, axis=1)
                    for index in weights
                )
                max_influences = max(
                    max_influences, int(influence_counts.max(initial=0))
                )
                over_four += int(np.count_nonzero(influence_counts > 4))
            if faces and "material" in primitive:
                material = doc["materials"][primitive["material"]]
                if material.get("doubleSided") and _closed_primitive(
                    doc, binary, primitive
                ):
                    double_sided_closed.append(
                        {
                            "mesh": mesh.get("name", str(mi)),
                            "primitive": len(primitives),
                            "material": material.get(
                                "name", str(primitive["material"])
                            ),
                            "triangles": faces,
                        }
                    )
            uv = sorted(k for k in attrs if k.startswith("TEXCOORD_"))
            uv_counts.append(len(uv))
            triangles += faces
            primitives.append(
                {
                    "vertices": vertices,
                    "triangles": faces,
                    "uv_sets": uv,
                    "attributes": sorted(attrs),
                }
            )
        meshes.append({"name": mesh.get("name", str(mi)), "primitives": primitives})
    images = [
        {
            "index": i,
            "name": image.get("name", str(i)),
            "size": image_size(image_bytes(doc, binary, i, path)),
        }
        for i, image in enumerate(doc.get("images", []))
    ]
    texture_sizes = {}
    for material in doc.get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        for key, entry in [
            ("base_color", pbr.get("baseColorTexture")),
            ("normal", material.get("normalTexture")),
            ("metallic_roughness", pbr.get("metallicRoughnessTexture")),
        ]:
            if entry:
                texture = doc["textures"][entry["index"]]
                image_index = texture.get(
                    "source",
                    texture.get("extensions", {})
                    .get("KHR_texture_basisu", {})
                    .get("source"),
                )
                if image_index is not None:
                    size = images[image_index]["size"]
                    texture_sizes.setdefault(key, [])
                    if size not in texture_sizes[key]:
                        texture_sizes[key].append(size)
    texture_sizes = {k: v[0] if len(v) == 1 else v for k, v in texture_sizes.items()}
    animations = {}
    for ai, animation in enumerate(doc.get("animations", [])):
        channels, end, rotation_error = [], 0.0, 0.0
        for channel in animation.get("channels", []):
            sampler = animation["samplers"][channel["sampler"]]
            times = accessor(doc, binary, sampler["input"]).ravel()
            values = accessor(doc, binary, sampler["output"])
            if (
                not len(times)
                or not np.isfinite(values).all()
                or not np.isfinite(times).all()
            ):
                raise CheckError(
                    "EMPTY_OR_NONFINITE_ANIMATION", animation.get("name", ai), "fail"
                )
            if channel["target"]["path"] == "weights":
                if len(values) % len(times):
                    raise CheckError(
                        "INVALID_ANIMATION", "Morph weight count differs", "fail"
                    )
                values = values.reshape(len(times), -1)
                if sampler.get("interpolation") == "CUBICSPLINE":
                    values = values.reshape(len(times), 3, -1)[:, 1, :]
            elif sampler.get("interpolation") == "CUBICSPLINE":
                values = values[1::3]
            if len(values) != len(times):
                raise CheckError("INVALID_ANIMATION", "Key count differs", "fail")
            kind = channel["target"]["path"]
            a, b = values[0].astype(float), values[-1].astype(float)
            delta = float(np.linalg.norm(a - b))
            deg = None
            if kind == "rotation":
                dot = abs(
                    float(
                        np.dot(a, b) / max(1e-30, np.linalg.norm(a) * np.linalg.norm(b))
                    )
                )
                deg = math.degrees(2 * math.acos(min(1, dot)))
                delta = min(delta, float(np.linalg.norm(a + b)))
                rotation_error = max(rotation_error, deg)
            end = max(end, float(times[-1]))
            node = channel["target"].get("node")
            channels.append(
                {
                    "node": doc.get("nodes", [])[node].get("name", str(node))
                    if node is not None
                    else "",
                    "path": kind,
                    "keys": len(times),
                    "first_last_delta": delta,
                    "rotation_deg": deg,
                }
            )
        animations[animation.get("name", str(ai))] = {
            "seconds": end,
            "tracks": channels,
            "max_rotation_closure_deg": rotation_error,
        }
    if not meshes:
        raise CheckError("EMPTY_SAMPLE", str(path))
    pixels = sum(w * h for w, h in (image["size"] for image in images))
    return {
        "max_bone_influences": max_influences,
        "over_4_influence_vertices": over_four,
        "double_sided_closed_meshes": double_sided_closed,
        "estimated_vram_uncompressed_mib": round(pixels * 4 * (4 / 3) / 1024**2, 2),
        "estimated_vram_bc7_mib": round(pixels * (4 / 3) / 1024**2, 2),
        "triangles": triangles,
        "meshes": meshes,
        "uv_set_counts": uv_counts,
        "uv_set_count": uv_counts[0]
        if len(set(uv_counts)) == 1
        else sorted(set(uv_counts)),
        "images": images,
        "texture_actual_sizes": texture_sizes,
        "animations": animations,
        "bad_tangents": tangent_defects(doc, binary),
        "bin_sha256": sha256(binary).hexdigest(),
        "skin_joint_counts": [len(skin["joints"]) for skin in doc.get("skins", [])],
    }
