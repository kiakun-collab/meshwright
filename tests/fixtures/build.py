# SPDX-License-Identifier: Apache-2.0
"""Build the synthetic GLB fixtures used by tests and examples.

Everything here is generated from code, so the repository never needs third-party
or proprietary art. Run ``python tests/fixtures/build.py`` to regenerate
``tests/data/*.glb``; ``tests/test_fixtures.py`` checks the committed files match.

* ``packed.glb``: a 5 KB edge-case file: interleaved (byteStride) buffer views,
  sparse accessors, normalized UNORM8 weights, padded integer MAT3, a shared
  animation sampler, two primitives sharing accessors, a packed PNG, an unknown
  extra chunk and non-ASCII extras. Small enough to reason about byte by byte.
* ``humanoid.glb``: a box character with Mixamo-style bone names, two meshes
  (skinned body, head with a ``smile`` morph), a texture and two animation clips
  (``walk``, ``idle``). Used by examples and end-to-end CLI tests.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def write_glb(path, doc, binary, extra_chunks=()):
    """Serialize a glTF JSON document and BIN payload as GLB 2.0."""
    encoded = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    chunks = [(b"JSON", encoded)]
    if binary:
        chunks.append((b"BIN\0", binary))
    chunks.extend(extra_chunks)
    payload = b"".join(struct.pack("<I4s", len(data), kind) + data for kind, data in chunks)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(payload)) + payload)
    return path


def png_bytes(rgb_rows):
    """Encode a small RGB8 image (list of rows of (r, g, b)) as PNG."""
    height, width = len(rgb_rows), len(rgb_rows[0])
    raw = b"".join(b"\0" + bytes(c for px in row for c in px) for row in rgb_rows)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


# --------------------------------------------------------------------------- packed

# A 1x1 grey PNG, kept byte-exact so image hashes are stable.
_PIXEL_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010804000000b51c0c02"
    "0000000b4944415478da63fcff1f0002eb01f58f593f8b0000000049454e44ae426082"
)


def build_packed():
    f32 = lambda rows: np.asarray(rows, "<f4").tobytes()  # noqa: E731
    positions = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    normals = [[9, 8, 7], [6, 5, 4], [3, 2, 1]]
    interleaved = b"".join(f32([p]) + f32([n]) for p, n in zip(positions, normals))  # stride 24
    mat3 = bytes([1, 2, 3, 99, 4, 5, 6, 99, 7, 8, 9])  # padded UNORM8 MAT3 columns
    views = [
        interleaved,                                   # 0: POSITION + NORMAL, byteStride 24
        bytes([0, 1, 0, 0] * 3),                       # 1: JOINTS_0
        bytes([200, 55, 0, 0] * 3),                    # 2: WEIGHTS_0 (normalized UNORM8)
        bytes([1]),                                    # 3: sparse indices
        f32([[1, 2, 3]]),                              # 4: sparse values
        mat3,                                          # 5: MAT3
        bytes([0]),                                    # 6: sparse MAT3 index
        mat3,                                          # 7: sparse MAT3 value
        f32([0, 1]),                                   # 8: animation times
        f32([[0, 0, 0], [1, 0, 0]]),                   # 9: translation keys
        _PIXEL_PNG,                                    # 10: image
    ]
    binary, buffer_views = b"", []
    for data in views:
        binary += b"\0" * (-len(binary) % 4)
        buffer_views.append({"buffer": 0, "byteLength": len(data), "byteOffset": len(binary)})
        binary += data
    buffer_views[0]["byteStride"] = 24
    primitive = {
        "attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3},
        "targets": [{"POSITION": 4}, {"POSITION": 7}],
        "material": 0,
    }
    doc = {
        "asset": {"version": "2.0"},
        "extras": {"proof": [1, "ünïcødé ✓"]},
        "scene": 0,
        "scenes": [{"nodes": [0, 2]}],
        "nodes": [
            {"name": "Root", "children": [1]},
            {"name": "Forearm"},
            {"name": "Robe", "mesh": 0, "skin": 0},
        ],
        "skins": [{"joints": [0, 1], "extras": {"skin": True}}],
        "meshes": [{
            "name": "Cloth",
            "extras": {"targetNames": ["corr_idle", "keep"]},
            "primitives": [primitive, json.loads(json.dumps(primitive))],
        }],
        "accessors": [
            {"componentType": 5126, "type": "VEC3", "count": 3, "bufferView": 0, "min": [0, 0, 0], "max": [1, 1, 0]},
            {"componentType": 5126, "type": "VEC3", "count": 3, "bufferView": 0, "byteOffset": 12},
            {"componentType": 5121, "type": "VEC4", "count": 3, "bufferView": 1},
            {"componentType": 5121, "type": "VEC4", "count": 3, "bufferView": 2, "normalized": True},
            {"componentType": 5126, "type": "VEC3", "count": 3, "min": [0, 0, 0], "max": [1, 2, 3],
             "extras": {"tag": "sparse"},
             "sparse": {"count": 1, "indices": {"bufferView": 3, "componentType": 5121}, "values": {"bufferView": 4}}},
            {"componentType": 5121, "type": "MAT3", "count": 1, "bufferView": 5},
            {"componentType": 5121, "type": "MAT3", "count": 1,
             "sparse": {"count": 1, "indices": {"bufferView": 6, "componentType": 5121}, "values": {"bufferView": 7}}},
            {"componentType": 5126, "type": "VEC3", "count": 3, "bufferView": 0, "byteOffset": 12,
             "min": [3, 2, 1], "max": [9, 8, 7]},
            {"componentType": 5126, "type": "SCALAR", "count": 2, "bufferView": 8, "min": [0], "max": [1]},
            {"componentType": 5126, "type": "VEC3", "count": 2, "bufferView": 9},
        ],
        "bufferViews": buffer_views,
        "materials": [{
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
            "normalTexture": {"index": 0},
            "extras": {"material": "keep"},
        }],
        "images": [{"bufferView": 10, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "animations": [{
            "name": "idle",
            "samplers": [{"input": 8, "output": 9, "extras": {"version": 1}}],
            "channels": [
                {"sampler": 0, "target": {"node": 0, "path": "translation"}},
                {"sampler": 0, "target": {"node": 1, "path": "translation"}},
            ],
        }],
        "buffers": [{"byteLength": len(binary) + (-len(binary) % 4)}],
    }
    return write_glb(DATA / "packed.glb", doc, binary, extra_chunks=[(b"TEST", b"keep")])


# --------------------------------------------------------------------------- humanoid

# name, parent, offset from parent head (metres, Y up, character faces +Z)
BONES = [
    ("Hips", None, (0, 0.95, 0)),
    ("Spine", "Hips", (0, 0.10, 0)),
    ("Spine1", "Spine", (0, 0.12, 0)),
    ("Spine2", "Spine1", (0, 0.12, 0)),
    ("Neck", "Spine2", (0, 0.16, 0)),
    ("Head", "Neck", (0, 0.10, 0)),
    ("LeftShoulder", "Spine2", (0.05, 0.12, 0)),
    ("LeftArm", "LeftShoulder", (0.12, 0, 0)),
    ("LeftForeArm", "LeftArm", (0.26, 0, 0)),
    ("LeftHand", "LeftForeArm", (0.24, 0, 0)),
    ("RightShoulder", "Spine2", (-0.05, 0.12, 0)),
    ("RightArm", "RightShoulder", (-0.12, 0, 0)),
    ("RightForeArm", "RightArm", (-0.26, 0, 0)),
    ("RightHand", "RightForeArm", (-0.24, 0, 0)),
    ("LeftUpLeg", "Hips", (0.09, -0.05, 0)),
    ("LeftLeg", "LeftUpLeg", (0, -0.42, 0)),
    ("LeftFoot", "LeftLeg", (0, -0.40, 0)),
    ("LeftToeBase", "LeftFoot", (0, -0.06, 0.12)),
    ("RightUpLeg", "Hips", (-0.09, -0.05, 0)),
    ("RightLeg", "RightUpLeg", (0, -0.42, 0)),
    ("RightFoot", "RightLeg", (0, -0.40, 0)),
    ("RightToeBase", "RightFoot", (0, -0.06, 0.12)),
]
# Box segments: bone -> (end bone or explicit end offset, half thickness)
SEGMENTS = {
    "Hips": ("Spine", 0.13), "Spine": ("Spine1", 0.12), "Spine1": ("Spine2", 0.12),
    "Spine2": ("Neck", 0.13), "Neck": ("Head", 0.04),
    "LeftArm": ("LeftForeArm", 0.045), "LeftForeArm": ("LeftHand", 0.04), "LeftHand": ((0.08, 0, 0), 0.035),
    "RightArm": ("RightForeArm", 0.045), "RightForeArm": ("RightHand", 0.04), "RightHand": ((-0.08, 0, 0), 0.035),
    "LeftUpLeg": ("LeftLeg", 0.065), "LeftLeg": ("LeftFoot", 0.05), "LeftFoot": ("LeftToeBase", 0.045),
    "RightUpLeg": ("RightLeg", 0.065), "RightLeg": ("RightFoot", 0.05), "RightFoot": ("RightToeBase", 0.045),
}
_FACES = [  # (normal axis, sign) -> 4 corners in (u, v) order on a unit cube
    ((0, 1), [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
    ((0, -1), [(-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (-1, -1, -1)]),
    ((1, 1), [(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)]),
    ((1, -1), [(-1, -1, 1), (-1, -1, -1), (1, -1, -1), (1, -1, 1)]),
    ((2, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
    ((2, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
]


def _box(start, end, half):
    """24-vertex box spanning start..end with square cross-section 2*half."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    lo = np.minimum(start, end) - half
    hi = np.maximum(start, end) + half
    axis = int(np.argmax(np.abs(end - start)))
    lo[axis], hi[axis] = min(start[axis], end[axis]), max(start[axis], end[axis])
    centre, size = (lo + hi) / 2, (hi - lo) / 2
    positions, normals, uvs, indices = [], [], [], []
    for (normal_axis, sign), corners in _FACES:
        base = len(positions)
        normal = [0.0, 0.0, 0.0]
        normal[normal_axis] = float(sign)
        for corner, uv in zip(corners, [(0, 1), (0, 0), (1, 0), (1, 1)]):
            positions.append(centre + np.asarray(corner) * size)
            normals.append(normal)
            uvs.append(uv)
        indices += [base, base + 1, base + 2, base, base + 2, base + 3]
    return np.asarray(positions), np.asarray(normals), np.asarray(uvs, float), indices


def _quat_x(degrees):
    half = math.radians(degrees) / 2
    return [math.sin(half), 0.0, 0.0, math.cos(half)]


class _Packer:
    def __init__(self):
        self.binary = bytearray()
        self.views, self.accessors = [], []

    def add(self, values, kind, component=5126, *, bounds=False, normalized=False):
        dtype = {5126: "<f4", 5121: "u1", 5123: "<u2", 5125: "<u4"}[component]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[kind]
        rows = np.ascontiguousarray(values, dtype=dtype).reshape(-1, width)
        self.binary += b"\0" * (-len(self.binary) % 4)
        self.views.append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": rows.nbytes})
        self.binary += rows.tobytes()
        accessor = {"bufferView": len(self.views) - 1, "componentType": component, "type": kind,
                    "count": len(rows)}
        if normalized:
            accessor["normalized"] = True
        if bounds:
            accessor["min"] = rows.min(axis=0).astype(float).tolist()
            accessor["max"] = rows.max(axis=0).astype(float).tolist()
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def add_image(self, data):
        self.binary += b"\0" * (-len(self.binary) % 4)
        self.views.append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)})
        self.binary += data
        return len(self.views) - 1


def build_humanoid():
    names = [name for name, _, _ in BONES]
    index = {name: i for i, name in enumerate(names)}
    world = {}
    for name, parent, offset in BONES:
        world[name] = np.asarray(offset, float) + (world[parent] if parent else 0)

    pack = _Packer()
    # Body: one rigid box per segment, skinned 100% to its bone.
    positions, normals, uvs, indices, joints = [], [], [], [], []
    for bone, (end, half) in SEGMENTS.items():
        stop = world[end] if isinstance(end, str) else world[bone] + np.asarray(end)
        p, n, uv, idx = _box(world[bone], stop, half)
        base = sum(len(x) for x in positions)
        positions.append(p)
        normals.append(n)
        uvs.append(uv)
        indices += [i + base for i in idx]
        joints += [index[bone]] * len(p)
    positions, normals, uvs = (np.concatenate(x) for x in (positions, normals, uvs))
    count = len(positions)
    joint_rows = np.zeros((count, 4), int)
    joint_rows[:, 0] = joints
    weight_rows = np.zeros((count, 4))
    weight_rows[:, 0] = 1.0
    body = {
        "attributes": {
            "POSITION": pack.add(positions, "VEC3", bounds=True),
            "NORMAL": pack.add(normals, "VEC3"),
            "TEXCOORD_0": pack.add(uvs, "VEC2"),
            "JOINTS_0": pack.add(joint_rows, "VEC4", 5121),
            "WEIGHTS_0": pack.add(weight_rows, "VEC4"),
        },
        "indices": pack.add(indices, "SCALAR", 5123),
        "material": 0,
    }

    # Head: separate mesh with a "smile" morph, skinned to Head.
    hp, hn, huv, hidx = _box(world["Head"], world["Head"] + [0, 0.22, 0], 0.09)
    smile = np.zeros_like(hp)
    front = hp[:, 2] > world["Head"][2] + 0.08
    low = hp[:, 1] < world["Head"][1] + 0.08
    smile[front & low] = [0, 0.015, 0.01]
    head_joints = np.zeros((len(hp), 4), int)
    head_joints[:, 0] = index["Head"]
    head_weights = np.zeros((len(hp), 4))
    head_weights[:, 0] = 1.0
    head = {
        "attributes": {
            "POSITION": pack.add(hp, "VEC3", bounds=True),
            "NORMAL": pack.add(hn, "VEC3"),
            "TEXCOORD_0": pack.add(huv, "VEC2"),
            "JOINTS_0": pack.add(head_joints, "VEC4", 5121),
            "WEIGHTS_0": pack.add(head_weights, "VEC4"),
        },
        "indices": pack.add(hidx, "SCALAR", 5123),
        "targets": [{"POSITION": pack.add(smile, "VEC3", bounds=True)}],
        "material": 0,
    }

    inverse_bind = []
    for name in names:
        m = np.eye(4)
        m[:3, 3] = -world[name]
        inverse_bind.append(m.T.reshape(16))  # glTF matrices are column-major
    ibm = pack.add(inverse_bind, "MAT4")

    # Animations: a one-second walk cycle and a two-second idle with a smile.
    fps = 24
    walk_t = np.arange(fps + 1) / fps
    swing = np.sin(2 * math.pi * walk_t)
    walk_tracks = {
        ("LeftUpLeg", "rotation"): [_quat_x(25 * s) for s in swing],
        ("RightUpLeg", "rotation"): [_quat_x(-25 * s) for s in swing],
        ("LeftLeg", "rotation"): [_quat_x(30 * max(0.0, -s)) for s in swing],
        ("RightLeg", "rotation"): [_quat_x(30 * max(0.0, s)) for s in swing],
        ("LeftArm", "rotation"): [_quat_x(-15 * s) for s in swing],
        ("RightArm", "rotation"): [_quat_x(15 * s) for s in swing],
        ("Hips", "translation"): [[0, 0.95 + 0.02 * abs(math.cos(2 * math.pi * t)), 0] for t in walk_t],
    }
    idle_t = np.arange(2 * fps + 1) / fps
    breathe = np.sin(2 * math.pi * idle_t / 2)
    idle_tracks = {
        ("Spine1", "rotation"): [_quat_x(2 * b) for b in breathe],
        ("HeadMesh", "weights"): [0.5 - 0.5 * math.cos(2 * math.pi * t / 2) for t in idle_t],
    }

    node_names = names + ["BodyMesh", "HeadMesh"]
    node_index = {name: i for i, name in enumerate(node_names)}
    animations = []
    for clip, times, tracks in (("walk", walk_t, walk_tracks), ("idle", idle_t, idle_tracks)):
        time_accessor = pack.add(times, "SCALAR", bounds=True)
        samplers, channels = [], []
        for (node, path), values in tracks.items():
            kind = {"rotation": "VEC4", "translation": "VEC3", "weights": "SCALAR"}[path]
            samplers.append({"input": time_accessor, "output": pack.add(values, kind), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node_index[node], "path": path}})
        animations.append({"name": clip, "samplers": samplers, "channels": channels})

    checker = [[(200, 200, 200) if (x + y) % 2 else (90, 110, 140) for x in range(4)] for y in range(4)]
    image_view = pack.add_image(png_bytes(checker))

    nodes = []
    for name, _parent, offset in BONES:
        node = {"name": name, "translation": [float(v) for v in offset]}
        children = [index[child] for child, p, _ in BONES if p == name]
        if children:
            node["children"] = children
        nodes.append(node)
    nodes.append({"name": "BodyMesh", "mesh": 0, "skin": 0})
    nodes.append({"name": "HeadMesh", "mesh": 1, "skin": 0})

    doc = {
        "asset": {"version": "2.0", "generator": "meshwright test fixtures"},
        "scene": 0,
        "scenes": [{"nodes": [index["Hips"], node_index["BodyMesh"], node_index["HeadMesh"]]}],
        "nodes": nodes,
        "skins": [{"name": "Armature", "joints": list(range(len(names))), "inverseBindMatrices": ibm,
                   "skeleton": index["Hips"]}],
        "meshes": [
            {"name": "Body", "primitives": [body]},
            {"name": "Head", "primitives": [head], "weights": [0.0], "extras": {"targetNames": ["smile"]}},
        ],
        "materials": [{"name": "Checker", "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.8}}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9728, "minFilter": 9728}],
        "images": [{"name": "checker", "bufferView": image_view, "mimeType": "image/png"}],
        "animations": animations,
        "accessors": pack.accessors,
        "bufferViews": pack.views,
        "buffers": [{"byteLength": len(pack.binary) + (-len(pack.binary) % 4)}],
    }
    return write_glb(DATA / "humanoid.glb", doc, pack.binary)


def build_all():
    return [build_packed(), build_humanoid()]


if __name__ == "__main__":
    for path in build_all():
        print(path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path)
    sys.exit(0)
