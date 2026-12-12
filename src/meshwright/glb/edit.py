# SPDX-License-Identifier: Apache-2.0
"""Edit packed GLB 2.0 files by appending payloads and retargeting references.

Every edit goes through :class:`Edit`:

1. Open the source; nothing is written yet.
2. Stage one or more operations (``set_weights``, ``add_bone``, ``write_track``,
   ``zero_morph``) or your own changes to ``edit.doc``. Each operation declares the
   JSON paths it may change with ``allow()`` / ``allow_append()``.
3. ``write(destination)`` serializes to a temporary file, reads it back and checks
   that every undeclared JSON field, every original accessor, every packed image
   and every unknown chunk is unchanged. Only then is the file moved into place.

New data is appended to the end of the BIN chunk; original bytes are never moved,
so a failed check means something really changed that you did not declare.
"""

import json
import os
import struct
import tempfile
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from meshwright.errors import CheckError
from meshwright.glb.read import _COMPONENT, _WIDTH, _chunks, accessor, image_bytes

_BIN = b"BIN\0"
_MISSING = object()
_TRACK_TYPES = {"translation": "VEC3", "rotation": "VEC4", "scale": "VEC3", "weights": "SCALAR"}


def _require(condition, code, detail):
    if not condition:
        raise CheckError(code, detail, "fail")


def _named(items, selector, label):
    if isinstance(selector, (int, np.integer)) and not isinstance(selector, bool):
        if 0 <= selector < len(items):
            return int(selector)
    elif isinstance(selector, str):
        matches = [i for i, item in enumerate(items) if item.get("name") == selector]
        if len(matches) == 1:
            return matches[0]
        _require(not matches, "AMBIGUOUS_NAME", f"{label}: {selector}")
    raise CheckError("MISSING_TARGET", f"{label}: {selector}", "fail")


def _floats(value, shape, label, dtype="<f4"):
    with np.errstate(over="ignore"):
        array = np.asarray(value, dtype=dtype)
    _require(array.shape == shape and np.isfinite(array).all(), "INVALID_VALUES", label)
    return array


def _parents(doc):
    return {
        child: index
        for index, node in enumerate(doc.get("nodes", []))
        for child in node.get("children", [])
    }


def _read_chunks(chunks):
    doc = json.loads(chunks[0][1])
    bins = [data for kind, data in chunks if kind == _BIN]
    binary = bins[0] if bins else b""
    _require(len(bins) <= 1, "INVALID_GLB", "Multiple BIN chunks")
    for index, buffer in enumerate(doc.get("buffers", [])):
        _require(index == 0 and "uri" not in buffer, "EXTERNAL_BUFFER_UNSUPPORTED", index)
        _require(buffer["byteLength"] <= len(binary), "INVALID_GLB", "BIN shorter than buffer")
    return doc, binary


def _decode(doc, binary, index, *, normalized=False):
    return accessor(doc, binary, index, normalized=normalized, padded_matrices=True)


class Edit:
    """Stage several edits on one GLB, then verify and publish them together."""

    def __init__(self, source):
        self.source = Path(source)
        self.chunks = _chunks(self.source)
        self.before, self.binary = _read_chunks(self.chunks)
        self.doc = deepcopy(self.before)
        self.tail = bytearray()
        self.expected_arrays = {}
        self.editable_fields = set()
        self.appended_lists = set()

    def allow(self, *path):
        self.editable_fields.add(path)

    def allow_append(self, *path):
        self.appended_lists.add(path)

    def _verify_preserved_json(self, current, before, path=()):
        if path in self.editable_fields:
            return
        if path in self.appended_lists:
            before = [] if before is _MISSING else before
            _require(len(current) >= len(before), "UNREQUESTED_GLB_CHANGE", path)
            current = current[:len(before)]
        if isinstance(before, dict) and isinstance(current, dict):
            for key in before.keys() | current.keys():
                self._verify_preserved_json(
                    current.get(key, _MISSING), before.get(key, _MISSING), (*path, key)
                )
        elif isinstance(before, list) and isinstance(current, list) and len(current) == len(before):
            for i, (new, old) in enumerate(zip(current, before)):
                self._verify_preserved_json(new, old, (*path, i))
        else:
            _require(type(current) is type(before) and current == before,
                     "UNREQUESTED_GLB_CHANGE", path)

    def original(self):
        """Return the input JSON and BIN for read-only calculations."""
        return deepcopy(self.before), self.binary

    def snapshot(self):
        """Return the staged JSON and BIN for read-only calculations."""
        doc = deepcopy(self.doc)
        binary = self.binary + self.tail + b"\0" * (-len(self.tail) % 4)
        if self.tail:
            doc.setdefault("buffers", [{}])[0]["byteLength"] = len(binary)
        return doc, binary

    def values(self, index, *, normalized=False):
        if index < len(self.before.get("accessors", [])):
            return _decode(self.before, self.binary, index, normalized=normalized)
        spec = self.doc["accessors"][index]
        return np.frombuffer(
            self.expected_arrays[index], dtype=_COMPONENT[spec["componentType"]]
        ).reshape(spec["count"], _WIDTH[spec["type"]]).copy()

    def set_weights(self, **parameters):
        _set_weights(self, **parameters)

    def add_bone(self, **parameters):
        return _add_bone(self, **parameters)

    def write_track(self, **parameters):
        _write_track(self, **parameters)

    def zero_morph(self, **parameters):
        _zero_morph(self, **parameters)

    def append(self, values, kind, component=5126, *, bounds=False, template=None):
        rows = np.ascontiguousarray(values, dtype=_COMPONENT[component]).reshape(-1, _WIDTH[kind])
        self.tail.extend(b"\0" * (-(len(self.binary) + len(self.tail)) % 4))
        views = self.doc.setdefault("bufferViews", [])
        attrs = self.doc.setdefault("accessors", [])
        self.allow_append("accessors")
        self.allow_append("bufferViews")
        copied = {}
        stride = None
        if template is not None:
            old = self.doc["accessors"][template]
            copied = {k: deepcopy(old[k]) for k in ("name", "extras", "extensions") if k in old}
            bounds |= "min" in old or "max" in old
            if "bufferView" in old:
                stride = self.doc["bufferViews"][old["bufferView"]].get("byteStride")
        entry = {**copied, "componentType": component, "type": kind, "count": len(rows)}
        if bounds:
            entry.update(min=rows.min(axis=0).tolist(), max=rows.max(axis=0).tolist())
        if template is None or stride or np.any(rows) or kind != "VEC3":
            entry["bufferView"] = len(views)
            view = {"buffer": 0, "byteOffset": len(self.binary) + len(self.tail)}
            payload = rows.tobytes()
            if stride is not None:
                stride = max(stride, rows.dtype.itemsize * rows.shape[1])
                padded = np.zeros((len(rows), stride), dtype=np.uint8)
                padded[:, :rows.dtype.itemsize * rows.shape[1]] = rows.view(np.uint8)
                payload = padded.tobytes()
                view["byteStride"] = stride
            view["byteLength"] = len(payload)
            views.append(view)
            self.tail.extend(payload)
        index = len(attrs)
        attrs.append(entry)
        self.expected_arrays[index] = rows.tobytes()
        return index

    def write(self, destination):
        destination = Path(destination)
        _require(
            self.source.resolve() != destination.resolve(),
            "OUTPUT_OVERWRITES_INPUT", destination,
        )
        chunks = list(self.chunks)
        if self.doc != self.before:
            if self.tail:
                self.tail.extend(b"\0" * (-len(self.tail) % 4))
                if self.before.get("buffers"):
                    self.allow("buffers", 0, "byteLength")
                else:
                    self.allow_append("buffers")
                self.doc.setdefault("buffers", [{}])[0]["byteLength"] = len(self.binary) + len(self.tail)
                if not any(kind == _BIN for kind, _ in chunks):
                    chunks.insert(1, (_BIN, b""))
            encoded = json.dumps(
                self.doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
            chunks[0] = (b"JSON", encoded + b" " * (-len(encoded) % 4))
        size = 12 + sum(len(data) + (len(self.tail) if kind == _BIN else 0) + 8 for kind, data in chunks)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(struct.pack("<4sII", b"glTF", 2, size))
                for kind, data in chunks:
                    tail = self.tail if kind == _BIN else b""
                    stream.write(struct.pack("<I4s", len(data) + len(tail), kind))
                    stream.write(data)
                    stream.write(tail)
            self._verify(_chunks(temporary), chunks[0][1], destination)
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return destination

    def _verify(self, chunks, expected_json, destination):
        actual, binary = _read_chunks(chunks)
        _require(chunks[0][1] == expected_json, "GLB_READBACK_MISMATCH", "JSON")
        before = self.before.copy()
        for root, *rest in self.appended_lists:
            if not rest:
                before.setdefault(root, [])
        self._verify_preserved_json(actual, before)
        if self.doc == self.before:
            _require(chunks == self.chunks, "GLB_READBACK_MISMATCH", "No-op chunk bytes")
        _require(
            binary.startswith(self.binary)
            and len(binary) == len(self.binary) + len(self.tail)
            and binary.endswith(self.tail),
            "GLB_READBACK_MISMATCH", "BIN bytes",
        )
        _require(
            [chunk for chunk in chunks if chunk[0] not in (_BIN, b"JSON")]
            == [chunk for chunk in self.chunks if chunk[0] not in (_BIN, b"JSON")],
            "GLB_READBACK_MISMATCH", "Other chunks",
        )
        for index in range(len(self.before.get("accessors", []))):
            old = self.values(index)
            new = _decode(actual, binary, index)
            _require(old.tobytes() == new.tobytes(), "GLB_READBACK_MISMATCH", f"Original accessor {index}")
        for index, expected in self.expected_arrays.items():
            new = _decode(actual, binary, index)
            _require(new.tobytes() == expected, "GLB_READBACK_MISMATCH", f"Edited accessor {index}")
        for index, image in enumerate(self.before.get("images", [])):
            if "bufferView" in image:
                view = actual["bufferViews"][image["bufferView"]]
                start = view.get("byteOffset", 0)
                _require(
                    start + view["byteLength"] <= len(self.binary),
                    "GLB_READBACK_MISMATCH", f"Packed image {index}",
                )
            else:
                _require(
                    image_bytes(self.before, self.binary, index, self.source)
                    == image_bytes(actual, binary, index, destination),
                    "GLB_READBACK_MISMATCH", f"Image {index}",
                )


def roundtrip(source, destination):
    """Parse and verify an unchanged GLB, preserving its exact chunk bytes."""
    return Edit(source).write(destination)


def _mesh(doc, mesh):
    meshes = doc.get("meshes", [])
    if isinstance(mesh, str):
        ids = {
            node["mesh"] for node in doc.get("nodes", [])
            if node.get("name") == mesh and "mesh" in node
        } | {i for i, item in enumerate(meshes) if item.get("name") == mesh}
        if ids:
            _require(len(ids) == 1, "AMBIGUOUS_NAME", f"Mesh: {mesh}")
            return ids.pop()
    return _named(meshes, mesh, "Mesh")


def set_weights(source, destination, *, mesh, primitive=0, joints=None, weights=None,
                columns=None, normalize=True):
    """Replace packed joint/weight rows or set per-joint columns on one primitive."""
    edit = Edit(source)
    edit.set_weights(mesh=mesh, primitive=primitive, joints=joints, weights=weights,
                     columns=columns, normalize=normalize)
    return edit.write(destination)


def _set_weights(edit, *, mesh, primitive=0, joints=None, weights=None, columns=None, normalize=True):
    doc = edit.doc
    mesh_id = _mesh(doc, mesh)
    primitives = doc["meshes"][mesh_id]["primitives"]
    _require(isinstance(primitive, int) and 0 <= primitive < len(primitives),
             "MISSING_TARGET", f"Primitive {primitive}")
    prim = primitives[primitive]
    attrs = prim["attributes"]
    skins = {node.get("skin") for node in doc.get("nodes", []) if node.get("mesh") == mesh_id}
    _require(len(skins) == 1 and None not in skins, "AMBIGUOUS_SKIN", mesh)
    skin_joints = doc["skins"][skins.pop()]["joints"]
    _require(0 < len(skin_joints) <= 65536, "INVALID_SKIN_JOINTS", mesh)
    count = doc["accessors"][attrs["POSITION"]]["count"]
    old_joints, old_weights = attrs.get("JOINTS_0"), attrs.get("WEIGHTS_0")
    pairs = sorted(key[7:] for key in attrs if key.startswith("JOINTS_"))
    weight_sets = sorted(key[8:] for key in attrs if key.startswith("WEIGHTS_"))
    _require(bool(pairs) and pairs == weight_sets and old_joints is not None,
             "INVALID_SKIN_ATTRIBUTES", mesh)
    replacing = joints is not None and weights is not None and columns is None
    updating = joints is None and weights is None and columns is not None
    _require(replacing or updating, "INVALID_WEIGHT_EDIT", "Specify joints and weights, or columns")
    if updating:
        joints = np.concatenate([edit.values(attrs[f"JOINTS_{key}"]) for key in pairs], axis=1)
        weights = np.concatenate([
            edit.values(attrs[f"WEIGHTS_{key}"], normalized=True) for key in pairs
        ], axis=1)
    joints = np.asarray(joints)
    _require(joints.ndim == 2 and joints.shape[0] == count and joints.shape[1] > 0
             and joints.dtype.kind in "iu" and not np.any(joints >= len(skin_joints))
             and not np.any(joints < 0), "INVALID_JOINT_ROWS", mesh)
    weights = _floats(weights, joints.shape, "Skin weights", dtype=float)
    _require(not np.any(weights < 0), "INVALID_WEIGHTS", "Negative weight")
    if updating:
        additions = {}
        joint_nodes = [doc["nodes"][i] for i in skin_joints]
        for bone, value in columns.items():
            joint = _named(joint_nodes, bone, "Skin joint")
            _require(joint not in additions, "INVALID_WEIGHT_EDIT", f"Repeated joint {bone}")
            column = np.asarray(value, dtype=float)
            if column.ndim == 0:
                column = np.full(count, column, dtype=float)
            additions[joint] = _floats(column, (count,), f"Weights for {bone}", dtype=float)
            _require(not np.any(column < 0), "INVALID_WEIGHTS", f"Negative weight for {bone}")
            weights[joints == joint] = 0
        if additions:
            joints = np.column_stack((joints, np.broadcast_to(list(additions), (count, len(additions)))))
            weights = np.column_stack((weights, *additions.values()))
    if joints.shape[1] > 4:
        order = np.argsort(-weights, axis=1, kind="stable")[:, :4]
        joints = np.take_along_axis(joints, order, axis=1)
        weights = np.take_along_axis(weights, order, axis=1)
    if joints.shape[1] < 4:
        pad = ((0, 0), (0, 4 - joints.shape[1]))
        joints, weights = np.pad(joints, pad), np.pad(weights, pad)
    for slot in range(1, 4):
        _require(
            not np.any((joints[:, :slot] == joints[:, slot:slot + 1])
                       & (weights[:, :slot] > 0) & (weights[:, slot:slot + 1] > 0)),
            "INVALID_JOINT_ROWS", "A joint appears twice with positive weight",
        )
    total = weights.sum(axis=1, keepdims=True)
    _require(np.isfinite(total).all() and np.all(total > 0), "ZERO_VERTEX_WEIGHTS", mesh)
    if normalize:
        weights = weights / total
    else:
        _require(np.allclose(total, 1, atol=1e-6, rtol=0), "UNNORMALIZED_WEIGHTS", mesh)
    for key in pairs:
        for semantic in (f"JOINTS_{key}", f"WEIGHTS_{key}"):
            edit.allow("meshes", mesh_id, "primitives", primitive, "attributes", semantic)
            del attrs[semantic]
    attrs["JOINTS_0"] = edit.append(
        joints, "VEC4", 5121 if len(skin_joints) <= 256 else 5123, template=old_joints
    )
    attrs["WEIGHTS_0"] = edit.append(weights, "VEC4", template=old_weights)


def _unit_quaternion(values):
    return np.allclose(np.linalg.norm(values, axis=-1), 1, atol=1e-5, rtol=0)


def _local_matrix(translation, rotation, scale):
    x, y, z, w = rotation / np.linalg.norm(rotation)
    result = np.eye(4)
    result[:3, :3] = np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ]) * scale
    result[:3, 3] = translation
    return result


def add_bone(source, destination, *, skin=0, bones):
    """Append bones in input order, with parents listed before their children."""
    edit = Edit(source)
    edit.add_bone(skin=skin, bones=bones)
    return edit.write(destination)


def _add_bone(edit, *, skin=0, bones):
    doc = edit.doc
    skins = doc.get("skins", [])
    selectors = skin if isinstance(skin, (tuple, list)) else [skin]
    indices = [_named(skins, choice, "Skin") for choice in selectors]
    _require(indices and len(set(indices)) == len(indices), "INVALID_SKIN_JOINTS", skin)
    bind_rows = {}
    for index in indices:
        entry = skins[index]
        joints = entry["joints"]
        old = entry.get("inverseBindMatrices")
        rows = (edit.values(old) if old is not None
                else np.tile(np.eye(4, dtype="<f4").reshape(1, 16), (len(joints), 1)))
        _require(rows.shape == (len(joints), 16), "INVALID_BIND_MATRICES", index)
        bind_rows[index] = list(rows)

    nodes = doc["nodes"]
    new_nodes = []
    for bone in bones:
        name = bone["name"]
        _require(isinstance(name, str) and name, "INVALID_BONE_NAME", name)
        _require(all(node.get("name") != name for node in nodes), "DUPLICATE_BONE", name)
        parent = _named(nodes, bone["parent"], "Parent bone")
        node = {"name": name}
        for key, default in (
            ("translation", [0, 0, 0]), ("rotation", [0, 0, 0, 1]), ("scale", [1, 1, 1])
        ):
            if key in bone:
                node[key] = _floats(bone[key], (len(default),), key, dtype=float).tolist()
        translation = node.get("translation", [0, 0, 0])
        rotation = np.array(node.get("rotation", [0, 0, 0, 1]), dtype=float)
        scale = np.array(node.get("scale", [1, 1, 1]), dtype=float)
        _require(_unit_quaternion(rotation) and np.all(scale != 0), "INVALID_BONE_TRANSFORM", name)
        local = _local_matrix(translation, rotation, scale)
        identity = np.array_equal(local, np.eye(4))
        node_index = len(nodes)
        for index in indices:
            joints = skins[index]["joints"]
            _require(parent in joints, "PARENT_NOT_IN_SKIN", bone["parent"])
            rows = bind_rows[index]
            if "inverse_bind_matrix" in bone:
                inverse_bind = bone["inverse_bind_matrix"]
            elif identity:
                inverse_bind = rows[joints.index(parent)]
            else:
                parent_bind = rows[joints.index(parent)].reshape(4, 4).T
                inverse_bind = np.linalg.solve(local, parent_bind).T.reshape(16)
            rows.append(_floats(inverse_bind, (16,), f"Inverse bind matrix: {name}"))
            joints.append(node_index)
        if parent < len(edit.before["nodes"]):
            edit.allow_append("nodes", parent, "children")
        nodes[parent].setdefault("children", []).append(node_index)
        nodes.append(node)
        new_nodes.append(node_index)
    _require(bool(new_nodes), "INVALID_BONE_COUNT", skin)
    edit.allow_append("nodes")
    for index in indices:
        entry = skins[index]
        _require(len(entry["joints"]) <= 65536, "INVALID_BONE_COUNT", index)
        edit.allow_append("skins", index, "joints")
        edit.allow("skins", index, "inverseBindMatrices")
        entry["inverseBindMatrices"] = edit.append(
            bind_rows[index], "MAT4", template=entry.get("inverseBindMatrices")
        )
    return new_nodes


def _track_shape(doc, node, path, count, interpolation):
    factor = 3 if interpolation == "CUBICSPLINE" else 1
    if path == "weights":
        mesh_id = doc["nodes"][node].get("mesh")
        _require(mesh_id is not None, "MISSING_MORPH_TARGETS", node)
        primitives = doc["meshes"][mesh_id]["primitives"]
        widths = {len(primitive.get("targets", [])) for primitive in primitives}
        _require(len(widths) == 1 and 0 not in widths, "MISSING_MORPH_TARGETS", node)
        return count * factor, widths.pop()
    return count * factor, _WIDTH[_TRACK_TYPES[path]]


def write_track(source, destination, *, animation, node, path, times, values,
                interpolation="LINEAR", create=False, reuse_sampler=True):
    """Write one transform or morph-weight track. Copy on write for shared samplers."""
    edit = Edit(source)
    edit.write_track(animation=animation, node=node, path=path, times=times, values=values,
                     interpolation=interpolation, create=create, reuse_sampler=reuse_sampler)
    return edit.write(destination)


def _write_track(edit, *, animation, node, path, times, values,
                 interpolation="LINEAR", create=False, reuse_sampler=True):
    doc = edit.doc
    _require(path in _TRACK_TYPES and interpolation in ("LINEAR", "STEP", "CUBICSPLINE"),
             "INVALID_TRACK_FORMAT", (path, interpolation))
    nodes = doc.get("nodes", [])
    node = _named(nodes, node, "Track node")
    _require(path == "weights" or "matrix" not in nodes[node], "ANIMATED_NODE_HAS_MATRIX", node)
    times = np.asarray(times)
    _require(times.ndim == 1 and len(times) > 0, "INVALID_FRAME_TIMES", animation)
    times = _floats(times, times.shape, "Frame times")
    _require(times[0] >= 0 and np.all(times[1:] > times[:-1]), "INVALID_FRAME_TIMES", animation)
    shape = _track_shape(doc, node, path, len(times), interpolation)
    values = _floats(values, shape, f"Track values {animation}/{path}; expected {shape}")
    if path == "rotation":
        frames = values[1::3] if interpolation == "CUBICSPLINE" else values
        _require(_unit_quaternion(frames), "INVALID_TRACK_ROTATION",
                 f"{animation}: rotation keys must be unit xyzw quaternions (|q| = 1 within 1e-5)")
    animations = doc.setdefault("animations", [])
    matches = any(item.get("name") == animation for item in animations)
    if isinstance(animation, str) and create and not matches:
        _require(bool(animation), "MISSING_TARGET", "Empty animation name")
        edit.allow_append("animations")
        animation_id = len(animations)
        animations.append({"name": animation, "samplers": [], "channels": []})
    else:
        animation_id = _named(animations, animation, "Animation")
    clip = animations[animation_id]
    samplers, channels = clip["samplers"], clip["channels"]
    matching = [
        index for index, channel in enumerate(channels)
        if channel["target"].get("node") == node and channel["target"]["path"] == path
    ]
    _require(len(matching) <= 1, "AMBIGUOUS_TRACK", (animation, node, path))
    previous = samplers[channels[matching[0]]["sampler"]] if matching else {}
    metadata = {k: deepcopy(v) for k, v in previous.items()
                if k not in ("input", "output", "interpolation")}
    output = values.reshape(-1, 1) if path == "weights" else values
    matching_inputs = {}
    sampler_id = None
    input_id = None
    for index, sampler in enumerate(samplers):
        time_id = sampler["input"]
        if time_id not in matching_inputs:
            spec = doc["accessors"][time_id]
            matching_inputs[time_id] = (
                spec["type"] == "SCALAR" and spec["componentType"] == 5126
                and edit.values(time_id).tobytes() == times.tobytes()
            )
        if not matching_inputs[time_id]:
            continue
        if input_id is None or time_id == previous.get("input"):
            input_id = time_id
        if (
            reuse_sampler and sampler.get("interpolation", "LINEAR") == interpolation
            and {k: v for k, v in sampler.items()
                 if k not in ("input", "output", "interpolation")} == metadata
            and doc["accessors"][sampler["output"]]["type"] == _TRACK_TYPES[path]
            and doc["accessors"][sampler["output"]]["componentType"] == 5126
            and edit.values(sampler["output"]).tobytes() == output.tobytes()
        ):
            sampler_id = index
            break
    if sampler_id is None:
        if input_id is None:
            input_id = edit.append(times, "SCALAR", bounds=True, template=previous.get("input"))
        output_id = edit.append(output, _TRACK_TYPES[path], template=previous.get("output"))
        edit.allow_append("animations", animation_id, "samplers")
        sampler_id = len(samplers)
        sampler = {**metadata, "input": input_id, "output": output_id}
        if not previous or "interpolation" in previous or interpolation != "LINEAR":
            sampler["interpolation"] = interpolation
        samplers.append(sampler)
    if matching:
        channel_id = matching[0]
        edit.allow("animations", animation_id, "channels", channel_id, "sampler")
        channels[channel_id]["sampler"] = sampler_id
    else:
        edit.allow_append("animations", animation_id, "channels")
        channels.append({"sampler": sampler_id, "target": {"node": node, "path": path}})
    edit.expected_arrays[samplers[sampler_id]["input"]] = times.tobytes()
    edit.expected_arrays[samplers[sampler_id]["output"]] = output.tobytes()


def zero_morph(source, destination, *, mesh, target, primitive=None):
    """Zero POSITION deltas for a named morph on all or one mesh primitive."""
    edit = Edit(source)
    edit.zero_morph(mesh=mesh, target=target, primitive=primitive)
    return edit.write(destination)


def _zero_morph(edit, *, mesh, target, primitive=None):
    mesh_id = _mesh(edit.doc, mesh)
    entry = edit.doc["meshes"][mesh_id]
    names = entry.get("extras", {}).get("targetNames", [])
    target_id = _named([{"name": name} for name in names], target, "Morph target")
    primitives = entry["primitives"]
    indices = range(len(primitives)) if primitive is None else [primitive]
    for index in indices:
        _require(isinstance(index, int) and 0 <= index < len(primitives),
                 "MISSING_TARGET", f"Primitive {index}")
        prim = primitives[index]
        targets = prim.get("targets", [])
        _require(target_id < len(targets) and "POSITION" in targets[target_id],
                 "MISSING_MORPH_POSITION", (mesh, target, index))
        old = targets[target_id]["POSITION"]
        values = edit.values(old)
        if np.any(values.view(np.uint8)):
            edit.allow("meshes", mesh_id, "primitives", index, "targets", target_id, "POSITION")
            targets[target_id]["POSITION"] = edit.append(
                np.zeros_like(values), "VEC3", edit.doc["accessors"][old]["componentType"],
                bounds=True, template=old,
            )


_SRGB_TEXTURES = {
    "baseColorTexture", "emissiveTexture", "sheenColorTexture",
    "specularColorTexture", "diffuseTexture", "specularGlossinessTexture",
}
_LINEAR_TEXTURES = {
    "metallicRoughnessTexture", "normalTexture", "occlusionTexture", "clearcoatTexture",
    "clearcoatRoughnessTexture", "clearcoatNormalTexture", "sheenRoughnessTexture",
    "specularTexture", "transmissionTexture", "thicknessTexture", "iridescenceTexture",
    "iridescenceThicknessTexture", "anisotropyTexture", "diffuseTransmissionTexture",
}


def _texture_slots(obj, prefix=()):
    for key, value in obj.items():
        if not isinstance(value, dict):
            continue
        if key.endswith("Texture") and "index" in value:
            color = "sRGB" if key in _SRGB_TEXTURES else "linear" if key in _LINEAR_TEXTURES else "unknown"
            if key == "diffuseTransmissionColorTexture":
                color = "sRGB"
            yield {"slot": ".".join((*prefix, key)), "texture": value["index"], "color_space_rgb": color}
        elif key != "extras":
            yield from _texture_slots(value, (*prefix, key))


def fingerprint(source):
    """Return a JSON-serializable fingerprint of the packed model."""
    chunks = _chunks(source)
    doc, binary = _read_chunks(chunks)
    accessors = doc.get("accessors", [])
    nodes = doc.get("nodes", [])
    parents = _parents(doc)
    meshes = [
        {
            "index": index, "name": mesh.get("name"), "nodes": [
                i for i, node in enumerate(nodes) if node.get("mesh") == index
            ],
            "morph_names": mesh.get("extras", {}).get("targetNames", []),
            "primitives": [
                {
                    "vertices": accessors[primitive["attributes"]["POSITION"]]["count"],
                    "mode": primitive.get("mode", 4),
                    "material": primitive.get("material"),
                    "attributes": primitive["attributes"],
                    "indices": primitive.get("indices"),
                    "targets": primitive.get("targets", []),
                } for primitive in mesh["primitives"]
            ],
        } for index, mesh in enumerate(doc.get("meshes", []))
    ]
    animations = []
    for index, clip in enumerate(doc.get("animations", [])):
        tracks = []
        for channel in clip["channels"]:
            sampler = clip["samplers"][channel["sampler"]]
            tracks.append({
                "target": channel["target"], "sampler": channel["sampler"],
                "input": sampler["input"], "output": sampler["output"],
                "interpolation": sampler.get("interpolation", "LINEAR"),
                "keys": accessors[sampler["input"]]["count"],
            })
        animations.append({"index": index, "name": clip.get("name"), "tracks": tracks})
    materials = doc.get("materials", [])
    return {
        "asset": doc["asset"],
        "bin_sha256": sha256(binary).hexdigest(),
        "accessors": [
            {
                "index": index, **spec,
                "sha256": sha256(_decode(doc, binary, index).tobytes()).hexdigest(),
            } for index, spec in enumerate(accessors)
        ],
        "meshes": meshes,
        "nodes": [
            {"index": index, "parent": parents.get(index), **node}
            for index, node in enumerate(nodes)
        ],
        "skins": doc.get("skins", []),
        "animations": animations,
        "materials": materials,
        "material_texture_slots": [list(_texture_slots(material)) for material in materials],
        "textures": doc.get("textures", []),
        "images": [
            {"index": index, **image, "sha256": sha256(image_bytes(doc, binary, index, source)).hexdigest()}
            for index, image in enumerate(doc.get("images", []))
        ],
    }
