# SPDX-License-Identifier: Apache-2.0
"""Compare decoded GLB channels by name and primitive, independent of BIN layout."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from meshwright.glb.read import accessor, image_bytes, read_glb


def _names(items):
    """Keep distinct records even when an exporter omits or repeats names."""
    names, seen = [], set()
    for i, item in enumerate(items):
        name = item.get("name") or f"#{i}"
        while name in seen:
            name += f"#{i}"
        seen.add(name)
        names.append(name)
    return names


def mesh_skins(doc, mesh_index: int) -> dict[int, list[str]]:
    """Map each skin bound to this mesh to its ordered joint names."""
    nodes = doc.get("nodes", [])
    ids = {n["skin"] for n in nodes if n.get("mesh") == mesh_index and "skin" in n}
    names = _names(nodes)
    return {i: [names[j] for j in doc["skins"][i]["joints"]] for i in sorted(ids)}


def weight_entries(doc, binary, attrs):
    """Return nonzero (vertex, skin-local joint, normalized weight) arrays."""
    sets = {k[7:] for k in attrs if k.startswith("JOINTS_")}
    if sets != {k[8:] for k in attrs if k.startswith("WEIGHTS_")}:
        raise ValueError("JOINTS_n and WEIGHTS_n attributes are not paired")
    if not sets:
        return np.empty(0, int), np.empty(0, int), np.empty(0, float)
    count = doc["accessors"][attrs["POSITION"]]["count"]
    parts = []
    for suffix in sorted(sets):
        joints = accessor(doc, binary, attrs["JOINTS_" + suffix], normalized=False)
        weights = accessor(doc, binary, attrs["WEIGHTS_" + suffix])
        if joints.shape != weights.shape or len(weights) != count:
            raise ValueError("Joint indices, weights and vertex count do not match")
        if joints.dtype.kind != "u" or joints.dtype.itemsize > 2:
            raise ValueError("Joint indices must be 8- or 16-bit unsigned integers")
        if not np.isfinite(weights).all():
            raise ValueError("Skin weights contain non-finite values")
        rows, slots = np.nonzero(weights)
        parts.append((rows, joints[rows, slots], weights[rows, slots]))
    return tuple(np.concatenate(values) for values in zip(*parts))


def _weight_delta(left, right):
    """Compare sparse (vertex, bone) pairs, ignoring slot order and padding."""
    if len(left["positions"]) != len(right["positions"]):
        return {"vertices_before": len(left["positions"]), "vertices_after": len(right["positions"])}
    names = sorted(set(left["names"]) | set(right["names"]))
    lookup = {name: i for i, name in enumerate(names)}

    def keys(item):
        rows, joints, _ = item["entries"]
        indices = np.asarray([lookup[name] for name in item["names"]], dtype=int)
        return rows * len(names) + indices[joints]

    a, b = keys(left), keys(right)
    ids, mapping = np.unique(np.concatenate((a, b)), return_inverse=True)
    old = np.bincount(mapping[: len(a)], left["entries"][2], minlength=len(ids))
    new = np.bincount(mapping[len(a) :], right["entries"][2], minlength=len(ids))
    mask = old != new
    if not mask.any():
        return {}
    rows, joints = np.divmod(ids[mask], len(names))
    delta = np.abs(new[mask] - old[mask])
    counts = np.bincount(joints)
    peaks = np.zeros(len(names))
    np.maximum.at(peaks, joints, delta)
    vertices = np.unique(rows)
    points = right["positions"][vertices]
    return {
        "vertices": len(vertices),
        "max_abs": float(delta.max()),
        "bbox": {"min": points.min(axis=0).tolist(), "max": points.max(axis=0).tolist()},
        "bones": {
            names[i]: {"vertices": int(counts[i]), "max_abs": float(peaks[i])} for i in np.flatnonzero(counts)
        },
    }


_CHANNELS = (
    "vertices",
    "normals",
    "uv",
    "weights",
    "bones",
    "tracks",
    "materials",
    "textures",
    "indices",
    "morphs",
    "attributes",
    "nodes",
)


def _mesh_channels(doc, binary, labels, add):
    def values(index):
        return accessor(doc, binary, index)

    for mi, mesh in enumerate(doc.get("meshes", [])):
        name = labels["meshes"][mi]
        skins = mesh_skins(doc, mi)
        targets = mesh.get("extras", {}).get("targetNames", [])
        if "weights" in mesh:
            add("morphs", {"mesh": name}, weights=mesh["weights"])
        for pi, primitive in enumerate(mesh["primitives"]):
            at = {"mesh": name, "primitive": pi}
            attrs = primitive["attributes"]
            positions = values(attrs["POSITION"])
            add("vertices", at, values=positions)
            for attr, index in attrs.items():
                if attr == "POSITION" or attr.startswith(("JOINTS_", "WEIGHTS_")):
                    continue
                channel = "normals" if attr == "NORMAL" else "attributes"
                if attr.startswith("TEXCOORD_"):
                    channel = "uv"
                add(channel, {**at, "attribute": attr}, values=values(index))
            if any(k.startswith(("JOINTS_", "WEIGHTS_")) for k in attrs):
                entries = weight_entries(doc, binary, attrs)
                last = int(entries[1].max()) if len(entries[1]) else -1
                # Unbound primitives have only joint indices and may have different palettes.
                palettes = skins or {None: [f"#{j}" for j in range(last + 1)]}
                for si, names in palettes.items():
                    if last >= len(names):
                        raise ValueError(f"Mesh {name}: joint index {last} is outside the skin")
                    skin = labels["skins"][si] if si is not None else ""
                    add("weights", {**at, "skin": skin}, names=names, entries=entries, positions=positions)
            indices = (
                values(primitive["indices"]) if "indices" in primitive else np.arange(len(positions))[:, None]
            )
            add("indices", at, values=indices, mode=primitive.get("mode", 4))
            material = labels["materials"][primitive["material"]] if "material" in primitive else None
            add("materials", at, material=material)
            for i, target in enumerate(primitive.get("targets", [])):
                for attr, index in target.items():
                    add(
                        "morphs",
                        {**at, "target": i, "attribute": attr},
                        name=targets[i] if i < len(targets) else None,
                        values=values(index),
                    )


def _rig_channels(doc, binary, labels, add):
    nodes = doc.get("nodes", [])
    names = labels["nodes"]
    parents = {child: names[i] for i, node in enumerate(nodes) for child in node.get("children", [])}

    def transform(i):
        node = nodes[i]
        return {
            "parent": parents.get(i),
            "translation": node.get("translation", [0, 0, 0]),
            "rotation": node.get("rotation", [0, 0, 0, 1]),
            "scale": node.get("scale", [1, 1, 1]),
            "matrix": node.get("matrix"),
        }

    joints = set()
    for si, skin in enumerate(doc.get("skins", [])):
        joints.update(skin["joints"])
        bind = accessor(doc, binary, skin["inverseBindMatrices"]) if "inverseBindMatrices" in skin else None
        for j, i in enumerate(skin["joints"]):
            at = {"skin": labels["skins"][si], "name": names[i]}
            matrix = bind[j].tolist() if bind is not None else np.eye(4).ravel().tolist()
            add("bones", at, **transform(i), inverse_bind=matrix)
    for i, node in enumerate(nodes):
        if i not in joints:
            mesh = labels["meshes"][node["mesh"]] if "mesh" in node else None
            skin = labels["skins"][node["skin"]] if "skin" in node else None
            add("nodes", {"name": names[i]}, **transform(i), mesh=mesh, skin=skin, weights=node.get("weights"))

    for ai, animation in enumerate(doc.get("animations", [])):
        for track in animation["channels"]:
            target = track["target"]
            sampler = animation["samplers"][track["sampler"]]
            node = names[target["node"]] if "node" in target else ""
            at = {"animation": labels["animations"][ai], "node": node, "path": target["path"]}
            times = accessor(doc, binary, sampler["input"])
            # Keep cubic tangents and all morph components with their keyframe.
            output = accessor(doc, binary, sampler["output"])
            add(
                "tracks",
                at,
                times=times,
                values=output.reshape(len(times), -1),
                interpolation=sampler.get("interpolation", "LINEAR"),
            )


def _material_refs(material, textures):
    """Resolve material texture slots to the same identities used for texture records."""
    result = material.copy()
    for key, value in material.items():
        if isinstance(value, dict) and key != "extras":
            if key.endswith("Texture") and "index" in value:
                result[key] = {**value, "index": textures[value["index"]]}
            else:
                result[key] = _material_refs(value, textures)
    return result


def _snapshot(path):
    doc, binary = read_glb(path)
    channels = {key: {} for key in _CHANNELS}
    labels = {
        key: _names(doc.get(key, []))
        for key in ("meshes", "skins", "nodes", "animations", "materials", "textures", "images", "samplers")
    }

    def add(channel, identity, **fields):
        key = tuple(identity.items())
        if key in channels[channel]:
            raise ValueError(f"Duplicate {channel} record in GLB: {identity}")
        channels[channel][key] = fields

    _mesh_channels(doc, binary, labels, add)
    _rig_channels(doc, binary, labels, add)
    for i, material in enumerate(doc.get("materials", [])):
        add("materials", {"name": labels["materials"][i]}, **_material_refs(material, labels["textures"]))
    for kind in ("textures", "samplers"):
        for i, entry in enumerate(doc.get(kind, [])):
            info = entry.copy()
            if "source" in info:
                info["source"] = labels["images"][info["source"]]
            if "sampler" in info:
                info["sampler"] = labels["samplers"][info["sampler"]]
            add("textures", {"kind": kind, "name": labels[kind][i]}, **info)
    for i, name in enumerate(labels["images"]):
        digest = sha256(image_bytes(doc, binary, i, path)).hexdigest()
        add("textures", {"kind": "images", "name": name}, sha256=digest)
    return channels


def _changes(left, right):
    fields = {}
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key), right.get(key)
        if isinstance(a, np.ndarray):
            if a.shape != b.shape:
                fields[key] = {"shape_before": list(a.shape), "shape_after": list(b.shape)}
            elif not np.array_equal(a, b):
                rows = np.flatnonzero(np.any(a != b, axis=1))
                fields[key] = {
                    "rows": len(rows),
                    "first": int(rows[0]),
                    "last": int(rows[-1]),
                    "max_abs": float(np.abs(a[rows].astype(float) - b[rows]).max()),
                }
        elif a != b:
            fields[key] = {"before": a, "after": b}
    return {"fields": fields} if fields else {}


def compare(a: Path, b: Path) -> dict:
    """Return changed records only. An empty channel means all its records matched."""
    before, after = _snapshot(a), _snapshot(b)
    channels = {}
    for channel in _CHANNELS:
        old, new = before[channel], after[channel]
        rows = []
        for key in sorted(old.keys() | new.keys()):
            if key not in old or key not in new:
                rows.append({**dict(key), "change": "added" if key in new else "removed"})
                continue
            delta = _weight_delta if channel == "weights" else _changes
            changes = delta(old[key], new[key])
            if changes:
                rows.append({**dict(key), "change": "modified", **changes})
        channels[channel] = rows
    return {
        "changed_channels": [key for key in channels if channels[key]],
        "counts": {key: len(rows) for key, rows in channels.items()},
        "channels": channels,
    }
