# SPDX-License-Identifier: Apache-2.0
"""Channel queries on packed glTF 2 data, without a scene import."""

from collections import defaultdict
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from meshwright.glb.diff import mesh_skins, weight_entries
from meshwright.glb.edit import _local_matrix
from meshwright.glb.read import accessor, image_bytes, image_size, read_glb
from meshwright.glb.sampling import sample


def _name(obj, index):
    return obj.get("name") or f"#{index}"


def _matches(name, match):
    return not match or match.casefold() in name.casefold()


def _bones(doc, match):
    nodes = doc.get("nodes", [])
    parents = {j: i for i, n in enumerate(nodes) for j in n.get("children", [])}

    @cache
    def world(i):
        node = nodes[i]
        if "matrix" in node:
            local = np.array(node["matrix"]).reshape(4, 4).T
        else:
            local = _local_matrix(node.get("translation", [0, 0, 0]),
                                  np.array(node.get("rotation", [0, 0, 0, 1]), float),
                                  node.get("scale", [1, 1, 1]))
        return world(parents[i]) @ local if i in parents else local

    for si, skin in enumerate(doc.get("skins", [])):
        for j, i in enumerate(skin["joints"]):
            name = _name(nodes[i], i)
            if _matches(name, match):
                parent = parents.get(i)
                yield {"name": name, "skin": si, "joint": j, "node": i,
                       "parent": _name(nodes[parent], parent) if parent is not None else None,
                       "rest_world": world(i)[:3, 3].tolist()}


def _tracks(doc, binary, clip, match, channel, time):
    for ai, anim in enumerate(doc.get("animations", [])):
        name = _name(anim, ai)
        if clip is not None and name != clip:
            continue
        for ch in anim["channels"]:
            target = ch["target"]
            i = target.get("node")
            node = _name(doc["nodes"][i], i) if i is not None else ""
            path = target["path"]
            if (channel and path != channel) or not _matches(node, match):
                continue
            sampler = anim["samplers"][ch["sampler"]]
            times = accessor(doc, binary, sampler["input"]).ravel()
            interp = sampler.get("interpolation", "LINEAR")
            row = {"animation": name, "node": node, "path": path, "keys": len(times),
                   "start_s": float(times[0]), "end_s": float(times[-1]), "interpolation": interp}
            if time is not None:
                # glTF stores a flat SCALAR array for morph weights, including cubic tangents.
                n = len(times) * (3 if interp == "CUBICSPLINE" else 1)
                values = accessor(doc, binary, sampler["output"]).reshape(n, -1)
                value = sample((times, values, interp), time, None, rotation=path == "rotation")
                if path == "rotation":
                    value = value / np.linalg.norm(value)
                row.update(time_s=time, value=value.tolist())
            yield row


def _weights(doc, binary, mi, mesh, by, match):
    # Primitives have independent vertex indices. Count each vertex/joint pair
    # once even if the exporter split a bone across multiple influence slots.
    parts = []
    count = 0
    for prim in mesh["primitives"]:
        attrs = prim["attributes"]
        row, joint, weight = weight_entries(doc, binary, attrs)
        parts.append((row + count, joint, weight))
        count += doc["accessors"][attrs["POSITION"]]["count"]
    rows, joints, weights = (np.concatenate(arrays) for arrays in zip(*parts))
    for si, names in mesh_skins(doc, mi).items():
        if len(joints) and joints.max() >= len(names):
            raise ValueError(f"Mesh {mi}: joint index is outside the skin")
        pairs, inverse = np.unique(rows * len(names) + joints, return_inverse=True)
        vertices, bones = np.divmod(pairs, len(names))
        totals = np.bincount(inverse, weights)
        label = {"mesh": _name(mesh, mi), "index": mi, "skin": si}
        if by == "bone":
            hits = np.bincount(bones, minlength=len(names))
            sums = np.bincount(bones, totals, minlength=len(names))
            peaks = np.zeros(len(names))
            np.maximum.at(peaks, bones, totals)
            for j, name in enumerate(names):
                if _matches(name, match):
                    yield {**label, "bone": name, "vertices": int(hits[j]), "sum": float(sums[j]),
                           "max": float(peaks[j]), "mean_nonzero": float(sums[j] / hits[j]) if hits[j] else None}
        else:
            sums = np.bincount(vertices, totals, minlength=count)
            hits = np.bincount(vertices, minlength=count)
            yield {**label, "vertices": count, "used_bones": len(np.unique(bones)),
                   "unweighted": int(np.count_nonzero(hits == 0)),
                   "max_influences": int(hits.max(initial=0)), "over_four": int(np.count_nonzero(hits > 4)),
                   "min_sum": float(sums.min()), "max_sum": float(sums.max())}


def _meshes(doc, binary, topic, mesh, by, match):
    bindings = defaultdict(list)
    for i, node in enumerate(doc.get("nodes", [])):
        if "mesh" in node:
            bindings[node["mesh"]].append(_name(node, i))
    for i, obj in enumerate(doc.get("meshes", [])):
        name, nodes = _name(obj, i), bindings[i]
        if mesh is not None and mesh not in (str(i), name, *nodes):
            continue
        label = {"mesh": name, "index": i, "nodes": nodes}
        prims = obj["primitives"]
        if topic == "weights":
            yield from _weights(doc, binary, i, obj, by, match)
        elif topic == "morphs":
            names = obj.get("extras", {}).get("targetNames", [])
            defaults = obj.get("weights", [])
            for j in range(max(len(p.get("targets", [])) for p in prims)):
                target = names[j] if j < len(names) else f"#{j}"
                if _matches(target, match):
                    yield {**label, "target": j, "name": target,
                           "weight": defaults[j] if j < len(defaults) else 0.0,
                           "attributes": sorted({a for p in prims for a in p["targets"][j]})}
        elif topic == "bbox":
            positions = [accessor(doc, binary, p["attributes"]["POSITION"]) for p in prims]
            low = np.min([v.min(axis=0) for v in positions], axis=0)
            high = np.max([v.max(axis=0) for v in positions], axis=0)
            yield {**label, "space": "mesh", "min": low.tolist(), "max": high.tolist(),
                   "size": (high - low).tolist()}
        else:
            yield {**label, "vertices": sum(doc["accessors"][p["attributes"]["POSITION"]]["count"]
                                           for p in prims),
                   "primitives": len(prims), "materials": [p.get("material") for p in prims],
                   "attributes": sorted({key for p in prims for key in p["attributes"]})}


def query_glb(file: Path, topic=None, *, mesh=None, match=None, by=None, clip=None,
              channel=None, time=None):
    """Return decoded records. Names are not assumed to be unique."""
    if mesh is not None and topic not in ("meshes", "weights", "morphs", "bbox"):
        raise ValueError("--mesh applies to meshes, weights, morphs or bbox")
    if by and topic != "weights":
        raise ValueError("--by applies to weights")
    if match and (topic not in ("bones", "tracks", "morphs", "weights") or by == "mesh"):
        raise ValueError("--match applies to bones, tracks, morphs or weights --by bone")
    if (clip or channel or time is not None) and topic != "tracks":
        raise ValueError("--clip, --channel and --time apply to tracks")
    if time is not None and not np.isfinite(time):
        raise ValueError("--time must be a finite number of seconds")
    doc, binary = read_glb(file)
    if topic is None:
        return {"bones": len({j for s in doc.get("skins", []) for j in s["joints"]}),
                "animations": [{"name": _name(a, i), "tracks": len(a["channels"])}
                               for i, a in enumerate(doc.get("animations", []))],
                "materials": len(doc.get("materials", [])), "textures": len(doc.get("textures", [])),
                "meshes": list(_meshes(doc, binary, "meshes", None, None, None))}
    if topic == "bones":
        return list(_bones(doc, match))
    if topic == "tracks":
        return list(_tracks(doc, binary, clip, match, channel, time))
    if topic == "materials":
        return [{"index": i, **m} for i, m in enumerate(doc.get("materials", []))]
    if topic == "textures":
        images = []
        for i, img in enumerate(doc.get("images", [])):
            data = image_bytes(doc, binary, i, file)
            images.append({"index": i, "name": _name(img, i), "mime": img.get("mimeType"),
                           "size": image_size(data), "sha256": sha256(data).hexdigest()})
        return {"textures": doc.get("textures", []), "images": images, "samplers": doc.get("samplers", [])}
    if topic not in ("meshes", "weights", "morphs", "bbox"):
        raise ValueError(f"Unknown GLB topic {topic}")
    return list(_meshes(doc, binary, topic, mesh, by or ("bone" if match else "mesh"), match))
