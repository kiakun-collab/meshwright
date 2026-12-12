# SPDX-License-Identifier: GPL-3.0-or-later
"""Vertex-group weight read/write/limit helpers that block accidental group emptying."""

from __future__ import annotations

from typing import Any

import numpy as np

from meshwright.errors import CheckError


def read_weights(
    mesh_obj: Any,
    group_names: list[str] | tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    if mesh_obj.type != "MESH":
        raise CheckError("INVALID_OBJECT_TYPE", f"{mesh_obj.name} is not a MESH", "blocked")
    n_verts = len(mesh_obj.data.vertices)
    groups = (
        [mesh_obj.vertex_groups[name] for name in group_names if name in mesh_obj.vertex_groups]
        if group_names is not None
        else list(mesh_obj.vertex_groups)
    )
    out = {vg.name: np.zeros(n_verts, dtype=np.float32) for vg in groups}
    by_idx = {vg.index: vg.name for vg in groups}
    for vi, vert in enumerate(mesh_obj.data.vertices):
        for g in vert.groups:
            name = by_idx.get(g.group)
            if name is not None:
                out[name][vi] = float(g.weight)
    return out


def _apply_matrix_to_groups(
    mesh_obj: Any,
    group_names: list[str],
    matrix: np.ndarray,
) -> None:
    n_verts = len(mesh_obj.data.vertices)
    all_idx = list(range(n_verts))
    for gi, name in enumerate(group_names):
        vg = mesh_obj.vertex_groups.get(name) or mesh_obj.vertex_groups.new(name=name)
        if n_verts:
            vg.remove(all_idx)
        col = matrix[:, gi]
        nonzero = np.flatnonzero(col > 0.0)
        for vi in nonzero:
            vg.add([int(vi)], float(col[vi]), "REPLACE")
    mesh_obj.data.update()


def _limit_and_normalize(
    matrix: np.ndarray,
    *,
    max_influences: int,
    normalize: bool,
) -> np.ndarray:
    out = np.clip(matrix.astype(np.float64), 0.0, None)
    if out.shape[1] > max_influences > 0:
        for vi in range(out.shape[0]):
            row = out[vi]
            nz = np.flatnonzero(row > 0.0)
            if len(nz) > max_influences:
                keep = nz[np.argsort(row[nz])[-max_influences:]]
                mask = np.ones(out.shape[1], dtype=bool)
                mask[keep] = False
                row[mask] = 0.0
    if normalize:
        sums = out.sum(axis=1, keepdims=True)
        nonzero_rows = sums[:, 0] > 1e-12
        out[nonzero_rows] = out[nonzero_rows] / sums[nonzero_rows]
    return out.astype(np.float32)


def write_weights(
    mesh_obj: Any,
    weights_by_group: dict[str, np.ndarray],
    *,
    max_influences: int = 4,
    normalize: bool = True,
    allow_empty_group: bool = False,
    verify: bool = True,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Write vertex weights, enforce 4-influence cap/normalization, and block emptying a group."""
    if mesh_obj.type != "MESH":
        raise CheckError("INVALID_OBJECT_TYPE", f"{mesh_obj.name} is not a MESH", "blocked")
    if not weights_by_group:
        raise CheckError("EMPTY_WEIGHTS_INPUT", "weights_by_group must not be empty", "blocked")

    n_verts = len(mesh_obj.data.vertices)
    group_names = list(weights_by_group.keys())
    before = read_weights(mesh_obj, group_names)

    cols = []
    for name in group_names:
        arr = np.asarray(weights_by_group[name], dtype=np.float32).ravel()
        if len(arr) != n_verts:
            raise CheckError(
                "WEIGHT_LEN_MISMATCH",
                f"Vertex group {name}: expected {n_verts} values, got {len(arr)}",
                "blocked",
            )
        cols.append(arr)
    mat = np.column_stack(cols) if n_verts else np.zeros((0, len(group_names)), dtype=np.float32)
    mat = _limit_and_normalize(mat, max_influences=max_influences, normalize=normalize)

    if not allow_empty_group:
        for gi, name in enumerate(group_names):
            had_weights = name in before and bool(np.any(before[name] > 1e-7))
            now_empty = not bool(np.any(mat[:, gi] > 1e-7))
            if had_weights and now_empty:
                raise CheckError(
                    "EMPTY_VERTEX_GROUP_BLOCKED",
                    f"Refusing to empty vertex group {name}, which has weights "
                    "(pass allow_empty_group=True to allow it)",
                    "blocked",
                )

    _apply_matrix_to_groups(mesh_obj, group_names, mat)

    if verify and n_verts > 0:
        after = read_weights(mesh_obj, group_names)
        for gi, name in enumerate(group_names):
            diff = float(np.max(np.abs(after[name] - mat[:, gi])))
            if diff > tol:
                raise CheckError(
                    "WEIGHT_READBACK_MISMATCH",
                    f"Vertex group {name}: read-back differs by {diff:.6g} > {tol}",
                    "blocked",
                )

    return {
        "mesh": mesh_obj.name,
        "groups": group_names,
        "vertices": n_verts,
        "max_influences_cap": max_influences,
    }


def normalize_and_limit(
    mesh_obj: Any,
    *,
    max_influences: int = 4,
    allow_empty_group: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    """Cap per-vertex influences and normalize existing vertex groups without emptying any."""
    existing = read_weights(mesh_obj)
    if not existing:
        raise CheckError("EMPTY_VERTEX_GROUPS", f"{mesh_obj.name} has no vertex groups", "blocked")
    return write_weights(
        mesh_obj,
        existing,
        max_influences=max_influences,
        normalize=True,
        allow_empty_group=allow_empty_group,
        verify=verify,
    )
