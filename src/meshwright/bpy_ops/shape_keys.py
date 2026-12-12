# SPDX-License-Identifier: GPL-3.0-or-later
"""Shape-key CRUD helpers with foreach_get/foreach_set and readback assertions."""

from __future__ import annotations

from typing import Any

import numpy as np

from meshwright.errors import CheckError


def list_shape_keys(mesh_obj: Any) -> list[str]:
    sk = mesh_obj.data.shape_keys
    if not sk:
        return []
    return [kb.name for kb in sk.key_blocks]


def ensure_basis(mesh_obj: Any) -> Any:
    if mesh_obj.type != "MESH":
        raise CheckError("INVALID_OBJECT_TYPE", f"{mesh_obj.name} is not a MESH", "blocked")
    if mesh_obj.data.shape_keys is None:
        return mesh_obj.shape_key_add(name="Basis", from_mix=False)
    return mesh_obj.data.shape_keys.key_blocks[0]


def read_shape_key(mesh_obj: Any, name: str) -> np.ndarray:
    """Return (N, 3) displacements relative to Basis (or absolute Basis positions if name == 'Basis')."""
    sk = mesh_obj.data.shape_keys
    if not sk or name not in sk.key_blocks:
        raise CheckError("MISSING_SHAPE_KEY", f"{mesh_obj.name} has no shape key {name}", "blocked")
    n_verts = len(mesh_obj.data.vertices)
    basis_arr = np.empty(n_verts * 3, dtype=np.float32)
    sk.key_blocks[0].data.foreach_get("co", basis_arr)
    basis = basis_arr.reshape(n_verts, 3)
    if name == sk.key_blocks[0].name:
        return basis.copy()
    key_arr = np.empty(n_verts * 3, dtype=np.float32)
    sk.key_blocks[name].data.foreach_get("co", key_arr)
    return key_arr.reshape(n_verts, 3) - basis


def write_shape_key(
    mesh_obj: Any,
    name: str,
    deltas: np.ndarray,
    *,
    value: float = 0.0,
    verify: bool = True,
    tol: float = 1e-5,
) -> Any:
    """Create or update a shape key using deltas relative to Basis and verify readback."""
    ensure_basis(mesh_obj)
    sk = mesh_obj.data.shape_keys
    n_verts = len(mesh_obj.data.vertices)
    delta_arr = np.asarray(deltas, dtype=np.float32)
    if delta_arr.shape != (n_verts, 3):
        raise CheckError(
            "SHAPE_KEY_DIM_MISMATCH",
            f"Shape key {name}: expected shape ({n_verts}, 3), got {delta_arr.shape}",
            "blocked",
        )
    if name == sk.key_blocks[0].name:
        raise CheckError("CANNOT_OVERWRITE_BASIS", "Overwriting the Basis key directly is not allowed", "blocked")

    kb = sk.key_blocks.get(name) or mesh_obj.shape_key_add(name=name, from_mix=False)
    basis_arr = np.empty(n_verts * 3, dtype=np.float32)
    sk.key_blocks[0].data.foreach_get("co", basis_arr)
    target = basis_arr.reshape(n_verts, 3) + delta_arr
    kb.data.foreach_set("co", target.astype(np.float32).ravel())
    kb.value = float(value)
    mesh_obj.data.update()

    if verify:
        readback = read_shape_key(mesh_obj, name)
        diff = float(np.max(np.abs(readback - delta_arr))) if n_verts else 0.0
        if diff > tol:
            raise CheckError(
                "SHAPE_KEY_READBACK_MISMATCH",
                f"Shape key {name}: read-back differs by {diff:.6g} > {tol}",
                "blocked",
            )
    return kb


def remove_shape_key(mesh_obj: Any, name: str) -> bool:
    sk = mesh_obj.data.shape_keys
    if not sk or name not in sk.key_blocks:
        return False
    if name == sk.key_blocks[0].name and len(sk.key_blocks) > 1:
        raise CheckError("CANNOT_REMOVE_BASIS", "Cannot remove Basis while other shape keys exist", "blocked")
    mesh_obj.shape_key_remove(sk.key_blocks[name])
    mesh_obj.data.update()
    return True
