# SPDX-License-Identifier: GPL-3.0-or-later
"""Reusable BVHTree cache for Blender mesh queries (avoids rebuilding per frame/part)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BVHCache:
    """Cache BVHTree instances keyed by (object, space, tag)."""

    _trees: dict[tuple[str, bool, str], Any] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get(
        self,
        mesh_obj: Any,
        *,
        world_space: bool = False,
        tag: str = "default",
        depsgraph: Any | None = None,
    ) -> Any:
        import bmesh
        import bpy
        from mathutils.bvhtree import BVHTree

        key = (mesh_obj.name, bool(world_space), tag)
        tree = self._trees.get(key)
        if tree is not None:
            self.hits += 1
            return tree

        self.misses += 1
        if world_space:
            dg = depsgraph or bpy.context.evaluated_depsgraph_get()
            bm = bmesh.new()
            try:
                bm.from_object(mesh_obj, dg)
                bm.transform(mesh_obj.matrix_world)
                tree = BVHTree.FromBMesh(bm)
            finally:
                bm.free()
        else:
            dg = depsgraph or bpy.context.evaluated_depsgraph_get()
            tree = BVHTree.FromObject(mesh_obj, dg)

        self._trees[key] = tree
        return tree

    def find_nearest(
        self,
        mesh_obj: Any,
        point: Any,
        *,
        max_distance: float = 1e30,
        world_space: bool = False,
        tag: str = "default",
    ) -> tuple[Any, Any, int | None, float | None]:
        tree = self.get(mesh_obj, world_space=world_space, tag=tag)
        return tree.find_nearest(point, max_distance)

    def ray_cast(
        self,
        mesh_obj: Any,
        origin: Any,
        direction: Any,
        *,
        max_distance: float = 1e30,
        world_space: bool = False,
        tag: str = "default",
    ) -> tuple[Any, Any, int | None, float | None]:
        tree = self.get(mesh_obj, world_space=world_space, tag=tag)
        return tree.ray_cast(origin, direction, max_distance)

    def overlap(
        self,
        mesh_a: Any,
        mesh_b: Any,
        *,
        world_space: bool = True,
        tag: str = "default",
    ) -> list[tuple[int, int]]:
        tree_a = self.get(mesh_a, world_space=world_space, tag=tag)
        tree_b = self.get(mesh_b, world_space=world_space, tag=tag)
        return tree_a.overlap(tree_b)

    def invalidate(self, mesh_name: str) -> None:
        for k in [k for k in self._trees if k[0] == mesh_name]:
            self._trees.pop(k, None)

    def clear(self) -> None:
        self._trees.clear()
        self.hits = 0
        self.misses = 0
