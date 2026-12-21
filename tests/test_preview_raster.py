"""Depth and color invariants for batched model previews."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from articraft.sdk._bake import BakedTexture
from articraft.sdk.visual import _raster_mesh, _RenderMesh


@pytest.mark.parametrize("perspective", [False, True])
def test_small_faces_match_direct_raster_across_batches(perspective: bool) -> None:
    rng = np.random.default_rng(1841)
    count = 9000
    triangles = rng.uniform(-8, 72, (count, 3, 3))
    triangles[:, 1:, :2] = triangles[:, :1, :2] + rng.uniform(-8, 8, (count, 2, 2))
    triangles[:, :, 2] = rng.uniform(0.5, 5, (count, 3))
    triangles[::20, 2] = triangles[::20, 1]
    shades = rng.uniform(0.4, 1, count)
    valid = rng.random(count) > 0.05
    color = (231, 138, 17)
    texture = BakedTexture(np.array([[color]], dtype=np.uint8), np.zeros((count, 3, 2)))

    def render(paint: BakedTexture | None) -> tuple[np.ndarray, np.ndarray]:
        item = _RenderMesh("body", "part", trimesh.Trimesh(), color, paint)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        depth = np.full((64, 64), np.inf)
        _raster_mesh(image, depth, triangles, shades, valid, item, perspective)
        return image, depth

    direct, direct_depth = render(texture)
    batched, batched_depth = render(None)
    assert np.isfinite(batched_depth).any()
    np.testing.assert_array_equal(batched_depth, direct_depth)
    np.testing.assert_array_equal(batched, direct)


def test_first_face_wins_depth_ties_including_previous_mesh_and_batch() -> None:
    count = 8200
    tri = np.tile([[0.5, 0.5, 2.0], [6.5, 0.5, 2.0], [0.5, 6.5, 2.0]], (count, 1, 1))
    tri[1:, :, 2] = 1
    shades = np.ones(count)
    shades[1] = 0.5
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    depth = np.full((8, 8), np.inf)
    depth[0, 0] = 1.0
    item = _RenderMesh("body", "part", trimesh.Trimesh(), (100, 120, 140), None)
    _raster_mesh(image, depth, tri, shades, np.ones(count, dtype=bool), item, False)
    assert tuple(image[0, 0]) == (0, 0, 0)
    assert tuple(image[0, 6]) == (50, 60, 70)
    assert tuple(image[3, 3]) == (50, 60, 70)
    assert np.isinf(depth[5, 5])
