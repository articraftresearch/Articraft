"""Depth and color invariants for batched model previews."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from articraft.sdk._bake import BakedTexture, pixel_batches
from articraft.sdk.visual import _face_pixels, _raster_mesh, _RenderMesh


def _render(
    triangles: np.ndarray,
    world: np.ndarray,
    color: tuple[int, int, int],
    image: np.ndarray,
    depth: np.ndarray,
    *,
    texture: BakedTexture | None = None,
    perspective: bool = False,
) -> None:
    vertices = world.reshape(-1, 3)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    item = _RenderMesh("body", "part", mesh, color, texture)
    screen = triangles.reshape(-1, 3)
    _raster_mesh(image, depth, screen, vertices, np.array([0.0, 0.0, 1.0]), item, perspective)


@pytest.mark.parametrize("perspective", [False, True])
@pytest.mark.parametrize("span", [8, 22])
def test_small_faces_match_direct_raster_across_batches(perspective: bool, span: int) -> None:
    rng = np.random.default_rng(1841)
    count = 9000
    triangles = rng.uniform(-8, 72, (count, 3, 3))
    triangles[:, 1:, :2] = triangles[:, :1, :2] + rng.uniform(-span, span, (count, 2, 2))
    # A large bounding box and a narrow strip of actual coverage.
    triangles[1::6, :, :2] = [(-1, -1), (65, 65), (64.75, 65)]
    triangles[:, :, 2] = rng.uniform(0.5, 5, (count, 3))
    triangles[::20, 2] = triangles[::20, 1]
    world = triangles.copy()
    world[rng.random(count) < 0.05] = 0
    color = (231, 138, 17)
    texture = BakedTexture(np.array([[color]], dtype=np.uint8), np.zeros((count, 3, 2)))

    def render(paint: BakedTexture | None) -> tuple[np.ndarray, np.ndarray]:
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        depth = np.full((64, 64), np.inf)
        _render(triangles, world, color, image, depth, texture=paint, perspective=perspective)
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
    world = tri.copy()
    world[1, 2] = (0.5, 0.5, 3.0)  # Only the first tied face gets ambient light alone.
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    depth = np.full((8, 8), np.inf)
    depth[0, 0] = 1.0
    _render(tri, world, (100, 150, 200), image, depth)
    assert tuple(image[0, 0]) == (0, 0, 0)
    assert tuple(image[0, 6]) == (42, 63, 84)
    assert tuple(image[3, 3]) == (42, 63, 84)
    assert np.isinf(depth[5, 5])


def test_texture_uses_original_face_after_skipping_empty_and_degenerate_faces() -> None:
    triangles = np.zeros((8194, 3, 3))
    triangles[-2:] = [[0.5, 0.5, 1], [3.5, 0.5, 1], [0.5, 3.5, 1]]
    world = triangles.copy()
    world[-2] = 0
    uv = np.zeros((len(triangles), 3, 2))
    uv[-1, :, 0] = 0.75
    texture = BakedTexture(np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8), uv)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    depth = np.full((4, 4), np.inf)
    _render(triangles, world, (0, 0, 0), image, depth, texture=texture)
    assert tuple(image[0, 0]) == (0, 0, 255)
    assert depth[0, 0] == 1


@pytest.mark.parametrize("perspective, expected", [(False, 2.0), (True, 16.0 / 11.0)])
def test_sloped_face_samples_depth_at_pixel_centres(perspective: bool, expected: float) -> None:
    # At (1.5, 1.5) the weights are 1/2, 1/4 and 1/4.
    triangles = np.array([[[0.5, 0.5, 1.0], [4.5, 0.5, 2.0], [0.5, 4.5, 4.0]]])
    image = np.zeros((5, 5, 3), dtype=np.uint8)
    depth = np.full((5, 5), np.inf)
    _render(triangles, triangles, (90, 80, 70), image, depth, perspective=perspective)
    assert depth[1, 1] == expected


def test_pixels_across_large_and_empty_rectangles() -> None:
    sizes = np.array([[0, 8], [512, 256], [8, 0], [601, 512], [0, 0], [5, 2]])
    lower = np.array([[7, 5]] * len(sizes))
    batches = list(pixel_batches(lower, lower + sizes))
    assert all(0 < len(batch[0]) <= 131072 for batch in batches)
    y, x, faces = (np.concatenate(values) for values in zip(*batches, strict=True))
    counts = sizes.prod(axis=1)
    np.testing.assert_array_equal(faces, np.repeat(np.arange(len(sizes)), counts))
    offset = np.arange(len(faces)) - (counts.cumsum() - counts)[faces]
    np.testing.assert_array_equal(x, 7 + offset % sizes[faces, 0])
    np.testing.assert_array_equal(y, 5 + offset // sizes[faces, 0])


@pytest.mark.parametrize("descending", [True, False])
def test_thin_diagonal_keeps_exact_edge_centres_without_visiting_the_full_image(
    descending: bool,
) -> None:
    edge = 4096
    xy = np.array([[[0, 0], [edge, edge], [edge, edge - 0.1]]])
    if descending:
        xy[:, :, 0] = edge - xy[:, :, 0]
    batches = _face_pixels(xy, np.array([[0, 0]]), np.array([[edge, edge]]))
    y, x, _ = (np.concatenate(values) for values in zip(*batches, strict=True))
    assert len(y) < 5 * edge
    on_edge = (x + y == edge - 1) if descending else x == y
    np.testing.assert_array_equal(y[on_edge], np.arange(edge))
