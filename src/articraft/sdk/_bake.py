"""Bake image layers onto a padded UV atlas shared by material previews and USDZ."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO

import numpy as np
import trimesh
import xatlas
from PIL import Image
from scipy.ndimage import distance_transform_edt

from articraft.sdk.errors import ValidationError
from articraft.sdk.textures import TextureLayer


@dataclass(frozen=True)
class BakedTexture:
    pixels: np.ndarray
    uv: np.ndarray  # (face, corner, uv), in the source triangle order


def pixel_runs(sizes: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expand runs into their indices and offsets, keeping even a single large run bounded."""
    if not len(sizes):
        return
    ends = np.cumsum(sizes)
    starts = ends - sizes
    for start in range(0, int(ends[-1]), 131072):
        stop = min(start + 131072, ends[-1])
        first = np.searchsorted(ends, start, side="right")
        last = np.searchsorted(ends, stop, side="left") + 1
        counts = np.minimum(ends[first:last], stop) - np.maximum(starts[first:last], start)
        runs = np.repeat(np.arange(first, last), counts)
        yield runs, np.arange(start, stop) - starts[runs]


def pixel_batches(lower: np.ndarray, upper: np.ndarray) -> Iterator[tuple[np.ndarray, ...]]:
    """Visit pixels in face order, splitting even a single large rectangle across batches."""
    widths, heights = (upper - lower).T
    for faces, offsets in pixel_runs(widths * heights):
        row, col = np.divmod(offsets, widths[faces])
        yield lower[faces, 1] + row, lower[faces, 0] + col, faces


def _texels(uv: np.ndarray, size: int) -> Iterator[tuple[np.ndarray, ...]]:
    """Yield covered pixel centers with face indices and barycentric weights.

    Batch the bounding rectangles so that both dense meshes and large flat
    triangles fit without allocating a full image per triangle. V points up.
    """
    triangles = uv * (size, -size) + (0, size)
    lower = np.floor(triangles.min(axis=1)).astype(int).clip(0, size)
    upper = np.ceil(triangles.max(axis=1)).astype(int).clip(0, size)
    for y, x, faces in pixel_batches(lower, upper):
        a, b, c = triangles[faces].transpose(1, 2, 0)
        dx, dy = x + 0.5 - a[0], y + 0.5 - a[1]
        bx, by = b - a
        cx, cy = c - a
        det = bx * cy - cx * by
        with np.errstate(divide="ignore", invalid="ignore"):
            wb = (dx * cy - dy * cx) / det
            wc = (bx * dy - by * dx) / det
        weights = np.column_stack((1.0 - wb - wc, wb, wc))
        inside = (weights >= -1e-8).all(axis=1)
        if inside.any():
            yield y[inside], x[inside], faces[inside], weights[inside]


def _paint(
    colors: np.ndarray,
    source: np.ndarray,
    layer: TextureLayer,
    points: np.ndarray,
    normals: np.ndarray,
) -> bool:
    uv = np.asarray(layer.uv(points, normals), dtype=float)
    if uv.shape != (len(points), 2):
        raise ValidationError(
            f"{layer.image.name}: uv(points, normals) must return ({len(points)}, 2), got {uv.shape}"
        )
    valid = np.isfinite(uv).all(axis=1)
    if not layer.repeat:
        valid &= ((uv >= 0) & (uv <= 1)).all(axis=1)
    if not valid.any():
        return False
    u, v = (uv[valid] % 1 if layer.repeat else uv[valid]).T
    h, w = source.shape[:2]
    rgba = source[
        np.minimum(((1 - v) * h).astype(int), h - 1), np.minimum((u * w).astype(int), w - 1)
    ]
    alpha = rgba[:, 3:4] / 255.0
    colors[valid] = colors[valid] * (1 - alpha) + rgba[:, :3] * alpha
    return bool(alpha.any())


def bake_texture(
    mesh: trimesh.Trimesh,
    layers: tuple[TextureLayer, ...],
    color: tuple[float, ...],
) -> BakedTexture:
    """Paint the layers once for each mesh, image and color: previews and export share it."""
    points = np.asarray(mesh.vertices, dtype=np.float64).tobytes()
    corners = np.asarray(mesh.faces, dtype=np.int64).tobytes()
    images = tuple(layer.image.read_bytes() for layer in layers)
    return _bake(points, corners, layers, images, tuple(color[:3]))


@lru_cache(maxsize=16)
def _bake(
    vertices: bytes,
    corners: bytes,
    layers: tuple[TextureLayer, ...],
    images: tuple[bytes, ...],
    color: tuple[float, ...],
) -> BakedTexture:
    mesh = trimesh.Trimesh(
        np.frombuffer(vertices).reshape(-1, 3),
        np.frombuffer(corners, dtype=np.int64).reshape(-1, 3),
        process=False,
    )
    size = layers[0].resolution
    atlas = xatlas.Atlas()
    atlas.add_mesh(mesh.vertices, mesh.faces)
    options = xatlas.PackOptions()
    options.resolution = size
    options.padding = 4
    atlas.generate(pack_options=options)
    remap, indices, coords = atlas[0]
    if not np.array_equal(remap[indices], mesh.faces):
        raise ValidationError("texture atlas changed triangle order")
    uv = coords[indices]
    sources = []
    for data in images:
        with Image.open(BytesIO(data)) as image:
            sources.append(np.asarray(image.convert("RGBA")))
    triangles = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.face_normals)
    pixels = np.zeros((size, size, 3), dtype=np.uint8)
    covered = np.zeros((size, size), dtype=bool)
    applied = [False] * len(layers)
    for y, x, faces, weights in _texels(uv, size):
        points = np.einsum("ni,nij->nj", weights, triangles[faces])
        colors = np.broadcast_to(np.array(color) * 255, (len(points), 3)).copy()
        for i, layer in enumerate(layers):
            applied[i] |= _paint(colors, sources[i], layer, points, normals[faces])
        pixels[y, x] = np.rint(colors).astype(np.uint8)
        covered[y, x] = True
    for layer, hit in zip(layers, applied, strict=True):
        if not hit:
            raise ValidationError(
                f"{layer.image.name}: no nontransparent pixels reached this shape. "
                "Check local center, front, span, depth and image alpha."
            )
    # Extend chart edges so bilinear filtering does not pull in a dark border.
    nearest = np.asarray(
        distance_transform_edt(~covered, return_distances=False, return_indices=True)
    )
    pixels[~covered] = pixels[tuple(nearest[:, ~covered])]
    pixels.setflags(write=False)
    uv.setflags(write=False)
    return BakedTexture(pixels, uv)
