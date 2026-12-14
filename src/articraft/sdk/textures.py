"""Image layers. A UV function maps body-local points and face normals to image coordinates."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np

from articraft.sdk._values import Vec3, _as_vec3, _positive
from articraft.sdk.errors import ValidationError

UVMap: TypeAlias = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class TextureLayer:
    image: Path
    uv: UVMap
    repeat: bool
    resolution: int


def _basis(center: Vec3, front: Vec3, up: Vec3) -> tuple[np.ndarray, np.ndarray]:
    origin = np.array(_as_vec3(center, "center"))
    forward = np.array(_as_vec3(front, "front"))
    vertical = np.array(_as_vec3(up, "up"))
    if not np.linalg.norm(forward) or not np.linalg.norm(vertical):
        raise ValidationError("front and up must be nonzero")
    forward /= np.linalg.norm(forward)
    vertical /= np.linalg.norm(vertical)
    if abs(forward @ vertical) > 1e-6:
        raise ValidationError("front and up must be perpendicular")
    return origin, np.column_stack((np.cross(vertical, forward), vertical, forward))


def _size(size: tuple[float, float]) -> np.ndarray:
    if len(size) != 2:
        raise ValidationError("size must be (width, height) in meters")
    return np.array([_positive(v, "texture size") for v in size])


def planar_uv(
    *, center: Vec3, front: Vec3, up: Vec3, size: tuple[float, float], depth: float
) -> UVMap:
    """A rectangular projection, clipped to front-facing surfaces within ±depth of the plane."""
    origin, axes = _basis(center, front, up)
    extent = _size(size)
    depth = _positive(depth, "depth")

    def project(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        local = (points - origin) @ axes
        uv = local[:, :2] / extent + 0.5
        uv[(abs(local[:, 2]) > depth) | (normals @ axes[:, 2] <= 0)] = np.nan
        return uv

    return project


def box_uv(*, center: Vec3, front: Vec3, up: Vec3, size: tuple[float, float]) -> UVMap:
    """Project along the dominant normal axis. The top of the box has its image top toward -front."""
    origin, axes = _basis(center, front, up)
    extent = _size(size)

    def project(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        x, y, z = ((points - origin) @ axes).T
        n = normals @ axes
        side = np.argmax(abs(n), axis=1)
        u = np.where(side == 0, -z * np.sign(n[:, 0]), x)
        u = np.where(side == 2, x * np.sign(n[:, 2]), u)
        v = np.where(side == 1, -z * np.sign(n[:, 1]), y)
        return np.column_stack((u, v)) / extent + 0.5

    return project


def cylindrical_uv(*, center: Vec3, front: Vec3, up: Vec3, angle: float, height: float) -> UVMap:
    """Map a band on the outward-facing wall, centered on front. Angle in radians."""
    origin, axes = _basis(center, front, up)
    angle = _positive(angle, "angle")
    height = _positive(height, "height")

    def project(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        x, y, z = ((points - origin) @ axes).T
        uv = np.column_stack((np.arctan2(x, z) / angle, y / height)) + 0.5
        nx, _, nz = (normals @ axes).T
        uv[x * nx + z * nz <= 1e-10] = np.nan
        return uv

    return project


def spherical_uv(
    *, center: Vec3, front: Vec3, up: Vec3, longitude: float, latitude: float
) -> UVMap:
    """Map angular spans in radians, centered on front. A full sphere spans 2π by π."""
    origin, axes = _basis(center, front, up)
    longitude = _positive(longitude, "longitude")
    latitude = _positive(latitude, "latitude")
    if longitude > math.tau or latitude > math.pi:
        raise ValidationError("longitude must be at most 2π and latitude at most π")

    def project(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        x, y, z = ((points - origin) @ axes).T
        uv = (
            np.column_stack(
                (np.arctan2(x, z) / longitude, np.arctan2(y, np.hypot(x, z)) / latitude)
            )
            + 0.5
        )
        uv[np.sum((points - origin) * normals, axis=1) <= 0] = np.nan
        return uv

    return project
