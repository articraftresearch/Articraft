from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias, cast

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from articraft.sdk._bake import BakedTexture, bake_texture, pixel_batches, pixel_runs
from articraft.sdk._collision import MeshCollisionKernel
from articraft.sdk._mesh.core import geometry_to_trimesh
from articraft.sdk.assembly import WORLD, Joint, JointAxis, RigidBodyAssembly, _frame_matrix
from articraft.sdk.bodies import RigidBody
from articraft.sdk.errors import ValidationError
from articraft.sdk.testing import DEFAULT_MESH_TOLERANCE, PoseSample

Vec3: TypeAlias = tuple[float, float, float]
ColorMode: TypeAlias = Literal["part", "shape", "material"]
Projection: TypeAlias = Literal["orthographic", "perspective"]


@dataclass(frozen=True)
class ImagePoint:
    """A normalized image position, with ``u`` right and ``v`` down."""

    u: float
    v: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.u) or not math.isfinite(self.v):
            raise ValidationError("image coordinates must be finite")
        if not 0.0 <= self.u <= 1.0 or not 0.0 <= self.v <= 1.0:
            raise ValidationError("image coordinates must be between 0 and 1")

    def pixel(self, width: int, height: int) -> tuple[float, float]:
        return self.u * width, self.v * height


@dataclass(frozen=True)
class Reticle:
    point: ImagePoint
    label: str = ""
    color: tuple[int, int, int] = (235, 55, 170)


@dataclass(frozen=True)
class PointOverlay:
    position: Vec3
    label: str = ""
    color: tuple[int, int, int] = (220, 45, 45)
    radius: int = 4


@dataclass(frozen=True)
class LineOverlay:
    start: Vec3
    end: Vec3
    label: str = ""
    color: tuple[int, int, int] = (220, 45, 45)
    width: int = 2


@dataclass(frozen=True)
class ModelView:
    direction: Vec3 = (1.0, -1.0, 0.7)
    up: Vec3 = (0.0, 0.0, 1.0)
    projection: Projection = "orthographic"
    width: int = 640
    height: int = 480
    color_by: ColorMode = "part"
    background: tuple[int, int, int] = (247, 248, 250)
    show_bounds: bool = False
    show_joints: bool = False
    selected_parts: tuple[str, ...] = ()
    selected_shapes: tuple[tuple[str, str], ...] = ()
    points: tuple[PointOverlay, ...] = ()
    lines: tuple[LineOverlay, ...] = ()

    @classmethod
    def front(cls, **kwargs) -> ModelView:
        return cls(direction=(0.0, -1.0, 0.15), **kwargs)

    @classmethod
    def side(cls, **kwargs) -> ModelView:
        return cls(direction=(1.0, 0.0, 0.15), **kwargs)

    @classmethod
    def top(cls, **kwargs) -> ModelView:
        return cls(direction=(0.0, 0.0, 1.0), up=(0.0, 1.0, 0.0), **kwargs)

    @classmethod
    def three_quarter(cls, **kwargs) -> ModelView:
        return cls(direction=(1.0, -1.0, 0.7), **kwargs)


@dataclass(frozen=True)
class SectionView:
    plane_origin: Vec3 = (0.0, 0.0, 0.0)
    plane_normal: Vec3 = (0.0, 1.0, 0.0)
    horizontal: Vec3 | None = None
    vertical: Vec3 | None = None
    width: int = 720
    height: int = 480
    color_by: ColorMode = "part"
    background: tuple[int, int, int] = (250, 250, 250)
    line_width: int = 3
    show_axes: bool = True
    selected_parts: tuple[str, ...] = ()
    selected_shapes: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class MeridionalSectionView:
    axis: Vec3 = (1.0, 0.0, 0.0)
    radial_direction: Vec3 = (0.0, 0.0, 1.0)
    origin: Vec3 = (0.0, 0.0, 0.0)
    width: int = 900
    height: int = 480
    color_by: ColorMode = "part"
    background: tuple[int, int, int] = (250, 250, 250)
    line_width: int = 3
    show_axes: bool = True
    selected_parts: tuple[str, ...] = ()
    selected_shapes: tuple[tuple[str, str], ...] = ()

    def section_view(self) -> SectionView:
        axis = _normalize(self.axis, "axis")
        radial = _normalize(self.radial_direction, "radial_direction")
        if abs(float(np.dot(axis, radial))) > 1e-6:
            raise ValidationError("axis and radial_direction must be perpendicular")
        normal = np.cross(axis, radial)
        return SectionView(
            plane_origin=self.origin,
            plane_normal=cast(Vec3, tuple(float(value) for value in normal)),
            horizontal=self.axis,
            vertical=self.radial_direction,
            width=self.width,
            height=self.height,
            color_by=self.color_by,
            background=self.background,
            line_width=self.line_width,
            show_axes=self.show_axes,
            selected_parts=self.selected_parts,
            selected_shapes=self.selected_shapes,
        )


@dataclass(frozen=True)
class MotionStripView:
    articulation: str | Joint
    positions: tuple[float, ...] = ()
    dof: JointAxis | str | None = None
    samples: int = 5
    view: ModelView = field(
        default_factory=lambda: ModelView.three_quarter(width=320, height=280, show_joints=True)
    )
    gap: int = 12
    background: tuple[int, int, int] = (247, 248, 250)


VisualSpec: TypeAlias = ModelView | SectionView | MeridionalSectionView | MotionStripView


@dataclass(frozen=True)
class _RenderMesh:
    part: str
    shape: str
    mesh: trimesh.Trimesh
    color: tuple[int, int, int]
    texture: BakedTexture | None


def annotate_image(
    source: str | Path,
    reticles: tuple[Reticle, ...],
    output: str | Path,
) -> Path:
    """Copy an image to PNG and draw normalized, named reticles on it."""
    source_path = Path(source)
    output_path = Path(output)
    if output_path.suffix.lower() != ".png":
        raise ValidationError("annotated image output must use a .png suffix")
    try:
        with Image.open(source_path) as opened:
            image = opened.convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValidationError(f"could not open image: {source_path}") from exc
    draw = ImageDraw.Draw(image)
    for reticle in reticles:
        _draw_reticle(draw, image.width, image.height, reticle)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", optimize=False)
    return output_path


def render_view(
    model: RigidBodyAssembly,
    view: VisualSpec,
    output: str | Path,
    *,
    pose: dict[str, float] | PoseSample | None = None,
    mesh_tolerance: float = DEFAULT_MESH_TOLERANCE,
) -> Path:
    """Render one deterministic PNG view and return its path."""
    output_path = Path(output)
    if output_path.suffix.lower() != ".png":
        raise ValidationError("visual output must use a .png suffix")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pose_values = pose.as_dict() if isinstance(pose, PoseSample) else dict(pose or {})
    if isinstance(view, ModelView):
        image = _render_model(model, view, pose_values, mesh_tolerance)
    elif isinstance(view, MeridionalSectionView):
        image = _render_section(model, view.section_view(), pose_values, mesh_tolerance)
    elif isinstance(view, SectionView):
        image = _render_section(model, view, pose_values, mesh_tolerance)
    elif isinstance(view, MotionStripView):
        image = _render_motion_strip(model, view, pose_values, mesh_tolerance)
    else:
        raise TypeError(f"unsupported visual specification: {type(view).__name__}")
    image.save(output_path, format="PNG", optimize=False)
    return output_path


def _render_model(
    model: RigidBodyAssembly,
    view: ModelView,
    pose: dict[str, float],
    mesh_tolerance: float,
) -> Image.Image:
    _validate_size(view.width, view.height)
    meshes = _world_meshes(model, pose, mesh_tolerance, view)
    vertices = np.concatenate([item.mesh.vertices for item in meshes])
    return _render_frames(model, view, [pose], meshes, vertices[None])[0]


def _render_frames(
    model: RigidBodyAssembly,
    view: ModelView,
    poses: list[dict[str, float]],
    meshes: list[_RenderMesh],
    frames: np.ndarray,
) -> list[Image.Image]:
    """Fit one camera to the whole motion, keeping each frame's positions for shading."""
    fit = frames.reshape(-1, 3)
    low, high = fit.min(axis=0), fit.max(axis=0)
    center = (low + high) * 0.5
    radius = max(float(np.linalg.norm(high - low)), 1e-6)
    forward, right, camera_up = _camera_basis(view.direction, view.up)
    projected = _project_points(
        fit,
        center,
        right,
        camera_up,
        forward,
        projection=view.projection,
        perspective_radius=radius,
    )
    scale, offset = _fit_projection(projected[:, :2], view.width, view.height)
    projected[:, 0] = projected[:, 0] * scale + offset[0]
    projected[:, 1] = -projected[:, 1] * scale + offset[1]
    images = []
    shaded = _shaded_frames(view, meshes, frames, projected.reshape(frames.shape))
    for pose, vertices, image in zip(poses, frames, shaded, strict=True):
        draw = ImageDraw.Draw(image)
        if view.show_bounds:
            corners = _bounds_corners(vertices.min(axis=0), vertices.max(axis=0))
            box = _project_points(
                corners, center, right, camera_up, forward, projection=view.projection
            )
            box[:, 0] = box[:, 0] * scale + offset[0]
            box[:, 1] = -box[:, 1] * scale + offset[1]
            _draw_bounds(draw, box)
        if view.show_joints:
            _draw_joints(
                draw,
                model,
                pose,
                center,
                right,
                camera_up,
                forward,
                view.projection,
                scale,
                offset,
                radius,
            )
        _draw_overlays(draw, view, center, right, camera_up, forward, scale, offset, radius)
        images.append(image)
    return images


def _shaded_frames(
    view: ModelView,
    meshes: list[_RenderMesh],
    frames: np.ndarray,
    screens: np.ndarray,
) -> Iterator[Image.Image]:
    """Draw stationary meshes once, only up to the first moving mesh to preserve depth ties."""
    first = offset = 0
    if len(frames) > 1:
        for item in meshes:
            end = offset + len(item.mesh.vertices)
            if not np.all(frames[1:, offset:end] == frames[0, offset:end]):
                break
            if not np.all(screens[1:, offset:end] == screens[0, offset:end]):
                break
            first += 1
            offset = end

    base = np.empty((view.height, view.width, 3), dtype=np.uint8)
    base[:] = view.background
    depth = np.full((view.height, view.width), np.inf, dtype=np.float64)
    if first:
        _shade(view, meshes[:first], frames[0], screens[0], base, depth)
    for i, (vertices, screen) in enumerate(zip(frames, screens, strict=True)):
        last = i + 1 == len(frames)
        pixels = base if last else base.copy()
        z = depth if last else depth.copy()
        _shade(view, meshes[first:], vertices[offset:], screen[offset:], pixels, z)
        yield Image.fromarray(pixels, mode="RGB")


def _shade(
    view: ModelView,
    meshes: list[_RenderMesh],
    vertices: np.ndarray,
    projected: np.ndarray,
    image_array: np.ndarray,
    depth_buffer: np.ndarray,
) -> None:
    vertex_offset = 0
    light = _normalize((0.4, -0.5, 1.0), "light")
    for item in meshes:
        count = len(item.mesh.vertices)
        mesh_vertices = vertices[vertex_offset : vertex_offset + count]
        screen = projected[vertex_offset : vertex_offset + count]
        vertex_offset += count
        _raster_mesh(
            image_array,
            depth_buffer,
            screen,
            mesh_vertices,
            light,
            item,
            view.projection == "perspective",
        )


def _render_section(
    model: RigidBodyAssembly,
    view: SectionView,
    pose: dict[str, float],
    mesh_tolerance: float,
) -> Image.Image:
    _validate_size(view.width, view.height)
    normal = _normalize(view.plane_normal, "plane_normal")
    origin = np.asarray(view.plane_origin, dtype=np.float64)
    if view.horizontal is None:
        reference = np.asarray((0.0, 0.0, 1.0))
        if abs(float(reference @ normal)) > 0.9:
            reference = np.asarray((1.0, 0.0, 0.0))
        horizontal = _normalize(np.cross(reference, normal), "horizontal")
    else:
        horizontal = _normalize(view.horizontal, "horizontal")
    vertical = (
        _normalize(np.cross(normal, horizontal), "vertical")
        if view.vertical is None
        else _normalize(view.vertical, "vertical")
    )
    if abs(float(horizontal @ normal)) > 1e-6 or abs(float(vertical @ normal)) > 1e-6:
        raise ValidationError("section horizontal and vertical axes must lie in the plane")

    meshes = _world_meshes(model, pose, mesh_tolerance, view)
    projected_segments: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    for item in meshes:
        segments = trimesh.intersections.mesh_plane(
            item.mesh,
            plane_normal=normal,
            plane_origin=origin,
        )
        for segment in np.asarray(segments):
            relative = segment - origin
            points = np.column_stack((relative @ horizontal, relative @ vertical))
            projected_segments.append((points, item.color))

    image = Image.new("RGB", (view.width, view.height), view.background)
    draw = ImageDraw.Draw(image)
    if not projected_segments:
        draw.text((20, 20), "No geometry crosses this section plane.", fill=(70, 70, 70))
        return image
    points = np.concatenate([segment for segment, _color in projected_segments], axis=0)
    scale, offset = _fit_projection(points, view.width, view.height)
    for segment, color in projected_segments:
        screen = [
            (float(point[0] * scale + offset[0]), float(-point[1] * scale + offset[1]))
            for point in segment
        ]
        draw.line(screen, fill=color, width=max(1, int(view.line_width)))
    if view.show_axes:
        center = (offset[0], offset[1])
        draw.line((20, center[1], view.width - 20, center[1]), fill=(145, 145, 145), width=1)
        draw.line((center[0], 20, center[0], view.height - 20), fill=(145, 145, 145), width=1)
    return image


def _render_motion_strip(
    model: RigidBodyAssembly,
    view: MotionStripView,
    base_pose: dict[str, float],
    mesh_tolerance: float,
) -> Image.Image:
    joint = model.get_joint(view.articulation)
    if not joint.dofs:
        raise ValidationError(
            f"motion strip joint {joint.name!r} is fixed; it has no motion to sweep"
        )
    if view.dof is not None:
        swept = joint.get_dof(view.dof)
    else:
        rotational = [dof for dof in joint.dofs if cast(JointAxis, dof.axis).is_rotational]
        swept = rotational[0] if rotational else joint.dofs[0]
    # Pose by the swept DOF's qualified id: a bare joint name resolves only
    # for single-DOF joints, and this one may carry several.
    dof_id = joint.dof_id(swept)
    positions = list(view.positions)
    if not positions:
        if swept.limits is not None:
            low, high = swept.limits
        else:
            low, high = 0.0, math.pi
        count = max(2, int(view.samples))
        positions = [
            min(max(low + (high - low) * index / (count - 1), low), high) for index in range(count)
        ]
    _validate_size(view.view.width, view.view.height)
    kernel = MeshCollisionKernel(model, mesh_tolerance=mesh_tolerance)
    local = _local_meshes(kernel, view.view)
    poses = [{**base_pose, dof_id: float(value)} for value in positions]
    vertices = np.empty((len(poses), sum(len(item.mesh.vertices) for item in local), 3))
    for frame_vertices, pose in zip(vertices, poses, strict=True):
        transforms = kernel.world_transforms(pose)
        offset = 0
        for item in local:
            points = trimesh.transform_points(item.mesh.vertices, transforms[item.part])
            frame_vertices[offset : offset + len(points)] = points
            offset += len(points)
    frames = _render_frames(model, view.view, poses, local, vertices)
    for value, frame in zip(positions, frames, strict=True):
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, frame.width, 25), fill=(255, 255, 255))
        draw.text((8, 6), f"{dof_id} = {value:.4g}", fill=(25, 25, 25))
    width = sum(frame.width for frame in frames) + view.gap * (len(frames) - 1)
    height = max(frame.height for frame in frames)
    strip = Image.new("RGB", (width, height), view.background)
    x = 0
    for frame in frames:
        strip.paste(frame, (x, 0))
        x += frame.width + view.gap
    return strip


def _world_meshes(
    model: RigidBodyAssembly,
    pose: dict[str, float],
    mesh_tolerance: float,
    view: ModelView | SectionView,
) -> list[_RenderMesh]:
    kernel = MeshCollisionKernel(model, mesh_tolerance=mesh_tolerance)
    transforms = kernel.world_transforms(pose)
    meshes = _local_meshes(kernel, view)
    for item in meshes:
        item.mesh.apply_transform(transforms[item.part])
    return meshes


def _local_meshes(kernel: MeshCollisionKernel, view: ModelView | SectionView) -> list[_RenderMesh]:
    bodies = kernel.resolved.rigid_bodies
    selected = set(view.selected_parts)
    selected_shape_set = set(view.selected_shapes)
    known = {(part.name, name) for part in bodies for name in part.shapes}
    unknown = sorted(selected - {part.name for part in bodies}) + [
        pair for pair in view.selected_shapes if pair not in known
    ]
    if unknown:
        # A misspelled name would otherwise just render less, and look like a model defect.
        raise ValidationError(
            f"visual selection names geometry this model does not have: {unknown!r}. "
            "selected_parts takes rigid body names and selected_shapes takes "
            f"(rigid body, shape) pairs; this model has {sorted(known)[:12]!r}"
        )
    rendered: list[_RenderMesh] = []
    for part in bodies:
        if selected and part.name not in selected:
            continue
        for shape in part._iter_shapes():
            if selected_shape_set and (part.name, shape.name) not in selected_shape_set:
                continue
            mesh = geometry_to_trimesh(shape.geometry, kernel.mesh_tolerance)
            appearance = shape.look
            texture = None
            if view.color_by == "material" and appearance is not None:
                if isinstance(view, ModelView) and shape.textures:
                    texture = bake_texture(mesh, shape.textures, appearance.color)
                color = cast(
                    tuple[int, int, int],
                    tuple(round(value * 255) for value in appearance.color[:3]),
                )
            elif view.color_by == "shape":
                color = _stable_color(f"{part.name}/{shape.name}")
            else:
                color = _stable_color(part.name)
            rendered.append(_RenderMesh(part.name, shape.name, mesh, color, texture))
    if not rendered:
        raise ValidationError("visual selection did not match any geometry")
    return rendered


def _project_points(
    points: np.ndarray,
    center: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    *,
    projection: Projection,
    perspective_radius: float | None = None,
) -> np.ndarray:
    relative = np.asarray(points, dtype=np.float64) - center
    x = relative @ right
    y = relative @ up
    forward_distance = relative @ forward
    if projection == "orthographic":
        return np.column_stack((x, y, -forward_distance))
    if projection != "perspective":
        raise ValidationError("projection must be orthographic or perspective")
    radius = (
        max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-6)
        if perspective_radius is None
        else perspective_radius
    )
    camera_distance = radius * 2.8
    depth = np.maximum(camera_distance - forward_distance, radius * 0.05)
    focal = camera_distance
    return np.column_stack((x * focal / depth, y * focal / depth, depth))


_FACE_BATCH = 8192
_INSIDE_EPSILON = 1e-9


def _pixel_bounds(coords: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Half-open range of pixel centers that can pass the barycentric test."""
    a, b, c = coords.T
    low = np.minimum(np.minimum(a, b), c)
    high = np.maximum(np.maximum(a, b), c)
    padding = 2 * _INSIDE_EPSILON * np.maximum(1, high - low)
    lower = np.ceil(low - 0.5 - padding).astype(int).clip(0, size)
    upper = (np.floor(high - 0.5 + padding).astype(int) + 1).clip(0, size)
    return lower, upper


def _lighting(triangles: np.ndarray, light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-14
    normals = normals[valid] / lengths[valid, None]
    return valid, 0.42 + 0.58 * np.abs(normals @ light)


def _raster_mesh(
    image: np.ndarray,
    depth_buffer: np.ndarray,
    screen: np.ndarray,
    vertices: np.ndarray,
    light: np.ndarray,
    item: _RenderMesh,
    perspective: bool,
) -> None:
    height, width = depth_buffer.shape
    faces = np.asarray(item.mesh.faces)
    for start in range(0, len(faces), _FACE_BATCH):
        batch = faces[start : start + _FACE_BATCH]
        left, right = _pixel_bounds(screen[:, 0][batch], width)
        top, bottom = _pixel_bounds(screen[:, 1][batch], height)
        area = (right - left) * (bottom - top)
        indices = np.flatnonzero(area)
        if not len(indices):
            continue
        valid, shades = _lighting(vertices[batch[indices]], light)
        indices = indices[valid]
        group = screen[batch[indices]]
        lower = np.column_stack((left[indices], top[indices]))
        upper = np.column_stack((right[indices], bottom[indices]))
        colors = np.clip(shades[:, None] * item.color, 0, 255).astype(np.uint8)
        # A few long diagonals must not send a batch of tiny faces through scalar draws.
        if item.texture is not None or np.median(area) > 512:
            for i, index in enumerate(indices):
                _raster_triangle(
                    image,
                    depth_buffer,
                    group[i],
                    lower[i],
                    upper[i],
                    colors[i],
                    item.texture,
                    start + int(index),
                    shades[i],
                    perspective,
                )
            continue
        for y, x, samples in _face_pixels(group[:, :, :2], lower, upper):
            inside, depth, _ = _coverage(group.transpose(1, 2, 0), x, y, perspective, samples)
            _paint_closest(image, depth_buffer, y * width + x, samples, colors, inside, depth)


def _face_pixels(
    xy: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> Iterator[tuple[np.ndarray, ...]]:
    """Narrow the candidate rows of long diagonal faces before the exact coverage test."""
    widths, heights = (upper - lower).T
    rows = np.where(widths > 0, heights, 0)
    if widths @ heights < max(4096, 5 * rows.sum()):
        yield from pixel_batches(lower, upper)
        return

    # x - slope*y is bounded by its extrema at the vertices. Use the tallest edge.
    x, y = xy.transpose(2, 0, 1)
    i = np.arange(len(xy))
    a, b = y.argmin(axis=1), y.argmax(axis=1)
    slope = (x[i, b] - x[i, a]) / np.maximum(1, y[i, b] - y[i, a])
    intercepts = x - slope[:, None] * y
    left, right = intercepts.min(axis=1), intercepts.max(axis=1)
    padding = 1 + 2 * _INSIDE_EPSILON * (right - left)
    for faces, offsets in pixel_runs(rows):
        py = lower[faces, 1] + offsets
        shift = slope[faces] * (py + 0.5) - 0.5
        begin = np.ceil(shift + left[faces] - padding[faces]).astype(int)
        end = np.floor(shift + right[faces] + padding[faces]).astype(int) + 1
        begin = np.maximum(begin, lower[faces, 0])
        end = np.minimum(end, upper[faces, 0])
        for line, col in pixel_runs(np.maximum(0, end - begin)):
            yield py[line], begin[line] + col, faces[line]


def _coverage(
    triangle: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    perspective: bool,
    faces: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Test pixel centers on a single triangle grid or on a batch of triangle samples."""
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = triangle
    # Compute barycentric coefficients per face before gathering samples for each pixel.
    ux, uy = by - cy, cx - bx
    vx, vy = cy - ay, ax - cx
    denominator = ux * vy + uy * (ay - cy)
    good = np.abs(denominator) > 1e-12
    denominator = np.where(good, denominator, 1)
    if faces is not None:
        good, denominator = good[faces], denominator[faces]
        cx, cy = cx[faces], cy[faces]
        ux, uy, vx, vy = ux[faces], uy[faces], vx[faces], vy[faces]
        az, bz, cz = az[faces], bz[faces], cz[faces]
    dx, dy = x + 0.5 - cx, y + 0.5 - cy
    wa = (ux * dx + uy * dy) / denominator
    wb = (vx * dx + vy * dy) / denominator
    wc = 1.0 - wa - wb
    inside = good & (wa >= -_INSIDE_EPSILON) & (wb >= -_INSIDE_EPSILON) & (wc >= -_INSIDE_EPSILON)
    if perspective:
        inverse_depth = wa / az + wb / bz + wc / cz
        depth = 1.0 / np.where(inside, inverse_depth, 1.0)
    else:
        depth = wa * az + wb * bz + wc * cz
    return inside, depth, (wa, wb, wc)


def _paint_closest(
    image: np.ndarray,
    depth_buffer: np.ndarray,
    pixels: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    inside: np.ndarray,
    depth: np.ndarray,
) -> None:
    z = depth_buffer.reshape(-1)
    closer = inside & (depth < z[pixels])
    if not closer.any():
        return
    np.minimum.at(z, pixels[closer], depth[closer])
    # On equal depth, keep the first face in the original draw order.
    winners = np.flatnonzero(closer & (depth == z[pixels]))
    targets, first = np.unique(pixels[winners], return_index=True)
    image.reshape(-1, 3)[targets] = colors[faces[winners[first]]]


def _raster_triangle(
    image: np.ndarray,
    depth_buffer: np.ndarray,
    triangle: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    color: np.ndarray,
    texture: BakedTexture | None,
    index: int,
    shade: float,
    perspective: bool,
) -> None:
    x0, y0 = lower
    x1, y1 = upper
    yy, xx = np.ogrid[y0:y1, x0:x1]
    inside, depth, weights = _coverage(triangle, xx, yy, perspective)
    current = depth_buffer[y0:y1, x0:x1]
    update = inside & (depth < current)
    current[update] = depth[update]
    region = image[y0:y1, x0:x1]
    if texture is None:
        region[update] = color
    elif update.any():
        barycentric = np.column_stack([w[update] for w in weights])
        if perspective:
            barycentric *= depth[update, None] / triangle[:, 2]
        u, v = (barycentric @ texture.uv[index]).T
        h, w = texture.pixels.shape[:2]
        row = np.clip(((1 - v) * h).astype(int), 0, h - 1)
        col = np.clip((u * w).astype(int), 0, w - 1)
        region[update] = texture.pixels[row, col] * shade


def _fit_projection(
    points: np.ndarray,
    width: int,
    height: int,
    *,
    margin: float = 0.08,
) -> tuple[float, tuple[float, float]]:
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    span = np.maximum(maximum - minimum, 1e-9)
    usable_width = width * (1.0 - margin * 2.0)
    usable_height = height * (1.0 - margin * 2.0)
    scale = min(usable_width / span[0], usable_height / span[1])
    center = (minimum + maximum) * 0.5
    return float(scale), (width * 0.5 - center[0] * scale, height * 0.5 + center[1] * scale)


def _camera_basis(direction: Vec3, up: Vec3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = _normalize(direction, "direction")
    up_vector = _normalize(up, "up")
    right = np.cross(up_vector, forward)
    if np.linalg.norm(right) <= 1e-9:
        raise ValidationError("view direction and up must not be parallel")
    right /= np.linalg.norm(right)
    camera_up = np.cross(forward, right)
    return forward, right, camera_up


def _draw_bounds(draw: ImageDraw.ImageDraw, corners: np.ndarray) -> None:
    edges = (
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 3),
        (2, 6),
        (3, 7),
        (4, 5),
        (4, 6),
        (5, 7),
        (6, 7),
    )
    for start, end in edges:
        draw.line(
            (
                float(corners[start, 0]),
                float(corners[start, 1]),
                float(corners[end, 0]),
                float(corners[end, 1]),
            ),
            fill=(45, 45, 45),
            width=1,
        )


def _draw_joints(
    draw: ImageDraw.ImageDraw,
    model: RigidBodyAssembly,
    pose: dict[str, float],
    center: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    projection: Projection,
    scale: float,
    offset: tuple[float, float],
    perspective_radius: float,
) -> None:
    transforms = MeshCollisionKernel(model, mesh_tolerance=DEFAULT_MESH_TOLERANCE).world_transforms(
        pose
    )
    for item in model.resolve().joints:
        joint = item.joint
        if joint.body0 is WORLD:
            continue
        parent = transforms.get(cast(RigidBody, joint.body0).name)
        if parent is None:
            continue
        rotational = [dof for dof in joint.dofs if cast(JointAxis, dof.axis).is_rotational]
        if not rotational:
            continue
        frame = parent @ _frame_matrix(joint.frame0)
        point = frame[:3, 3]
        unit = [0.0, 0.0, 0.0]
        unit[cast(JointAxis, rotational[0].axis).component] = 1.0
        axis = frame[:3, :3] @ np.asarray(unit, dtype=np.float64)
        length = max(0.02, 16.0 / max(scale, 1e-9))
        world = np.asarray([point - axis * length, point + axis * length])
        screen = _project_points(
            world,
            center,
            right,
            up,
            forward,
            projection=projection,
            perspective_radius=perspective_radius,
        )
        screen[:, 0] = screen[:, 0] * scale + offset[0]
        screen[:, 1] = -screen[:, 1] * scale + offset[1]
        draw.line(tuple(screen[:, :2].reshape(-1)), fill=(210, 45, 45), width=3)
        x, y = float(screen[:, 0].mean()), float(screen[:, 1].mean())
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(210, 45, 45))


def _draw_overlays(
    draw: ImageDraw.ImageDraw,
    view: ModelView,
    center: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    scale: float,
    offset: tuple[float, float],
    perspective_radius: float,
) -> None:
    for line in view.lines:
        world = np.asarray((line.start, line.end), dtype=np.float64)
        screen = _project_points(
            world,
            center,
            right,
            up,
            forward,
            projection=view.projection,
            perspective_radius=perspective_radius,
        )
        screen[:, 0] = screen[:, 0] * scale + offset[0]
        screen[:, 1] = -screen[:, 1] * scale + offset[1]
        draw.line(
            tuple(screen[:, :2].reshape(-1)),
            fill=line.color,
            width=max(1, int(line.width)),
        )
        if line.label:
            draw.text(
                (float(screen[1, 0]) + 4, float(screen[1, 1]) + 4),
                line.label,
                fill=line.color,
            )
    for point in view.points:
        world = np.asarray((point.position,), dtype=np.float64)
        screen = _project_points(
            world,
            center,
            right,
            up,
            forward,
            projection=view.projection,
            perspective_radius=perspective_radius,
        )[0]
        x = float(screen[0] * scale + offset[0])
        y = float(-screen[1] * scale + offset[1])
        radius = max(1, int(point.radius))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=point.color)
        if point.label:
            draw.text((x + radius + 3, y - radius), point.label, fill=point.color)


def _draw_reticle(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    reticle: Reticle,
) -> None:
    x, y = reticle.point.pixel(width, height)
    radius = max(7, round(min(width, height) * 0.012))
    line = max(2, round(radius / 5))
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius), outline=reticle.color, width=line
    )
    draw.line((x - radius * 1.5, y, x - radius * 0.45, y), fill=reticle.color, width=line)
    draw.line((x + radius * 0.45, y, x + radius * 1.5, y), fill=reticle.color, width=line)
    draw.line((x, y - radius * 1.5, x, y - radius * 0.45), fill=reticle.color, width=line)
    draw.line((x, y + radius * 0.45, x, y + radius * 1.5), fill=reticle.color, width=line)
    if reticle.label:
        box = draw.textbbox((0, 0), reticle.label)
        text_width = box[2] - box[0]
        text_height = box[3] - box[1]
        text_x = min(max(2.0, x + radius + 5), max(2.0, width - text_width - 8.0))
        text_y = min(max(2.0, y + radius + 3), max(2.0, height - text_height - 8.0))
        draw.rectangle(
            (text_x - 3, text_y - 3, text_x + text_width + 3, text_y + text_height + 3),
            fill=(255, 255, 255),
            outline=reticle.color,
            width=1,
        )
        draw.text((text_x, text_y), reticle.label, fill=(20, 20, 20))


def _bounds_corners(minimum: np.ndarray, maximum: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            (x, y, z)
            for x in (minimum[0], maximum[0])
            for y in (minimum[1], maximum[1])
            for z in (minimum[2], maximum[2])
        ],
        dtype=np.float64,
    )


def _stable_color(name: str) -> tuple[int, int, int]:
    digest = hashlib.sha1(name.encode("utf-8")).digest()
    return cast(tuple[int, int, int], tuple(75 + int(value) % 145 for value in digest[:3]))


def _normalize(value: Vec3 | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} must contain 3 finite values")
    length = float(np.linalg.norm(array))
    if length <= 0.0:
        raise ValidationError(f"{name} must be non-zero")
    return array / length


def _validate_size(width: int, height: int) -> None:
    if not 64 <= int(width) <= 4096 or not 64 <= int(height) <= 4096:
        raise ValidationError("visual width and height must be between 64 and 4096 pixels")


__all__ = [
    "ImagePoint",
    "LineOverlay",
    "MeridionalSectionView",
    "ModelView",
    "MotionStripView",
    "PointOverlay",
    "Reticle",
    "SectionView",
    "VisualSpec",
    "annotate_image",
    "render_view",
]
