from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, product
from typing import TypeAlias

import fcl
import igl.predicates
import numpy as np
import trimesh

from articraft.sdk import bodies
from articraft.sdk._mesh.core import MeshGeometry, geometry_to_trimesh
from articraft.sdk._overlap import (
    Bounds,
    CollisionQuery,
    ContactInfo,
    Vec3,
    _array_to_vec3,
    _collide_entries,
    _CollisionEntry,
    _meaningful_overlaps,
    _mesh_intersection_volume,
    _mesh_to_bvh,
    _points_bounds,
    _Surface,
)
from articraft.sdk.assembly import PhysicsState, RigidBodyAssembly
from articraft.sdk.errors import ValidationError

Mat4: TypeAlias = np.ndarray
Pose: TypeAlias = Mapping[str, float] | PhysicsState
_IDENTITY = np.eye(4)


@dataclass(frozen=True)
class DistanceFinding:
    part_a: str
    part_b: str
    distance: float
    collided: bool
    shape_a: str | None = None
    shape_b: str | None = None
    nearest_a: Vec3 | None = None
    nearest_b: Vec3 | None = None
    contacts: tuple[ContactInfo, ...] = ()


@dataclass(frozen=True)
class GeometryConnectivityFinding:
    part: str
    connected: int
    total: int
    disconnected: tuple[str, ...]
    contact_tol: float


@dataclass(frozen=True)
class _LocalMesh(_Surface):
    def placed(self, transform: Mat4) -> _Surface:
        if np.array_equal(transform, _IDENTITY):
            return self
        world = self.mesh.copy()
        world.apply_transform(transform)
        return _Surface(world)

    @cached_property
    def fcl_model(self) -> object:
        return _mesh_to_bvh(self.mesh)

    def component(self, mesh: trimesh.Trimesh) -> _LocalMesh:
        # Splitting can repair holes even if there is only one component.
        if np.array_equal(mesh.faces, self.mesh.faces) and np.array_equal(
            mesh.vertices, self.mesh.vertices
        ):
            return self
        return _LocalMesh(mesh)


@dataclass(frozen=True)
class _GeometryComponent:
    name: str
    local: _LocalMesh

    @cached_property
    def obj(self) -> object:
        return fcl.CollisionObject(self.local.fcl_model, fcl.Transform())


class MeshCollisionKernel:
    def __init__(self, model: RigidBodyAssembly, *, mesh_tolerance: float) -> None:
        if mesh_tolerance <= 0.0 or not math.isfinite(mesh_tolerance):
            raise ValidationError("mesh_tolerance must be a positive finite number")
        self.model = model
        self.resolved = model.resolve()
        self.mesh_tolerance = float(mesh_tolerance)
        self._mesh_cache: dict[tuple[object, ...], _LocalMesh] = {}

    def part_world_position(self, part_name: str, pose: Pose) -> Vec3:
        transform = self.world_transforms(pose).get(part_name)
        if transform is None:
            raise ValidationError(f"unknown part: {part_name!r}")
        return _array_to_vec3(transform[:3, 3]) or (0.0, 0.0, 0.0)

    def part_world_vertices(self, part_name: str, pose: Pose) -> np.ndarray:
        entries = self._selector_entries(part_name, None, self.world_transforms(pose))
        vertices = [entry.world.mesh.vertices for entry in entries]
        if not vertices:
            raise ValidationError(f"part {part_name!r} has no geometry")
        return np.concatenate(vertices, axis=0)

    def part_world_bounds(self, part_name: str, pose: Pose) -> Bounds:
        return _points_bounds(self.part_world_vertices(part_name, pose))

    def shape_world_bounds(
        self,
        part_name: str,
        shape_name: str,
        pose: Pose,
    ) -> Bounds:
        transforms = self.world_transforms(pose)
        return self._selector_entries(part_name, shape_name, transforms)[0].world.bounds

    def shape_spans(self, pose: Pose) -> list[tuple[str, str, float]]:
        """Longest world-axis span of each shape, solving the pose once."""
        spans: list[tuple[str, str, float]] = []
        for entry in self._all_entries(pose):
            low, high = entry.world.bounds
            span = max(high[i] - low[i] for i in range(3))
            spans.append((entry.part_name, entry.shape_name, span))
        return spans

    def world_transforms(self, pose: Pose) -> dict[str, Mat4]:
        """Where every body sits, for a pose keyed by joint or by DOF."""

        if isinstance(pose, PhysicsState):
            return self.resolved.world_transforms(pose)
        state = self.resolved.forward_kinematics(self._dof_positions(pose))
        return self.resolved.world_transforms(state)

    def _dof_positions(self, pose: Mapping[str, float]) -> dict[str, float]:
        """Accept ``{"hinge": 0.5}`` as well as ``{"hinge.rotZ": 0.5}``.

        A joint with one degree of freedom is named unambiguously by the joint
        alone, which is how every pose was written before joints could carry
        six. The qualified form is only needed where it genuinely is.
        """

        single = {
            item.joint.name: item.joint.dof_id(item.joint.dofs[0])
            for item in self.resolved.joints
            if len(item.joint.dofs) == 1
        }
        return {single.get(key, key): float(value) for key, value in pose.items()}

    def collision_between(
        self,
        part_a: str,
        part_b: str,
        pose: Pose,
        *,
        shape_a: str | None = None,
        shape_b: str | None = None,
        max_contacts: int = 16,
    ) -> CollisionQuery:
        pairs = self._entry_pairs(part_a, part_b, shape_a, shape_b, pose)
        collisions = [
            result
            for entry_a, entry_b in pairs
            if _gap_bound(entry_a.world.bounds, entry_b.world.bounds) <= 0.0
            if (result := _collide_entries(entry_a, entry_b, max_contacts=max_contacts)).collided
        ]
        if collisions:
            return max(collisions, key=_collision_rank)
        return CollisionQuery(
            part_a=part_a,
            part_b=part_b,
            shape_a=shape_a,
            shape_b=shape_b,
            collided=False,
        )

    def distance_between(
        self,
        part_a: str,
        part_b: str,
        pose: Pose,
        *,
        shape_a: str | None = None,
        shape_b: str | None = None,
        max_contacts: int = 16,
    ) -> DistanceFinding:
        pairs = self._entry_pairs(part_a, part_b, shape_a, shape_b, pose)
        nearest = _nearest(pairs, max_contacts)
        if nearest is None:
            raise ValidationError("geometry selectors must identify two different shapes")
        return nearest

    def pair_distances(
        self,
        pose: Pose,
        *,
        max_contacts: int = 16,
    ) -> list[DistanceFinding]:
        parts = [body.name for body in self.resolved.rigid_bodies]
        by_part: dict[str, list[_CollisionEntry]] = {part: [] for part in parts}
        for entry in self._all_entries(pose):
            by_part[entry.part_name].append(entry)

        results: list[DistanceFinding] = []
        for index, part_a in enumerate(parts):
            for part_b in parts[index + 1 :]:
                nearest = _nearest(product(by_part[part_a], by_part[part_b]), max_contacts)
                if nearest is None:
                    raise ValidationError("parts must contain geometry")
                results.append(nearest)
        return results

    def meaningful_overlaps(
        self,
        pose: Pose,
        *,
        overlap_tol: float,
        overlap_volume_tol: float,
        max_contacts: int = 16,
    ) -> list[CollisionQuery]:
        entries = list(self._all_entries(pose))
        return _meaningful_overlaps(
            entries,
            overlap_tol=overlap_tol,
            overlap_volume_tol=overlap_volume_tol,
            max_contacts=max_contacts,
        )

    def disconnected_geometry_islands(
        self,
        *,
        contact_tol: float,
    ) -> list[GeometryConnectivityFinding]:
        findings: list[GeometryConnectivityFinding] = []
        for part in self.resolved.rigid_bodies:
            components = self._geometry_components(part.name)
            if len(components) <= 1:
                continue
            islands = _Islands(components)
            largest = islands.largest(contact_tol)
            if len(largest) == len(components):
                continue

            disconnected = tuple(
                islands.nearest_gap(index)
                for index in range(len(components))
                if index not in largest
            )
            findings.append(
                GeometryConnectivityFinding(
                    part=part.name,
                    connected=len(largest),
                    total=len(components),
                    disconnected=disconnected,
                    contact_tol=contact_tol,
                )
            )
        return findings

    def _all_entries(self, pose: Pose) -> Iterable[_CollisionEntry]:
        transforms = self.world_transforms(pose)
        for part in self.resolved.rigid_bodies:
            for shape in part._iter_shapes():
                yield self._entry(part.name, shape.name, shape.geometry, transforms[part.name])

    def _selector_entries(
        self,
        part_name: str,
        shape_name: str | None,
        transforms: Mapping[str, Mat4],
    ) -> list[_CollisionEntry]:
        part = self.resolved.get_rigid_body(part_name)
        transform = transforms.get(part.name)
        if transform is None:
            raise ValidationError(f"unknown part: {part.name!r}")
        if shape_name is not None:
            shape_name = str(shape_name).strip()
            geometry = part.shape(shape_name)
            return [self._entry(part.name, shape_name, geometry, transform)]
        return [
            self._entry(part.name, shape.name, shape.geometry, transform)
            for shape in part._iter_shapes()
        ]

    def _entry_pairs(
        self,
        part_a: str,
        part_b: str,
        shape_a: str | None,
        shape_b: str | None,
        pose: Pose,
    ) -> list[tuple[_CollisionEntry, _CollisionEntry]]:
        transforms = self.world_transforms(pose)
        entries_a = self._selector_entries(part_a, shape_a, transforms)
        entries_b = self._selector_entries(part_b, shape_b, transforms)
        return [
            (entry_a, entry_b)
            for entry_a in entries_a
            for entry_b in entries_b
            if not (
                entry_a.part_name == entry_b.part_name and entry_a.shape_name == entry_b.shape_name
            )
        ]

    def _entry(
        self,
        part_name: str,
        shape_name: str,
        geometry: bodies.Geometry,
        transform: Mat4,
    ) -> _CollisionEntry:
        local_mesh = self._local_mesh(geometry)
        return _CollisionEntry(
            part_name=part_name,
            shape_name=shape_name,
            transformed=lambda: fcl.CollisionObject(
                local_mesh.fcl_model, _fcl_transform(transform)
            ),
            world=local_mesh.placed(transform),
        )

    def _local_mesh(self, geometry: bodies.Geometry) -> _LocalMesh:
        cache_key = _geometry_cache_key(geometry, self.mesh_tolerance)
        cached = self._mesh_cache.get(cache_key)
        if cached is not None:
            return cached
        mesh = geometry_to_trimesh(geometry, self.mesh_tolerance)
        cached = _LocalMesh(mesh)
        self._mesh_cache[cache_key] = cached
        return cached

    def _geometry_components(self, part_name: str) -> tuple[_GeometryComponent, ...]:
        part = self.resolved.get_rigid_body(part_name)
        components: list[_GeometryComponent] = []
        for shape in part._iter_shapes():
            local = self._local_mesh(shape.geometry)
            split = _split_mesh(local.mesh)
            for index, component in enumerate(split, start=1):
                suffix = "" if len(split) == 1 else f"#{index:03d}"
                components.append(
                    _GeometryComponent(
                        name=f"{shape.name}{suffix}",
                        local=local.component(component),
                    )
                )
        return tuple(components)


class _Islands:
    """A single part's connectivity check and its nearest-gap diagnostics."""

    def __init__(self, components: tuple[_GeometryComponent, ...]) -> None:
        self.components = components
        self._gaps: dict[tuple[int, int], float] = {}

    def _gap(self, i: int, j: int) -> float:
        if j < i:
            i, j = j, i
        if (i, j) not in self._gaps:
            self._gaps[i, j] = _component_gap(self.components[i], self.components[j])
        return self._gaps[i, j]

    def largest(self, tol: float) -> set[int]:
        """Join surface crossings first. Only test gaps between remaining groups."""
        components = self.components
        groups = np.arange(len(components))
        pending: list[tuple[int, int]] = []
        for i, j in combinations(range(len(components)), 2):
            a, b = components[i].local, components[j].local
            if groups[i] == groups[j] or _gap_bound(a.bounds, b.bounds) > tol:
                continue
            if _intersects(a.mesh, b.mesh):
                groups[groups == groups[j]] = groups[i]
            else:
                pending.append((i, j))
        for i, j in pending:
            if groups[i] != groups[j] and self._gap(i, j) <= tol:
                groups[groups == groups[j]] = groups[i]
        # On a tie, keep the island containing the first component.
        largest = np.bincount(groups)[groups].argmax()
        return set(map(int, np.flatnonzero(groups == groups[largest])))

    def nearest_gap(self, index: int) -> str:
        """Only detached components need exact diagnostics. Test nearby boxes first."""
        components = self.components
        component = components[index]
        candidates = (
            (_gap_bound(component.local.bounds, other.local.bounds), j)
            for j, other in enumerate(components)
            if j != index
        )
        best: tuple[float, int] | None = None
        for lower, j in sorted(candidates):
            if best is not None and lower > best[0]:
                break
            candidate = (self._gap(index, j), j)
            if best is None or candidate < best:
                best = candidate
        assert best is not None
        distance, nearest = best
        return f"{component.name} nearest={components[nearest].name} distance={distance:.6g}"


def _intersects(a: trimesh.Trimesh, b: trimesh.Trimesh) -> bool:
    # libigl builds the search tree on the first mesh.
    if len(a.faces) > len(b.faces):
        a, b = b, a
    hit, _, _ = igl.predicates.find_intersections(
        a.vertices, a.faces, b.vertices, b.faces, first_only=True
    )
    return hit


def _component_gap(a: _GeometryComponent, b: _GeometryComponent) -> float:
    collided, distance = _object_distance(a.obj, b.obj)
    if not collided and _meshes_have_overlapping_bounds(a.local.mesh, b.local.mesh):
        volume = _mesh_intersection_volume(a.local, b.local)
        if volume is not None and volume > 0.0:
            return 0.0
    return distance


def _nearest(
    pairs: Iterable[tuple[_CollisionEntry, _CollisionEntry]], max_contacts: int
) -> DistanceFinding | None:
    """Keep the first minimum. An axis gap bounds the separation from below."""
    best = None
    for a, b in pairs:
        if best is not None and _gap_bound(a.world.bounds, b.world.bounds) > best.distance:
            continue
        finding = _distance_entries(a, b, max_contacts=max_contacts)
        if best is None or finding.distance < best.distance:
            best = finding
    return best


def _gap_bound(a: Bounds, b: Bounds) -> float:
    # Trimesh can round a tiny rotation to identity. Its error depends on all axes.
    margin = 1e-6 * max(1.0, -min(a[0]), -min(b[0]), *a[1], *b[1])
    gap = max(max(lo_a - hi_b, lo_b - hi_a) for lo_a, hi_a, lo_b, hi_b in zip(*a, *b, strict=True))
    return gap - margin


def _distance_entries(
    entry_a: _CollisionEntry,
    entry_b: _CollisionEntry,
    *,
    max_contacts: int,
) -> DistanceFinding:
    collision = _collide_entries(entry_a, entry_b, max_contacts=max_contacts)
    if collision.collided:
        return DistanceFinding(
            part_a=entry_a.part_name,
            part_b=entry_b.part_name,
            shape_a=entry_a.shape_name,
            shape_b=entry_b.shape_name,
            distance=0.0,
            collided=True,
            contacts=collision.contacts,
        )

    request = fcl.DistanceRequest(enable_nearest_points=True)
    result = fcl.DistanceResult()
    distance = float(fcl.distance(entry_a.obj, entry_b.obj, request, result))
    nearest_points = getattr(result, "nearest_points", None)
    nearest_a = None
    nearest_b = None
    if isinstance(nearest_points, (list, tuple)) and len(nearest_points) == 2:
        nearest_a = _array_to_vec3(nearest_points[0])
        nearest_b = _array_to_vec3(nearest_points[1])
    return DistanceFinding(
        part_a=entry_a.part_name,
        part_b=entry_b.part_name,
        shape_a=entry_a.shape_name,
        shape_b=entry_b.shape_name,
        distance=distance,
        collided=False,
        nearest_a=nearest_a,
        nearest_b=nearest_b,
    )


def _object_distance(obj_a: object, obj_b: object) -> tuple[bool, float]:
    collision_result = fcl.CollisionResult()
    collided = int(fcl.collide(obj_a, obj_b, fcl.CollisionRequest(), collision_result)) > 0
    if collided:
        return True, 0.0
    distance_result = fcl.DistanceResult()
    distance = float(fcl.distance(obj_a, obj_b, fcl.DistanceRequest(), distance_result))
    return False, distance


def _meshes_have_overlapping_bounds(a: trimesh.Trimesh, b: trimesh.Trimesh) -> bool:
    overlap = np.minimum(a.bounds[1], b.bounds[1]) - np.maximum(a.bounds[0], b.bounds[0])
    return bool(np.all(overlap > 0.0))


def _geometry_cache_key(geometry: bodies.Geometry, tolerance: float) -> tuple[object, ...]:
    if isinstance(geometry, MeshGeometry):
        return ("mesh", *geometry._cache_token, tolerance)
    return ("build123d", id(geometry), hash(geometry), tolerance)


def _split_mesh(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    try:
        # Splitting a closed shell can reorder its faces and force a second collision tree.
        if mesh.is_watertight and mesh.is_winding_consistent and mesh.referenced_vertices.all():
            labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, len(mesh.faces))
            if not labels.any():
                return [mesh]
        split = list(mesh.split(only_watertight=False))
    except Exception:
        split = []
    return split or [mesh]


def _fcl_transform(matrix: Mat4) -> object:
    return fcl.Transform(
        np.ascontiguousarray(matrix[:3, :3], dtype=np.float64),
        np.ascontiguousarray(matrix[:3, 3], dtype=np.float64),
    )


def _collision_rank(query: CollisionQuery) -> tuple[float, float]:
    overlap = query.overlap_depth or (0.0, 0.0, 0.0)
    return (min(overlap), query.overlap_volume)


def _pair_key(part_a: str, part_b: str) -> tuple[str, str]:
    return (part_a, part_b) if part_a <= part_b else (part_b, part_a)
