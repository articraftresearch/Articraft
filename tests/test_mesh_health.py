from __future__ import annotations

import numpy as np
import pytest
import trimesh
from build123d import Box, Vector, fillet

from articraft.sdk import (
    BoxGeometry,
    Material,
    MeshGeometry,
    MeshHealthIssue,
    analyze_mesh_health,
)
from articraft.sdk._mesh.core import geometry_to_trimesh
from articraft.sdk.errors import ValidationError
from articraft.sdk.mass import resolve_mass
from articraft.sdk.mesh import boolean_difference


def test_analyze_mesh_health_accepts_a_clean_solid() -> None:
    report = analyze_mesh_health(BoxGeometry((1.0, 1.0, 1.0)))

    assert report.healthy
    assert report.watertight
    assert report.winding_consistent
    assert report.component_count == 1
    assert report.signed_volume > 0.0


def test_analyze_mesh_health_finds_an_open_boundary() -> None:
    box = BoxGeometry((1.0, 1.0, 1.0)).to_trimesh()
    open_box = MeshGeometry.from_trimesh(
        trimesh.Trimesh(
            vertices=box.vertices,
            faces=box.faces[:-1],
            process=False,
        )
    )

    report = analyze_mesh_health(open_box)

    assert not report.healthy
    assert not report.watertight
    assert MeshHealthIssue.BOUNDARY_EDGES in report.issues


def test_analyze_mesh_health_finds_bad_faces_and_unused_vertices() -> None:
    geometry = MeshGeometry(
        vertices=[
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0),
            (2.0, 2.0, 2.0),
        ],
        faces=[
            (0, 1, 2),
            (3, 1, 2),
            (0, 3, 1),
        ],
    )

    report = analyze_mesh_health(geometry)

    assert MeshHealthIssue.DUPLICATE_VERTICES in report.issues
    assert MeshHealthIssue.DUPLICATE_FACES in report.issues
    assert MeshHealthIssue.DEGENERATE_FACES in report.issues
    assert MeshHealthIssue.UNUSED_VERTICES in report.issues


def test_analyze_mesh_health_finds_a_severe_sliver() -> None:
    geometry = MeshGeometry(
        vertices=[
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.5, 1e-8, 0.0),
        ],
        faces=[(0, 1, 2)],
    )

    report = analyze_mesh_health(geometry)

    assert MeshHealthIssue.SLIVER_FACES in report.issues


def test_analyze_mesh_health_counts_disconnected_components_without_trimesh_split() -> None:
    first = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    second = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    second.apply_translation((2.0, 0.0, 0.0))
    geometry = MeshGeometry.from_trimesh(trimesh.util.concatenate([first, second]))

    report = analyze_mesh_health(geometry)

    assert report.component_count == 2
    finding = next(
        finding
        for finding in report.findings
        if finding.issue is MeshHealthIssue.MULTIPLE_COMPONENTS
    )
    assert finding.count == 2
    assert finding.bounds is not None


def test_analyze_mesh_health_accepts_a_closed_inner_cavity() -> None:
    shell = boolean_difference(
        BoxGeometry((1.0, 1.0, 1.0)),
        BoxGeometry((0.8, 0.8, 0.8)),
    )

    report = analyze_mesh_health(shell)

    assert report.healthy
    assert report.component_count == 2
    assert report.signed_volume > 0.0


def test_analyze_mesh_health_rejects_a_detached_inward_solid() -> None:
    outer = BoxGeometry((1.0, 1.0, 1.0))
    detached = BoxGeometry((0.2, 0.2, 0.2)).translate(2.0, 0.0, 0.0)
    detached.faces = [(first, third, second) for first, second, third in detached.faces]
    outer.merge(detached)

    report = analyze_mesh_health(outer)

    assert not report.healthy
    finding = next(
        finding
        for finding in report.findings
        if finding.issue is MeshHealthIssue.INWARD_ORIENTATION
    )
    assert finding.count == 1
    assert finding.bounds is not None


def test_analyze_mesh_health_finds_inconsistent_winding() -> None:
    box = BoxGeometry((1.0, 1.0, 1.0)).to_trimesh()
    faces = box.faces.copy()
    faces[0] = faces[0][::-1]
    geometry = MeshGeometry.from_trimesh(
        trimesh.Trimesh(vertices=box.vertices, faces=faces, process=False)
    )

    report = analyze_mesh_health(geometry)

    assert not report.winding_consistent
    assert MeshHealthIssue.INCONSISTENT_WINDING in report.issues


def test_cad_fillet_poles_preserve_a_closed_solid_and_its_material_mass() -> None:
    bar = Box(0.018, 0.164, 0.545)
    rounded = fillet(bar.edges(), 0.008)
    mesh = geometry_to_trimesh(rounded, 0.001)
    assert analyze_mesh_health(rounded).healthy
    assert mesh.is_volume
    np.testing.assert_allclose(mesh.extents, (0.018, 0.164, 0.545), atol=1e-8)
    mass = resolve_mass(None, [(mesh, Material.STEEL)], part_name="rail")
    assert mass.mass == pytest.approx(rounded.volume * Material.STEEL.density, rel=0.001)


def test_collapsed_triangle_in_an_authored_mesh_remains_an_error() -> None:
    mesh = MeshGeometry(
        vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0)],
        faces=[(0, 1, 2), (0, 3, 1)],
    )
    converted = geometry_to_trimesh(mesh, 0.001)
    assert MeshHealthIssue.DEGENERATE_FACES in analyze_mesh_health(converted).issues


def test_cad_cleanup_keeps_near_coincident_corners_and_rejects_an_empty_solid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shape = Box(1, 1, 1)
    points = [Vector(0, 0, 0), Vector(1, 0, 0), Vector(0, 1e-11, 0)]
    monkeypatch.setattr(shape, "tessellate", lambda _: (points, [(0, 1, 2)]))
    assert MeshHealthIssue.DEGENERATE_FACES in analyze_mesh_health(shape).issues
    points[2] = points[0]
    with pytest.raises(ValidationError, match="empty mesh"):
        geometry_to_trimesh(shape, 0.001)


def test_shared_edge_connects_every_incident_face_but_a_shared_vertex_does_not() -> None:
    geometry = MeshGeometry(
        vertices=[
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (0, -1, 0),
            (-1, 0, 0),
            (0, 0, -1),
        ],
        faces=[(0, 1, 2), (0, 5, 6), (3, 0, 1), (0, 4, 1)],
    )
    report = analyze_mesh_health(geometry)
    assert report.component_count == 2
    counts = {finding.issue: finding.count for finding in report.findings}
    assert counts[MeshHealthIssue.NONMANIFOLD_EDGES] == 1
    assert counts[MeshHealthIssue.BOUNDARY_EDGES] == 9
