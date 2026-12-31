"""Public SDK for authoring and testing articulated objects.

Everything here is imported from the package root, and mesh recipes also from
``articraft.sdk.mesh``. The modules below are how the source is organised,
not extra import paths.

Six threads run through this package:

- **structure** -- what the object is and how it moves. ``bodies`` holds
  ``RigidBody``; ``assembly`` holds ``RigidBodyAssembly``, its ``Joint``s and
  the ``Articulation``s that name the trees a simulator solves.
- **geometry** -- how shapes are made. ``mesh`` is the public face; ``_mesh``
  is the engine behind it. Geometry is undifferentiated: a boolean or a weld
  does not know whether the result is heavy or shiny.
- **physics and appearance** -- what a shape is made of. Both live on one
  ``Material`` in ``materials``, deliberately: density, friction and
  restitution alongside colour, metallic and roughness. ``mass`` measures a
  part from those densities and lets you override the result; ``ambientcg``
  fetches texture sets.
- **verify** -- checking the result. ``testing`` provides ``TestContext``,
  which the authored ``run_tests()`` uses.
- **inspect** -- seeing the result. ``visual`` renders views for the author to
  look at.
- **publish** -- writing the result out. ``export`` turns a model into a
  validated USDZ package plus its manifest. It is imported explicitly rather
  than re-exported here, which keeps OpenUSD out of a plain
  ``articraft.sdk`` import.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from articraft.sdk._mesh.core import (
        BoxGeometry,
        CapsuleGeometry,
        ConeGeometry,
        CylinderGeometry,
        DomeGeometry,
        ExtrudeGeometry,
        ExtrudeWithHolesGeometry,
        LatheGeometry,
        LoftGeometry,
        MeshGeometry,
        RoundedBoxGeometry,
        SphereGeometry,
        SuperellipsoidGeometry,
        TorusGeometry,
    )
    from articraft.sdk._mesh.health import (
        MeshHealthFinding,
        MeshHealthIssue,
        MeshHealthReport,
        analyze_mesh_health,
    )
    from articraft.sdk._mesh.sweeps import (
        ArcPipeGeometry,
        PipeGeometry,
        SweepGeometry,
        WirePolylineGeometry,
    )
    from articraft.sdk._overlap import CollisionQuery, ContactInfo, mesh_overlaps
    from articraft.sdk.assembly import (
        Articulation,
        Coupling,
        Joint,
        JointAxis,
        JointDOF,
        PhysicsState,
        RigidBodyAssembly,
    )
    from articraft.sdk.bodies import RigidBody
    from articraft.sdk.errors import FailureKind, LoopClosureError, SDKError, ValidationError
    from articraft.sdk.frames import WORLD, BodyFrame, JointFrame
    from articraft.sdk.look import Look
    from articraft.sdk.mass import MassProperties
    from articraft.sdk.materials import Material
    from articraft.sdk.physics import EARTH_GRAVITY, BodyState, PhysicsScene
    from articraft.sdk.testing import (
        AllowedMeshIssues,
        AllowedOverlap,
        DistanceFinding,
        GeometryMetrics,
        PoseSample,
        TestArtifact,
        TestContext,
        TestFailure,
        TestMetric,
        TestReport,
    )
    from articraft.sdk.textures import box_uv, cylindrical_uv, planar_uv, spherical_uv
    from articraft.sdk.visual import (
        ImagePoint,
        LineOverlay,
        MeridionalSectionView,
        ModelView,
        MotionStripView,
        PointOverlay,
        Reticle,
        SectionView,
        annotate_image,
        render_view,
    )

# Each name loads its own module when first used: checking placed meshes for overlap
# (`mesh_overlaps`) never loads build123d.
_HOMES = {
    "articraft.sdk._overlap": (
        "CollisionQuery",
        "ContactInfo",
        "mesh_overlaps",
    ),
    "articraft.sdk._mesh.core": (
        "BoxGeometry",
        "CapsuleGeometry",
        "ConeGeometry",
        "CylinderGeometry",
        "DomeGeometry",
        "ExtrudeGeometry",
        "ExtrudeWithHolesGeometry",
        "LatheGeometry",
        "LoftGeometry",
        "MeshGeometry",
        "RoundedBoxGeometry",
        "SphereGeometry",
        "SuperellipsoidGeometry",
        "TorusGeometry",
    ),
    "articraft.sdk._mesh.health": (
        "MeshHealthFinding",
        "MeshHealthIssue",
        "MeshHealthReport",
        "analyze_mesh_health",
    ),
    "articraft.sdk._mesh.sweeps": (
        "ArcPipeGeometry",
        "PipeGeometry",
        "SweepGeometry",
        "WirePolylineGeometry",
    ),
    "articraft.sdk.assembly": (
        "Articulation",
        "Coupling",
        "Joint",
        "JointAxis",
        "JointDOF",
        "PhysicsState",
        "RigidBodyAssembly",
    ),
    "articraft.sdk.bodies": ("RigidBody",),
    "articraft.sdk.errors": (
        "FailureKind",
        "LoopClosureError",
        "SDKError",
        "ValidationError",
    ),
    "articraft.sdk.frames": (
        "WORLD",
        "BodyFrame",
        "JointFrame",
    ),
    "articraft.sdk.look": ("Look",),
    "articraft.sdk.mass": ("MassProperties",),
    "articraft.sdk.materials": ("Material",),
    "articraft.sdk.physics": (
        "EARTH_GRAVITY",
        "BodyState",
        "PhysicsScene",
    ),
    "articraft.sdk.testing": (
        "AllowedMeshIssues",
        "AllowedOverlap",
        "DistanceFinding",
        "GeometryMetrics",
        "PoseSample",
        "TestArtifact",
        "TestContext",
        "TestFailure",
        "TestMetric",
        "TestReport",
    ),
    "articraft.sdk.textures": ("box_uv", "cylindrical_uv", "planar_uv", "spherical_uv"),
    "articraft.sdk.visual": (
        "ImagePoint",
        "LineOverlay",
        "MeridionalSectionView",
        "ModelView",
        "MotionStripView",
        "PointOverlay",
        "Reticle",
        "SectionView",
        "annotate_image",
        "render_view",
    ),
}
_HOME = {name: module for module, names in _HOMES.items() for name in names}


def __getattr__(name: str) -> Any:
    module = _HOME.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "EARTH_GRAVITY",
    "WORLD",
    "AllowedMeshIssues",
    "AllowedOverlap",
    "ArcPipeGeometry",
    "Articulation",
    "BodyFrame",
    "BodyState",
    "BoxGeometry",
    "CapsuleGeometry",
    "CollisionQuery",
    "ConeGeometry",
    "ContactInfo",
    "Coupling",
    "CylinderGeometry",
    "DistanceFinding",
    "DomeGeometry",
    "ExtrudeGeometry",
    "ExtrudeWithHolesGeometry",
    "FailureKind",
    "GeometryMetrics",
    "ImagePoint",
    "Joint",
    "JointAxis",
    "JointDOF",
    "JointFrame",
    "LatheGeometry",
    "LineOverlay",
    "LoftGeometry",
    "Look",
    "LoopClosureError",
    "MassProperties",
    "Material",
    "MeridionalSectionView",
    "MeshGeometry",
    "MeshHealthFinding",
    "MeshHealthIssue",
    "MeshHealthReport",
    "ModelView",
    "MotionStripView",
    "PhysicsScene",
    "PhysicsState",
    "PipeGeometry",
    "PointOverlay",
    "PoseSample",
    "Reticle",
    "RigidBody",
    "RigidBodyAssembly",
    "RoundedBoxGeometry",
    "SDKError",
    "SectionView",
    "SphereGeometry",
    "SuperellipsoidGeometry",
    "SweepGeometry",
    "TestArtifact",
    "TestContext",
    "TestFailure",
    "TestMetric",
    "TestReport",
    "TorusGeometry",
    "ValidationError",
    "WirePolylineGeometry",
    "analyze_mesh_health",
    "annotate_image",
    "box_uv",
    "cylindrical_uv",
    "mesh_overlaps",
    "planar_uv",
    "render_view",
    "spherical_uv",
]
