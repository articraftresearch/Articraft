from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pxr import Usd, UsdGeom  # pyright: ignore[reportAttributeAccessIssue]

from articraft.sdk import (
    BoxGeometry,
    ImagePoint,
    JointAxis,
    JointDOF,
    JointFrame,
    LatheGeometry,
    LineOverlay,
    MeridionalSectionView,
    ModelView,
    MotionStripView,
    PointOverlay,
    Reticle,
    RigidBodyAssembly,
    SectionView,
    TestContext,
    ValidationError,
    annotate_image,
    render_view,
)
from articraft.sdk.export import export_assembly
from articraft.sdk.mesh import subdivide_mesh


def test_partial_lathe_is_capped_watertight_and_axis_aware() -> None:
    profile = [(0.2, 0.0), (0.4, 0.0), (0.4, 1.0), (0.2, 1.0)]

    meshes = [
        LatheGeometry(profile, angle=math.pi, axis=axis, cap_ends=True) for axis in ("x", "y", "z")
    ]

    assert all(mesh.is_watertight for mesh in meshes)
    assert all(mesh.to_trimesh().volume > 0.0 for mesh in meshes)
    assert meshes[0].bounds[1][0] - meshes[0].bounds[0][0] == pytest.approx(1.0)
    assert meshes[1].bounds[1][1] - meshes[1].bounds[0][1] == pytest.approx(1.0)
    assert meshes[2].bounds[1][2] - meshes[2].bounds[0][2] == pytest.approx(1.0)


def test_mesh_normal_controls_are_exported_for_every_mesh(tmp_path: Path) -> None:
    model = RigidBodyAssembly("normals")
    part = model.rigid_body("body")
    part.add(BoxGeometry((1.0, 1.0, 1.0)).use_hard_normals(), name="hard")
    part.add(
        BoxGeometry((0.5, 0.5, 0.5)).translate(1.5, 0.0, 0.0).use_smooth_normals(),
        name="smooth",
    )

    result = export_assembly(model, tmp_path)
    stage = Usd.Stage.Open(str(result.usdz))
    assert stage is not None
    meshes = [
        UsdGeom.Mesh(prim)  # pyright: ignore[reportCallIssue]
        for prim in stage.Traverse()
        if prim.IsA(UsdGeom.Mesh)
    ]

    assert len(meshes) == 2
    by_name = {str(mesh.GetPrim().GetAttribute("articraft:name").Get()): mesh for mesh in meshes}
    assert by_name["hard"].GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying
    assert by_name["smooth"].GetNormalsInterpolation() == UsdGeom.Tokens.vertex
    assert len(by_name["hard"].GetNormalsAttr().Get()) == 36
    assert len(by_name["smooth"].GetNormalsAttr().Get()) == 8
    assert result.audit.meshes_with_normals == 2


def test_geometry_metrics_cover_components_orientation_and_symmetry() -> None:
    model = RigidBodyAssembly("metrics")
    part = model.rigid_body("body")
    joined = BoxGeometry((1.0, 2.0, 3.0))
    joined.merge(BoxGeometry((0.2, 0.2, 0.2)).translate(2.0, 0.0, 0.0))
    part.add(joined, name="joined")
    ctx = TestContext(model)

    metrics = ctx.measure_geometry("body", shape="joined")

    assert metrics.triangle_count == 24
    assert metrics.component_count == 2
    assert metrics.watertight
    assert metrics.orientation == "outward"
    assert metrics.signed_volume > 6.0
    assert ctx.expect_component_count(2, "body", shape="joined")
    assert ctx.expect_positive_volume("body", shape="joined")

    symmetric = RigidBodyAssembly("symmetric")
    symmetric.rigid_body("body").add(BoxGeometry((2.0, 1.0, 1.0)), name="box")
    assert TestContext(symmetric).expect_symmetry(tolerance=1e-9)

    # The two halves mirror each other in shape but not in vertex layout: the
    # subdivided half's reflected vertices land mid-face on the coarse half,
    # far from any of its vertices. Only a point-to-surface reading sees the
    # symmetry.
    uneven = RigidBodyAssembly("uneven_tessellation")
    halves = uneven.rigid_body("body")
    halves.add(BoxGeometry((0.02, 0.02, 0.02)).translate(-0.02, 0.0, 0.0), name="coarse")
    halves.add(
        subdivide_mesh(BoxGeometry((0.02, 0.02, 0.02)), levels=2).translate(0.02, 0.0, 0.0),
        name="fine",
    )
    assert TestContext(uneven).expect_symmetry(plane_normal=(1.0, 0.0, 0.0), tolerance=1e-6)

    reversed_model = RigidBodyAssembly("reversed")
    reversed_mesh = BoxGeometry((1.0, 1.0, 1.0))
    reversed_mesh.faces = [(a, c, b) for a, b, c in reversed_mesh.faces]
    reversed_model.rigid_body("body").add(reversed_mesh, name="inside_out")
    reversed_metrics = TestContext(reversed_model).measure_geometry()
    assert reversed_metrics.orientation == "inward"
    assert reversed_metrics.signed_volume < 0.0


def test_metrics_and_artifacts_are_recorded(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    model = RigidBodyAssembly("evidence")
    model.rigid_body("body").add(BoxGeometry((1.0, 1.0, 1.0)), name="box")
    ctx = TestContext(model)
    Path("qa").mkdir()
    Path("qa/data.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

    ctx.record_metric("triangle budget", 12, unit="triangles")
    assert ctx.expect_metric("width", 1.0, minimum=0.9, maximum=1.1, unit="m")
    artifact = ctx.attach_artifact("qa/data.json", name="sample data")
    report = ctx.report()

    assert report.metrics[0].name == "triangle budget"
    assert report.metrics[1].passed is True
    assert artifact.kind == "json"
    assert report.artifacts == (artifact,)
    with pytest.raises(ValidationError):
        ctx.attach_artifact("../escape.json")
    with pytest.raises(ValidationError):
        ctx.attach_artifact("qa/missing.json")


def _slider_model() -> RigidBodyAssembly:
    model = RigidBodyAssembly("slider")
    model.rigid_body("base").add(BoxGeometry((0.5, 0.5, 0.5)), name="base")
    model.rigid_body("slider").add(BoxGeometry((0.2, 0.2, 0.2)), name="block")
    model.joint(
        "slide",
        model.get_rigid_body("base").at(JointFrame(xyz=(1.0, 0.0, 0.0))),
        model.get_rigid_body("slider").at(JointFrame()),
        dofs=(JointDOF(JointAxis.TRANS_X, limits=(0.0, 1.0)),),
    )
    return model


def test_motion_samples_track_points_and_check_clearance() -> None:
    model = _slider_model()
    ctx = TestContext(model)
    poses = ctx.sample_joint("slide", samples=3)

    points = ctx.track_point("slider", (0.0, 0.0, 0.0), poses)

    assert [point[0] for point in points] == pytest.approx([1.0, 1.5, 2.0])
    assert ctx.expect_no_collision_at_poses("base", "slider", poses)
    assert ctx.expect_distance_at_poses("base", "slider", poses, minimum=0.6)


def test_model_section_meridional_and_motion_views_render(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    model = _slider_model()
    outputs = [
        render_view(
            model,
            ModelView.three_quarter(
                width=240,
                height=180,
                points=(PointOverlay((1.0, 0.0, 0.0), label="tracked"),),
                lines=(LineOverlay((1.0, 0.0, 0.0), (2.0, 0.0, 0.0)),),
            ),
            "model.png",
        ),
        render_view(
            model,
            SectionView(width=240, height=180, plane_normal=(0.0, 1.0, 0.0)),
            "section.png",
        ),
        render_view(
            model,
            MeridionalSectionView(width=240, height=180),
            "meridional.png",
        ),
        render_view(
            model,
            MotionStripView(
                "slide",
                positions=(0.0, 0.5, 1.0),
                view=ModelView.side(width=160, height=140),
            ),
            "motion.png",
        ),
    ]

    for output in outputs:
        image = Image.open(output)
        colors = np.asarray(image).reshape((-1, 3))
        assert len(np.unique(colors, axis=0)) > 2
    model_pixels = np.asarray(Image.open("model.png"))
    assert np.any(np.all(model_pixels == np.asarray((220, 45, 45)), axis=2))
    assert Image.open("motion.png").width == 160 * 3 + 12 * 2

    ctx = TestContext(model)
    artifact = ctx.attach_artifact("motion.png", name="slider motion")
    assert artifact.path == "motion.png"
    assert Path(artifact.path).is_file()


def test_a_visual_selection_must_name_geometry_the_model_has(tmp_path: Path) -> None:
    model = RigidBodyAssembly("selection")
    body = model.rigid_body("body")
    body.add(BoxGeometry((0.1, 0.1, 0.1)), name="shell")
    body.add(BoxGeometry((0.02, 0.02, 0.2)), name="pin")

    render_view(model, ModelView(selected_shapes=(("body", "pin"),)), tmp_path / "pin.png")

    # A bare shape name, or a misspelled one, is rejected instead of rendering less.
    with pytest.raises(ValidationError) as error:
        render_view(model, ModelView(selected_shapes=("pin",)), tmp_path / "bad.png")  # type: ignore[arg-type]
    assert "does not have: ['pin']" in str(error.value)
    assert "(rigid body, shape) pairs" in str(error.value)
    assert "('body', 'pin')" in str(error.value)
    with pytest.raises(ValidationError, match=r"does not have: \['lid'\]"):
        render_view(model, ModelView(selected_parts=("lid",)), tmp_path / "bad.png")


def test_motion_strip_uses_an_explicit_dof_on_a_multi_dof_joint(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    model = RigidBodyAssembly("free_part")
    base = model.rigid_body("base")
    base.add(BoxGeometry((0.4, 0.4, 0.2)), name="base")
    moving = model.rigid_body("moving")
    moving.add(BoxGeometry((0.2, 0.2, 0.1)), name="body")
    model.joint(
        "free",
        base.at(),
        moving.at(),
        dofs=(JointDOF(JointAxis.TRANS_Z), JointDOF(JointAxis.ROT_Z)),
    )
    model.articulation("main", root=base, joints=("free",))

    output = render_view(
        model,
        MotionStripView(
            "free",
            positions=(0.0, 0.1),
            dof="free.transZ",
            view=ModelView.side(width=160, height=140),
        ),
        "explicit_dof.png",
    )

    assert output == Path("explicit_dof.png")
    assert Image.open(output).width == 160 * 2 + 12


def test_reference_reticles_use_normalized_coordinates(tmp_path: Path) -> None:
    source = tmp_path / "reference.webp"
    Image.new("RGB", (200, 100), (240, 240, 240)).save(source)

    output = annotate_image(
        source,
        (Reticle(ImagePoint(0.25, 0.75), "joint"),),
        tmp_path / "marked.png",
    )

    image = np.asarray(Image.open(output))
    assert output == tmp_path / "marked.png"
    assert np.any(np.all(image[70:81, 45:56] == np.asarray((235, 55, 170)), axis=2))
    with pytest.raises(ValidationError, match="between 0 and 1"):
        ImagePoint(1.1, 0.5)
    with pytest.raises(ValidationError, match=r"\.png"):
        annotate_image(source, (), tmp_path / "marked.jpg")


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_strip_shares_one_mesh_per_shape_and_keeps_poses_distinct(
    projection, tmp_path: Path, monkeypatch
) -> None:
    from articraft.sdk import visual

    calls = []
    convert = visual.geometry_to_trimesh

    def record(geometry, tolerance):
        calls.append(tolerance)
        return convert(geometry, tolerance)

    monkeypatch.setattr(visual, "geometry_to_trimesh", record)
    painted = []
    raster = visual._raster_mesh

    def observe(image, depth, triangles, shades, valid, item, perspective):
        painted.append(item.part)
        raster(image, depth, triangles, shades, valid, item, perspective)

    monkeypatch.setattr(visual, "_raster_mesh", observe)
    view = ModelView.front(width=180, height=140, projection=projection)
    strip = MotionStripView("slide", positions=(0, 1, 0), view=view)
    output = render_view(_slider_model(), strip, tmp_path / "slide.png", mesh_tolerance=0.002)
    assert calls == [0.002, 0.002]
    assert painted == ["base", "slider", "slider", "slider"]
    frame = np.asarray(Image.open(output))[26:]
    step = view.width + strip.gap
    np.testing.assert_array_equal(frame[:, : view.width], frame[:, 2 * step :])
    assert np.any(frame[:, : view.width] != frame[:, step : step + view.width])
