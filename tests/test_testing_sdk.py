from __future__ import annotations

import warnings
from unittest.mock import patch

import pytest
from build123d import Axis, Box, Pos

from articraft.errors import ValidationError
from articraft.sdk import (
    WORLD,
    AllowedMeshIssues,
    AllowedOverlap,
    BoxGeometry,
    FailureKind,
    JointAxis,
    JointDOF,
    JointFrame,
    MeshGeometry,
    MeshHealthIssue,
    RigidBodyAssembly,
    SphereGeometry,
    TestContext,
    _collision,
)


def add_box(part, name: str, *, size: float = 1.0, x: float = 0.0) -> None:
    part.add(Pos(X=x) * Box(size, size, size), name=name)


def fixed(model: RigidBodyAssembly, name: str, parent, child, xyz=(0.0, 0.0, 0.0)):
    """A joint with no free axes is a fixed joint."""
    return model.joint(name, parent.at(JointFrame(xyz=xyz)), child.at(JointFrame()))


def test_report_records_warnings_and_shape_scoped_allowances() -> None:
    model = RigidBodyAssembly("report")
    base = model.rigid_body("base")
    add_box(base, "outer")
    insert = model.rigid_body("insert")
    add_box(insert, "inner", size=0.25)
    ctx = TestContext(model)

    ctx.check("custom pass", True)
    ctx.warn("nonblocking note")
    ctx.allow_isolated_part("base", reason="display stand")
    ctx.allow_overlap(
        "base",
        "insert",
        shape_a=" outer ",
        shape_b=" inner ",
        reason="nested shape",
    )

    report = ctx.report()
    assert report.passed
    assert report.warnings == ("nonblocking note",)
    assert report.allowed_overlaps == (
        AllowedOverlap("base", "insert", "nested shape", "outer", "inner"),
    )

    with pytest.raises(TypeError, match="shape_a"):
        ctx.allow_overlap(  # pyright: ignore[reportCallIssue]
            "base", "insert", reason="too broad"
        )


def test_mesh_health_allowance_is_exact_and_requires_a_reason() -> None:
    model = RigidBodyAssembly("mesh_health")
    base = model.rigid_body("base")
    box = BoxGeometry((1.0, 1.0, 1.0))
    open_box = MeshGeometry(box.vertices, box.faces[:-1])
    base.add(open_box, name="intentional-sheet")

    blocked = TestContext(model)
    assert not blocked.fail_if_mesh_unhealthy()
    assert blocked.report().failures[0].kind is FailureKind.MESH_HEALTH

    allowed = TestContext(model)
    allowed.allow_mesh_issues(
        "base",
        shape="intentional-sheet",
        issues=(MeshHealthIssue.BOUNDARY_EDGES,),
        reason="This named mesh is an intentional open surface.",
    )
    assert allowed.fail_if_mesh_unhealthy()
    assert allowed.report().allowed_mesh_issues == (
        AllowedMeshIssues(
            "base",
            "intentional-sheet",
            (MeshHealthIssue.BOUNDARY_EDGES,),
            "This named mesh is an intentional open surface.",
        ),
    )

    wrong_issue = TestContext(model)
    wrong_issue.allow_mesh_issues(
        "base",
        shape="intentional-sheet",
        issues=(MeshHealthIssue.SLIVER_FACES,),
        reason="Only slivers are intentional.",
    )
    assert not wrong_issue.fail_if_mesh_unhealthy()

    with pytest.raises(ValueError, match="non-empty reason"):
        allowed.allow_mesh_issues(
            "base",
            shape="intentional-sheet",
            issues=(MeshHealthIssue.BOUNDARY_EDGES,),
            reason="",
        )


def test_named_shape_queries_and_world_bounds() -> None:
    model = RigidBodyAssembly("queries")
    root = model.rigid_body("root")
    add_box(root, "left", x=-1.0)
    add_box(root, "right", x=1.0)
    ctx = TestContext(model)

    assert ctx.shape_world_bounds("root", "left") == ((-1.5, -0.5, -0.5), (-0.5, 0.5, 0.5))
    assert ctx.part_world_bounds("root") == ((-1.5, -0.5, -0.5), (1.5, 0.5, 0.5))
    distance = ctx.distance_between("root", "root", shape_a="left", shape_b="right")
    assert distance.distance == pytest.approx(1.0)

    with pytest.raises(ValidationError, match="unknown shape"):
        ctx.shape_world_bounds("root", "missing")


def test_closest_shapes_keep_the_first_tie_and_skip_only_impossible_pairs() -> None:
    model = RigidBodyAssembly("nearest")
    a, b = model.rigid_body("a"), model.rigid_body("b")
    add_box(a, "origin")
    for name, x in (("first", 4.0), ("far", 6.0), ("near", 2.0), ("tie", -2.0)):
        add_box(b, name, x=x)
    fixed(model, "attach", a, b)
    kernel = _collision.MeshCollisionKernel(model, mesh_tolerance=0.001)
    expected = kernel.distance_between("a", "b", {}, shape_b="near")
    with patch.object(_collision, "_distance_entries", wraps=_collision._distance_entries) as query:
        assert kernel.distance_between("a", "b", {}) == expected
        assert kernel.pair_distances({}) == [expected]
    assert query.call_count == 6  # Both searches skip only "far".


def test_closest_shapes_use_the_pose_and_keep_collision_contacts() -> None:
    model = RigidBodyAssembly("moving")
    a, b = model.rigid_body("a"), model.rigid_body("b")
    add_box(a, "origin")
    add_box(b, "handle", x=2.0)
    add_box(b, "panel", x=7.0)
    model.joint("move", a.at(), b.at(), dofs=(JointDOF(JointAxis.TRANS_X),))
    kernel = _collision.MeshCollisionKernel(model, mesh_tolerance=0.001)
    with patch.object(_collision, "_mesh_to_bvh", wraps=_collision._mesh_to_bvh) as build:
        assert not kernel.collision_between("a", "b", {}).collided
        assert build.call_count == 0
        hit = kernel.collision_between("a", "b", {"move": -6.5})
        assert hit.collided and hit.contacts and hit.shape_b == "panel"
        assert build.call_count == 2
    ctx = TestContext(model)
    assert ctx.distance_between(a, b).shape_b == "handle"
    with ctx.pose({"move": -6.5}):
        nearest = ctx.distance_between(a, b)
        assert nearest.shape_b == "panel"
        assert nearest.collided and nearest.contacts


def test_tiny_rotation_can_close_a_gap_far_from_the_pivot() -> None:
    model = RigidBodyAssembly("sweep")
    a, b = model.rigid_body("a"), model.rigid_body("b")
    a.add(BoxGeometry((1, 1, 1)).translate(300, 1.000002, 0), name="stop")
    b.add(BoxGeometry((1, 1, 1)).translate(300, 0, 0), name="moving")
    model.joint("turn", a.at(), b.at(), dofs=(JointDOF(JointAxis.ROT_Z),))
    kernel = _collision.MeshCollisionKernel(model, mesh_tolerance=0.001)
    assert not kernel.collision_between("a", "b", {}).collided
    assert kernel.collision_between("a", "b", {"turn": 9e-9}).collided


def test_moving_a_part_preserves_its_rest_mesh_and_bounds() -> None:
    model = RigidBodyAssembly("poses")
    body = model.rigid_body("body")
    add_box(body, "shape")
    kernel = _collision.MeshCollisionKernel(model, mesh_tolerance=0.001)
    shifted = model.physics_state({body: JointFrame(xyz=(2.0, 0.0, 0.0))})

    (rest,) = kernel._all_entries({})
    (moved,) = kernel._all_entries(shifted)
    (again,) = kernel._all_entries({})
    assert again.world is rest.world
    assert rest.world.bounds == ((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))
    assert moved.world.bounds == ((1.5, -0.5, -0.5), (2.5, 0.5, 0.5))
    assert rest.world.mesh.vertices[:, 0].max() == 0.5
    assert moved.world.mesh.vertices[:, 0].max() == 2.5
    assert rest.world.solid is again.world.solid
    assert (rest.world.solid ^ moved.world.solid).is_empty()


def test_complete_physics_state_is_authoritative_for_geometry_queries() -> None:
    model = RigidBodyAssembly("state")
    body = model.rigid_body("body")
    add_box(body, "shape")
    state = model.physics_state({body: JointFrame(xyz=(2.0, 0.0, 0.0))})
    context = TestContext(model)

    with context.state(state):
        assert context.part_world_bounds(body) == ((1.5, -0.5, -0.5), (2.5, 0.5, 0.5))

    assert context.part_world_bounds(body) == ((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))


def test_geometry_checks_select_the_same_shape_in_a_placed_body() -> None:
    model = RigidBodyAssembly("selectors")
    body = model.rigid_body("body")
    add_box(body, "left", x=-1.0)
    add_box(body, "right", x=1.0)
    context = TestContext(model)
    state = model.physics_state({body: JointFrame(xyz=(2.0, 0.0, 0.0))})

    with context.state(state):
        assert context.measure_geometry(body, shape="right").bounds == (
            (2.5, -0.5, -0.5),
            (3.5, 0.5, 0.5),
        )
        assert context.fail_if_mesh_unhealthy("body", shape="right")
    for check in (context.measure_geometry, context.fail_if_mesh_unhealthy):
        with pytest.raises(ValidationError, match="shape requires a part selector"):
            check(shape="left")
        with pytest.raises(ValidationError, match="unknown shape"):
            check("body", shape="missing")


def test_expected_bounds_keep_world_coordinates_and_failure_details() -> None:
    model = RigidBodyAssembly("bounds")
    body = model.rigid_body("shelf")
    add_box(body, "left", x=-1.0)
    add_box(body, "right", x=1.0)
    ctx = TestContext(model)
    with ctx.state(model.physics_state({body: JointFrame(xyz=(2.0, 0.0, 0.0))})):
        assert ctx.expect_bounds(minimum=(0.5, -0.5, -0.5), maximum=(3.5, 0.5, 0.5))
        bounds = ctx.measure_geometry(body, shape="right").bounds
        assert not ctx.expect_bounds(body, shape="right", maximum=(3.0, 0.5, 0.5))
        assert f"bounds={bounds!r}" in str(ctx.report().failures[0])


def test_world_bounds_transform_large_mesh_without_runtime_warnings() -> None:
    model = RigidBodyAssembly("large_mesh_transform")
    root = model.rigid_body("root")
    sphere = SphereGeometry(1.0, width_segments=32, height_segments=16)
    assert len(sphere.vertices) >= 512
    root.add(sphere, name="sphere")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        bounds = TestContext(model).part_world_bounds("root")

    assert bounds[0][2] == pytest.approx(-1.0)
    assert bounds[1][2] == pytest.approx(1.0)


def test_build123d_shape_bounds_refresh_after_location_mutation() -> None:
    model = RigidBodyAssembly("mutable_shape")
    root = model.rigid_body("root")
    shape = Box(1.0, 1.0, 1.0)
    root.add(shape, name="body")
    ctx = TestContext(model)

    assert ctx.shape_world_bounds("root", "body")[0][0] == pytest.approx(-0.5)
    shape.locate(Pos(X=2.0))

    assert ctx.shape_world_bounds("root", "body")[0][0] == pytest.approx(1.5)


def test_mesh_collision_cache_refreshes_after_geometry_mutation() -> None:
    model = RigidBodyAssembly("mutable_mesh")
    root = model.rigid_body("root")
    shell = model.rigid_body("shell")
    shell.add(SphereGeometry(2.0), name="sphere")
    fixed(model, "mount", root, shell)
    geometry = BoxGeometry((1.0, 1.0, 1.0))
    root.add(geometry, name="body")
    context = TestContext(model)

    assert context.shape_world_bounds("root", "body")[0][0] == pytest.approx(-0.5)
    assert context.expect_collision(root, shell)
    # Outside the sphere, but the bounding boxes still intersect.
    geometry.translate(2.0, 2.0, 0.0)

    assert context.shape_world_bounds("root", "body")[0][0] == pytest.approx(1.5)
    assert context.expect_no_collision(root, shell)


def test_exact_checks_target_named_shapes() -> None:
    model = RigidBodyAssembly("exact")
    root = model.rigid_body("root")
    add_box(root, "outer", size=3.0)
    add_box(root, "left", size=0.5, x=-1.0)
    add_box(root, "left_copy", size=0.5, x=-1.0)
    add_box(root, "right", size=0.5, x=1.0)
    ctx = TestContext(model)

    assert ctx.expect_within("root", "root", inner_shape="left", outer_shape="outer", axes="xyz")
    assert ctx.expect_distance("root", "root", shape_a="left", shape_b="right", min_distance=1.49)
    assert ctx.expect_no_collision("root", "root", shape_a="left", shape_b="right")
    assert ctx.expect_collision("root", "root", shape_a="left", shape_b="left_copy")
    assert ctx.report().passed


def test_shape_scoped_projection_checks_have_distinct_default_names() -> None:
    model = RigidBodyAssembly("named_checks")
    root = model.rigid_body("root")
    add_box(root, "left", size=0.5, x=-1.0)
    add_box(root, "center", size=0.5, x=0.0)
    add_box(root, "right", size=0.5, x=1.0)
    ctx = TestContext(model)

    assert not ctx.expect_gap(
        "root",
        "root",
        axis="x",
        positive_shape="left",
        negative_shape="center",
        min_gap=0.1,
    )
    assert not ctx.expect_gap(
        "root",
        "root",
        axis="x",
        positive_shape="center",
        negative_shape="right",
        min_gap=0.1,
    )

    names = [failure.name for failure in ctx.report().failures]
    assert len(set(names)) == 2
    assert "positive_shape=left" in names[0]
    assert "positive_shape=center" in names[1]


def test_pose_changes_prismatic_part_transform_and_restores() -> None:
    model = RigidBodyAssembly("pose")
    base = model.rigid_body("base")
    add_box(base, "body")
    slider = model.rigid_body("slider")
    # Clear of the base at rest, so sliding back is what brings them together.
    add_box(slider, "body", x=1.5)
    model.joint(
        "slide",
        base.at(JointFrame()),
        slider.at(JointFrame()),
        dofs=(JointDOF(JointAxis.TRANS_X, limits=(-1.5, 0.0)),),
    )
    ctx = TestContext(model)

    rest = ctx.part_world_position("slider")
    assert not ctx.expect_collision("base", "slider", shape_a="body", shape_b="body")
    with ctx.pose({"slide": -1.25}):
        posed = ctx.part_world_position("slider")
        assert ctx.expect_collision("base", "slider", shape_a="body", shape_b="body")
    assert ctx.part_world_position("slider") == rest
    assert posed[0] < rest[0]


def test_describe_reports_sizes_and_joint_axes_in_the_current_pose() -> None:
    model = RigidBodyAssembly("cabinet")
    frame = model.rigid_body("frame")
    frame.add(Box(0.8, 0.4, 0.6), name="carcass")
    frame.add(Pos(Z=0.31) * Box(0.8, 0.4, 0.02), name="top")
    drawer = model.rigid_body("drawer")
    drawer.add(Box(0.6, 0.38, 0.2), name="tray")
    model.joint(
        "runner",
        frame.at(),
        drawer.at(),
        dofs=JointDOF(JointAxis.TRANS_Y, limits=(-0.3, 0.0)),
    )
    model.joint("anchor", WORLD.at(), frame.at())
    ctx = TestContext(model)

    assert ctx.describe() == (
        "cabinet: 2 rigid bodies, 2 joints, 0.8 x 0.4 x 0.62 m overall (x y z)\n"
        "rigid bodies (world bounds in m):\n"
        "  frame   x -0.4..0.4  y -0.2..0.2  z -0.3..0.32  shapes: carcass, top\n"
        "  drawer  x -0.3..0.3  y -0.19..0.19  z -0.1..0.1  shapes: tray\n"
        "joints (axes in world coordinates):\n"
        "  runner: frame -> drawer at (0, 0, 0), slides along +y from -0.3 to 0 m\n"
        "  anchor: WORLD -> frame at (0, 0, 0), fixed"
    )
    with ctx.pose(runner=-0.3):
        assert "  drawer  x -0.3..0.3  y -0.49..-0.11  z -0.1..0.1" in ctx.describe()


def test_describe_names_hinge_axes_and_loop_closures() -> None:
    model = RigidBodyAssembly("frame_and_flap")
    wall = model.rigid_body("wall")
    wall.add(Box(0.2, 0.02, 0.2), name="panel")
    flap = model.rigid_body("flap")
    flap.add(Box(0.2, 0.02, 0.2), name="panel")
    swing = JointDOF(JointAxis.ROT_Z, limits=(0.0, 1.5708))
    hinge = model.joint("hinge", wall.at(Axis.X), flap.at(Axis.X), dofs=swing)
    model.articulation("main", root=wall, joints=[hinge])
    model.joint("stay", wall.at(Axis.X), flap.at(Axis.X), dofs=JointDOF(JointAxis.ROT_Z))

    lines = TestContext(model).describe().splitlines()

    # A frame bound to a feature turns about the feature, whatever its local axis is called.
    assert lines[-2] == (
        "  hinge: wall -> flap at (0, 0, 0), turns about +x from 0 to 1.5708 rad (0 to 90 deg)"
    )
    assert lines[-1] == ("  stay: wall -> flap at (0, 0, 0), turns about +x freely (closes a loop)")


def test_a_coupled_joint_is_posed_and_swept_through_its_driver() -> None:
    model = RigidBodyAssembly("vise")
    bed = model.rigid_body("bed")
    bed.add(Box(0.3, 0.1, 0.02), name="plate")
    screw = model.rigid_body("screw")
    screw.add(Pos(Z=0.03) * Box(0.3, 0.01, 0.01), name="rod")
    jaw = model.rigid_body("jaw")
    jaw.add(Pos(Z=0.035) * Box(0.02, 0.1, 0.05), name="block")
    turn = model.joint("turn", bed.at(), screw.at(), dofs=JointDOF("rotX", limits=(0.0, 6.0)))
    travel = model.joint("travel", bed.at(), jaw.at(), dofs=JointDOF("transX", limits=(0.0, 0.1)))
    model.couple(travel, turn, ratio=0.01)
    ctx = TestContext(model)

    with ctx.pose(turn=5.0):
        assert ctx.part_world_position(jaw)[0] == pytest.approx(0.05)
    for pose_the_follower in (
        lambda: ctx.pose(travel=0.01).__enter__(),
        lambda: ctx.sample_joint(travel),
        lambda: ctx.sample_dof(travel, "transX"),
    ):
        with pytest.raises(ValidationError, match=r"cannot be posed; pose 'turn\.rotX' instead"):
            pose_the_follower()
    assert ctx.describe().splitlines()[-2:] == [
        "couplings (a follower moves only with its driver):",
        "  travel.transX = 0.01 * turn.rotX",
    ]
    # The compiler's motion sweep reaches the follower by sweeping the driver.
    assert ctx.fail_if_articulation_separates_child()


def test_rotation_limits_past_a_full_turn_warn_that_limits_are_radians() -> None:
    model = RigidBodyAssembly("box")
    base = model.rigid_body("base")
    add_box(base, "shell")
    limits = {
        "hinge": JointDOF("rotY", limits=(0.0, 110.0)),
        "slide": JointDOF("transX", limits=(0.0, 110.0)),
        "knob": JointDOF("rotZ", limits=(-3.2, 3.2)),
        "screw": JointDOF("rotX", limits=(0.0, 60.0)),
    }
    for name, dof in limits.items():
        part = model.rigid_body(f"{name}_part")
        add_box(part, "panel")
        model.joint(name, base.at(), part.at(), dofs=dof)
    # A lead screw turns many times on purpose, so a coupled DOF is not suspect.
    model.couple("slide", "screw")
    ctx = TestContext(model)

    assert ctx.warn_if_absurd_dimensions()

    assert ctx.report().warnings == (
        "Rotation limit warning:\n"
        "'hinge.rotY' turns from 0 to 110 rad, more than one full turn. "
        "Limits are radians: use math.radians(...) if these are degrees.",
    )


def test_pose_rejects_an_unknown_joint_position() -> None:
    model = RigidBodyAssembly("pose")
    base = model.rigid_body("base")
    add_box(base, "body")
    with (
        pytest.raises(ValidationError, match="unknown joint position"),
        TestContext(model).pose(missing=1.0),
    ):
        pass


def test_pose_accepts_qualified_d6_coordinates() -> None:
    model = RigidBodyAssembly("d6_pose")
    base = model.rigid_body("base")
    add_box(base, "body")
    moving = model.rigid_body("moving")
    add_box(moving, "body")
    model.joint(
        "motion",
        base.at(),
        moving.at(),
        dofs=(
            JointDOF(JointAxis.TRANS_X, limits=(-0.5, 0.5)),
            JointDOF(JointAxis.ROT_Z, limits=(-0.5, 0.5)),
        ),
    )
    model.articulation("main", root=base)
    context = TestContext(model)

    with context.pose({"motion.transX": 0.2, "motion.rotZ": 0.1}):
        assert context.part_world_position(moving)[0] == pytest.approx(0.2)

    # A multi-DOF joint has no single value; the error must teach the
    # qualified spelling.
    with (
        pytest.raises(ValidationError, match=r"motion\.rotZ"),
        context.pose({"motion": 0.2}),
    ):
        pass


def test_scoped_allowance_does_not_hide_another_shape_pair() -> None:
    model = RigidBodyAssembly("allowance")
    parent = model.rigid_body("parent")
    add_box(parent, "allowed_parent", x=-1.0)
    add_box(parent, "blocked_parent", x=1.0)
    child = model.rigid_body("child")
    add_box(child, "allowed_child", x=-1.0)
    add_box(child, "blocked_child", x=1.0)
    fixed(model, "mount", parent, child)
    ctx = TestContext(model)
    ctx.allow_overlap(
        parent,
        child,
        shape_a="allowed_parent",
        shape_b="allowed_child",
        reason="captured insert",
    )

    assert not ctx.fail_if_parts_overlap_in_current_pose(overlap_tol=0.001)
    failure = ctx.report().failures[0]
    assert "blocked_parent" in failure.details
    assert "blocked_child" in failure.details


def test_adjacent_contact_and_tiny_penetration_pass_physical_thresholds() -> None:
    for index, offset in enumerate((1.0, 0.996)):
        model = RigidBodyAssembly(f"contact_{index}")
        parent = model.rigid_body("parent")
        add_box(parent, "body")
        child = model.rigid_body("child")
        add_box(child, "body")
        fixed(model, "mount", parent, child, xyz=(0.0, 0.0, offset))

        assert TestContext(model).fail_if_parts_overlap_in_current_pose()


def test_coplanar_contact_with_large_watertight_bounds_passes() -> None:
    model = RigidBodyAssembly("watertight_contact")
    parent = model.rigid_body("parent")
    parent.add(Box(1, 1, 1) + Pos(X=2, Z=2) * Box(1, 1, 1), name="body")
    child = model.rigid_body("child")
    child.add(Pos(Z=1) * Box(1, 1, 1), name="body")
    fixed(model, "mount", parent, child)

    assert TestContext(model).fail_if_parts_overlap_in_current_pose()


def test_coplanar_contact_with_large_open_mesh_bounds_passes() -> None:
    model = RigidBodyAssembly("open_mesh_contact")
    parent = model.rigid_body("parent")
    parent.add(
        MeshGeometry(
            vertices=[
                (-0.5, -0.5, 0.5),
                (0.5, -0.5, 0.5),
                (0.5, 0.5, 0.5),
                (-0.5, 0.5, 0.5),
                (1.5, -0.5, 2.5),
                (2.5, -0.5, 2.5),
                (2.0, 0.5, 2.5),
            ],
            faces=[(0, 1, 2), (0, 2, 3), (4, 5, 6)],
        ),
        name="body",
    )
    child = model.rigid_body("child")
    child.add(Pos(Z=1) * Box(1, 1, 1), name="body")
    fixed(model, "mount", parent, child)

    assert TestContext(model).fail_if_parts_overlap_in_current_pose()


def test_adjacent_large_penetration_blocks() -> None:
    model = RigidBodyAssembly("penetration")
    parent = model.rigid_body("parent")
    add_box(parent, "body")
    child = model.rigid_body("child")
    add_box(child, "body")
    fixed(model, "mount", parent, child, xyz=(0.0, 0.0, 0.98))

    ctx = TestContext(model)
    assert not ctx.fail_if_parts_overlap_in_current_pose()
    assert "shape_a='body'" in ctx.report().failures[0].details


def test_physical_isolation_ignores_the_articulation_graph() -> None:
    model = RigidBodyAssembly("isolated")
    base = model.rigid_body("base")
    add_box(base, "body")
    floating = model.rigid_body("floating")
    add_box(floating, "body")
    fixed(model, "mount", base, floating, xyz=(3.0, 0.0, 0.0))

    ctx = TestContext(model)
    assert not ctx.fail_if_isolated_parts()
    assert "floating_group=['floating']" in ctx.report().failures[0].details


def test_an_entire_floating_group_must_be_allowed() -> None:
    model = RigidBodyAssembly("floating_group")
    base = model.rigid_body("base")
    add_box(base, "body")
    first = model.rigid_body("first")
    add_box(first, "body")
    second = model.rigid_body("second")
    add_box(second, "body")
    fixed(model, "base_to_first", base, first, xyz=(3.0, 0.0, 0.0))
    fixed(model, "first_to_second", first, second, xyz=(1.0, 0.0, 0.0))

    partial = TestContext(model)
    partial.allow_isolated_part("first", reason="display group")
    assert not partial.fail_if_isolated_parts()
    assert "nearest_root_part='base' nearest_gap=2m" in partial.report().failures[0].details

    complete = TestContext(model)
    complete.allow_isolated_part("first", reason="display group")
    complete.allow_isolated_part("second", reason="display group")
    assert complete.fail_if_isolated_parts()
    assert complete.report().warnings


def test_disconnected_geometry_warns_by_default_and_can_be_authored_as_blocking() -> None:
    model = RigidBodyAssembly("disconnected")
    base = model.rigid_body("base")
    add_box(base, "left", x=-1.0)
    add_box(base, "right", x=1.0)

    warning_ctx = TestContext(model)
    assert warning_ctx.warn_if_part_contains_disconnected_geometry_islands()
    assert warning_ctx.report().passed
    assert "Disconnected geometry islands" in warning_ctx.report().warnings[0]

    blocking_ctx = TestContext(model)
    assert not blocking_ctx.fail_if_part_contains_disconnected_geometry_islands()
    assert not blocking_ctx.report().passed
    assert blocking_ctx.report().failures[0].kind is FailureKind.DISCONNECTED_GEOMETRY


def test_failing_checks_record_machine_readable_kinds() -> None:
    model = RigidBodyAssembly("kinds")
    base = model.rigid_body("base")
    add_box(base, "body")
    lid = model.rigid_body("lid")
    add_box(lid, "body")
    fixed(model, "mount", base, lid, xyz=(0.0, 0.0, 0.98))

    ctx = TestContext(model)
    assert not ctx.fail_if_parts_overlap_in_current_pose()
    assert not ctx.expect_no_collision("base", "lid")
    assert not ctx.check("custom_check", False, "authored detail")
    failures = ctx.report().failures
    assert [failure.kind for failure in failures] == [
        FailureKind.OVERLAP,
        FailureKind.OVERLAP,
        FailureKind.AUTHORED,
    ]


def test_contact_and_isolation_checks_record_kinds() -> None:
    model = RigidBodyAssembly("gap_kinds")
    base = model.rigid_body("base")
    add_box(base, "body")
    floating = model.rigid_body("floating")
    add_box(floating, "body")
    fixed(model, "mount", base, floating, xyz=(3.0, 0.0, 0.0))

    ctx = TestContext(model)
    assert not ctx.expect_contact("base", "floating")
    assert not ctx.fail_if_isolated_parts()
    failures = ctx.report().failures
    assert [failure.kind for failure in failures] == [
        FailureKind.CONTACT,
        FailureKind.ISOLATED_PART,
    ]


def test_nested_solid_shapes_are_connected_geometry() -> None:
    model = RigidBodyAssembly("nested")
    base = model.rigid_body("base")
    add_box(base, "outer", size=2.0)
    add_box(base, "insert", size=0.5)
    ctx = TestContext(model)

    assert ctx.warn_if_part_contains_disconnected_geometry_islands()
    assert ctx.report().warnings == ()


def test_absurd_dimensions_and_scale_outliers_are_warnings() -> None:
    model = RigidBodyAssembly("scale")
    base = model.rigid_body("base")
    add_box(base, "normal", size=1.0)
    add_box(base, "absurd", size=2001.0, x=3000.0)
    ctx = TestContext(model)

    assert ctx.warn_if_absurd_dimensions()
    assert ctx.report().passed
    assert "absurd dimension" in ctx.report().warnings[0]

    relative = RigidBodyAssembly("relative_scale")
    detailed = relative.rigid_body("body")
    add_box(detailed, "detail_a", size=0.001, x=-1.0)
    add_box(detailed, "detail_b", size=0.001, x=1.0)
    add_box(detailed, "body", size=0.2)
    relative_ctx = TestContext(relative)

    assert relative_ctx.warn_if_absurd_dimensions()
    assert "extreme scale outlier" in relative_ctx.report().warnings[0]


def _swing_arm() -> RigidBodyAssembly:
    model = RigidBodyAssembly("swing_arm")
    base = model.rigid_body("base")
    add_box(base, "body")
    arm = model.rigid_body("arm")
    add_box(arm, "body", x=3.0)
    model.joint(
        "hinge",
        base.at(),
        arm.at(),
        dofs=(JointDOF(JointAxis.ROT_Z, limits=(-1.0, 1.0)),),
    )
    model.articulation("main", root=base, joints=["hinge"])
    return model


def test_scale_check_solves_each_pose_once_for_all_shapes() -> None:
    ctx = TestContext(_swing_arm())
    kernel = ctx._kernel()
    with patch.object(kernel, "world_transforms", wraps=kernel.world_transforms) as solve:
        assert ctx.warn_if_absurd_dimensions(max_dimension=1.2)
        assert not ctx.report().warnings
        with ctx.pose(hinge=0.5):
            assert ctx.warn_if_absurd_dimensions(max_dimension=1.2)
        assert ctx.report().warnings == (
            "Scale warning:\nabsurd dimension: 'arm'/'body' spans 1.357m",
        )
        assert solve.call_count == 2


def test_failed_pose_leaves_an_enclosing_state_intact() -> None:
    model = RigidBodyAssembly("state_guard")
    body = model.rigid_body("body")
    add_box(body, "shape")
    moved = model.physics_state({body: JointFrame(xyz=(2.0, 0.0, 0.0))})
    context = TestContext(model)

    with context.state(moved):
        with (
            pytest.raises(ValidationError, match="unknown joint position"),
            context.pose(bogus=1.0),
        ):
            pass
        assert context.part_world_position("body")[0] == pytest.approx(2.0)


def test_nested_pose_spellings_share_one_coordinate() -> None:
    """ "hinge" and "hinge.rotZ" are the same DOF; the innermost value wins."""

    import math as _math

    context = TestContext(_swing_arm())

    with context.pose(hinge=0.3), context.pose({"hinge.rotZ": 0.5}), context.pose(hinge=0.7):
        tip = context.part_world_point("arm", (3.0, 0.0, 0.0))
        assert tip[0] == pytest.approx(3.0 * _math.cos(0.7))


def test_pose_rejects_out_of_limit_values_at_entry() -> None:
    context = TestContext(_swing_arm())

    with pytest.raises(ValidationError, match="outside limits"), context.pose(hinge=5.0):
        pass


@pytest.mark.parametrize(
    "check",
    [
        "expect_no_collision_at_poses",
        "expect_distance_at_poses",
        "expect_contact_at_poses",
        "expect_within_at_poses",
    ],
)
def test_pose_sweeps_record_unreachable_loop_poses(check: str) -> None:
    """A sweep past a ring's reachable range is a recorded failure, not a crash."""

    model = _swing_arm()
    base = model.get_rigid_body("base")
    arm = model.get_rigid_body("arm")
    model.joint(
        "second_pin",
        base.at(JointFrame(xyz=(1.0, 0.0, 0.0))),
        arm.at(JointFrame(xyz=(1.0, 0.0, 0.0))),
        dofs=(JointDOF(JointAxis.ROT_Z),),
    )
    context = TestContext(model)

    poses = context.sample_joint("hinge")
    before = context.part_world_point("arm", (3.0, 0.0, 0.0))
    assert not getattr(context, check)("base", "arm", poses=poses)
    assert context.part_world_point("arm", (3.0, 0.0, 0.0)) == pytest.approx(before)

    failures = context.report().failures
    assert failures and "unreachable" in failures[0].details


def test_sample_dof_selects_one_axis_on_multi_dof_joint() -> None:
    model = RigidBodyAssembly("removable_lid")
    pot = model.rigid_body("pot")
    add_box(pot, "body")
    lid = model.rigid_body("lid")
    add_box(lid, "body")
    model.joint(
        "lid_free",
        pot.at(),
        lid.at(),
        dofs=tuple(JointDOF(axis) for axis in JointAxis),
    )
    model.articulation("main", root=pot, joints=("lid_free",))
    context = TestContext(model)

    poses = context.sample_dof(
        "lid_free",
        "lid_free.transZ",
        positions=(0.0, 0.04, 0.1),
    )

    assert [pose.as_dict() for pose in poses] == [
        {"lid_free.transZ": 0.0},
        {"lid_free.transZ": 0.04},
        {"lid_free.transZ": 0.1},
    ]
    assert poses[-1].label == "lid_free.transZ=0.1"
    with pytest.raises(ValidationError, match="belongs to joint"):
        context.sample_dof("lid_free", "other.transZ", positions=(0.0,))
    with pytest.raises(ValidationError, match="unknown joint axis"):
        context.sample_dof("lid_free", "scaleX", positions=(0.0,))


def test_separation_check_handles_multi_dof_joints() -> None:
    model = RigidBodyAssembly("multi_dof_baseline")
    base = model.rigid_body("base")
    add_box(base, "body")
    moving = model.rigid_body("moving")
    add_box(moving, "body")
    model.joint(
        "wrist",
        base.at(),
        moving.at(),
        dofs=(
            JointDOF(JointAxis.ROT_X, limits=(-0.4, 0.4)),
            JointDOF(JointAxis.ROT_Y, limits=(-0.4, 0.4)),
        ),
    )
    model.articulation("main", root=base, joints=["wrist"])
    context = TestContext(model)

    assert context.fail_if_articulation_separates_child()


def test_open_mesh_buried_in_a_solid_reads_as_collision() -> None:
    model = RigidBodyAssembly("buried")
    outer = model.rigid_body("outer")
    add_box(outer, "solid")
    inner = model.rigid_body("inner")
    sheet = BoxGeometry((0.2, 0.2, 0.2))
    inner.add(MeshGeometry(sheet.vertices, sheet.faces[:-1]), name="open_sheet")
    fixed(model, "mount", outer, inner)
    context = TestContext(model)

    assert context.expect_collision("outer", "inner")
    assert not context.expect_no_collision("outer", "inner")


def test_islands_reuse_collision_trees_and_prune_only_unreachable_pairs() -> None:
    model = RigidBodyAssembly("islands")
    base = model.rigid_body("base")
    for i, x in enumerate((0, 1, -20, -21, 21, 22)):
        add_box(base, f"b{i}", x=x)
    kernel = _collision.MeshCollisionKernel(model, mesh_tolerance=0.001)
    with (
        patch.object(_collision, "_mesh_to_bvh", wraps=_collision._mesh_to_bvh) as build,
        patch.object(_collision, "_object_distance", wraps=_collision._object_distance) as distance,
    ):
        kernel.part_world_bounds("base", {})
        assert not build.called
        groups = kernel.disconnected_geometry_islands(contact_tol=0.001)
        assert distance.call_count == 2
        assert build.call_count == 4  # Only the detached pairs need nearest-gap diagnostics.
        assert kernel.disconnected_geometry_islands(contact_tol=0.001) == groups
        assert build.call_count == 4
        assert kernel.disconnected_geometry_islands(contact_tol=19.0) == []
        assert build.call_count == 6
    assert groups[0].disconnected == (
        "b2 nearest=b3 distance=0",
        "b3 nearest=b2 distance=0",
        "b4 nearest=b5 distance=0",
        "b5 nearest=b4 distance=0",
    )


def test_crossed_bars_connect_without_any_vertex_inside_the_other_bar() -> None:
    model = RigidBodyAssembly("cross")
    body = model.rigid_body("frame")
    body.add(BoxGeometry((4.0, 0.2, 0.2)), name="rail")
    body.add(BoxGeometry((0.2, 4.0, 0.4)), name="brace")
    kernel = _collision.MeshCollisionKernel(model, mesh_tolerance=0.001)

    assert kernel.disconnected_geometry_islands(contact_tol=0.0) == []


def test_touching_caps_join_transitively_but_a_gap_keeps_its_nearest_surface() -> None:
    model = RigidBodyAssembly("caps")
    body = model.rigid_body("stack")
    for name, z in (("base", 0.0), ("top", 4.0005), ("middle", 2.0)):
        body.add(SphereGeometry(1.0).translate(0, 0, z), name=name)
    kernel = _collision.MeshCollisionKernel(model, mesh_tolerance=0.001)

    assert kernel.disconnected_geometry_islands(contact_tol=0.0006) == []
    (gap,) = kernel.disconnected_geometry_islands(contact_tol=0.0004)
    assert gap.connected == 2
    assert gap.disconnected == ("top nearest=middle distance=0.0005",)


def test_nested_solid_connects_without_touching_the_outer_surface() -> None:
    model = RigidBodyAssembly("nested")
    body = model.rigid_body("core")
    body.add(SphereGeometry(1.0), name="shell")
    body.add(BoxGeometry((0.1, 0.1, 0.1)), name="centre")
    kernel = _collision.MeshCollisionKernel(model, mesh_tolerance=0.001)

    assert kernel.disconnected_geometry_islands(contact_tol=0.0) == []


def test_equal_gaps_prefer_the_first_shape_even_when_its_box_is_farther() -> None:
    model = RigidBodyAssembly("equal_gaps")
    body = model.rigid_body("base")
    body.add(BoxGeometry((1, 1, 1)).translate(6, 0, 0), name="axial")
    body.add(BoxGeometry((1, 1, 1)).translate(4, 5, 0), name="diagonal")
    body.add(BoxGeometry((1, 1, 1)), name="probe")
    kernel = _collision.MeshCollisionKernel(model, mesh_tolerance=0.001)

    (gap,) = kernel.disconnected_geometry_islands(contact_tol=0.0)
    assert gap.connected == 1
    assert gap.disconnected[-1] == "probe nearest=axial distance=5"


def test_only_one_closed_island_keeps_its_collision_mesh() -> None:
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=2)
    (single,) = _collision._split_mesh(sphere)
    assert single is sphere

    other = sphere.copy().apply_translation([4, 0, 0])
    assert len(_collision._split_mesh(sphere + other)) == 2


def test_open_island_still_gets_repaired() -> None:
    import trimesh

    pytest.importorskip("networkx")  # Required by trimesh.fill_holes.
    sphere = trimesh.creation.icosphere(subdivisions=2)
    sphere.update_faces(list(range(len(sphere.faces) - 1)))
    (repaired,) = _collision._split_mesh(sphere)
    assert repaired.is_watertight
    assert not sphere.is_watertight


def test_baseline_keeps_raw_mesh_defects_and_custom_tessellation() -> None:
    model = RigidBodyAssembly("mixed")
    base = model.rigid_body("base")
    raw = BoxGeometry((1, 1, 1))
    raw.vertices.append((5, 5, 5))
    base.add(raw, name="unused")
    custom = Box(2, 2, 2)
    base.add(custom, name="custom")
    mesh = BoxGeometry((1, 1, 1))
    base.add(mesh, name="custom_mesh")

    with (
        patch.object(custom, "tessellate", wraps=custom.tessellate) as convert,
        patch.object(mesh, "to_trimesh", wraps=mesh.to_trimesh),
    ):
        ctx = TestContext(model)
        ctx.describe()
        measured = ctx._baseline_meshes()
        assert set(measured) == {("base", "unused")}
        assert len(measured["base", "unused"].vertices) == 8
        assert not ctx.fail_if_mesh_unhealthy()
        assert convert.call_count == 2
    assert "unused_vertices" in ctx.report().failures[0].details
