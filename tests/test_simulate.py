"""The exported stage has to survive a real physics engine, not just validation."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from articraft.sdk import (
    BoxGeometry,
    JointAxis,
    JointDOF,
    JointFrame,
    Material,
    RigidBodyAssembly,
)
from articraft.sdk.export import export_assembly
from articraft.simulate import SimulationCapabilityError, simulate_usdz, write_mjcf

mujoco = pytest.importorskip("mujoco", reason="simulation needs the sim dependency group")

LOWER, UPPER = 0.0, 1.5  # radians, as authored


def _hinged_box(
    axis: JointAxis = JointAxis.ROT_X,
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> RigidBodyAssembly:
    model = RigidBodyAssembly("crate")
    base = model.rigid_body("base")
    base.add(
        BoxGeometry((0.30, 0.20, 0.10)).translate(0.0, 0.0, 0.05),
        name="body",
        material=Material.HARDWOOD,
    )
    lid = model.rigid_body("lid")
    lid.add(
        BoxGeometry((0.30, 0.20, 0.01)).translate(0.0, 0.10, 0.0),
        name="panel",
        material=Material.STEEL,
    )
    model.joint(
        "lid_hinge",
        base.at(JointFrame(rpy=rpy)),
        lid.at(JointFrame()),
        dofs=(JointDOF(axis, limits=(LOWER, UPPER)),),
    )
    model.articulation("main", root=base, joints=["lid_hinge"])
    return model


def _export(model: RigidBodyAssembly, tmp_path: Path) -> Path:
    return Path(export_assembly(model, tmp_path).usdz)


def test_an_exported_object_stands_up_on_a_floor(tmp_path: Path) -> None:
    result = simulate_usdz(_export(_hinged_box(), tmp_path), tmp_path / "sim")

    assert result.stood_up, result.summary()
    assert not result.fell_through_floor
    assert result.parts_stayed_together
    assert not result.diverged


def test_the_simulated_mass_is_the_mass_we_exported(tmp_path: Path) -> None:
    result = simulate_usdz(_export(_hinged_box(), tmp_path), tmp_path / "sim")

    wood = 0.30 * 0.20 * 0.10 * Material.HARDWOOD.density
    steel = 0.30 * 0.20 * 0.01 * Material.STEEL.density
    assert result.total_mass == pytest.approx(wood + steel, rel=1e-3)


def test_revolute_limits_convert_from_degrees_to_radians(tmp_path: Path) -> None:
    """UsdPhysics states revolute limits in degrees; MJCF is written in radians.

    Reading them straight through turns a 1.5 rad hinge into an 86 rad one, which
    silently removes the limit rather than failing.
    """
    write_mjcf(_export(_hinged_box(), tmp_path), tmp_path / "sim")
    joint = ET.parse(tmp_path / "sim" / "model.xml").getroot().find(".//joint[@name='lid_hinge']")

    assert joint is not None
    lower, upper = (float(value) for value in str(joint.get("range")).split())
    assert lower == pytest.approx(LOWER, abs=1e-4)
    assert upper == pytest.approx(UPPER, abs=1e-4)
    assert upper < math.pi  # not degrees


def test_a_part_with_no_joint_gets_a_free_body(tmp_path: Path) -> None:
    model = RigidBodyAssembly("lone")
    model.rigid_body("body").add(BoxGeometry((0.1, 0.1, 0.1)), name="cube", material=Material.STEEL)

    write_mjcf(_export(model, tmp_path), tmp_path / "sim")
    root = ET.parse(tmp_path / "sim" / "model.xml").getroot()

    assert root.find(".//joint[@type='free']") is not None


def test_contact_friction_reaches_the_geom(tmp_path: Path) -> None:
    model = RigidBodyAssembly("gripped")
    part = model.rigid_body("body")
    part.add(BoxGeometry((0.1, 0.1, 0.1)), name="pad", material=Material.RUBBER)

    write_mjcf(_export(model, tmp_path), tmp_path / "sim")
    geom = ET.parse(tmp_path / "sim" / "model.xml").getroot().find(".//body/geom")

    assert geom is not None
    friction = float(str(geom.get("friction")).split()[0])
    assert friction == pytest.approx(Material.RUBBER.dynamic_friction or 0.0, abs=1e-3)


def test_material_friction_reaches_the_contact_not_the_floors(tmp_path: Path) -> None:
    """MuJoCo combines friction with max, so a floor with any of its own masks ours."""
    import mujoco

    model = RigidBodyAssembly("block")
    model.rigid_body("body").add(BoxGeometry((0.1, 0.1, 0.1)), name="cube", material=Material.STEEL)

    path = write_mjcf(_export(model, tmp_path), tmp_path / "sim")
    compiled = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(compiled)
    for _ in range(200):
        mujoco.mj_step(compiled, data)

    assert data.ncon
    assert data.contact.friction[0][0] == pytest.approx(Material.STEEL.dynamic_friction, abs=1e-3)


def test_tilting_measures_the_friction_that_was_authored(tmp_path: Path) -> None:
    """A grippier material has to hold to a steeper angle than a slippery one."""
    angles = {}
    for material in (Material.RUBBER, Material.STEEL):
        model = RigidBodyAssembly("block")
        model.rigid_body("body").add(
            BoxGeometry((0.12, 0.12, 0.06)), name="block", material=material
        )
        result = simulate_usdz(
            _export(model, tmp_path / material.name),
            tmp_path / material.name / "sim",
            seconds=6.0,
            scenario="tilt",
        )
        assert result.slip_angle is not None, result.summary()
        angles[material.name] = result.slip_angle

    assert angles["rubber"] > angles["steel"]


def test_a_tilt_run_stops_once_it_slips(tmp_path: Path) -> None:
    """Tilting past the slip angle topples the object and tells us nothing more."""
    model = RigidBodyAssembly("block")
    model.rigid_body("body").add(
        BoxGeometry((0.12, 0.12, 0.06)), name="block", material=Material.STEEL
    )

    result = simulate_usdz(
        _export(model, tmp_path), tmp_path / "sim", seconds=20.0, scenario="tilt"
    )

    assert result.slip_angle is not None
    assert result.slip_angle < 50.0
    # It is still whole and not flying: the run ended at the answer.
    assert result.residual_velocity < 5.0
    assert result.parts_stayed_together


def test_an_unknown_scenario_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown scenario"):
        simulate_usdz(_export(_hinged_box(), tmp_path), tmp_path / "sim", scenario="wobble")


def test_a_rotated_rest_pose_survives_the_translation(tmp_path: Path) -> None:
    """A joint with an rpy rotates its child; dropping that misplaces the part."""
    model = RigidBodyAssembly("tilted")
    base = model.rigid_body("base")
    base.add(BoxGeometry((0.2, 0.2, 0.05)), name="plate", material=Material.STEEL)
    arm = model.rigid_body("arm")
    arm.add(BoxGeometry((0.02, 0.02, 0.20)), name="post", material=Material.STEEL)
    model.joint(
        "mount",
        base.at(JointFrame(xyz=(0.0, 0.0, 0.025), rpy=(0.0, math.pi / 4.0, 0.0))),
        arm.at(JointFrame()),
        dofs=(),
    )
    model.articulation("main", root=base, joints=["mount"])

    write_mjcf(_export(model, tmp_path), tmp_path / "sim")
    arm_body = ET.parse(tmp_path / "sim" / "model.xml").getroot().find(".//body/body")

    assert arm_body is not None
    quaternion = arm_body.get("quat")
    assert quaternion is not None, "a rotated part must carry its orientation"
    w, _, y, _ = (float(value) for value in quaternion.split())
    # 45 degrees about Y: w = cos(22.5 deg), y = sin(22.5 deg).
    assert w == pytest.approx(math.cos(math.pi / 8), abs=1e-4)
    assert abs(y) == pytest.approx(math.sin(math.pi / 8), abs=1e-4)


def test_releasing_a_joint_produces_motion_worth_watching(tmp_path: Path) -> None:
    """Released at a limit a lid can rest against the stop; from mid-travel it swings."""
    result = simulate_usdz(
        _export(_hinged_box(), tmp_path), tmp_path / "sim", seconds=2.0, scenario="release"
    )

    assert result.trajectory is not None
    angles = [frame["dofs"]["lid_hinge"] for frame in result.trajectory.frames]
    assert max(angles) - min(angles) > 0.5  # radians
    assert result.peak_joint_speed is not None and result.peak_joint_speed > 1.0


def _hinge_with_axis(
    axis: JointAxis,
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> RigidBodyAssembly:
    return _hinged_box(axis=axis, rpy=rpy)


@pytest.mark.parametrize(
    ("axis", "expected"),
    [
        (JointAxis.ROT_X, (1.0, 0.0, 0.0)),
        (JointAxis.ROT_Y, (0.0, 1.0, 0.0)),
        (JointAxis.ROT_Z, (0.0, 0.0, 1.0)),
    ],
)
def test_each_joint_axis_survives_the_usd_to_mjcf_round_trip(
    tmp_path: Path, axis: JointAxis, expected: tuple[float, float, float]
) -> None:
    model = _hinge_with_axis(axis)
    write_mjcf(_export(model, tmp_path), tmp_path / "sim")
    joint = ET.parse(tmp_path / "sim" / "model.xml").getroot().find(".//joint[@name='lid_hinge']")

    assert joint is not None
    actual = tuple(float(value) for value in str(joint.get("axis")).split())
    assert actual == pytest.approx(expected, abs=1e-6)


def test_prismatic_travel_is_not_reported_as_part_separation(tmp_path: Path) -> None:
    model = RigidBodyAssembly("lift")
    base = model.rigid_body("base")
    base.add(
        BoxGeometry((0.10, 0.10, 0.02)),
        name="base_slab",
        material=Material.STEEL,
    )
    body = model.rigid_body("body")
    body.add(
        BoxGeometry((0.08, 0.08, 0.10)).translate(0.0, 0.0, 0.06),
        name="body_box",
        material=Material.STEEL,
    )
    model.joint(
        "slide",
        base.at(JointFrame()),
        body.at(JointFrame()),
        dofs=(JointDOF(JointAxis.TRANS_Z, limits=(0.0, 0.10)),),
    )

    result = simulate_usdz(
        _export(model, tmp_path),
        tmp_path / "sim",
        seconds=1.0,
        scenario="release",
    )

    assert result.trajectory is not None
    positions = [frame["dofs"]["slide"] for frame in result.trajectory.frames]
    assert abs(positions[0]) > 0.005
    assert result.parts_stayed_together, result.summary()


def test_simulate_reads_a_rigid_body_graph_stage(tmp_path) -> None:
    """A graph export names its scope rigid_bodies, not parts."""

    from articraft.sdk.assembly import JointAxis, JointDOF, JointFrame, RigidBodyAssembly
    from articraft.sdk.export import export_assembly

    assembly = RigidBodyAssembly("graph_crate")
    base = assembly.rigid_body("base")
    base.add(
        BoxGeometry((0.30, 0.20, 0.10)).translate(0.0, 0.0, 0.05),
        name="body",
        material=Material.HARDWOOD,
    )
    lid = assembly.rigid_body("lid")
    lid.add(
        BoxGeometry((0.30, 0.20, 0.01)).translate(0.0, 0.0, 0.005),
        name="panel",
        material=Material.STEEL,
    )
    assembly.joint(
        "lid_hinge",
        base.at(JointFrame(xyz=(0.0, -0.10, 0.10))),
        lid.at(JointFrame(xyz=(0.0, -0.10, 0.0))),
        dofs=(JointDOF(JointAxis.ROT_X, limits=(0.0, 1.5)),),
    )
    assembly.articulation("main", root=base, joints=["lid_hinge"])

    result = export_assembly(assembly, tmp_path / "out")
    simulated = simulate_usdz(result.usdz, tmp_path / "work", seconds=1.0)

    assert set(simulated.bodies) == {"base", "lid"}
    assert not simulated.fell_through_floor


def test_a_multi_dof_joint_becomes_one_mjcf_joint_per_free_axis(tmp_path) -> None:
    """MuJoCo has no six-axis joint; sibling joints compose to the same motion."""

    from articraft.sdk.assembly import JointAxis, JointDOF, JointFrame, RigidBodyAssembly
    from articraft.sdk.export import export_assembly

    assembly = RigidBodyAssembly("ball")
    post = assembly.rigid_body("post")
    post.add(BoxGeometry((0.06, 0.06, 0.06)), name="stem", material=Material.STEEL)
    head = assembly.rigid_body("head")
    head.add(BoxGeometry((0.06, 0.06, 0.06)), name="plate", material=Material.STEEL)
    assembly.joint(
        "socket",
        post.at(JointFrame(xyz=(0.0, 0.0, 0.06))),
        head.at(JointFrame()),
        dofs=tuple(
            JointDOF(axis, limits=(-0.6, 0.6))
            for axis in (JointAxis.ROT_X, JointAxis.ROT_Y, JointAxis.ROT_Z)
        ),
    )
    assembly.articulation("main", root=post, joints=["socket"])

    result = export_assembly(assembly, tmp_path / "out")
    model = write_mjcf(result.usdz, tmp_path / "work")
    root = ET.parse(model).getroot()

    # A hinge is MJCF's default joint type, so the writer omits it.
    hinges = [joint for joint in root.iter("joint") if joint.get("type") in (None, "hinge")]
    assert [joint.get("name") for joint in hinges] == ["socket", "socket_2", "socket_3"]


def test_principal_axes_reach_the_inertial_frame(tmp_path: Path) -> None:
    """USD authors diagonal inertia in the principal-axes frame; MuJoCo must too.

    Dropping the quaternion simulates a part with rotated principal axes as if
    its inertia were axis aligned.
    """

    from articraft.sdk.mass import MassProperties

    half = math.sqrt(0.5)
    model = RigidBodyAssembly("gyro")
    model.rigid_body(
        "body",
        mass_properties=MassProperties(
            mass=2.0,
            diagonal_inertia=(0.02, 0.01, 0.01),
            principal_axes=(half, 0.0, 0.0, half),  # 90 degrees about Z
        ),
    ).add(BoxGeometry((0.1, 0.1, 0.1)), name="cube", material=Material.STEEL)

    write_mjcf(_export(model, tmp_path), tmp_path / "sim")
    inertial = ET.parse(tmp_path / "sim" / "model.xml").getroot().find(".//body/inertial")

    assert inertial is not None
    quaternion = inertial.get("quat")
    assert quaternion is not None, "rotated principal axes must carry their orientation"
    w, _, _, z = (float(value) for value in quaternion.split())
    assert abs(w) == pytest.approx(half, abs=1e-4)
    assert abs(z) == pytest.approx(half, abs=1e-4)


def test_a_joint_authored_child_first_still_nests_under_the_root(tmp_path: Path) -> None:
    """``body0`` is not the parent -- the articulation root decides that.

    MuJoCo nests bodies, so a joint pointing back at the root used to make its
    own child a second root and the translation refused the whole model. A
    generated excavator hit this: its cylinder rod eyes were authored rod-first.
    """

    model = RigidBodyAssembly("reversed")
    base = model.rigid_body("base")
    base.add(BoxGeometry((0.2, 0.2, 0.05)), name="plate", material=Material.STEEL)
    arm = model.rigid_body("arm")
    arm.add(BoxGeometry((0.02, 0.02, 0.20)), name="post", material=Material.STEEL)
    # Authored child first: the arm carries body0, the base body1.
    model.joint(
        "mount",
        arm.at(JointFrame()),
        base.at(JointFrame(xyz=(0.0, 0.0, 0.025))),
        dofs=(JointDOF(JointAxis.ROT_Y, limits=(-0.5, 0.5)),),
    )
    model.articulation("main", root=base, joints=["mount"])

    write_mjcf(_export(model, tmp_path), tmp_path / "sim")
    root = ET.parse(tmp_path / "sim" / "model.xml").getroot()

    top = [body for body in root.findall(".//worldbody/body") if body.get("name") != "floor"]
    assert [body.get("name") for body in top] == ["base"]
    assert [child.get("name") for child in top[0].findall("body")] == ["arm"]


def test_a_revolute_loop_is_preserved_as_a_mujoco_constraint(tmp_path: Path) -> None:
    model = RigidBodyAssembly("parallel_hinges")
    base = model.rigid_body("base")
    base.add(BoxGeometry((0.2, 0.2, 0.05)), name="plate", material=Material.STEEL)
    arm = model.rigid_body("arm")
    arm.add(BoxGeometry((0.02, 0.02, 0.2)), name="post", material=Material.STEEL)
    tree = model.joint(
        "tree_hinge",
        base.at(),
        arm.at(),
        dofs=(JointDOF(JointAxis.ROT_Y),),
    )
    model.joint(
        "closing_hinge",
        base.at(),
        arm.at(),
        dofs=(JointDOF(JointAxis.ROT_Y),),
    )
    model.articulation("main", root=base, joints=(tree,))

    path = write_mjcf(_export(model, tmp_path), tmp_path / "sim")
    constraint = ET.parse(path).getroot().find(".//equality/connect")

    assert constraint is not None
    assert constraint.get("name") == "closing_hinge"


def test_a_fixed_loop_welds_at_the_rest_pose(tmp_path: Path) -> None:
    """A fixed loop closure must hold the pair exactly where it compiled.

    A fresh MjSpec equality starts with joint-coupling defaults in its data,
    and anything left there reads as an authored relative pose -- the weld
    then pulls toward a phantom offset instead of the rest pose. The tree
    joint masks most of the resulting motion, so the compiled constraint is
    what has to be checked: with both body frames coincident at rest, the
    relpose must be the identity.
    """

    import numpy as np

    model = RigidBodyAssembly("welded_ring")
    a = model.rigid_body("a")
    a.add(BoxGeometry((0.1, 0.1, 0.02)), name="slab", material=Material.STEEL)
    b = model.rigid_body("b")
    b.add(
        BoxGeometry((0.1, 0.1, 0.02)).translate(0.0, 0.0, 0.03),
        name="plate",
        material=Material.STEEL,
    )
    tree = model.joint("pin", a.at(), b.at(), dofs=(JointDOF(JointAxis.ROT_Z),))
    model.joint("brace", a.at(), b.at(), dofs=())
    model.articulation("main", root=a, joints=(tree,))

    path = write_mjcf(_export(model, tmp_path), tmp_path / "sim")
    compiled = mujoco.MjModel.from_xml_path(str(path))

    welds = [
        index for index in range(compiled.neq) if compiled.eq_type[index] == mujoco.mjtEq.mjEQ_WELD
    ]
    assert len(welds) == 1
    data = compiled.eq_data[welds[0]]
    assert np.allclose(data[:6], 0.0, atol=1e-9), data  # anchor and relpose offset
    assert np.allclose(data[6:10], (1.0, 0.0, 0.0, 0.0), atol=1e-9), data  # identity relpose

    result = simulate_usdz(_export(model, tmp_path / "run"), tmp_path / "run" / "sim", seconds=1.0)
    assert result.stood_up, result.summary()


def test_an_unsupported_loop_fails_before_writing_partial_mjcf(tmp_path: Path) -> None:
    model = RigidBodyAssembly("parallel_slides")
    base = model.rigid_body("base")
    base.add(BoxGeometry((0.2, 0.2, 0.05)), name="plate", material=Material.STEEL)
    carriage = model.rigid_body("carriage")
    carriage.add(BoxGeometry((0.05, 0.05, 0.05)), name="block", material=Material.STEEL)
    tree = model.joint(
        "tree_slide",
        base.at(),
        carriage.at(),
        dofs=(JointDOF(JointAxis.TRANS_X),),
    )
    model.joint(
        "closing_slide",
        base.at(),
        carriage.at(),
        dofs=(JointDOF(JointAxis.TRANS_X),),
    )
    model.articulation("main", root=base, joints=(tree,))
    output = tmp_path / "sim"

    with pytest.raises(SimulationCapabilityError, match="closing_slide"):
        write_mjcf(_export(model, tmp_path), output)

    assert not output.joinpath("model.xml").exists()


def _linked_flaps(*, follower_child_first: bool = False) -> RigidBodyAssembly:
    """Two flaps on one base, the second geared to swing against the first."""
    model = RigidBodyAssembly("linked_flaps")
    base = model.rigid_body("base")
    base.add(BoxGeometry((0.4, 0.2, 0.05)), name="plate", material=Material.STEEL)
    swing = JointDOF(JointAxis.ROT_Y, limits=(-1.0, 1.0))
    ends = {}
    for name, x in (("left", -0.15), ("right", 0.15)):
        flap = model.rigid_body(name)
        flap.add(
            BoxGeometry((0.02, 0.1, 0.2)).translate(0.0, 0.0, 0.1),
            name="panel",
            material=Material.STEEL,
        )
        ends[name] = (base.at(JointFrame(xyz=(x, 0.0, 0.03))), flap.at())
    model.joint("left_hinge", *ends["left"], dofs=swing)
    model.joint(
        "right_hinge",
        *reversed(ends["right"]) if follower_child_first else ends["right"],
        dofs=swing,
    )
    model.articulation("main", root=base)
    model.couple("right_hinge", "left_hinge", ratio=-1.0)
    return model


def test_a_coupling_becomes_a_mujoco_joint_equality(tmp_path: Path) -> None:
    path = write_mjcf(_export(_linked_flaps(), tmp_path), tmp_path / "sim")
    constraint = ET.parse(path).getroot().find(".//equality/joint")

    assert constraint is not None
    assert (constraint.get("joint1"), constraint.get("joint2")) == ("right_hinge", "left_hinge")
    assert [float(value) for value in (constraint.get("polycoef") or "").split()][:2] == [0.0, -1.0]


def test_a_coupling_across_a_reversed_joint_is_refused_not_dropped(tmp_path: Path) -> None:
    usdz = _export(_linked_flaps(follower_child_first=True), tmp_path)

    with pytest.raises(SimulationCapabilityError, match="swing free"):
        write_mjcf(usdz, tmp_path / "sim")
