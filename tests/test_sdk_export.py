from __future__ import annotations

import json
import math

import numpy as np
import pytest
import trimesh
from build123d import Box, Pos
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdValidation

import articraft.sdk.export as export_module
from articraft.sdk import (
    BoxGeometry,
    JointAxis,
    JointDOF,
    JointFrame,
    Material,
    MeshGeometry,
    RigidBodyAssembly,
)
from articraft.sdk.export import export_assembly


def test_export_writes_rigid_part_bodies_and_named_child_meshes(tmp_path) -> None:
    result = export_assembly(_hinge(), tmp_path)
    manifest = json.loads(result.manifest.read_text())
    stage = Usd.Stage.Open(str(result.usdz))

    assert result.usdz == tmp_path / "usdz" / "0000.usdz"
    assert manifest["files"] == {"usdz": "usdz/0000.usdz"}
    assert manifest["units"] == "meters"
    assert manifest["meters_per_unit"] == 1.0
    assert [shape["name"] for shape in manifest["rigid_bodies"][0]["shapes"]] == [
        "shell",
        "trim",
    ]

    assert stage.GetDefaultPrim().GetPath().pathString == "/World"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdGeom.GetStageUpAxis(stage) == "Z"

    base = stage.GetPrimAtPath("/World/hinge/rigid_bodies/base")
    assert base.GetTypeName() == "Xform"
    assert base.HasAPI(UsdPhysics.RigidBodyAPI)
    assert stage.GetPrimAtPath("/World/hinge/rigid_bodies/base/shapes").GetTypeName() == "Scope"

    shell = stage.GetPrimAtPath("/World/hinge/rigid_bodies/base/shapes/shell")
    trim = stage.GetPrimAtPath("/World/hinge/rigid_bodies/base/shapes/trim")
    assert shell.GetTypeName() == "Mesh"
    assert trim.GetTypeName() == "Mesh"
    assert tuple(
        round(float(value), 6) for value in shell.GetAttribute("primvars:displayColor").Get()[0]
    ) == (
        0.6,
        0.1,
        0.12,
    )
    assert trim.GetAttribute("primvars:displayOpacity").Get() == [0.7]

    joint_prim = stage.GetPrimAtPath("/World/hinge/joints/base_to_door")
    joint = UsdPhysics.RevoluteJoint.Get(stage, joint_prim.GetPath())
    assert joint_prim.GetAttribute("articraft:jointType").Get() == "revolute"
    assert joint.GetBody0Rel().GetTargets()[0].pathString == "/World/hinge/rigid_bodies/base"
    assert joint.GetBody1Rel().GetTargets()[0].pathString == "/World/hinge/rigid_bodies/door"
    assert joint.GetAxisAttr().Get() == "Y"
    assert _joint_axis_direction(joint) == _rpy_direction(
        (math.pi / 4.0, 0.2, 0.3), (0.0, 1.0, 0.0)
    )
    assert math.isclose(joint.GetUpperLimitAttr().Get(), math.degrees(1.57), abs_tol=1e-5)


@pytest.mark.parametrize("crease", [0.0, math.pi])
def test_export_keeps_vertex_order_and_normal_interpolation(tmp_path, crease: float) -> None:
    model = RigidBodyAssembly("sample")
    box = BoxGeometry((0.2, 0.3, 0.75)).translate(-0.125, 0.1, -0.02)
    geometry = MeshGeometry(box.vertices, box.faces, normal_crease_angle=crease)
    model.rigid_body("body").add(geometry, name="block")
    result = export_assembly(model, tmp_path)
    stage = Usd.Stage.Open(str(result.usdz))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/sample/rigid_bodies/body/shapes/block"))
    source = geometry.to_trimesh()
    points = np.asarray(source.vertices, dtype=np.float32)
    np.testing.assert_array_equal(mesh.GetPointsAttr().Get(), points)
    np.testing.assert_array_equal(mesh.GetFaceVertexCountsAttr().Get(), [3] * len(source.faces))
    np.testing.assert_array_equal(mesh.GetFaceVertexIndicesAttr().Get(), source.faces.ravel())
    np.testing.assert_array_equal(mesh.GetExtentAttr().Get(), [points.min(0), points.max(0)])
    if crease == 0:
        assert mesh.GetNormalsInterpolation() == "faceVarying"
        normals = np.repeat(source.face_normals, 3, axis=0)
    else:
        assert mesh.GetNormalsInterpolation() == "vertex"
        normals = source.vertex_normals
    np.testing.assert_array_equal(mesh.GetNormalsAttr().Get(), normals.astype(np.float32))


def test_crease_normals_keep_face_order_at_a_fan_and_its_rim() -> None:
    mesh = trimesh.creation.cylinder(radius=0.1, height=0.15, sections=65)
    normals, interpolation = export_module._normal_data(mesh, math.pi / 4)
    assert interpolation == "faceVarying"
    for index, vertex in enumerate(mesh.faces.ravel()):
        own = mesh.face_normals[index // 3]
        neighbors = mesh.vertex_faces[vertex]
        faces = neighbors[neighbors >= 0]
        smooth = faces[mesh.face_normals[faces] @ own >= math.cos(math.pi / 4)]
        weighted = mesh.face_normals[smooth].T @ mesh.area_faces[smooth]
        np.testing.assert_allclose(normals[index], weighted / np.linalg.norm(weighted), atol=1e-7)


def test_export_preserves_numbered_usdz_outputs(tmp_path) -> None:
    first = export_assembly(_hinge(), tmp_path)
    second = export_assembly(_hinge(), tmp_path)

    assert first.usdz.name == "0000.usdz"
    assert second.usdz.name == "0001.usdz"
    assert first.usdz.exists()
    assert second.usdz.exists()


def test_export_failure_cleans_temporary_package_and_preserves_prior_result(
    monkeypatch, tmp_path
) -> None:
    first = export_assembly(_hinge(), tmp_path)
    manifest_before = first.manifest.read_bytes()
    validate_usdz = export_module._validate_usdz

    def fail_validation(_path) -> None:
        raise RuntimeError("injected package validation failure")

    monkeypatch.setattr(export_module, "_validate_usdz", fail_validation)
    with pytest.raises(RuntimeError, match="injected"):
        export_assembly(_hinge(), tmp_path)

    assert first.manifest.read_bytes() == manifest_before
    assert sorted(path.name for path in first.usdz.parent.glob("*.usdz")) == ["0000.usdz"]
    assert not list(tmp_path.rglob("*.tmp"))
    assert not list(tmp_path.rglob("*.tmp.usdz"))

    monkeypatch.setattr(export_module, "_validate_usdz", validate_usdz)
    assert export_assembly(_hinge(), tmp_path).usdz.name == "0001.usdz"


def test_exported_package_passes_openusd_validators(tmp_path) -> None:
    stage = Usd.Stage.Open(str(export_assembly(_hinge(), tmp_path).usdz))
    validators = UsdValidation.ValidationRegistry().GetOrLoadValidatorsByName(
        [
            "usdUtilsValidators:UsdzPackageValidator",
            "usdGeomValidators:StageMetadataChecker",
            "usdValidation:CompositionErrorTest",
            "usdPhysicsValidators:RigidBodyChecker",
            "usdPhysicsValidators:PhysicsJointChecker",
            "usdPhysicsValidators:ArticulationChecker",
        ]
    )
    assert UsdValidation.ValidationContext(validators).Validate(stage) == []


def test_export_supports_every_articulation_type_and_matching_joint_frames(tmp_path) -> None:
    model = RigidBodyAssembly("motions")
    root = model.rigid_body("root")
    root.add(Box(0.1, 0.1, 0.1), name="body")
    fixed_part = model.rigid_body("fixed")
    fixed_part.add(Box(0.1, 0.1, 0.1), name="body")
    hinge = model.rigid_body("hinge")
    hinge.add(Box(0.1, 0.1, 0.1), name="body")
    rotor = model.rigid_body("rotor")
    rotor.add(Box(0.1, 0.1, 0.1), name="body")
    slider = model.rigid_body("slider")
    slider.add(Box(0.1, 0.1, 0.1), name="body")
    model.joint(
        "fixed_mount",
        root.at(JointFrame()),
        fixed_part.at(JointFrame()),
        dofs=(),
    )
    model.joint(
        "hinge_joint",
        fixed_part.at(JointFrame()),
        hinge.at(JointFrame()),
        dofs=(JointDOF(JointAxis.ROT_Z, limits=(-0.5, 0.75)),),
    )
    model.joint(
        "rotor_joint",
        hinge.at(JointFrame()),
        rotor.at(JointFrame()),
        dofs=(JointDOF(JointAxis.ROT_Y),),
    )
    # A diagonal travel direction is carried by the frame's rotation: yaw 45
    # degrees so the joint's own X points along the old (1, 1, 0).
    model.joint(
        "slider_joint",
        rotor.at(JointFrame(xyz=(0.1, 0.2, 0.3), rpy=(0.0, 0.1, math.pi / 4.0))),
        slider.at(JointFrame()),
        dofs=(JointDOF(JointAxis.TRANS_X, limits=(-0.1, 0.2)),),
    )

    stage = Usd.Stage.Open(str(export_assembly(model, tmp_path).usdz))
    joints = {
        "fixed_mount": UsdPhysics.FixedJoint.Get(stage, "/World/motions/joints/fixed_mount"),
        "hinge_joint": UsdPhysics.RevoluteJoint.Get(stage, "/World/motions/joints/hinge_joint"),
        "rotor_joint": UsdPhysics.RevoluteJoint.Get(stage, "/World/motions/joints/rotor_joint"),
        "slider_joint": UsdPhysics.PrismaticJoint.Get(stage, "/World/motions/joints/slider_joint"),
    }

    assert joints["hinge_joint"].GetLowerLimitAttr().Get() == pytest.approx(
        math.degrees(-0.5), abs=1e-5
    )
    assert joints["hinge_joint"].GetUpperLimitAttr().Get() == pytest.approx(
        math.degrees(0.75), abs=1e-5
    )
    assert not joints["rotor_joint"].GetLowerLimitAttr().HasAuthoredValueOpinion()
    assert not joints["rotor_joint"].GetUpperLimitAttr().HasAuthoredValueOpinion()
    assert joints["slider_joint"].GetLowerLimitAttr().Get() == pytest.approx(-0.1)
    assert joints["slider_joint"].GetUpperLimitAttr().Get() == pytest.approx(0.2)
    for joint in joints.values():
        _assert_joint_frames_meet(stage, joint)


def test_reserved_and_shared_names_do_not_corrupt_the_stage(tmp_path) -> None:
    """Names are labels, never structure.

    An assembly named after the physics scene prim must not replace it, a
    body named after a structural scope must not confuse the audit, and two
    same-named material variants must keep their own friction.
    """

    model = RigidBodyAssembly("physicsScene")
    slick = Material.STEEL.but(friction=(0.05, 0.02))
    base = model.rigid_body("joints")
    base.add(Box(0.1, 0.1, 0.1), name="body", material=Material.STEEL)
    child = model.rigid_body("rigid_bodies")
    child.add(Box(0.1, 0.1, 0.1), name="body", material=slick)
    model.joint(
        "shapes",
        base.at(JointFrame(xyz=(0.0, 0.0, 0.2))),
        child.at(),
        dofs=(JointDOF(JointAxis.ROT_Z),),
    )
    model.articulation("main", root=base, joints=["shapes"])

    result = export_assembly(model, tmp_path)

    stage = Usd.Stage.Open(str(result.usdz))
    scene = stage.GetPrimAtPath("/World/physicsScene")
    assert scene.IsA(UsdPhysics.Scene)
    frictions = sorted(
        prim.GetAttribute("physics:staticFriction").Get()
        for prim in stage.Traverse()
        if prim.GetAttribute("physics:staticFriction").HasAuthoredValueOpinion()
    )
    steel_friction = Material.STEEL.friction
    assert steel_friction is not None
    assert frictions == pytest.approx([0.05, steel_friction[0]])


def _hinge() -> RigidBodyAssembly:
    model = RigidBodyAssembly("hinge")
    base = model.rigid_body("base")
    base.add(Box(1.0, 1.0, 0.2), name="shell", color=(0.6, 0.1, 0.12))
    base.add(
        BoxGeometry((0.2, 0.2, 0.04)).translate(0.0, 0.0, 0.12),
        name="trim",
        color=(0.8, 0.8, 0.82, 0.7),
    )
    door = model.rigid_body("door")
    door.add(Pos(Z=0.5) * Box(0.8, 0.1, 1.0), name="panel", color=(0.2, 0.35, 0.8))
    # The old (0, 1, 1) hinge axis is a 45 degree roll about X, after which the
    # hinge turns about the frame's own Y.
    model.joint(
        "base_to_door",
        base.at(JointFrame(xyz=(0.0, 0.0, 0.2), rpy=(math.pi / 4.0, 0.2, 0.3))),
        door.at(JointFrame()),
        dofs=(JointDOF(JointAxis.ROT_Y, limits=(0.0, 1.57)),),
    )
    model.articulation("main", root=base, joints=["base_to_door"])
    return model


def _joint_axis_direction(joint: UsdPhysics.RevoluteJoint) -> tuple[float, float, float]:
    """Where the hinge axis points in the parent body, per the exported frame."""

    matrix = Gf.Matrix4d(1.0)
    matrix.SetRotate(joint.GetLocalRot0Attr().Get())
    axis = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[
        joint.GetAxisAttr().Get()
    ]
    return _rounded(matrix.TransformDir(Gf.Vec3d(*axis)).GetNormalized())


def _rpy_direction(
    rpy: tuple[float, float, float], axis: tuple[float, float, float]
) -> tuple[float, float, float]:
    """The same direction, built from the rpy the model authored."""

    roll, pitch, yaw = rpy
    matrix = Gf.Matrix4d(1.0)
    for angle, about in ((roll, (1, 0, 0)), (pitch, (0, 1, 0)), (yaw, (0, 0, 1))):
        turn = Gf.Matrix4d(1.0)
        turn.SetRotate(Gf.Rotation(Gf.Vec3d(*about), math.degrees(angle)))
        matrix = matrix * turn
    return _rounded(matrix.TransformDir(Gf.Vec3d(*axis)).GetNormalized())


def _rounded(vector) -> tuple[float, float, float]:
    return (round(float(vector[0]), 6), round(float(vector[1]), 6), round(float(vector[2]), 6))


def _assert_joint_frames_meet(stage: Usd.Stage, joint) -> None:
    positions = []
    directions = []
    for relation, position_attr, rotation_attr in (
        (joint.GetBody0Rel(), joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
        (joint.GetBody1Rel(), joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr()),
    ):
        body = stage.GetPrimAtPath(relation.GetTargets()[0])
        body_world = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()  # pyright: ignore[reportAttributeAccessIssue]
        )
        positions.append(body_world.Transform(Gf.Vec3d(position_attr.Get())))
        local_rotation = Gf.Matrix4d(1.0)
        local_rotation.SetRotate(rotation_attr.Get())
        directions.append(
            body_world.TransformDir(
                local_rotation.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))
            ).GetNormalized()
        )
    assert tuple(positions[0]) == pytest.approx(tuple(positions[1]), abs=1e-6)
    assert tuple(directions[0]) == pytest.approx(tuple(directions[1]), abs=1e-6)
