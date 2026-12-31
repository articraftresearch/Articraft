"""Publish rigid body assemblies as validated USDZ packages."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import trimesh
import xatlas
from PIL import Image
from pxr import (  # pyright: ignore[reportAttributeAccessIssue]
    Gf,
    Kind,
    Sdf,
    Tf,
    Usd,
    UsdGeom,
    UsdPhysics,
    UsdShade,  # pyright: ignore[reportAttributeAccessIssue]
    UsdUtils,
    UsdValidation,
    Vt,
)

from articraft.sdk import ambientcg, bodies
from articraft.sdk._bake import bake_texture
from articraft.sdk._mesh.core import MeshGeometry, geometry_to_trimesh
from articraft.sdk.assembly import (
    WORLD,
    Joint,
    JointAxis,
    JointFrame,
    ResolvedRigidBodyAssembly,
    RigidBodyAssembly,
)
from articraft.sdk.bodies import RigidBody
from articraft.sdk.look import Look
from articraft.sdk.mass import ResolvedMass, resolve_mass
from articraft.sdk.materials import Material, is_library_material
from articraft.sdk.physics import BodyState, PhysicsScene
from articraft.sdk.testing import DEFAULT_MESH_TOLERANCE

__all__ = [
    "AssemblyExportAudit",
    "AssemblyExportResult",
    "TextureExportReport",
    "export_assembly",
]


@dataclass(frozen=True)
class TextureExportReport:
    """Track optional ambientCG requests and successes separately from local artwork."""

    requested_shapes: int = 0
    textured_shapes: int = 0
    errors: tuple[str, ...] = ()
    painted_shapes: int = 0


@dataclass(frozen=True)
class AssemblyExportAudit:
    rigid_body_count: int
    shape_count: int
    joint_count: int
    articulation_count: int
    triangle_count: int
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]]
    meshes_with_normals: int
    material_bindings: int


@dataclass(frozen=True)
class AssemblyExportResult:
    root: Path
    manifest: Path
    usdz: Path
    textures: TextureExportReport
    audit: AssemblyExportAudit


@dataclass
class _SourceGeometry:
    """One export, including any meshes and masses checked by the compiler."""

    tolerance: float = DEFAULT_MESH_TOLERANCE
    measured: dict[tuple[str, str], trimesh.Trimesh] = field(default_factory=dict)
    masses: dict[str, ResolvedMass] = field(default_factory=dict)
    triangles: dict[tuple[str, str], int] = field(default_factory=dict)
    bounds: list[np.ndarray] = field(default_factory=list)

    def meshes(self, part: RigidBody, transform: np.ndarray) -> dict[str, trimesh.Trimesh]:
        meshes = {}
        for shape in part._iter_shapes():
            mesh = self.measured.get((part.name, shape.name))
            if mesh is None:
                mesh = geometry_to_trimesh(shape.geometry, self.tolerance)
            meshes[shape.name] = mesh
            self.triangles[part.name, shape.name] = len(mesh.faces)
            points = trimesh.transformations.transform_points(mesh.vertices, transform)
            self.bounds.append(np.asarray(_point_bounds(points)))
        return meshes


@dataclass
class _TextureResolver:
    """Each ambientCG asset, fetched once."""

    resolved: dict[str, ambientcg.TextureSet | None] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    def resolve(self, asset: str) -> ambientcg.TextureSet | None:
        if asset not in self.resolved:
            try:
                self.resolved[asset] = ambientcg.fetch_texture_set(asset)
            except Exception as exc:
                self.resolved[asset] = None
                self.errors[asset] = f"{asset}: {type(exc).__name__}: {exc}"
        return self.resolved[asset]


def export_assembly(
    assembly: RigidBodyAssembly,
    output_dir: Path | str,
    *,
    mesh_tolerance: float = DEFAULT_MESH_TOLERANCE,
    textured: bool = False,
) -> AssemblyExportResult:
    """Publish a rigid-body graph as a validated USDZ package and manifest v2."""

    return _export_assembly(
        assembly, output_dir, _SourceGeometry(mesh_tolerance), textured=textured
    )


def _export_assembly(
    assembly: RigidBodyAssembly,
    output_dir: Path | str,
    source: _SourceGeometry,
    *,
    textured: bool = False,
) -> AssemblyExportResult:
    if not isinstance(assembly, RigidBodyAssembly):
        raise TypeError("export_assembly requires a RigidBodyAssembly")
    resolved = assembly.resolve()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    usdz = _next_usdz_path(root / "usdz")
    manifest = root / "model.json"
    manifest_temp = manifest.with_name(f".{manifest.name}.tmp")
    try:
        texture_report, masses = _write_assembly_usdz(
            resolved,
            usdz,
            source,
            textured=textured,
        )
        audit = _audit_assembly_usdz(resolved, usdz, source)
        payload = _assembly_to_payload(resolved, masses) | {
            "files": {"usdz": usdz.relative_to(root).as_posix()}
        }
        manifest_temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        manifest_temp.replace(manifest)
    except BaseException:
        usdz.unlink(missing_ok=True)
        raise
    finally:
        manifest_temp.unlink(missing_ok=True)
    return AssemblyExportResult(
        root=root,
        manifest=manifest,
        usdz=usdz,
        textures=texture_report,
        audit=audit,
    )


def _next_usdz_path(usdz_dir: Path) -> Path:
    indexes = [int(path.stem) for path in usdz_dir.glob("*.usdz") if path.stem.isdigit()]
    return usdz_dir / f"{(max(indexes) + 1) if indexes else 0:04d}.usdz"


def _write_scene(stage: Usd.Stage, path: str, scene: PhysicsScene) -> None:
    """Author the one physics scene the whole stage is simulated in.

    There is exactly one, so no body needs a simulation owner relationship: a
    simulator that finds a single scene uses it for everything.
    """

    usd_scene = UsdPhysics.Scene.Define(stage, path)
    usd_scene.CreateGravityDirectionAttr(Gf.Vec3f(*scene.direction))
    usd_scene.CreateGravityMagnitudeAttr(scene.magnitude)


def _write_body_state(rigid_body, state: BodyState) -> None:
    """Author how the part starts, on the RigidBodyAPI already applied to it.

    USD measures angular velocity in degrees per second; the SDK uses radians
    everywhere, as it does for revolute joint limits.
    """

    rigid_body.CreateRigidBodyEnabledAttr(state.enabled)
    rigid_body.CreateKinematicEnabledAttr(state.kinematic)
    rigid_body.CreateStartsAsleepAttr(state.starts_asleep)
    rigid_body.CreateVelocityAttr(Gf.Vec3f(*state.linear_velocity))
    rigid_body.CreateAngularVelocityAttr(
        Gf.Vec3f(*(math.degrees(value) for value in state.angular_velocity))
    )


def _write_assembly_usdz(
    resolved: ResolvedRigidBodyAssembly,
    path: Path,
    source: _SourceGeometry,
    *,
    textured: bool = False,
) -> tuple[TextureExportReport, dict[str, dict[str, object]]]:
    if source.tolerance <= 0.0 or not math.isfinite(source.tolerance):
        raise ValueError("mesh_tolerance must be a positive finite number")

    with tempfile.TemporaryDirectory(prefix="mini-articraft-usd-") as temp_dir:
        stage_path = Path(temp_dir) / "model.usdc"
        stage = Usd.Stage.CreateNew(str(stage_path))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)  # pyright: ignore[reportAttributeAccessIssue]
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        _write_scene(stage, "/World/physicsScene", resolved.scene)
        # The scene owns /World/physicsScene; an assembly named the same way
        # would silently re-type that prim and ship a stage with no physics
        # scene at all. Step aside instead -- the authored name still travels
        # on the articraft:name attribute and in the manifest.
        assembly_name = _safe_name(resolved.name)
        while stage.GetPrimAtPath(f"/World/{assembly_name}"):
            assembly_name = f"{assembly_name}_assembly"
        assembly_path = f"/World/{assembly_name}"
        assembly_prim = UsdGeom.Xform.Define(stage, assembly_path).GetPrim()
        Usd.ModelAPI(assembly_prim).SetKind(Kind.Tokens.assembly)
        _attrs(assembly_prim, {"name": resolved.name, "units": "meters", "schemaVersion": 2})

        transforms = resolved.world_transforms()
        body_paths, texture_report, masses = _write_body_geometry(
            stage,
            f"{assembly_path}/rigid_bodies",
            resolved.rigid_bodies,
            transforms,
            source,
            textured=textured,
            asset_dir=Path(temp_dir),
        )
        joint_paths = _write_graph_joints(
            stage,
            f"{assembly_path}/joints",
            resolved,
            body_paths,
        )
        _write_articulation_roots(resolved, body_paths, joint_paths, stage)

        path.parent.mkdir(parents=True, exist_ok=True)
        stage.GetRootLayer().Save()
        _validate_stage(stage)
        temp_path = path.with_name(f".{path.stem}.tmp.usdz")
        temp_path.unlink(missing_ok=True)
        try:
            if not UsdUtils.CreateNewUsdzPackage(str(stage_path), str(temp_path)):
                raise RuntimeError(f"failed to create USDZ package: {path}")
            _validate_usdz(temp_path)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return texture_report, masses


def _write_body_geometry(
    stage: Usd.Stage,
    scope_path: str,
    bodies,
    transforms: dict[str, np.ndarray],
    source: _SourceGeometry,
    *,
    textured: bool = False,
    asset_dir: Path | None = None,
) -> tuple[dict[str, str], TextureExportReport, dict[str, dict[str, object]]]:
    UsdGeom.Scope.Define(stage, scope_path)
    safe_part_names = _safe_name_map(part.name for part in bodies)
    paths: dict[str, str] = {}
    masses: dict[str, dict[str, object]] = {}
    resolver = _TextureResolver() if textured else None
    # Contact behavior is a property of the substance, so one prim per material
    # is shared by every collider made of it.
    # A sibling of parts and joints, not a child of parts: these are shared by the
    # whole object rather than belonging to any one rigid body.
    physics_materials_path = f"{scope_path.rsplit('/', 1)[0]}/physics_materials"
    # The same Look used by several shapes should be one prim, so a
    # named appearance can be attached across shapes and parts.
    appearances_path = f"{scope_path.rsplit('/', 1)[0]}/appearances"
    shared_appearances: dict[Look, str] = {}
    # Keyed by Material value, not name: STEEL and STEEL.but(friction=...)
    # share a name but are different substances, and must not share friction.
    shared_physics: dict[Material, str] = {}
    requested_shapes = 0
    textured_shapes = 0
    painted_shapes = 0

    for part in bodies:
        part_path = f"{scope_path}/{safe_part_names[part.name]}"
        paths[part.name] = part_path
        part_prim = UsdGeom.Xform.Define(stage, part_path).GetPrim()
        _attrs(part_prim, {"name": part.name})
        _write_body_state(UsdPhysics.RigidBodyAPI.Apply(part_prim), part.body_state)
        meshes = source.meshes(part, transforms[part.name])
        resolved_mass = source.masses.get(part.name) or _resolve_part_mass(part, meshes)
        if resolved_mass is not None:
            _write_mass(part_prim, resolved_mass)
            masses[part.name] = _mass_entry(part, resolved_mass)
        UsdGeom.Xformable(part_prim).AddTransformOp().Set(_gf_matrix(transforms[part.name]))

        shapes_path = f"{part_path}/shapes"
        UsdGeom.Scope.Define(stage, shapes_path)
        materials_path = f"{part_path}/materials"
        shape_entries = list(part._iter_shapes())
        safe_shape_names = _safe_name_map(shape.name for shape in shape_entries)
        # Only textured shapes write per-part materials; untextured display
        # materials live in the shared /appearances scope.
        if textured or any(shape.textures for shape in shape_entries):
            UsdGeom.Scope.Define(stage, materials_path)
        for shape in shape_entries:
            trimesh_obj = meshes[shape.name]
            safe_shape = safe_shape_names[shape.name]
            mesh_path = f"{shapes_path}/{safe_shape}"
            material_path = f"{materials_path}/{safe_shape}"

            look = shape.look
            selection = None
            if resolver and look and look.texture is not None and not shape.textures:
                requested_shapes += 1
                selection = resolver.resolve(look.texture)
            if selection is not None and look is not None and asset_dir is not None:
                _write_textured_shape(
                    stage,
                    mesh_path,
                    material_path,
                    shape,
                    selection,
                    look,
                    asset_dir,
                    trimesh_obj,
                )
                _write_physics_material(
                    stage,
                    UsdGeom.Mesh.Get(stage, mesh_path),  # pyright: ignore[reportAttributeAccessIssue]
                    shape.surface_material,
                    physics_materials_path,
                    shared_physics,
                )
                textured_shapes += 1
                continue

            normals, normal_interpolation = _normal_data(
                trimesh_obj,
                _normal_crease_angle(shape.geometry),
            )
            mesh = _write_mesh(
                stage,
                mesh_path,
                trimesh_obj.vertices,
                trimesh_obj.faces,
                normals,
                normal_interpolation,
            )
            _attrs(mesh.GetPrim(), {"name": shape.name, **_substance_attrs(shape)})
            _write_collision(mesh, trimesh_obj)
            _write_physics_material(
                stage, mesh, shape.surface_material, physics_materials_path, shared_physics
            )
            if look is not None:
                # displayColor stays as a fallback for renderers that ignore
                # UsdShade; the bound UsdPreviewSurface carries the full surface.
                mesh.CreateDisplayColorAttr([Gf.Vec3f(*look.color[:3])])
                mesh.CreateDisplayOpacityAttr([look.opacity])
                if shape.textures:
                    assert asset_dir is not None
                    baked = bake_texture(trimesh_obj, shape.textures, look.color)
                    path = asset_dir / f"paint_{painted_shapes}.png"
                    Image.fromarray(baked.pixels).save(path)
                    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(  # pyright: ignore[reportAttributeAccessIssue]
                        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
                    )
                    primvar.Set(Vt.Vec2fArray.FromNumpy(baked.uv.reshape(-1, 2)))  # pyright: ignore[reportAttributeAccessIssue]
                    # The atlas already includes the base color beneath transparent pixels.
                    look = look.but(color=(1, 1, 1, look.opacity))
                    maps = ambientcg.TextureSet(path.stem, str(baked.pixels.shape[0]), path)
                    _bind_textured_material(stage, mesh, material_path, maps, look, asset_dir)
                    _attrs(mesh.GetPrim(), {"material:textured": 1.0})
                    painted_shapes += 1
                else:
                    _bind_shared_appearance(stage, mesh, look, appearances_path, shared_appearances)
                _attrs(mesh.GetPrim(), _look_attrs(look))
    errors = tuple(resolver.errors.values()) if resolver is not None else ()
    return (
        paths,
        TextureExportReport(
            requested_shapes=requested_shapes,
            textured_shapes=textured_shapes,
            painted_shapes=painted_shapes,
            errors=errors,
        ),
        masses,
    )


def _write_textured_shape(
    stage: Usd.Stage,
    mesh_path: str,
    material_path: str,
    shape,
    texture_set,
    look: Look,
    asset_dir: Path,
    trimesh_obj: trimesh.Trimesh,
) -> None:
    points, faces, uvs, normals = _unwrap_mesh(
        trimesh_obj,
        _normal_crease_angle(shape.geometry),
    )
    mesh = _write_mesh(stage, mesh_path, points, faces, normals, UsdGeom.Tokens.vertex)
    _write_collision(mesh, trimesh_obj)
    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(  # pyright: ignore[reportAttributeAccessIssue]
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    primvar.Set(Vt.Vec2fArray.FromNumpy(uvs))  # pyright: ignore[reportAttributeAccessIssue]

    tint = look.color[:3]
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*tint)])
    mesh.CreateDisplayOpacityAttr([look.opacity])
    _bind_textured_material(stage, mesh, material_path, texture_set, look, asset_dir)
    _attrs(mesh.GetPrim(), {"name": shape.name, **_substance_attrs(shape)})
    # The viewer keeps USDLoader's texture maps and layers the authored tint +
    # metalness on top (see viewer.html); these attrs carry that intent.
    _attrs(
        mesh.GetPrim(),
        {
            "material:metallic": look.metallic,
            "material:roughness": look.roughness,
            "material:baseColor": Gf.Vec3d(*tint),
            "material:opacity": look.opacity,
            "material:textured": 1.0,
        },
    )


def _unwrap_mesh(
    trimesh_obj,
    crease_angle: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a UV atlas while preserving source normals across seam vertices."""

    vertices = np.asarray(trimesh_obj.vertices)
    faces = np.asarray(trimesh_obj.faces)
    source_normals, interpolation = _normal_data(trimesh_obj, crease_angle)
    if interpolation == UsdGeom.Tokens.faceVarying:
        vertices = vertices[faces].reshape((-1, 3))
        source_normals = source_normals.reshape((-1, 3))
        faces = np.arange(len(vertices), dtype=np.int32).reshape((-1, 3))
    vertex_map, faces, uvs = xatlas.parametrize(vertices, faces)
    return (
        vertices[vertex_map].astype(np.float32),
        np.asarray(faces, dtype=np.int32),
        np.asarray(uvs, dtype=np.float32),
        source_normals[vertex_map].astype(np.float32),
    )


def _bind_textured_material(
    stage: Usd.Stage,
    mesh: UsdGeom.Mesh,
    material_path: str,
    texture_set,
    look: Look,
    asset_dir: Path,
) -> None:
    local: dict[str, str] = {}
    for channel, source in texture_set.maps().items():
        destination = asset_dir / source.name
        if not destination.exists():
            shutil.copyfile(source, destination)
        local[channel] = source.name

    material = UsdShade.Material.Define(stage, material_path)
    surface = UsdShade.Shader.Define(stage, f"{material_path}/surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(0)

    reader = UsdShade.Shader.Define(stage, f"{material_path}/stReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    st_output = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def texture(name: str, filename: str, colorspace: str) -> UsdShade.Shader:
        node = UsdShade.Shader.Define(stage, f"{material_path}/{name}")
        node.CreateIdAttr("UsdUVTexture")
        node.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{filename}")
        node.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_output)
        node.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        node.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        node.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
        return node

    diffuse = texture("diffuseTex", local["base_color"], "sRGB")
    diffuse.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(*look.color)  # pyright: ignore[reportAttributeAccessIssue]
    )
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        diffuse.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    if look.opacity < 1.0:
        surface.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(look.opacity)
    if "roughness" in local:
        rough = texture("roughTex", local["roughness"], "raw")
        rough.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*([look.roughness] * 4))  # pyright: ignore[reportAttributeAccessIssue]
        )
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
            rough.CreateOutput("r", Sdf.ValueTypeNames.Float)
        )
    else:
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(look.roughness)
    if look.emissive is not None:
        surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*look.emissive)
        )
    if "normal" in local:
        normal = texture("normalTex", local["normal"], "raw")
        normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(2, 2, 2, 1)  # pyright: ignore[reportAttributeAccessIssue]
        )
        normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(-1, -1, -1, 0)  # pyright: ignore[reportAttributeAccessIssue]
        )
        surface.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
            normal.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
    if look.metallic > 0.0 and "metalness" in local:
        metal = texture("metalTex", local["metalness"], "raw")
        metal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*([look.metallic] * 4))  # pyright: ignore[reportAttributeAccessIssue]
        )
        surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(
            metal.CreateOutput("r", Sdf.ValueTypeNames.Float)
        )
    else:
        surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(look.metallic)

    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _bind_shared_appearance(
    stage: Usd.Stage,
    mesh: UsdGeom.Mesh,
    look: Look,
    scope_path: str,
    shared: dict[Look, str],
) -> None:
    """Bind the mesh to a prim for this appearance, defining it only once."""

    path = shared.get(look)
    if path is None:
        UsdGeom.Scope.Define(stage, scope_path)
        path = f"{scope_path}/appearance_{len(shared)}"
        _bind_look(stage, mesh, path, look)
        shared[look] = path
        return
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material.Get(stage, path))


def _bind_look(
    stage: Usd.Stage,
    mesh: UsdGeom.Mesh,
    material_path: str,
    look: Look,
) -> None:
    usd_material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f"{material_path}/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    red, green, blue, alpha = look.color
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(red, green, blue))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(look.metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(look.roughness)
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(0)
    if alpha < 1.0:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(alpha)
    if look.emissive is not None:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*look.emissive)
        )
    usd_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(usd_material)


def _substance_attrs(shape) -> dict[str, object]:
    """What the shape is made of, recorded on the prim for viewers and tools."""

    values: dict[str, object] = {}
    if shape.material is not None:
        values["material"] = shape.material.name
    if shape.coating is not None:
        values["coating"] = _coating_name(shape.coating)
    return values


def _coating_name(coating: Material | Look) -> str:
    return "paint" if isinstance(coating, Look) else coating.name


def _look_attrs(look: Look) -> dict[str, object]:
    red, green, blue, alpha = look.color
    values: dict[str, object] = {
        "material:metallic": look.metallic,
        "material:roughness": look.roughness,
        "material:baseColor": Gf.Vec3d(red, green, blue),
        "material:opacity": alpha,
    }
    if look.emissive is not None:
        values["material:emissive"] = Gf.Vec3d(*look.emissive)
    return values


def _resolve_part_mass(part: RigidBody, meshes: dict[str, trimesh.Trimesh]) -> ResolvedMass | None:
    """Measure the part's mass once, for both the USD prim and the manifest."""

    shapes_have_material = all(shape.material is not None for shape in part._iter_shapes())
    if part.mass_properties is None and not shapes_have_material:
        # Nothing to weigh with: mass stays absent rather than invented.
        return None
    shapes = [(meshes[shape.name], shape.material) for shape in part._iter_shapes()]
    return resolve_mass(part.mass_properties, shapes, part_name=part.name)


def _mass_entry(part, resolved: ResolvedMass) -> dict[str, object]:
    """The manifest view of a resolved mass, for the viewer."""

    # Materials live on the shapes now, so a part reports the ones it is made of
    # rather than a single name it no longer has.
    materials = sorted(
        {shape.material.name for shape in part._iter_shapes() if shape.material is not None}
    )
    overrides = part.mass_properties
    return {
        "kilograms": round(resolved.mass, 6),
        "materials": materials,
        "density": None if overrides is None else overrides.density,
        "center_of_mass": [round(value, 6) for value in resolved.center_of_mass],
        "diagonal_inertia": [round(value, 9) for value in resolved.diagonal_inertia],
    }


def _write_mass(part_prim: Usd.Prim, resolved: ResolvedMass) -> None:
    """Author UsdPhysics.MassAPI from already-resolved mass values."""

    mass_api = UsdPhysics.MassAPI.Apply(part_prim)  # pyright: ignore[reportAttributeAccessIssue]
    mass_api.CreateMassAttr(float(resolved.mass))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*resolved.center_of_mass))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*resolved.diagonal_inertia))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(*resolved.principal_axes))


def _write_collision(mesh: UsdGeom.Mesh, source: trimesh.Trimesh) -> None:
    """Make the shape's visible geometry its collider.

    Collision geometry is one-to-one with display geometry: what you see is what
    the simulator touches. Generating a separate, cheaper collider (a convex
    decomposition, a fitted proxy) is a job for a dedicated backend, not for the
    author of the model.

    The approximation is chosen from the mesh rather than declared. Engines
    generally cannot simulate a moving body against raw triangles, and a convex
    shape is both cheaper and exact as a hull, so only genuinely concave geometry
    pays for a decomposition.
    """

    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)  # pyright: ignore[reportAttributeAccessIssue]
    mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(prim)  # pyright: ignore[reportAttributeAccessIssue]
    mesh_collision.CreateApproximationAttr(_collision_approximation(source))


def _write_physics_material(
    stage: Usd.Stage,
    mesh: UsdGeom.Mesh,
    material: Material | None,
    scope_path: str,
    shared: dict[Material, str],
) -> None:
    """Bind how this collider behaves on contact, from what the shape is made of.

    Friction and restitution are surface properties, so they bind per collider
    rather than per part: a steel frame on rubber feet grips through the feet.
    Materials are shared, so every steel collider in the object points at one
    prim. A shape with no material gets none, and the engine applies its default.
    """

    if material is None or material.friction is None:
        # No friction authored means we do not know it; the engine's default is
        # a better answer than a number we invented.
        return
    path = shared.get(material)
    if path is None:
        UsdGeom.Scope.Define(stage, scope_path)
        # Prim names come from the material name, but identity comes from the
        # material value: same-named variants get numbered siblings instead
        # of silently inheriting the first variant's friction.
        base = _safe_name(material.name)
        path = f"{scope_path}/{base}"
        serial = 1
        while stage.GetPrimAtPath(path):
            serial += 1
            path = f"{scope_path}/{base}_{serial}"
        usd_material = UsdShade.Material.Define(stage, path)
        physics = UsdPhysics.MaterialAPI.Apply(usd_material.GetPrim())  # pyright: ignore[reportAttributeAccessIssue]
        static, dynamic = material.friction
        physics.CreateStaticFrictionAttr(static)
        physics.CreateDynamicFrictionAttr(dynamic)
        if material.restitution is not None:
            physics.CreateRestitutionAttr(material.restitution)
        shared[material] = path
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        UsdShade.Material.Get(stage, path),
        bindingStrength=UsdShade.Tokens.weakerThanDescendants,
        materialPurpose="physics",
    )


def _collision_approximation(mesh: trimesh.Trimesh) -> str:
    """The USD approximation token that matches this mesh's shape."""

    return "convexHull" if mesh.is_convex else "convexDecomposition"


def _body_name(endpoint) -> str:
    """The name of an endpoint the caller has already checked is not WORLD."""

    return cast(RigidBody, endpoint).name


def _write_graph_joints(
    stage: Usd.Stage,
    scope_path: str,
    resolved: ResolvedRigidBodyAssembly,
    body_paths: dict[str, str],
) -> dict[str, str]:
    UsdGeom.Scope.Define(stage, scope_path)
    safe_names = _safe_name_map(item.joint.name for item in resolved.joints)
    paths: dict[str, str] = {}
    for item in resolved.joints:
        joint = item.joint
        path = f"{scope_path}/{safe_names[joint.name]}"
        paths[joint.name] = path
        schema = _graph_joint_schema(stage, path, joint)
        if joint.body0 is not WORLD:
            schema.CreateBody0Rel().SetTargets([body_paths[_body_name(joint.body0)]])
        if joint.body1 is not WORLD:
            schema.CreateBody1Rel().SetTargets([body_paths[_body_name(joint.body1)]])
        schema.CreateExcludeFromArticulationAttr(item.exclude_from_articulation)
        _attrs(
            schema.GetPrim(),
            {
                "name": joint.name,
                "jointType": _graph_joint_type(joint),
                "body0": "WORLD" if joint.body0 is WORLD else _body_name(joint.body0),
                "body1": "WORLD" if joint.body1 is WORLD else _body_name(joint.body1),
                "frame0:xyz": Gf.Vec3d(*joint.frame0.xyz),
                "frame0:rpy": Gf.Vec3d(*joint.frame0.rpy),
                "frame1:xyz": Gf.Vec3d(*joint.frame1.xyz),
                "frame1:rpy": Gf.Vec3d(*joint.frame1.rpy),
                "dofs": json.dumps(_dof_entries(joint, resolved), separators=(",", ":")),
                "articulation": item.articulation or "",
                "excludeFromArticulation": item.exclude_from_articulation,
            },
        )
    return paths


def _dof_entries(joint: Joint, resolved: ResolvedRigidBodyAssembly) -> list[dict[str, object]]:
    """Each DOF of a joint as plain data. A coupled DOF also names what it follows."""

    followers = {coupling.follower: coupling for coupling in resolved.couplings}
    entries: list[dict[str, object]] = []
    for dof in joint.dofs:
        entry: dict[str, object] = {
            "axis": cast(JointAxis, dof.axis).value,
            "limits": None if dof.limits is None else list(dof.limits),
        }
        coupling = followers.get(joint.dof_id(dof))
        if coupling is not None:
            entry["follows"] = {"dof": coupling.driver, "ratio": coupling.ratio}
        entries.append(entry)
    return entries


def _graph_joint_schema(stage: Usd.Stage, path: str, joint: Joint):
    if joint.is_fixed:
        schema = UsdPhysics.FixedJoint.Define(stage, path)
    elif joint.is_revolute:
        schema = UsdPhysics.RevoluteJoint.Define(stage, path)
        axis = cast(JointAxis, joint.dofs[0].axis)
        schema.CreateAxisAttr(axis.value[-1].upper())
        _write_specialized_limits(schema, joint)
    elif joint.is_prismatic:
        schema = UsdPhysics.PrismaticJoint.Define(stage, path)
        axis = cast(JointAxis, joint.dofs[0].axis)
        schema.CreateAxisAttr(axis.value[-1].upper())
        _write_specialized_limits(schema, joint)
    else:
        schema = UsdPhysics.Joint.Define(stage, path)
        authored = {cast(JointAxis, dof.axis): dof for dof in joint.dofs}
        for axis in JointAxis:
            dof = authored.get(axis)
            if dof is not None and dof.limits is None:
                continue
            limit = UsdPhysics.LimitAPI.Apply(schema.GetPrim(), axis.value)
            if dof is None:
                limit.CreateLowAttr(1.0)
                limit.CreateHighAttr(-1.0)
                continue
            lower, upper = cast(tuple[float, float], dof.limits)
            if axis.is_rotational:
                lower, upper = math.degrees(lower), math.degrees(upper)
            limit.CreateLowAttr(lower)
            limit.CreateHighAttr(upper)
    _set_joint_frame_attrs(schema, joint.frame0, joint.frame1)
    return schema


def _write_specialized_limits(schema, joint: Joint) -> None:
    dof = joint.dofs[0]
    if dof.limits is None:
        return
    lower, upper = dof.limits
    if cast(JointAxis, dof.axis).is_rotational:
        lower, upper = math.degrees(lower), math.degrees(upper)
    schema.CreateLowerLimitAttr(lower)
    schema.CreateUpperLimitAttr(upper)


def _set_joint_frame_attrs(schema, frame0: JointFrame, frame1: JointFrame) -> None:
    schema.CreateLocalPos0Attr(Gf.Vec3f(*frame0.xyz))
    schema.CreateLocalRot0Attr(_quat(_gf_matrix(_rpy_matrix(frame0.rpy))))
    schema.CreateLocalPos1Attr(Gf.Vec3f(*frame1.xyz))
    schema.CreateLocalRot1Attr(_quat(_gf_matrix(_rpy_matrix(frame1.rpy))))


def _rpy_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    return np.asarray(trimesh.transformations.euler_matrix(*rpy, axes="sxyz"), dtype=np.float64)


def _write_articulation_roots(
    resolved: ResolvedRigidBodyAssembly,
    body_paths: dict[str, str],
    joint_paths: dict[str, str],
    stage: Usd.Stage,
) -> None:
    for item in resolved.articulations:
        root = item.articulation.root
        path = joint_paths[root.name] if isinstance(root, Joint) else body_paths[root.name]
        UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(path))


def _graph_joint_type(joint: Joint) -> str:
    if joint.is_fixed:
        return "fixed"
    if joint.is_revolute:
        return "revolute"
    if joint.is_prismatic:
        return "prismatic"
    return "d6"


def _attrs(prim: Usd.Prim, values: dict[str, object]) -> None:
    types = {
        str: Sdf.ValueTypeNames.String,
        bool: Sdf.ValueTypeNames.Bool,
        int: Sdf.ValueTypeNames.Int,
        float: Sdf.ValueTypeNames.Double,
        Gf.Vec3d: Sdf.ValueTypeNames.Double3,
    }
    for name, value in values.items():
        prim.CreateAttribute(f"articraft:{name}", types[type(value)], custom=True).Set(value)


def _write_mesh(
    stage: Usd.Stage,
    path: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    interpolation: str,
) -> UsdGeom.Mesh:
    """Send whole arrays to USD instead of a Python object per corner."""
    if not vertices.size or not faces.size:
        raise TypeError("shape produced no USD mesh triangles")
    points = Vt.Vec3fArray.FromNumpy(np.asarray(vertices, dtype=np.float32))
    indices = Vt.IntArray.FromNumpy(np.asarray(faces, dtype=np.int32).ravel())
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent(points))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
    mesh.SetNormalsInterpolation(interpolation)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    return mesh


def _normal_crease_angle(geometry: bodies.Geometry) -> float:
    if isinstance(geometry, MeshGeometry) and geometry.normal_crease_angle is not None:
        return geometry.normal_crease_angle
    return math.radians(45.0)


def _normal_data(mesh, crease_angle: float) -> tuple[np.ndarray, str]:
    if crease_angle >= math.pi - 1e-10:
        return np.asarray(mesh.vertex_normals, dtype=np.float32), UsdGeom.Tokens.vertex
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    if crease_angle <= 1e-10:
        return np.repeat(face_normals, 3, axis=0).astype(np.float32), UsdGeom.Tokens.faceVarying
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertex_faces = np.asarray(mesh.vertex_faces, dtype=np.int64)
    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    cosine = math.cos(crease_angle)
    # Group corners by vertex degree. One fan hub must not pad every corner to its width.
    vertices = faces.ravel()
    degrees = np.count_nonzero(vertex_faces >= 0, axis=1)[vertices]
    normals = np.empty((len(vertices), 3), dtype=np.float64)
    for degree in np.unique(degrees):
        corners = np.flatnonzero(degrees == degree)
        neighbors = vertex_faces[vertices[corners], :degree]
        adjacent = face_normals[neighbors]
        aligned = np.einsum("cnj,cj->cn", adjacent, face_normals[corners // 3]) >= cosine
        weights = np.where(aligned, face_areas[neighbors], 0.0)
        normals[corners] = np.einsum("cnj,cn->cj", adjacent, weights)
    lengths = np.linalg.norm(normals, axis=1)
    flat = lengths <= 1e-14
    normals[flat] = face_normals[np.flatnonzero(flat) // 3]
    normals /= np.where(flat, 1.0, lengths)[:, None]
    return normals.astype(np.float32), UsdGeom.Tokens.faceVarying


def _body_state_payload(body: RigidBody) -> dict[str, object]:
    """The manifest view of how a part starts. Angles stay in radians here."""

    state = body.body_state
    return {
        "enabled": state.enabled,
        "kinematic": state.kinematic,
        "linear_velocity": list(state.linear_velocity),
        "angular_velocity": list(state.angular_velocity),
        "starts_asleep": state.starts_asleep,
    }


def _assembly_to_payload(
    resolved: ResolvedRigidBodyAssembly,
    masses: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    masses = masses or {}
    return {
        "schema_version": 2,
        "name": resolved.name,
        "units": "meters",
        "meters_per_unit": 1.0,
        "up_axis": "Z",
        "scene": {
            "gravity_direction": list(resolved.scene.direction),
            "gravity_magnitude": resolved.scene.magnitude,
        },
        "rigid_bodies": [
            {
                "name": body.name,
                "mass": masses.get(body.name),
                "body_state": _body_state_payload(body),
                "shapes": [
                    {
                        "name": shape.name,
                        "geometry_type": type(shape.geometry).__name__,
                        "color": shape.color,
                        "material": _material_payload(shape.material),
                        "coating": _coating_payload(shape.coating),
                    }
                    for shape in body._iter_shapes()
                ],
            }
            for body in resolved.rigid_bodies
        ],
        "joints": [
            {
                "name": item.joint.name,
                "type": _graph_joint_type(item.joint),
                "body0": None if item.joint.body0 is WORLD else _body_name(item.joint.body0),
                "body1": None if item.joint.body1 is WORLD else _body_name(item.joint.body1),
                "frame0": {
                    "xyz": item.joint.frame0.xyz,
                    "rpy": item.joint.frame0.rpy,
                },
                "frame1": {
                    "xyz": item.joint.frame1.xyz,
                    "rpy": item.joint.frame1.rpy,
                },
                "dofs": _dof_entries(item.joint, resolved),
                "articulation": item.articulation,
                "exclude_from_articulation": item.exclude_from_articulation,
            }
            for item in resolved.joints
        ],
        "articulations": [
            {
                "name": item.articulation.name,
                "root": {
                    "type": (
                        "joint" if isinstance(item.articulation.root, Joint) else "rigid_body"
                    ),
                    "name": item.articulation.root.name,
                },
                "joints": [joint.name for joint in item.joints],
                "rigid_bodies": [body.name for body in item.rigid_bodies],
            }
            for item in resolved.articulations
        ],
        "reference_state": {
            "body_poses": {
                name: [list(row) for row in matrix]
                for name, matrix in resolved.reference_state.body_poses.items()
            },
            "dof_positions": dict(resolved.reference_state.dof_positions),
        },
    }


def _material_payload(material: Material | None) -> dict[str, object] | None:
    """The manifest view of a material.

    ``library`` records whether the numbers came from the checked library or were
    derived or invented, so a reviewer can tell them apart.
    """

    if material is None:
        return None
    return {
        "name": material.name,
        "library": is_library_material(material),
        "density": material.density,
        "friction": list(material.friction) if material.friction is not None else None,
        "restitution": material.restitution,
        **_look_payload(material.look),
    }


def _coating_payload(coating: Material | Look | None) -> dict[str, object] | None:
    if isinstance(coating, Look):
        return {"name": _coating_name(coating), **_look_payload(coating)}
    return _material_payload(coating)


def _look_payload(look: Look) -> dict[str, object]:
    return {
        "base_color": list(look.color),
        "metallic": look.metallic,
        "roughness": look.roughness,
        # The viewer reads opacity directly; without it, alpha in base_color was
        # silently ignored and glass rendered solid.
        "opacity": look.opacity,
        "emissive": list(look.emissive) if look.emissive is not None else None,
    }


def _quat(matrix: Gf.Matrix4d) -> Gf.Quatf:
    return Gf.Quatf(matrix.ExtractRotationQuat())


def _gf_matrix(matrix) -> Gf.Matrix4d:
    # Transposed because Gf matrices act on row vectors.
    return Gf.Matrix4d(np.asarray(matrix, dtype=np.float64).T.tolist())


def _safe_name_map(names: Iterable[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    used: set[str] = set()
    for raw in names:
        base = _safe_name(str(raw))
        name = base
        index = 2
        while name in used:
            name = f"{base}_{index}"
            index += 1
        result[str(raw)] = name
        used.add(name)
    return result


def _safe_name(value: str) -> str:
    return Tf.MakeValidIdentifier(value.strip()) or "item"


def _validate_stage(stage: Usd.Stage) -> None:
    names = [
        "usdGeomValidators:StageMetadataChecker",
        "usdValidation:CompositionErrorTest",
        "usdPhysicsValidators:RigidBodyChecker",
        "usdPhysicsValidators:PhysicsJointChecker",
        "usdPhysicsValidators:ArticulationChecker",
    ]
    validators = UsdValidation.ValidationRegistry().GetOrLoadValidatorsByName(names)
    errors = UsdValidation.ValidationContext(validators).Validate(stage)
    if errors:
        raise RuntimeError(
            "OpenUSD validation failed: " + "; ".join(str(error) for error in errors)
        )


def _validate_usdz(path: Path) -> None:
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError("OpenUSD could not open the generated USDZ package")
    validators = UsdValidation.ValidationRegistry().GetOrLoadValidatorsByName(
        ["usdUtilsValidators:UsdzPackageValidator"]
    )
    errors = UsdValidation.ValidationContext(validators).Validate(stage)
    if errors:
        raise RuntimeError(
            "OpenUSD USDZ validation failed: " + "; ".join(str(error) for error in errors)
        )


def _audit_assembly_usdz(
    resolved: ResolvedRigidBodyAssembly,
    path: Path,
    source: _SourceGeometry,
) -> AssemblyExportAudit:
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError("OpenUSD could not reopen the generated USDZ package for audit")
    world = stage.GetDefaultPrim()
    assembly_prims = [prim for prim in world.GetChildren() if prim.GetChild("rigid_bodies")]
    if len(assembly_prims) != 1:
        raise RuntimeError("USDZ audit expected exactly one rigid-body assembly")
    if Usd.ModelAPI(assembly_prims[0]).GetKind() != Kind.Tokens.assembly:
        raise RuntimeError("USDZ audit assembly prim is not kind=assembly")

    expected_bodies = {body.name for body in resolved.rigid_bodies}
    expected_shapes = {
        (body.name, shape.name) for body in resolved.rigid_bodies for shape in body._iter_shapes()
    }
    expected_joints = {item.joint.name: item for item in resolved.joints}
    body_prims: dict[str, Usd.Prim] = {}
    joint_prims: dict[str, Usd.Prim] = {}
    found_shapes: set[tuple[str, str]] = set()
    exported_bounds: list[np.ndarray] = []
    triangle_count = 0
    normal_meshes = 0
    material_bindings = 0
    cache = UsdGeom.XformCache(  # pyright: ignore[reportAttributeAccessIssue]
        Usd.TimeCode.Default()  # pyright: ignore[reportAttributeAccessIssue]
    )
    # Classify by where a prim sits in the stage, not by substrings of its
    # path: a body or assembly whose *name* is "joints" or "rigid_bodies"
    # must not change what its prims are taken to be.
    bodies_scope = assembly_prims[0].GetPath().AppendChild("rigid_bodies")
    joints_scope = assembly_prims[0].GetPath().AppendChild("joints")
    for prim in stage.Traverse():
        authored_name = _custom_string(prim, "name")
        if prim.GetPath().GetParentPath() == bodies_scope and authored_name:
            body_prims[authored_name] = prim
        if prim.GetPath().GetParentPath() == joints_scope and authored_name:
            joint_prims[authored_name] = prim
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)  # pyright: ignore[reportCallIssue]
        body_name = _custom_string(prim.GetParent().GetParent(), "name")
        selector = (body_name, authored_name)
        found_shapes.add(selector)
        points = mesh.GetPointsAttr().Get()
        faces = mesh.GetFaceVertexIndicesAttr().Get()
        if points is None or faces is None:
            raise RuntimeError(f"USDZ audit found an empty mesh at {prim.GetPath()}")
        triangle_count += len(faces) // 3
        # Gf matrices act on row vectors, so points transform as p @ M.
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        local_points = np.asarray(points, dtype=np.float64)
        world = local_points @ matrix[:3, :3] + matrix[3, :3]
        exported_bounds.append(np.asarray(_point_bounds(world)))
        normals = mesh.GetNormalsAttr().Get()
        if normals is None or len(normals) == 0:
            raise RuntimeError(f"USDZ audit found a mesh without normals at {prim.GetPath()}")
        normal_meshes += 1
        if mesh.GetOrientationAttr().Get() != UsdGeom.Tokens.rightHanded:
            raise RuntimeError(f"USDZ audit found non-right-handed winding at {prim.GetPath()}")
        if UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel("").GetTargets():
            material_bindings += 1
        count = source.triangles.get(selector)
        if count is None:
            raise RuntimeError(f"USDZ audit found an unexpected mesh {selector!r}")
        if count != len(faces) // 3:
            raise RuntimeError(f"USDZ audit triangle mismatch for {selector!r}")

    if set(body_prims) != expected_bodies:
        raise RuntimeError(
            f"USDZ audit rigid body mismatch: expected={sorted(expected_bodies)!r} "
            f"found={sorted(body_prims)!r}"
        )
    if found_shapes != expected_shapes:
        raise RuntimeError(
            f"USDZ audit shape mismatch: expected={sorted(expected_shapes)!r} "
            f"found={sorted(found_shapes)!r}"
        )
    if set(joint_prims) != set(expected_joints):
        raise RuntimeError(
            f"USDZ audit joint mismatch: expected={sorted(expected_joints)!r} "
            f"found={sorted(joint_prims)!r}"
        )

    for name, item in expected_joints.items():
        joint = item.joint
        prim = joint_prims[name]
        schema = UsdPhysics.Joint(prim)  # pyright: ignore[reportCallIssue]
        expected0 = [] if joint.body0 is WORLD else [body_prims[_body_name(joint.body0)].GetPath()]
        expected1 = [] if joint.body1 is WORLD else [body_prims[_body_name(joint.body1)].GetPath()]
        if list(schema.GetBody0Rel().GetTargets()) != expected0:
            raise RuntimeError(f"USDZ audit body0 relationship mismatch for joint {name!r}")
        if list(schema.GetBody1Rel().GetTargets()) != expected1:
            raise RuntimeError(f"USDZ audit body1 relationship mismatch for joint {name!r}")
        if bool(schema.GetExcludeFromArticulationAttr().Get()) != item.exclude_from_articulation:
            raise RuntimeError(f"USDZ audit exclusion mismatch for joint {name!r}")
        if _custom_string(prim, "jointType") != _graph_joint_type(joint):
            raise RuntimeError(f"USDZ audit joint type mismatch for {name!r}")
        _expect_vector_attr(prim, "frame0:xyz", joint.frame0.xyz, joint_name=name)
        _expect_vector_attr(prim, "frame0:rpy", joint.frame0.rpy, joint_name=name)
        _expect_vector_attr(prim, "frame1:xyz", joint.frame1.xyz, joint_name=name)
        _expect_vector_attr(prim, "frame1:rpy", joint.frame1.rpy, joint_name=name)
        expected_schema = (
            UsdPhysics.FixedJoint
            if joint.is_fixed
            else UsdPhysics.RevoluteJoint
            if joint.is_revolute
            else UsdPhysics.PrismaticJoint
            if joint.is_prismatic
            else UsdPhysics.Joint
        )
        if not prim.IsA(expected_schema):
            raise RuntimeError(f"USDZ audit native schema mismatch for joint {name!r}")

    expected_roots = {item.articulation.root.name for item in resolved.articulations}
    found_roots = {
        _custom_string(prim, "name")
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    }
    if found_roots != expected_roots:
        raise RuntimeError(
            f"USDZ audit articulation root mismatch: expected={sorted(expected_roots)!r} "
            f"found={sorted(found_roots)!r}"
        )

    expected_materials = sum(
        shape.look is not None for body in resolved.rigid_bodies for shape in body._iter_shapes()
    )
    if material_bindings != expected_materials:
        raise RuntimeError(
            f"USDZ audit material binding mismatch: "
            f"expected={expected_materials} found={material_bindings}"
        )
    source_bounds = _point_bounds(np.concatenate(source.bounds, axis=0))
    package_bounds = _point_bounds(np.concatenate(exported_bounds, axis=0))
    tolerance = max(source.tolerance * 2.0, 1e-6)
    if not np.allclose(source_bounds, package_bounds, rtol=1e-6, atol=tolerance):
        raise RuntimeError(
            f"USDZ audit bounds mismatch: source={source_bounds!r} package={package_bounds!r}"
        )
    return AssemblyExportAudit(
        rigid_body_count=len(body_prims),
        shape_count=len(found_shapes),
        joint_count=len(joint_prims),
        articulation_count=len(resolved.articulations),
        triangle_count=triangle_count,
        bounds=package_bounds,
        meshes_with_normals=normal_meshes,
        material_bindings=material_bindings,
    )


def _custom_string(prim: Usd.Prim, name: str) -> str:
    value = prim.GetAttribute(f"articraft:{name}").Get()
    return "" if value is None else str(value)


def _expect_vector_attr(
    prim: Usd.Prim,
    name: str,
    expected: tuple[float, float, float],
    *,
    joint_name: str,
) -> None:
    value = prim.GetAttribute(f"articraft:{name}").Get()
    if value is None or not np.allclose(tuple(value), expected, rtol=0.0, atol=1e-9):
        raise RuntimeError(
            f"USDZ audit joint {name} mismatch for {joint_name!r}: "
            f"expected={expected!r} found={value!r}"
        )


def _point_bounds(
    points: np.ndarray,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return (
        tuple(float(value) for value in points.min(axis=0)),
        tuple(float(value) for value in points.max(axis=0)),
    )  # type: ignore[return-value]
