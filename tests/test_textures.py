from __future__ import annotations

import io
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image
from pxr import Usd, UsdGeom

from articraft.sdk import (
    BoxGeometry,
    Material,
    ModelView,
    RigidBodyAssembly,
    ValidationError,
    box_uv,
    cylindrical_uv,
    planar_uv,
    render_view,
    spherical_uv,
)
from articraft.sdk.export import export_assembly

FRONT = (0, -1, 0)
UP = (0, 0, 1)
CENTER = (0, 0, 0)


def test_projection_axes_extents_and_masks() -> None:
    points = np.array([FRONT, (1, 0, 0), UP, (0, 1, 0)], dtype=float)
    cylinder = cylindrical_uv(center=CENTER, front=FRONT, up=UP, angle=math.tau, height=2)
    uv = cylinder(points, points)
    np.testing.assert_allclose(uv[:2], [(0.5, 0.5), (0.75, 0.5)])
    assert np.isnan(uv[2]).all()
    assert uv[3, 0] in (0.0, 1.0)
    assert np.isnan(cylinder(points, -points)).all()

    sphere = spherical_uv(center=CENTER, front=FRONT, up=UP, longitude=math.tau, latitude=math.pi)
    np.testing.assert_allclose(sphere(points, points)[:3], [(0.5, 0.5), (0.75, 0.5), (0.5, 1.0)])

    box = box_uv(center=CENTER, front=FRONT, up=UP, size=(0.2, 0.4))
    np.testing.assert_allclose(
        box(points + np.array([0.2, 0, 0.2]), points)[:2], [(1.5, 1), (0.5, 1)]
    )
    with pytest.raises(ValidationError, match="perpendicular"):
        box_uv(center=CENTER, front=UP, up=UP, size=(1, 1))


def test_decal_preview_matches_packaged_atlas_without_tint_or_back_print(tmp_path: Path) -> None:
    model = RigidBodyAssembly("paint")
    body = model.rigid_body("part")
    body.add(BoxGeometry((1, 1, 1)), name="box", material=Material.STEEL, color=(0, 0, 1))
    # A red upper-left quadrant, translucent green upper-right and transparent bottom.
    image = Image.new("RGBA", (2, 2))
    image.putpixel((0, 0), (255, 0, 0, 255))
    image.putpixel((1, 0), (0, 255, 0, 128))
    path = tmp_path / "ink.png"
    image.save(path)
    body.texture(
        "box",
        path,
        uv=planar_uv(center=(0, -0.5, 0), front=FRONT, up=UP, size=(0.8, 0.8), depth=0.01),
    )
    view = ModelView(
        direction=FRONT, width=120, height=120, color_by="material", projection="perspective"
    )
    preview = np.asarray(Image.open(render_view(model, view, tmp_path / "view.png")))
    assert preview[36, 36, 0] > 120 and preview[36, 36, 2] == 0
    assert preview[36, 80, 1] > 60 and preview[36, 80, 2] > 60
    assert preview[80, 36, 2] > 120

    result = export_assembly(model, tmp_path / "result", textured=True)
    assert result.textures.painted_shapes == 1
    assert result.textures.requested_shapes == result.textures.textured_shapes == 0
    assert not result.textures.errors
    with ZipFile(result.usdz) as archive:
        atlas = np.asarray(Image.open(io.BytesIO(archive.read("paint_0.png"))))
    stage = Usd.Stage.Open(str(result.usdz))
    prim = stage.GetPrimAtPath("/World/paint/rigid_bodies/part/shapes/box")
    mesh = UsdGeom.Mesh(prim)
    vertices = np.array(mesh.GetPointsAttr().Get())
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    uv = np.array(prim.GetAttribute("primvars:st").Get()).reshape(-1, 3, 2)
    assert len(uv) == len(faces) == 12
    assert tuple(prim.GetAttribute("articraft:material:baseColor").Get()) == (1, 1, 1)
    for indices, texcoords in zip(faces, uv, strict=True):
        x, y, z = vertices[indices].mean(axis=0)
        u, v = texcoords.mean(axis=0)
        color = atlas[int((1 - v) * 1024), int(u * 1024)]
        expected = (0, 0, 255)
        if y == -0.5 and z > 0:
            expected = (255, 0, 0) if x < 0 else (0, 128, 127)
        np.testing.assert_array_equal(color, expected)


def test_a_texture_is_painted_once_until_its_image_changes(tmp_path: Path) -> None:
    painted = []

    def front(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        painted.append(len(points))
        return points[:, [0, 2]] + 0.5

    model = RigidBodyAssembly("paint")
    body = model.rigid_body("part")
    body.add(BoxGeometry((1, 1, 1)), name="box", color=(0, 0, 0))
    path = tmp_path / "ink.png"
    Image.new("RGB", (2, 2), (255, 0, 0)).save(path)
    body.texture("box", path, uv=front)
    view = ModelView(direction=FRONT, width=120, height=120, color_by="material")
    render_view(model, view, tmp_path / "first.png")
    once = len(painted)
    render_view(model, view, tmp_path / "second.png")
    export_assembly(model, tmp_path / "result")
    assert len(painted) == once

    Image.new("RGB", (2, 2), (0, 255, 0)).save(path)
    pixels = np.asarray(Image.open(render_view(model, view, tmp_path / "third.png")))
    assert pixels[60, 60, 1] > 120 and pixels[60, 60, 0] == 0


def test_custom_tiling_and_multiple_layers(tmp_path: Path) -> None:
    model = RigidBodyAssembly("paint")
    body = model.rigid_body("part")
    body.add(BoxGeometry((1, 1, 1)), name="box", color=(0, 0, 0))
    path = tmp_path / "tile.png"
    Image.new("RGB", (2, 2), (255, 0, 0)).save(path)
    body.texture(
        "box", path, uv=box_uv(center=CENTER, front=FRONT, up=UP, size=(0.1, 0.1)), repeat=True
    )
    overlay = tmp_path / "overlay.png"
    Image.new("RGBA", (2, 2), (0, 255, 0, 128)).save(overlay)

    def half(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        uv = points[:, [0, 2]] + 0.5
        uv[points[:, 0] < 0] = np.nan
        return uv

    body.texture("box", overlay, uv=half)
    view = ModelView(direction=FRONT, width=120, height=120, color_by="material")
    pixels = np.asarray(Image.open(render_view(model, view, tmp_path / "view.png")))
    assert pixels[60, 30, 0] > 120 and pixels[60, 30, 1] == 0
    assert pixels[60, 90, 0] > 60 and pixels[60, 90, 1] > 60


def test_texture_errors_are_actionable(tmp_path: Path) -> None:
    model = RigidBodyAssembly("paint")
    body = model.rigid_body("body")
    body.add(BoxGeometry((1, 1, 1)), name="box", color=(0, 0, 1))
    missed = planar_uv(center=(0, 10, 0), front=FRONT, up=UP, size=(1, 1), depth=0.01)
    path = tmp_path / "missing.png"
    with pytest.raises(ValidationError, match="texture file not found"):
        body.texture("box", path, uv=missed)
    with pytest.raises(ValidationError, match="unknown shape"):
        body.texture("wall", path, uv=missed)

    Image.new("RGB", (4, 4), "red").save(path)
    body.texture("box", path, uv=missed, resolution=256)
    with pytest.raises(ValidationError, match="resolution=256"):
        body.texture("box", path, uv=missed, resolution=512)
    with pytest.raises(ValidationError, match="no nontransparent pixels"):
        export_assembly(model, tmp_path / "out")
