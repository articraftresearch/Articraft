from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

import articraft.sdk as sdk
from articraft.sdk._mesh.core import MeshGeometry
from articraft.sdk._values import _as_identifier, _as_name
from articraft.sdk.errors import ValidationError
from articraft.sdk.frames import BodyFrame, _as_joint_frame
from articraft.sdk.look import Color, Look, _as_color
from articraft.sdk.mass import MassProperties
from articraft.sdk.materials import Material, _as_material
from articraft.sdk.physics import BodyState
from articraft.sdk.textures import TextureLayer, UVMap

if TYPE_CHECKING:
    from build123d.topology import Shape

    Geometry: TypeAlias = Shape | MeshGeometry


def __getattr__(name: str) -> object:
    if name == "Geometry":
        from build123d.topology import Shape

        return Shape | MeshGeometry
    raise AttributeError(name)


__all__ = ["Geometry", "RigidBody", "RigidBodyRef"]


@dataclass(frozen=True, slots=True)
class _ShapeData:
    name: str
    geometry: sdk.bodies.Geometry
    material: Material | None
    coating: Material | Look | None
    tint: Color | None
    textures: tuple[TextureLayer, ...] = ()

    @property
    def surface_material(self) -> Material | None:
        """What touches: the skin, else what the shape is made of."""
        return self.coating if isinstance(self.coating, Material) else self.material

    @property
    def look(self) -> Look | None:
        surface = self.surface_material
        look = None if surface is None else surface.look
        if isinstance(self.coating, Look):
            look = self.coating
        if self.tint is None:
            return look
        return (look or Look()).but(color=self.tint)

    @property
    def color(self) -> Color | None:
        return None if self.look is None else self.look.rgba


@dataclass(eq=False)
class RigidBody:
    """One USD rigid body and its geometry, authored in the body's local frame."""

    name: str
    _shapes: dict[str, _ShapeData] = field(default_factory=dict, init=False, repr=False)
    mass_properties: MassProperties | None = field(default=None, kw_only=True)
    body_state: BodyState = field(default=BodyState(), kw_only=True)

    def __post_init__(self) -> None:
        self.name = _as_identifier(self.name, field_name="rigid body name")
        self._validate_physics()

    def _validate_physics(self) -> None:
        if self.mass_properties is not None and not isinstance(
            self.mass_properties, MassProperties
        ):
            raise ValidationError(f"rigid body {self.name!r} mass must be MassProperties")
        if not isinstance(self.body_state, BodyState):
            raise ValidationError(f"rigid body {self.name!r} body_state must be BodyState")

    def add(
        self,
        shape: sdk.bodies.Geometry,
        *,
        name: str,
        material: Material | None = None,
        coating: Material | Look | None = None,
        color: Sequence[float] | None = None,
    ) -> sdk.bodies.Geometry:
        """Add named geometry in this rigid body's local frame.

        ``coating`` is what covers it: a ``Look`` is paint and changes nothing else, a
        ``Material`` is a skin and grips as itself too. Neither changes the mass.
        """

        shape_name = _as_name(name, field_name=f"shape name on rigid body {self.name!r}")
        if shape_name in self._shapes:
            raise ValidationError(
                f"duplicate shape name {shape_name!r} on rigid body {self.name!r}"
            )
        _validate_geometry(shape, context=f"rigid body {self.name!r} shape {shape_name!r}")
        self._shapes[shape_name] = _ShapeData(
            name=shape_name,
            geometry=shape,
            material=(
                None
                if material is None
                else _as_material(
                    material,
                    field_name=f"rigid body {self.name!r} shape {shape_name!r}",
                )
            ),
            coating=(
                None
                if coating is None
                else _as_coating(
                    coating,
                    field_name=f"rigid body {self.name!r} shape {shape_name!r} coating",
                )
            ),
            tint=(
                None
                if color is None
                else _as_color(
                    color,
                    field_name=f"rigid body {self.name!r} shape {shape_name!r} color",
                )
            ),
        )
        return shape

    def texture(
        self,
        shape: str,
        image: str | Path,
        *,
        uv: UVMap,
        repeat: bool = False,
        resolution: int = 1024,
    ) -> None:
        """Layer an image over a named shape. UVs outside [0,1] clip unless repeat is set."""
        self.shape(shape)
        entry = self._shapes[shape]
        if entry.look is None:
            raise ValidationError(
                f"{self.name}/{shape} needs material= or color= under its texture"
            )
        if not callable(uv):
            raise ValidationError("uv must be a mapping function such as planar_uv(...)")
        path = Path(image)
        if not path.is_file():
            raise ValidationError(f"{self.name}/{shape} texture file not found: {path}")
        if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution <= 0:
            raise ValidationError("texture resolution must be a positive integer in pixels")
        if entry.textures and resolution != entry.textures[0].resolution:
            raise ValidationError(
                f"{self.name}/{shape} has one atlas. Set resolution={entry.textures[0].resolution} "
                "or change all layers together."
            )
        layer = TextureLayer(path.resolve(), uv, repeat, resolution)
        self._shapes[shape] = replace(entry, textures=(*entry.textures, layer))

    def __repr__(self) -> str:
        return f"RigidBody({self.name!r}, shapes={list(self._shapes)!r})"

    @property
    def shapes(self) -> dict[str, sdk.bodies.Geometry]:
        """The named shapes on this body, in the order they were added."""

        return {name: entry.geometry for name, entry in self._shapes.items()}

    def shape(self, name: str) -> sdk.bodies.Geometry:
        shape_name = _as_name(name, field_name="shape name")
        entry = self._shapes.get(shape_name)
        if entry is None:
            raise ValidationError(
                f"unknown shape {shape_name!r} on rigid body {self.name!r}; "
                f"its shapes are {list(self._shapes)!r}"
            )
        return entry.geometry

    def at(self, source: sdk.frames.FrameSource = None) -> BodyFrame:
        """Bind a local point or build123d geometric feature to this body."""

        return BodyFrame(self, _as_joint_frame(source))

    def _iter_shapes(self) -> Iterator[_ShapeData]:
        return iter(self._shapes.values())

    def validate(self) -> None:
        self.name = _as_identifier(self.name, field_name="rigid body name")
        self._validate_physics()
        if not self._shapes:
            raise ValidationError(f"rigid body {self.name!r} must contain at least one shape")
        for name, entry in self._shapes.items():
            if name != entry.name:
                raise ValidationError(f"rigid body {self.name!r} has an invalid shape name")
            _validate_geometry(entry.geometry, context=f"rigid body {self.name!r} shape {name!r}")
            if entry.material is not None:
                _as_material(
                    entry.material,
                    field_name=f"rigid body {self.name!r} shape {name!r} material",
                )
            if entry.coating is not None:
                _as_coating(
                    entry.coating,
                    field_name=f"rigid body {self.name!r} shape {name!r} coating",
                )


RigidBodyRef: TypeAlias = str | RigidBody


def _as_coating(value: object, *, field_name: str) -> Material | Look:
    return value if isinstance(value, Look) else _as_material(value, field_name=field_name)


def _validate_geometry(shape: object, *, context: str) -> None:
    if isinstance(shape, MeshGeometry):
        try:
            shape.validate()
        except (ValidationError, TypeError, ValueError, OverflowError) as exc:
            raise ValidationError(f"{context} is not valid mesh geometry: {exc}") from exc
        if not shape.vertices or not shape.faces:
            raise ValidationError(f"{context} must be non-empty")
        return

    from build123d.topology import Shape

    if isinstance(shape, Shape):
        is_null = shape.is_null
        if is_null() if callable(is_null) else is_null:
            raise ValidationError(f"{context} must be non-empty")
        is_valid = shape.is_valid
        if not (is_valid() if callable(is_valid) else is_valid):
            raise ValidationError(f"{context} must be a valid build123d Shape")
        return
    raise ValidationError(f"{context} must be a build123d Shape or MeshGeometry")
