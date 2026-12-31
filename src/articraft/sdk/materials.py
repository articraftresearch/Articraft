"""What a shape is made of.

A :class:`Material` answers every physical question about a shape at once: how
heavy it is, how it behaves on contact, and how it looks. Naming one from the
library is usually all a shape needs::

    body.add(shell, name="shell", material=Material.STEEL)

Derive a variant with :meth:`Material.but` when a shape differs from the library
entry, and assign it to a name to reuse it across shapes and parts::

    BRUSHED = Material.STEEL.but(roughness=0.75)

Build one directly when the library has nothing close. ``density`` is required
because mass cannot be measured without it. ``friction`` is optional, and a
material without it authors no contact behavior at all rather than inventing a
coefficient::

    CERAMIC = Material(name="ceramic", density=2400.0, friction=(0.45, 0.40))

Prefer the library. Its numbers were checked; an invented one is only as good as
the guess behind it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import ClassVar, TypeAlias

from articraft.sdk._values import UNSPECIFIED, Unspecified, _positive
from articraft.sdk.errors import ValidationError
from articraft.sdk.look import Look, Rgb, _as_unit

Friction: TypeAlias = tuple[float, float]


@dataclass(frozen=True)
class Material:
    """What a shape is made of, and everything that follows from it.

    - ``density`` in kg/m^3 decides the shape's mass from its measured volume.
    - ``friction`` is ``(static, dynamic)``; ``None`` authors no contact
      behavior, leaving the simulator's own default in place.
    - ``restitution`` in ``[0, 1]`` is how much impact speed survives a bounce.
    - ``look`` is how its surface responds to light.
    """

    name: str
    density: float
    friction: Friction | None = None
    restitution: float | None = None
    look: Look = field(default_factory=Look)

    # Library entries, defined after the class body.
    STEEL: ClassVar[Material]
    ALUMINUM: ClassVar[Material]
    ABS_PLASTIC: ClassVar[Material]
    GLASS: ClassVar[Material]
    HARDWOOD: ClassVar[Material]
    RUBBER: ClassVar[Material]

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name:
            raise ValidationError("material name must not be empty")
        object.__setattr__(self, "name", name)
        object.__setattr__(
            self, "density", _positive(self.density, field_name=f"material {name!r} density")
        )
        if self.friction is not None:
            object.__setattr__(self, "friction", _as_friction(self.friction, name=name))
        if self.restitution is not None:
            object.__setattr__(
                self,
                "restitution",
                _as_unit(self.restitution, field_name=f"material {name!r} restitution"),
            )
        if not isinstance(self.look, Look):
            raise ValidationError(f"material {name!r} look must be a Look")

    def but(
        self,
        *,
        name: str | None = None,
        density: float | None = None,
        friction: Friction | None | Unspecified = UNSPECIFIED,
        restitution: float | None | Unspecified = UNSPECIFIED,
        color: Sequence[float] | None = None,
        metallic: float | None = None,
        roughness: float | None = None,
        emissive: Rgb | None | Unspecified = UNSPECIFIED,
    ) -> Material:
        """This material with some properties changed, keeping the rest.

        A derived material keeps its origin's texture, so brushed steel still
        looks like steel when textures are enabled. Pass ``None`` to clear
        friction, restitution, or emissive values.
        """

        look = self.look.but(color=color, metallic=metallic, roughness=roughness, emissive=emissive)
        changes: dict[str, object] = {"look": look}
        if name is not None:
            changes["name"] = name
        if density is not None:
            changes["density"] = density
        if friction is not UNSPECIFIED:
            changes["friction"] = friction
        if restitution is not UNSPECIFIED:
            changes["restitution"] = restitution
        return replace(self, **changes)  # pyright: ignore[reportArgumentType]

    @property
    def static_friction(self) -> float | None:
        return None if self.friction is None else self.friction[0]

    @property
    def dynamic_friction(self) -> float | None:
        return None if self.friction is None else self.friction[1]


def is_library_material(material: Material) -> bool:
    """Whether this is a library entry rather than a derived or invented one.

    Recorded in the manifest so a reviewer can tell which numbers were checked.
    """
    return any(material == entry for entry in LIBRARY)


def _as_material(value: object, *, field_name: str) -> Material:
    if not isinstance(value, Material):
        names = ", ".join(f"Material.{entry.name.upper()}" for entry in LIBRARY)
        raise ValidationError(f"{field_name} must be a Material (library: {names})")
    return value


def _as_friction(value: object, *, name: str) -> Friction:
    try:
        numbers = tuple(float(item) for item in value)  # type: ignore[union-attr]
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"material {name!r} friction must be (static, dynamic)") from exc
    if len(numbers) != 2:
        raise ValidationError(f"material {name!r} friction must be (static, dynamic)")
    for coefficient in numbers:
        if not math.isfinite(coefficient) or coefficient < 0.0:
            raise ValidationError(f"material {name!r} friction must be non-negative and finite")
    return (numbers[0], numbers[1])


# Densities are standard engineering values. Friction and restitution are
# per-material approximations, which a simulator combines with whatever the shape
# is actually touching.
Material.STEEL = Material(
    name="steel",
    density=7850.0,
    friction=(0.42, 0.36),
    restitution=0.55,
    look=Look(
        color=(0.72, 0.73, 0.76, 1.0),
        metallic=1.0,
        roughness=0.35,
        texture="Metal009",
    ),
)
Material.ALUMINUM = Material(
    name="aluminum",
    density=2700.0,
    friction=(0.45, 0.38),
    restitution=0.40,
    look=Look(
        color=(0.85, 0.86, 0.88, 1.0),
        metallic=1.0,
        roughness=0.28,
        texture="Metal050A",
    ),
)
Material.ABS_PLASTIC = Material(
    name="abs_plastic",
    density=1050.0,
    friction=(0.40, 0.32),
    restitution=0.45,
    look=Look(
        color=(0.80, 0.80, 0.82, 1.0),
        roughness=0.45,
        texture="Plastic010",
    ),
)
Material.GLASS = Material(
    name="glass",
    density=2500.0,
    friction=(0.40, 0.35),
    restitution=0.60,
    look=Look(
        color=(0.90, 0.93, 0.96, 0.25),
        roughness=0.05,
    ),
)
Material.HARDWOOD = Material(
    name="hardwood",
    density=700.0,
    friction=(0.50, 0.40),
    restitution=0.35,
    look=Look(
        color=(0.62, 0.45, 0.24, 1.0),
        roughness=0.75,
    ),
)
Material.RUBBER = Material(
    name="rubber",
    density=1200.0,
    friction=(0.95, 0.85),
    restitution=0.75,
    look=Look(
        color=(0.12, 0.12, 0.13, 1.0),
        roughness=0.90,
        texture="Rubber004",
    ),
)

LIBRARY: tuple[Material, ...] = (
    Material.STEEL,
    Material.ALUMINUM,
    Material.ABS_PLASTIC,
    Material.GLASS,
    Material.HARDWOOD,
    Material.RUBBER,
)
