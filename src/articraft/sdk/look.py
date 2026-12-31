"""How a surface responds to light, and nothing else.

A :class:`Look` weighs nothing and grips nothing. A :class:`~articraft.sdk.materials.Material`
has one, and paint is one on its own::

    body.add(door, name="door", material=Material.STEEL, coating=Look(color=(0.1, 0.3, 0.2)))
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias

from articraft.sdk._values import UNSPECIFIED, Unspecified, _as_vec3
from articraft.sdk.errors import ValidationError

Color: TypeAlias = tuple[float, float, float, float]
Rgb: TypeAlias = tuple[float, float, float]


@dataclass(frozen=True)
class Look:
    """``color`` is ``(r, g, b)`` or ``(r, g, b, a)``; alpha is opacity. ``metallic`` and
    ``roughness`` are in ``[0, 1]``. ``texture`` names an ambientCG asset, used when textures
    are enabled.
    """

    color: Color | Rgb = (0.8, 0.8, 0.8, 1.0)
    metallic: float = 0.0
    roughness: float = 0.6
    emissive: Rgb | None = None
    texture: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "color", _as_color(self.color, field_name="look color"))
        for name in ("metallic", "roughness"):
            value = _as_unit(getattr(self, name), field_name=f"look {name}")
            object.__setattr__(self, name, value)
        if self.emissive is not None:
            object.__setattr__(self, "emissive", _as_rgb(self.emissive, field_name="look emissive"))

    def but(
        self,
        *,
        color: Sequence[float] | None = None,
        metallic: float | None = None,
        roughness: float | None = None,
        emissive: Rgb | None | Unspecified = UNSPECIFIED,
    ) -> Look:
        """This look with some properties changed. Its texture stays, and ``emissive=None``
        clears the glow.
        """

        changes: dict[str, object] = {}
        if color is not None:
            changes["color"] = color
        if metallic is not None:
            changes["metallic"] = metallic
        if roughness is not None:
            changes["roughness"] = roughness
        if emissive is not UNSPECIFIED:
            changes["emissive"] = emissive
        return replace(self, **changes)  # pyright: ignore[reportArgumentType]

    @property
    def rgba(self) -> Color:
        """``color``, whose alpha is always set once the look is made."""
        red, green, blue, *alpha = self.color
        return (red, green, blue, alpha[0])

    @property
    def opacity(self) -> float:
        return self.rgba[3]


def _as_color(value: Sequence[float], *, field_name: str) -> Color:
    if isinstance(value, (str, bytes)):
        raise ValidationError(f"{field_name} must have 3 or 4 numeric values")
    try:
        raw = tuple(float(component) for component in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"{field_name} must have 3 or 4 numeric values") from exc
    if len(raw) == 3:
        raw = (*raw, 1.0)
    if len(raw) != 4:
        raise ValidationError(f"{field_name} must have 3 or 4 numeric values")
    if any(not math.isfinite(component) for component in raw):
        raise ValidationError(f"{field_name} values must be finite")
    _check_color_range(raw, field_name)
    return raw


def _as_rgb(value: Sequence[float], *, field_name: str) -> Rgb:
    raw = _as_vec3(value, field_name)
    _check_color_range(raw, field_name)
    return raw


def _check_color_range(color: Sequence[float], field_name: str) -> None:
    if any(component < 0.0 or component > 1.0 for component in color):
        raise ValidationError(f"{field_name} values must be between 0.0 and 1.0")


def _as_unit(value: float, *, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"{field_name} must be a number between 0.0 and 1.0") from exc
    if not math.isfinite(number) or number < 0.0 or number > 1.0:
        raise ValidationError(f"{field_name} must be between 0.0 and 1.0")
    return number
