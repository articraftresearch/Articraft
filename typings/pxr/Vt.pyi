from typing import Self

import numpy as np

class IntArray:
    def __init__(self, size: int, value: int) -> None: ...
    @classmethod
    def FromNumpy(cls, array: np.ndarray) -> Self: ...

class Vec2fArray:
    @classmethod
    def FromNumpy(cls, array: np.ndarray) -> Self: ...

class Vec3fArray:
    @classmethod
    def FromNumpy(cls, array: np.ndarray) -> Self: ...
