from collections.abc import Sequence
from typing import Any, Literal, Self, SupportsIndex, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing_extensions import disjoint_base

@disjoint_base
class QuadTree:
    def __new__(cls, domain_center: ArrayLike, domain_halfdim: float) -> Self: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
    def insert(self, point: ArrayLike, id_val: SupportsIndex = 0) -> None: ...
    def insert_points(self, points: ArrayLike) -> None: ...
    def insert_points_with_ids(
        self,
        points: ArrayLike,
        id_vals: Sequence[SupportsIndex] | NDArray[np.integer[Any]],
    ) -> None: ...
    @overload
    def query(
        self,
        point: ArrayLike,
        distance: float,
        return_ids: Literal[False] = False,
    ) -> NDArray[np.float64]: ...
    @overload
    def query(
        self,
        point: ArrayLike,
        distance: float,
        return_ids: Literal[True],
    ) -> tuple[NDArray[np.float64], list[int]]: ...
    @overload
    def query(
        self,
        point: ArrayLike,
        distance: float,
        return_ids: bool,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], list[int]]: ...
    def query_self(self, distance: float) -> list[NDArray[np.float64]]: ...
