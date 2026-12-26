from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

from mudata import MuData

type Axis = Literal[-2, -1, 0, 1]


@dataclass
class MuDataAxisAttributes:
    axis: Literal[0, 1]

    @property
    def attr(self) -> Literal["obs", "var"]:
        return "obs" if self.axis == 0 else "var"

    @property
    def names(self) -> Literal["obs_names", "var_names"]:
        return f"{self.attr}_names"  # ty: ignore[invalid-explicit-return]

    @property
    def attrm(self) -> Literal["obsm", "varm"]:
        return f"{self.attr}m"  # ty: ignore[invalid-explicit-return]

    @property
    def attrp(self) -> Literal["obsp", "varp"]:
        return f"{self.attr}p"  # ty: ignore[invalid-explicit-return]

    @property
    def map(self) -> Literal["obsmap", "varap"]:
        return f"{self.attr}map"  # ty: ignore[invalid-explicit-return]


class MuDataAxisProperties(NamedTuple):
    shared: Sequence[MuDataAxisAttributes]
    stacked: Sequence[MuDataAxisAttributes]


def mudata_axis_properties(axis: Axis) -> MuDataAxisProperties:
    props = tuple(MuDataAxisAttributes(axis) for axis in (0, 1))
    match axis:
        case 0:
            return MuDataAxisProperties((props[0],), (props[1],))
        case 1:
            return MuDataAxisProperties((props[1],), (props[0],))
        case -1:
            return MuDataAxisProperties(props, ())
        case -2:
            return MuDataAxisProperties((), props)
        case _:
            raise ValueError(f"Unsupported axis {axis}")
