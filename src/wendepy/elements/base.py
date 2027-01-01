# SPDX-FileCopyrightText: 2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""The base class of all elements: it loops over regions, splits amounts and records settings."""

from __future__ import annotations

import math
from abc import abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Self, get_args

import linopy
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from wendepy import econ
from wendepy.limits import Limit
from wendepy.specs import Source

if TYPE_CHECKING:
    from wendepy.builder import ModelBuilder

__all__ = ["Amount", "Asset", "Context", "Element"]

_SPLIT = "an amount that is split between regions"

Amount = Annotated[float, _SPLIT]
"""The type of a setting that is a quantity (kW, tons, cars), not a price or a ratio.

With several regions, each gets its share. A plain ``float`` is the same number in every region.
"""


@dataclass(frozen=True)
class Context:
    """The region an element is being added to, and what it can do there."""

    builder: ModelBuilder
    region: str
    element: str = ""  # the class of the element being added
    inside: str = ""  # the class of the element it is a part of, if any

    def name(self, name: str) -> str:
        """Return the full name of a component in this region (``north:battery``)."""
        return self.builder.component_name(self.region, name)

    def bus(self, carrier: str, *, unit: str | None = None) -> str:
        """Return the node of a carrier in this region, which is made if it does not exist."""
        return self.builder.ensure_bus(self.region, carrier, unit=unit)

    def profile(self, key: str) -> pd.Series[Any]:
        """Return an hourly profile, preferring the one of this region (``region:key``)."""
        return self.builder.profile(self.region, key)

    def hourly(self, value: float | str) -> float | pd.Series[Any]:
        """Return a setting that is a number or the name of a profile: the number, or the values."""
        return self.profile(value) if isinstance(value, str) else value

    def add(self, *parts: Element | Limit) -> None:
        """Add elements to this region only, as the parts of another element.

        Their amounts are already those of the region, so they are not split again. The names in a
        ``Limit`` mean the components of this region: ``"battery"`` is ``"north:battery"`` here.

        Raises ``TypeError`` for any other block, and for an element with ``add_constraints()`` of
        its own, because the builder would not call it.
        """
        for part in parts:
            if isinstance(part, Limit):
                source = part.source
                if source is None and self.element:
                    source = Source(dataset=f"set by {self.element}")
                here = {"name": self.name(part.name), "source": source}
                part.model_copy(update=here).add_components(self.builder, region=self.region)
                continue
            if not isinstance(part, Element):
                raise TypeError(f"only elements and limits can be parts, not {part!r}")
            kind = type(part)
            if self.element and kind.add_constraints is not Element.add_constraints:
                raise TypeError(
                    f"{kind.__name__} has its own add_constraints(), so it cannot be a part "
                    "of another element; add it to the builder"
                )
            inner = replace(self, element=kind.__name__, inside=self.element)
            for field in kind.model_fields:
                value = getattr(part, field)
                if field not in part._not_recorded and value is not None:
                    inner.record(part, field, value, inner.origin(part, field))
            part.add_to(inner)

    def origin(self, part: Element, field: str) -> Source | None:
        """Return where the value of a setting comes from: its source, or a default nobody chose."""
        if field not in part.model_fields_set:
            return Source(dataset=f"default of {type(part).__name__}")
        if part.source is None and self.inside:
            return Source(dataset=f"set by {self.inside}")
        return part.source

    def record(self, part: Element, parameter: str, value: Any, source: Source | None) -> None:
        """Add a row to the table of inputs. Values that are not plain are kept as text."""
        plain = isinstance(value, (bool, int, float, str))
        self.builder.record(
            self.name(part.name),
            parameter,
            value if plain else str(value),
            source,
            element=type(part).__name__,
        )


class Element(BaseModel):
    """Anything that stands in a region: a source, a battery, a machine, or a mix of them.

    To write your own, list its settings and say in ``add_to()`` what it consists of::

        class ElectricCars(Element):
            cars: Amount

            def add_to(self, ctx: Context) -> None:
                ctx.add(
                    Storage(name=f"{self.name} batteries", e_nom=60.0 * self.cars),
                    Demand(name=f"{self.name} driving", value=0.3 * self.cars),
                )

    The base class does the rest. It calls ``add_to()`` once per region, with each ``Amount``
    reduced to the share of that region, and records every setting for ``inputs()``. Use ``Amount``
    for quantities and ``float`` for prices and ratios: a quantity in a plain ``float`` is counted
    in full in every region.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    _not_recorded: ClassVar[tuple[str, ...]] = ("name", "source")

    name: str
    source: Source | None = None

    @model_validator(mode="after")
    def _validate_name(self) -> Self:
        if not self.name.strip():
            raise ValueError("name must be non-empty")
        return self

    @abstractmethod
    def add_to(self, ctx: Context) -> None:
        """Add this element to one region: ``ctx.add()`` for elements, else ``ctx.builder``."""

    def add_components(self, builder: ModelBuilder) -> None:
        """Add the element to every region, split by weight."""
        for region in builder.regions.nodes:
            Context(builder, region).add(self._share(builder.regions.weight(region)))

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        """Nothing to do: the builder writes all limits together."""

    def _share(self, weight: float) -> Self:
        """Return a copy with each ``Amount`` multiplied by ``weight``."""
        amounts: dict[str, float] = {}
        for field, info in type(self).model_fields.items():
            if not (_SPLIT in info.metadata or _mentions_amount(info.annotation)):
                continue
            value = getattr(self, field)
            if value is None:
                continue
            if not isinstance(value, (int, float)):
                raise TypeError(f"{type(self).__name__}.{field}: an Amount must be a single number")
            amounts[field] = value * weight if math.isfinite(value) else value
        share = self.model_copy(update=amounts)
        # model_copy() marks what it updates as set by the user. Defaults must stay defaults.
        share.model_fields_set.intersection_update(self.model_fields_set)
        return share


def _mentions_amount(annotation: Any) -> bool:
    """Return whether ``Amount`` is somewhere inside a type such as ``Amount | None``."""
    return any(arg == _SPLIT or _mentions_amount(arg) for arg in get_args(annotation))


class Asset(Element):
    """What everything with a size and a price has in common.

    ``marginal_cost`` is paid per unit of energy: a number, or the name of an hourly profile such as
    a tariff.
    """

    capex: float = Field(default=0.0, ge=0.0)
    opex_fix: float = Field(default=0.0, ge=0.0)
    marginal_cost: FiniteFloat | str = 0.0
    lifetime: float = Field(default=25.0, gt=0.0)
    wacc: float = Field(default=0.07, ge=0.0)
    p_nom: Amount = Field(default=0.0, ge=0.0)
    p_nom_extendable: bool = True
    p_nom_min: Amount = Field(default=0.0, ge=0.0)
    p_nom_max: Amount = Field(default=math.inf, gt=0.0)

    @model_validator(mode="after")
    def _validate_sizes(self) -> Self:
        if self.p_nom_min > self.p_nom_max:
            raise ValueError(
                f"p_nom_min ({self.p_nom_min}) cannot exceed p_nom_max ({self.p_nom_max})"
            )
        return self

    def annualized_capital_cost(self) -> float:
        """Return annualized fixed cost per unit of capacity via ``wendepy.econ``."""
        return econ.annualized_unit_cost(self.capex, self.opex_fix, self.wacc, self.lifetime)
