# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Where a carrier enters the model, and where it leaves."""

from __future__ import annotations

import math
from typing import Annotated, Any, Self

import pandas as pd
from pydantic import Field, FiniteFloat, model_validator

from wendepy.elements.base import Amount, Asset, Context, Element
from wendepy.limits import add_row

__all__ = ["Demand", "Sink", "Supply"]


class _WithEnergyLimits(Element):
    """An element that is one generator, with a minimum and a maximum of energy over the run."""

    e_sum_min: Amount = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    e_sum_max: Amount = Field(default=math.inf, ge=0.0)

    @model_validator(mode="after")
    def _validate_energy(self) -> Self:
        if self.e_sum_min > self.e_sum_max:
            raise ValueError(
                f"e_sum_min ({self.e_sum_min}) cannot exceed e_sum_max ({self.e_sum_max})"
            )
        return self

    def _limit_energy(self, ctx: Context) -> None:
        """Write the limits as a row of our own: PyPSA's is not scaled (see ``limits.write``)."""
        at_least = self.e_sum_min if self.e_sum_min > 0.0 else None
        at_most = self.e_sum_max if math.isfinite(self.e_sum_max) else None
        if at_least is None and at_most is None:
            return
        name = ctx.name(self.name)
        add_row(
            ctx.builder.network,
            f"{name}: e_sum",
            [("Generator", name, "p", 1.0)],
            at_least=at_least,
            at_most=at_most,
        )


class Supply(_WithEnergyLimits, Asset):
    """A place where a carrier enters the model: solar panels, a fuel, a grid connection.

    ``profile`` names the hourly share of the capacity that can be used, such as the sunshine.

    ``p_min_pu`` is the share of the capacity that must be used in every hour: a number or the name
    of a profile. It cannot exceed what ``profile`` allows in that hour. The same name for both
    means that all that is available must be used. If that can be more than the demand, add a
    ``Sink``, or the model has no solution.

    ``e_sum_min`` and ``e_sum_max`` limit the energy over all snapshots, each counted with the hours
    it stands for. That is a year only if the run is one. For months, quarters or years, or for a
    total over several regions, use a ``Limit``.
    """

    carrier: str = "electricity"
    profile: str | None = None
    p_min_pu: Annotated[float, Field(ge=0.0, le=1.0)] | str = 0.0

    def add_to(self, ctx: Context) -> None:
        """Add one generator."""
        available = 1.0 if self.profile is None else ctx.profile(self.profile)
        minimum = ctx.hourly(self.p_min_pu)
        self._check_minimum(ctx, minimum, available)
        ctx.builder.add_component(
            "Generator",
            ctx.name(self.name),
            bus=ctx.bus(self.carrier),
            carrier=self.carrier,
            capital_cost=self.annualized_capital_cost(),
            marginal_cost=ctx.hourly(self.marginal_cost),
            p_nom=self.p_nom,
            p_nom_extendable=self.p_nom_extendable,
            p_nom_min=self.p_nom_min,
            p_nom_max=self.p_nom_max,
            p_min_pu=minimum,
            p_max_pu=available,
        )
        self._limit_energy(ctx)

    def _check_minimum(
        self, ctx: Context, minimum: float | pd.Series[Any], available: float | pd.Series[Any]
    ) -> None:
        """Refuse a minimum that is negative, or more than what is available.

        The solver would only say "infeasible" or, if the capacity is free, build nothing.
        """
        hours = pd.DataFrame({"min": minimum, "max": available}, index=ctx.builder.snapshots)
        wrong = hours[(hours["min"] < 0.0) | (hours["min"] > hours["max"])]
        if not wrong.empty:
            first = wrong.iloc[0]
            raise ValueError(
                f"{ctx.name(self.name)}: needs 0 <= p_min_pu <= available (the profile, or 1), "
                f"but in snapshot {wrong.index[0]} p_min_pu is {first['min']:.6g} and "
                f"{first['max']:.6g} is available "
                f"({len(wrong)} of {len(hours)} snapshots are wrong)"
            )


class Demand(Element):
    """An amount of a carrier that must be delivered: ``value``, times an hourly ``profile``."""

    carrier: str = "electricity"
    value: Amount = Field(default=1.0, ge=0.0)
    profile: str | None = None

    def add_to(self, ctx: Context) -> None:
        """Add one load."""
        ctx.builder.add_component(
            "Load",
            ctx.name(self.name),
            bus=ctx.bus(self.carrier),
            carrier=self.carrier,
            p_set=self.value * (1.0 if self.profile is None else ctx.profile(self.profile)),
        )


class Sink(_WithEnergyLimits):
    """A place where a carrier may leave the model, in the hours the solver picks.

    The same element is a CO2 cap (``e_sum_max``), a CO2 price (``marginal_cost=80``), an export
    (``marginal_cost=-50``) or wasted heat (all defaults).

    ``marginal_cost`` is paid per unit taken, as in the other elements: negative means income. It is
    a number or the name of an hourly profile. To export at hourly prices, turn their sign around,
    or you pay to export: ``profiles["export"] = -profiles["spot"]``. If a source is cheaper than
    what an export earns, limit one of the two: otherwise the model is "unbounded".

    ``p_nom_max`` limits the power in every hour. ``e_sum_min`` and ``e_sum_max`` limit the total
    over all snapshots, each counted with the hours it stands for. With several regions, all are
    split by region weight, and each region has to keep to its own share.
    """

    carrier: str = "electricity"
    marginal_cost: FiniteFloat | str = 0.0
    p_nom_max: Amount = Field(default=math.inf, ge=0.0)

    def add_to(self, ctx: Context) -> None:
        """Add a generator that only runs negative, so its cost changes sign."""
        # With a power limit its size is that limit, which spares the solver a capacity variable.
        # Without one it must stay extendable: a fixed size cannot be infinite.
        size: dict[str, Any] = (
            {"p_nom": self.p_nom_max, "p_nom_extendable": False}
            if math.isfinite(self.p_nom_max)
            else {"p_nom_extendable": True, "p_nom_max": self.p_nom_max}
        )
        ctx.builder.add_component(
            "Generator",
            ctx.name(self.name),
            bus=ctx.bus(self.carrier),
            carrier=self.carrier,
            marginal_cost=0.0 - ctx.hourly(self.marginal_cost),  # not -0.0
            **size,
            p_min_pu=-1.0,
            p_max_pu=0.0,
        )
        self._limit_energy(ctx)
