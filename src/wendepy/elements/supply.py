# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Where a carrier enters the model, and where it leaves."""

from __future__ import annotations

import math
from typing import Any

from pydantic import Field

from wendepy.elements.base import Amount, Asset, Context, Element

__all__ = ["Demand", "Sink", "Supply"]


class Supply(Asset):
    """A place where a carrier enters the model: solar panels, a fuel, a grid connection.

    ``profile`` names the hourly share of the capacity that can be used, such as the sunshine.
    """

    carrier: str = "electricity"
    profile: str | None = None

    def add_to(self, ctx: Context) -> None:
        """Add one generator."""
        ctx.builder.add_component(
            "Generator",
            ctx.name(self.name),
            bus=ctx.bus(self.carrier),
            carrier=self.carrier,
            capital_cost=self.annualized_capital_cost(),
            marginal_cost=self.marginal_cost,
            p_nom=self.p_nom,
            p_nom_extendable=self.p_nom_extendable,
            p_nom_min=self.p_nom_min,
            p_nom_max=self.p_nom_max,
            p_max_pu=1.0 if self.profile is None else ctx.profile(self.profile),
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


class Sink(Element):
    """A place where a carrier may leave the model, in the hours the solver picks.

    The same element is a CO2 cap (``e_sum_max``), a CO2 price (``marginal_cost=80``), an export
    (``marginal_cost=-50``) or wasted heat (all defaults).

    ``marginal_cost`` is paid per unit taken, as in the other elements: negative means income.
    ``p_nom_max`` limits the power in every hour. ``e_sum_max`` limits the total over all snapshots,
    each counted with the hours it stands for. With several regions, both are split by region
    weight, and each region has to keep to its own share.
    """

    carrier: str = "electricity"
    marginal_cost: float = Field(default=0.0, allow_inf_nan=False)
    p_nom_max: Amount = Field(default=math.inf, ge=0.0)
    e_sum_max: Amount = Field(default=math.inf, ge=0.0)

    def add_to(self, ctx: Context) -> None:
        """Add a generator that only runs negative, so cost and yearly limit change sign."""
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
            marginal_cost=-self.marginal_cost or 0.0,
            **size,
            p_min_pu=-1.0,
            p_max_pu=0.0,
            e_sum_min=-self.e_sum_max or 0.0,
        )
