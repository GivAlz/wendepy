# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Storage of any carrier."""

from __future__ import annotations

import math

from pydantic import Field

from wendepy import econ
from wendepy.elements.base import Amount, Context, Element
from wendepy.limits import add_row

__all__ = ["Storage"]


class Storage(Element):
    """Takes a carrier now and gives it back later: a battery, a hot water tank, a gas cavern.

    Power (``p_nom``, ``p_nom_max``, ``capex_power``, ``max_hours``) is rated on the carrier side:
    a 1 kW battery delivers 1 kW and, with ``symmetric_power``, draws at most 1 kW to charge. Energy
    (``e_nom``) is what the store holds.
    """

    carrier: str = "electricity"
    capex_energy: float = Field(default=0.0, ge=0.0)
    opex_fix_energy: float = Field(default=0.0, ge=0.0)
    capex_power: float = Field(default=0.0, ge=0.0)
    opex_fix_power: float = Field(default=0.0, ge=0.0)
    lifetime: float = Field(default=15.0, gt=0.0)
    wacc: float = Field(default=0.07, ge=0.0)
    efficiency_charge: float = Field(default=1.0, gt=0.0, le=1.0)
    efficiency_discharge: float = Field(default=1.0, gt=0.0, le=1.0)
    standing_loss: float = Field(default=0.0, ge=0.0, lt=1.0)
    e_cyclic: bool = True
    e_initial: Amount = Field(default=0.0, ge=0.0)
    e_nom: Amount = Field(default=0.0, ge=0.0)
    e_nom_extendable: bool = True
    e_nom_max: Amount = Field(default=math.inf, gt=0.0)
    p_nom: Amount = Field(default=0.0, ge=0.0)
    p_nom_extendable: bool = True
    p_nom_max: Amount = Field(default=math.inf, gt=0.0)
    symmetric_power: bool = True
    max_hours: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)

    def annualized_energy_cost(self) -> float:
        """Return annualized fixed cost per unit of energy capacity."""
        return econ.annualized_unit_cost(
            self.capex_energy, self.opex_fix_energy, self.wacc, self.lifetime
        )

    def annualized_power_cost(self) -> float:
        """Return annualized fixed cost per unit of power capacity."""
        return econ.annualized_unit_cost(
            self.capex_power, self.opex_fix_power, self.wacc, self.lifetime
        )

    def add_to(self, ctx: Context) -> None:
        """Add a store on a node of its own, and the links that charge and discharge it."""
        n = ctx.builder.network
        outside = ctx.bus(self.carrier)
        inner_carrier = f"{self.name}_store"
        inside = ctx.bus(inner_carrier, unit=str(n.buses.at[outside, "unit"]))
        store = ctx.name(self.name)
        charge, discharge = ctx.name(f"{self.name}_charge"), ctx.name(f"{self.name}_discharge")
        # Power is rated on the carrier side. PyPSA rates a link at its input, which for the
        # discharge link is the store side: divide by the efficiency.
        eta = self.efficiency_discharge

        ctx.builder.add_component(
            "Store",
            store,
            bus=inside,
            carrier=inner_carrier,
            e_nom=self.e_nom,
            e_nom_extendable=self.e_nom_extendable,
            e_nom_max=self.e_nom_max,
            e_cyclic=self.e_cyclic,
            e_initial=self.e_initial,
            standing_loss=self.standing_loss,
            capital_cost=self.annualized_energy_cost(),
        )
        ctx.builder.add_component(
            "Link",
            charge,
            bus0=outside,
            bus1=inside,
            carrier=self.carrier,
            efficiency=self.efficiency_charge,
            p_nom=self.p_nom,
            p_nom_extendable=self.p_nom_extendable,
            p_nom_max=self.p_nom_max,
            capital_cost=0.0,
        )
        ctx.builder.add_component(
            "Link",
            discharge,
            bus0=inside,
            bus1=outside,
            carrier=self.carrier,
            efficiency=eta,
            p_nom=self.p_nom / eta,
            p_nom_extendable=self.p_nom_extendable,
            p_nom_max=self.p_nom_max / eta,
            capital_cost=self.annualized_power_cost() * eta,
        )
        n.meta.setdefault("storage_discharge", []).append(discharge)
        if self.symmetric_power:
            add_row(
                n,
                f"{store}: equal charge and discharge power",
                [("Link", charge, "p_nom", 1.0), ("Link", discharge, "p_nom", -1.0)],
                equal_to=0.0,
            )
        if self.max_hours is not None:
            add_row(
                n,
                f"{store}: max_hours",
                [("Store", store, "e_nom", 1.0), ("Link", discharge, "p_nom", -self.max_hours)],
                at_most=0.0,
            )
