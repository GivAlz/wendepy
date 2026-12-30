# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Supply and demand building block."""

from __future__ import annotations

import math
from collections.abc import Sequence

import linopy

from wendepy.builder import ModelBuilder
from wendepy.specs import DemandSpec, TechnologySpec

__all__ = ["PowerBlock"]


def _scale(value: float, weight: float) -> float:
    return value * weight if math.isfinite(value) else math.inf


class PowerBlock:
    """Adds generation technologies and demand loads across all regions in the builder."""

    def __init__(
        self,
        *,
        technologies: Sequence[TechnologySpec] = (),
        demands: Sequence[DemandSpec] = (),
    ) -> None:
        self.technologies = tuple(technologies)
        self.demands = tuple(demands)

    def add_components(self, builder: ModelBuilder) -> None:
        """Register generators, loads, and provenance records for every region."""
        n = builder.network
        for region in builder.regions.nodes:
            w = builder.regions.weight(region)
            for tech in self.technologies:
                bus = builder.ensure_bus(region, tech.carrier)
                name = builder.component_name(region, tech.name)
                p_nom = tech.p_nom * w
                p_nom_min = tech.p_nom_min * w
                p_nom_max = _scale(tech.p_nom_max, w)
                capital_cost = tech.annualized_capital_cost()
                if tech.profile is not None:
                    n.add(
                        "Generator",
                        name,
                        bus=bus,
                        carrier=tech.carrier,
                        capital_cost=capital_cost,
                        marginal_cost=tech.marginal_cost,
                        efficiency=tech.efficiency,
                        p_nom=p_nom,
                        p_nom_extendable=tech.p_nom_extendable,
                        p_nom_min=p_nom_min,
                        p_nom_max=p_nom_max,
                        p_max_pu=builder.profile(region, tech.profile),
                    )
                else:
                    n.add(
                        "Generator",
                        name,
                        bus=bus,
                        carrier=tech.carrier,
                        capital_cost=capital_cost,
                        marginal_cost=tech.marginal_cost,
                        efficiency=tech.efficiency,
                        p_nom=p_nom,
                        p_nom_extendable=tech.p_nom_extendable,
                        p_nom_min=p_nom_min,
                        p_nom_max=p_nom_max,
                    )
                builder.record(name, "capex", tech.capex, tech.source)
                builder.record(name, "opex_fix", tech.opex_fix, tech.source)
                builder.record(name, "marginal_cost", tech.marginal_cost, tech.source)
                builder.record(name, "lifetime", tech.lifetime, tech.source)
                builder.record(name, "wacc", tech.wacc, tech.source)
                builder.record(name, "p_nom_max", p_nom_max, tech.source)

            for dem in self.demands:
                bus = builder.ensure_bus(region, dem.carrier)
                name = builder.component_name(region, dem.name)
                scale = dem.value * w
                p_set = (
                    builder.profile(region, dem.profile) * scale
                    if dem.profile is not None
                    else scale
                )
                n.add("Load", name, bus=bus, carrier=dem.carrier, p_set=p_set)
                builder.record(name, "demand", scale, dem.source)

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        """No extra LP constraints are required for basic supply and demand."""
