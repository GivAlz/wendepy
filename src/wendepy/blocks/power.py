# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Supply and demand building block."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import linopy

from wendepy.builder import ModelBuilder
from wendepy.specs import DemandSpec, SinkSpec, TechnologySpec

__all__ = ["PowerBlock"]


def _scale(value: float, weight: float) -> float:
    return value * weight if math.isfinite(value) else math.inf


class PowerBlock:
    """Adds generation technologies, demand loads and sinks across all regions in the builder."""

    def __init__(
        self,
        *,
        technologies: Sequence[TechnologySpec] = (),
        demands: Sequence[DemandSpec] = (),
        sinks: Sequence[SinkSpec] = (),
    ) -> None:
        self.technologies = tuple(technologies)
        self.demands = tuple(demands)
        self.sinks = tuple(sinks)

    def add_components(self, builder: ModelBuilder) -> None:
        """Register generators, loads, sinks, and provenance records for every region."""
        for region in builder.regions.nodes:
            w = builder.regions.weight(region)
            for tech in self.technologies:
                bus = builder.ensure_bus(region, tech.carrier)
                name = builder.component_name(region, tech.name)
                p_nom = tech.p_nom * w
                p_nom_min = tech.p_nom_min * w
                p_nom_max = _scale(tech.p_nom_max, w)
                builder.add_component(
                    "Generator",
                    name,
                    bus=bus,
                    carrier=tech.carrier,
                    capital_cost=tech.annualized_capital_cost(),
                    marginal_cost=tech.marginal_cost,
                    efficiency=tech.efficiency,
                    p_nom=p_nom,
                    p_nom_extendable=tech.p_nom_extendable,
                    p_nom_min=p_nom_min,
                    p_nom_max=p_nom_max,
                    p_max_pu=1.0 if tech.profile is None else builder.profile(region, tech.profile),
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
                builder.add_component("Load", name, bus=bus, carrier=dem.carrier, p_set=p_set)
                builder.record(name, "demand", scale, dem.source)

            for sink in self.sinks:
                bus = builder.ensure_bus(region, sink.carrier)
                name = builder.component_name(region, sink.name)
                p_nom_max = _scale(sink.p_nom_max, w)
                e_sum_max = _scale(sink.e_sum_max, w)
                # A generator that only runs negative, so cost and yearly limit change sign. With a
                # power limit its size is that limit, which spares the solver a capacity variable.
                # Without one it must stay extendable: a fixed size cannot be infinite.
                size: dict[str, Any] = (
                    {"p_nom": p_nom_max, "p_nom_extendable": False}
                    if math.isfinite(p_nom_max)
                    else {"p_nom_extendable": True, "p_nom_max": p_nom_max}
                )
                builder.add_component(
                    "Generator",
                    name,
                    bus=bus,
                    carrier=sink.carrier,
                    marginal_cost=-sink.marginal_cost or 0.0,
                    **size,
                    p_min_pu=-1.0,
                    p_max_pu=0.0,
                    e_sum_min=-e_sum_max or 0.0,
                )
                builder.record(name, "marginal_cost", sink.marginal_cost, sink.source)
                builder.record(name, "p_nom_max", p_nom_max, sink.source)
                builder.record(name, "e_sum_max", e_sum_max, sink.source)

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        """No extra LP constraints are required for basic supply and demand."""
