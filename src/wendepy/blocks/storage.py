# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Carrier-agnostic energy storage building block."""

from __future__ import annotations

from collections.abc import Sequence

import linopy

from wendepy.blocks.power import _scale
from wendepy.builder import ModelBuilder
from wendepy.specs import StorageSpec

__all__ = ["StorageBlock"]


class StorageBlock:
    """Adds stores with charge/discharge links and optional symmetry or duration constraints."""

    def __init__(self, *, storages: Sequence[StorageSpec] = ()) -> None:
        self.storages = tuple(storages)

    def add_components(self, builder: ModelBuilder) -> None:
        """Register stores, charge/discharge links, and provenance records for every region."""
        n = builder.network
        for region in builder.regions.nodes:
            w = builder.regions.weight(region)
            for spec in self.storages:
                main_bus = builder.ensure_bus(region, spec.carrier)
                store_carrier = f"{spec.name}_store"
                store_bus = builder.ensure_bus(
                    region, store_carrier, unit=str(n.buses.at[main_bus, "unit"])
                )
                store_name = builder.component_name(region, spec.name)
                charge_name = builder.component_name(region, f"{spec.name}_charge")
                discharge_name = builder.component_name(region, f"{spec.name}_discharge")

                e_nom = spec.e_nom * w
                e_nom_max = _scale(spec.e_nom_max, w)
                e_initial = spec.e_initial * w
                p_nom = spec.p_nom * w
                p_nom_max = _scale(spec.p_nom_max, w)
                # Power is rated on the carrier side. PyPSA rates a link at its input, which for
                # the discharge link is the store side: divide by the efficiency.
                eta = spec.efficiency_discharge

                builder.add_component(
                    "Store",
                    store_name,
                    bus=store_bus,
                    carrier=store_carrier,
                    e_nom=e_nom,
                    e_nom_extendable=spec.e_nom_extendable,
                    e_nom_max=e_nom_max,
                    e_cyclic=spec.e_cyclic,
                    e_initial=e_initial,
                    standing_loss=spec.standing_loss,
                    capital_cost=spec.annualized_energy_cost(),
                )
                builder.add_component(
                    "Link",
                    charge_name,
                    bus0=main_bus,
                    bus1=store_bus,
                    carrier=spec.carrier,
                    efficiency=spec.efficiency_charge,
                    p_nom=p_nom,
                    p_nom_extendable=spec.p_nom_extendable,
                    p_nom_max=p_nom_max,
                    capital_cost=0.0,
                )
                builder.add_component(
                    "Link",
                    discharge_name,
                    bus0=store_bus,
                    bus1=main_bus,
                    carrier=spec.carrier,
                    efficiency=eta,
                    p_nom=p_nom / eta,
                    p_nom_extendable=spec.p_nom_extendable,
                    p_nom_max=p_nom_max / eta,
                    capital_cost=spec.annualized_power_cost() * eta,
                )
                n.meta.setdefault("storage_discharge", []).append(discharge_name)
                if spec.symmetric_power:
                    n.meta.setdefault("symmetric_storage", []).append([charge_name, discharge_name])

                builder.record(store_name, "capex_energy", spec.capex_energy, spec.source)
                builder.record(store_name, "capex_power", spec.capex_power, spec.source)
                builder.record(store_name, "efficiency_charge", spec.efficiency_charge, spec.source)
                builder.record(
                    store_name, "efficiency_discharge", spec.efficiency_discharge, spec.source
                )
                builder.record(store_name, "standing_loss", spec.standing_loss, spec.source)
                builder.record(store_name, "lifetime", spec.lifetime, spec.source)
                builder.record(store_name, "wacc", spec.wacc, spec.source)

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        """Attach optional symmetric power and maximum energy-to-power ratio constraints."""
        for region in builder.regions.nodes:
            for spec in self.storages:
                eta = spec.efficiency_discharge
                store_name = builder.component_name(region, spec.name)
                charge_name = builder.component_name(region, f"{spec.name}_charge")
                discharge_name = builder.component_name(region, f"{spec.name}_discharge")

                if spec.symmetric_power and spec.p_nom_extendable:
                    link_p = model.variables["Link-p_nom"]
                    model.add_constraints(
                        link_p.at[charge_name] - eta * link_p.at[discharge_name] == 0,
                        name=f"Storage-symmetric-{store_name}",
                    )
                if spec.max_hours is not None and spec.e_nom_extendable and spec.p_nom_extendable:
                    store_e = model.variables["Store-e_nom"]
                    link_p = model.variables["Link-p_nom"]
                    model.add_constraints(
                        store_e.at[store_name] - spec.max_hours * eta * link_p.at[discharge_name]
                        <= 0,
                        name=f"Storage-max-hours-{store_name}",
                    )
