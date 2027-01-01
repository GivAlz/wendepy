# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for wendepy.builder and starter blocks."""

import math

import linopy
import numpy as np
import pandas as pd
import pytest

from wendepy import (
    Block,
    DemandSpec,
    ModelBuilder,
    RegionGraph,
    Source,
    StorageSpec,
    TechnologySpec,
    inputs,
)
from wendepy.blocks import ConversionBlock, Converter, PowerBlock, StorageBlock
from wendepy.verify import balance


def _profiles(snapshots: pd.DatetimeIndex) -> pd.DataFrame:
    hours = np.arange(len(snapshots))
    solar = np.round(np.maximum(0.0, np.sin((hours - 6) * np.pi / 12)), 6)
    load = 1.0 + 0.3 * np.sin((hours - 14) * np.pi / 12)
    return pd.DataFrame(
        {
            "solar": solar,
            "north:solar": np.clip(solar * 0.8, 0.0, 1.0),
            "south:solar": np.clip(solar * 1.1, 0.0, 1.0),
            "load": load,
        },
        index=snapshots,
    )


def test_single_node_build_provenance_solve_and_storage_constraints() -> None:
    snapshots = pd.date_range("2025-01-01", periods=24, freq="h")
    src = Source(dataset="synthetic", ref="unit-test")
    builder = ModelBuilder(snapshots=snapshots, profiles=_profiles(snapshots))
    builder.add(
        PowerBlock(
            technologies=[
                TechnologySpec(
                    name="solar",
                    capex=100.0,
                    opex_fix=2.0,
                    lifetime=20.0,
                    wacc=0.0,
                    profile="solar",
                    source=src,
                ),
                TechnologySpec(
                    name="gas",
                    p_nom=25.0,
                    p_nom_extendable=False,
                    capex=20.0,
                    lifetime=20.0,
                    wacc=0.0,
                    marginal_cost=60.0,
                    source=src,
                ),
            ],
            demands=[DemandSpec(name="demand", value=10.0, profile="load", source=src)],
        )
    )
    builder.add(
        StorageBlock(
            storages=[
                StorageSpec(
                    name="battery",
                    capex_energy=10.0,
                    capex_power=5.0,
                    lifetime=10.0,
                    wacc=0.0,
                    efficiency_charge=0.95,
                    efficiency_discharge=0.92,
                    standing_loss=0.002,
                    symmetric_power=True,
                    max_hours=4.0,
                    source=src,
                )
            ]
        )
    )

    n = builder.build()
    prov = inputs(n)
    assert not prov.empty
    assert set(prov["dataset"]) == {"synthetic"}
    assert "ranges" in n.meta

    res = builder.solve(n)
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())
    assert "cost" in res.checks
    # Fixed gas capital cost = 25 * (20 / 20) = 25.0 is included in total cost.
    assert res.solve.objective is not None
    assert math.isclose(res.cost, res.solve.objective + 25.0, rel_tol=1e-9)

    p_charge = float(n.links.loc["battery_charge", "p_nom_opt"])
    # Links are rated at their input: convert the discharge link to what it delivers.
    p_discharge = float(n.links.loc["battery_discharge", "p_nom_opt"]) * 0.92
    e_store = float(n.stores.loc["battery", "e_nom_opt"])
    assert math.isclose(p_charge, p_discharge, rel_tol=1e-6, abs_tol=1e-6)
    assert e_store <= 4.0 * p_discharge + 1e-6


def test_multi_region_splits_weights_and_uses_regional_profiles() -> None:
    snapshots = pd.date_range("2025-01-01", periods=24, freq="h")
    profiles = _profiles(snapshots)
    regions = RegionGraph(nodes=("north", "south"), weights={"north": 0.6, "south": 0.4})
    builder = ModelBuilder(snapshots=snapshots, regions=regions, profiles=profiles)
    builder.add(
        PowerBlock(
            technologies=[
                TechnologySpec(name="solar", capex=100.0, lifetime=20.0, wacc=0.0, profile="solar"),
                TechnologySpec(name="gas", p_nom=30.0, p_nom_extendable=False, marginal_cost=50.0),
            ],
            demands=[DemandSpec(name="demand", value=10.0, profile="load")],
        )
    )
    n = builder.build()
    assert set(n.buses.index) == {"north:electricity", "south:electricity"}
    load0 = float(profiles["load"].iloc[0])
    assert math.isclose(float(n.loads_t.p_set["north:demand"].iloc[0]), 6.0 * load0)
    assert math.isclose(float(n.loads_t.p_set["south:demand"].iloc[0]), 4.0 * load0)
    # Regional solar profiles override the unprefixed fallback.
    assert float(n.generators_t.p_max_pu["south:solar"].max()) > float(
        n.generators_t.p_max_pu["north:solar"].max()
    )

    res = builder.solve(n)
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())


def test_custom_block_adds_constraint_without_editing_core() -> None:
    class GenerationCapBlock:
        def __init__(self, generator: str, max_energy: float) -> None:
            self.generator = generator
            self.max_energy = max_energy

        def add_components(self, builder: ModelBuilder) -> None:
            pass

        def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
            gen_p = model.variables["Generator-p"].loc[:, self.generator]
            model.add_constraints(gen_p.sum() <= self.max_energy, name=f"cap-{self.generator}")

    block = GenerationCapBlock("gas", max_energy=80.0)
    assert isinstance(block, Block)

    snapshots = pd.date_range("2025-01-01", periods=24, freq="h")
    builder = ModelBuilder(snapshots=snapshots, profiles=_profiles(snapshots))
    builder.add(
        PowerBlock(
            technologies=[
                TechnologySpec(name="solar", capex=200.0, lifetime=20.0, wacc=0.0, profile="solar"),
                TechnologySpec(name="gas", p_nom=25.0, p_nom_extendable=False, marginal_cost=10.0),
            ],
            demands=[DemandSpec(name="demand", value=10.0, profile="load")],
        )
    )
    builder.add(
        StorageBlock(
            storages=[StorageSpec(name="battery", capex_energy=5.0, capex_power=2.0, lifetime=10.0)]
        )
    )
    builder.add(block)

    n = builder.build()
    res = builder.solve(n)
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())
    gas_energy = res.components.loc[("Generator", "gas"), "energy"]
    assert isinstance(gas_energy, float)
    assert gas_energy <= 80.0 + 1e-5


def test_builder_error_guards() -> None:
    snapshots = pd.date_range("2025-01-01", periods=2, freq="h")
    builder = ModelBuilder(snapshots=snapshots)
    with pytest.raises(RuntimeError, match="build\\(\\)"):
        _ = builder.network
    with pytest.raises(ValueError, match="non-empty"):
        ModelBuilder(snapshots=[])


def _gas_builder(*blocks: Block) -> ModelBuilder:
    builder = ModelBuilder(snapshots=range(2))
    builder.add(
        PowerBlock(
            technologies=[
                TechnologySpec(name="gas", p_nom=20.0, p_nom_extendable=False, marginal_cost=5.0),
                TechnologySpec(name="oil", p_nom=20.0, p_nom_extendable=False, marginal_cost=9.0),
            ],
            demands=[DemandSpec(name="demand", value=10.0)],
        )
    )
    for block in blocks:
        builder.add(block)
    return builder


class _GasCap:
    """At most 15 units of energy from gas."""

    def add_components(self, builder: ModelBuilder) -> None:
        pass

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        assert "gas" in builder.network.generators.index
        gas = model.variables["Generator-p"].loc[:, "gas"]
        model.add_constraints(gas.sum() <= 15.0, name="gas-cap")


def test_edits_after_build_reach_the_solver_with_block_constraints() -> None:
    builder = _gas_builder(_GasCap())
    n = builder.build()
    assert math.isclose(builder.solve(n).cost, 15 * 5 + 5 * 9)

    # An unchanged network keeps its equations, also after a solve.
    model = n.model
    builder.solve(n)
    assert n.model is model

    n.generators.loc["gas", "marginal_cost"] = 6.0
    assert math.isclose(builder.solve(n).cost, 15 * 6 + 5 * 9)
    n.loads.loc["demand", "p_set"] = 12.0
    assert math.isclose(builder.solve(n).cost, 15 * 6 + 9 * 9)
    n.generators_t.marginal_cost["oil"] = pd.Series([10.0, 10.0], index=n.snapshots)
    assert math.isclose(builder.solve(n).cost, 15 * 6 + 9 * 10)
    n.generators.loc["oil", "p_nom"] = 1.0
    assert not builder.solve(n).solve.ok


def test_edit_after_build_does_not_discard_manual_model_changes() -> None:
    builder = _gas_builder()
    n = builder.build()
    gas = n.model.variables["Generator-p"].loc[:, "gas"]
    n.model.add_constraints(gas.sum() <= 15.0, name="by-hand")
    assert math.isclose(builder.solve(n).cost, 15 * 5 + 5 * 9)
    n.generators.loc["gas", "marginal_cost"] = 6.0
    with pytest.raises(RuntimeError, match="by-hand"):
        builder.solve(n)


def test_cost_check_notices_a_cost_the_solver_did_not_use() -> None:
    builder = _gas_builder()
    n = builder.build()
    cost = builder.solve(n).cost
    assert balance.check(n, reported_cost=cost)["cost"] <= 1.0
    n.generators.loc["gas", "marginal_cost"] = 50.0
    with pytest.raises(RuntimeError, match="cost"):
        balance.check(n, reported_cost=cost)


@pytest.mark.parametrize("extendable", [True, False])
def test_storage_power_is_rated_on_the_carrier_side(extendable: bool) -> None:
    profiles = pd.DataFrame({"solar": [1.0, 1.0, 0.0, 0.0]})
    builder = ModelBuilder(snapshots=range(4), profiles=profiles)
    builder.add(
        PowerBlock(
            technologies=[
                TechnologySpec(name="solar", p_nom=9.0, p_nom_extendable=False, profile="solar"),
                TechnologySpec(
                    name="backup", p_nom=9.0, p_nom_extendable=False, marginal_cost=100.0
                ),
            ],
            demands=[DemandSpec(name="demand", value=3.0)],
        )
    )
    spec = StorageSpec(
        name="battery",
        p_nom=2.0,
        p_nom_max=2.0,
        p_nom_extendable=extendable,
        capex_power=1.0,
        lifetime=1.0,
        wacc=0.0,
        e_nom=50.0,
        e_nom_extendable=False,
        efficiency_charge=0.8,
        efficiency_discharge=0.8,
    )
    builder.add(StorageBlock(storages=[spec]))
    n = builder.build()
    res = builder.solve(n)

    # Charging at 2 for 2 hours stores 3.2 and gives back 2.56 of the 6 needed at night.
    assert math.isclose(float(n.links_t.p0["battery_charge"].max()), 2.0, abs_tol=1e-6)
    assert -float(n.links_t.p1["battery_discharge"].min()) <= 2.0 + 1e-6
    # 2 units of power at 1 each, whichever side PyPSA counts them on.
    assert math.isclose(res.cost, 2.0 + 100.0 * (6.0 - 2.56), rel_tol=1e-9)
    assert res.checks["storage"] <= 1.0

    n.links.loc["battery_discharge", "p_nom_opt"] = 2.0
    with pytest.raises(RuntimeError, match="equal charge and discharge power"):
        balance.check(n)


def test_store_of_a_mass_carrier_keeps_its_unit_and_has_no_energy_loss() -> None:
    class CO2Source:
        def add_components(self, builder: ModelBuilder) -> None:
            bus = builder.ensure_bus("system", "co2", unit="kg/h")
            builder.network.add("Generator", "source", bus=bus, p_nom=9.0, marginal_cost=1.0)
            builder.network.add("Load", "sink", bus=bus, p_set=[0.0, 3.0])

        def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
            pass

    tank = StorageBlock(
        storages=[StorageSpec(name="tank", carrier="co2", capex_energy=0.01, standing_loss=0.1)]
    )
    builder = ModelBuilder(snapshots=range(2)).add(CO2Source()).add(tank)
    n = builder.build()
    assert n.buses.at["tank_store", "unit"] == "kg/h"
    n.generators.loc["source", "p_nom"] = 2.0  # too small for the peak: the tank must be used
    res = builder.solve(n)
    assert float(n.stores_t.e["tank"].max()) > 0.5
    assert float(res.annual["loss"].abs().sum()) == 0.0

    with pytest.raises(ValueError, match="unit"):
        ModelBuilder(snapshots=range(2)).add(tank).add(CO2Source()).build()


@pytest.mark.parametrize(
    ("blocks", "match"),
    [
        ([PowerBlock(technologies=[TechnologySpec(name="gas")])], "Generator named 'gas'"),
        (
            [
                StorageBlock(storages=[StorageSpec(name="battery")]),
                ConversionBlock(
                    conversions=[
                        Converter(name="battery_charge", input="gas", outputs={"heat": 1.0})
                    ]
                ),
            ],
            "Link named 'battery_charge'",
        ),
    ],
)
def test_repeated_component_name_raises(blocks: list[Block], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _gas_builder(*blocks).build()


def test_kinds_have_their_own_names_and_a_builder_can_build_twice() -> None:
    builder = ModelBuilder(snapshots=range(1))
    builder.add(
        PowerBlock(
            technologies=[TechnologySpec(name="heat", carrier="heat", marginal_cost=1.0)],
            demands=[DemandSpec(name="heat", carrier="heat", value=1.0)],
        )
    )
    for _ in range(2):
        n = builder.build()
        assert list(n.generators.index) == list(n.loads.index) == ["heat"]


def test_buses_know_their_region() -> None:
    regions = RegionGraph(nodes=("north", "south"), weights={"north": 0.5, "south": 0.5})
    builder = ModelBuilder(snapshots=range(1), regions=regions)
    builder.add(
        PowerBlock(
            technologies=[TechnologySpec(name="gas", marginal_cost=1.0)],
            demands=[DemandSpec(name="load", value=1.0)],
        )
    )
    n = builder.build()
    assert n.buses["location"].to_dict() == {
        "north:electricity": "north",
        "south:electricity": "south",
    }
