# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for sinks and the results per component, against cases solved by hand."""

import math

import pandas as pd
import pytest
from pydantic import ValidationError

from wendepy import (
    DemandSpec,
    ModelBuilder,
    RegionGraph,
    Results,
    SinkSpec,
    StorageSpec,
    TechnologySpec,
    inputs,
)
from wendepy.blocks import ConversionBlock, Converter, PowerBlock, StorageBlock


def _solve(builder: ModelBuilder) -> Results:
    result = builder.solve(builder.build())
    assert result.solve.ok
    assert all(ratio <= 1.0 for ratio in result.checks.values())
    assert math.isclose(result.components["cost"].sum(), result.cost, abs_tol=1e-9)
    return result


def _value(res: Results, kind: str, name: str, column: str) -> float:
    return float(res.components[column].to_dict()[kind, name])


def _source(name: str, carrier: str, cost: float, **extra: object) -> TechnologySpec:
    fixed = {"p_nom": 100.0, "p_nom_extendable": False, **extra}
    return TechnologySpec.model_validate(
        {"name": name, "carrier": carrier, "marginal_cost": cost, **fixed}
    )


def _two_plants(air: SinkSpec) -> Results:
    """Serve 10 for two snapshots of 3 hours: 60 in total, from coal (dirty) or gas (dear)."""
    builder = ModelBuilder(snapshots=range(2), snapshot_weightings=3.0, units={"co2": "t/h"})
    builder.add(
        PowerBlock(
            technologies=[_source("coal", "coal", 10.0), _source("gas", "gas", 30.0)],
            demands=[DemandSpec(name="load", value=10.0)],
            sinks=[air],
        )
    )
    builder.add(
        ConversionBlock(
            conversions=[
                Converter(
                    name=f"{fuel} plant",
                    input=fuel,
                    outputs={"electricity": 1.0, "co2": co2},
                    rated_on="electricity",
                )
                for fuel, co2 in (("coal", 1.0), ("gas", 0.5))
            ]
        )
    )
    return _solve(builder)


def test_co2_cap_counts_hours_and_shifts_production() -> None:
    res = _two_plants(SinkSpec(name="air", carrier="co2", e_sum_max=45.0))
    # coal + gas = 60 and coal + gas / 2 = 45: 30 from each.
    assert math.isclose(_value(res, "Link", "coal plant", "energy"), 30.0)
    assert math.isclose(_value(res, "Link", "gas plant", "energy"), 30.0)
    assert math.isclose(res.cost, 30 * 10 + 30 * 30)
    assert math.isclose(res.annual["energy"].to_dict()["co2", "sink", "air"], -45.0)


@pytest.mark.parametrize(("price", "cost"), [(39.0, 60 * 49), (41.0, 60 * 30 + 30 * 41)])
def test_co2_price_switches_the_plant(price: float, cost: float) -> None:
    # Gas saves half a ton for 20 more, so it wins above a price of 40.
    res = _two_plants(SinkSpec(name="air", carrier="co2", marginal_cost=price))
    assert math.isclose(res.cost, cost)


def test_export_sells_the_cheapest_hours_up_to_its_limits() -> None:
    profiles = pd.DataFrame({"sun": [1.0, 0.5, 0.0]})
    builder = ModelBuilder(snapshots=range(3), profiles=profiles)
    builder.add(
        PowerBlock(
            technologies=[
                _source("solar", "electricity", 0.0, p_nom=10.0, profile="sun"),
                _source("gas", "electricity", 60.0),
            ],
            demands=[DemandSpec(name="load", value=2.0)],
            sinks=[SinkSpec(name="export", marginal_cost=-50.0, p_nom_max=4.0, e_sum_max=6.0)],
        )
    )
    res = _solve(builder)
    # Solar leaves 8 and 3 after the load. Gas at 60 is never worth exporting at 50.
    assert math.isclose(_value(res, "Generator", "export", "energy"), -6.0)
    assert math.isclose(_value(res, "Generator", "export", "cost"), -300.0)
    assert math.isclose(_value(res, "Generator", "solar", "curtailed"), 11.0 - 6.0)
    assert _value(res, "Generator", "gas", "curtailed") == 0.0
    assert math.isclose(_value(res, "Generator", "gas", "cost"), 120.0)
    assert res.network.generators_t.p["export"].min() >= -4.0 - 1e-9


def test_surplus_heat_can_be_dumped_for_free() -> None:
    builder = ModelBuilder(snapshots=range(1))
    builder.add(
        PowerBlock(
            technologies=[_source("gas", "gas", 1.0)],
            demands=[
                DemandSpec(name="load", value=4.0),
                DemandSpec(name="heating", carrier="heat", value=1.0),
            ],
            sinks=[SinkSpec(name="cooler", carrier="heat")],
        )
    )
    chp = Converter(
        name="chp",
        input="gas",
        outputs={"electricity": 0.4, "heat": 0.5},
        rated_on="electricity",
    )
    builder.add(ConversionBlock(conversions=[chp]))
    res = _solve(builder)
    # 4 of electricity needs 10 of gas, which gives 5 of heat for a demand of 1.
    assert math.isclose(_value(res, "Generator", "cooler", "energy"), -4.0)


def test_limits_are_split_by_region_weight() -> None:
    regions = RegionGraph(nodes=("north", "south"), weights={"north": 3.0, "south": 1.0})
    builder = ModelBuilder(snapshots=range(1), regions=regions)
    export = SinkSpec(name="export", marginal_cost=-1.0, p_nom_max=20.0, e_sum_max=8.0)
    builder.add(PowerBlock(technologies=[_source("wind", "electricity", 0.0)], sinks=[export]))
    res = _solve(builder)
    assert math.isclose(_value(res, "Generator", "north:export", "energy"), -6.0)
    assert math.isclose(_value(res, "Generator", "south:export", "energy"), -2.0)
    table = inputs(res.network).set_index(["component", "parameter"])["value"]
    assert table["north:export", "e_sum_max"] == 6.0


def test_storage_power_is_reported_at_the_grid() -> None:
    profiles = pd.DataFrame({"sun": [1.0, 0.0], "evening": [0.0, 1.0]})
    builder = ModelBuilder(snapshots=range(2), profiles=profiles)
    builder.add(
        PowerBlock(
            technologies=[_source("solar", "electricity", 0.0, profile="sun")],
            demands=[DemandSpec(name="load", value=4.0, profile="evening")],
        )
    )
    battery = StorageSpec(
        name="battery",
        efficiency_discharge=0.8,
        capex_power=10.0,
        lifetime=1.0,
        wacc=0.0,
        symmetric_power=False,
    )
    builder.add(StorageBlock(storages=[battery]))
    res = _solve(builder)
    assert math.isclose(_value(res, "Link", "battery_discharge", "capacity"), 4.0)
    assert math.isclose(_value(res, "Link", "battery_discharge", "capital_cost"), 10.0)
    assert math.isclose(_value(res, "Link", "battery_discharge", "cost"), 40.0)


def test_converter_on_a_store_bus_is_not_rescaled_as_storage() -> None:
    class CO2Tank:
        def add_components(self, builder: ModelBuilder) -> None:
            bus = builder.ensure_bus("system", "co2")
            builder.network.add(
                "Store", "co2_tank", bus=bus, e_nom=100.0, e_initial=50.0, e_cyclic=False
            )

        def add_constraints(self, builder: ModelBuilder, model: object) -> None:
            pass

    builder = ModelBuilder(snapshots=range(2), units={"co2": "t/h"})
    builder.add(CO2Tank())
    builder.add(PowerBlock(demands=[DemandSpec(name="ch4_load", carrier="ch4", value=4.0)]))
    builder.add(
        ConversionBlock(
            conversions=[
                Converter(
                    name="methanation",
                    input="co2",
                    outputs={"ch4": 0.5},
                    capex=10.0,
                    lifetime=1.0,
                    wacc=0.0,
                )
            ]
        )
    )
    res = _solve(builder)
    assert math.isclose(_value(res, "Link", "methanation", "capacity"), 4.0)
    assert math.isclose(_value(res, "Link", "methanation", "capital_cost"), 10.0)
    assert math.isclose(_value(res, "Link", "methanation", "cost"), 40.0)
    # Nor is it labeled as storage in the annual table.
    flows = set(res.annual.index)
    assert ("co2", "conversion in", "methanation") in flows
    assert ("ch4", "conversion out", "methanation") in flows


def test_discharge_efficiency_can_be_edited_to_zero() -> None:
    builder = ModelBuilder(snapshots=range(1))
    builder.add(
        PowerBlock(
            technologies=[_source("gas", "electricity", 1.0)],
            demands=[DemandSpec(name="load", value=1.0)],
        )
    )
    builder.add(StorageBlock(storages=[StorageSpec(name="battery", symmetric_power=False)]))
    network = builder.build()
    network.links.loc["battery_discharge", "efficiency"] = 0.0
    res = builder.solve(network)
    assert res.solve.ok
    assert math.isclose(res.cost, 1.0)


def test_dynamic_bounds_classify_sinks_and_exclude_them_from_curtailment() -> None:
    builder = ModelBuilder(snapshots=range(2))
    builder.add(
        PowerBlock(
            technologies=[
                _source("gen", "electricity", 1.0, p_nom=10.0),
                _source("dyn_sink", "electricity", 5.0, p_nom=3.0),
            ],
            demands=[DemandSpec(name="load", value=2.0)],
            sinks=[SinkSpec(name="static_sink", marginal_cost=-2.0, p_nom_max=3.0)],
        )
    )
    n = builder.build()
    n.generators_t.p_min_pu["dyn_sink"] = [-1.0, -1.0]
    n.generators_t.p_max_pu["dyn_sink"] = [0.0, 0.0]
    n.generators_t.p_max_pu["static_sink"] = [0.0, 0.0]
    res = builder.solve(n)
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())
    assert _value(res, "Generator", "dyn_sink", "curtailed") == 0.0
    assert _value(res, "Generator", "static_sink", "curtailed") == 0.0
    assert ("electricity", "sink", "dyn_sink") in res.annual.index
    assert ("electricity", "sink", "static_sink") in res.annual.index

    # Overriding a static sink's p_max_pu > 0 lets it generate, so it is no longer a sink.
    n.generators_t.p_max_pu["static_sink"] = [1.0, 1.0]
    res2 = builder.solve(n)
    assert res2.solve.ok
    assert ("electricity", "generation", "static_sink") in res2.annual.index


@pytest.mark.parametrize("limit", [0.0, 4.0, math.inf])
def test_sink_with_a_power_limit_has_a_fixed_size(limit: float) -> None:
    builder = ModelBuilder(snapshots=range(1))
    builder.add(
        PowerBlock(
            technologies=[_source("wind", "electricity", 0.0, p_nom=10.0)],
            sinks=[SinkSpec(name="export", marginal_cost=-1.0, p_nom_max=limit)],
        )
    )
    res = _solve(builder)
    model = res.network.model
    sized = (
        model.variables["Generator-p_nom"].indexes["name"]
        if "Generator-p_nom" in model.variables
        else []
    )
    assert ("export" in sized) == math.isinf(limit)
    assert bool(res.network.generators.at["export", "p_nom_extendable"]) == math.isinf(limit)
    # Each unit of the 10 that leaves earns 1.
    sold = min(limit, 10.0)
    assert math.isclose(res.cost, -sold, abs_tol=1e-9)
    assert math.isclose(_value(res, "Generator", "export", "energy"), -sold, abs_tol=1e-9)
    assert math.isclose(_value(res, "Generator", "export", "capacity"), sold if limit else 0.0)


def test_sink_rejects_bad_values() -> None:
    for bad in (
        {"name": " "},
        {"p_nom_max": -1.0},
        {"e_sum_max": -1.0},
        {"p_nom_max": math.nan},
        {"e_sum_max": math.nan},
        {"marginal_cost": math.inf},
        {"marginal_cost": math.nan},
    ):
        with pytest.raises(ValidationError):
            SinkSpec.model_validate({"name": "sink", **bad})
