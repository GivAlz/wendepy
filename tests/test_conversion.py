# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for machines and wendepy.blocks.conversion, against cases solved by hand."""

import math
from collections.abc import Sequence
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from wendepy import DemandSpec, ModelBuilder, RegionGraph, Results, TechnologySpec, inputs
from wendepy.blocks import (
    Context,
    Conversion,
    ConversionBlock,
    Converter,
    HeatPump,
    Mode,
    PowerBlock,
)
from wendepy.verify import balance


def _solve(
    machine: Conversion,
    demands: dict[str, list[float]],
    prices: dict[str, float],
    **profiles: list[float],
) -> Results:
    """Meet hourly demands with one machine, buying its inputs at fixed prices."""
    hours = len(next(iter(demands.values())))
    frame = pd.DataFrame({**{f"{k} demand": v for k, v in demands.items()}, **profiles})
    builder = ModelBuilder(snapshots=range(hours), profiles=frame, units={"co2": "t/h"})
    builder.add(
        PowerBlock(
            technologies=[
                TechnologySpec(
                    name=f"{carrier} supply",
                    carrier=carrier,
                    p_nom=1000.0,
                    p_nom_extendable=False,
                    marginal_cost=price,
                )
                for carrier, price in prices.items()
            ],
            demands=[
                DemandSpec(name=f"{k} load", carrier=k, profile=f"{k} demand") for k in demands
            ],
        )
    )
    builder.add(ConversionBlock(conversions=[machine]))
    result = builder.solve(builder.build())
    if result.solve.ok:
        assert all(ratio <= 1.0 for ratio in result.checks.values())
    return result


def test_boiler_is_sized_and_paid_per_unit_of_output() -> None:
    boiler = Converter(
        name="boiler",
        input="gas",
        outputs={"heat": 0.8},
        capex=10.0,
        lifetime=1.0,
        wacc=0.0,
        marginal_cost=0.5,
    )
    res = _solve(boiler, {"heat": [4.0, 8.0]}, {"gas": 1.0})
    # 8 of heat capacity at 10, 12 of heat at 0.5, and 12 / 0.8 = 15 of gas at 1.
    assert math.isclose(res.components.loc[("Link", "boiler"), "capacity"], 8.0)  # type: ignore[arg-type]
    assert math.isclose(res.cost, 80.0 + 6.0 + 15.0)

    table = inputs(res.network).set_index(["component", "parameter"])["value"]
    assert table["boiler", "heat per gas"] == 0.8
    assert table["boiler", "rated_on"] == "heat"


@pytest.mark.parametrize(("rated_on", "ok"), [("hydrogen", True), ("electricity", False)])
def test_rated_on_decides_which_side_the_capacity_limits(rated_on: str, ok: bool) -> None:
    electrolyzer = Converter(
        name="electrolyzer",
        input="electricity",
        outputs={"hydrogen": 0.5},
        rated_on=rated_on,
        p_nom=10.0,
        p_nom_extendable=False,
    )
    # 10 of hydrogen needs 20 of electricity: too much for a machine of 10 on that side.
    res = _solve(electrolyzer, {"hydrogen": [10.0]}, {"electricity": 1.0})
    assert res.solve.ok is ok


def test_heat_pump_heat_follows_the_cop_if_rated_on_electricity() -> None:
    def pump(rated_on: str) -> HeatPump:
        return HeatPump(name="pump", rated_on=rated_on, capex=1.0, lifetime=1.0, wacc=0.0)

    cold, mild = float(pump("heat").cop(-5.0)), float(pump("heat").cop(7.0))
    assert math.isclose(mild, 0.85 * (6.08 - 0.09 * 26 + 0.0005 * 26**2))
    assert cold < mild
    # More heat is wanted in the mild hour, exactly as much more as the COP rises.
    demands = {"heat": [cold, mild]}
    weather = [-5.0, 7.0]

    on_electricity = _solve(pump("electricity"), demands, {"electricity": 1.0}, temperature=weather)
    assert math.isclose(on_electricity.network.links.at["pump", "p_nom_opt"], 1.0)
    on_heat = _solve(pump("heat"), demands, {"electricity": 1.0}, temperature=weather)
    assert math.isclose(on_heat.network.links.at["pump", "p_nom_opt"], mild)
    # Zero marginal cost does not create an all-zero time-varying marginal_cost column.
    assert "pump" not in on_heat.network.links_t.marginal_cost.columns

    # HeatPump parameters are recorded in provenance.
    table = inputs(on_heat.network).set_index(["component", "parameter"])["value"]
    assert table["pump", "sink_temperature"] == 40.0
    assert table["pump", "sink_slope"] == 1.0
    assert table["pump", "min_difference"] == 15.0
    assert table["pump", "correction"] == 0.85

    # Custom heating curves (floor heating and constant supply temperature).
    floor = HeatPump(name="floor", rated_on="heat", sink_temperature=30.0, sink_slope=0.5)
    assert math.isclose(float(floor.cop(0.0)), 0.85 * (6.08 - 0.09 * 30 + 0.0005 * 30**2))
    dhw = HeatPump(name="dhw", rated_on="heat", sink_temperature=50.0, sink_slope=0.0)
    assert math.isclose(float(dhw.cop(10.0)), 0.85 * (6.08 - 0.09 * 40 + 0.0005 * 40**2))

    # Time-varying marginal_cost when rated_on="heat" and marginal_cost > 0.
    priced = HeatPump(
        name="pump", rated_on="heat", capex=1.0, lifetime=1.0, wacc=0.0, marginal_cost=2.0
    )
    res_priced = _solve(priced, demands, {"electricity": 10.0}, temperature=weather)
    assert math.isclose(res_priced.cost, mild + 2.0 * (cold + mild) + 10.0 * 2.0)

    with pytest.raises(ValidationError, match="rated_on"):
        HeatPump(name="pump")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        HeatPump(name="pump", rated_on="electricity", correction=0.0)
    with pytest.raises(ValidationError):
        HeatPump(name="pump", rated_on="heat", min_difference=95.0)
    with pytest.raises(ValidationError):
        HeatPump(name="pump", rated_on="heat", sink_slope=-0.5)
    with pytest.raises(ValueError, match="too low"):
        pump("heat").cop(-30.0)
    with pytest.raises(ValueError, match="finite"):
        pump("heat").cop(math.nan)


class FlexibleCHP(Conversion):
    """A plant that shifts between electricity and heat: a subclass as a user would write it."""

    def modes(self, ctx: Context) -> Sequence[Mode]:
        return [
            Mode("gas", {"electricity": 0.5, "heat": 0.2, "co2": 0.2}, name="power"),
            Mode("gas", {"electricity": 0.2, "heat": 0.6, "co2": 0.2}, name="heat"),
        ]


class Atmosphere:
    """Takes any amount of CO2."""

    def add_components(self, builder: ModelBuilder) -> None:
        for region in builder.regions.nodes:
            bus = builder.ensure_bus(region, "co2")
            name = builder.component_name(region, "air")
            builder.network.add("Store", name, bus=bus, e_nom=1e4)

    def add_constraints(self, builder: ModelBuilder, model: Any) -> None:
        pass


def _chp(regions: RegionGraph | None = None, **size: Any) -> tuple[ModelBuilder, Any]:
    profiles = pd.DataFrame({"el": [5.0, 2.0, 3.5], "th": [2.0, 6.0, 4.0]})
    builder = ModelBuilder(
        snapshots=range(3), profiles=profiles, regions=regions, units={"co2": "t/h"}
    )
    gas = TechnologySpec(
        name="gas", carrier="gas", p_nom=99.0, p_nom_extendable=False, marginal_cost=1.0
    )
    demands = [
        DemandSpec(name="el", profile="el"),
        DemandSpec(name="th", carrier="heat", profile="th"),
    ]
    builder.add(PowerBlock(technologies=[gas], demands=demands)).add(Atmosphere())
    chp = FlexibleCHP(name="chp", rated_on="gas", capex=3.0, lifetime=1.0, wacc=0.0, **size)
    builder.add(ConversionBlock(conversions=[chp]))
    return builder, builder.build()


def test_modes_share_one_capacity_that_is_paid_once() -> None:
    builder, n = _chp()
    res = builder.solve(n)
    # Hours 1 and 2 are the two pure modes, hour 3 is half of each: 10 of gas in every hour.
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())
    assert [round(x, 6) for x in n.links_t.p0["chp_power"]] == [10.0, 0.0, 5.0]
    assert [round(x, 6) for x in n.links_t.p0["chp_heat"]] == [0.0, 10.0, 5.0]
    assert math.isclose(n.links.at["chp_power", "p_nom_opt"], 10.0)
    assert math.isclose(res.cost, 3.0 * 10.0 + 30.0)
    assert n.buses.at["co2", "unit"] == "t/h"
    assert math.isclose(n.stores_t.e["air"].iloc[-1], 0.2 * 30.0)

    # Tampering one mode's capacity without the other is caught by balance.check.
    n.links.loc["chp_heat", "p_nom_opt"] = 50.0
    with pytest.raises(RuntimeError, match="same capacity"):
        balance.check(n)
    n.links.loc["chp_heat", "p_nom_opt"] = 10.0

    # Shrink the plant, but let it run at double power in hours 1 and 2. Then each mode still fits
    # on its own in every hour, and only their sum in hour 3 is too much.
    n.links.loc[["chp_power", "chp_heat"], "p_nom_opt"] = 9.0
    for link in ("chp_power", "chp_heat"):
        n.links_t.p_max_pu[link] = [2.0, 2.0, 1.0]
    with pytest.raises(RuntimeError, match="modes share one capacity"):
        balance.check(n)


def test_shared_capacity_holds_when_fixed_and_after_an_edit_and_by_region() -> None:
    builder, n = _chp(p_nom=10.0, p_nom_extendable=False)
    assert builder.solve(n).solve.ok
    # Each mode alone would still fit in hour 3 (5 of gas each), but not both together.
    n.links.loc[["chp_power", "chp_heat"], "p_nom"] = 9.9
    n.loads_t.p_set.loc[[0, 1], :] = 0.0
    assert not builder.solve(n).solve.ok

    # Toggling p_nom_extendable after build() works in both directions.
    n.links.loc[["chp_power", "chp_heat"], "p_nom_extendable"] = True
    res_ext = builder.solve(n)
    assert res_ext.solve.ok
    assert math.isclose(n.links.at["chp_power", "p_nom_opt"], 10.0)
    assert math.isclose(n.links.at["chp_heat", "p_nom_opt"], 10.0)

    n.links.loc[["chp_power", "chp_heat"], "p_nom_extendable"] = False
    n.links.loc[["chp_power", "chp_heat"], "p_nom"] = 10.0
    assert builder.solve(n).solve.ok

    # Different fixed sizes are rejected. A mode that is free takes the size of the fixed one.
    n.links.loc["chp_heat", "p_nom"] = 5.0
    with pytest.raises(ValueError, match="chp_heat: same capacity as chp_power"):
        builder.solve(n)
    n.links.loc["chp_heat", "p_nom_extendable"] = True
    assert builder.solve(n).solve.ok
    assert math.isclose(n.links.at["chp_heat", "p_nom_opt"], 10.0)

    regions = RegionGraph(nodes=("a", "b"), weights={"a": 0.25, "b": 0.75})
    builder, n = _chp(regions)
    assert builder.solve(n).solve.ok
    assert math.isclose(n.links.at["a:chp_heat", "p_nom_opt"], 2.5)
    assert math.isclose(n.links.at["b:chp_heat", "p_nom_opt"], 7.5)


def test_shared_capacity_rated_on_output_with_zero_availability() -> None:
    profiles = pd.DataFrame(
        {"el": [5.0, 0.0, 3.5], "th": [2.0, 0.0, 4.0], "ready": [0.5, 0.0, 1.0]}
    )
    builder = ModelBuilder(snapshots=range(3), profiles=profiles, units={"co2": "t/h"})
    gas = TechnologySpec(
        name="gas", carrier="gas", p_nom=99.0, p_nom_extendable=False, marginal_cost=1.0
    )
    demands = [
        DemandSpec(name="el", profile="el"),
        DemandSpec(name="th", carrier="heat", profile="th"),
    ]
    builder.add(PowerBlock(technologies=[gas], demands=demands)).add(Atmosphere())
    chp = FlexibleCHP(
        name="chp",
        rated_on="electricity",
        availability="ready",
        capex=3.0,
        lifetime=1.0,
        wacc=0.0,
    )
    builder.add(ConversionBlock(conversions=[chp]))
    n = builder.build()
    res = builder.solve(n)
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())
    # Hour 0 needs 5.0 electricity at availability 0.5 -> rated electrical capacity = 10.0.
    # Hour 2 needs 3.5 electricity (2.5 from power mode + 1.0 from heat mode) at availability 1.0.
    assert math.isclose(n.links.at["chp_power", "p_nom_opt"], 10.0)
    assert math.isclose(n.links.at["chp_heat", "p_nom_opt"], 10.0)


def test_settings_of_a_user_machine_are_recorded() -> None:
    class GroundPump(Conversion):
        soil: float = 10.0
        depths: tuple[float, ...] = (1.0, 2.0)

        def modes(self, ctx: Context) -> Sequence[Mode]:
            return [Mode("electricity", {"heat": 3.0 + self.soil / 10.0})]

    builder = ModelBuilder(snapshots=range(1))
    builder.add(ConversionBlock(conversions=[GroundPump(name="pump", soil=8.0, capex=1.0)]))
    table = inputs(builder.build()).set_index(["component", "parameter"])["value"]
    assert table["pump", "soil"] == 8.0
    assert table["pump", "depths"] == "(1.0, 2.0)"
    assert table.index.is_unique


def test_availability_limits_the_rated_flow() -> None:
    boiler = Converter(
        name="boiler", input="gas", outputs={"heat": "eta"}, availability="ready", capex=1.0
    )
    res = _solve(boiler, {"heat": [4.0, 0.0]}, {"gas": 1.0}, eta=[0.8, 0.9], ready=[0.5, 0.0])
    assert math.isclose(res.network.links.at["boiler", "p_nom_opt"], 8.0)


def test_negative_ratio_is_a_further_input() -> None:
    capture = Converter(
        name="capture",
        input="heat",
        outputs={"co2 stored": 0.5, "electricity": -0.25},
        rated_on="co2 stored",
    )
    res = _solve(capture, {"co2 stored": [2.0]}, {"heat": 1.0, "electricity": 10.0})
    assert math.isclose(res.cost, 4.0 * 1.0 + 1.0 * 10.0)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"outputs": {"heat": 0.5, "electricity": 0.3}}, "set rated_on"),
        ({"outputs": {"heat": 0.5}, "rated_on": "steam"}, "not part of"),
        ({"outputs": {"heat": 0.0}}, "above 0"),
        ({"outputs": {"heat": math.nan}}, "finite"),
        ({"outputs": {"gas": 0.5}}, "differ from its input"),
        ({"outputs": {"electricity": -0.25, "heat": 0.5}, "rated_on": "heat"}, "first output"),
        ({"outputs": {"heat": 0.5}, "availability": -1.0}, "availability"),
    ],
)
def test_impossible_machines_are_refused(fields: dict[str, Any], message: str) -> None:
    machine = Converter(name="machine", input="gas", **fields)
    builder = ModelBuilder(snapshots=range(1)).add(ConversionBlock(conversions=[machine]))
    with pytest.raises(ValueError, match=message):
        builder.build()


def test_several_modes_need_unique_names_and_one_rated_carrier() -> None:
    class Unnamed(Conversion):
        def modes(self, ctx: Context) -> Sequence[Mode]:
            return [Mode("gas", {"heat": 0.5}, name=" "), Mode("oil", {"heat": 0.4}, name="oil")]

    builder = ModelBuilder(snapshots=range(1))
    builder.add(ConversionBlock(conversions=[Unnamed(name="burner")]))
    with pytest.raises(ValueError, match="unique names"):
        builder.build()

    class MixedOutputs(Conversion):
        def modes(self, ctx: Context) -> Sequence[Mode]:
            return [
                Mode("electricity", {"heat": 3.0}, name="heat"),
                Mode("electricity", {"co2": 0.5}, name="dac"),
            ]

    builder = ModelBuilder(snapshots=range(1), units={"co2": "t/h"})
    builder.add(ConversionBlock(conversions=[MixedOutputs(name="mixed")]))
    with pytest.raises(ValueError, match="different outputs"):
        builder.build()


def test_carrier_units_do_not_collide_with_reserved_unit_keys() -> None:
    machine = Converter(name="conv", input="energy", outputs={"money": 1.0}, capex=1.0)
    builder = ModelBuilder(snapshots=range(1), units={"power": "kW", "energy": "kWh", "co2": "t/h"})
    n = builder.add(ConversionBlock(conversions=[machine])).build()
    assert n.buses.at["energy", "unit"] == "kW"
    assert n.buses.at["money", "unit"] == "kW"
