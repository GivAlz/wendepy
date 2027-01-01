# SPDX-FileCopyrightText: 2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for wendepy.Limit, against cases solved by hand."""

import json
import math
import warnings
from pathlib import Path
from typing import Any

import linopy
import pandas as pd
import pypsa
import pytest
from pydantic import ValidationError

from wendepy import (
    Block,
    Converter,
    Demand,
    HeatPump,
    Limit,
    ModelBuilder,
    RegionGraph,
    Results,
    Sink,
    Source,
    Storage,
    Supply,
    inputs,
)
from wendepy.verify import RangeWarning, balance


def _source(name: str, carrier: str, cost: float, **extra: Any) -> Supply:
    """A source of up to 100 with a price per unit."""
    fixed = {"p_nom": 100.0, "p_nom_extendable": False, **extra}
    return Supply.model_validate({"name": name, "carrier": carrier, "marginal_cost": cost, **fixed})


def _supply(*elements: Supply | Sink) -> list[Block]:
    """Sources and sinks around a constant load of 10."""
    return [*elements, Demand(name="load", value=10.0)]


GAS_AND_OIL = _supply(_source("gas", "electricity", 10.0), _source("oil", "electricity", 30.0))


def _solve(limit: Limit, *blocks: Block, **setup: Any) -> Results:
    """Solve with a limit that binds. It is added first, before the components it names."""
    builder = ModelBuilder(**{"snapshots": range(2), **setup}).add(limit)
    builder.add(*blocks)
    res = builder.solve(builder.build())
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())

    # The check must count what the equation counts: with a slightly tighter bound it fails.
    row = res.network.meta["limits"][limit.name]
    solved = dict(row)
    for bound, tighter in (("at_most", -0.01), ("at_least", 0.01), ("equal_to", 0.01)):
        if row[bound] is not None and (bound != "at_least" or row["at_most"] is None):
            row[bound] += tighter
            with pytest.raises(RuntimeError, match=f"limit '{limit.name}'"):
                balance.check(res.network)
            row.update(solved)
    return res


def _value(res: Results, kind: str, name: str, column: str = "energy") -> float:
    return float(res.components[column].to_dict()[kind, name])


def _plant(name: str, efficiency: float) -> Converter:
    return Converter(name=name, input="gas", outputs={"electricity": efficiency})


@pytest.mark.parametrize(
    "limit",
    [
        Limit(name="contract", energy={("good", "gas"): 1.0}, at_most=10.0),
        Limit(name="output", energy={"good": 1.0}, at_most=5.0),
    ],
)
def test_limit_on_one_of_two_plants_that_share_a_fuel(limit: Limit) -> None:
    plants = [_plant("good", 0.5), _plant("bad", 0.2)]
    res = _solve(limit, *_supply(_source("gas", "gas", 1.0)), *plants)
    # 20 are needed. 10 of gas give 5 in the good plant, the other 15 take 75 in the bad one.
    assert math.isclose(res.cost, 10.0 + 75.0)
    assert math.isclose(_value(res, "Link", "good"), 5.0)
    assert math.isclose(_value(res, "Link", "bad"), 15.0)


def test_co2_of_a_machine_with_several_outputs() -> None:
    chp = Converter(
        name="chp",
        input="gas",
        outputs={"electricity": 0.4, "heat": 0.5, "co2": 0.2},
        rated_on="electricity",
    )
    res = _solve(
        Limit(name="co2", energy={("chp", "co2"): 1.0}, at_most=2.0),
        *_supply(
            _source("gas", "gas", 1.0),
            _source("grid", "electricity", 5.0),
            Sink(name="air", carrier="co2"),
            Sink(name="river", carrier="heat"),
        ),
        chp,
        units={"co2": "t/h"},
    )
    # 2 of CO2 come from 10 of gas, which give 4 of the 20. The grid gives 16.
    assert math.isclose(res.cost, 10.0 + 16 * 5.0)


def test_a_further_input_counts_as_a_positive_amount() -> None:
    capture = Converter(
        name="capture",
        input="heat",
        outputs={"stored": 0.5, "electricity": -0.25},
        rated_on="stored",
    )
    res = _solve(
        Limit(name="power use", energy={("capture", "electricity"): 1.0}, at_most=1.0),
        _source("heat", "heat", 1.0),
        _source("grid", "electricity", 1.0),
        Sink(name="store", carrier="stored", marginal_cost=-10.0),
        capture,
    )
    # 1 of electricity goes with 4 of heat and stores 2, paid 10 each.
    assert math.isclose(res.cost, 1.0 + 4.0 - 20.0)


@pytest.mark.parametrize("limited", ["electricity", "heat"])
def test_heat_pump_with_a_cop_that_changes_by_the_hour(limited: str) -> None:
    pump = HeatPump(name="pump", rated_on="heat")
    mild = float(pump.cop(7.0))
    # Both limits allow 7 of heat in all. It is best made in the mild hour, as heat costs 10.
    limit = (
        Limit(name="pump", energy={("pump", "electricity"): 1.0}, at_most=7.0 / mild)
        if limited == "electricity"
        else Limit(name="pump", energy={"pump": 1.0}, at_most=7.0)
    )
    res = _solve(
        limit,
        _source("grid", "electricity", 1.0),
        _source("boiler", "heat", 10.0),
        Demand(name="load", carrier="heat", value=10.0),
        pump,
        profiles=pd.DataFrame({"temperature": [-5.0, 7.0]}),
    )
    assert math.isclose(res.cost, 7.0 / mild + 13 * 10.0)
    assert math.isclose(_value(res, "Link", "pump"), 7.0)


@pytest.mark.parametrize(("per", "at_most", "gas"), [(None, 45.0, 45.0), ("hour", 5.0, 30.0)])
def test_energy_counts_hours_and_power_does_not(per: Any, at_most: float, gas: float) -> None:
    # Two snapshots of 3 hours need 60. At most 5 in every hour is 30 in all.
    limit = Limit(name="gas", energy={"gas": 1.0}, at_most=at_most, per=per)
    res = _solve(limit, *GAS_AND_OIL, snapshot_weightings=3.0)
    assert math.isclose(res.cost, gas * 10 + (60 - gas) * 30)


@pytest.mark.parametrize(
    ("per", "gas"),
    [(None, 12.0), ("year", 22.0), ("quarter", 32.0), ("month", 42.0), ("day", 52.0)],
)
def test_each_period_gets_the_full_limit(per: Any, gas: float) -> None:
    dates = ["2025-01-30", "2025-01-31 00:00", "2025-01-31 12:00"]
    dates += ["2025-02-01", "2025-04-01", "2026-01-01"]
    limit = Limit(name="gas", energy={"gas": 1.0}, at_most=12.0, per=per)
    res = _solve(limit, *GAS_AND_OIL, snapshots=pd.DatetimeIndex(dates))
    # The load is 10 in each of the 6 snapshots. A period with one of them uses 10, one with more
    # uses 12. For months: January 12, February 10, April 10 and the next January 10.
    assert math.isclose(_value(res, "Generator", "gas"), gas)


QUARTERS = pd.DatetimeIndex(["2025-02-01", "2025-05-01", "2025-05-02", "2025-08-01"])
WATER = {"2025Q3": 1.0, "2025Q1": 4.0, "2025Q2": 9.0}  # in any order


def _water(**fields: Any) -> Limit:
    bounds = {"at_most": WATER, "per": "quarter", **fields}
    return Limit.model_validate({"name": "water", "energy": {"gas": 1.0}, **bounds})


@pytest.mark.parametrize(
    ("fields", "gas"),
    [
        ({}, 14.0),
        ({"at_most": None, "equal_to": WATER}, 14.0),
        ({"at_least": {"2025Q1": 1.0, "2025Q2": 2.0, "2025Q3": 1.0}}, 14.0),
        ({"at_least": 1.0}, 14.0),
        ({"energy": {"oil": 1.0}, "at_most": None, "at_least": WATER}, 80.0 - 14.0),
    ],
)
def test_one_number_for_each_period(fields: dict[str, Any], gas: float, tmp_path: Path) -> None:
    builder = ModelBuilder(snapshots=QUARTERS, snapshot_weightings=2.0).add(*GAS_AND_OIL)
    n = builder.add(_water(**fields)).build()
    res = builder.solve(n)
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())
    # The load is 10 for 8 hours, which is more than WATER in every quarter: 4, 9 and 1.
    assert math.isclose(_value(res, "Generator", "gas"), gas)

    n.export_to_netcdf(str(tmp_path / "n.nc"))
    n = pypsa.Network(str(tmp_path / "n.nc"))
    balance.check(n)
    # Moving energy from one quarter to another keeps the total, but breaks the limit.
    shift = pd.Series([1.0, 0.0, 0.0, -1.0], index=n.snapshots)
    for sign in (1.0, -1.0):
        moved = n.copy()
        moved.generators_t.p["gas"] += sign * shift
        moved.generators_t.p["oil"] -= sign * shift
        with pytest.raises(RuntimeError, match="limit 'water'"):
            balance.check(moved)


@pytest.mark.parametrize("bound", ["at_most", "at_least", "equal_to"])
def test_every_period_of_the_run_needs_a_number(bound: str) -> None:
    no_third = {"2025Q1": 1.0, "2025Q2": 1.0}
    for numbers, message in (
        (no_third, r"missing: \['2025Q3'\], not in the run: \[\]"),
        ({**WATER, "2025-Q4": 1.0}, r"missing: \[\], not in the run: \['2025-Q4'\]"),
        ({}, "missing"),
    ):
        limit = _water(**{"at_most": None, bound: numbers})
        with pytest.raises(ValueError, match=f"'water': {bound} .*{message}"):
            ModelBuilder(snapshots=QUARTERS).add(*GAS_AND_OIL, limit).build()

    # The check after the solve does not rely on that.
    builder = ModelBuilder(snapshots=QUARTERS).add(*GAS_AND_OIL)
    n = builder.add(_water(at_most=100.0)).build()
    builder.solve(n)
    n.meta["limits"]["water"].update({"at_most": None, bound: no_third})
    with pytest.raises(RuntimeError, match="limit 'water'"):
        balance.check(n)


def test_one_number_for_each_period_with_sizes_and_inactive_parts() -> None:
    def build(**fields: Any) -> tuple[ModelBuilder, Any]:
        wind = Supply(name="wind", capex=1.0, lifetime=1.0, wacc=0.0)
        builder = ModelBuilder(snapshots=QUARTERS, snapshot_weightings=1000.0)
        builder.add(*GAS_AND_OIL, wind)
        n = builder.add(_water(**fields)).build()
        n.generators.loc["gas", "active"] = False
        return builder, n

    # Only the capacity is left, and it must fit the smallest number: 1 of wind, 9 of oil.
    builder, n = build(capacity={"wind": 1.0})
    res = builder.solve(n)
    assert math.isclose(res.cost, 1.0 + 4000 * 9 * 30.0)
    # A sum of sizes is not divided by the hours of the period, as it is no energy.
    assert n.meta["ranges"]["matrix"]["min"] >= 0.1

    # Nothing is left. A maximum always holds, a minimum never does.
    builder, n = build()
    assert all(ratio <= 1.0 for ratio in builder.solve(n).checks.values())
    # The check looks at every period of the run, whichever numbers there are.
    row = n.meta["limits"]["water"]
    for bounds in (
        {"at_most": {"2025Q1": 4.0}},
        {"at_least": {"2025Q1": 0.0}, "at_most": {**WATER, "2025Q3": -1.0}},
    ):
        row.update(bounds)
        with pytest.raises(RuntimeError, match=r"limit 'water'.*2025Q"):
            balance.check(n)
    builder, n = build(at_most=None, at_least={**WATER, "2025Q1": 0.0})
    with pytest.raises(ValueError, match="nothing is free to vary"):
        builder.solve(n)


def test_a_yearly_limit_is_in_the_range_of_the_other_numbers() -> None:
    limit = Limit(name="gas", energy={"gas": 1.0}, at_most=60_000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RangeWarning)
        res = _solve(limit, *GAS_AND_OIL, snapshot_weightings=4380.0)
    assert math.isclose(res.cost, 60_000.0 * 10 + 27_600.0 * 30)


@pytest.mark.parametrize(("name", "gas"), [("gas", 6.0), ("north:gas", 16.0)])
def test_a_plain_name_is_all_regions(name: str, gas: float) -> None:
    # Each region needs 5 in both hours. A limit in the north leaves the 10 of the south alone.
    regions = RegionGraph(nodes=("north", "south"))
    res = _solve(Limit(name="gas", energy={name: 1.0}, at_most=6.0), *GAS_AND_OIL, regions=regions)
    both = _value(res, "Generator", "north:gas") + _value(res, "Generator", "south:gas")
    assert math.isclose(both, gas)


def test_wind_and_solar_share_land() -> None:
    res = _solve(
        Limit(name="land", capacity={"wind": 1.0, "solar": 0.5}, at_most=10.0),
        Supply(name="wind", profile="wind"),
        Supply(name="solar", profile="sun", p_nom_max=8.0),
        Sink(name="export", marginal_cost=-1.0),
        snapshots=range(1),
        profiles=pd.DataFrame({"wind": [0.6], "sun": [0.4]}),
    )
    # Per unit of land solar gives 0.8 and wind 0.6: 8 of solar on 4 of land, then 6 of wind.
    assert math.isclose(res.cost, -(8 * 0.4 + 6 * 0.6))


def test_energy_together_with_capacity() -> None:
    # Full-load hours: the plant must run at least 3 of the 4 hours, or be smaller.
    res = _solve(
        Limit(name="hours", energy={"plant": 1.0}, capacity={"plant": -3.0}, at_least=0.0),
        Supply(name="plant", capex=10.0, lifetime=1.0, wacc=0.0),
        _source("backup", "electricity", 100.0),
        Demand(name="load", profile="load"),
        snapshots=range(4),
        profiles=pd.DataFrame({"load": [10.0, 2.0, 2.0, 2.0]}),
    )
    # A plant of size s >= 2 makes s + 6, so s + 6 >= 3 s gives 3. The other 7 are backup.
    assert math.isclose(res.cost, 3 * 10.0 + 7 * 100.0)


def test_two_machines_of_one_size_that_share_it() -> None:
    sizes = Limit(name="one size", capacity={"a": 1.0, "b": -1.0}, equal_to=0.0)
    shared = Limit(
        name="shared", energy={"a": 1.0, "b": 1.0}, capacity={"a": -1.0}, at_most=0.0, per="hour"
    )
    size: dict[str, Any] = {"capex": 3.0, "lifetime": 1.0, "wacc": 0.0, "marginal_cost": 1.0}
    a, b = Supply(name="a", **size), Supply(name="b", carrier="heat", **size)
    loads = [Demand(name="el", value=6.0), Demand(name="th", carrier="heat", value=4.0)]
    builder = ModelBuilder(snapshots=range(2)).add(a, b, *loads, sizes, shared)
    n = builder.build()
    assert math.isclose(builder.solve(n).cost, 2 * 3.0 * 10.0 + 2 * 10.0)

    # Each still fits on its own, but not both together.
    n.generators["p_nom_opt"] = 9.0
    with pytest.raises(RuntimeError, match="shared"):
        balance.check(n)
    n.generators["p_nom_opt"] = [10.0, 50.0]
    with pytest.raises(RuntimeError, match="one size"):
        balance.check(n)

    # Different fixed sizes are refused. One that is free takes the size of the fixed one.
    n.generators["p_nom_extendable"] = False
    n.generators["p_nom"] = [12.0, 5.0]
    with pytest.raises(ValueError, match="one size"):
        builder.solve(n)
    n.generators.loc["b", "p_nom_extendable"] = True
    assert builder.solve(n).solve.ok
    assert math.isclose(n.generators.at["b", "p_nom_opt"], 12.0)


def test_energy_and_capacity_per_period_with_varying_lengths() -> None:
    # January has 2 hours (load 20), February has 4 hours (load 40) with non-uniform weights.
    # Limiting monthly energy <= 2 * capacity + 1 forces February's 40 <= 2c + 1 -> c = 19.5.
    dates = pd.DatetimeIndex(["2025-01-15", "2025-02-01", "2025-02-02"])
    weights = pd.Series([2.0, 1.0, 3.0], index=dates)
    res = _solve(
        Limit(
            name="monthly",
            energy={"plant": 1.0},
            capacity={"plant": -2.0},
            at_most=1.0,
            per="month",
        ),
        Supply(name="plant", capex=10.0, lifetime=1.0, wacc=0.0),
        _source("backup", "electricity", 100.0),
        Demand(name="load", value=10.0),
        snapshots=dates,
        snapshot_weightings=weights,
    )
    assert math.isclose(res.cost, 19.5 * 10.0)
    assert math.isclose(_value(res, "Generator", "plant", "capacity"), 19.5)


def test_timezone_aware_snapshots_emit_no_period_warning() -> None:
    dates = pd.date_range("2025-01-31", periods=4, freq="12h", tz="UTC")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        res = _solve(
            Limit(name="gas", energy={"gas": 1.0}, at_most=15.0, per="month"),
            *GAS_AND_OIL,
            snapshots=dates,
        )
    # 2 snapshots in January (15 gas + 5 oil), 2 in February (15 gas + 5 oil).
    assert math.isclose(res.cost, 30 * 10.0 + 10 * 30.0)


@pytest.mark.parametrize(
    ("bounds", "oil"),
    [
        ({"at_least": 5.0}, 5.0),
        ({"equal_to": 7.0}, 7.0),
        ({"at_least": 5.0, "at_most": 5.0}, 5.0),
    ],
)
def test_at_least_and_equal(bounds: dict[str, float], oil: float) -> None:
    res = _solve(
        Limit.model_validate({"name": "oil", "energy": {"oil": 1.0}, **bounds}), *GAS_AND_OIL
    )
    assert math.isclose(res.cost, (20.0 - oil) * 10 + oil * 30)


def test_a_sink_counts_what_it_takes() -> None:
    wind = [_source("wind", "electricity", 0.0), Sink(name="export", marginal_cost=-2.0)]
    res = _solve(Limit(name="export", energy={"export": 1.0}, at_most=6.0), *wind)
    assert math.isclose(res.cost, -12.0)
    assert math.isclose(_value(res, "Generator", "export"), -6.0)


@pytest.mark.parametrize(
    ("terms", "backup"),
    [
        ({"energy": {"battery": 1.0}, "at_most": 3.0}, 1.0),
        ({"energy": {"battery_discharge": 1.0}, "at_most": 3.0}, 1.0),
        ({"energy": {("battery", "electricity"): 1.0}, "at_most": 3.0}, 1.0),
        ({"energy": {"battery_charge": 1.0}, "at_most": 5.0}, 2.0),
        ({"capacity": {"battery": 1.0}, "at_most": 4.0}, 2.0),
        ({"capacity": {"battery_discharge": 1.0}, "at_most": 3.0}, 1.0),
        ({"capacity": {"battery_charge": 1.0}, "at_most": 5.0}, 2.0),
    ],
)
def test_battery_energy_and_power_are_at_the_grid(terms: dict[str, Any], backup: float) -> None:
    battery = Storage(
        name="battery", efficiency_charge=0.8, efficiency_discharge=0.5, symmetric_power=False
    )
    res = _solve(
        Limit.model_validate({"name": "battery", **terms}),
        _source("solar", "electricity", 0.0, profile="sun"),
        _source("backup", "electricity", 1.0),
        Demand(name="load", value=4.0, profile="night"),
        battery,
        profiles=pd.DataFrame({"sun": [1.0, 0.0], "night": [0.0, 1.0]}),
    )
    # The load is 4 at night. Drawing 5 fills the store with 4, which give 2.
    assert math.isclose(res.cost, backup)
    assert math.isclose(_value(res, "Link", "battery_discharge"), 4.0 - backup)


class _Cable:
    """A user's own link, to a second node with the same carrier. It loses a tenth."""

    def add_components(self, builder: ModelBuilder) -> None:
        near = builder.ensure_bus("system", "electricity")
        builder.add_component("Bus", "far", carrier="electricity", unit="MW")
        builder.add_component("Link", "cable", bus0=near, bus1="far", efficiency=0.9, p_nom=50.0)
        builder.add_component("Load", "village", bus="far", p_set=9.0)
        builder.add_component("Generator", "candles", bus="far", p_nom=50.0, marginal_cost=100.0)

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        pass


def test_a_link_of_your_own_counts_its_input() -> None:
    res = _solve(Limit(name="cable", energy={"cable": 1.0}, at_most=10.0), *GAS_AND_OIL, _Cable())
    # 10 go in and 9 come out of the 18 needed.
    assert math.isclose(res.cost, 30 * 10 + 9 * 100.0)
    assert math.isclose(_value(res, "Link", "cable"), 10.0)


def test_limits_follow_edits_after_build() -> None:
    plants = [_plant("good", 0.5), _plant("bad", 0.2)]
    limit = Limit(name="contract", energy={("good", "gas"): 1.0}, at_most=10.0)
    builder = ModelBuilder(snapshots=range(2)).add(limit)
    builder.add(*_supply(_source("gas", "gas", 1.0)), *plants)
    n = builder.build()
    assert json.loads(json.dumps(n.meta["limits"])) == n.meta["limits"]
    assert math.isclose(builder.solve(n).cost, 10 + (20 - 5) * 5)
    n.meta["limits"]["contract"]["at_most"] = 20.0
    assert math.isclose(builder.solve(n).cost, 20 + (20 - 10) * 5)
    n.links.loc["good", "efficiency"] = 0.8
    assert math.isclose(builder.solve(n).cost, 20 + (20 - 16) * 5)
    n = builder.build()
    n.links.loc["good", "active"] = False
    assert math.isclose(builder.solve(n).cost, 20 * 5)


def test_inactive_fixed_capacity_is_not_counted() -> None:
    builder = ModelBuilder(snapshots=range(2))
    builder.add(
        _source("gas", "electricity", 1.0, p_nom=10.0, capex=3.0, lifetime=1.0, wacc=0.0),
        Supply(name="wind", capex=1.0, lifetime=1.0, wacc=0.0, marginal_cost=2.0),
        _source("oil", "electricity", 10.0),
        Demand(name="load", value=5.0),
    )
    builder.add(Limit(name="cap", capacity={"gas": 1.0, "wind": 1.0}, at_most=12.0))
    n = builder.build()
    n.generators.loc["gas", "active"] = False
    res = builder.solve(n)
    assert res.solve.ok
    # Inactive fixed gas counts as 0, so wind can supply all 5 instead of being capped at 2.
    assert math.isclose(_value(res, "Generator", "wind", "capacity"), 5.0)
    assert math.isclose(res.cost, 25.0)

    # An energy limit whose only term is inactive still checks an impossible lower bound.
    builder2 = ModelBuilder(snapshots=range(2)).add(*GAS_AND_OIL)
    builder2.add(Limit(name="min_gas", energy={"gas": 1.0}, at_least=5.0))
    n2 = builder2.build()
    n2.generators.loc["gas", "active"] = False
    with pytest.raises(ValueError, match="nothing is free to vary"):
        builder2.solve(n2)


@pytest.mark.parametrize("size", [{"p_nom": 20.0, "p_nom_extendable": False}, {}])
def test_a_battery_is_switched_off_whole(size: dict[str, Any]) -> None:
    def build() -> tuple[ModelBuilder, Any]:
        battery = Storage.model_validate({"name": "battery", "max_hours": 2.0, **size})
        builder = ModelBuilder(snapshots=range(2))
        builder.add(*_supply(_source("grid", "electricity", 50.0)), battery)
        return builder, builder.build()

    # Without one part, "both have the same size" would mean "the other has size 0".
    for part in ("battery_charge", "battery_discharge"):
        builder, n = build()
        n.links.loc[part, "active"] = False
        with pytest.raises(ValueError, match="switch off all of them or none"):
            builder.solve(n)

    # The message suggests p_max_pu = 0.
    builder, n = build()
    n.links.loc["battery_charge", "p_max_pu"] = 0.0
    assert math.isclose(builder.solve(n).cost, 20 * 50.0)

    builder, n = build()
    n.links["active"] = False
    n.stores["active"] = False
    assert math.isclose(builder.solve(n).cost, 20 * 50.0)


def test_check_notices_a_solution_that_breaks_a_limit() -> None:
    builder = ModelBuilder(snapshots=range(2)).add(*GAS_AND_OIL)
    n = builder.add(Limit(name="gas budget", energy={"gas": 1.0}, at_most=15.0)).build()
    assert builder.solve(n).solve.ok
    # Every node still balances.
    n.generators_t.p["gas"] += 1.0
    n.generators_t.p["oil"] -= 1.0
    with pytest.raises(RuntimeError, match=r"limit 'gas budget'.*residual 2 "):
        balance.check(n)


def test_check_passes_after_an_import_with_idle_parts(tmp_path: Path) -> None:
    builder = ModelBuilder(snapshots=range(2)).add(*GAS_AND_OIL)
    builder.add(_source("coal", "coal", 99.0))
    idle = Converter(name="idle", input="coal", outputs={"electricity": 0.5})
    builder.add(idle)
    builder.add(Storage(name="battery", max_hours=2.0))
    builder.add(Limit(name="coal", energy={("idle", "electricity"): 1.0}, at_most=5.0))
    n = builder.build()
    assert builder.solve(n).solve.ok
    n.export_to_netcdf(str(tmp_path / "n.nc"))
    n = pypsa.Network(str(tmp_path / "n.nc"))
    # PyPSA leaves out what is all zero.
    assert n.links_t.p1.empty
    assert n.stores_t.e.empty
    balance.check(n)
    # A series that was not zero is still missed.
    n.generators_t.p = n.generators_t.p.drop(columns="gas")
    with pytest.raises(RuntimeError, match="bus balance"):
        balance.check(n)


def _battery(**fields: Any) -> tuple[ModelBuilder, Any]:
    """Two hours of sun, three of night with a load of 4, and a battery or an expensive grid."""
    builder = ModelBuilder(
        snapshots=range(5),
        profiles=pd.DataFrame(
            {"sun": [1.0, 1.0, 0.0, 0.0, 0.0], "night": [0.0, 0.0, 1.0, 1.0, 1.0]}
        ),
    )
    solar = _source("solar", "electricity", 0.0, profile="sun")
    load = Demand(name="load", value=4.0, profile="night")
    grid = _source("grid", "electricity", 100.0)
    builder.add(solar, grid, load)
    spec = Storage.model_validate({"name": "battery", "max_hours": 2.0, **fields})
    return builder, builder.add(spec).build()


def test_max_hours_is_checked_and_holds_for_fixed_sizes() -> None:
    builder, n = _battery(capex_power=1.0, lifetime=1.0, wacc=0.0)
    # To give 12 it must hold 12, and max_hours then asks for 6 of power.
    assert math.isclose(builder.solve(n).cost, 6.0)
    n.stores.e_nom_opt *= 3.0
    with pytest.raises(RuntimeError, match="battery: max_hours"):
        balance.check(n)

    # A power of 4 holds at most 8 of the 12.
    builder, n = _battery(p_nom=4.0, p_nom_extendable=False)
    assert math.isclose(builder.solve(n).cost, 4 * 100.0)

    with pytest.raises(ValueError, match="battery: max_hours"):
        _battery(p_nom=4.0, p_nom_extendable=False, e_nom=9.0, e_nom_extendable=False)


def test_parts_of_a_block_may_share_a_name_with_another_kind() -> None:
    # Names are unique per kind only, so the limits of a block must not mix up the two.
    builder = ModelBuilder(snapshots=range(2))
    loads = [Demand(name=name, value=1.0) for name in ("x", "m")]
    builder.add(_source("gas", "gas", 1.0), *loads)
    builder.add(Storage(name="x", max_hours=2.0))
    builder.add(Converter(name="m", input="gas", outputs={"electricity": 0.5}))
    # A user Limit on "m" resolves to the machine rather than colliding with the Load named "m".
    builder.add(Limit(name="m_cap", capacity={"m": 1.0}, at_most=5.0))
    assert math.isclose(builder.solve(builder.build()).cost, 2 * 2 * 2.0)


def test_two_sided_limit_does_not_collide_with_similar_limit_name() -> None:
    builder = ModelBuilder(snapshots=range(2)).add(*GAS_AND_OIL)
    builder.add(Limit(name="x", energy={"gas": 1.0}, at_least=4.0, at_most=12.0))
    builder.add(Limit(name="x (at least)", energy={"oil": 1.0}, at_most=15.0))
    res = builder.solve(builder.build())
    assert res.solve.ok
    assert math.isclose(res.cost, 12 * 10.0 + 8 * 30.0)


def test_bounds_of_the_user_are_recorded() -> None:
    source = Source(dataset="contract", ref="page 3")
    limit = Limit(name="gas", energy={"gas": 1.0}, at_least=1.0, at_most=9.0, source=source)
    builder = ModelBuilder(snapshots=range(2)).add(*GAS_AND_OIL).add(limit)
    builder.add(Storage(name="battery", max_hours=4.0))
    table = inputs(builder.build()).set_index(["component", "parameter"])
    assert table["value"]["gas", "at_least"] == 1.0
    assert table["value"]["gas", "at_most"] == 9.0
    assert table["ref"]["gas", "at_most"] == "page 3"
    assert not any("max_hours" in str(component) for component, _ in table.index)

    builder = ModelBuilder(snapshots=QUARTERS).add(*GAS_AND_OIL, _water(source=source))
    table = inputs(builder.build()).set_index(["component", "parameter"])
    assert table["value"]["water", "at_most 2025Q2"] == 9.0
    assert table["ref"]["water", "at_most 2025Q2"] == "page 3"


@pytest.mark.parametrize(
    "fields",
    [
        {"energy": {}},
        {"energy": {"gas": 0.0}},
        {"energy": {"gas": math.nan}},
        {"capacity": {"gas": math.inf}},
        {"name": " "},
        {"at_most": None},
        {"at_most": math.inf},
        {"at_least": 5.0, "at_most": 1.0},
        {"equal_to": 1.0},
        {"energy": {}, "capacity": {"gas": 1.0}, "per": "day"},
        {"per": "week"},
        {"at_most": {"2025Q1": 1.0}},
        {"at_most": {"2025Q1": 1.0}, "per": "hour"},
        {"at_most": {"2025Q1": math.nan}, "per": "quarter"},
        {"at_most": {"2025Q1": 1.0}, "at_least": 2.0, "per": "quarter"},
        {"at_most": {"2025Q1": 9.0, "2025Q2": 1.0}, "at_least": {"2025Q2": 2.0}, "per": "quarter"},
    ],
)
def test_impossible_limits_are_refused(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Limit.model_validate({"name": "x", "energy": {"gas": 1.0}, "at_most": 1.0, **fields})


@pytest.mark.parametrize(
    ("terms", "message"),
    [
        ({"energy": {"wind": 1.0}}, r"limit 'x': nothing is named 'wind'.*'cable'.*'gas'"),
        ({"energy": {"load": 1.0}}, "is a demand"),
        ({"capacity": {"twin": 1.0}}, r"any of \['Generator', 'Link'\]"),
        ({"energy": {("twin 2", "steam"): 1.0}}, r"no carrier 'steam'; it has \['gas', 'heat'\]"),
        ({"energy": {("gas", "gas"): 1.0}}, r"it has \['electricity'\]"),
        ({"energy": {("cable", "electricity"): 1.0}}, "both sides"),
        ({"energy": {"tank": 1.0}}, "bare store"),
        ({"energy": {"gas": 1.0}, "per": "day"}, "dates"),
        ({"capacity": {"gas": 1.0}, "at_most": 99.0}, "limit 'x' cannot hold"),
    ],
)
def test_names_that_do_not_fit_are_refused(terms: dict[str, Any], message: str) -> None:
    class Tank:
        def add_components(self, builder: ModelBuilder) -> None:
            builder.add_component("Store", "tank", bus=builder.ensure_bus("system", "heat"))

        def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
            pass

    builder = ModelBuilder(snapshots=range(1)).add(*GAS_AND_OIL).add(_Cable()).add(Tank())
    builder.add(_source("twin", "heat", 1.0))
    builder.add(
        *(Converter(name=x, input="gas", outputs={"heat": 1.0}) for x in ("twin", "twin 2")),
    )
    builder.add(Limit.model_validate({"name": "x", "at_most": 1.0, **terms}))
    with pytest.raises(ValueError, match=message):
        builder.build()


def test_names_must_be_unique() -> None:
    limit = Limit(name="x", energy={"gas": 1.0}, at_most=1.0)
    builder = ModelBuilder(snapshots=range(1)).add(*GAS_AND_OIL).add(limit).add(limit)
    with pytest.raises(ValueError, match="already a limit named 'x'"):
        builder.build()
    with pytest.raises(RuntimeError, match=r"use add\(limit\)"):
        builder.add_limit(limit)

    twin = Converter(name="m", input="gas", outputs={"heat": 1.0})
    with pytest.raises(ValueError, match="already a Link named 'm'"):
        ModelBuilder(snapshots=range(1)).add(twin, twin).build()
