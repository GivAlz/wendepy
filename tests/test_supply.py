# SPDX-FileCopyrightText: 2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the limits and hourly prices of sources and sinks, against cases solved by hand."""

import math
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from wendepy import (
    Block,
    Converter,
    Demand,
    HeatPump,
    ModelBuilder,
    RegionGraph,
    Results,
    Sink,
    Supply,
    inputs,
)
from wendepy.verify import balance

PROFILES = pd.DataFrame(
    {"sun": [0.0, 0.5, 1.0], "spot": [10.0, -5.0, 40.0], "outage": [1.0, 0.0, 1.0]}
)


def _source(name: str, cost: float | str = 0.0, **extra: Any) -> Supply:
    """A source of up to 100 with a price per unit."""
    fixed = {"p_nom": 100.0, "p_nom_extendable": False, **extra}
    return Supply.model_validate({"name": name, "marginal_cost": cost, **fixed})


def _solve(*blocks: Block, **setup: Any) -> Results:
    builder = ModelBuilder(**{"snapshots": range(3), "profiles": PROFILES, **setup}).add(*blocks)
    res = builder.solve(builder.build())
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())
    assert math.isclose(res.components["cost"].sum(), res.cost, abs_tol=1e-9)
    return res


def _energy(res: Results, name: str) -> float:
    return float(res.components["energy"].to_dict()["Generator", name])


LOAD = Demand(name="load", value=10.0)


@pytest.mark.parametrize(
    ("limits", "oil"),
    [
        ({"e_sum_min": 12.0}, 12.0),
        ({"e_sum_min": 12.0, "e_sum_max": 12.0}, 12.0),
        ({"e_sum_max": 12.0}, 0.0),
    ],
)
def test_energy_of_a_source_counts_hours(limits: dict[str, float], oil: float) -> None:
    # Three snapshots of 2 hours need 60. Oil is the dear one.
    res = _solve(_source("gas", 1.0), _source("oil", 5.0, **limits), LOAD, snapshot_weightings=2.0)
    assert math.isclose(_energy(res, "oil"), oil, abs_tol=1e-9)
    assert math.isclose(res.cost, (60.0 - oil) + 5.0 * oil)


def test_energy_limits_are_checked_and_scaled() -> None:
    res = _solve(
        _source("gas", 1.0, e_sum_max=30_000.0),
        _source("oil", 5.0),
        LOAD,
        snapshot_weightings=2920.0,
    )
    assert math.isclose(res.cost, 30_000.0 + 5.0 * 57_600.0)
    ranges = res.network.meta["ranges"]
    assert ranges["rhs"]["max"] == 100.0  # a yearly total would be 30,000
    res.network.generators_t.p["gas"] += 0.1
    res.network.generators_t.p["oil"] -= 0.1
    with pytest.raises(RuntimeError, match="gas: e_sum"):
        balance.check(res.network)


def test_a_source_may_share_its_name_with_a_machine() -> None:
    res = _solve(
        _source("gas", 1.0, carrier="gas", e_sum_max=20.0),
        Converter(name="gas", input="gas", outputs={"electricity": 0.5}),
        _source("grid", 9.0),
        LOAD,
    )
    assert math.isclose(res.cost, 20.0 + 20.0 * 9.0)


def test_energy_limits_are_split_by_region_weight() -> None:
    regions = RegionGraph(nodes=("north", "south"), weights={"north": 3.0, "south": 1.0})
    gas = _source("gas", 1.0, e_sum_max=8.0, e_sum_min=4.0)
    res = _solve(gas, _source("oil", 5.0), LOAD, regions=regions)
    assert math.isclose(_energy(res, "north:gas"), 6.0)
    assert math.isclose(_energy(res, "south:gas"), 2.0)
    row = res.network.meta["limits"]["north:gas: e_sum"]
    assert (row["at_least"], row["at_most"]) == (3.0, 6.0)


def test_a_sink_can_be_told_to_take_a_minimum() -> None:
    # A factory that needs 9 over the run, and picks the cheapest hours: 5 at -5, then 4 at 10.
    res = _solve(
        _source("grid", "spot"),
        Sink(name="factory", p_nom_max=5.0, e_sum_min=9.0, e_sum_max=9.0),
    )
    assert math.isclose(res.cost, 5 * -5.0 + 4 * 10.0)
    assert math.isclose(_energy(res, "factory"), -9.0)


def test_minimum_output_is_a_share_of_the_capacity() -> None:
    res = _solve(_source("plant", 5.0, p_nom=20.0, p_min_pu=0.3), _source("gas", 1.0), LOAD)
    assert math.isclose(res.cost, 3 * (6.0 * 5.0 + 4.0))


@pytest.mark.parametrize("size", [{}, {"p_nom_extendable": True, "p_nom_min": 20.0}])
def test_one_profile_for_both_uses_all_that_is_available(size: dict[str, Any]) -> None:
    roof = _source("roof", 0.0, **{"p_nom": 20.0, "profile": "sun", "p_min_pu": "sun", **size})
    res = _solve(roof, _source("gas", 1.0), LOAD, Sink(name="grid", marginal_cost=3.0))
    # The sun gives 0, 10 and 20 for a load of 10. Getting rid of the last 10 costs 3 each.
    assert math.isclose(res.cost, 10.0 + 30.0)
    assert math.isclose(res.components["curtailed"].to_dict()["Generator", "roof"], 0.0)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            {"profile": "sun", "p_min_pu": 0.3},
            r"roof: .*snapshot 0 p_min_pu is 0.3 and 0 is available \(1 of",
        ),
        ({"profile": "outage", "p_min_pu": "sun"}, "snapshot 1 p_min_pu is 0.5 and 0 is"),
        ({"p_min_pu": "spot"}, r"snapshot 0 p_min_pu is 10 and 1 is available \(3 of"),
        ({"profile": "sun", "p_min_pu": 0.3, "p_nom_extendable": True}, "snapshot 0"),
        ({"profile": "spot"}, "snapshot 1 p_min_pu is 0 and -5 is"),
        ({"cost": "broken"}, "'broken' .*infinite"),
    ],
)
def test_profiles_that_cannot_work_are_refused(fields: Any, message: str) -> None:
    profiles = PROFILES.assign(broken=[1.0, math.inf, 1.0])
    builder = ModelBuilder(snapshots=range(3), profiles=profiles)
    with pytest.raises(ValueError, match=message):
        builder.add(_source("roof", **{"cost": 1.0, **fields})).build()


def test_hourly_price_of_a_source() -> None:
    res = _solve(_source("grid", "spot"), LOAD, snapshot_weightings=2.0)
    assert math.isclose(res.cost, 2 * 10 * (10.0 - 5.0 + 40.0))
    table = inputs(res.network).set_index(["component", "parameter"])["value"]
    assert table["grid", "marginal_cost"] == "spot"


def test_hourly_price_of_an_export_needs_its_sign_turned_around() -> None:
    profiles = PROFILES.assign(export=-PROFILES["spot"])
    wind = _source("wind", p_nom=4.0)
    sold = _solve(wind, Sink(name="export", marginal_cost="export"), profiles=profiles)
    assert math.isclose(sold.cost, -4 * (10.0 + 40.0))
    # With the price as it is, a sink is paid only when the price is negative.
    paid = _solve(wind, Sink(name="export", marginal_cost="spot"))
    assert math.isclose(paid.cost, -4 * 5.0)


@pytest.mark.parametrize(("rated_on", "units"), [("heat", 10.0), ("gas", 20.0)])
def test_hourly_cost_of_a_machine_is_per_unit_it_is_rated_on(rated_on: str, units: float) -> None:
    boiler = Converter(
        name="boiler",
        input="gas",
        outputs={"heat": 0.5},
        rated_on=rated_on,
        marginal_cost="spot",
    )
    res = _solve(
        _source("gas", 1.0, carrier="gas"), boiler, Demand(name="heat", carrier="heat", value=10.0)
    )
    assert math.isclose(res.cost, 3 * 20.0 + units * (10.0 - 5.0 + 40.0))


def test_hourly_cost_of_a_heat_pump_with_an_hourly_cop() -> None:
    profiles = PROFILES.assign(temperature=[-5.0, 2.0, 7.0])
    pump = HeatPump(name="pump", rated_on="heat", marginal_cost="spot")
    heat = Demand(name="heat", carrier="heat", value=10.0)
    res = _solve(_source("grid", 1.0), pump, heat, profiles=profiles)
    power = sum(10.0 / pump.cop(t) for t in (-5.0, 2.0, 7.0))
    assert math.isclose(res.cost, power + 10 * (10.0 - 5.0 + 40.0))


def test_each_region_can_have_its_own_price() -> None:
    profiles = pd.DataFrame({"spot": [1.0], "south:spot": [3.0]})
    regions = RegionGraph(nodes=("north", "south"))
    setup = {"snapshots": range(1), "profiles": profiles, "regions": regions}
    assert math.isclose(_solve(_source("grid", "spot"), LOAD, **setup).cost, 5 * 1.0 + 5 * 3.0)


@pytest.mark.parametrize(
    "fields",
    [
        {"marginal_cost": math.nan},
        {"marginal_cost": math.inf},
        {"p_min_pu": -0.1},
        {"p_min_pu": 1.1},
        {"p_min_pu": math.nan},
        {"e_sum_min": -1.0},
        {"e_sum_min": math.inf},
        {"e_sum_max": math.nan},
        {"e_sum_min": 2.0, "e_sum_max": 1.0},
    ],
)
def test_impossible_settings_are_refused(fields: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        Supply.model_validate({"name": "x", **fields})
    if "p_min_pu" not in fields:  # a sink has none
        with pytest.raises(ValidationError):
            Sink.model_validate({"name": "x", **fields})
