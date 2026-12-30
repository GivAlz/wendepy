# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for wendepy.specs."""

import math

import pytest
from pydantic import ValidationError

from wendepy import DemandSpec, RegionGraph, Source, StorageSpec, TechnologySpec, econ


def test_technology_spec_annualized_cost_and_validation() -> None:
    src = Source(dataset="example", ref="table-1")
    tech = TechnologySpec(
        name="solar",
        capex=600.0,
        opex_fix=12.0,
        lifetime=25.0,
        wacc=0.05,
        source=src,
    )
    expected = econ.annualized_unit_cost(600.0, 12.0, 0.05, 25.0)
    assert math.isclose(tech.annualized_capital_cost(), expected)
    assert tech.source == src

    with pytest.raises(ValidationError):
        TechnologySpec(name="bad", capex=-1.0)
    with pytest.raises(ValidationError):
        TechnologySpec(name="bad", p_nom_min=10.0, p_nom_max=5.0)
    with pytest.raises(ValidationError):
        TechnologySpec(name="   ")


def test_storage_and_demand_spec_validation() -> None:
    storage = StorageSpec(
        name="battery",
        capex_energy=200.0,
        opex_fix_energy=2.0,
        capex_power=150.0,
        opex_fix_power=5.0,
        lifetime=15.0,
        wacc=0.0,
        efficiency_charge=0.95,
        efficiency_discharge=0.95,
        standing_loss=0.001,
        max_hours=4.0,
    )
    assert math.isclose(storage.annualized_energy_cost(), 200.0 / 15.0 + 2.0)
    assert math.isclose(storage.annualized_power_cost(), 150.0 / 15.0 + 5.0)

    with pytest.raises(ValidationError):
        StorageSpec(name="bad", efficiency_charge=1.2)
    with pytest.raises(ValidationError):
        StorageSpec(name="bad", standing_loss=1.0)
    with pytest.raises(ValidationError):
        StorageSpec(name="bad", max_hours=0.0)
    with pytest.raises(ValidationError):
        DemandSpec(name="bad", value=-1.0)


def test_region_graph_single_and_multi_node() -> None:
    single = RegionGraph.single_node()
    assert single.is_single_node
    assert single.weight("system") == 1.0
    assert single.prefix("system") == ""

    equal = RegionGraph(nodes=("a", "b"))
    assert not equal.is_single_node
    assert math.isclose(equal.weight("a"), 0.5)
    assert equal.prefix("a") == "a:"

    weighted = RegionGraph(nodes=("north", "south"), weights={"north": 3.0, "south": 1.0})
    assert math.isclose(weighted.weight("north"), 0.75)
    assert math.isclose(weighted.weight("south"), 0.25)

    with pytest.raises(KeyError):
        weighted.weight("west")
    with pytest.raises(KeyError):
        weighted.prefix("west")
    with pytest.raises(ValidationError):
        RegionGraph(nodes=())
    with pytest.raises(ValidationError):
        RegionGraph(nodes=("a", "a"))
    with pytest.raises(ValidationError):
        RegionGraph(nodes=("a", "b"), weights={"a": 1.0})
    with pytest.raises(ValidationError):
        RegionGraph(nodes=("a", "b"), weights={"a": 0.0, "b": 0.0})
