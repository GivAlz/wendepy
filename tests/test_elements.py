# SPDX-FileCopyrightText: 2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the base class of all elements: regions, amounts, and where numbers come from."""

import json
import math
from typing import Any

import linopy
import pandas as pd
import pytest
from pydantic import ValidationError

from wendepy import (
    Amount,
    Context,
    Converter,
    Demand,
    Element,
    HeatPump,
    Limit,
    ModelBuilder,
    RegionGraph,
    Sink,
    Source,
    Storage,
    Supply,
    inputs,
)

REGIONS = RegionGraph(nodes=("north", "south"), weights={"north": 3.0, "south": 1.0})
DEA = Source(dataset="DEA", ref="table 1")


class ElectricCars(Element):
    """Batteries and driving: an element as a user would write it."""

    cars: Amount = 8.0
    battery: float = 50.0
    fleet_limit: Amount | None = None

    def add_to(self, ctx: Context) -> None:
        ctx.add(
            Storage(
                name=f"{self.name} batteries",
                e_nom=self.battery * self.cars,
                e_nom_extendable=False,
            ),
            Demand(name=f"{self.name} driving", value=0.5 * self.cars),
            Converter(name=f"{self.name} heater", input="electricity", outputs={"heat": 1.0}),
        )
        if self.fleet_limit is not None:
            charge = f"{self.name} batteries_charge"
            ctx.add(Limit(name=charge, capacity={charge: 1.0}, at_most=self.fleet_limit))


def _table(*elements: Any, **setup: Any) -> pd.DataFrame:
    fuel = Supply(name="grid", marginal_cost=1.0)
    builder = ModelBuilder(**{"snapshots": range(2), **setup}).add(*elements, fuel)
    return inputs(builder.build()).set_index(["component", "element", "parameter"])


def test_an_element_made_of_others_is_split_once() -> None:
    builder = ModelBuilder(snapshots=range(2), regions=REGIONS)
    cars = ElectricCars(name="cars", cars=8.0, fleet_limit=4.0)
    n = builder.add(cars, Supply(name="grid", marginal_cost=1.0)).build()
    assert n.stores["e_nom"].to_dict() == {
        "north:cars batteries": 300.0,
        "south:cars batteries": 100.0,
    }
    assert n.loads["p_set"].to_dict() == {"north:cars driving": 3.0, "south:cars driving": 1.0}
    bounds = {name: row["at_most"] for name, row in n.meta["limits"].items() if row["at_most"]}
    assert bounds == {"north:cars batteries_charge": 3.0, "south:cars batteries_charge": 1.0}
    res = builder.solve(n)
    assert math.isclose(res.cost, 2 * 4.0)
    assert all(ratio <= 1.0 for ratio in res.checks.values())
    assert cars.cars == 8.0


def test_a_limit_in_a_part_counts_only_its_own_region() -> None:
    class CheapGrid(Element):
        """Cheap power up to an amount. Its limit uses a plain name, as its author would."""

        cap: Amount

        def add_to(self, ctx: Context) -> None:
            ctx.add(
                Supply(name="cheap", marginal_cost=1.0),
                Limit(name="cap", energy={"cheap": 1.0}, at_most=self.cap),
            )

    dear = Supply(name="dear", marginal_cost=10.0)
    builder = ModelBuilder(snapshots=range(2), regions=REGIONS)
    n = builder.add(CheapGrid(name="x", cap=8.0), dear, Demand(name="load", value=10.0)).build()
    assert {name: row["at_most"] for name, row in n.meta["limits"].items()} == {
        "north:cap": 6.0,
        "south:cap": 2.0,
    }
    # If both limits counted both regions, only 2 of the 8 would be used.
    assert math.isclose(builder.solve(n).cost, 8 * 1.0 + 12 * 10.0)
    table = inputs(n).set_index(["element", "component"])["dataset"]
    assert table["Limit", "north:cap"] == "set by CheapGrid"


@pytest.mark.parametrize("cls", [Supply, Demand, Sink, Storage])
def test_every_quantity_of_a_built_in_element_is_an_amount(cls: type[Element]) -> None:
    ratios = {"capex", "opex_fix", "marginal_cost", "lifetime", "wacc", "capex_energy"}
    ratios |= {"opex_fix_energy", "capex_power", "opex_fix_power", "efficiency_charge"}
    ratios |= {"efficiency_discharge", "standing_loss", "max_hours"}
    numbers = {k for k, f in cls.model_fields.items() if f.annotation in (float, float | None)}
    element = cls(name="x").model_copy(update=dict.fromkeys(numbers, 8.0))
    north = element._share(0.75)
    assert {k for k in numbers if getattr(north, k) == 6.0} == numbers - ratios
    assert {k for k in numbers if getattr(north, k) == 8.0} == numbers & ratios


def test_no_limit_stays_no_limit_in_a_region_without_weight() -> None:
    regions = RegionGraph(nodes=("land", "sea"), weights={"land": 1.0, "sea": 0.0})
    builder = ModelBuilder(snapshots=range(1), regions=regions)
    builder.add(
        Supply(name="wind", marginal_cost=1.0), Supply(name="gas", p_nom=5.0, p_nom_max=9.0)
    )
    n = builder.build()
    generators = n.generators
    # PyPSA would read an undefined maximum as no maximum, so look at the recorded value too.
    table = inputs(n).set_index(["component", "parameter"])["value"]
    assert math.isinf(generators.at["sea:wind", "p_nom_max"])
    assert math.isinf(table["sea:wind", "p_nom_max"])
    assert generators.at["sea:gas", "p_nom"] == generators.at["sea:gas", "p_nom_max"] == 0.0


def test_an_amount_must_be_one_number() -> None:
    class Fleet(Element):
        sizes: list[Amount]

        def add_to(self, ctx: Context) -> None: ...

    with pytest.raises(TypeError, match=r"Fleet\.sizes: an Amount must be a single number"):
        ModelBuilder(snapshots=range(1)).add(Fleet(name="x", sizes=[1.0])).build()


def test_every_setting_is_recorded() -> None:
    weather = pd.DataFrame({"temperature": [0.0, 5.0], "sun": [0.0, 1.0]})
    elements = [
        Supply(name="solar", profile="sun"),
        Demand(name="load"),
        Sink(name="export", marginal_cost=-0.1),
        Storage(name="battery", max_hours=4.0),
        Converter(name="boiler", input="gas", outputs={"heat": 0.9}, rated_on="heat"),
        HeatPump(name="pump", rated_on="heat"),
    ]
    table = _table(*elements, profiles=weather)
    assert table.index.is_unique
    recorded = {
        (c, p): set(rows["parameter"])
        for (c, p), rows in table.reset_index().groupby(["component", "element"])
    }
    for element in elements:
        fields = {k for k in type(element).model_fields if getattr(element, k) is not None}
        assert fields - {"name", "outputs"} <= recorded[element.name, type(element).__name__]
    boiler = recorded["boiler", "Converter"]
    assert "heat per gas" in boiler
    assert "outputs" not in boiler  # not twice
    # The network is saved with this table in it.
    json.dumps(table["value"].tolist())


def test_a_default_is_not_credited_to_the_source() -> None:
    solar = Supply(name="solar", capex=600.0, p_nom_max=8.0, source=DEA)
    table = _table(solar, Demand(name="load"), regions=REGIONS)
    given = table["dataset"].to_dict()
    assert given["north:solar", "Supply", "capex"] == "DEA"
    assert given["north:solar", "Supply", "p_nom_max"] == "DEA"
    assert table["value"]["north:solar", "Supply", "p_nom_max"] == 6.0
    for default in ("wacc", "lifetime", "p_nom", "carrier"):
        assert given["north:solar", "Supply", default] == "default of Supply"
    # The split must not make a default look like a choice.
    assert table["value"]["north:load", "Demand", "value"] == 0.75
    assert given["north:load", "Demand", "value"] == "default of Demand"


def test_numbers_of_a_part_say_which_class_set_them() -> None:
    given = _table(ElectricCars(name="cars", battery=40.0, source=DEA))["dataset"].to_dict()
    assert given["cars", "ElectricCars", "battery"] == "DEA"
    assert given["cars", "ElectricCars", "cars"] == "default of ElectricCars"
    assert given["cars batteries", "Storage", "e_nom"] == "set by ElectricCars"
    assert given["cars batteries", "Storage", "wacc"] == "default of Storage"
    assert given["cars heater", "Converter", "heat per electricity"] == "set by ElectricCars"
    assert given["cars heater", "Converter", "rated_on"] == "default of Converter"


def test_a_ratio_from_a_formula_is_not_credited_to_the_source() -> None:
    weather = pd.DataFrame({"temperature": [0.0, 5.0]})
    given = _table(
        HeatPump(name="pump", rated_on="heat", capex=9.0, source=DEA),
        Converter(name="boiler", input="gas", outputs={"heat": 0.9}, source=DEA),
        profiles=weather,
    )["dataset"].to_dict()
    assert given["pump", "HeatPump", "heat per electricity"] == "computed by HeatPump"
    assert given["boiler", "Converter", "heat per gas"] == "DEA"


def test_elements_of_two_kinds_may_share_a_name_in_the_table() -> None:
    table = _table(Supply(name="heat", carrier="heat"), Demand(name="heat", carrier="heat"))
    assert table.index.is_unique
    assert ("heat", "Supply", "carrier") in table.index
    assert ("heat", "Demand", "carrier") in table.index


def test_add_refuses_what_is_not_a_block() -> None:
    builder = ModelBuilder(snapshots=range(1))
    solar = Supply(name="solar")
    with pytest.raises(TypeError, match=r"unpack a list with add\(\*elements\)"):
        builder.add([solar])  # type: ignore[arg-type]
    for wrong in (Supply, "solar", None):
        with pytest.raises(TypeError, match="add\\(\\) takes elements"):
            builder.add(solar, wrong)  # type: ignore[arg-type]
    assert builder.blocks == []


class CappedGrid(Supply):
    """A supply with an equation of its own."""

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        power = model.variables["Generator-p"].sel(name=self.name)
        model.add_constraints(power.sum() <= 3.0, name="cap")


def test_an_element_with_its_own_equation_cannot_be_a_part() -> None:
    builder = ModelBuilder(snapshots=range(2))
    builder.add(CappedGrid(name="cheap", marginal_cost=1.0), Supply(name="dear", marginal_cost=9.0))
    res = builder.add(Demand(name="load", value=2.0)).solve(builder.build())
    assert math.isclose(res.cost, 3 * 1.0 + 1 * 9.0)

    # The builder calls only what was given to it, so the equation would be lost.
    class Hidden(Element):
        part: Any

        def add_to(self, ctx: Context) -> None:
            ctx.add(self.part)

    class Custom:
        def add_components(self, builder: ModelBuilder) -> None: ...

        def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None: ...

    with pytest.raises(TypeError, match="CappedGrid has its own add_constraints"):
        ModelBuilder(snapshots=range(1)).add(Hidden(name="x", part=CappedGrid(name="y"))).build()
    with pytest.raises(TypeError, match="only elements and limits"):
        ModelBuilder(snapshots=range(1)).add(Hidden(name="x", part=Custom())).build()


def test_an_element_needs_a_name_and_add_to() -> None:
    with pytest.raises(ValidationError, match="non-empty"):
        ElectricCars(name=" ")
    with pytest.raises(TypeError, match="abstract"):
        Element(name="nothing")  # type: ignore[abstract]


@pytest.mark.parametrize(
    ("cls", "fields"),
    [
        (Supply, {"name": "x", "p_nom_maximum": 5.0}),
        (Limit, {"name": "x", "energy": {"gas": 1.0}, "at_most": 5.0, "period": "day"}),
        (RegionGraph, {"nodes": ("a", "b"), "weight": {"a": 1.0, "b": 3.0}}),
        (Source, {"dataset": "x", "reference": "page 3"}),
    ],
)
def test_a_misspelled_setting_is_refused(cls: type[Any], fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        cls(**fields)
