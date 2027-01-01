# SPDX-FileCopyrightText: 2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Step 0: how wendepy thinks, on an island with two hours.

Read it next to the README, which shows the same code in the same order:
    uv run python tutorials/step-00-how-wendepy-thinks/run.py
"""

import logging

import pandas as pd
from pydantic import ValidationError

from wendepy import (
    Amount,
    Context,
    Converter,
    Demand,
    Element,
    HeatPump,
    ModelBuilder,
    Results,
    Storage,
    Supply,
    inputs,
    verify,
)

logging.disable(logging.WARNING)  # keep the solver's own messages out of the way

# --- The island -----------------------------------------------------------------------------------

hours = ["noon", "night"]
profiles = pd.DataFrame({"sun": [1.0, 0.0]}, index=hours)

solar = Supply(name="solar", p_nom=30.0, p_nom_extendable=False, profile="sun")
diesel = Supply(name="diesel", marginal_cost=2.0)
village = Demand(name="village", value=10.0)


def solve(*elements: Element) -> Results:
    """Build a model of these elements, solve it, and check the solution."""
    units = {"power": "kW", "energy": "kWh", "water": "m3/h"}
    builder = ModelBuilder(snapshots=hours, profiles=profiles, units=units)
    builder.add(*elements)
    return builder.solve(builder.build(), log_to_console=False)


island = solve(solar, diesel, village)
print(f"Without a battery: {island.cost:.0f}")

battery = Storage(name="battery", e_nom=5.0, e_nom_extendable=False)

island = solve(solar, diesel, village, battery)
print(f"With a battery:    {island.cost:.0f}")

print()
print(island.network.generators_t.p.abs())

# --- An element of your own -----------------------------------------------------------------------


class WaterWorks(Element):
    """Makes drinking water from electricity, and may keep some in a tank."""

    water: Amount  # needed in every hour
    tank: Amount = 0.0
    water_per_kwh: float = 2.0

    def add_to(self, ctx: Context) -> None:
        """Three elements that already exist, connected by the water node."""
        pump, tank, taps = f"{self.name} pump", f"{self.name} tank", f"{self.name} taps"
        ctx.add(
            Converter(name=pump, input="electricity", outputs={"water": self.water_per_kwh}),
            Storage(name=tank, carrier="water", e_nom=self.tank, e_nom_extendable=False),
            Demand(name=taps, carrier="water", value=self.water),
        )


without_tank = solve(solar, diesel, village, battery, WaterWorks(name="water", water=4.0))
with_tank = solve(solar, diesel, village, battery, WaterWorks(name="water", water=4.0, tank=4.0))
print()
print(f"Water, no tank:    {without_tank.cost:.0f}")
print(f"Water and a tank:  {with_tank.cost:.0f}")

# --- Nothing is trusted without a check -----------------------------------------------------------

print()
print("Checks passed:", ", ".join(island.checks))

island.network.generators_t.p.loc["night", "diesel"] = 4.0  # it was 5
try:
    verify.balance.check(island.network)
except RuntimeError as error:
    print(error)

# --- Every number says where it comes from --------------------------------------------------------

table = inputs(with_tank.network).set_index(["component", "parameter"])
print()
rows = [("water", "water_per_kwh"), ("water tank", "e_nom"), ("water tank", "wacc")]
print(table.loc[rows, ["value", "dataset"]])

# --- You choose where people differ ---------------------------------------------------------------

print()
try:
    HeatPump(name="pump")
except ValidationError as error:
    print("A heat pump needs:", error.errors()[0]["loc"][0])
