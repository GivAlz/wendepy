# Step 0: How wendepy Thinks

This page builds the smallest model that is still interesting, solves it by hand, and then lets
`wendepy` do the same. On the way it shows how the library is organized and why.

You need basic Python and no knowledge of energy. Boxes marked **New to this?** hold longer
explanations. Skip them if you already know the topic: the text makes sense without them.

```bash
uv run python tutorials/step-00-how-wendepy-thinks/run.py
```

## 1. The idea

1. A model is a set of **nodes**. At each node, in every hour, what comes in equals what goes out.
2. There are usually many ways to do that. A **solver** finds the cheapest one.
3. **Nothing is trusted without a check.** The answer is recomputed by code that does not know how
   it was found.

<details>
<summary>New to this? What is a node?</summary>

A node is a place where one thing is exchanged: the electricity of a house, the heat in a building,
the water of an island. That "thing" is called a **carrier**.

Electricity cannot pile up in a wire. If a village uses 10 kW, something must supply 10 kW at that
same moment. So each node gives one equation per hour: supplied = used. Everything that connects to
a node, such as a solar panel, a battery or a demand, is one term in that equation.

</details>

<details>
<summary>New to this? What is a solver?</summary>

A program that takes a list of unknowns (how much diesel at night?), a list of equations they must
obey, and a cost to make as small as possible. If all of these are linear, meaning only sums of
unknowns times fixed numbers, the problem is called a linear program. Solvers handle linear programs
with millions of unknowns, and they can prove that no cheaper answer exists.

`wendepy` uses a free solver called HiGHS. You do not have to install or learn it.

</details>

## 2. An island you can solve by hand

An island has two hours: noon and night. Its village needs 10 kW in both.

- Solar panels give up to 30 kW at noon, for free, and nothing at night.
- A diesel generator can run at any time. Each kWh costs 2.

**Without a battery.** Noon is free. At night, diesel makes all 10, which costs 10 × 2 = **20**.

**With a battery that holds 5 kWh** and loses nothing. At noon the panels give 15: 10 for the
village and 5 for the battery. At night the battery returns 5 and diesel makes the other 5. The cost
is 5 × 2 = **10**.

<details>
<summary>New to this? kW and kWh</summary>

**kW** measures how fast energy flows, like liters per minute from a tap. **kWh** measures an amount,
like liters in a bucket. 10 kW for one hour is 10 kWh.

The village and the panels are described in kW. The battery has both: how much it holds (kWh) and
how fast it can be filled or emptied (kW). Here only the first is limited.

</details>

## 3. The same island in code

Each thing on the island is one **element**:

```python
hours = ["noon", "night"]
profiles = pd.DataFrame({"sun": [1.0, 0.0]}, index=hours)

solar = Supply(name="solar", p_nom=30.0, p_nom_extendable=False, profile="sun")
diesel = Supply(name="diesel", marginal_cost=2.0)
village = Demand(name="village", value=10.0)
```

- `p_nom` is the size of the panels. `p_nom_extendable=False` says that they already exist. Without
  it, the solver may choose the size, as it does for the diesel generator.
- `profile` is the share of that size that can be used in each hour.
- `marginal_cost` is paid for every unit produced.

The names come from [PyPSA](https://pypsa.org), the library that `wendepy` builds on.

A `ModelBuilder` takes the elements, turns them into equations, and solves them:

```python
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
```

```text
Without a battery: 20
With a battery:    10
```

These are the costs we found by hand. So is what each source does in each hour:

```python
print(island.network.generators_t.p.abs())
```

```text
name      solar  diesel
snapshot               
noon       15.0     0.0
night       0.0     5.0
```

This is what happened in between:

```mermaid
flowchart LR
    elements["Elements<br/>solar, diesel,<br/>village, battery"] -->|"builder.add()"| builder["ModelBuilder"]
    builder -->|"build()"| network["PyPSA network<br/>nodes and components"]
    network --> equations["Equations"]
    equations -->|"solve()"| solver["Solver"]
    solver --> check["Independent check"]
    check --> results["Results"]
```

There are only a few kinds of elements:

| Element | What it does | Examples |
|---|---|---|
| `Supply` | A carrier enters the model | solar panels, fuel, a grid connection |
| `Demand` | A carrier must be delivered | a village, a factory |
| `Sink` | A carrier may leave, if that pays off | exports, CO2 into the air, wasted heat |
| `Storage` | Takes now, gives back later | battery, water tank, gas cavern |
| `Converter`, `HeatPump` | Turn one carrier into others | boiler, power plant, electrolyzer |
| `Limit` | At most, or at least, so much of something | a fuel contract, land for wind and solar |

Notice what is missing: there is no class for a gas plant or for hydrogen. A carrier is only a name,
and a gas plant is a `Converter` from `"gas"` to `"electricity"`.

## 4. An element of your own

The village wants drinking water, made from sea water with electricity. No element does that, but
three elements together do: a machine, a tank, and the demand for water. Put them in one class:

```python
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
```

Your class is now an element like any other:

```python
without_tank = solve(solar, diesel, village, battery, WaterWorks(name="water", water=4.0))
with_tank = solve(solar, diesel, village, battery, WaterWorks(name="water", water=4.0, tank=4.0))
```

```text
Water, no tank:    14
Water and a tank:  10
```

Check it by hand. 4 m³ of water take 2 kWh. Without a tank, the night needs 2 kWh more from diesel,
which costs 4. With a tank, all the water is made at noon from free sun. For the island, a tank of
water does the job of a second battery.

Nothing in the library had to change. That is the test for its design: if a new machine needs a
change in the core, the elements are wrong.

**What if you need an equation that no element has?** Then write a `Block`, which `add()` also
takes. You only need this if you write your own equations: a `Block` has to handle regions and
`inputs()` by itself, and the check in section 5 does not know its equations.

**`Amount` or `float`?** A model can have several regions, and every element is added to each.
Use `Amount` for a quantity, such as 4 m³ of water: each region gets its share. Use `float` for a
price or a ratio, which is the same everywhere. If you write a quantity as `float`, every region
gets the full number, and `wendepy` cannot notice.

<details>
<summary>New to this? What is a region?</summary>

A country is rarely modeled as one node, because the wind blows in the north while the factories are
in the south. A model with two regions has two electricity nodes, `north:electricity` and
`south:electricity`, each with its own balance. `RegionGraph` lists the regions and how large a
share of each amount they get. This island has one region, which gets everything.

</details>

## 5. The principles

### Nothing is trusted without a check

After each solve, `wendepy` adds up all flows and costs again and compares:

```python
print("Checks passed:", ", ".join(island.checks))
```

```text
Checks passed: bus balance, annual balance, storage, limits, cost
```

A check is worth something only if it can fail. Take 1 kW of diesel away from the solution:

```python
island.network.generators_t.p.loc["night", "diesel"] = 4.0  # it was 5
try:
    verify.balance.check(island.network)
except RuntimeError as error:
    print(error)
```

```text
balance check 'bus balance' (in minus out) fails at electricity in snapshot night: residual 1 kW, tolerance 1e-06 kW
```

The check covers everything made of elements and limits. It tells you that the answer fits the
model. It cannot tell you that the model fits reality.

### Every number says where it comes from

`inputs()` lists every setting of every element:

```python
table = inputs(with_tank.network).set_index(["component", "parameter"])
print()
rows = [("water", "water_per_kwh"), ("water tank", "e_nom"), ("water tank", "wacc")]
print(table.loc[rows, ["value", "dataset"]])
```

```text
                         value                dataset
component  parameter                                 
water      water_per_kwh   2.0  default of WaterWorks
water tank e_nom           4.0      set by WaterWorks
           wacc           0.07     default of Storage
```

Nobody chose the last number, an interest rate of 7%, so the table says so. Here it has no effect,
because the tank costs nothing. In a real study, look for the word "default" before you believe a
result. For numbers you do choose, add `source=Source(dataset="...")` to the element.

### You choose where people differ

Suppose a heat pump makes 3 kW of heat from 1 kW of electricity. Is it a 1 kW or a 3 kW machine?
Engineers use both, and the answer changes the result: on a cold day the same electricity gives less
heat. So `wendepy` does not pick one for you:

```python
try:
    HeatPump(name="pump")
except ValidationError as error:
    print("A heat pump needs:", error.errors()[0]["loc"][0])
```

```text
A heat pump needs: rated_on
```

Write `rated_on="electricity"` or `rated_on="heat"`. Elsewhere, a setting has a default only if one
choice is clearly the usual one.

## 6. What it does not do

- **It does not forecast.** The solver sees all hours at once. Our battery was filled at noon
  because the solver already knew about the night. Real operators do not, so real costs tend to be
  higher.
- **It has no on/off decisions.** A plant may run at 1% of its size. Real plants often cannot. Such
  rules are not linear, and would make large models much slower to solve.
- **It does not know what is missing.** If you forget a cost, the answer is the best one without it.

## Exercises

Solve each by hand first, then change `run.py`.

1. Let the battery hold 12 kWh. What is the cost? Would a larger one save more?
2. The battery returns only half of what it took (`efficiency_discharge=0.5`) and holds 5 kWh. What
   does diesel make at night?
3. Shrink the panels to 12 kW. What is the cost? Is there only one way to reach it?

<details>
<summary>Answers</summary>

1. **0.** The battery covers the whole night with 10 kWh. A larger one cannot save more.
2. **7.5**, because 2.5 come from the battery. The cost is 15.
3. **16.** The sun leaves 2 kWh for the battery, so diesel makes 8. It may make all 8 at night, or up
   to 3 of them at noon to fill the battery. Both cost the same, and the solver returns one of them.

</details>

Next: [Step 1](../step-01-house-solar/README.md) uses the same elements for a real question, with
8,760 hours instead of two: should a house buy solar panels?
