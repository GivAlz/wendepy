# Step 1: Single-Node Electricity System

A minimal, self-contained full-year (8,760-hour) model with wind, solar, a gas backup plant, and a
battery. It solves in a few seconds with synthetic data and introduces the core `wendepy` workflow:

1. Declare validated inputs with provenance (`Source`, `TechnologySpec`, `StorageSpec`, `DemandSpec`).
2. Compose building blocks (`PowerBlock`, `StorageBlock`) on a `ModelBuilder`.
3. Inspect pre-solve LP scaling (`verify.numerics`).
4. Solve with HiGHS and independently verify the solution (`verify.balance`).

## Run it

```bash
uv run python tutorials/step-01-single-node/run.py
```

## How it works

### 1. Define inputs and provenance

Every technology, storage unit, and demand carries explicit units and an optional `Source` record.
In `run.py`, all inputs use consistent units (`MW`, `MWh`, `EUR`) and synthetic hourly profiles:

```python
src = Source(dataset="step-01-example", note="illustrative tutorial inputs")

wind = TechnologySpec(
    name="wind",
    capex=1_200_000.0,
    opex_fix=25_000.0,
    lifetime=25.0,
    wacc=0.06,
    profile="wind",
    source=src,
)
```

`wendepy` converts `capex`, `opex_fix`, `lifetime`, and `wacc` into annualized capital costs via
`wendepy.econ.annualized_unit_cost` and records every input so you can audit them later with
`inputs(network)`.

### 2. Compose blocks on `ModelBuilder`

```python
builder = ModelBuilder(
    snapshots=snapshots,
    regions=RegionGraph.single_node("system"),
    profiles=profiles,
    units={"power": "MW", "energy": "MWh", "money": "EUR"},
)
builder.add(PowerBlock(technologies=technologies, demands=demands))
builder.add(StorageBlock(storages=storages))

network = builder.build()
```

During `build()`, `ModelBuilder` registers all components, records provenance, builds the
`linopy` model, attaches block constraints (symmetric charge/discharge power and `max_hours=4.0`
for the battery), and stores LP range diagnostics in `network.meta["ranges"]`.

Running all 8,760 hours directly (instead of scaling a single week with `snapshot_weightings`)
keeps hourly battery state-of-charge physics exact while matching annualized capital costs to a
full year of dispatch.

### 3. Solve and verify

```python
results = builder.solve(network)
```

`solve()` checks LP scaling warnings, optimizes with HiGHS, summarizes capacities and annual
energy, and runs `verify.balance.check` independently of the LP constraints. A check passes when
its `residual / tolerance` ratio is `<= 1.0`.

## Try tweaking

- Change `gas` `marginal_cost` (for example from `120.0` to `200.0` or `60.0`) and watch wind,
  solar, and battery capacities shift.
- Set `max_hours=8.0` or `symmetric_power=False` on `StorageSpec`.
- Write a small custom `Block` implementing `add_components` and `add_constraints` and pass it to
  `builder.add(...)` to add a cap or policy constraint without touching library code.
