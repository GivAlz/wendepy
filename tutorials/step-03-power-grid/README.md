# Step 3: A Small Power Grid

> **Work in progress:** This tutorial is an early draft and will be expanded and refined in
> upcoming releases.

In [Step 1](../step-01-house-solar/README.md) we modeled a single house (`kW` / `kWh`) buying power
from the grid ([Step 2](../step-02-house-city-data/README.md) will extend that with real city data
and day length). Here we zoom out to a utility-scale power grid (`MW` / `MWh`) that must build and
run *all* of its own supply: wind, solar, a gas backup plant, and a 4-hour battery.

The code structure is identical — the same `ModelBuilder`, `PowerBlock`, and `StorageBlock`, just
at a larger scale and with one more generator (`wind`) plus a dispatchable backup (`gas`) instead
of an unlimited grid connection.

## Run it

```bash
uv run python tutorials/step-03-power-grid/run.py
```

## What's new compared to Step 1

1. **Wind + solar complementarity:** Wind varies over multi-day weather cycles while solar follows
   a daily curve. Together they reduce how much battery and gas backup the system needs.
2. **Pre-solve LP range table (`verify.numerics`):** The script prints the smallest and largest
   nonzero numbers in the optimization problem before solving.
3. **System LCOE (`econ.lcoe`):** Divides total annual system cost by total annual demand to get
   the average cost per MWh.

<details>
<summary>Why check LP numerical ranges?</summary>

Linear programming solvers work with floating-point arithmetic. If the ratio between the largest
and smallest coefficient in the constraint matrix grows very large (for example `1e8` or `1e16`),
solutions can become inaccurate or slow to converge. `verify.numerics` checks those ranges before
solving and warns via `RangeWarning` if they cross safe thresholds.

</details>

<details>
<summary>What is system LCOE?</summary>

LCOE (Levelized Cost of Energy) is `total_annual_cost / total_annual_demand`. It summarizes the
entire mix — wind, solar, gas fuel, backup capacity, and storage — into a single EUR/MWh number.

</details>

## Exercises

1. Change `gas` `marginal_cost` from `120.0` to `200.0` (or `60.0`) and observe how the wind,
   solar, gas, and battery mix shifts.
2. Increase `max_hours` on the battery from `4.0` to `8.0` and check whether the solver uses more
   storage duration.
3. Inspect `results.annual` (returned by `verify.balance.annual(n)`) to verify total generation
   equals total demand plus storage losses.
