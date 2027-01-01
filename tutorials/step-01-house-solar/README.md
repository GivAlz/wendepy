# Step 1: Should I Buy Rooftop Solar? (A House)

> **Work in progress:** This tutorial is an early draft and will be expanded and refined in
> upcoming releases.

> **Question:** My house uses **4,500 kWh/year** and electricity costs **0.32 EUR/kWh**
> (~1,440 EUR/year). Is it worth buying rooftop solar panels — and does a home battery pay off?

New here? [Step 0](../step-00-how-wendepy-thinks/README.md) explains how a model is put together.

This tutorial builds the answer **one piece at a time**. You can run any sub-part on its own or run
them all together for a side-by-side comparison.

## Run each part

```bash
uv run python tutorials/step-01-house-solar/run.py --part baseline
uv run python tutorials/step-01-house-solar/run.py --part solar
uv run python tutorials/step-01-house-solar/run.py --part battery
uv run python tutorials/step-01-house-solar/run.py                # runs all parts + comparison
```

---

## Part 0 — Back-of-the-envelope math

On paper, solar looks like an easy win: divide annual demand (`4,500 kWh`) by annual solar yield
(`~1,100 kWh/kW/year`) and you get `~4 kW` of panels costing `~4,800 EUR`.

The catch is **timing**. Solar makes most of its power around midday in summer, while a house uses
much of its power in the evening and in winter. Without looking at *every hour*, paper math ignores
both wasted midday surplus and the power you still buy from the grid after sunset.

---

## Part 1 — The house as a single node (`--part baseline`)

We model the house as one **node** with two components:

- a `Demand` (`household`) representing hourly electricity demand (4,500 kWh/year total), and
- a `Supply` of fixed size (`grid`) representing the 10 kW utility connection at `0.32 EUR/kWh`.

<details>
<summary>What is a node (bus)?</summary>

A node is a balance point. In every hour of the year, energy flowing *into* the node must equal
energy flowing *out* of it. Here, `grid` electricity in equals `household` demand out.

</details>

<details>
<summary>What is marginal cost vs. fixed capacity?</summary>

- **Marginal cost** is the price per kWh produced (here, the `0.32 EUR/kWh` utility tariff).
- **Fixed capacity** (`p_nom_extendable=False`) means the optimizer cannot resize the main breaker
  — it is already installed at `10 kW` with zero upfront cost in our model.

</details>

In the baseline case, every kWh comes from the grid and the annual bill is `4,500 * 0.32 = 1,440 EUR`.

---

## Part 2 — Adding rooftop solar (`--part solar`)

Next, we add an extendable solar array (self-consumption only — no paid export to the grid yet)
using `Supply`:

```python
Supply(
    name="solar",
    capex=1_200.0,  # EUR/kW upfront
    opex_fix=15.0,  # EUR/kW/year maintenance
    lifetime=25.0,  # years
    wacc=0.05,  # annual discount rate
    p_nom_max=12.0,  # roof limit (kW)
    profile="solar",  # hourly capacity factor (0 to 1)
)
```

<details>
<summary>What are CAPEX, OPEX, WACC, and CRF?</summary>

- **CAPEX** is the one-time installation price (`1,200 EUR/kW`).
- **Fixed OPEX** is the yearly upkeep cost (`15 EUR/kW/year`).
- **WACC** is your annual financing or opportunity cost of money (`5%` here).
- **CRF** (Capital Recovery Factor) spreads CAPEX over the 25-year lifetime as an equivalent annual
  payment, so a one-time investment can be compared directly to an annual electricity bill.
  `wendepy.econ.annualized_unit_cost` handles this formula automatically.

</details>

<details>
<summary>What are capacity factor and curtailment?</summary>

- **Capacity factor** is how much a panel produces in a given hour relative to its rated kW (`0` at
  night, higher around noon, lower in winter or under clouds).
- **Curtailment** is available solar power that exceeds household demand (and cannot be stored), so
  it is unused.

</details>

Run `--part all` and look at the **average August day vs. December day** snapshot: in summer, the
roof generates far more than the house needs at midday (curtailment), while in December the grid
still supplies almost the entire day. That is why the optimizer chooses *fewer* panels than the
naive paper calculation, and why self-consumption is well below 100%.

---

## Part 3 — Adding a home battery & payback (`--part battery`)

Finally, we add a `Storage` to the exact same `ModelBuilder` — no changes to the house or
solar setup.

<details>
<summary>What do the battery parameters mean?</summary>

- `efficiency_charge` / `efficiency_discharge` (`0.95` each): ~`90%` round-trip efficiency.
- `standing_loss` (`0.0005`/h): tiny self-discharge while sitting charged.
- `symmetric_power=True`: charge and discharge share the same inverter rating (kW).
- `max_hours=4.0`: energy capacity cannot exceed 4 hours of inverter power (e.g., 2 kW / 8 kWh).

</details>

The comparison table shows both perspectives:
- **Annualized cost (`annual_EUR`):** the optimizer's objective (annualized CAPEX + OPEX + grid bill).
- **Simple payback (`payback_yr`):** upfront purchase price divided by annual cash bill savings
  (ignoring financing cost, which is how most homeowners compare quotes).

---

## Verification & provenance

Every run automatically records where inputs came from (`inputs(network)`), checks the LP's
numerical scaling (`verify.numerics`), and verifies energy conservation, storage physics, limits,
and cost identity *independently* of the solver (`verify.balance`). A check passes when its ratio
is `<= 1.0`.

---

## Exercises

1. **August vacation week:** In `make_profiles()`, set `load_kw` to `0.1` kW (just the fridge) for
   7 days in August. How much does curtailment rise? Does optimal solar size change?
2. **Summer AC or daytime EV charging:** Add a `1.5 kW` load between 11:00 and 15:00 on weekdays.
   Watch self-consumption and payback improve.
3. **Battery price & tariff sensitivity:** Try `BATTERY_CAPEX_ENERGY = 220.0` or
   `GRID_TARIFF = 0.42`. At what price does the battery become clearly attractive?
4. **The August-only trap:** Slice `snapshots` and `profiles` to August (`"2025-08"`) only and
   rerun. Notice how optimizing one sunny month severely overestimates solar savings.
5. **Model your own house:** Replace the constants at the top of `run.py` with your real annual
   kWh, electricity tariff, roof limit, and installer quote.
