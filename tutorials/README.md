# `wendepy` Tutorials

> **Work in progress:** These tutorials are early drafts and will be expanded and refined in
> upcoming releases.

Welcome! These tutorials walk you through energy modeling from first principles using `wendepy`.
Each step is a small, runnable Python script paired with a short walkthrough and exercises.

## Setup

You need [uv](https://docs.astral.sh/uv/), a tool that installs Python and Python packages. It reads
the exact package versions this project uses and puts them in a `.venv` folder inside the
repository, so your other Python projects are not affected. You do not need to install Python first:
if the right version is missing, uv downloads it.

[Install uv](https://docs.astral.sh/uv/getting-started/installation/) by following the instructions
for your system. The commands below are the same on Linux, macOS and Windows. Our automatic tests
run on Linux only, so please open an issue if something fails on your system.

Install dependencies once from the repository root:

```bash
uv sync
```

Verify everything works by running the first tutorial:

```bash
uv run python tutorials/step-01-house-solar/run.py
```

No external data downloads are required — every tutorial generates deterministic synthetic weather
and demand profiles in memory and solves locally with HiGHS in a few seconds.

## Core Concepts

Before opening Step 1, here is the mental model behind every model in `wendepy`:

- **Node (bus):** A place where energy flowing *in* must equal energy flowing *out* in every single
  hour. In Step 1, a node is one house. In later steps, nodes can be cities, regions, or countries
  connected by power lines.
- **Demand (load):** Electricity (or heat, hydrogen, etc.) that must be supplied every hour.
- **Supply (generator):** Anything that puts energy into a node — a solar panel, a wind turbine,
  a gas plant, or a connection to the utility grid.
- **Storage:** Something that absorbs surplus energy now and releases it later (with small losses
  along the way).
- **Optimizer:** A solver that picks both *how big* to build each asset and *how to operate* it
  hour by hour to minimize total annual cost while keeping every node balanced.
- **Block:** A modular piece you plug into a `ModelBuilder` (`PowerBlock`, `StorageBlock`, or a
  custom `Block` you write yourself). You compose the pieces you need without editing library code.

<details>
<summary>Quick glossary of energy-modeling terms</summary>

- **CAPEX (Capital Expenditure):** One-time upfront cost to buy and install equipment (e.g., EUR/kW
  of solar panels or EUR/kWh of battery storage).
- **OPEX (Operational Expenditure):** Ongoing costs. *Fixed OPEX* is paid every year regardless of
  usage (maintenance, insurance). *Variable / marginal cost* is paid per unit of energy produced
  (fuel, grid tariff).
- **WACC & CRF:** *WACC* (Weighted Average Cost of Capital) is the discount rate or financing cost
  per year. *CRF* (Capital Recovery Factor) converts a one-time CAPEX over a technology's lifetime
  into an equivalent annual payment so upfront and hourly costs can be compared fairly.
- **Capacity factor:** Actual output in an hour divided by rated capacity (between `0` and `1`).
  For solar, it is `0` at night and peaks below `1` on sunny afternoons.
- **Curtailment:** Available renewable energy that cannot be used or stored and is therefore wasted.
- **LCOE (Levelized Cost of Energy):** Total annual system cost divided by total annual energy
  supplied — the average cost per kWh or MWh.
- **LP (Linear Program):** The mathematical optimization problem built by `linopy` and solved by
  HiGHS. All costs and constraints are linear equations or inequalities.

</details>

## Tutorial Map

Start with Step 1, then branch to the topic you want next:

```mermaid
flowchart TD
    intro["Setup & Core Concepts (this page)"]
    s1["step-01: House Basics — Solar & Battery"]
    s2["step-02: A Small Power Grid (Wind, Solar, Gas, Battery)"]
    s3["step-03: Your City, Day Length & Real Solar Data (to be completed)"]

    intro --> s1
    s1 --> s2
    s1 --> s3

    style s3 fill:#f3f4f6,stroke:#9ca3af,stroke-dasharray: 5 5,color:#6b7280
```

### Tutorials

- [step-01: House Basics — Solar & Battery](step-01-house-solar/README.md) — evaluate rooftop solar
  and a home battery hour by hour, compare rough paper math vs. real dispatch, and compute payback.
- [step-02: A Small Power Grid](step-02-power-grid/README.md) — scale up from a house (kW) to a
  grid (MW) with wind, solar, gas backup, and battery storage.
- [step-03: Your City, Day Length, and Real Solar Data](step-03-house-city-data/README.md) —
  *to be completed* (introduction only for now).
