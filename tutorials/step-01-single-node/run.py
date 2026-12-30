# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Step 1: build, inspect, solve, and verify a single-node electricity system.

Run from the repository root:
    uv run python tutorials/step-01-single-node/run.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wendepy import (
    DemandSpec,
    ModelBuilder,
    RegionGraph,
    Results,
    Source,
    StorageSpec,
    TechnologySpec,
    econ,
    inputs,
    verify,
)
from wendepy.blocks import PowerBlock, StorageBlock


def make_profiles(snapshots: pd.DatetimeIndex) -> pd.DataFrame:
    """Create a deterministic synthetic year of solar, wind, and load profiles.

    Values are illustrative only and rounded to avoid floating-point noise near zero.
    """
    hours = np.arange(len(snapshots), dtype=float)
    hour_of_day = hours % 24.0

    solar = np.maximum(0.0, np.sin((hour_of_day - 6.0) * np.pi / 12.0)) ** 1.3
    wind = (
        0.42 + 0.25 * np.cos(2.0 * np.pi * hours / 72.0) + 0.10 * np.sin(2.0 * np.pi * hours / 29.0)
    )
    load = 0.85 + 0.18 * np.sin((hour_of_day - 8.0) * np.pi / 12.0)

    return pd.DataFrame(
        {
            "solar": np.round(np.clip(solar, 0.0, 1.0), 6),
            "wind": np.round(np.clip(wind, 0.05, 0.95), 6),
            "load": np.round(load, 6),
        },
        index=snapshots,
    )


def build_and_solve() -> Results:
    """Assemble, solve, and independently verify the step-01 single-node model."""
    snapshots = pd.date_range("2025-01-01", periods=econ.HOURS_PER_YEAR, freq="h")
    profiles = make_profiles(snapshots)
    src = Source(dataset="step-01-example", note="illustrative tutorial inputs")

    technologies = [
        TechnologySpec(
            name="wind",
            capex=1_200_000.0,
            opex_fix=25_000.0,
            lifetime=25.0,
            wacc=0.06,
            profile="wind",
            source=src,
        ),
        TechnologySpec(
            name="solar",
            capex=650_000.0,
            opex_fix=12_000.0,
            lifetime=25.0,
            wacc=0.06,
            profile="solar",
            source=src,
        ),
        TechnologySpec(
            name="gas",
            capex=700_000.0,
            opex_fix=15_000.0,
            marginal_cost=120.0,
            lifetime=30.0,
            wacc=0.06,
            source=src,
        ),
    ]
    demands = [DemandSpec(name="electricity", value=100.0, profile="load", source=src)]
    storages = [
        StorageSpec(
            name="battery",
            capex_energy=180_000.0,
            opex_fix_energy=2_000.0,
            capex_power=150_000.0,
            opex_fix_power=4_000.0,
            lifetime=15.0,
            wacc=0.06,
            efficiency_charge=0.95,
            efficiency_discharge=0.95,
            standing_loss=0.001,
            symmetric_power=True,
            max_hours=4.0,
            source=src,
        )
    ]

    builder = ModelBuilder(
        snapshots=snapshots,
        regions=RegionGraph.single_node("system"),
        profiles=profiles,
        units={"power": "MW", "energy": "MWh", "money": "EUR"},
    )
    builder.add(PowerBlock(technologies=technologies, demands=demands))
    builder.add(StorageBlock(storages=storages))

    network = builder.build()
    return builder.solve(network)


def main() -> Results:
    """Run step-01 and print provenance, LP ranges, results, and verification ratios."""
    results = build_and_solve()
    n = results.network

    print("=== Input provenance (first 6 rows) ===")
    print(inputs(n).head(6).to_string(index=False))

    print("\n=== Pre-solve LP numerical ranges ===")
    print(verify.numerics.table(n.meta["ranges"])[["min", "max", "ratio"]].to_string())

    print("\n=== Optimal capacities (MW or MWh) and annual energy (MWh) ===")
    print(results.components[["capacity", "energy"]].round(2).to_string())

    total_demand = float((n.snapshot_weightings["generators"] @ n.loads_t.p_set).sum())
    print(f"\nTotal annual cost: {results.cost:,.0f} EUR")
    print(f"System LCOE:       {econ.lcoe(results.cost, total_demand):.2f} EUR/MWh")

    print("\n=== Independent balance check (max residual / tolerance, <= 1.0 passes) ===")
    for name, ratio in results.checks.items():
        print(f"  {name}: {ratio:.3e}")

    return results


if __name__ == "__main__":
    main()
