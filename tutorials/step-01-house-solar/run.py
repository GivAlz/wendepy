# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Step 1: should a house buy rooftop solar and a battery?

Run all parts and print the full comparison:
    uv run python tutorials/step-01-house-solar/run.py

Or run a single part:
    uv run python tutorials/step-01-house-solar/run.py --part baseline
    uv run python tutorials/step-01-house-solar/run.py --part solar
    uv run python tutorials/step-01-house-solar/run.py --part battery
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Literal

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
)
from wendepy.blocks import PowerBlock, StorageBlock

Part = Literal["baseline", "solar", "battery"]

# --- Illustrative household parameters (edit these to model your own house) ---
ANNUAL_DEMAND_KWH = 4_500.0
GRID_TARIFF = 0.32  # EUR/kWh
GRID_CONNECTION_KW = 10.0  # kW main breaker limit

SOLAR_CAPEX = 1_200.0  # EUR/kW installed
SOLAR_OPEX_FIX = 15.0  # EUR/kW/year (maintenance, insurance)
SOLAR_LIFETIME = 25.0  # years
SOLAR_MAX_KW = 12.0  # roof space limit

BATTERY_CAPEX_ENERGY = 380.0  # EUR/kWh
BATTERY_OPEX_FIX_ENERGY = 4.0  # EUR/kWh/year
BATTERY_CAPEX_POWER = 150.0  # EUR/kW inverter
BATTERY_OPEX_FIX_POWER = 3.0  # EUR/kW/year
BATTERY_LIFETIME = 15.0  # years
BATTERY_EFF = 0.95  # one-way charge/discharge efficiency
BATTERY_STANDING_LOSS = 0.0005  # fraction lost per hour
BATTERY_MAX_HOURS = 4.0  # max energy-to-power ratio (kWh per kW)

WACC = 0.05  # annual financing / discount rate


def make_profiles(snapshots: pd.DatetimeIndex) -> pd.DataFrame:
    """Create deterministic synthetic 8,760-hour solar and household demand profiles.

    ``solar`` is a unitless capacity factor in ``[0, 1]`` (~1,050-1,150 kWh/kW/year).
    ``load`` is already in kW and sums to ``ANNUAL_DEMAND_KWH`` over the year.
    """
    hours = np.arange(len(snapshots), dtype=float)
    day = hours / 24.0
    hour_of_day = hours % 24.0

    # Seasonal wave: +1 near summer solstice (~day 172), -1 near winter solstice.
    summer = np.cos(2.0 * np.pi * (day - 172.0) / 365.0)
    daylight = 12.0 + 4.0 * summer
    sun_angle = np.cos(np.pi * (hour_of_day - 12.5) / daylight)
    clear_sky = np.clip(sun_angle, 0.0, None) ** 1.5 * (0.58 + 0.30 * summer)

    # Deterministic daily cloudiness.
    rng = np.random.default_rng(42)
    daily_clouds = rng.uniform(0.35, 1.0, size=int(np.ceil(len(snapshots) / 24)))
    clouds = np.repeat(daily_clouds, 24)[: len(snapshots)]
    solar = clear_sky * clouds
    solar = np.where(solar < 1e-4, 0.0, solar)

    # Household load: low overnight, morning bump, evening cooking/lights peak,
    # modest winter lighting/heating bump, and mild summer afternoon AC bump.
    base = 0.25
    morning = 0.35 * np.exp(-0.5 * ((hour_of_day - 7.5) / 1.5) ** 2)
    evening = 0.70 * np.exp(-0.5 * ((hour_of_day - 19.5) / 2.2) ** 2)
    ac_bump = 0.22 * np.clip(summer, 0.0, None) * np.exp(-0.5 * ((hour_of_day - 15.0) / 3.0) ** 2)
    seasonal = 1.0 - 0.12 * summer
    raw_load = (base + morning + evening) * seasonal + ac_bump
    load_kw = raw_load * (ANNUAL_DEMAND_KWH / float(raw_load.sum()))

    return pd.DataFrame(
        {
            "solar": np.round(np.clip(solar, 0.0, 1.0), 6),
            "load": np.round(load_kw, 6),
        },
        index=snapshots,
    )


def back_of_the_envelope(profiles: pd.DataFrame) -> dict[str, float]:
    """Compute naive paper-only solar sizing assuming annual supply cancels annual demand."""
    solar_yield = float(profiles["solar"].sum())
    naive_kw = ANNUAL_DEMAND_KWH / solar_yield
    annual_solar_cost = econ.annual_cost(
        capacity=naive_kw,
        capex=SOLAR_CAPEX,
        opex_fix=SOLAR_OPEX_FIX,
        wacc=WACC,
        lifetime=SOLAR_LIFETIME,
    )
    baseline_bill = ANNUAL_DEMAND_KWH * GRID_TARIFF
    upfront_capex = naive_kw * SOLAR_CAPEX
    annual_cash_savings = baseline_bill - naive_kw * SOLAR_OPEX_FIX
    return {
        "solar_yield_kwh_per_kw": solar_yield,
        "naive_kw": naive_kw,
        "upfront_capex": upfront_capex,
        "naive_annual_cost": annual_solar_cost,
        "naive_savings": baseline_bill - annual_solar_cost,
        "naive_payback_yr": upfront_capex / annual_cash_savings,
    }


def run_part(part: Part, profiles: pd.DataFrame | None = None) -> Results:
    """Build, solve, and verify one part of the step-01 house tutorial."""
    snapshots = pd.date_range("2025-01-01", periods=econ.HOURS_PER_YEAR, freq="h")
    if profiles is None:
        profiles = make_profiles(snapshots)

    src = Source(dataset="step-01-house", note="illustrative household inputs")
    technologies = [
        TechnologySpec(
            name="grid",
            p_nom=GRID_CONNECTION_KW,
            p_nom_extendable=False,
            capex=0.0,
            opex_fix=0.0,
            marginal_cost=GRID_TARIFF,
            source=src,
        )
    ]
    if part in ("solar", "battery"):
        technologies.append(
            TechnologySpec(
                name="solar",
                capex=SOLAR_CAPEX,
                opex_fix=SOLAR_OPEX_FIX,
                lifetime=SOLAR_LIFETIME,
                wacc=WACC,
                p_nom_max=SOLAR_MAX_KW,
                profile="solar",
                source=src,
            )
        )

    builder = ModelBuilder(
        snapshots=snapshots,
        regions=RegionGraph.single_node("house"),
        profiles=profiles,
        units={"power": "kW", "energy": "kWh", "money": "EUR"},
    )
    builder.add(
        PowerBlock(
            technologies=technologies,
            demands=[DemandSpec(name="household", value=1.0, profile="load", source=src)],
        )
    )
    if part == "battery":
        builder.add(
            StorageBlock(
                storages=[
                    StorageSpec(
                        name="battery",
                        capex_energy=BATTERY_CAPEX_ENERGY,
                        opex_fix_energy=BATTERY_OPEX_FIX_ENERGY,
                        capex_power=BATTERY_CAPEX_POWER,
                        opex_fix_power=BATTERY_OPEX_FIX_POWER,
                        lifetime=BATTERY_LIFETIME,
                        wacc=WACC,
                        efficiency_charge=BATTERY_EFF,
                        efficiency_discharge=BATTERY_EFF,
                        standing_loss=BATTERY_STANDING_LOSS,
                        symmetric_power=True,
                        max_hours=BATTERY_MAX_HOURS,
                        source=src,
                    )
                ]
            )
        )

    network = builder.build()
    return builder.solve(network)


def summarize(
    name: str, res: Results, baseline_cost: float, profiles: pd.DataFrame
) -> dict[str, float]:
    """Compute annual energy, cost, self-consumption, and simple payback metrics."""
    n = res.network
    grid_kwh = float(n.generators_t.p["grid"].sum())
    has_solar = "solar" in n.generators.index
    solar_kw = float(n.generators.loc["solar", "p_nom_opt"]) if has_solar else 0.0
    solar_gen_kwh = float(n.generators_t.p["solar"].sum()) if has_solar else 0.0
    solar_avail_kwh = solar_kw * float(profiles["solar"].sum())
    curtailed_kwh = max(0.0, solar_avail_kwh - solar_gen_kwh)
    self_use_pct = 100.0 * solar_gen_kwh / solar_avail_kwh if solar_avail_kwh > 0 else 0.0

    batt_kwh = float(n.stores.loc["battery", "e_nom_opt"]) if "battery" in n.stores.index else 0.0
    batt_kw = (
        float(n.links.loc["battery_charge", "p_nom_opt"])  # inverter rating, on the house side
        if "battery_charge" in n.links.index
        else 0.0
    )

    upfront = (
        solar_kw * SOLAR_CAPEX + batt_kwh * BATTERY_CAPEX_ENERGY + batt_kw * BATTERY_CAPEX_POWER
    )
    annual_opex_fix = (
        solar_kw * SOLAR_OPEX_FIX
        + batt_kwh * BATTERY_OPEX_FIX_ENERGY
        + batt_kw * BATTERY_OPEX_FIX_POWER
    )
    annual_cash_bill = grid_kwh * GRID_TARIFF + annual_opex_fix
    annual_cash_savings = baseline_cost - annual_cash_bill
    payback = upfront / annual_cash_savings if annual_cash_savings > 0 and upfront > 0 else 0.0

    return {
        "part": 0.0 if name == "baseline" else (1.0 if name == "solar" else 2.0),
        "solar_kw": solar_kw,
        "batt_kwh": batt_kwh,
        "grid_kwh": grid_kwh,
        "curtailed_kwh": curtailed_kwh,
        "self_use_pct": self_use_pct,
        "annual_cost": res.cost,
        "upfront_eur": upfront,
        "annual_savings": annual_cash_savings,
        "payback_yr": payback,
    }


def inspect_seasons(res: Results) -> None:
    """Print an average August day vs. an average December day to show seasonal mismatch."""
    n = res.network
    print("\n=== Seasonal average day: August vs. December (kWh/day) ===")
    for label, month in (("August (summer)", "2025-08"), ("December (winter)", "2025-12")):
        days = len(n.loads_t.p_set.loc[month]) / 24.0
        demand = float(n.loads_t.p_set.loc[month, "household"].sum()) / days
        grid = float(n.generators_t.p.loc[month, "grid"].sum()) / days
        has_solar = "solar" in n.generators.index
        solar_used = float(n.generators_t.p.loc[month, "solar"].sum()) / days if has_solar else 0.0
        solar_kw = float(n.generators.loc["solar", "p_nom_opt"]) if has_solar else 0.0
        solar_avail = (
            float(n.generators_t.p_max_pu.loc[month, "solar"].sum()) * solar_kw / days
            if has_solar
            else 0.0
        )
        curtailed = max(0.0, solar_avail - solar_used)
        print(
            f"  {label:<18s}  demand={demand:5.1f}  grid={grid:5.1f}  "
            f"solar_used={solar_used:5.1f}  curtailed={curtailed:5.1f}"
        )


def main(argv: Sequence[str] | None = None) -> dict[str, Results]:
    """Run requested step-01 part(s) and print a readable analysis."""
    parser = argparse.ArgumentParser(description="Step 1: house solar and battery tutorial")
    parser.add_argument(
        "--part",
        choices=("baseline", "solar", "battery", "all"),
        default="all",
        help="Which part of the tutorial to run (default: all).",
    )
    args = parser.parse_args(argv)

    snapshots = pd.date_range("2025-01-01", periods=econ.HOURS_PER_YEAR, freq="h")
    profiles = make_profiles(snapshots)

    paper = back_of_the_envelope(profiles)
    print("=== Part 0: Back-of-the-envelope estimate (annual totals only) ===")
    print(f"  Solar annual yield:     {paper['solar_yield_kwh_per_kw']:,.0f} kWh/kW/year")
    print(f"  Naive panels needed:    {paper['naive_kw']:.2f} kW")
    print(f"  Naive upfront cost:     {paper['upfront_capex']:,.0f} EUR")
    print(f"  Naive annual cost:      {paper['naive_annual_cost']:,.0f} EUR/year")
    print(f"  Naive payback:          {paper['naive_payback_yr']:.1f} years")

    parts: list[Part] = ["baseline", "solar", "battery"] if args.part == "all" else [args.part]
    results: dict[str, Results] = {}
    for part in parts:
        results[part] = run_part(part, profiles)

    baseline_cost = (
        results["baseline"].cost if "baseline" in results else ANNUAL_DEMAND_KWH * GRID_TARIFF
    )

    print("\n=== Hourly full-year optimization results ===")
    rows = []
    for name in parts:
        s = summarize(name, results[name], baseline_cost, profiles)
        rows.append(
            {
                "case": name,
                "solar_kW": round(s["solar_kw"], 2),
                "batt_kWh": round(s["batt_kwh"], 2),
                "grid_kWh": round(s["grid_kwh"], 0),
                "curt_kWh": round(s["curtailed_kwh"], 0),
                "self_use_%": round(s["self_use_pct"], 1),
                "annual_EUR": round(s["annual_cost"], 0),
                "upfront_EUR": round(s["upfront_eur"], 0),
                "savings_EUR/yr": round(s["annual_savings"], 0),
                "payback_yr": round(s["payback_yr"], 1),
            }
        )
    print(pd.DataFrame(rows).set_index("case").to_string())

    final_name = parts[-1]
    if final_name in ("solar", "battery"):
        inspect_seasons(results[final_name])

    print(f"\n=== Independent checks ({final_name}, <= 1.0 passes) ===")
    for check_name, ratio in results[final_name].checks.items():
        print(f"  {check_name}: {ratio:.3e}")

    print(f"\nProvenance rows recorded: {len(inputs(results[final_name].network))}")
    matrix = results[final_name].network.meta["ranges"]["matrix"]
    print(f"LP matrix ratio: {matrix['max'] / matrix['min']:.2f}")
    return results


if __name__ == "__main__":
    main()
