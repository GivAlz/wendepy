# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for wendepy.builder and starter blocks."""

import math

import linopy
import numpy as np
import pandas as pd
import pytest

from wendepy import (
    Block,
    DemandSpec,
    ModelBuilder,
    RegionGraph,
    Source,
    StorageSpec,
    TechnologySpec,
    inputs,
)
from wendepy.blocks import PowerBlock, StorageBlock


def _profiles(snapshots: pd.DatetimeIndex) -> pd.DataFrame:
    hours = np.arange(len(snapshots))
    solar = np.round(np.maximum(0.0, np.sin((hours - 6) * np.pi / 12)), 6)
    load = 1.0 + 0.3 * np.sin((hours - 14) * np.pi / 12)
    return pd.DataFrame(
        {
            "solar": solar,
            "north:solar": np.clip(solar * 0.8, 0.0, 1.0),
            "south:solar": np.clip(solar * 1.1, 0.0, 1.0),
            "load": load,
        },
        index=snapshots,
    )


def test_single_node_build_provenance_solve_and_storage_constraints() -> None:
    snapshots = pd.date_range("2025-01-01", periods=24, freq="h")
    src = Source(dataset="synthetic", ref="unit-test")
    builder = ModelBuilder(snapshots=snapshots, profiles=_profiles(snapshots))
    builder.add(
        PowerBlock(
            technologies=[
                TechnologySpec(
                    name="solar",
                    capex=100.0,
                    opex_fix=2.0,
                    lifetime=20.0,
                    wacc=0.0,
                    profile="solar",
                    source=src,
                ),
                TechnologySpec(
                    name="gas",
                    p_nom=25.0,
                    p_nom_extendable=False,
                    capex=20.0,
                    lifetime=20.0,
                    wacc=0.0,
                    marginal_cost=60.0,
                    source=src,
                ),
            ],
            demands=[DemandSpec(name="demand", value=10.0, profile="load", source=src)],
        )
    )
    builder.add(
        StorageBlock(
            storages=[
                StorageSpec(
                    name="battery",
                    capex_energy=10.0,
                    capex_power=5.0,
                    lifetime=10.0,
                    wacc=0.0,
                    efficiency_charge=0.95,
                    efficiency_discharge=0.92,
                    standing_loss=0.002,
                    symmetric_power=True,
                    max_hours=4.0,
                    source=src,
                )
            ]
        )
    )

    n = builder.build()
    prov = inputs(n)
    assert not prov.empty
    assert set(prov["dataset"]) == {"synthetic"}
    assert "ranges" in n.meta

    res = builder.solve(n)
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())
    assert "cost" in res.checks
    # Fixed gas capital cost = 25 * (20 / 20) = 25.0 is included in total cost.
    assert res.solve.objective is not None
    assert math.isclose(res.cost, res.solve.objective + 25.0, rel_tol=1e-9)

    p_charge = float(n.links.loc["battery_charge", "p_nom_opt"])
    p_discharge = float(n.links.loc["battery_discharge", "p_nom_opt"])
    e_store = float(n.stores.loc["battery", "e_nom_opt"])
    assert math.isclose(p_charge, p_discharge, rel_tol=1e-6, abs_tol=1e-6)
    assert e_store <= 4.0 * p_discharge + 1e-6


def test_multi_region_splits_weights_and_uses_regional_profiles() -> None:
    snapshots = pd.date_range("2025-01-01", periods=24, freq="h")
    profiles = _profiles(snapshots)
    regions = RegionGraph(nodes=("north", "south"), weights={"north": 0.6, "south": 0.4})
    builder = ModelBuilder(snapshots=snapshots, regions=regions, profiles=profiles)
    builder.add(
        PowerBlock(
            technologies=[
                TechnologySpec(name="solar", capex=100.0, lifetime=20.0, wacc=0.0, profile="solar"),
                TechnologySpec(name="gas", p_nom=30.0, p_nom_extendable=False, marginal_cost=50.0),
            ],
            demands=[DemandSpec(name="demand", value=10.0, profile="load")],
        )
    )
    n = builder.build()
    assert set(n.buses.index) == {"north:electricity", "south:electricity"}
    load0 = float(profiles["load"].iloc[0])
    assert math.isclose(float(n.loads_t.p_set["north:demand"].iloc[0]), 6.0 * load0)
    assert math.isclose(float(n.loads_t.p_set["south:demand"].iloc[0]), 4.0 * load0)
    # Regional solar profiles override the unprefixed fallback.
    assert float(n.generators_t.p_max_pu["south:solar"].max()) > float(
        n.generators_t.p_max_pu["north:solar"].max()
    )

    res = builder.solve(n)
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())


def test_custom_block_adds_constraint_without_editing_core() -> None:
    class GenerationCapBlock:
        def __init__(self, generator: str, max_energy: float) -> None:
            self.generator = generator
            self.max_energy = max_energy

        def add_components(self, builder: ModelBuilder) -> None:
            pass

        def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
            gen_p = model.variables["Generator-p"].loc[:, self.generator]
            model.add_constraints(gen_p.sum() <= self.max_energy, name=f"cap-{self.generator}")

    block = GenerationCapBlock("gas", max_energy=80.0)
    assert isinstance(block, Block)

    snapshots = pd.date_range("2025-01-01", periods=24, freq="h")
    builder = ModelBuilder(snapshots=snapshots, profiles=_profiles(snapshots))
    builder.add(
        PowerBlock(
            technologies=[
                TechnologySpec(name="solar", capex=200.0, lifetime=20.0, wacc=0.0, profile="solar"),
                TechnologySpec(name="gas", p_nom=25.0, p_nom_extendable=False, marginal_cost=10.0),
            ],
            demands=[DemandSpec(name="demand", value=10.0, profile="load")],
        )
    )
    builder.add(
        StorageBlock(
            storages=[StorageSpec(name="battery", capex_energy=5.0, capex_power=2.0, lifetime=10.0)]
        )
    )
    builder.add(block)

    n = builder.build()
    res = builder.solve(n)
    assert res.solve.ok
    assert all(ratio <= 1.0 for ratio in res.checks.values())
    gas_energy = res.components.loc[("Generator", "gas"), "energy"]
    assert isinstance(gas_energy, float)
    assert gas_energy <= 80.0 + 1e-5


def test_builder_error_guards() -> None:
    snapshots = pd.date_range("2025-01-01", periods=2, freq="h")
    builder = ModelBuilder(snapshots=snapshots)
    with pytest.raises(RuntimeError, match="build\\(\\)"):
        _ = builder.network
    with pytest.raises(ValueError, match="non-empty"):
        ModelBuilder(snapshots=[])
