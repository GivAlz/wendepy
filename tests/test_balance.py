# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for wendepy.verify.balance."""

import math

import numpy as np
import pandas as pd
import pypsa
import pytest

from wendepy import solvers
from wendepy.verify import balance


def _battery_network() -> pypsa.Network:
    snapshots = pd.date_range("2025-01-01", periods=24, freq="h")
    n = pypsa.Network()
    n.set_snapshots(list(snapshots))
    n.add("Bus", "elec", carrier="AC")
    n.add("Bus", "batt", carrier="battery")

    hours = np.arange(24)
    solar_cf = np.maximum(0.0, np.sin((hours - 6) * np.pi / 12))
    load = 10.0 + 4.0 * np.sin((hours - 14) * np.pi / 12)

    n.add(
        "Generator",
        "solar",
        bus="elec",
        p_nom_extendable=True,
        capital_cost=10.0,
        marginal_cost=0.0,
        p_max_pu=pd.Series(solar_cf, index=snapshots),
    )
    n.add(
        "Generator",
        "backup",
        bus="elec",
        p_nom=30.0,
        p_nom_extendable=False,
        capital_cost=2.0,
        marginal_cost=50.0,
    )
    n.add("Load", "demand", bus="elec", p_set=pd.Series(load, index=snapshots))

    # Asymmetric charge/discharge capacities with standing loss.
    n.add(
        "Store",
        "battery_store",
        bus="batt",
        e_nom_extendable=True,
        e_cyclic=True,
        standing_loss=0.005,
        capital_cost=1.0,
    )
    n.add(
        "Link",
        "battery_charge",
        bus0="elec",
        bus1="batt",
        p_nom_extendable=True,
        efficiency=0.95,
        capital_cost=0.5,
    )
    n.add(
        "Link",
        "battery_discharge",
        bus0="batt",
        bus1="elec",
        p_nom_extendable=True,
        efficiency=0.92,
        capital_cost=0.5,
    )
    return n


def test_annual_and_check_pass_on_battery_network() -> None:
    n = _battery_network()
    result = solvers.solve(n, backend="highs")
    assert result.ok

    table = balance.annual(n)
    bus_sums = table["energy"].groupby(level="bus").sum()
    for total in bus_sums:
        assert math.isclose(float(total), 0.0, abs_tol=1e-5)

    assert "charging" in table.index.get_level_values("flow")
    assert "discharge" in table.index.get_level_values("flow")
    assert float(table["loss"].sum()) > 0.0

    worst = balance.check(n)
    assert set(worst) >= {"bus balance", "annual balance", "storage", "limits"}
    assert all(ratio <= 1.0 for ratio in worst.values())

    # True total cost includes non-extendable backup capital cost (30 * 2 = 60).
    assert result.objective is not None
    reported = result.objective + 60.0
    worst_with_cost = balance.check(n, reported_cost=reported)
    assert worst_with_cost["cost"] <= 1.0

    with pytest.raises(RuntimeError, match="cost"):
        balance.check(n, reported_cost=reported + 1.0)


def test_check_detects_dispatch_and_storage_tampering() -> None:
    n = _battery_network()
    assert solvers.solve(n, backend="highs").ok
    n.model.solver_model = None

    tampered = n.copy()
    tampered.generators_t.p.iloc[0, 0] += 0.5
    with pytest.raises(RuntimeError, match="bus balance"):
        balance.check(tampered)

    tampered_store = n.copy()
    tampered_store.stores_t.e.iloc[0, 0] += 0.5
    with pytest.raises(RuntimeError, match="storage"):
        balance.check(tampered_store)


def test_check_and_annual_handle_network_without_stores_or_links() -> None:
    snapshots = pd.date_range("2025-01-01", periods=4, freq="h")
    n = pypsa.Network()
    n.set_snapshots(list(snapshots))
    n.add("Bus", "elec", carrier="AC")
    n.add("Generator", "gen", bus="elec", p_nom=20.0, marginal_cost=10.0)
    n.add("Load", "demand", bus="elec", p_set=10.0)

    assert solvers.solve(n, backend="highs").ok
    table = balance.annual(n)
    assert math.isclose(float(table["energy"].sum()), 0.0, abs_tol=1e-6)
    worst = balance.check(n)
    assert "storage" not in worst
    assert all(ratio <= 1.0 for ratio in worst.values())
