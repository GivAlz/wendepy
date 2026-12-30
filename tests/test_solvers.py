# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for wendepy.solvers."""

import math
from typing import Any

import pandas as pd
import pypsa
import pytest

from wendepy import solvers


def _simple_network() -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(list(pd.date_range("2025-01-01", periods=3, freq="h")))
    n.add("Bus", "elec")
    n.add("Generator", "gen", bus="elec", p_nom=20.0, marginal_cost=15.0)
    n.add("Load", "demand", bus="elec", p_set=10.0)
    return n


def test_highs_registered_and_unknown_raises() -> None:
    assert "highs" in solvers.available_solvers()
    solver = solvers.get_solver("highs")
    assert isinstance(solver, solvers.HiGHSSolver)
    assert isinstance(solver, solvers.Solver)

    with pytest.raises(KeyError, match="no_such_solver"):
        solvers.get_solver("no_such_solver")


def test_highs_solves_with_and_without_precreated_model() -> None:
    n1 = _simple_network()
    r1 = solvers.solve(n1, backend="highs")
    assert r1.ok
    assert r1.solver_name == "highs"
    assert r1.objective is not None
    assert math.isclose(r1.objective, 450.0, rel_tol=1e-9)

    n2 = _simple_network()
    n2.optimize.create_model()
    r2 = solvers.solve(n2, backend="highs")
    assert r2.ok
    assert r2.objective is not None
    assert math.isclose(r2.objective, 450.0, rel_tol=1e-9)


def test_custom_solver_instance_and_registration() -> None:
    class DummySolver:
        name = "dummy"

        def solve(self, network: pypsa.Network, **options: Any) -> solvers.SolveResult:
            return solvers.SolveResult(
                status="ok",
                termination_condition="optimal",
                objective=123.0,
                solver_name=self.name,
                metadata=dict(options),
            )

    n = _simple_network()
    direct = solvers.solve(n, backend=DummySolver(), custom_flag=True)
    assert direct.ok
    assert direct.objective == 123.0
    assert direct.metadata == {"custom_flag": True}

    solvers.register_solver("dummy_test", DummySolver)
    try:
        assert "dummy_test" in solvers.available_solvers()
        via_registry = solvers.solve(n, backend="dummy_test")
        assert via_registry.ok
        assert via_registry.solver_name == "dummy"
    finally:
        solvers.base._REGISTRY.pop("dummy_test", None)
