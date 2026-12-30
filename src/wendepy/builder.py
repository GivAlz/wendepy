# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Composable model assembly protocol, builder, provenance table, and result container."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import linopy
import pandas as pd
import pypsa

from wendepy import solvers, verify
from wendepy.solvers.base import Solver, SolveResult
from wendepy.specs import RegionGraph, Source

__all__ = [
    "Block",
    "ModelBuilder",
    "Results",
    "inputs",
]


@runtime_checkable
class Block(Protocol):
    """Protocol implemented by built-in blocks and user-defined model extensions."""

    def add_components(self, builder: ModelBuilder) -> None:
        """Register buses, generators, links, stores, loads, and provenance records."""
        ...

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        """Attach custom linopy constraints owned by this block."""
        ...


@dataclass(frozen=True)
class Results:
    """Solved network paired with solver summary, cost, component table, and checks."""

    network: pypsa.Network
    solve: SolveResult
    cost: float
    components: pd.DataFrame
    annual: pd.DataFrame
    checks: dict[str, float]


def inputs(network: pypsa.Network) -> pd.DataFrame:
    """Return the recorded input provenance table stored in ``network.meta['inputs']``."""
    columns = ["component", "parameter", "value", "dataset", "ref", "note"]
    records = network.meta.get("inputs", [])
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(records, columns=columns)


def _fixed_capital_cost(network: pypsa.Network) -> float:
    total = 0.0
    for static, nom in (
        (network.generators, "p_nom"),
        (network.links, "p_nom"),
        (network.stores, "e_nom"),
    ):
        if not static.empty:
            fixed = ~static[f"{nom}_extendable"]
            total += float((static.capital_cost * static[nom])[fixed].sum())
    return total


def _summarize_components(network: pypsa.Network) -> pd.DataFrame:
    hours = network.snapshot_weightings["generators"]
    rows: list[dict[str, Any]] = []
    specs = (
        ("Generator", network.generators, network.generators_t.p, "bus", "p_nom"),
        ("Link", network.links, network.links_t.p0, "bus0", "p_nom"),
        ("Store", network.stores, network.stores_t.p, "bus", "e_nom"),
    )
    for kind, static, dispatch, bus_col, nom in specs:
        if static.empty:
            continue
        aligned = dispatch.reindex(index=network.snapshots, columns=static.index)
        energy = hours @ aligned
        for name in static.index:
            rows.append(
                {
                    "kind": kind,
                    "name": name,
                    "bus": static.loc[name, bus_col],
                    "capacity": float(static.loc[name, f"{nom}_opt"]),
                    "extendable": bool(static.loc[name, f"{nom}_extendable"]),
                    "capital_cost": float(static.loc[name, "capital_cost"]),
                    "energy": float(energy.loc[name]),
                }
            )
    columns = ["kind", "name", "bus", "capacity", "extendable", "capital_cost", "energy"]
    if not rows:
        return pd.DataFrame(columns=columns).set_index(["kind", "name"])
    return pd.DataFrame(rows, columns=columns).set_index(["kind", "name"])


class ModelBuilder:
    """Assemble, inspect, solve, and verify a ``pypsa.Network`` from composable ``Block``s."""

    def __init__(
        self,
        *,
        snapshots: Sequence[Any] | pd.Index[Any],
        regions: RegionGraph | None = None,
        profiles: pd.DataFrame | None = None,
        snapshot_weightings: float | Sequence[float] | pd.Series[Any] | None = None,
        units: Mapping[str, str] | None = None,
    ) -> None:
        index = pd.Index(snapshots)
        if index.empty:
            raise ValueError("snapshots must be non-empty")
        self.snapshots: pd.Index[Any] = index
        self.regions: RegionGraph = regions if regions is not None else RegionGraph.single_node()
        self.profiles: pd.DataFrame | None = profiles
        self.snapshot_weightings = snapshot_weightings
        self.units: dict[str, str] = {
            "power": "MW",
            "energy": "MWh",
            "money": "currency",
            **(dict(units) if units is not None else {}),
        }
        self.blocks: list[Block] = []
        self._network: pypsa.Network | None = None
        self._provenance: list[dict[str, Any]] = []

    @property
    def network(self) -> pypsa.Network:
        """Return the active ``pypsa.Network`` while ``build()`` is executing."""
        if self._network is None:
            raise RuntimeError("network is only available while build() is executing")
        return self._network

    def add(self, block: Block) -> ModelBuilder:
        """Append a ``Block`` to the builder and return ``self`` for chaining."""
        self.blocks.append(block)
        return self

    def bus_name(self, region: str, carrier: str) -> str:
        """Return the canonical bus name for ``(region, carrier)``."""
        return f"{self.regions.prefix(region)}{carrier}"

    def component_name(self, region: str, name: str) -> str:
        """Return the canonical component name for ``(region, name)``."""
        return f"{self.regions.prefix(region)}{name}"

    def ensure_bus(self, region: str, carrier: str, *, unit: str | None = None) -> str:
        """Ensure carrier and bus exist in the active network and return the bus name."""
        n = self.network
        if carrier not in n.carriers.index:
            n.add("Carrier", carrier)
        name = self.bus_name(region, carrier)
        if name not in n.buses.index:
            n.add("Bus", name, carrier=carrier, unit=unit or self.units["power"])
        return name

    def profile(self, region: str, key: str) -> pd.Series[Any]:
        """Look up a time-series profile for ``region`` (checking ``region:key`` then ``key``)."""
        if self.profiles is None:
            raise ValueError(
                f"profile {key!r} requested for region {region!r}, but no profiles set"
            )
        regional_key = f"{region}:{key}"
        if regional_key in self.profiles.columns:
            series = self.profiles[regional_key]
        elif key in self.profiles.columns:
            series = self.profiles[key]
        else:
            raise KeyError(
                f"Profile not found: tried {regional_key!r} and {key!r}; "
                f"available: {list(self.profiles.columns)}"
            )
        aligned = series.reindex(self.snapshots)
        if aligned.isna().any():
            raise ValueError(f"Profile {key!r} for region {region!r} has missing snapshot values")
        return aligned

    def record(
        self,
        component: str,
        parameter: str,
        value: Any,
        source: Source | None = None,
    ) -> None:
        """Record a provenance entry for an input parameter entering the model."""
        self._provenance.append(
            {
                "component": component,
                "parameter": parameter,
                "value": value,
                "dataset": source.dataset if source is not None else "",
                "ref": source.ref if source is not None else "",
                "note": source.note if source is not None else "",
            }
        )

    def build(self) -> pypsa.Network:
        """Build the ``pypsa.Network``, attach block constraints, and record LP ranges."""
        n = pypsa.Network()
        n.set_snapshots(list(self.snapshots))
        if self.snapshot_weightings is not None:
            weights = n.snapshot_weightings.astype(float)
            weights.loc[:, :] = self.snapshot_weightings
            n.snapshot_weightings = weights
        n.meta["units"] = dict(self.units)
        n.meta["regions"] = list(self.regions.nodes)

        self._network = n
        self._provenance = []
        try:
            for block in self.blocks:
                block.add_components(self)
            n.meta["inputs"] = list(self._provenance)
            n.optimize.create_model(include_objective_constant=False)
            for block in self.blocks:
                block.add_constraints(self, n.model)
            n.meta["ranges"] = verify.numerics.ranges(n.model)
        finally:
            self._network = None
        return n

    def solve(
        self,
        network: pypsa.Network,
        *,
        backend: str | Solver = "highs",
        warn_ranges: bool = True,
        check_balance: bool = True,
        **options: Any,
    ) -> Results:
        """Warn on ill-scaled LPs, solve ``network``, and independently verify the solution."""
        if warn_ranges and "ranges" in network.meta:
            verify.numerics.warn(network.meta["ranges"])
        solve_result = solvers.solve(network, backend=backend, **options)
        if not solve_result.ok:
            return Results(
                network=network,
                solve=solve_result,
                cost=math.nan,
                components=pd.DataFrame(),
                annual=pd.DataFrame(),
                checks={},
            )
        objective = 0.0 if solve_result.objective is None else solve_result.objective
        cost = objective + _fixed_capital_cost(network)
        components = _summarize_components(network)
        annual_df = verify.balance.annual(network)
        checks = verify.balance.check(network, reported_cost=cost) if check_balance else {}
        return Results(
            network=network,
            solve=solve_result,
            cost=cost,
            components=components,
            annual=annual_df,
            checks=checks,
        )
