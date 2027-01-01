# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Composable model assembly protocol, builder, provenance table, and result container."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import linopy
import pandas as pd
import pypsa

from wendepy import limits, solvers, verify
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
    """Anything that ``ModelBuilder.add()`` takes: an ``Element``, a ``Limit`` or your own class.

    Write your own only for an equation that no ``Limit`` can express. Nothing checks it after the
    solve. For anything else, an ``Element`` is shorter.
    """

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
    """Return every setting of every element, with its source, from ``network.meta['inputs']``.

    Amounts are those of the region. A setting that nobody chose has ``default of ...`` as its
    dataset. Settings that are ``None``, which means "not used", are left out.
    """
    columns = ["component", "element", "parameter", "value", "dataset", "ref", "note"]
    records = network.meta.get("inputs", [])
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(records, columns=columns)


def _inputs_digest(network: pypsa.Network) -> str:
    """Digest everything the LP is made from: snapshot weights, limits and all component inputs.

    What a solve writes is left out (outputs, ``control`` and the ``SubNetwork`` table), so solving
    a network does not change its digest.
    """
    digest = hashlib.sha256(repr(network.meta.get("limits")).encode())
    frames = [("snapshots", network.snapshot_weightings)]
    for component in network.components:
        if component.name == "SubNetwork":
            continue
        status = component.defaults["status"]
        skip = {*status.index[status.str.startswith("Output")], "control"}
        static = component.static
        frames.append((component.name, static[[col for col in static if col not in skip]]))
        frames += [
            (f"{component.name}-{attr}", frame)
            for attr, frame in component.dynamic.items()
            if attr not in skip
        ]
    for name, frame in frames:
        if not frame.empty:
            digest.update(f"{name}{list(frame.columns)}".encode())
            digest.update(pd.util.hash_pandas_object(frame).to_numpy().tobytes())
    return digest.hexdigest()


def _program_names(model: linopy.Model) -> list[str]:
    return sorted([*model.variables, *model.constraints])


def _fixed_capital_cost(network: pypsa.Network) -> float:
    total = 0.0
    for static, nom in (
        (network.generators, "p_nom"),
        (network.links, "p_nom"),
        (network.stores, "e_nom"),
    ):
        if not static.empty:
            fixed = ~static[f"{nom}_extendable"] & static["active"]
            total += float((static.capital_cost * static[nom])[fixed].sum())
    return total


def _summarize_components(network: pypsa.Network) -> pd.DataFrame:
    """Return one row per generator, link and store.

    ``capacity``, ``capital_cost`` (per unit of it) and the ``energy`` of a link are on the side the
    element is rated on: the output of a boiler, what a battery delivers to the grid, the input of a
    link that no element describes. A sink has negative energy, and a store its net discharge.
    ``cost`` is the fixed and running cost, and adds up to the cost of the system. ``curtailed`` is
    what a source with an hourly profile could have given but did not.
    """
    hours = network.snapshot_weightings["generators"]
    costs = network.statistics.system_cost(groupby=False, round=15)
    rated = verify.balance.rated_share(network)
    # PyPSA counts what leaves the bus as positive: turn outputs around.
    links = {
        link: network.links_t[port][link] * (1.0 if port == "p0" else -1.0)
        for link, port in verify.balance.rated_ports(network).items()
    }
    p_max_pu = network.generators_t.p_max_pu.reindex(
        index=network.snapshots,
        columns=network.generators_t.p_max_pu.columns.intersection(network.generators.index),
    )
    if not p_max_pu.empty:
        size = network.generators.p_nom_opt.reindex(p_max_pu.columns)
        possible = p_max_pu.clip(lower=0.0) * size
        dispatched = network.generators_t.p.reindex(
            index=network.snapshots, columns=p_max_pu.columns, fill_value=0.0
        ).clip(lower=0.0)
        curtailed = hours @ (possible - dispatched).clip(lower=0.0)
    else:
        curtailed = pd.Series(dtype=float)
    rows: list[dict[str, Any]] = []
    specs = (
        ("Generator", network.generators, network.generators_t.p, "bus", "p_nom"),
        ("Link", network.links, pd.DataFrame(links), "bus0", "p_nom"),
        ("Store", network.stores, network.stores_t.p, "bus", "e_nom"),
    )
    for kind, static, dispatch, bus_col, nom in specs:
        if static.empty:
            continue
        aligned = dispatch.reindex(index=network.snapshots, columns=static.index)
        energy = hours @ aligned
        for name in static.index:
            share = float(rated[name]) if kind == "Link" else 1.0
            rows.append(
                {
                    "kind": kind,
                    "name": name,
                    "bus": static.loc[name, bus_col],
                    "capacity": float(static.loc[name, f"{nom}_opt"]) * share,
                    "extendable": bool(static.loc[name, f"{nom}_extendable"]),
                    "capital_cost": float(static.loc[name, "capital_cost"]) / share,
                    "energy": float(energy.loc[name]),
                    "curtailed": float(curtailed.get(name, 0.0)) if kind == "Generator" else 0.0,
                    "cost": float(costs.get((kind, name), 0.0)),
                }
            )
    columns = [
        "kind",
        "name",
        "bus",
        "capacity",
        "extendable",
        "capital_cost",
        "energy",
        "curtailed",
        "cost",
    ]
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
        self._limits: list[tuple[limits.Limit, list[str]]] | None = None

    @property
    def network(self) -> pypsa.Network:
        """Return the active ``pypsa.Network`` while ``build()`` is executing."""
        if self._network is None:
            raise RuntimeError("network is only available while build() is executing")
        return self._network

    def add(self, *blocks: Block) -> ModelBuilder:
        """Add elements, limits or blocks of your own, and return ``self`` for chaining.

        An element goes to every region, and its amounts are split by region weight.

        Raises ``TypeError`` for anything that is not a block, such as a list of them.
        """
        for block in blocks:
            if isinstance(block, type) or not isinstance(block, Block):
                hint = (
                    "; unpack a list with add(*elements)" if isinstance(block, list | tuple) else ""
                )
                raise TypeError(f"add() takes elements, limits and blocks, not {block!r}{hint}")
        self.blocks.extend(blocks)
        return self

    def bus_name(self, region: str, carrier: str) -> str:
        """Return the canonical bus name for ``(region, carrier)``."""
        return f"{self.regions.prefix(region)}{carrier}"

    def component_name(self, region: str, name: str) -> str:
        """Return the canonical component name for ``(region, name)``."""
        return f"{self.regions.prefix(region)}{name}"

    def ensure_bus(self, region: str, carrier: str, *, unit: str | None = None) -> str:
        """Ensure carrier and bus exist in the active network and return the bus name.

        The unit is that of the carrier in the builder's ``units`` (``units={"co2": "kg/h"}``), or
        the power unit if the carrier is not listed.

        Raises ``ValueError`` if ``unit`` is given and the bus already has a different one.
        """
        n = self.network
        if carrier not in n.carriers.index:
            n.add("Carrier", carrier)
        name = self.bus_name(region, carrier)
        if name not in n.buses.index:
            default_unit = (
                self.units["power"]
                if carrier in ("power", "energy", "money")
                else self.units.get(carrier, self.units["power"])
            )
            n.add(
                "Bus",
                name,
                carrier=carrier,
                unit=unit or default_unit,
                location=region,
            )
        elif unit is not None and n.buses.at[name, "unit"] != unit:
            raise ValueError(
                f"bus {name!r} has unit {n.buses.at[name, 'unit']!r}, cannot reuse it with "
                f"{unit!r}; add the block that sets the unit first"
            )
        return name

    def add_component(self, kind: str, name: str, **attributes: Any) -> None:
        """Add a component to the active network, refusing a name its ``kind`` already has.

        PyPSA would only log a warning and skip the second one, so its settings would be lost.
        Blocks of your own should add their components here too.

        Raises ``ValueError`` if ``kind`` already has ``name``.
        """
        if name in self.network.c[kind].static.index:
            raise ValueError(f"there is already a {kind} named {name!r}")
        self.network.add(kind, name, **attributes)

    def add_limit(self, limit: limits.Limit, *, region: str | None = None) -> None:
        """Add a limit from within a block's ``add_components``. Users write ``add(limit)``.

        Its names are looked up once all blocks have added their components: in ``region``, or in
        all regions.
        """
        if self._limits is None:
            raise RuntimeError("add_limit() is for add_components(); elsewhere, use add(limit)")
        regions = self.regions.nodes if region is None else (region,)
        self._limits.append((limit, [self.regions.prefix(node) for node in regions]))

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
        if aligned.isin([math.inf, -math.inf]).any():
            raise ValueError(f"Profile {key!r} for region {region!r} has infinite values")
        return aligned

    def record(
        self,
        component: str,
        parameter: str,
        value: Any,
        source: Source | None = None,
        *,
        element: str = "",
    ) -> None:
        """Add a row to the table of inputs. Elements do this by themselves, for every setting."""
        self._provenance.append(
            {
                "component": component,
                "element": element,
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
        n.meta["limits"] = {}

        self._network = n
        self._provenance = []
        self._limits = []
        try:
            for block in self.blocks:
                block.add_components(self)
            n.meta["inputs"] = list(self._provenance)
            for limit, prefixes in self._limits:
                limits.resolve(n, limit, prefixes)
            self._limits = None
            self._create_model(n)
        finally:
            self._network = None
            self._limits = None
        return n

    def _create_model(self, n: pypsa.Network) -> None:
        """Write the LP of ``n`` with all limits and block constraints, and what it was made of."""
        self._network = n
        try:
            n.optimize.create_model(include_objective_constant=False)
            limits.write(n, n.model)
            for block in self.blocks:
                block.add_constraints(self, n.model)
        except Exception:
            del n.model
            raise
        finally:
            self._network = None
        n.meta["ranges"] = verify.numerics.ranges(n.model)
        n.meta["program"] = {"inputs": _inputs_digest(n), "names": _program_names(n.model)}

    def _refresh_model(self, n: pypsa.Network) -> None:
        """Rewrite the LP if ``n`` was edited after it was written, or has none (a copy)."""
        program = n.meta.get("program")
        if program is None:  # not built by a ModelBuilder
            return
        model = getattr(n, "model", None)
        if model is not None:
            if _inputs_digest(n) == program["inputs"]:
                return
            by_hand = sorted(set(_program_names(model)) ^ set(program["names"]))
            if by_hand:
                raise RuntimeError(
                    "the network was edited after build(), so its equations must be rewritten, but "
                    f"that would discard changes made directly to network.model: {by_hand}. "
                    "Put them in a Block, or edit the network before changing the model."
                )
        self._create_model(n)

    def solve(
        self,
        network: pypsa.Network,
        *,
        backend: str | Solver = "highs",
        warn_ranges: bool = True,
        check_balance: bool = True,
        **options: Any,
    ) -> Results:
        """Warn on ill-scaled LPs, solve ``network``, and independently verify the solution.

        If ``network`` was edited after ``build()``, its equations are rewritten first, including
        the limits in ``network.meta["limits"]`` and the constraints of this builder's blocks.
        ``inputs(network)`` keeps the values given to ``build()``.
        """
        self._refresh_model(network)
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
