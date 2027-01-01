# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent post-solve energy, storage, limit, transmission, and cost verification.

Recomputes balances directly from the solved component time series on any ``pypsa.Network``
without relying on the LP constraints or assuming specific technology names.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pypsa

ATOL: float = 1e-6
RTOL: float = 1e-9

__all__ = [
    "ATOL",
    "RTOL",
    "annual",
    "check",
]


def _units(n: pypsa.Network) -> dict[str, str]:
    """Return unit labels from ``n.meta['units']`` with plain PyPSA defaults."""
    raw = n.meta.get("units", {})
    return {
        "power": str(raw.get("power", "MW")),
        "energy": str(raw.get("energy", "MWh")),
        "money": str(raw.get("money", "currency")),
    }


def _size(*values: pd.DataFrame | pd.Series[Any]) -> pd.Series[Any]:
    """Per place (column of a DataFrame or entry of a Series): largest finite absolute value."""
    parts: list[pd.Series[Any]] = []
    for value in values:
        if value.empty:
            continue
        mag = value.abs().replace(np.inf, np.nan)
        parts.append(mag.max() if isinstance(mag, pd.DataFrame) else mag)
    if not parts:
        return pd.Series(dtype=float)
    return pd.concat(parts, axis=1).max(axis=1).fillna(0.0)


def _by_bus(n: pypsa.Network, terms: list[tuple[pd.DataFrame, pd.Series[Any]]]) -> pd.DataFrame:
    """Snapshots x buses: sum of each component frame on the bus named by its mapping."""
    non_empty = [
        frame.set_axis(bus.reindex(frame.columns).to_numpy(), axis=1)
        for frame, bus in terms
        if not frame.empty
    ]
    if not non_empty:
        return pd.DataFrame(0.0, index=n.snapshots, columns=n.buses.index)
    wide = pd.concat(non_empty, axis=1)
    return wide.T.groupby(level=0).sum().T.reindex(columns=n.buses.index, fill_value=0.0)


def _store_links(n: pypsa.Network) -> tuple[pd.Series[Any], pd.Series[Any]]:
    """Boolean masks for links that charge a store (feed its bus) and discharge it.

    Machines listed in ``n.meta["conversions"]`` are neither, even if they fill or empty a store: an
    electrolyzer that feeds a hydrogen tank is still a conversion.
    """
    if n.links.empty or n.stores.empty:
        empty = pd.Series(False, index=n.links.index, dtype=bool)
        return empty, empty.copy()
    buses = set(n.stores.bus)
    machines = n.meta.get("conversions", {}).values()
    machine = n.links.index.isin([link for links in machines for link in links])
    return n.links.bus1.isin(buses) & ~machine, n.links.bus0.isin(buses) & ~machine


def rated_ports(n: pypsa.Network) -> pd.Series[Any]:
    """Return the power each link is rated on: its input (``"p0"``) unless a block says otherwise.

    A discharge link is rated at the grid, its output. ``n.meta["conversions"]`` holds the links of
    each machine with their rated power.
    """
    ports = dict.fromkeys(n.meta.get("storage_discharge", []), "p1")
    for links in n.meta.get("conversions", {}).values():
        ports.update(links)
    return pd.Series(ports, dtype=object).reindex(n.links.index, fill_value="p0")


def rated_share(n: pypsa.Network) -> pd.Series[Any]:
    """Return the capacity of each link per unit of ``p_nom``.

    PyPSA sizes a discharge link inside the store; ``StorageSpec`` rates it at the grid.
    """
    eta = n.links.efficiency
    discharges = n.links.index.isin(n.meta.get("storage_discharge", []))
    share: pd.Series[Any] = eta.where(discharges & (eta > 0), 1.0)  # an edit can set it to 0
    return share


def only_takes(n: pypsa.Network) -> pd.Series[Any]:
    """Return which generators are sinks: they can take energy, and never give any."""
    p_min = n.get_switchable_as_dense("Generator", "p_min_pu")
    p_max = n.get_switchable_as_dense("Generator", "p_max_pu")
    takes: pd.Series[Any] = (p_min < 0).any(axis=0) & (p_max <= 0).all(axis=0)
    return takes


def _solved(n: pypsa.Network, frame: pd.DataFrame, names: pd.Index[Any]) -> pd.DataFrame:
    """Return a solved time series of the components ``names``.

    PyPSA does not export a series that is all zero, so after an import a missing one means 0.
    """
    return frame.reindex(columns=names, fill_value=0.0).reindex(index=n.snapshots)


def _standing_loss(n: pypsa.Network) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return each store's level before each snapshot and its standing loss during the snapshot.

    Matches PyPSA's recurrence ``e(t) = (1 - standing_loss)^w(t) * e(t-1) - w(t) * p(t)``.
    Non-cyclic stores start from ``e_initial`` with zero standing loss in the first snapshot.
    """
    stores = n.stores
    energy = _solved(n, n.stores_t.e, stores.index)
    if stores.empty or energy.empty:
        return energy.copy(), energy.copy()
    before = energy.shift(1)
    before.iloc[0] = energy.iloc[-1].where(stores.e_cyclic, stores.e_initial)
    loss_rate = n.get_switchable_as_dense("Store", "standing_loss").reindex(
        index=n.snapshots, columns=stores.index
    )
    kept = (1 - loss_rate).pow(n.snapshot_weightings["stores"], axis=0)
    standing = (1 - kept) * before
    standing.iloc[0] = standing.iloc[0].where(stores.e_cyclic, 0.0)
    return before, standing


def _ports(n: pypsa.Network) -> list[tuple[pd.Series[Any], pd.DataFrame, pd.DataFrame]]:
    """Extra link ports (``bus2``, ``bus3``, ...): ``(bus, efficiency, power)`` per port."""
    found: list[tuple[pd.Series[Any], pd.DataFrame, pd.DataFrame]] = []
    if n.links.empty:
        return found
    k = 2
    while f"bus{k}" in n.links.columns:
        bus = n.links[f"bus{k}"]
        bus = bus[bus.fillna("") != ""]
        if not bus.empty:
            efficiency = n.get_switchable_as_dense("Link", f"efficiency{k}")[bus.index]
            power = _solved(n, n.links_t[f"p{k}"], bus.index)
            found.append((bus, efficiency, power))
        k += 1
    return found


def _dispatch(n: pypsa.Network) -> dict[str, pd.DataFrame]:
    """Solved power time series for each component type, aligned to snapshots and static index."""
    return {
        "Generator": _solved(n, n.generators_t.p, n.generators.index),
        "Load": _solved(n, n.loads_t.p, n.loads.index),
        "Store": _solved(n, n.stores_t.p, n.stores.index),
        "Link": _solved(n, n.links_t.p0, n.links.index),
        "Link out": _solved(n, n.links_t.p1, n.links.index),
    }


def _non_energy_buses(n: pypsa.Network, power_unit: str) -> set[Any]:
    """Buses explicitly marked with a non-energy rate unit (e.g. ``t/h``) or distinct unit."""
    if "unit" not in n.buses.columns or n.buses.empty:
        return set()
    text = n.buses["unit"].fillna("").astype(str).str.strip()
    is_rate = text.str.endswith("/h")
    is_other = (text != "") & (text != "None") & (text != power_unit)
    return set(n.buses.index[is_rate | is_other])


def _rows(
    flow: str | pd.Series[Any],
    energy: pd.Series[Any],
    bus: pd.Series[Any],
    loss: float | pd.Series[Any] = 0.0,
) -> pd.DataFrame:
    if bus.empty:
        return pd.DataFrame(columns=["bus", "flow", "name", "energy", "loss"])
    return pd.DataFrame(
        {"bus": bus, "flow": flow, "name": bus.index, "energy": energy, "loss": loss}
    )


def annual(n: pypsa.Network) -> pd.DataFrame:
    """Aggregate solved energy flows and losses per bus, flow type, and component.

    Returns a DataFrame indexed by ``(bus, flow, name)`` with columns ``["energy", "loss"]``.
    Energy entering a bus is positive (leaving is negative), so ``energy`` sums to zero on every
    balanced bus.
    """
    power_unit = _units(n)["power"]
    hours = n.snapshot_weightings["generators"]
    p = _dispatch(n)
    links = n.links
    non_energy = _non_energy_buses(n, power_unit)

    parts: list[pd.DataFrame] = []
    if not n.generators.empty:
        flow = only_takes(n).map({True: "sink", False: "generation"})
        parts.append(_rows(flow, hours @ p["Generator"], n.generators.bus))
    if not n.loads.empty:
        parts.append(_rows("demand", -(hours @ p["Load"]), n.loads.bus))

    if not links.empty:
        charging, discharge = _store_links(n)
        carrier = n.buses.carrier.fillna("").astype(str)
        c0 = links.bus0.map(carrier)
        c1 = links.bus1.map(carrier)
        across = (links.bus0 != links.bus1) & c0.ne("") & c0.eq(c1)
        kind = (
            pd.Series("conversion", index=links.index)
            .mask(across, "transmission")
            .mask(charging, "charging")
            .mask(discharge, "discharge")
        )
        ports = _ports(n)
        efficiencies = [
            n.get_switchable_as_dense("Link", "efficiency").reindex(
                index=n.snapshots, columns=links.index
            ),
            *(eff for _, eff, _ in ports),
        ]
        port_buses = [links.bus1, *(bus for bus, _, _ in ports)]
        kept = pd.DataFrame(0.0, index=n.snapshots, columns=links.index)
        for port_bus, eff in zip(port_buses, efficiencies, strict=True):
            energy_cols = port_bus.index[~port_bus.isin(non_energy)]
            if len(energy_cols):
                kept.loc[:, energy_cols] = kept.loc[:, energy_cols] + eff.loc[:, energy_cols]
        lost = hours @ ((1 - kept) * p["Link"])
        energy_out = ~links.bus1.isin(non_energy)
        lost = lost.where(energy_out, 0.0)

        sent = kind.replace({"conversion": "conversion in", "transmission": "transmission out"})
        received = kind.replace({"conversion": "conversion out", "transmission": "transmission in"})
        parts.append(_rows(sent, -(hours @ p["Link"]), links.bus0, lost))
        parts.append(_rows(received, -(hours @ p["Link out"]), links.bus1))
        sides = {True: "conversion in", False: "conversion out"}
        for port_bus, eff, pk in ports:
            parts.append(_rows(eff.mean().lt(0).map(sides), -(hours @ pk), port_bus))

    if not n.stores.empty:
        _, standing = _standing_loss(n)
        standing_loss = standing.sum().where(~n.stores.bus.isin(non_energy), 0.0)
        parts.append(_rows("store", hours @ p["Store"], n.stores.bus, standing_loss))

    if not parts:
        empty = pd.DataFrame(columns=["bus", "flow", "name", "energy", "loss"])
        return empty.set_index(["bus", "flow", "name"])

    table = pd.concat(parts, ignore_index=True)
    return table.set_index(["bus", "flow", "name"]).sort_index(level="bus", sort_remaining=False)


def check(
    n: pypsa.Network,
    *,
    reported_cost: float | None = None,
    atol: float = ATOL,
    rtol: float = RTOL,
) -> dict[str, float]:
    """Verify a solved ``pypsa.Network`` independently of its LP constraints.

    Checks performed:
    - ``"bus balance"``: hourly inflows minus outflows at every bus, and link output consistency
      for primary and extra ports (``bus2``, ``bus3``, ...).
    - ``"annual balance"``: annual energy closure on every bus from ``annual(n)``.
    - ``"storage"`` (if stores exist): state-of-charge recurrence, non-negativity, and capacity
      upper bound.
    - ``"limits"``: every row of ``n.meta["limits"]``, capacity bounds, dispatch bounds, optional
      annual energy limits (``e_sum_min``/``e_sum_max``), and served load.
    - ``"transmission"`` (if ``n.meta["corridors"]`` is set): paired corridor symmetry.
    - ``"cost"`` (if ``reported_cost`` is given): ``reported_cost`` vs. the cost recomputed from
      the capacities, dispatch and cost inputs of every component. It does not read the objective,
      so terms that a block adds directly to the objective make it fail.

    Returns a dict mapping each check name to its worst ``residual / tolerance`` ratio (all
    ``<= 1.0``). Raises ``RuntimeError`` when any residual exceeds its tolerance.
    """
    units = _units(n)
    power_unit, energy_unit, money_unit = units["power"], units["energy"], units["money"]
    worst: dict[str, float] = {}

    def judge(
        name: str,
        what: str,
        residual: pd.DataFrame | pd.Series[Any],
        size: pd.Series[Any] | float,
        unit: str,
        floor: pd.Series[Any] | float = atol,
    ) -> None:
        if isinstance(residual, pd.DataFrame):
            if residual.empty:
                worst.setdefault(name, 0.0)
                return
            places = pd.MultiIndex.from_product([residual.index, residual.columns])
            series = pd.Series(residual.to_numpy().ravel(), index=places)
        else:
            series = residual
        if series.empty:
            worst.setdefault(name, 0.0)
            return
        values = series.abs().to_numpy(dtype=float)
        tol: Any = np.maximum(rtol * size, floor)
        if isinstance(tol, pd.Series):
            tol = tol.reindex(series.index.get_level_values(-1)).to_numpy(dtype=float)
        ratio = np.nan_to_num(values / tol, nan=np.inf)
        largest = float(np.max(ratio)) if ratio.size else 0.0
        if largest > 1.0:
            i = int(np.argmax(ratio))
            place = series.index[i]
            at = f"{place[1]} in snapshot {place[0]}" if isinstance(place, tuple) else str(place)
            raise RuntimeError(
                f"balance check {name!r} ({what}) fails at {at}: residual {values[i]:.6g} "
                f"{unit}, tolerance {values[i] / largest:.6g} {unit}"
            )
        worst[name] = max(worst.get(name, 0.0), largest)

    p = _dispatch(n)
    links, stores = n.links, n.stores
    efficiency = (
        n.get_switchable_as_dense("Link", "efficiency").reindex(
            index=n.snapshots, columns=links.index
        )
        if not links.empty
        else pd.DataFrame(index=n.snapshots)
    )
    ports = _ports(n)

    terms: list[tuple[pd.DataFrame, pd.Series[Any]]] = [
        (p["Generator"], n.generators.bus),
        (-p["Load"], n.loads.bus),
        (p["Store"], stores.bus),
        (-p["Link"], links.bus0),
        (efficiency * p["Link"], links.bus1),
        *((eff * p["Link"][bus.index], bus) for bus, eff, _ in ports),
    ]
    through = _by_bus(n, [(frame.abs(), bus) for frame, bus in terms])
    judge("bus balance", "in minus out", _by_bus(n, terms), _size(through), power_unit)

    table = annual(n)
    year = float(n.snapshot_weightings["generators"].sum())
    if not table.empty:
        closes = table["energy"].groupby(level="bus").sum()
        bus_size = table["energy"].abs().groupby(level="bus").max()
        judge("annual balance", "sources minus sinks", closes, bus_size, energy_unit, atol * year)
    else:
        worst["annual balance"] = 0.0

    if not links.empty:
        output = p["Link out"] + efficiency * p["Link"]
        link_size = _size(p["Link"], p["Link out"])
        judge("bus balance", "link output vs. efficiency x input", output, link_size, power_unit)
        for _, eff, pk in ports:
            port_out = pk + eff * p["Link"][pk.columns]
            port_size = _size(p["Link"][pk.columns], pk)
            judge(
                "bus balance",
                "link port output vs. efficiency x input",
                port_out,
                port_size,
                power_unit,
            )

    if not stores.empty:
        energy = _solved(n, n.stores_t.e, stores.index)
        before, standing = _standing_loss(n)
        level = before - standing - p["Store"].mul(n.snapshot_weightings["stores"], axis=0)
        store_size = _size(energy, stores.e_nom_opt)
        judge("storage", "level from previous snapshot", energy - level, store_size, energy_unit)
        judge("storage", "level below zero", (-energy).clip(lower=0), store_size, energy_unit)
        judge(
            "storage",
            "level above capacity",
            (energy - stores.e_nom_opt).clip(lower=0),
            store_size,
            energy_unit,
        )

    hours = n.snapshot_weightings["generators"]
    takes, rated = only_takes(n), rated_share(n)
    for name, row in n.meta.get("limits", {}).items():
        flows: list[pd.Series[Any]] = []
        sizes: list[float] = []
        for kind, component, what, factor in row["terms"]:
            static = n.components[kind].static
            if not static.at[component, "active"]:
                continue
            if what in ("p_nom", "e_nom"):
                share = rated[component] if kind == "Link" else 1.0
                opt = static.at[component, f"{what}_opt"]
                sizes.append(factor * share * opt)
            elif kind == "Generator":
                made = p["Generator"][component]
                flows.append(factor * (-made if takes[component] else made))
            elif what == "p0/p_max_pu":  # the capacity in use
                only = pd.Index([component])
                usable = n.get_switchable_as_dense("Link", "p_max_pu", inds=only)[component]
                flows.append(factor * (p["Link"][component] / usable.where(usable > 0)).fillna(0.0))
            else:  # positive whether it goes in or out, unless the link itself runs backwards
                amount = _solved(n, n.links_t[what], pd.Index([component]))[component].abs()
                flows.append(factor * np.copysign(amount, p["Link"][component]))
        parts = pd.DataFrame(0.0, index=["the whole run"], columns=[0])
        length: pd.Series[Any] | float = 1.0
        if flows:
            parts = pd.concat(flows, axis=1, ignore_index=True)
        if flows and row["per"] != "hour":
            period = (
                pd.Series("the whole run", index=n.snapshots)
                if row["per"] is None
                else pd.DatetimeIndex(n.snapshots)
                .tz_localize(None)
                .to_period(row["per"][0].upper())  # D, M, Q or Y
            )
            parts = parts.mul(hours, axis=0).groupby(period).sum()
            length = hours.groupby(period).sum()
        total = parts.sum(axis=1) + sum(sizes)
        low, high = row["at_least"], row["at_most"]
        if row["equal_to"] is not None:
            low = high = row["equal_to"]
        below = (low - total).clip(lower=0) if low is not None else 0.0 * total
        above = (total - high).clip(lower=0) if high is not None else 0.0 * total
        judge(
            "limits",
            f"limit {name!r}",
            below + above,
            parts.abs().sum(axis=1) + sum(map(abs, sizes)),
            "units",
            # The solver keeps its tolerance on the row divided by the hours of the period.
            atol * length,
        )

    scaled_annual = bool(n.meta.get("scale_annual_rows", False))
    for comp, nom, unit in (
        ("Generator", "p_nom", power_unit),
        ("Link", "p_nom", power_unit),
        ("Store", "e_nom", energy_unit),
    ):
        static = n.components[comp].static
        if static.empty:
            continue
        opt = static[f"{nom}_opt"]
        ext = static[f"{nom}_extendable"]
        cap_size = _size(opt, static[nom], static[f"{nom}_max"])
        above = (opt - static[f"{nom}_max"]).clip(lower=0)[ext]
        judge("limits", f"{nom} above maximum", above, cap_size, unit)
        judge("limits", f"{nom} not at fixed capacity", (opt - static[nom])[~ext], cap_size, unit)
        if comp == "Store":
            continue
        disp_size = _size(p[comp], opt)
        upper = (
            n.get_switchable_as_dense(comp, "p_max_pu").reindex(
                index=n.snapshots, columns=static.index
            )
            * opt
        )
        lower = (
            n.get_switchable_as_dense(comp, "p_min_pu").reindex(
                index=n.snapshots, columns=static.index
            )
            * opt
        )
        judge(
            "limits",
            "power above capacity x p_max_pu",
            (p[comp] - upper).clip(lower=0),
            disp_size,
            power_unit,
        )
        judge(
            "limits",
            "power below capacity x p_min_pu",
            (lower - p[comp]).clip(lower=0),
            disp_size,
            power_unit,
        )
        if "e_sum_max" in static.columns:
            floor = atol * year if scaled_annual else atol
            made = hours @ p[comp]
            sum_size = _size(made, static["e_sum_min"], static["e_sum_max"])
            judge(
                "limits",
                "annual energy above e_sum_max",
                (made - static["e_sum_max"]).clip(lower=0),
                sum_size,
                energy_unit,
                floor,
            )
            judge(
                "limits",
                "annual energy below e_sum_min",
                (static["e_sum_min"] - made).clip(lower=0),
                sum_size,
                energy_unit,
                floor,
            )

    if not n.loads.empty:
        demand = n.get_switchable_as_dense("Load", "p_set").reindex(
            index=n.snapshots, columns=n.loads.index
        )
        judge("limits", "demand not served", p["Load"] - demand, _size(demand), power_unit)

    corridors = n.meta.get("corridors", [])
    if corridors:
        forward = links.p_nom_opt[[pair[0] for pair in corridors]]
        backward = links.p_nom_opt[[pair[1] for pair in corridors]].set_axis(forward.index)
        judge(
            "transmission",
            "equal capacity for both directions",
            forward - backward,
            _size(forward, backward),
            power_unit,
        )

    if reported_cost is not None:
        # PyPSA rounds statistics to 2 decimals by default, far coarser than the tolerance.
        costs = n.statistics.system_cost(groupby=False, round=15)
        residual = pd.Series([reported_cost - float(costs.sum())], index=["total"], dtype=float)
        judge(
            "cost",
            "reported cost vs. cost recomputed from capacities and dispatch",
            residual,
            float(max(abs(reported_cost), costs.abs().sum())),
            money_unit,
        )

    return worst
