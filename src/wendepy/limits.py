# SPDX-FileCopyrightText: 2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Limits on sums of energy and capacity: the only extra constraints that the library writes.

A ``Limit`` uses the names a user knows. Once all components exist, ``resolve()`` turns it into a
row of plain data in ``n.meta["limits"]``. Blocks know their components and use ``add_row()``.
``write()`` turns the rows into equations, and ``verify.balance.check`` recomputes them from the
solution.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, Self

import linopy
import pandas as pd
import pypsa
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from wendepy.specs import Source
from wendepy.verify import balance

if TYPE_CHECKING:
    from wendepy.builder import ModelBuilder

__all__ = ["Limit"]

_SIGNS = {"at_most": "<=", "at_least": ">=", "equal_to": "="}

Bound = FiniteFloat | dict[str, FiniteFloat]
"""One number, or one for each period: ``{"2025Q1": 11.4, "2025Q2": 9.9}``."""


class Limit(BaseModel):
    """A weighted sum of energy and capacity that is at most, at least or equal to a number.

    ``Limit(name="gas budget", energy={"gas": 1.0}, at_most=40.0, per="quarter")``

    ``energy`` and ``capacity`` map names of components to factors.

    - Energy counts on the side a component is rated on, like its capacity and cost: what a
      generator gives, the ``rated_on`` carrier of a conversion, the input of any other link.
      ``("plant", "gas")`` is another carrier of the same component.
    - Energy is positive whether a carrier goes in or out, so a sink counts what it takes. Use a
      negative factor to subtract.
    - Capacity is what ``Results.components`` shows. Parts with ``active=False`` count as 0.
    - For a storage ``"battery"``, energy is what it delivers and ``"battery_charge"`` what it
      draws. Its capacity is the energy it holds; that of ``"battery_charge"`` and
      ``"battery_discharge"`` is power. All but the energy it holds are at the grid.
    - With several regions, ``"gas"`` is the sum over all that have it, ``"north:gas"`` is one.

    The limit covers the whole run, or each ``per`` separately. All but ``"hour"`` need snapshots
    with dates, and count each snapshot with the hours it stands for. ``"hour"`` limits the power in
    every snapshot. A period that the run covers only in part still gets the full limit.

    A bound is one number for all periods, or one for each of them, such as the water of a river::

        Limit(name="water", energy={"hydro": 1.0}, at_most={"2025Q1": 9.0, "2025Q2": 7.0},
              per="quarter")

    Days are written ``"2025-01-31"``, months ``"2025-01"``, quarters ``"2025Q1"`` and years
    ``"2025"``. All periods of the run must be there, and no others.

    Limits over long periods cost the solver little. One per day adds a long row for every day, and
    many of those slow it down: a storage often says the same thing better.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    energy: dict[str | tuple[str, str], FiniteFloat] = Field(default_factory=dict)
    capacity: dict[str, FiniteFloat] = Field(default_factory=dict)
    at_most: Bound | None = None
    at_least: Bound | None = None
    equal_to: Bound | None = None
    per: Literal["hour", "day", "month", "quarter", "year"] | None = None
    source: Source | None = None

    @model_validator(mode="after")
    def _validate_limit(self) -> Self:
        if not self.name.strip():
            raise ValueError("name must be non-empty")
        factors = [*self.energy.values(), *self.capacity.values()]
        if not factors or 0.0 in factors:
            raise ValueError("a limit needs at least one term, and no factor may be 0")
        if (self.equal_to is None) == (self.at_most is None and self.at_least is None):
            raise ValueError("give at_most, at_least or both, or equal_to alone")
        bounds = (self.at_least, self.at_most, self.equal_to)
        periods = {period for bound in bounds if isinstance(bound, dict) for period in bound}
        if any(isinstance(bound, dict) for bound in bounds) and self.per in (None, "hour"):
            raise ValueError("one number for each period needs per: a day, month, quarter or year")
        for period in sorted(periods) or [""]:
            low, high = _in_period(self.at_least, period), _in_period(self.at_most, period)
            if low is not None and high is not None and low > high:
                raise ValueError(
                    f"at_least ({low}) cannot exceed at_most ({high}){period and f' in {period}'}"
                )
        if self.per is not None and not self.energy:
            raise ValueError("per needs an energy term: a capacity is the same in every period")
        return self

    def add_components(self, builder: ModelBuilder, *, region: str | None = None) -> None:
        """Hand the limit to the builder, for one region or all, and record its bounds."""
        builder.add_limit(self, region=region)
        for bound in _SIGNS:
            value = getattr(self, bound)
            rows = (
                {f"{bound} {period}": x for period, x in value.items()}
                if isinstance(value, dict)
                else {bound: value}
            )
            for parameter, number in rows.items():
                if number is not None:
                    builder.record(self.name, parameter, number, self.source, element="Limit")

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        """Nothing to do: the builder writes all limits together."""


def _in_period(bound: Bound | None, period: str) -> float | None:
    """Return the number of a bound for one period, or ``None`` if it has none."""
    return bound.get(period) if isinstance(bound, dict) else bound


def add_row(
    n: pypsa.Network,
    name: str,
    terms: Iterable[Sequence[Any]],
    *,
    at_most: Bound | None = None,
    at_least: Bound | None = None,
    equal_to: Bound | None = None,
    per: str | None = None,
    whole: bool = True,
) -> None:
    """Add a limit on exact components to ``n.meta["limits"]``, for use in ``add_components``.

    Each term is ``(kind, component, attribute, factor)``. With its kind given, a battery may share
    its name with a demand. A term holds no value of the network, such as an efficiency, so that
    edits made after ``build()`` count.

    A ``whole`` row ties the parts of one element together ("charging and discharging have the same
    power"). It means nothing if only some of them are active, so ``write()`` refuses that.
    """
    rows = n.meta.setdefault("limits", {})
    if name in rows:
        raise ValueError(f"there is already a limit named {name!r}")
    bounds = {"at_most": at_most, "at_least": at_least, "equal_to": equal_to}
    rows[name] = {"terms": [list(term) for term in terms], **bounds, "per": per, "whole": whole}


def _lookup(n: pypsa.Network, name: str, prefixes: Sequence[str]) -> tuple[str, list[str]]:
    """Return the kind of ``name`` and its components: one per region, or only the exact one."""

    def find(names: Sequence[str]) -> dict[str, list[str]]:
        found = {
            kind: [x for x in names if x in n.components[kind].static.index]
            for kind in ("Generator", "Link", "Load", "Store")
        }
        return {kind: parts for kind, parts in found.items() if parts}

    found = find([name]) or find([prefix + name for prefix in prefixes])
    if not found:
        names = {
            x for kind in ("Generator", "Link", "Store") for x in n.components[kind].static.index
        }
        raise ValueError(f"nothing is named {name!r}; available: {sorted(names)}")
    found.pop("Load", None)
    if not found:
        raise ValueError(f"{name!r} is a demand, which is fixed: there is nothing to limit")
    if len(found) > 1:
        raise ValueError(f"{name!r} could be any of {list(found)}; give them different names")
    return next(iter(found.items()))


def _carriers(n: pypsa.Network, kind: str, name: str) -> dict[str, str]:
    """Return the carrier behind each power of a component: ``{"p0": "gas", "p1": "heat"}``."""
    static = n.components[kind].static
    buses = {f"p{col[3:]}": static.at[name, col] for col in static if col.startswith("bus")}
    return {p: n.buses.at[bus, "carrier"] for p, bus in buses.items() if bus in n.buses.index}


def _flow(
    n: pypsa.Network, kind: str, name: str, carrier: str | None, label: str
) -> tuple[str, str, str]:
    """Return ``(kind, component, power)`` of the flow that an energy term stands for."""
    if kind == "Store":
        kind, name = "Link", f"{name}_discharge"
        if name not in n.meta.get("storage_discharge", []):
            raise ValueError("the energy of a bare store is not defined; name its links instead")
    if carrier is None:
        return kind, name, balance.rated_ports(n)[name] if kind == "Link" else "p"
    carriers = _carriers(n, kind, name)
    matches = [power for power, other in carriers.items() if other == carrier]
    if len(matches) > 1:
        raise ValueError(f"{name!r} has {carrier!r} on both sides; use its name alone")
    if not matches:
        raise ValueError(
            f"{label!r} has no carrier {carrier!r}; it has {sorted(set(carriers.values()))}"
        )
    return kind, name, matches[0]


def resolve(n: pypsa.Network, limit: Limit, prefixes: Sequence[str]) -> None:
    """Add the row of ``limit``, with its names replaced by the components they stand for."""
    terms: list[tuple[str, str, str, float]] = []
    try:
        if limit.per not in (None, "hour") and not isinstance(n.snapshots, pd.DatetimeIndex):
            raise ValueError(f"per={limit.per!r} needs snapshots with dates")
        for key, factor in limit.energy.items():
            name, carrier = key if isinstance(key, tuple) else (key, None)
            kind, parts = _lookup(n, name, prefixes)
            for part in parts:
                terms.append((*_flow(n, kind, part, carrier, name), factor))
        for name, factor in limit.capacity.items():
            kind, parts = _lookup(n, name, prefixes)
            nom = "e_nom" if kind == "Store" else "p_nom"
            terms += [(kind, part, nom, factor) for part in parts]
    except ValueError as error:
        raise ValueError(f"limit {limit.name!r}: {error}") from None
    add_row(n, limit.name, terms, **limit.model_dump(include={*_SIGNS, "per"}), whole=False)


def _per_variable(n: pypsa.Network, component: str, power: str) -> float | pd.Series[Any]:
    """Return the amount of ``power`` per unit of a link's variable, which is its input."""
    if power == "p0":
        return 1.0
    attribute = "efficiency" if power == "p1" else f"efficiency{power[1:]}"
    only = pd.Index([component])
    values: pd.Series[Any] = n.get_switchable_as_dense("Link", attribute, inds=only)[component]
    return values.abs()


def _by_period(name: str, bound: str, value: Any, hours: Any) -> float | pd.Series[Any]:
    """Return a bound as a number, or as one number for each period in the index of ``hours``."""
    if not isinstance(value, dict):
        return float(value)
    missing, unknown = sorted(set(hours.index) - set(value)), sorted(set(value) - set(hours.index))
    if missing or unknown:
        raise ValueError(
            f"limit {name!r}: {bound} must have one number for each period of the run; "
            f"missing: {missing}, not in the run: {unknown}"
        )
    return pd.Series(value, dtype=float).reindex(hours.index)


def write(n: pypsa.Network, model: linopy.Model) -> None:
    """Add the rows of ``n.meta["limits"]`` to ``model``, using the network as it is now.

    A row over a period is divided by the hours in it. It is then in units of average power, like
    the other rows, and a yearly total does not become a huge number.
    """
    weights = n.snapshot_weightings["generators"]
    takes, rated = balance.only_takes(n), balance.rated_share(n)
    for name, row in n.meta.get("limits", {}).items():
        active = {n.components[kind].static.at[part, "active"] for kind, part, *_ in row["terms"]}
        if row["whole"] and len(active) > 1:
            raise ValueError(
                f"{name!r} needs all its parts: switch off all of them or none. To stop only one, "
                "set its p_max_pu to 0"
            )
        flows: list[Any] = []
        sizes: list[Any] = []
        fixed: list[float] = []
        for kind, component, what, factor in row["terms"]:
            static = n.components[kind].static
            if not static.at[component, "active"]:  # PyPSA omits inactive components from the LP
                continue
            is_size = what in ("p_nom", "e_nom")
            if is_size:
                factor *= rated[component] if kind == "Link" else 1.0
                if not static.at[component, f"{what}_extendable"]:
                    fixed.append(factor * static.at[component, what])
                    continue
            elif kind == "Generator":
                factor *= -1.0 if takes[component] else 1.0
            else:
                factor *= _per_variable(n, component, what)
            variable = model.variables[f"{kind}-{what if is_size else 'p'}"]
            term = variable.sel(name=component, drop=True) * factor
            (sizes if is_size else flows).append(term)

        hours: Any = 1.0
        left: Any = sum(flows)
        if row["per"] not in (None, "hour"):
            local = pd.DatetimeIndex(n.snapshots).tz_localize(None)
            dates = local.to_period(row["per"][0].upper())  # D, M, Q or Y
            period = pd.Series(dates.astype(str), index=n.snapshots, name="period")
            hours = weights.groupby(period).sum()
            if flows:
                left = (left * (weights / period.map(hours))).groupby(period).sum()
            else:
                hours[:] = 1.0  # sizes alone are no energy
        elif flows and row["per"] is None:
            hours = float(weights.sum())
            left = (left * (weights / hours)).sum("snapshot")
        if sizes:
            left = left + sum(sizes) * (1 / hours)

        for bound, sign in _SIGNS.items():
            if row[bound] is None:
                continue
            rest = _by_period(name, bound, row[bound], hours) - sum(fixed)
            if flows or sizes:
                model.add_constraints(left, sign, rest / hours, name=f"Limit-{bound}-{name}")
                continue
            # Nothing left for the solver to choose (all terms fixed or inactive): check it here.
            slack = max(balance.ATOL, balance.RTOL * sum(map(abs, fixed)))
            low, high = (rest.min(), rest.max()) if isinstance(rest, pd.Series) else (rest, rest)
            if (sign != ">=" and low < -slack) or (sign != "<=" and high > slack):
                raise ValueError(
                    f"limit {name!r} cannot hold: nothing is free to vary, and the sum is "
                    f"{sum(fixed):.6g}, with {bound}={row[bound]}"
                )
