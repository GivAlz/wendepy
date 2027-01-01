# SPDX-FileCopyrightText: 2026 wendepy contributors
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

# In place of a power such as "p0", in the rows of blocks: the part of its capacity a link uses.
IN_USE = "p0/p_max_pu"

_SIGNS = {"at_most": "<=", "at_least": ">=", "equal_to": "="}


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

    Limits over long periods cost the solver little. One per day adds a long row for every day, and
    many of those slow it down: a storage often says the same thing better.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    energy: dict[str | tuple[str, str], FiniteFloat] = Field(default_factory=dict)
    capacity: dict[str, FiniteFloat] = Field(default_factory=dict)
    at_most: FiniteFloat | None = None
    at_least: FiniteFloat | None = None
    equal_to: FiniteFloat | None = None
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
        if self.at_least is not None and self.at_most is not None and self.at_least > self.at_most:
            raise ValueError(f"at_least ({self.at_least}) cannot exceed at_most ({self.at_most})")
        if self.per is not None and not self.energy:
            raise ValueError("per needs an energy term: a capacity is the same in every period")
        return self

    def add_components(self, builder: ModelBuilder) -> None:
        """Hand the limit to the builder, and record its bounds."""
        builder.add_limit(self)
        for bound in _SIGNS:
            if (value := getattr(self, bound)) is not None:
                builder.record(self.name, bound, value, self.source)

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        """Nothing to do: the builder writes all limits together."""


def add_row(
    n: pypsa.Network,
    name: str,
    terms: Iterable[Sequence[Any]],
    *,
    at_most: float | None = None,
    at_least: float | None = None,
    equal_to: float | None = None,
    per: str | None = None,
    whole: bool = True,
) -> None:
    """Add a limit on exact components to ``n.meta["limits"]``, for use in ``add_components``.

    Each term is ``(kind, component, attribute, factor)``. With its kind given, a battery may share
    its name with a demand. A term holds no value of the network, such as an efficiency, so that
    edits made after ``build()`` count.

    A ``whole`` row ties the parts of one machine together ("both modes have the same size"). It
    means nothing if only some of them are active, so ``write()`` refuses that.
    """
    rows = n.meta.setdefault("limits", {})
    if name in rows:
        raise ValueError(f"there is already a limit named {name!r}")
    bounds = {"at_most": at_most, "at_least": at_least, "equal_to": equal_to}
    rows[name] = {"terms": [list(term) for term in terms], **bounds, "per": per, "whole": whole}


def _find(n: pypsa.Network, name: str) -> dict[str, list[str]]:
    """Return the components called ``name`` by kind. A machine with several modes has several."""
    found = {
        kind: [name]
        for kind in ("Generator", "Link", "Store", "Load")
        if name in n.components[kind].static.index
    }
    if name in (machines := n.meta.get("conversions", {})):
        found["Link"] = list(machines[name])
    return found


def _lookup(n: pypsa.Network, name: str, prefixes: Sequence[str]) -> tuple[str, list[list[str]]]:
    """Return the kind of ``name`` and its components: a list per region, or only the exact one."""
    found = [_find(n, name)]
    if not found[0]:
        found = [_find(n, prefix + name) for prefix in prefixes]
    kinds = sorted({kind for by_kind in found for kind in by_kind})
    if not kinds:
        names = set(n.meta.get("conversions", {})).union(
            *(n.components[kind].static.index for kind in ("Generator", "Link", "Store"))
        )
        raise ValueError(f"nothing is named {name!r}; available: {sorted(names)}")
    if kinds == ["Load"]:
        raise ValueError(f"{name!r} is a demand, which is fixed: there is nothing to limit")
    kinds = [kind for kind in kinds if kind != "Load"]
    if len(kinds) > 1:
        raise ValueError(f"{name!r} could be any of {kinds}; give them different names")
    return kinds[0], [by_kind[kinds[0]] for by_kind in found if kinds[0] in by_kind]


def _carriers(n: pypsa.Network, kind: str, name: str) -> dict[str, str]:
    """Return the carrier behind each power of a component: ``{"p0": "gas", "p1": "heat"}``."""
    static = n.components[kind].static
    buses = {f"p{col[3:]}": static.at[name, col] for col in static if col.startswith("bus")}
    return {p: n.buses.at[bus, "carrier"] for p, bus in buses.items() if bus in n.buses.index}


def _flows(
    n: pypsa.Network, kind: str, names: list[str], carrier: str | None, label: str
) -> list[tuple[str, str, str]]:
    """Return ``(kind, component, power)`` for each flow that makes up an energy term."""
    if kind == "Store":
        kind, names = "Link", [f"{name}_discharge" for name in names]
        if not set(names) <= set(n.meta.get("storage_discharge", [])):
            raise ValueError("the energy of a bare store is not defined; name its links instead")
    if carrier is None:
        rated = balance.rated_ports(n)
        return [(kind, name, rated[name] if kind == "Link" else "p") for name in names]
    flows = []
    for name in names:
        carriers = _carriers(n, kind, name)
        matches = [power for power, other in carriers.items() if other == carrier]
        if len(matches) > 1:
            raise ValueError(f"{name!r} has {carrier!r} on both sides; use its name alone")
        flows += [(kind, name, power) for power in matches]
    if not flows:
        has = sorted({c for name in names for c in _carriers(n, kind, name).values()})
        raise ValueError(f"{label!r} has no carrier {carrier!r}; it has {has}")
    return flows


def resolve(n: pypsa.Network, limit: Limit, prefixes: Sequence[str]) -> None:
    """Add the row of ``limit``, with its names replaced by the components they stand for."""
    terms: list[tuple[str, str, str, float]] = []
    try:
        if limit.per not in (None, "hour") and not isinstance(n.snapshots, pd.DatetimeIndex):
            raise ValueError(f"per={limit.per!r} needs snapshots with dates")
        for key, factor in limit.energy.items():
            name, carrier = key if isinstance(key, tuple) else (key, None)
            kind, groups = _lookup(n, name, prefixes)
            for group in groups:
                terms += [(*flow, factor) for flow in _flows(n, kind, group, carrier, name)]
        for name, factor in limit.capacity.items():
            kind, groups = _lookup(n, name, prefixes)
            nom = "e_nom" if kind == "Store" else "p_nom"
            # All modes of a machine have the same size: count the first.
            terms += [(kind, group[0], nom, factor) for group in groups]
    except ValueError as error:
        raise ValueError(f"limit {limit.name!r}: {error}") from None
    add_row(n, limit.name, terms, **limit.model_dump(include={*_SIGNS, "per"}), whole=False)


def _per_variable(n: pypsa.Network, component: str, power: str) -> float | pd.Series[Any]:
    """Return the amount of ``power`` per unit of a link's variable, which is its input."""
    if power == "p0":
        return 1.0
    attribute = {IN_USE: "p_max_pu", "p1": "efficiency"}.get(power, f"efficiency{power[1:]}")
    only = pd.Index([component])
    values = n.get_switchable_as_dense("Link", attribute, inds=only)[component]
    if power == IN_USE:  # where p_max_pu is 0, so is the input
        return (1 / values.where(values > 0)).fillna(0.0)
    return values.abs()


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
        if flows and row["per"] is None:
            hours = float(weights.sum())
            left = (left * (weights / hours)).sum("snapshot")
        elif flows and row["per"] != "hour":
            local = pd.DatetimeIndex(n.snapshots).tz_localize(None)
            dates = local.to_period(row["per"][0].upper())  # D, M, Q or Y
            period = pd.Series(dates.astype(str), index=n.snapshots, name="period")
            hours = weights.groupby(period).sum()
            left = (left * (weights / period.map(hours))).groupby(period).sum()
        if sizes:
            left = left + sum(sizes) * (1 / hours)

        for bound, sign in _SIGNS.items():
            if row[bound] is None:
                continue
            rest = row[bound] - sum(fixed)
            if flows or sizes:
                model.add_constraints(left, sign, rest / hours, name=f"Limit-{bound}-{name}")
                continue
            # Nothing left for the solver to choose (all terms fixed or inactive): check it here.
            slack = max(balance.ATOL, balance.RTOL * sum(map(abs, fixed)))
            if (sign != ">=" and rest < -slack) or (sign != "<=" and rest > slack):
                raise ValueError(
                    f"limit {name!r} cannot hold: nothing is free to vary, and the sum is "
                    f"{sum(fixed):.6g}, with {bound}={row[bound]:.6g}"
                )
