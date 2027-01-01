# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Machines that turn one carrier into others, and the block that adds them to a model.

A machine is a ``Conversion``: its size and costs, plus one method, ``modes()``, that says how much
comes out per unit that goes in. ``ConversionBlock`` does everything else. To add a machine, write
a subclass with your own formula in ``modes()``.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import linopy
import numpy as np
import pandas as pd
from pydantic import Field

from wendepy.blocks.power import _scale
from wendepy.builder import ModelBuilder
from wendepy.specs import Asset

__all__ = ["Context", "Conversion", "ConversionBlock", "Converter", "HeatPump", "Mode"]

T = TypeVar("T", float, "pd.Series[Any]")


@dataclass(frozen=True)
class Context:
    """What a machine can look up while it computes its modes."""

    builder: ModelBuilder
    region: str

    def profile(self, key: str) -> pd.Series[Any]:
        """Return an hourly profile, preferring the one of this region (``region:key``)."""
        return self.builder.profile(self.region, key)


@dataclass(frozen=True)
class Mode:
    """One way of running a machine: what comes out per unit of ``input``.

    A ratio is a number or an hourly series. A negative ratio is a further input. The first output
    is the main one. ``name`` is needed only if the machine has several modes.
    """

    input: str
    outputs: Mapping[str, float | pd.Series[Any]]
    name: str = ""


class Conversion(Asset):
    """A machine with one size and one or more modes. Subclasses implement ``modes()``.

    ``rated_on`` names the carrier that ``p_nom``, ``capex``, ``opex_fix`` and ``marginal_cost``
    refer to. It defaults to the output, and must be given if there are several. ``availability``
    is the share of the capacity that can be used: a number or the name of an hourly profile.
    """

    rated_on: str | None = None
    availability: float | str = 1.0

    @abstractmethod
    def modes(self, ctx: Context) -> Sequence[Mode]:
        """Return the ways this machine can run. They share its capacity, in any mix.

        Ratios are computed before the solve, so they may depend on weather or time but not on how
        hard the machine runs. Modes cannot express that either: any mode may use the whole
        capacity, so the solver would always pick the best one. For efficiency that changes with
        load, or a machine that is on or off, write a ``Block``.
        """


class Converter(Conversion):
    """A machine with fixed inputs and outputs: a boiler, a power plant, an electrolyzer.

    ``outputs`` maps each carrier to its amount per unit of ``input``: a number or the name of an
    hourly profile.
    """

    input: str
    outputs: dict[str, float | str]

    def modes(self, ctx: Context) -> Sequence[Mode]:
        """Return the only mode, with profile names replaced by their hourly values."""
        ratios = {k: ctx.profile(v) if isinstance(v, str) else v for k, v in self.outputs.items()}
        return [Mode(self.input, ratios)]


class HeatPump(Conversion):
    """An air-source heat pump whose efficiency (COP) follows the outdoor temperature.

    ``rated_on`` has no default, because it changes the result. With ``"electricity"`` the
    compressor is the limit, and the heat it can give rises and falls with the COP. With ``"heat"``
    the pump gives at most its rated heat, whatever the weather.

    The COP is the fit of Ruhnau et al. (2019), https://doi.org/10.1038/s41597-019-0199-y. The
    water supply (sink) temperature follows ``sink_temperature - sink_slope * outdoor`` (all in
    degrees Celsius). By default ``sink_temperature=40.0`` and ``sink_slope=1.0`` match Ruhnau's
    radiator heating curve; set ``sink_temperature=30.0, sink_slope=0.5`` for floor heating, or
    ``sink_slope=0.0`` for a constant supply temperature.
    """

    rated_on: str
    temperature: str = "temperature"
    input: str = "electricity"
    output: str = "heat"
    sink_temperature: float = Field(default=40.0, allow_inf_nan=False)
    sink_slope: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    min_difference: float = Field(default=15.0, ge=0.0, le=90.0, allow_inf_nan=False)
    correction: float = Field(default=0.85, gt=0.0, allow_inf_nan=False)

    def cop(self, outdoor: T) -> T:
        """Return the heat delivered per unit of electricity at an outdoor temperature."""
        if not np.isfinite(np.asarray(outdoor)).all():
            raise ValueError(f"{self.name}: outdoor temperature must be finite")
        sink: Any = self.sink_temperature - self.sink_slope * outdoor
        gap: Any = np.maximum(sink - outdoor, self.min_difference)
        if not np.all(gap <= 90.0):  # where the fitted parabola turns and would rise again
            raise ValueError(f"{self.name}: outdoor temperature too low for the COP formula")
        cop: T = self.correction * (6.08 - 0.09 * gap + 0.0005 * gap**2)
        return cop

    def modes(self, ctx: Context) -> Sequence[Mode]:
        """Return the only mode: electricity to heat at the COP of each hour."""
        return [Mode(self.input, {self.output: self.cop(ctx.profile(self.temperature))})]


def _describe(value: float | pd.Series[Any]) -> float | str:
    """Return a ratio as the provenance table shows it."""
    if isinstance(value, pd.Series):
        return f"hourly, {value.min():.4g} to {value.max():.4g}"
    return value


class ConversionBlock:
    """Adds one link per mode of each machine in every region, sized on the ``rated_on`` carrier."""

    def __init__(self, *, conversions: Sequence[Conversion] = ()) -> None:
        self.conversions = tuple(conversions)

    def add_components(self, builder: ModelBuilder) -> None:
        """Register links and provenance records for every region."""
        for region in builder.regions.nodes:
            for machine in self.conversions:
                self._add(builder, region, machine)

    def _add(self, builder: ModelBuilder, region: str, machine: Conversion) -> None:
        n = builder.network
        weight = builder.regions.weight(region)
        name = builder.component_name(region, machine.name)
        available: float | pd.Series[Any] = (
            builder.profile(region, machine.availability)
            if isinstance(machine.availability, str)
            else machine.availability
        )
        if not (np.isfinite(np.asarray(available)).all() and (np.asarray(available) >= 0).all()):
            raise ValueError(f"{machine.name}: availability must be finite and not negative")

        modes = list(machine.modes(Context(builder, region)))
        if not modes or (
            len(modes) > 1 and len({m.name.strip() for m in modes} - {""}) < len(modes)
        ):
            raise ValueError(
                f"{machine.name}: needs at least one mode, and unique names if several"
            )

        resolved = [(mode, *_rated_flow(machine, mode)) for mode in modes]
        rated_carriers = {rated_on for _, rated_on, _ in resolved}
        if len(rated_carriers) > 1:
            raise ValueError(
                f"{machine.name}: modes have different outputs ({sorted(rated_carriers)}); "
                "set rated_on to one shared carrier"
            )

        links: list[str] = []
        for mode, rated_on, rated in resolved:
            link = f"{name}_{mode.name.strip()}" if len(modes) > 1 else name
            ports: dict[str, Any] = {}
            for i, (carrier, ratio) in enumerate(mode.outputs.items(), start=1):
                ports[f"bus{i}"] = builder.ensure_bus(region, carrier)
                ports["efficiency" if i == 1 else f"efficiency{i}"] = ratio
                builder.record(
                    link, f"{carrier} per {mode.input}", _describe(ratio), machine.source
                )
            # PyPSA limits the input: input <= p_nom * p_max_pu. We want to limit the rated flow,
            # input * rated <= p_nom * available. Dividing by `rated` in p_max_pu keeps p_nom, and
            # the cost per unit of it, in rated units.
            builder.add_component(
                "Link",
                link,
                bus0=builder.ensure_bus(region, mode.input),
                carrier=mode.input,
                p_nom=machine.p_nom * weight,
                p_nom_extendable=machine.p_nom_extendable,
                p_nom_min=machine.p_nom_min * weight,
                p_nom_max=_scale(machine.p_nom_max, weight),
                p_max_pu=available / rated,
                marginal_cost=machine.marginal_cost * rated if machine.marginal_cost else 0.0,
                # The modes are one machine: pay for it once.
                capital_cost=0.0 if links else machine.annualized_capital_cost(),
                **ports,
            )
            builder.record(link, "rated_on", rated_on, machine.source)
            links.append(link)
        n.meta.setdefault("conversions", []).extend(links)
        if len(links) > 1:
            n.meta.setdefault("shared_capacity", {})[name] = links

        for key in ("capex", "opex_fix", "marginal_cost", "lifetime", "wacc", "availability"):
            builder.record(name, key, getattr(machine, key), machine.source)
        # Whatever else a machine defines, built in or not. Text keeps the table exportable.
        for key in type(machine).model_fields:
            if key not in Conversion.model_fields:
                value = getattr(machine, key)
                plain = isinstance(value, (bool, int, float, str))
                builder.record(name, key, value if plain else str(value), machine.source)
        builder.record(name, "p_nom", machine.p_nom * weight, machine.source)
        builder.record(name, "p_nom_max", _scale(machine.p_nom_max, weight), machine.source)

    def add_constraints(self, builder: ModelBuilder, model: linopy.Model) -> None:
        """Make the modes of each machine share one capacity."""
        n = builder.network
        for region in builder.regions.nodes:
            for machine in self.conversions:
                name = builder.component_name(region, machine.name)
                links = n.meta.get("shared_capacity", {}).get(name)
                if links is None:  # one mode: the limit of its link is enough
                    continue
                extendable = n.links.loc[links, "p_nom_extendable"]
                if extendable.nunique() > 1:
                    raise ValueError(
                        f"{name}: modes sharing capacity must all be extendable or all fixed"
                    )
                # input / p_max_pu is the capacity a mode uses. Where p_max_pu is 0 its input is 0.
                limit = n.get_switchable_as_dense("Link", "p_max_pu")[links]
                weight = (1 / limit.where(limit > 0)).fillna(0.0)
                used = (model.variables["Link-p"].sel(name=links) * weight).sum("name")
                if bool(extendable.iloc[0]):
                    size = model.variables["Link-p_nom"]
                    model.add_constraints(
                        used - size.sel(name=links[0], drop=True) <= 0,
                        name=f"Conversion-shared-{name}",
                    )
                    for other in links[1:]:
                        model.add_constraints(
                            size.at[other] - size.at[links[0]] == 0,
                            name=f"Conversion-one-size-{other}",
                        )
                else:
                    p_noms = n.links.loc[links, "p_nom"]
                    if p_noms.nunique() > 1:
                        raise ValueError(
                            f"{name}: fixed modes sharing capacity must have equal p_nom"
                        )
                    model.add_constraints(
                        used <= float(p_noms.iloc[0]),
                        name=f"Conversion-shared-{name}",
                    )


def _rated_flow(machine: Conversion, mode: Mode) -> tuple[str, float | pd.Series[Any]]:
    """Return the rated carrier and its flow per unit of input, after checking the mode."""
    if not mode.outputs or mode.input in mode.outputs:
        raise ValueError(f"{machine.name}: a mode needs outputs that differ from its input")
    for carrier, ratio in mode.outputs.items():
        if not np.isfinite(np.asarray(ratio)).all():
            raise ValueError(f"{machine.name}: {carrier!r} per {mode.input!r} must be finite")
    first_carrier, first_ratio = next(iter(mode.outputs.items()))
    if not np.all(np.asarray(first_ratio) >= 0):
        raise ValueError(
            f"{machine.name}: the first output ({first_carrier!r}) must be non-negative; "
            "list the main output before any negative auxiliary inputs"
        )
    rated_on = machine.rated_on
    if rated_on is None:
        if len(mode.outputs) > 1:
            raise ValueError(
                f"{machine.name}: set rated_on to one of {[mode.input, *mode.outputs]}, the "
                "carrier that its capacity and costs refer to"
            )
        rated_on = next(iter(mode.outputs))
    if rated_on == mode.input:
        return rated_on, 1.0
    if rated_on not in mode.outputs:
        raise ValueError(f"{machine.name}: rated_on {rated_on!r} is not part of mode {mode}")
    rated = mode.outputs[rated_on]
    if not np.all(np.asarray(rated) > 0):
        raise ValueError(
            f"{machine.name}: {rated_on!r} per {mode.input!r} must be above 0, as the capacity is "
            "rated on it; use availability for hours in which the machine cannot run"
        )
    return rated_on, rated
