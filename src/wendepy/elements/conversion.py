# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Machines that turn one carrier into others.

A machine is a ``Conversion``: its size and costs, its input, plus one method, ``ratios()``, that
says how much comes out per unit that goes in. To add a machine, write a subclass with your own
formula in ``ratios()``.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, TypeVar

import numpy as np
import pandas as pd
from pydantic import Field

from wendepy.elements.base import Asset, Context
from wendepy.specs import Source

__all__ = ["Conversion", "Converter", "HeatPump"]

T = TypeVar("T", float, "pd.Series[Any]")


class Conversion(Asset):
    """A machine that turns ``input`` into other carriers. Subclasses implement ``ratios()``.

    ``rated_on`` names the carrier that ``p_nom``, ``capex``, ``opex_fix`` and ``marginal_cost``
    refer to. It defaults to the output, and must be given if there are several. ``availability``
    is the share of the capacity that can be used: a number or the name of an hourly profile.
    """

    input: str
    rated_on: str | None = None
    availability: float | str = 1.0

    @abstractmethod
    def ratios(self, ctx: Context) -> Mapping[str, float | pd.Series[Any]]:
        """Return what comes out per unit of ``input``: ``{"heat": 0.9}``.

        A ratio is a number or an hourly series. A negative ratio is a further input. The first
        output is the main one.

        Ratios are computed before the solve, so they may depend on weather or time but not on how
        hard the machine runs. For efficiency that changes with load, or a machine that is on or
        off, write a ``Block``.

        A machine that can run in several ways is an ``Element``. Make its capacity a node: a
        ``Supply`` of ``"plant capacity"`` has the size, the cost and the hourly profile, and each
        way is a ``Converter`` that also uses it, ``outputs={"heat": 0.9, "plant capacity": -1.0}``
        with ``rated_on="gas"``.
        """

    def add_to(self, ctx: Context) -> None:
        """Add one link, sized on the ``rated_on`` carrier."""
        name = ctx.name(self.name)
        available: float | pd.Series[Any] = (
            ctx.profile(self.availability)
            if isinstance(self.availability, str)
            else self.availability
        )
        if not (np.isfinite(np.asarray(available)).all() and (np.asarray(available) >= 0).all()):
            raise ValueError(f"{self.name}: availability must be finite and not negative")

        ratios = self.ratios(ctx)
        rated_on, rated = self._rated_flow(ratios)
        origin = (
            ctx.origin(self, "outputs")
            if "outputs" in type(self).model_fields
            else Source(dataset=f"computed by {type(self).__name__}")
        )
        ports: dict[str, Any] = {}
        for i, (carrier, ratio) in enumerate(ratios.items(), start=1):
            ports[f"bus{i}"] = ctx.bus(carrier)
            ports["efficiency" if i == 1 else f"efficiency{i}"] = ratio
            ctx.record(self, f"{carrier} per {self.input}", _describe(ratio), origin)
        if self.rated_on is None:
            ctx.record(self, "rated_on", rated_on, ctx.origin(self, "rated_on"))
        # PyPSA limits the input: input <= p_nom * p_max_pu. We want to limit the rated flow,
        # input * rated <= p_nom * available. Dividing by `rated` in p_max_pu keeps p_nom, and the
        # cost per unit of it, in rated units.
        ctx.builder.add_component(
            "Link",
            name,
            bus0=ctx.bus(self.input),
            carrier=self.input,
            p_nom=self.p_nom,
            p_nom_extendable=self.p_nom_extendable,
            p_nom_min=self.p_nom_min,
            p_nom_max=self.p_nom_max,
            p_max_pu=available / rated,
            marginal_cost=self.marginal_cost * rated if self.marginal_cost else 0.0,
            capital_cost=self.annualized_capital_cost(),
            **ports,
        )
        port = f"p{[self.input, *ratios].index(rated_on)}"
        ctx.builder.network.meta.setdefault("conversions", {})[name] = port

    def _rated_flow(
        self, ratios: Mapping[str, float | pd.Series[Any]]
    ) -> tuple[str, float | pd.Series[Any]]:
        """Return the rated carrier and its flow per unit of input, after checking the ratios."""
        if not ratios or self.input in ratios:
            raise ValueError(f"{self.name}: needs outputs that differ from its input")
        for carrier, ratio in ratios.items():
            if not np.isfinite(np.asarray(ratio)).all():
                raise ValueError(f"{self.name}: {carrier!r} per {self.input!r} must be finite")
        first_carrier, first_ratio = next(iter(ratios.items()))
        if not np.all(np.asarray(first_ratio) >= 0):
            raise ValueError(
                f"{self.name}: the first output ({first_carrier!r}) must be non-negative; "
                "list the main output before any negative auxiliary inputs"
            )
        rated_on = self.rated_on
        if rated_on is None:
            if len(ratios) > 1:
                raise ValueError(
                    f"{self.name}: set rated_on to one of {[self.input, *ratios]}, the "
                    "carrier that its capacity and costs refer to"
                )
            rated_on = first_carrier
        if rated_on == self.input:
            return rated_on, 1.0
        if rated_on not in ratios:
            raise ValueError(
                f"{self.name}: rated_on {rated_on!r} is not one of {[self.input, *ratios]}"
            )
        rated = ratios[rated_on]
        if not np.all(np.asarray(rated) > 0):
            raise ValueError(
                f"{self.name}: {rated_on!r} per {self.input!r} must be above 0, as the capacity is "
                "rated on it; use availability for hours in which the machine cannot run"
            )
        return rated_on, rated


class Converter(Conversion):
    """A machine with fixed inputs and outputs: a boiler, a power plant, an electrolyzer.

    ``outputs`` maps each carrier to its amount per unit of ``input``: a number or the name of an
    hourly profile.
    """

    # Each output gets a row of its own, "heat per gas".
    _not_recorded: ClassVar[tuple[str, ...]] = (*Conversion._not_recorded, "outputs")

    outputs: dict[str, float | str]

    def ratios(self, ctx: Context) -> Mapping[str, float | pd.Series[Any]]:
        """Return the outputs, with profile names replaced by their hourly values."""
        return {k: ctx.profile(v) if isinstance(v, str) else v for k, v in self.outputs.items()}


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

    def ratios(self, ctx: Context) -> Mapping[str, float | pd.Series[Any]]:
        """Return the heat per unit of electricity: the COP of each hour."""
        return {self.output: self.cop(ctx.profile(self.temperature))}


def _describe(value: float | pd.Series[Any]) -> float | str:
    """Return a ratio as the provenance table shows it."""
    if isinstance(value, pd.Series):
        return f"hourly, {value.min():.4g} to {value.max():.4g}"
    return value
