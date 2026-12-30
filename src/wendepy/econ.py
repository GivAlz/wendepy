# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit-agnostic financial calculations for energy-system modeling.

All inputs passed to a single function must use consistent units (for example, capacity in kW
with ``capex`` in EUR/kW, energy in kWh with ``variable_cost`` in EUR/kWh). Invalid inputs and
zero denominators raise ``ValueError``.
"""

import math

HOURS_PER_YEAR = 8760

__all__ = [
    "HOURS_PER_YEAR",
    "annual_cost",
    "annualized_unit_cost",
    "crf",
    "lcoe",
]


def _require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def crf(wacc: float, lifetime: float) -> float:
    """Capital recovery factor.

    Computes ``wacc * (1 + wacc)^lifetime / ((1 + wacc)^lifetime - 1)``.
    Returns ``1 / lifetime`` when ``wacc == 0``. Uses ``log1p``/``expm1`` so tiny discount rates
    do not cancel to ``0 / 0`` and long lifetimes do not overflow.
    """
    _require_finite(wacc, "wacc")
    if wacc < 0:
        raise ValueError(f"wacc must be >= 0, got {wacc}")
    _require_finite(lifetime, "lifetime")
    if lifetime <= 0:
        raise ValueError(f"lifetime must be > 0, got {lifetime}")
    if wacc == 0:
        return 1.0 / lifetime
    return wacc / -math.expm1(-lifetime * math.log1p(wacc))


def annualized_unit_cost(capex: float, opex_fix: float, wacc: float, lifetime: float) -> float:
    """Annualized cost per unit of capacity per year: ``capex * crf(wacc, lifetime) + opex_fix``."""
    _require_finite(capex, "capex")
    _require_finite(opex_fix, "opex_fix")
    return capex * crf(wacc, lifetime) + opex_fix


def annual_cost(
    capacity: float,
    capex: float,
    opex_fix: float,
    wacc: float,
    lifetime: float,
    *,
    variable_cost: float = 0.0,
    output: float = 0.0,
) -> float:
    """Total annualized cost for one technology.

    Computes ``annualized_unit_cost(capex, opex_fix, wacc, lifetime) * capacity
    + variable_cost * output``.
    """
    _require_finite(capacity, "capacity")
    _require_finite(variable_cost, "variable_cost")
    _require_finite(output, "output")
    return annualized_unit_cost(capex, opex_fix, wacc, lifetime) * capacity + variable_cost * output


def lcoe(total_cost: float, total_generation: float) -> float:
    """Levelized cost of energy: ``total_cost / total_generation``."""
    _require_finite(total_cost, "total_cost")
    _require_finite(total_generation, "total_generation")
    if total_generation <= 0:
        raise ValueError(f"total_generation must be > 0, got {total_generation}")
    return total_cost / total_generation
