# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for wendepy.econ."""

import math

import pytest

from wendepy import econ


def test_crf_zero_wacc() -> None:
    assert math.isclose(econ.crf(0.0, 20.0), 0.05)


def test_crf_standard_and_extreme_values() -> None:
    wacc, lifetime = 0.07, 25.0
    expected = wacc * (1 + wacc) ** lifetime / ((1 + wacc) ** lifetime - 1)
    assert math.isclose(econ.crf(wacc, lifetime), expected, rel_tol=1e-12)
    # Tiny WACC stays accurate near 1 / N without 0 / 0 cancellation.
    assert math.isclose(econ.crf(1e-12, 20.0), 1.0 / 20.0, rel_tol=1e-9)
    # Very long lifetime converges to WACC without overflow.
    assert math.isclose(econ.crf(0.05, 500.0), 0.05, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("wacc", "lifetime"),
    [
        (-0.01, 20.0),
        (math.nan, 20.0),
        (math.inf, 20.0),
        (0.05, 0.0),
        (0.05, -10.0),
        (0.05, math.nan),
        (0.05, math.inf),
    ],
)
def test_crf_rejects_invalid_inputs(wacc: float, lifetime: float) -> None:
    with pytest.raises(ValueError):
        econ.crf(wacc, lifetime)


def test_annualized_unit_cost_and_annual_cost() -> None:
    unit = econ.annualized_unit_cost(capex=1000.0, opex_fix=25.0, wacc=0.0, lifetime=20.0)
    assert math.isclose(unit, 75.0)
    fixed_only = econ.annual_cost(
        capacity=10.0, capex=1000.0, opex_fix=25.0, wacc=0.0, lifetime=20.0
    )
    assert math.isclose(fixed_only, 750.0)
    total = econ.annual_cost(
        capacity=10.0,
        capex=1000.0,
        opex_fix=25.0,
        wacc=0.0,
        lifetime=20.0,
        variable_cost=0.05,
        output=2000.0,
    )
    assert math.isclose(total, 850.0)


def test_lcoe() -> None:
    assert math.isclose(econ.lcoe(500.0, 10_000.0), 0.05)
    with pytest.raises(ValueError):
        econ.lcoe(500.0, 0.0)
    with pytest.raises(ValueError):
        econ.lcoe(500.0, -10.0)
