# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for wendepy.verify.numerics."""

import math
import warnings

import linopy
import pytest

from wendepy.verify import numerics


def _tiny_model(coeff: float = 1.0, rhs: float = 10.0) -> linopy.Model:
    m = linopy.Model()
    x = m.add_variables(lower=0.0, name="x")
    y = m.add_variables(lower=0.0, name="y")
    m.add_objective(2.0 * x + 5.0 * y)
    m.add_constraints(coeff * x + y >= rhs, name="demand")
    return m


def test_ranges_and_table_report_extremes() -> None:
    report = numerics.ranges(_tiny_model(coeff=0.5, rhs=12.0))
    assert set(report) == {"matrix", "objective", "bounds", "rhs"}
    assert math.isclose(report["matrix"]["min"], 0.5)
    assert math.isclose(report["matrix"]["max"], 1.0)
    assert "demand" in report["matrix"]["min_at"]
    assert "x" in report["matrix"]["min_at"]
    assert math.isclose(report["objective"]["min"], 2.0)
    assert math.isclose(report["objective"]["max"], 5.0)
    assert report["bounds"]["min"] is None
    assert math.isclose(report["rhs"]["max"], 12.0)

    df = numerics.table(report)
    assert list(df.index) == ["matrix", "objective", "bounds", "rhs"]
    assert "ratio" in df.columns
    ratio = df.loc["matrix", "ratio"]
    assert isinstance(ratio, float)
    assert math.isclose(ratio, 2.0)


def test_warn_quiet_for_well_scaled_lp() -> None:
    report = numerics.ranges(_tiny_model(coeff=1.0, rhs=10.0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        numerics.warn(report)
    assert caught == []


def test_warn_flags_large_matrix_ratio_and_rhs() -> None:
    report = numerics.ranges(_tiny_model(coeff=1e-8, rhs=1e6))
    with pytest.warns(numerics.RangeWarning) as record:
        numerics.warn(report)
    messages = [str(w.message) for w in record]
    assert any("matrix range" in msg for msg in messages)
    assert any("rhs" in msg for msg in messages)


def test_ranges_raises_on_model_without_constraints() -> None:
    m = linopy.Model()
    m.add_variables(lower=0.0, name="x")
    with pytest.raises(ValueError, match="no constraints"):
        numerics.ranges(m)
