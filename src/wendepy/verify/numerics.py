# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Pre-solve numerical range diagnostics for any ``linopy.Model``.

``ranges()`` inspects the smallest and largest absolute finite nonzero values in the constraint
matrix, objective coefficients, variable bounds, and right-hand sides, naming the constraint and
variable where each sits. ``warn()`` emits ``RangeWarning`` when a range exceeds the configured
thresholds.
"""

import warnings
from typing import Any

import linopy
import numpy as np
import pandas as pd

MATRIX_RATIO: float = 1e6
LARGEST: float = 10**4.5

__all__ = [
    "LARGEST",
    "MATRIX_RATIO",
    "RangeWarning",
    "ranges",
    "table",
    "warn",
]


class RangeWarning(UserWarning):
    """Issued when a linear program range exceeds its configured numerical threshold."""


def _where(store: Any, label: Any) -> str:
    """Format a constraint or variable label as ``name[dim=value, ...]``."""
    name, coords = store.get_label_position(int(label))
    return f"{name}[{', '.join(f'{k}={v}' for k, v in coords.items())}]"


def _extremes(values: np.ndarray[Any, Any], where: Any) -> dict[str, Any]:
    """Return min/max absolute finite nonzero entries of ``values`` and their locations."""
    size = np.abs(values)
    (kept,) = np.nonzero(np.isfinite(size) & (size > 0))
    if not kept.size:
        return {"min": None, "max": None, "min_at": None, "max_at": None}
    low = kept[int(np.argmin(size[kept]))]
    high = kept[int(np.argmax(size[kept]))]
    return {
        "min": float(size[low]),
        "max": float(size[high]),
        "min_at": where(low),
        "max_at": where(high),
    }


def ranges(m: linopy.Model) -> dict[str, dict[str, Any]]:
    """Inspect matrix, objective, bounds, and RHS ranges of ``m``.

    Returns a JSON-serializable dict with keys ``"matrix"``, ``"objective"``, ``"bounds"``, and
    ``"rhs"``. Each entry has ``"min"``, ``"max"``, ``"min_at"``, and ``"max_at"`` (or ``None``
    when no finite nonzero entry exists). Raises ``ValueError`` if ``m`` has no constraints.
    """
    mat = m.matrices
    if mat.A is None:
        raise ValueError("the model has no constraints")
    a = mat.A.tocoo()
    rows, cols = mat.clabels, mat.vlabels
    cons, var = m.constraints, m.variables
    nvars = len(cols)
    return {
        "matrix": _extremes(
            a.data,
            lambda i: f"{_where(cons, rows[a.row[i]])} x {_where(var, cols[a.col[i]])}",
        ),
        "objective": _extremes(mat.c, lambda i: _where(var, cols[i])),
        "bounds": _extremes(
            np.concatenate([mat.lb, mat.ub]),
            lambda i: _where(var, cols[i % nvars]),
        ),
        "rhs": _extremes(mat.b, lambda i: _where(cons, rows[i])),
    }


def table(report: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Format a ``ranges()`` report as a DataFrame with a ``ratio`` (``max / min``) column."""
    df = pd.DataFrame(report).T
    df.insert(2, "ratio", df["max"] / df["min"])
    return df


def warn(
    report: dict[str, dict[str, Any]],
    *,
    matrix_ratio: float = MATRIX_RATIO,
    largest: float = LARGEST,
) -> None:
    """Emit a ``RangeWarning`` for each range in ``report`` exceeding its threshold."""
    matrix = report["matrix"]
    if matrix["min"] is not None and matrix["max"] / matrix["min"] > matrix_ratio:
        warnings.warn(
            f"matrix range {matrix['max'] / matrix['min']:.3g} above limit {matrix_ratio:.3g}:"
            f" smallest {matrix['min']:.3g} at {matrix['min_at']},"
            f" largest {matrix['max']:.3g} at {matrix['max_at']}",
            RangeWarning,
            stacklevel=2,
        )
    for name in ("bounds", "rhs"):
        entry = report[name]
        if entry["max"] is not None and entry["max"] > largest:
            warnings.warn(
                f"{name}: largest {entry['max']:.3g} above limit {largest:.3g}"
                f" at {entry['max_at']}",
                RangeWarning,
                stacklevel=2,
            )
