# SPDX-FileCopyrightText: 2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""The equation rule, which keeps models fast to solve.

Every equation touches one snapshot, or two neighbouring ones, or is one of a few others whose
number does not grow with the number of snapshots.
"""

from collections.abc import Sequence
from typing import Any

import linopy
import numpy as np
import pandas as pd
import pytest

from wendepy import (
    Block,
    Context,
    Converter,
    Demand,
    Element,
    HeatPump,
    Limit,
    ModelBuilder,
    Sink,
    Storage,
    Supply,
)


def _long_rows(model: linopy.Model, snapshots: int) -> int:
    """Count the rows that touch neither one snapshot nor two neighbouring ones.

    Rows between capacities alone are among them.
    """
    matrices = model.matrices
    when = np.full(int(matrices.vlabels.max()) + 1, -1)  # the snapshot of each variable, if any
    for _, variable in model.variables.items():
        if "snapshot" in variable.labels.dims:
            labels = variable.labels.transpose("snapshot", ...).to_numpy().reshape(snapshots, -1)
            time = np.repeat(np.arange(snapshots), labels.shape[1]).reshape(labels.shape)
            when[labels[labels >= 0]] = time[labels >= 0]
    matrix: Any = matrices.A
    matrix = matrix.tocsr()
    matrix.eliminate_zeros()
    times = when[matrices.vlabels]
    count = 0
    for start, end in zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True):
        touched = np.unique(times[matrix.indices[start:end]])
        touched = touched[touched >= 0]
        # A cyclic store couples the last snapshot with the first.
        pair = len(touched) == 2 and touched[1] - touched[0] in (1, snapshots - 1)
        count += len(touched) != 1 and not pair
    return count


class TwoModes(Element):
    """A plant that makes electricity or heat, in any mix."""

    def add_to(self, ctx: Context) -> None:
        ctx.add(Supply(name=self.name, carrier="capacity", capex=100.0))
        for carrier, ratio in (("electricity", 0.5), ("heat", 0.9)):
            outputs: dict[str, float | str] = {carrier: ratio, "capacity": -1.0}
            name = f"{self.name}_{carrier}"
            ctx.add(Converter(name=name, input="gas", outputs=outputs, rated_on="gas"))


def _count(blocks: Sequence[Block], days: int) -> int:
    snapshots = pd.date_range("2025-01-01", periods=24 * days, freq="h")
    profiles = pd.DataFrame({"temperature": 5.0 + np.arange(24 * days) % 24 / 3}, index=snapshots)
    builder = ModelBuilder(snapshots=snapshots, profiles=profiles)
    gas = Supply(name="gas", carrier="gas", marginal_cost=1.0)
    grid = Supply(name="grid", marginal_cost=9.0)
    load = Demand(name="load", value=1.0)
    builder.add(gas, grid, load)
    builder.add(*blocks)
    return _long_rows(builder.build().model, 24 * days)


PER_DAY = Limit(name="grid", energy={"grid": 1.0}, at_most=5.0, per="day")


@pytest.mark.parametrize(
    "blocks",
    [
        [Storage(name="battery", max_hours=4.0)],
        [HeatPump(name="pump", rated_on="heat")],
        [TwoModes(name="plant")],
        [*(Sink(name=s, e_sum_max=5.0) for s in ("a", "b"))],
        [Supply(name="hydro", p_min_pu=0.1, e_sum_min=1.0, e_sum_max=5.0)],
        [Limit(name="q", energy={"grid": 1.0}, at_most={"2025Q1": 5.0}, per="quarter")],
        [Limit(name="run", energy={"grid": 1.0}, capacity={"gas": 1.0}, at_most=5.0)],
        [Limit(name="hour", energy={"grid": 1.0}, at_most=5.0, per="hour")],
    ],
    ids=[
        "battery",
        "heat pump",
        "two modes",
        "yearly sinks",
        "source with limits",
        "limit per quarter",
        "limit per run",
        "limit per hour",
    ],
)
def test_long_rows_do_not_grow_with_the_snapshots(blocks: Sequence[Block]) -> None:
    assert _count(blocks, days=1) == _count(blocks, days=2)


def test_the_count_notices_rows_that_grow() -> None:
    assert _count([PER_DAY], days=2) == _count([PER_DAY], days=1) + 1
