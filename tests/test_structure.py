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

from wendepy import Block, DemandSpec, Limit, ModelBuilder, SinkSpec, StorageSpec, TechnologySpec
from wendepy.blocks import (
    Context,
    Conversion,
    ConversionBlock,
    HeatPump,
    Mode,
    PowerBlock,
    StorageBlock,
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


class TwoModes(Conversion):
    """A plant that makes electricity or heat."""

    def modes(self, ctx: Context) -> Sequence[Mode]:
        return [
            Mode("gas", {"electricity": 0.5}, name="power"),
            Mode("gas", {"heat": 0.9}, name="heat"),
        ]


def _count(blocks: Sequence[Block], days: int) -> int:
    snapshots = pd.date_range("2025-01-01", periods=24 * days, freq="h")
    profiles = pd.DataFrame({"temperature": 5.0 + np.arange(24 * days) % 24 / 3}, index=snapshots)
    builder = ModelBuilder(snapshots=snapshots, profiles=profiles)
    gas = TechnologySpec(name="gas", carrier="gas", marginal_cost=1.0)
    grid = TechnologySpec(name="grid", marginal_cost=9.0)
    load = DemandSpec(name="load", value=1.0)
    builder.add(PowerBlock(technologies=[gas, grid], demands=[load]))
    for block in blocks:
        builder.add(block)
    return _long_rows(builder.build().model, 24 * days)


PER_DAY = Limit(name="grid", energy={"grid": 1.0}, at_most=5.0, per="day")


@pytest.mark.parametrize(
    "blocks",
    [
        [StorageBlock(storages=[StorageSpec(name="battery", max_hours=4.0)])],
        [ConversionBlock(conversions=[HeatPump(name="pump", rated_on="heat")])],
        [ConversionBlock(conversions=[TwoModes(name="plant", rated_on="gas")])],
        [PowerBlock(sinks=[SinkSpec(name=s, e_sum_max=5.0) for s in ("a", "b")])],
        [Limit(name="run", energy={"grid": 1.0}, capacity={"gas": 1.0}, at_most=5.0)],
        [Limit(name="hour", energy={"grid": 1.0}, at_most=5.0, per="hour")],
    ],
    ids=["battery", "heat pump", "modes", "yearly sinks", "limit per run", "limit per hour"],
)
def test_long_rows_do_not_grow_with_the_snapshots(blocks: Sequence[Block]) -> None:
    assert _count(blocks, days=1) == _count(blocks, days=2)


def test_the_count_notices_rows_that_grow() -> None:
    assert _count([PER_DAY], days=2) == _count([PER_DAY], days=1) + 1
