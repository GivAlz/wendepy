# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Smoke tests ensuring shipped tutorials stay runnable and verified."""

import importlib.util
from pathlib import Path

from wendepy import inputs

TUTORIAL_PATH = (
    Path(__file__).resolve().parent.parent / "tutorials" / "step-01-single-node" / "run.py"
)


def test_step_01_single_node_tutorial() -> None:
    spec = importlib.util.spec_from_file_location("step_01_single_node", TUTORIAL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    results = module.build_and_solve()
    assert results.solve.ok
    assert all(ratio <= 1.0 for ratio in results.checks.values())
    assert results.cost > 0.0
    assert not inputs(results.network).empty
    assert float(results.components.loc[("Generator", "solar"), "capacity"]) >= 0.0
    assert float(results.components.loc[("Store", "battery"), "capacity"]) > 0.0
