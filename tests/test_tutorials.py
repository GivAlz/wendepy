# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Smoke tests ensuring shipped tutorials stay runnable, well-scaled, and verified."""

import importlib.util
import logging
import math
import re
import warnings
from pathlib import Path
from types import ModuleType

import pytest

from wendepy import inputs, verify

TUTORIALS_DIR = Path(__file__).resolve().parent.parent / "tutorials"


def _load_tutorial(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_step_00_readme_shows_what_the_script_does(capsys: pytest.CaptureFixture[str]) -> None:
    folder = TUTORIALS_DIR / "step-00-how-wendepy-thinks"
    try:
        module = _load_tutorial("step_00", folder / "run.py")
    finally:
        logging.disable(logging.NOTSET)  # the script silences the solver
    printed = capsys.readouterr().out
    script = (folder / "run.py").read_text(encoding="utf-8")
    readme = (folder / "README.md").read_text(encoding="utf-8")

    # Every block of code and output in the text is in the script, in the same order.
    for language, text in (("python", script), ("text", printed)):
        blocks = re.findall(rf"```{language}\n(.*?)```", readme, flags=re.DOTALL)
        assert len(blocks) >= 6
        position = 0
        for block in blocks:
            assert block in text[position:], block
            position = text.index(block, position) + len(block)

    # The answers to the exercises.
    def cost(solar: float = 30.0, **battery: float) -> float:
        elements = [
            module.solar.model_copy(update={"p_nom": solar}),
            module.battery.model_copy(update=battery),
        ]
        return float(module.solve(*elements, module.diesel, module.village).cost)

    assert math.isclose(cost(e_nom=12.0), 0.0, abs_tol=1e-9)
    assert math.isclose(cost(efficiency_discharge=0.5), 15.0)
    assert math.isclose(cost(solar=12.0), 16.0)


def test_step_01_house_solar_tutorial() -> None:
    module = _load_tutorial("step_01_house_solar", TUTORIALS_DIR / "step-01-house-solar" / "run.py")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", verify.RangeWarning)
        baseline = module.run_part("baseline")
        solar = module.run_part("solar")
        battery = module.run_part("battery")

    assert not [w for w in caught if issubclass(w.category, verify.RangeWarning)]
    for res in (baseline, solar, battery):
        assert res.solve.ok
        assert all(ratio <= 1.0 for ratio in res.checks.values())
        assert not inputs(res.network).empty

    assert solar.cost < baseline.cost
    assert battery.cost <= solar.cost
    assert float(solar.components.loc[("Generator", "solar"), "capacity"]) > 0.0
    assert float(battery.components.loc[("Store", "battery"), "capacity"]) > 0.0


def test_step_02_power_grid_tutorial() -> None:
    module = _load_tutorial("step_02_power_grid", TUTORIALS_DIR / "step-02-power-grid" / "run.py")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", verify.RangeWarning)
        results = module.build_and_solve()

    assert not [w for w in caught if issubclass(w.category, verify.RangeWarning)]
    assert results.solve.ok
    assert all(ratio <= 1.0 for ratio in results.checks.values())
    assert results.cost > 0.0
    assert not inputs(results.network).empty
    assert float(results.components.loc[("Generator", "wind"), "capacity"]) > 0.0
    assert float(results.components.loc[("Generator", "solar"), "capacity"]) > 0.0
    assert float(results.components.loc[("Store", "battery"), "capacity"]) > 0.0
