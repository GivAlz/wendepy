# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""HiGHS solver backend wrapping PyPSA/linopy."""

from typing import Any

import pypsa

from wendepy.solvers.base import SolveResult

__all__ = ["HiGHSSolver"]


class HiGHSSolver:
    """Default pure-Python solver backend using HiGHS via ``pypsa`` and ``linopy``."""

    name: str = "highs"

    def solve(self, network: pypsa.Network, **options: Any) -> SolveResult:
        """Create the linopy model if needed, solve with HiGHS, and return a ``SolveResult``."""
        model = getattr(network, "model", None)
        if model is None or len(model.variables) == 0:
            network.optimize.create_model()
        status, condition = network.optimize.solve_model(solver_name="highs", **options)
        objective = None if network.objective is None else float(network.objective)
        return SolveResult(
            status=str(status),
            termination_condition=str(condition),
            objective=objective,
            solver_name=self.name,
        )
