# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Pluggable solver backends and entry-point discovery."""

from wendepy.solvers.base import (
    Solver,
    SolveResult,
    available_solvers,
    get_solver,
    register_solver,
    solve,
)
from wendepy.solvers.highs import HiGHSSolver

register_solver("highs", HiGHSSolver)

__all__ = [
    "HiGHSSolver",
    "SolveResult",
    "Solver",
    "available_solvers",
    "get_solver",
    "register_solver",
    "solve",
]
