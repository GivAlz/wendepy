# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Solver protocol, result container, and backend registry with entry-point discovery."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, Protocol, runtime_checkable

import pypsa

ENTRY_POINT_GROUP = "wendepy.solvers"

__all__ = [
    "ENTRY_POINT_GROUP",
    "SolveResult",
    "Solver",
    "available_solvers",
    "get_solver",
    "register_solver",
    "solve",
]


@dataclass(frozen=True)
class SolveResult:
    """Summary returned by a solver backend after optimizing a network."""

    status: str
    termination_condition: str
    objective: float | None
    solver_name: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Return ``True`` when the solver finished with an optimal solution."""
        return self.status == "ok" and self.termination_condition == "optimal"


@runtime_checkable
class Solver(Protocol):
    """Protocol implemented by built-in and external ``wendepy`` solver backends."""

    name: str

    def solve(self, network: pypsa.Network, **options: Any) -> SolveResult:
        """Optimize ``network`` in place and return a ``SolveResult``."""
        ...


_REGISTRY: dict[str, Callable[[], Solver]] = {}


def register_solver(name: str, factory: Callable[[], Solver]) -> None:
    """Register a solver factory under ``name``."""
    _REGISTRY[name] = factory


def _discover() -> dict[str, Callable[[], Solver]]:
    factories = dict(_REGISTRY)
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        if ep.name not in factories:
            factories[ep.name] = ep.load
    return factories


def available_solvers() -> tuple[str, ...]:
    """Return sorted names of all registered and entry-point-discovered solver backends."""
    return tuple(sorted(_discover()))


def get_solver(name: str = "highs") -> Solver:
    """Instantiate and return the solver backend registered under ``name``."""
    factories = _discover()
    if name not in factories:
        available = ", ".join(sorted(factories)) or "(none)"
        raise KeyError(f"Unknown solver backend {name!r}; available: {available}")
    return factories[name]()


def solve(
    network: pypsa.Network,
    *,
    backend: str | Solver = "highs",
    **options: Any,
) -> SolveResult:
    """Optimize ``network`` using a registered backend name or a ``Solver`` instance."""
    solver = get_solver(backend) if isinstance(backend, str) else backend
    return solver.solve(network, **options)
