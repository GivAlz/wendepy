# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Validated, source-agnostic specifications for energy-system components and regions."""

from __future__ import annotations

import math
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from wendepy import econ

__all__ = [
    "Asset",
    "DemandSpec",
    "RegionGraph",
    "SinkSpec",
    "Source",
    "StorageSpec",
    "TechnologySpec",
]


class Source(BaseModel):
    """Provenance record attached to a model input parameter or component specification."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    ref: str = ""
    note: str = ""


class Asset(BaseModel):
    """What everything with a size and a price has in common."""

    model_config = ConfigDict(frozen=True)

    name: str
    capex: float = Field(default=0.0, ge=0.0)
    opex_fix: float = Field(default=0.0, ge=0.0)
    marginal_cost: float = 0.0
    lifetime: float = Field(default=25.0, gt=0.0)
    wacc: float = Field(default=0.07, ge=0.0)
    p_nom: float = Field(default=0.0, ge=0.0)
    p_nom_extendable: bool = True
    p_nom_min: float = Field(default=0.0, ge=0.0)
    p_nom_max: float = Field(default=math.inf, gt=0.0)
    source: Source | None = None

    @model_validator(mode="after")
    def _validate_asset(self) -> Self:
        if not self.name.strip():
            raise ValueError("name must be non-empty")
        if self.p_nom_min > self.p_nom_max:
            raise ValueError(
                f"p_nom_min ({self.p_nom_min}) cannot exceed p_nom_max ({self.p_nom_max})"
            )
        return self

    def annualized_capital_cost(self) -> float:
        """Return annualized fixed cost per unit of capacity via ``wendepy.econ``."""
        return econ.annualized_unit_cost(self.capex, self.opex_fix, self.wacc, self.lifetime)


class TechnologySpec(Asset):
    """Specification for a dispatchable or variable generation technology."""

    carrier: str = "electricity"
    efficiency: float = Field(default=1.0, gt=0.0)
    profile: str | None = None


class StorageSpec(BaseModel):
    """Specification for a carrier-agnostic energy storage asset with charge/discharge links.

    Power (``p_nom``, ``p_nom_max``, ``capex_power``, ``max_hours``) is rated on the carrier side:
    a 1 kW battery delivers 1 kW and, with ``symmetric_power``, draws at most 1 kW to charge. Energy
    (``e_nom``) is what the store holds.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    carrier: str = "electricity"
    capex_energy: float = Field(default=0.0, ge=0.0)
    opex_fix_energy: float = Field(default=0.0, ge=0.0)
    capex_power: float = Field(default=0.0, ge=0.0)
    opex_fix_power: float = Field(default=0.0, ge=0.0)
    lifetime: float = Field(default=15.0, gt=0.0)
    wacc: float = Field(default=0.07, ge=0.0)
    efficiency_charge: float = Field(default=1.0, gt=0.0, le=1.0)
    efficiency_discharge: float = Field(default=1.0, gt=0.0, le=1.0)
    standing_loss: float = Field(default=0.0, ge=0.0, lt=1.0)
    e_cyclic: bool = True
    e_initial: float = Field(default=0.0, ge=0.0)
    e_nom: float = Field(default=0.0, ge=0.0)
    e_nom_extendable: bool = True
    e_nom_max: float = Field(default=math.inf, gt=0.0)
    p_nom: float = Field(default=0.0, ge=0.0)
    p_nom_extendable: bool = True
    p_nom_max: float = Field(default=math.inf, gt=0.0)
    symmetric_power: bool = True
    max_hours: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    source: Source | None = None

    @model_validator(mode="after")
    def _validate_name(self) -> StorageSpec:
        if not self.name.strip():
            raise ValueError("name must be non-empty")
        return self

    def annualized_energy_cost(self) -> float:
        """Return annualized fixed cost per unit of energy capacity."""
        return econ.annualized_unit_cost(
            self.capex_energy, self.opex_fix_energy, self.wacc, self.lifetime
        )

    def annualized_power_cost(self) -> float:
        """Return annualized fixed cost per unit of power capacity."""
        return econ.annualized_unit_cost(
            self.capex_power, self.opex_fix_power, self.wacc, self.lifetime
        )


class DemandSpec(BaseModel):
    """Specification for a constant or profile-shaped demand load."""

    model_config = ConfigDict(frozen=True)

    name: str
    carrier: str = "electricity"
    value: float = Field(default=1.0, ge=0.0)
    profile: str | None = None
    source: Source | None = None

    @model_validator(mode="after")
    def _validate_name(self) -> DemandSpec:
        if not self.name.strip():
            raise ValueError("name must be non-empty")
        return self


class SinkSpec(BaseModel):
    """A place where a carrier may leave the model, in the hours the solver picks.

    The same piece is a CO2 cap (``e_sum_max``), a CO2 price (``marginal_cost=80``), an export
    (``marginal_cost=-50``) or wasted heat (all defaults).

    ``marginal_cost`` is paid per unit taken, as in the other specs: negative means income.
    ``p_nom_max`` limits the power in every hour. ``e_sum_max`` limits the total over all snapshots,
    each counted with the hours it stands for. With several regions, both are split by region
    weight, and each region has to keep to its own share.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    carrier: str = "electricity"
    marginal_cost: float = Field(default=0.0, allow_inf_nan=False)
    p_nom_max: float = Field(default=math.inf, ge=0.0)
    e_sum_max: float = Field(default=math.inf, ge=0.0)
    source: Source | None = None

    @model_validator(mode="after")
    def _validate_name(self) -> SinkSpec:
        if not self.name.strip():
            raise ValueError("name must be non-empty")
        return self


class RegionGraph(BaseModel):
    """Ordered set of modeled regions with optional normalized demand/capacity weights."""

    model_config = ConfigDict(frozen=True)

    nodes: tuple[str, ...]
    weights: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_graph(self) -> RegionGraph:
        if not self.nodes:
            raise ValueError("nodes must be non-empty")
        if any(not node.strip() for node in self.nodes):
            raise ValueError("node names must be non-empty strings")
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("node names must be unique")
        if self.weights:
            node_set = set(self.nodes)
            if set(self.weights) != node_set:
                raise ValueError(
                    f"weight keys {sorted(self.weights)} must match nodes {sorted(node_set)}"
                )
            for node, val in self.weights.items():
                if not (math.isfinite(val) and val >= 0.0):
                    raise ValueError(f"weight for {node!r} must be finite and >= 0, got {val}")
            if sum(self.weights.values()) <= 0.0:
                raise ValueError("weights must sum to a positive value")
        return self

    @classmethod
    def single_node(cls, name: str = "system") -> RegionGraph:
        """Construct a single-region graph."""
        return cls(nodes=(name,))

    @property
    def is_single_node(self) -> bool:
        """Return ``True`` when the graph contains exactly one region."""
        return len(self.nodes) == 1

    def weight(self, node: str) -> float:
        """Return the normalized weight for ``node``."""
        if node not in self.nodes:
            raise KeyError(f"Unknown region {node!r}; available: {self.nodes}")
        if not self.weights:
            return 1.0 / len(self.nodes)
        return self.weights[node] / sum(self.weights.values())

    def prefix(self, node: str) -> str:
        """Return the component name prefix for ``node`` (empty for single-node models)."""
        if node not in self.nodes:
            raise KeyError(f"Unknown region {node!r}; available: {self.nodes}")
        return "" if self.is_single_node else f"{node}:"
