# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Where a number comes from, and which regions a model has."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["RegionGraph", "Source"]


class Source(BaseModel):
    """Provenance record attached to a model input parameter or component specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    ref: str = ""
    note: str = ""


class RegionGraph(BaseModel):
    """Ordered set of modeled regions with optional normalized demand/capacity weights."""

    model_config = ConfigDict(frozen=True, extra="forbid")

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
