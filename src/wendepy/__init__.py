# SPDX-FileCopyrightText: 2026-2027 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Composable, auditable, and independently verified energy-transition modeling."""

from wendepy import blocks, builder, econ, limits, solvers, specs, verify
from wendepy.builder import Block, ModelBuilder, Results, inputs
from wendepy.limits import Limit
from wendepy.specs import DemandSpec, RegionGraph, SinkSpec, Source, StorageSpec, TechnologySpec

__version__ = "0.1.0.dev0"

__all__ = [
    "Block",
    "DemandSpec",
    "Limit",
    "ModelBuilder",
    "RegionGraph",
    "Results",
    "SinkSpec",
    "Source",
    "StorageSpec",
    "TechnologySpec",
    "__version__",
    "blocks",
    "builder",
    "econ",
    "inputs",
    "limits",
    "solvers",
    "specs",
    "verify",
]
