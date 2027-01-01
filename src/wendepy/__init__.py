# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Composable, auditable, and independently verified energy-transition modeling."""

from wendepy import blocks, builder, econ, solvers, specs, verify
from wendepy.builder import Block, ModelBuilder, Results, inputs
from wendepy.specs import DemandSpec, RegionGraph, SinkSpec, Source, StorageSpec, TechnologySpec

__version__ = "0.1.0.dev0"

__all__ = [
    "Block",
    "DemandSpec",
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
    "solvers",
    "specs",
    "verify",
]
