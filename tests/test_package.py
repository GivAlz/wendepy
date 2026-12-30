# SPDX-FileCopyrightText: 2026 wendepy contributors
# SPDX-License-Identifier: Apache-2.0
"""Smoke tests for package metadata."""

import wendepy


def test_version_is_non_empty_string() -> None:
    assert isinstance(wendepy.__version__, str)
    assert wendepy.__version__
