"""Smoke test: the package is installed and importable."""

from __future__ import annotations

import vla_robust


def test_package_has_version() -> None:
    assert isinstance(vla_robust.__version__, str)
    assert vla_robust.__version__ != ""
