"""Pytest configuration for caddforge-datascience.

Ensure tests import the local sources under `src/` rather than an installed
package that might be present in the environment.
"""

from __future__ import annotations

import sys
from pathlib import Path


def pytest_configure() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    core_src = root.parent / "caddforge-core" / "src"
    for path in (src, core_src):
        if path.exists():
            sys.path.insert(0, str(path))

    for name in list(sys.modules):
        if name == "cadd_datascience" or name.startswith("cadd_datascience."):
            sys.modules.pop(name, None)
