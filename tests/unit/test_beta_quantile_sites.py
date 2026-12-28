"""Every beta quantile in the library, its studies and its tests goes through `beta_quantile`."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_no_beta_quantile_bypasses_the_check() -> None:
    # Every beta quantile in the library and its studies goes through beta_quantile.
    direct = re.compile(r"beta\.(ppf|isf)\(|betainc(c)?inv")
    allowed = {Path("src/cleverly/utils/quantiles.py"), Path("tests/unit/test_beta_quantile.py")}
    offenders = [
        str(path.relative_to(ROOT))
        for top in ("src", "tests", "docs")
        for path in (ROOT / top).rglob("*.py")
        if path.relative_to(ROOT) not in allowed and direct.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
