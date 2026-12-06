"""The checked beta quantile behind every Clopper-Pearson bound."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from cleverly.utils import quantiles
from cleverly.utils.quantiles import beta_quantile

ROOT = Path(__file__).resolve().parents[2]


def test_known_scipy_miss_is_re_solved() -> None:
    # SciPy 1.18 returns 0.125 here; the quantile is 0.0506. A fixed SciPy passes too.
    value = beta_quantile(0.99, 1000, 20201)
    assert value == pytest.approx(0.0506171865, rel=1e-8)
    assert stats.beta.cdf(value, 1000, 20201) == pytest.approx(0.99, abs=1e-12)


def test_a_wrong_scipy_value_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    # Deliberate mutation: a ppf that is wrong at one entry must be caught and re-solved there,
    # whatever SciPy version runs the test.
    real = stats.beta.ppf

    def broken(q: object, a: object, b: object) -> np.ndarray:
        out = np.array(real(q, a, b), dtype=float)
        out.reshape(-1)[1] = 0.9
        return out

    monkeypatch.setattr(quantiles.stats.beta, "ppf", broken)
    k = np.arange(1, 6)
    got = beta_quantile(0.025, k, 50 - k + 1)
    monkeypatch.undo()
    np.testing.assert_allclose(got, stats.beta.ppf(0.025, k, 50 - k + 1), rtol=1e-10)
    assert got[1] != 0.9


def test_matches_scipy_where_scipy_is_right() -> None:
    k = np.arange(1, 400)
    for level in (0.005, 0.025, 0.5, 0.975, 0.995):
        expected = stats.beta.ppf(level, k, 400 - k + 1)
        np.testing.assert_array_equal(beta_quantile(level, k, 400 - k + 1), expected)


def test_shape_scalars_and_invalid_arguments_follow_scipy() -> None:
    assert isinstance(beta_quantile(0.5, 2, 3), np.floating)
    assert beta_quantile([0.1, 0.9], [[2.0], [3.0]], 4).shape == (2, 2)
    assert beta_quantile(0.0, 2, 3) == 0.0
    assert beta_quantile(1.0, 2, 3) == 1.0
    assert np.isnan(beta_quantile(0.5, 0, 3))
    assert np.isnan(beta_quantile(1.5, 2, 3))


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
