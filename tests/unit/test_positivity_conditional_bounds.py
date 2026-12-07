"""An ATT or ATC fit's overlap warning and report read the bound the estimate applied (X177-F5).

On this law the default ``"auto"`` ATE bound moves about 2% of units and the ATT/ATC bound
(0.025, 0.975) about 12%, so a warning or report that read ``g_bounds`` for every group would
stay silent and print the ATE count.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE
from cleverly.exceptions import PositivityWarning
from cleverly.sensitivity import positivity_report


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 20_000
    w = rng.normal(size=n)
    g = 1.0 / (1.0 + np.exp(-(-1.0 + 2.2 * w)))
    a = (rng.random(n) < g).astype(float)
    return pd.DataFrame({"W": w, "A": a, "Y": a + w + rng.normal(size=n)})


def _fit(frame: pd.DataFrame, estimands: tuple[str, ...]):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = (
            TMLE(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                estimands=estimands,
                q_bounds=(-30.0, 30.0),
                random_state=0,
            )
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )
    messages = [str(w.message) for w in caught if issubclass(w.category, PositivityWarning)]
    return result, messages


def _share(result, pair) -> float:
    return float(np.mean(result.nuisance.propensity.truncate(pair).units))


@pytest.mark.parametrize("estimand", ["att", "atc"])
def test_a_conditional_fit_warns_against_its_own_bound(frame, estimand) -> None:
    result, messages = _fit(frame, (estimand,))
    conditional = result.config.g_bounds_conditional
    assert conditional == (0.025, 0.975)
    # Witness: the law separates the two bounds on either side of the 5% line.
    assert _share(result, result.config.g_bounds) < 0.05 < _share(result, conditional)
    assert len(messages) == 1
    expected = f"[{conditional[0]:.4g}, {conditional[1]:.4g}], the bounds of {estimand},"
    assert expected in messages[0]


def test_a_mean_fit_on_the_same_law_stays_silent(frame) -> None:
    _, messages = _fit(frame, ("ate",))
    assert messages == []


def test_a_mixed_fit_names_only_the_conditional_bound(frame) -> None:
    result, messages = _fit(frame, ("ate", "att"))
    assert len(messages) == 1
    assert "the bounds of att" in messages[0]
    lower, upper = result.config.g_bounds
    assert f"[{lower:.4g}, {upper:.4g}]" not in messages[0]


def test_reading_g_bounds_for_every_group_misses_the_warning(frame, monkeypatch) -> None:
    # Deliberate mutation: the warning reads the mean bound for every group, as before X177-F5,
    # while the targeting step still applies each group's own bound.
    monkeypatch.setattr(
        TMLE,
        "_positivity_bound_groups",
        lambda self, data, config, estimands: [(config.g_bounds, ())],
    )
    _, messages = _fit(frame, ("att",))
    assert messages == []


def test_the_report_reads_the_bound_the_reported_estimates_applied(frame) -> None:
    att, _ = _fit(frame, ("att",))
    report = positivity_report(att)
    assert report.bounds == att.config.g_bounds_conditional
    assert report.truncated["fraction"] == pytest.approx(
        _share(att, att.config.g_bounds_conditional), abs=1e-12
    )
    assert "0.025" in str(report.summary())
    # A fit that also reports a mean-group estimate keeps g_bounds in the headline.
    mixed, _ = _fit(frame, ("ate", "att"))
    assert positivity_report(mixed).bounds == mixed.config.g_bounds


def test_an_explicit_pair_is_not_attributed_to_a_group(frame) -> None:
    # Any explicit g_bounds resolves both bounds to the same pair; the warning then names no
    # group, as before.
    result = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        estimands=("att",),
        g_bounds=(0.03, 0.97),
        q_bounds=(-30.0, 30.0),
        random_state=0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = result.fit(frame, outcome="Y", treatment="A").single()
    assert fit.config.g_bounds == fit.config.g_bounds_conditional == (0.03, 0.97)
    messages = [str(w.message) for w in caught if issubclass(w.category, PositivityWarning)]
    assert len(messages) == 1
    assert "[0.03, 0.97] for at least one arm" in messages[0]
    assert "the bounds of" not in messages[0]
