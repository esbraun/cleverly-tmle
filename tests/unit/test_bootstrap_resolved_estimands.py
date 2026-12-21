"""Bootstrap replicates read the point fit's resolved estimands.

An ``estimands="all"`` fit with ``delta=`` or ``intermediate=`` drops ``ey_obs``, ``par`` and
``paf`` in its preflight.  The replicate refit used to resolve ``"all"`` again, so every
replicate asked for the dropped names.  With missing outcomes each replicate raised the
population-intervention refusal, ``run_bootstrap`` counted it as a failure, and the fit
reported that all replicates failed.  The replicate now reads the point fit's tuple.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly.estimators import TMLE
from tests.conftest import fast_tmle


def _frame(n: int = 400, seed: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.binomial(1, 0.4, size=n).astype(float)
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.4 * w1)), size=n).astype(float)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.3 + 0.4 * a + 0.5 * w1 - 0.3 * w2))), size=n)
    delta = rng.binomial(1, 1.0 / (1.0 + np.exp(-(1.0 + 0.5 * w1 - 0.4 * a))), size=n)
    outcome = np.where(delta == 1, y.astype(float), np.nan)
    return pd.DataFrame({"Y": outcome, "A": a, "W1": w1, "W2": w2, "Delta": delta.astype(float)})


class TestTheBootstrapKeepsThePointFitsNames:
    """D7: a replicate reads the point fit's resolved estimands, not ``"all"`` again."""

    def test_an_all_fit_with_missing_outcomes_bootstraps_its_own_names(self) -> None:
        result = (
            fast_tmle(estimands="all", cross_fit=False, n_bootstrap=3, random_state=3)
            .fit(_frame(), outcome="Y", treatment="A", covariates=("W1", "W2"), delta="Delta")
            .single()
        )
        assert result.bootstrap is not None
        assert set(result.bootstrap.draws) == set(result.estimates)
        assert result.bootstrap.n_failed == 0

    def test_an_all_fit_beside_an_intermediate_bootstraps_its_own_names(self) -> None:
        frame = _frame().assign(
            Y=lambda f: f["Y"].fillna(0.0), Z=(np.arange(400) % 2).astype(float)
        )
        result = (
            fast_tmle(estimands="all", cross_fit=False, n_bootstrap=3, random_state=3)
            .fit(frame, outcome="Y", treatment="A", covariates=("W1", "W2"), intermediate="Z")
            .get(0.0)
        )
        assert result is not None
        assert result.bootstrap is not None
        assert set(result.bootstrap.draws) == set(result.estimates)
        assert result.bootstrap.n_failed == 0

    def test_a_failing_replicate_is_still_counted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original = TMLE._bootstrap_point_estimates
        calls = {"n": 0}

        def flaky(self: TMLE, *args: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("a replicate that fails for its own reason")
            return original(self, *args)

        monkeypatch.setattr(TMLE, "_bootstrap_point_estimates", flaky)
        with pytest.warns(UserWarning, match="1 of 3 bootstrap replicates failed"):
            result = (
                fast_tmle(estimands=("ey1", "ey0"), cross_fit=False, n_bootstrap=3, n_jobs=1)
                .fit(_frame(), outcome="Y", treatment="A", covariates=("W1", "W2"), delta="Delta")
                .single()
            )
        assert result.bootstrap.n_failed == 1


@pytest.mark.parametrize("failed", [False, True])
def test_missing_pairs_follow_successful_refits_in_any_order(
    monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    from contextlib import nullcontext

    summaries = []
    for order in ((0, 1, 2), (1, 0, 2)):
        indices = iter((-1, *order) if failed else order)

        def refit(*args: Any, draws: Any = indices) -> Any:
            i = next(draws)
            if i < 0:
                raise RuntimeError("failed refit")
            pairs = {"ey0": (0.1 * i, 0.03)}
            if i:
                pairs["ey1"] = (0.3 * i, 0.01 * i)
            return pairs

        monkeypatch.setattr(TMLE, "_bootstrap_point_estimates", refit)
        with (
            pytest.warns(UserWarning, match="1 of 4 bootstrap replicates failed")
            if failed
            else nullcontext()
        ):
            result = (
                fast_tmle(
                    estimands=("ey1", "ey0"), cross_fit=False, n_bootstrap=3 + failed, n_jobs=1
                )
                .fit(_frame(), outcome="Y", treatment="A", covariates=("W1", "W2"), delta="Delta")
                .single()
            )
        boot = result.bootstrap
        assert boot.n_failed == int(failed)
        assert set(boot.draws) == set(boot.std_errors) == set(result.estimates)
        np.testing.assert_allclose(boot.draws["ey0"], np.array(order) * 0.1)
        np.testing.assert_allclose(boot.std_errors["ey0"], 0.03)
        np.testing.assert_allclose(boot.draws["ey1"], [0.3 * i if i else np.nan for i in order])
        np.testing.assert_allclose(
            boot.std_errors["ey1"], [0.01 * i if i else np.nan for i in order]
        )
        derived = result.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"])
        np.testing.assert_allclose(derived.bootstrap.draws, [0.2, 0.4])
        assert derived.bootstrap.n_failed_refits == int(failed)
        assert derived.to_dict()["bootstrap_n_failed"] == int(failed)
        assert derived.bootstrap.n_requested == 3 + failed
        assert "1 incomplete input row" in derived.bootstrap.support.reason
        assert "0 additional nonfinite transformations" in derived.bootstrap.support.reason
        summaries.append((result["ey1"].bootstrap.ci, derived.bootstrap.ci))
    np.testing.assert_allclose(*summaries)


@pytest.mark.usefixtures("without_sparse_arm_label")
@pytest.mark.parametrize("requested,failed", [(200, 0), (200, 1), (201, 1), (200, 200)])
def test_thrown_refits_cannot_supply_a_complete_setting(
    monkeypatch: pytest.MonkeyPatch, requested: int, failed: int
) -> None:
    from sklearn.linear_model import LogisticRegression

    from tests.conftest import linear_in_sample

    indices = iter(range(requested))

    def refit(*args: Any) -> Any:
        i = next(indices)
        if i < failed:
            raise RuntimeError("refit failed")
        return {"ate": (i / 1000, np.nan)}

    monkeypatch.setattr(TMLE, "_bootstrap_point_estimates", refit)

    def fit() -> Any:
        estimator = TMLE(
            **linear_in_sample(
                estimands=("ate",),
                n_bootstrap=requested,
                n_jobs=1,
                outcome_learner=LogisticRegression(),
            )
        )
        return estimator.fit(
            _frame().fillna(0), outcome="Y", treatment="A", covariates=("W1", "W2")
        ).single()

    if failed == requested:
        with pytest.raises(RuntimeError, match="all 200 bootstrap replicates failed"):
            fit()
        return
    if failed:
        with pytest.warns(UserWarning, match=f"1 of {requested} bootstrap replicates failed"):
            result = fit()
    else:
        result = fit()
    summary = result["ate"].bootstrap
    assert (summary.n_requested, summary.n_failed_refits, summary.n_replicates) == (
        requested,
        failed,
        requested - failed,
    )
    assert summary.support.row == "T01.binary"
    assert summary.support.label == ("experimental" if failed else "supported")
    np.testing.assert_allclose(summary.draws, np.arange(failed, requested) / 1000)
    if failed:
        assert "1 failed refit" in summary.support.reason
        assert "may select the refits" in summary.support.reason
