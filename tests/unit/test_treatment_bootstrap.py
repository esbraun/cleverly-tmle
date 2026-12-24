"""A rejected targeting update must not select a bootstrap distribution."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.data import CausalData
from cleverly.estimators import TMLE
from cleverly.estimators._treatment_failure import targeting_attempt
from cleverly.estimators.serialize import dumps, loads
from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.inference.bootstrap import bootstrap_band, run_bootstrap, run_index_bootstrap
from cleverly.inference.results import attach_bootstrap


def _data():
    return CausalData.from_arrays(
        np.tile([0.1, 0.6, 0.7, 0.4], 12), np.tile([0, 1], 24), np.arange(48)[:, None]
    )


@pytest.mark.parametrize("interval", ["percentile", "bca"])
def test_failed_refit_withholds_joint_distribution_and_survives_save(interval):
    # Isolate the bootstrap consumer from production targeting and solver tolerances.
    data = _data()
    parent = (
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            estimands=("ey1", "ey0"),
            cross_fit=False,
            simultaneous=False,
            q_bounds=(0.0, 1.0),
            random_state=0,
        )
        ._fit_prepared(data)
        .single()
    )
    calls = []

    def refit(sample):
        index = len(calls)
        calls.append(index)
        if index == 2:
            raise ValueError("ordinary unavailable refit")
        if index in (1, 4):
            with targeting_attempt(3, 101):
                raise TreatmentFailure(
                    "unsafe proposal",
                    "closing",
                    equation="(9)" if index == 1 else "(8)",
                    last_safe={"step": 2},
                )
        return {"ey1": (0.5 + index / 20, 0.03), "ey0": (0.1 + index / 40, 0.02)}

    with pytest.warns(UserWarning, match="Bootstrap distribution withheld"):
        result = run_bootstrap(data, refit, n_replicates=5, random_state=42)
    assert calls == list(range(5))
    assert (result.n_requested, result.n_failed) == (5, 3)
    assert not result.draws and not result.std_errors
    seeds = np.random.SeedSequence(42).spawn(5)
    assert [(f.replicate, f.seed) for f in result.targeting_failures] == [
        (i, int(seeds[i].generate_state(1)[0])) for i in (1, 4)
    ]
    records = [f.record for f in result.targeting_failures]
    assert [record.component for record in records] == ["treatment", "outcome"]
    for record in records:
        assert (record.draw, record.seed) == (3, 101)
        assert record.detail["last_safe"] == {"step": 2}
    attached = attach_bootstrap(parent, result, interval=interval)
    restored = loads(dumps(attached))
    assert restored.bootstrap.targeting_failures == result.targeting_failures
    assert not restored.bootstrap.draws and not restored.bootstrap.std_errors
    for name, estimate in restored.estimates.items():
        assert estimate.psi == parent[name].psi
        assert estimate.std_error == parent[name].std_error
        assert estimate.bootstrap is None
    assert restored.ratio("ey1", "ey0").bootstrap is None
    for summary in (restored.summary(), restored.bootstrap.summary()):
        message = summary.note("bootstrap_failed").text
        assert "Bootstrap distribution withheld" in message
        assert "treatment update" in message and "outcome update" in message
    with pytest.raises(ValueError, match="targeting safety"):
        restored.bootstrap.interval("ey1", interval=interval, estimate=0.5, acceleration=0)
    with pytest.raises(ValueError, match="targeting safety"):
        bootstrap_band(restored.bootstrap, {"ey1": 0.5}, {"ey1": 0.03}, alpha=0.05)


def test_all_unsafe_index_refits_preserve_every_record():
    def fail(index):
        with targeting_attempt(0, 77):
            raise TreatmentFailure("unsafe probability", "entry")

    with pytest.warns(UserWarning, match="Bootstrap distribution withheld"):
        result = run_index_bootstrap(_data(), fail, n_replicates=2, random_state=13)
    assert result.n_failed == result.n_requested == 2
    assert [f.replicate for f in result.targeting_failures] == [0, 1]
    assert not result.draws and not result.std_errors
