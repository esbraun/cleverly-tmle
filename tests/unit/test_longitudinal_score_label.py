"""A longitudinal targeting fit that leaves a node's score unsolved reads experimental (X182-F10).

Under the default ``stopping="relative"`` the support key records ``step_bound=`` as the default,
because a walk that reaches ``tol`` is the default estimator.  A bound small enough to bind stops
the walk at ``max_iter`` instead, short of the solution.  The fit's
``diagnostics.score_equations()`` then fails, and the support label must say so, as a point fit
whose ``score_check()`` fails does (X150-F6).  The witness is X164's probe q03: on its law a bound
of ``1e-4`` reports 0.5917 against a converged 0.6200.
"""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import cleverly
from cleverly import _support
from cleverly._support import SCORE_OPENING, longitudinal_score_reason
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, SDR
from tests import discrete_law_longitudinal_horizon as law
from tests import longitudinal_horizon_plans as plans
from tests.unit import _longitudinal_repeats_support as repeats_support

estimator_module = importlib.import_module("cleverly.longitudinal.estimator")

K, M, N = 3, 2, 1200
BOUND = 1e-4


def fit(cls: type = LTMLE, **settings: Any) -> Any:
    model = cls(
        plans.regimens(("low", "high"), K, M),
        **{
            "reference": "low",
            "random_state": 7,
            "n_folds": 1,
            "outcome_learner": GLM(),
            "pseudo_learner": GLM(),
            **settings,
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(
            law.draw(K, M, N, 11, law.L_R), **law.roles(K, M), **law.probability_columns(K, M)
        )


#: The Wald interval the study gates by BCa instead, so the row leaves it experimental.
BCA_ONLY = "ey_regimen[high]"


def private_records(result: Any) -> Any:
    """Check the public findings separately from the score classifier."""
    import json

    import pandas as pd

    table = result.to_frame()
    assert "support" not in table and "support_reason" not in table
    records = []
    for name, cell in zip(table["estimand"], table["caution_counts"], strict=True):
        item = result.estimates[name]
        assert json.loads(cell) == item.to_dict()["caution_counts"]
        records.append(
            {"estimand": name, "support": item.support.label, "support_reason": item.support.reason}
        )
    return pd.DataFrame(records)


def wald_labels(frame: Any) -> set[str]:
    """The labels of the estimates whose Wald interval the row's study measured."""
    assert BCA_ONLY in set(frame["estimand"])
    return set(frame.loc[frame["estimand"] != BCA_ONLY, "support"])


@pytest.fixture(scope="module")
def default() -> Any:
    return fit()


@pytest.fixture(scope="module")
def bounded() -> Any:
    return fit(step_bound=BOUND)


def test_a_converged_fit_keeps_its_label(default: Any) -> None:
    frame = private_records(default)
    assert default.diagnostics.score_equations().passed
    assert wald_labels(frame) == {"supported"}
    reasons = frame.get("support_reason")
    assert reasons is None or not reasons.fillna("").str.contains(SCORE_OPENING).any()


def test_a_walk_held_short_by_its_step_bound_reads_experimental(default: Any, bounded: Any) -> None:
    # The witness the label must answer to: the bound moves the estimate and leaves the score.
    assert not bounded.diagnostics.score_equations().passed
    moved = (bounded.to_frame()["psi"] - default.to_frame()["psi"]).abs().max()
    assert moved > 0.01
    frame = private_records(bounded)
    assert (frame["support"] == "experimental").all()
    reasons = frame["support_reason"]
    assert reasons.str.startswith(SCORE_OPENING).all()
    assert reasons.str.contains("tolerance of 0.001").all()
    assert reasons.str.contains("stopped before the targeting step converged").all()
    # The reason names an unsolved node in the report's own words.
    assert reasons.str.contains("at time 3").all()


def test_the_band_carries_the_verdict(default: Any, bounded: Any) -> None:
    assert default.simultaneous is not None and bounded.simultaneous is not None
    assert SCORE_OPENING not in default.simultaneous.support.reason
    assert bounded.simultaneous.support.label == "experimental"
    assert bounded.simultaneous.support.reason.count(SCORE_OPENING) == 1


def test_the_verdict_is_what_labels_the_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Deliberate mutation: a verdict that never finds an unsolved node restores the old label,
    # so the condition, not the key, is what reads the walk.
    monkeypatch.setattr(estimator_module, "longitudinal_score_reason", lambda check: None)
    frame = private_records(fit(step_bound=BOUND))
    assert wald_labels(frame) == {"supported"}


def test_the_bootstrap_reads_the_same_label() -> None:
    frame = private_records(fit(step_bound=BOUND, n_bootstrap=19))
    assert (frame["support"] == "experimental").all()
    reason = frame["support_reason"].iloc[0]
    assert reason.count(SCORE_OPENING) == 1


def test_a_saved_fit_keeps_the_label(bounded: Any, tmp_path: Path) -> None:
    path = tmp_path / "bounded.cleverly"
    bounded.save(path)
    loaded = cleverly.load(path)
    assert (
        private_records(loaded)["support"].tolist() == private_records(bounded)["support"].tolist()
    )
    assert (
        private_records(loaded)["support_reason"].tolist()
        == private_records(bounded)["support_reason"].tolist()
    )


def test_a_method_without_targeting_steps_is_left_alone() -> None:
    # SDR fluctuates nothing, so a walk's step bound cannot leave it a score to solve.
    frame = private_records(fit(SDR))
    assert len(frame) > 0
    reasons = frame.get("support_reason")
    assert reasons is None or not reasons.fillna("").str.contains(SCORE_OPENING).any()


def test_contrast_components_carry_the_verdict(bounded: Any) -> None:
    for estimate in bounded.estimates.values():
        for component in estimate.components or ():
            assert component.support.label == "experimental"
            assert SCORE_OPENING in component.support.reason


def test_the_verdict_reads_every_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    # The median over draws takes the first draw's record, so the verdict must see them all:
    # here the bound stops a walk of the second draw only.
    rows = repeats_support.frame(400)

    def repeated() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return repeats_support.ltmle(
                rows, n_folds=5, repeats=3, random_state=3, step_bound=0.004, max_iter=100
            )

    def unlabelled(result: Any) -> bool:
        reasons = private_records(result).get("support_reason")
        return reasons is None or not reasons.fillna("").str.contains(SCORE_OPENING).any()

    result = repeated()
    report = result.diagnostics.score_equations()
    assert {row.draw for row in report.rows if row.relative_score > report.tolerance} == {2}
    frame = private_records(result)
    assert (frame["support"] == "experimental").all()
    assert frame["support_reason"].str.contains(SCORE_OPENING).all()
    assert frame["support_reason"].str.contains("split 2").all()

    # Deliberate mutation: a verdict on the first draw alone misses the unsolved score.
    def first_draw(check: Any) -> Any:
        rows = tuple(row for row in check.rows if row.draw == 1)
        return longitudinal_score_reason(SimpleNamespace(rows=rows, tolerance=check.tolerance))

    monkeypatch.setattr(estimator_module, "longitudinal_score_reason", first_draw)
    assert unlabelled(repeated())


def row(**fields: Any) -> Any:
    base = {
        "regimen": "low",
        "time": 3,
        "cause": None,
        "horizon": None,
        "component": None,
        "draw": None,
        "converged": True,
        "relative_score": 0.0,
        "rule_ratio": None,
    }
    return SimpleNamespace(**{**base, **fields})


def report(*rows: Any) -> Any:
    return SimpleNamespace(rows=rows, tolerance=1e-3)


def test_a_row_is_read_by_its_score_alone() -> None:
    # A node that stopped on another criterion with its score solved (a separated cell, a
    # drift loop) is the targeted fit, as X150-F6 reads a point fit.
    assert longitudinal_score_reason(report(row(converged=False, relative_score=2e-5))) is None
    assert longitudinal_score_reason(report(row(relative_score=2e-3))) is not None
    # Under a declared rule the row answers to its own threshold, not to the tolerance.
    met = row(relative_score=1.2e-3, rule_ratio=0.96)
    assert longitudinal_score_reason(report(met)) is None
    missed = longitudinal_score_reason(report(row(relative_score=1e-5, rule_ratio=1.4)))
    assert missed is not None and "1.4 times its declared rule's threshold" in missed


def test_a_fit_that_met_its_declared_rule_keeps_its_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # G55's L4 law: on this draw the walk met its scaled_var rule (ratio 0.96) with a relative
    # score of 1.24e-3, above the relative tolerance.  Read against the tolerance, it would
    # flip; the mutation below shows the rule branch is what keeps it.
    from tests.studies import _option_stopping_laws as laws

    frame, _ = laws.draw_l4(2000, 1002)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = laws.fit_l4(frame, stopping="scaled_var")
    rows = result.diagnostics.score_equations().rows
    assert max(r.relative_score for r in rows) > 1e-3
    assert max(r.rule_ratio for r in rows) <= 1.0
    # The study scored arm 1's risk and the difference at visit 5; the rest read experimental
    # because no cell measured them, whatever the score.
    measured = ["risk_regimen[arm1 @ t=5]", "ate_regimen[arm1 vs arm0 @ t=5]"]
    assert all(result[name].support.label == "supported" for name in measured)
    assert not private_records(result)["support_reason"].str.startswith(SCORE_OPENING).any()

    relative_only = _support._unsolved_row

    def mutated(score_row: Any, tolerance: float) -> bool:
        return relative_only(SimpleNamespace(**{**vars(score_row), "rule_ratio": None}), tolerance)

    monkeypatch.setattr(_support, "_unsolved_row", mutated)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flipped = private_records(laws.fit_l4(frame, stopping="scaled_var"))
    assert (flipped["support"] == "experimental").all()
    assert flipped["support_reason"].str.startswith(SCORE_OPENING).all()


def test_a_bounded_working_model_fit_reads_experimental() -> None:
    # The stacked MSM solve: one score row per working-model term, judged as a node row is.
    from tests.unit.test_cross_fitted_longitudinal_msm import fit_dose

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solved, short = fit_dose(), fit_dose(step_bound=BOUND)
    assert (private_records(solved)["support"] == "supported").all()
    assert not short.diagnostics.score_equations().passed
    frame = private_records(short)
    assert (frame["support"] == "experimental").all()
    assert frame["support_reason"].str.contains("working-model term").all()


def test_a_bounded_policy_weighted_fit_reads_experimental() -> None:
    # Restamped with ``policy=True``, so the label reads the ``wald_policy`` kind of its row.
    from tests.unit.test_policy_variance import _fit as pricing_fit

    assert (
        private_records(pricing_fit(variance="policy_weighted"))["support"] == "supported"
    ).all()
    short = pricing_fit(variance="policy_weighted", step_bound=BOUND)
    assert not short.diagnostics.score_equations().passed
    frame = private_records(short)
    assert (frame["support"] == "experimental").all()
    assert frame["support_reason"].str.startswith(SCORE_OPENING).all()
