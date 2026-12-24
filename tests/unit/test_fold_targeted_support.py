"""Which numbers of a fold-level fit its evidence label covers (X274).

The study behind row ``T04`` scored one number of a fold-targeted, fold-evaluated fit: the
difference between the arms. Three kinds of number once borrowed that label, or the label of
another row, without evidence of their own:

- the two arm means of the same fit;
- the report of ``cv_targeting`` that the result does not carry, which is another estimator;
- the uncorrected copies of an estimate that the sparse-arm rule made experimental.

Every test checks a supported estimate beside each experimental one, so a rule that withholds
everything fails too. ``test_measured_target_inventory.py`` checks the declaration of the row
against the committed artifacts.
"""

from __future__ import annotations

import functools
import importlib
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import (
    ATE,
    CausalStudy,
    CounterfactualMean,
    CrossFitting,
    PointTreatment,
    TMLEMethod,
    _support,
)
from cleverly._inference_status import SPARSE_ARM_STATUS, STATUS_RECORDS
from cleverly.datasets import make_longitudinal
from cleverly.estimators import TMLE, _arm_leverage
from cleverly.estimators import base as base_module
from cleverly.exceptions import CapabilityError
from cleverly.longitudinal import LTMLE
from cleverly.methods import ModelSpec

# ``cleverly.estimators.tmle`` is also a function, which hides the module's attribute.
tmle_module = importlib.import_module("cleverly.estimators.tmle")

# The shared fits run once per worker, so one worker takes the module.
pytestmark = pytest.mark.xdist_group("fold_targeted_support")

FOLD = {"targeting_scheme": "fold", "cv_evaluation": True, "n_folds": 2}
# Row T03 covers ten folds alone, the count its study ran.
POOLED = {**FOLD, "targeting_scheme": "pooled", "n_folds": 10}
MEANS = ("ey[0]", "ey[1]")
ONLY_DIFFERENCE = (
    'Row T04 measured only the difference between arms "{}" and "{}", not this estimate.'
)
POOLED_REASON = (
    "This is the pooled report of a fit whose result is the fold-evaluated one. The studies "
    "behind the result's label did not score this report."
)
FOLD_REASON = (
    "This is the fold-evaluated report of a fit whose result is the pooled one. The studies "
    "behind the result's label did not score this report."
)
POOLED_NOTE = (
    "The result reports the fold-averaged estimate. Its evidence label does not cover the "
    "whole-sample estimate, which is experimental in this report."
)
FOLD_NOTE = (
    "The result reports the whole-sample estimate. Its evidence label does not cover the "
    "fold-averaged estimate, which is experimental in this report."
)
SPARSE = STATUS_RECORDS[SPARSE_ARM_STATUS].shown_reason
assert SPARSE is not None


def _frame(n: int = 1_000, treated: int = 400, seed: int = 3) -> pd.DataFrame:
    """A binary outcome and a randomized treatment that exactly ``treated`` rows take."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = np.zeros(n)
    a[rng.permutation(n)[:treated]] = 1.0
    p = 1.0 / (1.0 + np.exp(-(0.2 + 0.5 * a + 0.4 * w[:, 0])))
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": 1.0 * (rng.random(n) < p)})


def _fit(frame: pd.DataFrame | None = None, **options: Any) -> Any:
    settings: dict[str, Any] = {
        "estimands": ("ate", "ey"),
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "simultaneous": False,
        "random_state": 0,
        **options,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(**settings)
            .fit(
                _frame() if frame is None else frame,
                outcome="Y",
                treatment="A",
                covariates=["W1", "W2"],
            )
            .single()
        )


@functools.cache
def _shared(scheme: str, n: int = 1_000, treated: int = 400, seed: int = 3) -> Any:
    return _fit(_frame(n, treated, seed), **(FOLD if scheme == "fold" else POOLED))


def _labels(estimates: Any) -> dict[str, str]:
    return {name: item.support.label for name, item in estimates.items()}


def _supported(estimates: Any) -> set[str]:
    return {name for name, label in _labels(estimates).items() if label == "supported"}


def _patch_row(patch: pytest.MonkeyPatch, row_id: str, splitting: tuple[str, ...]) -> None:
    """Give row ``row_id`` another splitting, for a composition that no shipped row covers."""
    rows = _support.registered_rows()
    assert not any(
        row.key.splitting == splitting and row.key.kind == "point" and row.key.families == ("P1",)
        for row in rows
    )
    measured = _support.split_options(
        2, repeats=3 if "repeated" in splitting else 1, fold_evaluated=True
    )

    def patched_row(row: Any) -> Any:
        kept = [item for item in row.key.options if item[0] != _support.EVALUATION_FOLDS]
        options = tuple(sorted([*kept, *measured.items()]))
        return replace(row, key=replace(row.key, splitting=splitting, options=options))

    patched = tuple(patched_row(row) if row.id == row_id else row for row in rows)
    patch.setattr(_support, "registered_rows", lambda: patched)


class TestTheMeasuredDifference:
    @pytest.mark.parametrize(
        ("request_", "supported"),
        [
            (("ate", "ey"), {"ate"}),
            (("ate",), {"ate"}),
            (("ey",), set()),
            (("ey0",), set()),
            (("ey1",), set()),
            (("ey0", "ey1", "ate"), {"ate"}),
        ],
        ids=str,
    )
    def test_only_the_difference_is_supported(
        self, request_: tuple[str, ...], supported: set[str]
    ) -> None:
        result = _fit(estimands=request_, **FOLD)
        assert _supported(result.estimates) == supported
        for name, estimate in result.estimates.items():
            support = estimate.support
            assert support.row == "T04" and len(support.limits) == 3
            assert support.evidence == (("fold-targeted-cvtmle",) if name in supported else ())
            assert support.reason.startswith(
                "Row T04 covers this configuration."
                if name in supported
                else ONLY_DIFFERENCE.format(1, 0)
            )

    def test_text_labels_and_a_reversed_reference(self) -> None:
        frame = _frame()
        frame["A"] = np.where(frame["A"] == 1.0, "drug", "control")
        named = _fit(frame, **FOLD)
        assert _supported(named.estimates) == {"ate"}
        for name in ("ey[drug]", "ey[control]"):
            reason = named[name].support.reason
            assert reason.startswith(ONLY_DIFFERENCE.format("drug", "control"))
        turned = _fit(reference=1.0, **FOLD)
        assert _supported(turned.estimates) == {"ate"}
        assert turned["ate"].psi == pytest.approx(-named["ate"].psi, abs=1e-12)

    def test_the_study_route_reads_the_same_labels(self) -> None:
        design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
        method = TMLEMethod(
            models=ModelSpec(
                outcome_learner=LogisticRegression(), treatment_learner=LogisticRegression()
            ),
            cross_fitting=CrossFitting(n_folds=2, targeting_scheme="fold", fold_evaluation=True),
        )
        study = CausalStudy(_frame(), design=design)
        effect = study.estimate(ATE(), method=method)
        assert _labels(effect.estimates) == {"ate": "supported"}
        means = study.estimate(CounterfactualMean(), method=method)
        assert _labels(means.estimates) == dict.fromkeys(MEANS, "experimental")
        assert {item.support.row for item in (*effect.values(), *means.values())} == {"T04"}

    def test_every_surface_agrees(self, tmp_path: Any) -> None:
        result = _shared("fold")
        table = result.to_frame().set_index("estimand")
        assert dict(table["support"]) == _labels(result.estimates)
        for name in MEANS:
            assert table.loc[name, "support_reason"] == result[name].support.reason
        text = " ".join(str(result.summary()).split())
        assert "marks ey[0], ey[1] experimental" in text and "measured other estimates" in text
        result.save(tmp_path / "fit.pkl")
        loaded = cleverly.load(tmp_path / "fit.pkl")
        assert _labels(loaded.estimates) == _labels(result.estimates)
        assert loaded.cv_targeting.headline == "fold_evaluated"

    def test_a_derived_estimate_is_experimental_and_names_no_ratio(self) -> None:
        result = _shared("fold")
        contrast = result.contrast(lambda v: v[1] - v[0], names=MEANS)
        assert contrast.psi == pytest.approx(result["ate"].psi, abs=1e-12)
        for derived in (contrast, result.ratio("ey[1]", "ey[0]")):
            assert derived.support.label == "experimental"
            assert derived.support.reason.count(ONLY_DIFFERENCE.format(1, 0)) == 1
        # The fit refuses a ratio (X61), so the advice does not send a reader to one.
        advice = "Request the average treatment effect by name to read its own evidence."
        assert contrast.support.reason.count(advice) == 1

    def test_the_advice_names_a_ratio_where_a_study_scored_one(self) -> None:
        rows = {row.id: row for row in _support.registered_rows()}
        for row_id, ratio in (
            ("T04", False),
            ("T53.stacked.binary", False),
            ("D10.tmle_outcome_treatment", True),
        ):
            advice = _support.custom_contrast_reason(rows[row_id])
            assert ("effect or a ratio by name" in advice) == ratio
            assert ("ratio" in advice) == ratio

    @pytest.mark.parametrize("request_", [("rr",), ("or",), ("ate", "rr"), ("ate", "or")])
    def test_a_ratio_is_refused(self, request_: tuple[str, ...]) -> None:
        with pytest.raises(CapabilityError, match="X61"):
            _fit(estimands=request_, **FOLD)

    def test_pooled_targeting_keeps_its_own_evidence(self) -> None:
        result = _shared("pooled")
        assert _supported(result.estimates) == {"ate", *MEANS}
        assert {item.support.row for item in result.estimates.values()} == {"T03.binary"}

    def test_repeats_read_the_declaration_in_each_draw(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert _supported(_fit(repeats=3, **FOLD).estimates) == set()
        _patch_row(monkeypatch, "T04", ("fold_targeted_evaluated", "repeated"))
        result = _fit(repeats=3, **FOLD)
        draws = [repeat.estimates for repeat in result.repeats]
        assert len(draws) == 3
        for report in (result.estimates, *draws, result.cv_targeting.fold_evaluated):
            assert _supported(report) == {"ate"}
        assert _supported(result.cv_targeting.pooled) == set()


class TestTheReportTheResultDoesNotCarry:
    @pytest.mark.parametrize("scheme", ["fold", "pooled"])
    def test_the_pooled_report_takes_no_label_of_the_result(self, scheme: str) -> None:
        # At n = 999 the folds differ in size, so the two reports differ in value.
        result = _shared(scheme, n=999)
        detail = result.cv_targeting
        assert detail.headline == "fold_evaluated"
        assert result["ate"].support.label == "supported"
        assert abs(detail.pooled["ate"].psi - result["ate"].psi) > 1e-6
        assert detail.fold_evaluated["ate"].psi == result["ate"].psi
        assert _labels(detail.fold_evaluated) == _labels(result.estimates)
        for name, estimate in detail.pooled.items():
            support = estimate.support
            assert (support.label, support.evidence) == ("experimental", ())
            assert support.row == result[name].support.row
            supported = result[name].support.label == "supported"
            assert support.reason.startswith(POOLED_REASON) == supported
            # A condition on the outcome holds for either report, so it stays.
            assert "Binary inference applies only if" in support.reason
        declared = FOLD if scheme == "fold" else POOLED
        stacked = _fit(_frame(999), **{**declared, "cv_evaluation": False})
        gap = abs(detail.pooled["ate"].psi - stacked["ate"].psi)
        # Fold targeting gives one update under either setting. Pooled targeting reweights the
        # folds under fold evaluation, so its pooled report is a third estimator.
        assert gap < 1e-12 if scheme == "fold" else gap > 1e-6

    def test_a_learned_rule_over_splits(self) -> None:
        from tests.unit import _learned_rule_support as rules

        result = (
            rules.learned_tmle(n_folds=10, repeats=5)
            .fit(rules.law_frame(400, 0), outcome="Y", treatment="A", covariates=rules.COVARIATES)
            .single()
        )
        detail = result.cv_targeting
        assert {item.support.row for item in result.estimates.values()} == {"T38.split_mean"}
        assert _supported(result.estimates) == set(result.estimates)
        assert _supported(detail.fold_evaluated) == set(result.estimates)
        for estimate in detail.pooled.values():
            assert estimate.support.label == "experimental"
            assert estimate.support.reason.startswith(POOLED_REASON)

    def test_a_pooled_result_gives_the_mirror_image(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_row(monkeypatch, "T04", ("fold_targeted",))
        result = _fit(**{**FOLD, "cv_evaluation": False})
        detail = result.cv_targeting
        assert detail.headline == "pooled"
        assert _supported(result.estimates) == _supported(detail.pooled) == {"ate"}
        support = detail.fold_evaluated["ate"].support
        assert support.label == "experimental" and support.reason.startswith(FOLD_REASON)
        assert detail.summary().note("cv_other_report").text == FOLD_NOTE
        # The label notes come from the report that the result carries.
        text = " ".join(str(detail.summary()).split())
        assert "cleverly marks ey[0], ey[1] experimental" in text
        assert "cleverly marks ate" not in text

    def test_a_restamp_keeps_the_report_experimental(self) -> None:
        result = _shared("fold")
        row = next(r for r in _support.registered_rows() if r.id == "T04")
        classification = _support.Classification(
            row.key, {}, row, arms=_support.arm_targets(result.data, 0.0)
        )
        again = result.cv_targeting.stamped("influence_curve", None, classification)
        assert _supported(again.fold_evaluated) == {"ate"}
        assert again.pooled["ate"].support.reason.startswith(POOLED_REASON)

    def test_a_failed_score_check_keeps_its_own_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sentence = "Targeting did not solve the score equation for ate."
        monkeypatch.setattr(tmle_module, "score_reason", lambda check: sentence)
        detail = _fit(**FOLD).cv_targeting
        for report in (detail.pooled, detail.fold_evaluated):
            assert _supported(report) == set()
            assert sentence in report["ate"].support.reason
            assert "This is the" not in report["ate"].support.reason
        assert detail.summary().note("cv_other_report").text == POOLED_NOTE

    def test_the_note_names_the_report_when_every_label_agrees(self) -> None:
        # No row covers these fits, so nothing but the field tells the two reports apart.
        notes = []
        for evaluated in (True, False):
            detail = _fit(repeats=3, **{**FOLD, "cv_evaluation": evaluated}).cv_targeting
            assert detail.repeats == 3
            assert _supported(detail.pooled) == _supported(detail.fold_evaluated) == set()
            notes.append(detail.summary().note("cv_other_report").text)
            assert "no study" not in str(detail.summary()).lower()
        assert notes == [POOLED_NOTE, FOLD_NOTE]

    def test_the_table_shows_both_labels(self) -> None:
        table = _shared("fold").cv_targeting.to_frame().set_index("estimand")
        assert dict(table["fold_evaluated_support"]) == {
            "ate": "supported",
            "ey[0]": "experimental",
            "ey[1]": "experimental",
        }
        assert set(table["pooled_support"]) == {"experimental"}


#: Each row whose copies once stayed supported: its settings and the seed of its sample.
SPARSE_FITS: dict[str, tuple[dict[str, Any], int]] = {
    "T01.binary": ({"cross_fit": False}, 3),
    "T02.binary": ({"n_folds": 10}, 3),
    "T03.binary": (POOLED, 3),
    # The score check of this fit fails at seed 3, which hides the sparse arm.
    "T04": (FOLD, 1),
    "T05.binary": ({"n_folds": 5, "repeats": 3}, 3),
}


class TestCopiesOfAnExperimentalEstimate:
    @pytest.mark.parametrize("row", SPARSE_FITS)
    def test_no_copy_is_supported_where_the_result_is_not(self, row: str) -> None:
        options, seed = SPARSE_FITS[row]
        for treated in (20, 400):
            result = _fit(_frame(treated=treated, seed=seed), **options)
            assert {item.support.row for item in result.estimates.values()} == {row}
            copies = [repeat.estimates for repeat in result.repeats]
            assert len(copies) == options.get("repeats", 1)
            if result.cv_targeting is not None:
                copies.append(result.cv_targeting.fold_evaluated)
            sparse = treated == 20
            assert (result["ate"].inference == SPARSE_ARM_STATUS) == sparse
            unmeasured = set(MEANS) if row == "T04" else set()
            expected = {"ate", *MEANS} - unmeasured - ({"ate", "ey[1]"} if sparse else set())
            for report in (result.estimates, *copies):
                assert _supported(report) == expected
            if not sparse:
                continue
            for report in copies:
                assert report["ate"].support == result["ate"].support
                assert SPARSE in report["ate"].support.reason
                # Only the label moves: the copy's interval is what it was.
                assert report["ate"].inference == "influence_curve"

    def test_the_other_report_keeps_the_reason_of_its_construction(self) -> None:
        result = _fit(_frame(treated=20), **POOLED)
        for estimate in result.cv_targeting.pooled.values():
            assert estimate.support.label == "experimental"
            assert estimate.support.reason.startswith(POOLED_REASON)
            assert SPARSE not in estimate.support.reason

    def test_a_ratio_over_draws_states_each_reason_once(self) -> None:
        options, seed = SPARSE_FITS["T05.binary"]
        result = _fit(_frame(treated=20, seed=seed), **options)
        support = result.ratio("ey[1]", "ey[0]").support
        assert support.label == "experimental"
        assert support.reason.count(SPARSE) == 1


def test_a_longitudinal_draw_follows_the_sparse_history_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The longitudinal engine labels a sparse history on its report alone, so it carries too."""
    frame, _ = make_longitudinal(n=600, seed=3, censoring=True, backend="pandas")

    def fit() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return LTMLE(
                {"always": (1, 1), "never": (0, 0)},
                reference="never",
                outcome_learner=LogisticRegression(),
                pseudo_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                censoring_learner=LogisticRegression(),
                n_folds=1,
                simultaneous=False,
                random_state=0,
            ).fit(
                frame,
                outcome="Y",
                treatment=["A1", "A2"],
                baseline=["W1", "W2"],
                time_varying=[[], ["L2"]],
                censoring=["C1", "C2"],
            )

    plain = fit()
    assert {item.support.row for item in plain.estimates.values()} == {"G01"}
    assert _supported(plain.estimates) == _supported(plain.repeats[0].estimates) != set()
    # A floor above every count makes each history sparse and changes no number.
    monkeypatch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 1e6)
    sparse = fit()
    draw = sparse.repeats[0].estimates
    for name, estimate in sparse.estimates.items():
        assert estimate.inference == SPARSE_ARM_STATUS
        assert draw[name].support == estimate.support
        assert draw[name].support.label == "experimental"
        assert draw[name].inference == plain.repeats[0].estimates[name].inference
        assert draw[name].psi == plain.repeats[0].estimates[name].psi


@pytest.mark.parametrize("treated", [20, 400])
@pytest.mark.parametrize("scheme", ["fold", "pooled"])
def test_no_number_moves(scheme: str, treated: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the declaration and both rules the labels differ and every number is the same."""

    def numbers(result: Any) -> dict[str, Any]:
        reports = {
            "result": result.estimates,
            "pooled": result.cv_targeting.pooled,
            "fold_evaluated": result.cv_targeting.fold_evaluated,
            **{f"draw {i}": draw.estimates for i, draw in enumerate(result.repeats)},
        }
        return {
            f"{label}[{name}]": (
                item.psi,
                item.variance,
                item.inference,
                tuple(item.ci),
                np.asarray(item.influence_curve).tobytes(),
            )
            for label, report in reports.items()
            for name, item in report.items()
        }

    shipped = _shared(scheme, treated=treated, seed=1)
    rows = tuple(
        replace(row, targets=None) if row.id == "T04" else row for row in _support.registered_rows()
    )
    monkeypatch.setattr(_support, "registered_rows", lambda: rows)

    def unchanged(first: Any, *rest: Any) -> Any:
        return first

    monkeypatch.setattr(base_module, "_other_report", unchanged)
    monkeypatch.setattr(tmle_module, "_carry_support", unchanged)
    before = _fit(_frame(treated=treated, seed=1), **(FOLD if scheme == "fold" else POOLED))
    assert numbers(before) == numbers(shipped)
    # The three rules are what these labels rest on.
    assert _supported(before.cv_targeting.pooled) > _supported(shipped.cv_targeting.pooled)
