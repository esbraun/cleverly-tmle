"""What a support reason says about its own fit: the limit it compares, the evidence, the df.

Each class covers one audit row. None of these texts decides a label, so every class also checks
that the label, status and interval stand. The standard errors in :data:`STORED` were computed
before the texts changed.

* ``TestComparedNumbers`` (X227, X305): a setting and the limit it failed never read alike.
* ``TestLowDoseSupport`` (X215): the reason below the dose floor states what the study reports.
* ``TestMediationDerived`` (X225): the shared contrast helpers claim no support a study lacks.
* ``TestStructuralLearners`` (X233): the learner advice names records the fit holds.
* ``TestFewClusterReasons`` (X284): the reason names the df the interval uses.
"""

from __future__ import annotations

import functools
import math
import re
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import _support
from cleverly._inference_status import (
    STATUS_RECORDS,
    UNMEASURED_REASONS,
)
from cleverly._support import (
    NO_ROW_DERIVED_REASON,
    RATE_CONDITION_SENTENCE,
    STRUCTURAL_RATE_CONDITION_SENTENCE,
    Support,
    combine_support,
    nuisance_floor_reason,
    truncation_reason,
)
from cleverly.estimators import TMLE, _arm_leverage
from cleverly.estimators.dose_response import _pair_support, dose_response_support
from cleverly.estimators.mediation import mediation_support
from cleverly.inference.results import ratio_contrast, smooth_contrast
from cleverly.interventions import Incremental
from cleverly.learners import SuperLearner
from cleverly.utils.bounds import resolve_g_bounds
from cleverly.utils.text import distinct_texts
from tests.conftest import FAST_KWARGS
from tests.studies import point_survival_curve_properties as hazard
from tests.studies import point_survival_properties as iterated
from tests.unit import _capability_sweep_support as sweep
from tests.unit.test_estimand_floors import point_fit

#: Standard errors before any text of this module changed; main at 67e12827d gives the same.
STORED: dict[str, dict[str, float]] = {
    "iterated mean": {
        "risk_regimen[arm0 @ t=5]": 0.0178572494371,
        "risk_regimen[arm1 @ t=5]": 0.0258203700682,
        "ate_regimen[arm1 vs arm0 @ t=5]": 0.0267813933497,
    },
    "one-step hazard": {
        "risk_regimen[arm0 @ t=5]": 0.0172761265305,
        "risk_regimen[arm1 @ t=5]": 0.0259366066594,
        "ate_regimen[arm1 vs arm0 @ t=5]": 0.026701648624,
    },
    "iterative hazard": {
        "risk_regimen[arm0 @ t=5]": 0.017263503903,
        "risk_regimen[arm1 @ t=5]": 0.0259389623272,
        "ate_regimen[arm1 vs arm0 @ t=5]": 0.0267028831861,
    },
}


def flat(text: Any) -> str:
    return " ".join(str(text).split())


# ------------------------------------------------------------------ X227 and X305


class TestComparedNumbers:
    @pytest.mark.parametrize(
        ("values", "spec", "expected"),
        [
            ((0.3, 0.01), ".4g", ("0.3", "0.01")),
            ((0.01, 0.01), ".4g", ("0.01", "0.01")),
            ((0.25001, 0.25), ".4g", ("0.25001", "0.25")),
            ((19.6, 20.0), ".0f", ("19.6", "20")),
            ((12.4, 20.0), ".0f", ("12", "20")),
            ((math.nextafter(60.0, 0.0), 60.0), "g", ("59.99999999999999", "60")),
        ],
    )
    def test_known_pairs(self, values: Any, spec: str, expected: Any) -> None:
        assert distinct_texts(*values, spec=spec) == expected

    def test_unequal_numbers_read_differently_and_in_order(self) -> None:
        rng = np.random.default_rng(20261222)
        collisions = 0
        for _ in range(2_000):
            base = float(10.0 ** rng.uniform(-4, 4))
            other = base * (1.0 + float(10.0 ** rng.uniform(-15.5, 0)))
            if other == base:
                other = math.nextafter(base, math.inf)
            low, high = distinct_texts(base, other)
            assert float(low) < float(high)
            collisions += f"{base:.4g}" == f"{other:.4g}"
        assert collisions > 500

    @pytest.mark.parametrize(
        ("floor", "shown"),
        [(math.nextafter(60.0, 0.0), "59.99999999999999"), (45.0, "45"), (0.0, "0")],
    )
    def test_a_dose_floor_below_the_default(self, floor: float, shown: str) -> None:
        for support in self._dose(floor):
            assert support.label == "experimental"
            assert support.reason.startswith(f"The support floor is {shown}, below the 60 the ")

    @pytest.mark.parametrize("floor", [60.0, math.nextafter(60.0, 99.0), 75.0])
    def test_a_dose_floor_at_or_above_the_default(self, floor: float) -> None:
        assert {support.label for support in self._dose(floor)} == {"supported"}

    @staticmethod
    def _dose(floor: float) -> tuple[Support, Support]:
        return dose_response_support(
            outcome="binary",
            fluctuation="logistic",
            strata=False,
            cross_fitted=True,
            weighted=False,
            support_floor=floor,
        )

    @pytest.mark.parametrize(
        ("name", "fit", "row", "texts"),
        [
            ("tilt_ratio", 4.0000001, 4.0, ("ratio of 4.0000001 ", "up to 4.")),
            ("rr_delta", (0.5, 2.0000001), (0.5, 2.0), ("0.5 to 2.0000001;", "0.5 to 2.")),
            (
                _support.CLUSTER_SIZE,
                (2.001, 1.5),
                (2.0, 1.5),
                ("is 2.001 times", "(1.50 times", "up to 2 times"),
            ),
        ],
    )
    def test_an_option_just_outside_the_row(
        self, name: str, fit: Any, row: Any, texts: tuple[str, ...]
    ) -> None:
        key = next(iter(_support.registered_rows())).key
        reason = _support.range_reason(
            replace(key, options=((name, fit),)), replace(key, options=((name, row),))
        )
        assert reason is not None
        for text in texts:
            assert text in reason

    def test_a_mediation_tilt_just_above_the_studied_one(self) -> None:
        support = mediation_support(
            functional="incremental",
            confounder=True,
            outcome="binary",
            cross_fitted=True,
            arms=2,
            tilt_ratio=2.0000001,
        )
        assert "a factor ratio of 2.0000001;" in support.reason
        assert "measured ratios up to 2." in support.reason

    @pytest.mark.parametrize(
        ("factor", "label", "text"),
        [
            (30.0, 19.6, "about 19.6 effective rows (floor 20)"),
            (30.0, 12.0, "about 12 effective rows (floor 20)"),
        ],
    )
    def test_an_arm_count_just_below_the_floor(
        self, factor: float, label: float, text: str
    ) -> None:
        result = point_fit("tmle_fold_evaluated_known", 25, estimands=("ate",))
        classification = _support.classify(result.estimator, result.data, ("ate",))
        count = _arm_leverage.ArmCount(factor, label, 30.0, True)
        out = _arm_leverage.with_arm_leverage(
            {"ate": replace(result.estimates["ate"], leverage=None)},
            [{"ate": count}],
            cross_fit=True,
            classification=classification,
        )["ate"]
        assert out.support.label == "experimental"
        assert text in out.support.reason

    def test_an_uncorrected_count_just_below_the_floor(self) -> None:
        """The note of an estimate that takes the sparse-arm label without a correction."""
        note = _arm_leverage.uncorrected_arm_note(19.6, 20.0, "rows")
        assert note is not None and "of rows is about 19.6 (floor 20)." in note
        assert _arm_leverage.uncorrected_arm_note(20.0, 20.0, "rows") is None

    @pytest.mark.parametrize("cross_fit", [False, True])
    def test_a_fitted_nuisance_bound_just_above_the_studied_one(self, cross_fit: bool) -> None:
        raised = self._missing(cross_fit, 0.010001)
        assert raised.support.label == "experimental"
        assert "nuisance_bound=0.010001, above the floor 0.01 every" in raised.support.reason
        for covered in (0.01, 0.01 * (1.0 + 1e-10)):
            assert "nuisance_bound=" not in self._missing(cross_fit, covered).support.reason

    @staticmethod
    def _missing(cross_fit: bool, bound: float) -> Any:
        rng = np.random.default_rng(0)
        x = rng.normal(size=400)
        a = rng.binomial(1, 0.5, size=400)
        y = rng.binomial(1, 0.3 + 0.2 * a).astype(float)
        seen = rng.binomial(1, 0.8, size=400)
        frame = pd.DataFrame({"x": x, "a": a, "y": np.where(seen == 1, y, np.nan), "d": seen})
        glm = LogisticRegression(max_iter=1000)
        settings = {
            **FAST_KWARGS,
            "missingness_learner": glm,
            "cross_fit": cross_fit,
            "nuisance_bound": bound,
            "estimands": ("ate",),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = TMLE(**settings).fit(
                frame, outcome="y", treatment="a", covariates=["x"], delta="d"
            )
        return fitted.single().estimates["ate"]

    def test_the_nuisance_bound_decision_keeps_its_tolerance(self) -> None:
        named = ["outcome missingness mechanism"]
        assert nuisance_floor_reason(0.01, named) is None
        assert nuisance_floor_reason(0.01 * (1.0 + 1e-10), named) is None
        assert "=0.3, above the floor 0.01 every" in str(nuisance_floor_reason(0.3, named))

    @pytest.mark.parametrize(
        ("pair", "text"),
        [((0.025001, 0.975), "(0.025001, 0.975)"), ((0.025, 0.974999), "(0.025, 0.974999)")],
    )
    def test_a_propensity_pair_just_inside_the_studied_one(self, pair: Any, text: str) -> None:
        studied = (0.025, 0.975)
        reason = str(truncation_reason([(pair, False)], 4_000, studied=studied))
        assert f"g_bounds={text}, narrower than the bound its studies ran, (0.025, 0.975)" in reason
        assert truncation_reason([(studied, False)], 4_000, studied=studied) is None
        assert (
            truncation_reason([((0.025 * (1 + 1e-10), 0.975), False)], 4_000, studied=studied)
            is None
        )

    @pytest.mark.parametrize(("n", "excess"), [(800, 2.4e-6), (1_000, 3.356e-7)])
    def test_a_mediation_bound_just_above_the_automatic_one(self, n: int, excess: float) -> None:
        automatic = resolve_g_bounds("auto", n)[0]
        support = mediation_support(
            functional="interventional",
            confounder=True,
            outcome="binary",
            cross_fitted=True,
            arms=2,
            bound=automatic + excess,
            n=n,
        )
        found = re.search(r"g_bounds=([\d.]+), above the lower bound ([\d.]+) ", support.reason)
        assert found is not None
        assert float(found[1]) > float(found[2])


# --------------------------------------------------------------------------- X215


class TestLowDoseSupport:
    SCOPE = "reports coverage only for the fits that happened to fall there"

    def test_the_reason_states_the_descriptive_reading(self) -> None:
        above = Support("supported", "Control.", ("dose-response",))
        assert _pair_support(above, False) is above
        below = _pair_support(above, True)
        assert (below.label, below.evidence) == ("experimental", ("X95",))
        assert self.SCOPE in below.reason
        assert "Below the default floor of 60" in below.reason
        # The control: the sentence this one replaced fails the check.
        old = (
            "The effective number of rows behind this dose-response point is below the declared "
            "floor, where no registered study measures the interval."
        )
        assert self.SCOPE not in old and "no registered study measures" not in below.reason

    def test_the_record_states_the_completed_acceptance_study(self) -> None:
        reason = STATUS_RECORDS["low_dose_support_plugin"].reason
        assert "An acceptance study on fresh seeds accepted the default floor of 60" in reason
        assert "provisional" not in reason


# --------------------------------------------------------------------------- X225


class TestMediationDerived:
    TOP, BOTTOM = "ey_med[a=1,m=1]", "ey_med[a=1,m=0]"

    @staticmethod
    @functools.cache
    def _fit(kind: str) -> Any:
        return {
            "interventional": sweep.fit_mediation_interventional,
            "interventional without Z": functools.partial(
                sweep.fit_mediation_natural, functional="interventional", scale="difference"
            ),
            "natural": sweep.fit_mediation_natural,
            "continuous": sweep.fit_mediation_continuous_outcome,
        }[kind]()

    @staticmethod
    def _divide(p: Any) -> float:
        return float(p[0] / p[1])

    @staticmethod
    def _slope(p: Any) -> Any:
        return np.array([1.0 / p[1], -p[0] / p[1] ** 2])

    @pytest.mark.parametrize(
        ("fit", "kind", "label", "reason"),
        [
            ("interventional", "rr", "supported", ""),
            ("interventional", "or", "experimental", "odds ratio of mediation blocks"),
            (
                "interventional without Z",
                "rr",
                "experimental",
                "interventional mediation effects of a binary outcome on the ratio scale without a "
                "mediator-outcome confounder",
            ),
            ("natural", "rr", "experimental", "ratio calibration row"),
            ("natural", "or", "experimental", "odds ratio of mediation blocks"),
        ],
    )
    def test_a_ratio_helper_agrees_with_the_result(
        self, fit: str, kind: Any, label: str, reason: str
    ) -> None:
        result = self._fit(fit)
        method = result.ratio(self.TOP, self.BOTTOM, kind=kind)
        helper = ratio_contrast(
            result.estimates, self.TOP, self.BOTTOM, kind=kind, n=result.n, name="helper"
        )
        assert (helper.psi, helper.std_error) == (method.psi, method.std_error)
        assert helper.ci == method.ci
        assert helper.support.label == method.support.label == label
        if label == "supported":
            assert helper.support == method.support == result[self.TOP].support
            return
        assert helper.support.reason == NO_ROW_DERIVED_REASON
        assert method.support.reason.count(reason) == 1
        assert NO_ROW_DERIVED_REASON not in method.support.reason
        assert method.support.evidence == ("X5",)

    @pytest.mark.parametrize(
        ("fit", "complement"), [("continuous", False), ("interventional", True)]
    )
    def test_a_risk_ratio_the_study_did_not_measure(self, fit: str, complement: bool) -> None:
        result = self._fit(fit)
        helper = ratio_contrast(
            result.estimates,
            self.TOP,
            self.BOTTOM,
            kind="rr",
            complement=complement,
            n=result.n,
            name="helper",
        )
        assert helper.support.label == "experimental"
        assert helper.support.reason == NO_ROW_DERIVED_REASON

    @pytest.mark.parametrize("fit", ["interventional", "natural"])
    def test_a_smooth_helper_agrees_with_the_result(self, fit: str) -> None:
        result = self._fit(fit)
        names = (self.TOP, self.BOTTOM)
        method = result.contrast(self._divide, names, scale="ratio", gradient=self._slope)
        helper = smooth_contrast(
            result.estimates, self._divide, names, n=result.n, scale="ratio", gradient=self._slope
        )
        assert (helper.psi, helper.std_error) == (method.psi, method.std_error)
        assert helper.support.label == method.support.label == "experimental"
        assert helper.support.reason == NO_ROW_DERIVED_REASON
        assert "beyond the effects the fit reports" in method.support.reason

    def test_the_fits_own_effects_keep_their_labels(self) -> None:
        for kind in ("interventional", "continuous"):
            assert {e.support.label for e in self._fit(kind).estimates.values()} == {"supported"}
        natural = self._fit("natural")
        labels = {name: e.support.label for name, e in natural.estimates.items()}
        assert {labels[name] for name in ("nde_rr", "nie_rr", "nte_rr")} == {"experimental"}
        assert {label for name, label in labels.items() if name.startswith("ey_med")} == {
            "supported"
        }

    def test_an_incremental_fits_own_effects_keep_their_labels(self) -> None:
        from cleverly import CausalStudy, IncrementalMediation, MediatedTreatment

        study = CausalStudy(
            sweep._mediation_frame(),
            design=MediatedTreatment(
                outcome="Y",
                treatment="A",
                mediators=("M1", "M2"),
                adjustment=("W",),
                intermediate_confounder="Z",
            ),
        )
        result = study.identify(IncrementalMediation([Incremental(2.0)])).estimate(
            **sweep._mediation_learners(), n_folds=2, random_state=0
        )
        assert {e.support.label for e in result.estimates.values()} == {"supported"}
        blocks = [name for name in result.estimates if name.startswith("ey_med")]
        ratio = ratio_contrast(result.estimates, *blocks[:2], n=result.n, name="helper")
        assert ratio.support.reason == NO_ROW_DERIVED_REASON

    def test_only_a_registered_row_or_a_licence_passes(self) -> None:
        rowless = Support("supported", "Measured.", ("study",))
        unknown = replace(rowless, row="NO.SUCH.ROW")
        licensed = replace(rowless, derives=("risk ratio",))
        for record in (rowless, unknown):
            assert combine_support([record, record]) == record
            assert combine_support([record], kind="derived").reason == NO_ROW_DERIVED_REASON
        assert combine_support([licensed], kind="derived", quantity="risk ratio") == licensed
        assert combine_support([licensed], kind="derived").label == "experimental"
        row = next(
            row
            for row in _support.registered_rows()
            if "derived" in row.kinds
            and not any(kind == "derived" for kind, _ in row.shortfalls)
            and _support._outcome_condition(row.key) is None
        )
        covered = Support("supported", "Covered.", row.evidence, row=row.id)
        assert combine_support([covered, covered], kind="derived") == covered


# --------------------------------------------------------------------------- X233


class TestStructuralLearners:
    @staticmethod
    @functools.cache
    def _fit(wrapped: bool) -> Any:
        from tests.unit.test_structural_support import fit

        if not wrapped:
            return fit()
        return fit(
            outcome_learner=SuperLearner([LinearRegression()], n_folds=2),
            treatment_learner=SuperLearner([LogisticRegression()], n_folds=2),
        )

    @pytest.mark.parametrize("wrapped", [False, True])
    def test_the_advice_matches_what_the_fit_holds(self, wrapped: bool) -> None:
        result = self._fit(wrapped)
        for estimate in result.estimates.values():
            assert estimate.support.label == "supported"
            assert estimate.support.reason.endswith(STRUCTURAL_RATE_CONDITION_SENTENCE)
            assert "result.assess()" not in estimate.support.reason
        report = result.assess().validation["nuisance_models"]
        assert str(getattr(report.status, "value", report.status)) == "unavailable"
        records = result.structural_diagnostics.learner_diagnostics
        assert bool(records) is wrapped

    def test_an_interval_and_a_point_record_combine_to_one(self) -> None:
        interval = next(iter(self._fit(False).estimates.values())).support
        point = replace(
            interval, reason=interval.reason.removesuffix(f" {STRUCTURAL_RATE_CONDITION_SENTENCE}")
        )
        assert point != interval
        assert combine_support([point, interval]) == interval

    def test_a_method_with_a_held_out_report_keeps_the_prompt(self) -> None:
        result = sweep.fit_ltmle()
        estimate = next(e for e in result.estimates.values() if e.support.label == "supported")
        assert estimate.support.reason.endswith(RATE_CONDITION_SENTENCE)
        assert "result.assess()" in estimate.support.reason
        report = result.diagnostics.nuisance_models()
        assert np.isfinite([row.loss for row in report.rows]).any()


# --------------------------------------------------------------------------- X284


#: The three clustered survival paths of the audit, each at 25 clusters of 80 rows.
PATHS = {
    "iterated mean": (iterated, "clustered_t5"),
    "one-step hazard": (hazard, "clustered_t5"),
    "iterative hazard": (hazard, "clustered_t5_per_horizon"),
}


@functools.cache
def survival_fit(path: str) -> Any:
    module, label = PATHS[path]
    frame = module.draw(label, 2_000, 78025)
    return module.fit_label(label, frame, n_folds=1, simultaneous=False)


class TestFewClusterReasons:
    DF = "the df column of the summary, or in a frame the smaller of reference_df and leverage_df"

    @staticmethod
    def _reference(estimate: Any) -> float:
        """The df the text names, read as it says."""
        found = [estimate.reference_df]
        if estimate.leverage is not None:
            found.append(estimate.leverage.df)
        return float(min(value for value in found if value is not None))

    def _check_interval(self, estimate: Any, clusters: int) -> None:
        df = self._reference(estimate)
        assert df <= clusters - 2
        center = estimate.psi if estimate.scale != "ratio" else math.log(estimate.psi)
        half = stats.t.ppf(0.975, df) * estimate.std_error
        low, high = center - half, center + half
        if estimate.scale == "ratio":
            low, high = math.exp(low), math.exp(high)
        assert estimate.ci == pytest.approx((low, high), rel=1e-9)

    @pytest.mark.parametrize("path", list(PATHS))
    def test_the_survival_reasons_name_the_missing_floor_and_the_df(self, path: str) -> None:
        result = survival_fit(path)
        frame = result.to_frame().set_index("estimand")
        text = flat(result.summary())
        assert "No validation study sets the fewest clusters" in text
        assert "No validation study measured this estimate" not in text
        # Arm 0 at visit 5 is the risk the registered study measured at 25 clusters; arm 1 and
        # the difference have no study of their own there.
        names = [name for name in result.estimates if name.endswith("@ t=5]")]
        assert len(names) == 3 and sum("arm0]" in n or "[arm0 @" in n for n in names) >= 1
        for name in names:
            estimate = result.estimates[name]
            assert estimate.inference == "unmeasured_estimand_plugin"
            assert estimate.support.label == "experimental"
            assert estimate.support.evidence == ("X54",)
            assert result.estimand_floor_reasons[name] in UNMEASURED_REASONS
            assert estimate.std_error == pytest.approx(STORED[path][name], rel=1e-6)
            reason = estimate.support.reason
            assert self.DF in reason and "at most J - 2" in reason
            assert "sets an interval floor for this estimate below 40 clusters" in reason
            assert "a study at one cluster count does not set one" in reason
            assert "no registered study measured this estimate" not in reason
            assert reason in frame.loc[name].astype(str).to_list()
            self._check_interval(estimate, 25)
            # The control: J - 2, which the old text gave, rebuilds another interval.
            assert self._reference(estimate) < 23
            wrong = stats.t.ppf(0.975, 23) * estimate.std_error
            assert estimate.ci[1] - estimate.psi > wrong * (1.0 + 1e-4)

    def test_the_named_df_reads_a_fold_capped_contrast(self) -> None:
        result = point_fit("tmle_fold_evaluated_known", 25, estimands=("ate", "ey0", "ey1"))
        derived = result.contrast(lambda p: float(p[0] - p[1]), ["ey1", "ey0"])
        assert derived.inference == "unmeasured_estimand_plugin"
        # The fold cap gives 20 here, below J - 2 = 23.
        assert self._reference(derived) == derived.reference_df == 20
        self._check_interval(derived, 25)

    def test_a_leverage_cap_moves_the_named_df(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.normal(size=140)
        a = rng.choice(4, size=140, p=(0.28, 0.24, 0.24, 0.24))
        y = rng.binomial(1, 0.3 + 0.1 * a)
        frame = pd.DataFrame({"x": x, "a": a, "y": y, "g": np.repeat(np.arange(35), 4)})
        glm = LogisticRegression()
        settings = {**FAST_KWARGS, "outcome_learner": glm, "treatment_learner": glm}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = TMLE(**{**settings, "estimands": ("ey",)}).fit(
                frame, outcome="y", treatment="a", covariates=["x"], id="g"
            )
        capped = 0
        for estimate in fitted.single().estimates.values():
            assert estimate.inference == "unmeasured_estimand_plugin"
            assert self.DF in estimate.support.reason
            assert estimate.reference_df == 33 and estimate.leverage is not None
            capped += estimate.leverage.df < 33
            self._check_interval(estimate, 35)
        # Both sides occur: the leverage df is the smaller one for some of the four means.
        assert 0 < capped < 4

    def test_one_row_per_cluster(self) -> None:
        rng = np.random.default_rng(4)
        x = rng.normal(size=30)
        a = rng.binomial(1, 0.5, size=30)
        frame = pd.DataFrame(
            {"x": x, "a": a, "y": rng.binomial(1, 0.3 + 0.3 * a), "g": np.arange(30)}
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = (
                TMLE(**{**FAST_KWARGS, "estimands": ("ey0", "ate")})
                .fit(frame, outcome="y", treatment="a", covariates=["x"], id="g")
                .single()
            )
        for estimate in result.estimates.values():
            # The leverage df is the smaller of the two here, and the interval uses it.
            assert self._reference(estimate) < estimate.reference_df
            self._check_interval(estimate, 30)

    def test_the_two_records_say_different_things(self) -> None:
        own = STATUS_RECORDS["few_cluster_estimand_plugin"]
        none = STATUS_RECORDS["unmeasured_estimand_plugin"]
        assert own.shown_reason is not None and none.shown_reason is not None
        assert "supports this estimate's interval below its own floor" in own.shown_reason
        assert "sets an interval floor" not in own.shown_reason
        for record in (own, none):
            assert "with J - 2" not in f"{record.reason} {record.shown_reason}"
            assert "measured it only from" not in f"{record.shown_reason} {record.plain_reason}"
