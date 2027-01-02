"""The full-refit bootstrap on ``LTMLE``: resampling, replay and draw order.

The contract in ``docs/technical-reference/longitudinal-tmle.md`` says what a replicate
resamples and refits.  These tests pin each clause: the container subset carries every
field, a replicate refits the mechanism, the bootstrap stream draws nothing the fit uses,
and a truncation-curve replay ignores the bootstrap.  Coverage is the registered study
``full-refit-bootstrap-and-derived-contrasts``.
"""

from __future__ import annotations

import warnings
from dataclasses import fields
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly.longitudinal.estimator as estimator_module
from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
from cleverly.datasets import make_longitudinal, make_longitudinal_survival
from cleverly.inference.bootstrap import BootstrapResult, _bootstrap_design
from cleverly.longitudinal import LTMLE, LongitudinalData
from cleverly.longitudinal.data import _ROW_FIELDS, _SHARED_FIELDS
from tests.studies import canonical_ltmle
from tests.studies.evidence.manifest import read_rows

COLUMNS: dict[str, Any] = {
    "outcome": ["Y1", "Y2"],
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
}


def _bootstrap_table(summary: Any) -> Any:
    """The bootstrap table of a summary."""
    return next(t for t in summary.tables if (t.title or "").startswith("Bootstrap ("))


def _interval_column(result: Any) -> str:
    """The interval column of the summary's bootstrap table."""
    (table,) = [t for t in result.summary().tables if (t.title or "").startswith("Bootstrap")]
    return table.columns[-1]


def _estimator(**settings: Any) -> LTMLE:
    base: dict[str, Any] = {
        "n_folds": 1,
        "random_state": 3,
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "censoring_learner": LogisticRegression(max_iter=1000),
    }
    base.update(settings)
    return LTMLE({"always": 1, "never": 0}, **base)


@pytest.fixture(scope="module")
def survival_frame() -> pd.DataFrame:
    return make_longitudinal_survival(n=400, seed=0)[0]


@pytest.fixture(scope="module")
def plain(survival_frame: pd.DataFrame) -> Any:
    return _estimator().fit(survival_frame, **COLUMNS)


@pytest.fixture(scope="module")
def bootstrapped(survival_frame: pd.DataFrame) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _estimator(n_bootstrap=4).fit(survival_frame, **COLUMNS)


def _equal(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, tuple):
        return len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, np.ndarray):
        return bool(np.array_equal(left, right, equal_nan=True))
    return bool(left == right)


class TestTheSubset:
    def test_every_field_has_a_subset_rule(self) -> None:
        names = {item.name for item in fields(LongitudinalData)}
        assert set(_ROW_FIELDS) | set(_SHARED_FIELDS) == names
        assert not set(_ROW_FIELDS) & set(_SHARED_FIELDS)

    def test_the_identity_subset_reproduces_every_field(self, plain: Any) -> None:
        data = plain.data
        copy = data.subset(np.arange(data.n))
        for item in fields(LongitudinalData):
            assert _equal(getattr(copy, item.name), getattr(data, item.name)), item.name

    def test_a_competing_and_clustered_container_round_trips(self) -> None:
        from tests import discrete_law_competing as law

        frame = law.frame().assign(cluster=np.arange(len(law.frame())) % 50)
        data = LongitudinalData.from_frame(
            frame,
            outcome=law.outcome_columns(),
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
            id="cluster",
        )
        assert data.cause_event is not None and data.cluster is not None
        copy = data.subset(np.arange(data.n))
        for item in fields(LongitudinalData):
            assert _equal(getattr(copy, item.name), getattr(data, item.name)), item.name

    def test_a_censored_row_keeps_its_pattern(self, plain: Any) -> None:
        data = plain.data
        censored = int(np.flatnonzero(~data.uncensored[:, 0])[0])
        copy = data.subset([censored, censored, *range(10)])
        assert np.isnan(copy.treatment[0, 1]) and np.isnan(copy.treatment[1, 1])
        np.testing.assert_array_equal(copy.uncensored[0], data.uncensored[censored])
        np.testing.assert_array_equal(copy.event[0], data.event[censored])

    def test_weights_are_renormalised(self) -> None:
        frame, _ = make_longitudinal(n=200, seed=2)
        frame = frame.assign(w=np.linspace(0.5, 2.0, len(frame)))
        data = LongitudinalData.from_frame(frame, weights="w", **_end_columns())
        copy = data.subset(np.arange(100))
        assert copy.weights.mean() == pytest.approx(1.0, abs=1e-12)
        assert copy.weight_spec.scale == pytest.approx(
            data.weight_spec.scale * data.weights[:100].mean(), rel=1e-12
        )

    def test_cluster_codes_are_distinct_per_occurrence(self) -> None:
        frame, _ = make_longitudinal(n=300, seed=4, cluster_size=10)
        data = LongitudinalData.from_frame(frame, id="id", **_end_columns())
        design = _bootstrap_design(data, n_replicates=3, resampling="auto", random_state=1)
        sample = design.sample(data, design.draws[0])
        assert design.resampling == "cluster"
        assert np.unique(sample.cluster).size == data.n_clusters
        assert sample.n == data.n


def _end_columns() -> dict[str, Any]:
    return {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W1", "W2"],
        "time_varying": [[], ["L2"]],
        "censoring": ["C1", "C2"],
    }


class TestTheReplicates:
    def test_every_analytic_field_is_unchanged(self, plain: Any, bootstrapped: Any) -> None:
        assert list(plain.estimates) == list(bootstrapped.estimates)
        for name, estimate in plain.estimates.items():
            other = bootstrapped[name]
            assert other.psi == estimate.psi
            assert other.variance == estimate.variance
            np.testing.assert_array_equal(other.influence_curve, estimate.influence_curve)
            assert other.bootstrap is not None and estimate.bootstrap is None
        assert plain.simultaneous is not None
        assert bootstrapped.simultaneous.bands == plain.simultaneous.bands
        assert bootstrapped.simultaneous.critical_value == plain.simultaneous.critical_value

    def test_each_replicate_refits_the_mechanism(
        self, survival_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = []
        original = estimator_module.fit_mechanism

        def counting(*args: Any, **kwargs: Any) -> Any:
            calls.append(kwargs["folds"].n_folds)
            return original(*args, **kwargs)

        monkeypatch.setattr(estimator_module, "fit_mechanism", counting)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _estimator(n_bootstrap=3, simultaneous=False).fit(survival_frame, **COLUMNS)
        assert result.bootstrap.n_failed == 0
        # One for the fit and one per replicate.  A bootstrap that reused the fit's
        # mechanism would count one.
        assert len(calls) == 4

    def test_a_replicate_is_a_plain_fit_on_its_resample(
        self, plain: Any, bootstrapped: Any
    ) -> None:
        design = _bootstrap_design(plain.data, n_replicates=4, resampling="auto", random_state=3)
        sample = design.sample(plain.data, design.draws[1])
        refit = _estimator(simultaneous=False).fit(sample)
        for name, draws in bootstrapped.bootstrap.draws.items():
            assert draws[1] == refit[name].psi

    def test_draws_are_deterministic_and_do_not_depend_on_workers(
        self, survival_frame: pd.DataFrame, bootstrapped: Any
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            again = _estimator(n_bootstrap=4, n_jobs=2).fit(survival_frame, **COLUMNS)
        for name, draws in bootstrapped.bootstrap.draws.items():
            np.testing.assert_array_equal(again.bootstrap.draws[name], draws)

    def test_the_fit_matches_a_committed_canonical_row(self) -> None:
        """At ``n_bootstrap=0`` and above it, the registered fit is unchanged."""
        frame, _ = canonical_ltmle.draw_scenario(canonical_ltmle.SCENARIO, 2_000, 0)
        committed = read_rows(
            Path(__file__).parents[1] / "canonical" / "ltmle" / "replicates.parquet"
        )
        rows = committed[
            (committed["implementation"] == "cleverly") & (committed["replicate"] == 0)
        ]
        fitted = canonical_ltmle.fit_cleverly(frame)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            boot = LTMLE(
                canonical_ltmle.REGIMENS,
                reference=canonical_ltmle.REFERENCE,
                outcome_learner=canonical_ltmle.QuasiBinomialGLM(),
                pseudo_learner=canonical_ltmle.QuasiBinomialGLM(),
                treatment_learner=canonical_ltmle.KnownLongitudinalMechanism("treatment"),
                censoring_learner=canonical_ltmle.KnownLongitudinalMechanism("censoring"),
                n_folds=1,
                g_bounds=canonical_ltmle.G_BOUNDS,
                simultaneous=False,
                max_iter=100,
                tol=1e-10,
                random_state=0,
                n_bootstrap=2,
            ).fit(frame, **_end_columns())
        for row in rows.itertuples():
            # Against the committed artifact at a stated tolerance, because a refit on another
            # platform can move the last bits.  Within one process the check is exact.
            assert fitted[row.estimand].psi == pytest.approx(row.estimate, rel=1e-10, abs=0)
            assert boot[row.estimand].psi == fitted[row.estimand].psi
            assert boot[row.estimand].variance == fitted[row.estimand].variance


def without_bootstrap_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mutation: every registered row stops listing ``bootstrap`` among its kinds."""
    from dataclasses import replace

    from cleverly import _support

    rows = tuple(
        replace(row, kinds=row.kinds - {"bootstrap"}) for row in _support.registered_rows()
    )
    monkeypatch.setattr(_support, "registered_rows", lambda: rows)


def _fixed_draws(
    design: Any, call: Any, n_replicates: int, n_jobs: int, targets: tuple[str, ...]
) -> BootstrapResult:
    """Exercise classification and attachment without repeating expensive fits."""
    return BootstrapResult(
        draws={
            name: np.linspace(0.1, 0.6, n_replicates) + i * 0.01 for i, name in enumerate(targets)
        },
        std_errors={name: np.full(n_replicates, 0.02) for name in targets},
        n_requested=n_replicates,
        n_failed=0,
        resampling=design.resampling,
    )


def without_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Row ``G01`` as one that does not declare what its cells scored, so no target is checked."""
    from dataclasses import replace

    from cleverly import _support_rows

    rows = tuple(
        replace(row, targets=None) if row.id == "G01" else row
        for row in _support_rows.LONGITUDINAL_ROWS
    )
    monkeypatch.setattr(_support_rows, "LONGITUDINAL_ROWS", rows)


def canonical_boot(n_bootstrap: int = 200) -> Any:
    """The registered ``canonical-ltmle`` fit (row G01) with a bootstrap, at 400 units."""
    frame, _ = canonical_ltmle.draw_scenario(canonical_ltmle.SCENARIO, 400, 0)
    with warnings.catch_warnings(), patch("cleverly.inference.bootstrap._run_draws", _fixed_draws):
        warnings.simplefilter("ignore")
        return LTMLE(
            canonical_ltmle.REGIMENS,
            reference=canonical_ltmle.REFERENCE,
            outcome_learner=canonical_ltmle.QuasiBinomialGLM(),
            pseudo_learner=canonical_ltmle.QuasiBinomialGLM(),
            treatment_learner=canonical_ltmle.KnownLongitudinalMechanism("treatment"),
            censoring_learner=canonical_ltmle.KnownLongitudinalMechanism("censoring"),
            n_folds=1,
            g_bounds=canonical_ltmle.G_BOUNDS,
            simultaneous=False,
            max_iter=100,
            tol=1e-10,
            random_state=0,
            n_bootstrap=n_bootstrap,
        ).fit(frame, **_end_columns())


class TestReporting:
    def test_two_draws_do_not_support_a_registered_fit(self) -> None:
        result = canonical_boot(2)
        for estimate in result.estimates.values():
            assert estimate.bootstrap.support.label == "experimental"
            assert estimate.bootstrap.support.row == "G01"
            assert estimate.bootstrap.n_replicates == 2
        assert "bootstrap_support" not in result.to_frame()

    def test_a_registered_fit_has_a_supported_bootstrap(self) -> None:
        """The study scored the percentile interval of one level and one difference."""
        result = canonical_boot()
        measured = {"ey_regimen[always]", "ate_regimen[always vs never]"}
        for name, estimate in result.estimates.items():
            support = estimate.bootstrap.support
            assert support.label == ("supported" if name in measured else "experimental"), name
            assert support.row == "G01"
            assert estimate.bootstrap.diagnostic is False

    def test_a_row_without_the_bootstrap_kind_makes_the_interval_experimental(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation control: with no row listing ``bootstrap`` no interval is supported."""
        without_bootstrap_kind(monkeypatch)
        result = canonical_boot()
        estimate = next(iter(result.estimates.values()))
        assert estimate.bootstrap.support.label == "experimental"
        assert "bootstrap interval" in estimate.bootstrap.support.reason
        summary = result.summary()
        table = _bootstrap_table(summary)
        assert table.title == "Bootstrap (iid resampling, 200 usable replicates)"
        assert result.bootstrap.n_failed == 0
        assert "percentile 95% CI" in table.columns
        assert "bootstrap_experimental" not in summary.note_codes
        row = estimate.to_dict()
        assert {"bootstrap_std_err", "bootstrap_ci_lower", "bootstrap_ci_upper"} <= set(row)
        assert "bootstrap_cautions" in row and "bootstrap_support" not in row

    def test_a_supported_bootstrap_prints_no_marker(self, monkeypatch: pytest.MonkeyPatch) -> None:
        without_targets(monkeypatch)
        result = canonical_boot()
        summary = result.summary()
        assert "percentile 95% CI" in _bootstrap_table(summary).columns
        assert "bootstrap_experimental" not in summary.note_codes
        columns = set(result.to_frame().columns)
        assert {"bootstrap_std_err", "bootstrap_ci_lower", "bootstrap_ci_upper"} <= columns
        assert next(iter(result.estimates.values())).bootstrap.support.label == "supported"

    def test_a_cross_fitted_bootstrap_is_experimental(self, survival_frame: pd.DataFrame) -> None:
        """No row lists ``bootstrap`` for a cross-fitted fit, so the interval is experimental."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            crossfit = _estimator(n_bootstrap=3, n_folds=2).fit(survival_frame, **COLUMNS)
        estimate = next(iter(crossfit.estimates.values()))
        assert estimate.bootstrap.support.label == "experimental"
        assert (
            "the theory does not establish the error rate of this interval for the cross-fitted bootstrap"
            in crossfit.summary().note("bootstrap_cautions").text
        )

    def test_an_unmeasured_composition_is_experimental(self) -> None:
        """A competing-risk fit has no row listing ``bootstrap``, so its interval is experimental."""
        from tests import discrete_law_competing as law

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = LTMLE(
                {"always": 1, "never": 0},
                n_folds=1,
                random_state=0,
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
                censoring_learner=LogisticRegression(max_iter=1000),
                n_bootstrap=2,
                simultaneous=False,
            ).fit(
                law.frame(),
                outcome=law.outcome_columns(),
                treatment=["A1", "A2"],
                baseline=["W"],
                time_varying=[[], ["L2"]],
                censoring=["C1", "C2"],
            )
        estimate = next(iter(result.estimates.values()))
        assert estimate.bootstrap.support.label == "experimental"
        summary = result.summary()
        assert "percentile 95% CI" in _bootstrap_table(summary).columns
        assert "bootstrap_cautions" in estimate.to_dict()

    @pytest.mark.usefixtures("without_sparse_arm_label")
    def test_the_point_row_decides_the_label(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An in-sample ``TMLE`` bootstrap is supported by its row, and experimental without it."""
        from cleverly.datasets import make_binary_outcome
        from cleverly.estimators import TMLE

        frame, _ = make_binary_outcome(n=200, seed=1)

        def fit(cross_fit: bool = False) -> Any:
            with (
                warnings.catch_warnings(),
                patch("cleverly.inference.bootstrap._run_draws", _fixed_draws),
            ):
                warnings.simplefilter("ignore")
                return (
                    TMLE(
                        outcome_learner=LogisticRegression(max_iter=1000),
                        treatment_learner=LogisticRegression(max_iter=1000),
                        cross_fit=cross_fit,
                        n_folds=2,
                        estimands=("ate",),
                        n_bootstrap=200,
                        random_state=0,
                        simultaneous=False,
                    )
                    .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"])
                    .single()
                )

        supported = fit()
        assert supported["ate"].bootstrap.support.label == "supported"
        assert _interval_column(supported) == "percentile 95% CI"
        assert "bootstrap_experimental" not in supported.summary().note_codes
        cross_fitted = fit(True)
        assert cross_fitted["ate"].bootstrap.support.label == "experimental"
        assert cross_fitted["ate"].bootstrap.diagnostic is False
        assert _interval_column(cross_fitted) == "percentile 95% CI"
        assert (
            "the theory does not establish the error rate of this interval for the cross-fitted bootstrap"
            in cross_fitted.summary().note("bootstrap_cautions").text
        )
        assert "bootstrap_ci_lower" in cross_fitted["ate"].to_dict()
        without_bootstrap_kind(monkeypatch)
        demoted = fit()
        assert demoted["ate"].bootstrap.support.label == "experimental"
        assert "experimental" not in str(demoted.summary())

    @pytest.mark.parametrize(
        "configuration",
        [
            pytest.param({"estimator": "DRTMLE"}, id="DRTMLE"),
            pytest.param({"estimator": "CTMLE", "strategy": "greedy"}, id="CTMLE greedy"),
            pytest.param(
                {"estimator": "CTMLE", "strategy": "discrete", "candidates": [["W1", "W2"]]},
                id="CTMLE discrete with the full adjustment set",
            ),
            pytest.param({"estimator": "CTMLE", "strategy": "oat"}, id="CTMLE oat"),
        ],
    )
    def test_a_ctmle_bootstrap_is_a_diagnostic_and_a_drtmle_one_is_experimental(
        self, configuration: dict[str, Any]
    ) -> None:
        """Only the collaborative fit declares its bootstrap a diagnostic.

        The registered ``boot_ate_point_tmle`` cell fits a point-treatment ``TMLE``. An
        in-sample ``DRTMLE`` fit publishes the inferential names under the experimental label,
        because no row lists ``bootstrap`` for it. Every ``CTMLE`` strategy publishes the
        diagnostic names, because ``CTMLE._bootstrap_diagnostic`` is ``True``.
        """
        from cleverly.datasets import make_binary_outcome
        from cleverly.estimators import CTMLE, DRTMLE

        frame, _ = make_binary_outcome(n=200, seed=1)
        settings = dict(configuration)
        estimator = {"DRTMLE": DRTMLE, "CTMLE": CTMLE}[settings.pop("estimator")]
        if estimator is DRTMLE:
            settings.update(
                reduced_outcome_learner=LinearRegression(),
                reduced_mechanism_residual_learner=LinearRegression(),
                reduced_treatment_learner=LogisticRegression(max_iter=1000),
            )
        with (
            warnings.catch_warnings(),
            patch("cleverly.inference.bootstrap._run_draws", _fixed_draws),
        ):
            warnings.simplefilter("ignore")
            result = (
                estimator(
                    outcome_learner=LogisticRegression(max_iter=1000),
                    treatment_learner=LogisticRegression(max_iter=1000),
                    cross_fit=False,
                    estimands=("ate",),
                    simultaneous=False,
                    n_bootstrap=200,
                    random_state=0,
                    **settings,
                )
                .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"])
                .single()
            )
        row = result["ate"].to_dict()
        if estimator is CTMLE:
            assert result["ate"].bootstrap.diagnostic is True
            assert _interval_column(result) == "percentile range (diagnostic)"
            assert "bootstrap_sd" in row
            assert "bootstrap_ci_lower" not in row
        else:
            assert result["ate"].bootstrap.diagnostic is False
            assert result["ate"].bootstrap.support.label == "experimental"
            assert _interval_column(result) == "percentile 95% CI"
            assert "bootstrap_ci_lower" in row


class TestDerivedBootstrap:
    """``rmst``, ``ratio`` and ``contrast`` carry the bootstrap the replicates imply."""

    def test_rmst_reads_the_replicate_risks(self, bootstrapped: Any) -> None:
        derived = bootstrapped.rmst("always", 3)
        draws = bootstrapped.bootstrap.draws
        expected = 3.0 - draws["risk_regimen[always @ t=1]"] - draws["risk_regimen[always @ t=2]"]
        np.testing.assert_allclose(derived.bootstrap.draws, expected, atol=1e-12, rtol=0)
        low, high = np.quantile(expected, [0.025, 0.975])
        assert derived.bootstrap.ci == pytest.approx((low, high), abs=1e-12)
        assert derived.bootstrap.std_error == pytest.approx(np.std(expected, ddof=1), abs=1e-12)

    def test_ratio_and_contrast_read_the_replicates(self, bootstrapped: Any) -> None:
        a, b = "risk_regimen[always @ t=2]", "risk_regimen[never @ t=2]"
        draws = bootstrapped.bootstrap.draws
        ratio = bootstrapped.ratio(a, b, view="survival")
        np.testing.assert_allclose(
            ratio.bootstrap.draws, (1 - draws[a]) / (1 - draws[b]), atol=1e-12, rtol=0
        )
        difference = bootstrapped.contrast(lambda p: p[0] - p[1], [a, b])
        np.testing.assert_allclose(
            difference.bootstrap.draws, draws[a] - draws[b], atol=1e-12, rtol=0
        )

    def test_the_support_is_inherited(self, bootstrapped: Any) -> None:
        from cleverly._support import without_width

        derived = bootstrapped.rmst("always", 3)
        parent = bootstrapped["risk_regimen[always @ t=1]"].bootstrap
        assert derived.bootstrap.diagnostic is False
        # The parent's reason is kept, and the derived kind adds its own when the row lacks it.
        assert derived.bootstrap.support.label == parent.support.label == "experimental"
        assert without_width(parent.support).reason in derived.bootstrap.support.reason
        assert "licenses no derived estimate" in derived.bootstrap.support.reason
        assert "bootstrap_ci_lower" in derived.to_dict()

    def test_a_contrast_of_supported_draws_is_supported_and_a_mix_is_experimental(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        without_targets(monkeypatch)
        from dataclasses import replace

        from cleverly._support import Support, without_width

        result = canonical_boot()
        names = list(result.estimates)[:2]
        derived = result.contrast(lambda p: p[0] - p[1], names)
        # No study ran this width for a derived percentile interval, so it is read beneath it.
        assert without_width(derived.bootstrap.support).label == "supported"
        # The control: one experimental parent makes the derived bootstrap experimental.
        experimental = Support("experimental", "No row.", ("X1",))
        mixed = dict(result.estimates)
        mixed[names[1]] = replace(
            mixed[names[1]], bootstrap=replace(mixed[names[1]].bootstrap, support=experimental)
        )
        probe = replace(result, estimates=mixed)
        moved = probe.contrast(lambda p: p[0] - p[1], names).bootstrap.support
        assert without_width(moved).label == "experimental"

    def test_a_fit_without_a_bootstrap_attaches_none(self, plain: Any) -> None:
        assert plain.rmst("always", 3).bootstrap is None

    def test_a_replay_ignores_the_bootstrap(self, plain: Any, bootstrapped: Any) -> None:
        bounds = [plain.config.g_bounds, (0.05, 1.0)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            left = plain.diagnostics.truncation_curve(bounds)
            right = bootstrapped.diagnostics.truncation_curve(bounds)
        pd.testing.assert_frame_equal(left.to_frame(), right.to_frame())

    def test_a_study_routes_the_bootstrap_and_narrows_it(self) -> None:
        frame, _ = make_longitudinal(n=300, seed=8)
        study = CausalStudy(
            frame,
            design=LongitudinalTreatment(
                outcome="Y",
                treatment=("A1", "A2"),
                baseline=("W1", "W2"),
                time_varying=((), ("L2",)),
                censoring=("C1", "C2"),
            ),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
                censoring_learner=LogisticRegression(max_iter=1000),
                cross_fit=False,
                n_bootstrap=3,
                random_state=0,
            )
        assert result.bootstrap is not None
        assert set(result.bootstrap.draws) == set(result.estimates)
        assert all(e.bootstrap is not None for e in result.estimates.values())


class TestRefusals:
    def test_one_replicate_is_refused(self) -> None:
        with pytest.raises(ValueError, match="n_bootstrap must be 0 or at least 2; got 1"):
            _estimator(n_bootstrap=1)

    def test_cluster_resampling_without_ids_is_refused_before_any_learner(
        self, survival_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("a learner ran before the refusal")

        monkeypatch.setattr(estimator_module, "fit_mechanism", forbidden)
        with pytest.raises(
            ValueError, match="resampling='cluster' requires the data to carry cluster ids"
        ):
            _estimator(n_bootstrap=2, bootstrap_resampling="cluster").fit(survival_frame, **COLUMNS)


class TestStudyBootstrapBand:
    """A study keeps the rows it identified, and its bootstrap band covers only those rows."""

    REGIMENS: dict[str, int] = {"always": 1, "never": 0}  # noqa: RUF012

    @staticmethod
    def _study() -> Any:
        from cleverly.datasets import make_longitudinal_competing

        frame, _ = make_longitudinal_competing(n=600, seed=53, censoring=True)
        return CausalStudy(
            frame,
            design=LongitudinalTreatment(
                outcome={"r": ("R1", "R2"), "d": ("D1", "D2")},
                censoring=("C1", "C2"),
                treatment=("A1", "A2"),
                baseline=("W1", "W2"),
                time_varying=((), ("L2",)),
            ),
        )

    @staticmethod
    def _method() -> Any:
        from cleverly import CrossFitting, Inference, ModelSpec, Runtime, TMLEMethod

        return TMLEMethod(
            models=ModelSpec(
                outcome_learner=LogisticRegression(max_iter=1000),
                pseudo_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
                censoring_learner=LogisticRegression(max_iter=1000),
            ),
            cross_fitting=CrossFitting(enabled=False),
            runtime=Runtime(random_state=1, n_jobs=1),
            inference=Inference(n_bootstrap=20, simultaneous=True),
        )

    def _fit(self, estimand: Any) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._study().identify(estimand).estimate(method=self._method())

    @pytest.fixture(scope="class")
    def contrast(self) -> Any:
        from cleverly import RegimeContrast

        return self._fit(RegimeContrast(self.REGIMENS, reference="never", horizons=(1, 2)))

    @pytest.fixture(scope="class")
    def level(self) -> Any:
        return self._fit(RegimeMean(self.REGIMENS, reference="never", horizons=(1, 2)))

    def test_a_contrast_band_holds_exactly_the_reported_rows(self, contrast: Any) -> None:
        assert contrast.bootstrap_band is not None
        assert set(contrast.bootstrap_band.bands) == set(contrast.estimates)
        assert set(contrast.bootstrap.std_errors) == set(contrast.estimates)
        assert all(name.startswith("ate_regimen[") for name in contrast.estimates)

    def test_an_unreported_level_row_is_absent(self, contrast: Any) -> None:
        # The engine builds and bands this level; the contrast result does not report it.
        assert "cif_regimen[always, d @ t=1]" not in contrast.bootstrap_band.bands

    def test_the_narrowed_band_is_the_band_of_the_reported_family(self, contrast: Any) -> None:
        from cleverly.inference.bootstrap import bootstrap_band

        estimates = contrast.estimates
        rebuilt = bootstrap_band(
            contrast.bootstrap,
            {name: e.psi for name, e in estimates.items()},
            {name: e.plugin_std_error for name, e in estimates.items()},
            alpha=contrast.bootstrap_band.alpha,
        )
        assert contrast.bootstrap_band.critical_value == rebuilt.critical_value
        assert contrast.bootstrap_band.bands == rebuilt.bands

    def test_the_narrowed_band_names_why_it_is_experimental(self, contrast: Any) -> None:
        # The engine band of this fit is experimental already (G13.in_sample licenses no
        # bootstrap band), so the label alone cannot witness the narrowing's own reason.
        from cleverly.study import _NARROWED_BAND

        support = contrast.bootstrap_band.support
        assert support.label == "experimental"
        assert _NARROWED_BAND.reason in support.reason

    def test_a_level_fit_bands_its_levels_only(self, level: Any) -> None:
        from cleverly.inference.bootstrap import bootstrap_band

        assert set(level.bootstrap_band.bands) == set(level.estimates)
        assert all(name.startswith("cif_regimen[") for name in level.estimates)
        rebuilt = bootstrap_band(
            level.bootstrap,
            {name: e.psi for name, e in level.estimates.items()},
            {name: e.plugin_std_error for name, e in level.estimates.items()},
            alpha=level.bootstrap_band.alpha,
        )
        assert level.bootstrap_band.critical_value == rebuilt.critical_value

    def test_the_engine_band_still_holds_every_row(self) -> None:
        from cleverly.datasets import make_longitudinal_competing

        # The narrowing belongs to the study; a direct engine fit bands levels and contrasts.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frame, _ = make_longitudinal_competing(n=600, seed=53, censoring=True)
            engine = LTMLE(
                self.REGIMENS,
                reference="never",
                n_folds=1,
                random_state=1,
                outcome_learner=LogisticRegression(max_iter=1000),
                pseudo_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
                censoring_learner=LogisticRegression(max_iter=1000),
                n_bootstrap=20,
                simultaneous=True,
            ).fit(
                frame,
                outcome={"r": ["R1", "R2"], "d": ["D1", "D2"]},
                censoring=["C1", "C2"],
                treatment=["A1", "A2"],
                baseline=["W1", "W2"],
                time_varying=[[], ["L2"]],
            )
        names = set(engine.bootstrap_band.bands)
        assert any(name.startswith("cif_regimen[") for name in names)
        assert any(name.startswith("ate_regimen[") for name in names)

    def test_without_the_narrowing_the_band_keeps_unreported_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation control: the witness above fails when the band is not narrowed."""
        import cleverly.study as study_module
        from cleverly import RegimeContrast

        monkeypatch.setattr(
            study_module, "_narrow_bootstrap_band", lambda result, retained: result.bootstrap_band
        )
        mutated = self._fit(RegimeContrast(self.REGIMENS, reference="never", horizons=(1, 2)))
        assert "cif_regimen[always, d @ t=1]" in mutated.bootstrap_band.bands
        assert set(mutated.bootstrap_band.bands) != set(mutated.estimates)


@pytest.mark.parametrize("indexed", [False, True])
def test_missing_refit_keys_do_not_enlarge_the_band(
    plain: Any, survival_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, indexed: bool
) -> None:
    names = list(plain.estimates)
    first, absent, *banded = names
    indices = iter(range(4))

    def refit(*args: Any, **kwargs: Any) -> Any:
        i = next(indices)
        return {
            name: (plain[name].psi + i * 0.01, 0.02 + i * 0.001)
            for name in names
            if name != absent and (i > 0 or name != first)
        }

    monkeypatch.setattr(LTMLE, "_frequency_replicate", lambda *a, **kw: refit if indexed else None)
    if indexed:
        monkeypatch.setattr(estimator_module, "_replicates_the_fit", lambda *a: True)
    else:
        monkeypatch.setattr(LTMLE, "_bootstrap_estimates", refit)
    result = _estimator(n_bootstrap=4, n_jobs=1).fit(survival_frame, **COLUMNS)
    boot = result.bootstrap
    assert set(boot.draws) == set(boot.std_errors) == set(names)
    assert boot.n_failed == 0
    assert set(result.bootstrap_band.bands) == set(banded)
    assert result.bootstrap_band.support.label == "experimental"
    np.testing.assert_allclose(
        boot.draws[first], plain[first].psi + np.array([np.nan, 0.01, 0.02, 0.03])
    )
    np.testing.assert_allclose(boot.std_errors[first], [np.nan, 0.021, 0.022, 0.023])
    assert np.isnan(boot.draws[absent]).all() and np.isnan(boot.std_errors[absent]).all()
    assert result[absent].bootstrap.n_replicates == 0
    assert result[absent].bootstrap.support.label == "experimental"
    assert np.isnan(result[absent].bootstrap.ci).all()
    derived = result.contrast(lambda p: p[0] - p[1], [first, banded[0]])
    assert derived.bootstrap.n_replicates == 3


def test_a_boundary_node_stays_diagnostic_at_200_refits() -> None:
    from cleverly import TimeToEvent
    from cleverly.datasets import make_point_survival

    frame, _ = make_point_survival(n=600, seed=4, n_times=4)
    frame.loc[(frame["A"] == 1) & (frame["time"] == 2), "event"] = 0
    design = TimeToEvent(
        time="time", event="event", treatment="A", baseline=("W1", "W2"), grid=(1, 2, 3, 4)
    )
    with patch("cleverly.inference.bootstrap._run_draws", _fixed_draws):
        result = CausalStudy(frame, design=design).estimate(
            RegimeMean({"arm1": 1, "arm0": 0}, horizons=(1, 2, 3, 4)),
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            survival_model="hazard",
            cross_fit=False,
            n_bootstrap=200,
            random_state=0,
        )
    name = "risk_regimen[arm1 @ t=2]"
    estimate = result[name]
    assert estimate.bootstrap.n_replicates == 200
    assert estimate.bootstrap.diagnostic and estimate.bootstrap.boundary_node
    assert name not in result.bootstrap_band.bands
    assert "bootstrap_ci_lower" not in estimate.to_dict()


def test_a_cluster_floor_still_withholds_inference_at_200_refits() -> None:
    frame, _ = make_longitudinal(n=50, seed=1, cluster_size=10)
    with patch("cleverly.inference.bootstrap._run_draws", _fixed_draws):
        result = _estimator(n_bootstrap=200, simultaneous=False).fit(
            frame, id="id", **_end_columns()
        )
    for estimate in result.estimates.values():
        assert estimate.bootstrap.n_replicates == 200
        assert estimate.bootstrap.below_floor
        assert estimate.bootstrap.support.label == "experimental"
        assert "bootstrap_ci_lower" not in estimate.to_dict()


def test_bootstrap_keeps_the_support_of_each_risk(bootstrapped: Any) -> None:
    from tests.unit._history_components import check_components

    frame, _ = make_longitudinal_survival(n=140, seed=17)
    sparse = _estimator(n_bootstrap=4).fit(frame, **COLUMNS)
    for result in (bootstrapped, sparse):
        for time in (1, 2):
            names = [f"risk_regimen[{arm} @ t={time}]" for arm in ("never", "always")]
            check_components(
                result,
                f"ate_regimen[never vs always @ t={time}]",
                names,
                names[0] if result is sparse and time == 2 else None,
            )


def test_each_cause_and_history_labels_its_own_copy() -> None:
    from dataclasses import replace

    from tests.studies.support_cases import CASES, study_fit

    estimator, frame, columns = study_fit(next(c for c in CASES if c.row == "G13.in_sample"))
    result = estimator.fit(frame, **columns)
    for report in (result, *result.repeats):
        expected = {
            f"ate_regimen[{arm} vs never, {cause} @ t={time}]": [
                f"cif_regimen[{side}, {cause} @ t={time}]" for side in (arm, "never")
            ]
            for arm in ("always", "continue_if_l2")
            for cause in ("relapse", "death")
            for time in (1, 2)
        }
        assert {
            k: [x.name for x in e.components] for k, e in report.estimates.items() if e.components
        } == expected
        labels = set()
        for contrast in report.estimates.values():
            if contrast.components is None:
                continue
            for part in contrast.components:
                level = report.estimates[part.name]
                assert part.support == level.support
                labels.add(part.support.label)
                assert "support" not in part.to_frame() and "cautions" in part.to_frame()
            assert contrast.to_frame().equals(
                replace(
                    contrast,
                    components=tuple(
                        replace(x, support=contrast.support) for x in contrast.components
                    ),
                ).to_frame()
            )
        assert labels == {"experimental", "supported"}
