"""The ``adaptive_nuisance`` support qualifier (X54 part (h)).

A clustered fit on the ``t`` tier whose nuisance learners include a data-adaptive one carries
the qualifier. It is soft: a row that does not declare it still covers the fit. An in-sample fit
is experimental by theory (:data:`cleverly._support.ADAPTIVE_IN_SAMPLE_REASON`). Every
cross-fitted adaptive fit on the ``t`` tier is experimental too
(:data:`cleverly._support.ADAPTIVE_UNMEASURED_REASON`), the default library included: no row
certifies a nuisance learner (X129, Eric 2026-11-30). ``few-cluster-adaptive-learners`` measured
the default library cross-fitted, and its readings are stated as information in the limits of
``T11.stacked`` and ``G07``. These tests
pin each branch with a witness, the label with its text, and that every plot and every refute,
validate and sensitivity operation answers on an in-sample, stacked and ``LTMLE`` fit with the
qualifier as it does without it, because the qualifier changes no number.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import matplotlib
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import cleverly.plotting as plotting
from cleverly import _support
from cleverly._support import (
    ADAPTIVE_IN_SAMPLE_REASON,
    ADAPTIVE_NUISANCE,
    ADAPTIVE_UNMEASURED_REASON,
    SOFT_QUALIFIERS,
    UNMEASURED_TRUNCATION,
    adaptive_nuisance,
    adaptive_nuisance_shortfall,
    classify,
    classify_key,
    default_library_learner,
    nuisance_family,
    registered_rows,
)
from cleverly._support_rows import ADAPTIVE_LEARNER_NOTES, EXEMPT_STUDIES
from cleverly.datasets import make_clustered
from cleverly.estimators import TMLE
from cleverly.learners import GLM, SuperLearner
from tests.conftest import linear_in_sample
from tests.studies import few_cluster_adaptive_learners as study
from tests.studies import support_cases
from tests.unit import _capability_sweep_support as sweep

# The subject is the adaptive label; the small in-sample fits would also take the sparse-arm
# label (X151-F5), which takes precedence and masks it.
pytestmark = pytest.mark.usefixtures("without_sparse_arm_label")


def _classify(estimator: TMLE, clusters: int | None, **flags: Any) -> Any:
    frame = support_cases.frame(400 if clusters is None else 10 * clusters, clusters=clusters)
    return classify(*support_cases._build(estimator, frame, ("ate",), **flags))


def _tmle(**learners: Any) -> TMLE:
    return TMLE(cross_fit=False, simultaneous=False, **learners)


# ------------------------------------------------------------------------------- detection


def test_the_family_of_each_learner_kind() -> None:
    assert nuisance_family(GLM()) == "parametric"
    assert nuisance_family(LogisticRegression()) == "parametric"
    assert nuisance_family(SuperLearner(library=[GLM(), LogisticRegression()])) == "parametric"
    assert nuisance_family(SuperLearner(library=[("glm", GLM())])) == "parametric"
    # Witnesses of the adaptive branch: a default library, a library with a tree, a tree.
    assert nuisance_family(SuperLearner()) == "adaptive"
    assert nuisance_family(SuperLearner(library=[GLM(), DecisionTreeClassifier()])) == "adaptive"
    assert nuisance_family(DecisionTreeClassifier()) == "adaptive"
    assert nuisance_family(None) == "adaptive"
    assert adaptive_nuisance([GLM(), None]) and not adaptive_nuisance([GLM(), GLM()])


def test_a_fixed_basis_pipeline_with_a_parametric_final_step_is_parametric() -> None:
    """The outcome learner of ``learned-rule-compositions``: logistic on fixed interactions."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

    interactions = PolynomialFeatures(2, interaction_only=True, include_bias=False)
    assert nuisance_family(make_pipeline(interactions, LogisticRegression())) == "parametric"
    assert nuisance_family(make_pipeline(StandardScaler(), LinearRegression())) == "parametric"
    # Witnesses: an adaptive final step, and a transform outside the fixed basis.
    assert nuisance_family(make_pipeline(interactions, DecisionTreeClassifier())) == "adaptive"
    assert nuisance_family(make_pipeline(SplineTransformer(), LogisticRegression())) == "adaptive"


def test_a_fit_of_named_parametric_learners_carries_no_adaptive_qualifier() -> None:
    """The learned-rule study's own fit at 30 clusters: a fixed-basis pipeline is not adaptive."""
    from tests.studies import _learned_rule_compositions_law as study

    case = support_cases._observed(
        "none",
        "learned-rule-compositions",
        "clustered_few__declared",
        "_learned_rule_compositions_law.py:148",
        "_learned_rule_compositions_law",
        lambda _: study.draw("clustered_few", 1_020, 0),
        lambda _, frame: study.fit(frame, "clustered_few", study.base.outcome_learner(), 0),
    )
    classification = support_cases.classification(case)
    assert classification.key.dependence == "t"
    assert ADAPTIVE_NUISANCE not in classification.key.qualifiers
    assert adaptive_nuisance_shortfall(classification, "wald_t") is None


def test_the_default_library_is_none_or_a_super_learner_with_no_library() -> None:
    assert default_library_learner(None) and default_library_learner(SuperLearner())
    # Witnesses: an adaptive library named, and a single adaptive learner.
    assert not default_library_learner(SuperLearner(library=[DecisionTreeClassifier()]))
    assert not default_library_learner(DecisionTreeClassifier())


@pytest.mark.parametrize(
    ("learners", "expected"),
    [
        ({}, True),
        ({"outcome_learner": GLM(), "treatment_learner": GLM()}, False),
        ({"outcome_learner": LinearRegression(), "treatment_learner": LogisticRegression()}, False),
        (
            {
                "outcome_learner": SuperLearner(library=[GLM()]),
                "treatment_learner": SuperLearner(library=[GLM()]),
            },
            False,
        ),
        ({"outcome_learner": GLM(), "treatment_learner": DecisionTreeClassifier()}, True),
        ({"outcome_learner": DecisionTreeClassifier(), "treatment_learner": GLM()}, True),
    ],
    ids=["default", "glm", "sklearn_linear", "glm_super_learner", "tree_g", "tree_q"],
)
def test_a_t_tier_point_key_carries_the_qualifier_with_an_adaptive_learner(
    learners: dict[str, Any], expected: bool
) -> None:
    key = _classify(_tmle(**learners), clusters=20).key
    assert key.dependence == "t"
    assert (ADAPTIVE_NUISANCE in key.qualifiers) is expected


def test_a_known_mechanism_leaves_the_treatment_learner_unread() -> None:
    estimator = _tmle(outcome_learner=GLM(), treatment_learner=DecisionTreeClassifier())
    frame = support_cases.frame(400, clusters=20, known=True)
    key = classify(*support_cases._build(estimator, frame, ("ate",))).key
    assert "known_mechanism" in key.qualifiers
    assert ADAPTIVE_NUISANCE not in key.qualifiers
    # Witness: the same learners without the declared mechanism carry it.
    assert ADAPTIVE_NUISANCE in _classify(estimator, clusters=20).key.qualifiers


@pytest.mark.parametrize(
    ("clusters", "dependence", "expected"),
    [(20, "t", True), (40, "clustered", False), (None, "iid", False), (5, "below_floor", False)],
)
def test_the_t_tier_alone_carries_the_qualifier(
    clusters: int | None, dependence: str, expected: bool
) -> None:
    key = _classify(_tmle(), clusters=clusters).key
    assert key.dependence == dependence
    assert (ADAPTIVE_NUISANCE in key.qualifiers) is expected


def test_a_row_without_the_qualifier_still_covers_the_fit() -> None:
    adaptive = _classify(_tmle(), clusters=20)
    parametric = _classify(_tmle(outcome_learner=GLM(), treatment_learner=GLM()), clusters=20)
    assert ADAPTIVE_NUISANCE in adaptive.key.qualifiers
    assert adaptive.row is not None and parametric.row is not None
    assert adaptive.row.id == parametric.row.id == "T11.in_sample"
    assert frozenset({ADAPTIVE_NUISANCE, "in_sample_adaptive", UNMEASURED_TRUNCATION}) == (
        SOFT_QUALIFIERS
    )
    # No registered row declares a soft qualifier, so none narrows a row's coverage.
    assert not any(SOFT_QUALIFIERS & row.key.qualifiers for row in registered_rows())


def test_a_hard_qualifier_is_still_a_difference() -> None:
    key = _classify(_tmle(), clusters=20).key
    row = next(row for row in registered_rows() if row.id == "T11.in_sample")
    stratified = type(key)(**{**key.__dict__, "qualifiers": key.qualifiers | {"strata"}})
    assert "qualifiers" in stratified.differing_axes(row.key)
    assert "qualifiers" not in key.differing_axes(row.key)


@pytest.mark.parametrize(
    ("fit", "law", "clusters", "expected"),
    [
        ("tmle_in_sample", "equal10", 10, True),
        ("tmle_stacked", "nonlinear10", 20, True),
        ("tmle_in_sample", "equal10", 40, False),
        ("tmle_stacked", "equal10", 40, False),
        ("glm_in_sample", "equal10", 20, False),
        ("glm_stacked", "nonlinear10", 10, False),
        ("interpolating_control", "equal10", 20, True),
        ("ltmle_crossfit", "equal40", 20, True),
        ("ltmle_glm", "equal40", 20, False),
    ],
)
def test_the_study_configurations_carry_the_qualifier_as_declared(
    fit: str, law: str, clusters: int, expected: bool
) -> None:
    """The study's own fits, stopped where the classifier reads the key."""
    frame = study.draw(law, clusters, 0)
    observed = support_cases.capture(lambda: study.fit_one(fit, frame))
    assert (ADAPTIVE_NUISANCE in observed.key.qualifiers) is expected


def test_the_study_licenses_no_row_and_its_readings_are_limits() -> None:
    """X129: the study measured the default library, and no row certifies a learner.

    It is exempt, no row names it, and its readings are information in the limits of the two
    rows its gated fits reach. Witness: its stacked fit at 20 clusters still lands on
    ``T11.stacked`` and its cross-fitted ``LTMLE`` on ``G07``, now experimental.
    """
    rows = {row.id: row for row in registered_rows()}
    assert study.STUDY.slug in EXEMPT_STUDIES
    assert not any(study.STUDY.slug in row.evidence for row in rows.values())
    assert not any(case.slug == study.STUDY.slug for case in support_cases.CASES)
    for row_id in ("T11.stacked", "G07"):
        assert set(ADAPTIVE_LEARNER_NOTES[row_id]) <= set(rows[row_id].limits), row_id
    for fit, law, row_id in (
        ("tmle_stacked", "equal10", "T11.stacked"),
        ("ltmle_crossfit", "equal40", "G07"),
    ):
        frame = study.draw(law, 20, 0)
        observed = support_cases.capture(lambda fit=fit, frame=frame: study.fit_one(fit, frame))
        landed = classify_key(observed.key, observed.learners)
        assert landed.row is not None and landed.row.id == row_id
        expected = ADAPTIVE_UNMEASURED_REASON.format(row=row_id)
        assert adaptive_nuisance_shortfall(landed, "wald_t") == expected


# ------------------------------------------------------------------ the measured ground


def _stacked(**learners: Any) -> TMLE:
    return TMLE(cross_fit=True, simultaneous=False, **learners)


@pytest.mark.parametrize(
    "learners",
    [
        {},
        {"treatment_learner": GLM()},
        {"outcome_learner": DecisionTreeClassifier()},
        {"outcome_learner": SuperLearner(library=[DecisionTreeClassifier()])},
    ],
    ids=["default", "default_q_glm_g", "tree", "named_library"],
)
@pytest.mark.parametrize("clusters", [10, 20])
def test_every_stacked_adaptive_fit_reads_experimental_below_40_clusters(
    learners: dict[str, Any], clusters: int
) -> None:
    """The default library has no exception (Eric, 2026-11-30, "Apply to both")."""
    classification = _classify(_stacked(**learners), clusters=clusters)
    assert classification.row is not None and classification.row.id == "T11.stacked"
    assert ADAPTIVE_NUISANCE in classification.key.qualifiers
    expected = ADAPTIVE_UNMEASURED_REASON.format(row="T11.stacked")
    assert adaptive_nuisance_shortfall(classification, "wald_t") == expected
    # Witness: GLM nuisances keep the row's label.
    parametric = _classify(_stacked(outcome_learner=GLM(), treatment_learner=GLM()), clusters)
    assert adaptive_nuisance_shortfall(parametric, "wald_t") is None


def test_the_measured_counts_are_the_study_s_own() -> None:
    """The measured ground and the note's counts are the study's COUNTS, not a policy floor."""
    from cleverly._adaptive_evidence import ADAPTIVE_MEASURED_COUNTS
    from cleverly._inference_status import T_REFERENCE_NOTE

    stacked = sorted({count for law in study.POINT_LAWS for count in study.COUNTS[law]})
    assert list(ADAPTIVE_MEASURED_COUNTS["point"]) == stacked
    assert ADAPTIVE_MEASURED_COUNTS["longitudinal"] == study.COUNTS[study.LTMLE_LAW]
    (ltmle,) = study.COUNTS[study.LTMLE_LAW]
    assert f"stacked TMLE at {min(stacked)} to {max(stacked)} clusters" in T_REFERENCE_NOTE
    assert f"LTMLE at {ltmle} clusters" in T_REFERENCE_NOTE


_UNMEASURED_ROWS = ("T11.fold_evaluated", "D05", "G26.clusters_20")


@pytest.mark.parametrize("row", _UNMEASURED_ROWS)
def test_a_row_the_study_does_not_reach_is_unmeasured_even_with_the_default_library(
    row: str,
) -> None:
    """Fold-evaluated ``TMLE``, DR-TMLE and SDR read the cross-fitted reason too."""
    case = next(case for case in support_cases.CASES if case.row == row)
    classification = support_cases.classification(case)
    assert classification.row is not None and classification.row.id == row
    assert classification.key.dependence == "t"
    key = replace(
        classification.key, qualifiers=classification.key.qualifiers | {ADAPTIVE_NUISANCE}
    )
    labelled = replace(classification, key=key)
    assert adaptive_nuisance_shortfall(labelled, "wald_t") == ADAPTIVE_UNMEASURED_REASON.format(
        row=row
    )


# ---------------------------------------------------------------------------------- labels


def _clustered(outcome_learner: Any, clusters: int = 20, *, stacked: bool = False) -> Any:
    frame, _ = make_clustered(n=10 * clusters, cluster_size=10, seed=7, family="binomial")
    settings = linear_in_sample(
        outcome_learner=outcome_learner,
        estimands=("ey1", "ey0", "ate"),
        cross_fit=stacked,
        n_folds=5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TMLE(**settings).fit(frame, outcome="Y", treatment="A", id="cluster").single()


def _tree() -> DecisionTreeClassifier:
    return DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0)


def test_a_stacked_tree_fit_is_not_measured_below_40_clusters() -> None:
    """Below 40 clusters the label covers no adaptive learner, so a stacked tree fit reads experimental."""
    estimate = _clustered(_tree(), stacked=True)["ate"]
    assert estimate.support.label == "experimental"
    assert estimate.support.row == "T11.stacked"
    assert ADAPTIVE_UNMEASURED_REASON.format(row="T11.stacked") in estimate.support.reason
    assert "F28" in estimate.support.evidence
    assert np.all(np.isfinite(estimate.ci))
    # At 40 clusters the fit leaves the t tier, and the qualifier with it; it then reads
    # experimental only for T10.unweighted's own count, 200 clusters (X182-F14), and at 200
    # it reads that row.
    at_forty = _clustered(_tree(), clusters=40, stacked=True)["ate"]
    assert at_forty.support.label == "experimental"
    assert "The fit has 40 clusters" in at_forty.support.reason
    assert "few-cluster-adaptive-learners" not in at_forty.support.evidence
    assert ADAPTIVE_UNMEASURED_REASON.format(row="T10.unweighted") not in at_forty.support.reason
    at_count = _clustered(_tree(), clusters=200, stacked=True)["ate"]
    assert at_count.support.label == "supported"
    assert at_count.support.row == "T10.unweighted"
    assert "few-cluster-adaptive-learners" not in at_count.support.evidence


# In sample, by theory.


def test_an_in_sample_adaptive_fit_is_experimental_by_theory() -> None:
    estimate = _clustered(_tree())["ate"]
    assert estimate.support.label == "experimental"
    assert estimate.support.row == "T11.in_sample"
    assert ADAPTIVE_IN_SAMPLE_REASON.format(row="T11.in_sample") in estimate.support.reason
    assert "F28" in estimate.support.evidence
    assert estimate.inference == "influence_curve"
    assert estimate.reference_df == 18
    assert np.all(np.isfinite(estimate.ci))


def test_an_in_sample_parametric_fit_stays_supported() -> None:
    estimate = _clustered(LogisticRegression(max_iter=1000))["ate"]
    assert estimate.support.label == "supported"
    assert estimate.support.row == "T11.in_sample"


def test_the_theory_reason_stays_off_a_stacked_fit() -> None:
    reason = _clustered(_tree(), stacked=True)["ate"].support.reason
    assert "Donsker" not in reason


def test_mutation_a_detector_that_never_fires_leaves_the_in_sample_fit_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control of the theory label: without either detection the reason is unseen.

    With the ``t``-tier detector alone off, the B2 Donsker gate still reads the tree, so the fit
    stays experimental with the B2 reason (X129).
    """
    monkeypatch.setattr(_support, "adaptive_nuisance", lambda learners: False)
    b2 = _clustered(_tree())["ate"].support
    assert b2.label == "experimental"
    assert "outside the Donsker classes" in b2.reason
    monkeypatch.setattr(_support, "donsker", lambda learner: True)
    # A tree has no design to count, so with its class unread the width reader names it instead.
    assert "could not be read (TypeError)" in _clustered(_tree())["ate"].support.reason
    monkeypatch.setattr(_support, "design_width", lambda *args, **kwargs: None)
    assert _clustered(_tree())["ate"].support.label == "supported"


# ------------------------------------------------------------- plots and assessment rows


def _sensitivity_plots(result: Any) -> list[Any]:
    """The sensitivity plots of a point fit: the truncation curve and the confounding contour."""
    return [
        plotting.sensitivity(result.diagnostics.truncation_curve()),
        plotting.confounding(result.sensitivity.contour()),
    ]


@pytest.fixture
def in_sample() -> Any:
    """The in-sample adaptive fit, experimental by theory (the sweep kind)."""
    result = sweep.fit_clustered_adaptive()
    assert result["ate"].support.label == "experimental"
    return result


@pytest.fixture
def stacked() -> Any:
    """The stacked tree fit, experimental on ``T11.stacked`` because it is not measured."""
    result = _clustered(_tree(), stacked=True)
    assert result["ate"].support.label == "experimental"
    return result


@pytest.fixture
def ltmle() -> Any:
    """The cross-fitted clustered LTMLE with a tree outcome (the sweep kind), not measured."""
    result = sweep.fit_clustered_ltmle_adaptive()
    for name in list(result.keys()):
        assert result[name].support.label == "experimental", name
        assert result[name].support.row == "G07"
        assert ADAPTIVE_UNMEASURED_REASON.format(row="G07") in result[name].support.reason
    return result


@pytest.mark.parametrize(
    ("fixture", "kind"),
    [
        ("in_sample", "clustered+adaptive_nuisance"),
        ("stacked", "clustered+adaptive_nuisance"),
        ("ltmle", "ltmle+adaptive_nuisance"),
    ],
)
def test_every_assessment_row_answers_on_the_labelled_fit(
    fixture: str, kind: str, request: pytest.FixtureRequest
) -> None:
    """Refute, validate and sensitivity: each row that runs without the label runs with it."""
    result = request.getfixturevalue(fixture)
    arguments = sweep.sweep_arguments(result)
    assert sweep.problems(result, arguments) == []
    assert sweep.KINDS[kind].must_run <= sweep.ran(result, arguments)


def test_the_summary_names_the_label(in_sample: Any) -> None:
    text = " ".join(str(in_sample.summary(detail="full")).split())
    assert "few-cluster-adaptive-learners" in text


POINT_PLOTS = ("forest", "curve", "influence", "overlap", "balance", "calibration")


@pytest.mark.parametrize("fixture", ["in_sample", "stacked"])
@pytest.mark.parametrize("plot", POINT_PLOTS)
def test_every_plot_draws_the_labelled_point_fit(
    fixture: str, plot: str, request: pytest.FixtureRequest
) -> None:
    result = request.getfixturevalue(fixture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = getattr(plotting, plot)(result)
    plt.close(fig)


def _ltmle_plots() -> list[str]:
    from tests.unit.test_plotting_result_matrix import EXPECTED

    return sorted(
        p for p, outcome in EXPECTED["ltmle_adaptive_nuisance"].items() if outcome == "draws"
    )


@pytest.mark.parametrize("plot", _ltmle_plots())
def test_every_drawing_plot_draws_the_labelled_ltmle_fit(ltmle: Any, plot: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = getattr(plotting, plot)(ltmle)
    plt.close(fig)


@pytest.mark.parametrize("fixture", ["in_sample", "stacked"])
def test_the_sensitivity_plots_draw_and_note_the_label(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    """The plot names the overlap problem and distinguishes in-sample from stacked fits."""
    result = request.getfixturevalue(fixture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        truncation, contour = _sensitivity_plots(result)
    text = " ".join(plotting.notes(truncation))
    expected = 5 if fixture == "in_sample" else 4
    assert "ate: about half of the uncertainty" in text
    assert "unlikely to get arm 0" in text
    assert f"only about {expected} of them are expected to get it" in text
    assert ("fitted and evaluated on the same rows" in text) == (fixture == "in_sample")
    assert "experimental" not in text
    plt.close(truncation)
    plt.close(contour)


def test_the_forest_draws_the_shown_interval_of_the_labelled_fit(in_sample: Any) -> None:
    estimate = in_sample["ate"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = plotting.forest(in_sample)
    xs = {
        round(float(x), 9)
        for collection in fig.axes[0].collections
        if collection.get_gid() == "cleverly-interval"
        for path in collection.get_paths()
        for x, _ in path.vertices
    }
    plt.close(fig)
    low, high = estimate.ci
    assert round(float(low), 9) in xs and round(float(high), 9) in xs
