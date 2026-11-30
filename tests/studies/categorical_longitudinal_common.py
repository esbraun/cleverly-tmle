"""Shared law, fits, rows, and controls for categorical longitudinal evidence."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from cleverly.longitudinal import LTMLE, DynamicRegimen
from tests import discrete_law_longitudinal as binary_law
from tests import discrete_law_longitudinal_multivalue as law
from tests.parallel import STUDY_JOBS
from tests.studies.canonical_ltmle import QuasiBinomialGLM, declared_regimens
from tests.studies.evidence import replication
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

G_BOUNDS = (1e-8, 1.0)
N_FOLDS = 5
SCENARIO = "categorical_end_of_study"
REGIMENS = declared_regimens(law.REGIMEN_SPEC)
REFERENCE = law.REFERENCE
ESTIMANDS = law.NAMES
LEVELS = tuple(sorted(law.ARM_LABELS))

STATIC_NAME = "ate_regimen[standard vs low]"
DYNAMIC_NAME = "ate_regimen[respond vs low]"
CONTRASTS = {"static": STATIC_NAME, "dynamic": DYNAMIC_NAME}

#: The ``rule_necessity`` control: the declared dynamic rule with its two history-specific arms
#: exchanged.  It disagrees with the declared rule on *both* strata rather than on one, and the
#: honest reading of that is that a larger mutation is an *easier* bar, because the cell has to
#: establish that the bias lands outside the margin rather than inside it.
#:
#: It is still the right control, and the reason is arithmetic rather than judgement.  Every
#: one-stratum alternative clears the same floor off the exact law.  The weakest of them shifts
#: the regimen mean by 0.0625.  That shift is an *exact-law* displacement of 1.38 against the
#: declared floor of 0.10, and roughly five times the control cell's ``bias_margin``.  The
#: shipped mutation's exact-law displacement is 6.8764.  Each exact-law displacement divides an
#: exact shift in the regimen mean by the positive cell's committed ``empirical_se``.
#:
#: The artifact publishes a second displacement under a similar name.  ``properties.csv``
#: separates the two cells' *fitted* means in its ``rule_displacement`` column, which is a
#: *Monte Carlo* displacement of 6.859632.  A search of that artifact for 6.8764 returns
#: nothing, so each figure above names the quantity it measures.  No candidate sits near the
#: boundary on this law.  This does not predict each alternative control's finite-sample verdict,
#: which would require fitting and registering those controls.  A one-stratum variant would be a
#: second control rather than a correction to this one.
#: ``test_each_rule_mutation_has_large_exact_law_separation`` reads ``MUTATED_REGIMENS`` and
#: recomputes the exact-law table, so the narrower claim is checked rather than recorded.
#:
#: What pins the rule *evaluation* is not this family at all.  The exact-law fold test holds the
#: dynamic contrast to its g-formula truth and its Gateaux curve at 1e-12, which is a sharper
#: statement than any repeated-sampling control can make.  This family establishes that the
#: repeated-sampling instrument discriminates a changed rule.
MUTATED_REGIMENS = {
    **REGIMENS,
    "respond": DynamicRegimen(
        "respond",
        (
            "standard",
            lambda history: np.where(history["L2"] == 1, "low", "high"),
        ),
        rule_kind="known",
    ),
}


def property_cells(*, cross_fit: bool) -> dict[str, tuple[str, ...]]:
    """The shared property declaration, plus the cross-fit-specific pair."""
    cells = {
        "double_robustness": tuple(
            f"{label}__{configuration}"
            for label in CONTRASTS
            for configuration in (
                "both_correct",
                "outcome_correct",
                "mechanism_correct",
                "both_wrong",
            )
        ),
        "root_n_and_efficiency": tuple(
            f"{label}__n_{size}" for label in CONTRASTS for size in (500, 2000, 8000)
        ),
        "root_n_rate": tuple(
            f"{label}__{statistic}"
            for label in CONTRASTS
            for statistic in ("empirical_sd", "reported_se")
        ),
        "interval_calibration": tuple(
            f"{label}__{cell}"
            for label in CONTRASTS
            for cell in ("correctly_specified", "shrunken_se_control", "noise_control")
        ),
        "type_i_error": ("dynamic__sharp_null",),
        "power": ("dynamic__alternative",),
        "targeting_necessity": tuple(
            f"{label}__{arm}" for label in CONTRASTS for arm in ("targeted", "untargeted")
        ),
        "categorical_probability_necessity": (
            "third_arm__assigned_probability",
            "third_arm__binary_complement",
        ),
        "rule_necessity": ("dynamic__declared_rule", "dynamic__reversed_rule"),
    }
    if cross_fit:
        cells["crossfit_overfitting"] = (
            "cross_fitted_categorical_ltmle",
            "in_sample_control",
        )
    return cells


class BinaryComplementMechanism(BaseEstimator):
    """A deliberate mutation that replaces the third arm by a binary complement.

    The error it plants is the one a two-arm implementation makes when a third arm arrives:
    it reads the assigned arm's probability as one minus another arm's, which is right for a
    binary node and wrong for every categorical one.  :data:`STATIC_NAME` contrasts the
    ``standard`` plan against the reference, so overwriting the ``standard`` column is what
    makes the mutation reach the reported estimand rather than an arm nobody publishes.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> BinaryComplementMechanism:
        self.base_ = KnownCategoricalMechanism().fit(X, y, sample_weight=sample_weight)
        self.classes_ = np.asarray(self.base_.classes_, dtype=float)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        probabilities = np.asarray(self.base_.predict_proba(X), dtype=float)
        high = LEVELS.index("high")
        standard = LEVELS.index("standard")
        probabilities[:, standard] = 1.0 - probabilities[:, high]
        return probabilities


class KnownCategoricalMechanism(BaseEstimator):
    """The generating three-arm assignment probabilities, keyed by design shape.

    Reading a column by *position* rests on a contract rather than on a coincidence, and the
    contract has two halves here where the binary law has one.

    The first is the conditioning set.  ``LongitudinalData.history_design`` builds a
    mechanism's design as the baseline columns, then the time-varying covariates, then one
    block per earlier treatment.  So the two nodes present ``[W]`` and
    ``[W, L2, d_low, d_standard]`` without the noise column, and ``[W, U]`` and
    ``[W, U, L2, d_low, d_standard]`` with it.  A width this does not recognise raises rather
    than guessing.

    The block carries the *intervened* first-node arm rather than the observed one, which is
    the history the clever covariate conditions on.  So a fit hands this class one second-node
    design per declared plan, each with a constant indicator block for plans whose first node
    is static.

    The second half is the *encoding*, which the binary law does not have to think about.  An
    earlier categorical arm enters as a drop-first indicator block over :data:`LEVELS`, which
    is the estimator's sorted label order, while the law's own columns are in the scrambled
    :data:`~tests.discrete_law_longitudinal_multivalue.ARM_LABELS` order.  So this class
    permutes twice: :meth:`_in_report_order` turns a law row into the estimator's column
    order, and the indicator block is decoded back into a law column index.  Both permutations
    are silent when they are wrong -- every probability moves and the shape stays put.

    A reordering therefore needs its own guard, and the paired R comparison only supplies one
    for the primary cells.  The ``crossfit_overfitting`` cells fit trees against a noise-
    augmented panel that no registered comparison covers, so nothing downstream would notice
    there.  ``tests/unit/test_categorical_ltmle_method_study.py`` checks this class against
    :data:`~tests.discrete_law_longitudinal_multivalue.G1` and
    :data:`~tests.discrete_law_longitudinal_multivalue.G2` directly, on both design widths and
    at both nodes, and requires any two-column swap to move a probability by far more than the
    tolerance it is held to.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> KnownCategoricalMechanism:
        del X, y, sample_weight
        self.classes_ = np.arange(len(LEVELS), dtype=float)
        return self

    @staticmethod
    def _in_report_order(raw: np.ndarray) -> np.ndarray:
        return np.column_stack([raw[:, law.ARM_LABELS.index(label)] for label in LEVELS])

    def predict_proba(self, X: Any) -> np.ndarray:
        matrix = np.asarray(X, dtype=float)
        w = matrix[:, 0].astype(int)
        if matrix.shape[1] in (1, 2):
            return self._in_report_order(law.G1[w])
        if matrix.shape[1] not in (4, 5):
            raise ValueError(f"unexpected categorical mechanism design {matrix.shape}")
        offset = 1 if matrix.shape[1] == 5 else 0
        l2 = matrix[:, 1 + offset].astype(int)
        indicators = matrix[:, 2 + offset : 4 + offset]
        previous = np.where(indicators[:, 0] == 1.0, 1, np.where(indicators[:, 1] == 1.0, 2, 0))
        raw_previous = np.array(
            [law.ARM_LABELS.index(LEVELS[int(code)]) for code in previous], dtype=int
        )
        return self._in_report_order(law.G2[w, raw_previous, l2])


def _learners(configuration: str) -> tuple[Any, Any, Any]:
    if configuration in {"overfit_crossfit", "overfit_control"}:
        return (
            DecisionTreeClassifier(min_samples_leaf=1, random_state=0),
            DecisionTreeRegressor(min_samples_leaf=1, random_state=0),
            KnownCategoricalMechanism(),
        )
    if configuration == "primary":
        return QuasiBinomialGLM(), QuasiBinomialGLM(), KnownCategoricalMechanism()
    q_correct = configuration in {"both_correct", "outcome_correct"}
    g_correct = configuration in {"both_correct", "mechanism_correct"}
    outcome = binary_law.CellMeans() if q_correct else DummyClassifier(strategy="prior")
    pseudo = binary_law.CellMeans() if q_correct else DummyRegressor(strategy="mean")
    if configuration == "binary_complement":
        mechanism: Any = BinaryComplementMechanism()
    else:
        mechanism = KnownCategoricalMechanism() if g_correct else DummyClassifier(strategy="prior")
    return outcome, pseudo, mechanism


def fit(
    frame: pd.DataFrame,
    *,
    cross_fit: bool,
    configuration: str = "both_correct",
    mutate_rule: bool = False,
    simultaneous: bool = False,
) -> Any:
    """Fit either registered construction through one result-identical adapter."""
    outcome, pseudo, treatment = _learners(configuration)
    use_cross_fit = cross_fit and configuration != "overfit_control"
    baseline = ["W", *(("U",) if "U" in frame else ())]
    return LTMLE(
        MUTATED_REGIMENS if mutate_rule else REGIMENS,
        reference=REFERENCE,
        outcome_learner=outcome,
        pseudo_learner=pseudo,
        treatment_learner=treatment,
        n_folds=N_FOLDS if use_cross_fit else 1,
        learner_folds=2,
        g_bounds=G_BOUNDS,
        simultaneous=simultaneous,
        max_iter=100,
        tol=1e-10,
        random_state=0,
    ).fit(
        frame,
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=baseline,
        time_varying=[[], ["L2"]],
    )


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    if scenario != SCENARIO:
        raise KeyError(scenario)
    return law.sample(law.PROBS, n, seed), dict(law.TRUTH)


def draw_for(
    record: StudyRecord, scenario: str, n: int, replicate: int
) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(record, draw_from_seed, scenario, n, replicate)


def result_rows(
    record: StudyRecord,
    result: Any,
    truth: Mapping[str, float],
    scenario: str,
    replicate: int,
) -> list[dict[str, Any]]:
    initials = {
        f"ey_regimen[{label}]": float(np.mean(result.fits[label].steps[0].initial))
        for label in REGIMENS
    }
    for label in REGIMENS:
        if label == REFERENCE:
            continue
        initials[f"ate_regimen[{label} vs {REFERENCE}]"] = (
            initials[f"ey_regimen[{label}]"] - initials[f"ey_regimen[{REFERENCE}]"]
        )
    rows = []
    for name in ESTIMANDS:
        estimate = result[name]
        low, high = estimate.ci
        reference = float(truth[name])
        rows.append(
            {
                "implementation": record.implementation,
                "scenario": scenario,
                "replicate": replicate,
                "n": result.n,
                "estimand": name,
                "truth": reference,
                "estimate": float(estimate.psi),
                "inference_estimate": float(estimate.psi),
                "std_error": float(estimate.std_error),
                "ci_lower": float(low),
                "ci_upper": float(high),
                "inference_scale": "identity",
                "covered": int(low <= reference <= high),
                "initial_estimate": initials[name],
            }
        )
    return rows


def _draw(record: StudyRecord, key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_for(record, scenario, n, replicate)


def _replicate(
    record: StudyRecord,
    cross_fit: bool,
    key: tuple[str, int, int],
    drawn: tuple[pd.DataFrame, dict[str, float]],
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    result = fit(frame, cross_fit=cross_fit, configuration="primary")
    sample = frame.copy()
    sample.insert(0, "row", np.arange(len(sample)))
    sample.insert(0, "fold", result.folds.assignment)
    sample.insert(0, "replicate", replicate)
    sample.insert(0, "scenario", scenario)
    truths = [
        {"scenario": scenario, "replicate": replicate, "estimand": name, "truth": value}
        for name, value in truth.items()
    ]
    return sample, truths, result_rows(record, result, truth, scenario, replicate)


def draw_and_fit(
    record: StudyRecord,
    *,
    cross_fit: bool,
    replicates: int,
    n: int,
    n_jobs: int = STUDY_JOBS,
) -> replication.PhaseResult:
    # Dependent: the sample R reads carries the fold assignment of the cleverly fit.
    outcomes = replication.fit_primary(
        [
            (scenario, replicate, n)
            for scenario in record.scenarios
            for replicate in range(replicates)
        ],
        partial(_replicate, record, cross_fit),
        draw=partial(_draw, record),
        n_jobs=n_jobs,
        implementation=record.implementation,
        seed_of=lambda key: replicate_seed(record, key[0], key[1]),
    )
    samples = pd.concat([sample for sample, _, _ in outcomes.kept], ignore_index=True)
    truths = pd.DataFrame([row for _, rows, _ in outcomes.kept for row in rows])
    estimates = pd.DataFrame([row for _, _, rows in outcomes.kept for row in rows])
    return replication.result(
        outcomes, estimates.loc[:, list(REPLICATE_COLUMNS)], samples=samples, truths=truths
    )


def _plan_labels(frame: pd.DataFrame, label: str) -> tuple[np.ndarray, np.ndarray]:
    node1, node2 = law.REGIMEN_ARMS[label]
    l2 = frame["L2"].to_numpy(dtype=int)
    first_code = np.full(len(frame), int(node1), dtype=int)
    second_code = (
        np.full(len(frame), int(node2), dtype=int)
        if np.ndim(node2) == 0
        else np.asarray(node2, dtype=int)[l2]
    )
    labels = np.asarray(law.ARM_LABELS, dtype=object)
    return labels[first_code], labels[second_code]


def _predict(learner: Any, design: np.ndarray, *, classification: bool) -> np.ndarray:
    if classification:
        probabilities = np.asarray(learner.predict_proba(design), dtype=float)
        classes = np.asarray(learner.classes_)
        matches = np.flatnonzero(classes == 1)
        if not matches.size:
            return np.zeros(len(design), dtype=float)
        return probabilities[:, int(matches[0])]
    return np.asarray(learner.predict(design), dtype=float)


def untargeted(
    frame: pd.DataFrame,
    label: str,
    configuration: str,
    folds: Any,
) -> float:
    r"""The same fold-specific sequential plug-in with every targeting update removed.

    The same backward recursion :func:`fit` runs -- regress the outcome among the units that
    stayed on the plan at both nodes, carry that prediction back as the earlier node's
    pseudo-outcome, regress again, average -- and the same two nuisance learners the
    configuration hands the estimator.  What it leaves out is the one step in between:
    :math:`\bar Q^*_t = \text{expit}(\text{logit}\,\bar Q_t + \epsilon_t)`, solved against the
    cumulative inverse probability.  So the difference between this and :func:`fit` is the
    targeting step and nothing else.

    "And nothing else" is why ``folds`` is an argument rather than an omission.  The
    cross-fitted row is a five-fold recursion, so a *pooled* plug-in would differ from it by
    the fluctuation plus whatever cross-fitting moves, and the family's displacement would
    credit the fluctuation with both.  Each training complement fits its own pair of
    regressions and each fold's held-out rows are read off its own, from the estimator's
    realized :class:`~cleverly.learners.crossfit.Folds` rather than a rebuild from a seed.
    The ordinary row declares one fold, whose training set is empty by construction; there
    the plug-in is the in-sample one the ordinary fit computes, which is what the branch
    below restores.

    Written longhand rather than by calling the estimator with the fluctuation disabled.  A
    flag on the estimator would make the control a statement about a branch in the code it is
    auditing; this is a second implementation of the plug-in, for the same reason
    :data:`law.REGIMEN_ARMS` restates :data:`law.REGIMEN_SPEC`.  On a sample that realises the
    law exactly it returns each regimen mean to the last bit, which is the check that it is
    the same recursion and not merely a similar one.
    """
    outcome, pseudo, _ = _learners(configuration)
    first, second = _plan_labels(frame, label)
    followed_one = frame["A1"].to_numpy() == first
    followed_two = followed_one & (frame["A2"].to_numpy() == second)
    baseline_names = ["W", *(("U",) if "U" in frame else ())]
    baseline = frame[baseline_names].to_numpy(dtype=float)
    history = np.column_stack([baseline, frame["L2"].to_numpy(dtype=float)])
    stitched = np.empty(len(frame), dtype=float)
    for training_rows, evaluated_rows in folds:
        training = np.zeros(len(frame), dtype=bool)
        training[training_rows] = True
        if not training_rows.size:
            training[:] = True
        later = clone(outcome).fit(
            history[training & followed_two], frame["Y"].to_numpy()[training & followed_two]
        )
        carried = _predict(later, history, classification=True)
        earlier = clone(pseudo).fit(
            baseline[training & followed_one], carried[training & followed_one]
        )
        stitched[evaluated_rows] = _predict(earlier, baseline[evaluated_rows], classification=False)
    return float(np.mean(stitched))
