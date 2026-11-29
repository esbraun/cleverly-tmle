r"""Declared evidence for ``ratio_trim=`` on the hazard LTMLE (``option-ratio-trim-hazard``).

The subject is ``LTMLE(survival_model="hazard", ratio_trim=q)``: every per-node factor
:math:`e_{r,s} = q_{r,s} / (g_s c_s)` of the hazard clever covariate's weight above the
regimen's threshold, the type-7 quantile of ``lmtp``'s ``n x T`` entries, is replaced by that
threshold at every arm, and the fit solves the trimmed score (X80).  The estimand does not
change, but the remainder keeps a term first order in the hazard error on the trimmed share, so
the trimmed fit is consistent when every hazard model is, and the package withholds its
interval (``trimmed_ratio_plugin``).  Under a binding trim each regimen is targeted by its own
walk inside the fit, so a regimen's estimate is its fit alone.  The row claims the point only,
and only with the study's node-wise logistic hazards.  The law, learners, settings and limits
are :mod:`tests.studies._option_trim_hazard_law`; the property families are
:mod:`tests.studies.option_ratio_trim_hazard_properties`:

* ``hazard_trim_point``: per horizon and one step, in sample and cross-fitted, trimmed at 0.95
  with the correct hazards; always-treat and the known policy, 8 gated bias positives.
* ``hazard_trim_necessity``: the W-blind hazards trimmed at 0.95 in every setting, always-treat
  (4 gated controls, bias beyond the margin); the W-blind hazards untrimmed, in sample,
  always-treat and the policy (4 gated positives, double robustness).
* ``hazard_trim_reported``: never-treat in every fit, the policy's W-blind trimmed fits, the fits
  trimmed at 0.99, the untrimmed correct fits, and the trimmed share of each regimen's node-1
  factors.  On ``LH`` the trim binds at node 1 only: a later factor is ``1 / c <= 1.0821``,
  below the smallest threshold (1.488, the policy's at 0.95), so its population share is zero,
  a fitted retention would have to fall below 0.67 to move one, and it is not a cell.  The cap of a
  later-node factor is covered by the fast-tier held-law hand check instead
  (``tests/unit/test_longitudinal_ratio_trim_hazard.py``,
  ``TestTheHandConstruction::test_the_held_weights_equal_the_hand_construction``, whose
  threshold lies below one, and its ``node_one_only`` mutation control).

**Primary.**  The per-horizon in-sample fit trimmed at 0.95 with the correct hazards, always-treat,
on ``LH``.  Its scenario is point-only: the truth row passes on the bias leg alone, and its
coverage and SE ratio, read from the plug-in diagnostic, are published.  The truth row gates
beside the 16 gated property cells, and the red-cell reading names it.

**No comparator.**  No package trims the hazard clever covariate's weight by a quantile: ``lmtp``
trims its iterated-mean ratios and fits no hazard, ``survtmle`` and ``concrete`` bound the
mechanism from below.  The study reads every cell against its exact truth.

**Publication policy** is ``reporting``.  The red-cell reading is declared in
``tests/canonical/option_ratio_trim_hazard/regenerate.py`` before any run.

**Registered.**  The pilot and the declared run followed the design review; every gated row
passes in the committed run, and the record backs the support rows ``G65``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _option_trim_hazard_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

SLUG = "option-ratio-trim-hazard"
SEED = 20268041
RESAMPLING_SEED = 20268042
FAILURE_BOUND = 0.01
IMPLEMENTATION = "cleverly"

#: The primary phase: the per-horizon in-sample fit trimmed at 0.95 with the correct hazards,
#: always-treat, on ``LH`` at n = 2,000.
PRIMARY_SCENARIO = law.LAW
PRIMARY_SETTING = "iterative_in_sample_right_trim95"
PRIMARY_REGIMEN = "always"
PRIMARY_N = 2_000
PRIMARY_REPLICATES = 1_200
PRIMARY_ESTIMANDS = (law.estimand(PRIMARY_REGIMEN),)

#: Filled by :mod:`tests.studies.option_ratio_trim_hazard_properties`, which this module cannot
#: import; the design test pins the two equal.
PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    "hazard_trim_point": tuple(
        f"{targeting}_{fold}_{regimen}"
        for targeting in ("iterative", "one_step")
        for fold in ("in_sample", "stacked")
        for regimen in ("always", "policy")
    ),
    "hazard_trim_necessity": (
        *(
            f"{targeting}_{fold}_always_trimmed"
            for targeting in ("iterative", "one_step")
            for fold in ("in_sample", "stacked")
        ),
        *(
            f"{targeting}_in_sample_{regimen}_untrimmed"
            for targeting in ("iterative", "one_step")
            for regimen in ("always", "policy")
        ),
    ),
    "hazard_trim_reported": (
        *(
            f"{setting}_{regimen}"
            for setting, regimens in (
                ("iterative_in_sample_right_trim95", ("never",)),
                ("iterative_stacked_right_trim95", ("never",)),
                ("iterative_in_sample_wrong_trim95", ("policy", "never")),
                ("iterative_stacked_wrong_trim95", ("policy", "never")),
                ("iterative_in_sample_wrong_untrimmed", ("never",)),
                ("iterative_in_sample_right_trim99", tuple(law.MASS)),
                ("iterative_in_sample_wrong_trim99", tuple(law.MASS)),
                ("iterative_in_sample_right_untrimmed", tuple(law.MASS)),
                ("one_step_in_sample_right_trim95", ("never",)),
                ("one_step_stacked_right_trim95", ("never",)),
                ("one_step_in_sample_wrong_trim95", ("policy", "never")),
                ("one_step_stacked_wrong_trim95", ("policy", "never")),
                ("one_step_in_sample_wrong_untrimmed", ("never",)),
                ("one_step_in_sample_right_trim99", tuple(law.MASS)),
                ("one_step_in_sample_wrong_trim99", tuple(law.MASS)),
                ("one_step_in_sample_right_untrimmed", tuple(law.MASS)),
            )
            for regimen in regimens
        ),
        *(
            f"share_{setting}_{regimen}_node1"
            for setting in (
                "iterative_in_sample_right_trim95",
                "iterative_stacked_right_trim95",
                "iterative_in_sample_right_trim99",
            )
            for regimen in law.MASS
        ),
    ),
}

STUDY = StudyRecord(
    name="Ratio trimming on the hazard LTMLE",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "option_ratio_trim_hazard",
    document="docs/technical-reference/method-evidence/option-ratio-trim-hazard.md",
    anchor="ratio-trimming-on-the-hazard-ltmle",
    scenarios={PRIMARY_SCENARIO: PRIMARY_ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    point_only_scenarios=frozenset({PRIMARY_SCENARIO}),
    modules=(
        "tests/studies/canonical_option_ratio_trim_hazard.py",
        "tests/studies/option_ratio_trim_hazard_properties.py",
        "tests/studies/_option_trim_hazard_law.py",
        "tests/studies/_option_trim_law.py",
        "src/cleverly/longitudinal/ratio_trim.py",
        "src/cleverly/longitudinal/estimator.py",
        "src/cleverly/longitudinal/hazard.py",
        "src/cleverly/inference/influence.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.canonical_option_ratio_trim_hazard",
    properties_module="tests.studies.option_ratio_trim_hazard_properties",
    property_cells=PROPERTY_CELLS,
    calibration_efficiency_ratio=False,
    publication_policy="reporting",
)

CONFIGURATION = {
    "construction": "in-sample and 5-fold cross-fitted hazard LTMLE, per horizon and one step, "
    "with ratio_trim=",
    "law": "W ~ U(0, 1); A ~ Bernoulli(expit(-3 + 4 W)); C1, C2, C3 ~ Bernoulli(expit(2.5 + 0.5 W)) "
    "before each node's event; one cause, lambda(k | a, W) = expit(-2.5 - 2 W + 0.5 a) at every "
    "node",
    "regimens": {"always": 1, "policy": f"known q(1 | W) = {law.POLICY_P}", "never": 0},
    "estimand": "the risk F(3) of each regimen",
    "truth": {regimen: law.truth(regimen) for regimen in law.MASS},
    "hazard_learner": "node-wise logistic regression in (W, A) by Newton; wrong: the same "
    "without W",
    "mechanism_learners": "unpenalized logistic regression in W by Newton (treatment, censoring)",
    "ratio_trim": {"gated": law.TRIM, "reported": law.REPORTED_TRIM},
    "g_bounds": list(law.G_BOUNDS),
    "max_iter": law.MAX_ITER,
    "tol": law.TOL,
    "step_size": law.STEP_SIZE,
    "n_folds": {"in_sample": 1, "stacked": law.N_FOLDS},
    "simultaneous_intervals": False,
}


# ---------------------------------------------------------------------------- primary


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one primary sample from an explicit seed for the published-seed audit."""
    if scenario not in STUDY.scenarios:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    return law.sample(n, seed), {PRIMARY_ESTIMANDS[0]: law.truth(PRIMARY_REGIMEN)}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one replication from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def initial_level(result: Any, regimen: str, horizon: int = law.T) -> float:
    """The plug-in of ``regimen``'s risk at ``horizon`` at the initial hazards.

    Each fit's targeting record holds the initial plug-in of every target its walk solved, as
    ``(label, cause, horizon)`` in ``targets`` order.
    """
    record = result.fits[f"{regimen} @ t={horizon}"].hazard
    for target, value in zip(record.targets, record.initial_levels, strict=True):
        if target[0] == regimen and target[2] == horizon:
            return float(value)
    raise KeyError(f"no initial level of {regimen} at t={horizon}")


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """Fit one primary sample and convert it to the shared replication schema.

    The trimmed fit withholds its interval, so the row reads the plug-in diagnostic
    (:func:`~tests.studies.evidence.schema.reported_inference`).
    """
    result = law.fit(frame, law.SETTINGS[PRIMARY_SETTING])
    (name,) = PRIMARY_ESTIMANDS
    estimate = result.estimates[name]
    std_error, low, high = reported_inference(estimate)
    reference = float(truth[name])
    return [
        {
            "implementation": STUDY.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": len(frame),
            "estimand": name,
            "truth": reference,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": std_error,
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= reference <= high),
            "initial_estimate": initial_level(result, PRIMARY_REGIMEN),
        }
    ]


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    return cleverly_rows(frame, truth, scenario, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    outcomes = replication.fit_primary(
        [(PRIMARY_SCENARIO, replicate, n) for replicate in range(replicates)],
        _replicate,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for rows in outcomes.kept for row in rows])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


def truth_table() -> Mapping[str, Mapping[str, float]]:
    """The exact truth of every primary estimand, by scenario."""
    return {PRIMARY_SCENARIO: {PRIMARY_ESTIMANDS[0]: law.truth(PRIMARY_REGIMEN)}}


__all__ = [
    "PROPERTY_CELLS",
    "STUDY",
    "draw_and_fit",
    "draw_scenario",
    "truth_table",
]
