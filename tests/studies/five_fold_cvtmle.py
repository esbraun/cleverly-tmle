"""Stacked point-treatment CV-TMLE at five outer folds (X310).

The support label of a cross-fitted fit covers the fold counts its study measured. The plain
stacked ``TMLE`` rows (``T02``) rest on ``canonical-cvtmle`` and on the ``default_fit`` cell of
``default-simultaneous-bands``, and both ran ten folds. This study repeats them at five folds, so
the rows can cover five folds as well. Each training split then holds 80% of the sample, not 90%.

Taken from the two studies: the laws, the exact truths, the GLM learners, the fixed propensity
bounds, the unstratified split, the margins, every gate and every property family except
``fold_policy``, which reports and gates nothing. Changed: ``N_FOLDS``, the seeds and the
replication counts. The ten-fold ``default_fit`` scenario also gates pointwise intervals at the
default propensity bound; here the primary phase does that at the fixed bounds, and neither
bound binds on that law. The primary phase measures every estimand of ``canonical-cvtmle``, the risk
ratio and the odds ratio included, because the row licenses those ratios too. The study has no
comparator.

Declared before the run
-----------------------

* **Seeds.** Every sample comes from a root of this study. No stream is shared with
  ``canonical-cvtmle``, ``default-simultaneous-bands`` or the sizing pilot.
* **Folds.** Every cross-fitted fit of every phase passes :func:`require_five_folds`, which stops the
  run on any split but one plain five-fold split and on a fold-evaluated estimate.
* **Sizes.** The counts below give all gated cells together a pass probability of at least 0.90 when
  the method is right. ``tests/unit/test_five_fold_cvtmle_design.py`` computes it.
* **Red cells.** Every cell is gated. A red ``interval_calibration`` cell is a finite-sample red only
  when the 99% interval of its SE ratio contains 1, the upper end of its coverage interval is at or
  above 0.95, and a diagnosis finds no defect. Any other red cell is a defect suspect and is
  diagnosed before anything is registered. No cell is declared as an expected red, and no cell
  has a conservative reading.
* **Use.** The primary ``binary`` rows and the two ``default_fit`` cells bear on ``T02.binary`` alone,
  the primary ``continuous`` rows on ``T02.continuous`` alone, and every other property cell on both.
  A row goes to five folds only if every cell that bears on it passes. A finite-sample red
  counts as a red here.
* **Publication.** ``reporting``: a red result is written and published as red, with an owner.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import canonical_cvtmle
from tests.studies.canonical_tmle import SCENARIO_ESTIMANDS
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.seeds import draw_replicate

N_FOLDS = 5
PRIMARY_REPLICATES = 4_000
PRIMARY_N = canonical_cvtmle.PRIMARY_N
SEED = 2026122401
RESAMPLING_SEED = 2026122402

#: The property families of ``canonical-cvtmle`` without ``fold_policy``, and the joint band.
PROPERTY_CELLS = {
    **{
        family: cells
        for family, cells in canonical_cvtmle.PROPERTY_CELLS.items()
        if family != "fold_policy"
    },
    "simultaneous_coverage": (
        "default_fit__simultaneous_band",
        "default_fit__pointwise_joint_control",
    ),
}

STUDY = StudyRecord(
    name="stacked point-treatment CV-TMLE at five folds",
    slug="five-fold-cvtmle",
    artifacts=ROOT / "tests" / "canonical" / "five_fold_cvtmle",
    document="docs/technical-reference/method-evidence/five-fold-cvtmle.md",
    anchor="stacked-point-treatment-cv-tmle-at-five-folds",
    scenarios=SCENARIO_ESTIMANDS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-five-fold-cvtmle",
    reference=None,
    failure_bound={"cleverly-five-fold-cvtmle": 0.01},
    modules=(
        "tests/conftest.py",
        "tests/studies/bounded_cv_laws.py",
        "tests/studies/canonical_cvtmle.py",
        "tests/studies/canonical_properties.py",
        "tests/studies/canonical_tmle.py",
        "tests/studies/cvtmle_properties.py",
        "tests/studies/five_fold_cvtmle.py",
        "tests/studies/five_fold_cvtmle_properties.py",
        "tests/studies/fractional_glm.py",
        "tests/studies/point_study_helpers.py",
    ),
    runner_module="tests.studies.five_fold_cvtmle",
    properties_module="tests.studies.five_fold_cvtmle_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
)

CONFIGURATION = {
    **canonical_cvtmle.CONFIGURATION,
    "n_folds": N_FOLDS,
    "folds": "one unstratified five-fold split of each sample, drawn by the estimator",
    "simultaneous_intervals": "the default_fit cells only",
    "default_fit": (
        "TMLE(n_folds=5) with outcome_learner and treatment_learner "
        "LogisticRegression(C=1e6, max_iter=2000) on W1..W3 and random_state=0, on the binary law "
        "at n = 1000; every other argument at its shipped default, the default estimands, the "
        "default simultaneous band and g_bounds='auto' included"
    ),
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One sample of a ``canonical-tmle`` law from an explicit seed."""
    return canonical_cvtmle.draw_from_seed(scenario, n, seed)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def require_five_folds(result: Any) -> Any:
    """``result``, or :class:`RuntimeError` when it is not a stacked fit on one five-fold split."""
    canonical_cvtmle.assert_unstratified_scheme(result)
    plan = result.config.crossfit
    held_out = [len(test) for _, test in result.nuisance.folds]
    if (plan.n_folds, plan.repeats, len(held_out)) != (N_FOLDS, 1, N_FOLDS):
        raise RuntimeError(
            f"this study fits one split of {N_FOLDS} folds, and the fit realized "
            f"{plan.repeats} split(s) of {plan.n_folds} with {len(held_out)} held-out parts"
        )
    if result.cv_targeting is not None:
        raise RuntimeError("this study evaluates over the whole sample, not fold by fold")
    return result


def fit_cleverly(frame: pd.DataFrame, scenario: str) -> Any:
    """The ``canonical-cvtmle`` fit of ``scenario`` at five folds."""
    return require_five_folds(
        canonical_cvtmle.cv_fit(
            frame,
            binary=scenario == "binary",
            estimands=SCENARIO_ESTIMANDS[scenario],
            n_folds=N_FOLDS,
            cv_evaluation=False,
        )
    )


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """The primary rows of one replication."""
    return canonical_cvtmle.rows_from_result(
        STUDY, fit_cleverly(frame, scenario), truth, scenario, replicate
    )


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    return canonical_cvtmle.fitted_rows(
        STUDY, draw_scenario, cleverly_rows, replicates=replicates, n=n, n_jobs=n_jobs
    )
