r"""Registered evidence for repeated two-fold SNMM fits (``structural-nested-mean-repeated``).

The repeated-split supplement of ``structural-nested-mean`` (X165-F10b, route (d) of
``plan-decision-records.md`` rev 3).  The subject is
:class:`~cleverly.longitudinal.StructuralNestedMean` at ``n_folds=2, repeats=11``: eleven
complete two-fold fits whose median the estimator reports with the split-adjusted variance of
Chernozhukov et al. (2018), Definition 3.3 and equation (3.14).  Every fit is
:func:`tests.studies.canonical_structural_nested_mean.fit`, the base study's own fit, with the
outer split replaced: its ``GLM`` nuisances (correct on these laws), its learner orders, a
Gaussian outcome, the Rademacher multiplier and ``random_state=0``.

**Scope.**  The licensing scenarios of the two base rows this study mirrors:

=======  ============================================  ======================================
setup    what it shows                                 base row it extends
=======  ============================================  ======================================
``S2``   two binary nodes, ``phi = 1``                 ``G42.two_nodes``
``H``    :math:`\phi_1 = (1, W)`, :math:`\phi_2 =       ``G42.two_nodes``
         (1, W, A_1)`
``P``    a past-treatment feature                      ``G42.two_nodes``
``M``    the second treatment reads the first          ``G42.two_nodes``
         covariate
``L``    :math:`\phi_2 = (1, S_2)`, no regimen         ``G42.covariate_feature``
=======  ============================================  ======================================

No negative control of the base study, no model check, no positivity report and no law ``N``:
no repeated row would cite them.

**Phases** (:mod:`tests.studies.structural_nested_mean_repeated_properties` declares the
property families):

* *primary*: every estimand of the five scenarios at :data:`PRIMARY_N` with
  :data:`PRIMARY_REPLICATES`, on this study's own seed (:data:`SEED`).  The truth rows read
  alike with the base study's; no comparator is claimed, so 1,600 is kept for symmetry only.
* *interval_calibration*: every label of the five setups at n = 2,000, at the count the sizing
  rule of :mod:`tests.studies.structural_nested_mean_repeated_run` sets from the committed
  10-fold ratios plus a paired pilot shift, with the two derived controls of each label; and the
  same cells for a single five-fold split (the ``_k5`` labels, decision E5).
* *root_n_and_efficiency* and *root_n_rate*: every label of ``S2`` and ``H`` at n = 500, 2,000
  and 8,000, 1,000 replicates per rung, read under the shared ladder rule.
* *split_variance_witness*: three readings of every repeated calibration and ladder fit, from
  the per-split estimates the fit keeps in ``result.repeats`` (no further fit).  ``indep`` is
  the median point with variance ``median(s_r^2) / S`` (a collapsed split variance): a
  must-fail witness, which passes when its SE-ratio interval lies wholly below the calibration
  band.  ``draw0`` (the first split's own estimate and interval) and ``nospread`` (the median
  point with variance ``median(s_r^2)``) are descriptive: on these thick laws the split noise
  almost vanishes, so both are expected to calibrate, and the page says that the cells do not
  separate eleven splits from one.

**Seeds.**  The primary takes this study's own roots.  Every property fit set draws the base
study's sample of the same name (``calibration_<setup>``, ``ladder_<setup>_n_<n>``): the draws
are paired with the committed ten-fold replicates on purpose, so each cell publishes a paired
reading against them (a descriptive artifact; it gates nothing).  The five-fold arm draws the
calibration samples too.  ``tests/unit/test_study_seed_roots.py`` lists the pairing.

**Declared before the run.**  The rules are the base study's: the calibration rule (99% SE-ratio
interval inside (0.93, 1.07), 99% coverage interval inside (0.92, 0.98)) and
``bias_equivalent`` at 0.25 SD on every positive calibration cell; the shared ladder rule
(coverage lower end at least 0.90, the sanity SE band, bias).  The ``indep`` witness must fail
in every label at every size; a run where one passes is a red row.  The design expects no red
row (:data:`EXPECTED_RED` is empty).  A replicate whose fit raises a recordable error is
recorded and never redrawn; the declared failure bound is :data:`FAILURE_BOUND` per cell.  No
budget, margin, law, learner or seed moves after a verdict is seen.  If the sizing rule asks for
review (:func:`tests.studies.structural_nested_mean_repeated_run.size`), the run stops for a
design decision; it never proceeds by raising R past the rule.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import canonical_structural_nested_mean as base
from tests.studies import structural_nested_mean_laws as laws
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

SEED = 2026121711
RESAMPLING_SEED = 2026121712

#: The outer folds and splits of every repeated fit.
OUTER_FOLDS = 2
REPEATS = 11
#: The folds of the single-split arm of decision E5.
FIVE_FOLDS = 5
#: The fold count of the base study's references, which the pilot fits beside each arm.
BASE_FOLDS = base.DEFAULT_FOLDS

PRIMARY_N = 2_000
CALIBRATION_N = PRIMARY_N
PRIMARY_REPLICATES = 1_600
#: The ladder of every ``S2`` and ``H`` label: the base study's sizes.
LADDER = base.LADDER
FAILURE_BOUND = 0.01

IMPLEMENTATION = "cleverly-structural-nested-mean-repeated"

#: The setups, in the base study's order.
SETUPS: tuple[str, ...] = ("S2", "H", "P", "M", "L")
#: The setups with a ladder over every label.
LADDER_SETUPS: tuple[str, ...] = ("S2", "H")

SETUP_OF: dict[str, str] = {name.lower(): name for name in SETUPS}
SCENARIOS: dict[str, tuple[str, ...]] = {
    scenario: laws.setup(name).estimands for scenario, name in SETUP_OF.items()
}

label_of = base.label_of

#: ``label -> (setup, estimand)`` of every repeated calibration label (29).
TARGETS: dict[str, tuple[str, str]] = {
    label_of(setup, estimand): (setup, estimand)
    for setup in SETUPS
    for estimand in laws.setup(setup).estimands
}
CALIBRATION_LABELS: tuple[str, ...] = tuple(TARGETS)
#: The suffix of a five-fold label: ``s2_blip_a1_l1_k5``.
FIVE_FOLD_SUFFIX = "_k5"
FIVE_FOLD_TARGETS: dict[str, tuple[str, str]] = {
    f"{label}{FIVE_FOLD_SUFFIX}": target for label, target in TARGETS.items()
}
FIVE_FOLD_LABELS: tuple[str, ...] = tuple(FIVE_FOLD_TARGETS)
#: ``label -> (setup, estimand)`` of every ladder label (15).
LADDER_TARGETS: dict[str, tuple[str, str]] = {
    label: target for label, target in TARGETS.items() if target[0] in LADDER_SETUPS
}
LADDER_LABELS: tuple[str, ...] = tuple(LADDER_TARGETS)

#: The three readings of the per-split estimates; ``indep`` is the must-fail witness.
WITNESS_KINDS: tuple[str, ...] = ("indep", "draw0", "nospread")
MUST_FAIL_WITNESS = "indep"

WITNESS_FAMILY = "split_variance_witness"

PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    "interval_calibration": tuple(
        f"{label}__{kind}"
        for label in (*CALIBRATION_LABELS, *FIVE_FOLD_LABELS)
        for kind in ("correctly_specified", "shrunken_se_control", "noise_control")
    ),
    "root_n_and_efficiency": tuple(
        f"{label}__n_{size}" for label in LADDER_LABELS for size in LADDER
    ),
    "root_n_rate": tuple(
        f"{label}__{suffix}"
        for label in LADDER_LABELS
        for suffix in ("empirical_sd", "reported_se")
    ),
    WITNESS_FAMILY: (
        *(f"{label}__{kind}" for label in CALIBRATION_LABELS for kind in WITNESS_KINDS),
        *(
            f"{label}__n_{size}_{kind}"
            for label in LADDER_LABELS
            for size in LADDER
            for kind in WITNESS_KINDS
        ),
    ),
}

#: The property rows declared red: none.
EXPECTED_RED: tuple[str, ...] = ()


@dataclass(frozen=True)
class SupportDeclaration:
    """The support key one setup's fits record, as the repeated-key options of X165-F10b.

    Every key of this study also reads the ``snmm`` engine, a gaussian unbounded outcome,
    complete data, i.i.d. unweighted data and ``GLM`` learners in both roles.

    Parameters
    ----------
    splitting : tuple of str
        ``("cross_fitted", "repeated")`` for a repeated fit, ``("cross_fitted",)`` for the
        five-fold arm.
    covariate_features : bool
        Whether a blip feature reads a time-varying covariate.
    regimens : bool
        Whether the fit declares static regimens.
    options : dict
        The repeated-key options the fit must record, ``units`` excluded: ``units`` is the
        draw's size, read as a range (at least :data:`UNITS_FLOOR`).
    """

    splitting: tuple[str, ...] = ("cross_fitted", "repeated")
    covariate_features: bool = False
    regimens: bool = True
    options: Mapping[str, Any] = field(
        default_factory=lambda: {
            "split_source": "drawn",
            "outer_folds": OUTER_FOLDS,
            "repeats": REPEATS,
        }
    )


#: The ``units`` floor of the repeated rows: the lowest ladder rung.  The design test reads the
#: recorded ``units`` as a range, never by equality, since every key is n-specific.
UNITS_FLOOR = min(LADDER)

SUPPORT_KEYS: dict[str, SupportDeclaration] = {
    "S2": SupportDeclaration(),
    "H": SupportDeclaration(),
    "P": SupportDeclaration(),
    "M": SupportDeclaration(),
    "L": SupportDeclaration(covariate_features=True, regimens=False),
}
#: The five-fold arm keys as the base rows do: a single split, no repeated options.
FIVE_FOLD_SUPPORT_KEYS: dict[str, SupportDeclaration] = {
    name: SupportDeclaration(
        splitting=("cross_fitted",),
        covariate_features=declared.covariate_features,
        regimens=declared.regimens,
        options={},
    )
    for name, declared in SUPPORT_KEYS.items()
}


class SplitMismatch(AssertionError):
    """A repeated fit combined other splits than the declared ones.

    An ``AssertionError`` stops the run: a fit that drew fewer splits, or splits of another fold
    count, would calibrate a different estimator under this study's name.
    """


def fit(
    name: str,
    frame: pd.DataFrame,
    *,
    folds: int = OUTER_FOLDS,
    repeats: int = REPEATS,
    random_state: int = 0,
) -> Any:
    """One fit of setup ``name``: the base study's fit at ``folds`` outer folds and ``repeats``.

    The default is the study's subject, two folds with eleven splits.  ``folds=5, repeats=1``
    is the five-fold arm and ``folds=10, repeats=1`` the base study's own fit.
    """
    return base.fit(name, frame, folds=folds, repeats=repeats, random_state=random_state)


def require_splits(result: Any, names: Any, *, folds: int, repeats: int) -> None:
    """Raise unless the fit combines ``repeats`` distinct splits of ``folds`` realized folds.

    Each read estimate must also carry the influence-curve status
    (:func:`tests.studies.canonical_structural_nested_mean.require_status`).
    """
    base.require_status(result, names)
    if len(result.repeats) != repeats:
        raise SplitMismatch(f"the fit combines {len(result.repeats)} splits, not {repeats}")
    realized = {int(part.folds.n_folds) for part in result.repeats}
    if realized != {folds}:
        raise SplitMismatch(f"the fit's splits have {sorted(realized)} folds, not {folds}")


CONFIGURATION = {
    "estimator": "StructuralNestedMean",
    "subject": {"n_folds": OUTER_FOLDS, "repeats": REPEATS, "random_state": 0},
    "five_fold_arm": {"n_folds": FIVE_FOLDS, "repeats": 1, "random_state": 0},
    "fit": "tests.studies.canonical_structural_nested_mean.fit (GLM nuisances, base orders)",
    "setups": list(SETUPS),
    "ladder": {setup: list(LADDER) for setup in LADDER_SETUPS},
    "calibration_n": CALIBRATION_N,
    "paired_with": "structural-nested-mean property samples of the same fit-set name",
    "witnesses": {
        "indep": "median point, variance median(s_r^2) / S; must fail below the band",
        "draw0": "the first split's own estimate and interval; descriptive",
        "nospread": "median point, variance median(s_r^2); descriptive",
    },
    "support_keys": {
        name: {
            "splitting": list(declared.splitting),
            "covariate_features": declared.covariate_features,
            "regimens": declared.regimens,
            "options": dict(declared.options),
            "units": f">= {UNITS_FLOOR}",
        }
        for name, declared in SUPPORT_KEYS.items()
    },
    "expected_red": list(EXPECTED_RED),
    "reference": "none: EconML DynamicDML has no repeated-split mode",
}

STUDY = StudyRecord(
    name="structural nested mean model, repeated two-fold splits",
    slug="structural-nested-mean-repeated",
    artifacts=ROOT / "tests" / "canonical" / "structural_nested_mean_repeated",
    document="docs/technical-reference/method-evidence/structural-nested-mean-repeated.md",
    anchor="structural-nested-mean-model-repeated-two-fold-splits",
    scenarios=dict(SCENARIOS),
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    calibration_efficiency_ratio=False,
    modules=(
        "tests/studies/structural_nested_mean_repeated.py",
        "tests/studies/structural_nested_mean_repeated_properties.py",
        "tests/studies/structural_nested_mean_repeated_run.py",
        "tests/studies/canonical_structural_nested_mean.py",
        "tests/studies/structural_nested_mean_properties.py",
        "tests/studies/structural_nested_mean_laws.py",
        "tests/discrete_law_structural.py",
    ),
    runner_module="tests.studies.structural_nested_mean_repeated",
    properties_module="tests.studies.structural_nested_mean_repeated_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    property_artifacts=("paired-readings.csv", "split-redraws.csv"),
)

# --------------------------------------------------------------------------------- primary


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One draw of ``scenario``'s law, with its exact truths."""
    name = SETUP_OF[scenario]
    return laws.sample(name, n, seed), laws.truths(name)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def result_rows(
    result: Any, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """The replication rows of one fit.  A median of draws has no single plug-in."""
    rows = []
    for name in SCENARIOS[scenario]:
        estimate = result[name]
        low, high = estimate.ci
        reference = float(truth[name])
        rows.append(
            {
                "implementation": IMPLEMENTATION,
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
                "initial_estimate": float("nan"),
            }
        )
    return rows


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    result = fit(SETUP_OF[scenario], frame)
    require_splits(result, SCENARIOS[scenario], folds=OUTER_FOLDS, repeats=REPEATS)
    return result_rows(result, truth, scenario, replicate)


def primary_keys(replicates: int, n: int) -> list[tuple[str, int, int]]:
    """Every primary key, ``(scenario, replicate, n)``, in the published order."""
    return [(scenario, replicate, n) for replicate in range(replicates) for scenario in SCENARIOS]


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication, one checkpoint per key."""
    outcomes = replication.fit_primary(
        primary_keys(replicates, n),
        _replicate,
        draw=_draw,
        n_jobs=n_jobs,
        implementation=IMPLEMENTATION,
        rows_at=None,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for value in outcomes.kept for row in value])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])


__all__ = ["STUDY", "draw_and_fit", "fit"]
