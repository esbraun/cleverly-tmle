r"""Registered evidence for the sequentially doubly robust estimator (``longitudinal-sdr``).

The subject is :class:`~cleverly.longitudinal.SDR`, the estimator of Díaz, Williams, Hoffman
and Schenck (2023, Section 5.3), paired with R ``lmtp`` 1.5.4's ``cf_sdr`` and
``theta_dr(is_sdr = TRUE)``.  Five primary scenarios:

===============================  ==========================================================
scenario                         subject and pairing
===============================  ==========================================================
``sdr_end_of_study``             the censored law of ``make_longitudinal``, plans ``never``,
                                 ``always`` and the dynamic rule, one fold.  Margins
``sdr_end_of_study_crossfit``    the same plans at five folds.  Margins
``sdr_survival``                 the censored survival law of
                                 ``make_longitudinal_survival``, risks at horizons 1 and 2,
                                 one fold.  Margins
``sdr_mtp``                      the continuous-dose law of ``longitudinal-mtp`` and its four
                                 plans, one fold.  Gate G1 (exact)
``sdr_policy``                   the three-level law of ``stochastic-categorical-ltmle`` and
                                 its plans ``low``, ``mix`` and ``taper``, one fold.  ``mix``
                                 is gate G1 (exact); ``low``, ``taper`` and the contrasts read
                                 margins
===============================  ==========================================================

**The same ratio array on both sides.**  ``lmtp`` is handed the per-node ratio this package
divides by, and the value each copy of a unit takes at each node, both written beside the
replicate data (columns ``ratio__<plan>__<node>`` and ``shift__<plan>__<node>__<copy>``).
Column :math:`t` of the ratio is :math:`\pi_t\,1\{C_t = 1\} / (g_t c_t)` at the observed arm,
zero where the unit leaves the plan at node :math:`t`.  :func:`supplied_ratios` builds it from
the fit's own plans and mechanism, and :func:`check_ratios` asserts that its running products
are the partial weights :math:`W_{1,s}` the engine reads.  Every mechanism here is known
(:class:`~tests.studies.canonical_ltmle.KnownLongitudinalMechanism`,
:class:`~tests.studies.categorical_longitudinal_common.KnownCategoricalMechanism`, or the
oracle binned density of ``longitudinal-mtp``), so the ratio does not depend on the fold.
With fold-free ratios the training-fold recursion equals ``lmtp::cf_sdr`` (``docs/
technical-reference/longitudinal-tmle.md``, "Cross-fitting"), and ``lmtp`` never fits a
density ratio (``cf_density_ratios`` is not called).

**Learners.**  The regression at the horizon is a quasibinomial GLM and every earlier one is
least squares, which is ``lmtp``'s ``SL.glm`` with the binomial family at the outcome and the
gaussian family on the transformed outcome.  A transform can leave :math:`[0, 1]`, so the
pseudo learner is unclipped on both sides.

**Pairing reading** (``X4-plan.md`` 6.2, declared before any run).  ``cleverly`` fits a label or
rule node on the units that follow the plan, with no arm column.  ``lmtp`` fits every
uncensored unit with the natural :math:`A_t` in the design.  On a continuous history the two
GLM fits differ, so the paired rows of ``sdr_end_of_study``, ``sdr_end_of_study_crossfit``,
``sdr_survival`` and the label and partial-policy rows of ``sdr_policy`` read the default
``Margins()``.  At an all-MTP or all-policy plan both designs span the same columns, so the
``sdr_mtp`` rows and ``ey_regimen[mix]`` are exactness witnesses (gate G1: below
:data:`SMOKE_GATE` on estimate and standard error in a pre-declaration smoke of three
replicates).  Gate G2 fits saturated cell means on both sides of a discrete law, where the
pooled and stratified fits coincide, at one and five folds
(``tests/canonical/longitudinal_sdr/gates.py``).

**Properties.** :mod:`tests.studies.longitudinal_sdr_properties` declares every family.

**Red-cell route** (declared before any run).  The study publishes under ``reporting``,
because the harness reads one policy per study and a margins row may need an owner.  A red
primary truth row of ``cleverly``, a red G1 row or a failed G2 gate blocks the merge and gets a
diagnosis; ``tests/unit/test_longitudinal_sdr_design.py`` fails on any of them.  A red margins
row gets a diagnosis; if it reads as the stratified-versus-pooled design difference, it gets an
owner row, declared before any re-run.  A red property cell that reads as a finite-sample limit
gets an owner row the same way.  A replication that raises is never redrawn; the failing cell
drops to its owner with its failure count stated as a page limit, and the run repeats without
it.  No budget, margin, law, learner, fold count or seed moves after a verdict is seen.

**Re-declaration of 2026-11** (under the red-cell rule of 2026-10-07: a design error that makes
a cell measure the wrong thing is fixed and re-run under a fresh declaration).  The first run read
``sequential_double_robustness/both_correct__n_2000`` red on its coverage floor alone (0.911,
99% interval 0.885 to 0.933).  Its n of 2,000 is below the exact-law tail size :math:`n_\kappa`
= 2,326 of ``ate_regimen[always vs never]`` on the family law, so its Wald coverage was never in
the regime a gated claim needs (the X39 rule, ``WALD_REGIME_FACTOR`` 2 of
``tests/long_horizon_design.py``).  The rule now applies to every Wald cell of the study:
a cell gates a Wald interval only where n is at least twice the larger of the tail sizes of the
quantity's EIF and of the cell's own exact-law curve.  Two committed cells besides it sit below
that size, ``P_C__n_2000`` and ``weighted_calibration/selection_weighted__correctly_specified``
(:math:`n_\kappa` = 1,159).  No committed cell moves: every committed fit set keeps its label,
law, learners, size, replications, seeds and verdict rule, and its Wald clauses read as
reporting (``BELOW_TAIL_SIZE`` of the properties module).  Three gated fit sets join at the least
multiple of 400 at or above twice the tail size: ``both_correct__n_4800`` and ``P_C__n_4800``
(1,600 replications each) and ``weighted_calibration/selection_weighted_n2400`` (5,600, with
its two derived controls).  ``tests/unit/test_longitudinal_sdr_design.py`` derives each
classification and each new size from the exact law, and computes the replication counts by the
project's rule: the smallest multiple of 400 at which the three new gated cells pass together
with probability at least 0.95 on their pilots.  ``P_C__n_2000`` and the weighted 2,000 positive
passed in the first run and are classified reporting all the same: the classification follows
from the exact law alone, and would be the same had they been red.

The red-cell route of the re-declared run, fixed before it:

* A committed cell whose verdict moves only by library rounding keeps its reading.
* ``both_correct__n_2000`` red on its coverage floor alone reads ``reporting, below the tail
  size`` under the owner ``X39-below-tail-size``.  Red on its bias or its reported-error
  screen, it is a defect suspect.
* ``P_C__n_2000`` or the weighted 2,000 positive turning red on a Wald clause alone takes the
  same reading and owner.
* A new gated cell red (``both_correct__n_4800``, ``P_C__n_4800``, the weighted 2,400 positive
  or one of its controls) is read under the rule of 2026-10-08.  It is a finite-sample red only
  when its SE-ratio interval contains 1, its coverage is consistent with 0.95 and the diagnosis
  finds no defect; it then goes to reporting under the owner ``X4-finite-sample``, reused with
  the reading ``finite-sample at twice the tail size``.  Any other red is a defect suspect,
  fixed and re-declared.
* The rule has already fixed each size, so a red at 4,800 or 2,400 never moves the size again.
  No replication count, margin, law, learner or seed moves after the reading either.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from cleverly.datasets import (
    RULE_LABEL,
    make_longitudinal,
    make_longitudinal_survival,
    rule_arm_at_node_two,
)
from cleverly.longitudinal import SDR, DynamicRegimen
from cleverly.longitudinal.regimen import (
    Plan,
    attach_policy_numerators,
    resolve_plans,
    resolve_regimens,
)
from cleverly.longitudinal.sdr import node_factors, partial_weights
from tests import discrete_law_longitudinal_multivalue as multivalue
from tests import discrete_law_longitudinal_policy as policy_law
from tests.parallel import STUDY_JOBS
from tests.studies import canonical_longitudinal_mtp as mtp_study
from tests.studies import canonical_ltmle_survival as survival_study
from tests.studies import canonical_stochastic_categorical_ltmle as policy_study
from tests.studies import longitudinal_mtp_common as mtp
from tests.studies.canonical_categorical_ltmle import (
    LMTP_SOURCE_COMMIT,
    LMTP_TARBALL_SHA256,
    LMTP_VERSION,
    R_BASE_IMAGE,
)
from tests.studies.canonical_ltmle import KnownLongitudinalMechanism
from tests.studies.categorical_longitudinal_common import KnownCategoricalMechanism
from tests.studies.evidence import replication
from tests.studies.evidence.constructions import SDR_TRAINING_FOLD_RECURSION
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.fractional_glm import QuasiBinomialGLM
from tests.studies.oracle_density_bins import oracle_bins

PRIMARY_REPLICATES = 1_000
PRIMARY_N = 2_000
SEED = 20261081
RESAMPLING_SEED = 2026108101

END_OF_STUDY = "sdr_end_of_study"
END_OF_STUDY_CROSSFIT = "sdr_end_of_study_crossfit"
SURVIVAL = "sdr_survival"
MTP = "sdr_mtp"
POLICY = "sdr_policy"
N_FOLDS = 5
LEARNER_FOLDS = 2
#: Bounds no partial path probability of these laws reaches, so every weight is a product of
#: per-node ratios and the pairing smoke can require a binding share of zero.
G_BOUNDS = (1e-8, 1.0)
#: The pre-declaration smoke gate on the exact pairs (G1 and G2).
SMOKE_GATE = 1e-6
#: The replication factor of the policy pairing: every policy probability of the law is a
#: multiple of one quarter.
POLICY_COPIES = policy_study.COPIES

#: The rows of each scenario that are exactness witnesses (G1).  Every other paired row reads
#: the default margins.
EXACT_ROWS: dict[str, tuple[str, ...]] = {
    MTP: mtp_study.names(mtp.CONTINUOUS_LABELS),
    POLICY: ("ey_regimen[mix]",),
}

END_OF_STUDY_REGIMENS: dict[str, Any] = {
    "never": 0,
    "always": 1,
    RULE_LABEL: DynamicRegimen(
        RULE_LABEL,
        (1, lambda history: rule_arm_at_node_two(history["L2"])),
        rule_kind="known",
    ),
}
END_OF_STUDY_ESTIMANDS = (
    *(f"ey_regimen[{label}]" for label in END_OF_STUDY_REGIMENS),
    "ate_regimen[always vs never]",
    f"ate_regimen[{RULE_LABEL} vs never]",
)

ESTIMANDS: dict[str, tuple[str, ...]] = {
    END_OF_STUDY: END_OF_STUDY_ESTIMANDS,
    END_OF_STUDY_CROSSFIT: END_OF_STUDY_ESTIMANDS,
    SURVIVAL: survival_study.ESTIMANDS,
    MTP: mtp_study.names(mtp.CONTINUOUS_LABELS),
    POLICY: policy_study.ESTIMANDS,
}
REFERENCES = {
    END_OF_STUDY: "never",
    END_OF_STUDY_CROSSFIT: "never",
    SURVIVAL: "never",
    MTP: mtp_study.REFERENCE,
    POLICY: policy_study.REFERENCE,
}
N_FOLDS_OF = {
    scenario: N_FOLDS if scenario == END_OF_STUDY_CROSSFIT else 1 for scenario in ESTIMANDS
}
COPIES_OF = {scenario: POLICY_COPIES if scenario == POLICY else 1 for scenario in ESTIMANDS}

#: The labels of ``interval_calibration`` (see :mod:`tests.studies.longitudinal_sdr_properties`).
CALIBRATION_LABELS = (
    "static",
    "dynamic",
    "survival_h2",
    "competing_h2",
    "policy_mix",
    "mtp_up",
    "msm_identity",
    "msm_logit",
)
#: The labels of ``clustered_calibration``: 200 clusters of 10 and 20 clusters of 100.
CLUSTERED_LABELS = ("clusters_200", "clusters_20")
#: The positive arm of ``clustered_calibration``.  Its GLM outcome regressions are not the
#: law's, so the name claims only the known ratio.
CLUSTERED_POSITIVE = "known_ratio"
#: The calibration families read without an efficiency band: ``family -> (labels, positive
#: arm)``.  ``weighted_calibration`` holds the weighted law (see
#: :data:`tests.studies.longitudinal_sdr_properties.NOISE_SD`).
SEPARATE_CALIBRATION: dict[str, tuple[tuple[str, ...], str]] = {
    "clustered_calibration": (CLUSTERED_LABELS, CLUSTERED_POSITIVE),
    "weighted_calibration": (
        ("selection_weighted", "selection_weighted_n2400"),
        "correctly_specified",
    ),
}
#: The joint label of the band cell.
BAND_LABEL = "six_regimens"
#: The band cell's seed stream, fresh for its band-finite-sample re-declaration so its rows
#: are never pooled with the 2,000 of the identity band it replaced.
BAND_STREAM = "six_regimens/band-finite-sample"
#: The patterns of ``sequential_double_robustness`` (``X4-plan.md`` 6.8).
SDR_PATTERNS = ("both_correct", "P_A", "P_B", "P_C", "P_D")
#: The patterns with an exact ratio, which gate the coverage floor where n is at least twice the
#: tail size of the contrast.
EXACT_RATIO_PATTERNS = ("both_correct", "P_C")
#: The two sizes of the bias rule of ``P_A``, ``P_B`` and ``P_D``.
SDR_TWO_SIZES = (2_000, 8_000)
#: The sizes of each pattern.  The exact-ratio patterns add n = 4,800, the least multiple of
#: :data:`tests.studies.longitudinal_sdr_properties.WALD_GATED_STEP` at or above twice the tail
#: size of the contrast (re-declared 2026-11; the study docstring says why).
SDR_PATTERN_SIZES: dict[str, tuple[int, ...]] = {
    pattern: (2_000, 4_800, 8_000) if pattern in EXACT_RATIO_PATTERNS else SDR_TWO_SIZES
    for pattern in SDR_PATTERNS
}

#: Every published property cell, by family.
PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    "sequential_double_robustness": (
        *(
            f"{pattern}__n_{size}"
            for pattern in SDR_PATTERNS
            for size in SDR_PATTERN_SIZES[pattern]
        ),
        "node2_both_wrong_control",
        "ltmle_P_D_control",
    ),
    "root_n_and_efficiency": tuple(f"static__n_{size}" for size in (1_000, 2_000, 8_000)),
    "root_n_rate": ("static__empirical_sd", "static__reported_se"),
    "interval_calibration": tuple(
        f"{label}__{cell}"
        for label in CALIBRATION_LABELS
        for cell in ("correctly_specified", "shrunken_se_control", "noise_control")
    ),
    **{
        family: tuple(
            f"{label}__{cell}"
            for label in labels
            for cell in (positive, "shrunken_se_control", "noise_control")
        )
        for family, (labels, positive) in SEPARATE_CALIBRATION.items()
    },
    "type_i_error": ("static__sharp_null",),
    "power": ("static__alternative",),
    "crossfit_overfitting": ("cross_fitted_sdr", "in_sample_control"),
    # The band-finite-sample re-declaration (``band-finite-sample-plan.md`` section 7): the
    # logit band, its pointwise control, the identity band at the same critical value, two
    # reporting bands and the refused-band count, all on the same fits.
    "simultaneous_coverage": tuple(
        f"{BAND_LABEL}__{cell}"
        for cell in (
            "simultaneous_band",
            "pointwise_joint_control",
            "identity_scale_control",
            "shipped_band_reporting",
            "rademacher_band_reporting",
            "refused_band",
        )
    ),
    # Published without a verdict (``X4-plan.md`` 3.5 and 6.11).
    "construction_diagnostic": ("stitched_cross_fit", "estimated_flexible_mechanism"),
    "sdr_tmle_agreement": ("static",),
}

STUDY = StudyRecord(
    name="sequentially doubly robust longitudinal estimation",
    slug="longitudinal-sdr",
    artifacts=ROOT / "tests" / "canonical" / "longitudinal_sdr",
    document="docs/technical-reference/method-evidence/sequentially-doubly-robust-estimation.md",
    anchor="sequentially-doubly-robust-longitudinal-estimation",
    scenarios=dict(ESTIMANDS),
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-sdr",
    reference="lmtp",
    failure_bound={"cleverly-sdr": 0.01, "lmtp": 0.01},
    comparison="matching implementation",
    comparison_overrides={
        "sdr_end_of_study_crossfit:*": "different estimator",
    },
    modules=(
        "tests/studies/canonical_longitudinal_sdr.py",
        "tests/studies/longitudinal_sdr_properties.py",
        "tests/discrete_law_longitudinal_mtp.py",
        "tests/longitudinal_mtp.py",
        "tests/studies/canonical_crossfit_longitudinal_msm.py",
        "tests/studies/canonical_longitudinal_msm.py",
        "tests/studies/canonical_ltmle_competing.py",
        "tests/studies/canonical_ltmle_crossfit.py",
        "tests/studies/canonical_ltmle_survival_crossfit.py",
        "tests/studies/clustered_longitudinal_laws.py",
        "tests/studies/crossfit_longitudinal_msm_properties.py",
        "tests/studies/longitudinal_msm_properties.py",
        "tests/studies/longitudinal_mtp_properties.py",
        "tests/studies/ltmle_competing_properties.py",
        "tests/studies/ltmle_crossfit_properties.py",
        "tests/studies/ltmle_properties.py",
        "tests/studies/ltmle_survival_crossfit_properties.py",
        "tests/studies/stochastic_categorical_ltmle_properties.py",
        "tests/studies/weighted_longitudinal_properties_common.py",
        "tests/studies/canonical_longitudinal_mtp.py",
        "tests/studies/canonical_ltmle_survival.py",
        "tests/studies/canonical_stochastic_categorical_ltmle.py",
        "tests/studies/canonical_categorical_ltmle.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/categorical_longitudinal_common.py",
        "tests/studies/longitudinal_mtp_common.py",
        "tests/studies/oracle_density_bins.py",
        "tests/studies/fractional_glm.py",
        "tests/discrete_law_longitudinal.py",
        "tests/discrete_law_longitudinal_sdr.py",
        "tests/discrete_law_longitudinal_multivalue.py",
        "tests/discrete_law_longitudinal_policy.py",
        "tests/discrete_law_survival.py",
        "tests/discrete_law_competing.py",
        "tests/longitudinal_policies.py",
        "tests/longitudinal_sdr.py",
        "src/cleverly/datasets/longitudinal.py",
        "tests/studies/evidence/comparison.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
        "tests/studies/evidence/simultaneous.py",
        "tests/canonical/lmtp_crossfit/Dockerfile",
        "tests/canonical/lmtp_crossfit_adapter.R",
        "tests/canonical/lmtp_sdr_adapter.R",
        "tests/canonical/longitudinal_sdr_runner.R",
    ),
    runner_module="tests.studies.canonical_longitudinal_sdr",
    properties_module="tests.studies.longitudinal_sdr_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="reporting",
)

REFERENCE_METADATA = {
    "lmtp_version": LMTP_VERSION,
    "lmtp_source_commit": LMTP_SOURCE_COMMIT,
    "lmtp_tarball_sha256": LMTP_TARBALL_SHA256,
    "r_base_image": R_BASE_IMAGE,
    "reference_construction": (
        "lmtp cf_sdr and theta_dr(is_sdr = TRUE) on an LmtpTask with the shifted values and "
        "the per-node ratios this package divides by, written beside the replicate data; no "
        "lmtp density ratio is fitted. A policy is realised by copying each unit "
        f"{POLICY_COPIES} times, with the unit's ratio on every copy and the unit-mean eif"
    ),
    "reference_adapter": "tests/canonical/lmtp_sdr_adapter.R",
}

CONFIGURATION = {
    "construction": SDR_TRAINING_FOLD_RECURSION,
    "reference_construction": "lmtp cf_sdr with supplied fold-free ratios",
    "n_folds": dict(N_FOLDS_OF),
    "learner_folds": LEARNER_FOLDS,
    "g_bounds": list(G_BOUNDS),
    "outcome_learner": "QuasiBinomialGLM",
    "pseudo_learner": "LinearRegression (unclipped)",
    "mechanism": "known, supplied to both",
    "density_bins": "the longitudinal-mtp oracle bins, ceil(320 (n / 2000)^(2/3))",
    "reference": dict(REFERENCES),
    "policy_copies": POLICY_COPIES,
    "exact_rows": {scenario: list(names) for scenario, names in EXACT_ROWS.items()},
}


def slug(label: str) -> str:
    """The column-name form of a plan label."""
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def regimens(scenario: str) -> dict[str, Any]:
    if scenario in {END_OF_STUDY, END_OF_STUDY_CROSSFIT, SURVIVAL}:
        return dict(END_OF_STUDY_REGIMENS)
    if scenario == MTP:
        return mtp.continuous_regimens()
    if scenario == POLICY:
        return policy_study.regimens()
    raise KeyError(scenario)


def fit(frame: pd.DataFrame, scenario: str, *, n_folds: int | None = None) -> Any:
    """The one fit of each primary scenario."""
    folds = N_FOLDS_OF[scenario] if n_folds is None else n_folds
    settings: dict[str, Any] = {
        "reference": REFERENCES[scenario],
        "outcome_learner": QuasiBinomialGLM(),
        "pseudo_learner": LinearRegression(),
        "n_folds": folds,
        "learner_folds": LEARNER_FOLDS,
        "g_bounds": G_BOUNDS,
        "simultaneous": False,
        "random_state": 0,
    }
    if scenario in {END_OF_STUDY, END_OF_STUDY_CROSSFIT, SURVIVAL}:
        settings["treatment_learner"] = KnownLongitudinalMechanism("treatment")
        settings["censoring_learner"] = KnownLongitudinalMechanism("censoring")
        outcome: Any = ["Y1", "Y2"] if scenario == SURVIVAL else "Y"
        return SDR(regimens(scenario), **settings).fit(
            frame,
            outcome=outcome,
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )
    if scenario == MTP:
        _, _, hazard = mtp.continuous_learners("primary", mtp_study.edges_of(frame))
        settings["treatment_learner"] = clone(hazard)
        settings["density_bins"] = oracle_bins(len(frame))
        return SDR(regimens(scenario), **settings).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], ["L2"]],
            continuous_treatment=["A1", "A2"],
        )
    settings["treatment_learner"] = KnownCategoricalMechanism()
    return SDR(regimens(scenario), **settings).fit(
        frame,
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W"],
        time_varying=[[], ["L2"]],
    )


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    if scenario in {END_OF_STUDY, END_OF_STUDY_CROSSFIT}:
        frame, truth = make_longitudinal(n=n, seed=seed, censoring=True, backend="pandas")
        return frame, {name: float(truth[name]) for name in END_OF_STUDY_ESTIMANDS}
    if scenario == SURVIVAL:
        frame, _ = make_longitudinal_survival(n=n, seed=seed, censoring=True, backend="pandas")
        return frame, dict(survival_study.TRUTH)
    if scenario == MTP:
        return mtp.sample_continuous(n, seed), dict(mtp_study.TRUTH[mtp_study.CONTINUOUS])
    if scenario == POLICY:
        return multivalue.sample(multivalue.PROBS, n, seed), {
            name: policy_law.TRUTH[name] for name in policy_study.ESTIMANDS
        }
    raise KeyError(scenario)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


# ------------------------------------------------------------------------------------ pairing


def plans_of(result: Any, declared: Mapping[str, Any]) -> tuple[Plan, ...]:
    """The fit's plans, resolved again and with its mechanism's policy numerators attached."""
    data = result.data
    specs = resolve_regimens(
        dict(declared),
        data.n_decisions,
        held_nodes=data.n_times if data.treatment_held else None,
    )
    return attach_policy_numerators(resolve_plans(specs, data), result.mechanism.policy_numerators)


def supplied_ratios(result: Any, plan: Plan) -> np.ndarray:
    r"""``(n, T)`` per-node ratio :math:`\pi_t 1\{C_t = 1\} / (g_t c_t)` at the observed arm.

    Zero where the unit leaves the plan, or the observation, at node :math:`t`.  The mechanism
    is the fit's own, which is fold-free here because every scenario's mechanism is known.
    """
    data = result.data
    numerator = plan.intervention_density(data)
    factors = node_factors(data, plan, result.mechanism)
    observed = np.asarray(data.uncensored, dtype=bool) & (numerator > 0.0)
    safe = np.where(factors > 0.0, factors, 1.0)
    return np.where(observed & (factors > 0.0), numerator / safe, 0.0)


def check_ratios(result: Any, plan: Plan, ratios: np.ndarray) -> None:
    """The running products of ``ratios`` are the unbounded weights :math:`W_{1,s}`."""
    data = result.data
    numerator = plan.intervention_density(data)
    factors = node_factors(data, plan, result.mechanism)
    masks = plan.masks(data)
    weights, _, binding = partial_weights(
        numerator, factors, masks, 1, data.n_times, (np.finfo(float).tiny, 1.0)
    )
    if binding.any():
        raise AssertionError(f"plan {plan.label!r}: a partial path probability is zero")
    running = np.ones(data.n)
    for node, weight in enumerate(weights, start=1):
        running = running * ratios[:, node - 1]
        following = masks.following(node)
        if not np.allclose(running[following], weight[following], rtol=1e-12, atol=0.0):
            raise AssertionError(
                f"plan {plan.label!r} at node {node}: the supplied ratios are not the weights"
            )


def _allocate(probabilities: np.ndarray, copies: int, where: str) -> np.ndarray:
    """``(n, copies)`` level code each copy of a unit takes: ``p * copies`` copies per level."""
    counts = probabilities * copies
    if np.max(np.abs(counts - np.round(counts))) > 1e-12:
        raise AssertionError(f"{where} has a probability off a multiple of 1/{copies}")
    cumulative = np.cumsum(np.round(counts), axis=1)
    if np.any(cumulative[:, -1] != copies):
        raise AssertionError(f"{where} allocates a unit other than {copies} copies")
    slots = np.arange(copies)
    return np.argmax(cumulative[:, None, :] > slots[None, :, None], axis=2)


def shifted_values(result: Any, plan: Plan, node: int, copies: int) -> list[np.ndarray]:
    """The value each copy of a unit takes at ``node`` under ``plan``, one array per copy."""
    data = result.data
    where = f"plan {plan.label!r} at node {node}"
    targets = plan.policy_targets[node - 1] if plan.policy_targets else None
    if targets is not None:
        if len(targets) != 1 or copies != 1:
            raise AssertionError(f"{where}: only a deterministic continuous policy is paired")
        return [np.asarray(targets[0], dtype=float)]
    if plan.mtp_assignments and plan.mtp_assignments[node - 1] is not None:
        raise AssertionError(f"{where}: a categorical modified treatment policy is not paired")
    levels = np.asarray(data.treatment_levels[node - 1], dtype=object)
    density = plan.policy[node - 1] if plan.policy else None
    if density is None:
        codes = np.nan_to_num(np.asarray(plan.values[:, node - 1], dtype=float)).astype(int)
        density = np.eye(len(levels))[codes]
    allocation = _allocate(np.asarray(density, dtype=float), copies, where)
    return [levels[allocation[:, copy]] for copy in range(copies)]


def pairing_columns(
    result: Any, declared: Mapping[str, Any], copies: int = 1
) -> dict[str, np.ndarray]:
    """The ``ratio__`` and ``shift__`` columns of every plan, for the comparator to read."""
    out: dict[str, np.ndarray] = {}
    for plan in plans_of(result, declared):
        ratios = supplied_ratios(result, plan)
        check_ratios(result, plan, ratios)
        name = slug(plan.label)
        for node in range(1, result.data.n_times + 1):
            out[f"ratio__{name}__{node}"] = ratios[:, node - 1]
            for copy, values in enumerate(shifted_values(result, plan, node, copies), start=1):
                out[f"shift__{name}__{node}__{copy}"] = values
    return out


# --------------------------------------------------------------------------------------- rows


def initial_mean(regimen_fit: Any) -> float:
    """The plug-in at the first node, policy-weighted where the first node is a policy."""
    first = regimen_fit.steps[0]
    if first.initial_by_arm is None or not regimen_fit.policy or regimen_fit.policy[0] is None:
        return float(np.mean(first.initial))
    return float(np.mean(np.sum(regimen_fit.policy[0] * first.initial_by_arm, axis=1)))


def initials(result: Any, scenario: str) -> dict[str, float]:
    if scenario == SURVIVAL:
        return survival_study.horizon_initials(
            result, survival_study.MEAN_NAMES, survival_study.CONTRAST_NAMES
        )
    means = {f"ey_regimen[{label}]": initial_mean(fit) for label, fit in result.fits.items()}
    out = {}
    for name in ESTIMANDS[scenario]:
        if name.startswith("ey_regimen["):
            out[name] = means[name]
        else:
            left, right = name[len("ate_regimen[") : -1].split(" vs ")
            out[name] = means[f"ey_regimen[{left}]"] - means[f"ey_regimen[{right}]"]
    return out


def result_rows(
    result: Any, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    plug_in = initials(result, scenario)
    rows = []
    for name in ESTIMANDS[scenario]:
        estimate = result[name]
        standard_error, low, high = reported_inference(estimate)
        reference = float(truth[name])
        rows.append(
            {
                "implementation": STUDY.implementation,
                "scenario": scenario,
                "replicate": replicate,
                "n": result.n,
                "estimand": name,
                "truth": reference,
                "estimate": float(estimate.psi),
                "inference_estimate": float(estimate.psi),
                "std_error": float(standard_error),
                "ci_lower": float(low),
                "ci_upper": float(high),
                "inference_scale": "identity",
                "covered": int(low <= reference <= high),
                "initial_estimate": plug_in[name],
            }
        )
    return rows


def binding_share(result: Any) -> float:
    """The largest share of followed paths whose partial product a bound moved."""
    return max(step.bound_binding for fit in result.fits.values() for step in fit.steps)


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    result = fit(frame, scenario)
    if binding_share(result) > 0.0:
        raise AssertionError(f"{scenario} replicate {replicate}: a g_bounds bound binds")
    sample = frame.copy()
    for name, values in pairing_columns(result, regimens(scenario), COPIES_OF[scenario]).items():
        sample[name] = values
    sample.insert(0, "row", np.arange(len(sample)))
    sample.insert(0, "fold", result.folds.assignment)
    sample.insert(0, "replicate", replicate)
    sample.insert(0, "scenario", scenario)
    truths = [
        {"scenario": scenario, "replicate": replicate, "estimand": name, "truth": value}
        for name, value in truth.items()
    ]
    return sample, truths, result_rows(result, truth, scenario, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    # Replicate-major, so every scenario of one replicate is contiguous in the sample archive
    # and the comparator's runner reads them as one group.  Dependent: the sample carries the
    # fold assignment and the pairing columns of the cleverly fit.
    outcomes = replication.fit_primary(
        [
            (scenario, replicate, n)
            for replicate in range(replicates)
            for scenario in STUDY.scenarios
        ],
        _replicate,
        draw=_draw,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    samples = pd.concat([sample for sample, _, _ in outcomes.kept], ignore_index=True)
    truths = pd.DataFrame([row for _, rows, _ in outcomes.kept for row in rows])
    estimates = pd.DataFrame([row for _, _, rows in outcomes.kept for row in rows])
    return replication.result(
        outcomes, estimates.loc[:, list(REPLICATE_COLUMNS)], samples=samples, truths=truths
    )
