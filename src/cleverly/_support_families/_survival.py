"""The support rows of a treatment held from baseline and of the survival estimators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Final

from .._support import Kind, MeasuredTarget, SupportRow
from ._build import (
    _LONG_BAND,
    _LONG_T,
    _LONG_WALD,
    _POINT,
    _TREAT_THEN_L2,
    _band,
    _curves,
    _differences,
    _levels,
    _RestrictedCalibration,
    long_row,
)

#: The limit of ``G31.isotonic``: what the binding projection was measured to do (study
#: ``isotonic-binding``, Fix-8 plan 3.8).
ISOTONIC_BINDING_LIMIT: Final[str] = (
    "On the isotonic-binding law (two nodes, a continuous baseline covariate, a strictly "
    "increasing risk) the projection moved the never regimen's horizon-1 level on 0.354 of "
    "draws, by at least 0.1 SE on 0.193 and by at most 0.564 SE, and the interval at the "
    "projected level read coverage 0.942 (SE ratio 0.98). The projected and unprojected "
    "intervals disagreed on 0.0064 of draws, so the projection changed coverage by at most that "
    "(difference +0.0008, 99% interval -0.0027 to +0.0040). On the larger-move law (treatment "
    "slope 2.0) the moves reached 0.994 SE and the coverage difference read -0.0033 (99% "
    "interval -0.0081 to +0.0021), but there the unprojected interval itself under-covers "
    "(coverage 0.938, SE ratio 0.95). The moves arise because the two horizons' node-1 "
    "regressions use different learner classes; a flat truth and other learner pairings are "
    "untested."
)


MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    "G14.survival": (
        (
            "X13-finite-sample: coverage 0.9421 to 0.9689, SE ratio 0.9807 to 1.0762, "
            "empirical efficiency ratio 0.9300 to 1.0204, reported efficiency ratio 1.0000 to"
            " 1.0015"
        ),
    ),
    "G17.survival": (
        (
            "X13-finite-sample: coverage 0.9421 to 0.9689, SE ratio 0.9650 to 1.0560, "
            "empirical efficiency ratio 1.0101 to 1.1085, reported efficiency ratio 1.0592 to"
            " 1.0764"
        ),
    ),
}


CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "G16": (1.0, 1.0),
    "G31.clustered": (1.0, 1.0),
    "G31.clustered_per_horizon": (1.0, 1.0),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "G16": 25,
    "G31.clustered": 25,
    "G31.clustered_per_horizon": 25,
}


#: The kinds of a row whose cells measured a restricted mean level and its difference.
_RESTRICTED_DIFFERENCE: Final[frozenset[Kind]] = frozenset({"restricted_mean_difference"})


RESTRICTED_CALIBRATIONS: Final[Mapping[tuple[str, str, str], _RestrictedCalibration]] = {
    ("G14.survival", "wald", "difference"): _RestrictedCalibration(
        "point-treatment-survival", "rmst_5", (1, 2, 3, 4, 5), (1, 0)
    ),
}


#: The limit of ``G45.hazard_model``: on the study law its valid bounds seldom change the fit.
#: ``docs/technical-reference/method-evidence/survival-node-bounds.md`` reports the 10.1% share.
HAZARD_BOUNDS_RARELY_BIND: Final[str] = (
    "The bounds rarely bind (the estimate moved on 10% of draws), so the study reports the "
    "binding witness of this fit and does not gate it."
)


def _g14_to_g32_rows() -> tuple[SupportRow, ...]:
    xf = ("cross_fitted",)
    survival = "point-treatment-survival"
    # Per-horizon and one-step hazard targeting of a held baseline treatment.
    hazard = "point-survival-hazard"
    curve = "point-survival-curve"
    curve_xf = "point-survival-curve-crossfit"
    held5 = ("2",) * 5
    held4 = ("2",) * 4
    rows: list[SupportRow] = []
    rows += [
        long_row(
            "G14.survival",
            [survival],
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            # ``rmst_5`` is the RMST difference at visit 5, so the row licenses the restricted
            # mean difference and not a level.
            kinds=_LONG_BAND | _RESTRICTED_DIFFERENCE,
            cells=["survival_t5", "rmst_5"],
        ),
        long_row(
            "G14.competing",
            [survival],
            outcome_kind="competing",
            held=True,
            treatment=("2",) * 4,
            kinds=_LONG_WALD,
            cells=["competing_t4"],
        ),
        long_row(
            "G14.three_arm",
            [survival],
            outcome_kind="survival",
            held=True,
            treatment=("3",) * 3,
            kinds=_LONG_WALD,
            cells=["three_arm_t3"],
        ),
        long_row(
            "G14.continuous_time",
            [survival],
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 4,
            kinds=_LONG_WALD,
            cells=["continuous_t4"],
        ),
        long_row(
            "G14.end_of_study",
            [survival],
            held=True,
            kinds=_LONG_WALD,
            cells=["end_of_study"],
        ),
        long_row(
            "G15",
            [survival],
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            weighting="fixed",
            cells=["weighted_t5"],
            # Roadmap: X13.
            limits=["The fixed-weight cell reads a finite-sample shortfall."],
        ),
        long_row(
            "G16",
            [survival],
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            dependence="t",
            kinds=_LONG_T,
            cells=["clustered_t5"],
        ),
        long_row(
            "G17.survival",
            ["point-treatment-survival-crossfit"],
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            splitting=xf,
            kinds=_LONG_BAND,
            cells=["survival_t5"],
        ),
        long_row(
            "G17.three_arm",
            ["point-treatment-survival-crossfit"],
            outcome_kind="survival",
            held=True,
            treatment=("3",) * 3,
            splitting=xf,
            kinds=_LONG_WALD,
            cells=["three_arm_t3"],
            # Roadmap: X13.
            limits=["The three-arm cell reads a finite-sample shortfall."],
        ),
        long_row(
            "G18.stochastic",
            ["point-treatment-survival-policies"],
            outcome_kind="survival",
            regimens=("stochastic", "mtp"),
            held=True,
            treatment=("2",) * 5,
            cells=["policy_t5"],
        ),
        long_row(
            "G18.policy",
            ["point-treatment-survival-policies"],
            outcome_kind="survival",
            regimens=("mtp",),
            held=True,
            treatment=("6",) * 5,
            cells=["mtp_t5"],
        ),
    ]
    rows += [
        long_row(
            "G30.survival",
            [hazard, curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            survival_model="hazard",
            kinds=_LONG_BAND,
            cells=["survival_t5"],
        ),
        long_row(
            "G30.competing",
            [hazard],
            outcome_kind="competing",
            held=True,
            treatment=held4,
            survival_model="hazard",
            kinds=_LONG_WALD,
            cells=["competing_t4"],
        ),
        long_row(
            "G31.survival",
            [curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_BAND,
            cells=["survival_t5"],
        ),
        long_row(
            "G31.competing",
            [curve],
            outcome_kind="competing",
            held=True,
            treatment=held4,
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_WALD,
            cells=["competing_t4"],
        ),
        long_row(
            "G31.three_arm",
            [curve],
            outcome_kind="survival",
            regimens=("static", "stochastic"),
            held=True,
            treatment=("3",) * 3,
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_WALD,
            cells=["rule_t3", "policy_t3"],
        ),
        long_row(
            "G31.weighted",
            [curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            weighting="fixed",
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_WALD,
            cells=["weighted_t5"],
        ),
        long_row(
            "G31.weighted_per_horizon",
            [curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            weighting="fixed",
            survival_model="hazard",
            kinds=_LONG_WALD,
            cells=["weighted_t5_per_horizon"],
        ),
        long_row(
            "G31.clustered",
            [curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            dependence="t",
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_T,
            cells=["clustered_t5"],
        ),
        long_row(
            "G31.clustered_per_horizon",
            [curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            dependence="t",
            survival_model="hazard",
            kinds=_LONG_T,
            cells=["clustered_t5_per_horizon"],
        ),
        long_row(
            "G31.isotonic",
            [curve, "isotonic-binding"],
            outcome_kind="survival",
            treatment=("2", "2"),
            isotonic=True,
            kinds=_LONG_WALD,
            cells=[
                "isotonic_t2",
                "interval_calibration/projected_t1__correctly_specified",
                "binding_witness/never_t1",
                "material_move/never_t1",
            ],
            limits=[ISOTONIC_BINDING_LIMIT],
        ),
        long_row(
            "G32.survival",
            [curve_xf],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            splitting=xf,
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_BAND,
            cells=["survival_t5"],
        ),
        long_row(
            "G32.survival_per_horizon",
            [curve_xf],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            splitting=xf,
            survival_model="hazard",
            kinds=_LONG_WALD,
            cells=["survival_t5_per_horizon"],
        ),
        long_row(
            "G32.competing",
            [curve_xf],
            outcome_kind="competing",
            held=True,
            treatment=held4,
            splitting=xf,
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_WALD,
            cells=["competing_t4"],
        ),
    ]
    return tuple(rows)


def _g45_rows() -> tuple[SupportRow, ...]:
    # Node bounds on a held survival fit (`survival-node-bounds`): every node bounded, the
    # censoring model pooled over the nodes, and node 1's retention declared known (the
    # qualifier ``known_censoring@1``), in sample with GLM learners on one five-visit law at
    # n = 2,000.
    bounds = ["survival-node-bounds"]
    bounds_limit = (
        "The study's survtmle comparator runs are pending, so the evidence is Python property "
        "evidence only."
    )
    rows: list[SupportRow] = []
    rows += [
        long_row(
            "G45.mean_model",
            bounds,
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            qualifiers=("known_censoring@1",),
            node_bounds=True,
            hazard_pooling="pooled",
            cells=["interval_calibration", "binding_witness", "bound_necessity"],
            limits=[
                "Calibrated in sample at n = 2,000 with valid bounds at 1.1 times the largest "
                "at-risk iterated mean, quasibinomial node regressions and logistic mechanisms. "
                + bounds_limit
            ],
        ),
        long_row(
            "G45.hazard_model",
            bounds,
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            qualifiers=("known_censoring@1",),
            survival_model="hazard",
            node_bounds=True,
            hazard_pooling="pooled",
            cells=["interval_calibration"],
            limits=[
                "Calibrated in sample at n = 2,000 with valid bounds at 1.1 times the largest "
                "true hazard and one pooled logistic hazard. " + bounds_limit,
                HAZARD_BOUNDS_RARELY_BIND,
            ],
        ),
    ]
    return tuple(rows)


def _eliminated_rows() -> tuple[SupportRow, ...]:
    """The eliminated competing event of ``eliminated-competing-events`` (X91 part A): ``G48``.

    A fit with ``eliminate=`` keys the missing axis ``("censoring", "eliminated")``. The rows
    were added because every declared verdict passed: 31 of 31 primary tests and all ten
    property cells (``double_robustness`` and ``interval_calibration`` with its controls), with
    no failed fit. The numbers are the committed results
    (``tests/canonical/eliminated_competing_events``).
    """
    slug = ["eliminated-competing-events"]
    shared = (
        "Every nuisance in the study is a saturated cell mean on a discrete law, n = 16,000, so "
        "a flexible learner, a continuous covariate and another n rest on the theory alone. "
        "One prevented cause and one remaining cause; no weights, clusters or comparator (R "
        "lmtp with a composite censoring column is the matching implementation, and its runs "
        "are pending)."
    )
    return (
        long_row(
            "G48.in_sample",
            slug,
            outcome_kind="survival",
            missing=("censoring", "eliminated"),
            cells=["ltmle_time_varying", "tv_rule_t2", "tv_never_t2", "ltmle_always_t2"],
            limits=[
                "Two binary treatment nodes with a time-varying covariate, two static plans "
                "and a dynamic one, horizons 1 and 2. The primary rows read coverage 0.945 to "
                "0.951 over 2,800 draws; the calibration cell reads SE ratio 0.990 and coverage "
                "0.947 over 4,800 draws.",
                shared,
            ],
        ),
        long_row(
            "G48.cross_fitted",
            slug,
            outcome_kind="survival",
            missing=("censoring", "eliminated"),
            splitting=("cross_fitted",),
            cells=["ltmle_time_varying_crossfit"],
            limits=[
                "Two outer folds, with the prevented-cause factor fitted by the censoring "
                "learner's clone. The same law and estimands as G48.in_sample, coverage 0.945 to "
                "0.956 over 2,800 draws. No property cell reads the cross-fitted fit; at "
                "n = 16,000 its spread sits up to 1.32 times the efficient one while its "
                "reported SE tracks it (SE ratio 0.949 to 1.033).",
                shared,
            ],
        ),
        long_row(
            "G48.hazard",
            slug,
            outcome_kind="survival",
            missing=("censoring", "eliminated"),
            held=True,
            treatment=("3",) * 3,
            survival_model="hazard",
            cells=["hazard_held_baseline", "hb_a1_t2", "hb_a2_t1", "hazard_a1_t3"],
            limits=[
                "A three-level baseline treatment held over three nodes, horizons 1 to 3. At "
                "t = 3 the influence curve rests on Kish sizes near 30 to 60 and the fit warns "
                "SparseInfluenceWarning. The primary rows read coverage 0.938 to 0.953 over 2,800 "
                "draws, and the calibration cell at t = 3 reads SE ratio 0.992 and "
                "coverage 0.945 over 4,800 draws.",
                shared,
            ],
        ),
    )


def _separable_rows() -> tuple[SupportRow, ...]:
    """Separable effects on hazard ``LTMLE`` of ``separable-effects`` (X91 part D): ``G49``.

    A fit with a ``Separable`` regimen keys the regimen kind ``separable``, beside its static
    arms, which the factor-wise engine also targets, and the position of the cause it counts
    first among the data's causes, so a fit that counts the other cause first matches no row.
    The rows were added because every
    declared verdict passed: 82 of 82 primary tests and all ten property cells
    (``double_robustness`` and ``interval_calibration`` with its controls), with no failed fit.
    The numbers are the committed results (``tests/canonical/separable_effects``).
    """
    slug = ["separable-effects"]
    shared = (
        "A binary baseline covariate, a three-level baseline treatment held over three nodes, "
        "censoring, and relapse and death listed in that order with death counted first; "
        "horizons 1 to 3. A fit that counts the first-listed cause first is not covered. "
        "Every nuisance is a saturated cell mean, n = 16,000, so a flexible learner, a "
        "continuous covariate and another n rest on the theory alone. Two causes, baseline "
        "covariates only; no weights, clusters or comparator (none was located)."
    )
    common: dict[str, Any] = {
        "outcome_kind": "competing",
        "regimens": ("separable", "static"),
        "held": True,
        "treatment": ("3",) * 3,
        "survival_model": "hazard",
        "targeting": "one_step",
        # The study lists relapse then death and counts death first.
        "qualifiers": ("separable_first_cause_2",),
    }
    return (
        long_row(
            "G49.in_sample",
            slug,
            cells=["in_sample", "sep10_relapse_t3", "in_sample_sde_relapse_t3"],
            limits=[
                "Two static and two separable arms, 41 risks and contrasts. The primary rows "
                "read coverage 0.945 to 0.954 over 8,400 draws; the separable direct effect's "
                "calibration cell reads SE ratio 0.998 and coverage 0.952 over 4,400 draws. The "
                "robustness cells measure the factor engine with the exact mechanism and one "
                "wrong hazard at a time.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G49.cross_fitted",
            slug,
            splitting=("cross_fitted",),
            cells=["cross_fitted", "cross_fitted_sep01_death_t3"],
            limits=[
                "Two outer folds. The primary rows read coverage 0.948 to 0.955 over 8,400 "
                "draws, and the calibration cell reads SE ratio 0.990 and coverage 0.945 over "
                "4,400 draws. In 2.0% of the fits the targeting stopped short of tol at a "
                "relative score near 1e-3 and warned; those fits are kept in every row.",
                shared,
            ],
            **common,
        ),
    )


def _survival_ctmle_rows() -> tuple[SupportRow, ...]:
    """Collaborative TMLE of a risk curve of ``survival-ctmle`` (X91 part B): ``G50``.

    ``SurvivalCTMLE`` records the engine ``("collaborative_tmle", "greedy")`` on the hazard
    ``LTMLE`` key, with a two-level baseline treatment held over the two nodes and pooled hazard
    and censoring regressions. Every estimate takes the ``working_mechanism_plugin`` status, so
    the rows license the point alone (F18). They were added because every declared verdict
    passed: 14 of 14 bias tests, the RMSE comparison against the full treatment model at OR 15,
    and no failed fit. The study publishes under ``reporting`` because it declares no property
    cell. The numbers are the committed results (``tests/canonical/survival_ctmle``).
    """
    slug = ["survival-ctmle"]
    shared = (
        "The laws of Stitelman and van der Laan (2010), Sections 12 to 14: five clipped "
        "correlated normal covariates, a binary baseline treatment, light censoring (about 4.7% "
        "per interval), two grid times and the risk at t = 2. The outcome model is a correct "
        "main-term GLM with hazard_pooling='pooled' in every cell, and the candidates are the "
        "paper's main-term logistic models. A misspecified outcome model is reported only: in "
        "scenario 2 the risk difference then reads a standardized bias of -0.98 at OR 10. "
        "Another law, learner or n rests on the paper alone. No comparator: no maintained "
        "package fits this construction."
    )
    common: dict[str, Any] = {
        "outcome_kind": "survival",
        "engine": ("collaborative_tmle", "greedy"),
        "held": True,
        "survival_model": "hazard",
        "hazard_pooling": "pooled",
        "kinds": _POINT,
    }
    return (
        long_row(
            "G50.in_sample",
            slug,
            cells=[
                "or1_qcorrect",
                "or10_qcorrect",
                "or15_qcorrect",
                "s2_or10_qcorrect",
                "s2_or15_qcorrect",
                "or15_qcorrect_n2000",
            ],
            limits=[
                "Points only: the plug-in interval is withheld (F18). Six in-sample cells at "
                "OR 1, 10 and 15, scenario 2 and n = 2,000; the standardized bias of the risk of "
                "arm 1 and of the risk difference stays within 0.075 over 1,600 draws each, and "
                "the RMSE of the risk of arm 1 at OR 15 is 0.54 times that of hazard LTMLE with "
                "the full treatment model.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G50.cross_fitted",
            slug,
            splitting=("cross_fitted",),
            cells=["or10_qcorrect_crossfit"],
            limits=[
                "Points only: the plug-in interval is withheld (F18). Two outer folds for the "
                "initial outcome fit at OR 10; the standardized bias reads 0.047 for the risk of "
                "arm 1 and -0.010 for the risk difference over 1,600 draws.",
                shared,
            ],
            **common,
        ),
    )


def _survival_dr_tmle_rows() -> tuple[SupportRow, ...]:
    """The drift-corrected survival TMLE of ``survival-dr-tmle`` (X91 part F): ``G51``.

    ``SurvivalDRTMLE`` records the engine ``("drtmle", "univariate")`` on the hazard ``LTMLE``
    key, with a two-level baseline treatment held over the five nodes.  The rows were added
    because every declared verdict passed: 18 of 18 primary tests and all six property cells
    (``double_robustness`` and ``interval_calibration`` with its controls), with no failed fit.
    The numbers are the committed results (``tests/canonical/survival_dr_tmle``).

    ``guard=()`` runs hazard ``LTMLE``.  It reads ``G51.declared`` when the treatment and every
    censoring factor are declared, where the correction subtracts nothing and the study scored
    both fits.  With any factor estimated it takes the hazard ``LTMLE`` key and leaves ``G51``.
    """
    slug = ["survival-dr-tmle"]
    shared = (
        "Law L-S: two normal covariates, a binary baseline treatment, censoring and five grid "
        "times, the risk at t = 5. Per-node logistic models, ten outer folds, n = 1,000 to "
        "16,000; another law, a flexible learner or an in-sample fit rests on the theory alone "
        "(an in-sample gradient-boosting mechanism read a standardized bias near -4). One event "
        "type, baseline covariates only; no weights, clusters or comparator (none was located)."
    )
    common: dict[str, Any] = {
        "outcome_kind": "survival",
        "engine": ("drtmle", "univariate"),
        "held": True,
        "treatment": ("2",) * 5,
        "survival_model": "hazard",
        "splitting": ("cross_fitted",),
    }
    return (
        long_row(
            "G51.estimated",
            slug,
            cells=["both_1k", "both_4k", "both_16k", "a1_t5", "both_rd"],
            limits=[
                "Every nuisance estimated. The primary rows read coverage 0.942 to 0.953 over "
                "6,000 draws per size, and the risk difference's calibration cell reads SE ratio "
                "0.995 and coverage 0.946 over 3,600 draws. The drift loop stops at max_iter in "
                "10.7% of the fits at n = 1,000 and 2.8% at 16,000, with a warning; those fits are "
                "kept in every row.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G51.declared",
            slug,
            qualifiers=(
                "known_treatment@1",
                "known_censoring@2",
                "known_censoring@3",
                "known_censoring@4",
                "known_censoring@5",
            ),
            cells=["known_1k", "known_4k", "known_16k"],
            limits=[
                "The treatment and retention probabilities declared on a randomized law, with "
                "the hazard model wrong. The arm rows read coverage 0.946 to 0.955 over 6,000 "
                "draws per size. With every factor declared the correction subtracts nothing and "
                "the fit solves the score equation of hazard LTMLE, so a fit with guard=() reads "
                "this row too.",
                shared,
            ],
            **common,
        ),
    )


#: The separable arms of the separable-effects law, whose causes are relapse and death in that
#: order with death counted first: each acts on one cause as level 1 and on the other as level 0.
_SEPARABLE_RELAPSE: Final = "separable(1,0;first=1)"


_SEPARABLE_DEATH: Final = "separable(0,1;first=1)"


def _measured_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets each longitudinal row's studies scored, by row id.

    A target is listed when a gated check scored it on a fit that reaches the row, and it
    passed or the row states its shortfall.
    ``tests/unit/test_measured_target_inventory.py`` reads the committed artifacts and fails on a
    target no check scored.
    """
    # A rule that treats everyone at the first decision is the always plan at visit 1.
    two_visits = (
        *_levels("0", "1", visits=(1, 2)),
        *_levels("rule", visits=(2, 2)),
        *_differences("1", reference="0", visits=(1, 2)),
        *_differences("rule", reference="0", visits=(2, 2)),
    )
    late = _curves("1", reference="0", visits=(5, 5))
    difference = _differences("1", reference="0", visits=(5, 5))
    second_cause = _differences("1", reference="0", visits=(4, 4), causes=(1,))
    clustered = _levels("0", visits=(5, 5))
    shifted = _curves("mtp", reference="natural", visits=(1, 5))
    separable = (
        *_levels("0", "1", _SEPARABLE_RELAPSE, _SEPARABLE_DEATH, visits=(1, 3), causes=(0, 1)),
        *_differences("1", _SEPARABLE_DEATH, reference="0", visits=(1, 3), causes=(0, 1)),
        # The arm keeps level 0 for death, so its first-visit death difference is exactly zero.
        *_differences(_SEPARABLE_RELAPSE, reference="0", visits=(1, 3)),
        *_differences(_SEPARABLE_RELAPSE, reference="0", visits=(2, 3), causes=(1,)),
    )
    points = tuple(
        replace(target, interval="point")
        for target in (
            *_levels("1", visits=(2, 2)),
            *_differences("1", reference="0", visits=(2, 2)),
        )
    )
    held_five = _curves("1", reference="0", visits=(1, 5))
    held_competing = _curves("1", reference="0", visits=(2, 4), causes=(0, 1))
    return {
        "G14.survival": held_five,
        "G14.competing": held_competing,
        "G14.three_arm": _differences("2", reference="0", visits=(3, 3)),
        "G14.continuous_time": _differences("1", reference="0", visits=(4, 4)),
        "G14.end_of_study": _differences("1", reference="0", visits=(2, 2)),
        "G15": difference,
        "G16": clustered,
        "G17.survival": held_five,
        "G17.three_arm": (
            *_levels("0", "2", visits=(1, 3)),
            *_differences("1", "2", reference="0", visits=(1, 3)),
        ),
        "G18.stochastic": _curves("stochastic", reference="natural", visits=(1, 5)),
        "G18.policy": shifted,
        "G30.survival": held_five,
        "G30.competing": held_competing,
        "G31.survival": held_five,
        "G31.competing": second_cause,
        "G31.three_arm": _differences("rule", "stochastic", reference="0", visits=(3, 3)),
        "G31.weighted": difference,
        "G31.weighted_per_horizon": difference,
        "G31.clustered": clustered,
        "G31.clustered_per_horizon": clustered,
        "G31.isotonic": (*_levels("0", visits=(1, 1)), *_levels("1", visits=(2, 2))),
        "G32.survival": held_five,
        "G32.survival_per_horizon": difference,
        "G32.competing": second_cause,
        "G45.mean_model": _curves("1", reference="0", visits=(3, 5)),
        "G45.hazard_model": _curves("1", reference="0", visits=(3, 5)),
        "G48.in_sample": two_visits,
        "G48.cross_fitted": two_visits,
        "G48.hazard": _curves("1", "2", reference="0", visits=(1, 3)),
        "G49.in_sample": separable,
        "G49.cross_fitted": separable,
        "G50.in_sample": points,
        "G50.cross_fitted": points,
        "G51.estimated": late,
        "G51.declared": late,
    }


TARGETS: Final = _measured_targets()


STUDIED_PLANS: Final[Mapping[str, str]] = {
    **dict.fromkeys(("G48.in_sample", "G48.cross_fitted"), _TREAT_THEN_L2),
    "G18.stochastic": (
        "The policy studied is known and treats with probability 0.5 to 1, by two baseline "
        "covariates. Another known policy takes the same label, on the theory alone."
    ),
    "G18.policy": (
        "The policy studied lowers a six-level dose by one level and keeps the lowest level. "
        "Another modified treatment policy takes the same label, on the theory alone."
    ),
    "G31.three_arm": (
        "The rule studied gives arm 1 where a binary covariate is one and arm 0 elsewhere. The "
        "known policy studied draws among three arms with probabilities that depend on the same "
        "covariate. Another rule or known policy takes the same label, on the theory alone."
    ),
}


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # The point-survival studies band only the survival_t5 fit (``joint = label ==
    # "survival_t5"`` in each properties module).
    "G14.survival": (_band("point_survival", "all_reported"),),
    "G17.survival": (_band("point_survival_crossfit", "all_reported"),),
    "G30.survival": (_band("point_survival_hazard", "all_reported"),),
    "G31.survival": (
        _band("point_survival_curve", "all_reported"),
        _band("point_survival_curve", "curve_arm0"),
        _band("point_survival_curve", "curve_arm1"),
    ),
    "G32.survival": (
        _band("point_survival_curve_crossfit", "all_reported"),
        _band("point_survival_curve_crossfit", "curve_arm0"),
        _band("point_survival_curve_crossfit", "curve_arm1"),
    ),
}
