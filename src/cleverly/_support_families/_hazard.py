"""The support rows of the pooled-hazard estimators with several treatment nodes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from .._support import MeasuredTarget, SupportRow
from ._build import _LONG_BAND, _band, _curves, _differences, _levels, long_row

STUDIED_POLICY_MAPS: Final[Mapping[str, frozenset[str]]] = {
    **dict.fromkeys(("G61.density", "G61.classifier", "G61.cross_fitted"), frozenset({"shift"})),
}


def _hazard_msm_rows() -> tuple[SupportRow, ...]:
    """The working model over the hazard curve of ``hazard-msm`` (X70 part (d)): ``G60``.

    ``LTMLE(msm=..., survival_model="hazard", targeting="one_step")`` keys ``msm`` on the hazard
    ``LTMLE`` key, with a two-level baseline treatment held over the visits.  The rows were added
    because every declared verdict passed: 12 of 12 primary tests and 51 of 51 property cells
    with a verdict (calibration with its controls, the simultaneous band, robustness on both
    laws, targeting necessity, the root-n rate and power), with no failed fit.  The numbers are
    the committed results (``tests/canonical/hazard_msm``).
    """
    slug = ["hazard-msm"]
    shared = (
        "Finite laws with W1 binary and W2 on four levels, a logistic arm and visit dropout, "
        "and logistic pseudo-hazards with an a x W1 term; the logit working model "
        "(1, a, t, a W1) with uniform cell weights and V = W1, and one identity-link "
        "coefficient. Correctly specified low-dimensional logistic learners at n = 2,000, one "
        "fold; a wrong hazard learner or wrong mechanisms only in the robustness cells. A "
        "flexible learner, a weight that varies with V or the cell, cross-fitting, observation "
        "weights or clusters rest on the exact-law tests alone. No comparator: no maintained "
        "package targets these coefficient scores."
    )
    common: dict[str, Any] = {
        "held": True,
        "msm": True,
        "survival_model": "hazard",
        "targeting": "one_step",
    }
    return (
        long_row(
            "G60.survival",
            slug,
            outcome_kind="survival",
            treatment=("2",) * 5,
            kinds=_LONG_BAND,
            cells=["survival"],
            limits=[
                "One event type over five visits. The primary rows read coverage 0.948 to 0.954 "
                "over 2,400 draws, the calibration cells SE ratio 0.988 to 1.014 over 5,200, and "
                "the max-t band over the four coefficients joint coverage 0.946.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G60.competing",
            slug,
            outcome_kind="competing",
            treatment=("2",) * 4,
            cells=["competing"],
            limits=[
                "Relapse and death over four visits, each cause with its own projection. The "
                "primary rows read coverage 0.940 to 0.956 over 2,400 draws; no band is "
                "validated on this law.",
                shared,
            ],
            **common,
        ),
    )


def _hazard_mtp_rows() -> tuple[SupportRow, ...]:
    """A modified treatment policy on the hazard path of ``hazard-mtp`` (X70 part (c)): ``G61``.

    ``LTMLE`` with a modified treatment policy at the baseline decision, ``survival_model=
    "hazard"`` and ``targeting="one_step"`` keys ``mtp`` on the hazard ``LTMLE`` key, with the
    baseline treatment held over the visits (a vector treatment has one visit).  The rows were
    added because every declared verdict passed: 48 of 48 primary tests and 41 of 41 property
    cells with a verdict (calibration with its controls on every ratio route, the simultaneous
    band on two laws, robustness on every route, targeting necessity, the root-n rate and
    power), with no failed fit.  The numbers are the committed results
    (``tests/canonical/hazard_mtp``).
    """
    slug = ["hazard-mtp"]
    shared = (
        "Finite laws with W1 binary and W2 on four levels, a logistic visit hazard and "
        "dropout, one cause, and a deterministic policy that the natural course is compared "
        "against. Correctly specified low-dimensional learners at n = 2,000; a wrong hazard "
        "learner or wrong mechanisms only in the robustness cells. A flexible learner, a "
        "stochastic policy, held cells, observation weights or clusters rest on the exact-law "
        "tests alone. No comparator: no maintained package targets these hazards under a "
        "policy."
    )
    common: dict[str, Any] = {
        "outcome_kind": "survival",
        "regimens": ("mtp",),
        "survival_model": "hazard",
        "targeting": "one_step",
    }
    continuous = ("continuous",) * 5
    return (
        long_row(
            "G61.levels",
            slug,
            held=True,
            treatment=("6",) * 5,
            kinds=_LONG_BAND,
            cells=["levels"],
            limits=[
                "A dose on six levels over five visits, moved up one level. The primary rows "
                "read coverage 0.941 to 0.959 over 2,400 draws, the calibration cells SE ratio "
                "1.005 and 1.018 over 4,400, and the max-t band over both curves joint "
                "coverage 0.951.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G61.density",
            slug,
            held=True,
            treatment=continuous,
            kinds=_LONG_BAND,
            cells=["gaussian_density", "untruncated_density"],
            # GaussianDoseHazard: a correctly specified Gaussian location model.
            density_learner_family="donsker",
            limits=[
                "A Gaussian dose over five visits, truncated to [0, 5.5] and shifted by one with "
                "the cap at 5.5, its ratio from the binned density at oracle_bins(n) bins. The "
                "primary rows read coverage 0.944 to 0.956 over 2,400 draws, the calibration "
                "cells SE ratio 0.997 and 1.000 over 4,400, and the band joint coverage 0.950. "
                "On an untruncated dose with an uncapped shift the quantile tail bins are wider "
                "than the shift; the route splits them, and the influence curve's gap from the "
                "efficient one halves from n = 2,000 to n = 20,000 (0.12, then 0.03 efficiency "
                "SDs on the contrast). Its calibration cells read SE ratio 1.006 and 0.976 with "
                "coverage 0.950 and 0.944 over 4,400 draws.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G61.classifier",
            slug,
            held=True,
            treatment=continuous,
            ratio="classifier",
            cells=["gaussian_classifier"],
            limits=[
                "A Gaussian dose over five visits shifted by one, its ratio from a logistic "
                "classifier. The primary rows read coverage 0.940 to 0.955 over 2,400 draws and "
                "the calibration cells SE ratio 0.995 and 1.016 over 4,400; no band is "
                "validated on this route.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G61.cross_fitted",
            slug,
            held=True,
            treatment=continuous,
            ratio="classifier",
            splitting=("cross_fitted",),
            cells=["gaussian_crossfit"],
            limits=[
                "The classifier route on five outer folds. The calibration cells read SE ratio "
                "1.000 and 1.006 over 4,400 draws, and the wrong-hazard cell a standardized "
                "bias of -0.069 over 1,600; no band is validated on this route.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G61.vector",
            slug,
            treatment=("mixed",),
            ratio="classifier",
            cells=["vector"],
            limits=[
                "A binary arm beside a Gaussian dose at one visit, the dose shifted by one and "
                "the arm kept, its ratio from a logistic classifier. The primary rows read "
                "coverage 0.940 to 0.954 over 2,400 draws and the calibration cells SE ratio "
                "0.980 and 0.996 over 4,400; a vector held over several visits cannot be "
                "declared.",
                shared,
            ],
            **common,
        ),
    )


def _hazard_multinode_rows() -> tuple[SupportRow, ...]:
    """Hazards with a treatment at several nodes of ``hazard-multinode`` (X70 part (a)): ``G62``.

    ``LTMLE`` with ``survival_model="hazard"`` on a design whose binary treatment is decided at
    every node, with baseline covariates only, enumerates the treatment paths of its regimens as
    slots.  The key reads the unheld treatment axis.  The regimen rows name
    ``targeting="iterative"``: the study's one-step walk over regimen curves is a reported,
    ungated family, so a one-step regimen fit matches no row.  The working model needs the
    one-step walk (H14).  The rows were added because every declared verdict passed: 51 of 51
    primary tests and 39 of 39 property cells with a verdict (calibration with its controls on
    three fit labels, the simultaneous band on two laws, robustness with an all-wrong control
    and a node-only hazard learner, targeting necessity, the root-n rate and power).  Four fits that
    held a prefix cell were recorded as lost replicates, inside the failure bound.  The numbers
    are the committed results (``tests/canonical/hazard_multinode``).
    """
    slug = ["hazard-multinode"]
    shared = (
        "Finite laws with W1 binary and W2 on four levels, a binary treatment at every node "
        "logistic in W and the previous arm, dropout and a logistic event hazard in W and the "
        "last two arms, one cause. Correctly specified low-dimensional logistic learners at "
        "n = 2,000, one fold, g_bounds = 1e-3; a wrong hazard learner, a node-only hazard "
        "learner or wrong mechanisms only in the robustness cells. Cross-fitting, competing "
        "causes, more than two treatment levels, observation weights, clusters, node_bounds, a "
        "flexible learner and the one-step walk over regimen curves rest on "
        "tests/unit/test_hazard_multinode.py. The study left out a draw that holds a prefix "
        "cell, a treatment path where no one, or everyone, has the event, so an estimate whose "
        "interval adds a variance for such a path is experimental. A working-model coefficient "
        "takes no such variance and keeps its label. No comparator: no maintained package "
        "targets discrete-time hazards over treatment paths."
    )
    common: dict[str, Any] = {"outcome_kind": "survival", "survival_model": "hazard"}
    return (
        long_row(
            "G62.three_node",
            slug,
            regimens=("static", "stochastic"),
            treatment=("2",) * 3,
            targeting="iterative",
            kinds=_LONG_BAND,
            cells=["base_contrast", "base_rule", "base_policy", "base_stay"],
            limits=[
                "Three nodes, regimens always, never, a known rule of W, a known policy that "
                "reads the previous arm, and a draw at node 1 then kept. The primary rows read "
                "coverage 0.934 to 0.955 over 2,400 draws, the calibration cells SE ratio 0.993 "
                "to 1.004 over 5,198, and the max-t band over every risk and contrast joint "
                "coverage 0.941.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G62.four_node",
            slug,
            regimens=("static", "stochastic"),
            treatment=("2",) * 4,
            targeting="iterative",
            kinds=_LONG_BAND,
            cells=["four_contrast", "four_policy"],
            limits=[
                "Four nodes, regimens always, never and a known policy over 16 paths. The "
                "primary rows read coverage 0.940 to 0.961 over 2,400 draws, the calibration "
                "cells SE ratio 0.985 and 0.999 over 5,200, and the max-t band over every risk "
                "and contrast joint coverage 0.948.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G62.msm",
            slug,
            msm=True,
            treatment=("2",) * 3,
            targeting="one_step",
            cells=["msm_dose", "msm_dose_W1"],
            limits=[
                "The logit working model (1, d, t, d W1) over the eight static paths of the "
                "three-node law, with d the cumulative dose through t and uniform cell weights. "
                "The primary rows read coverage 0.947 to 0.954 over 2,400 draws and the "
                "calibration cells SE ratio 0.985 and 0.997 over 5,200; no band is validated "
                "on this fit.",
                shared,
            ],
            **common,
        ),
    )


def _hazard_time_varying_rows() -> tuple[SupportRow, ...]:
    """Hazards with covariates after baseline of ``hazard-time-varying`` (X70 (b1)): ``G63``.

    ``LTMLE`` with ``survival_model="hazard"`` and ``targeting="one_step"`` on a held design with
    a ``time_varying=`` block at a node after the first runs the backward pass of
    :mod:`cleverly.longitudinal.hazard_backward`, which the key marks ``later_covariates``.  The
    rows were added because every declared verdict passed: 54 of 54 primary tests and 34 of 34
    property cells with a verdict (calibration with its controls on four fit labels, the
    simultaneous band on two laws, robustness with an all-wrong control, targeting necessity,
    the root-n rate and power), with no failed or held fit.  The numbers are the committed results
    (``tests/canonical/hazard_time_varying``).
    """
    slug = ["hazard-time-varying"]
    shared = (
        "Evidence covers one scalar binary covariate per node after baseline on Markov laws "
        "(each factor at node k reads L_k only); a continuous, multivariate or non-Markov L_k "
        "rests on tests/unit/test_hazard_time_varying.py.",
        "Evidence covers targeting='one_step' with correctly specified or misspecified logistic "
        "and cell-mean learners at n = 2,000, without observation weights, clusters or "
        "node_bounds. No comparator: no maintained package targets discrete-time hazards with "
        "covariates after baseline by a backward pass.",
    )
    common: dict[str, Any] = {
        "held": True,
        "survival_model": "hazard",
        "targeting": "one_step",
        "later_covariates": True,
    }
    return (
        long_row(
            "G63.held.in_sample",
            slug,
            outcome_kind="survival",
            treatment=("2",) * 5,
            kinds=_LONG_BAND,
            cells=["one_cause_contrast", "one_cause_risk"],
            limits=[
                "One cause over five visits with dropout. The primary rows read coverage 0.935 "
                "to 0.953 over 2,400 draws, the calibration cells SE ratio 0.988 and 1.007 over "
                "4,800, and the max-t band over the curve joint coverage 0.944.",
                *shared,
                "Regimens: static arms only; a rule or known policy on a held design rests on "
                "the unit tests.",
            ],
            **common,
        ),
        long_row(
            "G63.held.competing",
            slug,
            outcome_kind="competing",
            treatment=("2",) * 4,
            kinds=_LONG_BAND,
            cells=["competing_contrast", "competing_risk"],
            limits=[
                "Two causes over four visits with dropout. The primary rows read coverage 0.938 "
                "to 0.953 over 2,400 draws, the calibration cells SE ratio 0.989 and 1.002 over "
                "4,800, and the max-t band over both causes' curves joint coverage 0.944.",
                *shared,
                "Regimens: static arms only, two causes.",
            ],
            **common,
        ),
        long_row(
            "G63.held.mtp",
            slug,
            outcome_kind="survival",
            regimens=("mtp",),
            treatment=("3",) * 5,
            cells=["three_arm_contrast", "three_arm_risk"],
            limits=[
                "A three-level treatment over five visits moved up one level at node 1, against "
                "the natural course. The primary rows read coverage 0.936 to 0.958 over 2,400 "
                "draws and the calibration cells SE ratio 0.991 and 1.005 over 4,800; no band is "
                "validated on this fit.",
                *shared,
                "Regimens: one modified treatment policy at node 1 on a three-level treatment, "
                "against the natural course.",
            ],
            **common,
        ),
        long_row(
            "G63.held.cross_fitted",
            slug,
            outcome_kind="survival",
            treatment=("2",) * 5,
            splitting=("cross_fitted",),
            cells=["crossfit_contrast", "crossfit_risk"],
            limits=[
                "The one-cause law on five outer folds. The calibration cells read SE ratio "
                "1.017 and 1.019 over 4,800 draws; no band is validated on this fit.",
                *shared,
                "Regimens: static arms only. The cross-fitted stitch has the same limit as the "
                "in-sample one under parametric learners, so it rests on the unit tests.",
            ],
            **common,
        ),
    )


def _hazard_time_varying_multinode_rows() -> tuple[SupportRow, ...]:
    """Covariates after baseline beside a treatment at several nodes (X70 (b2)): ``G63``.

    ``LTMLE`` with ``survival_model="hazard"`` and ``targeting="one_step"`` on a design with a
    binary treatment at each node and a ``time_varying=`` block at a node after the first runs
    the backward pass of :mod:`cleverly.longitudinal.hazard_backward` with each node evaluated at
    the observed history, which the key marks ``later_covariates`` on the unheld treatment axis.
    The rows were added because every declared verdict passed: 21 of 21 primary tests and 46 of
    46 property rows with a verdict (calibration with its controls on two fit labels, the
    simultaneous band, robustness with an all-wrong control, targeting necessity, the root-n
    rate and power).  One cross-fitted calibration fit was a recorded lost replicate, inside
    the failure bound.  The numbers are the committed results
    (``tests/canonical/hazard_time_varying_multinode``).
    """
    slug = ["hazard-time-varying-multinode"]
    shared = (
        "Evidence covers one finite law: three nodes, W1 binary and W2 on four levels, one "
        "scalar binary covariate per node after the first on a Markov law, a binary treatment "
        "at every node logistic in W1, the previous arm and L_k, dropout and a logistic event "
        "hazard in W, L_k and the last two arms, one cause. A continuous, multivariate or "
        "non-Markov L_k, competing causes and more than two treatment levels rest on "
        "tests/unit/test_hazard_time_varying_multinode.py.",
        "Evidence covers targeting='one_step' with correctly specified or misspecified logistic "
        "and cell-mean learners at n = 2,000, without observation weights, clusters, "
        "node_bounds, declared factors or markov_order. Regimens: always, never, a known rule "
        "of W1 and L_k, and a known policy that reads L_k and the previous arm. No "
        "comparator: no maintained package targets discrete-time hazards with covariates "
        "after baseline by a backward pass.",
    )
    common: dict[str, Any] = {
        "outcome_kind": "survival",
        "regimens": ("static", "stochastic"),
        "treatment": ("2",) * 3,
        "survival_model": "hazard",
        "targeting": "one_step",
        "later_covariates": True,
    }
    return (
        long_row(
            "G63.multinode.in_sample",
            slug,
            kinds=_LONG_BAND,
            cells=[
                "multinode_contrast",
                "multinode_rule",
                "multinode_policy",
                "multinode_risk",
                "multinode_curve",
            ],
            limits=[
                "The primary rows read coverage 0.936 to 0.959 over 2,400 draws, the "
                "calibration cells SE ratio 0.976 to 0.994 over 15,600, and the max-t band "
                "over all 21 risks and contrasts joint coverage 0.942.",
                *shared,
            ],
            **common,
        ),
        long_row(
            "G63.multinode.cross_fitted",
            slug,
            splitting=("cross_fitted",),
            cells=["crossfit_contrast", "crossfit_policy"],
            limits=[
                "The same law on five outer folds. The calibration cells read SE ratio 0.988 "
                "and 0.984 over 15,600 draws, one of them lost to a walk that stopped short; no "
                "band is validated on this fit.",
                *shared,
            ],
            **common,
        ),
    )


#: The limit of every ``G65`` row (study ``option-ratio-trim-hazard``).
_TRIM_HAZARD_LIMITS = (
    "The trimmed point estimate is consistent when every node's hazard regression is. The trim "
    "removes the double robustness on the trimmed share: with hazards that ignore W the "
    "always-treat fit trimmed at 0.95 is biased by 3.1 SD, on its exact limit, where the "
    "untrimmed fit is not (study option-ratio-trim-hazard, cells hazard_trim_necessity). "
    "Measured only with node-wise logistic hazard regressions on a law where they are correct; "
    "with any other hazard learner the claim holds only as far as that learner is consistent. "
    "No interval is given (F30): the plug-in standard error is a diagnostic, 0.38 to 0.43 of the "
    "spread of the trimmed estimate, with coverage 0.53 to 0.59.",
    "Measured at n = 2,000 on a three-node single-cause law with one baseline treatment, for "
    "the risk at node 3 under always-treat and a known policy that treats with probability "
    "0.7. The trim binds at node 1 only on that law; the cap at a later node rests on the "
    "hand-construction unit tests of tests/unit/test_longitudinal_ratio_trim_hazard.py and "
    "their node-1-only mutation control. Rule regimens, competing risks, node_bounds=, pooled "
    "hazards, a modified treatment policy, covariates after baseline and msm= are not "
    "measured under a trim.",
)


def _x80_trim_hazard_rows() -> tuple[SupportRow, ...]:
    """``ratio_trim=`` on the hazard ``LTMLE``: the point estimate (``G65``)."""
    slug = ["option-ratio-trim-hazard"]
    rows = []
    for targeting in ("iterative", "one_step"):
        for splitting, cell in (("in_sample", "in_sample"), ("cross_fitted", "stacked")):
            rows.append(
                long_row(
                    f"G65.{targeting}.{splitting}",
                    slug,
                    outcome_kind="survival",
                    regimens=("static", "stochastic"),
                    held=True,
                    treatment=("2",) * 3,
                    splitting=(splitting,),
                    survival_model="hazard",
                    targeting=targeting,
                    ratio_trim=True,
                    kinds=frozenset({"point"}),
                    cells=[
                        f"hazard_trim_point/{targeting}_{cell}_always",
                        f"hazard_trim_point/{targeting}_{cell}_policy",
                    ],
                    limits=list(_TRIM_HAZARD_LIMITS),
                )
            )
    return tuple(rows)


#: ``stay`` of the hazard-multinode law, which draws the first treatment and then keeps it. Its
#: descriptor changes with the visit, so each visit is declared by itself.
_STAY: Final[tuple[MeasuredTarget, ...]] = tuple(
    target
    for visit, stay in ((2, ("stochastic", "rule")), (3, ("stochastic", "rule", "rule")))
    for target in (
        MeasuredTarget("level", (stay,), (visit, visit)),
        MeasuredTarget("difference", (stay, "0"), (visit, visit)),
    )
)


def _measured_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets each longitudinal row's studies scored, by row id.

    A target is listed when a gated check scored it on a fit that reaches the row, and it
    passed or the row states its shortfall.
    ``tests/unit/test_measured_target_inventory.py`` reads the committed artifacts and fails on a
    target no check scored.
    """
    difference = _differences("1", reference="0", visits=(5, 5))
    shifted = _curves("mtp", reference="natural", visits=(1, 5))
    trimmed = _levels("1", "stochastic", visits=(3, 3), interval="point")
    held_five = _curves("1", reference="0", visits=(1, 5))
    return {
        "G61.levels": shifted,
        "G61.density": shifted,
        "G61.classifier": shifted,
        "G61.cross_fitted": (
            *_levels("mtp", visits=(5, 5)),
            *_differences("mtp", reference="natural", visits=(5, 5)),
        ),
        "G61.vector": _curves("mtp", reference="natural", visits=(1, 1)),
        "G62.three_node": (
            *_curves("1", "rule", "stochastic", reference="0", visits=(1, 3)),
            *_STAY,
        ),
        "G62.four_node": _curves("1", "stochastic", reference="0", visits=(1, 4)),
        "G63.held.in_sample": held_five,
        "G63.held.competing": _curves("1", reference="0", visits=(1, 4), causes=(0, 1)),
        "G63.held.mtp": shifted,
        "G63.held.cross_fitted": (*difference, *_levels("1", visits=(5, 5))),
        "G63.multinode.in_sample": _curves("1", "rule", "stochastic", reference="0", visits=(1, 3)),
        "G63.multinode.cross_fitted": _differences("1", "stochastic", reference="0", visits=(3, 3)),
        "G65.iterative.in_sample": trimmed,
        "G65.iterative.cross_fitted": trimmed,
        "G65.one_step.in_sample": trimmed,
        "G65.one_step.cross_fitted": trimmed,
    }


TARGETS: Final = _measured_targets()


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # hazard_msm_properties: the joint fit of the four survival-law coefficients.
    "G60.survival": (_band("hazard_msm", "survival_logit_coefficients"),),
    # hazard_mtp_properties: each fit label's band over every risk and contrast of both curves.
    "G61.levels": (_band("hazard_mtp", "levels_curve"),),
    "G61.density": (_band("hazard_mtp", "gaussian_density_curve"),),
    # hazard_multinode_properties: each regimen fit label's band over every risk and contrast.
    "G62.three_node": (_band("hazard_multinode", "base_curve"),),
    "G62.four_node": (_band("hazard_multinode", "four_curve"),),
    # hazard_time_varying_properties: each fit label's band over every risk and contrast.
    "G63.held.in_sample": (_band("hazard_time_varying", "one_cause_curve"),),
    "G63.held.competing": (_band("hazard_time_varying", "competing_curve"),),
    # hazard_time_varying_multinode_properties: the band over every risk and contrast.
    "G63.multinode.in_sample": (_band("hazard_time_varying_multinode", "multinode_curve"),),
}
