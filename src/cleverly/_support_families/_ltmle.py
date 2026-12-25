"""The support rows of longitudinal TMLE with static, rule and known policies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Final

from .._support import Kind, MeasuredTarget, SupportRow
from ._build import (
    _ANOTHER_RULE,
    _LONG_BAND,
    _LONG_DERIVED,
    _LONG_T,
    _LONG_WALD,
    _POINT,
    _RULE_INTERVAL_LIMIT,
    _RULE_LABELS,
    _THREE_ARM_POLICY,
    _TREAT_AFTER_OUTCOME,
    _TREAT_THEN_L2,
    _band,
    _curves,
    _differences,
    _levels,
    _RestrictedCalibration,
    _rule_newton_limit,
    _t_band,
    long_row,
    merge_rows,
)

SHORTFALLS: Final[Mapping[tuple[str, str], str]] = {
    # band-finite-sample: default_bands:categorical_ltmle measures this configuration's default
    # band; stochastic-categorical-ltmle's primary band cell, which BAND_CELLS maps here, passes.
    # A band shortfall binds the default band only: the t band has cells of its own
    # (T_BAND_CELLS), so it does not read the sentence.
    ("G08.in_sample", "band"): (
        "Row G08.in_sample is red for the default band of its configuration: joint coverage "
        "0.9191 to 0.9458 (default-simultaneous-bands, categorical_ltmle; band-finite-sample). "
        "A plain band with band_reference='t' is supported on this row (band-t-reference)."
    ),
}


MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    "G03": (
        (
            "RM18-ordinary-weighted: coverage 0.9241 to 0.9499, SE ratio 0.9263 to 0.9985, "
            "empirical efficiency ratio 0.9855 to 1.0615, reported efficiency ratio 0.9783 to"
            " 0.9899"
        ),
    ),
    "G04": (
        (
            "RM18-fixed-weights: coverage 0.9278 to 0.9529, SE ratio 0.9430 to 1.0203, "
            "empirical efficiency ratio 1.0195 to 1.1006, reported efficiency ratio 1.0333 to"
            " 1.0442"
        ),
    ),
    "G68": (
        "X94-stack-conservative-se: coverage 0.9548 to 0.9712, SE ratio 1.0277 to 1.0903",
        "X94-stack-conservative-se: coverage 0.9520 to 0.9689, SE ratio 1.0234 to 1.0858",
        "X94-stack-learner-remainder: bias 0.0044 to 0.0066, margin 0.0063",
        "X94-stack-learner-remainder: bias 0.0026 to 0.0058, coverage 0.9530, SE ratio 1.0182",
        "X94-stack-learner-remainder: bias 0.0036 to 0.0079, coverage 0.9350, SE ratio 0.9760",
        "X94-stack-learner-remainder: bias 0.0015 to 0.0041, coverage 0.9440, SE ratio 1.0271",
    ),
}


T_BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # default_band_properties.SOURCES["categorical_ltmle"]: canonical-categorical-ltmle's
    # in-sample fit, at n = 2,000 and n = 8,000.
    "G08.in_sample": (
        _t_band("band_t_reference", "categorical_ltmle"),
        _t_band("band_t_reference", "categorical_ltmle_n8000"),
    ),
    # SOURCES["categorical_ltmle_crossfit"]: the cross-fitted categorical LTMLE fit.
    "G08.cross_fitted": (_t_band("band_t_reference", "categorical_ltmle_crossfit"),),
}


ADAPTIVE_LEARNER_NOTES: Final[Mapping[str, tuple[str, ...]]] = {
    "G07": (
        "For information, few-cluster-adaptive-learners measured cross-fitted LTMLE with the "
        "default learner library at 20 clusters: coverage 0.941, SE ratio 0.972, and "
        "every gated cell passed. Below 40 clusters the label does not cover an adaptive "
        "learner.",
    ),
}


CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "G06": (2.56, 2.56),
    "G05.cross_fitted": (1.0, 1.0),
    "G05.in_sample": (1.0, 1.0),
    "G07": (2.76, 2.76),
    "G44.law_c": (1.0, 1.0),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "G06": 20,
    "G05.cross_fitted": 100,
    "G05.in_sample": 60,
    "G07": 20,
    "G44.law_c": 800,
}


_LONG_BOOTSTRAP: Final[frozenset[Kind]] = frozenset(
    {"point", "wald", "band", "bootstrap", "derived"}
)


#: The bootstrap kinds of a row that no band cell measures (``BAND_CELLS``).
_LONG_BOOTSTRAP_UNBANDED: Final[frozenset[Kind]] = _LONG_BOOTSTRAP - {"band"}


_RESTRICTED: Final[frozenset[Kind]] = frozenset({"restricted_mean", "restricted_mean_difference"})


_REFIT_EVIDENCE = "full-refit-bootstrap-and-derived-contrasts"


_FOUR_VISITS = (1, 2, 3, 4)


RESTRICTED_CALIBRATIONS: Final[Mapping[tuple[str, str, str], _RestrictedCalibration]] = {
    ("G11.nodes4", "wald", "level"): _RestrictedCalibration(
        _REFIT_EVIDENCE, "rmst_survival", _FOUR_VISITS, (1,)
    ),
    ("G11.nodes4", "wald", "difference"): _RestrictedCalibration(
        _REFIT_EVIDENCE, "rmst_contrast_survival", _FOUR_VISITS, (1, 0)
    ),
    ("G11.nodes4", "percentile", "level"): _RestrictedCalibration(
        _REFIT_EVIDENCE, "boot_rmst_survival", _FOUR_VISITS, (1,)
    ),
    ("G12.nodes4", "wald", "level"): _RestrictedCalibration(
        _REFIT_EVIDENCE, "rmst_crossfit", _FOUR_VISITS, (1,)
    ),
    ("G12.nodes4", "wald", "difference"): _RestrictedCalibration(
        _REFIT_EVIDENCE, "rmst_contrast_crossfit", _FOUR_VISITS, (1, 0)
    ),
}


def _g01_to_g08_rows() -> tuple[SupportRow, ...]:
    xf = ("cross_fitted",)
    boot = _REFIT_EVIDENCE
    rows: list[SupportRow] = [
        long_row(
            "G01",
            ["canonical-ltmle", boot],
            kinds=_LONG_BOOTSTRAP,
            cells=["interval_calibration", "simultaneous_coverage", "boot_ey_end_of_study"],
        ),
        long_row(
            "G02",
            ["canonical-ltmle-crossfit", boot],
            splitting=xf,
            kinds=_LONG_DERIVED,
            cells=["interval_calibration"],
            # Roadmap: X20.
            limits=["The full-refit bootstrap reads an SE ratio of 1.17 to 1.33 here."],
        ),
        long_row(
            "G03",
            ["weighted-ltmle"],
            weighting="fixed",
            kinds=_LONG_WALD,
            cells=["interval_calibration"],
        ),
        long_row(
            "G04",
            ["weighted-ltmle-crossfit"],
            weighting="fixed",
            splitting=xf,
            kinds=_LONG_WALD,
            cells=["interval_calibration"],
        ),
        long_row(
            "G05.cross_fitted",
            ["clustered-cross-fitted-ltmle"],
            splitting=xf,
            dependence="clustered",
            kinds=_LONG_BAND,
            cells=["clustered_inference", "simultaneous_coverage"],
        ),
        long_row(
            "G05.in_sample",
            [boot],
            dependence="clustered",
            kinds=_POINT,
            cells=["boot_ey_clustered"],
            # Roadmap: X20.
            limits=["Only the full-refit bootstrap measures this configuration."],
        ),
        long_row(
            "G06",
            ["clustered-few-cluster-tmle"],
            missing=("complete",),
            treatment=("2",),
            dependence="t",
            kinds=_LONG_T,
            cells=["few_cluster_reference/ltmle_in_sample"],
        ),
        long_row(
            "G07",
            ["few-cluster-cross-fitted-ltmle"],
            splitting=xf,
            dependence="t",
            kinds=_LONG_T,
            cells=["few_cluster_reference/ltmle_crossfit"],
        ),
    ]
    # Static and known stochastic categorical regimens share one key, so they are one row.
    for suffix, splitting in (("in_sample", ("in_sample",)), ("cross_fitted", xf)):
        categorical = long_row(
            f"G08.{suffix}",
            ["canonical-categorical-ltmle" + ("-crossfit" if suffix == "cross_fitted" else "")],
            missing=("complete",),
            treatment=("3", "3"),
            splitting=splitting,
            cells=["interval_calibration"],
        )
        policy = long_row(
            f"G09.{suffix}",
            ["stochastic-categorical-ltmle"],
            regimens=("static", "stochastic"),
            missing=("complete",),
            treatment=("3", "3"),
            splitting=splitting,
            kinds=_LONG_BAND if suffix == "in_sample" else _LONG_WALD,
            cells=["interval_calibration"],
        )
        merged = merge_rows(categorical.id, categorical, policy)
        if suffix == "in_sample":
            # default_bands:categorical_ltmle refits canonical-categorical-ltmle's in-sample fit
            # with its default band (default_band_properties.SOURCES), so it measures this
            # configuration's band, and it is red: SHORTFALLS states the reading.
            merged = replace(merged, evidence=(*merged.evidence, "default-simultaneous-bands"))
        rows.append(merged)
    return tuple(rows)


def _g11_to_g13_rows() -> tuple[SupportRow, ...]:
    xf = ("cross_fitted",)
    boot = _REFIT_EVIDENCE
    rows: list[SupportRow] = []
    rows += [
        long_row(
            "G11",
            ["canonical-ltmle-survival"],
            outcome_kind="survival",
            kinds=_LONG_BAND,
            cells=["interval_calibration", "simultaneous_coverage"],
        ),
        long_row(
            "G11.nodes4",
            [boot],
            outcome_kind="survival",
            treatment=("2",) * 4,
            kinds=_LONG_BOOTSTRAP_UNBANDED | _RESTRICTED,
            cells=[
                "boot_risk2_survival",
                "boot_risk4_survival",
                "boot_rmst_survival",
                "rmst_survival",
                "rmst_contrast_survival",
            ],
        ),
        long_row(
            "G12",
            ["canonical-ltmle-survival-crossfit"],
            outcome_kind="survival",
            splitting=xf,
            kinds=_LONG_WALD,
            cells=["interval_calibration"],
        ),
        long_row(
            "G12.nodes4",
            [boot],
            outcome_kind="survival",
            treatment=("2",) * 4,
            splitting=xf,
            kinds=_LONG_DERIVED | _RESTRICTED,
            cells=["rmst_crossfit", "rmst_contrast_crossfit"],
        ),
        long_row(
            "G13.in_sample",
            ["canonical-ltmle-competing"],
            outcome_kind="competing",
            kinds=_LONG_BAND,
            cells=["interval_calibration"],
        ),
        long_row(
            "G13.cross_fitted",
            ["canonical-ltmle-competing-crossfit"],
            outcome_kind="competing",
            splitting=xf,
            cells=["interval_calibration"],
        ),
    ]
    return tuple(rows)


def _g19_to_g27_rows() -> tuple[SupportRow, ...]:
    xf = ("cross_fitted",)
    rows: list[SupportRow] = []
    rows += [
        long_row(
            "G19",
            ["longitudinal-msm"],
            msm=True,
            cells=["interval_calibration"],
        ),
        long_row(
            "G20",
            ["cross-fitted-longitudinal-msm"],
            msm=True,
            splitting=xf,
            kinds=_LONG_BAND,
            cells=["interval_calibration"],
        ),
        long_row(
            "G21",
            ["known-node-mechanisms"],
            qualifiers=(
                "known_treatment@1",
                "known_treatment@2",
                "known_censoring@1",
                "known_censoring@2",
            ),
            cells=["smart_q_correct"],
        ),
        # The band is the default simultaneous band of the in-sample calibration fits, which
        # estimate the mechanisms, over all fifteen reported parameters (cell all_reported).
        long_row(
            "G27",
            ["longitudinal-repeated-outcome"],
            outcome_kind="repeated",
            treatment=("2",) * 3,
            kinds=_LONG_BAND,
            cells=["interval_calibration", "all_reported"],
        ),
    ]
    return tuple(rows)


def _g44_rows() -> tuple[SupportRow, ...]:
    # Repeated cross-fitting (X46): the cells of laws D, S, C, M at n = 8,000 and law I at
    # n = 80,000, each with three draws of five folds.  ``repeated`` in the splitting axis keeps
    # every single-draw row from covering a repeated fit.
    xfr = ("cross_fitted", "repeated")
    rep = ["longitudinal-repeated-crossfit"]
    rep_cells = ["interval_calibration", "simultaneous_coverage"]
    rows: list[SupportRow] = []
    rows += [
        long_row("G44.law_d.tmle", rep, splitting=xfr, kinds=_LONG_BAND, cells=rep_cells),
        long_row(
            "G44.law_d.sdr", rep, engine="sdr", splitting=xfr, kinds=_LONG_BAND, cells=rep_cells
        ),
        long_row(
            "G44.law_s",
            rep,
            outcome_kind="survival",
            treatment=("2",) * 3,
            splitting=xfr,
            kinds=_LONG_BAND,
            cells=rep_cells,
        ),
        long_row(
            "G44.law_c",
            rep,
            outcome=("gaussian", "bounded"),
            treatment=("2",) * 3,
            splitting=xfr,
            dependence="clustered",
            kinds=_LONG_BAND,
            cells=rep_cells,
        ),
        long_row("G44.law_m", rep, msm=True, splitting=xfr, kinds=_LONG_BAND, cells=rep_cells),
        long_row(
            "G44.law_i",
            rep,
            regimens=("tilt",),
            tilt_ratio=2.0,
            engine="ipsi",
            outcome=("gaussian", "bounded"),
            missing=("complete",),
            treatment=("2",) * 3,
            splitting=xfr,
            kinds=_LONG_BAND,
            cells=["ipsi_primary", *rep_cells],
            limits=("law I is measured at n = 80,000, where its second-order bias is small",),
        ),
    ]
    return tuple(rows)


def _categorical_long_rows() -> tuple[SupportRow, ...]:
    """The longitudinal rows of the study ``categorical-incremental`` (X43): ``G43``."""
    slug = ["categorical-incremental"]
    ipsi: dict[str, Any] = {
        "engine": "ipsi",
        "regimens": ("tilt",),
        "outcome": ("gaussian", "bounded"),
        "treatment": ("3", "3"),
        # T_a and T_b of tests/discrete_law_categorical_incremental.py (X157-F3).
        "tilt_ratio": 4.0,
        "splitting": ("cross_fitted",),
    }
    return (
        long_row(
            "G43.cross_fitted",
            slug,
            **ipsi,
            cells=["longitudinal_dropout_folds_5", "longitudinal_dropout_contrast_t_a"],
        ),
        long_row(
            "G43.complete",
            slug,
            **ipsi,
            missing=("complete",),
            cells=["longitudinal_folds_5", "longitudinal_contrast_t_a"],
        ),
    )


#: The longitudinal rows: ``LTMLE`` (``G01`` to ``G21``, ``G27``), ``SDR`` (``G23`` to ``G26``),
#: the sequential baselines (``G28``), the parametric g-formula (``G29``), repeated-outcome
#: ``IPSI`` (``G37``), the continuous-dose price and tuned-cap rows (``G39`` to ``G41``), the
#: structural nested mean model (``G42``), the categorical tilt (``G43``) and the long-horizon
#: studies of ``LTMLE`` and ``SDR`` at three to five decisions (``G46``) and the learned regimens
#: at two and three nodes (``G47``, ``G47.three_node``), the eliminated competing event
#: (``G48``), separable effects (``G49``),
#: collaborative TMLE of a risk curve (``G50``), the drift-corrected survival TMLE (``G51``),
#: the working model over the hazard curve (``G60``), a modified treatment policy on the
#: hazard path (``G61``), hazards with a treatment at several nodes (``G62``) and hazards with
#: covariates after baseline, on a held design and beside a treatment at several nodes
#: (``G63``).
#:
def _learned_regimen_rows() -> tuple[SupportRow, ...]:
    """The learned regimens of ``learned-regimen-ltmle`` (X11 (b), X11 PR K): ``G47`` at two nodes,
    and of ``learned-regimen-ltmle-three-node`` (X11 (b2)(1)): ``G47.three_node`` at three.

    The row keys the regimen kind ``learned`` on the cross-fitted censored two-node fit with
    every option at its default. It was added because every declared verdict passed: the
    primary tests (bias leg, coverage floor, SE sanity), ``interval_calibration`` (the positive
    and both controls), ``conservative_coverage`` (the positive and its control),
    ``targeting_necessity`` (both labels) and ``fold_locality``. The numbers are the committed
    results (``tests/canonical/learned_regimen_ltmle``). ``G47.three_node`` was added on the same
    rule, every declared verdict of the three-node study passing, and its numbers are that
    study's committed results (``tests/canonical/learned_regimen_ltmle_three_node``). Its evidence
    also holds ``learned-regimen-ltmle-three-node-adaptive``, the same fit with every nuisance a
    data-adaptive sieve, added on the same rule (its primary tests and ``interval_calibration``,
    the positive and both controls, passing); its numbers are that study's committed results
    (``tests/canonical/learned_regimen_ltmle_three_node_adaptive``).
    """
    return (
        long_row(
            "G47",
            ["learned-regimen-ltmle"],
            regimens=("learned",),
            splitting=("cross_fitted",),
            cells=["two_node", "squared_w1"],
            # Roadmap: X11.
            limits=[
                "The interval targets the stacked value of the fit's own learned rule pairs, "
                "sum_v (n_v / n) Psi_{d_nv}(P_0), not the value of the optimal pair.",
                "The study measures one law at n = 2,000 with ten folds, two binary treatment "
                "nodes, censoring at each node and an end-of-study binary outcome. Neither n nor "
                "the fold count is in the key, so another n, another fold count or another law "
                "reads supported and rests on the theory alone.",
                "The treatment and censoring models are correct main-terms logistic models in "
                "every cell, and coverage rests on them: the curve omits the treatment "
                "mechanism's term and is conservative when they are correct. The node-2 learner "
                "is a correct model of each stratum in the Q-learning that learns the rules. "
                "The estimator's own outcome regressions pool the followers' strata with no "
                "treatment column, so the logistic and the cubic node-1 learner are "
                "approximations there. A misspecified treatment or censoring model is not "
                "measured.",
                "The primary cell reads coverage 0.954 and SE ratio 1.017 (1,200 draws). The "
                "calibration positive reads SE ratio 0.979 (99% interval 0.960 to 0.998) and "
                "coverage 0.939 (9,200 draws), and its controls read SE ratios 0.783 and 0.702.",
                "A misspecified node-1 learner on (W1^2, W2), with g correct, claims coverage "
                "only: coverage 0.940 over 2,400 draws, against a control at 0.865.",
                "Targeting removes the plug-in's bias for that misspecified node-1 learner (a "
                "limit bias, untargeted bias 0.060) and for the declared learners (a "
                "finite-sample bias at n = 2,000 whose limit is about 0, untargeted bias 0.016).",
                "A learner whose limit rule has no margin gives a non-regular target, and its "
                "interval under-covers; no cell measures that regime. The fold-locality control "
                "(rules learned on the rows that evaluate them) reads bias 0.090, so the "
                "instrument resolves in-sample rule learning.",
                "A continuous outcome with q_bounds=, declared node bounds, ratio_trim=, an "
                "uncensored panel and a known mechanism are keyed apart and read experimental; a "
                "stopping rule is keyed apart and reads experimental. More than two "
                "nodes are keyed apart (G47.three_node at three); repeats above 1, n_folds=1, "
                "weights and clusters refuse. "
                "No comparator: "
                "no maintained package fits a learned two-node regimen by cross-validated TMLE.",
            ],
        ),
        long_row(
            "G47.three_node",
            ["learned-regimen-ltmle-three-node", "learned-regimen-ltmle-three-node-adaptive"],
            regimens=("learned",),
            splitting=("cross_fitted",),
            treatment=("2", "2", "2"),
            cells=["three_node", "squared_w1_three_node", "adaptive_three_node"],
            # Roadmap: X11 (b2)(1).
            limits=[
                "The interval targets the stacked value of the fit's own learned rule "
                "sequences, sum_v (n_v / n) Psi_{d_nv}(P_0), not the value of the optimal "
                "sequence.",
                "The study measures one law at n = 3,200 with ten folds, three binary treatment "
                "nodes, censoring at each node and an end-of-study binary outcome. Neither n nor "
                "the fold count is in the key, so another n, another fold count or another "
                "three-node law reads supported and rests on the theory alone. Four or more "
                "nodes match no row and read experimental.",
                "In the parent study's cells the treatment and censoring models are correct "
                "main-terms logistic models, and coverage rests on them: the curve omits the "
                "treatment mechanism's term and is conservative when they are correct. A "
                "misspecified treatment or censoring model is not measured. The rules were "
                "learned with a cubic basis at nodes 1 and 2 and a logistic regression at node "
                "3; these are the learners the pass was measured with, not a claim about any "
                "other learner.",
                "The adaptive study fits every nuisance with a sieve whose basis grows with the "
                "fitting rows: a logistic sieve (splines in W1, binary main terms and pairwise "
                "products) for the node-3 regression and the treatment and censoring models, a "
                "ridge sieve (splines in W1 crossed with the binary products) at nodes 1 and 2. "
                "The logistic sieve's class contains the law's treatment and censoring "
                "mechanisms, so its error is near-parametric with a larger constant: the median "
                "log error of the cumulative treatment-and-censoring weight is 0.040, 0.089 and "
                "0.142 at nodes 1 to 3, against 0.024, 0.052 and 0.077 for the correct "
                "parametric models. The estimator's own outcome regressions are approximations "
                "there, since their targets jump where the fold rules switch. Its calibration "
                "positive reads SE ratio 0.966 (99% interval 0.947 to 0.986) and coverage 0.946 "
                "(8,400 draws); the reported interval holds the truth above it on 3.3% of draws "
                "and below it on 2.1%, and the identity-scale Wald interval would cover 0.940 "
                "(2.1% above, 3.9% below). Its primary cell reads coverage 0.953 and SE ratio "
                "1.026 (1,200 draws), and the calibration controls read SE ratios 0.773 and "
                "0.734. These are the learners the pass was measured with: the interval is not "
                "shown calibrated for adaptive learners in general, and a treatment or censoring "
                "learner that is not a likelihood sieve over a class holding the truth (a forest "
                "or a booster) was not measured.",
                "The primary cell reads coverage 0.943 and SE ratio 0.997 (1,200 draws). The "
                "calibration positive reads SE ratio 1.000 (99% interval 0.978 to 1.022) and "
                "coverage 0.954 (7,200 draws), and its controls read SE ratios 0.800 and 0.734.",
                "Every fit raises SparseInfluenceWarning (Kish size about 25 to 60 at n = "
                "3,200; influence-curve kurtosis about 90 and skewness about -8). The validated "
                "interval is the reported range-logit one; an identity-scale or one-sided use "
                "of the SE is not covered. The calibration positive misses below on 2.6% and "
                "above on 2.0% of draws; the identity-scale Wald interval would miss on 1.4% and "
                "4.0%. The SE x 0.80 controls read the symmetric Wald interval.",
                "A misspecified pseudo-outcome learner on (W1^2, W2) at nodes 1 and 2, with g "
                "correct, claims coverage only: coverage 0.943 over 4,800 draws, against a "
                "control at 0.871.",
                "Targeting removes the plug-in's bias for that misspecified learner (a limit "
                "bias, untargeted bias 0.114) and for the declared learners (a finite-sample "
                "bias at n = 3,200, untargeted bias 0.017).",
                "A learner whose limit rule has no margin gives a non-regular target, and its "
                "interval under-covers; no cell measures that regime. The fold-locality control "
                "(rules learned on the rows that evaluate them) reads bias 0.120, so the "
                "instrument resolves in-sample rule learning.",
                "The compositions keyed apart at two nodes are keyed apart here too and read "
                "experimental or refuse alike. No comparator: no maintained package fits a "
                "learned multi-node regimen by cross-validated TMLE.",
            ],
        ),
    )


def _known_sample_weights_long_rows() -> tuple[SupportRow, ...]:
    """A declared node mechanism read in the weighted sample on LTMLE (Fix-16): ``G64``.

    A ``"sample"`` node is an estimated factor of its own construction, so the fit keys with
    the ``tilted_mechanism`` qualifier and no known factor: the row covers that route only.
    The row was added because every declared verdict of
    ``known-mechanism-sample-weights`` passed (``tests/canonical/known_sample_weights``).
    """
    return (
        long_row(
            "G64",
            ["known-mechanism-sample-weights"],
            outcome=("gaussian", "bounded"),
            missing=("complete",),
            weighting="fixed",
            splitting=("cross_fitted",),
            qualifiers=["tilted_mechanism"],
            cells=[
                "interval_calibration/lw_n4000__correctly_specified",
                "sample_misspecified/lw_n4000",
            ],
            limits=[
                "One two-node law with a continuous outcome inside declared bounds, both "
                "treatment nodes declared, a weight that reads L0 and the first treatment, "
                "five-fold cross-fitting and correct linear node regressions and main-terms "
                "tilt classifiers, at n = 4,000. The calibration cell reads SE ratio 0.993 and "
                "coverage 0.952 over 4,000 draws; with the first node regression wrong the "
                "estimate stays unbiased and the interval over-covers (SE ratio 1.214). The "
                "weight tilts the first node only, so a tilt at a later node, censoring, and "
                "a flexible learner rest on the exact-law tests alone. No comparator.",
            ],
        ),
    )


#: The limit of every ``G67`` row (study ``replicate-weight-ltmle``, X2 S2).
_REPLICATE_LONG_LIMIT = (
    "One two-stage survey law with two binary treatment nodes, a binary time-varying covariate "
    "and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480, design "
    "df 31), no censoring, in sample, correctly specified logistic node regressions and "
    "mechanisms, the always-treat and never-treat means and their difference. Every gated cell "
    "passed over 5,600 draws: the SE ratio's 99% interval inside [0.93, 1.07], the all-draw "
    "coverage's lower end above 0.90 at t on the design df, and bias equivalence. The refit "
    "BRR arm withheld 95 of 5,600 draws (quasi-separation of a half-sample), inside its "
    "allowance of 106. At two PSUs per stratum linearized JKn equals linearized BRR exactly, "
    "so JKn with three or more PSUs per stratum, Fay, the bootstrap, JK1, cross-fitting, "
    "censoring, survival and repeated outcomes, more nodes, SDR and IPSI rest on the exact-law "
    "tests alone. The rows read design df from REPLICATE_DF_FLOOR (15) up, set by the point "
    "study; S2 measured df 31 only, and the LTMLE refit has no floor of its own. Every row has "
    "fixed weights. No comparator: the R comparison is pending."
)


def _replicate_long_rows() -> tuple[SupportRow, ...]:
    """Replicate-weight variances of LTMLE (X2 S2): ``G67``.

    The rows key the route (``replicate_variance``) and the replicate type, in sample, with
    fixed weights and no censoring. No row names a learner class (X129): an (R) fit whose
    nuisances are not all parametric meets the refit's own refusal, and an in-sample (L) fit
    whose nuisances are not Donsker reads experimental through its qualifiers. The rows were
    added because every declared verdict of ``replicate-weight-ltmle`` passed: 3 of 3 primary
    tests and the 7 property rows of family ``replicate_variance``
    (``tests/canonical/replicate_weight_ltmle``).
    """
    return tuple(
        long_row(
            f"G67.{route}_in_sample_{kind.lower()}",
            ["replicate-weight-ltmle"],
            missing=("complete",),
            weighting="fixed",
            dependence="replicate",
            replicate=(kind, route),
            kinds=_LONG_T,
            cells=[f"replicate_variance/L31__{route}_{kind.lower()}"],
            limits=[_REPLICATE_LONG_LIMIT],
        )
        for route in ("linearized", "refit")
        for kind in ("BRR", "JKn")
    )


# The longitudinal rows of the X76 option studies, one function per part, each registered from
# its committed run: a declared stopping rule (G55), ratio_trim= (G56) and a Markov order (G57).
def _x76_stopping_long_rows() -> tuple[SupportRow, ...]:
    """A declared stopping rule on ``LTMLE`` (``G55``, study ``option-stopping-ltmle``).

    ``G55.<rule>.end_of_study`` is the key of ``G01``, whose walk is the per-node Newton
    fluctuation, so a one-step end-of-study walk under a rule matches no row (design review
    S2). ``G55.<rule>.survival`` is the key of ``G31.survival``, the one-step hazard walk.
    """
    slug = ["option-stopping-ltmle"]
    witness = {"scaled_var": "0.816", "sample_size": "0.248"}
    rows = []
    for rule, label in _RULE_LABELS.items():
        rows.append(
            long_row(
                f"G55.{rule}.end_of_study",
                slug,
                stopping=rule,
                kinds=_LONG_DERIVED,
                cells=[f"interval_calibration/l3_{label}_newton__widened"],
                limits=[
                    _RULE_INTERVAL_LIMIT,
                    _rule_newton_limit("1.3e-7"),
                    "Measured in sample at n = 2,000 on the canonical-ltmle censored two-node "
                    "law, for the ATE of the always and never regimens.",
                ],
            )
        )
        rows.append(
            long_row(
                f"G55.{rule}.survival",
                slug,
                outcome_kind="survival",
                held=True,
                treatment=("2",) * 5,
                survival_model="hazard",
                targeting="one_step",
                stopping=rule,
                kinds=_LONG_WALD,
                cells=[f"interval_calibration/l4_{label}_one_step__widened"],
                limits=[
                    _RULE_INTERVAL_LIMIT,
                    f"On the one-step hazard walk the rule binds: the residual reaches 0.01 SE "
                    f"on a share {witness[rule]} of draws (cell "
                    f"residual_witness/l4_{label}_one_step__witness). Where it binds hard the "
                    "plain interval of the arm-1 risk covers 0.874 and the widened one 0.979 "
                    "(cells residual_necessity).",
                    "Measured at n = 2,000 on the point-survival-curve five-visit law, for the "
                    "risk difference at visit 5. The simultaneous band under a rule is not "
                    "measured.",
                ],
            )
        )
    return tuple(rows)


#: The limit of every ``G56`` row (study ``option-ratio-trim``).
_TRIM_LIMIT = (
    "The trimmed point estimate is consistent when every iterated outcome regression is. "
    "The trim removes the double robustness on the trimmed share: with an outcome regression "
    "that ignores W the trimmed fit is biased by 1.90 SD for LTMLE and 2.43 SD for SDR, where "
    "the untrimmed fit is not (study option-ratio-trim, cells trim_necessity). Measured with "
    "LinearRegression outcome and pseudo-outcome regressions on a law where they are correct; "
    "the row covers any outcome learner, and the analyst checks that every iterated outcome "
    "regression is consistent. No interval is given (F30): the plug-in standard "
    "error is a diagnostic, 0.55 to 0.58 of the spread of the trimmed estimate, with "
    "coverage 0.72 to 0.73."
)


def _x76_trim_rows() -> tuple[SupportRow, ...]:
    """``ratio_trim=`` on ``LTMLE`` and ``SDR``: the point estimate (``G56``)."""
    slug = ["option-ratio-trim"]
    rows = []
    for engine, label in (("tmle", "ltmle"), ("sdr", "sdr")):
        for splitting, cell in (("in_sample", "in_sample"), ("cross_fitted", "stacked")):
            rows.append(
                long_row(
                    f"G56.{label}.{splitting}",
                    slug,
                    engine=engine,
                    splitting=(splitting,),
                    ratio_trim=True,
                    kinds=frozenset({"point"}),
                    cells=[f"trim_point/{label}_{cell}"],
                    limits=[_TRIM_LIMIT],
                )
            )
    return tuple(rows)


def _x76_markov_rows() -> tuple[SupportRow, ...]:
    """A Markov-order window on ``LTMLE`` (``G57``, study ``option-markov-order``)."""
    return (
        long_row(
            "G57",
            ["option-markov-order"],
            treatment=("2", "2", "2", "2"),
            markov_order=True,
            kinds=_LONG_WALD,
            cells=[
                "interval_calibration/order1_ey__correctly_specified",
                "interval_calibration/order1_ate__correctly_specified",
                "interval_calibration/order2_ate__correctly_specified",
                "order_double_robustness/ey_never",
            ],
            limits=[
                "The interval holds under the declared restriction: at every node the outcome "
                "regression and the treatment and censoring mechanisms depend on the history "
                "only through W and the last k + 1 nodes. The data can test it, and the fit "
                "does not. When it fails for the outcome regression and the mechanisms, the "
                "estimate is biased (study option-markov-order, cell order_necessity: 1.32 SD "
                "at order 0). The interval is claimed valid, not efficient. Measured at orders "
                "1 and 2 on four binary treatment nodes with censoring, in sample, with linear "
                "outcome regressions and logistic mechanisms."
            ],
        ),
    )


def _deep_ltmle_stack_rows() -> tuple[SupportRow, ...]:
    """The stacked Deep LTMLE initial of ``deep-ltmle-stack`` (X94 part D): ``G68``.

    It covers ``LTMLE(joint_learner=..., joint_initial="stack")``, cross-fitted, on a censored
    five-node survival fit of static regimens, as :func:`cleverly._support.longitudinal_key`
    keys it with the options ``("joint_learner", "deep_ltmle")`` and
    ``("joint_initial", "stack")``. A joint fit with the network's initial alone keys no
    ``joint_initial`` option, matches no row and stays experimental.
    """
    targets = ("risk_always_t3", "risk_never_t3", "ate_t3", "risk_always_t5", "risk_never_t5")
    base = long_row(
        "G68",
        ["deep-ltmle-stack"],
        outcome_kind="survival",
        treatment=("2",) * 5,
        splitting=("cross_fitted",),
        kinds=_LONG_WALD,
        cells=[
            f"{family}/{target}__stacked_initial"
            for family in ("interval_calibration", "standardized_bias")
            for target in (*targets, "ate_t5")
        ],
        limits=[
            "Measured on one censored five-node survival law at n = 2,000 with five outer "
            "folds, the always-treat and never-treat regimens at horizons 3 and 5, the network "
            "TDTransformer.full_path_ensemble() and a degree-2 quasibinomial recursion on the "
            "baseline and the node's own covariate. The network and the recursion are the "
            "analyst's, and the study validates the stacked construction, not either learner.",
            "The interval is conservative at the always-treat risks: its standard error is "
            "about 5 to 6% above the spread of the estimates (99% interval up to 9%), from the "
            "estimated mechanism. The same fits with the true mechanism declared are "
            "calibrated.",
            "The estimate carries a learner-remainder bias of about 0.15 to 0.22 empirical SDs "
            "on the always-treat risk by node 5 and on both risk differences at n = 2,000, from "
            "the network the stack selected, and the interval does not account for it. The fit "
            "with the true mechanism declared is unbiased on the same draws.",
            "A joint fit with the network's initial alone (joint_initial='network') matches no "
            "row and reads experimental.",
        ],
    )
    joint = (("joint_learner", "deep_ltmle"), ("joint_initial", "stack"))
    return (replace(base, key=replace(base.key, options=(*base.key.options, *joint))),)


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
    three_visits = (
        *_levels("0", "1", visits=(1, 3)),
        *_levels("rule", visits=(2, 3)),
        *_differences("1", reference="0", visits=(1, 3)),
        *_differences("rule", reference="0", visits=(2, 3)),
    )
    two_causes = tuple(replace(target, causes=(0, 1)) for target in two_visits)
    difference = _differences("1", reference="0", visits=(5, 5))
    return {
        "G11": two_visits,
        "G11.nodes4": (
            *_levels("1", visits=(2, 4), interval="percentile"),
            MeasuredTarget("risk_ratio", ("1", "0"), (4, 4)),
            MeasuredTarget("survival_ratio", ("1", "0"), (4, 4)),
        ),
        "G12": two_visits,
        "G12.nodes4": (),
        "G13.in_sample": two_causes,
        "G13.cross_fitted": two_causes,
        "G27": three_visits,
        "G44.law_s": _curves("1", reference="0", visits=(1, 3)),
        "G55.scaled_var.survival": (*difference, *_levels("1", visits=(5, 5))),
        "G55.sample_size.survival": difference,
        "G68": _curves("1", reference="0", visits=(3, 5)),
    }


def _end_of_study_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets of the rows of an outcome measured once, at the last visit of their fit."""
    first = (1, 1)
    two = (2, 2)
    three = (3, 3)
    four = (4, 4)
    static = _curves("1", reference="0", visits=two)
    ruled = _curves("1", "rule", reference="0", visits=two)
    contrast = _differences("1", reference="0", visits=two)
    stepped = ("0", "2")
    tapered = ("0", "stochastic")
    tilts = _curves("x0.5", "x2", reference="natural", visits=three)
    factors = _curves("x2,0.5", "x0.5,2", reference="natural", visits=two)
    return {
        "G01": (
            *ruled,
            MeasuredTarget("risk_ratio", ("1", "0"), two),
            MeasuredTarget("odds_ratio", ("1", "0"), two),
            *_levels("1", visits=two, interval="percentile"),
            *_differences("1", reference="0", visits=two, interval="percentile"),
        ),
        **dict.fromkeys(("G02", "G03", "G04", "G05.cross_fitted", "G07"), ruled),
        **dict.fromkeys(
            ("G44.law_d.tmle", "G44.law_d.sdr"),
            (*ruled, MeasuredTarget("risk_ratio", ("1", "0"), two)),
        ),
        "G05.in_sample": _levels("1", visits=two, interval="percentile"),
        "G06": _curves("1", reference="0", visits=first),
        **dict.fromkeys(("G21", "G67.linearized_in_sample_brr"), static),
        "G44.law_c": _curves("1", reference="0", visits=three),
        "G57": _curves("1", reference="0", visits=four),
        **dict.fromkeys(
            (
                "G55.scaled_var.end_of_study",
                "G55.sample_size.end_of_study",
                "G64",
                "G67.linearized_in_sample_jkn",
                "G67.refit_in_sample_brr",
                "G67.refit_in_sample_jkn",
            ),
            contrast,
        ),
        "G08.in_sample": _curves(
            "0", "2", "rule", stepped, "stochastic", tapered, reference="1", visits=two
        ),
        "G08.cross_fitted": (
            *_curves("0", "2", "rule", stepped, reference="1", visits=two),
            *_differences("stochastic", reference="1", visits=two),
        ),
        "G44.law_i": tilts,
        "G43.cross_fitted": factors,
        "G43.complete": factors,
        "G47": _levels("learned", visits=two),
        "G47.three_node": _levels("learned", visits=three),
        **dict.fromkeys(
            (
                "G56.ltmle.in_sample",
                "G56.ltmle.cross_fitted",
                "G56.sdr.in_sample",
                "G56.sdr.cross_fitted",
            ),
            _levels("1", visits=two, interval="point"),
        ),
    }


TARGETS: Final = _measured_targets() | _end_of_study_targets()


_TREAT_IF_L2: Final = (
    f"The rule studied treats at the second decision only, if L2 is one. {_ANOTHER_RULE}"
)


_THREE_ARM_RULE: Final = (
    "The rule studied gives the standard arm, then the high arm if L2 is one and the low arm "
    "elsewhere."
)


STUDIED_PLANS: Final[Mapping[str, str]] = {
    **dict.fromkeys(
        (
            "G01",
            "G02",
            "G03",
            "G04",
            "G05.cross_fitted",
            "G07",
            "G11",
            "G12",
            "G13.in_sample",
            "G13.cross_fitted",
        ),
        _TREAT_THEN_L2,
    ),
    "G27": _TREAT_AFTER_OUTCOME,
    **dict.fromkeys(("G44.law_d.tmle", "G44.law_d.sdr"), _TREAT_IF_L2),
    **dict.fromkeys(
        ("G08.in_sample", "G08.cross_fitted"),
        f"{_THREE_ARM_RULE} {_THREE_ARM_POLICY} Another rule or known policy takes the same "
        "label, on the theory alone.",
    ),
}


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # ltmle_properties._fit_replication: the in-sample correctly specified fit.
    "G01": (_band("ltmle", "regimens"),),
    # clustered_crossfit_ltmle_properties._band_rows: cross-fitted LTMLE on clusters.
    "G05.cross_fitted": (_band("lmtp_clustered_ltmle", "clustered_regimens"),),
    # stochastic_categorical_ltmle_properties._band_rows: in-sample static and known stochastic
    # categorical regimens.
    "G08.in_sample": (_band("stochastic_categorical_ltmle", "primary"),),
    # ltmle_survival_properties.fit and fit_curve: in-sample survival LTMLE.
    "G11": (
        _band("ltmle_survival", "all_reported"),
        _band("ltmle_survival", "curve_always"),
    ),
    # ltmle_competing_properties.fit, n_folds=1, with joint_cells=True for this study.
    "G13.in_sample": (
        _band("lmtp_ltmle_competing", "all_reported"),
        _band("lmtp_ltmle_competing", "curve_always"),
    ),
    # crossfit_longitudinal_msm_properties._band_rows: the cross-fitted MSM projection.
    "G20": (_band("lmtp_ltmle_msm", "cross_fitted_msm"),),
    # ltmle_repeated_properties._fit_drawn: the in-sample estimated_mechanisms fit.
    "G27": (_band("ltmle_repeated", "all_reported"),),
    # longitudinal_repeated_crossfit_properties.BANDS: each band label's fit set and scenario.
    "G44.law_d.tmle": (_band("longitudinal_repeated_crossfit", "d_ltmle"),),
    "G44.law_d.sdr": (_band("longitudinal_repeated_crossfit", "d_sdr"),),
    "G44.law_s": (_band("longitudinal_repeated_crossfit", "s_ltmle"),),
    "G44.law_c": (_band("longitudinal_repeated_crossfit", "c_ltmle"),),
    "G44.law_m": (_band("longitudinal_repeated_crossfit", "m_ltmle"),),
    "G44.law_i": (_band("longitudinal_repeated_crossfit", "i_ipsi"),),
}
