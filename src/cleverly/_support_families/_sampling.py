"""The support rows of weighted, replicate-weight, two-phase and case-control designs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Final

from .._support import SupportRow
from ._build import _WALD_T, BINARY, BOUNDED, CONTINUOUS, RatioCell, point_row

POINT_RATIOS: Final[dict[str, RatioCell]] = {
    "T-case-control.design-i": RatioCell(
        "case-control-known-prevalence", "case_control_design_i_j1_rr", kinds=("rr",)
    ),
    "T-case-control.design-ii": RatioCell(
        "case-control-known-prevalence", "case_control_design_ii_j2_rr", kinds=("rr",)
    ),
}


MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    "T-two-phase-tmle.case-cohort.declared": (
        "Accepted limit (X315-calibrated-variance): "
        "the case-cohort ATE's interval on the declared route "
        "is conservative with the variance read at the calibrated propensity: coverage "
        "0.9700, SE ratio 1.0391, with a 99% upper end of 1.0722, past the 1.07 bound",
    ),
    "T-two-phase-tmle.case-cohort.fitted": (
        "Accepted limit (X315-calibrated-variance): "
        "the case-cohort ATE's interval on the fitted routes is"
        " conservative with the variance read at the calibrated propensity: coverage "
        "0.9700 to 0.9725, SE ratio 1.0380 to 1.0394, with 99% upper ends to 1.0715, past"
        " the 1.07 bound",
    ),
    "T-case-control.design-i": (
        "Accepted limit (X315-calibrated-variance): "
        "design I's interval is conservative for the mean under no "
        "treatment and the risk ratio, with the variance read at the calibrated propensity: "
        "coverage 0.9569 to 0.9614, SE ratio 1.0436 to 1.0647, with 99% upper ends to 1.0975, "
        "past the 1.07 bound",
    ),
}


STUDIED_POLICY_MAPS: Final[Mapping[str, frozenset[str]]] = {
    **dict.fromkeys(
        ("T-two-phase-tmle.shift.declared", "T-two-phase-tmle.shift.fitted"), frozenset({"shift"})
    ),
}


CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "T-case-control.design-ii": (1.0, 6.66),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "T-case-control.design-ii": 2000,
}


def _known_sample_weights_point_rows() -> tuple[SupportRow, ...]:
    """A declared mechanism read in the weighted sample on point TMLE (Fix-16): ``T56``.

    ``mechanism_law="sample"`` estimates the tilted mechanism from the declaration and a
    weighted classification, so the fit keys with the ``tilted_mechanism`` qualifier and no
    ``known_mechanism``: the row covers that route only, never an ordinary weighted fit.
    The row was added because every declared verdict of
    ``known-mechanism-sample-weights`` passed: 3 of 3 primary tests and the 26 gated property
    cells, with no failed fit (``tests/canonical/known_sample_weights``).
    """
    return (
        point_row(
            "T56",
            ["known-mechanism-sample-weights"],
            families=("P1",),
            weighting="fixed",
            splitting=("stacked",),
            qualifiers=["tilted_mechanism"],
            cells=[
                "interval_calibration/sw_n1000__correctly_specified",
                "interval_calibration/sw_n4000__correctly_specified",
                "interval_calibration/sw_n16000__correctly_specified",
                "sample_misspecified/sw_n4000",
                "tilt_misspecified/sw_n4000",
            ],
            limits=[
                "One binary law with a declared randomization by W2 and a weight that reads the "
                "arm and W1, five-fold cross-fitting, a correct logistic outcome regression and "
                "a correct main-terms tilt classifier. The calibration cells read SE ratio 0.993 "
                "to 1.000 and coverage 0.946 to 0.951 over 4,000 draws at n = 1,000, 4,000 and "
                "16,000. With the outcome regression or the tilt classifier wrong the estimate "
                "stays unbiased, but the interval needs both right (SE ratio 1.026 and 0.931). "
                "A flexible learner, a weight that reads the outcome, more than two arms, "
                "missing data and clusters rest on the exact-law tests alone. No comparator.",
            ],
        ),
    )


#: The (L) and (R) cells of ``replicate-weight-tmle`` (X2 S1) by splitting and type, as the
#: property family ``replicate_variance`` names them. The bootstrap at 15 strata (A15, B15)
#: passed too, but its design df is below :data:`REPLICATE_DF_FLOOR`, so the fit reads
#: ``replicate_below_floor`` and no row covers it.
_REPLICATE_CELLS: Final[Mapping[tuple[str, str, str], tuple[str, ...]]] = {
    ("linearized", "in_sample", "BRR"): ("A15", "A31", "A63"),
    ("linearized", "in_sample", "Fay"): ("A15", "A31", "A63"),
    ("linearized", "in_sample", "JKn"): ("A15", "A31", "A63"),
    ("linearized", "in_sample", "bootstrap"): ("A31", "A63"),
    ("linearized", "stacked", "BRR"): ("B15", "B31", "B63"),
    ("linearized", "stacked", "Fay"): ("B15", "B31", "B63"),
    ("linearized", "stacked", "JKn"): ("B15", "B31", "B63", "S3"),
    ("linearized", "stacked", "bootstrap"): ("B31", "B63", "S3", "U"),
    ("linearized", "stacked", "JK1"): ("U",),
    ("refit", "in_sample", "BRR"): ("A15", "A31", "A63", "A31m"),
    ("refit", "in_sample", "Fay"): ("A15", "A31", "A63", "A31m"),
    ("refit", "in_sample", "JKn"): ("A15", "A31", "A63", "A31m"),
}


#: The limit of every ``T59`` row.
_REPLICATE_LIMIT = (
    "One two-stage survey law (a continuous outcome, a binary treatment, PSUs of 20 rows, "
    "two PSUs per stratum at 15, 31 and 63 strata, three per stratum at 10, and one "
    "unstratified layout of 31 PSUs), the arm means and the ATE, with the outcome regression "
    "fitted per arm. Every gated cell passed: the SE ratio's 99% interval lies inside "
    "[0.93, 1.07] and the all-draw coverage's lower end above 0.90 at t on the design df, "
    "over 5,600 to 12,000 draws a cell. The in-sample cells used correctly specified GLMs, "
    "and the refit cells also an outcome regression that omits a confounder (A31m). Design "
    "df below REPLICATE_DF_FLOOR (15), including the bootstrap at 15 strata, reads "
    "replicate_below_floor and stays experimental. Binary outcomes, missing data, other "
    "estimands and a cross-fitted refit rest on the exact-law tests alone. Every row has fixed "
    "weights; a fit with weights_estimated=True reads experimental. No comparator: the R "
    "survey 4.5 comparison of the variance arithmetic is pending."
)


#: The extra limit of the in-sample ``T59`` JKn rows: their cells have two PSUs per stratum.
_REPLICATE_JKN_IN_SAMPLE_LIMIT = (
    "In sample, JKn was measured only at two PSUs per stratum (A15, A31, A63, A31m), where it "
    "rescales the half-sample arithmetic; JKn with three or more PSUs per stratum was measured "
    "cross-fitted only (S3)."
)


# No ``T59`` row covers estimated weights (``weights_estimated=True``), which read
# experimental through the nearest row's differing ``weighting`` axis. The study measured one
# estimated weighting, post-stratification with every BRR replicate recalibrated (cell P), and
# its control without recalibration read a paired SE ratio of 1.61. The support key records
# only the flag, not which weighting made the weights or whether each replicate repeated it.
# Rao (1994), Section 3, recomputes post-stratification and GREG calibration weights in every
# replicate, and Judkins (1990), p. 224, asks that every stage of weighting be repeated in each
# replicate. Neither gives a result for raking or for nonresponse-model weights, so a row keyed
# on the flag would claim more than the sources and the study support.


def _replicate_point_rows() -> tuple[SupportRow, ...]:
    """Replicate-weight variances of point TMLE (X2 S1): ``T59``.

    The rows key the configuration only: the splitting (``in_sample`` or ``stacked``), the
    route (``replicate_variance``), the replicate type and the weighting. No row names a
    learner class (X129). An in-sample (L) fit whose nuisances are not Donsker, and an (R) fit
    whose nuisances are not all parametric, meet the package's own conditions and read
    experimental there. The rows were added because every declared verdict of
    ``replicate-weight-tmle`` passed: 3 of 3 primary tests and the 56 property rows of family
    ``replicate_variance``, with no failed fit (``tests/canonical/replicate_weight_tmle``).
    """
    rows: list[SupportRow] = []
    for (route, splitting, kind), cells in _REPLICATE_CELLS.items():
        rows.append(
            point_row(
                f"T59.{route}_{splitting}_{kind.lower()}",
                ["replicate-weight-tmle"],
                families=("P1",),
                outcome=CONTINUOUS if splitting == "in_sample" else BOUNDED,
                weighting="fixed",
                splitting=(splitting,),
                dependence="replicate",
                options={
                    "outcome_by_arm": True,
                    "replicate_type": kind,
                    "replicate_variance": route,
                },
                kinds=_WALD_T,
                cells=[f"replicate_variance/{cell}__{route}_{kind.lower()}" for cell in cells],
                limits=[_REPLICATE_LIMIT]
                + (
                    [_REPLICATE_JKN_IN_SAMPLE_LIMIT]
                    if (splitting, kind) == ("in_sample", "JKn")
                    else []
                ),
            )
        )
    return tuple(rows)


#: What each ``T-two-phase-tmle`` row states beyond its key: the family's law (study
#: ``two-phase-tmle``, X7 S1).
_TWO_PHASE_FAMILY_LIMITS: Final[Mapping[str, str]] = {
    "shift": (
        "Measured at a cohort of n = 4,000 on one law (Hejazi et al. 2021's covariates, normal "
        "dose and logistic outcome; cases oversampled, phase-two share 0.30, smallest sampling "
        "probability about 0.04) for the mean under an additive shift of +0.5, with a logistic "
        "outcome model correct for the law, the known dose density on 320 bins, and a "
        "phase-one regression that is a degree-2 least-squares pipeline "
        "(make_pipeline(PolynomialFeatures(2), LinearRegression())). A learned dose density is "
        "not covered."
    ),
    "case_cohort": (
        "Measured at a cohort of n = 4,000 on one case-cohort law (prevalence 0.15, every case "
        "sampled, controls sampled at a mean rate of 0.25 on a phase-one covariate, a "
        "confounder recorded on phase two only) for the ATE, with logistic outcome and "
        "treatment models correct for the law, and a phase-one regression that is a degree-2 "
        "least-squares pipeline (make_pipeline(PolynomialFeatures(2), LinearRegression()))."
    ),
}


#: What each ``T-two-phase-tmle`` row states of its sampling route.
_TWO_PHASE_ROUTE_LIMITS: Final[Mapping[str, str]] = {
    "declared": "The sampling probability is declared (sampling_probability=).",
    "fitted": (
        "The sampling probability is fitted. The study measured two sampling learners on the "
        "phase-one variables and the outcome: an unpenalized LogisticRegression, correct for "
        "the design, and a regularized HistGradientBoostingClassifier (max_depth 2, learning "
        "rate 0.05, 200 iterations, l2 1.0). The booster arm exercises the estimator with an "
        "adaptive learner and certifies no learner class or settings. The interval assumes a "
        "sampling fit that meets the rate condition, which the analyst checks for the learner "
        "chosen."
    ),
}


#: The augmented arms of ``two-phase-tmle`` that measured each sampling route.
_TWO_PHASE_ROUTE_ARMS: Final[Mapping[str, tuple[str, ...]]] = {
    "declared": ("declared",),
    "fitted": ("parametric", "booster"),
}


def _two_phase_rows() -> tuple[SupportRow, ...]:
    """The augmented two-phase TMLE (``T-two-phase-tmle``, study ``two-phase-tmle``, X7 S1).

    One row per family and sampling route, keyed on the two-phase weighting, a binary outcome,
    in-sample fitting and ``sampling`` (``"declared"`` or ``"fitted"``); on the shift family the
    density route with the known density, on the case-cohort family a binary treatment. No row
    names a learner class (X129). ``tests/unit/test_two_phase_tmle_design.py`` checks these rows
    against the study's declared ``support_rows``.
    """
    keys: dict[str, dict[str, Any]] = {
        "shift": {
            "families": ("P7",),
            "treatment": ("continuous",),
            "options": {"ratio": "density", "density_learner_family": "known"},
        },
        "case_cohort": {"families": ("P1",), "treatment": ("binary",)},
    }
    rows = []
    for family in ("shift", "case_cohort"):
        for route, arms in _TWO_PHASE_ROUTE_ARMS.items():
            key = keys[family]
            rows.append(
                point_row(
                    f"T-two-phase-tmle.{family.replace('_', '-')}.{route}",
                    ["two-phase-tmle"],
                    outcome=BINARY,
                    weighting="two_phase",
                    cells=[f"augmented_{arm}_{family}" for arm in arms],
                    limits=[_TWO_PHASE_FAMILY_LIMITS[family], _TWO_PHASE_ROUTE_LIMITS[route]],
                    **{**key, "options": {**key.get("options", {}), "sampling": route}},
                )
            )
    return tuple(rows)


#: The limit of both ``T-case-control`` rows (study ``case-control-known-prevalence``, X7 S2).
_CASE_CONTROL_LIMITS: Final[str] = (
    "Measured on one logistic population (prevalence 0.10, a binary treatment, two "
    "covariates, a three-level band of one of them as the matching variable) at 2,000 cases, "
    "for the arm means, the ATE and the risk ratio, with logistic outcome and treatment "
    "models on the covariates and the band's indicators, and a prevalence declared exactly "
    "(prevalence_se = 0). Design I at one and three controls per case, design II at two "
    "controls matched per case. An estimated prevalence (prevalence_se > 0) is not measured "
    "here."
)


def _case_control_rows() -> tuple[SupportRow, ...]:
    """The case-control TMLE at a known prevalence (``T-case-control``, X7 S2).

    Design I (independent rows) and design II (matched sets, clustered), each keyed on the
    case-control weighting with a binary outcome and treatment and on a prevalence declared
    exactly (``prevalence="declared"``): a fit with ``prevalence_se`` above 0 reads experimental.
    ``tests/unit/test_case_control_known_prevalence_design.py`` checks these rows against the
    study's declared ``support_rows``.
    """
    targets = ("ey1", "ey0", "ate", "rr")

    def row(kind: str, dependence: str, designs: tuple[str, ...]) -> SupportRow:
        base = point_row(
            f"T-case-control.design-{kind.lower()}",
            ["case-control-known-prevalence"],
            families=("P1", "P2"),
            outcome=BINARY,
            treatment=("binary",),
            weighting="case_control",
            dependence=dependence,
            options={"prevalence": "declared"},
            cells=[f"case_control_{design}_{t}" for design in designs for t in targets],
            limits=[_CASE_CONTROL_LIMITS],
        )
        return replace(base, wald_estimands=frozenset(targets))

    return (
        row("I", "iid", ("design_i_j1", "design_i_j3")),
        row("II", "clustered", ("design_ii_j2",)),
    )
