"""The support rows ``T49`` and ``T50`` of the effect-curve projections."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any, Final

from .._support import BandOption, Kind, SupportRow
from ._build import _POINT, _WALD, CONTINUOUS, _band, _ctmle, point_row

CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "T49.clustered": (1.0, 1.0),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "T49.clustered": 800,
}


def _projection_rows() -> tuple[SupportRow, ...]:
    """The projection rows of ``conditional-projection`` (P1 part (a)): ``T49`` and ``T50``.

    A ``ConditionalContrast`` with a fixed basis keys family ``P13`` (the CATE projection) or
    ``P14`` (the log-CRR projection) on the effect-modification axis.  The rows were added
    because every declared verdict passed: the primary tests (bias leg, coverage floor, SE
    sanity), every ``interval_calibration`` positive and both row-level SE controls, every
    ``bias`` positive and control, and the heterogeneity test's ``type_i_error`` and ``power``
    cells.  Each row is the key of one calibration group of the study, so a composition no
    group measured, such as weights with clusters, matches no row.  The numbers are the
    committed results (``tests/canonical/conditional_projection``).
    """
    common = [
        "The study measures the pointwise Wald intervals of the coefficients of the projection "
        "on Linear(['W1', 'W3']), with continuous modifiers on [-1, 1], binary outcomes, "
        "default targeting, stacked cross-fitting and one outcome regression per arm "
        "(outcome_by_arm=True; the pooled outcome regression has rows of its own, study "
        "projection-evidence). "
        "The basis, the modifiers, the law and n are not in the key, so another basis "
        "(Indicators, Cosine, BSpline, Additive, Tensor), another law or another n reads "
        "supported and rests on the theory alone.",
        "The interval covers the coefficients of the least-squares projection of the CATE on "
        "the basis over the sample's modifier distribution, not the CATE where it lies outside "
        "the span of the basis.",
        "Every calibration group fits consistent learners: a spline GLM per arm for the outcome "
        "and logistic GLMs for the treatment and observation mechanisms, and the ensemble for "
        "the weighted group. The bias ladder (both nuisances off by 5 n^(-1/3)) and two laws "
        "with a declared wrong outcome regression measure bias, not coverage; a misspecified "
        "treatment model is not measured.",
        "The held-out curve checks of curve.diagnostics are not measured and stay "
        "experimental. The simultaneous band of effect_curve(grid=) is measured on T49, T50, "
        "T49.clustered and T49.repeats and reads experimental on every other row. The plug-in "
        "learner (method='ep'), model=None and missing treatment values with cross-fitting "
        "refuse. "
        "Missing treatment values in sample, strata=, repeats and the in-sample bootstrap "
        "have their own rows (study projection-compositions); the cross-fitted bootstrap "
        "reads experimental. DR-TMLE and the per-arm C-TMLE have rows of their own (study "
        "projection-methods). No comparator: no maintained package fits a projection TMLE of "
        "the CATE on a declared basis.",
        "The projection of a controlled direct effect (ControlledDirectEffect with a "
        "ConditionalContrast contrast) carries the intermediate on the missing-data axis. "
        "Rows T49.intermediate and T50.intermediate (study projection-evidence) cover it "
        "stacked and cross-fitted with one outcome regression per arm and complete outcomes; "
        "every other composition reads experimental, among them a declared treatment law, "
        "randomized=True and fold-wise targeting (targeting_scheme='fold'), each exact on a "
        "discrete law. Beside an intermediate, the plug-in learner, strata=, the held-out "
        "curve checks, the score assessment and the targeting curve refuse, and so do missing "
        "outcomes with cross-fitting and missing treatment values (F33).",
    ]
    cells = {
        "": ["obs_1k", "obs_4k", "slow_1k", "slow_4k", "slow_16k", "noweight_dr_4k"],
        # The null_2k and power_4k groups feed only the heterogeneity test cells.
        "known": [
            "trial_2k",
            "type_i_error/heterogeneity__sharp_null",
            "power/heterogeneity__slope_0.10",
            "thin_projection_calibration/rows_binary__V__corrected",
        ],
        "arms3": ["multi_4k"],
        "weighted": ["weighted_sl_2k"],
        "clustered": ["clustered_4k"],
        "missing": ["obs_missing_4k", "missing_dr_4k"],
    }
    variants: dict[str, dict[str, Any]] = {
        "": {},
        "known": {"qualifiers": ("known_mechanism",), "kinds": _WALD | {"wald_t"}},
        "arms3": {"treatment": ("arms3",)},
        "weighted": {"weighting": "fixed"},
        "clustered": {"dependence": "clustered"},
        "missing": {"missing": ("outcome",)},
    }
    variant_limits = {
        "": [],
        "known": [
            "The trial groups declare P(A = 1) = 0.5 through treatment_probabilities=.",
            "A coefficient that fewer than 40 rows decide reads a Student t. The study "
            "projection-thin-cells measures one at five folds on a feature that is 1 on 30 of "
            "2,000 rows, with P(A = 1) = 0.4, where a median of 26 rows decide it. Its interval "
            "covered 0.951, and 0.961 where 24 or more rows decide it, over the fits that return "
            "an interval. Those counts ran from 24 to about 28, so counts of 30 to 40 rest on "
            "the theory. Below 24 it covered 0.79 and reads experimental. A contrast or a curve "
            "point that reads this t rests on the same cell, and curve points were measured on a "
            "continuous outcome only. The other rows of T49 and T50 have no such measurement, so "
            "there an estimate that reads this t reads experimental.",
        ],
        "arms3": ["The study measures three arms and the contrast of arm 2 with arm 0."],
        "weighted": [
            "The study measures one weight, 0.25 + 1.75 expit(6 W3), which moves the intercept "
            "by about half an SD, with the ensemble learner and five outer folds."
        ],
        "clustered": [
            "The study measures 800 equal clusters of 5 rows with W1 and the treatment at "
            "cluster level; the row-level SE reads ratios of 0.78 against it."
        ],
        "missing": [
            "The study measures outcomes missing at random with an observation probability in "
            "[0.60, 0.93]."
        ],
    }
    rows = []
    for family, row_id, scale_cells in (
        ("P13", "T49", None),
        ("P14", "T50", {"": ["crr_1k", "crr_4k"], "missing": ["obs_missing_crr_4k"]}),
    ):
        for suffix, settings in variants.items():
            measured = cells[suffix] if scale_cells is None else scale_cells.get(suffix)
            if not measured:
                continue
            rows.append(
                point_row(
                    row_id if not suffix else f"{row_id}.{suffix}",
                    [
                        "conditional-projection",
                        *(["projection-thin-cells"] if suffix == "known" else []),
                    ],
                    families=(family,),
                    splitting=("stacked",),
                    options={"outcome_by_arm": True},
                    cells=measured,
                    # Roadmap: P1.
                    limits=[*common, *variant_limits[suffix]],
                    **settings,
                )
            )
    return tuple(rows)


def _projection_composition_rows() -> tuple[SupportRow, ...]:
    """The composition rows of ``projection-compositions`` (P1 part (a)): ``T49`` and ``T50``.

    Each row is the key of one calibration group of the study: the in-sample fit with its Wald
    and full-refit bootstrap intervals, a missing treatment fitted in sample through the
    composite indicator (with and without missing outcomes), baseline strata, and
    ``repeats=3``.  The rows were added because every declared verdict passed, with no failed
    fit: every ``interval_calibration`` positive and both SE controls, every ``bias`` positive
    and control, and the heterogeneity test's ``type_i_error`` and ``power`` cells under
    ``repeats=3``.  The cross-fitted bootstrap (``boot_stacked_2k``) published its readings
    without a verdict, so the stacked rows license the Wald interval only and a cross-fitted
    bootstrap reads experimental.  The numbers are the committed results
    (``tests/canonical/projection_compositions``).
    """
    common = [
        "The study measures the pointwise intervals of the coefficients of the projection on "
        "Linear(['W1', 'W3']), or Linear(['W1']) on the missing-treatment and strata laws, "
        "with continuous modifiers on [-1, 1], binary outcomes, default targeting and one "
        "outcome regression per arm (outcome_by_arm=True). The basis, the modifiers, the law "
        "and n are not in the key, so another basis, law or n reads supported and rests on "
        "the theory alone.",
        "The interval covers the coefficients of the least-squares projection of the CATE on "
        "the basis over the sample's modifier distribution, not the CATE where it lies outside "
        "the span of the basis.",
        "Every calibration group fits learners consistent for its law. The in-sample composite "
        "and the in-sample log ratio read SE ratios up to 2.4% below 1 at n = 2,000 and 4,000 "
        "(lowest 0.9765, upper end 0.9895, on the composite intercept with missing outcomes); "
        "a diagnosis on fresh draws found the shortfall closes with n, to 0.993 at n = 16,000, "
        "and that the shipped composite ATE shares it. Smaller n reads a larger shortfall.",
        "The cross-fitted bootstrap reads experimental: on boot_stacked_2k it covers 0.927 to "
        "0.952 with SE ratios of 0.965 to 1.014, published without a verdict. The plug-in "
        "learner (method='ep') refuses a missing treatment and strata=. No comparator: no "
        "maintained package fits a projection TMLE of the CATE with these compositions.",
    ]
    boot: frozenset[Kind] = frozenset({"point", "wald", "bootstrap"})
    variants: dict[str, dict[str, Any]] = {
        "in_sample": {"splitting": ("in_sample",), "kinds": boot},
        "in_sample.missing_treatment": {"splitting": ("in_sample",), "missing": ("treatment",)},
        "in_sample.missing_both": {
            "splitting": ("in_sample",),
            "missing": ("outcome", "treatment"),
        },
        "strata": {"splitting": ("stacked",), "qualifiers": ("strata",)},
        "repeats": {"splitting": ("stacked", "repeated")},
    }
    variant_limits = {
        "in_sample": [
            "The study measures the in-sample Wald interval and the full-refit percentile "
            "bootstrap with 200 replicates; a bootstrap interval shrunk by 0.70 about its median "
            "reads SE ratios near 0.70 (cell insample_2k, shrunken_se_control)."
        ],
        "in_sample.missing_treatment": [
            "The study measures a treatment recorded at random given the treatment and "
            "covariates, P = expit(1 + 2 W3 - 0.5 A), fitted in sample through the composite "
            "indicator. With cross-fitting a missing treatment refuses. A wrong outcome "
            "regression was measured for bias only."
        ],
        "in_sample.missing_both": [
            "The study measures a missing treatment and a missing outcome together, in sample, "
            "through the composite indicator."
        ],
        "strata": [
            "The study measures one binary stratum with probability 0.4, with the stratum "
            "coefficients reported beside the marginal ones."
        ],
        "repeats": [
            "The study measures repeats=3 with the median rule at GLM nuisances, where the split "
            "displacement is under 1% of the SE, and an SE divided by sqrt(3) reads ratios near "
            "0.58 (cell rep3_obs_4k, independent_splits_control). The heterogeneity test under "
            "repeats=3 was measured on a known-mechanism law (cells rep3_null_2k, rep3_power_4k)."
        ],
    }
    cells = {
        "P13": {
            "in_sample": ["insample_2k"],
            "in_sample.missing_treatment": ["mtreat_4k"],
            "in_sample.missing_both": ["mtreat_both_4k"],
            "strata": ["strata_4k"],
            "repeats": ["rep3_obs_4k"],
        },
        "P14": {
            "in_sample": ["insample_crr_2k"],
            "in_sample.missing_treatment": ["mtreat_crr_4k"],
            "strata": ["strata_crr_4k"],
            "repeats": ["rep3_crr_4k"],
        },
    }
    rows = []
    for family, row_id in (("P13", "T49"), ("P14", "T50")):
        for suffix, settings in variants.items():
            measured = cells[family].get(suffix)
            if not measured:
                continue
            rows.append(
                point_row(
                    f"{row_id}.{suffix}",
                    ["projection-compositions"],
                    families=(family,),
                    options={"outcome_by_arm": True},
                    cells=measured,
                    # Roadmap: P1.
                    limits=[*common, *variant_limits[suffix]],
                    **settings,
                )
            )
    return tuple(rows)


def _projection_evidence_rows() -> tuple[SupportRow, ...]:
    """The rows of ``projection-evidence`` (P1 PR 2): the CDE and pooled ``T49`` and ``T50`` keys.

    ``T49.intermediate`` and ``T50.intermediate`` are the key of the controlled-direct-effect
    projection, ``ControlledDirectEffect(intermediate=z, contrast=ConditionalContrast(...))``,
    fitted stacked and cross-fitted with one outcome regression per arm and complete outcomes:
    the intermediate sits on the missing-data axis.  ``T49.pooled`` and ``T50.pooled`` are the
    stacked projection with one pooled outcome regression (``outcome_by_arm=False``, the
    default).  The rows were added because every declared verdict passed, with no failed fit:
    every ``interval_calibration`` positive and the shrunken-SE control, the CDE ``bias``
    positives under a declared wrong outcome regression and their five controls, and both
    primary tests.  The rows license the Wald interval only: the bands of ``cde_4k`` and
    ``pooled_4k`` were published under the diagnostic role.  The numbers are the committed
    results (``tests/canonical/projection_evidence``).
    """
    cde_limits = [
        "The study measures the pointwise Wald intervals of the coefficients of the projection "
        "of the controlled direct effect E[Y(t, z) - Y(r, z) | V] on Linear(['W1']), at z = 0 "
        "and z = 1 of a binary intermediate, with a continuous modifier on [-1, 1], binary "
        "outcomes, default targeting, stacked cross-fitting with five folds and one outcome "
        "regression per arm. The basis, the modifiers, the law and n are not in the key, so "
        "another basis, law or n reads supported and rests on the theory alone.",
        "The interval covers the coefficients of the least-squares projection of the "
        "controlled direct effect with Z held at z on the basis over the sample's modifier "
        "distribution, not the effect where it lies outside the span of the basis.",
        "The calibration groups fit a spline GLM per arm with the raw intermediate and "
        "logistic treatment and intermediate models. A declared wrong outcome regression with "
        "the true mechanisms was measured for bias only (cells cde_dr_4k_*); a misspecified "
        "intermediate or treatment model is not measured.",
        "Every other composition with an intermediate reads experimental: in sample, a pooled "
        "outcome regression, weights, clusters, repeats, the bootstrap, a declared treatment "
        "law, randomized=True and fold-wise targeting (targeting_scheme='fold'), each exact on "
        "a discrete law. The plug-in learner, strata=, the held-out curve checks, the score "
        "assessment and the targeting curve refuse, and so do missing outcomes with "
        "cross-fitting and missing treatment values (F33). The simultaneous band reads "
        "experimental. No comparator: no maintained package fits a projection TMLE of a "
        "controlled direct effect.",
    ]
    pooled_limits = [
        "The study measures the pointwise Wald intervals of the coefficients of the projection "
        "on Linear(['W1', 'W3']) with one pooled outcome regression, a spline GLM in W with A "
        "and A x spline(W), with continuous modifiers on [-1, 1], binary outcomes, default "
        "targeting and stacked cross-fitting. The basis, the modifiers, the law, the pooled "
        "learner and n are not in the key, so another basis, law, learner or n reads supported "
        "and rests on the theory alone.",
        "The interval covers the coefficients of the least-squares projection of the CATE on "
        "the basis over the sample's modifier distribution, not the CATE where it lies outside "
        "the span of the basis.",
        "The pooled regression with weights, clusters, missing outcomes, three arms, strata=, "
        "repeats, in sample or with the bootstrap matches no row and reads experimental, and "
        "so does its simultaneous band. No comparator: no maintained package fits a projection "
        "TMLE of the CATE on a declared basis.",
    ]
    rows = []
    for family, row_id, scale in (("P13", "T49", ""), ("P14", "T50", "_crr")):
        rows.append(
            point_row(
                f"{row_id}.intermediate",
                ["projection-evidence"],
                families=(family,),
                missing=("intermediate",),
                splitting=("stacked",),
                options={"outcome_by_arm": True},
                cells=[f"cde{scale}_4k", *(["cde_dr_4k"] if not scale else [])],
                # Roadmap: P1.
                limits=cde_limits,
            )
        )
        rows.append(
            point_row(
                f"{row_id}.pooled",
                ["projection-evidence"],
                families=(family,),
                splitting=("stacked",),
                cells=[f"pooled{scale}_4k"],
                # Roadmap: P1.
                limits=pooled_limits,
            )
        )
    return tuple(rows)


def _projection_method_rows() -> tuple[SupportRow, ...]:
    """The rows of ``projection-methods`` (P1 PR 3): the DR-TMLE and per-arm C-TMLE ``T49`` keys.

    ``T49.drtmle.known`` is the in-sample DR-TMLE projection with ``guard=("Q", "g")`` and a
    declared mechanism, whose interval the fit reports; ``T49.drtmle`` is the same fit with an
    estimated mechanism, whose interval the fit withholds (``reduced_regression_plugin``), so it
    licenses the point only; ``T49.ctmle_oat`` is the in-sample per-arm outcome-adaptive C-TMLE
    projection, points only (``generated_design_plugin``).  ``T49.drtmle.known.continuous`` is the
    declared fit with a continuous outcome.  The rows stand because every declared verdict of the
    third declared run passed, with no failed fit: the ``interval_calibration`` positives of
    ``dr_known_4k`` and ``dr_known_three_4k`` with their shrunken-SE and inflated-SE controls, every
    ``bias`` positive and the wrong-outcome witness, the one-wrong cells of ``dr_glm_4k`` and
    the slow ladder, and the primary test.  The ``dr_glm_4k`` and ``dr_slow`` cells measure the
    withheld plug-in interval and the bias under a slow mechanism, so they license no row.  The
    numbers are the committed results (``tests/canonical/projection_methods``).
    """
    basis = (
        "The basis, the law and n are not in the key, so another basis, law or n reads "
        "supported and rests on the theory alone."
    )
    known_limits = [
        "The study measures the projection on Linear(['W1']) with a binary outcome, declared "
        "probabilities, a wrong logistic outcome regression and cubic reduced regressions, in "
        "sample, at 4,000 rows. The guards ('Q',) and ('Q', 'g') give the same fit. "
        f"{basis}",
        "The declared probabilities must be correct for the target population. The outcome "
        "and reduced regressions may converge to imperfect limits. They must converge in "
        "mean square, including the weighted scores after cluster summation, with cross-fitting "
        "and stability under the shared update or a Donsker class such as fixed low-degree "
        "polynomials of the index.",
        "The study has no site or group missing an arm. Coverage can be too low there. "
        "Cross-fitting, repeats, bootstrap, weights, clusters, spline reductions and a pair "
        "from several arms are outside this row. The correction can widen the interval. "
        "With an estimated mechanism T49.drtmle covers the point alone.",
    ]
    known_continuous_limits = [
        "The study measures the projection on Linear(['V', 'W']) with a continuous outcome, "
        "declared probabilities, a wrong linear outcome regression and cubic reduced "
        "regressions, in sample, at 4,000 rows. Coverage of the three coefficients was 0.948 to "
        "0.951 (0.940 to 0.946 with the normal quantile on every draw), and one SE read about 4 "
        "percent small. A coefficient whose effective count of deciding rows rounds to less than "
        "40 reads a Student t, which this row does not cover, and below three its interval is "
        "withheld. The guards ('Q',) and ('Q', 'g') give "
        f"the same fit. {basis}",
        *known_limits[1:],
    ]
    estimated_limits = [
        "The study measures the bias of the point estimate of the projection on "
        "Linear(['W1']) fitted by DRTMLE with guard=('Q', 'g'), the univariate reduction and "
        "cubic reduced regressions, in sample, with correctly specified logistic outcome and "
        f"treatment models. {basis}",
        "The interval is withheld (reduced_regression_plugin), so the row covers the point "
        "only. Under a wrong outcome regression the point is consistent only when the "
        "mechanism is; under a slow mechanism the study measured a bias that grows with n "
        "(ladder dr_slow).",
        "Another guard, cross-fitting, repeats, bootstrap, weights, clusters and a pair "
        "from several arms read experimental. A guarded projection requires the difference "
        "scale, complete outcomes, univariate reduction and no baseline strata.",
    ]
    ctmle_limits = [
        "The study measures the bias of the point estimate of the projection on "
        "Linear(['W1']) fitted by the per-arm outcome-adaptive C-TMLE (strategy='oat', "
        "oat_design='per_arm') in sample, with a correctly specified logistic outcome "
        f"regression and a logistic per-arm design. {basis}",
        "The interval is withheld (generated_design_plugin): condition (v) of Benkeser, Cai and "
        "van der Laan (2020) fails for an estimated outcome regression, and the projection's "
        "covariate reads phi(V), so the fluctuated regression is not a function of the outcome "
        "prediction alone. A correct treatment model alone does not make the point consistent.",
        "The log ratio and every other composition read experimental; strata=, missing "
        "outcomes and missing treatments refuse. No comparator: no maintained package fits a "
        "C-TMLE projection.",
    ]
    return (
        point_row(
            "T49.drtmle.known",
            ["projection-methods"],
            families=("P13",),
            engine=("drtmle",),
            qualifiers=("known_mechanism",),
            options={"guard": ("Q",)},
            cells=["dr_known_4k"],
            # Roadmap: P1.
            limits=known_limits,
        ),
        point_row(
            "T49.drtmle.known.continuous",
            ["projection-methods"],
            families=("P13",),
            engine=("drtmle",),
            outcome=CONTINUOUS,
            qualifiers=("known_mechanism",),
            options={"guard": ("Q",)},
            cells=["dr_known_three_4k"],
            # Roadmap: P1.
            limits=known_continuous_limits,
        ),
        point_row(
            "T49.drtmle",
            ["projection-methods"],
            families=("P13",),
            engine=("drtmle",),
            kinds=_POINT,
            cells=["dr_both_4k"],
            # Roadmap: P1.
            limits=estimated_limits,
        ),
        point_row(
            "T49.ctmle_oat",
            ["projection-methods"],
            families=("P13",),
            engine=_ctmle("oat", "per_arm"),
            kinds=_POINT,
            cells=["ctmle_points_4k"],
            # Roadmap: P1.
            limits=ctmle_limits,
        ),
    )


#: The band of a projection curve that ``projection-evidence`` measured: the shipped Rademacher
#: multipliers on the identity scale with the normal reference (P1 PR 2, plan 3.3).
PROJECTION_BAND_OPTION: Final[BandOption] = ("rademacher", "identity", "normal")


#: The multiplier draws each ``projection-evidence`` band cell measured.
PROJECTION_BAND_DRAWS: Final[int] = 1_000


PROJECTION_BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    "T49": (_band("projection_evidence", "band_obs_4k"),),
    "T50": (_band("projection_evidence", "band_crr_4k"),),
    "T49.clustered": (_band("projection_evidence", "band_clustered_4k"),),
    "T49.repeats": (_band("projection_evidence", "band_rep3_4k"),),
}


def _with_projection_band(rows: Iterable[SupportRow]) -> tuple[SupportRow, ...]:
    """Give each row of :data:`PROJECTION_BAND_CELLS` the projection band and its evidence."""
    out = []
    for row in rows:
        cells = PROJECTION_BAND_CELLS.get(row.id)
        if cells:
            settings = [
                cell.rsplit("/", 1)[1].removesuffix("__simultaneous_band") for cell in cells
            ]
            row = replace(
                row,
                kinds=row.kinds | {"band"},
                evidence=tuple(dict.fromkeys((*row.evidence, "projection-evidence"))),
                cells=tuple(dict.fromkeys((*row.cells, *settings))),
                band_options=(PROJECTION_BAND_OPTION,),
                limits=(
                    *row.limits,
                    "The simultaneous band of effect_curve(grid=) was measured with Rademacher "
                    "multipliers, 1,000 draws, the identity scale and the normal reference, over "
                    "a nine-point grid of (W1, W3) (study projection-evidence, cell "
                    f"{settings[0]}__simultaneous_band); another multiplier, scale, reference or "
                    "fewer draws reads experimental.",
                ),
            )
        out.append(row)
    return tuple(out)
