"""The support rows ``C`` of C-TMLE."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Final

from .._support import SupportRow
from ._build import _POINT, _WALD, BOUNDED, RatioCell, _band, _ctmle, point_row

POINT_RATIOS: Final[dict[str, RatioCell]] = {
    "C11.binary": RatioCell("ctmle-oat-per-arm-parametric", "binary_active", "collaborative_tmle"),
    "C11.stacked": RatioCell(
        "ctmle-oat-per-arm-parametric-crossfit",
        "crossfit_1500__log_rr__corrected",
        "collaborative_tmle",
        stacked=True,
        folds=5,
    ),
    "C11.k_arms": RatioCell(
        "ctmle-oat-per-arm-parametric-extensions",
        "three_arm__log_rr_0_vs_1__corrected",
        "collaborative_tmle",
        arms=3,
        reference=1,
    ),
    "C11.weighted": RatioCell(
        "ctmle-oat-per-arm-parametric-extensions",
        "weighted__log_rr__corrected",
        "collaborative_tmle",
    ),
}


#: The limit of ``C01.greedy`` and ``C12.greedy``: the greedy point estimate on a law where
#: both selected nuisances are wrong (study ``option-patience``, Fix-8 plan 2.3).
GREEDY_LATE_CONFOUNDER_LIMIT: Final[str] = (
    "On a law where the outcome regression omits a confounder and the selected treatment model "
    "is misspecified given the selected set, the greedy point estimate keeps a bias (study "
    "option-patience, greedy whole path on LC3: 0.42 SD at n = 2,000)."
)


def _c_rows() -> tuple[SupportRow, ...]:
    """C-TMLE (``C`` rows). Every path withholds the interval, so each row licenses the point."""
    rows: list[SupportRow] = []
    for strategy in ("greedy", "ordered", "discrete"):
        rows.append(
            point_row(
                f"C01.{strategy}",
                ["canonical-ctmle-selector"],
                families=("P1",),
                engine=_ctmle(strategy),
                kinds=_POINT,
                cells=[f"binary_{strategy}"],
                # Roadmap: F18.
                limits=[
                    "The selector plug-in interval is withheld.",
                    *([GREEDY_LATE_CONFOUNDER_LIMIT] if strategy == "greedy" else []),
                ],
            )
        )
        rows.append(
            point_row(
                f"C02.{strategy}",
                ["canonical-multi-arm-ctmle-selector"],
                families=("P1", "P2"),
                engine=_ctmle(strategy),
                treatment=("arms3",),
                kinds=_POINT,
                cells=[f"multi_arm_selector_{strategy}"],
                # Roadmap: F18.
                limits=["The selector plug-in interval is withheld."],
            )
        )
    shared = _ctmle("oat", "shared")
    per_arm = _ctmle("oat", "per_arm")
    rows += [
        point_row(
            "C03",
            ["canonical-ctmle-oat"],
            families=("P1", "P2"),
            engine=shared,
            kinds=_POINT,
            cells=["binary"],
        ),
        point_row(
            "C03.stacked",
            ["canonical-ctmle-oat"],
            families=("P1",),
            engine=shared,
            outcome=BOUNDED,
            splitting=("stacked",),
            kinds=_POINT,
            cells=["crossfit_overfitting"],
        ),
        point_row(
            "C04",
            ["canonical-multi-arm-ctmle-oat"],
            families=("P1", "P2"),
            engine=shared,
            treatment=("arms3",),
            kinds=_POINT,
            cells=["multi_arm_binary_oat"],
            # Roadmap: F19.
            limits=["The generated-design interval is withheld."],
        ),
        point_row(
            "C05.binary",
            ["ctmle-oat-per-arm"],
            families=("P1", "P2", "P4"),
            engine=per_arm,
            kinds=_POINT,
            cells=["binary_active"],
        ),
        point_row(
            "C05.three_arm",
            ["ctmle-oat-per-arm"],
            families=("P1", "P2"),
            engine=per_arm,
            treatment=("arms3",),
            kinds=_POINT,
            cells=["three_arm_active"],
        ),
        point_row(
            "C05.binary_stacked",
            ["ctmle-oat-per-arm"],
            families=("P1",),
            engine=per_arm,
            splitting=("stacked",),
            kinds=_POINT,
            cells=["interval_calibration"],
        ),
        point_row(
            "C05.three_arm_stacked",
            ["ctmle-oat-per-arm"],
            families=("P1",),
            engine=per_arm,
            treatment=("arms3",),
            splitting=("stacked",),
            kinds=_POINT,
            cells=["simultaneous_coverage"],
        ),
        point_row(
            "C05.weighted_stacked",
            ["ctmle-oat-per-arm"],
            families=("P1",),
            engine=per_arm,
            weighting="fixed",
            splitting=("stacked",),
            kinds=_POINT,
            cells=["binary_weighted__correctly_specified"],
        ),
        point_row(
            "C05.repeated",
            ["ctmle-oat-per-arm"],
            families=("P1",),
            engine=per_arm,
            splitting=("stacked", "repeated"),
            kinds=_POINT,
            cells=["binary_repeats__correctly_specified"],
        ),
        point_row(
            "C06.strata",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1",),
            engine=per_arm,
            qualifiers=["strata"],
            kinds=_POINT,
            cells=["strata"],
        ),
        point_row(
            "C06.missing_outcome",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1", "P2", "P4"),
            engine=per_arm,
            missing=("outcome",),
            kinds=_POINT,
            cells=["missing_outcome", "robustness_contract/ey_obs__natural_course_insample"],
        ),
        point_row(
            "C06.missing_outcome_stacked",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1", "P2", "P4"),
            engine=per_arm,
            missing=("outcome",),
            splitting=("stacked",),
            kinds=_POINT,
            cells=["robustness_contract/ate__missing_outcome_crossfit"],
        ),
        point_row(
            "C06.strata_missing_stacked",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1", "P4"),
            engine=per_arm,
            missing=("outcome",),
            splitting=("stacked",),
            qualifiers=["strata"],
            kinds=_POINT,
            cells=["robustness_contract/ate__strata_missing"],
        ),
        point_row(
            "C06.weighted_strata_missing_stacked",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1",),
            engine=per_arm,
            missing=("outcome",),
            weighting="fixed",
            splitting=("stacked",),
            qualifiers=["strata"],
            kinds=_POINT,
            cells=["robustness_contract/ate__weighted_strata_missing"],
        ),
        point_row(
            "C06.three_arm_missing",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1", "P2"),
            engine=per_arm,
            missing=("outcome",),
            treatment=("arms3",),
            kinds=_POINT,
            cells=["three_arm_missing"],
        ),
        point_row(
            "C06.missing_treatment",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1", "P2"),
            engine=per_arm,
            missing=("outcome", "treatment"),
            kinds=_POINT,
            cells=["missing_treatment"],
        ),
    ]
    derivative = _ctmle("derivative")
    study = "ctmle-derivative"
    rows += [
        # The R ctmle type-3 comparison covers this row's fit: binary, two-arm, complete-outcome,
        # in-sample ATE.  Its two GLM scenarios are equivalent to R.
        point_row(
            "C10.in_sample",
            [study],
            derivative_target="binary",
            limits=("Only the binary ATE and its corrected 95% pointwise interval were checked.",),
            families=("P1",),
            engine=derivative,
            options={"submodel_alpha": 0.995},
            cells=["in_sample", "binary_declared_pair", "binary_pipeline"],
        ),
        point_row(
            "C10.stacked",
            [study],
            derivative_target="binary",
            limits=("Only the binary ATE and its corrected 95% pointwise interval were checked.",),
            families=("P1",),
            engine=derivative,
            options={"submodel_alpha": 0.995},
            splitting=("stacked",),
            cells=["cross_fitted"],
        ),
        point_row(
            "C10.multi_arm",
            [study],
            derivative_target="multi_arm",
            limits=(
                "Only the difference between the second and first encoded arms "
                "(1 vs 0 in the study) and its corrected 95% pointwise interval were checked.",
            ),
            families=("P1", "P2"),
            engine=derivative,
            options={"submodel_alpha": 0.995},
            treatment=("arms3",),
            cells=["multi_arm"],
        ),
        point_row(
            "C10.missing_outcome",
            [study],
            derivative_target="binary",
            limits=("Only the binary ATE and its corrected 95% pointwise interval were checked.",),
            families=("P1",),
            engine=derivative,
            options={"submodel_alpha": 0.995},
            missing=("outcome",),
            cells=["missing_outcome"],
        ),
        point_row(
            "C10.clustered",
            [study],
            derivative_target="binary",
            limits=("Only the binary ATE and its corrected 95% pointwise interval were checked.",),
            families=("P1",),
            engine=derivative,
            options={"submodel_alpha": 0.995},
            splitting=("stacked",),
            dependence="clustered",
            cells=["cluster_robust"],
        ),
    ]
    stack = (*_ctmle("oat", "per_arm"), "parametric_stack")
    parametric = "ctmle-oat-per-arm-parametric"
    extensions = "ctmle-oat-per-arm-parametric-extensions"
    # The binary in-sample row also carries the population targets and the band of X58 part (b):
    # the study ctmle-oat-per-arm-parametric-extensions gates ey_obs, par and paf, and the band over
    # the arm means, the ATE and those targets, on the same law.
    rows += [
        replace(
            # The derived ratios cover a fit with P4, although no scored ratio came from one: the
            # arm means solve their own equations, so the ratios are the same numbers with and
            # without the population targets (tests/unit/test_support_same_numbers.py).
            point_row(
                "C11.binary",
                [parametric, extensions],
                families=("P1", "P2", "P4"),
                engine=stack,
                kinds=_WALD | {"band"},
                cells=[
                    "binary_active",
                    "binary_active__ate__corrected",
                    "binary_population__par__corrected",
                    "binary_population__paf__corrected",
                    "binary_population__ey_obs__corrected",
                    "binary_population__simultaneous_band",
                ],
                limits=[
                    "The band covers the arm means, the ATE and the population targets (cell "
                    "binary_population). A band over rr or or (family P2) is experimental.",
                    "The study measures the band over ey0, ey1, ate, ey_obs, par and paf. A band "
                    "over another set of these families rests on the same multiplier argument "
                    "(plan 13.2).",
                    "The curve of ey_obs is the shipped empirical curve. The cell "
                    "binary_population__ey_obs__corrected measures its interval.",
                ],
            ),
            kind_families=(("band", frozenset({"P1", "P4"})),),
        ),
        point_row(
            "C11.bounded",
            [parametric],
            families=("P1",),
            engine=stack,
            outcome=BOUNDED,
            cells=["bounded_outcome__ate__corrected"],
        ),
    ]
    # The cross-fitted stack (X58 part (c)). The study fits a binary outcome at n_folds=5, at
    # one draw and at repeats=3. The key holds neither the fold count nor the repeat count, so
    # the CTMLE preflight adds a group-A condition for another count, and that fit is
    # experimental although it matches a row here.
    crossfit = "ctmle-oat-per-arm-parametric-crossfit"
    measured = (
        "The study ctmle-oat-per-arm-parametric-crossfit measures n_folds=5 only. A fit at "
        "another fold count inside the cap of 20 folds is experimental."
    )
    rows += [
        point_row(
            "C11.stacked",
            [crossfit],
            families=("P1", "P2"),
            engine=stack,
            splitting=("stacked",),
            cells=[
                *(
                    f"crossfit_1500__{estimand}__corrected"
                    for estimand in ("ey0", "ey1", "ate", "log_rr", "log_or")
                ),
                *(
                    f"{group}__{estimand}__corrected"
                    for group in ("crossfit_500", "crossfit_8000", "crossfit_pseudo_true")
                    for estimand in ("ey0", "ey1", "ate")
                ),
                "binary_active__estimated",
                "sharp_null",
            ],
            limits=[
                measured,
                "The interval needs at least 30 rows in each held-out fold.",
                "Under a wrong outcome model the interval covers the limit psi*, not the arm "
                "mean (cells crossfit_pseudo_true).",
            ],
        ),
        point_row(
            "C11.repeated",
            [crossfit],
            families=("P1",),
            engine=stack,
            splitting=("stacked", "repeated"),
            cells=[f"repeats__{estimand}__corrected" for estimand in ("ey0", "ey1", "ate")],
            limits=[
                measured,
                "The study measures repeats=3 only. A fit at another repeat count is experimental.",
                "The repeats cells cannot see the split-adjustment term of the median rule, about "
                "0.2% of the variance. A unit identity test pins that term.",
            ],
        ),
    ]
    # The K-arm, weighted and population-target stack (X58 part (b) and (d), X58b2). The study
    # fits three arms, a known observation weight, and ey_obs, par and paf, in sample and
    # cross-fitted at n_folds=5. The key holds neither the arm count beyond the axis nor the fold
    # count, so the CTMLE preflight adds the group-A condition for another fold count, and a
    # fit at four arms or with estimated weights matches no row.
    folds = (
        "The study ctmle-oat-per-arm-parametric-extensions measures n_folds=5 only. A fit at "
        "another fold count inside the cap of 20 folds is experimental."
    )
    three_arms = (
        "The study measures three arms only. A fit at four arms matches no row and is experimental."
    )
    known_weight = (
        "The study measures a known observation weight only. A fit with estimated weights is "
        "experimental."
    )
    rows += [
        replace(
            point_row(
                "C11.k_arms",
                [extensions],
                families=("P1", "P2", "P4"),
                engine=stack,
                treatment=("arms3",),
                kinds=_WALD | {"band"},
                cells=[
                    "three_arm_active",
                    *(
                        f"three_arm__{estimand}__corrected"
                        for estimand in (
                            "ey_0",
                            "ey_1",
                            "ey_2",
                            "ate_0_vs_1",
                            "ate_2_vs_1",
                            "log_rr_0_vs_1",
                            "log_rr_2_vs_1",
                            "log_or_0_vs_1",
                            "log_or_2_vs_1",
                            "par_1",
                            "paf_1",
                            "ey_obs",
                        )
                    ),
                    "three_arm__simultaneous_band",
                    *(
                        f"three_arm_shared__{estimand}__corrected"
                        for estimand in ("ey_0", "ey_1", "ey_2", "ate_0_vs_1", "ate_2_vs_1")
                    ),
                    "three_arm_null__ate_0_vs_1",
                    "three_arm_null__ate_2_vs_1",
                ],
                limits=[
                    three_arms,
                    "The band covers the three arm means and the two contrasts against the "
                    "reference arm (cell three_arm). A band over rr or or (family P2) or over a "
                    "population target (family P4) is experimental.",
                    "The study measures the band over ey[0], ey[1], ey[2] and the two ate "
                    "contrasts against the reference arm. A band over another set of arm means and "
                    "ate contrasts rests on the same multiplier argument (plan 13.2).",
                    "The study fits the reference arm 1 in sample. The arm curves of the law "
                    "three_arm_active are nearly uncorrelated, and the law three_arm_shared "
                    "(correlation 0.25 to 0.26) measures the cross-arm covariance.",
                ],
            ),
            kind_families=(("band", frozenset({"P1"})),),
        ),
        point_row(
            "C11.weighted",
            [extensions],
            families=("P1", "P2", "P4"),
            engine=stack,
            weighting="fixed",
            cells=[
                f"weighted__{estimand}__corrected"
                for estimand in ("ey0", "ey1", "ate", "log_rr", "log_or", "par", "paf", "ey_obs")
            ],
            limits=[
                known_weight,
                "The curve of ey_obs is the shipped weighted empirical curve. The cell "
                "weighted__ey_obs__corrected measures its interval.",
            ],
        ),
        point_row(
            "C11.weighted_stacked",
            [extensions],
            families=("P1",),
            engine=stack,
            weighting="fixed",
            splitting=("stacked",),
            cells=[
                f"weighted_crossfit__{estimand}__corrected" for estimand in ("ey0", "ey1", "ate")
            ],
            limits=[
                folds,
                known_weight,
                "The study measures one cross-fitting draw. A fit with repeats and weights "
                "matches no row and is experimental.",
            ],
        ),
        point_row(
            "C11.stacked_k_arms",
            [extensions],
            families=("P1",),
            engine=stack,
            treatment=("arms3",),
            splitting=("stacked",),
            kinds=_WALD | {"band"},
            cells=[
                *(
                    f"three_arm_crossfit__{estimand}__corrected"
                    for estimand in ("ey_0", "ey_1", "ey_2", "ate_1_vs_0", "ate_2_vs_0")
                ),
                "three_arm_crossfit__simultaneous_band",
                "three_arm_active__estimated__ate_1_vs_0",
                "three_arm_active__estimated__ate_2_vs_0",
            ],
            limits=[
                folds,
                three_arms,
                "The study measures one cross-fitting draw and the reference arm 0. A fit with "
                "repeats at three arms matches no row and is experimental.",
                "The study measures the band over ey[0], ey[1], ey[2] and the two ate contrasts "
                "against the reference arm. A band over another set of arm means and ate "
                "contrasts rests on the same multiplier argument (plan 13.2).",
            ],
        ),
        point_row(
            "C11.stacked_k_arms_weighted",
            [extensions],
            families=("P1",),
            engine=stack,
            treatment=("arms3",),
            weighting="fixed",
            splitting=("stacked",),
            cells=[
                f"composition__{estimand}__corrected"
                for estimand in ("ey_0", "ey_1", "ey_2", "ate_0_vs_1", "ate_2_vs_1")
            ],
            limits=[folds, three_arms, known_weight],
        ),
    ]
    rows += [
        point_row(
            f"C09.{strategy}",
            ["canonical-ctmle-sequences"],
            families=("P1",),
            engine=_ctmle(strategy),
            kinds=_POINT,
            cells=[f"binary_{strategy}"],
            limits=["The C-TMLE plug-in interval is withheld."],
        )
        for strategy in ("lasso", "learners")
    ]
    return tuple(rows)


MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    "C11.binary": (
        "X313-held-factor: the arm-0 mean's interval on the U-shaped law with the cubic basis"
        " is conservative where the leverage factor is held at 3: coverage 0.9607, SE ratio "
        "1.0715 (99% interval 1.0572 to 1.0862), past the 1.07 bound",
    ),
    "C02.greedy": ("RM18-boundary: bias 0.0010, coverage 0.8965 to 0.9627, SE ratio 0.9892",),
    "C10.in_sample": (
        "ctmle-derivative-coverage-draws: bias -0.0030 to 0.0013, coverage 0.9263, SE ratio 0.9318",
    ),
}


CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "C10.clustered": (1.0, 1.0),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "C10.clustered": 100,
}


def _x76_patience_rows() -> tuple[SupportRow, ...]:
    """``patience=`` on the greedy C-TMLE path (``C12``, study ``option-patience``).

    The key of ``C01.greedy`` with ``patience`` declared. A pre-ordered path with ``patience``
    keeps its permanent condition (``_option_support.patience_conditions``) and matches no row.
    """
    return (
        point_row(
            "C12.greedy",
            ["option-patience"],
            families=("P1",),
            engine=_ctmle("greedy"),
            kinds=_POINT,
            options={"patience": True},
            cells=["patience_bias/lc1_greedy", "greedy_late_confounder/lc3_greedy"],
            # Roadmap: F18.
            limits=[
                "The selector plug-in interval is withheld.",
                "Measured at patience 1 on LC1 and patience 2 on LC3. The counter stopped the "
                "greedy path early on 85% of LC1 draws, with the point estimate unbiased (cells "
                "patience_witness and patience_bias), and on LC3 the patient estimate equals the "
                "whole path's on 98% of draws (cell greedy_late_confounder).",
                GREEDY_LATE_CONFOUNDER_LIMIT,
            ],
        ),
    )


STUDIED_G_BOUNDS: Final[Mapping[str, tuple[float, float]]] = {
    **dict.fromkeys(
        (
            "C01.greedy",
            "C01.ordered",
            "C01.discrete",
            "C03",
            "C03.stacked",
            "C04",
            "C09.lasso",
            "C09.learners",
            "C10.in_sample",
            "C10.stacked",
            "C10.multi_arm",
            "C10.missing_outcome",
            "C10.clustered",
            "C12.greedy",
        ),
        (0.025, 0.975),
    ),
}


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # ctmle_oat_per_arm_parametric_extensions_properties._joint_rows: one band per fit group.
    "C11.binary": (_band("ctmle_oat_per_arm_parametric_extensions", "binary_population"),),
    "C11.k_arms": (_band("ctmle_oat_per_arm_parametric_extensions", "three_arm"),),
    "C11.stacked_k_arms": (_band("ctmle_oat_per_arm_parametric_extensions", "three_arm_crossfit"),),
}
