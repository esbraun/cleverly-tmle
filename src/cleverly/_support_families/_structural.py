"""The support rows of the structural nested mean models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from .._support import Kind, MeasuredTarget, SupportKey, SupportRow
from ._build import _LONG_T, _LONG_WALD, _TWO, CONTINUOUS, _differences, _levels

CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "G42.clustered": (1.0, 1.0),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "G42.clustered": 200,
}


#: The calibration labels of ``structural-nested-mean`` that license each key, by setup.
_STRUCTURAL_LABELS: Final[Mapping[str, tuple[str, ...]]] = {
    "s2": ("ate_r11", "blip_a1_l1", "blip_a2_l1", "ey0", "ey_r10", "ey_r11"),
    "h": (
        "ate_r10",
        "ate_r11",
        "blip_a1_l1",
        "blip_a1_l1_w",
        "blip_a2_l1",
        "blip_a2_l1_a1",
        "blip_a2_l1_w",
        "ey0",
        "ey_r11",
    ),
    "p": ("ate_r11", "blip_a1_l1", "blip_a2_l1", "blip_a2_l1_a1", "ey0", "ey_r01"),
    "m": ("ate_r11", "blip_a1_l1", "blip_a2_l1", "ey0"),
    "s3": ("ate_r101", "ate_r111", "blip_a1_l1", "blip_a2_l1", "blip_a3_l1", "ey0"),
    "k": (
        "ate_r12",
        "ate_r21",
        "blip_a1_l1",
        "blip_a1_l2",
        "blip_a2_l1",
        "blip_a2_l2",
        "ey0",
        "ey_r12",
    ),
    "c": ("ate_dose_high", "ate_dose_mid", "blip_a1", "blip_a2", "ey0", "ey_dose_mid"),
    "l": ("blip_a1_l1", "blip_a2_l1", "blip_a2_l1_s2", "ey0"),
    "s2w": ("ate_r11", "blip_a1_l1", "ey0", "ey_r11"),
    "s2c": ("ate_r11", "blip_a1_l1", "ey0", "ey_r11"),
}


#: The size-ladder labels of ``structural-nested-mean`` and their three sizes, by setup.
_STRUCTURAL_LADDERS: Final[Mapping[str, tuple[tuple[str, ...], tuple[int, ...]]]] = {
    "s2": (("ate_r11",), (500, 2000, 8000)),
    "h": (("ate_r11",), (500, 2000, 8000)),
    "k": (("ate_r12",), (1000, 4000, 16000)),
    "c": (("ate_dose_high",), (500, 2000, 8000)),
}


def _structural_cells(*setups: str) -> list[str]:
    """The gated positive cells of ``structural-nested-mean`` that license the given setups.

    The calibration controls, the negative controls ``LU`` and ``VB``, the weak-positivity
    report ``SP`` and the model-check cells carry no row: none of them licenses an estimate.
    """
    cells: list[str] = []
    for setup in setups:
        cells += [
            f"interval_calibration/{setup}_{label}__correctly_specified"
            for label in _STRUCTURAL_LABELS[setup]
        ]
        labels, sizes = _STRUCTURAL_LADDERS.get(setup, ((), ()))
        for label in labels:
            cells += [f"root_n_and_efficiency/{setup}_{label}__n_{n}" for n in sizes]
            cells += [
                f"root_n_rate/{setup}_{label}__{leg}" for leg in ("empirical_sd", "reported_se")
            ]
    return cells


#: The study of the repeated two-fold structural fits (X165-F10b).
_STRUCTURAL_REPEATED: Final[str] = "structural-nested-mean-repeated"


#: The setups of ``structural-nested-mean-repeated`` whose labels carry a size ladder.
_STRUCTURAL_REPEATED_LADDERS: Final[frozenset[str]] = frozenset({"s2", "h", "l"})


#: The suffix of a label of the repeated study's five-fold single-split arm.
_FIVE_FOLD: Final[str] = "_k5"


def _structural_repeated_cells(*setups: str) -> list[str]:
    """The gated cells of ``structural-nested-mean-repeated`` that license repeated fits.

    Each label's 2 x 11 calibration cell and its ``indep`` witness (a collapsed split variance,
    which must read below the band), and, for a setup with a ladder, every rung and the two
    rate rows of each label. The derived controls and the descriptive ``draw0`` and ``nospread``
    readings license nothing.
    """
    cells: list[str] = []
    for setup in setups:
        for label in _STRUCTURAL_LABELS[setup]:
            name = f"{setup}_{label}"
            cells += [
                f"interval_calibration/{name}__correctly_specified",
                f"split_variance_witness/{name}__indep",
            ]
            if setup in _STRUCTURAL_REPEATED_LADDERS:
                cells += [f"root_n_and_efficiency/{name}__n_{n}" for n in (500, 2000, 8000)]
                cells += [f"root_n_rate/{name}__{leg}" for leg in ("empirical_sd", "reported_se")]
    return cells


def _structural_five_fold_cells(*setups: str) -> list[str]:
    """The five-fold single-split cells of the repeated study, cited by the single-split rows.

    The shipped rows cover one split of five folds or more; their own study fits ten. The
    repeated study's five-fold arm refits every calibration label on the same draws at five
    folds (decision E5 of X165-F10b), so the floor rests on a cited cell.
    """
    return [
        f"{_STRUCTURAL_REPEATED}:interval_calibration/{setup}_{label}{_FIVE_FOLD}"
        "__correctly_specified"
        for setup in setups
        for label in _STRUCTURAL_LABELS[setup]
    ]


#: The gated thin cells of ``snmm-clustered-thin`` with equal clusters, which the key of
#: ``G42.clustered`` matches.
_STRUCTURAL_THIN_CELLS: Final[tuple[str, ...]] = tuple(
    f"clustered_thin_calibration/{cell}__{estimate}__deciding"
    for cell, estimates in (
        ("spread0", ("first", "modifier")),
        ("spread1", ("modifier", "contrast", "level_a")),
        ("packed", ("first", "modifier")),
    )
    for estimate in estimates
)


def _structural_rows() -> list[SupportRow]:
    """The rows of the structural nested mean model (``G42``): one per key the study fits.

    Every fit of ``structural-nested-mean`` is cross-fitted, with a Gaussian outcome and no
    declared bounds, complete data and the Rademacher multiplier. The keys follow the support
    records of the declared run. ``S2``, ``H``, ``P`` and ``M`` share one key. The study fits
    no simultaneous band and no derived contrast, so each row licenses the point and the Wald
    interval only. ``G42.clustered`` also licenses the Student t of an estimate that few clusters
    decide, on the gated thin cells of ``snmm-clustered-thin`` whose clusters are equal. The row
    holds 200 clusters or more, where the count of all clusters never gives a t.

    No row names a learner (X129): the study fits ``GLM`` nuisances on laws where they are
    correct, and its law ``N`` measures one early-stopped booster, which passed. The interval
    rests on the nuisance rate condition, which the analyst checks; an earlier draft of the
    study found that a booster of fixed size keeps a bias that does not vanish at n = 512,000,
    which the limits state.
    """
    study = ("structural-nested-mean",)
    with_five_fold = ("structural-nested-mean", _STRUCTURAL_REPEATED)
    model = (
        "The intervals are valid under the linear structural nested mean model with the "
        "declared blip features. The study laws satisfy that model. A G42 match covers "
        "the blips and reference mean, which is also the mean under the all-zero plan. Other "
        "regimen means and differences each need their own study check. Check treatment "
        "overlap in your sample and validate your learners separately. Even a fit "
        "without a positivity warning can lack overlap.",
    )
    limits = (
        *model,
        "Measured with GLM outcome and treatment learners on laws where they are correct, and "
        "with one early-stopped booster on law N. The interval needs nuisance fits that meet "
        "the rate condition, which the analyst checks. A booster of fixed size kept a bias at "
        "n = 512,000 in an earlier draft of the study.",
        "Every cell of the study laws holds many rows. A fit whose least informed cell holds "
        "fewer than 10 rows' worth of information raises a PositivityWarning that names the "
        "estimates resting on it. On independent, equally weighted rows with a Gaussian outcome "
        "and GLM learners, such estimates covered 0.957 to 0.960 on three two-node laws where six "
        "or more rows decide them (snmm-few-rows), given a fit that returned. With centred "
        "exponential noise and 12 rows they covered 0.934 and 0.935, and with a cost that is 0 "
        "for nine rows in ten 0.906, both reported and not gated.",
        "The study reports 21 passing paired comparisons with EconML DynamicDML on laws S2, "
        "S3, K, C and M only. The Markov comparisons are descriptive.",
    )
    single = (
        "Single-split fits use five or more folds. In the few-fold study, single two-fold "
        "splits under-covered on thin cells.",
    )
    five_fold = (
        "Study estimates were measured with one split of ten folds and of five folds at "
        "n = 2,000, on the same draws (structural-nested-mean-repeated).",
    )

    def repeated(ladder: str) -> tuple[str, ...]:
        """The limits of a repeated row whose size ladder covers the laws ``ladder`` names."""
        return (
            *model,
            "Measured at two folds with 11 splits on i.i.d. unweighted data with GLM nuisances "
            "on laws where they are correct (structural-nested-mean-repeated): each study estimate "
            f"at n = 2,000, and every estimate of {ladder} at 500, 2,000 and 8,000. Other n, "
            "n above 8,000 included, and odd split counts above 11 are a stated transfer by "
            "theory.",
            *repeated_shared,
        )

    repeated_shared = (
        "An even number of splits, splits supplied as frozen folds, and repeated fits of three "
        "folds or more were not measured and read experimental.",
        "On these laws a single two-fold split also calibrates: the study's cells cannot tell "
        "11 splits from one two-fold split. The need for 11 splits rests on the few-fold "
        "decision study (snmm_few_folds), where one two-fold split under-covered on thin cells "
        "and two folds with 11 splits did not, and on theory. That study is a decision study, "
        "so no row cites it.",
        "The interval needs nuisance fits that meet the rate condition, which the analyst "
        "checks. Each nuisance is trained on half the sample, so the condition is harder to "
        "meet than at ten folds. Two folds with 11 splits were measured with an adaptive "
        "learner only on the few-fold study's thin cells.",
        "No comparator: EconML DynamicDML takes a fold list but no repeat option.",
        "Fits below 500 units are not covered: the two-fold defect is larger there (few-fold "
        "study scope).",
    )

    def row(
        row_id: str,
        cells: list[str],
        *,
        treatment: tuple[str, ...] = _TWO,
        weighting: str = "none",
        dependence: str = "iid",
        targets: tuple[MeasuredTarget, ...] | None,
        covariate_features: bool = False,
        extra: tuple[str, ...] = (),
        evidence: tuple[str, ...] = study,
        is_repeated: bool = False,
        ladder: str = "laws S2 and H",
        kinds: frozenset[Kind] = _LONG_WALD,
    ) -> SupportRow:
        options: tuple[tuple[str, Any], ...] = (("covariate_features", covariate_features),)
        if is_repeated:
            options += (
                ("split_source", "drawn"),
                ("outer_folds", 2),
                ("repeats", 11),
                ("units", 500),
            )
        key = SupportKey(
            kind="longitudinal",
            engine=("snmm",),
            family=frozenset(
                ("end_of_study", "blips", *(("regimens", "static") if targets else ()))
            ),
            outcome=CONTINUOUS,
            missing=("complete",),
            treatment=treatment,
            weighting=weighting,
            splitting=("cross_fitted", "repeated") if is_repeated else ("cross_fitted",),
            dependence=dependence,
            qualifiers=frozenset(),
            options=options,
        )
        return SupportRow(
            row_id,
            key,
            kinds,
            evidence,
            tuple(cells),
            None,
            (*(repeated(ladder) if is_repeated else (*limits, *single)), *extra),
            targets=targets,
        )

    # The level of the all-zero plan is ``ey_reference`` on every fit, because each coding of
    # level or dose zero is the zero vector. The checks of ``ey_reference`` therefore score it.
    two = (2, 2)
    always = (*_levels("1", "0", visits=two), *_differences("1", reference="0", visits=two))
    binary = (
        *always,
        *_levels(("1", "0"), ("0", "1"), visits=two),
        *_differences(("1", "0"), reference="0", visits=two),
    )
    mid = ("dose=0.5", "dose=0.25")
    high = ("dose=1.0", "dose=-0.5")
    covariate_feature = (
        "A feature that reads a time-varying covariate reports the blips and the "
        "reference mean only. A static level or contrast is refused.",
    )
    return [
        row(
            "G42.two_nodes",
            [
                *_structural_cells("s2", "h", "p", "m"),
                *_structural_five_fold_cells("s2", "h", "p", "m"),
            ],
            targets=binary,
            extra=five_fold,
            evidence=with_five_fold,
        ),
        row(
            "G42.three_nodes",
            _structural_cells("s3"),
            treatment=("2", "2", "2"),
            targets=(
                *_levels("0", visits=(3, 3)),
                *_differences("1", ("1", "0", "1"), reference="0", visits=(3, 3)),
            ),
        ),
        row(
            "G42.categorical",
            _structural_cells("k"),
            treatment=("3", "3"),
            targets=(
                *_levels(("1", "2"), "0", visits=two),
                *_differences(("1", "2"), ("2", "1"), reference="0", visits=two),
            ),
        ),
        row(
            "G42.dose",
            _structural_cells("c"),
            treatment=("continuous", "continuous"),
            targets=(
                *_levels(mid, "dose=0.0", visits=two),
                *_differences(mid, high, reference="dose=0.0", visits=two),
            ),
        ),
        row(
            "G42.covariate_feature",
            [*_structural_cells("l"), *_structural_five_fold_cells("l")],
            targets=None,
            covariate_features=True,
            extra=(*covariate_feature, *five_fold),
            evidence=with_five_fold,
        ),
        row(
            "G42.weighted",
            _structural_cells("s2w"),
            targets=always,
            weighting="fixed",
            extra=(
                "An estimate that few rows decide reads a Student t, and fewer than 24 deciding "
                "rows make it experimental (40 in an in-sample fit). On a two-node law with "
                "lognormal weights of log SD 0.5 and 34 decisive rows, two such estimates covered "
                "0.958 and 0.960, and with log SD 1 and 12 rows 0.976 and 0.977 (snmm-few-rows), "
                "given a fit that shows them.",
            ),
        ),
        row(
            "G42.clustered",
            [*_structural_cells("s2c"), *_STRUCTURAL_THIN_CELLS],
            targets=always,
            dependence="clustered",
            extra=(
                "An estimate that fewer than 40 clusters decide reads a Student t. In three laws "
                "with 200 or 250 clusters, such estimates covered 0.951 to 0.955 "
                "(snmm-clustered-thin), given a fit that returned. A median of about four to six "
                "clusters decided them. At most 0.08% of those fits had fewer than 3.8 deciding "
                "clusters, and the least count was 3.3. An estimate with a count from 3 to 3.8 "
                "shows an interval that was not measured on its own. At about 21 deciding clusters "
                "coverage was 0.950 to 0.952, reported and not gated. Treatment assigned by "
                "cluster was not measured. The gated checks of the reference mean read the normal "
                "interval. Its Student t rests on the cells of the other estimates.",
                "The same study reports coverage of 0.933 and 0.935 with centred exponential "
                "noise. Where one cluster held about half of the rows that decide an estimate, the "
                "root-mean-square standard error was about 9% below the SD of the estimate, with "
                "coverage of 0.95.",
            ),
            evidence=("structural-nested-mean", "snmm-clustered-thin"),
            kinds=_LONG_WALD | _LONG_T,
        ),
        row(
            "G42.repeated",
            _structural_repeated_cells("s2", "h", "p", "m"),
            evidence=(_STRUCTURAL_REPEATED,),
            targets=binary,
            is_repeated=True,
        ),
        row(
            "G42.repeated_covariate_feature",
            _structural_repeated_cells("l"),
            targets=None,
            covariate_features=True,
            extra=covariate_feature,
            evidence=(_STRUCTURAL_REPEATED,),
            is_repeated=True,
            ladder="law L",
        ),
    ]


def _blip_cells(scene: str) -> list[str]:
    """The gated cells of ``blip-projection`` that license the key of one scene.

    Each scene's calibration rows and its joint Wald row. The bias and robustness controls,
    the curve control, the structural comparison and the in-sample cell P-is license no key.
    """
    return [*_BLIP_CALIBRATION[scene], f"simultaneous_coverage/{scene}__joint_wald"]


#: The calibration cells of each gated scene of ``blip-projection``, as its
#: ``properties.csv`` names them (``tests/studies/blip_projection.py``, ``READERS``).
_BLIP_CALIBRATION: Final[Mapping[str, tuple[str, ...]]] = {
    "p_cf": tuple(
        f"interval_calibration/{label}__p_cf"
        for label in ("a1_1_intercept", "a1_1_w", "a2_1_a1", "a2_1_intercept", "a2_1_l2")
    ),
    "k_cf": tuple(
        f"interval_calibration/{label}__k_cf"
        for label in (
            "a1_1_intercept",
            "a1_1_w",
            "a2_1_a1",
            "a2_1_intercept",
            "a2_1_l2",
            "a2_2_a1",
            "a2_2_intercept",
            "a2_2_l2",
        )
    ),
    "s_cf": tuple(
        f"interval_calibration/{label}__s_cf"
        for label in (
            "a1_1_intercept",
            "a1_1_w",
            "a2_1_a1",
            "a2_1_intercept",
            "a2_1_l2",
            "a3_1_intercept",
            "a3_1_l3",
        )
    ),
    "q_cf": tuple(
        f"interval_calibration/{label}__q_cf"
        for label in (
            "a1_1_intercept",
            "a1_1_w",
            "a2_1_a1",
            "a2_1_intercept",
            "a2_1_l2",
            "a3_1_intercept",
            "a3_1_l3",
        )
    ),
    "v_cf": tuple(
        f"interval_calibration/{label}__v_cf"
        for label in (
            "a1_1_intercept_t3",
            "a1_1_w_t3",
            "a2_1_a1_t3",
            "a2_1_intercept_t3",
            "a2_1_l2_t3",
        )
    ),
    "n_sl": tuple(
        f"interval_calibration/{label}__n_sl"
        for label in ("a1_1_intercept", "a1_1_w2", "a2_1_a1", "a2_1_intercept", "a2_1_l2")
    ),
}


def _blip_rows() -> tuple[SupportRow, ...]:
    """The rows of the blip projection (``G66``): one per key the gated cells of the study fit.

    Every gated fit of ``blip-projection`` is cross-fitted on a binary end-of-study or survival
    outcome, with the saturated ``CellMeans`` outcome learner and main-terms ``GLM`` mechanisms,
    except N-sl, which fits the study Super Learner on law N. The keys follow the fits the
    declared run made: P-cf, K-cf and S-cf (end of study, censoring at or after each node),
    Q-cf and N-sl (censoring before a declared node, so stage B), and V-cf (survival). The study
    fits no simultaneous band, so each row licenses the point and the Wald interval.

    No row names a learner (X129). N-sl measures one adaptive learner on law N, which passed.
    The in-sample fit P-is is a reporting cell, so the in-sample key has no row and reads
    experimental.
    """
    study = ("blip-projection",)
    common = (
        "Measured on binary outcomes over two or three binary nodes (one node of three levels "
        "in law K), with known projection weights 1 + 0.5 W and complete covariates. Other "
        "outcome types, competing risks, repeated outcomes, eliminate=, clusters and "
        "observation weights have exact-law evidence only.",
        "The fixed-learner cells fit the saturated cell-means outcome and the exact main-terms "
        "GLM mechanisms. The cross-fitted interval needs nuisance fits that meet the rate "
        "condition, which the analyst checks; N-sl measured one Super Learner with a CatBoost "
        "member on law N at n = 4,000, which passed.",
    )
    in_sample = (
        "The in-sample configuration reads experimental. The in-sample cell-means fit P-is "
        "under-reads its SE by 3.0-3.5% at n = 4,000 against the cross-fitted SE of the same "
        "draw, so it is a reporting cell. Its exit is an in-sample variance correction.",
    )
    pre_node = (
        "The interval evidence of the three-node law Q is at n = 16,000. At n = 4,000, with "
        "about 80% of units retained at node 1, the joint Wald coverage was 0.9325 and the SE "
        "ratios 0.964-1.032 on 2,000 draws, the node-2 intercept's empirical SD 7% above the "
        "exact efficient SD. The shortfall is a finite-sample term and closes with n.",
    )
    survival = (
        "The interval evidence is at n = 16,000. At n = 4,000, with about 1,700 units at risk "
        "at node 3 over 64 saturated history cells, the joint Wald coverage was 0.927 and the "
        "SE ratios 0.968-1.012 on 2,000 draws. The shortfall is a finite-sample variance term "
        "of small cells under large inverse weights, and it closes with n.",
    )

    def row(
        row_id: str,
        scenes: tuple[str, ...],
        *,
        outcome_kind: str = "end_of_study",
        treatment: tuple[str, ...] = ("2", "2", "2"),
        missing: tuple[str, ...] = ("censoring",),
        nodes: tuple[int, ...] = (1, 2),
        pre_node_censoring: bool = False,
        extra: tuple[str, ...] = (),
    ) -> SupportRow:
        key = SupportKey(
            kind="longitudinal",
            engine=("blip_tmle",),
            family=frozenset((outcome_kind, "blip_projection")),
            outcome=("binomial",),
            missing=missing,
            treatment=treatment,
            weighting="none",
            splitting=("cross_fitted",),
            dependence="iid",
            qualifiers=frozenset(),
            options=(
                ("nodes", nodes),
                ("covariate_features", True),
                ("pre_node_censoring", pre_node_censoring),
                ("markov_order", False),
            ),
        )
        cells = tuple(cell for scene in scenes for cell in _blip_cells(scene))
        return SupportRow(row_id, key, _LONG_WALD, study, cells, None, (*common, *extra))

    return (
        row("G66.end_of_study.two_nodes", ("p_cf",), extra=in_sample),
        row("G66.end_of_study.categorical", ("k_cf",), treatment=("2", "3", "2"), extra=in_sample),
        row(
            "G66.end_of_study.three_nodes",
            ("s_cf",),
            missing=("complete",),
            nodes=(1, 2, 3),
            extra=in_sample,
        ),
        row(
            "G66.pre_node_censoring.three_nodes",
            ("q_cf",),
            nodes=(1, 2, 3),
            pre_node_censoring=True,
            extra=pre_node,
        ),
        row(
            "G66.pre_node_censoring.two_nodes",
            ("n_sl",),
            treatment=("2", "2"),
            pre_node_censoring=True,
        ),
        row("G66.survival", ("v_cf",), outcome_kind="survival", extra=survival),
    )
