"""The support rows ``D`` of DR-TMLE."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from .._support import SupportRow
from ._build import _WALD_T, RatioCell, _arm_measured, _band, _merged, point_row

#: The limit of the composite TMLE rows (study ``composite-tmle-targets``).
_COMPOSITE_TARGETS_LIMIT: Final[str] = (
    "The study covers one binary-outcome law with a three-level covariate for this number of arms, "
    "at n = 3,000, with exact tables, saturated regressions or a constant outcome regression. It "
    "measured no flexible learner (composite-tmle-targets)."
)


#: Every pair of three arm codes.
_ARM_PAIRS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (2, 0), (1, 2))


def _guard(*names: str) -> dict[str, Any]:
    return {"guard": tuple(names)}


POINT_RATIOS: Final[dict[str, RatioCell]] = {
    "D02": RatioCell(
        "canonical-multi-arm-drtmle", "multi_arm_binary_drtmle", "drtmle", stacked=True, arms=3
    ),
    "D12": RatioCell(
        "multi-arm-drtmle-foldwise", "multi_arm_binary_drtmle", "drtmle", stacked=True, arms=3
    ),
    "D09": RatioCell("multi-arm-mar-drtmle", "three_arm_mar_randomized", "drtmle", arms=3),
    "D10.outcome": RatioCell("composite-missing-drtmle", "binary_observational_mar", "drtmle"),
    "D10.outcome_treatment": RatioCell(
        "composite-missing-drtmle", "binary_mar_outcome_and_treatment", "drtmle"
    ),
    "D10.three_arm": RatioCell(
        "composite-missing-drtmle", "three_arm_mar_outcome_and_treatment", "drtmle", arms=3
    ),
    "D10.tmle_outcome_treatment": RatioCell(
        "composite-tmle-targets", "binary_mar_outcome_and_treatment"
    ),
    "D10.tmle_three_arm": RatioCell(
        "composite-tmle-targets", "three_arm_mar_outcome_and_treatment", arms=3
    ),
}


#: The limit line of a stacked DR-TMLE row whose evidence ran the pooled reduced regressions.
LEAK = (
    "Pooled reduced regressions: R drtmle cvFolds parity. The drtmle-foldwise study "
    "measured the fold leak on shared draws at n = 1,000: ATE bias 0.400 SD pooled against "
    "0.156 SD foldwise, a paired displacement of 0.266 SD. Row D11 covers the binary "
    "unstratified foldwise default."
)


def _d_rows() -> tuple[SupportRow, ...]:
    """DR-TMLE (``D`` rows)."""
    dr = ("drtmle",)
    rows: list[SupportRow] = [
        point_row(
            "D01",
            ["canonical-drtmle"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            cells=["both_correct", "outcome_correct", "treatment_correct"],
            # Roadmap: RM18.
            limits=[
                "The one-inconsistent-nuisance cells are red.",
                LEAK,
                "The red one-inconsistent-nuisance cells fit the pooled reduced regressions. "
                "The foldwise default passes on their own draws at n = 1,500 "
                "(drtmle-foldwise-n1500), and in drtmle-foldwise for treatment_correct at "
                "n = 1,000 and for both regimes at n = 3,000; row D11 covers it.",
            ],
        ),
        point_row(
            "D02",
            ["canonical-multi-arm-drtmle"],
            families=("P1", "P2"),
            engine=dr,
            treatment=("arms3",),
            splitting=("stacked",),
            cells=["multi_arm_binary_drtmle"],
            # Roadmap: RM18.
            limits=[
                "The boundary and one-sided-bias cells are red.",
                LEAK,
                "The red treatment_correct cell fits the pooled reduced regressions. The "
                "foldwise default passes on its draws at n = 2,000 (drtmle-foldwise) and on the "
                "primary law and the outcome_correct cell (multi-arm-drtmle-foldwise); row D12 "
                "covers it.",
            ],
        ),
        point_row(
            "D03",
            ["canonical-stratified-drtmle"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            qualifiers=["strata"],
            cells=["stratified_both_correct"],
            # Roadmap: X8.
            limits=[
                "Two truth cells and the small-stratum cell are red.",
                LEAK,
                "The red treatment_correct cells fit the pooled reduced regressions. Under the "
                "foldwise default the marginal ATE bias reads 0.40, 0.27 and 0.20 SD at n = "
                "2,000, 4,000 and 8,000 and contracts faster than n^-1/2, consistent with second "
                "order (log-bias slope -1.07, 99% interval -1.22 to -0.93; "
                "stratified-drtmle-foldwise); row D13 covers it.",
            ],
        ),
        point_row(
            "D04",
            ["clustered-unequal-cvtmle"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            dependence="clustered",
            options={"reduced_crossfit": "foldwise"},
            cells=["unequal_informative"],
        ),
        point_row(
            "D05",
            ["clustered-few-cluster-tmle"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            dependence="t",
            kinds=_WALD_T,
            options={"reduced_crossfit": "foldwise"},
            cells=["few_cluster_reference"],
        ),
    ]
    for suffix, guard, treatment, scenario in (
        ("none", (), ("binary",), "guard_none"),
        ("q", ("Q",), ("binary",), "guard_q"),
        ("g", ("g",), ("binary",), "guard_g"),
        ("qg", ("Q", "g"), ("binary",), "guard_qg"),
        ("none_three_arm", (), ("arms3",), "three_arm_guard_none"),
    ):
        rows.append(
            point_row(
                f"D06.{suffix}",
                ["known-treatment-mechanism-drtmle"],
                families=("P1",),
                engine=dr,
                treatment=treatment,
                qualifiers=["known_mechanism"],
                options=_guard(*guard),
                cells=[scenario],
            )
        )
    rows += [
        point_row(
            "D07.estimated_g",
            ["drtmle-one-wrong"],
            families=("P1",),
            engine=dr,
            cells=["q_wrong_g_glm"],
        ),
        point_row(
            "D07.known_g",
            ["drtmle-one-wrong"],
            families=("P1",),
            engine=dr,
            qualifiers=["known_mechanism"],
            cells=["q_wrong_g_known"],
        ),
        point_row(
            "D07.estimated_g_stacked",
            ["drtmle-one-wrong"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            options={"reduced_crossfit": "foldwise"},
            cells=["q_wrong_g_glm_cf"],
        ),
        point_row(
            "D08",
            ["mar-drtmle", "drtmle-one-wrong"],
            families=("P1",),
            engine=dr,
            missing=("outcome",),
            qualifiers=["known_mechanism"],
            options={"randomized": True},
            cells=["binary_mar_randomized", "mar_q_wrong_pi_slow"],
        ),
        point_row(
            "D09",
            ["multi-arm-mar-drtmle"],
            families=("P1", "P2"),
            engine=dr,
            missing=("outcome",),
            treatment=("arms3",),
            qualifiers=["known_mechanism"],
            options={"randomized": True},
            kinds=frozenset({"point", "wald", "band"}),
            cells=["three_arm_mar_randomized"],
            limits=["The F4 calibration-draw cell is red."],
        ),
        point_row(
            "D10.outcome",
            ["composite-missing-drtmle"],
            families=("P1", "P2"),
            engine=dr,
            missing=("outcome",),
            cells=["binary_observational_mar"],
            targets=_arm_measured((0, 1), ((1, 0),), ((1, 0),)),
        ),
        point_row(
            "D10.outcome_treatment",
            ["composite-missing-drtmle"],
            families=("P1", "P2"),
            engine=dr,
            missing=("outcome", "treatment"),
            cells=["binary_mar_outcome_and_treatment"],
            targets=_arm_measured((0, 1), ((1, 0),), ((1, 0),)),
        ),
        point_row(
            "D10.three_arm",
            ["composite-missing-drtmle", "composite-tmle-targets"],
            families=("P1", "P2"),
            engine=dr,
            missing=("outcome", "treatment"),
            treatment=("arms3",),
            cells=["three_arm_mar_outcome_and_treatment", "guarded__three_arm"],
            limits=[
                "The high-arm truth row is red (composite-high-arm).",
                "With a wrong treatment mechanism, most of the study's fits that compare arm codes "
                "1 and 2 had an arm below the sparse-arm floor. That check shows robustness and "
                "is not evidence for the label (composite-tmle-targets).",
            ],
            # The laws' reference arm is "high", code 0, beside "low" and "mid". The second study
            # scored "low" against "mid".
            targets=_arm_measured((0, 1, 2), _ARM_PAIRS, _ARM_PAIRS),
        ),
        point_row(
            "D10.tmle_outcome_treatment",
            ["composite-missing-drtmle", "composite-tmle-targets"],
            families=("P1", "P2"),
            missing=("outcome", "treatment"),
            cells=["binary_mar_outcome_and_treatment"],
            limits=[_COMPOSITE_TARGETS_LIMIT],
            targets=_arm_measured((0, 1), ((1, 0),), ((1, 0),)),
        ),
        point_row(
            "D10.tmle_three_arm",
            ["composite-missing-drtmle", "composite-tmle-targets"],
            families=("P1", "P2"),
            missing=("outcome", "treatment"),
            treatment=("arms3",),
            cells=["three_arm_mar_outcome_and_treatment"],
            limits=[_COMPOSITE_TARGETS_LIMIT],
            targets=_arm_measured((0, 1, 2), _ARM_PAIRS, _ARM_PAIRS),
        ),
        # X83: the default cross-fitted fit, foldwise reduced regressions on the
        # canonical-drtmle law. Its key is the key of D07.estimated_g_stacked, so the two merge.
        # Fix-6 adds the default at n = 1,500 on the RM18 cells' draws.
        point_row(
            "D11",
            ["drtmle-foldwise", "drtmle-foldwise-n1500"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            options={"reduced_crossfit": "foldwise"},
            cells=["both_correct", "outcome_correct", "treatment_correct"],
        ),
        # Fix-6: the default cross-fitted three-arm fit, foldwise reduced regressions on the
        # canonical-multi-arm-drtmle law, and the X83 multi-arm treatment_correct cell.
        point_row(
            "D12",
            ["multi-arm-drtmle-foldwise", "drtmle-foldwise"],
            families=("P1", "P2"),
            engine=dr,
            treatment=("arms3",),
            splitting=("stacked",),
            options={"reduced_crossfit": "foldwise"},
            cells=[
                "multi_arm_binary_drtmle",
                "double_robustness/outcome_correct",
                "double_robustness/multi_arm_drtmle__treatment_correct",
            ],
            limits=[
                "The foldwise outcome_correct cell runs at n = 1,000 only "
                "(multi-arm-drtmle-foldwise); no foldwise multi-arm outcome_correct cell runs at "
                "n = 2,000, the size of the primary rows and of the treatment_correct cell "
                "(drtmle-foldwise)."
            ],
        ),
        # Fix-6: the default cross-fitted stratified fit, foldwise reduced regressions on the
        # canonical-stratified-drtmle law, and the X83 stratified outcome_correct cells.
        point_row(
            "D13",
            ["stratified-drtmle-foldwise", "drtmle-foldwise"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            qualifiers=["strata"],
            options={"reduced_crossfit": "foldwise"},
            cells=[
                "stratified_both_correct",
                "stratified_contraction",
                "double_robustness/marginal_ate__stratified",
                "double_robustness/v0_ate__stratified",
                "double_robustness/v1_ate__stratified",
                "double_robustness/v2_ate__stratified",
            ],
            limits=[
                "The smallest-stratum treated mean ey[1][V=2] (about 400 rows) covers 0.93975 "
                "(99% interval 0.9294 to 0.9490) under the shipped logit interval, but its "
                "standard error is low: SE ratio 0.9106 (99% interval 0.8862 to 0.9373), and "
                "the normal-reference logit interval on the same estimates covers 0.92775 "
                "(stratified-drtmle-foldwise).",
                "The treatment_correct bias is a finite-sample limit: the marginal ATE reads "
                "0.40, 0.27 and 0.20 SD at n = 2,000, 4,000 and 8,000, and the marginal and v1 "
                "biases contract faster than n^-1/2, consistent with second order "
                "(stratified-drtmle-foldwise; X8-drtmle-one-sided-bias).",
            ],
        ),
    ]
    return _merged(
        rows,
        {
            "D06.qg": ["D06.qg", "D07.known_g"],
            "D11": ["D11", "D07.estimated_g_stacked"],
        },
    )


MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    "D01": (
        "RM18-boundary: coverage 0.8864 to 0.9385, bias 0.0115",
        "RM18-one-sided-bias: bias 0.0026 to 0.0075, margin 0.0067, SE ratio 0.9888",
        "RM18-one-sided-bias: bias 0.0068 to 0.0121, margin 0.0072, SE ratio 0.9671",
    ),
    "D02": (
        "RM18-boundary: coverage 0.8988 to 0.9542, bias 0.000900",
        "RM18-one-sided-bias: bias 0.0015 to 0.0072, margin 0.0068, SE ratio 0.9998",
        "RM18-boundary: coverage 0.9300 to 0.9597, SE ratio 0.9258 to 1.0123",
        "RM18-boundary: bias -0.000902, coverage 0.8965 to 0.9627, SE ratio 0.9888",
    ),
    "D03": (
        "X8-drtmle-small-stratum: the paired calibration leg at stratum V=2 reads a calibration "
        "excess bound of 0.0618 against 0.0500 at resolution 0.0725, underpowered; the estimate "
        "difference is -0.0011 to 0.0015 within 0.0083 and the coverage difference bound 0",
        "X8-drtmle-small-stratum: bias 0.0023 to 0.0112, coverage 0.9000, SE ratio 0.9388",
        "X8-drtmle-one-sided-bias: bias 0.0136 to 0.0185, margin 0.0067, SE ratio 0.9902",
        "X8-drtmle-one-sided-bias: bias 0.0094 to 0.0162, margin 0.0093, SE ratio 0.9505",
        "X8-drtmle-one-sided-bias: bias 0.0123 to 0.0214, margin 0.0124, SE ratio 0.9364",
        "X8-drtmle-one-sided-bias: bias 0.0179 to 0.0286, margin 0.0147, SE ratio 1.0627",
        (
            "X8-drtmle-small-stratum: coverage 0.9069 to 0.9380, SE ratio 0.9294 to 1.0112, "
            "empirical efficiency ratio 1.0348 to 1.1237, reported efficiency ratio 1.0296 to"
            " 1.0653"
        ),
    ),
    "D09": (
        (
            "F4-calibration-draws: coverage 0.9287 to 0.9537, SE ratio 0.9294 to 1.0000, "
            "empirical efficiency ratio 0.9994 to 1.0751, reported efficiency ratio 0.9980 to"
            " 1.0008"
        ),
    ),
    "D10.outcome": (
        "composite-high-arm: bias -0.0054 to 0.0013, coverage 0.9225, SE ratio 0.9342",
    ),
}


BAND_OPTION_DRAWS: Final[Mapping[str, int]] = {
    # multi-arm-mar-drtmle keeps N_MULTIPLIER = 1_000 (canonical_multi_arm_mar_drtmle.py, a
    # fixed design), so its arms band cell measured the Mammen logit band at 1,000 draws.
    "D09": 1_000,
}


CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "D05": (3.34, 3.34),
    "D04": (2.04, 2.04),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "D05": 10,
    "D04": 200,
}


STUDIED_G_BOUNDS: Final[Mapping[str, tuple[float, float]]] = {
    **dict.fromkeys(("D02", "D12"), (0.025, 0.975)),
}


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # multi_arm_mar_drtmle_properties._fit_drawn: canonical_multi_arm_mar_drtmle.fit_cleverly,
    # randomized in-sample DRTMLE at three arms.
    "D09": (_band("drtmle_mar_multi_arm", "arms"),),
}
