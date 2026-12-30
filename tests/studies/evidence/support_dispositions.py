"""The disposition of each positive red row of the validation ledger (plan section 6).

A support row licenses a kind of inference only where its study cells are green. A positive red
row is a cell that fails: a property row with the role ``positive``, a truth row of the
``cleverly`` implementation, or a paired row. Each such row needs one decision, because the
row that its study licenses cannot claim the kind that the red cell measures.

This module holds the decision table and builds its draft. ``DISPOSITIONS`` holds one decision
per positive red row, and ``DECISIONS`` holds the owner's answer for each flagged line.
``python -m tests.studies.evidence.support_dispositions --draft`` prints the draft.

Examples
--------
    python -m tests.studies.evidence.support_dispositions --draft
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from cleverly._support_rows import MEASURED_LIMITS
from tests.studies.evidence.red_cells import RedKey, RedRow

__all__ = [
    "DECISIONS",
    "DISPOSITIONS",
    "NO_SHORTFALL",
    "ROW_STUDY",
    "Disposition",
    "DraftEntry",
    "PositiveRow",
    "draft_entries",
    "kinds_of",
    "main",
    "positive_red_rows",
    "render_draft",
]

Choice = Literal["supported with a stated limit", "experimental", "withheld (status)"]

SUPPORTED_WITH_LIMIT: Choice = "supported with a stated limit"
EXPERIMENTAL: Choice = "experimental"
WITHHELD: Choice = "withheld (status)"

#: The owners whose red rows default to a stated limit: the owner reads a finite-sample effect
#: and no defect, with the measured numbers (plan section 6.2).
LIMIT_OWNERS = frozenset(
    {
        "band-finite-sample",
        "strata-boundary-mean",
        "F3-normal-reference",
        "X13-finite-sample",
        "mtp-point-calibration",
        "mtp-longitudinal-limits",
        "F4-calibration-draws",
        "composite-high-arm",
        "RM18-ordinary-weighted",
        "RM18-fixed-weights",
        "RM18-boundary",
        # Fix-6 (D2): the standing record of the pooled reduced regressions; the foldwise
        # default passes on the cells' own draws (drtmle-foldwise-n1500).
        "RM18-one-sided-bias",
        # Fix-6 (D4): the standing record of the pooled reduced regressions; the foldwise
        # default's bias contracts faster than n^-1/2, consistent with second order
        # (stratified-drtmle-foldwise).
        "X8-drtmle-one-sided-bias",
        "X8-identity-small-stratum",
        "X8-drtmle-small-stratum",
        # A tenth of the clusters respond to treatment, so a sample can hold few of them
        # (Eric, 2026-12-22: keep the label, state the limit).
        "X238-rare-clusters",
        "X16-plugin-variance",
        "X19-competing-calibration",
        "X45-finite-sample",
        "mtp-pricing-learned-density",
        "X26-plugin-conservative",
        "X26-refusal-limited",
        # Fix-9's regeneration: one replicate lost to a constant arm cell in another stratum,
        # green on the complete case, the refusal-limited reading of X26.
        "F3-constant-arm-replicate",
        "X39-below-tail-size",
        # Fix-3 PR 3: one boundary fit under correlated MOVER on one draw set; the SE ratio is
        # the same as R ctmle's, which passes on the same estimates.
        "ctmle-derivative-coverage-draws",
        # X94 part D: the stacked Deep LTMLE initial, a conservative SE from the estimated
        # mechanism and a learner-remainder bias, each declared before the run.
        "X94-stack-conservative-se",
        "X94-stack-learner-remainder",
    }
)
#: The owners whose red rows default to experimental, and the owner decides (flagged).
FLAGGED_EXPERIMENTAL = {
    "X8-logit-small-stratum": "the logit slope at a small stratum reads an SE ratio of 0.78 to 0.94",
    "F27": "the boundary truth rows read a coverage of 0.894 and an SE ratio of 0.82",
    "mtp-pricing-calibration": (
        "X40: the five-node price_down rows read a coverage of 0.916 to 0.923 and an SE ratio of "
        "0.93 to 0.95"
    ),
    "X40-sdr-heavy-ratios": (
        "X40: SDR under the two-branch plan p4 reads an SE ratio of 0.9412 and a coverage of 0.9347 "
        "at n = 4,000"
    ),
}
#: The studies whose every Wald calibration cell reads its interval on a t reference, so a red
#: cell there is ``wald_t``. The replicate-weight studies show the design-df t interval of each
#: replicate (``reference_df`` in their ``property-replicates.parquet``).
T_REFERENCE_SLUGS = frozenset(
    {
        "clustered-few-cluster-tmle",
        "few-cluster-cross-fitted-ltmle",
        "replicate-weight-tmle",
        "replicate-weight-ltmle",
        "replicate-thin-projections",
        "clustered-arm-reference",
    }
)
#: The positive Wald calibration cells, by study, that read a t reference in a study whose other
#: calibration cells read the normal one. ``learned-rule-compositions`` fits its ``clustered``
#: law fold-evaluated, so its interval takes ``J - V`` (190 at 200 clusters in 10 folds) at any
#: cluster count; ``longitudinal-sdr`` takes ``J - 2`` below 40 clusters, at 20 but not at 200.
#: ``snmm-clustered-thin`` reads a t in every fit of its gated thin cells, and in most fits of three
#: estimates of ``dense40`` (``references.csv``). ``projection-thin-cells`` reads one in most fits of
#: these gated thin targets (``counts.csv``).
T_REFERENCE_CELLS: Mapping[str, frozenset[str]] = {
    "learned-rule-compositions": frozenset(
        {"interval_calibration/clustered__declared", "interval_calibration/clustered_few__declared"}
    ),
    "longitudinal-sdr": frozenset({"clustered_calibration/clusters_20__known_ratio"}),
    "snmm-clustered-thin": frozenset(
        f"clustered_thin_calibration/{cell}__{estimate}__deciding"
        for cell, estimates in {
            "spread0": ("first", "modifier"),
            "spread1": ("modifier", "contrast", "level_a"),
            "sizes": ("first", "modifier"),
            "packed": ("first", "modifier"),
            "dense40": ("first", "second", "contrast"),
        }.items()
        for estimate in estimates
    ),
    "projection-thin-cells": frozenset(
        f"thin_projection_calibration/{cell}__{target}__corrected"
        for cell, targets in {
            "rows_binary": ("V",),
            "rows_difference": ("V", "curve"),
            "rows_msm": ("V", "a_V"),
            "rows_ltmle": ("d_V",),
            "rows_hazard": ("V",),
            "rows_competing": ("V_1", "V_2"),
            "rows_blip": ("V_1", "R_2"),
            "blip_censored": ("V_1", "R_2"),
            "packed": ("V", "curve"),
            "packed_weighted": ("V",),
            "packed_ratio": ("V",),
            "packed_msm": ("V", "a_V"),
            "packed_ltmle": ("V", "d_V"),
            "packed_blip": ("V_1", "R_2"),
        }.items()
        for target in targets
    ),
}
#: The property families whose positive cell is the coverage of a Wald interval.
_WALD_CALIBRATION_FAMILIES = frozenset(
    {
        "interval_calibration",
        "clustered_calibration",
        "replicate_variance",
        "clustered_thin_calibration",
        "clustered_arm_calibration",
        "thin_projection_calibration",
        # Its red row reads a normal interval of a hazard fit.
        "outcome_floor",
        "replicate_projection_calibration",
        "thin_hazard_calibration",
    }
)

_POINT_FAMILIES = frozenset(
    {
        "bias",
        "standardized_bias",
        "double_robustness",
        "double_robust_contraction",
        "sequential_double_robustness",
        "targeting_necessity",
        "selector_necessity",
        "generated_design",
    }
)
_THEORY_LEGS = {"bias_equivalent": "point", "coverage_valid": "wald", "se_calibrated": "wald"}


@dataclass(frozen=True)
class Disposition:
    """The decision about one positive red row.

    Parameters
    ----------
    row : str
        The support row the decision applies to. The study of the red row is in its evidence.
    kinds : tuple of str
        The kinds of inference the red row measures, as :data:`cleverly._support.Kind`.
    disposition : {"supported with a stated limit", "experimental", "withheld (status)"}
        What the row licenses for those kinds.
    limit : str
        The limit printed in the row note. Empty unless the disposition is a stated limit.
    flag : str, default ""
        When non-empty, the owner decides the line (Q6).
    """

    row: str
    kinds: tuple[str, ...]
    disposition: Choice
    limit: str
    flag: str = ""


@dataclass(frozen=True)
class PositiveRow:
    """A positive red row with what the committed tables say about its failed legs.

    Parameters
    ----------
    red : RedRow
        The red verdict.
    owner : str
        The owner of the red row in the red-cell ledger, or an empty text.
    failed_legs : tuple of str, default ()
        For a truth row, the legs of the performance table that failed.
    """

    red: RedRow
    owner: str = ""
    failed_legs: tuple[str, ...] = ()


@dataclass(frozen=True)
class DraftEntry:
    """One line of the draft: the default decision and the rows it could apply to.

    Parameters
    ----------
    key : RedKey
        The red row.
    kinds : tuple of str
        The kinds the red row measures.
    disposition : str
        The default disposition.
    limit : str
        The default limit text.
    flag : str
        The reason the owner decides, or an empty text.
    candidates : tuple of str
        The rows whose evidence names the study and whose kinds include the red row's.
    owner : str
        The owner of the red row.
    """

    key: RedKey
    kinds: tuple[str, ...]
    disposition: str
    limit: str
    flag: str
    candidates: tuple[str, ...]
    owner: str


#: One line per positive red row: study, kind of red row, key, the support row the decision
#: applies to, the kinds of that row it concerns, the disposition, the limit, and the owner flag.
#: The owner picked each row by hand from the rows that name the study. A red row whose kind no
#: row of the study lists gets ``experimental``, because a fit that reads that kind from the row
#: is already experimental (``support_for``), and the line names the nearest row.
LIMIT = SUPPORTED_WITH_LIMIT
_TABLE: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = (
    (
        "canonical-stratified-incremental-msm",
        "property",
        "interval_calibration/logit_v2_a__correctly_specified",
        "T16.logit_binary",
        ("wald",),
        EXPERIMENTAL,
        "",
        "Q6",
    ),
    (
        "canonical-stratified-incremental-msm",
        "property",
        "interval_calibration/v0_ate_x2__correctly_specified",
        "T15",
        ("wald",),
        LIMIT,
        "F3-constant-arm-replicate: coverage 0.9222 to 0.9506, SE ratio 0.9316 to 1.0113, "
        "failures 1 of 2000 (worst case fails)",
        "",
    ),
    (
        "canonical-stratified-msm-identity",
        "paired",
        "stratified_msm_identity/msm[W][V=2]",
        "T17",
        ("wald",),
        LIMIT,
        "X8-identity-small-stratum: difference -0.000049 to 0.000037 within 0.000694, RMSE ratio bound 1.0047 vs 1.1000, coverage difference bound -0.0220 vs -0.0250, calibration excess bound 0.0523 vs 0.0500, resolution 0.0476",
        "",
    ),
    (
        "canonical-stratified-msm-identity",
        "property",
        "interval_calibration/identity_v2_a__correctly_specified",
        "T17",
        ("wald",),
        LIMIT,
        "X8-identity-small-stratum: coverage 0.9233 to 0.9515, SE ratio 0.9264 to 1.0042, empirical efficiency ratio 0.9925 to 1.0766, reported efficiency ratio 0.9937 to 1.0005",
        "",
    ),
    (
        "canonical-stratified-drtmle",
        "property",
        "double_robustness/marginal_ate__treatment_correct",
        "D03",
        ("point",),
        LIMIT,
        "X8-drtmle-one-sided-bias: bias 0.0136 to 0.0185, margin 0.0067, SE ratio 0.9902",
        "",
    ),
    (
        "canonical-stratified-drtmle",
        "property",
        "double_robustness/v0_ate__treatment_correct",
        "D03",
        ("point",),
        LIMIT,
        "X8-drtmle-one-sided-bias: bias 0.0094 to 0.0162, margin 0.0093, SE ratio 0.9505",
        "",
    ),
    (
        "canonical-stratified-drtmle",
        "property",
        "double_robustness/v1_ate__treatment_correct",
        "D03",
        ("point",),
        LIMIT,
        "X8-drtmle-one-sided-bias: bias 0.0123 to 0.0214, margin 0.0124, SE ratio 0.9364",
        "",
    ),
    (
        "canonical-stratified-drtmle",
        "property",
        "double_robustness/v2_ate__treatment_correct",
        "D03",
        ("point",),
        LIMIT,
        "X8-drtmle-one-sided-bias: bias 0.0179 to 0.0286, margin 0.0147, SE ratio 1.0627",
        "",
    ),
    (
        "canonical-stratified-drtmle",
        "property",
        "interval_calibration/v2_ate__correctly_specified",
        "D03",
        ("wald",),
        LIMIT,
        "X8-drtmle-small-stratum: coverage 0.9069 to 0.9380, SE ratio 0.9294 to 1.0112, empirical efficiency ratio 1.0348 to 1.1237, reported efficiency ratio 1.0296 to 1.0653",
        "",
    ),
    (
        "canonical-ctmle-selector",
        "property",
        "selector_necessity/collaborative",
        "C01.greedy",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "canonical-ctmle-selector",
        "property",
        "type_i_error/sharp_null",
        "C01.greedy",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "canonical-multi-arm-ctmle-selector",
        "property",
        "interval_calibration/correctly_specified",
        "C02.greedy",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "canonical-multi-arm-ctmle-selector",
        "property",
        "selector_necessity/discrete",
        "C02.greedy",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "canonical-multi-arm-ctmle-selector",
        "property",
        "selector_necessity/greedy",
        "C02.greedy",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "canonical-multi-arm-ctmle-selector",
        "property",
        "selector_necessity/ordered",
        "C02.greedy",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "canonical-ctmle-sequences",
        "truth",
        "cleverly-ctmle-sequences/binary_lasso/ate",
        "C09.lasso",
        ("wald",),
        EXPERIMENTAL,
        "",
        "",
    ),
    (
        "canonical-ctmle-sequences",
        "property",
        "selector_necessity/lasso_collaborative",
        "C09.lasso",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "canonical-ctmle-sequences",
        "property",
        "selector_necessity/learners_collaborative",
        "C09.lasso",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "canonical-multi-arm-ctmle-oat",
        "property",
        "generated_design/estimated",
        "C04",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "canonical-multi-arm-ctmle-oat",
        "property",
        "generated_design/oracle_design",
        "C04",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "canonical-drtmle",
        "property",
        "double_robust_contraction/treatment_correct_n1500",
        "D01",
        ("point",),
        LIMIT,
        "RM18-boundary: coverage 0.8864 to 0.9385, bias 0.0115",
        "",
    ),
    (
        "canonical-drtmle",
        "property",
        "double_robustness/outcome_correct",
        "D01",
        ("point",),
        LIMIT,
        "RM18-one-sided-bias: bias 0.0026 to 0.0075, margin 0.0067, SE ratio 0.9888",
        "",
    ),
    (
        "canonical-drtmle",
        "property",
        "double_robustness/treatment_correct",
        "D01",
        ("point",),
        LIMIT,
        "RM18-one-sided-bias: bias 0.0068 to 0.0121, margin 0.0072, SE ratio 0.9671",
        "",
    ),
    (
        "canonical-multi-arm-drtmle",
        "property",
        "double_robust_contraction/outcome_correct_n4000",
        "D02",
        ("point",),
        LIMIT,
        "RM18-boundary: coverage 0.8988 to 0.9542, bias 0.000900",
        "",
    ),
    (
        "canonical-multi-arm-drtmle",
        "property",
        "double_robustness/treatment_correct",
        "D02",
        ("point",),
        LIMIT,
        "RM18-one-sided-bias: bias 0.0015 to 0.0072, margin 0.0068, SE ratio 0.9998",
        "",
    ),
    (
        "canonical-multi-arm-drtmle",
        "property",
        "interval_calibration/correctly_specified",
        "D02",
        ("wald",),
        LIMIT,
        "RM18-boundary: coverage 0.9300 to 0.9597, SE ratio 0.9258 to 1.0123",
        "",
    ),
    (
        "canonical-multi-arm-drtmle",
        "property",
        "root_n_and_efficiency/n_500",
        "D02",
        ("point", "wald"),
        LIMIT,
        "RM18-boundary: bias -0.000902, coverage 0.8965 to 0.9627, SE ratio 0.9888",
        "",
    ),
    (
        "composite-missing-drtmle",
        "truth",
        "cleverly-composite-drtmle/three_arm_mar_outcome_and_treatment/ey[high]",
        "D10.outcome",
        ("wald",),
        LIMIT,
        "composite-high-arm: bias -0.0054 to 0.0013, coverage 0.9225, SE ratio 0.9342",
        "",
    ),
    (
        "policy-point-mtp",
        "property",
        "interval_calibration/halve__correctly_specified",
        "T22",
        ("wald",),
        LIMIT,
        "mtp-point-calibration: coverage 0.9485 to 0.9713, SE ratio 1.0017 to 1.0886, empirical efficiency ratio 0.9202 to 1.0000, reported efficiency ratio 1.0003 to 1.0033",
        "",
    ),
    (
        "weighted-ltmle",
        "property",
        "interval_calibration/static__correctly_specified",
        "G03",
        ("wald",),
        LIMIT,
        "RM18-ordinary-weighted: coverage 0.9241 to 0.9499, SE ratio 0.9263 to 0.9985, empirical efficiency ratio 0.9855 to 1.0615, reported efficiency ratio 0.9783 to 0.9899",
        "",
    ),
    (
        "longitudinal-mtp",
        "property",
        "interval_calibration/categorical_mtp__correctly_specified",
        "G10.categorical",
        ("wald",),
        LIMIT,
        "mtp-longitudinal-limits: coverage 0.9283 to 0.9555, SE ratio 0.9432 to 1.0214, empirical efficiency ratio 1.0746 to 1.1643, reported efficiency ratio 1.0948 to 1.1006",
        "",
    ),
    (
        "longitudinal-sdr",
        "property",
        "sequential_double_robustness/both_correct__n_2000",
        "G23.in_sample",
        ("point",),
        LIMIT,
        "X39-below-tail-size: the Wald interval is validated only at n of at least twice the "
        "exact-law tail size of the quantity. At n = 2,000, below the tail size 2,326 of "
        "ate_regimen[always vs never], coverage is 0.913; bias 0.000011 to 0.0112, SE ratio "
        "0.9459",
        "",
    ),
    (
        "weighted-ltmle-crossfit",
        "property",
        "interval_calibration/static__correctly_specified",
        "G04",
        ("wald",),
        LIMIT,
        "RM18-fixed-weights: coverage 0.9278 to 0.9529, SE ratio 0.9430 to 1.0203, empirical efficiency ratio 1.0195 to 1.1006, reported efficiency ratio 1.0333 to 1.0442",
        "",
    ),
    (
        "point-treatment-survival",
        "property",
        "interval_calibration/weighted_t5__correctly_specified",
        "G14.survival",
        ("wald",),
        LIMIT,
        "X13-finite-sample: coverage 0.9421 to 0.9689, SE ratio 0.9807 to 1.0762, empirical efficiency ratio 0.9300 to 1.0204, reported efficiency ratio 1.0000 to 1.0015",
        "",
    ),
    (
        "point-treatment-survival-crossfit",
        "property",
        "interval_calibration/three_arm_t3__correctly_specified",
        "G17.survival",
        ("wald",),
        LIMIT,
        "X13-finite-sample: coverage 0.9421 to 0.9689, SE ratio 0.9650 to 1.0560, empirical efficiency ratio 1.0101 to 1.1085, reported efficiency ratio 1.0592 to 1.0764",
        "",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/binary_active/ate",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/binary_active/ey0",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/binary_active/ey1",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/binary_active/or",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/binary_active/paf",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/binary_active/par",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/binary_active/rr",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_active/ate[1 vs 0]",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_active/ate[2 vs 0]",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_active/ey[1]",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_active/ey[2]",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_active/or[1 vs 0]",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_active/or[2 vs 0]",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_active/rr[1 vs 0]",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_active/rr[2 vs 0]",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "generated_design/binary_active__estimated",
        "C05.binary",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "generated_design/binary_active__oracle_design",
        "C05.binary",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "generated_design/three_arm_active__estimated",
        "C05.binary",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "generated_design/three_arm_active__oracle_design",
        "C05.binary",
        ("point",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "interval_calibration/binary_active__correctly_specified",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "interval_calibration/binary_repeats__correctly_specified",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "interval_calibration/binary_weighted__correctly_specified",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "interval_calibration/three_arm_active__correctly_specified",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "root_n_and_efficiency/n_2000",
        "C05.binary",
        ("point", "wald"),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "root_n_and_efficiency/n_500",
        "C05.binary",
        ("point", "wald"),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "root_n_and_efficiency/n_8000",
        "C05.binary",
        ("point", "wald"),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "simultaneous_coverage/three_arm_active__simultaneous_band",
        "C05.binary",
        ("band",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm",
        "property",
        "type_i_error/sharp_null",
        "C05.binary",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/missing_outcome/ate",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/missing_outcome/ey0",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/missing_outcome/ey1",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/missing_outcome/or",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/missing_outcome/rr",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/missing_treatment/ate",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/missing_treatment/ey0",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/missing_treatment/ey1",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/missing_treatment/or",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/missing_treatment/rr",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/strata/ate",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/strata/ate[S=0]",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/strata/ey0",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/strata/ey1",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_missing/ate[1 vs 0]",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_missing/ate[2 vs 0]",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_missing/ey[1]",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_missing/ey[2]",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_missing/or[1 vs 0]",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_missing/or[2 vs 0]",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "truth",
        "cleverly-ctmle-oat-per-arm/three_arm_missing/rr[1 vs 0]",
        "C06.strata",
        ("wald",),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "property",
        "root_n_and_efficiency/n_2000",
        "C06.strata",
        ("point", "wald"),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "property",
        "root_n_and_efficiency/n_4000",
        "C06.strata",
        ("point", "wald"),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "ctmle-oat-per-arm-strata-missing",
        "property",
        "root_n_and_efficiency/n_8000",
        "C06.strata",
        ("point", "wald"),
        WITHHELD,
        "",
        "Q1",
    ),
    (
        "default-simultaneous-bands",
        "property",
        "simultaneous_coverage/categorical_ltmle__simultaneous_band",
        "G08.in_sample",
        ("band",),
        EXPERIMENTAL,
        "",
        "",
    ),
    (
        "default-simultaneous-bands",
        "property",
        "simultaneous_coverage/cde_z0__simultaneous_band",
        "T30",
        ("band",),
        EXPERIMENTAL,
        "",
        "",
    ),
    (
        "full-refit-bootstrap-and-derived-contrasts",
        "property",
        "interval_calibration/boot_ate_clustered__correctly_specified",
        "T01.binary",
        ("bootstrap",),
        EXPERIMENTAL,
        "",
        "Q6",
    ),
    (
        "full-refit-bootstrap-and-derived-contrasts",
        "property",
        "interval_calibration/boot_ate_crossfit__correctly_specified",
        "T01.binary",
        ("bootstrap",),
        EXPERIMENTAL,
        "",
        "",
    ),
    (
        "full-refit-bootstrap-and-derived-contrasts",
        "property",
        "interval_calibration/boot_ey_crossfit__correctly_specified",
        "T01.binary",
        ("bootstrap",),
        EXPERIMENTAL,
        "",
        "",
    ),
    (
        "parametric-gformula",
        "property",
        "interval_calibration/nice_g1_treat_all__correctly_specified",
        "G29.g1",
        ("wald",),
        LIMIT,
        "X45-finite-sample: coverage 0.9305 to 0.9552, SE ratio 0.9259 to 1.0000",
        "",
    ),
    (
        "longitudinal-incremental-dropout",
        "property",
        "interval_calibration/competing_contrast_x2_h3__correctly_specified",
        "G34.competing",
        ("wald",),
        LIMIT,
        "X19-competing-calibration: coverage 0.9491 to 0.9681, SE ratio 1.0124 to 1.0830, empirical efficiency ratio 0.9239 to 0.9884, reported efficiency ratio 1.0005 to 1.0007",
        "",
    ),
)

#: X40 (continuous-policy validation). The owner chose ``experimental`` with the measured number
#: (the RM42b measured-shortfall standard) for the four red price_down cells of the five-node
#: price study on 2026-10-16. Since the regeneration under the shipped intervals (Fix-9) the two
#: level cells pass on the logit interval, so the two contrast cells remain. To flip it to a stated
#: limit, set this to ``LIMIT``. Then move each sentence of
#: ``SHORTFALLS`` for ``G39.ltmle.tau5`` and ``G39.sdr.tau5`` in
#: ``src/cleverly/_support_families/_mtp.py`` to ``MEASURED_LIMITS`` under the same row id, with
#: the text of ``_PRICE_DOWN_LIMIT``.
_X40_PRICE_DOWN: Choice = EXPERIMENTAL
_PRICE_DOWN_LIMIT = {
    "G39.ltmle.tau5": "mtp-pricing-calibration: coverage 0.9200, SE ratio 0.9310",
    "G39.sdr.tau5": "mtp-pricing-calibration: coverage 0.9230, SE ratio 0.9339",
}
_X40_PRICING: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = (
    *(
        (
            "mtp-pricing",
            "truth",
            f"cleverly-mtp-pricing/{scenario}/{estimand}",
            row,
            ("wald",),
            _X40_PRICE_DOWN,
            _PRICE_DOWN_LIMIT[row] if _X40_PRICE_DOWN == LIMIT else "",
            "X40",
        )
        for scenario, row in (
            ("pricing_ltmle_tau5", "G39.ltmle.tau5"),
            ("pricing_sdr_tau5", "G39.sdr.tau5"),
        )
        for estimand in ("ate_regimen[price_down vs natural_prices]",)
    ),
    # The learned-density arms read conservative intervals and a coverage above nominal, so the
    # decision is a stated limit.
    (
        "mtp-pricing",
        "property",
        "interval_calibration/up_learned_density_tau2__correctly_specified",
        "G40.tau2",
        ("wald",),
        LIMIT,
        "mtp-pricing-learned-density: coverage 0.9445 to 0.9683, SE ratio 0.9878 to 1.0786",
        "",
    ),
    (
        "mtp-pricing",
        "property",
        "interval_calibration/up_learned_density_tau3__correctly_specified",
        "G40.tau3",
        ("wald",),
        LIMIT,
        "mtp-pricing-learned-density: coverage 0.9383 to 0.9635, SE ratio 1.0000 to 1.0867",
        "",
    ),
)

#: X40 S1 (``mtp-boundaries``). The ``p4_sdr`` calibration cell is a declared ``reporting`` arm
#: at n = 4,000. The ``boundaries_ltmle`` p4 truth rows pass at the n = 5,000 primary, so they
#: have no line here.
_X40_BOUNDARIES: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = (
    (
        "mtp-boundaries",
        "property",
        "interval_calibration/p4_sdr__correctly_specified",
        "G24.mtp.in_sample",
        ("wald",),
        EXPERIMENTAL,
        "",
        "X40",
    ),
)

#: X39 (``long-horizon-sdr``). The one red row is a reporting Wald truth row of the three-level
#: switch regimen at n = 72,000, below the tail size of its quantity. No interval is gated there:
#: the gated BCa row of the quantity is in ``sdr_categorical_k5_static``. The owner reads a
#: finite-sample effect and no defect, so the decision is a stated limit with the measured number.
_X39: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = (
    (
        "long-horizon-sdr",
        "truth",
        "cleverly-long-horizon-sdr/sdr_categorical_k5_switch/ey_regimen[switch]",
        "G46.sdr.sdr_categorical_k5",
        ("wald",),
        LIMIT,
        "X39-below-tail-size: the Wald interval is validated only at n of at least twice the "
        "exact-law tail size of the quantity. At n = 72,000, below the tail size 134,244 of "
        "ey_regimen[switch], coverage is 0.9133; bias -0.0015 to 0.0038, SE ratio 0.9624",
        "",
    ),
)

#: The red cells of ``adaptive-iptw`` (X21): the three flexible-learner cells, which are
#: experimental. A gradient-boosting mechanism is outside the configuration of the row: the key
#: reads the learner family, so a boosted fit matches no row and no shortfall labels the row
#: (``NO_SHORTFALL``). Every other cell passes at the family-wise sizes of Fix-7 part E.
_ADAPTIVE_IPTW: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = (
    (
        "adaptive-iptw",
        "property",
        "bias/ate__flexible",
        "AI.points.cross_fit",
        ("point",),
        EXPERIMENTAL,
        "",
        "",
    ),
    (
        "adaptive-iptw",
        "property",
        "bias/ey0__flexible",
        "AI.points.cross_fit",
        ("point",),
        EXPERIMENTAL,
        "",
        "",
    ),
    (
        "adaptive-iptw",
        "property",
        "bias/ey1__flexible",
        "AI.points.cross_fit",
        ("point",),
        EXPERIMENTAL,
        "",
        "",
    ),
)

#: X121 (b2): the in-sample learned arm of ``point-shift-learned-density``. Its row is the
#: cross-fitted one, and an in-sample fit that learns its density matches no row, so the red
#: cell sits outside the row's configuration and adds no shortfall to it.
_X121: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = (
    (
        "point-shift-learned-density",
        "truth",
        "cleverly-point-shift-learned-density/shift_law/"
        "in_sample_learned: ate_policy[+1.0 uncapped vs current practice]",
        "T-point-shift-learned-density",
        ("wald",),
        EXPERIMENTAL,
        "",
        "",
    ),
)

#: X94 part D (``deep-ltmle-stack``): the red rows of the stacked Deep LTMLE initial, which the
#: owner's declaration (plans ``rows/X94/sd-declaration.md`` section 4a) registers with each limit
#: stated on row ``G68``: the conservative SE at the always-treat risks and the learner-remainder
#: bias, which the 1,000-fit primary phase reads on three rows.
_X94_STACK_TRUTH = "cleverly-deep-ltmle-stack/deep_ltmle_stack_survival/"
_X94_STACK: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = (
    (
        "deep-ltmle-stack",
        "property",
        "interval_calibration/risk_always_t3__stacked_initial",
        "G68",
        ("wald",),
        LIMIT,
        "X94-stack-conservative-se: coverage 0.9548 to 0.9712, SE ratio 1.0277 to 1.0903",
        "",
    ),
    (
        "deep-ltmle-stack",
        "property",
        "interval_calibration/risk_always_t5__stacked_initial",
        "G68",
        ("wald",),
        LIMIT,
        "X94-stack-conservative-se: coverage 0.9520 to 0.9689, SE ratio 1.0234 to 1.0858",
        "",
    ),
    (
        "deep-ltmle-stack",
        "property",
        "standardized_bias/ate_t5__stacked_initial",
        "G68",
        ("point",),
        LIMIT,
        "X94-stack-learner-remainder: bias 0.0044 to 0.0066, margin 0.0063",
        "",
    ),
    (
        "deep-ltmle-stack",
        "truth",
        f"{_X94_STACK_TRUTH}ate_regimen[always vs never @ t=3]",
        "G68",
        ("point",),
        LIMIT,
        "X94-stack-learner-remainder: bias 0.0026 to 0.0058, coverage 0.9530, SE ratio 1.0182",
        "",
    ),
    (
        "deep-ltmle-stack",
        "truth",
        f"{_X94_STACK_TRUTH}ate_regimen[always vs never @ t=5]",
        "G68",
        ("point",),
        LIMIT,
        "X94-stack-learner-remainder: bias 0.0036 to 0.0079, coverage 0.9350, SE ratio 0.9760",
        "",
    ),
    (
        "deep-ltmle-stack",
        "truth",
        f"{_X94_STACK_TRUTH}risk_regimen[always @ t=5]",
        "G68",
        ("point",),
        LIMIT,
        "X94-stack-learner-remainder: bias 0.0015 to 0.0041, coverage 0.9440, SE ratio 1.0271",
        "",
    ),
)

#: The X151 F1+F5 regeneration's positive red rows (2026-12-12). The owner chose on 2026-12-13 to
#: ship the sparse-arm leverage correction as it was and fix its over-width in 0.2.12. The 0.2.12
#: reruns gave each cell that stays red its own owner. The stratified DR-TMLE leg was not rerun,
#: because the smaller factor leaves it red (tests/canonical/recorded-before.md). Each interval over-covers, so each row keeps
#: its label with the measured numbers as a stated limit.
_X151_F5: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = (
    (
        "canonical-stratified-drtmle",
        "paired",
        "stratified_both_correct/ate[V=2]",
        "D03",
        ("wald",),
        LIMIT,
        "X8-drtmle-small-stratum: the paired calibration leg at stratum V=2 reads a calibration excess bound of 0.0618 against 0.0500 at resolution 0.0725, underpowered; the estimate difference is -0.0011 to 0.0015 within 0.0083 and the coverage difference bound 0",
        "",
    ),
    # Eric accepted the X315 limits on 2026-12-24. These ten rows retain their labels.
    (
        "canonical-multi-arm-tmle",
        "truth",
        "cleverly-multi-arm-tmle/multi_arm_binary/ate[medium vs high]",
        "T08",
        ("wald",),
        LIMIT,
        "Accepted limit (X315-calibrated-variance): the interval of the medium against high contrasts and of the low against high risk ratio is conservative with the variance read at the calibrated propensity: coverage 0.9662 to 0.9712, SE ratio 1.1190 to 1.1261, with 99% upper ends to 1.2031, past the 1.2 bound",
        "",
    ),
    (
        "canonical-multi-arm-tmle",
        "truth",
        "cleverly-multi-arm-tmle/multi_arm_binary/or[medium vs high]",
        "T08",
        ("wald",),
        LIMIT,
        "Accepted limit (X315-calibrated-variance): the interval of the medium against high contrasts and of the low against high risk ratio is conservative with the variance read at the calibrated propensity: coverage 0.9662 to 0.9712, SE ratio 1.1190 to 1.1261, with 99% upper ends to 1.2031, past the 1.2 bound",
        "",
    ),
    (
        "canonical-multi-arm-tmle",
        "truth",
        "cleverly-multi-arm-tmle/multi_arm_binary/rr[low vs high]",
        "T08",
        ("wald",),
        LIMIT,
        "Accepted limit (X315-calibrated-variance): the interval of the medium against high contrasts and of the low against high risk ratio is conservative with the variance read at the calibrated propensity: coverage 0.9662 to 0.9712, SE ratio 1.1190 to 1.1261, with 99% upper ends to 1.2031, past the 1.2 bound",
        "",
    ),
    (
        "canonical-multi-arm-tmle",
        "truth",
        "cleverly-multi-arm-tmle/multi_arm_binary/rr[medium vs high]",
        "T08",
        ("wald",),
        LIMIT,
        "Accepted limit (X315-calibrated-variance): the interval of the medium against high contrasts and of the low against high risk ratio is conservative with the variance read at the calibrated propensity: coverage 0.9662 to 0.9712, SE ratio 1.1190 to 1.1261, with 99% upper ends to 1.2031, past the 1.2 bound",
        "",
    ),
    (
        "case-control-known-prevalence",
        "property",
        "interval_calibration/case_control_design_i_j1_ey0__gated",
        "T-case-control.design-i",
        ("wald",),
        LIMIT,
        "Accepted limit (X315-calibrated-variance): design I's interval is conservative for the mean under no treatment and the risk ratio, with the variance read at the calibrated propensity: coverage 0.9569 to 0.9614, SE ratio 1.0436 to 1.0647, with 99% upper ends to 1.0975, past the 1.07 bound",
        "",
    ),
    (
        "case-control-known-prevalence",
        "property",
        "interval_calibration/case_control_design_i_j1_rr__gated",
        "T-case-control.design-i",
        ("wald",),
        LIMIT,
        "Accepted limit (X315-calibrated-variance): design I's interval is conservative for the mean under no treatment and the risk ratio, with the variance read at the calibrated propensity: coverage 0.9569 to 0.9614, SE ratio 1.0436 to 1.0647, with 99% upper ends to 1.0975, past the 1.07 bound",
        "",
    ),
    (
        "case-control-known-prevalence",
        "property",
        "interval_calibration/case_control_design_i_j3_ey0__gated",
        "T-case-control.design-i",
        ("wald",),
        LIMIT,
        "Accepted limit (X315-calibrated-variance): design I's interval is conservative for the mean under no treatment and the risk ratio, with the variance read at the calibrated propensity: coverage 0.9569 to 0.9614, SE ratio 1.0436 to 1.0647, with 99% upper ends to 1.0975, past the 1.07 bound",
        "",
    ),
    (
        "two-phase-tmle",
        "property",
        "interval_calibration/augmented_booster_case_cohort__gated",
        "T-two-phase-tmle.case-cohort.fitted",
        ("wald",),
        LIMIT,
        "Accepted limit (X315-calibrated-variance): the case-cohort ATE's interval on the fitted routes is conservative with the variance read at the calibrated propensity: coverage 0.9700 to 0.9725, SE ratio 1.0380 to 1.0394, with 99% upper ends to 1.0715, past the 1.07 bound",
        "",
    ),
    (
        "two-phase-tmle",
        "property",
        "interval_calibration/augmented_declared_case_cohort__gated",
        "T-two-phase-tmle.case-cohort.declared",
        ("wald",),
        LIMIT,
        "Accepted limit (X315-calibrated-variance): the case-cohort ATE's interval on the declared route is conservative with the variance read at the calibrated propensity: coverage 0.9700, SE ratio 1.0391, with a 99% upper end of 1.0722, past the 1.07 bound",
        "",
    ),
    (
        "two-phase-tmle",
        "property",
        "interval_calibration/augmented_parametric_case_cohort__gated",
        "T-two-phase-tmle.case-cohort.fitted",
        ("wald",),
        LIMIT,
        "Accepted limit (X315-calibrated-variance): the case-cohort ATE's interval on the fitted routes is conservative with the variance read at the calibrated propensity: coverage 0.9700 to 0.9725, SE ratio 1.0380 to 1.0394, with 99% upper ends to 1.0715, past the 1.07 bound",
        "",
    ),
    (
        "ctmle-oat-per-arm-parametric",
        "property",
        "interval_calibration/kappa_cubic__ey0__corrected",
        "C11.binary",
        ("wald",),
        LIMIT,
        "X313-held-factor: the arm-0 mean's interval on the U-shaped law with the cubic basis is conservative where the leverage factor is held at 3: coverage 0.9607, SE ratio 1.0715 (99% interval 1.0572 to 1.0862), past the 1.07 bound",
        "",
    ),
)

#: The cells of ``clustered-site-composition`` where a tenth of the clusters respond (X238): each
#: is a stated limit of the row that covers its design (Eric, 2026-12-22). The last two turned red later,
#: in the rerun with the clustered arm rule (X313), and fall under the same stated limits.
_X238: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = tuple(
    (
        "clustered-site-composition",
        "property",
        f"few_cluster_reference/{cell}__reported_interval",
        row,
        ("wald_t",),
        LIMIT,
        MEASURED_LIMITS[row][0],
        "",
    )
    for cell, row in (
        ("in_sample-ate__rare_unequal__j26", "T11.in_sample"),
        ("in_sample-ey1__rare_unequal__j26", "T11.in_sample"),
        ("in_sample-ey1__rare_unequal__j52", "T11.in_sample"),
        ("stacked-ate__rare_unequal__j26", "T11.stacked"),
        ("stacked-ey1__rare_unequal__j26", "T11.stacked"),
        ("in_sample-ey1__rare_equal__j26", "T11.in_sample"),
        ("stacked-ey1__rare_equal__j26", "T11.stacked"),
    )
)

#: The one red cell of ``clustered-arm-reference`` (X313): the ATT of cross-fitted fits at 24 clusters
#: treated as wholes. No row licenses such a fit, so it is experimental already. The row named is the
#: one that covers a clustered stacked fit at a design a registered study measured.
_X313: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = (
    (
        "clustered-arm-reference",
        "property",
        "clustered_arm_calibration/site24__att__shipped",
        "T11.stacked",
        ("wald_t",),
        EXPERIMENTAL,
        "",
        "",
    ),
)

#: The risk by the first visit in ``outcome-floor-targeting``: a short interval on about 20 events,
#: worth 13 under the inverse probability weights. Its pooled hazard fit matches no row, and the study
#: licenses only the two LTMLE price rows, so the entry stands on one of those.
#:
#: The cross-fitted cell of the overfitting pair in ``longitudinal-mtp`` passes its own rule. It is red
#: because the in-sample control of its family no longer fails.
_X337: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = (
    (
        "outcome-floor-targeting",
        "property",
        "outcome_floor/hazard_fitted__ey0_t1__auto",
        "G39.ltmle.tau5",
        ("wald",),
        EXPERIMENTAL,
        "",
        "",
    ),
    (
        "longitudinal-mtp",
        "property",
        "crossfit_overfitting/cross_fitted_mtp_ltmle",
        "G10.continuous_cross_fitted",
        ("wald",),
        EXPERIMENTAL,
        "",
        "",
    ),
)

#: The two hazard cells of ``projection-thin-cells`` that lose more intervals than its gate allows (X343). They
#: are working models of a hazard ``LTMLE``, which no row licenses. The row named is the one that lists the study.
_X343: tuple[tuple[str, str, str, str, tuple[str, ...], Choice, str, str], ...] = tuple(
    (
        "projection-thin-cells",
        "property",
        f"thin_projection_calibration/{cell}__{target}__corrected",
        "T49.known",
        (kind,),
        EXPERIMENTAL,
        "",
        "",
    )
    for cell, target, kind in (
        ("rows_hazard", "V", "wald_t"),
        ("rows_hazard", "a_V", "wald"),
        ("rows_competing", "V_1", "wald_t"),
        ("rows_competing", "a_V_1", "wald"),
        ("rows_competing", "V_2", "wald_t"),
        ("rows_competing", "a_V_2", "wald"),
    )
)

#: The committed decisions, one per positive red row.
DISPOSITIONS: Mapping[RedKey, Disposition] = {
    RedKey(slug, kind, key): Disposition(row, kinds, disposition, limit, flag)
    for slug, kind, key, row, kinds, disposition, limit, flag in (
        *_TABLE,
        *_X40_PRICING,
        *_X40_BOUNDARIES,
        *_ADAPTIVE_IPTW,
        *_X39,
        *_X121,
        *_X94_STACK,
        *_X151_F5,
        *_X238,
        *_X313,
        *_X337,
        *_X343,
    )
}

#: The owner's answer for each flagged key (RM42b-progress.md, "Eric's answers", 2026-10-15).
DECISIONS: Mapping[RedKey, str] = {
    key: (
        "Q1: keep the withheld status; the row prints its reason and a point estimate only"
        if entry.flag == "Q1"
        else (
            "X40: experimental, with the measured number in the reason (the owner's recommended "
            "default, pending his confirmation)"
            if entry.flag == "X40"
            else "Q6: experimental, with the measured number in the reason"
            + (" (F27: supported inside C3, refused outside)" if "learned-rule" in key.slug else "")
        )
    )
    for key, entry in DISPOSITIONS.items()
    if entry.flag
}

#: The experimental lines whose licensing row has no ``shortfalls`` sentence, each with the
#: reason. A shortfall labels every fit of its row. These cells lie where the key cannot see
#: them, or outside the configuration of the row, so a row-wide label would be wrong.
NO_SHORTFALL: Mapping[RedKey, str] = {
    **{
        key: "the cell fixes one inconsistent nuisance, which the key of the fit cannot read"
        for key, entry in DISPOSITIONS.items()
        if entry.disposition == EXPERIMENTAL and entry.row.startswith("D0")
    },
    **{
        key: "the cell is a cross-fitted or clustered bootstrap, outside the configuration of the row"
        for key, entry in DISPOSITIONS.items()
        if entry.row == "T01.binary" and entry.disposition == EXPERIMENTAL
    },
    **{
        key: "the cell is the two-branch plan p4 under SDR with heavy cumulative ratios, which "
        "the key of the fit cannot read; the SDR caveat of longitudinal-tmle.md states the measured reading"
        for key, entry in DISPOSITIONS.items()
        if key.slug == "mtp-boundaries" and key.kind == "property"
    },
    **{
        key: "the cell fits a gradient-boosting mechanism, outside the configuration of the row: "
        "the key reads the mechanism learner family, and a boosted fit matches no row"
        for key, entry in DISPOSITIONS.items()
        if key.slug == "adaptive-iptw" and entry.disposition == EXPERIMENTAL
    },
    **{
        key: "the cell fits the density in sample, outside the configuration of the row: the row "
        "is cross-fitted, and an in-sample fit that learns its density matches no row"
        for key in DISPOSITIONS
        if key.slug == "point-shift-learned-density"
    },
    **{
        key: "the cell is the ATT of a clustered fit, an estimand outside the configuration of the "
        "row: the row holds the arm means and their contrasts, and a clustered ATT matches no row"
        for key in DISPOSITIONS
        if key.slug == "clustered-arm-reference"
    },
    **{
        key: "the cell fits one pooled hazard over six visits, outside the configuration of the "
        "row: the row holds a five-node price policy, and the hazard fit matches no row"
        for key in DISPOSITIONS
        if key.slug == "outcome-floor-targeting"
    },
    **{
        key: "the cell passes its own rule and is red through the in-sample control of its family, "
        "so it measures no shortfall of the row; the row's calibration cells carry its interval"
        for key in DISPOSITIONS
        if key.slug == "longitudinal-mtp" and key.key.startswith("crossfit_overfitting/")
    },
    **{
        key: "the cell is a working model of a hazard LTMLE, outside the configuration of the row, which "
        "is a point-treatment projection"
        for key in DISPOSITIONS
        if key.slug == "projection-thin-cells"
    },
    **{
        key: "the cell measures a hypothesis test, and the label has no test kind; the row's "
        "coverage cells carry its interval limit"
        for key, entry in DISPOSITIONS.items()
        if entry.disposition == EXPERIMENTAL and key.key.startswith(("type_i_error/", "power/"))
    },
}

#: The studies that name the rows where the red row's own study is exempt from the support rows.
ROW_STUDY: Mapping[str, tuple[str, ...]] = {
    "clustered-arm-reference": ("clustered-few-cluster-tmle",),
    "clustered-site-composition": ("clustered-few-cluster-tmle",),
}


def kinds_of(positive: PositiveRow) -> tuple[str, ...]:
    """The kinds of inference one positive red row measures (plan section 6.2).

    Parameters
    ----------
    positive : PositiveRow
        The red row.

    Returns
    -------
    tuple of str
        Kinds in the order point, wald, wald_t, band, bootstrap. A property family with
        no rule gives an empty tuple, so the draft shows the gap.
    """
    key = positive.red.key
    if key.kind == "paired":
        return ("wald",)
    if key.kind == "truth":
        legs = {_THEORY_LEGS[leg] for leg in positive.failed_legs if leg in _THEORY_LEGS}
        return tuple(kind for kind in ("point", "wald") if kind in legs) or ("point", "wald")
    family, _, cell = key.key.partition("/")
    if family in _WALD_CALIBRATION_FAMILIES:
        if cell.startswith("boot_"):
            return ("bootstrap",)
        t_reference = key.slug in T_REFERENCE_SLUGS or key.key in T_REFERENCE_CELLS.get(
            key.slug, frozenset()
        )
        return ("wald_t",) if t_reference else ("wald",)
    if family in ("few_cluster_reference", "clustered_inference"):
        return ("wald_t", "wald")
    if family == "simultaneous_coverage":
        return ("band",)
    if family == "root_n_and_efficiency":
        return ("point", "wald")
    if family in _POINT_FAMILIES:
        return ("point",)
    # The overfitting pair compares the coverage and the SE ratio of a cross-fitted Wald interval.
    if family in ("type_i_error", "power", "crossfit_overfitting"):
        return ("wald",)
    return ()


def _default(positive: PositiveRow) -> tuple[str, str, str]:
    """The default disposition, limit and flag of one positive red row."""
    owner, key = positive.owner, positive.red.key
    if owner in ("F18", "F19"):
        return WITHHELD, "", "Q1"
    if owner in LIMIT_OWNERS:
        return SUPPORTED_WITH_LIMIT, f"{owner}: {positive.red.measured}", ""
    if owner == "X20-bootstrap":
        if "clustered" in key.key:
            return EXPERIMENTAL, "", "X20 clustered cell: coverage 0.912 to 0.934"
        return EXPERIMENTAL, "", ""
    if owner in FLAGGED_EXPERIMENTAL:
        return EXPERIMENTAL, "", f"{owner}: {FLAGGED_EXPERIMENTAL[owner]}"
    return EXPERIMENTAL, "", f"no default for owner {owner or 'none'}"


def draft_entries(
    positives: Iterable[PositiveRow], rows: Iterable[tuple[str, frozenset[str], Sequence[str]]]
) -> list[DraftEntry]:
    """The default decision of each positive red row.

    Parameters
    ----------
    positives : iterable of PositiveRow
        The positive red rows.
    rows : iterable of tuple
        Each support row as ``(id, kinds, evidence)``.

    Returns
    -------
    list of DraftEntry
        One entry per red row, in the order given. The candidates are the rows that name the
        study and list every kind the red row measures. A withheld status applies to any row of
        the study, so its candidates ignore the kinds.
    """
    table = list(rows)
    entries = []
    for positive in positives:
        kinds = kinds_of(positive)
        disposition, limit, flag = _default(positive)
        if not kinds:
            flag = (flag + "; " if flag else "") + "no kind rule for this property family"
        slug = positive.red.key.slug
        candidates = tuple(
            row_id
            for row_id, row_kinds, evidence in table
            if slug in evidence and (disposition == WITHHELD or set(kinds) <= row_kinds)
        )
        if not candidates:
            flag = (flag + "; " if flag else "") + "no row of the study lists these kinds"
        entries.append(
            DraftEntry(
                positive.red.key, kinds, disposition, limit, flag, candidates, positive.owner
            )
        )
    return entries


def positive_red_rows() -> list[PositiveRow]:
    """Every positive red row of the committed verdict tables.

    Returns
    -------
    list of PositiveRow
        Property rows with the role ``positive``, truth rows of an implementation that starts
        with ``cleverly``, and paired rows, across the registered studies.
    """
    from cleverly._support_rows import EXEMPT_STUDIES
    from tests.studies.evidence.red_cells import OWNERS, frames, red_rows
    from tests.studies.evidence.registry import registered

    found: list[PositiveRow] = []
    for record in registered():
        if record.slug in EXEMPT_STUDIES and record.slug not in ROW_STUDY:
            # An exempt study licenses no support row, so its red rows bear on no row's
            # disposition. ``ROW_STUDY`` names the exempt studies whose rows still do.
            continue
        tables = frames(record)
        performance = tables["performance"].set_index(["implementation", "scenario", "estimand"])
        for red in red_rows(record, tables):
            kind = red.key.kind
            positive = (
                (kind == "property" and red.role == "positive")
                or (kind == "truth" and red.role.startswith("cleverly"))
                or kind == "paired"
            )
            if not positive:
                continue
            legs: tuple[str, ...] = ()
            if kind == "truth":
                row = performance.loc[tuple(red.key.key.split("/"))]
                legs = tuple(leg for leg in _THEORY_LEGS if leg in row and not bool(row[leg]))
            found.append(PositiveRow(red, OWNERS.get(red.key, ""), legs))
    return found


def render_draft(entries: Sequence[DraftEntry]) -> str:
    """The draft as Markdown, with the flagged lines marked.

    Parameters
    ----------
    entries : sequence of DraftEntry
        The draft entries.

    Returns
    -------
    str
        A counts block and one table row per entry. A flagged line starts with ``FLAG``.
    """
    by_disposition = Counter(entry.disposition for entry in entries)
    flagged = [entry for entry in entries if entry.flag]
    lines = [
        "# B4 draft: dispositions of the positive red rows",
        "",
        f"Entries: {len(entries)}. Flagged: {len(flagged)}. "
        f"With no candidate row: {sum(1 for entry in entries if not entry.candidates)}.",
        "",
        *(f"- {name}: {count}" for name, count in sorted(by_disposition.items())),
        "",
        "| flag | study | row key | kinds | owner | disposition | candidate rows | limit |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        cells = (
            f"FLAG: {entry.flag}" if entry.flag else "",
            entry.key.slug,
            f"{entry.key.kind}: {entry.key.key}",
            ", ".join(entry.kinds) or "none",
            entry.owner,
            entry.disposition,
            ", ".join(entry.candidates) or "none",
            entry.limit,
        )
        lines.append("| " + " | ".join(re.sub(r"[|\n]", "/", cell) for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """The command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        The parser of ``python -m tests.studies.evidence.support_dispositions``.
    """
    parser = argparse.ArgumentParser(
        prog="python -m tests.studies.evidence.support_dispositions",
        description=(
            "Print the draft disposition of each positive red row of the validation ledger. "
            "The script reads the committed verdict tables and the support rows. It runs no "
            "study."
        ),
    )
    parser.add_argument(
        "--draft",
        action="store_true",
        required=True,
        help="print the draft entries, with the flagged lines marked",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write the draft to this file (default: standard out)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Print the draft.

    Parameters
    ----------
    argv : sequence of str or None, default None
        The arguments. ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        The exit status, ``0``.
    """
    args = build_parser().parse_args(argv)
    from cleverly._support import registered_rows

    rows = [(row.id, row.kinds, row.evidence) for row in registered_rows()]
    text = render_draft(draft_entries(positive_red_rows(), rows))
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
