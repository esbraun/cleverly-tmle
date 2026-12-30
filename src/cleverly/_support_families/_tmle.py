"""The support rows ``T`` of ordinary TMLE and CV-TMLE."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Final

from .._design_width import StudiedDesign
from .._support import Kind, SupportRow
from ._build import (
    _RULE_INTERVAL_LIMIT,
    _RULE_LABELS,
    _WALD,
    _WALD_T,
    BINARY,
    BOUNDED,
    CONTINUOUS,
    RatioCell,
    _arm_measured,
    _band,
    _merged,
    _rule_newton_limit,
    _t_band,
    point_row,
    rows_over,
)

_ALL_ARM = ("P1", "P2", "P3", "P4")


POINT_RATIOS: Final[dict[str, RatioCell]] = {
    "T01.binary": RatioCell("canonical-tmle", "binary"),
    "T02.binary": RatioCell("five-fold-cvtmle", "binary", stacked=True),
    "T05.binary": RatioCell("repeated-crossfit-tmle", "binary", stacked=True, repeats=3, folds=5),
    "T06": RatioCell("weighted-tmle", "binary_biased_sample"),
    "T08": RatioCell("canonical-multi-arm-tmle", "multi_arm_binary", arms=3),
    # normal_reference scored the actual plugin interval (which can use t). Neither
    # the fixed J-2 diagnostic nor the iid control measures the cluster procedure.
    "T12": RatioCell(
        "clustered-in-sample-tmle", "few_cluster_reference", procedure="normal_reference"
    ),
    "T26.binary": RatioCell(
        "stacked-mar-arm-indexed-cvtmle", "binary_mar_two_arm_stacked", stacked=True
    ),
    "T26.three_arm": RatioCell(
        "stacked-mar-arm-indexed-cvtmle", "binary_mar_three_arm_stacked", stacked=True, arms=3
    ),
    "T30": RatioCell("cde-tmle", "binary_cde_z0_mar"),
    "T31": RatioCell("known-treatment-mechanism", "binary_q_correct"),
}


def _t_rows() -> tuple[SupportRow, ...]:
    """Ordinary TMLE (``T`` rows)."""
    boot: frozenset[Kind] = frozenset({"point", "wald", "bootstrap", "derived"})
    rows: list[SupportRow] = []
    rows += rows_over(
        point_row("T01", ["canonical-tmle"], families=_ALL_ARM, cells=["binary", "continuous"]),
        "outcome",
        {"binary": BINARY, "continuous": CONTINUOUS},
    )
    rows[1] = replace(
        rows[1],
        limits=(
            *rows[1].limits,
            "The canonical continuous study used a bounded Beta outcome "
            "without declared bounds. It gives no assurance about unseen extremes.",
        ),
    )
    # The full-refit bootstrap cell is the binary ATE of the in-sample ordinary fit.
    rows[0] = replace(
        rows[0],
        kinds=boot,
        evidence=("canonical-tmle", "full-refit-bootstrap-and-derived-contrasts"),
        cells=("binary", "boot_ate_point_tmle"),
        # The bootstrap cell fits the ATE, which is the P1 family. A risk ratio, an odds ratio,
        # an ATT or ATC and a PAR or PAF fit read the bootstrap as experimental.
        kind_families=(("bootstrap", frozenset({"P1"})),),
    )
    rows += rows_over(
        point_row(
            "T02",
            ["canonical-cvtmle", "five-fold-cvtmle"],
            families=_ALL_ARM,
            splitting=("stacked",),
            cells=["binary", "continuous"],
        ),
        "outcome",
        {"binary": BINARY, "continuous": BOUNDED},
    )
    # The default-band study fits ``TMLE()`` with its default splitting on the binary law, and
    # reads the band that fit publishes.
    rows[-2] = replace(
        rows[-2],
        evidence=(*rows[-2].evidence, "default-simultaneous-bands"),
        kinds=rows[-2].kinds | {"band"},
        cells=(*rows[-2].cells, "default_fit"),
        band_requirement=(frozenset({"ate", "att", "atc", "ey1", "ey0", "rr", "or"}), 0.05),
    )
    rows += rows_over(
        point_row(
            "T03",
            ["fold-evaluated-cvtmle"],
            families=("P1", "P3"),
            splitting=("fold_evaluated",),
            cells=["binary", "continuous"],
        ),
        "outcome",
        {"binary": BINARY, "continuous": BOUNDED},
    )
    # The cells of both rows are named by outcome, so the binary row cites its own. The
    # fold-targeted study also targets by fold and in two folds: T04 holds its fits, not this row.
    rows[-2] = replace(rows[-2], cells=("binary",))
    rows.append(
        point_row(
            "T04",
            ["fold-targeted-cvtmle"],
            families=("P1",),
            splitting=("fold_targeted_evaluated",),
            cells=["binary"],
            limits=[
                "The study compares the fit with zEpid on one binary-outcome law with complete "
                "data, and its property cells draw bounded outcomes.",
                "Every cross-fitted cell has two equal folds. The label does not check the number "
                "of folds, and more folds leave fewer rows for the update of each fold.",
            ],
            targets=_arm_measured(differences=((1, 0),)),
        )
    )
    rows += rows_over(
        point_row(
            "T05",
            ["repeated-crossfit-tmle"],
            families=_ALL_ARM,
            splitting=("stacked", "repeated"),
            cells=["binary", "continuous"],
        ),
        "outcome",
        {"binary": BINARY, "continuous": BOUNDED},
    )
    rows.append(
        point_row(
            "T06",
            ["weighted-tmle"],
            families=("P1", "P2"),
            weighting="fixed",
            cells=["binary_biased_sample"],
        )
    )
    rows.append(
        point_row(
            "T07",
            ["learned-weighted-tmle"],
            families=("P1",),
            outcome=CONTINUOUS,
            weighting="fixed",
            options={"fluctuation": "linear"},
            cells=["continuous_selected_weighted_nuisances"],
        )
    )
    rows.append(
        point_row(
            "T08",
            ["canonical-multi-arm-tmle"],
            families=("P1", "P2"),
            treatment=("arms3",),
            cells=["multi_arm_binary"],
        )
    )
    rows.append(
        point_row(
            "T09",
            ["clustered-tmle"],
            families=("P1",),
            splitting=("stacked",),
            dependence="clustered",
            cells=["clustered_binary"],
        )
    )
    rows += rows_over(
        point_row(
            "T10",
            ["clustered-unequal-cvtmle"],
            families=("P1",),
            splitting=("stacked",),
            dependence="clustered",
            cells=["unequal_noninformative", "unequal_informative"],
        ),
        "weighting",
        {"unweighted": "none", "cluster_average": "fixed"},
    )
    rows += rows_over(
        point_row(
            "T10",
            ["clustered-unequal-cvtmle"],
            families=("P1",),
            splitting=("fold_evaluated",),
            dependence="clustered",
            # A clustered fold-evaluated estimate takes t with J - V degrees of freedom at
            # every cluster count.
            kinds=_WALD_T,
            cells=["cluster_robust_fold_evaluated_cluster_covariate"],
            limits=[
                "Equal cluster sizes only: cv_evaluation=True refuses clusters whose size (or "
                "total weight, or treated count for att) differs.",
            ],
        ),
        "weighting",
        {"fold_evaluated": "none"},
    )
    rows += rows_over(
        point_row(
            "T11",
            ["clustered-few-cluster-tmle"],
            families=("P1",),
            dependence="t",
            kinds=_WALD_T,
            cells=["few_cluster_reference"],
            limits=[
                "The fold-evaluated cells use equal cluster sizes only, because "
                "cv_evaluation=True refuses clusters whose size (or total weight, or treated "
                "count for att) differs.",
                "The in-sample cells draw clusters of 2 to 18 rows.",
                "An in-sample outcome model holds at most 1 column per 50 clusters when treatment "
                "shares differ between clusters, or 3 columns on 40 or more clusters "
                "(in-sample-design-width, whole_40: the ATE, clusters of 20 rows). When the "
                "shares do not differ, it holds at most .20 columns per cluster, gated at 100 "
                "clusters only, or 3 columns on 10 or more clusters.",
            ],
        ),
        "splitting",
        {
            "in_sample": ("in_sample",),
            "stacked": ("stacked",),
            "fold_evaluated": ("fold_evaluated",),
        },
    )
    # X182-F8: the in-sample clustered fit at 40 or more clusters reads the normal reference
    # (``dependence="clustered"``), the case past ``T11.in_sample``'s t(J - 2) reference.
    rows.append(
        point_row(
            "T12",
            ["clustered-in-sample-tmle"],
            families=("P1", "P2"),
            splitting=("in_sample",),
            dependence="clustered",
            cells=["few_cluster_reference"],
            limits=[
                "Measured at 40, 60 and 100 clusters on equal clusters of 10, informative unequal "
                "sizes (2 to 18) and the same law cluster-randomized; binary outcome, unweighted, "
                "an estimated parametric (Donsker-class) propensity, measured with "
                '`GLM(family="binomial")`.',
                "At 40 and 60 clusters the lowest normal-reference coverage of "
                "clustered-in-sample-tmle is 0.953 on equal clusters of 10, 0.959 on informative "
                "unequal sizes and 0.956 on the cluster-randomized law (each ey0 at 60 clusters). "
                "Most of its draws at 40 and 60 clusters now read experimental, because of the "
                "effective-cluster count or the propensity weights. "
                "Its calibration band is gated at 100 clusters only. The run was recorded before "
                "X151-F5 and X151-F18, which move its standard errors by factors of 0.959 to "
                "1.023, and before X313, whose factors are 0.951 to 1.",
                "Observed cluster-level covariates: clustered-in-sample-tmle has none, only a "
                "hidden latent. in-sample-design-width-clusters has two, which affect neither "
                "the treatment nor the outcome.",
                "Cluster sizes: 10, or uniform on 2 to 18, in clustered-in-sample-tmle, and 20 or "
                "200 rows in every cluster in in-sample-design-width-clusters. A dominant cluster "
                "or heavy-tailed sizes are not measured.",
                "Binary outcome, no weights, an estimated parametric (Donsker-class) propensity, "
                'measured with `GLM(family="binomial")`; a declared mechanism is not measured.',
                "Cluster-randomized assignment: treatment probability 1/2 with sizes 2 to 18 "
                "(clustered-in-sample-tmle), and 40 of 80 or 41 of 110 clusters treated, 20 rows "
                "each (in-sample-design-width-clusters). Stratified or matched cluster-randomized "
                "designs are not measured.",
                "An outcome model holds at most 1 column per 50 clusters when treatment shares "
                "differ between clusters, or 3 columns on 40 or more clusters "
                "(in-sample-design-width-clusters: five designs of 40 to 110 equal clusters with "
                "mean risks of 0.4 and 0.5, for the arm means, the ATE and both ratios). The 3 "
                "columns also cover 111 to 149 clusters and clusters of unequal size, at 40 or "
                "more effective clusters. No study measured either there, nor a rarer outcome. "
                "When the shares do not differ, it holds at most .20 columns per cluster, gated at "
                "100 clusters only (in-sample-design-width).",
            ],
        )
    )
    rows.append(
        point_row(
            "T13",
            ["canonical-stratified-tmle"],
            families=("P1", "P3", "P4"),
            qualifiers=["strata"],
            kinds=_WALD | {"band"},
            cells=["stratified_binary"],
            limits=[
                "The default band over the 24 parameters covers 0.9350 jointly (99% interval "
                "0.9209 to 0.9473) at n = 2,000 (canonical-stratified-tmle, strata), inside "
                "[0.92, 0.98] but below 0.95; on the same configuration over 5,600 draws it "
                "covers 0.9470 at n = 2,000 and 0.9491 at n = 8,000 (band-t-reference, "
                "normal-reference controls). band_reference='t' covers 0.9555 and 0.9516.",
            ],
        )
    )
    rows.append(
        point_row(
            "T14",
            ["canonical-stratified-tmle"],
            families=("P1",),
            splitting=("stacked",),
            qualifiers=["strata"],
            kinds=_WALD | {"band"},
            cells=["stratified_binary"],
        )
    )
    rows.append(
        point_row(
            "T15",
            ["canonical-stratified-incremental-msm"],
            families=("P9",),
            tilt_ratio=2.0,
            qualifiers=["strata"],
            cells=["stratified_incremental"],
        )
    )
    rows += rows_over(
        point_row(
            "T16",
            ["canonical-stratified-incremental-msm"],
            families=("P10",),
            qualifiers=["strata"],
            cells=["interval_calibration/logit"],
            # Roadmap: X8.
            limits=["The logit slope at the smallest stratum is red."],
        ),
        "treatment",
        {"logit_binary": ("binary",)},
    )
    # X158-F2: the interval-calibration family measures the dose MSM interval at n = 8,000 and
    # 2,000 with a shrunken-SE and a noise control per cell, and the wrong-outcome cells measure
    # the bias under a misspecified outcome model. Every n = 8,000 cell and control passes on
    # both links, so each row licenses the Wald interval "calibrated at n = 8,000" (declared
    # licensing rule: cleverly-beta-plans rows/X158/fixes/F2/study.md).
    dose_learners = (
        "The calibration cells fit the dose density with the interval-normal hazard; the "
        "outcome-correct robustness cells use the pooled logistic() hazard with 6 bins."
    )
    rows.append(
        point_row(
            "T16.dose_logit",
            ["canonical-stratified-incremental-msm"],
            families=("P10",),
            treatment=("continuous",),
            qualifiers=["strata"],
            cells=[
                "interval_calibration/dose_logit_n8000",
                "double_robustness/continuous_logit",
                "double_robustness/dose_logit",
            ],
            limits=[
                "The interval is calibrated at n = 8,000: SE ratio 0.989 to 1.025, coverage "
                "0.946 to 0.955 over the 8 MSM coefficients. At n = 2,000 (a reading, not "
                "gated) the SE ratio is 0.968 to 1.025 and the coverage 0.942 to 0.958, and "
                "every coefficient reads calibrated. The key holds no sample size, so a "
                "smaller fit also reads supported.",
                dose_learners,
                "With the treatment model right and the outcome model wrong (n = 2,000) the "
                "bias claim covers the MSM slopes: standardized bias -0.006 to 0.044, coverage "
                "0.949 to 0.957. The intercepts are readings, with standardized bias -0.054 to "
                "0.092. The v1 slope has no gated control, because the wrong outcome model is "
                "nearly right in that stratum.",
            ],
        )
    )
    rows.append(
        point_row(
            "T16.dose_identity",
            ["canonical-stratified-incremental-msm"],
            families=("P10",),
            outcome=CONTINUOUS,
            treatment=("continuous",),
            qualifiers=["strata"],
            cells=[
                "interval_calibration/dose_identity_n8000",
                "double_robustness/continuous_identity",
                "double_robustness/dose_identity",
            ],
            limits=[
                "The interval is calibrated at n = 8,000: SE ratio 0.985 to 1.025, coverage "
                "0.948 to 0.958 over the 8 MSM coefficients. At n = 2,000 (a reading, not "
                "gated) the SE ratio is 0.971 to 1.025 and the coverage 0.942 to 0.960, and "
                "every coefficient reads calibrated. The key holds no sample size, so a "
                "smaller fit also reads supported.",
                dose_learners,
                "With the treatment model right and the outcome model wrong (n = 2,000) the "
                "bias claim covers the MSM slopes: standardized bias -0.019 to -0.006, coverage "
                "0.961 to 0.994, so the interval is conservative there. The intercepts are "
                "readings, with standardized bias -0.019 to 0.009.",
            ],
        )
    )
    rows.append(
        point_row(
            "T16.natural_course",
            ["canonical-stratified-incremental-msm"],
            families=("P4",),
            missing=("outcome",),
            splitting=("stacked",),
            qualifiers=["strata"],
            cells=["interval_calibration/natural"],
        )
    )
    rows.append(
        point_row(
            "T17",
            ["canonical-stratified-msm-identity"],
            families=("P10",),
            outcome=CONTINUOUS,
            qualifiers=["strata"],
            cells=["stratified_msm_identity"],
            # Roadmap: X8.
            limits=["One paired cell at the smallest stratum is red."],
        )
    )
    rows.append(
        point_row(
            "T18",
            ["point-msm"],
            families=("P10",),
            outcome=CONTINUOUS,
            cells=["bounded_continuous_projection"],
        )
    )
    rows.append(
        point_row("T19", ["deterministic-regimes"], families=("P5",), cells=["binary_dynamic_rule"])
    )
    rows.append(
        point_row(
            "T20", ["stochastic-regimes"], families=("P6",), cells=["binary_known_stochastic"]
        )
    )
    rows.append(
        point_row(
            "T21",
            ["shift-policies"],
            families=("P7",),
            outcome=CONTINUOUS,
            treatment=("continuous",),
            options={"ratio": "density", "density_learner_family": "known"},
            cells=["continuous_modified_policy"],
        )
    )
    rows.append(
        point_row(
            "T22",
            ["policy-point-mtp"],
            families=("P7",),
            treatment=("continuous",),
            options={"ratio": "density", "density_learner_family": "known"},
            cells=["policy_point"],
            limits=["One calibration cell is red."],
        )
    )
    rows.append(
        point_row(
            "T-point-shift-learned-density",
            ["point-shift-learned-density"],
            families=("P7",),
            outcome=("gaussian", "bounded"),
            treatment=("continuous",),
            splitting=("stacked",),
            options={
                "ratio": "density",
                "density_learner": "learned",
                "density_bins": 40,
            },
            cells=[
                "crossfit_learned_capped",
                "crossfit_learned_uncapped",
                "crossfit_learned_one",
            ],
            limits=[
                "Measured at n = 3,000 on one law (shift_dgp, a normal dose with a quadratic "
                "outcome) for additive shifts of +0.5 (capped and uncapped) and +1.0, with a "
                "degree-2 least-squares outcome model that is correct for the law, a "
                "regularized HistGradientBoostingClassifier density (max_depth 2, learning "
                "rate 0.05, 200 iterations, l2 1.0) on 40 core bins, three folds and an "
                "outcome range declared from the law. The row covers any learned density on "
                "40 bins: the analyst judges the density learner, the outcome learner, the law "
                "and the sample size. On the same law with a booster outcome model, a "
                "default-settings booster density on 40 bins, cross-fitted, reported a mean SE "
                "3.91 times its empirical SD over 60 seeds (reviews/notebook-review/probes/iv-n3"
                "/summary_ic.log), so its intervals were far too wide. An in-sample learned "
                "density is not covered."
            ],
        )
    )
    # X75 S2 (point-mtp-tuning): a dose-quantile cap tuned on the data at a point treatment,
    # one setting at a time, each on the density route with the law's exact density.
    tuned_point = "interval_calibration/{}__correctly_specified".format
    tuned_options = {"ratio": "density", "density_learner_family": "known", "tuned_cap": True}
    tuned_limit = (
        "Measured at n = 2,000 on one point law with a Beta outcome, the oracle density and a "
        "DoseQuantile cap on the population target. Other tuners, a learned density and two "
        "settings together are not covered."
    )
    tuned_keys: dict[str, Any]
    for row_id, cells, tuned_keys in (
        ("T-point-mtp-tuning", ["population_quantile_tau2"], {}),
        (
            "T-point-mtp-tuning.strata",
            [
                "population_quantile_stratum0_tau2",
                "population_quantile_stratum1_tau2",
                "population_quantile_stratum2_tau2",
                "population_quantile_strata_marginal_tau2",
            ],
            {"qualifiers": ("strata",)},
        ),
        (
            "T-point-mtp-tuning.missing",
            ["population_quantile_missing_tau2"],
            {"missing": ("outcome",)},
        ),
        (
            "T-point-mtp-tuning.intermediate",
            ["population_quantile_level0_tau2", "population_quantile_level1_tau2"],
            {"missing": ("intermediate",)},
        ),
        (
            "T-point-mtp-tuning.atoms",
            ["population_quantile_atoms_tau2"],
            {"options": tuned_options | {"tuned_atoms": True}},
        ),
    ):
        rows.append(
            point_row(
                row_id,
                ["point-mtp-tuning"],
                families=("P7",),
                outcome=("gaussian", "bounded"),
                treatment=("continuous",),
                **({"options": tuned_options} | tuned_keys),
                cells=[tuned_point(label) for label in cells],
                limits=[tuned_limit],
            )
        )
    rows.append(
        point_row(
            "T-point-mtp-tuning.fitted",
            ["point-mtp-tuning"],
            families=("P7",),
            outcome=("gaussian", "bounded"),
            treatment=("continuous",),
            splitting=("stacked",),
            options={
                "ratio": "density",
                "density_learner": "known",
                "density_bins": 320,
                "fitted_policy": True,
            },
            cells=[tuned_point("fold_average_fitted_tau2")],
            limits=[
                "Measured at n = 2,000 on one point law with a Beta outcome, the oracle density "
                "on 320 bins and five cross-fitted folds, for a FittedPolicy that chooses one "
                "capped shift on each fold. Other fitted rules are not covered."
            ],
        )
    )
    rows.append(
        point_row(
            "T23",
            ["incremental-interventions"],
            families=("P9",),
            tilt_ratio=2.0,
            cells=["binary_incremental_odds"],
        )
    )
    # No row declares the value of a learned rule (family ``P11``), so every fit of it reads
    # experimental with a reason of its own (``LEARNED_RULE_REASON``, X332). The interval allows
    # for the covariance between the folds, and where effects are small it can still miss more
    # often than its level allows: with an outcome model that gives everyone the same effect, or a
    # learner that selects a model. No number of a fit shows it, and a label that reads the learner
    # or the sample picks the fits that miss. The studies of the value stay as evidence
    # (EXEMPT_STUDIES).
    # X11 (f): the value of the optimal rule (``ey_optimal_rule``) keys family ``P12`` in place
    # of ``P11``. No row declares it either, and its fits read ``OPTIMAL_RULE_REASON`` (X331): the
    # interval adds the estimated regret of the fold rules, and at effects of about one standard
    # error it can still miss. Its studies stay as evidence too.
    # X28 (X11 PR E1): fold-evaluated CV-TMLE with baseline strata. The qualifier ``strata``
    # and the splitting ``fold_evaluated`` key the fit, so the unstratified T03 never covers it.
    # The study fits the arm means and the ATE (P1). A regime mean with strata keys P5 and
    # matches no row, and ``repeats`` above 1 keys ``repeated``. The rows run over the outcome
    # kind and the weighting, as T03 does, because each outcome has a weighted cell.
    strata_limits = [
        "The study measures the arm means and the ATE on rows with pooled targeting, complete "
        "data, no id and repeats=1. The regime means and their contrasts, which the "
        "construction also reports, are not measured and match no row.",
        "Measured at n = 1,000 with 5 folds and three strata whose smallest share is 0.2, so "
        "about 200 rows and about 17 treated rows per stratum-fold. The key does not hold "
        "the stratum shares. With 10 folds at n = 500 the fit refuses about 14% "
        "of samples for an empty stratum-fold arm, and that refusal is an error, never a silent "
        "estimate. More folds or smaller strata leave fewer rows per fold plug-in and were not "
        "measured.",
        "Every learner of the study is a correctly specified parametric model. A flexible "
        "learner rests on the theory alone.",
        "The intervals are pointwise (simultaneous=False). The simultaneous band is not "
        "measured, so the row lists no band.",
        "With repeats above 1 the marginal estimate is the median of the draws' share "
        "mixtures, and such a fit matches no row.",
        "The unnormalised-curve control shows that the instrument resolves a gross "
        "normalisation error. The fold-local stratum share, against the whole-sample share, "
        "rests on the unit witnesses of tests/unit/test_fold_evaluated_strata_exact.py.",
        "The targeting control's learner sees neither W1 nor the stratum. It shows that "
        "targeting repairs a stratum-blind initial fit, not a subtle misspecification within a "
        "stratum.",
    ]
    outcome_limits = {
        "binary": [
            "On the binary outcome the smallest stratum-arm holds about 38 rows of the rarer "
            "outcome value at n = 1,000 (5th percentile about 30). With fewer, the Wald interval "
            "misses on the side of the rarer value: with about 6 such rows on average, ey[1] in "
            "the smallest stratum covered 0.909 and the stacked stratified fit 0.9155 on the same "
            "draws (sparse_event_diagnostic, no verdict).",
            "The share term of the marginal curve carries too little of the variance on a "
            "binary outcome to be resolved there. It is tested on the bounded outcome, and its "
            "formula does not read the outcome type.",
        ],
        "continuous": [
            "The bounded outcome is a beta law on (0, 1) with q_bounds=(0, 1). The share term "
            "of the marginal curve carries 27% of the marginal ATE variance there, and a fit "
            "without it fails its band.",
        ],
    }
    for weighted in (False, True):
        for kind, outcome in (("binary", BINARY), ("continuous", BOUNDED)):
            scenario = ("binary_" if kind == "binary" else "") + (
                "weighted" if weighted else "unweighted"
            )
            weight_limits = (
                [
                    "The study measures the known weight 1 + 1.5 W2, which varies inside every "
                    "stratum."
                ]
                if weighted
                else []
            )
            rows.append(
                point_row(
                    f"T40.{kind}_weighted" if weighted else f"T40.{kind}",
                    ["fold-evaluated-strata"],
                    families=("P1",),
                    outcome=outcome,
                    weighting="fixed" if weighted else "none",
                    splitting=("fold_evaluated",),
                    qualifiers=["strata"],
                    cells=[scenario],
                    # Roadmap: X28.
                    limits=[*strata_limits, *outcome_limits[kind], *weight_limits],
                )
            )
    # X11 (j) (X11 PR J): a known regime with a binary intermediate held at each level
    # (``intermediate=``), keyed ``missing=("intermediate",)``, through the fold-evaluated
    # controlled-direct-effect path that a learned rule takes too. The learned rule's own row, T47,
    # was withdrawn with every row of ``P11``. The numbers are the committed results
    # (``tests/canonical/learned_rule_intermediate``).
    intermediate_limits = [
        "The study measures one law at n = 2,000: a binary treatment, outcome and intermediate, "
        "ten equal folds, pooled targeting, repeats=1, iid rows, and no weights, clusters, "
        "strata, fold targeting, stacked report or contrasts. The outcome, treatment and "
        "intermediate models are correctly specified parametric logistic models, fitted in "
        "every cell. The key holds neither the learner, the law nor n, so a flexible learner, "
        "another law or another n reads supported and rests on the theory alone.",
        "Positivity: the smallest g0 q0 on the support is 0.045, and along the learned rules it "
        "is 0.11 (z = 0) and 0.19 (z = 1). A law with q0(z | a, W) nearer 0 is not measured.",
        "A rule learner with intermediate= refuses (X11 (j2)), and so do a non-binary "
        "intermediate (X63), strata under cv_evaluation=True (X28) and the placebo of a level "
        "in refute. Weights, clusters, fold targeting, "
        "repeats, the stacked and in-sample reports, three or more arms and a known g stay "
        "experimental. No comparator: no maintained package fits a learned rule with an "
        "intermediate held fixed. No draw failed or raised a solver warning.",
    ]
    rows.append(
        point_row(
            "T48",
            ["learned-rule-intermediate"],
            families=("P5",),
            missing=("intermediate",),
            splitting=("fold_evaluated",),
            cells=["known_z0", "known_z1"],
            # Roadmap: X11.
            limits=[
                "The study measures one known rule, 1{W1 > 0}, and only its value, through the "
                "fold-evaluated controlled-direct-effect path at each level of the "
                "intermediate. The key also covers static regimes, contrasts between known "
                "regimes and any deterministic rule with a binary intermediate on that path, "
                "and none of those is measured. This is the measured path the learned fit "
                "reduces to bit for bit at a constant rule (W-j1). T30 (in sample, missing "
                "outcome) is a different configuration.",
                intermediate_limits[0],
                "The calibration positive reads SE ratio 1.007 (99% interval 0.990 to 1.025) "
                "and coverage 0.952 at z = 0, and 0.997 (0.980 to 1.015) and 0.949 at z = 1 "
                "(10,000 draws). The control without the factor 1{Z = z} / q reads SE ratio "
                "0.607 and 0.770.",
                "Positivity along the known rule: the smallest g0 q0 is 0.11 (z = 0) and 0.21 "
                "(z = 1).",
                intermediate_limits[2],
            ],
        )
    )
    rows.append(
        point_row(
            "T25",
            ["mar-tmle"],
            families=("P1",),
            missing=("outcome",),
            cells=["binary_mar_observational"],
        )
    )
    for suffix, outcome, treatment, families, cell in (
        ("binary", BINARY, ("binary",), ("P1", "P2"), "binary_mar_two_arm_stacked"),
        ("continuous", BOUNDED, ("binary",), ("P1",), "continuous_mar_two_arm_stacked"),
        ("three_arm", BINARY, ("arms3",), ("P1", "P2"), "binary_mar_three_arm_stacked"),
        ("three_arm_continuous", BOUNDED, ("arms3",), ("P1",), "continuous_mar_three_arm_stacked"),
    ):
        rows.append(
            point_row(
                f"T26.{suffix}",
                ["stacked-mar-arm-indexed-cvtmle"],
                families=families,
                outcome=outcome,
                missing=("outcome",),
                treatment=treatment,
                splitting=("stacked",),
                kinds=frozenset({"point", "wald", "band"}),
                cells=[cell],
            )
        )
    rows += rows_over(
        point_row(
            "T27",
            ["mar-natural-course-tmle"],
            families=("P4",),
            missing=("outcome",),
            cells=["binary_mar_natural_course", "continuous_mar_natural_course"],
        ),
        "outcome",
        {"binary": BINARY, "continuous": BOUNDED},
    )
    rows.append(
        point_row(
            "T28",
            ["stacked-mar-natural-course-cvtmle"],
            families=("P4",),
            missing=("outcome",),
            splitting=("stacked",),
            cells=["binary_mar_natural_course_flexible"],
        )
    )
    attributable = ("P1", "P4")
    # The band kind follows BAND_CELLS: the study has no band cell of the continuous or the
    # stacked three-arm configuration (mar_attributable_properties.BAND_SCENARIOS).
    for suffix, kwargs, cell, banded in (
        ("binary", {}, "binary_mar_attributable", True),
        ("continuous", {"outcome": BOUNDED}, "continuous_mar_attributable", False),
        ("three_arm", {"treatment": ("arms3",)}, "three_arm_mar_attributable", True),
        ("binary_stacked", {"splitting": ("stacked",)}, "binary_mar_attributable_cvtmle", True),
        (
            "three_arm_stacked",
            {"treatment": ("arms3",), "splitting": ("stacked",)},
            "three_arm_mar_attributable_cvtmle",
            False,
        ),
        ("weighted", {"weighting": "fixed"}, "binary_mar_attributable_weighted", True),
        (
            "clustered",
            {
                "dependence": "clustered",
                "limits": ["Measured at 100 equal clusters of 20 rows."],
            },
            "binary_mar_attributable_clustered",
            True,
        ),
    ):
        rows.append(
            point_row(
                f"T29.{suffix}",
                ["mar-attributable-tmle"],
                families=attributable,
                missing=("outcome",),
                kinds=frozenset({"point", "wald", "band"}) if banded else _WALD,
                cells=[cell],
                **kwargs,
            )
        )
    rows.append(
        point_row(
            "T30",
            # default_bands:cde_z0 refits cde-tmle's z = 0 fit with its default band
            # (default_band_properties.SOURCES), so it measures this configuration's band.
            ["cde-tmle", "default-simultaneous-bands"],
            families=("P1", "P2"),
            missing=("outcome", "intermediate"),
            cells=["binary_cde_z0_mar", "binary_cde_z1_mar"],
        )
    )
    # The percentile cell scored the ATE of a P1 fit. A larger fit reports the same ATE and the same
    # percentile limits (tests/unit/test_support_same_numbers.py), and no other target of this row
    # reads a supported percentile interval (_ATE_ONLY_PERCENTILE_ROWS of inference/results.py).
    rows.append(
        point_row(
            "T31",
            ["known-treatment-mechanism"],
            families=("P1", "P2", "P3"),
            qualifiers=["known_mechanism"],
            kinds=frozenset({"point", "wald", "bootstrap"}),
            cells=["binary_q_correct", "binary_q_wrong", "ate__known_g__q_wrong__percentile"],
        )
    )
    rows.append(
        point_row(
            "T31.incremental",
            ["known-treatment-mechanism"],
            families=("P9",),
            tilt_ratio=2.0,
            qualifiers=["known_mechanism"],
            cells=["ey_ipsi__known_g__incremental"],
        )
    )
    rows.append(
        point_row(
            "T32",
            ["known-treatment-mechanism"],
            families=("P1",),
            splitting=("stacked",),
            qualifiers=["known_mechanism"],
            cells=["ate__known_g__q_wrong__cv"],
        )
    )
    # X31: joint policies at a vector treatment. A vector with a dose keys as ``vector``; an
    # all-categorical vector is a categorical treatment over its observed tuples (four here).
    for suffix, cells in (
        ("density", ["point_vector_mixed", "point_vector_density__correctly_specified"]),
        ("classifier", ["point_vector_classifier__correctly_specified"]),
    ):
        rows.append(
            point_row(
                f"T33.{suffix}",
                ["vector-mtp"],
                families=("P7",),
                treatment=("vector",),
                options={"ratio": suffix}
                | ({"density_learner_family": "known"} if suffix == "density" else {}),
                cells=cells,
            )
        )
    rows.append(
        point_row(
            "T34",
            ["vector-mtp"],
            families=("P7",),
            treatment=("arms4",),
            options={"ratio": "density"},
            cells=["point_vector_categorical"],
        )
    )
    return _merged(
        rows,
        {
            "T10.unweighted": ["T09", "T10.unweighted"],
            "T25": ["T25", "T27.binary", "T29.binary"],
            "T26.binary": ["T26.binary", "T28", "T29.binary_stacked"],
            "T26.three_arm": ["T26.three_arm", "T29.three_arm_stacked"],
            "T27.continuous": ["T27.continuous", "T29.continuous"],
        },
    )


SHORTFALLS: Final[Mapping[tuple[str, str], str]] = {
    ("T16.logit_binary", "wald"): (
        "Row T16.logit_binary is red for the logit slope at the smallest stratum: coverage "
        # Roadmap: X8.
        "0.9289 to 0.9560 and SE ratio 0.7818 to 0.9387."
    ),
    # band-finite-sample: default_bands:cde_z0 measures this configuration's default band. T30
    # licenses the t band alone (T_BAND_CELLS).
    ("T30", "band"): (
        "Row T30 is red for the default band of its configuration at z = 0: joint coverage "
        "0.9119 to 0.9397 (default-simultaneous-bands, cde_z0; band-finite-sample). A plain band "
        "with band_reference='t' is supported on this row (band-t-reference)."
    ),
}


#: Each row whose cells read fits at the number of R ``tmle``, with the studies of those fits.
_FIXED_NUMBER_STUDIES: Final[Mapping[str, str]] = {
    "T25": "mar-attributable-tmle and mar-natural-course-tmle",
    "T26.binary": (
        "stacked-mar-arm-indexed-cvtmle, stacked-mar-natural-course-cvtmle and "
        "mar-attributable-tmle"
    ),
    "T26.continuous": "stacked-mar-arm-indexed-cvtmle",
    "T26.three_arm": "stacked-mar-arm-indexed-cvtmle and mar-attributable-tmle",
    "T26.three_arm_continuous": "stacked-mar-arm-indexed-cvtmle",
    "T27.continuous": "mar-natural-course-tmle and mar-attributable-tmle",
    "T29.three_arm": "mar-attributable-tmle",
    "T29.weighted": "mar-attributable-tmle",
    "T29.clustered": "mar-attributable-tmle",
}


MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    # X337 (2026-12-25): six draws of each of the 14 primary scenarios of the four studies.
    **{
        row: (
            f"Cells of {studies} used submodel_alpha=0.9995, the number of R tmle. In a check of "
            "84 draws of the missing-outcome studies, a refit at the default gave the same "
            "estimates",
        )
        for row, studies in _FIXED_NUMBER_STUDIES.items()
    },
    # The X151 rerun at release 0.2.12 (2026-12-22).
    "T08": (
        "Accepted limit (X315-calibrated-variance): "
        "the interval of the medium against high contrasts and of "
        "the low against high risk ratio is conservative with the variance read at the calibrated "
        "propensity: coverage 0.9662 to 0.9712, SE ratio 1.1190 to 1.1261, with 99% upper ends to "
        "1.2031, past the 1.2 bound",
    ),
    # X238 (2026-12-22): clustered-site-composition, a kind of cluster that is rare.
    "T11.in_sample": (
        "X238-rare-clusters: where a tenth of the clusters respond to treatment, the interval "
        "of the ATE and ey1 covers 0.9133 and 0.9032 at 26 equal clusters, 0.8853 and 0.8662 at "
        "26 clusters of 30 to 140 rows, and 0.9121 and 0.9005 at 52 such clusters; not measured "
        "at 13 clusters",
    ),
    "T11.stacked": (
        "X238-rare-clusters: where a tenth of the clusters respond to treatment, the interval "
        "of the ATE and ey1 at 26 clusters covers 0.9105 and 0.9033 at equal sizes, and 0.8947 "
        "and 0.8758 at 30 to 140 rows a cluster; not measured at 13 clusters",
    ),
    "T12": (
        "X238-rare-clusters: where a tenth of the clusters respond to treatment, the interval "
        "of the ATE and ey1 covers 0.9349 and 0.9234 at 52 equal clusters, and 0.9394 and 0.9347 "
        "at 104",
    ),
    "T15": (
        "F3-constant-arm-replicate: coverage 0.9222 to 0.9506, SE ratio 0.9316 to 1.0113, "
        "failures 1 of 2000 (worst case fails)",
    ),
    "T17": (
        (
            "X8-identity-small-stratum: difference -0.000049 to 0.000037 within 0.000694, "
            "RMSE ratio bound 1.0047 vs 1.1000, coverage difference bound -0.0220 vs -0.0250,"
            " calibration excess bound 0.0523 vs 0.0500, resolution 0.0476"
        ),
        (
            "X8-identity-small-stratum: coverage 0.9233 to 0.9515, SE ratio 0.9264 to 1.0042,"
            " empirical efficiency ratio 0.9925 to 1.0766, reported efficiency ratio 0.9937 "
            "to 1.0005"
        ),
    ),
    "T22": (
        (
            "mtp-point-calibration: coverage 0.9485 to 0.9713, SE ratio 1.0017 to 1.0886, "
            "empirical efficiency ratio 0.9202 to 1.0000, reported efficiency ratio 1.0003 to"
            " 1.0033"
        ),
    ),
}


T_BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # SOURCES["ordinary_binary"]: ordinary in-sample TMLE over the binary estimands.
    "T01.binary": (_t_band("band_t_reference", "ordinary_binary"),),
    # band_t_reference_properties._strata: canonical-stratified-tmle's in-sample fit.
    "T13": (
        _t_band("band_t_reference", "strata"),
        _t_band("band_t_reference", "strata_n8000"),
    ),
    # _strata(crossfit=True): the cross-fitted stratified fit.
    "T14": (_t_band("band_t_reference", "crossfit_strata"),),
    # SOURCES["point_msm"]: the in-sample point-treatment MSM fit.
    "T18": (_t_band("band_t_reference", "point_msm"),),
    # SOURCES["cde_z0"]: cde-tmle's z = 0 fit with missing outcomes, at n = 2,000 and 8,000.
    "T30": (
        _t_band("band_t_reference", "cde_z0"),
        _t_band("band_t_reference", "cde_z0_n8000"),
    ),
}


ADAPTIVE_LEARNER_NOTES: Final[Mapping[str, tuple[str, ...]]] = {
    "T11.stacked": (
        "For information, few-cluster-adaptive-learners measured stacked TMLE with the default "
        "learner library at 10, 20 and 40 clusters on two laws: coverage 0.937 to 0.953, SE "
        "ratio 1.009 to 1.034, and every gated cell passed. Below 40 clusters the label does "
        "not cover an adaptive learner.",
    ),
}


STUDIED_POLICY_MAPS: Final[Mapping[str, frozenset[str]]] = {
    **dict.fromkeys(
        (
            "T21",
            "T-point-shift-learned-density",
            "T-point-mtp-tuning",
            "T-point-mtp-tuning.strata",
            "T-point-mtp-tuning.missing",
            "T-point-mtp-tuning.intermediate",
            "T-point-mtp-tuning.atoms",
        ),
        frozenset({"shift"}),
    ),
    "T-point-mtp-tuning.fitted": frozenset({"shift", "fitted"}),
}


#: Intact core counts for primary reporting and the single property contrast.
T21_PRIMARY_BINS: Final = 320


T21_PROPERTY_BINS: Final = 20


T21_PROPERTY_SHIFT: Final = (0.5, 3.0)


#: The fixed (delta, cap) pairs with interval evidence, beyond the natural course.
#: These rows restrict both the kind of map and the policies and comparisons within it.
STUDIED_SHIFT_PAIRS: Final[Mapping[str, tuple[tuple[float, float | None], ...]]] = MappingProxyType(
    {
        "T21": ((0.25, None), T21_PROPERTY_SHIFT),
        "T-point-shift-learned-density": ((0.5, None), (1.0, None), (0.5, 5.0)),
    }
)


def shift_description(delta: float, cap: object) -> str:
    """Describe an additive shift without rounding a near miss to a measured value.

    Parameters
    ----------
    delta : float
        Signed dose increment.
    cap : object
        The declared boundary, or ``None`` for an uncapped shift.

    Returns
    -------
    str
        The increment and cap used in the limits and policy-map condition.
    """
    amount = f"{delta:+}".removesuffix(".0")
    boundary = "uncapped" if cap is None else f"with cap {str(cap).removesuffix('.0')}"
    return f"{amount} {boundary}"


def measured_shifts(row_id: str) -> str:
    """Name the fixed shifts and reference measured on a density row.

    Parameters
    ----------
    row_id : str
        A row in :data:`STUDIED_SHIFT_PAIRS`.

    Returns
    -------
    str
        The sentence listing the measured pairs and their common reference.
    """
    shifts = [shift_description(*pair) for pair in STUDIED_SHIFT_PAIRS[row_id]]
    listed = f"{', '.join(shifts[:-1])} and {shifts[-1]}"
    return f"{row_id} measured {listed}, each against the natural course."


_SHIFT_PAIR_LIMITS: Final[Mapping[str, str]] = {
    row_id: (
        f"{measured_shifts(row_id)} Each mean must describe the natural course or a listed "
        "shift. Each difference must compare a listed shift with the natural course in either "
        "order. Otherwise every estimate in the fit reads experimental. "
        f"{evidence}"
    )
    for row_id, evidence in {
        "T21": (
            "With known density in sample at n = 2,000, primary evidence requires 320 core bins. "
            "Python and R lmtp passed the checks for all three means and both differences "
            "over 800 draws. At 20 core bins only the +0.5 shift with cap 3 versus natural "
            "course has Python property evidence over 4,000 draws with both nuisances "
            "correct. Both grids require intact core bins before tail refinement."
        ),
        "T-point-shift-learned-density": (
            "The row requires stacked cross-fitting on 40 core bins. The study used three "
            "folds, but the row allows other fold counts. All four means and three differences "
            "passed the 1,200-draw primary checks. The 19,600-draw calibration and controls "
            "checked only differences."
        ),
    }.items()
}


CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = {
    "T10.unweighted": (2.05, 2.05),
    "T10.cluster_average": (2.0, 1.0),
    "T10.fold_evaluated": (1.0, 1.0),
    "T11.in_sample": (3.34, 3.34),
    "T11.stacked": (3.34, 3.34),
    "T11.fold_evaluated": (1.0, 1.0),
    "T12": (2.61, 2.61),
    "T29.clustered": (1.0, 1.0),
}


CLUSTER_COUNTS: Final[Mapping[str, int]] = {
    "T10.unweighted": 200,
    "T10.cluster_average": 200,
    "T10.fold_evaluated": 40,
    "T11.in_sample": 10,
    "T11.stacked": 10,
    "T11.fold_evaluated": 10,
    "T12": 40,
    "T29.clustered": 100,
}


def _categorical_point_rows() -> tuple[SupportRow, ...]:
    """The point rows of the study ``categorical-incremental`` (X43): ``T35``.

    A categorical tilt fit on one of these configurations carries the evidence of the study.
    Any other categorical tilt fit stays labelled ``experimental``.
    """
    slug = ["categorical-incremental"]
    point: dict[str, Any] = {
        "families": ("P9",),
        # T_a and T_b of tests/discrete_law_categorical_incremental.py (X157-F3).
        "tilt_ratio": 4.0,
        "outcome": ("gaussian", "bounded"),
        "treatment": ("arms3",),
    }
    return (
        point_row("T35.in_sample", slug, **point, cells=["point_in_sample"]),
        point_row(
            "T35.cross_fitted",
            slug,
            **point,
            splitting=("stacked",),
            cells=[
                "point_crossfit",
                "point_contrast_t_a",
                "point_contrast_t_b",
                "point_contrast_t_a__full_eif",
                "point_contrast_t_a__sharp_null",
                "point_contrast_t_a__alternative",
            ],
        ),
        point_row(
            "T35.known",
            slug,
            **point,
            splitting=("stacked",),
            qualifiers=("known_mechanism",),
            cells=["point_known_t_a"],
        ),
        point_row(
            "T35.strata",
            slug,
            **point,
            splitting=("stacked",),
            qualifiers=("strata",),
            cells=["point_stratified_t_a_v1"],
        ),
    )


#: The share of draws whose residual reaches 0.01 SE on each one-step cell of
#: ``option-stopping-point`` (cells ``residual_witness``).
_POINT_WITNESS_SHARE = {
    ("binary", "scaled_var"): "0.854",
    ("binary", "sample_size"): "0.303",
    ("continuous", "scaled_var"): "0.999",
    ("continuous", "sample_size"): "0.751",
}


def _x76_stopping_point_rows() -> tuple[SupportRow, ...]:
    """A declared stopping rule on ordinary TMLE (``T52``, study ``option-stopping-point``).

    One row per rule, walk and outcome over the in-sample ``T01`` key, with the rule in the
    options and the default step bound and iterate, so a bound or ``iterate="best"`` under a
    rule matches no row.
    """
    rows = []
    for rule, label in _RULE_LABELS.items():
        for targeting, walk in (("iterative", "newton"), ("one_step", "one_step")):
            for outcome, axis in (("binary", BINARY), ("continuous", CONTINUOUS)):
                if targeting == "iterative":
                    walk_limit = _rule_newton_limit("1e-10" if outcome == "binary" else "0.0014")
                else:
                    share = _POINT_WITNESS_SHARE[(outcome, rule)]
                    walk_limit = (
                        f"On the one-step walk the rule binds: the residual reaches 0.01 SE "
                        f"on a share {share} of draws (cell "
                        f"residual_witness/{outcome}_{label}_one_step__witness)."
                    )
                rows.append(
                    point_row(
                        f"T52.{rule}.{walk}.{outcome}",
                        ["option-stopping-point"],
                        families=("P1",),
                        outcome=axis,
                        options={"stopping": rule, "targeting": targeting},
                        cells=[f"interval_calibration/{outcome}_{label}_{walk}__widened"],
                        limits=[
                            _RULE_INTERVAL_LIMIT,
                            walk_limit,
                            "Measured in sample at n = 2,000 on the canonical-tmle binary and "
                            "continuous laws, for the ATE and the arm means.",
                        ],
                    )
                )
    return tuple(rows)


#: The limit of every ``T53`` row (study ``option-outcome-by-arm``).
_BY_ARM_LIMIT = (
    "The study option-outcome-by-arm measures the interval of a fit with one main-terms "
    "regression per arm. No study cell would read differently if outcome_by_arm=True were "
    "ignored, because under the study's correct treatment mechanism the pooled fit is also "
    "unbiased (cells pooled_outcome). The evidence that each arm's regression reads only its "
    "own arm is the exact-law witness in tests/unit/test_option_outcome_by_arm_witness.py."
)


def _x76_by_arm_rows() -> tuple[SupportRow, ...]:
    """``outcome_by_arm=True`` on ordinary TMLE (``T53``, study ``option-outcome-by-arm``)."""
    rows = []
    for mode, family, outcome in (
        ("in_sample", "binary", BINARY),
        ("in_sample", "continuous", CONTINUOUS),
        ("stacked", "binary", BINARY),
        ("stacked", "bounded", BOUNDED),
    ):
        cells = [f"interval_calibration/{mode}_{family}__correctly_specified"]
        if mode == "in_sample" and family == "binary":
            cells.extend(["double_robustness/treatment_correct", "ey1", "ey0"])
            scope = (
                "In sample, the study checks ATE calibration and both arm means in the primary run."
            )
        elif mode == "in_sample":
            scope = (
                "In sample, the study checks ATE calibration only. No outcome bounds were declared."
            )
        else:
            scope = "With stacked predictions, the study checks ATE calibration only."
        row = point_row(
            f"T53.{mode}.{family}",
            ["option-outcome-by-arm"],
            families=("P1",),
            outcome=outcome,
            splitting=(mode,),
            options={"outcome_by_arm": True},
            cells=cells,
            limits=[scope, _BY_ARM_LIMIT],
            targets=_arm_measured(differences=((1, 0),)) if mode == "stacked" else None,
        )
        rows.append(row)
    return tuple(rows)


#: The limit of both ``T54`` rows (study ``option-treatment-adjustment``).
_ADJUSTMENT_LIMIT = (
    "The interval holds under the declared restriction that treatment depends on the "
    "adjustment covariates only through the subset. A regression of the treatment on the "
    "left-out covariates can check it, for the dependence that regression represents. When "
    "treatment also depends on a left-out covariate, the estimate keeps the term the "
    "restriction hides: with an outcome regression that converges slower than root-n its "
    "standardized bias grows with n, to 1.88 SD at n = 16,000 (study "
    "option-treatment-adjustment, cell instrument_slow_outcome), and with a correct "
    "parametric outcome regression the interval under-covers (cell instrument_parametric: "
    "SE ratio 0.91, coverage 0.925). Measured on a binary outcome with logistic regressions."
)


def _x76_adjustment_rows() -> tuple[SupportRow, ...]:
    """``treatment_adjustment=`` on ordinary TMLE (``T54``, ``option-treatment-adjustment``)."""
    slug = ["option-treatment-adjustment"]
    declared = {"treatment_adjustment": True}
    families = ("P1",)
    return (
        point_row(
            "T54.in_sample",
            slug,
            families=families,
            options=declared,
            cells=[
                "interval_calibration/in_sample__correctly_specified",
                "double_robustness/treatment_correct",
                "ey1",
                "ey0",
            ],
            limits=[
                "In sample, the study checks ATE calibration. The primary run reports "
                "coverage for both arm means.",
                _ADJUSTMENT_LIMIT,
            ],
        ),
        point_row(
            "T54.stacked",
            slug,
            families=families,
            splitting=("stacked",),
            options=declared,
            cells=["interval_calibration/stacked__correctly_specified"],
            limits=[
                "With stacked predictions, the study checks ATE calibration only.",
                _ADJUSTMENT_LIMIT,
            ],
            targets=_arm_measured(differences=((1, 0),)),
        ),
    )


#: The limit of every ``T55`` row (study ``known-score-att``).
_KNOWN_SCORE_LIMIT = (
    "Measured with the treatment mechanism declared by column and equal to the law's. A "
    "declared mechanism that is wrong biases the estimate whatever the outcome regression "
    "(study known-score-att, cell s_att__declared_constant: bias -0.66, about 11 SD). "
    "Interval calibration and the efficiency gain over the arm-mean form were measured on a "
    "two-arm continuous outcome with a correct outcome regression; the binary and three-arm "
    "cells measured bias and coverage with a misspecified outcome regression only, where the "
    "gain is about 1% of the variance."
)


def _x35_known_score_rows() -> tuple[SupportRow, ...]:
    """``conditional_form="known_score"`` on TMLE (``T55``, ``known-score-att``)."""
    slug = ["known-score-att"]
    declared = {"conditional_form": "known_score"}
    common: dict[str, Any] = {
        "families": ("P3",),
        "qualifiers": ["known_mechanism"],
        "options": declared,
        "limits": [_KNOWN_SCORE_LIMIT],
    }
    return (
        point_row(
            "T55.in_sample",
            slug,
            outcome=CONTINUOUS,
            cells=[
                "interval_calibration/att_known_score_in_sample__correctly_specified",
                "interval_calibration/atc_known_score_in_sample__correctly_specified",
                "efficiency_gain/att__known_score",
                "efficiency_gain/atc__known_score",
                "known_score_accuracy/s_att__q_wrong",
                "known_score_accuracy/s_atc__q_wrong",
                "root_n_and_efficiency/n_500",
                "root_n_and_efficiency/n_2000",
                "root_n_and_efficiency/n_8000",
            ],
            **common,
        ),
        point_row(
            "T55.stacked",
            slug,
            outcome=BOUNDED,
            splitting=("stacked",),
            cells=[
                "interval_calibration/att_known_score_stacked__correctly_specified",
                "interval_calibration/atc_known_score_stacked__correctly_specified",
            ],
            **common,
        ),
        point_row(
            "T55.binary",
            slug,
            cells=["known_score_accuracy/b2_att__q_wrong", "known_score_accuracy/b2_atc__q_wrong"],
            **common,
        ),
        point_row(
            "T55.arms3",
            slug,
            treatment=("arms3",),
            cells=[
                "known_score_accuracy/b3_att_1__q_wrong",
                "known_score_accuracy/b3_att_2__q_wrong",
                "known_score_accuracy/b3_atc_1__q_wrong",
                "known_score_accuracy/b3_atc_2__q_wrong",
            ],
            **common,
        ),
    )


STUDIED_G_BOUNDS: Final[Mapping[str, tuple[float, float]]] = {
    **dict.fromkeys(
        (
            "T02.binary",
            "T02.continuous",
            "T03.binary",
            "T03.continuous",
            "T04",
            "T05.binary",
            "T05.continuous",
            "T08",
        ),
        (0.025, 0.975),
    ),
}


STUDIED_DESIGNS: Final[Mapping[str, tuple[StudiedDesign, ...]]] = {
    "T11.in_sample": (
        StudiedDesign(3, 40, "clusters"),
        StudiedDesign(3, 10, "equal_clusters"),
    ),
    "T12": (StudiedDesign(3, 40, "clusters"),),
}


BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # default_bands._default_fit: the shipped TMLE() default, inherited through the study
    # default-simultaneous-bands.
    # default-simultaneous-bands. five_fold_cvtmle_properties fits it at five folds.
    "T02.binary": (
        _band("default_bands", "default_fit"),
        _band("five_fold_cvtmle", "default_fit"),
    ),
    # mar_attributable_properties.BAND_SCENARIOS: each label refits its scenario with
    # canonical_mar_attributable.fit_cleverly, in sample unless the scenario is a CV-TMLE one.
    "T25": (_band("tmle_mar_attributable", "attributable_binary"),),
    # mar_arm_indexed_cvtmle_properties._fit_replication: the band reads the stacked
    # interval_calibration fit of law l1 to l4 (mar_arm_indexed_laws.LAWS).
    "T26.binary": (
        _band("tmle_mar_arm_indexed_cvtmle", "l1"),
        _band("tmle_mar_attributable", "attributable_binary_cvtmle"),
    ),
    "T26.continuous": (_band("tmle_mar_arm_indexed_cvtmle", "l2"),),
    "T26.three_arm": (_band("tmle_mar_arm_indexed_cvtmle", "l3"),),
    "T26.three_arm_continuous": (_band("tmle_mar_arm_indexed_cvtmle", "l4"),),
    "T29.three_arm": (_band("tmle_mar_attributable", "attributable_three_arm"),),
    "T29.weighted": (_band("tmle_mar_attributable", "attributable_weighted"),),
    "T29.clustered": (_band("tmle_mar_attributable", "attributable_clustered"),),
    # stratified_tmle_properties._calibration with crossfit=True: the default cross-fitted fit
    # with baseline strata, ("ey", "ate"), under the row's key (stacked, strata).
    "T14": (_band("tmle3_stratified", "crossfit_strata"),),
    # stratified_tmle_properties._calibration with crossfit=False: the default in-sample fit
    # with baseline strata over the 24 parameters, under the row's key (in-sample, strata).
    "T13": (_band("tmle3_stratified", "strata"),),
}
