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
    "T02.binary": RatioCell("canonical-cvtmle", "binary", stacked=True),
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
            ["canonical-cvtmle"],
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
    # The fold-targeted study reads the fold-evaluated ATE on the binary law as its other leg:
    # its ``binary`` scenario, which the citation names in both studies.
    rows[-2] = replace(
        rows[-2],
        evidence=("fold-evaluated-cvtmle", "fold-targeted-cvtmle"),
        cells=("binary",),
    )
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
                "Equal clusters of 10, 40 and 60 clusters: normal-reference coverage from 0.934 "
                "(ey1, 40 clusters), SE ratio from 0.989 (ey1, 40 clusters); the calibration "
                "band is gated at 100 clusters only.",
                "Informative unequal sizes, 40 and 60 clusters: normal-reference coverage from "
                "0.932 (ey0, 40 clusters), SE ratio from 0.973 (ey0, 40 clusters); the "
                "calibration band is gated at 100 clusters only.",
                "Cluster-randomized, 40 and 60 clusters: normal-reference coverage from 0.924 "
                "(ey0, 40 clusters), SE ratio from 0.955 (ey0, 40 clusters); the calibration "
                "band is gated at 100 clusters only.",
                "No observed cluster-level covariate: the only cluster-level input of the laws is "
                "a hidden latent.",
                "Cluster sizes at most 18 with mild imbalance (uniform on 2 to 18, or 10 each); a "
                "dominant cluster or heavy-tailed sizes are not measured.",
                "Binary outcome, no weights, an estimated parametric (Donsker-class) propensity, "
                'measured with `GLM(family="binomial")`; a declared mechanism is not measured.',
                "Cluster-randomized assignment measured only at treatment probability 1/2 with "
                "sizes 2 to 18; stratified or matched cluster-randomized designs are not "
                "measured.",
                "An outcome model holds at most 1 column per 50 clusters when treatment shares "
                "differ between clusters, or 3 columns on 40 or more clusters "
                "(in-sample-design-width, whole_80: the ATE on 80 clusters of 20 rows). When the "
                "shares do not differ, it holds at most .20 columns per cluster, gated at 100 "
                "clusters only.",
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
    rows.append(
        point_row(
            "T24",
            ["learned-rule-cvtmle"],
            families=("P11",),
            splitting=("fold_evaluated",),
            cells=["non_exceptional", "misspecified_limit"],
            # Roadmap: F27.
            limits=["The exceptional and weak-blip laws are red."],
        )
    )
    # X11 (h), (k) and (l): the learned-rule value with fold targeting, known weights and
    # clusters. Unequal cluster sizes key the qualifier ``unequal_clusters``, which only the
    # stacked row T42.clustered declares, and a weighted clustered fit has no row either.
    equal_sizes = (
        "The study draws equal cluster sizes only. A fit with unequal sizes is experimental, "
        "because sizes that depend on the outcome put a ratio bias in the fold-evaluated point. "
        "The stacked report (cv_evaluation=False) at unequal sizes has its own row, T42.clustered."
    )
    rows.append(
        point_row(
            "T37.fold_targeted",
            ["learned-rule-compositions"],
            families=("P11",),
            splitting=("fold_targeted_evaluated",),
            cells=["fold_targeted"],
            # Roadmap: X11.
            limits=[
                "The study measures coverage with a logistic outcome learner at one law. An "
                "outcome learner that omits W1 is measured for bias only."
            ],
        )
    )
    rows.append(
        point_row(
            "T37.weighted",
            ["learned-rule-compositions"],
            families=("P11",),
            weighting="fixed",
            splitting=("fold_evaluated",),
            cells=["weighted"],
            # Roadmap: X11.
            limits=[
                "The study measures a known observation weight only. A fit with weights declared "
                "estimated keys weighting='estimated', which no row covers, and reads "
                "experimental.",
                "A weighted fit with clusters is experimental.",
            ],
        )
    )
    rows.append(
        point_row(
            "T37.clustered",
            ["learned-rule-compositions"],
            families=("P11",),
            splitting=("fold_evaluated",),
            dependence="clustered",
            # J - V degrees of freedom at every cluster count: t_190 at 200 clusters in 10 folds.
            kinds=_WALD_T,
            cells=["clustered"],
            # Roadmap: X11.
            limits=[equal_sizes],
        )
    )
    rows.append(
        point_row(
            "T37.few_cluster",
            ["learned-rule-compositions"],
            families=("P11",),
            splitting=("fold_evaluated",),
            dependence="t",
            kinds=_WALD_T,
            cells=["clustered_few__declared"],
            # Roadmap: X11.
            limits=[
                "The study measures 30 clusters of 34 rows in 10 folds, with 20 degrees of "
                "freedom.",
                "One law at one count sets no floor: below 40 clusters the learned-rule value "
                "reads unmeasured_estimand_plugin, so a fit at 30 clusters reads experimental "
                "until the X54 learned-rule cells set its floor.",
                equal_sizes,
            ],
        )
    )
    # X11 (e): the stacked report of the learned-rule value keys ``stacked``. The rows T42 of
    # the ``learned-rule-stacked`` study cover it on rows, with a known weight and with clusters.
    # X11 (a): the in-sample fit of one rule learned on every row keys ``in_sample`` and the
    # learner families (``outcome_learner_family``, ``treatment_learner_family`` and, for a rule
    # learner, ``rule_learner_family``). The row T43 of the ``learned-rule-in-sample`` study
    # covers the plug-in rule with a parametric outcome and a parametric treatment learner.
    # X11 (c): known regimes beside a learned rule (``interventions=``) key the qualifier
    # ``known_regimes``. The rows T44 of the ``learned-rule-contrast`` study cover such a fit on
    # rows under each report, and every other composition with known regimes matches no row.
    # X11 (d): the plug-in rule over K > 2 arms keys ``treatment=("arms{K}",)``. No row covers
    # it: the row T45 of the ``learned-rule-arms`` study was withdrawn when its conservative
    # coverage cell failed under the shipped logit interval (EXEMPT_STUDIES).
    # X11 (f): the value of the optimal rule (``ey_optimal_rule``) keys family ``P12`` in place
    # of ``P11``. The row T46 of the ``learned-rule-optimal-value`` study covers the
    # fold-evaluated report on rows with a known treatment mechanism (``known_mechanism``), and
    # every other composition of the optimal value, an estimated g among them, matches no row.
    # X11 (j): the plug-in rule with the intermediate held at each level (``intermediate=``) keys
    # ``missing=("intermediate",)``. The row T47 of the ``learned-rule-intermediate`` study covers
    # the fold-evaluated report on rows at each level, and the row T48 covers a known regime
    # through the same fold-evaluated controlled-direct-effect path. Every other composition with
    # an intermediate matches no row.
    # X11 (i): the learned-rule value as the mean over R splits. The key reads ``repeated``
    # beside ``fold_evaluated``, so fold targeting, weights and clusters, which key other
    # splitting, weighting and dependence axes, match no row.
    rows.append(
        point_row(
            "T38.split_mean",
            ["learned-rule-split-mean"],
            families=("P11",),
            splitting=("fold_evaluated", "repeated"),
            cells=["non_exceptional", "misspecified_limit"],
            # Roadmap: X11.
            limits=[
                "The study measures unweighted rows with pooled targeting and no id, at ten "
                "folds and repeats=5. A fit with weights, fold targeting or clusters at "
                "repeats above 1 matches no row and is experimental, and clusters refuse.",
                "The key holds neither the fold count nor the repeat count, so a fit at "
                "another repeat count reads supported on the linearity argument, which covers "
                "any fixed repeat count, and no cell measures it.",
                "The band cannot separate the declared variance from the mean of the split "
                "variances, which was 1.2% to 1.6% higher in the pilot. The formula and the "
                "per-split truth rest on the unit witnesses.",
                "The exceptional and weak-blip laws are not measured.",
            ],
        )
    )
    # X11 (g): the learned-rule value when a blip or a weighted-classification rule learner
    # sets each fold's rule. The qualifier ``rule_learner_<loss>`` keys the loss, so the plug-in
    # row T24 never covers these fits and each loss has its own row. The splitting axis reads
    # ``fold_evaluated`` without ``repeated``, and weights, clusters and fold targeting key
    # other axes, so a fit that composes a rule learner with any of them matches no row.
    # SE ratio and coverage of each loss at n = 4,000 (``interval_calibration``), 2,000 (primary)
    # and 1,000 (``small_sample_diagnostic``), from the committed results of the study.
    measured = {
        "blip": (
            "1.0080 and 0.9501 at n = 4,000, 0.9644 and 0.9375 at n = 2,000, and 0.9615 and "
            "0.9410 at n = 1,000"
        ),
        "weighted_classification": (
            "0.9886 and 0.9456 at n = 4,000, 0.9525 and 0.9380 at n = 2,000, and 0.9557 and "
            "0.9325 at n = 1,000"
        ),
    }
    for loss, reading in measured.items():
        rows.append(
            point_row(
                f"T39.{loss}",
                ["learned-rule-learners"],
                families=("P11",),
                splitting=("fold_evaluated",),
                qualifiers=[f"rule_learner_{loss}"],
                cells=[loss],
                # Roadmap: X11.
                limits=[
                    "The study measures unweighted rows with pooled targeting, repeats=1 and no "
                    "id. A rule-learner fit with weights, fold targeting, clusters or repeats "
                    "above 1 matches no row and is experimental.",
                    "The interval is calibrated at n = 4,000. At n = 1,000 and 2,000 the "
                    "standard error is about 3.5% to 5% small and the coverage about 0.93 to "
                    f"0.94. The SE ratio and the coverage are {reading}. The key holds no sample "
                    "size, so a smaller fit also reads supported.",
                    "The deficit is the covariance between folds, because each fold's rule is "
                    "fitted on the other folds' validation rows. It is a second-order remainder "
                    "of relative order about 1/n, larger for a pseudo-outcome rule learner than "
                    "for the plug-in rule, and it grows with the learner's variability.",
                    "The study measures a linear regression or a logistic regression on a "
                    "quadratic basis of two covariates, at one law. A more flexible rule learner "
                    "rests on the theory alone and may need a larger n for the same calibration.",
                    "The fold-locality control shows that the instrument resolves a rule learned "
                    "on the validation rows. The subtler leak, outer nuisances reused for the "
                    "pseudo-outcome, rests on the unit witnesses W-g3 and W-g4.",
                    "The value gain over the plug-in rule is descriptive and carries no test.",
                ],
            )
        )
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
        "about 200 rows and about 17 treated rows per stratum-fold. The key holds neither the "
        "fold count nor the stratum shares. With 10 folds at n = 500 the fit refuses about 14% "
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
    # X11 (m) (X11 PR E2): the learned-rule value inside baseline strata, E1's construction
    # with the fold rule as the regime. The qualifier ``strata`` keys it, so T24 never covers
    # it. A rule learner keys ``rule_learner_<loss>`` beside ``strata``, fold targeting and
    # clusters key other axes and ``repeats`` above 1 keys ``repeated``, so each of those
    # compositions matches no row. The rows run over the outcome kind and the weighting,
    # because each outcome has a weighted cell. The numbers are the committed results of the
    # study (``tests/canonical/learned_rule_strata``).
    learned_strata_limits = [
        "The study measures the plug-in rule learner (LearnedRule()) on rows or with a known "
        "weight, with pooled targeting, complete data, no id and repeats=1. A rule-learner "
        "loss, fold targeting, clusters or repeats above 1 with strata matches no row.",
        "The target is data-adaptive: the boundary stratum's value varies with the learned "
        "rules, and a stratum the rules treat alike has a fixed target. Intervals are "
        "pointwise (simultaneous=False); the band and repeats > 1 are not measured. The rule "
        "boundary was never placed in the smallest stratum.",
        "Every outcome learner of the study is a correctly specified parametric model on "
        "(A, W1, W2, S). A flexible learner rests on the theory alone.",
        "The unnormalised-curve control and, on the bounded outcome, the share-dropped "
        "control show that the instrument resolves a gross normalisation error and a missing "
        "share term. The fold-local stratum share rests on the unit witnesses.",
        "The targeting control's learner sees neither W1 nor the stratum, and each of its "
        "truths is the harness refit with that learner. It shows that targeting repairs a "
        "stratum-blind initial fit at a learned rule, not a subtle misspecification within a "
        "stratum.",
    ]
    learned_outcome_limits = {
        "binary": [
            "Measured at n = 1,000 with 5 folds and three strata whose smallest share is 0.2, "
            "on laws whose blip has a nonzero slope at the rule boundary: 1.5 on a bounded "
            "outcome and 3.0 on the logit scale on a binary outcome. The boundary fell in a "
            "stratum of share 0.35 (bounded) or 0.45 (binary), and the five fold rules "
            "disagreed on about 8% and 14% of that stratum's rows. With a weaker margin the "
            "fold rules disagree on more of the sample, the target moves with them, and the "
            "interval under-covers because the variance of learning the rule is not yet "
            "negligible. At the binary blip 0.1 - 0.3 W1 the study's diagnostic cell reads "
            "coverage 0.915 to 0.939 in every stratum and marginally, with the fold rules "
            "disagreeing on 44% of the boundary stratum. At -0.6 + 1.5 W1 the boundary "
            "stratum reads an SE ratio of 0.968 while the other strata are calibrated. The "
            "unstratified learned-rule fit under-covers alike on the same draws, so this is "
            "the finite-sample weak-margin limit of the learned-rule value (roadmap F27, the "
            "weak_blip row of the learned-rule boundary study), not of the stratified "
            "construction.",
            "The share term of the marginal curve carries too little of the variance on the "
            "binary outcome to be resolved there. It is tested on the bounded outcome.",
        ],
        "continuous": [
            "Measured at n = 1,000 with 5 folds and three strata whose smallest share is 0.2, "
            "on a beta law on (0, 1) with q_bounds=(0, 1) whose blip has slope 1.5 at the rule "
            "boundary. The boundary fell in a stratum of share 0.35, and the five fold rules "
            "disagreed on about 8% of that stratum's rows. With a weaker margin the fold rules "
            "disagree on more of the sample and the interval under-covers, as the "
            "unstratified learned-rule fit does (roadmap F27, the weak_blip row of the "
            "learned-rule boundary study).",
        ],
    }
    for weighted in (False, True):
        for kind, outcome in (("binary", BINARY), ("continuous", BOUNDED)):
            scenario = ("binary_steep" if kind == "binary" else "") + (
                ("_weighted" if kind == "binary" else "weighted")
                if weighted
                else ("" if kind == "binary" else "unweighted")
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
                    f"T41.{kind}_weighted" if weighted else f"T41.{kind}",
                    ["learned-rule-strata"],
                    families=("P11",),
                    outcome=outcome,
                    weighting="fixed" if weighted else "none",
                    splitting=("fold_evaluated",),
                    qualifiers=["strata"],
                    cells=[scenario],
                    # Roadmap: X11, F27.
                    limits=[
                        *learned_strata_limits,
                        *learned_outcome_limits[kind],
                        *weight_limits,
                    ],
                )
            )
    # X11 (e) (X11 PR F1): the stacked report of the learned-rule value, ``cv_evaluation=False``
    # with pooled targeting, keyed ``stacked``. Fold targeting keys ``fold_targeted``, strata
    # key ``strata``, a rule learner keys ``rule_learner_<loss>`` and ``repeats`` above 1 keys
    # ``repeated``, so each of those compositions matches no row, and neither does a weighted
    # clustered fit or one under the t reference. The study's cluster cell passed every clause
    # of its pre-declared ``UNEQUAL_CLUSTERS_RULE`` (``tests/studies/learned_rule_stacked.py``),
    # so ``T42.clustered`` declares ``unequal_clusters`` with the measured scope in its limits,
    # and ``point_key`` still adds the qualifier, which keeps every fold-evaluated row off such
    # a fit. The numbers are the committed results (``tests/canonical/learned_rule_stacked``).
    stacked_limits = [
        "The study measures the pointwise stacked interval of the plug-in rule (LearnedRule()) "
        "at nominal n = 2,000 with 10 folds, repeats=1, pooled targeting, complete data and "
        "the RM30 logistic learners, in three settings: equal folds on rows, a known weight, "
        "and 200 clusters. Strata, fold targeting, a rule-learner loss, repeats above 1 and "
        "weights with clusters under the stacked report match no row. The key holds neither "
        "the fold count, the sample size nor the learner, so another n, V or learner reads "
        "supported and was not measured.",
        "The target is data-adaptive: sum_v (W_v/W) Psi_{d_v}(P0), each fold weighted by its "
        "share of the rows (of the weight mass under weights=). At unequal folds it is not the "
        "fold-evaluated target. The calibration verdicts cannot tell the two targets apart in "
        "these cells. The weighting rests on the unit witnesses and the harness's fold-weight "
        "check.",
        "The stacked variance is not guaranteed to be at least the fold-evaluated second "
        "moment, because the cross term of the variance identity can be negative. Over the "
        "primary replications the mean cross term is -0.09% to -0.16% and the between-fold "
        "term +0.02% to +0.03% of that second moment, which moves the SE by under 0.1%, far "
        "below the study's resolution, so no calibration reading is attributed to them. Both "
        "terms scale as V/n and are unmeasured at a smaller n or a larger V.",
        "The omitted-variable bound of a stacked fit weights each fold rule by its fold's "
        "share of the weight mass; this study does not measure it.",
        "No comparator: R polle's Algorithm 4 is the construction's source, not a pinned "
        "comparator.",
    ]
    unequal_clusters_limits = [
        "The cluster cell passed the study's pre-declared unequal_clusters rule, so this row "
        "declares unequal cluster sizes. It claims only the measured scope: about 200 clusters "
        "of size 5 to 15 in 10 folds, the size rising with the cluster's outcome effect "
        "(size-curve correlation 0.891, curve ICC 0.077), with no weights. Fits with 40 to 199 "
        "clusters share the key. The law's oracle puts the stacked ratio bias at about -0.03 SD "
        "at 40 clusters, but the interval was not measured there. A fit under the t reference "
        "(fewer than 40 clusters) matches no row.",
        "The fold-evaluated report keeps unequal_clusters by theory, not by a failed verdict: "
        "its ratio bias grows as V/sqrt(J) in SDs. On the same draws its error minus the "
        "stacked report's error is -0.00213 (MC SE 0.000015), about -0.11 stacked SDs, and the "
        "oracle puts its bias at about -0.29 SD at 40 clusters. At 200 clusters its interval "
        "would pass the same bands.",
    ]
    for suffix, weighting, dependence, qualifiers, cell, extra in (
        ("rows", "none", "iid", (), "rows", []),
        (
            "weighted",
            "fixed",
            "iid",
            (),
            "weighted",
            [
                "The study measures the known weight w = 1 + 1.5 * 1{W1 > 0} at the "
                "misspecified_limit law. Its calibration SE ratio below 1 (0.986) matches the "
                "fold-evaluated compositions cell of the same law (0.969) and is a property of "
                "that law. A fit with weights declared estimated reads experimental."
            ],
        ),
        (
            "clustered",
            "none",
            "clustered",
            ("unequal_clusters",),
            "clustered",
            unequal_clusters_limits,
        ),
        (
            "clustered_equal_sizes",
            "none",
            "clustered",
            (),
            "clustered",
            [
                "The cluster cell draws unequal sizes that rise with the outcome effect. Equal "
                "sizes are the case in which neither report carries a ratio bias, and the same "
                "variance rule applies, but no cell draws them under the stacked report. A "
                "weighted clustered fit or a fit under the t reference matches no row.",
            ],
        ),
    ):
        rows.append(
            point_row(
                f"T42.{suffix}",
                ["learned-rule-stacked"],
                families=("P11",),
                weighting=weighting,
                splitting=("stacked",),
                dependence=dependence,
                qualifiers=qualifiers,
                cells=[cell],
                # Roadmap: X11.
                limits=[*stacked_limits, *extra],
            )
        )
    # X11 (a) (X11 PR F2): the in-sample fit of one plug-in rule learned on every row,
    # ``cross_fit=False``, keyed ``in_sample`` with the learner families. The row declares both
    # families ``parametric`` and nothing else, because the study's declared support condition
    # held: both primary tests, every ``interval_calibration`` verdict and the
    # ``targeting_necessity`` verdicts passed. An adaptive learner keys ``adaptive``, known
    # treatment probabilities key ``known`` and ``known_mechanism``, and a rule learner keys
    # ``rule_learner_family`` and ``rule_learner_<loss>``, so each of those fits matches no row.
    # The numbers are the committed results (``tests/canonical/learned_rule_in_sample``).
    rows.append(
        point_row(
            "T43",
            ["learned-rule-in-sample"],
            families=("P11",),
            splitting=("in_sample",),
            options={
                "outcome_learner_family": "donsker",
                "treatment_learner_family": "donsker",
            },
            cells=["non_exceptional", "misspecified_limit"],
            # Roadmap: X11.
            limits=[
                "The study measures the pointwise in-sample interval of the plug-in rule "
                "(LearnedRule(), cross_fit=False) at n = 2,000 on two RM30 laws: one whose "
                "interaction logistic outcome model is correct (non_exceptional) and one whose "
                "model cannot represent the blip (misspecified_limit), both marked parametric, "
                "with a correct logistic treatment model. Binary outcome and treatment, iid "
                "rows, no weights. Rule learners, known treatment probabilities, weights, "
                "clusters, strata, continuous outcomes and more than two arms match no row. "
                "A fit with fewer than 2,000 rows, or an outcome model of more than 6 columns, "
                "reads experimental. Within that size the key holds neither n nor the learner "
                "beyond its family, so a larger n or another parametric learner reads supported "
                "and was not measured.",
                "The target is Psi_{d_n}(P0), the value of the one rule learned on every row. "
                "At this size the calibration verdicts cannot tell it from the fold-average "
                "target of the cross-fitted fit: the SD of the gap between the two targets is "
                "0.008 (non_exceptional) and 0.015 (misspecified_limit) error SDs. The unit "
                "witnesses establish which rule the truth reads, and that known treatment "
                "probabilities enter the clever covariate; no verdict here sees either.",
                "The in-sample point is optimistic: the primary standardized bias is +0.16 "
                "(non_exceptional) and +0.21 (misspecified_limit) error SDs. A passed bias leg "
                "means within 0.25 SD at n = 2,000, not unbiased. The bias was measured at "
                "n = 2,000 only. Theory makes it vanish beside the SE as n grows once the rule "
                "settles (C3a), and smaller samples lean further.",
                "The interval needs the learned rule to settle (C3a). For a fixed-form outcome "
                "model whose limit benefit is near zero, the rule changes between samples and "
                "the point leans further: with RM30's drop_w1 learner the rule flipped in "
                "19.4% of draws, and the targeted bias was +0.13 SD on settled draws, +1.07 SD "
                "on flipped ones and +0.31 SD overall, with coverage 0.938. The row covers such "
                "fits, and no check in the package detects them.",
                "The necessity learner WithoutW1MainLogistic replaced the plan's drop_w1 "
                "learner before the run, because the drop_w1 rule does not settle at this n "
                "(C3a): from the law it flips in about 17.5% of samples. Cross-fitted, the same "
                "drop_w1 learner on the same law reads -0.009 SD (learned-rule-cvtmle).",
                "Adaptive in-sample outcome learners are outside the row: they key adaptive "
                "and warn (InSampleLearnerWarning), and the interpolating control's SE ratio "
                "of 0.391, with coverage 0, shows why.",
                "One declared misspecified_limit calibration draw of 7,200 raised two lbfgs "
                "convergence warnings, in the fit and in its truth refit, and was kept. No "
                "primary fit warned.",
                "No comparator: no maintained package fits the in-sample learned-rule TMLE.",
            ],
        )
    )
    # X11 (c) (X11 PR G): the learned rule beside known regimes (``interventions=``), with each
    # known value and each contrast ``ate_learned_rule``, keyed ``known_regimes``. One row for
    # each report, because the study's declared support condition held for both: the five
    # primary tests, every ``interval_calibration``, ``conservative_coverage`` and
    # ``contrast_covariance`` verdict of that report's labels, and the ``targeting_necessity``
    # verdicts passed. A row labels every estimate of a fit, so each covers the three P11 names.
    # Weights, clusters, strata, fold targeting, a rule learner, repeats above 1, the in-sample
    # fit and known treatment probabilities key other axes or qualifiers, so each of those
    # compositions matches no row. The numbers are the committed results
    # (``tests/canonical/learned_rule_contrast``).
    contrast_limits = [
        "The study measures the pointwise intervals of the plug-in rule (LearnedRule()) beside "
        "Static(1) and Static(0) at n = 2,000 with 10 equal folds, repeats=1, pooled "
        "targeting, the RM30 interaction logistic outcome model and a correct logistic "
        "treatment model fitted by maximum likelihood, on two RM30 laws. Binary outcome and "
        "treatment, iid rows, no weights. The key holds neither n, the fold count nor the "
        "learner, so another n, V or learner reads supported and was not measured.",
        "The key also covers compositions no cell measured: reference= naming the learned "
        "rule (sign-flipped contrasts), known dynamic Rule regimes and more than two known "
        "regimes. Each rests on the unit witnesses W-c1 and W-c2 and the linearity argument, as "
        "T38.split_mean does for its repeat count. A Stochastic regime, a subclass of Static "
        "or Rule and a user-written known density key known_stochastic_regimes, and a "
        "NaturalCourse() keys natural_course, so none of them matches these rows; the rows T58 "
        "of the learned-rule-contrast-comparators study cover them.",
        "On the misspecified_limit law (conservative_coverage) the cells claim coverage of each "
        "parameter at or above 0.92 when the outcome model cannot represent the treated arm, "
        "not SE calibration, and the study does not show that these intervals are "
        "conservative. The reported curves omit the treatment model's projection term. "
        "Corollary 2 (eq. 11) of van der Laan and Luedtke (2015) makes that variance "
        "conservative for a maximum-likelihood g in a correct model, and the paper extends "
        "this to the cross-validated TMLE by analogy only; the contrasts' version is the "
        "research session's own derivation, not a statement in the paper. On this law the "
        "omitted term is negligible (predicted SE ratio at most 1.0005), so the study tests "
        "neither conservativeness nor the analogy.",
        "The known_0 cells read an outcome arm the model represents correctly (the two laws "
        "share Qbar0(0, W)), so they are not misspecified-outcome evidence.",
        "The misspecified-outcome coverage was measured only with a correct parametric g "
        "fitted by maximum likelihood. A known g (treatment_probabilities=, which keys "
        "known_mechanism and matches no row) and a super-learner g were not measured.",
        "The necessity pair reads the contrast against Static(0) only. Against Static(1) the "
        "drop_w1 learner's limit rule is Static(1), so that contrast is degenerate: it was "
        "exactly zero in 62% of the 4,000 pilot draws.",
        "Pointwise intervals: the simultaneous band of a contrast fit refuses. No comparator: "
        "no maintained package fits a cross-validated TMLE of a learned rule beside known "
        "regimes.",
        "The harness counts solver warnings: one necessity draw of 1,200 raised two and was "
        "kept, and no primary, calibration or coverage draw warned. No rule reads the counts.",
    ]
    # The realized SE ratio and coverage of each positive, in the order value, Static(1),
    # Static(0), the contrast against Static(1), the contrast against Static(0).
    contrast_measured = {
        "fold_evaluated": (
            "The non_exceptional calibration positives read SE ratios of 0.975, 0.999, 1.004, "
            "0.996 and 0.993 with coverage 0.946, 0.950, 0.956, 0.948 and 0.953 (5,600 draws). "
            "The misspecified_limit positives read SE ratios of 0.997, 1.004, 1.003, 0.996 and "
            "0.991 with coverage 0.950, 0.951, 0.951, 0.947 and 0.942 (3,200 draws). The lowest "
            "primary cell, the contrast against Static(0), read SE ratio 0.970 and coverage "
            "0.937 at 1,200 draws, inside the primary rules; its calibration cell reads 0.993 "
            "and 0.953."
        ),
        "stacked": (
            "The non_exceptional calibration positives read SE ratios of 0.975, 0.999, 1.004, "
            "0.996 and 0.993 with coverage 0.946, 0.950, 0.956, 0.948 and 0.953 (5,600 draws). "
            "The misspecified_limit positives read SE ratios of 0.997, 1.004, 1.003, 0.995 and "
            "0.991 with coverage 0.950, 0.951, 0.951, 0.947 and 0.942 (3,200 draws). The "
            "stacked point equals the fold-evaluated one at equal folds without weights, as in "
            "every draw here, so the primary and necessity verdicts read it too. Without weights "
            "or clusters the folds of a covered fit differ by a few rows, and only the variance "
            "rule differs."
        ),
    }
    for report in ("fold_evaluated", "stacked"):
        rows.append(
            point_row(
                f"T44.{report}",
                ["learned-rule-contrast"],
                families=("P11",),
                splitting=(report,),
                qualifiers=["known_regimes"],
                cells=["non_exceptional", "misspecified_limit"],
                # Roadmap: X11.
                limits=[contrast_measured[report], *contrast_limits],
            )
        )
    # X123 (d): the learned rule beside known stochastic regimes (``known_stochastic_regimes``)
    # and the natural course (``natural_course``), each beside ``known_regimes``. Three rows per
    # report, as ``SUPPORT_ROWS`` of ``tests/studies/learned_rule_contrast_comparators.py``
    # declared them before the run, because each declared condition held: the primary tests of
    # the row's tags, every ``interval_calibration`` verdict of its tags under that report, every
    # ``conservative_coverage`` and ``contrast_covariance`` verdict of its contrasts under that
    # report, and, for the combined and stochastic rows, the ``targeting_necessity`` verdicts. A
    # row labels every estimate of a fit. The numbers are the committed results
    # (``tests/canonical/learned_rule_contrast_comparators``).
    comparator_limits = [
        "The study measures the pointwise intervals of the plug-in rule (LearnedRule()) at "
        "n = 2,000 with 10 equal folds, repeats=1, pooled targeting, the RM30 interaction "
        "logistic outcome model and a correct logistic treatment model fitted by maximum "
        "likelihood, on two RM30 laws, in two fits per draw: beside Static(0), coin (treat "
        "with probability 0.5), offer (treat with probability 0.5 where W1 > 0) and "
        "NaturalCourse(), and beside NaturalCourse() alone. Binary outcome and treatment, iid "
        "rows, no weights. The key holds neither n, the fold count, the learner nor the "
        "density, so another n, V, learner or known density reads supported and was not "
        "measured.",
        "The primary tests (1,600 draws, all eleven parameters) read coverage 0.939 to 0.955, "
        "SE ratios 0.974 to 1.035 and standardized biases -0.018 to +0.029. The necessity pair "
        "reads the contrast against offer: the targeted fit with the drop_w1 learner reads "
        "standardized bias -0.020 and its untargeted plug-in +3.58.",
        "On the misspecified_limit law (conservative_coverage, 4,000 draws) the cells claim "
        "coverage of each contrast at or above 0.92 when the outcome model cannot represent the "
        "treated arm, not SE calibration or conservativeness. The contrasts read coverage "
        "0.943 to 0.949 and SE ratios 0.979 to 1.007 under either report.",
        "The covariance is needed: read at correlation one the contrasts cover 0.047 to 0.529, "
        "and read as independent their SE ratios are 1.34 to 2.25.",
        "One misspecified_limit draw of 4,000 raised five lbfgs convergence warnings and six "
        "necessity draws of 1,200 one or two; each was kept, and removing them moves no verdict. "
        "No primary or calibration draw warned. Pointwise intervals only. No comparator: no "
        "maintained package fits a cross-validated TMLE of a learned rule beside these "
        "comparators.",
    ]
    comparator_measured = {
        "stochastic": (
            "The non_exceptional calibration positives (10,000 draws) of coin, offer and the "
            "contrasts against Static(0), coin and offer read SE ratios of 1.010, 1.012, 0.994, "
            "0.987 and 0.977 with coverage 0.953, 0.955, 0.947 to 0.948. The contrast against "
            "offer reads 0.977 with 99% interval 0.959 to 0.996 under either report, inside the "
            "band, so its SE is about 2% small at n = 2,000. The misspecified-law cells measure "
            "coverage only; the shared-g projection term is predicted negligible on that law."
        ),
        "natural_course": (
            "The non_exceptional calibration positives (10,000 draws) of the natural-course mean "
            "and the contrast against it read SE ratios of 1.008 to 1.010 and 0.986 to 0.989 "
            "with coverage 0.952 and 0.947, from either fit and report. With a misspecified "
            "outcome model and a maximum-likelihood g there is no conservativeness result: the "
            "reported variance misses Var(P) - 2 Cov(D_N, P), of either sign, predicted about "
            "0.998 as an SE ratio on misspecified_limit, where the contrasts read 0.980 to 0.983 "
            "and coverage 0.946 to 0.947. A natural course beside a static or rule regime shares "
            "this key without being fitted; its learned column moves through the joint "
            "fluctuation by about 0.05 SE, and the row rests that composition on the stacking "
            "argument."
        ),
    }
    comparator_rows = {
        "combined": (
            ("known_regimes", "known_stochastic_regimes", "natural_course"),
            [comparator_measured["stochastic"], comparator_measured["natural_course"]],
        ),
        "stochastic": (
            ("known_regimes", "known_stochastic_regimes"),
            [comparator_measured["stochastic"]],
        ),
        "natural_course": (
            ("known_regimes", "natural_course"),
            [comparator_measured["natural_course"]],
        ),
    }
    for comparator_row, (comparator_qualifiers, comparator_texts) in comparator_rows.items():
        for report in ("fold_evaluated", "stacked"):
            rows.append(
                point_row(
                    f"T58.{comparator_row}.{report}",
                    ["learned-rule-contrast-comparators"],
                    families=("P11",),
                    splitting=(report,),
                    qualifiers=comparator_qualifiers,
                    cells=["non_exceptional", "misspecified_limit"],
                    # Roadmap: X123.
                    limits=[*comparator_texts, *comparator_limits],
                )
            )
    # X11 (f) (X11 PR I): the value of the optimal rule, the fixed parameter Psi_d0, read from the
    # fold-evaluated CV-TMLE of the learned-rule value, keyed family ``P12``. One row, for the
    # fold-evaluated report on rows with the known treatment mechanism, because the study's
    # declared support condition held: the primary bias leg, coverage floor and SE sanity, every
    # ``interval_calibration`` verdict and the ``optimal_target_control`` verdict passed. An
    # estimated g drops ``known_mechanism``, and repeats above 1, clusters, fold targeting, a
    # rule learner, the stacked report and more than two arms key other axes or qualifiers, so
    # each of those compositions matches no row. The numbers are the committed results
    # (``tests/canonical/learned_rule_optimal_value``).
    rows.append(
        point_row(
            "T46",
            ["learned-rule-optimal-value"],
            families=("P12",),
            splitting=("fold_evaluated",),
            qualifiers=("known_mechanism",),
            cells=["non_exceptional", "wrong_limit"],
            # Roadmap: X11.
            limits=[
                "The study measures the pointwise interval of the value of the optimal rule "
                "(OptimalRuleValue(), estimands=['ey_optimal_rule']) at n = 2,000 on one law: a "
                "binary treatment and outcome, ten equal folds, pooled targeting, the plug-in "
                "rule, repeats=1, iid rows, no weights, strata or known regimes. The treatment "
                "mechanism is known (treatment_probabilities=). The outcome model is a "
                "correctly specified parametric logistic model, so its limit rule is the "
                "optimal rule, and the blip 0.1 + W1 has no tie set and a bounded density at 0 "
                "(margin exponent 1, verified analytically). The key sees neither the learner, "
                "the law nor n, so a misspecified or flexible learner, a law with ties, a "
                "steeper margin or another n reads supported and was not measured.",
                "The interval covers the optimal value only up to the regret, the gap between "
                "the optimal value and the value of the fold rules, which is O_P(1/n) under "
                "these conditions. The calibration cell's mean regret is 0.00138, 0.09 "
                "estimate SDs: against the optimal value it reads standardized bias -0.088, SE "
                "ratio 0.997 and coverage 0.949 (13,200 draws), and against the realized rule "
                "value +0.004, 1.006 and 0.952. The primary bias interval, -0.0026 to -0.0007 "
                "(1,600 draws), excludes zero because of the regret, and the regret's spread "
                "lowers the SE ratio against the optimal value by about 0.9%. One n is "
                "measured, so the rate is not shown.",
                "The target control runs at n = 2,500, not 2,000. With a learner whose limit "
                "rule treats nobody while the optimal rule treats 29.3%, the interval covers the "
                "value of the learner's limit rule and misses the optimal value: coverage 0.09 "
                "of the optimal value, 0.958 of the realized rule value, mean regret 0.0450.",
                "An estimated g is a reading, not a claim, and has no row: at 1,200 draws its "
                "bias interval is -0.0026 to -0.0004, its SE ratio 0.975 and its coverage 0.948 "
                "(99% interval 0.930 to 0.963). Such a fit drops known_mechanism and reads "
                "experimental.",
                "On a law whose blip is zero on 60% of the population no claim is made. The "
                "interval under-covers there, coverage 0.912 with SE ratio 0.888 against the "
                "optimal value and 0.919 with 0.893 against the realized rule value, because "
                "the fold rules do not settle on the tie set (disagreement 0 to 0.735, mean "
                "0.280), not because of the regret (mean 0.00086).",
                "A rule learner, clusters, repeats above 1, fold targeting, the stacked report, "
                "more than two arms and an estimated g stay experimental. Weights, strata, known "
                "regimes beside the optimal value, the in-sample fit and an intermediate held "
                "at a level, each with the known mechanism, have the rows T57. No comparator: "
                "no maintained package fits a cross-validated TMLE of the value of the optimal "
                "rule. No draw raised a solver warning.",
            ],
        )
    )
    # X11 (j) (X11 PR J): the plug-in rule at A with a binary intermediate held at each level
    # (``intermediate=``), keyed ``missing=("intermediate",)``, and a known regime through the
    # same fold-evaluated controlled-direct-effect path. Two rows, for the fold-evaluated report
    # on rows, because the study's declared support conditions held: for T47 the primary bias
    # leg, coverage floor and SE sanity at both levels, every learned ``interval_calibration``
    # verdict and the ``targeting_necessity`` verdicts; for T48 every known-rule
    # ``interval_calibration`` verdict. Weights, clusters, strata, fold targeting, repeats above
    # 1, the stacked and in-sample reports, more than two arms, a known g and a rule learner key
    # other axes or qualifiers or refuse, so each of those compositions matches no row. The
    # numbers are the committed results (``tests/canonical/learned_rule_intermediate``).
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
            "T47",
            ["learned-rule-intermediate"],
            families=("P11",),
            missing=("intermediate",),
            splitting=("fold_evaluated",),
            cells=["cde_z0", "cde_z1", "learned_z0", "learned_z1", "drop_w1_z0", "drop_w1_z1"],
            # Roadmap: X11.
            limits=[
                "The study measures the pointwise interval of the plug-in rule (LearnedRule()) "
                "fitted with intermediate=, one result per level of the intermediate. Each "
                "level's interval targets the value of that level's own fold rules, V^-1 sum_v "
                "E0 Qbar0(d^z_nv(W), z, W). That is neither the value of the optimal rule at "
                "that level nor the jointly optimal pair of treatment and intermediate. The "
                "optimal rules at the two levels differ on 30% of the population.",
                intermediate_limits[0],
                "The calibration positive reads SE ratio 0.998 (99% interval 0.985 to 1.010) "
                "and coverage 0.949 at z = 0, and 0.983 (0.971 to 0.996) and 0.946 at z = 1 "
                "(20,000 draws). The primary cells read coverage 0.946 and 0.931 and SE ratio "
                "1.002 and 0.977 (1,200 draws). Plug-in learned rules read slightly below 1 at "
                "n = 2,000, the between-fold covariance that T39 describes.",
                "Coverage is an average over samples. In samples whose learned rule sent few "
                "rows to one arm, the interval covered less, because the same sample that "
                "favors a one-sided rule overstates its value. At z = 1, 80 of 4,000 draws "
                "were such samples and covered 0.86 (section 'Draws whose rule sends few rows to "
                "one arm' of learned-rule-ovb-limits).",
                "The control without the factor 1{Z = z} / q of the clever covariate reads SE "
                "ratio 0.591 and 0.731, so the instrument resolves a variance missing that "
                "factor. With an outcome model that omits W1, a confounder of A, Z and Y, the "
                "untargeted plug-in is biased by +0.099 and -0.024 and targeting removes it; its "
                "limit rules treat everyone at z = 0 and nobody at z = 1, so the pair tests a "
                "gross misspecification, not a subtle one.",
                intermediate_limits[1],
                intermediate_limits[2],
            ],
        )
    )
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
    # X11 (f3) (X11 PR 2): the value of the optimal rule under the five compositions PR 2 admits,
    # each with the known treatment mechanism: fixed weights (with the weighted population's own
    # mechanism supplied), strata, known regimes beside it (``ate_optimal_rule``), the in-sample
    # fit with the learner families of condition C5a, and an intermediate held at each level. One
    # P12 row per composition, as ``SUPPORT_ROWS`` of
    # ``tests/studies/learned_rule_optimal_compositions.py`` declared them before the run, because
    # each declared condition held: the primary bias leg, coverage floor and SE sanity of every
    # parameter of the setting, every ``interval_calibration`` verdict of its labels, and for the
    # weighted row both ``weighted_target_control`` verdicts. An estimated g drops
    # ``known_mechanism``, and the stacked report, fold targeting, repeats above 1, clusters, a
    # rule learner, estimated weights and more than two arms key other axes or qualifiers, so each
    # of those compositions matches no row. The numbers are the committed results
    # (``tests/canonical/learned_rule_optimal_compositions``).
    compositions_limits = [
        "The study measures n = 2,000 on one law per setting (RM30's non_exceptional law, and "
        "the learned-rule-intermediate law for the intermediate): a binary treatment and "
        "outcome, ten equal folds, pooled targeting, the plug-in rule, repeats=1 and iid rows, "
        "with a correctly specified parametric logistic outcome model, so its limit rule is the "
        "optimal rule of the setting. The key holds neither the learner, the law nor n, so a "
        "misspecified or flexible learner, a law with ties, a steeper margin or another n reads "
        "supported and was not measured. T57.in_sample alone narrows this: fewer than 2,000 rows, "
        "more than 6 outcome-model columns or an adaptive learner reads experimental.",
        "The interval covers the optimal value only up to the regret, the gap between the "
        "optimal value and the value of the fold rules. Its mean is 0.0012 to 0.0028 across "
        "the labels, and the calibration standardized bias against the fixed truth runs from "
        "-0.153 to +0.096.",
        "An estimated g drops known_mechanism and reads experimental, and so do estimated "
        "weights, the stacked report, fold targeting, repeats above 1, clusters, a rule "
        "learner and more than two arms. No comparator: no maintained package fits a "
        "cross-validated TMLE of the value of the optimal rule under these compositions. No "
        "fit failed, and no draw raised a solver warning.",
    ]
    compositions_rows: dict[str, dict[str, Any]] = {
        "weighted": {
            "weighting": "fixed",
            "qualifiers": ("known_mechanism",),
            "cells": [
                "weighted",
                "weighted__declared",
                "weighted__target_gap_control",
                "weighted__unweighted_rule_control",
            ],
            "limits": [
                "It covers fixed observation weights with the weighted population's own "
                "treatment mechanism supplied as treatment_probabilities=; the cell measures the "
                "weight 1 + A Y with g_w = g0 E[w | A, W] / E[w | W]. Supplying the design "
                "mechanism g0 beside weights that depend on the treatment or the outcome is the "
                "Fix-16 defect, which the key cannot see and no cell measures.",
                "The target is the optimal value of the weighted population, 0.690108 under "
                "1 + A Y, whose optimal rule treats a further 0.347 of the population. The "
                "calibration positive reads SE ratio 0.972 (99% interval 0.955 to 0.990) and "
                "coverage 0.940 (10,000 draws), so the SE is about 3% small at n = 2,000. Read "
                "against the unweighted optimal value the interval covers 0.000, and against "
                "the weighted value of the unweighted optimal rule 0.503 (1,200 draws).",
            ],
        },
        "strata": {
            "qualifiers": ("known_mechanism", "strata"),
            "cells": [
                "strata",
                "strata_all__declared",
                "strata_s0__declared",
                "strata_s1__declared",
            ],
            "limits": [
                "Each stratum of one binary baseline column targets its own optimal value, and "
                "the marginal estimate the optimal value. The calibration positives read SE "
                "ratios 0.989, 0.996 and 0.993 and coverage 0.946, 0.948 and 0.948 (marginal, "
                "W2 = 0, W2 = 1; 10,000 draws). The control without the stratum share reads SE "
                "ratio 0.50, so the instrument resolves a gross normalisation error only; the "
                "fold-local share rests on the unit witnesses.",
            ],
        },
        "known_regimes": {
            "qualifiers": ("known_mechanism", "known_regimes"),
            "cells": ["known_regimes", "contrast_1__declared", "contrast_0__declared"],
            "limits": [
                "It covers the contrasts ate_optimal_rule[...] of the optimal value against "
                "Static(1) and Static(0). The calibration positives read SE ratio 0.977 (99% "
                "interval 0.960 to 0.995) and 0.988 (0.970 to 1.006), coverage 0.937 and 0.941 "
                "(10,000 draws), so the SE of the contrast against Static(1) is about 2% small "
                "at n = 2,000. Other known regimes, and reference= naming the learned rule, "
                "read supported and were not measured.",
            ],
        },
        "in_sample": {
            "splitting": ("in_sample",),
            "qualifiers": ("known_mechanism",),
            "options": {
                "outcome_learner_family": "donsker",
                "treatment_learner_family": "known",
            },
            "cells": ["in_sample", "in_sample__declared"],
            "limits": [
                "It covers the in-sample fit (cross_fit=False) of the one rule learned on every "
                "row with a parametric outcome learner and the known mechanism, under condition "
                "C5a. The calibration positive reads SE ratio 1.000 (99% interval 0.982 to "
                "1.018), coverage 0.950 and standardized bias +0.096 against the optimal value "
                "(10,000 draws). Against the value of the rule it learned the standardized bias "
                "is +0.179: the in-sample lean, which the regret partly offsets.",
            ],
        },
        "intermediate": {
            "missing": ("intermediate",),
            "qualifiers": ("known_mechanism",),
            "cells": ["intermediate", "intermediate_z0__declared", "intermediate_z1__declared"],
            "limits": [
                "Each level z of a binary intermediate targets the optimal value with Z held at "
                "z, not the value of the total-effect rule. The calibration positives read SE "
                "ratio 0.984 and 1.002 and coverage 0.942 and 0.946 (z = 0, z = 1; 10,000 "
                "draws). The cell cannot tell a fit that ignores Z: the total-effect optimum is "
                "0.44 and 0.46 SEs from the two level truths. That rests on the bit-for-bit "
                "identity with the learned-rule fit, which learned-rule-intermediate measures, "
                "and on the unit witnesses.",
            ],
        },
    }
    for setting, declared in compositions_rows.items():
        own = declared.pop("limits")
        rows.append(
            point_row(
                f"T57.{setting}",
                ["learned-rule-optimal-compositions"],
                families=("P12",),
                splitting=declared.pop("splitting", ("fold_evaluated",)),
                # Roadmap: X11.
                limits=[*own, *compositions_limits],
                **declared,
            )
        )
    # P1 (c): the learned-rule value when the EP curve sets each fold's rule
    # (``LearnedRule(loss="ep", modifiers=...)``), keyed ``rule_learner_ep``. The plan named these
    # rows T49; the conditional-projection rows took T49 and T50 first. Two rows, for the
    # fold-evaluated report on rows, because every declared verdict of ``learned-rule-ep``
    # passed: the primary bias leg, coverage floor and SE sanity at both laws, every
    # ``interval_calibration`` positive at n = 16,000, the shrunken-SE and noise controls, and the
    # fold-locality control. The sizing reading admitted the rows (``T49_ADMITTED`` of
    # ``tests/studies/learned_rule_ep_properties.py``), and every row carries its ``T49_LIMITS``
    # sentence. The support key holds neither the sieve nor the final learner. The registered
    # ``learned-rule-ep-declared`` study measured a declared fixed-size sieve and a declared
    # final learner (P1 PR 1 part (v)): every gated cell passed, so both rows cite it, and any
    # declared sieve or final learner reads supported (plan 8.5). Its optimal-value cell with
    # the learner states no verdict, so ``ep_rule_condition`` of
    # ``cleverly.interventions.learned`` labels that one fit experimental. Weights, clusters,
    # fold targeting, repeats above 1, known regimes, a continuous outcome and an estimated g
    # for the optimal value key other axes or qualifiers, and three or more arms, an
    # intermediate and strata refuse. The numbers are the committed results
    # (``tests/canonical/learned_rule_ep`` and ``tests/canonical/learned_rule_ep_declared``).
    ep_limits = [
        "The study measures LearnedRule(loss='ep', modifiers=Modifiers(['W1', 'W2'], ...)) with "
        "sieve=None, the default sieve of six cosines of W1 plus the indicator of W2 with its "
        "size chosen by cross-validation over the inner folds, and the least-squares final "
        "stage, on unweighted rows with ten folds, pooled targeting, repeats=1 and no id, at "
        "two RM30 laws with the main-terms logistic outcome learner and a correct logistic "
        "treatment learner. The key holds neither the modifiers, the law, the learners nor n, "
        "so another modifier set, law, learner or n reads supported and rests on the theory "
        "alone.",
        "A declared sieve or final learner is measured with a fixed-size B-spline sieve and with "
        "a shallow gradient-boosting final learner (max_depth=2), each at n = 16,000 at both "
        "laws (learned-rule-ep-declared). The interval needs the fold rules to converge to a "
        "fixed rule (C3), which is a condition on the user's learner that the package cannot "
        "check; a more variable learner may need a larger n.",
        "Calibrated at n = 16,000 at these laws; at n = 4,000 the sizing pilot read an SE ratio "
        "of 0.970 and coverage 0.9365, about 6.5% excess error variance from learning the "
        "rule. The size moved from 4,000 to 16,000 after that pilot and before any declared "
        "draw.",
        "The exceptional law, where the effect is zero everywhere, under-covers: at n = 2,000 "
        "the coverage is 0.901 (99% interval 0.885 to 0.916) and the SE ratio 0.833. The fold "
        "curves have no fixed sign there, so condition C3 fails, and no check in the package "
        "detects such a law. The row makes no claim there.",
        "The fold-locality control, each fold's EP curve fitted on its own validation rows, "
        "covers 0.008 with a bias of 4.6 error SDs, so the instrument resolves a gross leak. "
        "The subtle leaks, the outer nuisances at the training rows and a size step that sees "
        "its inner fold, rest on the unit witnesses W-c2 and W-c3. No comparator: no maintained "
        "package fits a cross-validated TMLE of the value of an EP rule.",
    ]
    rows.append(
        point_row(
            "T51",
            ["learned-rule-ep", "learned-rule-ep-declared"],
            families=("P11",),
            splitting=("fold_evaluated",),
            qualifiers=["rule_learner_ep"],
            cells=[
                "non_exceptional",
                "misspecified_limit",
                "non_exceptional__declared",
                "misspecified_limit__declared",
                "S_nonexc_2k",
                "S_misspec_2k",
                "L_nonexc_2k",
                "L_misspec_2k",
                "nonexc__S",
                "misspec__S",
                "nonexc__L",
                "misspec__L",
            ],
            # Roadmap: P1.
            limits=[
                "The target is the fold average of the value of the rules the fit learned, not "
                "the value of the optimal rule. Only the T51.optimal cell sees whether the EP "
                "rule is a good rule: a learner that treats nobody still covers its own value.",
                *ep_limits[:3],
                "At n = 16,000 the SE ratio is 0.999 (99% interval 0.978 to 1.020) at "
                "non_exceptional and 1.008 (0.988 to 1.030) at misspecified_limit, with "
                "coverage 0.951 and 0.954 (7,200 draws each). At n = 2,000 it is 0.994 and "
                "0.983 with coverage 0.951 and 0.944, and at n = 1,000 it is 0.987 and 0.911 "
                "with coverage 0.948 and 0.918 (2,000 draws each), so at n = 1,000 at the "
                "misspecified law the SE is about 9% small. The key holds no sample size, so a "
                "smaller fit also reads supported.",
                "With the declared sieve (S) and the declared learner (L), at n = 16,000 the SE "
                "ratio is 0.996 and 0.992 for S and 0.998 and 0.996 for L at non_exceptional and "
                "misspecified_limit, with coverage 0.948 to 0.950 (12,000 draws each). At "
                "n = 2,000 the SE ratios are 0.929 and 0.952 for S and 1.010 and 0.954 for L, "
                "with coverage 0.9305 to 0.954 (2,000 draws each), so at that size the SE is up "
                "to about 7% small.",
                *ep_limits[3:],
                "The value gain over the plug-in rule is descriptive and carries no test.",
            ],
        )
    )
    rows.append(
        point_row(
            "T51.optimal",
            ["learned-rule-ep", "learned-rule-ep-declared"],
            families=("P12",),
            splitting=("fold_evaluated",),
            qualifiers=["known_mechanism", "rule_learner_ep"],
            cells=["optimal_known_g__declared", "optimal__S"],
            # Roadmap: P1.
            limits=[
                "The study measures the value of the optimal rule (estimands=['ey_optimal_rule']) "
                "with the EP rule given both adjustment columns and the treatment mechanism "
                "known (treatment_probabilities=), at the non_exceptional law only, at "
                "n = 16,000. An estimated g drops known_mechanism and reads experimental.",
                ep_limits[0],
                ep_limits[2],
                "A declared sieve is measured with a fixed-size B-spline sieve "
                "(learned-rule-ep-declared): SE ratio 0.997 (99% interval 0.981 to 1.014) and "
                "coverage 0.947 (12,000 draws), with a bias of -0.00046 that is the regret of the "
                "rules learned at n = 16,000. A declared final learner reads experimental for the "
                "optimal value: no limit is claimed for it, and its cell states no verdict.",
                "The interval covers the optimal value only up to the regret of the EP limit "
                "rule, the sign of the projection of the effect on the largest default member, "
                "which differs from the optimal rule on 0.98% of the population and gives up "
                "2.4e-5 of value, 0.005 SE at n = 16,000. The cell reads SE ratio 0.985 (99% "
                "interval 0.965 to 1.007), coverage 0.947 and standardized bias -0.070 (7,200 "
                "draws); the bias interval, -0.00053 to -0.00021, excludes zero and lies inside "
                "the margin. On a law where the sign of the effect is not that of a function in "
                "the sieve, the regret does not vanish and the interval covers the value of the "
                "limit rule instead.",
                *ep_limits[3:],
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
        "X315-calibrated-variance: the interval of the medium against high contrasts and of "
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
    "T37.clustered": (1.0, 1.0),
    "T37.few_cluster": (1.0, 1.0),
    "T42.clustered": (1.64, 1.64),
    "T42.clustered_equal_sizes": (1.64, 1.64),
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
    "T37.clustered": 200,
    "T37.few_cluster": 30,
    "T42.clustered": 200,
    "T42.clustered_equal_sizes": 200,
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
    "T02.binary": (_band("default_bands", "default_fit"),),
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
