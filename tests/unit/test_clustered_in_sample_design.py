"""Design checks of the declared study ``clustered-in-sample-tmle`` (X182-F8).

The declaration against the cells a run publishes and their exact truths; the seeds against
every registered study; the laws against the registered sources they reuse; the subject's
reference and support key at the threshold; the law-level IID-to-cluster ratio each control
needs, recomputed on a fresh draw, with a mutation (the ``equal10`` ATE law, whose ``ey0``
control could not fail); and the sizing of :data:`PROPERTY_REPLICATES` from the committed
``J = 39`` readings of the same fit and from the calibration band at target.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm

from cleverly._inference_status import FEW_CLUSTER_THRESHOLD
from cleverly._support import classify_point_fit
from cleverly.data import CausalData
from cleverly.estimators import TMLE
from cleverly.inference import influence_variance
from cleverly.utils.quantiles import beta_quantile
from tests.studies import clustered_in_sample_properties as properties
from tests.studies import clustered_in_sample_tmle as study
from tests.studies import clustered_unequal_laws as laws
from tests.studies import few_cluster_arm_means as arm_means
from tests.studies.evidence.properties import TRUTH_ABSOLUTE_FLOOR
from tests.studies.evidence.property_verdicts import FEW_CLUSTER_IID_CONTROL_CEILING
from tests.studies.evidence.registry import registered

pytestmark = pytest.mark.xdist_group("clustered_in_sample_design")

#: The 99% one-sided normal quantile of the bootstrap intervals.
Z99 = float(norm.ppf(0.995))
#: The largest law-level IID ratio a gated control may have: at the declared R its 99% upper
#: end must clear the 0.80 ceiling with probability at least 0.999.
CONTROL_DESIGN_CEILING = 0.76


# ------------------------------------------------------------------------------ declaration


def test_the_declared_cells_are_the_cells_a_run_publishes() -> None:
    declared = {(cell.property, cell.cell): cell for cell in properties.declared_cells()}
    assert tuple(cell for _, cell in declared) == study.PUBLISHED_CELLS
    assert study.STUDY.property_cells == {study.FAMILY: study.PUBLISHED_CELLS}
    groups = properties.PROPERTY_GROUPS[study.FAMILY]
    assert tuple(cell for group in groups for cell in group) == study.PUBLISHED_CELLS
    rows = properties.generate_property_rows(n_jobs=1, budget=1, stream=properties.SMOKE_STREAM)
    assert {tuple(key) for key in rows.groupby(["property", "cell"]).groups} == set(declared)
    assert int(rows["failed_replicates"].max()) == 0
    for (family, name), cell in declared.items():
        truth = rows.loc[(rows["property"] == family) & (rows["cell"] == name), "truth"]
        np.testing.assert_allclose(
            truth, cell.dgp.truth()[cell.estimand], rtol=1e-12, atol=TRUTH_ABSOLUTE_FLOOR
        )
        assert cell.replicates == study.PROPERTY_REPLICATES


def test_the_declared_record() -> None:
    record = study.STUDY
    assert record.slug == "clustered-in-sample-tmle"
    assert record.publication_policy == "reporting" and record.reference is None
    assert record.replicates == study.PRIMARY_REPLICATES >= 1_000
    assert record.n == study.CLUSTER_ROWS * study.PRIMARY_CLUSTERS
    assert properties.FAILURE_BOUND == 0.01
    assert record.failure_bound == {record.implementation: 0.01}
    assert min(study.CLUSTER_COUNTS) == FEW_CLUSTER_THRESHOLD == 40


def test_the_seeds_are_no_registered_study_s() -> None:
    own = {study.STUDY.seed, study.STUDY.resampling_seed}
    for record in registered():
        assert record.slug != study.STUDY.slug
        assert not own & {record.seed, record.resampling_seed}, record.slug


def test_the_declared_and_smoke_streams_differ() -> None:
    for law in study.LAWS:
        for clusters in study.CLUSTER_COUNTS:
            declared = {
                properties.sample_seed(properties.PROPERTY_STREAM, law, clusters, r)
                for r in range(50)
            }
            smoke = {
                properties.sample_seed(properties.SMOKE_STREAM, law, clusters, r) for r in range(50)
            }
            assert not declared & smoke


# ------------------------------------------------------------------------------ laws


def test_the_laws_are_the_registered_laws() -> None:
    assert dict(study.LAW_PARAMETERS["equal10_arms"]) == arm_means.law_parameters("equal10_arms")
    assert dict(study.LAW_PARAMETERS["unequal_informative"]) == arm_means.law_parameters(
        "unequal_informative"
    )
    frame = study.draw("equal10_arms", 7, 3)
    assert (frame.groupby("cluster").size() == study.CLUSTER_ROWS).all()


def test_the_truths_are_the_law_s_arm_means() -> None:
    for law in study.LAWS:
        truth = laws.informative_truth(**study.LAW_PARAMETERS[law])
        mine = study.law_truth(law)
        ey0, ey1 = truth["ey0"], truth["ey1"]
        assert mine["ate"] == pytest.approx(truth["ate"], abs=1e-15)
        assert mine["log_rr"] == pytest.approx(math.log(ey1 / ey0), abs=1e-15)
        assert mine["log_or"] == pytest.approx(
            math.log(ey1 * (1.0 - ey0) / (ey0 * (1.0 - ey1))), abs=1e-14
        )


# ------------------------------------------------------------------------------ the subject


def test_the_subject_reads_the_normal_reference_and_the_clustered_key_at_40() -> None:
    frame = study.draw("unequal_informative", FEW_CLUSTER_THRESHOLD, 11)
    result = study.fit_result(frame)
    assert all(result[name].reference_df is None for name in study.ESTIMANDS)
    estimator = TMLE(**study.tmle_settings())
    data = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=["W1", "W2"], id="cluster"
    )
    classification = classify_point_fit(estimator, data, study.ESTIMANDS, source="test")
    assert classification is not None
    key = classification.key
    assert key.dependence == "clustered"
    assert key.splitting == ("in_sample",)
    assert key.family == frozenset({"P1", "P2"})
    assert key.qualifiers == frozenset()


def test_the_rows_read_the_reported_interval_on_its_scale() -> None:
    key = (properties.SMOKE_STREAM, "unequal_informative", FEW_CLUSTER_THRESHOLD, 0, 1)
    frame = properties._draw(key)
    rows = {row["cell"]: row for row in properties._cell_rows(key, frame)}
    result = study.fit_result(frame)
    for estimand in study.ESTIMANDS:
        estimate = result[estimand]
        name = study.cell_name("unequal_informative", FEW_CLUSTER_THRESHOLD, estimand, "")
        positive = rows[f"{name}normal_reference"]
        control = rows[f"{name}iid_normal_control"]
        diagnostic = rows[f"{name}t_reference"]
        log = estimand in study.LOG_SCALE
        point = math.log(estimate.psi) if log else float(estimate.psi)
        assert positive["estimate"] == pytest.approx(point, rel=1e-12)
        assert positive["std_error"] == pytest.approx(estimate.plugin_std_error, rel=1e-12)
        low, high = estimate.plugin_interval
        truth = math.exp(positive["truth"]) if log else positive["truth"]
        assert positive["covered"] == int(low <= truth <= high)
        # The control differs only in its SE, the diagnostic only in its quantile.
        assert control["estimate"] == diagnostic["estimate"] == positive["estimate"]
        assert diagnostic["std_error"] == positive["std_error"]
        curve = np.asarray(estimate.influence_curve, dtype=float)
        assert control["std_error"] == pytest.approx(math.sqrt(influence_variance(curve)))
        assert control["std_error"] < positive["std_error"]


# ------------------------------------------------------------------------------ control power


def law_iid_ratio(parameters: dict[str, Any], equal: bool, seed: int) -> dict[str, float]:
    """The IID-to-cluster SE ratio of each estimand, from one fit on 10,000 clusters."""
    clusters = 10_000
    sizes = np.full(clusters, study.CLUSTER_ROWS) if equal else None
    frame = laws.draw_informative(clusters, np.random.default_rng(seed), sizes=sizes, **parameters)
    result = study.fit_result(frame)
    cluster = frame["cluster"].to_numpy()
    ratios = {}
    for name in study.ESTIMANDS:
        curve = np.asarray(result[name].influence_curve, dtype=float)
        ratios[name] = math.sqrt(influence_variance(curve) / influence_variance(curve, cluster))
    return ratios


@pytest.mark.parametrize("law", study.LAWS)
def test_every_control_can_fail(law: str) -> None:
    """The law's clustering moves every estimand's SE far past the control's ceiling."""
    ratios = law_iid_ratio(dict(study.LAW_PARAMETERS[law]), law in study.EQUAL_LAWS, 20261823)
    for name, ratio in ratios.items():
        assert ratio == pytest.approx(study.LAW_IID_RATIOS[law][name], abs=0.03)
        assert ratio < CONTROL_DESIGN_CEILING
        assert control_pass_probability(ratio, study.PROPERTY_REPLICATES) > 0.999


def test_the_equal10_ate_law_would_leave_the_untreated_control_unable_to_fail() -> None:
    """Mutation: the ``equal10`` ATE law, which this study replaced by ``equal10_arms``."""
    parameters = {**arm_means.law_parameters("equal10")}
    ratios = law_iid_ratio(parameters, True, 20261824)
    assert ratios["ey0"] > CONTROL_DESIGN_CEILING
    assert control_pass_probability(ratios["ey0"], study.PROPERTY_REPLICATES) < 0.01


# ------------------------------------------------------------------------------ sizing


def ratio_sd(ratio: float, replicates: int, kurtosis: float) -> float:
    """The sampling SD of an SE ratio: the SD of the empirical SD, at the estimate's kurtosis."""
    return ratio * math.sqrt((kurtosis - 1.0) / 4.0 / replicates)


def control_pass_probability(ratio: float, replicates: int) -> float:
    """P(the paired IID/cluster ratio's 99% upper end lies below the ceiling), normal theory."""
    sd = ratio_sd(ratio, replicates, 3.0)
    return float(norm.cdf((FEW_CLUSTER_IID_CONTROL_CEILING - Z99 * sd - ratio) / sd))


def se_band_pass(ratio: float, replicates: int, kurtosis: float) -> float:
    """P(the 99% SE-ratio interval lies inside the calibration band)."""
    low, high = study.STUDY.margins.calibration_se_ratio
    sd = ratio_sd(ratio, replicates, kurtosis)
    half = Z99 * sd
    return float(norm.cdf((high - half - ratio) / sd) - norm.cdf((low + half - ratio) / sd))


def _exact_bounds(replicates: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = np.arange(replicates + 1)
    lower = np.where(k > 0, beta_quantile(0.005, k, replicates - k + 1), 0.0)
    upper = np.where(k < replicates, beta_quantile(0.995, k + 1, replicates - k), 1.0)
    return k, lower, upper


def coverage_band_pass(coverage: float, replicates: int) -> float:
    """P(the exact 99% coverage interval lies inside the calibration band)."""
    low, high = study.STUDY.margins.calibration_coverage
    k, lower, upper = _exact_bounds(replicates)
    inside = (lower >= low) & (upper <= high)
    return float(binom.pmf(k[inside], replicates, coverage).sum())


def coverage_floor_pass(coverage: float, replicates: int) -> float:
    """P(G1): the exact 99% lower end of coverage reaches the coverage floor."""
    k, lower, _ = _exact_bounds(replicates)
    return float(
        binom.pmf(k[lower >= study.STUDY.margins.coverage_floor], replicates, coverage).sum()
    )


def bias_pass(standardized: float, replicates: int) -> float:
    """P(G2): the 99% bias interval, in empirical SDs, lies inside the margin."""
    margin = study.STUDY.margins.standardized_bias
    sd = 1.0 / math.sqrt(replicates)
    half = Z99 * sd
    return float(
        norm.cdf((margin - half - standardized) / sd)
        - norm.cdf((-margin + half - standardized) / sd)
    )


def jensen_ratio(clusters: int) -> float:
    """``E sqrt(chi2_k / k)`` at ``k = J - 1``, to first order: the calibrated SE ratio at ``J``."""
    return 1.0 - 1.0 / (4.0 * (clusters - 1))


def committed_j39() -> pd.DataFrame:
    """The committed ``J = 39`` normal-reference readings of the same fit on the same laws."""
    summary = pd.read_csv(arm_means.STUDY.artifact("properties.csv"))
    rows = []
    for law in study.LAWS:
        for estimand in ("ate", "ey1", "ey0"):
            cell = f"tmle_in_sample_estimated-{estimand}__{law}__j39__normal_reference"
            row = summary.loc[summary["cell"] == cell].iloc[0]
            rows.append(
                {
                    "law": law,
                    "estimand": estimand,
                    "coverage": float(row["coverage"]),
                    "standardized_bias": float(row["standardized_bias"]),
                    "se_ratio": float(row["se_ratio"]),
                }
            )
    return pd.DataFrame(rows)


def gated_family_pass(replicates: int) -> float:
    """The plug-in probability that every gated positive passes G1 and G2 together.

    Each ``(law, estimand)`` reads its committed ``J = 39`` coverage and bias at every count (more
    clusters only help); a log ratio reads its law's lowest coverage and largest bias.
    """
    readings = committed_j39()
    probability = 1.0
    for law in study.LAWS:
        own = readings.loc[readings["law"] == law].set_index("estimand")
        for estimand in study.ESTIMANDS:
            if estimand in own.index:
                coverage = float(own.loc[estimand, "coverage"])
                bias = abs(float(own.loc[estimand, "standardized_bias"]))
            else:
                coverage = float(own["coverage"].min())
                bias = float(own["standardized_bias"].abs().max())
            cell = coverage_floor_pass(coverage, replicates) * bias_pass(bias, replicates)
            probability *= cell ** len(study.CLUSTER_COUNTS)
    return probability


def calibration_family_pass(replicates: int) -> float:
    """The probability that every positive's reported calibration reading is *calibrated*.

    At target: the SE ratio is the calibrated ratio at ``J`` (:func:`jensen_ratio`), the
    coverage 0.95, the kurtosis :data:`~tests.studies.clustered_in_sample_tmle.SIZING_KURTOSIS`.
    """
    probability = 1.0
    for clusters in study.CLUSTER_COUNTS:
        cell = se_band_pass(
            jensen_ratio(clusters), replicates, study.SIZING_KURTOSIS
        ) * coverage_band_pass(0.95, replicates)
        probability *= cell ** (len(study.LAWS) * len(study.ESTIMANDS))
    return probability


def sized_replicates() -> int:
    """The smallest multiple of 400 at which both family probabilities reach 0.95."""
    for replicates in range(400, 20_001, 400):
        if gated_family_pass(replicates) >= 0.95 and calibration_family_pass(replicates) >= 0.95:
            return replicates
    raise AssertionError("no R up to 20,000 meets the sizing rule")


def test_the_declared_replications_are_the_sized_replications() -> None:
    assert study.PROPERTY_REPLICATES == sized_replicates() == 4_800


def test_the_planning_table() -> None:
    """The plan's numbers, so a change of model, margin or committed reading shows here."""
    assert gated_family_pass(4_800) == pytest.approx(1.0, abs=1e-3)
    assert calibration_family_pass(4_400) == pytest.approx(0.947, abs=2e-3)
    assert calibration_family_pass(4_800) == pytest.approx(0.976, abs=2e-3)
    readings = committed_j39()
    assert readings["coverage"].min() == pytest.approx(0.9307, abs=1e-4)
    assert readings["se_ratio"].min() == pytest.approx(0.9691, abs=1e-4)
    # The calibration reading at the weakest committed J = 39 cell: likely finite-sample.
    weakest = se_band_pass(0.9691, 4_800, study.SIZING_KURTOSIS) * coverage_band_pass(0.9307, 4_800)
    assert weakest == pytest.approx(0.47, abs=0.03)
