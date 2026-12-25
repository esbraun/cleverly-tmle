"""Design checks of the declared study ``clustered-in-sample-tmle`` (X182-F8).

The declaration against the cells a run publishes and their exact truths; the seeds against
every registered study; the laws against the registered sources they reuse; the subject's
reference and support key at the threshold; the law-level IID-to-cluster ratio each control
needs, recomputed on a fresh draw, with a mutation (the ``equal10`` ATE law, whose ``ey0``
control could not fail); and the sizing of :data:`PROPERTY_REPLICATES`, predictive over the
committed pilot's own sampling error, and of the primary from the committed ``J = 39`` readings.
"""

from __future__ import annotations

import functools
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm

from cleverly._inference_status import FEW_CLUSTER_THRESHOLD
from cleverly._support import classify_point_fit, registered_rows
from cleverly.data import CausalData
from cleverly.estimators import TMLE
from cleverly.inference import influence_variance
from cleverly.utils.quantiles import beta_quantile
from tests.canonical.recorded_before import is_dated
from tests.studies import clustered_in_sample_properties as properties
from tests.studies import clustered_in_sample_tmle as study
from tests.studies import clustered_unequal_laws as laws
from tests.studies import few_cluster_arm_means as arm_means
from tests.studies.evidence.properties import TRUTH_ABSOLUTE_FLOOR
from tests.studies.evidence.property_verdicts import FEW_CLUSTER_IID_CONTROL_CEILING
from tests.studies.evidence.registry import ROOT, registered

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


def test_the_seeds_are_no_other_registered_study_s() -> None:
    own = {study.STUDY.seed, study.STUDY.resampling_seed}
    records = registered()
    assert [record.slug for record in records].count(study.STUDY.slug) == 1
    for record in records:
        if record.slug == study.STUDY.slug:
            assert record is study.STUDY
            continue
        assert not own & {record.seed, record.resampling_seed}, record.slug


def test_the_descriptions_mirror_the_declared_grid() -> None:
    """``descriptions`` cannot import the study, so its mirrored constants are pinned here."""
    from tests.studies.evidence import descriptions

    assert descriptions._CIS_COUNTS == study.CLUSTER_COUNTS
    assert descriptions._CIS_BAND_COUNTS == study.BAND_COUNTS
    assert tuple(descriptions._CIS_LAWS) == study.LAWS
    assert tuple(descriptions._CIS_TAGS) == tuple(study.TAGS.values())
    assert tuple(descriptions._CIS_ARMS) == tuple(arm for arm, _ in study.ARMS)
    assert (study.STUDY.slug, study.SCENARIO) in descriptions.STUDY_SCENARIOS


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


@pytest.mark.parametrize(
    ("law", "dependence"), [("unequal_informative", "t"), ("equal10_arms", "clustered")]
)
def test_the_subject_reads_the_effective_reference_and_key_at_40(law: str, dependence: str) -> None:
    frame = study.draw(law, FEW_CLUSTER_THRESHOLD, 11)
    result = study.fit_result(frame)
    # Unequal sizes bring the effective count below 40. Equal clusters retain
    # the nominal count for the design reference, before the leverage cap.
    if dependence == "t":
        assert all(1 <= result[name].reference_df < 38 for name in study.ESTIMANDS)
    else:
        assert all(result[name].reference_df is None for name in study.ESTIMANDS)
    estimator = TMLE(**study.tmle_settings())
    data = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=["W1", "W2"], id="cluster"
    )
    classification = classify_point_fit(estimator, data, study.ESTIMANDS, source="test")
    assert classification is not None
    key = classification.key
    assert key.dependence == dependence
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


# ------------------------------------------------------------------------------ the SE check


def _rows_at_40(law: str = "unequal_informative") -> list[dict[str, Any]]:
    key = (properties.SMOKE_STREAM, law, FEW_CLUSTER_THRESHOLD, 0, 1)
    return properties._cell_rows(key, properties._draw(key))


def test_the_hand_cluster_se_is_the_package_convention() -> None:
    """``cluster_robust_se`` equals ``influence_variance`` on any labels, here permuted codes."""
    rng = np.random.default_rng(3)
    curve = rng.normal(size=137)
    labels = rng.choice(np.array([7, 3, 11, 40, 2]), size=137)
    expected = math.sqrt(influence_variance(curve, np.unique(labels, return_inverse=True)[1]))
    assert properties.cluster_robust_se(curve, labels) == pytest.approx(expected, rel=1e-12)
    assert len(_rows_at_40("unequal_crt")) == 15


def test_a_fit_on_shuffled_cluster_labels_stops_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation: the fit reads labels other than the drawn clusters."""
    original = properties.fit_result

    def shuffled(frame: pd.DataFrame, *args: Any) -> Any:
        labels = np.random.default_rng(0).permutation(frame["cluster"].to_numpy())
        return original(frame.assign(cluster=labels), *args)

    monkeypatch.setattr(properties, "fit_result", shuffled)
    with pytest.raises(AssertionError, match="not the cluster-robust SE"):
        _rows_at_40()


def test_a_row_level_variance_stops_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation: the package's variance ignores the clusters."""
    from cleverly.inference import influence

    shipped = influence.influence_variance
    monkeypatch.setattr(influence, "influence_variance", lambda curve, *_, **__: shipped(curve))
    with pytest.raises(AssertionError, match="not the cluster-robust SE"):
        _rows_at_40()


# ------------------------------------------------------------------------------ control power


def law_iid_ratio(frame: pd.DataFrame) -> dict[str, float]:
    """The IID-to-cluster SE ratio of each estimand, from one fit on a large draw."""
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
    ratios = law_iid_ratio(study.draw(law, 10_000, 20261823))
    for name, ratio in ratios.items():
        assert ratio == pytest.approx(study.LAW_IID_RATIOS[law][name], abs=0.03)
        assert ratio < CONTROL_DESIGN_CEILING
        assert control_pass_probability(ratio, study.PROPERTY_REPLICATES) > 0.999


def test_the_equal10_ate_law_would_leave_the_untreated_control_unable_to_fail() -> None:
    """Mutation: the ``equal10`` ATE law, which this study replaced by ``equal10_arms``."""
    parameters: dict[str, Any] = dict(arm_means.law_parameters("equal10"))
    frame = laws.draw_informative(
        10_000,
        np.random.default_rng(20261824),
        sizes=np.full(10_000, study.CLUSTER_ROWS),
        **parameters,
    )
    ratios = law_iid_ratio(frame)
    assert ratios["ey0"] > CONTROL_DESIGN_CEILING
    assert control_pass_probability(ratios["ey0"], study.PROPERTY_REPLICATES) < 0.01


def test_g1_rejects_the_iid_interval_on_the_weakest_control() -> None:
    """The IID arm of unequal ``ey0`` (the largest law ratio) fails G1 at the declared R."""
    row = (
        pilot()
        .set_index(["law", "clusters", "estimand", "arm"])
        .loc[("unequal_informative", 40, "ey0", "iid_normal_control")]
    )
    assert float(row["coverage"]) < 0.87
    assert coverage_floor_pass(float(row["coverage"]) + 0.02, study.PROPERTY_REPLICATES) < 1e-6


def test_the_cluster_randomized_law_assigns_whole_clusters_and_keeps_the_truth() -> None:
    frame = study.draw("unequal_crt", 20_000, 20261825)
    assert (frame.groupby("cluster")["A"].nunique() == 1).all()
    treated = frame.groupby("cluster")["A"].first().mean()
    assert treated == pytest.approx(study.CLUSTER_TREATMENT_PROBABILITY, abs=0.015)
    # A is independent of the outcome's inputs: the arm means are the informative law's, which
    # a Monte Carlo of the row-weighted mean outcome among treated and untreated rows reads.
    truth = study.law_truth("unequal_crt")
    for arm, name in ((1.0, "ey1"), (0.0, "ey0")):
        mean = float(frame.loc[frame["A"] == arm, "Y"].mean())
        assert mean == pytest.approx(truth[name], abs=0.01)
    assert study.law_truth("unequal_crt") == study.law_truth("unequal_informative")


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


def se_sanity_pass(ratio: float, replicates: int, kurtosis: float) -> float:
    """P(the 99% SE-ratio interval lies inside the primary's SE screen)."""
    low, high = study.STUDY.margins.se_ratio_sanity
    sd = ratio_sd(ratio, replicates, kurtosis)
    half = Z99 * sd
    return float(norm.cdf((high - half - ratio) / sd) - norm.cdf((low + half - ratio) / sd))


@functools.cache
def _thresholds(replicates: int) -> tuple[int, int, int]:
    """The smallest success count G1 accepts, and the band's accepted range of counts.

    Each bound of the exact interval is monotone in the count, so each accepted set is a run.
    """
    k = np.arange(replicates + 1)
    lower = np.where(k > 0, beta_quantile(0.005, k, replicates - k + 1), 0.0)
    upper = np.where(k < replicates, beta_quantile(0.995, k + 1, replicates - k), 1.0)
    floor = int(k[lower >= study.STUDY.margins.coverage_floor].min())
    low, high = study.STUDY.margins.calibration_coverage
    inside = k[(lower >= low) & (upper <= high)]
    return floor, int(inside.min()), int(inside.max())


def coverage_band_pass(coverage: Any, replicates: int) -> Any:
    """P(the exact 99% coverage interval lies inside the calibration band)."""
    _, first, last = _thresholds(replicates)
    coverage = np.minimum(coverage, 1.0)
    return binom.cdf(last, replicates, coverage) - binom.cdf(first - 1, replicates, coverage)


def coverage_floor_pass(coverage: Any, replicates: int) -> Any:
    """P(G1): the exact 99% lower end of coverage reaches the coverage floor."""
    floor, _, _ = _thresholds(replicates)
    return binom.sf(floor - 1, replicates, np.minimum(coverage, 1.0))


def bias_pass(standardized: Any, replicates: int) -> Any:
    """P(G2): the 99% bias interval, in empirical SDs, lies inside the margin."""
    margin = study.STUDY.margins.standardized_bias
    sd = 1.0 / math.sqrt(replicates)
    half = Z99 * sd
    return norm.cdf((margin - half - standardized) / sd) - norm.cdf(
        (-margin + half - standardized) / sd
    )


def committed_j39() -> pd.DataFrame:
    """The committed ``J = 39`` normal-reference readings of the same fit on the same laws."""
    summary = pd.read_csv(arm_means.STUDY.artifact("properties.csv"))
    rows = []
    for law in COMMITTED_LAWS:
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


#: The laws ``few-cluster-arm-means`` committed at ``J = 39`` with this fit (the primary's
#: sizing reads them).
COMMITTED_LAWS = ("equal10_arms", "unequal_informative")
#: The pilot's summary, committed beside the study's artifacts.
PILOT = study.STUDY.artifacts / "pilot-summary.csv"
#: Probabilists' Gauss-Hermite nodes and weights: the expectation over the pilot's sampling
#: error of a reading, which is normal at the pilot's size.
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(31)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


@functools.cache
def pilot() -> pd.DataFrame:
    return pd.read_csv(PILOT)


def positives() -> pd.DataFrame:
    """The pilot's normal-reference reading of every gated positive, indexed by its cell."""
    readings = pilot()
    rows = readings.loc[readings["arm"] == "normal_reference"]
    return rows.set_index(["law", "clusters", "estimand"]).sort_index()


def _expect(function: Any, centre: float, sd: float) -> float:
    return float(np.dot(WEIGHTS, function(centre + sd * NODES)))


def gated_cell_pass(row: pd.Series, replicates: int, *, predictive: bool) -> float:
    """P(G1 and G2) of one positive at its pilot reading; predictive over the pilot's error."""
    coverage, bias = float(row["coverage"]), float(row["standardized_bias"])
    if not predictive:
        return float(coverage_floor_pass(coverage, replicates) * bias_pass(bias, replicates))
    pilot_size = int(row["replicates"])
    coverage_sd = math.sqrt(coverage * (1.0 - coverage) / pilot_size)
    return _expect(
        lambda c: coverage_floor_pass(np.clip(c, 0.0, 1.0), replicates), coverage, coverage_sd
    ) * _expect(lambda b: bias_pass(b, replicates), bias, 1.0 / math.sqrt(pilot_size))


def band_cell_pass(row: pd.Series, replicates: int, *, predictive: bool) -> float:
    """P(B1 and B2) of one positive at its pilot reading; predictive over the pilot's error.

    The run's SE-ratio interval is sized at :data:`~tests.studies.clustered_in_sample_tmle.
    SIZING_KURTOSIS`; the pilot's own SE-ratio error at the cell's measured kurtosis.
    """
    coverage, ratio = float(row["coverage"]), float(row["se_ratio"])
    kurtosis = study.SIZING_KURTOSIS
    if not predictive:
        return float(
            se_band_pass(ratio, replicates, kurtosis) * coverage_band_pass(coverage, replicates)
        )
    pilot_size = int(row["replicates"])
    coverage_sd = math.sqrt(coverage * (1.0 - coverage) / pilot_size)
    ratio_error = ratio_sd(ratio, pilot_size, float(row["kurtosis"]))
    return _expect(
        lambda r: np.array([se_band_pass(float(x), replicates, kurtosis) for x in r]),
        ratio,
        ratio_error,
    ) * _expect(
        lambda c: coverage_band_pass(np.clip(c, 0.0, 1.0), replicates), coverage, coverage_sd
    )


def gated_family_pass(replicates: int, *, predictive: bool = True) -> float:
    """P(every positive passes G1 and G2): 45 cells at their own pilot readings, independent."""
    return math.prod(
        gated_cell_pass(row, replicates, predictive=predictive) for _, row in positives().iterrows()
    )


def band_family_pass(replicates: int, *, predictive: bool = True) -> float:
    """P(every positive at the band counts lies inside the band): 15 cells, independent."""
    readings = positives()
    rows = readings.loc[readings.index.get_level_values("clusters").isin(study.BAND_COUNTS)]
    return math.prod(
        band_cell_pass(row, replicates, predictive=predictive) for _, row in rows.iterrows()
    )


def band_family_at_target(replicates: int) -> float:
    """The band family under perfect calibration (information; the sizing reads the pilot).

    The SE ratio at the calibrated value (:func:`jensen_ratio`), coverage 0.95.
    """
    cells = len(study.LAWS) * len(study.ESTIMANDS)
    return math.prod(
        (
            se_band_pass(jensen_ratio(clusters), replicates, study.SIZING_KURTOSIS)
            * float(coverage_band_pass(0.95, replicates))
        )
        ** cells
        for clusters in study.BAND_COUNTS
    )


def jensen_ratio(clusters: int) -> float:
    """``E sqrt(chi2_k / k)`` at ``k = J - 1``, to first order: the calibrated SE ratio at ``J``."""
    return 1.0 - 1.0 / (4.0 * (clusters - 1))


def study_pass(replicates: int, *, predictive: bool = True) -> float:
    return gated_family_pass(replicates, predictive=predictive) * band_family_pass(
        replicates, predictive=predictive
    )


def sized_replicates() -> int:
    """The smallest multiple of 400 at which the gated rule passes with predictive P >= 0.95."""
    for replicates in range(400, 20_001, 400):
        if study_pass(replicates) >= 0.95:
            return replicates
    raise AssertionError("no R up to 20,000 meets the sizing rule")


def red_probability(law: str, clusters: int, replicates: int) -> float:
    """The predictive probability that at least one gated positive of ``(law, J)`` reads red."""
    readings = positives().xs((law, clusters), level=("law", "clusters"))
    passing = math.prod(
        gated_cell_pass(row, replicates, predictive=True)
        * (
            band_cell_pass(row, replicates, predictive=True)
            if clusters in study.BAND_COUNTS
            else 1.0
        )
        for _, row in readings.iterrows()
    )
    return 1.0 - passing


def test_the_pilot_covers_the_grid_and_is_not_the_declared_stream() -> None:
    readings = pilot()
    assert set(readings["law"]) == set(study.LAWS)
    assert set(readings["clusters"]) == set(study.CLUSTER_COUNTS)
    assert set(readings["estimand"]) == set(study.TAGS.values())
    assert (readings["replicates"] == properties.PILOT_REPLICATES).all()
    for law in study.LAWS:
        declared = {
            properties.sample_seed(properties.PROPERTY_STREAM, law, 40, r) for r in range(50)
        }
        piloted = {properties.sample_seed(properties.PILOT_STREAM, law, 40, r) for r in range(50)}
        assert not declared & piloted
    # The sizing kurtosis is above every measured one.
    assert readings["kurtosis"].max() < study.SIZING_KURTOSIS


def test_the_declared_replications_are_the_sized_replications() -> None:
    assert sized_replicates() == study.PROPERTY_REPLICATES


def test_the_planning_table() -> None:
    """The plan's numbers, so a change of model, margin, reading or pilot shows here."""
    counts = (4_000, 6_000, study.PROPERTY_REPLICATES - 400, study.PROPERTY_REPLICATES)
    table = {
        "counts": list(counts),
        "gated": [round(gated_family_pass(r), 3) for r in counts],
        "band": [round(band_family_pass(r), 3) for r in counts],
        "study": [round(study_pass(r), 3) for r in counts],
        "study_plug_in": [round(study_pass(r, predictive=False), 3) for r in counts],
        "band_at_target": [round(band_family_at_target(r), 3) for r in counts],
        "crt_j40_red": round(red_probability("unequal_crt", 40, study.PROPERTY_REPLICATES), 5),
    }
    assert table == PLANNING_TABLE


#: The numbers ``plan.md`` quotes.
PLANNING_TABLE: dict[str, Any] = {
    "counts": [4_000, 6_000, 7_600, 8_000],
    "gated": [0.991, 0.999, 1.0, 1.0],
    "band": [0.502, 0.865, 0.949, 0.959],
    "study": [0.497, 0.864, 0.949, 0.959],
    "study_plug_in": [0.768, 0.984, 0.998, 0.999],
    "band_at_target": [0.958, 1.0, 1.0, 1.0],
    "crt_j40_red": 0.00012,
}


# ------------------------------------------------------------------------------ primary


def primary_pass(replicates: int) -> float:
    """The plug-in probability that every primary performance test passes.

    Each estimand at its committed ``J = 39`` unequal-law reading: G1, the bias margin and the SE
    screen (``margins.se_ratio_sanity``), independent.
    """
    readings = committed_j39().set_index(["law", "estimand"])
    probability = 1.0
    for estimand in study.PRIMARY_ESTIMANDS:
        row = readings.loc[(study.PRIMARY_LAW, estimand)]
        probability *= float(
            coverage_floor_pass(float(row["coverage"]), replicates)
            * bias_pass(abs(float(row["standardized_bias"])), replicates)
            * se_sanity_pass(float(row["se_ratio"]), replicates, study.SIZING_KURTOSIS)
        )
    return probability


def test_the_primary_passes_with_probability_near_one() -> None:
    assert primary_pass(study.PRIMARY_REPLICATES) >= 0.999
    assert round(primary_pass(1_000), 3) == PRIMARY_AT_1000


# ------------------------------------------------------------------------------ the row it licenses


def lowest_coverage() -> dict[str, tuple[float, str]]:
    """The lowest gated coverage of each law at 40 and 60 clusters, and the cell that holds it."""
    table = pd.read_csv(study.STUDY.artifacts / "properties.csv")
    table = table[(table["role"] == "positive") & table["n"].isin((400, 600))]
    found = {}
    for law in study.LAWS:
        rows = table[table["cell"].str.contains(f"__{law}__")]
        assert len(rows) == 2 * len(study.ESTIMANDS)
        low = rows.loc[rows["coverage"].idxmin()]
        found[law] = (float(low["coverage"]), str(low["cell"]))
    return found


def test_the_row_quotes_the_committed_coverages() -> None:
    """The limits of ``T12`` and the page state the numbers of the committed run (X342)."""
    low = lowest_coverage()
    assert {cell for _, cell in low.values()} == {
        f"tmle_in_sample-ey0__{law}__j60__normal_reference" for law in study.LAWS
    }
    row = next(row for row in registered_rows() if row.id == "T12")
    (quoted,) = (text for text in row.limits if "lowest normal-reference coverage" in text)
    page = (ROOT / study.STUDY.document).read_text(encoding="utf-8")
    (limit,) = (line for line in page.splitlines() if line.startswith("| 40, 60 and 100 clusters"))
    expected = [f"{low[law][0]:.3f}" for law in ("equal10_arms", *UNEQUAL)]
    for text in (quoted, limit):
        assert re.findall(r"0\.\d{3}", text)[:3] == expected
        # The run is older than three changes of the standard error, for as long as the ledger
        # says so.
        assert ("recorded before" in text) is is_dated("clustered_in_sample_tmle")
        for change in ("X151-F5", "X151-F18", "X313"):
            assert (change in text) is is_dated("clustered_in_sample_tmle")


def test_the_row_states_what_the_study_leaves_out() -> None:
    """Each limit of the study is in the row, beside what another study fitted."""
    row = next(row for row in registered_rows() if row.id == "T12")
    joined = " ".join(row.limits)
    for words in (
        "clustered-in-sample-tmle has none, only a hidden latent",
        "10, or uniform on 2 to 18, in clustered-in-sample-tmle",
        "A dominant cluster or heavy-tailed sizes are not measured",
        "treatment probability 1/2 with sizes 2 to 18 (clustered-in-sample-tmle)",
        "Stratified or matched cluster-randomized designs are not measured",
        "a declared mechanism is not measured",
    ):
        assert words in joined, words


#: The laws whose cluster sizes differ, in the order that the row names them.
UNEQUAL = ("unequal_informative", "unequal_crt")

#: The primary's plug-in pass probability on the J=39 rows of the latest rerun (0.912 at design).
PRIMARY_AT_1000 = 0.975
