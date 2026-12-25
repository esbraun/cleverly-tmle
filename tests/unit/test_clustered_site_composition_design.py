"""Design checks of the declared study ``clustered-site-composition`` (X238).

The declaration against the cells a run publishes and their exact truths, the law and its
sizes, the support rows and references each design reads, the check of the reported standard
error, the power of each control and the reason that ``constant`` and ``ey0`` have none, the
predictions and pass probabilities recomputed from the committed pilots, and the declared
reading of a red cell on simulated draws with a right and with a short standard error.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import betabinom, norm, t

from cleverly.inference import ParameterEstimate
from cleverly.utils.quantiles import beta_quantile
from tests.studies import clustered_site_composition as study
from tests.studies import clustered_site_composition_properties as properties
from tests.studies.clustered_site_composition import Design
from tests.studies.evidence.property_verdicts import FEW_CLUSTER_IID_CONTROL_CEILING
from tests.studies.evidence.registry import registered

pytestmark = pytest.mark.xdist_group("clustered_site_composition_design")

MARGINS = study.STUDY.margins
Z99 = float(norm.ppf(0.995))


# ------------------------------------------------------------------------------ declaration


@functools.cache
def smoke_rows() -> pd.DataFrame:
    return properties.generate_property_rows(n_jobs=1, budget=1, stream=properties.SMOKE_STREAM)


def test_the_declared_cells_are_the_cells_a_run_publishes() -> None:
    declared = {cell.cell: cell for cell in properties.declared_cells()}
    assert tuple(declared) == properties.published_cells() == study.PUBLISHED_CELLS
    groups = properties.PROPERTY_GROUPS[study.FAMILY]
    assert tuple(cell for group in groups for cell in group) == study.PUBLISHED_CELLS
    rows = smoke_rows().set_index("cell")
    assert set(rows.index) == set(declared)
    for name, cell in declared.items():
        assert rows.loc[name, "truth"] == cell.dgp.truth()[cell.estimand]
        assert rows.loc[name, "role"] == cell.role


def test_the_declared_grid() -> None:
    assert len(study.DESIGNS) == 24
    roles = [cell.role for cell in properties.declared_cells()]
    assert (roles.count("positive"), roles.count("control")) == (72, 32)
    assert sum(design.replicates for design in study.DESIGNS) == 270_000
    assert {d for d in study.DESIGNS if d.replicates == 20_000} == {
        Design("in_sample", law, "equal", 104) for law in study.LAWS
    }
    record = study.STUDY
    assert record.publication_policy == "reporting" and record.reference is None
    assert properties.FAILURE_BOUND == record.failure_bound[record.implementation] == 0.01


def test_the_seeds_are_no_other_registered_study_s() -> None:
    own = {study.STUDY.seed, study.STUDY.resampling_seed}
    for record in registered():
        if record.slug != study.STUDY.slug:
            assert not own & {record.seed, record.resampling_seed}, record.slug


def test_the_declared_and_smoke_streams_differ() -> None:
    seeds = [
        properties.sample_seed(stream, design, replicate)
        for stream in (properties.PROPERTY_STREAM, properties.SMOKE_STREAM)
        for design in study.DESIGNS
        for replicate in range(20)
    ]
    assert len(set(seeds)) == len(seeds)


# ------------------------------------------------------------------------------ the law


def test_the_cluster_sizes() -> None:
    assert sum(study.UNEQUAL_BLOCK) == study.CLUSTER_ROWS * len(study.UNEQUAL_BLOCK)
    for design in study.DESIGNS:
        sizes = study.cluster_sizes(design.sizes, design.clusters)
        assert sizes.size == design.clusters
        assert sizes.sum() == design.clusters * study.CLUSTER_ROWS
    unequal = study.cluster_sizes("unequal", 26)
    assert round(unequal.max() / unequal.mean(), 2) == 3.33
    with pytest.raises(ValueError, match="whole blocks"):
        study.cluster_sizes("unequal", 27)


@pytest.mark.parametrize("law", study.LAWS)
def test_the_truth_is_the_law_s(law: str) -> None:
    """The mean outcome by treatment over many clusters, within five Monte Carlo SDs."""
    frame = study.draw(law, "unequal", 13 * 1_000, 5)
    truth = study.law_truth(law)
    means = frame.groupby(["cluster", "A"])["Y"].agg(["sum", "size"])
    for arm, name in ((1, "ey1"), (0, "ey0")):
        cells = means.xs(arm, level="A")
        mean = cells["sum"].sum() / cells["size"].sum()
        residual = cells["sum"] - mean * cells["size"]
        error = math.sqrt(float((residual**2).sum())) / cells["size"].sum()
        assert abs(mean - truth[name]) < 5 * error
    assert truth["ate"] == pytest.approx(truth["ey1"] - truth["ey0"], abs=1e-15)
    responds = frame.groupby("cluster")["responds"]
    assert (responds.nunique() == 1).all()
    share = study.LAWS[law].share
    spread = math.sqrt(share * (1 - share) / 13_000)
    assert abs(responds.first().mean() - share) <= 5 * spread


def test_the_rare_and_constant_laws_share_their_average_effect() -> None:
    assert study.law_truth("rare")["ate"] == pytest.approx(study.law_truth("constant")["ate"])


# ------------------------------------------------------------------------------ the subject


def test_each_design_reads_the_support_row_it_measures() -> None:
    """The label, row and reference; 104 unequal clusters match no row."""
    rows = smoke_rows()
    for design in study.DESIGNS:
        found = rows.loc[rows["cell"] == design.cell("ate"), "support"].item()
        if design.splitting == "stacked":
            expected = "supported/T11.stacked"
        elif design.clusters == 104 and design.sizes == "unequal":
            expected = "experimental/none"
        elif design.clusters == 26 or design.sizes == "unequal":
            expected = "supported/T11.in_sample"
        else:
            expected = "supported/T12"
        assert found == f"{expected}/influence_curve", design


def test_a_row_reads_the_reported_interval_and_the_control_only_its_se() -> None:
    design = Design("in_sample", "rare", "equal", 26)
    key = (properties.SMOKE_STREAM, design, 0, 1)
    frame = properties._draw(key)
    rows = {row["cell"]: row for row in properties._cell_rows(key, frame)}
    with pytest.warns(Warning):
        result = study.fit_result(frame)
    for estimand in study.CONTROLLED_ESTIMANDS:
        estimate = result[estimand]
        positive, control = (rows[design.cell(estimand, arm)] for arm, _ in design.arms(estimand))
        low, high = estimate.ci
        assert positive["std_error"] == estimate.std_error
        assert positive["covered"] == int(low <= positive["truth"] <= high)
        assert control["estimate"] == positive["estimate"]
        row_level = np.std(estimate.influence_curve, ddof=1) / math.sqrt(len(frame))
        assert control["std_error"] == pytest.approx(row_level, rel=1e-3)
    responding = int(frame.groupby("cluster")["responds"].first().sum())
    assert {row["responding_clusters"] for row in rows.values()} == {responding}


@pytest.mark.parametrize("splitting", study.CLUSTER_COUNTS)
def test_a_fit_on_other_cluster_labels_stops_the_row(
    splitting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: the fit reads labels other than the drawn clusters."""
    original = properties.fit_result

    def shuffled(frame: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        labels = np.random.default_rng(0).permutation(frame["cluster"].to_numpy())
        return original(frame.assign(cluster=labels), *args, **kwargs)

    key = (properties.SMOKE_STREAM, Design(splitting, "common", "equal", 26), 0, 1)
    frame = properties._draw(key)
    assert len(properties._cell_rows(key, frame)) == 5
    monkeypatch.setattr(properties, "fit_result", shuffled)
    with pytest.raises(AssertionError, match="not the cluster-robust SE"):
        properties._cell_rows(key, frame)


@pytest.mark.parametrize("splitting", study.CLUSTER_COUNTS)
def test_a_fit_on_the_normal_reference_stops_the_row(
    splitting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: the fit reports the normal reference where the rule gives a t."""
    original = properties.fit_result

    def normal(*args: Any, **kwargs: Any) -> Any:
        fitted = original(*args, **kwargs)
        return {
            name: dataclasses.replace(fitted[name], reference_df=None) for name in study.ESTIMANDS
        }

    key = (properties.SMOKE_STREAM, Design(splitting, "rare", "equal", 26), 0, 1)
    monkeypatch.setattr(properties, "fit_result", normal)
    with pytest.raises(AssertionError, match="reports reference_df None, expected"):
        properties._cell_rows(key, properties._draw(key))


def test_an_interval_on_the_normal_reference_stops_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation: the interval ignores the degrees of freedom the estimate still reports."""
    key = (properties.SMOKE_STREAM, Design("in_sample", "rare", "unequal", 52), 0, 1)
    frame = properties._draw(key)
    monkeypatch.setattr(ParameterEstimate, "_capped_reference", lambda self: None)
    with pytest.raises(AssertionError, match=r"the interval uses the critical value 1\.9"):
        properties._cell_rows(key, frame)


def hand_reference(frame: pd.DataFrame, curve: np.ndarray) -> tuple[float, float]:
    """The degrees of freedom from the cluster sizes alone, and under the curve's correlation.

    The first is Kish's count of the sizes less 2. The second is the Bell-McCaffrey count of
    ``sum(((J - 1) / J) * (S_g - s_g S)**2 / (1 - s_g)**2)`` less 1, by matrices, with
    ``Var(S_g) = n_g + rho (n_g**2 - n_g)`` and ``rho`` the one-way ANOVA intraclass
    correlation of the curve.
    """
    groups = pd.Series(curve).groupby(frame["cluster"].to_numpy())
    sizes, n, count = groups.size().to_numpy(float), len(frame), groups.ngroups
    between = float((sizes * (groups.mean() - curve.mean()) ** 2).sum()) / (count - 1)
    within = float(((curve - groups.transform("mean")) ** 2).sum()) / (n - count)
    typical = (n - (sizes**2).sum() / n) / (count - 1)
    rho = max(0.0, (between - within) / (between + (typical - 1) * within))
    shares = sizes / n
    centred = np.eye(count) - np.outer(shares, np.ones(count))
    centred *= (math.sqrt((count - 1) / count) / (1 - shares))[:, None]
    variance = centred @ np.diag(sizes + rho * (sizes**2 - sizes)) @ centred.T
    correlated = np.trace(variance) ** 2 / np.trace(variance @ variance) - 1
    return n**2 / float((sizes**2).sum()) - 2, float(correlated)


@pytest.mark.parametrize("design", study.DESIGNS, ids=str)
def test_the_reference_is_the_one_worked_out_by_hand(design: Design) -> None:
    """The rule, apart from the package: a rule that gave the normal or ``J - 2`` fails here."""
    frame = properties._draw((properties.SMOKE_STREAM, design, 0, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.fit_result(frame, design.splitting, fold_seed=0)
    correlated = design.law != "constant"
    for estimand in study.ESTIMANDS:
        by_size, by_curve = hand_reference(frame, np.asarray(result[estimand].influence_curve))
        if design.sizes == "equal":
            assert by_size == pytest.approx(design.clusters - 2)
            expected = by_size
        elif estimand == "ey0" or not correlated:
            expected = by_size
        else:
            expected = min(by_size, by_curve)
            assert expected < design.clusters - 3
        reported = result[estimand].reference_df
        if expected + 2.5 >= 40:
            assert reported is None, (estimand, expected)
        else:
            assert reported == pytest.approx(expected, rel=1e-9), (estimand, by_size, by_curve)


# ------------------------------------------------------------------------------ the pilots


@functools.cache
def pilots() -> pd.DataFrame:
    """The pilots pooled over their draws, one row per design and estimand."""
    readings = pd.read_csv(study.STUDY.artifacts / "pilot-readings.csv")
    keys = ["splitting", "law", "sizes", "clusters", "estimand"]
    pooled = []
    for key, group in readings.groupby(keys):
        row: dict[str, Any] = dict(zip(keys, key, strict=True))
        row["draws"] = int(group["draws"].sum())
        row["hits"] = round(float((group["draws"] * group["coverage"]).sum()))
        for name in ("rms_se_ratio", "iid_ratio"):
            seen = group.dropna(subset=[name])
            row[name] = float(np.average(seen[name], weights=seen["draws"]))
        row["bias"] = float(group["standardized_bias"].abs().max())
        pooled.append(row)
    return pd.DataFrame(pooled).set_index(keys)


def pilot_of(design: Design, estimand: str) -> pd.Series:
    return pilots().loc[(design.splitting, design.law, design.sizes, design.clusters, estimand)]


@functools.cache
def accepted(replicates: int, floor: float, ceiling: float = 1.0) -> tuple[int, int]:
    """The least and most hits whose exact 99% coverage interval lies inside the two limits."""
    hits = np.arange(1, replicates)
    lower = beta_quantile(0.005, hits, replicates - hits + 1)
    upper = beta_quantile(0.995, hits + 1, replicates - hits)
    inside = hits[(lower >= floor) & (upper <= ceiling)]
    return int(inside.min()), int(inside.max())


def coverage_law(design: Design, estimand: str) -> Any:
    """The predictive law of the study's hits, with the pilots' own error counted."""
    row = pilot_of(design, estimand)
    return betabinom(design.replicates, row["hits"] + 0.5, row["draws"] - row["hits"] + 0.5)


#: The SD of an SE ratio is this over the root of the draws, as read off repeated pilots.
RATIO_SD = 0.75
#: How far the mean SE lies below the root-mean-square SE at 104 equal clusters, at most.
MEAN_SE_SHORTFALL = 0.01


def miss_probability(design: Design, estimand: str) -> float:
    """A bound on the chance that a positive or its control reads red, at the pilots' readings.

    The pilots read the root-mean-square SE and the gates read the mean SE, which is smaller:
    by at most 1% at 104 equal clusters (:data:`MEAN_SE_SHORTFALL`). The lower end of the band
    therefore reads the pilots' ratio less 1%.
    """
    row = pilot_of(design, estimand)
    law = coverage_law(design, estimand)
    low, high = accepted(design.replicates, MARGINS.coverage_floor)
    study_sd = RATIO_SD / math.sqrt(design.replicates)
    spread = math.hypot(study_sd, RATIO_SD / math.sqrt(row["draws"]))
    ratio = norm(row["rms_se_ratio"], spread)
    half = Z99 * study_sd
    miss = 0.0
    if design.band:
        low, high = accepted(design.replicates, *MARGINS.calibration_coverage)
        band = MARGINS.calibration_se_ratio
        miss += 1.0 - (ratio.cdf(band[1] - half) - ratio.cdf(band[0] + half + MEAN_SE_SHORTFALL))
        miss += law.sf(high)
    miss += law.cdf(low - 1)
    margin = MARGINS.standardized_bias - Z99 / math.sqrt(design.replicates)
    drift = math.hypot(1 / math.sqrt(design.replicates), 1 / math.sqrt(row["draws"]))
    miss += 2 * norm.sf((margin - row["bias"]) / drift)
    if len(design.arms(estimand)) == 2:
        miss += ratio.sf(MARGINS.se_ratio_sanity[1] - half)
        miss += norm.sf((FEW_CLUSTER_IID_CONTROL_CEILING - half - row["iid_ratio"]) / spread)
    return float(miss)


def test_the_gate_accepts_the_planned_hits() -> None:
    assert accepted(study.PROPERTY_REPLICATES, MARGINS.coverage_floor)[0] == 9_078
    assert accepted(study.BAND_REPLICATES, MARGINS.coverage_floor)[0] == 18_110


def test_every_prediction_is_the_pilots() -> None:
    rare = [design for design in study.DESIGNS if design.law == "rare"]
    cells = {design.cell(name) for design in rare for name in study.CONTROLLED_ESTIMANDS}
    assert set(properties.DECLARED) == cells
    for design in rare:
        for estimand in study.CONTROLLED_ESTIMANDS:
            prediction = properties.DECLARED[design.cell(estimand)]
            law = coverage_law(design, estimand)
            passes = law.sf(accepted(design.replicates, MARGINS.coverage_floor)[0] - 1)
            declared = "not predictable"
            if passes < 0.10 or passes > 0.95:
                declared = "red" if passes < 0.10 else "green"
            assert prediction.declared == declared, (design, estimand, passes)
            lowest = float(law.ppf(0.005)) / design.replicates
            assert prediction.lowest == pytest.approx(lowest, abs=6e-4), (design, estimand)


def test_the_cells_declared_green_pass_together_with_probability_094() -> None:
    misses = {}
    for design in study.DESIGNS:
        for estimand in study.ESTIMANDS:
            prediction = properties.DECLARED.get(design.cell(estimand))
            if prediction is None or prediction.declared == "green":
                misses[design.cell(estimand)] = miss_probability(design, estimand)
    assert len(misses) == 72 - 11
    assert sum(misses.values()) < 0.06
    assert max(misses, key=misses.__getitem__) == Design(
        "in_sample", "constant", "equal", 104
    ).cell("ey0")


def test_the_bias_clause_and_the_controls_are_far_from_their_limits_in_the_red_cells() -> None:
    """The red reading needs both, so neither may be what decides it."""
    for design in study.DESIGNS:
        if design.law == "rare":
            for estimand in study.CONTROLLED_ESTIMANDS:
                row = pilot_of(design, estimand)
                assert row["bias"] < 0.10
                assert row["iid_ratio"] < 0.52


def test_a_control_without_a_cluster_effect_could_not_fail() -> None:
    """Why ``constant`` and ``ey0`` declare no control: their ratio is past the ceiling."""
    for design in study.DESIGNS:
        for estimand in study.ESTIMANDS:
            controlled = len(design.arms(estimand)) == 2
            assert controlled == (
                pilot_of(design, estimand)["iid_ratio"] < FEW_CLUSTER_IID_CONTROL_CEILING
            )


def test_the_primary_passes() -> None:
    """The primary's design is a gated cell declared green, at a fifth of the draws."""
    primary = Design(*study.PRIMARY_DESIGN)
    assert primary in study.DESIGNS
    low, _ = accepted(study.PRIMARY_REPLICATES, MARGINS.coverage_floor)
    for estimand in study.ESTIMANDS:
        row = pilot_of(primary, estimand)
        law = betabinom(
            study.PRIMARY_REPLICATES, row["hits"] + 0.5, row["draws"] - row["hits"] + 0.5
        )
        assert law.sf(low - 1) > 0.999
        half = Z99 * RATIO_SD / math.sqrt(study.PRIMARY_REPLICATES)
        assert row["rms_se_ratio"] + 2 * half < MARGINS.se_ratio_sanity[1]
        assert row["bias"] + 2 * Z99 / math.sqrt(1_000) < MARGINS.standardized_bias


# ------------------------------------------------------------------------------ the red reading


@functools.cache
def simulated(sizes: str, clusters: int, replicates: int = 10_000) -> dict[str, np.ndarray]:
    """Arm-mean estimates of the ``rare`` law, drawn as cluster totals.

    Treatment is assigned by coin toss, so the difference of arm means has the first-order law
    of the study's estimator. The SE is the delete-one-cluster SE of the fits, and the reference
    is t with the effective cluster count of the sizes less 2.
    """
    rng = np.random.default_rng([238, clusters])
    rows = study.cluster_sizes(sizes, clusters)
    law = study.LAWS["rare"]
    responds = rng.binomial(1, law.share, size=(replicates, clusters))
    treated = rng.binomial(rows, 0.5, size=(replicates, clusters))
    y1 = rng.binomial(treated, study.BASE_RISK + law.effect * responds)
    y0 = rng.binomial(rows - treated, study.BASE_RISK)
    total = rows.sum()
    share = rows / total

    def arm(events: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = events.sum(axis=1, keepdims=True) / size.sum(axis=1, keepdims=True)
        curve = (events - mean * size) * total / size.sum(axis=1, keepdims=True)
        return mean[:, 0], curve

    mean1, curve1 = arm(y1, treated)
    mean0, curve0 = arm(y0, rows - treated)
    effective = total**2 / float((rows**2).sum())
    out = {"responding": responds.sum(axis=1), "critical": np.array(t.ppf(0.975, effective - 2))}
    for name, point, curve in (("ate", mean1 - mean0, curve1 - curve0), ("ey1", mean1, curve1)):
        deleted = curve / (1 - share)
        variance = (clusters - 1) / clusters * (deleted**2).sum(axis=1) / total**2
        out[f"{name}_point"], out[f"{name}_se"] = point, np.sqrt(variance)
    return out


def read(
    design: Design,
    estimand: str,
    se_factor: float,
    *,
    shift: float = 0.0,
    leverage: float = 1.0,
    **changes: Any,
) -> dict[str, Any]:
    """The declared reading of simulated draws whose SEs are multiplied by ``se_factor``.

    ``shift`` moves every estimate by that many empirical SDs, and ``leverage`` multiplies the
    recorded leverage factor.

    Every other cell passes.
    ``changes`` replaces columns of the cell's own summary row.
    """
    draws = simulated(design.sizes, design.clusters)
    point, se = draws[f"{estimand}_point"], draws[f"{estimand}_se"] * se_factor
    point = point + shift * point.std()
    truth = study.law_truth("rare")[estimand]
    covered = (np.abs(point - truth) <= draws["critical"] * se).astype(int)
    low = accepted(point.size, MARGINS.coverage_floor)[0]
    row = {
        "coverage": float(covered.mean()),
        "standardized_bias": float((point.mean() - truth) / point.std()),
        "passed": bool(covered.sum() >= low),
        **changes,
    }
    cells = {
        other.cell(name, arm): {"passed": True}
        for other in (dataclasses.replace(design, law=law) for law in study.LAWS)
        for name in study.ESTIMANDS
        for arm, _ in other.arms(name)
    }
    table = pd.DataFrame.from_dict(cells, orient="index").astype(object)
    for column, value in row.items():
        table.loc[design.cell(estimand), column] = value
    frame = pd.DataFrame(
        {
            "responding_clusters": draws["responding"],
            "covered": covered,
            "estimate": point,
            "std_error": se,
            "leverage_multiplier": leverage * properties.leverage_factor(design),
        }
    )
    return properties.cell_reading(design, estimand, table, frame)


EQUAL_26 = Design("in_sample", "rare", "equal", 26)
UNEQUAL_52 = Design("in_sample", "rare", "unequal", 52)
CLAUSES = (
    "split",
    "se_not_short",
    "as_predicted",
    "control",
    "bias_small",
    "se_corrected",
    "other_laws",
)


@pytest.mark.parametrize(("design", "estimand"), [(EQUAL_26, "ey1"), (UNEQUAL_52, "ey1")])
def test_the_reading_holds_with_the_right_se_and_fails_with_a_short_one(
    design: Design, estimand: str
) -> None:
    right = read(design, estimand, 1.0)
    assert right["reading"] == "predicted shortfall", right
    short = read(design, estimand, 0.9)
    assert short["reading"] == "defect suspect", short
    assert not short["se_not_short"]


def test_the_mean_se_is_short_where_the_variance_is_right() -> None:
    """Why the SE clause reads the root mean square: the mean SE would fail a right one."""
    for design in (EQUAL_26, UNEQUAL_52, Design("in_sample", "rare", "equal", 104)):
        draws = simulated(design.sizes, design.clusters)
        for estimand in study.CONTROLLED_ESTIMANDS:
            se, spread = draws[f"{estimand}_se"], draws[f"{estimand}_point"].std(ddof=1)
            right = math.sqrt(float((se**2).mean())) / spread
            assert right == pytest.approx(1.0, abs=0.03)
            if design.clusters == 104:
                assert right - se.mean() / spread < MEAN_SE_SHORTFALL + 0.001
            else:
                assert se.mean() / spread < 0.97


def test_the_ratio_interval_covers_its_own_resamples() -> None:
    """The delta-method half-width against a bootstrap, on dependent and skewed draws."""
    draws = simulated("equal", 26)
    frame = pd.DataFrame({"estimate": draws["ey1_point"], "std_error": draws["ey1_se"]})[:2_000]
    ratio, interval = properties.rms_se_ratio(frame)
    rng = np.random.default_rng(0)
    resampled = [
        properties.rms_se_ratio(frame.iloc[rng.integers(0, 2_000, 2_000)])[0] for _ in range(600)
    ]
    assert np.std(resampled) == pytest.approx((interval.high - ratio) / Z99, rel=0.15)


def test_the_se_clause_alone_catches_a_five_percent_short_se() -> None:
    reading = read(UNEQUAL_52, "ate", 0.95)
    assert {name for name in CLAUSES if not reading[name]} == {"se_not_short"}, reading
    assert reading["reading"] == "defect suspect"


def test_each_remaining_clause_can_fail_the_reading() -> None:
    design = EQUAL_26
    for change, clause in (
        ({"coverage": 0.88}, "as_predicted"),
        ({"standardized_bias": 0.08}, "bias_small"),
    ):
        reading = read(design, "ey1", 1.0, **change)
        assert {name for name in CLAUSES if not reading[name]} == {clause}
        assert reading["reading"] == "defect suspect"


def test_a_bias_that_could_cause_the_red_is_a_defect_suspect() -> None:
    """A tenth of an SD is inside the gate's margin and lowers coverage by a point or two."""
    assert MARGINS.standardized_bias > 0.1
    for design in (EQUAL_26, UNEQUAL_52):
        reading = read(design, "ey1", 1.0, shift=-0.1)
        assert reading["reading"] == "defect suspect"
        assert not reading["bias_small"]


@pytest.mark.parametrize("design", [d for d in study.DESIGNS if d.law == "rare"], ids=str)
def test_the_declared_factor_is_not_the_one_the_clustered_rule_applies(design: Design) -> None:
    """The clause was declared under the factor of release 0.2.12, on the whole variance. The
    clustered arm rule leaves the variance as it is where both arms hold their share of every
    cluster, so the clause cannot hold and a red reads as a suspect."""
    factor = properties.leverage_factor(design)
    assert abs(1.0 / factor - 1.0) > 1.5 * properties.CORRECTION_TOLERANCE
    fitted = smoke_rows().set_index("cell").loc[design.cell("ate"), "leverage_multiplier"]
    assert fitted == pytest.approx(1.0, abs=0.01)


def test_the_run_stops_on_an_se_that_lost_its_cluster_correction() -> None:
    """What the clause guards against, checked on every draw of the run."""
    frame = study.draw("rare", "equal", 26, 0)
    estimate = study.fit_result(frame, "in_sample", fold_seed=0)["ate"]
    properties._checked_inference(estimate, frame)
    short = dataclasses.replace(estimate, variance=estimate.variance * (25 / 26) ** 2)
    with pytest.raises(AssertionError, match="is not the cluster-robust SE"):
        properties._checked_inference(short, frame)


def test_the_committed_reds_are_the_shortfall_of_a_right_variance() -> None:
    """The diagnosis of the study page. Every red was predicted, and fails only the two clauses
    that hold the replaced factor. A right variance, computed by hand in :func:`simulated`, covers
    no more than the committed cells."""
    rows = pd.read_csv(study.STUDY.artifacts / "readings.csv").set_index("cell")
    red = rows.loc[~rows["passed"].astype(bool)]
    assert len(red) == 7 and set(red["declared"]) == {"red"}
    assert set(red["reading"]) == {"defect suspect"}
    low = "in_sample-ate__rare_unequal__j26__reported_interval"
    for cell, row in red.iterrows():
        failed = {name for name in CLAUSES if not row[name]}
        assert failed == {"se_corrected"} | ({"as_predicted"} if cell == low else set()), cell
    composition = pd.read_csv(study.STUDY.artifacts / "composition.csv")
    whole = composition.loc[composition["among"] == "all"].set_index("cell")
    assert (whole.loc[rows.index, "mean_leverage_multiplier"] - 1.0).abs().max() < 0.002
    for design in (d for d in study.DESIGNS if d.law == "rare"):
        draws = simulated(design.sizes, design.clusters, 40_000)
        for estimand in study.CONTROLLED_ESTIMANDS:
            error = np.abs(draws[f"{estimand}_point"] - study.law_truth("rare")[estimand])
            right = float(np.mean(error <= draws["critical"] * draws[f"{estimand}_se"]))
            assert rows.loc[design.cell(estimand), "coverage"] > right - 0.01, (design, estimand)


def test_a_dropped_leverage_factor_fails_the_reading() -> None:
    for design in (EQUAL_26, UNEQUAL_52):
        reading = read(design, "ey1", 1.0, leverage=1.0 / properties.leverage_factor(design))
        assert {name for name in CLAUSES if not reading[name]} == {"se_corrected"}
        assert reading["reading"] == "defect suspect"


def test_a_red_cell_declared_green_is_a_defect_suspect() -> None:
    green = Design("in_sample", "rare", "equal", 52)
    reading = read(green, "ate", 1.0, passed=False)
    assert all(reading[name] for name in CLAUSES), reading
    assert (reading["declared"], reading["reading"]) == ("green", "defect suspect")


def test_the_split_clause_needs_the_misses_where_few_clusters_respond() -> None:
    """A shortfall spread evenly over the draws is not the declared cause."""
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "responding_clusters": rng.binomial(26, 0.1, size=10_000),
            "covered": rng.binomial(1, 0.9, size=10_000),
        }
    )
    assert not properties.split_clause(frame, 2.6)["split"]


# ------------------------------------------------------------------------------ the tables


def test_the_composition_counts_every_label_warning_and_responding_cluster() -> None:
    design = Design("in_sample", "rare", "equal", 26)
    base = {
        "cell": design.cell("ate"),
        "requested_replicates": 6,
        "issued": True,
        "leverage_multiplier": 1.0,
    }
    rows = pd.DataFrame(
        [
            {**base, "covered": 1, "support": "supported/T/x", "warned": "none", "k": 3},
            {**base, "covered": 0, "support": "supported/T/x", "warned": "A+B", "k": 0},
            {**base, "covered": 1, "support": "experimental/none/x", "warned": "A", "k": 0},
            {
                **base,
                "covered": 1,
                "support": "supported/T/x",
                "warned": "ConvergenceWarning",
                "k": 3,
            },
        ]
    ).rename(columns={"k": "responding_clusters"})
    table = properties.composition(rows).set_index("among")
    whole = table.loc["all"]
    assert (whole["attempts"], whole["failed_fits"], whole["issued"]) == (6, 2, 4)
    assert (whole["supported"], whole["experimental"]) == (3, 1)
    assert whole["draws_warned"] == "A: 2; B: 1; ConvergenceWarning: 1"
    assert whole["convergence_hold"]
    assert table["coverage"].to_dict() == {
        "all": 0.75,
        "supported": pytest.approx(2 / 3),
        "responding=0": 0.5,
        "responding=3": 1.0,
    }


def test_the_shipped_texts_quote_the_committed_readings() -> None:
    from cleverly._summary.vocabulary import RARE_CLUSTER_READING
    from cleverly._support import registered_rows
    from cleverly._support_rows import MEASURED_LIMITS

    rows = pd.read_csv(study.STUDY.artifacts / "readings.csv")
    covered = {
        str(cell).removesuffix("__reported_interval"): float(value)
        for cell, value in zip(rows["cell"], rows["coverage"], strict=True)
    }
    lowest = min(covered, key=lambda cell: covered[cell])
    assert lowest == "in_sample-ey1__rare_unequal__j26"
    assert RARE_CLUSTER_READING["coverage"] == f"{100.0 * covered[lowest]:.1f}%"
    assert RARE_CLUSTER_READING["design"] == "26 clusters of unequal size"

    # Each cell's limit stands on the support row its own draws read.
    draws = pd.read_parquet(
        study.STUDY.artifacts / "property-replicates.parquet", columns=["cell", "support"]
    ).drop_duplicates()
    read = {
        str(cell).removesuffix("__reported_interval"): str(support).split("/")[1]
        for cell, support in zip(draws["cell"], draws["support"], strict=True)
        if "__rare_" in cell and cell.endswith("__reported_interval")
    }
    quoted: dict[str, set[str]] = {}
    for ate in (cell for cell in covered if "-ate__" in cell):
        ey1 = ate.replace("-ate__", "-ey1__")
        assert read[ate] == read[ey1]
        if read[ate] != "none":
            quoted.setdefault(read[ate], set()).add(f"{covered[ate]:.4f} and {covered[ey1]:.4f}")
    assert set(quoted) == {"T11.in_sample", "T11.stacked", "T12"}
    for row, pairs in quoted.items():
        (limit,) = MEASURED_LIMITS[row]
        assert set(re.findall(r"0\.\d{4} and 0\.\d{4}", limit)) == pairs, row
        assert limit in next(item for item in registered_rows() if item.id == row).limits

    from tests.studies.evidence.support_dispositions import DISPOSITIONS

    for key, entry in DISPOSITIONS.items():
        if key.slug == study.STUDY.slug:
            cell = key.key.partition("/")[2].removesuffix("__reported_interval")
            assert entry.row == read[cell]
