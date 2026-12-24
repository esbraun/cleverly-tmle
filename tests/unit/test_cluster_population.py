"""Every clustered interval states that it describes a population of clusters (X238).

A kind of cluster that responds to treatment can be absent from the sample, or drawn too few
times, and no statistic of the sample shows it. The condition therefore reads the design alone,
qualifies the interval, and moves no label, reference or limit.
"""

from __future__ import annotations

import importlib
import re
import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any, get_args

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import CausalStudy, ConditionalContrast, PointTreatment, load
from cleverly import _support as s
from cleverly._summary import vocabulary
from cleverly._summary._estimates import cluster_population_note
from cleverly.bases import Linear, Modifiers
from cleverly.data.causal_data import CausalData
from cleverly.estimators import TMLE, AdaptiveIPTW
from cleverly.estimators._estimand_kinds import point_arms_read
from cleverly.inference.cluster import SampledClusters, absent_cluster_share, sampled_clusters
from cleverly.inference.delta import Transform
from cleverly.inference.influence import ClusterReference, fewest_sampled_clusters
from cleverly.inference.results import smooth_contrast, transform_estimate
from cleverly.interventions import Incremental, Shift, Stochastic
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, BlipProjection, StructuralNestedMean
from cleverly.plotting import _core
from cleverly.sensitivity.evalue import evalue

# The package exports a function of the module's name, so the module is imported by path.
tmle_module = importlib.import_module("cleverly.estimators.tmle")
CLUSTER = s.CLUSTER_POPULATION
CLUSTERED = ("clustered", "t", "below_floor")
ROWS = s.registered_rows()
CLUSTERED_ROWS = [row for row in ROWS if row.key.dependence in CLUSTERED]
INTERVAL_KINDS = [kind for kind in get_args(s.Kind) if kind != "point"]
SITES = (140, 70) + (30,) * 5 + (31,) * 6


def _without(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mutation: no key carries the condition, as before X238."""
    monkeypatch.setattr(s, "_cluster_condition", lambda key, kind: None)


def _support(row: Any, kind: Any) -> s.Support:
    return s.support_for(s.classify_key(row.key, {}), "influence_curve", kind=kind)


def _wald(row: Any) -> str:
    """The row's Wald kind, or the plain one it does not license."""
    return next((kind for kind in ("wald_t", "wald") if kind in row.kinds), "wald")


def _unconditioned(support: s.Support) -> s.Support:
    return replace(support, reason=support.reason.replace(CLUSTER, "").replace("  ", " ").strip())


# ------------------------------------------------------------------ the record


def test_only_the_intervals_of_clustered_rows_carry_the_condition() -> None:
    assert {row.key.dependence for row in CLUSTERED_ROWS} >= {"clustered", "t"}
    for row in ROWS:
        clustered = row.key.dependence in CLUSTERED
        assert CLUSTER not in _support(row, "point").reason, row.id
        for kind in INTERVAL_KINDS:
            assert _support(row, kind).reason.count(CLUSTER) == int(clustered), (row.id, kind)


def test_below_the_floor_the_condition_applies_too() -> None:
    row = next(row for row in ROWS if row.id == "T11.in_sample")
    key = replace(row.key, dependence="below_floor")
    support = s.support_for(s.classify_key(key, {}), "few_cluster_plugin", 3.0)
    assert support.label == "experimental" and support.reason.count(CLUSTER) == 1


def test_the_condition_moves_no_label_row_evidence_or_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kinds = get_args(s.Kind)
    now = {(row.id, kind): _support(row, kind) for row in ROWS for kind in kinds}
    _without(monkeypatch)
    for row in ROWS:
        for kind in kinds:
            assert _unconditioned(now[row.id, kind]) == _support(row, kind), (row.id, kind)


# ------------------------------------------------------------------ combined records


@pytest.mark.parametrize("row", CLUSTERED_ROWS, ids=lambda row: row.id)
def test_combined_records_keep_the_condition_once(
    row: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    point = _support(row, "point")
    interval = _support(row, _wald(row))
    if interval.label == "supported":
        for pair in ([point, interval], [interval, point]):
            assert s.combine_support(pair) == interval
    derived = {
        parents: s.combine_support(records, kind="derived", interval="wald")
        for parents, records in {"point": [point, point], "interval": [interval, interval]}.items()
    }
    for record in derived.values():
        assert record.reason.count(CLUSTER) == 1
        assert not record.reason.startswith(CLUSTER)
    assert CLUSTER not in s.combine_support([point, point], kind="point", interval="point").reason
    _without(monkeypatch)
    before = _support(row, _wald(row))
    for parents, records in {"point": [point, point], "interval": [before, before]}.items():
        assert _unconditioned(derived[parents]) == s.combine_support(
            records, kind="derived", interval="wald"
        )


def test_a_combination_that_compares_the_whole_reason_would_be_experimental(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mutation control of ``_combine``: strip the rate sentence alone, as before."""
    row = next(row for row in ROWS if row.id == "T12")
    pair = [_support(row, "point"), _support(row, "wald")]
    assert s.combine_support(pair).label == "supported"
    monkeypatch.setattr(s, "_without_interval_sentences", s._without_rate_sentence)
    assert s.combine_support(pair).label == "experimental"


def test_a_derived_interval_restores_the_condition_its_parents_lack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = next(row for row in ROWS if row.id == "T12")
    point = _support(row, "point")
    assert CLUSTER in s.combine_support([point], kind="derived", interval="wald").reason
    assert CLUSTER not in point.reason
    interval = _support(row, "wald")
    for parents, rates in (([point, point], 0), ([point, interval], 1)):
        combined = s.combine_support(parents, kind="derived", interval="wald")
        assert combined.label == "supported"
        for gap in (
            s.point_contrast_gap(combined, parents, custom=True),
            s.point_contrast_gap(combined, parents),  # Unverified arm ratio.
            s.point_contrast_gap(combined, parents, bootstrap=True),
        ):
            assert gap.label == "experimental"
            assert gap.row is None and not gap.evidence
            assert gap.reason.count(CLUSTER) == 1
            assert gap.reason.count(s.BINARY_ASSUMPTION) == 1
            assert gap.reason.count(s.RATE_CONDITION_SENTENCE) == rates
    monkeypatch.setattr(s, "with_cluster_condition", lambda support: support)
    assert CLUSTER not in s.combine_support([point], kind="derived", interval="wald").reason


def test_a_replay_keeps_the_condition_once() -> None:
    row = next(row for row in ROWS if row.id == "T12")
    replayed = s.replay_support(_support(row, "wald"), "Unmeasured truncation.")
    assert replayed.label == "experimental" and replayed.reason.count(CLUSTER) == 1


# ------------------------------------------------------------------ the count and the number


def test_the_count_reads_positive_mass_rows_and_arms() -> None:
    cluster = np.repeat(np.arange(26), 4)
    weights = np.where(cluster < 6, 0.0, 1.0)
    assert sampled_clusters(cluster).count == 26
    assert sampled_clusters(cluster, weights=weights).count == 20
    arm = cluster % 2 == 0
    smaller = arm & (cluster < 20)
    read = sampled_clusters(cluster, arms=(smaller, ~arm), group="smallest_arm")
    assert read == SampledClusters(10, "smallest_arm")
    assert sampled_clusters(cluster, weights=weights, arms=(smaller,), group="arm").count == 7
    # Arms that reach every cluster leave none out, so the count is the whole sample's.
    rows = np.tile([True, True, False, False], 26)
    assert sampled_clusters(cluster, arms=(rows, ~rows), group="smallest_arm") == SampledClusters(
        26
    )


def test_an_estimate_reads_no_count_when_its_arms_are_not_known() -> None:
    cluster = np.repeat(np.arange(12), 3)
    empty = np.zeros(cluster.size, dtype=bool)
    reference = ClusterReference(cluster, reads={"dose": ("all", ()), "none": ("arm", (empty,))})
    assert reference.sampled("dose") == SampledClusters(12)
    assert reference.sampled("none") is None
    assert reference.sampled("unlisted") is None


@pytest.mark.parametrize("clusters", [1, 10, 13, 26, 60, 200])
def test_the_share_solves_the_absence_equation(clusters: int) -> None:
    for level in (0.05, 0.2):
        share = absent_cluster_share(clusters, level)
        assert (1.0 - share) ** clusters == pytest.approx(level, rel=1e-9)


def test_the_share_matches_simulated_absence() -> None:
    share = absent_cluster_share(26)
    absent = (np.random.default_rng(238).random((40_000, 26)) >= share).all(axis=1).mean()
    assert absent == pytest.approx(0.05, abs=4 * np.sqrt(0.05 * 0.95 / 40_000))


@pytest.mark.parametrize(
    ("clusters", "level"), [(0, 0.05), (-3, 0.05), (10, 0.0), (10, 1.0), (10, float("nan"))]
)
def test_the_share_refuses_what_it_cannot_read(clusters: int, level: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        absent_cluster_share(clusters, level)


# ------------------------------------------------------------------ fits


def _frame(
    sizes: tuple[int, ...],
    *,
    responds: Callable[[np.ndarray], np.ndarray] = lambda site: site < 0,
    treated: Callable[[np.ndarray], np.ndarray] | None = None,
    seed: int = 1,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    site = np.repeat(np.arange(len(sizes)), sizes)
    draws = rng.random((3, site.size))
    a = (draws[0] < 0.5) if treated is None else treated(site)
    y = draws[1] < 0.1 + 0.6 * a * responds(site)
    return pd.DataFrame(
        {"w": rng.normal(size=site.size), "a": a.astype(int), "y": y.astype(int), "site": site}
    )


def _fit(frame: pd.DataFrame, estimator: Any = TMLE, *, id: str | None = "site", **options: Any):
    settings: dict[str, Any] = {
        "estimands": ("ate", "ey1", "ey0"),
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "random_state": 0,
        "simultaneous": False,
    }
    if estimator is TMLE:
        settings["cross_fit"] = False
    settings.update(options)
    data = {"covariates": ["w"]} | {
        name: options.pop(name) for name in ("strata", "weights", "covariates") if name in options
    }
    for name in data:
        settings.pop(name, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(**settings).fit(frame, outcome="y", treatment="a", id=id, **data).single()


@pytest.fixture(scope="module")
def sites() -> Any:
    """The design of EFA-055, with one responsive site in eight."""
    return _fit(_frame(SITES * 2, responds=lambda site: site % 8 == 0))


@pytest.fixture(scope="module")
def whole() -> Any:
    """Eight whole clusters treated and thirty-two control."""
    return _fit(_frame((30,) * 40, treated=lambda site: site < 8))


def _counts(result: Any) -> dict[str, SampledClusters | None]:
    return {name: estimate.sampled_clusters for name, estimate in result.estimates.items()}


def test_the_efa_055_design_is_supported_and_says_what_it_assumes(sites: Any) -> None:
    for estimate in sites.estimates.values():
        assert (estimate.support.label, estimate.support.row) == ("supported", "T11.in_sample")
        assert estimate.support.reason.count(CLUSTER) == 1
        assert estimate.sampled_clusters == SampledClusters(26)
    text = sites.summary().note("cluster_population").text
    assert text.startswith(
        "ate, ey1, ey0: this interval describes a population of clusters from 26 sampled ones with "
        "observed outcomes. A kind of cluster that makes up 10.9% of the clusters in the population is absent from "
        "1 in 20 such samples."
    )
    assert text.count("This is not a safe limit.") == 1


def test_a_sample_without_a_responsive_cluster_reads_the_same(sites: Any) -> None:
    """The data cannot show the absent kind, so nothing may read the outcomes."""
    absent = _fit(_frame(SITES * 2))
    assert absent["ate"].support == sites["ate"].support
    assert absent.summary().note("cluster_population") == sites.summary().note("cluster_population")


def test_silence_control(monkeypatch: pytest.MonkeyPatch) -> None:
    _without(monkeypatch)
    silent = _fit(_frame(SITES * 2))
    assert silent["ate"].support.label == "supported"
    assert CLUSTER not in silent["ate"].support.reason
    assert "cluster_population" not in silent.summary().note_codes
    assert "see cluster note" not in repr(silent["ate"])


def test_each_estimate_counts_the_clusters_of_its_arms(whole: Any) -> None:
    assert _counts(whole) == {
        "ate": SampledClusters(8, "smallest_arm"),
        "ey1": SampledClusters(8, "arm"),
        "ey0": SampledClusters(32, "arm"),
    }
    text = whole.summary().note("cluster_population").text
    assert "ate: this interval describes a population of clusters from 8 sampled clusters with " \
        "observed outcomes in the group that has the fewest." in text  # fmt: skip
    assert "ey0: this interval describes a population of clusters from 32 sampled clusters with " \
        "observed outcomes in that treatment group." in text  # fmt: skip
    assert text.count("This is not a safe limit.") == 1


def test_the_count_moves_no_interval(whole: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def read(result: Any) -> dict[str, tuple[Any, ...]]:
        return {
            name: (estimate.reference_df, estimate.inference, estimate.ci, estimate.support.label)
            for name, estimate in result.estimates.items()
        }

    frame = _frame((30,) * 40, treated=lambda site: site < 8)
    with monkeypatch.context() as control:
        control.setattr(tmle_module, "point_arms_read", lambda *args: {})
        uncounted = _fit(frame)
    assert set(_counts(uncounted).values()) == {None}
    assert read(uncounted) == read(whole)

    # The mutation the separate mapping prevents: the count's arms set the reference.
    def arms_of(*args: Any, **kwargs: Any) -> ClusterReference:
        reference = ClusterReference(*args, **kwargs)
        return replace(reference, arms_of={k: arms for k, (_, arms) in reference.reads.items()})

    monkeypatch.setattr(tmle_module, "ClusterReference", arms_of)
    assert read(_fit(frame)) != read(whole)


def test_strata_and_weights_restrict_the_count() -> None:
    frame = _frame((20,) * 40)
    frame["v"] = np.where(frame.site < 10, 0, 1)
    frame["wt"] = np.where((frame.site >= 34), 0.0, 1.0)
    stratified = _fit(frame, strata="v", covariates=["w", "v"], estimands=("ate",))
    assert {name: read.count for name, read in _counts(stratified).items() if read} == {
        "ate": 40,
        "ate[v=0]": 10,
        "ate[v=1]": 30,
    }
    weighted = _fit(frame, weights="wt", estimands=("ate",))
    assert weighted["ate"].sampled_clusters == SampledClusters(34)


def test_a_cluster_without_an_observed_outcome_in_an_arm_is_not_counted() -> None:
    """Thirty clusters lose every treated outcome, and five of them every outcome."""
    frame = _frame((30,) * 40)
    site, treated = frame["site"].to_numpy(), frame["a"].to_numpy() == 1
    frame["seen"] = ~((site >= 10) & treated | (site >= 35))
    frame["y"] = frame["y"].where(frame["seen"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = (
            TMLE(
                estimands=("ate", "ey1", "ey0"),
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                missingness_learner=LogisticRegression(),
                cross_fit=False,
                simultaneous=False,
            )
            .fit(frame, outcome="y", treatment="a", covariates=["w"], id="site", delta="seen")
            .single()
        )
    assert _counts(result) == {
        "ate": SampledClusters(10, "smallest_arm"),
        "ey1": SampledClusters(10, "arm"),
        "ey0": SampledClusters(35, "arm"),
    }


def test_a_continuous_treatment_counts_the_clusters_with_an_observed_outcome() -> None:
    frame = _frame((25,) * 40)
    frame["a"] = frame["a"] + np.random.default_rng(3).normal(size=len(frame))
    frame["seen"] = frame["site"] < 15
    frame["y"] = frame["y"].where(frame["seen"])
    data = CausalData.from_frame(
        frame, outcome="y", treatment="a", covariates=["w"], id="site", delta="seen",
        treatment_kind="continuous",
    )  # fmt: skip
    assert point_arms_read(["ey_policy"], data, None)["ey_policy"][0] == "all"
    reference = ClusterReference(
        np.asarray(data.cluster), reads=point_arms_read(["ey_policy"], data, None)
    )
    assert reference.sampled("ey_policy") == SampledClusters(15, "all")


def test_a_pairwise_contrast_ignores_the_third_arm() -> None:
    frame = _frame((20,) * 45)
    frame["a"] = np.select([frame.site < 6, frame.site < 20], [2, 1], 0)
    counts = _counts(_fit(frame, estimands=("ate", "ey")))
    assert {name: read.count for name, read in counts.items() if read} == {
        "ey[2.0]": 6,
        "ey[1.0]": 14,
        "ey[0.0]": 25,
        "ate[2.0 vs 0.0]": 6,
        "ate[1.0 vs 0.0]": 14,
    }


def test_arms_that_are_not_known_print_the_condition_without_a_number() -> None:
    tilted = _fit(_frame((30,) * 40), estimands=None, incremental=[Incremental(2.0)])
    assert set(_counts(tilted).values()) == {None}
    text = tilted.summary().note("cluster_population").text
    assert CLUSTER in text and not re.search(r"\d+ sampled", text)


# ------------------------------------------------------------------ surfaces


@pytest.mark.parametrize(
    "options",
    [{}, {"cross_fit": True, "n_folds": 3}, {"cross_fit": True, "n_folds": 3, "cv_evaluation": True}],
    ids=["in_sample", "stacked", "fold_evaluated"],
)  # fmt: skip
def test_every_surface_states_the_condition_once(options: dict[str, Any], tmp_path: Any) -> None:
    result = _fit(_frame((24,) * 40, responds=lambda site: site % 4 == 0), **options)
    estimate = result["ate"]
    assert estimate.support.reason.count(CLUSTER) == 1
    assert repr(estimate).count("see cluster note") == 1
    assert estimate.to_dict()["support_reason"].count(CLUSTER) == 1
    assert all(text.count(CLUSTER) == 1 for text in result.to_frame()["support_reason"])
    for detail in ("short", "full"):
        printed = " ".join(result.summary(detail=detail).as_text().split())
        assert printed.count("This is not a safe limit.") == 1
        assert CLUSTER not in printed
    ratio = result.ratio("ey1", "ey0")
    contrast = smooth_contrast(
        result.estimates,
        lambda psi: float(psi[0] - psi[1]),
        ("ey1", "ey0"),
        n=estimate.n,
        cluster=result.data.cluster,
    )
    for derived in (ratio, contrast):
        assert derived.support.reason.count(CLUSTER) == 1
        assert derived.sampled_clusters == SampledClusters(40)
        assert "cluster_population" in derived.summary().note_codes
    doubled = transform_estimate(
        estimate,
        Transform("twice", lambda v: 2.0 * v, lambda v: v / 2.0, lambda v: 2.0),
        cluster=result.data.cluster,
    )
    assert doubled.sampled_clusters == SampledClusters(40)
    value = evalue(result, "ate")
    assert value.support.reason.count(CLUSTER) == 1
    assert " ".join(value.summary().as_text().split()).count(CLUSTER) == 1
    result.save(tmp_path / "fit.pkl")
    loaded = load(tmp_path / "fit.pkl")
    assert loaded["ate"].support == estimate.support
    assert loaded["ate"].sampled_clusters == estimate.sampled_clusters


def test_a_transform_of_a_fold_evaluated_estimate_asks_for_its_clusters() -> None:
    result = _fit(_frame((24,) * 40), cross_fit=True, n_folds=3, cv_evaluation=True)
    twice = Transform("twice", lambda v: 2.0 * v, lambda v: v / 2.0, lambda v: 2.0)
    with pytest.raises(ValueError, match=r"Pass cluster=result\.data\.cluster"):
        transform_estimate(result["ate"], twice)
    doubled = transform_estimate(result["ate"], twice, cluster=result.data.cluster)
    assert doubled.variance == pytest.approx(4.0 * result["ate"].variance, rel=1e-12)


def test_assessment_and_plot_state_it(sites: Any) -> None:
    items = sites.assess(random_state=1).diagnostics.items
    nuisance = next(item for item in items if item.name == "nuisance_models")
    assert nuisance.detail.count(CLUSTER) == 1
    interval = _core.estimate_interval(sites["ate"])
    assert sum(text.count(CLUSTER) for text in interval.notes) == 1


def test_strata_share_one_statement_in_the_assessment_and_the_forest() -> None:
    """Strata read experimental for their own reasons and share the condition."""
    from cleverly.plotting import forest, notes

    frame = _frame((20,) * 60)
    frame["v"] = (frame["site"] < 15).astype(int)
    result = _fit(frame, strata=["v"], covariates=["w", "v"])
    assert len({estimate.support.reason for estimate in result.estimates.values()}) > 1
    items = result.assess(random_state=1).diagnostics.items
    nuisance = next(item for item in items if item.name == "nuisance_models")
    assert nuisance.detail.count(CLUSTER) == 1
    figure = forest(result)
    assert sum(text.count(CLUSTER) for text in notes(figure)) == 1


def test_curve_and_band_notes_state_it_once(sites: Any) -> None:
    """Estimates that are experimental for different reasons share one statement."""
    from cleverly.plotting._curves import _band_note, _support_notes

    base = sites["ate"].support
    records = [
        replace(base, label="experimental", reason=f"Reason {k}. {CLUSTER}") for k in range(2)
    ]
    notes = _support_notes([replace(sites["ate"], support=record) for record in records], "curve")
    assert notes == [
        CLUSTER,
        "The curve is experimental. Reason 0.",
        "The curve is experimental. Reason 1.",
    ]
    assert _band_note(records[0], "band") == [CLUSTER, "The band is experimental. Reason 0."]


def test_a_truncation_curve_keeps_it(sites: Any) -> None:
    from cleverly.sensitivity.positivity import truncation_curve

    curve = _quietly(lambda: truncation_curve(sites, bounds=[0.01, 0.05], estimands=["ate"]))
    assert [reason.count(CLUSTER) for reason in curve["support_reason"]] == [1, 1]


def test_a_condition_found_after_the_fit_keeps_it(sites: Any) -> None:
    """The quadrature check of a continuous model relabels its estimates."""
    support = sites["ate"].support
    assert support.label == "supported"
    relabelled = s.experimental_for(support, "A coarse rule.")
    assert relabelled.label == "experimental"
    assert relabelled.reason.startswith("A coarse rule.") and relabelled.reason.endswith(CLUSTER)
    again = s.experimental_for(relabelled, "Another one.")
    assert again.reason == f"{relabelled.reason} Another one."


def test_a_two_phase_rebuild_keeps_the_count(whole: Any) -> None:
    from cleverly.estimators.two_phase import _rebuilt

    fitted = whole["ey1"]
    rebuilt = _rebuilt(fitted, fitted.influence_curve, fitted.n, whole.data.cluster)
    assert rebuilt.sampled_clusters == SampledClusters(8, "arm")


def test_the_limit_sentence_follows_the_percentages(whole: Any) -> None:
    """A row without a count comes last, or "this" would point at nothing."""
    rows = {"ate": replace(whole["ate"], sampled_clusters=None), "ey1": whole["ey1"]}
    text = cluster_population_note(rows).text
    assert text.index("ey1:") < text.index("This is not a safe limit.") < text.index("ate:")


def test_repeated_splits_keep_the_count_and_the_condition() -> None:
    frame = _frame((24,) * 40, treated=lambda site: site < 12)
    result = _fit(frame, cross_fit=True, n_folds=3, repeats=2)
    assert _counts(result)["ate"] == SampledClusters(12, "smallest_arm")
    assert all(e.support.reason.count(CLUSTER) == 1 for e in result.estimates.values())


def test_an_exposure_ranking_states_it_once() -> None:
    from cleverly.exposure_ranking import rank_exposures

    frame = _frame((24,) * 40)
    frame["b"] = np.random.default_rng(2).integers(0, 2, len(frame))
    estimator = TMLE(
        cross_fit=False,
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        simultaneous=False,
    )
    for adjustment in ("max_t", "bh"):
        ranking = _quietly(
            lambda adjustment=adjustment: rank_exposures(
                frame,
                outcome="y",
                candidates=["a", "b"],
                covariates=["w"],
                estimator=estimator,
                adjustment=adjustment,
                id="site",
            )
        )
        assert ranking.adjustment_support.reason.count(CLUSTER) == 1
        printed = " ".join(ranking.summary().as_text().split())
        assert printed.count(CLUSTER) + printed.count("This is not a safe limit.") == 1


def test_a_zipper_states_it(sites: Any) -> None:
    from cleverly.plotting import notes, zipper
    from cleverly.validation import CoverageStudy

    class Fixed:
        def fit(self, frame: Any, **kwargs: Any) -> Any:
            return sites

    study = CoverageStudy(
        dgp=lambda n, seed: (sites.data, {"ate": 0.1}),
        estimator=Fixed,
        n=sites["ate"].n,
        n_replicates=3,
        seed=5,
        estimands=("ate",),
    ).run()
    assert sum(text.count(CLUSTER) for text in notes(zipper(study))) == 1


def test_a_replicate_variance_drops_the_count(sites: Any) -> None:
    """Its clusters are the design's, and the interval describes the design's population."""
    from cleverly.data.replicates import ReplicateDesign, resolve_replicates
    from cleverly.inference.replicate import with_linearized

    cluster = np.asarray(sites.data.cluster)
    kept = cluster[:, None] != np.arange(26)
    design = ReplicateDesign(columns=tuple(f"r{j}" for j in range(26)), type="JK1", combined=False)
    weights = resolve_replicates(kept * 26 / 25, np.ones(len(cluster)), design, cluster)
    assert sites["ate"].sampled_clusters is not None
    assert with_linearized(sites["ate"], weights).sampled_clusters is None


def test_a_replay_under_the_sparse_label_keeps_it(sites: Any) -> None:
    from cleverly.estimators._arm_leverage import with_sparse_note

    replayed = with_sparse_note(sites["ate"], "A sparse arm.")
    assert replayed.support.label == "experimental"
    assert replayed.support.reason.count(CLUSTER) == 1
    assert replayed.sampled_clusters == sites["ate"].sampled_clusters


def test_a_cluster_bootstrap_states_it() -> None:
    result = _fit(_frame((20,) * 40), n_bootstrap=20)
    summary = result["ate"].bootstrap
    assert summary is not None and summary.support.reason.count(CLUSTER) == 1
    assert "cluster_population" in summary.summary().note_codes
    printed = " ".join(result.summary(detail="full").as_text().split())
    assert CLUSTER not in printed and printed.count("This is not a safe limit.") == 1


def test_a_withheld_interval_has_nothing_to_qualify() -> None:
    """``AdaptiveIPTW`` shows no clustered interval, so its estimates carry the count alone."""
    result = _fit(_frame((30,) * 40, treated=lambda site: site < 14), AdaptiveIPTW)
    assert not result["ate"].supplies_inference
    assert CLUSTER not in result["ate"].support.reason
    assert "cluster_population" not in result.summary().note_codes
    assert result["ey1"].sampled_clusters == SampledClusters(14, "arm")


def test_an_unclustered_fit_says_nothing() -> None:
    result = _fit(_frame((24,) * 40), id=None)
    assert CLUSTER not in result["ate"].support.reason
    assert result["ate"].sampled_clusters is None
    assert cluster_population_note(result.estimates) is None


def test_no_new_warning_on_a_clustered_fit() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            cross_fit=False,
            estimands=("ate",),
        ).fit(_frame((24,) * 40), outcome="y", treatment="a", covariates=["w"], id="site")
    assert not any("population of clusters" in str(item.message) for item in caught)


def test_a_repr_keeps_its_interval_and_its_experimental_mark(sites: Any) -> None:
    long = "ate[a long treatment label vs another]"
    base = sites["ate"]
    experimental = replace(base.support, label="experimental")
    unbounded = replace(
        experimental, reason=experimental.reason.replace(s.BINARY_ASSUMPTION, s.UNDECLARED_BOUNDS)
    )
    for name in ("ate", "ate[medium vs low]", "ate[high vs low][older]"):
        for support in (base.support, experimental, unbounded):
            text = repr(replace(base, name=name, support=support))
            assert "95% CI [" in text, text
            assert ("experimental" in text) == (support.label == "experimental")
    text = repr(replace(base, name=long, support=experimental))
    assert "experimental" in text and "see cluster note" not in text


def test_a_derived_count_takes_the_smallest_input(whole: Any) -> None:
    ey1, ey0 = whole["ey1"], whole["ey0"]
    assert fewest_sampled_clusters([ey1, ey0]) == SampledClusters(8, "smallest_arm")
    assert fewest_sampled_clusters([ey0]) == SampledClusters(32, "arm")
    assert fewest_sampled_clusters([ey1, replace(ey0, sampled_clusters=None)]) is None


def test_every_group_has_its_words() -> None:
    from cleverly.inference.cluster import ClusterGroup

    assert set(vocabulary.SAMPLED_CLUSTERS) == set(get_args(ClusterGroup))


# ------------------------------------------------------------------ the other entry points


def _panel(
    treated: Callable[[np.ndarray], np.ndarray] | None = None, *, continuous: bool = False
) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    site = np.repeat(np.arange(40), 25)
    a1 = rng.random(site.size) < 0.5 if treated is None else treated(site)
    a2 = rng.random(site.size) < 0.5 if treated is None else treated(site)
    return pd.DataFrame(
        {
            "w": rng.normal(size=site.size),
            "a1": a1.astype(int),
            "l1": rng.normal(size=site.size),
            "a2": a2.astype(int),
            "y": rng.normal(size=site.size)
            if continuous
            else (rng.random(site.size) < 0.4).astype(int),
            "site": site,
        }
    )


COLUMNS: dict[str, Any] = {
    "outcome": "y",
    "treatment": ["a1", "a2"],
    "baseline": ["w"],
    "time_varying": [[], ["l1"]],
}
LEARNERS: dict[str, Any] = {
    "outcome_learner": GLM(family="binomial"),
    "treatment_learner": GLM(family="binomial"),
    "random_state": 0,
}


def _quietly(build: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


def test_a_regimen_counts_the_clusters_that_follow_it() -> None:
    def fit(treated: Callable[[np.ndarray], np.ndarray] | None) -> Any:
        return _quietly(
            lambda: LTMLE(
                {"always": 1, "never": 0},
                reference="never",
                n_folds=1,
                simultaneous=False,
                **LEARNERS,
            ).fit(_panel(treated), id="site", outcome="y", treatment=["a1"], baseline=["w"])
        )

    result = fit(lambda site: site < 12)
    counts = {name: read.count for name, read in _counts(result).items() if read}
    assert counts == {
        "ey_regimen[always]": 12,
        "ey_regimen[never]": 28,
        "ate_regimen[always vs never]": 12,
    }
    assert all(e.support.reason.count(CLUSTER) == 1 for e in result.estimates.values())
    printed = " ".join(result.summary(detail="full").as_text().split())
    assert "from 12 sampled clusters with observed outcomes under the regimen" in printed
    assert CLUSTER not in printed
    assert set(_counts(fit(None)).values()) == {SampledClusters(40)}


def _long(frame: pd.DataFrame, plans: Any = None, *, msm: Any = None, **data: Any) -> Any:
    """A clustered two-node fit of ``plans``, always against never by default."""
    contrast = {} if msm is not None or plans is not None else {"reference": "never"}
    estimator = LTMLE(
        plans or {"always": 1, "never": 0},
        n_folds=1,
        simultaneous=False,
        msm=msm,
        **contrast,
        **LEARNERS,
    )
    return _quietly(lambda: estimator.fit(frame, id="site", **{**COLUMNS, **data}))


def _numbers(result: Any) -> dict[str, int | None]:
    return {name: read and read.count for name, read in _counts(result).items()}


@pytest.mark.parametrize("node", [1, 2])
def test_a_cluster_censored_before_its_outcome_is_not_counted(node: int) -> None:
    """Fifteen clusters stay under observation, whichever node the others leave at."""
    frame = _panel()
    stays = frame["site"].to_numpy() < 15
    frame["c1"] = np.where(stays | (node == 2), 1, 0)
    frame["c2"] = stays.astype(int)
    if node == 1:
        frame.loc[~stays, ["l1", "a2"]] = np.nan
    frame["y"] = frame["y"].where(stays)
    counts = _numbers(_long(frame, censoring=["c1", "c2"]))
    assert set(counts.values()) == {15}


def test_an_event_before_censoring_shows_the_outcome() -> None:
    """A row whose event was seen counts, whatever is recorded after it."""
    frame = _panel()
    site = frame["site"].to_numpy()
    event = (site >= 30) & (np.arange(site.size) % 2 == 0)
    gone = (site >= 20) & ~event
    frame["c1"] = (~gone).astype(int)
    frame["y1"] = np.where(gone, np.nan, event.astype(float))
    frame["y2"] = np.where(gone, np.nan, np.where(event, 1.0, frame["y"]))
    frame["c2"] = frame["c1"]
    frame.loc[gone | event, ["l1", "a2"]] = np.nan
    result = _long(frame, outcome=["y1", "y2"], censoring=["c1", "c2"])
    counts = _numbers(result)
    assert counts and set(counts.values()) == {30}, counts


def test_a_marginal_model_and_a_policy_count_what_their_plans_read() -> None:
    from cleverly.msm import MSM

    model = MSM(
        design=lambda label, horizon, w: np.column_stack(
            [np.ones(len(w)), np.full(len(w), float(label == "always"))]
        ),
        terms=("intercept", "always"),
        design_kind="known",
    )
    frame = _panel(lambda site: site < 12)
    one = {"treatment": ["a1"], "time_varying": [[]]}
    fitted = _long(frame, {"always": 1, "never": 0}, msm=model, **one)
    counts = _numbers(fitted)
    assert counts and set(counts.values()) == {12}, counts
    half = Stochastic(lambda w: np.full((len(w), 2), 0.5), "half", density_kind="known")
    counts = _numbers(_long(frame, {"always": 1, "half": half}, **one))
    assert counts.pop("ey_regimen[always]") == 12
    assert set(counts.values()) == {None}, counts


def test_a_policy_over_a_continuous_node_counts_the_clusters_still_observed() -> None:
    frame = _panel()
    stays = frame["site"].to_numpy() < 15
    frame["a1"] = np.random.default_rng(4).normal(size=len(frame))
    frame["c1"] = stays.astype(int)
    frame["y"] = frame["y"].where(stays)
    one = {"treatment": ["a1"], "time_varying": [[]], "continuous_treatment": ["a1"]}
    plans = {"up": Shift(0.2, cap=None), "natural": Shift(0.0, cap=None)}
    learners = {**LEARNERS, "treatment_learner": LogisticRegression()}
    estimator = LTMLE(plans, n_folds=1, simultaneous=False, **learners)
    result = _quietly(
        lambda: estimator.fit(frame, id="site", censoring=["c1"], **{**COLUMNS, **one})
    )
    assert set(_numbers(result).values()) == {15}


def _structural(frame: pd.DataFrame) -> Any:
    learners = {**LEARNERS, "outcome_learner": GLM(family="gaussian")}
    return StructuralNestedMean(n_folds=5, regimens={"always": [1, 1], "never": [0, 0]}, **learners)\
        .fit(frame, id="site", **COLUMNS)  # fmt: skip


def _blip(frame: pd.DataFrame) -> Any:
    return BlipProjection(features={1: ["w"], 2: ["l1"]}, n_folds=2, **LEARNERS).fit(
        frame, id="site", **COLUMNS
    )


@pytest.mark.parametrize("build", [_structural, _blip])
def test_the_other_longitudinal_engines_state_it_without_a_number(
    build: Callable[[pd.DataFrame], Any],
) -> None:
    result = _quietly(lambda: build(_panel(continuous=build is _structural)))
    for estimate in result.estimates.values():
        assert estimate.support.reason.count(CLUSTER) == 1
        assert estimate.sampled_clusters is None
    for detail in ("short", "full"):
        printed = " ".join(result.summary(detail=detail).as_text().split())
        assert printed.count(CLUSTER) == 1


def _conditional(observed: int = 60) -> Any:
    """A linear conditional contrast, with outcomes in the first ``observed`` of 60 clusters."""
    frame = _frame((25,) * 60, responds=lambda site: site % 2 == 0)
    frame["score"] = 0.3 + 0.1 * np.tanh(frame.w)
    frame["seen"] = frame["site"] < observed
    frame["y"] = frame["y"].where(frame["seen"])
    design = PointTreatment(
        outcome="y",
        treatment="a",
        adjustment=("w",),
        cluster="site",
        missingness="seen" if observed < 60 else None,
    )
    modifiers = Modifiers(["w"], domains={"w": (-4, 4)})
    contrast = ConditionalContrast(modifiers, model=Linear(["w"]))
    return CausalStudy(frame, design=design).identify(contrast)


def test_curves_and_scores_state_it() -> None:
    conditional = _conditional()
    learners = {
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "random_state": 0,
    }
    score = {"computed_from": ["w"], "score_kind": "external"}
    assessed = _quietly(lambda: conditional.assess_score("score", **score, **learners))
    for estimate in assessed.estimates.values():
        assert estimate.support.reason.count(CLUSTER) == 1
        assert estimate.sampled_clusters == SampledClusters(60)
    assert "cluster_population" in assessed.summary().note_codes
    observing = {**learners, "missingness_learner": LogisticRegression()}
    partly = _quietly(lambda: _conditional(45).assess_score("score", **score, **observing))
    assert set(_numbers(partly).values()) == {45}
    targeting = _quietly(
        lambda: conditional.targeting_curve("score", n_half_samples=200, **score, **learners)
    )
    assert targeting.status_reason.count(CLUSTER.removesuffix(".")) == 1
    curve = _quietly(lambda: conditional.estimate(**learners).effect_curve())
    assert curve.status_reason.count(CLUSTER) == 1
    assert " ".join(curve.summary().as_text().split()).count(CLUSTER) == 1


def test_a_failed_target_check_and_a_late_fit_condition_keep_the_cluster_condition() -> None:
    from cleverly import _support

    # No clustered row declares its targets yet, so any row that does stands in for one.
    row = next(row for row in _support.registered_rows() if row.targets is not None)
    record = _support.Support(
        "supported", f"Row {row.id} covers this configuration. {CLUSTER}", row=row.id
    )
    unmeasured = _support.qualify_target(record, None, "wald")
    assert unmeasured.label == "experimental"
    assert unmeasured.reason.count(CLUSTER) == 1
    late = _support.experimental_for(unmeasured, "The check failed.")
    before = _support.before_target_check(late)
    assert before.label == "experimental"
    assert before.reason == f"The check failed. {CLUSTER}"


def test_a_categorical_vector_counts_the_clusters_of_its_tuples() -> None:
    rng = np.random.default_rng(1)
    site = np.repeat(np.arange(60), 20)
    first = rng.integers(0, 2, site.size)
    # The first 25 sites give nobody the second treatment.
    second = np.where(site < 25, 0, rng.integers(0, 2, site.size))
    frame = pd.DataFrame(
        {"site": site, "w": rng.normal(size=site.size), "a": first, "b": second}
    ).assign(y=(rng.random(site.size) < 0.3 + 0.2 * first).astype(int))
    fit = TMLE(
        estimands=("ate", "ey"),
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        cross_fit=False,
        random_state=0,
        simultaneous=False,
    ).fit(frame, outcome="y", treatment=["a", "b"], covariates=["w"], id="site")
    estimates = fit.single().estimates
    drawn = frame.groupby(["a", "b"])["site"].nunique()
    assert drawn[1, 1] <= 35 < drawn[0, 0]
    for name, group, count in (
        ("ey[(1, 0)]", "arm", drawn[1, 0]),
        ("ey[(1, 1)]", "arm", drawn[1, 1]),
        ("ate[(1, 1) vs (0, 0)]", "smallest_arm", min(drawn[1, 1], drawn[0, 0])),
    ):
        assert estimates[name].sampled_clusters == SampledClusters(int(count), group), name
