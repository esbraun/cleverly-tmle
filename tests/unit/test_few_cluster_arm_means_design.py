"""Design checks of ``few-cluster-arm-means`` (X54 part (k), plan rev 2.4, 4 and 5.2).

The declaration against its published cells, seeds, ladders and gates; the pilot reading,
recomputed from the committed pilot tables once they exist; the primary rule; the floor, the
transfer owners and the sizing on constructed summaries; the bounds witness and the
known-mechanism guard with their mutations; and the law pin: the default latent coefficient
reproduces ``few-cluster-floor-tmle``'s draws, the arm-mean truths match a Monte Carlo of
:math:`10^6` rows, and each arm of an arm-mean law carries the cluster latent, with a mutation
that drops it from the untreated arm.
"""

from __future__ import annotations

import hashlib
import math
import types
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly._inference_status import FEW_CLUSTER_THRESHOLD
from cleverly.exceptions import CapabilityError
from tests.canonical import property_differential as differential
from tests.studies import clustered_unequal_laws as laws
from tests.studies import few_cluster_arm_means as study
from tests.studies import few_cluster_arm_means_ltmle as study_k2
from tests.studies import few_cluster_arm_means_properties as properties
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_floor_pilot as pilot
from tests.studies import few_cluster_floor_stacked as study_j
from tests.studies import few_cluster_floor_tmle as source
from tests.studies.evidence import property_failures
from tests.studies.evidence.registry import registered

# ------------------------------------------------------------------------------ declaration


def test_published_cells_equal_the_declaration():
    declared = properties.declared_cells()
    assert {cell.property for cell in declared} == {floor.FAMILY}
    assert tuple(cell.cell for cell in declared) == study.PUBLISHED_CELLS
    assert study.STUDY.property_cells == {floor.FAMILY: study.PUBLISHED_CELLS}
    groups = properties.PROPERTY_GROUPS[floor.FAMILY]
    assert tuple(cell for group in groups for cell in group) == study.PUBLISHED_CELLS
    for cell in declared:
        fit, estimand, law, clusters, arm = study.parse(cell.cell)
        assert study.cell_name(fit, estimand, law, clusters, arm) == cell.cell
        assert cell.estimand == estimand and cell.n == 10 * clusters
        assert cell.dgp.truth()[estimand] == study.law_truth(law)[estimand]


def test_declared_record():
    record = study.STUDY
    assert record.slug == "few-cluster-arm-means"
    assert record.publication_policy == "reporting" and record.reference is None
    assert record.failure_bound == {"cleverly": floor.PRIMARY_FAILURE_BOUND}
    assert properties.FAILURE_BOUND == property_failures.MAXIMUM_BOUND
    assert (record.seed, record.resampling_seed) == (20265441, 20265442)
    assert study.RED_OWNER == study_k2.RED_OWNER == "X54-estimand-floor"
    others = {study_j.STUDY.slug: study_j.STUDY, study_k2.STUDY.slug: study_k2.STUDY} | {
        r.slug: r for r in registered() if r.slug != record.slug
    }
    for other in others.values():
        assert {other.seed, other.resampling_seed}.isdisjoint({record.seed, record.resampling_seed})


def test_the_study_draws_its_own_streams():
    keys = [(law, j, r) for law in study.ATE_LAWS for j in (6, 10) for r in (0, 1)]
    mine = {study.draw_seed(*key) for key in keys}
    pilots = {study.draw_seed(*key, "pilot") for key in keys}
    others = {source.draw_seed(*key) for key in keys} | {study_j.draw_seed(*key) for key in keys}
    assert len(mine) == len(pilots) == len(keys)
    assert mine.isdisjoint(pilots) and mine.isdisjoint(others)


def test_the_ladders_laws_and_gates():
    assert {
        "tmle_in_sample": (6, 7, 8, 9, 10, 15, 20, 30, 39),
        "tmle_stacked": (4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 39),
        "tmle_fold_evaluated": (8, 9, 10, 15, 20, 30, 39),
        "drtmle_known": (8, 9, 10, 15, 20, 30, 39),
        "ltmle_in_sample": (*range(6, 21), 30, 39),
    } == study.LADDERS
    assert {**dict.fromkeys(study.LADDERS, 10), "ltmle_in_sample": 20} == study.ANCHORS
    assert study.FITS == source.FITS
    assert study.MECHANISM_BOUNDS == {"known": source.G_BOUNDS, "estimated": "auto"}
    for fit in study.FITS:
        family = study.FITS[fit]
        laws_of = study.laws_of(fit)
        if family == "tmle_fold_evaluated":
            assert laws_of == study.EQUAL_LAWS
        elif fit in source.D5_FITS:
            assert laws_of == study.UNEQUAL_LAWS
        else:
            assert laws_of == study.LAWS
        for law in laws_of:
            for estimand in study.estimands_of(fit):
                roles = dict(study.arms(fit, law, 10, estimand))
                contrast = estimand in study.CONTRASTS
                # Arm means are gated on all four laws; a contrast only as the transfer check.
                gated = not contrast or (law in study.ATE_LAWS and fit.endswith("_estimated"))
                assert study.gated(fit, law, estimand) == gated
                assert roles[floor.REFERENCE_ARM] == (floor.POSITIVE if gated else floor.DIAGNOSTIC)
                assert roles["iid_t_control"] == (floor.CONTROL if gated else floor.DIAGNOSTIC)
    assert {study.TRUTH_KEYS[name] for name in study.LTMLE_ESTIMANDS} == {"ey0", "ey1", "ate"}


def test_drtmle_keeps_its_declared_bounds(monkeypatch):
    """The estimated point configurations pass ``"auto"``, the known ones the exact bounds, and
    DR-TMLE nothing, so it keeps ``DRTMLE_G_BOUNDS`` on its reduced regression."""
    seen = {}

    class _Estimate:
        supplies_inference = False

    def fake(fit, frame, clusters, **overrides):
        seen[fit] = overrides
        return dict.fromkeys(study.POINT_ESTIMANDS, _Estimate())

    monkeypatch.setattr(source, "point_result", fake)
    for fit in ("tmle_in_sample_known", "tmle_stacked_estimated", "drtmle_known"):
        study.fit_estimates(fit, pd.DataFrame(), 10)
    assert seen["tmle_in_sample_known"]["g_bounds"] == source.G_BOUNDS
    assert seen["tmle_stacked_estimated"]["g_bounds"] == "auto"
    assert "g_bounds" not in seen["drtmle_known"]
    assert all(value["estimands"] == study.POINT_ESTIMANDS for value in seen.values())


def test_the_differential_reads_a_declared_subset_of_whole_groups():
    # Registered: the bindings are searched on the committed declared subset, by slug.
    assert properties.__name__ not in differential.SYNTHETIC_MODULES
    assert study.STUDY.slug in differential.SUBJECTS
    assert properties.DIFFERENTIAL_BUDGET == 200
    cells = properties.differential_cells()
    for group in properties.PROPERTY_GROUPS[floor.FAMILY]:
        assert len({f"{floor.FAMILY}/{cell}" in cells for cell in group}) == 1, group
    bound = differential.read_bindings()
    assert (bound["subject"] == study.STUDY.slug).any()


# ------------------------------------------------------------------------------------ pilot


def _committed(name: str):
    path = study.STUDY.artifacts / name
    return path if path.exists() else None


@pytest.fixture
def pilot_floors(monkeypatch, tmp_path):
    """The shipped contrast floors as the pilot read them (:data:`study.PILOT_STACKED_FLOOR`),
    and S-a's transfer counterparts as the pilot read them (:data:`PILOT_SOURCE_CELLS`)."""
    monkeypatch.setattr(
        properties,
        "CONTRAST_FLOORS",
        {**properties.CONTRAST_FLOORS, "tmle_stacked": study.PILOT_STACKED_FLOOR},
    )
    (tmp_path / "properties.csv").write_bytes(PILOT_SOURCE_CELLS.read_bytes())
    monkeypatch.setattr(properties, "source", _PilotSource(tmp_path))


#: S-a's ``few_cluster_reference`` rows that S-k's transfer checks read, copied from its
#: pre-X151 record (its ``properties.csv`` sha256 ``f424b7bc``, run at ``a28732b7``), which the
#: pilot's declared forecast read. The X151 F1+F5 regeneration of ``few-cluster-floor-tmle``
#: widened those cells, and four forecast reds then read as defect suspects against them.
PILOT_SOURCE_CELLS = study.STUDY.artifact("pilot-source-cells.csv")
#: The sha256 of :data:`PILOT_SOURCE_CELLS`: the copy is a declaration input, not a result.
PILOT_SOURCE_SHA256 = "82f868bd90d655afe624f36c8a589c2688c5abe04e3ae0e287de36cb9e5bf8cc"


class _PilotSource:
    """``few_cluster_floor_tmle`` with its ``properties.csv`` read from ``directory``."""

    def __init__(self, directory):
        self.STUDY = types.SimpleNamespace(
            slug=source.STUDY.slug, artifact=lambda name: directory / name
        )


def test_the_pilot_source_copy_holds_exactly_the_cells_the_forecast_reads():
    """:data:`PILOT_SOURCE_CELLS` is the pinned copy, and its cells are exactly the
    ``few-cluster-floor-tmle`` transfer counterparts and their positives that
    :func:`properties.transfer_counterparts` reads, so no forecast cell falls back to the
    regenerated record and the copy carries nothing else."""
    assert hashlib.sha256(PILOT_SOURCE_CELLS.read_bytes()).hexdigest() == PILOT_SOURCE_SHA256
    read = set()
    for name in study.PUBLISHED_CELLS:
        fit, estimand, law, clusters, arm = study.parse(name)
        if arm not in (floor.REFERENCE_ARM, "iid_t_control"):
            continue
        if not study.transfer_check(fit, law, estimand):
            continue
        record, committed = properties.committed_name(name)
        if record is not source.STUDY:
            continue
        positive = study.cell_name(fit, estimand, law, clusters, floor.REFERENCE_ARM)
        read |= {committed, properties.committed_name(positive)[1]}
    cells = pd.read_csv(PILOT_SOURCE_CELLS)
    assert set(cells["property"]) == {properties.FAMILY}
    assert cells["cell"].is_unique
    assert set(cells["cell"]) == read


@pytest.mark.usefixtures("pilot_floors")
def test_the_declaration_reads_the_committed_pilot():
    """R per family, the expected and predicted floors, the predicted reds, the shortfalls, the
    hard cell's prediction and the contrast floor it implies, the primary and the budget are
    those the sizing code reads off the committed ``pilot-summary.csv``, and the committed
    ``pilot-sizing.csv`` is that reading."""
    summary = pd.read_csv(
        study.STUDY.artifacts / "pilot-summary.csv", keep_default_na=False, na_values=[""]
    )
    sized = {family: properties.family_sizing(summary, family) for family in study.LADDERS}
    assert {f: int(r["replicates"]) for f, r in sized.items()} == study.PROPERTY_REPLICATES
    assert {f: r["expected_floor"] for f, r in sized.items()} == study.PILOT_EXPECTED_FLOORS
    assert {f: r["predicted_floor"] for f, r in sized.items()} == study.PILOT_PREDICTED_FLOORS
    assert {f for f, r in sized.items() if not r["target_met"]} == study.PILOT_SHORTFALLS
    assert all(sized[f]["replicates"] == floor.R_CAP for f in study.PILOT_SHORTFALLS)
    reds = {cell: reading for result in sized.values() for cell, reading in result["reds"].items()}
    assert reds == study.PILOT_PREDICTED_REDS
    table = pd.read_csv(study.STUDY.artifacts / "pilot-sizing.csv", keep_default_na=False)
    listed = table.loc[table["kind"] == "predicted red"]
    assert dict(zip(listed["cell"], listed["reading"], strict=True)) == reds
    families = table.loc[table["kind"] == "family"].set_index("family")
    for family, result in sized.items():
        assert int(float(families.loc[family, "replicates"])) == result["replicates"]
        assert int(float(families.loc[family, "predicted_floor"])) == result["predicted_floor"]
    hard = properties.hard_cell_prediction(summary, sized[study.HARD_CELL[0]]["replicates"])
    assert pytest.approx(hard) == study.PILOT_HARD_CELL
    implied = properties.contrast_floor(study.HARD_CELL[0], summary)
    assert implied == study.PILOT_LTMLE_CONTRAST_FLOOR
    assert properties.primary_pick(summary) == (study.PRIMARY_ESTIMAND, study.PRIMARY_CLUSTERS)
    assert f"arm_means_{study.PRIMARY_LAW}_j{study.PRIMARY_CLUSTERS}" == study.SCENARIO
    timing = pd.read_csv(study.STUDY.artifacts / "pilot-timing.csv")
    total = timing.loc[timing["fit"] == "total at the sized R", "projected_cpu_hours"]
    assert float(total.iloc[0]) <= pilot.BUDGET_TOLERANCE * study.DECLARED_CPU_HOURS


@pytest.mark.usefixtures("pilot_floors")
def test_every_predicted_red_reads_its_position():
    """A predicted arm-mean red lies below its family's predicted floor; a transfer-check red at
    or above its shipped contrast floor reads chance or a defect suspect (B1), and one below it
    takes a below-floor reading."""
    for name, reading in study.PILOT_PREDICTED_REDS.items():
        fit, estimand, law, clusters, arm = study.parse(name.split("/", 1)[1])
        family = study.FITS[fit]
        if estimand in study.CONTRASTS:
            assert study.transfer_check(fit, law, estimand), name
            shipped = properties.shipped_floor(family)
            above = {study.DEFECT_SUSPECT, floor.CHANCE_READING}
            assert (reading in above) == (clusters >= shipped), name
        elif reading == floor.UNPOWERED_READING:
            assert law in study.ATE_LAWS and arm == "iid_t_control", name
        else:
            assert clusters < study.PILOT_PREDICTED_FLOORS[family], name
            expected = (
                {floor.CONTROL_READING}
                if arm == "iid_t_control"
                else {floor.AVAILABILITY_READING, floor.FINITE_SAMPLE_READING}
            )
            assert reading in expected, name


def test_the_primary_rule():
    """The first candidate whose G1 pass probability at the primary's 3,000 draws (S2) reaches
    0.90, else the ATE."""
    assert study.PRIMARY_REPLICATES == study.STUDY.replicates == 3_000
    assert study.PRIMARY_N == 10 * study.PRIMARY_CLUSTERS == study.STUDY.n
    good, poor = 0.955, 0.915
    replicates = study.PRIMARY_REPLICATES
    assert floor.g1_pass_probability(good, replicates) >= 0.90
    assert floor.g1_pass_probability(poor, replicates) < 0.90
    cases = {
        (good, good, good): ("ey1", 10),
        (poor, good, good): ("ey1", 20),
        (poor, poor, good): ("ey1", 39),
        (poor, poor, poor): ("ate", 10),
    }
    for values, chosen in cases.items():
        coverage = dict(zip(study.PRIMARY_CANDIDATES, values, strict=True))
        assert study.primary_choice(coverage) == chosen


def test_the_known_hard_cell_is_hard_at_the_primary_size():
    """Review F3: S-a's primary read 0.914 there, which G1 passes with probability 0.117 at
    1,000 draws and 0.666 at 4,000. That is S-a's pre-X151 record, which sized S-k. The X151
    F1+F5 regeneration widened the primary's intervals, and it reads 0.932 there, which G1
    passes with probability 0.83 at 1,000 draws."""
    committed = properties.source_hard_cell()
    assert (committed.hits, committed.draws) == (932, 1000)
    assert floor.g1_pass_probability(0.914, 1_000) == pytest.approx(0.117, abs=0.002)
    assert floor.g1_pass_probability(0.914, 4_000) == pytest.approx(0.666, abs=0.002)
    assert floor.g1_pass_probability(0.932, 1_000) == pytest.approx(0.828, abs=0.002)


# ------------------------------------------------------------------ constructed summaries


def _row(cell: str, role: str, *, coverage: float, clause_one: bool, red: bool) -> dict:
    row = {
        "property": floor.FAMILY,
        "cell": cell,
        "role": role,
        "passed": not red,
        "requested_draws": 4000.0,
        "replicates": 4000.0,
        "withheld_draws": 0.0,
        "all_draw_coverage": coverage,
        "coverage_ci_lower": 0.89 if red else coverage - 0.01,
        "standardized_bias": 0.0,
        "bias_equivalent": True,
        "shown_ci_lower": coverage - 0.01,
        "shown_ci_upper": coverage + 0.01,
        "se_ratio": 1.0,
        "shown_se_ratio": 1.0,
        "se_ratio_ci_lower": 0.97,
        "se_ratio_ci_upper": 1.03,
    }
    if role == floor.CONTROL:
        high = 0.55 if clause_one else 0.9
        row.update(
            paired_se_ratio=high - 0.05,
            paired_se_ratio_ci_lower=high - 0.1,
            paired_se_ratio_ci_upper=high,
            paired_positive_se_ratio_ci_upper=1.25 if red and clause_one else 1.03,
        )
    return row


def _summary(
    red: frozenset[str] = frozenset(),
    weak: frozenset[str] = frozenset(),
    coverage: dict[str, float] | None = None,
) -> pd.DataFrame:
    """The gated rows of every cell, passing unless the cell is ``red``; a control in ``weak``
    fails clause 1 alone (its row's ``passed`` is the registered rule). The hard cell reads
    0.92 unless ``coverage`` says otherwise."""
    coverage = {properties.hard_cell_name(): 0.92, **(coverage or {})}
    rows = []
    for fit, law, clusters in study.grid():
        for estimand in study.estimands_of(fit):
            for arm, role in study.arms(fit, law, clusters, estimand):
                if role == floor.DIAGNOSTIC:
                    continue
                name = study.cell_name(fit, estimand, law, clusters, arm)
                rows.append(
                    _row(
                        name,
                        role,
                        coverage=coverage.get(name, 0.95),
                        clause_one=name not in weak,
                        red=name in red or name in weak,
                    )
                )
    return pd.DataFrame(rows)


def _name(fit, estimand, law, clusters, arm=floor.REFERENCE_ARM) -> str:
    return study.cell_name(fit, estimand, law, clusters, arm)


def test_the_floor_starts_at_the_contrast_floor_and_rises_past_the_default():
    summary = _summary()
    found = properties.routes(summary)
    for family, route in found.items():
        assert route.floor == properties.CONTRAST_FLOORS[floor.PACKAGE_FAMILIES[family]], family
        assert route.owners == {}
    red = _name("tmle_in_sample_estimated", "ey0", "unequal_arms", 10)
    route = properties.route(_summary(frozenset({red})), "tmle_in_sample")
    assert (route.floor, route.route) == (15, "raised: 15")
    assert route.owners == {f"{floor.FAMILY}/{red}": (study.RED_OWNER, floor.FINITE_SAMPLE_READING)}
    top = _name("ltmle_in_sample", "ey_regimen[always]", "equal10", 39)
    route = properties.route(_summary(frozenset({top})), "ltmle_in_sample")
    assert route.floor == FEW_CLUSTER_THRESHOLD


def test_clause_one_on_an_ate_law_is_unpowered():
    """An arm-mean control on an ATE law failing only clause 1 passes its cell and reads
    ``control unpowered by law``; on an arm-mean law the same control turns its count red."""
    ate = _name("drtmle_known", "ey0", "equal10", 20, "iid_t_control")
    route = properties.route(_summary(weak=frozenset({ate})), "drtmle_known")
    assert route.floor == 8
    assert route.owners == {f"{floor.FAMILY}/{ate}": (study.RED_OWNER, floor.UNPOWERED_READING)}
    arms = _name("drtmle_known", "ey0", "equal10_arms", 20, "iid_t_control")
    route = properties.route(_summary(weak=frozenset({arms})), "drtmle_known")
    assert route.floor == 30


def test_the_hard_cell_condition_feeds_the_contrast_floor():
    """Plan 5.5: in-sample ``LTMLE`` reads its contrast floor 6 only when the hard cell passes
    and agrees with S-a's committed primary (0.914 over 1,000 draws); otherwise 15."""
    hard = properties.hard_cell_name()
    assert properties.contrast_floor("ltmle_in_sample", _summary()) == 6
    assert properties.route(_summary(), "ltmle_in_sample").floor == 6
    disagrees = _summary(coverage={hard: 0.96})
    assert properties.contrast_floor("ltmle_in_sample", disagrees) == 15
    assert properties.contrast_floor("ltmle_in_sample", _summary(frozenset({hard}))) == 15
    assert properties.contrast_floor("ltmle_in_sample") == 15
    assert properties.contrast_floor("tmle_in_sample", disagrees) == 6


def _counterpart(
    coverage: float,
    ratio: float = math.nan,
    *,
    bias: float = 0.0,
    se_ratio: float = 1.0,
) -> properties.Committed:
    return properties.Committed(
        floor.Counterpart(
            "few-cluster-floor-tmle",
            hits=round(coverage * 6_000),
            draws=6_000,
            ratio=ratio,
            ratio_low=ratio - 0.01,
            ratio_high=ratio + 0.01,
        ),
        standardized_bias=bias,
        draws=6_000,
        se_ratio=se_ratio,
        se_ratio_low=se_ratio - 0.03,
        se_ratio_high=se_ratio + 0.03,
    )


def test_the_transfer_check_owners(monkeypatch):
    """B1: a red transfer-check contrast below its family's shipped floor is held; at or above
    it, a red that agrees with its committed cell is chance at the registered margin and one
    that disagrees is a defect suspect; a contrast that is only reported is never read.
    Mutation: reading every red at or above the floor as a defect suspect loses the agreeing
    reds."""
    shipped = properties.CONTRAST_FLOORS["tmle_stacked"]
    below = _name("tmle_stacked_estimated", "ate", "equal10", 4)
    agrees = _name("tmle_stacked_estimated", "ate", "equal10", shipped)
    differs = _name("tmle_stacked_estimated", "ate", "equal10", 15)
    control = _name("tmle_in_sample_estimated", "ate", "equal10", 8, "iid_t_control")
    reported = _name("tmle_stacked_known", "ate", "equal10", 4)
    summary = _summary(frozenset({below, agrees, differs}), weak=frozenset({control}))
    summary.loc[summary["cell"] == reported, "passed"] = False
    counterparts = {
        agrees: _counterpart(0.95),
        differs: _counterpart(0.99),
        control: _counterpart(0.95, ratio=0.85),
    }
    held = (study.RED_OWNER, floor.CHANCE_READING)
    expected = {
        f"{floor.FAMILY}/{below}": (study.RED_OWNER, floor.FINITE_SAMPLE_READING),
        f"{floor.FAMILY}/{agrees}": held,
        f"{floor.FAMILY}/{differs}": None,
        f"{floor.FAMILY}/{control}": held,
    }
    assert properties.transfer_owners(summary, counterparts) == expected
    # A red with no committed counterpart is never read as chance.
    assert properties.transfer_owners(summary, {})[f"{floor.FAMILY}/{agrees}"] is None
    monkeypatch.setattr(floor, "agrees_with_committed", lambda *args, **kwargs: False)
    mutated = properties.transfer_owners(summary, counterparts)
    assert mutated != expected
    assert mutated[f"{floor.FAMILY}/{agrees}"] is None
    assert mutated[f"{floor.FAMILY}/{control}"] is None


def _transfer_rows(**changes: Any) -> tuple[dict, dict]:
    """A transfer-check positive and control at 6,000 draws, each passing until ``changes``
    (``positive_*`` or ``control_*`` keys) set a column."""
    positive = _row(
        _name("tmle_in_sample_estimated", "ate", "equal10", 8),
        floor.POSITIVE,
        coverage=0.95,
        clause_one=True,
        red=False,
    )
    control = _row(
        _name("tmle_in_sample_estimated", "ate", "equal10", 8, "iid_t_control"),
        floor.CONTROL,
        coverage=0.95,
        clause_one=True,
        red=False,
    )
    for row in (positive, control):
        row.update(requested_draws=6000.0, replicates=6000.0, passed=False)
    for key, value in changes.items():
        role, column = key.split("_", 1)
        (positive if role == "positive" else control)[column] = value
    return positive, control


def test_each_failing_condition_is_compared(monkeypatch):
    """B2: a transfer red is chance only when it agrees with its committed cell on every
    condition it fails: coverage (G1), standardized bias (G2), the paired ratio (clause 1), the
    positive's SE ratio (clause 2); fewer than two shown draws never agrees. Mutation: comparing
    coverage (and the paired ratio) only holds a G2 or clause-2 red whose coverage agrees."""
    held = (study.RED_OWNER, floor.CHANCE_READING)
    positive, _ = _transfer_rows()

    def read(row, committed, *, control=False, pair=None):
        return properties.transfer_reading(
            row, {row["cell"]: committed}, control=control, positive=pair
        )

    # G2 red whose coverage agrees: bias 0.30 against a committed 0.13 differs.
    bias_red, _ = _transfer_rows(positive_bias_equivalent=False, positive_standardized_bias=0.30)
    assert properties.failing_conditions(bias_red, control=False) == ("bias",)
    assert read(bias_red, _counterpart(0.95, bias=0.13)) is None
    assert read(bias_red, _counterpart(0.95, bias=0.27)) == held
    # G1 and G2 red: agreement on coverage alone does not hold it.
    both, _ = _transfer_rows(
        positive_coverage_ci_lower=0.89,
        positive_bias_equivalent=False,
        positive_standardized_bias=0.30,
    )
    assert properties.failing_conditions(both, control=False) == ("coverage", "bias")
    assert read(both, _counterpart(0.95, bias=0.13)) is None
    assert read(both, _counterpart(0.95, bias=0.29)) == held
    assert read(both, _counterpart(0.99, bias=0.29)) is None
    # Clause-2 red: the positive's SE ratio 1.15 against a committed 0.95 differs.
    pair, clause_two = _transfer_rows(
        positive_shown_se_ratio=1.15,
        positive_se_ratio_ci_lower=1.08,
        positive_se_ratio_ci_upper=1.25,
        control_paired_positive_se_ratio_ci_upper=1.25,
    )
    assert properties.failing_conditions(clause_two, control=True) == ("se_ratio",)
    assert read(clause_two, _counterpart(0.95, 0.5, se_ratio=0.95), control=True, pair=pair) is None
    assert read(clause_two, _counterpart(0.95, 0.5, se_ratio=1.12), control=True, pair=pair) == held
    # Clause-1 red: the paired ratio, as B1 compares it.
    _, clause_one = _transfer_rows(control_paired_se_ratio_ci_upper=0.9)
    assert properties.failing_conditions(clause_one, control=True) == ("ratio",)
    assert read(clause_one, _counterpart(0.95, 0.5), control=True, pair=positive) == held
    assert read(clause_one, _counterpart(0.95, 0.85), control=True, pair=positive) is None
    # Fewer than two shown draws never agrees, whatever the committed cell reads.
    _, unshown = _transfer_rows(
        control_paired_se_ratio=math.nan,
        control_paired_se_ratio_ci_lower=math.nan,
        control_paired_se_ratio_ci_upper=math.nan,
    )
    assert properties.failing_conditions(unshown, control=True) == ("shown",)
    assert read(unshown, _counterpart(0.95, math.nan), control=True, pair=positive) is None
    # A red row that fails no gated condition is a broken summary.
    with pytest.raises(ValueError, match="fails no gated condition"):
        read(positive, _counterpart(0.95))
    # Mutation: compare coverage and the paired ratio only, whatever condition failed.
    monkeypatch.setattr(
        properties,
        "failing_conditions",
        lambda row, *, control: ("ratio",) if control else ("coverage",),
    )
    assert read(bias_red, _counterpart(0.95, bias=0.13)) == held
    assert read(clause_two, _counterpart(0.95, 0.5, se_ratio=0.95), control=True, pair=pair) == held


def test_a_primary_red_below_the_arm_mean_floor_is_held():
    """S5: the primary (in-sample TMLE, ``ey1``, J20) red below the registered arm-mean floor is
    consistent with it and held under the study's owner, as S-a's committed primary red is; at
    or above it, and for the contrast at or above its shipped floor, it stays unowned. Mutation:
    reading the arm mean against the contrast floor leaves the held red unowned."""
    estimand = study.PRIMARY_ESTIMAND
    red = pd.DataFrame(
        {
            "implementation": ["cleverly", "cleverly"],
            "scenario": [study.SCENARIO, study.SCENARIO],
            "estimand": [estimand, "ate"],
            "passed": [False, False],
        }
    )
    key = f"cleverly/{study.SCENARIO}/{estimand}"
    contrast = f"cleverly/{study.SCENARIO}/ate"
    assert properties.primary_owners(red, arm_floor=30) == {
        key: (study.RED_OWNER, floor.FINITE_SAMPLE_READING),
        contrast: None,
    }
    assert properties.primary_owners(red, arm_floor=study.PRIMARY_CLUSTERS)[key] is None
    shipped = properties.shipped_floor(study.FITS[study.PRIMARY_FIT])
    assert properties.primary_owners(red, arm_floor=shipped)[key] is None
    summary = pd.read_csv(
        study.STUDY.artifacts / "pilot-summary.csv", keep_default_na=False, na_values=[""]
    )
    assert properties.primary_predictive(summary) == pytest.approx(
        study.PILOT_PRIMARY_PREDICTIVE, abs=1e-9
    )


def test_the_transfer_counterparts_are_the_committed_cells():
    """B1 and S3: an in-sample or fold-evaluated transfer cell is compared with
    ``few-cluster-floor-tmle``'s cell of the same fit, law, count and arm; a stacked one with
    ``few-cluster-floor-stacked``'s, which registers first, and the stacked threshold is the
    floor the package ships when S-k reads it."""
    assert study_j.STUDY.slug == study.REGISTERS_AFTER
    name = _name("tmle_fold_evaluated_estimated", "ate", "equal10", 8, "iid_t_control")
    record, committed = properties.committed_name(name)
    assert (record.slug, committed) == (
        source.STUDY.slug,
        "tmle_fold_evaluated_estimated__equal10__j8__iid_t_control",
    )
    stacked_name = _name("tmle_stacked_d5_estimated", "ate", "unequal_informative", 10)
    assert properties.committed_name(stacked_name) == (
        study_j.STUDY,
        "stacked_d5_estimated__unequal_informative__j10__t_reference",
    )
    found = properties.transfer_counterparts(require_stacked=False)
    table = pd.read_csv(source.STUDY.artifact("properties.csv")).set_index("cell")
    assert found[name].cell.ratio == table.loc[committed, "paired_se_ratio"]
    # The pre-X151 cell the pilot read (PILOT_SOURCE_CELLS); the regeneration reads 0.5301.
    pilot_cells = pd.read_csv(PILOT_SOURCE_CELLS).set_index("cell")
    assert pilot_cells.loc[committed, "paired_se_ratio"] == pytest.approx(0.7894, abs=1e-4)
    assert found[name].cell.ratio == pytest.approx(0.5301, abs=1e-4)
    assert {counterpart.cell.slug for counterpart in found.values()} <= {
        source.STUDY.slug,
        study_j.STUDY.slug,
    }
    if not study_j.STUDY.artifact("properties.csv").exists():
        assert not any(study.FITS[study.parse(cell)[0]] == "tmle_stacked" for cell in found)
        with pytest.raises(RuntimeError, match="must register before"):
            properties.transfer_counterparts()
    assert properties.shipped_floor("tmle_stacked") == properties.CONTRAST_FLOORS["tmle_stacked"]


def test_every_family_is_sized_from_the_default_floor():
    """S1: the M5 product reads every arm-mean count from the default floor up, so a low cell
    at the default raises R even when the expected floor lies above it."""
    low = _name("drtmle_known", "ey1", "equal10_arms", 10)
    summary = _summary(coverage={low: 0.915})
    result = properties.family_sizing(summary, "drtmle_known")
    assert result["expected_floor"] == 15 and result["replicates"] == floor.R_CAP
    assert properties.family_sizing(_summary(), "drtmle_known")["replicates"] == 4_000


def test_the_expected_and_predicted_floors_are_not_capped_at_the_anchor():
    ladder = study.LADDERS["tmle_in_sample"]
    passing = {count: [0.95] for count in ladder}
    assert properties.expected_floor(passing, ladder=ladder, contrast=6) == 6
    low = {**passing, 10: [0.91]}
    assert properties.expected_floor(low, ladder=ladder, contrast=6) == 15
    assert properties.expected_floor({**passing, 39: [0.9]}, ladder=ladder, contrast=6) == 40
    assert properties.predicted_floor({10}, ladder=ladder, contrast=6) == 15
    assert properties.predicted_floor({7, 20}, ladder=ladder, contrast=6) == 30
    assert properties.predicted_floor(set(), ladder=ladder, contrast=8) == 8
    assert properties.predicted_floor({39}, ladder=ladder, contrast=6) == 40


def test_the_pilot_sizing_counts_clause_one_on_the_arm_mean_laws_only():
    """A weak ATE-law control is a predicted ``control unpowered by law`` that moves no floor;
    a low arm-mean positive at 10 predicts a floor of 15 with the below-floor reading."""
    weak = _name("tmle_in_sample_known", "ey0", "equal10", 10, "iid_t_control")
    low = _name("tmle_in_sample_known", "ey1", "equal10_arms", 10)
    summary = _summary(weak=frozenset({weak}), coverage={low: 0.905})
    result = properties.family_sizing(summary, "tmle_in_sample")
    assert result["reds"] == {
        f"{floor.FAMILY}/{weak}": floor.UNPOWERED_READING,
        f"{floor.FAMILY}/{low}": floor.FINITE_SAMPLE_READING,
    }
    assert result["predicted_floor"] == 15 and result["expected_floor"] == 15
    assert properties.family_sizing(_summary(), "tmle_in_sample")["reds"] == {}
    table = properties.pilot_sizing_table(summary)
    assert set(table.loc[table["kind"] == "family", "family"]) == set(study.LADDERS)
    # The low cell is the first primary candidate, so the rule moves to the second.
    assert table.loc[table["kind"] == "primary", "cell"].tolist() == [
        _name(study.PRIMARY_FIT, "ey1", study.PRIMARY_LAW, 20)
    ]


# ----------------------------------------------------------------------------- witnesses


def _witness_frame() -> pd.DataFrame:
    seed = source.draw_seed("unequal_informative", 10, 4650)
    return source.with_noise(source.draw("unequal_informative", 10, seed), seed)


def _se_over_sd(**overrides) -> float:
    """The d5 estimated configuration's ATE SE on the S-j witness draw over the committed SD."""
    table = pd.read_csv(source.STUDY.artifacts / "properties.csv")
    cell = "tmle_stacked_d5_estimated__unequal_informative__j10__t_reference"
    spread = float(table.loc[table["cell"] == cell, "empirical_se"].iloc[0])
    fit = "tmle_stacked_d5_estimated"
    if overrides:
        result = source.point_result(fit, _witness_frame(), 10, **overrides)
        return float(result["ate"].std_error) / spread
    return float(study.fit_estimates(fit, _witness_frame(), 10)["ate"].std_error) / spread


def test_the_declared_bounds_of_an_estimated_mechanism_hold_the_witness() -> None:
    """At the declared ``"auto"`` bounds the near-separated draw reads an SE below 3 SD (2.32)."""
    assert _se_over_sd() < 3.0


@pytest.mark.xfail(
    strict=True,
    reason=(
        "at the exact propensity bounds the near-separated draw reads 1.48 SD, not above 10: the "
        "calibrated variance propensity tames it (905 SD with it off), so the draw no longer "
        "witnesses the bounds. Owned by X151-F5: the rerun of the few-cluster studies (roadmap "
        "fix 6) picks a new witness"
    ),
)
def test_the_exact_bounds_of_an_estimated_mechanism_lose_the_witness(monkeypatch):
    """At the exact bounds the draw reads an SE above 10 SD, and so does a study that declares
    them for an estimated mechanism."""
    assert _se_over_sd(g_bounds=source.G_BOUNDS) > 10.0
    monkeypatch.setitem(study.MECHANISM_BOUNDS, "estimated", source.G_BOUNDS)
    assert _se_over_sd() > 10.0


def _guard_frame() -> pd.DataFrame:
    return study.draw("equal10", 4, study.draw_seed("equal10", 4, 0, "unit"))


def test_a_known_mechanism_keeps_bounds_that_move_no_known_value(monkeypatch):
    """On a draw where ``"auto"`` would move a known propensity, the declared known bounds fit
    and ``"auto"`` is refused; declaring ``"auto"`` for a known mechanism refuses the fit."""
    frame = _guard_frame()
    estimates = study.fit_estimates("tmle_stacked_known", frame, 4)
    assert all(math.isfinite(float(e.psi)) for e in estimates.values())
    with pytest.raises(CapabilityError, match="outside the truncation bounds"):
        source.point_result("tmle_stacked_known", frame, 4, g_bounds="auto")
    monkeypatch.setitem(study.MECHANISM_BOUNDS, "known", "auto")
    with pytest.raises(CapabilityError, match="outside the truncation bounds"):
        study.fit_estimates("tmle_stacked_known", frame, 4)


# ------------------------------------------------------------------------------- law pin


def test_the_default_latent_reproduces_the_registered_draws():
    """The ATE laws read the default coefficient: every draw is S-a's, bit for bit, and S-a's
    committed primary replicate 0 refits to its committed estimates from that draw."""
    for law in study.ATE_LAWS:
        seed = source.draw_seed(law, 10, 3)
        pd.testing.assert_frame_equal(study.draw(law, 10, seed), source.draw(law, 10, seed))
        assert study.law_truth(law)["ate"] == source.law_truth(law)
    explicit = laws.informative_truth(latent=laws.LATENT)
    assert explicit == laws.informative_truth() and laws.LATENT == 0.6
    frame, truth = source.draw_scenario(source.SCENARIO, source.PRIMARY_N, 0)
    rows = pd.DataFrame(source.cleverly_rows(frame, truth, source.SCENARIO, 0))
    committed = pd.read_parquet(source.STUDY.artifact("replicates.parquet"))
    committed = committed.loc[committed["replicate"] == 0].set_index("estimand")
    for row in rows.itertuples():
        assert row.truth == pytest.approx(committed.loc[row.estimand, "truth"], abs=1e-12)
        assert row.estimate == pytest.approx(committed.loc[row.estimand, "estimate"], rel=1e-6)


#: Rows of the Monte Carlo check of the arm-mean truths.
MC_ROWS = 1_000_000
#: The outcome-scale ICC each arm of an arm-mean law must reach (each reads above 0.5; the
#: untreated arm of the ATE laws reads 0.07 and 0.18, the F1 finding).
ARM_ICC_FLOOR = 0.30


def _monte_carlo(law: str, seed: int = 20265443) -> dict[str, tuple[float, float, float]]:
    """Each arm's row-weighted mean of the outcome mean over ``MC_ROWS`` rows, its cluster-robust
    MC standard error, and its outcome-scale ICC (between-cluster variance of the cluster mean
    of the outcome mean over :math:`p(1 - p)`)."""
    parameters = study.law_parameters(law)
    rng = np.random.default_rng(seed)
    if law in study.EQUAL_LAWS:
        sizes = np.full(MC_ROWS // 10, 10)
    else:
        count = int(MC_ROWS / laws.SIZES.mean())
        sizes = rng.integers(int(laws.SIZES.min()), int(laws.SIZES.max()) + 1, size=count)
    cluster = np.repeat(np.arange(sizes.size), sizes)
    w1, w2 = rng.normal(size=cluster.size), rng.normal(size=cluster.size)
    w3 = rng.normal(size=sizes.size)[cluster]
    out = {}
    for name, arm in (("ey0", 0.0), ("ey1", 1.0)):
        mean = laws.informative_mean(w1, w2, w3, arm, sizes[cluster].astype(float), **parameters)
        totals = np.bincount(cluster, mean)
        estimate = totals.sum() / sizes.sum()
        error = math.sqrt((totals - estimate * sizes).var(ddof=1) * sizes.size) / sizes.sum()
        between = np.average((totals / sizes - estimate) ** 2, weights=sizes)
        out[name] = (float(estimate), error, float(between / (estimate * (1.0 - estimate))))
    return out


def test_the_arm_mean_truths_match_a_monte_carlo_and_each_arm_carries_the_latent():
    for law in study.ARM_MEAN_LAWS:
        truth = study.law_truth(law)
        for name, (estimate, error, icc) in _monte_carlo(law).items():
            assert abs(estimate - truth[name]) <= 4.0 * error, (law, name)
            assert icc >= ARM_ICC_FLOOR, (law, name)


def test_dropping_the_latent_from_the_untreated_arm_fails_the_icc_check(monkeypatch):
    original = laws.informative_mean

    def untreated_without_latent(w1, w2, w3, a, size, *, latent=laws.LATENT, **rest):
        return original(w1, w2, w3, a, size, latent=latent * np.asarray(a), **rest)

    monkeypatch.setattr(laws, "informative_mean", untreated_without_latent)
    for law in study.ARM_MEAN_LAWS:
        result = _monte_carlo(law)
        assert result["ey0"][2] < ARM_ICC_FLOOR, law
        assert result["ey1"][2] >= ARM_ICC_FLOOR, law


def test_the_untreated_arm_of_an_ate_law_carries_little_latent():
    """The F1 finding the arm-mean laws answer: on both ATE laws the untreated arm's ICC is
    under the floor each arm of an arm-mean law reaches."""
    for law in study.ATE_LAWS:
        assert _monte_carlo(law)["ey0"][2] < ARM_ICC_FLOOR, law


@pytest.mark.parametrize("law", study.ARM_MEAN_LAWS)
def test_an_arm_mean_law_changes_only_the_latent_coefficient(law):
    base = study.law_parameters(study.ARM_LAW_BASE[law])
    mine = study.law_parameters(law)
    assert {key: value for key, value in mine.items() if key != "latent"} == {
        key: value for key, value in base.items() if key != "latent"
    }
    assert mine["latent"] == study.ARM_LATENT[law] and base["latent"] == laws.LATENT
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = study.draw(law, 6, study.draw_seed(law, 6, 0, "unit"))
    assert frame["cluster"].nunique() == 6
