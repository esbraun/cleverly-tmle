"""Design checks of the few-cluster floor studies (X54 parts (a), (b) and (c)).

Every declared number of ``few-cluster-floor-tmle`` and ``few-cluster-floor-cross-fitted-ltmle``
is recomputed here: the published cells against the declaration, the seed streams, the sizing
figures the declaration quotes, and a deliberate-mutation control for each declared rule (plan
X54 rev 3, section 4.6). Each mutation test computes the declared reading and a broken one on
the same synthetic rows and asserts that they disagree, so a rule that silently drops its
component fails here.
"""

from __future__ import annotations

import dataclasses
import types

import numpy as np
import pandas as pd
import pytest

from cleverly import _inference_status
from cleverly._inference_status import CLUSTER_INTERVAL_FLOORS, FLOOR_FAMILY_NAMES
from cleverly.exceptions import CapabilityError, DataError
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_floor_ltmle as study_b
from tests.studies import few_cluster_floor_ltmle_properties as properties_b
from tests.studies import few_cluster_floor_pilot as pilot
from tests.studies import few_cluster_floor_tmle as study_a
from tests.studies import few_cluster_floor_tmle_properties as properties_a
from tests.studies.evidence import property_failures, red_cells
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.manifest import read_row_columns, row_file_exists
from tests.studies.evidence.registry import registered
from tests.studies.evidence.replication import recording
from tests.studies.few_cluster_floor_pilot import failure_table
from tests.studies.fractional_glm import QuasiBinomialConvergenceError

STUDIES = (
    (study_a, properties_a),
    (study_b, properties_b),
)


# ------------------------------------------------------------------------------ declaration


@pytest.mark.parametrize(("study", "properties"), STUDIES)
def test_published_cells_equal_the_declaration(study, properties):
    declared = properties.declared_cells()
    by_family = {
        family: tuple(cell.cell for cell in declared if cell.property == family)
        for family in (floor.FAMILY, floor.CANDIDATE_FAMILY)
    }
    assert by_family[floor.FAMILY] == study.PUBLISHED_CELLS
    assert by_family[floor.CANDIDATE_FAMILY] == study.CANDIDATE_CELLS
    assert study.STUDY.property_cells == {
        floor.FAMILY: study.PUBLISHED_CELLS,
        floor.CANDIDATE_FAMILY: study.CANDIDATE_CELLS,
        floor.POOLED_FAMILY: study.POOLED_CELLS,
    }
    roles = {(cell.property, cell.cell): cell.role for cell in declared}
    for family in (floor.FAMILY, floor.CANDIDATE_FAMILY):
        groups = properties.PROPERTY_GROUPS[family]
        assert sorted(cell for group in groups for cell in group) == sorted(by_family[family])
        for group in groups:
            kinds = sorted(roles[(family, cell)] for cell in group)
            assert kinds.count("positive") == 1 and kinds.count("control") == 1
    # Each pair is a candidate and (A)'s copy on the same draws, read on the first 2,000.
    for positive, control in properties.PROPERTY_GROUPS[floor.CANDIDATE_FAMILY]:
        assert floor.positive_of(control) == positive
    assert {cell.replicates for cell in declared if cell.property == floor.CANDIDATE_FAMILY} == {
        floor.CANDIDATE_DRAWS
    }
    assert properties.PROPERTY_GROUPS[floor.POOLED_FAMILY] == tuple(
        (name,) for name in study.POOLED_CELLS
    )
    # The part (c) families read the module's rule; the floor family the registered rule in its
    # shown-only form, which the shared registered rule is not (review B2).
    for family in (floor.CANDIDATE_FAMILY, floor.POOLED_FAMILY):
        assert property_failures.rule_for(family, properties) is properties.PROPERTY_RULES[0]
    rule = property_failures.rule_for(floor.FAMILY, properties)
    assert rule is properties.PROPERTY_RULES[1]
    assert property_failures.rule_for(floor.FAMILY, None) not in properties.PROPERTY_RULES
    assert rule.shared == "few_cluster_reference_verdicts"


@pytest.mark.parametrize(("study", "properties"), STUDIES)
def test_declared_record(study, properties):
    """B2: the primary bound is 0.01, the property bound the harness's cap of 0.05."""
    record = study.STUDY
    assert record.publication_policy == "reporting"
    assert record.reference is None
    assert properties.FAILURE_BOUND == 0.05 == property_failures.MAXIMUM_BOUND
    assert record.failure_bound == {"cleverly": 0.01}
    # Each study's seeds are its own.
    for other in registered():
        if other.slug != record.slug:
            assert {other.seed, other.resampling_seed}.isdisjoint(
                {record.seed, record.resampling_seed}
            )


def test_the_red_owner_is_a_roadmap_owner():
    """B3: every declared reading is held by an owner the roadmap's table lists."""
    assert floor.RED_OWNER == "X54-cluster-floor"
    assert floor.RED_OWNER in red_cells.owner_ids()
    roadmap = red_cells.ROADMAP.read_text()
    for reading in floor.READINGS:
        assert f"`{reading}`" in roadmap
    assert floor.NO_DEFECT_DIAGNOSES == {}


@pytest.mark.parametrize(("study", "properties"), STUDIES)
def test_the_differential_reads_a_declared_subset_of_whole_groups(study, properties):
    """B4: both registered studies are differential subjects at a declared size, on whole
    groups, under their slugs."""
    from tests.canonical import property_differential as differential

    assert properties.__name__ not in differential.SYNTHETIC_MODULES
    module = study.STUDY.slug
    assert module in differential.SUBJECTS
    assert properties.DIFFERENTIAL_BUDGET == 200
    cells = properties.differential_cells()
    for family in (floor.FAMILY, floor.CANDIDATE_FAMILY):
        for group in properties.PROPERTY_GROUPS[family]:
            inside = {f"{family}/{cell}" in cells for cell in group}
            assert len(inside) == 1, group
    families = {name.split("/")[0] for name in cells}
    assert families == {floor.FAMILY, floor.CANDIDATE_FAMILY}
    bound = differential.read_bindings()
    clauses = set(bound.loc[bound["subject"] == module, "clause"])
    assert len(clauses) == 6
    # The cap applies to rows, keeping each cell's shape.
    rows = pd.DataFrame(
        {
            "property": floor.FAMILY,
            "cell": sorted(name.split("/")[1] for name in cells if name.startswith(floor.FAMILY))[
                0
            ],
            "replicate": range(300),
            "requested_replicates": 4_000,
        }
    )
    kept = differential.declared_subset(properties, rows)
    assert len(kept) == 200 and set(kept["requested_replicates"]) == {200}


def test_study_families_map_to_the_package_floors():
    """m7, M2: each floor family is a package floor family; d5 is reported, not a family."""
    names = {**study_a.ANCHORS, study_b.FIT: study_b.ANCHOR}
    assert set(floor.PACKAGE_FAMILIES) == set(names)
    assert set(floor.PACKAGE_FAMILIES.values()) == set(FLOOR_FAMILY_NAMES)
    assert set(floor.PACKAGE_FAMILIES.values()) == set(CLUSTER_INTERVAL_FLOORS)
    for family, anchor in names.items():
        # A floor never rises above its anchor; the post-run test pins the shipped values.
        assert CLUSTER_INTERVAL_FLOORS[floor.PACKAGE_FAMILIES[family]] <= anchor
    assert "tmle_stacked_d5" not in study_a.ANCHORS
    assert {study_a.FITS[fit] for fit in study_a.D5_FITS} == {"tmle_stacked"}
    assert not set(study_a.floor_fits("tmle_stacked")) & study_a.D5_FITS
    assert set(study_a.floor_fits(study_a.D5_REPORTED)) == study_a.D5_FITS
    assert study_a.D5_FITS.issubset(study_a.configurations())


def test_the_two_studies_draw_distinct_streams():
    a = {study_a.draw_seed(law, j, r) for law in study_a.SIZE_LAWS for j in (4, 10) for r in (0, 1)}
    pilot = {
        study_a.draw_seed(law, j, r, "pilot")
        for law in study_a.SIZE_LAWS
        for j in (4, 10)
        for r in (0, 1)
    }
    b = {study_b.draw_seed(law, j, r) for law in study_b.SIZE_LAWS for j in (4, 10) for r in (0, 1)}
    assert len(a) == len(pilot) == len(b) == 8
    assert a.isdisjoint(pilot) and a.isdisjoint(b)
    assert len({study_a.SEED, study_a.RESAMPLING_SEED, study_b.SEED, study_b.RESAMPLING_SEED}) == 4


def test_the_ladders_and_part_c_counts():
    assert study_a.POINT_LADDER == (4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 39)
    assert (*range(4, 21), 30, 39) == study_a.LTMLE_LADDER
    assert (*range(4, 21), 30, 39) == study_b.LADDER
    # M4: (C) on a cross-fitted fit only where every one of min(5, J) folds holds 2 clusters.
    assert study_a.jackknife_counts("tmle_stacked_known") == (10, 15, 20, 30, 39)
    assert study_a.jackknife_counts("tmle_in_sample_known") == study_a.POINT_LADDER
    assert study_a.jackknife_counts("ltmle_in_sample") == study_a.LTMLE_LADDER
    assert study_a.jackknife_counts("drtmle_known") == ()
    assert study_a.jackknife_counts("tmle_fold_evaluated_known") == ()
    assert study_b.jackknife_counts() == (*range(10, 21), 30, 39)
    # Each validation fold of a fold-evaluated fit holds at least 2 clusters.
    for clusters in study_a.POINT_LADDER:
        assert clusters // study_a.folds("tmle_fold_evaluated_known", clusters) >= 2
    # B4: every point family but DR-TMLE runs both mechanism configurations.
    for family in ("tmle_in_sample", "tmle_stacked", "tmle_fold_evaluated"):
        assert set(study_a.floor_fits(family)) == {f"{family}_known", f"{family}_estimated"}
    assert study_a.jackknife_counts("tmle_stacked_d5_known") == (10, 15, 20, 30, 39)


def test_wang_construction():
    assert floor.wang_parameters(10, 2) == (10 / 8, 8)
    assert floor.wang_parameters(10, 5) == (2.0, 5)
    assert floor.wang_parameters(5, 5) is None
    assert floor.wang_parameters(4, 2) == (2.0, 2)


# ------------------------------------------------------------------------------- sizing


def test_sizing_reproduces_the_plan_figures():
    # Plan 5.1: G1 at R = 4,000 and 6,000 by withheld-and-lost share.
    expected = {0.0: 1.0, 0.025: 1.0, 0.04: 0.492, 0.05: 0.019}
    for share, probability in expected.items():
        assert floor.g1_pass_probability(0.95 * (1 - share), 4_000) == pytest.approx(
            probability, abs=0.002
        )
    assert floor.g1_pass_probability(0.94 * 0.975, 4_000) == pytest.approx(0.841, abs=0.002)
    assert floor.g1_pass_probability(0.95 * 0.96, 6_000) == pytest.approx(0.717, abs=0.002)
    # Section 5, M5: the family product at 0.925 over 38 and 44 cells.
    assert floor.g1_pass_probability(0.925, 4_000) ** 38 == pytest.approx(0.954, abs=0.002)
    assert floor.g1_pass_probability(0.925, 4_000) ** 44 == pytest.approx(0.948, abs=0.002)
    assert floor.g1_pass_probability(0.925, 6_000) ** 44 == pytest.approx(1.0, abs=0.002)
    # The predictive per-cell G1 figures (Jeffreys posterior of a 400-draw pilot).
    for hits, value in ((370, 0.80), (372, 0.88), (376, 0.98)):
        assert floor.predictive_g1(hits, 400, 4_000) == pytest.approx(value, abs=0.015)
    # Plan 5.7: clause (i) for an equal candidate over 36 and 44 cells.
    for cells, figures in ((36, (0.999, 0.935, 0.578)), (44, (0.999, 0.921, 0.512))):
        for discordance, value in zip((0.04, 0.06, 0.08), figures, strict=True):
            assert floor.admissibility_probability(discordance, cells) == pytest.approx(
                value, abs=0.002
            )


def test_required_replicates_rises_in_steps_to_the_cap():
    calibrated = {
        "coverage": 0.945,
        "standardized_bias": 0.0,
        "ratio": 0.6,
        "ratio_sd": 0.01,
        "se_ratio": 1.0,
        "se_ratio_sd": 0.01,
        "pilot_draws": 400,
    }
    assert floor.required_replicates([calibrated] * 10) == 4_000
    marginal = dict(calibrated, coverage=0.921)
    replicates = floor.required_replicates([marginal] * 40)
    assert replicates % floor.R_STEP == 0 and 4_000 < replicates <= floor.R_CAP


def test_expected_floor():
    coverage = {4: [0.91, 0.93], 5: [0.93, 0.94], 6: [0.95, 0.95], 10: [0.95, 0.95]}
    assert floor.expected_floor(coverage, anchor=10) == 5
    coverage[6] = [0.92, 0.95]
    assert floor.expected_floor(coverage, anchor=10) == 10


# --------------------------------------------------------------------- synthetic rows


def _rows(
    cell: str, covered: list[int], withheld: list[int] | None = None, family: str = floor.FAMILY
) -> pd.DataFrame:
    withheld = withheld or [0] * len(covered)
    return pd.DataFrame(
        {
            "property": family,
            "cell": cell,
            "replicate": np.arange(len(covered)),
            "covered": covered,
            "withheld": withheld,
            "half_width": 1.0,
            "requested_replicates": len(covered),
        }
    )


def _pair(n: int, candidate_only: int, reference_only: int) -> floor.PairedCounts:
    return floor.PairedCounts(n, candidate_only, reference_only)


def _cell(
    candidate,
    clusters,
    pair,
    *,
    hits=1900,
    shown=2000,
    length=1.0,
    high=1.0,
    law="a",
    gain=0.0,
    configuration="fit",
):
    return floor.CandidateCell(
        candidate=candidate,
        configuration=configuration,
        law=law,
        clusters=clusters,
        pair=pair,
        hits=hits,
        shown=shown,
        length=length,
        length_high=high,
        gain_low=gain,
    )


def _cheap(record):
    margins = dataclasses.replace(record.margins, bootstrap_replicates=200)
    return dataclasses.replace(record, margins=margins)


# ------------------------------------------------------------------- B1: decoupled keys

#: Draws of ``equal10`` at 4 clusters on a ``"unit"`` stream that no study reads: replicate 7
#: has a constant treated arm (and an out-of-range in-sample LTMLE estimate), replicate 6 a
#: shown main fit whose jackknife loses a refit.
CONSTANT_ARM, FAILED_REFIT = 7, 6


def _unit_frame(replicate: int) -> pd.DataFrame:
    return study_a.draw("equal10", 4, study_a.draw_seed("equal10", 4, replicate, "unit"))


@pytest.mark.parametrize(
    ("fit", "replicate", "main", "jackknife"),
    [
        ("tmle_in_sample_known", CONSTANT_ARM, "constant_arm_cell", "constant_arm_cell"),
        ("tmle_in_sample_known", FAILED_REFIT, "", "jackknife_refit_plugin"),
        ("ltmle_in_sample", CONSTANT_ARM, "out_of_range", "out_of_range"),
    ],
)
def test_a_withheld_or_failed_candidate_never_costs_the_reference_rows(
    fit, replicate, main, jackknife
):
    """B1: (A) and its control keep the status the main fit reports; (C) reads its own miss."""
    frame = _unit_frame(replicate)
    rows = study_a.fit_rows(fit, "equal10", 4, replicate, frame, budget=8, stream="unit")
    by_cell = {(row["property"], row["cell"]): row for row in rows}
    for arm in (floor.REFERENCE_ARM, "iid_t_control"):
        row = by_cell[(floor.FAMILY, study_a.cell_name(fit, "equal10", 4, arm))]
        assert row["trigger"] == main and row["withheld"] == int(bool(main))
    assert all(row["cell"].rsplit("__", 1)[1] != floor.JACKKNIFE_ARM for row in rows)
    (row,) = study_a.jackknife_rows(fit, "equal10", 4, replicate, frame, budget=8, stream="unit")
    assert row["property"] == floor.CANDIDATE_FAMILY
    assert row["trigger"] == jackknife and row["withheld"] == 1 and row["covered"] == 0
    assert np.isfinite(row["estimate"])
    # The (C) key fills its own cell only, so its loss costs no (A) row.
    key = ("equal10", 4, replicate, fit + study_a.JACKKNIFE_SUFFIX, 8, "unit")
    assert properties_a._cells_of(key) == [
        f"{floor.CANDIDATE_FAMILY}/{study_a.cell_name(fit, 'equal10', 4, floor.JACKKNIFE_ARM)}"
    ]


def test_an_error_in_the_candidate_is_its_own_miss(monkeypatch):
    """B1 mutation: a (C) fit that raises is a withheld row; re-raising would lose the key."""
    frame = _unit_frame(FAILED_REFIT)

    def broken(*args, **kwargs):
        raise RuntimeError("quasibinomial IRLS did not converge")

    monkeypatch.setattr(study_a, "jackknife_estimate", broken)
    (row,) = study_a.jackknife_rows("tmle_in_sample_known", "equal10", 4, FAILED_REFIT, frame)
    assert row["trigger"] == "jackknife_error"
    assert row["jackknife_error"].startswith("RuntimeError: quasibinomial")

    def reraising(fit, frame, clusters, estimate):
        try:
            return study_a.jackknife_estimate(fit, frame, clusters)
        except (CapabilityError, DataError):  # the pre-fix catch
            return floor.refused_jackknife(float(estimate.psi), clusters)

    monkeypatch.setattr(study_a, "candidate_c", reraising)
    with pytest.raises(RuntimeError, match="did not converge"):
        study_a.jackknife_rows("tmle_in_sample_known", "equal10", 4, FAILED_REFIT, frame)


def test_a_main_fit_data_error_is_a_candidate_error_not_a_refusal(monkeypatch):
    """m-c1: when the main fit raises a ``DataError`` the (C) row reads ``jackknife_error``;
    the same error with a main estimate in hand is an R5 refusal (the mutation control)."""
    frame = _unit_frame(FAILED_REFIT)

    def singular(*args, **kwargs):
        raise DataError("the treatment GLM's information matrix is singular")

    monkeypatch.setattr(study_a, "jackknife_estimate", singular)
    (row,) = study_a.jackknife_rows("tmle_in_sample_known", "equal10", 4, FAILED_REFIT, frame)
    assert row["trigger"] == "jackknife_refused"
    monkeypatch.setattr(study_a, "fit_estimate", singular)
    (row,) = study_a.jackknife_rows("tmle_in_sample_known", "equal10", 4, FAILED_REFIT, frame)
    assert row["trigger"] == "jackknife_error" and row["withheld"] == 1
    assert row["jackknife_error"].startswith("DataError: the treatment GLM")


def test_the_package_glm_refit_never_raises_out_of_the_key(monkeypatch):
    """B1: any exception of the package-GLM refit is recorded on (A)'s row."""
    frame = _unit_frame(FAILED_REFIT)
    original = study_a.fit_ltmle_estimate

    def failing(frame, **overrides):
        if isinstance(overrides.get("outcome_learner"), study_a.GLM):
            raise RuntimeError("information matrix is singular")
        return original(frame, **overrides)

    monkeypatch.setattr(study_a, "fit_ltmle_estimate", failing)
    rows = study_a.fit_rows("ltmle_in_sample", "equal10", 4, FAILED_REFIT, frame)
    assert rows[0]["package_glm_raised"] == 1
    assert rows[0]["package_glm_error"] == "RuntimeError: information matrix is singular"


# ------------------------------------------------------------------------ m1, m2, m6


class _Estimate:
    def __init__(self, status: str) -> None:
        self.inference = status
        self.supplies_inference = status in {"influence_curve", "few_cluster_plugin"}


def test_every_withheld_status_has_its_trigger():
    """m1: each status maps exactly; the old substring rule labelled a constant arm "other"."""
    for status, trigger in floor.STATUS_TRIGGERS.items():
        assert floor.trigger_of(_Estimate(status)) == trigger
        assert trigger in floor.TRIGGERS
    assert floor.trigger_of(_Estimate("few_cluster_plugin")) == ""
    assert floor.trigger_of(_Estimate("trimmed_ratio_plugin")) == "other"
    mutated = "constant_cell" in "constant_arm_cell_plugin"
    assert not mutated


def test_sizing_reads_requested_draws():
    """m2: a lost draw is a miss, so hits and the pilot size read the requested draws."""
    positive = {
        "all_draw_coverage": 360 / 400,
        "requested_draws": 400.0,
        "replicates": 380.0,
        "standardized_bias": 0.0,
        "se_ratio": 1.0,
        "se_ratio_ci_lower": 0.9,
        "se_ratio_ci_upper": 1.1,
    }
    control = {
        "paired_se_ratio": 0.6,
        "paired_se_ratio_ci_lower": 0.55,
        "paired_se_ratio_ci_upper": 0.65,
    }
    inputs = floor.sizing_inputs(positive, control)
    assert inputs["hits"] == pytest.approx(360.0) and inputs["pilot_draws"] == 400.0
    mutated = positive["all_draw_coverage"] * positive["replicates"]
    assert mutated == pytest.approx(342.0)


def test_the_jackknife_is_split_by_the_package_glm():
    """m6: (C)'s shown coverage is published apart on draws where the package GLM raised."""
    jackknife = _rows("f__l__j4__cluster_jackknife", [1, 0, 1, 1], family=floor.CANDIDATE_FAMILY)
    reference = _rows("f__l__j4__reference_for_cluster_jackknife", [1, 1, 1, 1])
    reference["package_glm_raised"] = [0, 1, 1, 0]
    split = floor.jackknife_package_split(jackknife, reference)
    assert split == {"shown_coverage_package_raised": 0.5, "shown_coverage_package_ran": 1.0}


# -------------------------------------------------------------------- mutation controls


def test_floor_needs_every_configuration():
    """B4: a count passes only when both mechanism configurations pass."""
    verdicts = {
        ("x_known", "law", 6): True,
        ("x_estimated", "law", 6): False,
        ("x_known", "law", 10): True,
        ("x_estimated", "law", 10): True,
    }
    declared = floor.family_floor(
        floor.count_passes(verdicts, ["x_known", "x_estimated"]), anchor=10
    )
    mutated = floor.family_floor(floor.count_passes(verdicts, ["x_known"]), anchor=10)
    assert declared == 10
    assert mutated == 6
    with pytest.raises(ValueError, match="lacks configurations"):
        floor.count_passes({("x_known", "law", 6): True}, ["x_known", "x_estimated"])


def test_floor_rule():
    passes = {4: False, 5: True, 6: True, 10: True, 15: True}
    assert floor.family_floor(passes, anchor=10) == 5
    # A failing anchor keeps the old floor; a gap keeps the floor above it.
    assert floor.family_floor({4: True, 5: True, 10: False}, anchor=10) == 10
    assert floor.family_floor({4: True, 5: False, 6: True, 10: True}, anchor=10) == 6


def test_g1_counts_withheld_rows_as_misses():
    """G1 reads covered hits over every requested draw; dropping withheld rows inflates it."""
    rows = _rows("c", [1] * 900 + [0] * 100, [0] * 900 + [1] * 60 + [0] * 40)
    rows["requested_replicates"] = 1_000
    rows["trigger"] = np.where(rows["withheld"] == 1, "constant_arm_cell", "")
    rows["std_error"] = 1.0
    rows["estimate"] = 0.0
    rows["failed_refits"] = 0
    summary = pd.DataFrame({"property": [floor.FAMILY], "cell": ["fit__law__j6__t_reference"]})
    for column in floor.READING_COLUMNS:
        summary[column] = np.nan
    rows["cell"] = "fit__law__j6__t_reference"
    floor.floor_readings(summary, rows, study_a.STUDY)
    declared = float(summary.loc[0, "all_draw_coverage"])
    mutated = float(rows.loc[rows["withheld"] == 0, "covered"].mean())
    assert declared == pytest.approx(0.90)
    assert mutated == pytest.approx(900 / 940)
    assert summary.loc[0, "withheld_by_trigger"] == "constant_arm_cell=60"
    assert float(summary.loc[0, "all_draw_ci_lower"]) < floor.G1_FLOOR


def _stub_estimate(replicate: int, clusters: int, **overrides):
    """A deterministic shown estimate: an IC whose IID SE sits well below the cluster SE."""
    rng = np.random.default_rng(replicate)
    record = types.SimpleNamespace(failed_refits=(), jackknife_variance=0.01)
    return types.SimpleNamespace(
        psi=float(rng.normal(0.0, 0.1)),
        plugin_std_error=0.1,
        reference_df=clusters - 2,
        supplies_inference=True,
        inference="influence_curve",
        influence_curve=rng.normal(0.0, 0.5, size=clusters * study_b.CLUSTER_SIZE),
        jackknife=record if "cluster_variance" in overrides else None,
    )


def test_the_pilot_records_every_exception_of_a_key(monkeypatch):
    """The pilot is diagnostic: an unrecordable error (here a bare ``ValueError`` from a study
    module, which stops a declared run) is a lost key with its class and message."""
    sizes, clusters, budget = "equal40", 10, 4

    def estimate(frame, clusters, **overrides):
        if int(frame) == 1 and not overrides:
            raise ValueError("folds 1 and 3 together hold every trainable row of arm 0")
        return _stub_estimate(int(frame), clusters, **overrides)

    monkeypatch.setattr(study_b, "fit_estimate", estimate)
    monkeypatch.setattr(properties_b, "_draw", lambda key: (key[2], {study_b.TARGET: 0.0}))
    every = properties_b.keys
    monkeypatch.setattr(
        properties_b,
        "keys",
        lambda budget, stream: [k for k in every(budget, stream) if k[:2] == (sizes, clusters)],
    )
    with recording("cleverly", witness=properties_b.PROPERTY_WITNESS) as recorded_failures:
        properties_b.generate_property_rows(n_jobs=1, budget=budget, record_every=True)
    table = failure_table(property_failures.frame(recorded_failures))
    assert table[["replicate", "key", "exception"]].values.tolist() == [[1, "main", "ValueError"]]
    assert table["message"].iloc[0].startswith("ValueError: folds 1 and 3")
    # Mutation control: without the pilot's wrapper the same error stops the loop.
    with pytest.raises(ValueError), recording("cleverly", witness=properties_b.PROPERTY_WITNESS):
        properties_b.generate_property_rows(n_jobs=1, budget=budget)


#: The first pilot key whose study GLM raised a plain ``RuntimeError`` and stopped the S-b pilot
#: at ``efb652fa``: the IRLS of a node regression on a target separated once rounded.
STOPPED_PILOT_KEY = ("equal40", 4, 19, study_b.FIT, 400, "pilot")


def test_the_study_glm_continues_on_a_target_separated_once_rounded():
    """The S-b pilot stopped on this key; ``numerical_separation=True`` fits it (the
    ``boundary-node-ltmle`` precedent), and the flag off reproduces the stop."""
    frame, _ = properties_b._draw(STOPPED_PILOT_KEY)
    fitted = study_b.subject(4)
    for learner in (fitted.outcome_learner, fitted.pseudo_learner):
        assert learner.numerical_separation
    settings = study_a.ltmle_settings()
    assert settings["outcome_learner"].numerical_separation
    assert settings["pseudo_learner"].numerical_separation
    assert np.isfinite(study_b.fit_estimate(frame, 4).psi)
    off = floor.ParametricQuasiBinomialGLM(numerical_separation=False)
    with pytest.raises(RuntimeError, match="did not converge") as raised:
        study_b.fit_estimate(frame, 4, outcome_learner=off, pseudo_learner=off)
    assert type(raised.value) is RuntimeError


@pytest.mark.parametrize(
    ("error", "recorded"),
    [
        (QuasiBinomialConvergenceError("quasibinomial IRLS did not converge"), True),
        (RuntimeError("quasibinomial IRLS did not converge"), False),
    ],
)
def test_only_a_recordable_main_fit_error_is_a_lost_key(monkeypatch, error, recorded):
    """A study GLM that still fails raises the recordable error: the pilot records the key
    as lost with its cause in ``pilot-failures.csv``. A plain error stops the run."""
    sizes, clusters, budget = "equal40", 10, 6

    def estimate(frame, clusters, **overrides):
        if int(frame) == 2 and not overrides:
            raise error
        return _stub_estimate(int(frame), clusters, **overrides)

    monkeypatch.setattr(study_b, "fit_estimate", estimate)
    monkeypatch.setattr(properties_b, "_draw", lambda key: (key[2], {study_b.TARGET: 0.0}))
    every = properties_b.keys
    monkeypatch.setattr(
        properties_b,
        "keys",
        lambda budget, stream: [k for k in every(budget, stream) if k[:2] == (sizes, clusters)],
    )
    if not recorded:
        with (
            pytest.raises(RuntimeError),
            recording("cleverly", witness=properties_b.PROPERTY_WITNESS),
        ):
            properties_b.generate_property_rows(n_jobs=1, budget=budget)
        return
    with recording("cleverly", witness=properties_b.PROPERTY_WITNESS) as recorded_failures:
        properties_b.generate_property_rows(n_jobs=1, budget=budget)
    table = failure_table(property_failures.frame(recorded_failures))
    assert table[["law", "clusters", "replicate", "key"]].values.tolist() == [
        [sizes, clusters, 2, "main"]
    ]
    assert table[["class", "exception"]].values.tolist() == [
        ["fitting_failure", "QuasiBinomialConvergenceError"]
    ]
    assert table["message"].iloc[0].startswith("QuasiBinomialConvergenceError: quasibinomial")


def test_lost_draws_are_misses_under_the_accounting(monkeypatch):
    """m5 (plan 4.4): two lost main fits cost (A) and its copies, read as misses by the
    accounting; (C)'s own key keeps its rows, and the S7 fill reads (A)'s lost draws covered."""
    lost = {3, 4}
    sizes, clusters, budget = "equal40", 10, 40

    def estimate(frame, clusters, **overrides):
        replicate = int(frame)
        if replicate in lost and not overrides:
            raise np.linalg.LinAlgError("singular matrix")
        return _stub_estimate(replicate, clusters, **overrides)

    monkeypatch.setattr(study_b, "fit_estimate", estimate)
    monkeypatch.setattr(properties_b, "_draw", lambda key: (key[2], {study_b.TARGET: 0.0}))
    every = properties_b.keys
    monkeypatch.setattr(
        properties_b,
        "keys",
        lambda budget, stream: [k for k in every(budget, stream) if k[:2] == (sizes, clusters)],
    )
    with recording("cleverly", witness=properties_b.PROPERTY_WITNESS) as recorded:
        rows = properties_b.generate_property_rows(n_jobs=1, budget=budget)
    records = property_failures.frame(recorded)
    rows = property_failures.stamp(rows, records)
    record = _cheap(study_b.STUDY)
    summary = properties_b.summarize_properties(rows)
    accounting = property_failures.property_accounting(
        rows, records, summary, record=record, module=properties_b
    )
    # Rows too large to pickle to each worker reach forked workers, with the same accounting.
    monkeypatch.setattr(property_failures, "PARALLEL_ROW_BYTES", 0)
    forked = property_failures.property_accounting(
        rows, records, summary, record=record, module=properties_b, n_jobs=2
    )
    pd.testing.assert_frame_equal(forked, accounting)
    positive = study_b.cell_name(sizes, clusters, floor.REFERENCE_ARM)
    reference = summary.loc[summary["cell"] == positive].iloc[0]
    assert (reference["replicates"], reference["failed_replicates"]) == (budget - 2, 2)
    jackknife = study_b.cell_name(sizes, clusters, floor.JACKKNIFE_ARM)
    assert (rows["cell"] == jackknife).sum() == budget
    legs = accounting.loc[accounting["cell"] == positive].set_index("leg")
    hits = int(rows.loc[rows["cell"] == positive, "covered"].sum())
    worst = clopper_pearson(hits, budget, confidence_level=0.99).low
    assert legs.loc["coverage floor", "worst_case"] == pytest.approx(worst - 0.90, abs=1e-9)
    gain = accounting.loc[
        (accounting["property"] == floor.CANDIDATE_FAMILY)
        & (accounting["leg"] == "candidate coverage gain over the reference")
    ]
    assert len(gain)


# ---------------------------------------------------------------- M1: the candidate family


def _pair_rows(name: str, candidate: list[int], reference: list[int]) -> pd.DataFrame:
    fit, law, count, arm = name.split("__")
    control = "__".join((fit, law, count, floor.reference_for(arm)))
    out = pd.concat(
        [
            _rows(name, candidate, family=floor.CANDIDATE_FAMILY).assign(role="positive"),
            _rows(control, reference, family=floor.CANDIDATE_FAMILY).assign(role="control"),
        ],
        ignore_index=True,
    )
    return out


def _paired_lists(n: int, candidate_only: int, reference_only: int) -> tuple[list[int], list[int]]:
    both = n - 100 - candidate_only - reference_only
    candidate = [1] * both + [1] * candidate_only + [0] * reference_only + [0] * 100
    reference = [1] * both + [0] * candidate_only + [1] * reference_only + [0] * 100
    return candidate, reference


def _candidate_summary(rows: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    cells = rows[["property", "cell", "role"]].drop_duplicates().reset_index(drop=True)
    summary = cells.assign(passed=False, property_passed=None)
    for column in floor.CANDIDATE_COLUMNS:
        summary[column] = np.nan
    groups = [
        (positive, control)
        for positive in cells.loc[cells["role"] == "positive", "cell"]
        for control in [floor.positive_of(positive).replace("__cluster", "__reference_for_cluster")]
    ]
    return summary, groups


def test_clause_i_scores_withheld_candidate_draws_as_misses():
    """A candidate that withholds 6% of draws is not non-inferior; on its shown fits it is."""
    n = 2_000
    candidate = [1] * 1_900 + [0] * 100
    withheld = [0] * n
    for i in range(120):
        withheld[i], candidate[i] = 1, 0
    reference = [1] * 1_900 + [0] * 100
    rows = _pair_rows("f__l__j10__cluster_jackknife", candidate, reference)
    rows.loc[rows["role"] == "positive", "withheld"] = withheld
    summary, groups = _candidate_summary(rows)
    record = _cheap(study_a.STUDY)
    floor.candidate_verdicts(summary, rows, record, groups)
    assert not summary["property_passed"].astype(bool).any()
    shown = rows.loc[rows["withheld"] == 0]
    kept = shown.loc[shown["role"] == "positive", "replicate"]
    mutated = rows.loc[rows["replicate"].isin(kept)]
    summary, groups = _candidate_summary(mutated)
    floor.candidate_verdicts(summary, mutated, record, groups)
    assert summary["property_passed"].astype(bool).all()


def test_the_pooled_clause_catches_a_systematic_loss():
    """A 1.5-point loss in every cell passes clause (i) in each and fails the pooled clause."""
    frames = []
    for count in range(10, 40):
        candidate, reference = _paired_lists(2_000, 10, 40)
        frames.append(_pair_rows(f"cfg__l__j{count}__wang_inflated", candidate, reference))
    rows = pd.concat(frames, ignore_index=True)
    summary, _ = _candidate_summary(rows)
    groups = [
        (f"cfg__l__j{count}__wang_inflated", f"cfg__l__j{count}__reference_for_wang_inflated")
        for count in range(10, 40)
    ]
    record = _cheap(study_a.STUDY)
    floor.candidate_verdicts(summary, rows, record, groups)
    assert summary["property_passed"].astype(bool).all()
    (pooled,) = floor.pooled_rows(summary, rows, record, {("cfg", floor.WANG_ARM): 10})
    assert pooled["pooled_cells"] == 30.0
    assert not pooled["passed"]
    assert pooled["coverage_gain_ci_lower"] < floor.POOLED_MARGIN
    # The pooled start: above every count, the row reads no cell and cannot pass.
    (late,) = floor.pooled_rows(summary, rows, record, {("cfg", floor.WANG_ARM): 40})
    assert late["pooled_cells"] == 0.0 and not late["passed"]


def test_admissibility_reads_both_verdict_clauses():
    """Clause (i) per cell and clause (ii) per configuration; either failing refuses."""
    cells = [
        _cell(floor.WANG_ARM, j, _pair(2_000, 0, 0), configuration=c, gain=-0.02)
        for j in (10, 15)
        for c in ("known", "estimated")
    ]
    pooled = {("known", floor.WANG_ARM): True, ("estimated", floor.WANG_ARM): True}
    assert floor.admissibility(cells, floor.WANG_ARM, start=10, pooled=pooled) == (True, "")
    # m9: the worse configuration decides; the mutation pooling across both would pass.
    worse = {**pooled, ("estimated", floor.WANG_ARM): False}
    ok, reason = floor.admissibility(cells, floor.WANG_ARM, start=10, pooled=worse)
    assert not ok and reason == "clause (ii) fails in estimated"
    local = [*cells[:-1], dataclasses.replace(cells[-1], gain_low=-0.031)]
    ok, reason = floor.admissibility(local, floor.WANG_ARM, start=10, pooled=pooled)
    assert not ok and reason == "clause (i) fails at estimated/a/J15"
    # A cell below the start is not read.
    early = [*cells, _cell(floor.WANG_ARM, 4, _pair(2_000, 0, 0), gain=-0.5)]
    assert floor.admissibility(early, floor.WANG_ARM, start=10, pooled=pooled)[0]


def test_reference_decision_order():
    def family(c_hits: int, c_high: float) -> list[floor.CandidateCell]:
        out = []
        for j in (10, 15, 20, 30):
            out.append(_cell(floor.REFERENCE_ARM, j, _pair(2_000, 0, 0), hits=1_960))
            out.append(_cell(floor.WANG_ARM, j, _pair(2_000, 20, 0), hits=1_980))
            out.append(
                _cell(
                    floor.JACKKNIFE_ARM, j, _pair(2_000, 0, 0), hits=c_hits, length=0.9, high=c_high
                )
            )
        return out

    pooled = {("fit", floor.WANG_ARM): True, ("fit", floor.JACKKNIFE_ARM): True}
    # A is not calibrated (0.98 shown coverage), B over-covers, C is calibrated at every count.
    decision = floor.reference_decision(
        family(1_900, 0.95), floor_a=10, jackknife_start=10, pooled=pooled
    )
    assert decision.winner == floor.JACKKNIFE_ARM
    assert decision.calibrated_counts[floor.JACKKNIFE_ARM] == 4
    # Ties go to A when no candidate leads by 2 counts and none is shorter.
    tied = floor.reference_decision(
        family(1_960, 1.05), floor_a=10, jackknife_start=10, pooled=pooled
    )
    assert tied.winner == floor.REFERENCE_ARM
    # A refused (C) below its start is not admissible there, with the reason recorded.
    late = floor.reference_decision(
        family(1_900, 0.95), floor_a=10, jackknife_start=40, pooled=pooled
    )
    assert late.admissible[floor.JACKKNIFE_ARM] is None
    assert late.reasons[floor.JACKKNIFE_ARM] == "no cluster_jackknife cell at or above 40 clusters"


def test_part_c_reads_one_draw_set():
    """(A) and the candidate are read on the same first 2,000 draws (M3)."""
    reference = _rows("a", [1] * 2_000 + [0] * 2_000)
    candidate = _rows("c", [1] * 2_000)
    declared = floor.paired_counts(candidate, reference, draws=2_000)
    assert declared.difference == 0.0
    # The mutation: (A) on its full 4,000 draws, the candidate on its 2,000.
    mutated = reference["covered"].mean() - candidate["covered"].mean()
    assert mutated == pytest.approx(-0.5)


def test_rows_of_a_withheld_arm_are_misses():
    reading = floor.Reading(0.1, float("nan"), float("nan"), 2, "wang_undefined")
    row = floor.arm_row(
        reading, cell="c", role="diagnostic", replicate=0, n=40, requested=10, truth=0.1, clusters=4
    )
    assert (row["covered"], row["rejected"], row["withheld"]) == (0, 0, 1)
    shown = dataclasses.replace(reading, std_error=0.05, critical=2.0, trigger="")
    row = floor.arm_row(
        shown, cell="c", role="diagnostic", replicate=0, n=40, requested=10, truth=0.1, clusters=4
    )
    assert (row["covered"], row["withheld"], row["half_width"]) == (1, 0, pytest.approx(0.1))


# --------------------------------------------------------------- M3, B3: the declared outcome


def _summary_row(cell: str, passed: bool, **values) -> dict:
    row = {
        "cell": cell,
        "passed": passed,
        "requested_draws": 4_000.0,
        "replicates": 4_000.0,
        "withheld_draws": 0.0,
        "shown_ci_lower": 0.90,
        "shown_ci_upper": 0.93,
        "se_ratio_ci_lower": 0.95,
        "se_ratio_ci_upper": 1.05,
    }
    return {**row, **values}


def _control_row(cell: str, passed: bool, **values) -> dict:
    """A control row whose published clauses give ``passed``: a red one fails clause 1 alone."""
    clauses = {
        "paired_se_ratio_ci_upper": 0.70 if passed else 0.85,
        "paired_positive_se_ratio_ci_upper": 1.10,
    }
    return _summary_row(cell, passed, **{**clauses, **values})


def _family_cells(red: dict[int, str] | None = None, ladder=(4, 5, 6, 10, 15, 20)):
    """Two configurations, one law; ``red`` maps a count to the arm that fails there."""
    red = red or {}
    out = {}
    for configuration in ("x_known", "x_estimated"):
        for count in ladder:
            arm = red.get(count) if configuration == "x_known" else None
            positive = _summary_row(f"{configuration}__l__j{count}__t_reference", arm != "positive")
            control = _control_row(f"{configuration}__l__j{count}__iid_t_control", arm != "control")
            out[(configuration, "l", count)] = (positive, control)
    return out


def test_the_route_reads_a_red_above_the_anchor_as_a_defect_suspect():
    """M3: a red at 15 with a committed counterpart keeps the floor and names the count; it is
    no below-floor red."""
    cells = _family_cells({15: "positive"})
    compared = {"x_known__l__j15__t_reference": floor.Counterpart("committed", 3_800, 4_000)}
    route = floor.declared_route("x", cells, anchor=10, counterparts=compared)
    assert (route.floor, route.route) == (10, "defect suspect: 15")
    assert route.defect_suspects == (f"{floor.FAMILY}/x_known__l__j15__t_reference",)
    mutated = floor.declared_route(
        "x", {key: value for key, value in cells.items() if key[2] <= 10}, anchor=10
    )
    assert mutated.route == floor.LOWERED and mutated.floor == 4


def test_a_red_with_no_committed_counterpart_sends_the_family_to_a_redeclaration():
    """A red at or above the anchor that no committed cell can be compared with (J15, J39, a d5
    cell) is never read as chance, even with a diagnosis: the floor stays at the anchor and the
    route is a redeclaration. The study ladders hold such counts."""
    cells = _family_cells({15: "positive", 4: "positive"})
    name = f"{floor.FAMILY}/x_known__l__j15__t_reference"
    route = floor.declared_route("x", cells, anchor=10, diagnoses={name: "no defect"})
    assert route.route == f"{floor.REDECLARATION}: 15" and route.floor == 10
    assert route.owners[name] is None and route.defect_suspects == (name,)
    # The below-floor red keeps its reading.
    below = f"{floor.FAMILY}/x_known__l__j4__t_reference"
    assert route.owners[below] == (floor.RED_OWNER, floor.FINITE_SAMPLE_READING)
    # The mutation that compares it anyway (a counterpart present) reads a defect suspect.
    agrees = {"x_known__l__j15__t_reference": floor.Counterpart("committed", 3_800, 4_000)}
    compared = floor.declared_route("x", cells, anchor=10, counterparts=agrees)
    assert compared.route == "defect suspect: 15"
    # Which published counts have no counterpart: 15 and 39 for point fits, 39 for LTMLE, and
    # every d5 cell.
    counterparts = floor.anchor_counterparts()
    for fit, law, count in study_a.grid():
        anchor = study_a.ANCHORS[study_a.FITS[fit]]
        if count < anchor:
            continue
        cell = study_a.cell_name(fit, law, count, floor.REFERENCE_ARM)
        expected = fit not in study_a.D5_FITS and count not in (15, 39)
        assert (cell in counterparts) == expected, cell
    for law, count in study_b.grid():
        if count >= study_b.ANCHOR:
            cell = study_b.cell_name(law, count, floor.REFERENCE_ARM)
            assert (cell in counterparts) == (count != 39), cell


def test_the_route_reads_a_red_at_the_anchor_and_its_diagnosis():
    """M3, B3: a red at the anchor is a defect suspect until a diagnosis records no defect and
    the cell agrees with its committed counterpart (two-sample 99% interval holding 0)."""
    cells = _family_cells({10: "positive"})
    cell = "x_known__l__j10__t_reference"
    name = f"{floor.FAMILY}/{cell}"
    positive, control = cells[("x_known", "l", 10)]
    cells[("x_known", "l", 10)] = ({**positive, "all_draw_coverage": 0.905}, control)
    agrees = {cell: floor.Counterpart("committed", hits=3_640, draws=4_000)}  # 0.910
    differs = {cell: floor.Counterpart("committed", hits=3_721, draws=4_000)}  # 0.930
    route = floor.declared_route("x", cells, anchor=10, counterparts=agrees)
    assert route.route == "defect suspect: 10" and route.owners[name] is None
    diagnosis = {name: "no defect"}
    held = floor.declared_route("x", cells, anchor=10, diagnoses=diagnosis, counterparts=agrees)
    assert held.owners[name] == (floor.RED_OWNER, floor.CHANCE_READING)
    for counterparts in (differs, {}):
        changed = floor.declared_route(
            "x", cells, anchor=10, diagnoses=diagnosis, counterparts=counterparts
        )
        assert changed.owners[name] is None and changed.defect_suspects == (name,)
    # The mutation that skips the comparison holds the measured change under the chance reading.
    assert name in diagnosis and not floor.agrees_with_committed(
        cells[("x_known", "l", 10)][0], differs[cell], control=False
    )
    # The mutation that treats the anchor as a lower count reads a below-floor red instead.
    mutated = floor.declared_route("x", cells, anchor=15)
    assert mutated.route == "kept: 10 fails"
    assert mutated.owners[name] == (floor.RED_OWNER, floor.FINITE_SAMPLE_READING)


def test_an_anchor_control_red_compares_its_paired_ratio():
    """B3: a control reads its paired IID/cluster ratio against the committed one. The pilot's
    fold-evaluated J10 control (0.804, 99% interval 0.775 to 0.836) disagrees with the committed
    ``tmle_cv_evaluation`` cell (0.758, 0.749 to 0.767)."""
    # The committed cell as it read when the pilot ran, before the 0.2.12 rerun moved it.
    committed = floor.Counterpart(
        "clustered-few-cluster-tmle", ratio=0.758, ratio_low=0.749, ratio_high=0.767
    )
    pilot_row = {
        "paired_se_ratio": 0.804,
        "paired_se_ratio_ci_lower": 0.775,
        "paired_se_ratio_ci_upper": 0.836,
    }
    assert not floor.agrees_with_committed(pilot_row, committed, control=True)
    close = {
        "paired_se_ratio": 0.762,
        "paired_se_ratio_ci_lower": 0.752,
        "paired_se_ratio_ci_upper": 0.772,
    }
    assert floor.agrees_with_committed(close, committed, control=True)


def test_the_committed_counterparts_are_the_committed_cells():
    """B3: :data:`COMMITTED_CELLS` copies the committed studies' anchor cells, and every floor
    family but d5 has a counterpart at its anchor on every law."""
    for directory, slug in (
        ("ltmle_few_cluster", "clustered-few-cluster-tmle"),
        ("few_cluster_crossfit_ltmle", "few-cluster-cross-fitted-ltmle"),
    ):
        table = pd.read_csv(study_a.STUDY.artifacts.parent / directory / "properties.csv")
        table = table.loc[
            (table["property"] == floor.FAMILY) & table["role"].isin(["positive", "control"])
        ]
        for row in table.itertuples(index=False):
            copy = floor.COMMITTED_CELLS[row.cell]
            assert copy.slug == slug and row.failed_replicates == 0
            if row.role == "positive":
                assert copy.hits / copy.draws == pytest.approx(row.coverage, abs=1e-12)
                assert copy.draws == row.replicates
            else:
                assert (copy.ratio, copy.ratio_low, copy.ratio_high) == pytest.approx(
                    (
                        row.paired_se_ratio,
                        row.paired_se_ratio_ci_lower,
                        row.paired_se_ratio_ci_upper,
                    )
                )
    counterparts = floor.anchor_counterparts()
    for fit, family in study_a.FITS.items():
        if fit in study_a.D5_FITS:
            assert not any(name.startswith(fit) for name in counterparts)
            continue
        anchor = study_a.ANCHORS[family]
        for law in study_a.laws_of(fit):
            for arm in (floor.REFERENCE_ARM, "iid_t_control"):
                assert study_a.cell_name(fit, law, anchor, arm) in counterparts
    for law in study_b.SIZE_LAWS:
        for arm in (floor.REFERENCE_ARM, "iid_t_control"):
            assert study_b.cell_name(law, study_b.ANCHOR, arm) in counterparts


def test_below_floor_readings():
    """B3: availability needs the withheld-and-lost share and a calibrated shown interval."""
    cells = _family_cells({5: "positive", 4: "control"})
    route = floor.declared_route("x", cells, anchor=10)
    assert (route.floor, route.route) == (6, floor.LOWERED)
    assert route.owners[f"{floor.FAMILY}/x_known__l__j4__iid_t_control"] == (
        floor.RED_OWNER,
        floor.CONTROL_READING,
    )
    assert route.owners[f"{floor.FAMILY}/x_known__l__j5__t_reference"] == (
        floor.RED_OWNER,
        floor.FINITE_SAMPLE_READING,
    )
    available = _summary_row(
        "p",
        False,
        withheld_draws=100.0,
        replicates=3_900.0,
        shown_ci_lower=0.94,
        shown_ci_upper=0.96,
    )
    assert floor.red_reading(available) == floor.AVAILABILITY_READING
    # Mutations: a share of 2.5%, or a shown interval that misses 0.95, is finite-sample.
    assert floor.red_reading({**available, "replicates": 4_000.0}) == floor.FINITE_SAMPLE_READING
    shifted = {**available, "shown_ci_upper": 0.94}
    assert floor.red_reading(shifted) == floor.FINITE_SAMPLE_READING


# ------------------------------------------- X54 (j), (k): redeclared routes and arm-mean floors

#: A clause-1 failure alone, a clause-2 failure, and fewer than two shown draws: the control
#: columns of each kind of red (``floor.control_clauses``).
CLAUSE_ONE_ONLY = {"paired_se_ratio_ci_upper": 0.85}
CLAUSE_TWO = {"paired_positive_se_ratio_ci_upper": 1.25}
UNSHOWN = {"paired_se_ratio_ci_upper": float("nan")}


def test_a_redeclaring_study_withdraws_support_for_an_uncompared_red():
    """Review m2: in a redeclaring study (``redeclaration=False``) a red at or above the anchor
    with no committed counterpart reads ``support withdrawn`` with the floor at the anchor, and
    nobody holds it. The mutation that leaves the redeclaration branch on reads a further
    redeclaration."""
    cells = _family_cells({15: "positive", 4: "positive"})
    name = f"{floor.FAMILY}/x_known__l__j15__t_reference"
    route = floor.declared_route("x", cells, anchor=10, counterparts={}, redeclaration=False)
    assert (route.floor, route.route) == (10, f"{floor.SUPPORT_WITHDRAWN}: 15")
    assert route.defect_suspects == (name,)
    mutated = floor.declared_route("x", cells, anchor=10, counterparts={})
    assert mutated.route == f"{floor.REDECLARATION}: 15" != route.route
    # A compared red keeps the defect-suspect route in either mode.
    agrees = {"x_known__l__j15__t_reference": floor.Counterpart("committed", 3_800, 4_000)}
    compared = floor.declared_route("x", cells, anchor=10, counterparts=agrees, redeclaration=False)
    assert compared.route == "defect suspect: 15"
    # With no red at or above the anchor the mode changes nothing.
    below = _family_cells({4: "positive"})
    assert floor.declared_route("x", below, anchor=10, redeclaration=False) == (
        floor.declared_route("x", below, anchor=10)
    )


def _two_law_cells(controls: dict[tuple[str, int], dict], ladder=(4, 5, 6, 10, 15, 20)):
    """One configuration on an ATE law and an arm-mean law; ``controls`` overrides the control
    columns of ``(law, count)``, its ``passed`` read off the registered rule."""
    out = {}
    for law in ("ate_law", "arm_law"):
        for count in ladder:
            stem = f"x_known__{law}__j{count}"
            values = {
                "paired_se_ratio_ci_upper": 0.70,
                "paired_positive_se_ratio_ci_upper": 1.10,
                **controls.get((law, count), {}),
            }
            shown, one, two = floor.control_clauses(values)
            control = _summary_row(f"{stem}__iid_t_control", shown and one and two, **values)
            out[("x_known", law, count)] = (_summary_row(f"{stem}__t_reference", True), control)
    return out


def test_the_declared_route_gates_clause_one_by_law():
    """Review 3 m1: with ``clause_one_laws`` a control's clause 1 gates on those laws only, and
    its clause 2 and the two-shown-draws condition on every law. A clause-1-only red on another
    law passes its cell and reads ``control unpowered by law`` at every count."""
    laws = {"arm_law"}
    cells = _two_law_cells({("ate_law", 5): CLAUSE_ONE_ONLY, ("ate_law", 15): CLAUSE_ONE_ONLY})
    route = floor.declared_route("x", cells, anchor=10, clause_one_laws=laws)
    assert (route.floor, route.route) == (4, floor.LOWERED)
    for count in (5, 15):
        name = f"{floor.FAMILY}/x_known__ate_law__j{count}__iid_t_control"
        assert route.owners[name] == (floor.RED_OWNER, floor.UNPOWERED_READING)
    # The mutation that gates clause 1 on the ATE law too (the registered default).
    gated = floor.declared_route("x", cells, anchor=10)
    assert gated.route == f"{floor.REDECLARATION}: 15" and gated.floor == 10
    # On the arm-mean law clause 1 still gates.
    arm = _two_law_cells({("arm_law", 5): CLAUSE_ONE_ONLY})
    assert floor.declared_route("x", arm, anchor=10, clause_one_laws=laws).floor == 6


@pytest.mark.parametrize("failure", [CLAUSE_TWO, UNSHOWN], ids=["clause 2", "unshown"])
def test_clause_two_and_the_shown_draws_gate_on_every_law(failure, monkeypatch):
    """Review 3 m1: on a law outside ``clause_one_laws`` a clause-2 red, or a control with
    fewer than two shown draws, still turns its count red, in both routing functions."""
    laws = {"arm_law"}
    cells = _two_law_cells({("ate_law", 5): failure})
    name = f"{floor.FAMILY}/x_known__ate_law__j5__iid_t_control"
    route = floor.declared_route("x", cells, anchor=10, clause_one_laws=laws)
    assert route.floor == 6 and route.owners[name] == (floor.RED_OWNER, floor.CONTROL_READING)
    arm_cells = {
        (configuration, law, "ey1", count): pair
        for (configuration, law, count), pair in cells.items()
    }
    settings = {
        "family": "x",
        "anchor": 10,
        "contrast_floor": 4,
        "ladder": (4, 5, 6, 10, 15, 20),
        "owner": "o",
        "prefix": "p",
        "clause_one_laws": laws,
    }
    assert floor.arm_mean_floor(arm_cells, **settings).floor == 6
    if failure is CLAUSE_TWO:
        # The mutation that drops clause 2 passes the count.
        monkeypatch.setattr(floor, "CLAUSE_TWO_CEILING", float("inf"))
        assert floor.declared_route("x", cells, anchor=10, clause_one_laws=laws).floor == 4
        assert floor.arm_mean_floor(arm_cells, **settings).floor == 4


def test_a_control_row_that_contradicts_its_clauses_raises():
    """The recomputed verdict reads the registered rule wherever clause 1 gates: a row whose
    ``passed`` disagrees with its own columns is refused, not silently re-read."""
    control = _summary_row("c", True, **CLAUSE_ONE_ONLY, paired_positive_se_ratio_ci_upper=1.1)
    with pytest.raises(ValueError, match="its clauses read False"):
        floor.control_verdict(control, "l", None)
    assert floor.control_verdict(control | {"passed": False}, "l", None) is False
    assert floor.control_verdict(control | {"passed": False}, "l", {"other"}) is True


def test_a_control_that_failed_its_failure_accounting_reads_red(tmp_path):
    """A cell that lost more fits than its accounting allows fails every role (S-j's d5 J4
    control): with every clause holding, its red row is read red, not refused, and only when the
    committed accounting names it."""
    control = _summary_row(
        "c", False, paired_se_ratio_ci_upper=0.73, paired_positive_se_ratio_ci_upper=1.09
    )
    with pytest.raises(ValueError, match="its clauses read True"):
        floor.control_verdict(control, "l", None)
    assert floor.control_verdict(control, "l", None, lost={"c"}) is False
    assert floor.control_verdict(control | {"passed": True}, "l", None, lost={"other"}) is True
    pd.DataFrame({"cell": ["c", "c", "d"], "gate_passed": [True, False, True]}).to_csv(
        tmp_path / "property-failure-accounting.csv", index=False
    )
    assert floor.accounting_failures(tmp_path) == {"c"}
    assert floor.accounting_failures(tmp_path / "none") == frozenset()


@pytest.mark.parametrize(("study", "properties"), STUDIES)
def test_the_recomputed_control_verdict_is_the_committed_one(study, properties):
    """Every committed control row's verdict, recomputed from its published clauses with clause
    1 on every law and its failure accounting, is the row's ``passed``: the clause split reads
    the registered rule.
    Clause 2's ceiling is the study's SE screen."""
    del properties
    assert floor.CLAUSE_TWO_CEILING == study.STUDY.margins.se_ratio_sanity[1] == 1.20
    path = _committed(study, "properties.csv")
    if path is None:
        return
    summary = pd.read_csv(path, keep_default_na=False, na_values=[""])
    controls = summary.loc[(summary["property"] == floor.FAMILY) & (summary["role"] == "control")]
    assert len(controls) > 0
    lost = floor.accounting_failures(study.STUDY.artifacts)
    verdicts = [
        floor.control_verdict(row, floor.parse(str(row["cell"]))[1], None, lost)
        for _, row in controls.iterrows()
    ]
    assert verdicts == controls["passed"].astype(bool).tolist()


#: The arm-mean ladder of the in-sample families (X54 plan rev 2.4, 5.2).
ARM_LADDER = (6, 7, 8, 9, 10, 15, 20, 30, 39)


def _arm_cells(red: dict[tuple[str, int], str], ladder=ARM_LADDER, controls=None):
    """Two configurations on two laws, both arm means; ``red`` maps ``(estimand, count)`` to the
    arm that fails on the known configuration's arm-mean law, and ``controls`` overrides the
    control columns of ``(law, estimand, count)``."""
    controls = controls or {}
    out = {}
    for configuration in ("x_known", "x_estimated"):
        for law in ("ate_law", "arm_law"):
            for estimand in ("ey0", "ey1"):
                for count in ladder:
                    arm = (
                        red.get((estimand, count))
                        if (configuration, law) == ("x_known", "arm_law")
                        else None
                    )
                    stem = f"{configuration}__{law}__j{count}__{estimand}"
                    values = {
                        "paired_se_ratio_ci_upper": 0.85 if arm == "control" else 0.70,
                        "paired_positive_se_ratio_ci_upper": 1.10,
                        **controls.get((law, estimand, count), {}),
                    }
                    shown, one, two = floor.control_clauses(values)
                    control = _summary_row(
                        f"{stem}__iid_t_control", shown and one and two, **values
                    )
                    positive = _summary_row(f"{stem}__t_reference", arm != "positive")
                    out[(configuration, law, estimand, count)] = (positive, control)
    return out


ARM = {
    "family": "tmle_in_sample",
    "anchor": 10,
    "contrast_floor": 6,
    "ladder": ARM_LADDER,
    "owner": "X54-estimand-floor",
    "prefix": "arm_family",
    "clause_one_laws": ("arm_law",),
}


def _capped(cells, **settings) -> int:
    """The anchor-capped mutation: :func:`floor.family_floor` on the same per-count passes."""
    passes: dict[int, bool] = {}
    for (_, law, _, count), (positive, control) in cells.items():
        ok = bool(positive["passed"]) and floor.control_verdict(
            control, law, settings["clause_one_laws"]
        )
        passes[count] = passes.get(count, True) and ok
    return floor.family_floor(passes, anchor=settings["anchor"])


@pytest.mark.parametrize(
    ("red", "contrast_floor", "expected", "route"),
    [
        ({("ey1", 10): "positive"}, 6, 15, "raised: 15"),
        ({("ey1", 10): "positive", ("ey0", 20): "control"}, 6, 30, "raised: 30"),
        ({("ey1", 39): "positive"}, 6, 40, "raised: 40"),
        ({("ey1", 6): "positive", ("ey0", 7): "control"}, 6, 8, "lowered: 8"),
        ({("ey1", 6): "positive", ("ey0", 7): "control"}, 9, 9, "lowered: 9"),
        ({("ey0", 10): "positive"}, 6, 15, "raised: 15"),
        ({("ey1", 9): "control"}, 6, 10, "kept"),
        ({}, 6, 6, "lowered: 6"),
    ],
)
def test_the_arm_mean_floor_is_not_capped_at_the_anchor(red, contrast_floor, expected, route):
    """Review 3 major 1, review 5 m2: :math:`F_m` is the smallest ladder count, at least the
    contrast floor, from which every count passes for both arm means; a red at or above the
    anchor raises it, and a red at 39 gives 40. A red of one arm mean alone moves it. The
    mutation that restores the anchor cap reads the anchor whenever the floor is raised."""
    cells = _arm_cells(red)
    settings = {**ARM, "contrast_floor": contrast_floor}
    result = floor.arm_mean_floor(cells, **settings)
    assert (result.family, result.floor, result.route) == ("tmle_in_sample", expected, route)
    if expected > ARM["anchor"]:
        assert _capped(cells, **settings) == ARM["anchor"] != result.floor


def test_the_arm_mean_floor_holds_every_red_below_it():
    """Review 4 major 1: with reds at 10 and 20 and :math:`F_m = 30` both rows are owned by the
    study's owner under their readings, named under the study's prefix (review 5 m3). The
    mutation that holds reds only below the anchor leaves the 20 row unowned, which
    :func:`floor.red_owners` refuses."""
    cells = _arm_cells({("ey1", 10): "positive", ("ey0", 20): "control"})
    route = floor.arm_mean_floor(cells, **ARM)
    positive = "arm_family/x_known__arm_law__j10__ey1__t_reference"
    control = "arm_family/x_known__arm_law__j20__ey0__iid_t_control"
    assert route.owners == {
        positive: ("X54-estimand-floor", floor.FINITE_SAMPLE_READING),
        control: ("X54-estimand-floor", floor.CONTROL_READING),
    }
    assert floor.red_owners("s", [route], {}, superseded={}) == route.owners
    below_anchor = dataclasses.replace(
        route,
        owners={
            name: owner if int(name.split("__j")[1].split("__")[0]) < ARM["anchor"] else None
            for name, owner in route.owners.items()
        },
    )
    with pytest.raises(ValueError, match="unowned reds"):
        floor.red_owners("s", [below_anchor], {}, superseded={})


def test_a_clause_one_red_on_an_ate_law_is_unpowered_at_every_count():
    """Review 3 m2, review 5 m1: a control at 30 failing only clause 1 on an ATE law is held as
    ``control unpowered by law`` and moves no floor. The mutation that gates clause 1 there
    raises the floor to 39. Without the unpowered branch the count rule would leave the 30
    row unowned."""
    controls = {("ate_law", "ey0", 30): CLAUSE_ONE_ONLY, ("ate_law", "ey0", 7): CLAUSE_ONE_ONLY}
    cells = _arm_cells({}, controls=controls)
    route = floor.arm_mean_floor(cells, **ARM)
    assert (route.floor, route.route) == (6, "lowered: 6")
    for count in (7, 30):
        name = f"arm_family/x_known__ate_law__j{count}__ey0__iid_t_control"
        assert route.owners[name] == ("X54-estimand-floor", floor.UNPOWERED_READING)
    # The count rule alone would leave the 30 row unowned: it sits above the floor.
    assert route.floor <= 30
    gated = floor.arm_mean_floor(cells, **{**ARM, "clause_one_laws": None})
    assert (gated.floor, gated.route) == (39, "raised: 39")
    assert set(gated.owners.values()) == {("X54-estimand-floor", floor.CONTROL_READING)}


def _kind_settings() -> dict:
    settings = {key: value for key, value in ARM.items() if key != "clause_one_laws"}
    return {**settings, "kind": "regime_mean"}


def test_the_arm_mean_floor_is_the_kind_floor_of_the_arm_mean_kind():
    """X54 (l) 3.2: ``arm_mean_floor`` is ``kind_floor`` with ``kind="arm_mean"``, so the
    committed S-k and S-k2 floors (``test_the_redeclared_runs_reproduce_the_shipped_floors_and_
    owners``) are reproduced through it. Clause 1 is gated per kind: a mapping without the kind
    gates every law, and the arm mean's laws do not reach another kind."""
    controls = {("ate_law", "ey0", 30): CLAUSE_ONE_ONLY}
    cells = _arm_cells({("ey1", 10): "positive"}, controls=controls)
    arm = floor.arm_mean_floor(cells, **ARM)
    by_kind = floor.kind_floor(
        cells,
        **{**_kind_settings(), "kind": "arm_mean"},
        clause_one_laws={"arm_mean": ("arm_law",)},
    )
    assert arm == by_kind
    assert (arm.floor, arm.route) == (15, "raised: 15")
    other = floor.kind_floor(cells, **_kind_settings(), clause_one_laws={"arm_mean": ("arm_law",)})
    assert (other.floor, other.route) == (39, "raised: 39")
    licensed = floor.kind_floor(
        cells, **_kind_settings(), clause_one_laws={"regime_mean": ("arm_law",)}
    )
    assert licensed == by_kind


def test_an_estimate_entry_gates_clause_one_for_that_estimate_only():
    """X54 (l) S-l1, ``pilot-clause-one.csv``: a kind licensed per estimate gates clause 1 for a
    ``(law, estimand)`` entry on that estimate alone. A clause-1-only red of ``ey0`` on the
    licensed law moves no floor when only ``ey1`` is licensed there, and raises it when ``ey0``
    is; a plain law entry still gates every estimate on that law."""
    controls = {("arm_law", "ey0", 30): CLAUSE_ONE_ONLY}
    cells = _arm_cells({}, controls=controls)
    other = floor.kind_floor(
        cells, **_kind_settings(), clause_one_laws={"regime_mean": (("arm_law", "ey1"),)}
    )
    assert (other.floor, other.route) == (6, "lowered: 6")
    name = "arm_family/x_known__arm_law__j30__ey0__iid_t_control"
    assert other.owners[name] == ("X54-estimand-floor", floor.UNPOWERED_READING)
    for entry in (("arm_law", "ey0"), "arm_law"):
        gated = floor.kind_floor(
            cells, **_kind_settings(), clause_one_laws={"regime_mean": (entry,)}
        )
        assert (gated.floor, gated.route) == (39, "raised: 39")


def test_an_undecided_cell_needs_a_red_at_or_above_it():
    """X54 (l) 5.8: a cell without a verdict is no pass and no red. With a red of its key at its own
    or a larger count the floor is the one any verdict of it gives; without one it is refused, as
    are a cell held twice and a blank verdict."""
    settings = _kind_settings()
    red = {("ey1", 10): "positive"}
    whole = _arm_cells(red)
    key = next(k for k in whole if k[2:] == ("ey0", 7))
    same = next(k for k in whole if k[2:] == ("ey0", 10))
    above = next(k for k in whole if k[2:] == ("ey0", 15))

    def read(cells, undecided, **change):
        return floor.kind_floor(cells, **settings | change, undecided=undecided)

    def without(*gone):
        return {k: v for k, v in whole.items() if k not in gone}

    expected = read(whole, ())
    route = read(without(key, same), {key, same})
    assert (route.floor, route.route) == (expected.floor, expected.route)
    assert not any(name.startswith("arm_family/" + whole[key][0]["cell"]) for name in route.owners)
    with pytest.raises(ValueError, match="no red at or above"):
        read(without(above), {above})
    with pytest.raises(ValueError, match="missing"):
        read(without(key), ())
    with pytest.raises(ValueError, match="both decided and undecided"):
        read(whole, {key})
    blank = whole | {above: ({**whole[above][0], "passed": float("nan")}, whole[above][1])}
    with pytest.raises(ValueError, match="no verdict"):
        read(blank, ())
    transfer = {k: v for k, v in settings.items() if k != "anchor"}
    kept = floor.transfer_floor(without(key), shipped=15, **transfer, undecided={key})
    assert (kept.floor, kept.route) == (15, "kept")


@pytest.mark.parametrize(
    ("red", "shipped", "expected", "route"),
    [
        ({}, 10, 10, "kept"),
        ({("ey1", 7): "positive"}, 10, 10, "kept"),
        ({("ey1", 10): "positive"}, 10, 15, "raised: 15"),
        ({("ey0", 39): "control"}, 10, 40, "raised: 40"),
    ],
)
def test_a_transfer_key_never_lowers_its_shipped_floor(red, shipped, expected, route):
    """X54 (l) 5.4: a transfer key reads ``max(shipped, kind_floor)``. With no red it keeps the
    shipped floor where ``kind_floor`` alone would lower it to the contrast floor; a red below
    the shipped floor is held, one at or above it raises it."""
    cells = _arm_cells(red)
    settings = {**_kind_settings(), "kind": "arm_mean"}
    settings.pop("anchor")
    result = floor.transfer_floor(cells, shipped=shipped, **settings)
    assert (result.floor, result.route) == (expected, route)
    assert None not in result.owners.values()
    if not red:
        assert floor.kind_floor(cells, **{**settings, "anchor": shipped}).floor == 6


def test_the_boundary_sizing_matches_the_declared_plan_figures(monkeypatch):
    """X54 (l) 5.0, ``sizing_rev5.txt``: at R = 8,000 the largest S-l1 key (1,800 cells) reaches
    the per-key target over 740 keys, which 6,000 does not. The plan read its boundary SDs, 0.22
    and 0.84, off the arm-mean record of its day. The 0.2.12 rerun of that record reads 0.19 and
    1.08, and the same two decisions."""
    from tests.studies.few_cluster_arm_means import STUDY

    rows = pd.read_csv(STUDY.artifacts / "properties.csv")
    ratio_sd, se_sd = floor.boundary_sds(rows)
    assert (round(ratio_sd, 2), round(se_sd, 2)) == (0.19, 1.08)
    target = floor.key_target(740)
    assert target == pytest.approx(0.99932, abs=1e-5)
    for ratio, se in ((floor.BOUNDARY_RATIO_SD, floor.BOUNDARY_SE_RATIO_SD), (ratio_sd, se_sd)):
        with monkeypatch.context() as patch:
            patch.setattr(floor, "BOUNDARY_RATIO_SD", ratio)
            patch.setattr(floor, "BOUNDARY_SE_RATIO_SD", se)
            assert floor.boundary_pass_probability(floor.STUDY_REPLICATES) ** 1800 >= target
            assert floor.boundary_pass_probability(6_000) ** 1800 < target
    assert floor.worst_case_chance_raises({"a": 1800, "b": 1800}, 8_000) == pytest.approx(
        2 * (1 - floor.boundary_pass_probability(8_000) ** 1800)
    )
    assert (
        floor.boundary_pass_probability(8_000)
        < floor.g1_pass_probability(floor.ADEQUATE_COVERAGE, 8_000) + 1e-15
    )


def test_the_predicted_floor_reads_the_jeffreys_upper_end_at_every_count():
    """X54 (l) 5.0: the smallest ladder count, at least the contrast floor, from which no pilot
    cell's Jeffreys 99% upper end is below 0.90. A 400-draw cell at 0.85 is red, one at 0.88
    is not; a red at the top count gives 40; a red below the contrast floor does not matter."""
    ladder = (6, 8, 10, 15)
    good, low, edge = (380, 400), (340, 400), (352, 400)
    cells = {count: [good, good] for count in ladder}
    assert floor.predicted_floor(cells, ladder=ladder, contrast_floor=6) == 6
    assert floor.predicted_floor({**cells, 8: [good, low]}, ladder=ladder, contrast_floor=6) == 10
    assert floor.predicted_floor({**cells, 8: [edge]}, ladder=ladder, contrast_floor=6) == 6
    assert floor.predicted_floor({**cells, 15: [low]}, ladder=ladder, contrast_floor=6) == 40
    assert floor.predicted_floor({**cells, 6: [low]}, ladder=ladder, contrast_floor=8) == 8
    with pytest.raises(ValueError, match="not the ladder"):
        floor.predicted_floor({6: [good]}, ladder=ladder, contrast_floor=6)


def test_the_follow_share_bound_is_the_largest_per_count_minimum():
    """X54 (l) 1.2 items 2 and 3: per count the smallest per-(regimen, law) 5th percentile, then
    the largest over the ladder. The mutation that pools regimens reads a higher bound."""
    rows = []
    for clusters, low in ((6, 0.20), (10, 0.30)):
        for value in np.linspace(low, low + 0.4, 101):
            rows.append(
                {"clusters": clusters, "regimen": "rule", "law": "a", "follow_share": value}
            )
            rows.append(
                {
                    "clusters": clusters,
                    "regimen": "adverse",
                    "law": "a",
                    "follow_share": value - 0.1,
                }
            )
    pilot = pd.DataFrame(rows)
    bound = floor.follow_share_bound(pilot, ladder=(6, 10))
    assert bound == pytest.approx(0.30 - 0.1 + 0.4 * 0.05)
    pooled = float(pilot[pilot.clusters == 10].follow_share.quantile(0.05))
    assert pooled > bound
    with pytest.raises(ValueError, match="misses the ladder counts"):
        floor.follow_share_bound(pilot, ladder=(6, 8, 10))


def test_the_arm_mean_floor_refuses_an_incomplete_grid():
    """A missing cell must not read as a pass: every arm at every ladder count, and no count off
    the ladder."""
    cells = _arm_cells({})
    missing = {
        key: value for key, value in cells.items() if key != ("x_known", "arm_law", "ey1", 15)
    }
    with pytest.raises(ValueError, match="cells missing"):
        floor.arm_mean_floor(missing, **ARM)
    with pytest.raises(ValueError, match="off the ladder"):
        floor.arm_mean_floor(cells, **{**ARM, "ladder": ARM_LADDER[:-1]})
    with pytest.raises(ValueError, match="contrast floor"):
        floor.arm_mean_floor(cells, **{**ARM, "contrast_floor": 40})


def test_the_estimand_floor_reads_the_arm_mean_map(monkeypatch):
    """X54 (l): ``estimand_floor`` reads an arm mean's floor from its kind's entry in
    ``POINT_ESTIMAND_FLOORS`` or, on the family's measured design,
    ``LONGITUDINAL_ESTIMAND_FLOORS`` (the registered one first), and 40 for every other estimate;
    a point family reads the floors registered before S-l1. A primary red arm mean at 20 is held below an arm-mean floor of 25, and one at 10 is unowned
    at or above a floor of 8. The S-a primary publishes both ``LTMLE`` arm means."""
    target = study_a.LTMLE_TARGET
    key = ("ltmle_in_sample", _inference_status.IN_SAMPLE_LTMLE_DESIGN, "arm_mean_always_never")
    registered_floor = _inference_status.LONGITUDINAL_ESTIMAND_FLOORS[key]
    assert floor.estimand_floor("ltmle_in_sample", "ey_regimen[never]", target) == registered_floor
    assert floor.estimand_floor("ltmle_in_sample", "ey_regimen[once]", target) == 40

    def ship(longitudinal: int, point: int | None = None) -> None:
        monkeypatch.setattr(
            _inference_status,
            "LONGITUDINAL_ESTIMAND_FLOORS",
            types.MappingProxyType(
                {**_inference_status.LONGITUDINAL_ESTIMAND_FLOORS, key: longitudinal}
            ),
        )
        if point is not None:
            monkeypatch.setattr(
                _inference_status,
                "POINT_ESTIMAND_FLOORS",
                types.MappingProxyType(
                    {
                        **_inference_status.POINT_ESTIMAND_FLOORS,
                        ("tmle_in_sample", "arm_mean"): point,
                    }
                ),
            )

    ship(25, 8)
    read = floor.estimand_floor
    cross_fitted = _inference_status.LONGITUDINAL_ESTIMAND_FLOORS[
        ("ltmle_cross_fitted", _inference_status.CROSS_FITTED_LTMLE_DESIGN, "arm_mean_always_never")
    ]
    for arm in floor.LTMLE_ARM_MEANS:
        assert read("ltmle_in_sample", arm, target) == 25
        assert read("ltmle_cross_fitted", arm, target) == cross_fitted
    assert read("ltmle_in_sample", "ey_regimen[once]", target) == 40
    assert read("ltmle_in_sample", target, target) == CLUSTER_INTERVAL_FLOORS["ltmle_in_sample"]
    # A point family reads the floors registered before S-l1, not the live table.
    for arm in ("ey0", "ey1"):
        assert (
            read("tmle_in_sample", arm, "ate")
            == floor.POINT_ARM_MEAN_FLOORS_BEFORE_L["tmle_in_sample"]
        )
        assert read("tmle_stacked", arm, "ate") == 10
    assert read("tmle_in_sample", "ate", "ate") == 6
    assert read("tmle_in_sample", "att", "ate") == 40
    settings = {"family": "ltmle_in_sample", "measured": target}
    held = floor.primary_owners(_red("ey_regimen[never]"), clusters=20, **settings)
    assert held == {"cleverly/s/ey_regimen[never]": (floor.RED_OWNER, floor.FINITE_SAMPLE_READING)}
    ship(8)
    unowned = floor.primary_owners(_red("ey_regimen[never]"), clusters=10, **settings)
    assert unowned == {"cleverly/s/ey_regimen[never]": None}
    path = _committed(study_a, "performance-tests.csv")
    if path is not None:
        assert set(pd.read_csv(path)["estimand"]) >= floor.LTMLE_ARM_MEANS


def _decision(winner: str, jackknife: int | None = 10) -> floor.Decision:
    reasons = {} if jackknife is not None else {floor.JACKKNIFE_ARM: "clause (i) fails at x"}
    return floor.Decision(
        {floor.REFERENCE_ARM: 10, floor.WANG_ARM: 10, floor.JACKKNIFE_ARM: jackknife},
        {},
        winner,
        reasons,
    )


def _routes() -> dict[str, floor.Route]:
    return {
        family: floor.Route(family, 6, floor.LOWERED, {})
        for family in ("tmle_in_sample", "tmle_stacked", "ltmle_in_sample", "ltmle_cross_fitted")
    }


def test_wang_is_adopted_only_when_it_wins_every_family():
    """M3, rule 3: (B) losing one family of four is not adopted anywhere."""
    routes = _routes()
    every = {family: _decision(floor.WANG_ARM) for family in routes}
    assert all(outcome.wang_adopted for outcome in floor.outcomes(routes, every).values())
    one_lost = {**every, "ltmle_cross_fitted": _decision(floor.REFERENCE_ARM)}
    outcomes = floor.outcomes(routes, one_lost)
    assert not any(outcome.wang_adopted for outcome in outcomes.values())
    mutated = any(decision.winner == floor.WANG_ARM for decision in one_lost.values())
    assert mutated


def test_the_jackknife_status_per_family():
    """M3, rules 4 to 6: default with its floor, option, or refused with the measured reason."""
    routes = _routes()
    decisions = {
        "tmle_in_sample": _decision(floor.JACKKNIFE_ARM),
        "tmle_stacked": _decision(floor.REFERENCE_ARM),
        "ltmle_in_sample": _decision(floor.REFERENCE_ARM, jackknife=None),
        "ltmle_cross_fitted": _decision(floor.REFERENCE_ARM),
    }
    outcomes = floor.outcomes(routes, decisions)
    assert (outcomes["tmle_in_sample"].jackknife, outcomes["tmle_in_sample"].floor) == (
        "default",
        10,
    )
    assert outcomes["tmle_stacked"].jackknife == "option"
    assert outcomes["ltmle_in_sample"].jackknife == "refused: clause (i) fails at x"
    assert outcomes["ltmle_in_sample"].floor == 6
    # The mutation that reads the winner alone ships the inadmissible (C) as an option.
    mutated = "option" if decisions["ltmle_in_sample"].winner != floor.JACKKNIFE_ARM else "default"
    assert mutated != outcomes["ltmle_in_sample"].jackknife


def test_candidate_reds_are_held():
    summary = pd.DataFrame(
        {
            "property": [floor.CANDIDATE_FAMILY, floor.POOLED_FAMILY, floor.FAMILY],
            "cell": ["a", "b", "c"],
            "property_passed": [False, False, False],
        }
    )
    assert floor.candidate_owners(summary) == {
        f"{floor.CANDIDATE_FAMILY}/a": (floor.RED_OWNER, floor.CANDIDATE_READING),
        f"{floor.POOLED_FAMILY}/b": (floor.RED_OWNER, floor.CANDIDATE_READING),
    }


# ------------------------------------------------------------ after the pilot and the run


def _committed(study, name: str):
    # A row file may be published in numbered parts (``manifest.row_parts``).
    path = study.STUDY.artifacts / name
    return path if row_file_exists(path) else None


def _pilot_summary(study) -> pd.DataFrame | None:
    path = _committed(study, "pilot-summary.csv")
    return None if path is None else pd.read_csv(path, keep_default_na=False, na_values=[""])


@pytest.mark.parametrize(("study", "properties"), STUDIES)
def test_the_declaration_reads_the_committed_pilot(study, properties):
    """M4: once the pilot is committed, R per family, the predicted reds and their readings, the
    shortfalls and (C)'s shortfalls are those it reads, and the committed ``pilot-sizing.csv`` is
    the sizing code's reading of the committed ``pilot-summary.csv``. Before it, the declaration
    holds the plan's R."""
    summary = _pilot_summary(study)
    replicates = study.PROPERTY_REPLICATES
    replicates = replicates if isinstance(replicates, dict) else {study.FIT: replicates}
    if summary is None:
        assert set(replicates.values()) == {4_000}
        assert not study.PILOT_PREDICTED_REDS and not study.PILOT_SHORTFALLS
        assert not study.JACKKNIFE_SHORTFALLS
        return
    sized = properties.sizing(summary)
    sized = sized if isinstance(sized, dict) else {study.FIT: sized}
    assert set(sized) == set(replicates)
    for family, result in sized.items():
        assert replicates[family] == result.replicates
    # M5: a family short of the target at the cap keeps R = 6,000 and declares the shortfall.
    short = {family for family, result in sized.items() if result.plugin < floor.FAMILY_PASS_TARGET}
    assert short == study.PILOT_SHORTFALLS
    assert all(sized[family].replicates == floor.R_CAP for family in short)
    which = "tmle" if study is study_a else "ltmle"
    recomputed = pilot.sizing_table(which, properties, summary)
    table = pd.read_csv(study.STUDY.artifacts / "pilot-sizing.csv", keep_default_na=False)
    for frame in (recomputed, table):
        reds = frame.loc[frame["kind"] == "predicted red"]
        assert dict(zip(reds["cell"], reds["reading"], strict=True)) == study.PILOT_PREDICTED_REDS
    assert set(study.PILOT_PREDICTED_REDS.values()) <= set(floor.READINGS)
    candidates = pd.read_csv(study.STUDY.artifacts / "pilot-candidates.csv")
    shortfalls = set(candidates.loc[candidates["shortfall"].astype(bool), "family"])
    assert shortfalls == study.JACKKNIFE_SHORTFALLS


def _parts(cell: str) -> tuple[str, int, bool]:
    """A cell's fit, its count and whether it is a control."""
    fit, _, count, arm = cell.split("__")
    return fit, int(count.removeprefix("j")), arm == "iid_t_control"


@pytest.mark.parametrize(("study", "properties"), STUDIES)
def test_every_predicted_red_has_a_reading_and_an_owner(study, properties):
    """Each predicted red is a published property row, keyed as the red-cell ledger keys it
    (``RedKey(slug, "property", "few_cluster_reference/<cell>")``), held by the roadmap owner
    under the reading its position gives: below the anchor a control reads ``control power``
    and a positive the availability or finite-sample reading; at or above the anchor the red is
    the chance reading, held only once a diagnosis is recorded, and none is recorded before the
    run, so such a red is a defect suspect."""
    del properties
    assert floor.RED_OWNER in red_cells.owner_ids()
    assert not floor.NO_DEFECT_DIAGNOSES
    published = {f"{floor.FAMILY}/{cell}" for cell in study.PUBLISHED_CELLS}
    keys = {
        red_cells.RedKey(study.STUDY.slug, "property", name): (floor.RED_OWNER, reading)
        for name, reading in study.PILOT_PREDICTED_REDS.items()
    }
    assert len(keys) == len(study.PILOT_PREDICTED_REDS)
    for key, (_, reading) in keys.items():
        assert key.key in published, key
        fit, count, control = _parts(key.key.split("/", 1)[1])
        anchor = study.ANCHORS[study.FITS[fit]] if study is study_a else study.ANCHOR
        if count >= anchor:
            assert reading == floor.CHANCE_READING, key
        elif control:
            assert reading == floor.CONTROL_READING, key
        else:
            assert reading in (floor.AVAILABILITY_READING, floor.FINITE_SAMPLE_READING), key
    if study is study_a and _pilot_summary(study) is not None:
        # The control that turns red jointly with its positive (clause 2: the positive's
        # shown-only SE-ratio upper end above 1.20) is listed beside it.
        joint = "tmle_stacked_estimated__unequal_informative__j7"
        assert f"{floor.FAMILY}/{joint}__t_reference" in study.PILOT_PREDICTED_REDS
        assert f"{floor.FAMILY}/{joint}__iid_t_control" in study.PILOT_PREDICTED_REDS


def test_the_sizing_reads_the_shown_se_ratio():
    """Clause 2 reads the positive's shown-only SE-ratio interval (``shown_only``), so the sizing
    reads the shown-only point; the shared ``se_ratio`` also reads withheld rows."""
    positive = {
        "requested_draws": 400.0,
        "all_draw_coverage": 0.95,
        "standardized_bias": 0.0,
        "se_ratio": 1.0,
        "shown_se_ratio": 1.18,
        "se_ratio_ci_lower": 1.10,
        "se_ratio_ci_upper": 1.26,
    }
    control = {
        "paired_se_ratio": 0.6,
        "paired_se_ratio_ci_lower": 0.55,
        "paired_se_ratio_ci_upper": 0.65,
    }
    inputs = floor.sizing_inputs(positive, control)
    assert inputs["se_ratio"] == 1.18
    assert pilot.control_power(inputs, 6_000) < pilot.CONTROL_POWER
    # The mutation that reads the shared point passes clause 2 and hides the joint red.
    mutated = {**inputs, "se_ratio": positive["se_ratio"]}
    assert pilot.control_power(mutated, 6_000) > pilot.CONTROL_POWER


def _lost_a() -> frozenset[str]:
    """The cells of S-a whose failure accounting failed (:func:`floor.accounting_failures`)."""
    return floor.accounting_failures(study_a.STUDY.artifacts)


def _routes_a(summary: pd.DataFrame) -> list[floor.Route]:
    """S-a's routes, the reported five-covariate one last, read with its failure accounting."""
    lost = _lost_a()
    return [
        *properties_a.routes(summary, lost).values(),
        properties_a.reported_route(summary, lost),
    ]


def declared_outcome(
    summary_a: pd.DataFrame,
    rows_a: pd.DataFrame,
    summary_b: pd.DataFrame,
    rows_b: pd.DataFrame,
) -> dict[str, floor.Outcome]:
    """The declared outcome of every floor family of S-a and S-b, from their summaries and rows.

    Rule 3 reads both studies' decisions together, so the two are folded at once. It lives here,
    not in :mod:`tests.studies.few_cluster_floor`, so that neither study's runner imports the
    other study.
    """
    routes = {
        **properties_a.routes(summary_a, _lost_a()),
        "ltmle_cross_fitted": properties_b.route(summary_b),
    }
    # A d5 red at or above the anchor has no committed counterpart: it sends tmle_stacked, whose
    # configurations the d5 fits are, to a redeclaration with its floor at the anchor, and
    # few-cluster-floor-stacked redeclares the family (X54 plan rev 2.4, 3.2): the stacked
    # route names that study, whose own post-run test compares the shipped floor.
    reported = properties_a.reported_route(summary_a, _lost_a())
    if reported.route.startswith(floor.REDECLARATION):
        stacked = routes["tmle_stacked"]
        routes["tmle_stacked"] = dataclasses.replace(
            stacked,
            floor=study_a.ANCHORS["tmle_stacked"],
            route=f"{floor.REDECLARED}: {floor.STACKED_REDECLARATION}",
        )
    decisions = {
        **properties_a.decisions(summary_a, rows_a, _lost_a()),
        "ltmle_cross_fitted": properties_b.decision(summary_b, rows_b),
    }
    return floor.outcomes(routes, decisions)


def _after_point_estimands(family: str, kind: str, earlier: int) -> int:
    """A point floor an earlier study registered, as shipped once ``few-cluster-point-estimands``
    (X54 (l) S-l1) measured the key again: the larger of the two readings."""
    from tests.studies import few_cluster_point_estimands as point_estimands

    return max(earlier, point_estimands.registered_floors().get((family, kind), earlier))


@pytest.fixture(scope="module")
def committed_outcomes():
    """The declared outcome of both committed runs (:func:`declared_outcome`), or ``None``
    before they are committed. Read the committed ``properties.csv`` directly. The property
    differential and the failure accounting tie it to the replicate rows."""
    paths = [_committed(study, "property-replicates.parquet") for study in (study_a, study_b)]
    if not all(paths):
        assert not any(paths), "commit both runs together: rule 3 reads them jointly"
        return None
    # Retain every draw for the paired comparisons, with only the columns they read.
    columns = ("property", "cell", "replicate", "withheld", "covered", "half_width")
    rows_a, rows_b = (read_row_columns(path, columns) for path in paths)
    summary_a, summary_b = (
        pd.read_csv(study.STUDY.artifacts / "properties.csv", keep_default_na=False, na_values=[""])
        for study in (study_a, study_b)
    )
    return declared_outcome(summary_a, rows_a, summary_b, rows_b)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "X313-few-cluster-width: the leverage factor read on few clusters widens (A). In the 0.2.12 rerun the "
        "in-sample, fold-evaluated and LTMLE floors read as shipped, but the 5.8 rule still reads "
        "the DR-TMLE floor at the anchor of 10, on IID controls of positives whose SE-ratio upper "
        "end is 1.21 to 1.27 against 1.2, and the stacked (C) as refused against an "
        "(A) that covers above nominal. "
        "test_every_departure_from_the_shipped_floors_is_over_width pins it"
    ),
)
def test_the_committed_runs_reproduce_the_shipped_floors(committed_outcomes):
    """M1: once both runs are committed, the floors, the decisions and the outcome read off
    their committed summaries and rows are the shipped ``CLUSTER_INTERVAL_FLOORS`` and (C)
    status."""
    outcomes = committed_outcomes
    if outcomes is None:
        return
    for family, outcome in outcomes.items():
        # A redeclared family's shipped floor is its redeclaring study's outcome.
        if not outcome.route.startswith(floor.REDECLARED):
            assert CLUSTER_INTERVAL_FLOORS[outcome.family] == _after_point_estimands(
                outcome.family, "ate", outcome.floor
            )
        assert shipped_status(family, outcome.jackknife) == floor.SHIPPED_JACKKNIFE.get(
            family, "not compared"
        )
    # P2: the stacked deferral ended with few-cluster-floor-stacked's registration, so no
    # departure is named; P3: stacked's part (c) result stands.
    assert floor.JACKKNIFE_DEPARTURES == {}
    assert outcomes["tmle_stacked"].jackknife == "option"
    assert outcomes["tmle_stacked"].route == (f"{floor.REDECLARED}: {floor.STACKED_REDECLARATION}")
    assert [o.family for o in outcomes.values() if o.route.startswith(floor.REDECLARED)] == [
        "tmle_stacked"
    ]
    assert not any(outcome.wang_adopted for outcome in outcomes.values())


#: The floor families whose declared outcome departs from what ships in the 0.2.12 rerun, and in
#: what (X313-few-cluster-width, module docstring of the pin below).
OVER_WIDTH_DEPARTURES = {
    "drtmle_known": "floor",
    "tmle_stacked": "jackknife",
}


def _refused_cells(reason: str) -> set[str]:
    """The candidate and pooled rows a (C) refusal names (:func:`floor.admissibility`)."""
    out = set()
    for clause in reason.removeprefix("refused: ").split("; "):
        if clause.startswith("clause (i) fails at "):
            for item in clause.removeprefix("clause (i) fails at ").split(", "):
                configuration, law, count = item.split("/")
                out.add(
                    f"{floor.CANDIDATE_FAMILY}/{configuration}__{law}__j{count[1:]}__"
                    f"{floor.JACKKNIFE_ARM}"
                )
        elif clause.startswith("clause (ii) fails in "):
            for configuration in clause.removeprefix("clause (ii) fails in ").split(", "):
                out.add(
                    f"{floor.POOLED_FAMILY}/{floor.pooled_name(configuration, floor.JACKKNIFE_ARM)}"
                )
        else:
            raise ValueError(f"unread refusal clause: {clause}")
    return out


def test_every_departure_from_the_shipped_floors_is_over_width(committed_outcomes):
    """The pin of the strict xfail above (X313-few-cluster-width).

    The leverage factor widens (A) at few clusters. Its IID controls then fail clause 2 on positives
    whose SE-ratio interval lies wholly above 1, and (C) falls short of an (A) that covers above
    nominal. Read by the 5.8 rule, the DR-TMLE floor rises to the anchor and stacked (C) reads refused
    (:data:`OVER_WIDTH_DEPARTURES`, pinned so the over-width cannot spread silently). Every
    ``few_cluster_reference`` red of S-a at or above its family's shipped floor is
    :func:`over_width` (:func:`over_width_owners`), and so is every row a departing (C) refusal
    names. Read with the over-wide controls passing, every floor family's route lowers to at
    most its shipped floor, so the widening alone moves the floors. Mutations: a positive red, a
    control whose positive's SE-ratio interval reaches 1 (which :func:`over_width_owners` then
    refuses), a candidate whose copy of (A) does not cover above nominal, and a pooled row whose
    candidate under-covers, far below nominal or a little beside a near-nominal (A), are not
    over-width; a committed positive turned red makes
    :func:`over_width_owners` refuse the routes' reds.
    """
    outcomes = committed_outcomes
    if outcomes is None:
        return
    departures = {}
    for family, outcome in outcomes.items():
        shipped = CLUSTER_INTERVAL_FLOORS[outcome.family]
        declared = _after_point_estimands(outcome.family, "ate", outcome.floor)
        if not outcome.route.startswith(floor.REDECLARED) and declared != shipped:
            assert declared > shipped, family
            departures[family] = "floor"
        if shipped_status(family, outcome.jackknife) != floor.SHIPPED_JACKKNIFE.get(
            family, "not compared"
        ):
            assert family not in departures, family
            departures[family] = "jackknife"
    assert departures == OVER_WIDTH_DEPARTURES
    # What the xfail no longer reaches: (B) is adopted nowhere, stacked alone is redeclared and
    # by few-cluster-floor-stacked, and no (C) departure is named.
    assert not any(outcome.wang_adopted for outcome in outcomes.values())
    assert outcomes["tmle_stacked"].route == f"{floor.REDECLARED}: {floor.STACKED_REDECLARATION}"
    assert [o.family for o in outcomes.values() if o.route.startswith(floor.REDECLARED)] == [
        "tmle_stacked"
    ]
    assert floor.JACKKNIFE_DEPARTURES == {}

    summary = _summary_of(study_a)
    routes = _routes_a(summary)
    names = {name for route in routes for name in route.owners} | set(
        floor.candidate_owners(summary)
    )
    held = over_width_owners(summary, names)
    held_families = {study_a.FITS[name.split("/", 1)[1].split("__")[0]] for name in held}
    assert set(departures) <= held_families
    rows = summary.set_index(["property", "cell"]).sort_index()
    for family, how in departures.items():
        if how == "jackknife":
            refused = _refused_cells(outcomes[family].jackknife)
            assert refused, family
            assert all(over_width(name, rows) for name in refused), family

    neutral = summary.copy()
    controls = neutral["property"].eq(floor.FAMILY) & neutral["cell"].isin(
        {name.split("/", 1)[1] for name in held if name.startswith(f"{floor.FAMILY}/")}
    )
    assert controls.any()
    neutral.loc[controls, "paired_positive_se_ratio_ci_upper"] = floor.CLAUSE_TWO_CEILING
    neutral.loc[controls, "passed"] = True
    for family, route in properties_a.routes(neutral, _lost_a()).items():
        assert route.route == floor.LOWERED, family
        assert route.floor <= CLUSTER_INTERVAL_FLOORS[floor.PACKAGE_FAMILIES[family]], family

    control = min(name for name in held if name.endswith("__iid_t_control"))
    positive = control.replace("__iid_t_control", f"__{floor.REFERENCE_ARM}")
    assert not over_width(positive, rows)
    reached = rows.copy()
    reached.loc[tuple(positive.split("/", 1)), "se_ratio_ci_lower"] = 0.99
    assert not over_width(control, reached)
    with pytest.raises(ValueError, match="not over-width"):
        over_width_owners(reached.reset_index(), names)
    # The stacked refusal rests on pooled rows alone, so the red pair is the in-sample family's.
    candidate = min(
        name
        for name in _refused_cells(outcomes["tmle_in_sample"].jackknife)
        if name.startswith(f"{floor.CANDIDATE_FAMILY}/")
    )
    assert over_width(candidate, rows)
    copy = candidate.replace(
        f"__{floor.JACKKNIFE_ARM}", f"__{floor.reference_for(floor.JACKKNIFE_ARM)}"
    )
    nominal = rows.copy()
    nominal.loc[tuple(copy.split("/", 1)), "coverage_ci_lower"] = NOMINAL
    assert not over_width(candidate, nominal)

    # A pooled row whose candidate under-covers is not over-width, however (A)'s copies cover.
    pooled = min(
        name
        for family, outcome in outcomes.items()
        if departures.get(family) == "jackknife"
        for name in _refused_cells(outcome.jackknife)
        if name.startswith(f"{floor.POOLED_FAMILY}/")
    )
    configuration, arm = pooled.split("/", 1)[1].split("__")
    start = float(rows.loc[tuple(pooled.split("/", 1)), "pooled_start"])
    under = rows.copy()
    for other in rows.loc[floor.CANDIDATE_FAMILY].index:
        if (
            other.startswith(f"{configuration}__")
            and other.endswith(f"__{arm}")
            and floor.parse(other)[2] >= start
        ):
            under.loc[(floor.CANDIDATE_FAMILY, other), ["coverage", "coverage_ci_upper"]] = 0.70
    assert over_width(pooled, rows)
    assert not over_width(pooled, under)
    # Nor is one whose (A) copies sit near nominal while the candidate under-covers a little in
    # every pair, each pair inside the per-pair bounds.
    near = rows.copy()
    copy_arm = floor.reference_for(arm)
    for other in rows.loc[floor.CANDIDATE_FAMILY].index:
        if other.startswith(f"{configuration}__") and floor.parse(other)[2] >= start:
            columns = ["coverage", "all_draw_coverage", "coverage_ci_lower", "coverage_ci_upper"]
            if other.endswith(f"__{copy_arm}"):
                near.loc[(floor.CANDIDATE_FAMILY, other), columns] = [0.952, 0.952, 0.939, 0.963]
            elif other.endswith(f"__{arm}"):
                near.loc[(floor.CANDIDATE_FAMILY, other), [*columns, "coverage_gain_ci_lower"]] = [
                    0.935,
                    0.935,
                    0.920,
                    0.9465,
                    -0.029,
                ]
    assert not over_width(pooled, near)

    # A committed positive at or above its shipped floor turned red is not over-width, and the
    # owner map read through the routes then refuses it.
    red = summary.copy()
    red.loc[
        red["property"].eq(floor.FAMILY) & red["cell"].eq(positive.split("/", 1)[1]), "passed"
    ] = False
    red_routes = _routes_a(red)
    red_names = {name for route in red_routes for name in route.owners} | set(
        floor.candidate_owners(red)
    )
    assert positive in red_names
    with pytest.raises(ValueError, match="not over-width"):
        over_width_owners(red, red_names)


def shipped_status(family: str, declared: str) -> str:
    """The (C) status the package ships: the declared one, or a named departure's."""
    status = declared.split(":")[0]
    departure = floor.JACKKNIFE_DEPARTURES.get(family)
    if departure is not None and departure[0] == status:
        return departure[1]
    return status


def test_a_departure_is_the_only_way_a_shipped_status_differs(monkeypatch):
    """P2 mutation: a named departure ships its own status, and only for its declared one."""
    assert shipped_status("tmle_stacked", "option") == "option"
    assert shipped_status("ltmle_in_sample", "option") == "option"
    assert shipped_status("tmle_in_sample", "refused: clause (i) fails") == "refused"
    monkeypatch.setattr(
        floor, "JACKKNIFE_DEPARTURES", {"tmle_stacked": ("option", "deferred", "why")}
    )
    assert shipped_status("tmle_stacked", "option") == "deferred"
    assert shipped_status("tmle_stacked", "refused: x") == "refused"


def test_every_committed_red_has_an_owner_and_the_ledger_claims_it():
    """P1: every red of the committed summaries is held, the one unowned red under the
    superseded reading (X54 plan rev 2.4, 5.5), and ``red_cells.CLAIMS`` lists exactly that
    map."""
    summaries = {
        study.STUDY.slug: pd.read_csv(
            study.STUDY.artifacts / "properties.csv", keep_default_na=False, na_values=[""]
        )
        for study in (study_a, study_b)
        if _committed(study, "properties.csv")
    }
    if not summaries:
        return
    owners = committed_owners(summaries)
    for slug, rows in committed_primary_owners().items():
        assert None not in rows.values(), f"{slug}: a primary red has no owner: {rows}"
        owners.setdefault(slug, {}).update(rows)
    claimed = {
        (key.slug, key.key): owner
        for owner, keys in red_cells.CLAIMS.items()
        for key in keys
        if key.slug in summaries
    }
    assert claimed == {
        (slug, name): owner for slug, rows in owners.items() for name, (owner, _) in rows.items()
    }
    superseded = {
        name: owner
        for rows in owners.values()
        for name, owner in rows.items()
        if owner[1] == floor.SUPERSEDED_READING
    }
    assert superseded == dict.fromkeys(
        floor.SUPERSEDED_REDS[study_a.STUDY.slug], (floor.RED_OWNER, floor.SUPERSEDED_READING)
    )
    assert set(floor.SUPERSEDED_REDS) == {study_a.STUDY.slug}
    assert set(floor.SUPERSEDED_REDS[study_a.STUDY.slug].values()) == {floor.STACKED_REDECLARATION}
    assert not floor.NO_DEFECT_DIAGNOSES


#: Each study's primary: its floor family, its cluster count and the contrast its property
#: cells read (post-run ruling 2).
PRIMARIES = (
    (study_a, "ltmle_in_sample", study_a.LTMLE_TARGET),
    (study_b, study_b.FIT, study_b.TARGET),
)


def committed_primary_owners(**settings):
    """Each committed study's red primary truth rows, through :func:`floor.primary_owners`."""
    out = {}
    for study, family, measured in PRIMARIES:
        path = _committed(study, "performance-tests.csv")
        if path is None:
            continue
        out[study.STUDY.slug] = floor.primary_owners(
            pd.read_csv(path),
            family=family,
            clusters=study.PRIMARY_CLUSTERS,
            measured=measured,
            **settings,
        )
    return out


def test_the_primary_arm_mean_red_is_below_its_estimand_floor():
    """R3: an S-a primary ``ey_regimen[never]`` red at 10 clusters is below in-sample
    ``LTMLE``'s registered arm-mean floor of 12 (``few-cluster-arm-means``), so
    ``X54-cluster-floor`` holds it. The mutation that reads the contrast floor (6) for
    every estimand leaves it unowned.

    The pre-X151 primary read that red (coverage 0.914, lower end 0.889). The X151 F1+F5
    regeneration's primary has no red row (0.932, lower end 0.909), so the rule is witnessed on
    that row made red."""
    owners = committed_primary_owners()
    if study_a.STUDY.slug not in owners:
        return
    assert owners[study_a.STUDY.slug] == {}
    assert owners.get(study_b.STUDY.slug, {}) == {}
    key = "cleverly/s/ey_regimen[never]"
    settings = {
        "family": "ltmle_in_sample",
        "clusters": study_a.PRIMARY_CLUSTERS,
        "measured": study_a.LTMLE_TARGET,
    }
    red = _red("ey_regimen[never]")
    assert floor.primary_owners(red, **settings) == {
        key: (floor.RED_OWNER, floor.FINITE_SAMPLE_READING)
    }
    contrast_floor = floor.primary_owners(
        red,
        **settings,
        read_floor=lambda family, estimand, measured: CLUSTER_INTERVAL_FLOORS[family],
    )
    assert contrast_floor == {key: None}


def _red(estimand):
    return pd.DataFrame(
        {
            "implementation": ["cleverly"],
            "scenario": ["s"],
            "estimand": [estimand],
            "passed": [False],
        }
    )


@pytest.mark.parametrize(
    ("estimand", "clusters"),
    [("ey_regimen[never]", 20), ("ey_regimen[never]", 30), (study_a.LTMLE_TARGET, 10)],
)
def test_a_primary_red_at_or_above_its_estimand_floor_stays_unowned(estimand, clusters):
    """R3: an arm mean red at or above 20, or the contrast red at or above 6, has no owner. The
    mutation that holds every red owns each, and the one that reads the default floor for every
    estimand owns the contrast's."""
    settings = {"family": "ltmle_in_sample", "clusters": clusters, "measured": study_a.LTMLE_TARGET}
    assert floor.primary_owners(_red(estimand), **settings) == {f"cleverly/s/{estimand}": None}
    mutations = [lambda family, estimand, measured: 10_000]
    if estimand == study_a.LTMLE_TARGET:
        mutations.append(
            lambda family, estimand, measured: floor.estimand_floor(family, "", measured)
        )
    for mutation in mutations:
        with pytest.raises(AssertionError):
            assert floor.primary_owners(_red(estimand), **settings, read_floor=mutation) == {
                f"cleverly/s/{estimand}": None
            }


#: The owner of the over-wide reds at few clusters.
OVER_WIDTH_OWNER = "X313-few-cluster-width"
#: The reading of an S-a red at or above its family's shipped floor that the widening explains.
OVER_WIDTH_READING = "over-width (X313-few-cluster-width)"
#: The coverage a candidate's copy of (A) must exceed, and the candidate must reach within its
#: interval (the ledger's ``test_the_over_width_owner_holds_no_undercovering_row`` bound), for a
#: red candidate row to read as (A) over-covering rather than the candidate under-covering.
NOMINAL = 0.95
NOMINAL_REACH = 0.945


def shipped_floor_of(fit: str) -> int:
    """The ATE floor the package ships for an S-a fit's family (a d5 fit reads stacked TMLE)."""
    return int(CLUSTER_INTERVAL_FLOORS[floor.PACKAGE_FAMILIES[study_a.FITS[fit]]])


def over_width(name: str, rows: pd.DataFrame, lost=frozenset()) -> bool:
    """Whether an S-a red reads over-width: the leverage factor's widening of (A), not a miss.

    ``rows`` is the summary indexed by ``(property, cell)``, ``lost`` the cells whose failure
    accounting failed (:func:`floor.accounting_failures`). A red IID control shows two draws
    and holds clause 1, its positive passes with its SE-ratio interval wholly above 1, and it
    fails clause 2 alone, and its failure accounting passed. A red ``few_cluster_candidate`` pair
    has (A)'s copy covering above :data:`NOMINAL` at its 99% lower end while the candidate
    reaches :data:`NOMINAL_REACH`. A red pooled row reads, at or above its start, only pairs
    whose candidate reaches :data:`NOMINAL_REACH` and whose copy of (A) covers above
    :data:`NOMINAL`, and each pair short of :data:`floor.PER_CELL_MARGIN` reads as a red
    candidate pair does; pooled over those pairs, the copy's exact 99% lower end lies above
    :data:`NOMINAL` and the candidate's upper end reaches :data:`NOMINAL_REACH`. A positive red
    is never over-width.
    """
    family, cell = name.split("/", 1)
    if family == floor.POOLED_FAMILY:
        configuration, candidate = cell.split("__")
        pairs = rows.loc[floor.CANDIDATE_FAMILY]
        start = float(rows.loc[(family, cell), "pooled_start"])
        suffix = f"__{floor.reference_for(candidate)}"
        copies = [
            other
            for other in pairs.index
            if other.startswith(f"{configuration}__")
            and other.endswith(suffix)
            and floor.parse(other)[2] >= start
        ]
        # Every pair's candidate reaches nominal and its copy of (A) covers above it; a pair
        # short of the per-cell margin reads as the candidate branch does. At 39 clusters the
        # copy's 99% lower end falls to 0.9445 on the known stacked fits, and those pairs clear
        # the per-cell margin.
        for copy in copies:
            pair = rows.loc[(floor.CANDIDATE_FAMILY, copy)]
            positive = rows.loc[
                (floor.CANDIDATE_FAMILY, copy.removesuffix(suffix) + f"__{candidate}")
            ]
            if float(positive["coverage_ci_upper"]) < NOMINAL_REACH:
                return False
            if not float(pair["coverage"]) > NOMINAL:
                return False
            short = float(positive["coverage_gain_ci_lower"]) < floor.PER_CELL_MARGIN
            if short and not over_width(f"{floor.CANDIDATE_FAMILY}/{copy}", rows):
                return False
        if not copies:
            return False
        # Pooled over those pairs, (A)'s copy covers above nominal at its exact 99% lower end and
        # the candidate reaches nominal at its upper end: a near-nominal (A) beside a
        # candidate that under-covers in every pair is not over-width.
        pooled = {}
        for arm in (floor.reference_for(candidate), candidate):
            names = [copy.removesuffix(suffix) + f"__{arm}" for copy in copies]
            draws = [int(rows.loc[(floor.CANDIDATE_FAMILY, n), "requested_draws"]) for n in names]
            hits = sum(
                round(float(rows.loc[(floor.CANDIDATE_FAMILY, n), "coverage"]) * d)
                for n, d in zip(names, draws, strict=True)
            )
            pooled[arm] = clopper_pearson(hits, sum(draws), confidence_level=0.99)
        return (
            pooled[floor.reference_for(candidate)].low > NOMINAL
            and pooled[candidate].high >= NOMINAL_REACH
        )
    stem, arm = cell.rsplit("__", 1)
    if family == floor.CANDIDATE_FAMILY:
        candidate = arm.removeprefix("reference_for_")
        copy = rows.loc[(family, f"{stem}__{floor.reference_for(candidate)}")]
        positive = rows.loc[(family, f"{stem}__{candidate}")]
        return (
            float(copy["coverage_ci_lower"]) > NOMINAL
            and float(positive["coverage_ci_upper"]) >= NOMINAL_REACH
        )
    if arm != "iid_t_control":
        return False
    control = rows.loc[(family, cell)]
    reference = rows.loc[(family, f"{stem}__{floor.REFERENCE_ARM}")]
    shown, one, two = floor.control_clauses({"cell": cell, **control.to_dict()})
    return (
        shown
        and one
        and not two
        and bool(reference["passed"])
        and float(reference["se_ratio_ci_lower"]) > 1.0
        and cell not in lost
    )


def over_width_owners(summary: pd.DataFrame, names) -> dict[str, tuple[str, str]]:
    """The S-a ``few_cluster_reference`` reds among ``names`` at or above their family's
    shipped floor, each held by :data:`OVER_WIDTH_OWNER`.

    The d5 study-defect red (:data:`floor.SUPERSEDED_REDS`) keeps its reading, and the part (c)
    rows keep theirs (``candidate not non-inferior``, :func:`floor.candidate_owners`).

    Raises
    ------
    ValueError
        When such a red is not :func:`over_width`: the widening does not explain it.
    """
    rows = summary.set_index(["property", "cell"]).sort_index()
    lost = floor.accounting_failures(study_a.STUDY.artifacts)
    superseded = set(floor.SUPERSEDED_REDS.get(study_a.STUDY.slug, {}))
    out = {}
    for name in sorted(names):
        family, cell = name.split("/", 1)
        if family != floor.FAMILY or name in superseded:
            continue
        fit, _, count, _ = floor.parse(cell)
        if count < shipped_floor_of(fit):
            continue
        if not over_width(name, rows, lost):
            raise ValueError(f"{name}: red at or above its shipped floor and not over-width")
        out[name] = (OVER_WIDTH_OWNER, OVER_WIDTH_READING)
    return out


def committed_owners(summaries):
    """Each committed study's red rows and owners, through :func:`floor.red_owners`.

    S-a's reds at or above their family's shipped floor are over-width and held by :data:`OVER_WIDTH_OWNER` (:func:`over_width_owners`); the floors
    stay as shipped (``test_every_departure_from_the_shipped_floors_is_over_width``)."""
    out = {}
    if study_a.STUDY.slug in summaries:
        summary = summaries[study_a.STUDY.slug]
        routes = _routes_a(summary)
        candidates = floor.candidate_owners(summary)
        names = {name for route in routes for name in route.owners} | set(candidates)
        held = over_width_owners(summary, names)
        routes = [
            dataclasses.replace(
                route, owners={name: held.get(name, owner) for name, owner in route.owners.items()}
            )
            for route in routes
        ]
        candidates = {name: held.get(name, owner) for name, owner in candidates.items()}
        out[study_a.STUDY.slug] = floor.red_owners(study_a.STUDY.slug, routes, candidates)
    if study_b.STUDY.slug in summaries:
        summary = summaries[study_b.STUDY.slug]
        out[study_b.STUDY.slug] = floor.red_owners(
            study_b.STUDY.slug, [properties_b.route(summary)], floor.candidate_owners(summary)
        )
    return out


def test_any_other_unowned_red_fails_the_owner_map():
    """P1 mutation: an unowned red outside ``SUPERSEDED_REDS`` raises, and so does a named red
    that a route holds."""
    held = floor.Route("f", 6, floor.LOWERED, {"a": (floor.RED_OWNER, floor.CONTROL_READING)})
    loose = floor.Route("g", 10, f"{floor.REDECLARATION}: 10", {"b": None})
    with pytest.raises(ValueError, match="unowned reds"):
        floor.red_owners("s", [held, loose], {}, superseded={})
    with pytest.raises(ValueError, match="not unowned"):
        floor.red_owners("s", [held], {}, superseded={"s": {"a": "t"}})
    owners = floor.red_owners("s", [held, loose], {}, superseded={"s": {"b": "t"}})
    assert owners["b"] == (floor.RED_OWNER, floor.SUPERSEDED_READING)
    # The shipped map names exactly the one S-a cell: any other study's unowned red raises.
    with pytest.raises(ValueError, match="unowned reds"):
        floor.red_owners("few-cluster-floor-stacked", [loose], {})


def test_a_d5_redeclaration_sends_the_stacked_family_to_a_redeclaration(monkeypatch):
    """A d5 red at or above the anchor has no counterpart: ``declared_outcome`` gives
    ``tmle_stacked`` the route of its redeclaring study with its floor at the anchor. The
    mutation that ignores the reported route ships the stacked floor the floor cells read."""
    lowered = {
        family: floor.Route(family, 4, floor.LOWERED, {})
        for family in (*study_a.ANCHORS, study_b.FIT)
    }
    reported = floor.Route(study_a.D5_REPORTED, 10, f"{floor.REDECLARATION}: 15", {})
    monkeypatch.setattr(
        properties_a,
        "routes",
        lambda summary, lost: {
            family: route for family, route in lowered.items() if family in study_a.ANCHORS
        },
    )
    monkeypatch.setattr(properties_a, "reported_route", lambda summary, lost: reported)
    monkeypatch.setattr(properties_b, "route", lambda summary: lowered[study_b.FIT])
    monkeypatch.setattr(properties_a, "decisions", lambda summary, rows, lost: {})
    refused = types.SimpleNamespace(
        winner=floor.REFERENCE_ARM, admissible={floor.JACKKNIFE_ARM: None}, reasons={}
    )
    monkeypatch.setattr(properties_b, "decision", lambda summary, rows: refused)
    outcomes = declared_outcome(None, None, None, None)
    stacked = outcomes["tmle_stacked"]
    assert stacked.floor == study_a.ANCHORS["tmle_stacked"]
    assert stacked.route == f"{floor.REDECLARED}: {floor.STACKED_REDECLARATION}"
    assert outcomes["tmle_in_sample"].floor == 4


def _summary_of(study_module):
    return pd.read_csv(
        study_module.STUDY.artifacts / "properties.csv", keep_default_na=False, na_values=[""]
    )


def committed_redeclared_owners():
    """The red rows and owners of the three X54 (j) and (k) runs, read with their accounting.

    Returns each study's owner map and the floors its routes read, keyed by package family.
    """
    from tests.studies import few_cluster_arm_means as study_k
    from tests.studies import few_cluster_arm_means_ltmle as study_k2
    from tests.studies import few_cluster_arm_means_ltmle_properties as properties_k2
    from tests.studies import few_cluster_arm_means_properties as properties_k
    from tests.studies import few_cluster_floor_stacked as study_j
    from tests.studies import few_cluster_floor_stacked_properties as properties_j

    owners, floors = {}, {}
    summary = _summary_of(study_j)
    route = properties_j.route(summary, floor.accounting_failures(study_j.STUDY.artifacts))
    fixed = properties_j.fixed_bounds_reading(summary, route.floor)[1]
    owners[study_j.STUDY.slug] = {**route.owners, **fixed}
    floors[study_j.STUDY.slug] = {"tmle_stacked": route.floor}
    for study, properties in ((study_k, properties_k), (study_k2, properties_k2)):
        summary = _summary_of(study)
        found = properties.routes(summary, floor.accounting_failures(study.STUDY.artifacts))
        rows = {name: owner for r in found.values() for name, owner in r.owners.items()}
        if study is study_k:
            rows.update(properties_k.transfer_owners(summary))
        owners[study.STUDY.slug] = rows
        floors[study.STUDY.slug] = {
            floor.PACKAGE_FAMILIES[family]: r.floor for family, r in found.items()
        }
    return owners, floors


@pytest.mark.xfail(
    strict=True,
    reason=(
        "X313-few-cluster-width: the regenerated S-j record's route reads a stacked ATE floor of 10 against "
        "the shipped 9, and the arm-mean record's reads 6 for in-sample LTMLE against 12; the "
        "package keeps its floors, and the moved stacked cells are owned by X313-few-cluster-width"
    ),
)
def test_the_redeclared_runs_reproduce_the_shipped_floors_and_owners():
    """X54 (j), (k) post-run: the committed summaries, read with each cell's failure accounting,
    give the shipped stacked floor and arm-mean floors, every red is held, and
    ``red_cells.CLAIMS`` lists exactly that map."""
    owners, floors = committed_redeclared_owners()
    stacked = floors["few-cluster-floor-stacked"]
    assert set(stacked) == {"tmle_stacked"}
    assert CLUSTER_INTERVAL_FLOORS["tmle_stacked"] == _after_point_estimands(
        "tmle_stacked", "ate", stacked["tmle_stacked"]
    )
    for slug in ("few-cluster-arm-means", "few-cluster-arm-means-cross-fitted-ltmle"):
        for family, value in floors[slug].items():
            assert floor.estimand_floor(family, _ARM_OF[family], "") == value, family
            if not family.startswith("ltmle"):
                shipped = _inference_status.POINT_ESTIMAND_FLOORS[(family, "arm_mean")]
                assert shipped == _after_point_estimands(family, "arm_mean", value), family
    for slug, rows in owners.items():
        assert None not in rows.values(), f"{slug}: a red has no owner"
        reds = set(_summary_of(_STUDY_OF[slug]).query("not passed")["cell"])
        assert {name.split("/", 1)[-1] for name in rows} == reds, slug
    claimed = {
        (key.slug, key.key): owner
        for owner, keys in red_cells.CLAIMS.items()
        for key in keys
        if key.slug in owners
    }
    assert claimed == {
        (slug, name): owner for slug, rows in owners.items() for name, (owner, _) in rows.items()
    }


#: The arm-mean routes that read lower than the shipped floor, as ``(read, shipped)``. Part (l)
#: raised the in-sample ``TMLE`` entry to 15 on its own laws; the ``LTMLE`` entry is the pre-X151
#: record's.
ARM_MEAN_LOWER_READINGS = {"tmle_in_sample": (10, 15), "ltmle_in_sample": (6, 12)}


def test_the_arm_mean_reruns_hold_every_red_below_a_shipped_floor():
    """The part of the strict xfail above that holds after the 0.2.12 rerun of the arm-mean
    studies: ``red_cells.CLAIMS`` lists exactly the map their declared routes give, and no route
    reads a floor above the package's. Two routes read lower (:data:`ARM_MEAN_LOWER_READINGS`),
    and the package keeps its higher floors, so they err on the side of the label. A key under any other owner,
    or a route that rises past its shipped floor, fails here."""
    owners, floors = committed_redeclared_owners()
    slugs = ("few-cluster-arm-means", "few-cluster-arm-means-cross-fitted-ltmle")
    read = {family: value for slug in slugs for family, value in floors[slug].items()}
    shipped = {
        family: floor.estimand_floor(family, _ARM_OF[family], "")
        if family.startswith("ltmle")
        else _inference_status.POINT_ESTIMAND_FLOORS[(family, "arm_mean")]
        for family in read
    }
    lower = {
        family: (read[family], shipped[family])
        for family in read
        if read[family] != shipped[family]
    }
    assert lower == ARM_MEAN_LOWER_READINGS
    assert all(value < kept for value, kept in lower.values())
    for slug in slugs:
        assert None not in owners[slug].values(), slug
        assert {
            (key.key, owner)
            for owner, keys in red_cells.CLAIMS.items()
            for key in keys
            if key.slug == slug
        } == {(name, owner) for name, (owner, _) in owners[slug].items()}, slug


def test_the_arm_mean_route_needs_the_failure_accounting():
    """Mutation: without the accounting, a control that lost too many fits reads its clauses
    as passing against a red row, and the route refuses to read it.

    In the X151 F1+F5 regeneration no control that lost fits also reads every clause as passing
    (the F5 width moved their paired ratios), so the committed record no longer shows the case
    by itself. The witness plants passing clause columns on the committed record's lost controls,
    keeping their red rows: the route refuses that without the accounting, and with it reads the
    committed routes unchanged.
    """
    from tests.studies import few_cluster_arm_means as study_k
    from tests.studies import few_cluster_arm_means_properties as properties_k

    summary = _summary_of(study_k)
    lost = floor.accounting_failures(study_k.STUDY.artifacts)
    controls = summary["cell"].isin(lost) & summary["role"].eq("control")
    assert controls.any()
    assert not summary.loc[controls, "passed"].astype(bool).any()
    planted = summary.copy()
    planted.loc[controls, "paired_se_ratio_ci_upper"] = 0.5
    planted.loc[controls, "paired_positive_se_ratio_ci_upper"] = 1.0
    with pytest.raises(ValueError, match="its clauses read True, its row False"):
        properties_k.routes(planted)
    assert properties_k.routes(planted, lost) == properties_k.routes(summary, lost)


def _study_modules():
    from tests.studies import (
        few_cluster_arm_means,
        few_cluster_arm_means_ltmle,
        few_cluster_floor_stacked,
    )

    return {
        module.STUDY.slug: module
        for module in (
            few_cluster_floor_stacked,
            few_cluster_arm_means,
            few_cluster_arm_means_ltmle,
        )
    }


_STUDY_OF = _study_modules()
#: An arm mean each floor family's study reads, by family.
_ARM_OF = {
    "tmle_in_sample": "ey1",
    "tmle_stacked": "ey1",
    "tmle_fold_evaluated": "ey1",
    "drtmle_cross_fitted_known_mechanism": "ey1",
    "ltmle_in_sample": "ey_regimen[always]",
    "ltmle_cross_fitted": "ey_regimen[always]",
}
