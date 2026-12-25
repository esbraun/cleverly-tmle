"""The declared constants of ``ovb-limit-plain``, recomputed without a run.

The rows, levels, gates, seeds, event floors and shards are checked against the design, and the
truths against a second calculation. The harness is run on single draws: the limit stored under
each level is the package's at that level, and a harness that reads 0.975 for 0.95 is caught
twice. The probability that every gate passes is computed from the committed pilot
(``tests/studies/ovb_limit_plain_pilot.csv``).
"""

from __future__ import annotations

import math
from collections import Counter
from functools import cache
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit, logit

from cleverly._refusal import RefusalReason
from cleverly.exceptions import CapabilityError
from cleverly.inference import interval_reference
from cleverly.sensitivity import omitted_variable as ov
from cleverly.utils.quantiles import beta_quantile
from cleverly.validation._interpretation import fit_configuration
from tests.canonical.ovb_limit_plain.regenerate import RUN
from tests.studies import ovb_limit_plain as study
from tests.studies import ovb_limit_plain_pilot as pilot
from tests.studies import ovb_limit_plain_properties as properties
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import schema
from tests.studies.evidence.failures import FAILURE_COLUMNS
from tests.studies.evidence.seeds import replicate_seed, stream_seed

pytestmark = pytest.mark.xdist_group("ovb_limit_plain_design")

#: A sample and a fold seed outside every declared stream.
PROBE_SEEDS = (77, 5)

#: The least probability that the whole run passes.
JOINT_FLOOR = 0.90

PARAMETRIC = tuple(cell for cell, spec in study.CELLS.items() if not spec.adaptive)
ADAPTIVE = tuple(cell for cell, spec in study.CELLS.items() if spec.adaptive)


# --------------------------------------------------------------------------------- the design


def test_the_rows_are_the_designs() -> None:
    sizes = {family: len(cells) for family, cells in study.PROPERTY_CELLS.items()}
    # Each coverage family holds 210 gated cells and the 2 diagnostic ones of the old rule.
    assert sizes == {
        study.DEFAULT_FAMILY: 212,
        study.UPPER_FAMILY: 212,
        study.LOW_FAMILY: 100,
        study.HIGH_FAMILY: 100,
        study.OLD_FAMILY: 2,
    }
    every = study.PROPERTY_CELLS[study.DEFAULT_FAMILY]
    diagnostic = {
        name for name in every if not study.gated(name.split("_")[0], name.split("__")[1])
    }
    assert diagnostic == set(study.PROPERTY_CELLS[study.OLD_FAMILY])
    assert diagnostic == {"B5_ey1_lower__strong", "B10_ey1_lower__strong"}
    assert all(len(rows) == 10 for rows in study.SCENARIOS.values())
    assert study.PRIMARY_REPLICATES == 4_000
    assert sorted(cell for row in study.ROWS.values() for cell in row) == sorted(PARAMETRIC)
    # A row covers p^2 / n up to 0.05, and each of its cells sits at that cap.
    assert {study.CELLS[cell].p ** 2 / study.CELLS[cell].n for cell in PARAMETRIC} == {0.05}


def test_the_strengths_and_levels_are_the_packages() -> None:
    signature = ov.omitted_variable_bounds.__kwdefaults__
    assert signature["level"] == study.DEFAULT_LEVEL
    _, result = _fitted("C5")
    default = ov.omitted_variable_bounds(result, "ate")
    assert (default.cf_y, default.cf_d, default.rho) == study.STRENGTHS["default"]
    measured = {name: round(study.strength_of(name), 4) for name in study.STRENGTHS}
    assert measured == {"default": 0.0305, "measured": 0.2739, "strong": 0.7071}


def test_the_gates_are_declared() -> None:
    assert properties.DEFAULT_BAND == (0.92, 0.98)
    assert properties.UPPER_FLOOR == 0.955
    assert properties.IN_SCOPE_FLOOR == 0.90
    assert properties.REFUSAL_BOUND == 0.015
    assert set(study.RED_CELL_READINGS) >= set(study.FAMILIES)
    record = study.STUDY
    assert record.failure_bound == {record.implementation: properties.FAILURE_BOUND}
    assert record.publication_policy == "gated" and not record.truth_varies_by_replicate


def test_the_manifest_lists_every_module_the_study_imports() -> None:
    from tests.unit.test_study_provenance import _required_from

    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required <= set(study.STUDY.modules), sorted(required - set(study.STUDY.modules))
    assert len(set(study.STUDY.modules)) == len(study.STUDY.modules)


@pytest.mark.parametrize("row", ["cross-fitted binary", "in-sample binary"])
def test_the_event_floor_is_the_rule_of_the_primary_draws(row: str) -> None:
    floor, low, least = study.event_floor(row)
    assert floor % 25 == 0 and least <= floor <= low < floor + 25
    assert {study.EVENT_FLOORS[cell] for cell in study.ROWS[row]} == {floor}
    # The adaptive cell licenses no row and reads the floor of the cross-fitted one.
    assert study.EVENT_FLOORS["AB10"] == study.EVENT_FLOORS["B10"]


# --------------------------------------------------------------------------------- the truths


@pytest.mark.parametrize("cell", ["C5", "B5", "AC10", "AB10"])
def test_the_truths_are_the_laws_integrals(cell: str) -> None:
    """Monte Carlo over the law's own covariates and outcome, against the quadrature."""
    spec = study.CELLS[cell]
    rows = 400_000
    frame = study.draw(cell, rows, 11)
    w = frame.loc[:, [f"W{j + 1}" for j in range(spec.p)]].to_numpy()
    a, y = frame["A"].to_numpy(), frame["Y"].to_numpy()
    treatment_index, outcome_index = study.indices(w, adaptive=spec.adaptive)
    g = study.propensity(treatment_index)
    residual = y - study.outcome_mean(spec.family, a, outcome_index)
    share = a.mean()
    # Each representer, so that E[alpha Y] is the estimand and E[alpha^2] is nu^2.
    treated, control = a / g, (1.0 - a) / (1.0 - g)
    representers = {
        "ate": treated - control,
        "att": (a - control * g) / share,
        "atc": (treated * (1.0 - g) - (1.0 - a)) / (1.0 - share),
        "ey1": treated,
        "ey0": control,
    }
    for name, (psi, scale) in study.truth(cell).items():
        values = representers[name] * y
        assert abs(values.mean() - psi) < 5.0 * values.std() / math.sqrt(rows), name
        found = math.sqrt(np.mean(residual**2) * np.mean(representers[name] ** 2))
        assert found == pytest.approx(scale, rel=0.02), name
    coarse, fine = study.truth(cell, 60), study.truth(cell, 80)
    assert np.allclose(list(coarse.values()), list(fine.values()), rtol=1e-6)


def test_the_strong_end_of_the_old_rule_is_near_the_edge() -> None:
    """Why the control reads that end: the logit scale shrinks there."""
    assert 0.0 < study.target("B5", "ey1", "lower", "strong") < 0.05
    assert study.target("B5", "ey1", "lower", "measured") > 0.30


# -------------------------------------------------------------------------------- the harness


@cache
def _fitted(cell: str) -> tuple[pd.DataFrame, Any]:
    sample, fold = PROBE_SEEDS
    frame = study.draw(cell, study.CELLS[cell].n, sample)
    return frame, study.fit(cell, frame, fold)


@cache
def _reading(cell: str) -> study.Reading:
    frame, _ = _fitted(cell)
    return study.measured(cell, frame, PROBE_SEEDS[1])


@pytest.mark.parametrize("cell", tuple(study.CELLS))
def test_each_cell_is_the_fit_its_row_will_name(cell: str) -> None:
    spec, (_, result) = study.CELLS[cell], _fitted(cell)
    for estimand in study.ESTIMANDS:
        found = fit_configuration(result, estimand)
        assert (found.method, found.estimand_kind) == ("TMLE", estimand)
        assert (found.outcome_family, found.arms) == (spec.family, 2)
        assert found.cross_fitting == (f"folds={spec.folds}" if spec.folds else "off")
        assert not (found.coarsened or found.known_mechanism or found.in_sample_adaptive)
        assert found.clusters is None and not found.weighted
        assert (found.n, found.targeting) == (spec.n, "pooled")
        assert found.covariates_per_row == pytest.approx(spec.p / spec.n)
        assert found.inference == "influence_curve"
        assert found.min_event_count == _reading(cell).events
        assert result[estimand].support.label == "supported"


@pytest.mark.parametrize("cell", ["C5", "B10", "B0"])
def test_each_stored_limit_is_the_packages_at_its_level(cell: str) -> None:
    _, result = _fitted(cell)
    reading = _reading(cell)
    names = tuple(f"{cell}_{a}_{b}__{c}" for a, b, c in reading.ends)
    assert names == study.property_cells(cell)
    for (estimand, end, strength), read in reading.ends.items():
        cf_y, cf_d, rho = study.STRENGTHS[strength]
        assert tuple(read.limits) == study.reads(cell, estimand, end)[strength]
        for level, stored in read.limits.items():
            bounds = ov.omitted_variable_bounds(
                result, estimand, cf_y=cf_y, cf_d=cf_d, rho=rho, level=level
            )
            assert stored == (bounds.ci_lower if end == "lower" else bounds.ci_upper)
        psi, scale = study.truth(cell)[estimand]
        side = study.ENDS[end]
        assert read.target == psi + side * math.sqrt(cf_y * cf_d / (1.0 - cf_d)) * scale
        # The limits widen strictly with the level, so no two levels hold one limit.
        ordered = [side * read.limits[level] for level in sorted(read.limits)]
        assert all(low < high for low, high in pairwise(ordered))


def test_the_old_limit_is_the_logit_interval_at_the_moved_end() -> None:
    held = {key: end.old for key, end in _reading("B5").ends.items() if not math.isnan(end.old)}
    assert set(held) == {("ey1", "lower", "strong")}
    assert all(math.isnan(end.old) for end in _reading("B0").ends.values())
    read = _reading("B5").ends["ey1", "lower", "strong"]
    assert 0.0 < read.center < 1.0
    slope = read.center * (1.0 - read.center)
    # The interval of the estimate reads a t reference.
    df = interval_reference(_fitted("B5")[1]["ey1"], level=0.95, sided="one").df
    assert df is not None
    quantile = stats.t.ppf(0.95, df)
    by_hand = expit(logit(read.center) - quantile * read.std_error / slope)
    old = held["ey1", "lower", "strong"]
    assert old == pytest.approx(by_hand, rel=1e-6)
    # It lies nearer to the end than the limit that ships.
    assert read.limits[study.DEFAULT_LEVEL] < old < read.center


def _confused(result: Any, estimand: str, strength: str, level: float) -> Any:
    """The mutation: 0.975 read where 0.95 was asked."""
    asked = study.UPPER_LEVEL if level == study.DEFAULT_LEVEL else level
    cf_y, cf_d, rho = study.STRENGTHS[strength]
    return ov.omitted_variable_bounds(result, estimand, cf_y=cf_y, cf_d=cf_d, rho=rho, level=asked)


def test_a_harness_that_reads_975_for_95_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "package_limit", _confused)
    with pytest.raises(study.rules.HarnessMismatch, match=r"asked at 0\.95"):
        study.read_estimand("C5", _fitted("C5")[1], "ate")


def test_a_limit_under_another_rule_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control of the rebuild: the old rule about the end is not the reported limit."""

    def old(parts: Any, bounds: Any, side: float) -> tuple[float, float, tuple[float, float]]:
        limit = study.old_limit(parts, bounds, side)
        return 0.0, 1.0, (limit, limit)

    monkeypatch.setattr(study, "rebuilt", old)
    with pytest.raises(study.rules.HarnessMismatch, match="not the reported"):
        study.read_estimand("B0", _fitted("B0")[1], "ey1")


def test_a_draw_outside_the_row_is_out_of_scope() -> None:
    assert study.scope_fault("B5", "supported", 275) == ""
    assert study.scope_fault("B5", "supported", 274) == "events"
    assert study.scope_fault("B5", "experimental", 274) == "estimate+events"
    assert study.scope_fault("C5", "experimental", None) == "estimate"


@pytest.mark.parametrize("cell", ADAPTIVE)
def test_the_diagnosis_fit_takes_the_correct_nuisances(cell: str) -> None:
    """Its two errors are those of a parametric fit, below the errors of the learners."""
    frame, _ = _fitted(cell)
    correct = study.fit(cell, frame, PROBE_SEEDS[1], diagnosis=True)
    alpha, q = study.nuisance_errors(cell, frame, correct)
    learned = _reading(cell).errors
    assert 0.0 < alpha < 0.75 * learned[0] and 0.0 < q < 0.75 * learned[1]


def test_a_parametric_cell_has_no_diagnosis_fit() -> None:
    frame, _ = _fitted("B5")
    with pytest.raises(ValueError, match="already takes"):
        study.fit("B5", frame, 1, diagnosis=True)


@pytest.mark.parametrize("cell", ["C5", "B0"])
def test_a_primary_row_holds_both_975_limits_about_one_end(cell: str) -> None:
    key = (cell, 0, study.PRIMARY_N)
    frame = study._sample(key)
    rows = study._primary(key, frame)
    assert tuple(row["estimand"] for row in rows) == study.SCENARIOS[cell]
    assert all(set(schema.REPLICATE_COLUMNS) <= set(row) for row in rows)
    assert {row["inference_scale"] for row in rows} <= schema.INFERENCE_SCALES
    drawn, targets = study.draw_scenario(cell, study.PRIMARY_N, 0)
    pd.testing.assert_frame_equal(drawn, frame)
    fold = stream_seed(study.STUDY, "fold_partition", "primary", cell, 0)
    reading = study.measured(cell, frame, fold)
    for row in rows:
        estimand, end = row["estimand"].rsplit("_", 1)
        read = reading.ends[estimand, end, "default"]
        own = row["ci_lower"] if end == "lower" else row["ci_upper"]
        assert own == pytest.approx(read.limits[study.UPPER_LEVEL], rel=1e-10)
        assert row["ci_lower"] < row["estimate"] < row["ci_upper"]
        assert row["truth"] == read.target == targets[row["estimand"]]


def test_a_refused_limit_is_withheld_and_stops_no_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study.rules, "refusal_key", lambda bounds: "a_key")
    frame, _ = _fitted("B0")
    rows = pd.DataFrame(properties.rows_of("B0", 0, 1, study.measured("B0", frame, 5)))
    assert (rows["withheld"] == 1).all() and (rows["refusal"] == "a_key").all()
    assert rows["std_error"].isna().all() and rows["estimate"].notna().all()
    assert not rows[["covered", "covered_975", "in_scope"]].to_numpy().any()
    assert properties.reported_rows(rows).empty
    with pytest.raises(study.rules.LimitRefused):
        study._primary(("B0", 0, study.PRIMARY_N), frame)


def test_a_negative_second_moment_withholds_its_estimand_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The package then reports no bound at all: a refusal of that draw, and not a crash."""
    frame, _ = _fitted("B0")
    real = ov._elements_for

    def elements(
        result: Any, repeat: Any, parameter: Any, nu2_estimator: str, **kwargs: Any
    ) -> Any:
        if parameter.name != "att":
            return real(result, repeat, parameter, nu2_estimator, **kwargs)
        raise CapabilityError(
            "the 'doubly_robust' estimator of nu^2 returned -1 for 'att'",
            reason=RefusalReason.INVALID_DECLARATION,
        )

    monkeypatch.setattr(ov, "_elements_for", elements)
    rows = pd.DataFrame(properties.rows_of("B0", 0, 1, study.measured("B0", frame, 5)))
    gone = rows["cell"].str.startswith("B0_att_")
    assert set(rows.loc[gone, "refusal"]) == {study.NEGATIVE_SECOND_MOMENT}
    assert (rows["withheld"] == gone).all() and rows.loc[gone, "std_error"].isna().all()
    assert set(properties.reported_rows(rows)["cell"]) == set(rows.loc[~gone, "cell"])
    with pytest.raises(study.rules.LimitRefused):
        study._primary(("B0", 0, study.PRIMARY_N), frame)

    # The shared loop of the declared run keeps the draw, so the refusal gate counts it.
    kept = properties._fit([("B0", 0, 2), ("B0", 1, 2)], 1)
    assert kept.groupby("replicate").size().tolist() == [len(rows)] * 2
    assert (kept["failed_replicates"] == 0).all() and kept["estimate"].notna().all()
    held = properties.withheld(kept)
    assert (held == kept["cell"].str.startswith("B0_att_")).all()

    # The control: another refusal of the package is a defect of the harness and stops the run.
    def other(*args: Any, **kwargs: Any) -> Any:
        raise CapabilityError("another reason", reason=RefusalReason.INVALID_DECLARATION)

    monkeypatch.setattr(ov, "_elements_for", other)
    with pytest.raises(CapabilityError, match="another reason"):
        study.measured("B0", frame, 5)


def test_a_draws_rows_are_its_cells() -> None:
    rows = pd.DataFrame(properties.rows_of("B10", 3, 9, _reading("B10")))
    names = [f"{study.DEFAULT_FAMILY}/{cell}" for cell in rows["cell"]]
    assert names == properties._cells_of(("B10", 3, 9))
    assert set(properties.ROW_COLUMNS) <= set(rows.columns)
    # What the draw has once sits on its first row alone.
    assert rows.loc[0, list(properties.DRAW_COLUMNS)].notna().all()
    assert rows.loc[1:, list(properties.DRAW_COLUMNS)].isna().all().all()
    assert (rows["covered_old"].notna() == (rows["cell"] == "B10_ey1_lower__strong")).all()


# -------------------------------------------------------------------------------- the verdicts


def _synthetic(
    draws: int = 1_000,
    *,
    refused: float = 0.0,
    outside: float = 0.0,
    bias: float = 0.0,
    old_bias: float = -0.45,
    confused: bool = False,
) -> pd.DataFrame:
    """Rows of normal errors at a known level, through :func:`properties.rows_of`.

    Cell B5 with all of its ends. The errors are the normal quantiles of a permuted grid, so each
    cell's coverage is its level's to within one draw. The old rule's limit lies ``old_bias``
    standard errors nearer to the end.
    """
    rng = np.random.default_rng(3)
    grid = stats.norm.ppf((np.arange(draws) + 0.5) / draws)
    errors = {(a, b): rng.permutation(grid) + bias for a in study.ESTIMANDS for b in study.ENDS}
    rows = []
    for replicate in range(draws):
        gone = replicate < refused * draws
        ends = {}
        for (estimand, end), held in errors.items():
            side, error = study.ENDS[end], float(held[replicate])
            for strength, levels in study.reads("B5", estimand, end).items():
                limits = {}
                for level in levels:
                    swap = confused and level == study.DEFAULT_LEVEL
                    at = study.UPPER_LEVEL if swap else level
                    limits[level] = error + side * stats.norm.ppf(at)
                old = math.nan
                if strength == "strong" and not gone:
                    old = error + side * (stats.norm.ppf(0.95) + old_bias)
                ends[estimand, end, strength] = study.End(
                    0.0,
                    error,
                    math.nan if gone else 1.0,
                    {} if gone else limits,
                    (0.0, 0.0),
                    old,
                )
        label = "experimental" if replicate >= (1.0 - outside) * draws else "supported"
        reading = study.Reading(
            ends,
            dict.fromkeys(study.ESTIMANDS, "a_key" if gone else None),
            dict.fromkeys(study.ESTIMANDS, label),
            300,
            (0.2 + 0.01 * (replicate % 2), 0.1),
        )
        rows += properties.rows_of("B5", replicate, draws, reading)
    return pd.DataFrame(rows).loc[:, [*properties.REPLICATE_COLUMNS, *properties.ROW_COLUMNS]]


def _failing(summary: pd.DataFrame) -> set[tuple[str, str]]:
    """The ``(cell, clause)`` pairs that fail, by the study's own checks."""
    return {
        (str(row["cell"]), name)
        for _, row in summary.iterrows()
        for name, check in properties.CHECKS[str(row["property"])].items()
        if row["role"] != "diagnostic" and not check(row)
    }


def test_a_calibrated_run_passes_every_gate() -> None:
    summary = properties.summarize_properties(_synthetic(1_500))
    assert set(summary["property"]) == set(study.FAMILIES)
    assert len(summary) == 21 + 21 + 10 + 10 + 1
    assert summary["passed"].all() and summary["property_passed"].all()
    wide = summary.set_index(["property", "cell"])["coverage"]
    for family in (study.DEFAULT_FAMILY, study.UPPER_FAMILY, study.LOW_FAMILY, study.HIGH_FAMILY):
        level = properties.LEVELS[family]
        assert wide[family, "B5_ate_lower__measured"] == pytest.approx(level, abs=2e-3)
    strong = "B5_ey1_lower__strong"
    assert wide[study.DEFAULT_FAMILY, strong] == pytest.approx(0.95, abs=2e-3)
    expected = stats.norm.cdf(stats.norm.ppf(0.95) - 0.45)
    assert wide[study.OLD_FAMILY, strong] == pytest.approx(expected, abs=2e-3)
    roles = summary.groupby("property")["role"].agg(set).to_dict()
    assert roles[study.DEFAULT_FAMILY] == roles[study.UPPER_FAMILY] == {"positive", "diagnostic"}
    assert roles[study.LOW_FAMILY] == roles[study.HIGH_FAMILY] == {"control"}
    assert roles[study.OLD_FAMILY] == {"control"}
    assert np.allclose(summary["mean_error_alpha"], 0.205)
    assert np.allclose(summary["root_n_error_product"], math.sqrt(2_000) * 0.0205)


@pytest.mark.parametrize(
    ("options", "clause"),
    [
        ({"refused": 0.03}, "refusal rate"),
        ({"outside": 0.10}, "in-scope share"),
        ({"bias": 0.5}, "coverage band"),
        ({"bias": 0.5}, "coverage floor"),
        ({"bias": 1.0}, "coverage above the band"),
        ({"old_bias": 0.0}, "coverage below the band"),
    ],
)
def test_each_gate_fails_on_its_own_fault(options: dict[str, Any], clause: str) -> None:
    rows = _synthetic(1_500, **options)
    summary = properties.summarize_properties(rows)
    failing = _failing(summary)
    assert clause in {name for _, name in failing}
    if "bias" not in options:
        assert {name for _, name in failing} == {clause}
    if "old_bias" in options:
        assert {cell for cell, _ in failing} == {"B5_ey1_lower__strong"}
    red = summary.loc[~summary["passed"]]
    assert set(red["cell"]) == {cell for cell, _ in failing}
    # The rules that the failure accounting reads give the same verdicts.
    ctx = pf.module_context(study.STUDY, rows, summary, {}, properties)
    wrong = pf.differential(summary, ctx, module=properties)
    assert wrong.empty, wrong.to_string()


def refusal_witness_rows() -> list[pd.DataFrame]:
    """The rows that bind the refusal clause: no refusal, then 3% of the draws.

    ``clause-binding-reasons.csv`` names this function: no kind of the property differential
    changes the ``refusal`` text, so only rows built for the clause make it decide.
    """
    return [_synthetic(refused=share) for share in (0.0, 0.03)]


def test_the_refusal_clause_is_bound_by_its_witness_rows() -> None:
    with pf.reduced(study.STUDY) as cheap:
        frames = refusal_witness_rows()
        family, clause = study.DEFAULT_FAMILY, "refusal rate"
        assert pf.decides_both_ways(properties, cheap, frames, family, clause) == []
        assert pf.decides_both_ways(properties, cheap, frames[:1], family, clause)


@pytest.mark.parametrize("column", ["covered_975", "covered_850", "covered_995", "covered_old"])
def test_a_missing_flag_stops_the_summary(column: str) -> None:
    """A missing flag would count as a miss, which the low controls ask for."""
    rows = _synthetic(200)
    cell = "B5_ey1_lower__strong" if column == "covered_old" else "B5_ate_lower__measured"
    rows.loc[rows["cell"] == cell, column] = math.nan
    with pytest.raises(study.rules.HarnessMismatch, match=f"lacks a {column} flag"):
        properties.summarize_properties(rows)


def test_the_confused_levels_pass_the_band_alone() -> None:
    """Why the paired check is there: a 0.975 limit read as 0.95 stays inside the band."""
    summary = properties.summarize_properties(_synthetic(10_000, confused=True))
    assert {name for _, name in _failing(summary)} == {"paired levels"}


def test_the_declared_rules_agree_with_the_summary_under_every_perturbation() -> None:
    held = {cell.split("/")[1] for cell in properties.differential_cells()}
    rows = _synthetic(200)
    rows = rows.loc[rows["cell"].isin(held)].reset_index(drop=True)
    with pf.reduced(study.STUDY) as cheap:
        for kind in (*pf.PERTURBATIONS, *pf.extra_perturbations(rows)):
            moved = pf.perturbed(rows, kind, alpha=cheap.margins.alpha)
            summary = properties.summarize_properties(moved)
            ctx = pf.module_context(cheap, moved, summary, {}, properties)
            wrong = pf.differential(summary, ctx, module=properties)
            assert wrong.empty, (kind, wrong.to_string())


def test_a_lost_draw_costs_every_family_of_its_cell() -> None:
    rows = _synthetic(1_500)
    names = [f"{study.DEFAULT_FAMILY}/{cell}" for cell in set(rows["cell"])]
    record = pd.DataFrame([dict.fromkeys(FAILURE_COLUMNS, "")])
    values = {
        "implementation": study.STUDY.implementation,
        "group_id": "g0",
        "scenarios": ";".join(sorted(names)),
        "replicates": "17",
        "attempt": "1",
        "class": "DataError",
        "seed": "1",
    }
    for column, value in values.items():
        record.loc[0, column] = value
    stamped = pf.stamp(rows, record)
    stamped = stamped.loc[stamped["replicate"] != 17].reset_index(drop=True)
    pf.reconcile(stamped, record)
    summary = properties.summarize_properties(stamped)
    accounting = pf.property_accounting(
        stamped, record, summary, record=study.STUDY, module=properties
    )
    assert set(accounting["property"]) == set(study.FAMILIES)
    default = accounting.loc[accounting["property"] == study.DEFAULT_FAMILY]
    assert {"coverage band", "refusal rate", "in-scope share", "paired levels"} <= set(
        default["leg"]
    )
    assert (accounting["failed"] == 1).all() and accounting["gate_passed"].all()


# ----------------------------------------------------------------------------- the run's keys


def test_no_sample_is_read_twice() -> None:
    streams = ("property_sample", "pilot_sample", "pilot_nuisance_sample")
    roots = {stream_seed(study.STUDY, stream, cell) for stream in streams for cell in study.CELLS}
    # Distinct roots, each followed by a replicate below 2**20, give distinct seeds.
    assert len(roots) == len(streams) * len(study.CELLS) and min(roots) > 0
    assert max(properties.PROPERTY_REPLICATES.values()) < 2**20
    assert properties.sample_seed("B5", 7) - properties.sample_seed("B5", 3) == 4
    # The primary phase takes 32-bit seeds, so it meets no other stream.
    assert properties.sample_seed("B5", 0) >= 2**20
    primary = [
        replicate_seed(study.STUDY, cell, replicate)
        for cell in study.CELLS
        for replicate in range(study.PRIMARY_REPLICATES)
    ]
    assert len(set(primary)) == len(primary)
    assert not any(seed >> 20 in roots for seed in primary)


def test_eight_shards_hold_every_key_once() -> None:
    whole = properties.shard_payloads(None)
    total = 8
    parts = [properties.shard_payloads((index + 1, total)) for index in range(total)]
    assert len(whole) == sum(properties.PROPERTY_REPLICATES.values())
    assert sorted(key for part in parts for key in part) == sorted(whole)
    for part in parts:
        counts = Counter(key[0] for key in part)
        assert counts == {cell: n // total for cell, n in properties.PROPERTY_REPLICATES.items()}
    files = [RUN.checkpoint_files(8, (index + 1, total)) for index in range(total)]
    assert [len(held) for held in files] == [10] * 7 + [10 + 8 * len(study.SCENARIOS)]
    assert sorted(path for held in files for path in held) == sorted(RUN.checkpoint_files(8, None))


def test_the_diagnosis_refits_the_same_draws_with_other_nuisances() -> None:
    rows, summary = properties.diagnose("AC10", n_jobs=1, budget=2)
    keys = [key for key in properties.shard_payloads(None, 2) if key[0] == "AC10"]
    assert len(keys) == 2
    declared = properties._fit(keys[:1], 1)
    first = rows.loc[rows["replicate"] == 0].reset_index(drop=True)
    # The same sample and gates, and another fit: the errors of the correct model are smaller.
    pd.testing.assert_series_equal(first["cell"], declared["cell"])
    pd.testing.assert_series_equal(first["truth"], declared["truth"])
    assert (first["estimate"] != declared["estimate"]).all()
    assert first["error_q"].iloc[0] < declared["error_q"].iloc[0]
    gated = summary.loc[summary["property"] == study.DEFAULT_FAMILY]
    assert set(gated["cell"]) == set(study.property_cells("AC10"))
    with pytest.raises(ValueError, match="already takes"):
        properties.diagnose("B5")


# --------------------------------------------------------------------------------- the sizing


@cache
def _pilot() -> pd.DataFrame:
    return pd.read_csv(pilot.PILOT_CSV).set_index("cell")


def _expected(table: pd.DataFrame, name: str) -> pd.Series:
    """The expected coverage of one limit on every cell that reads it."""
    held = table.loc[table[f"mean_{name}"].notna()]
    values = pilot.expected_coverage(
        *(held[f"{part}_{name}"] for part in ("mean", "spread", "skew"))
    )
    return pd.Series(values, index=held.index)


@cache
def _allowed(planned: int, family: str) -> tuple[int, int]:
    """The least and largest covered count at which a cell of ``family`` passes."""
    counts = np.arange(planned + 1)
    low = np.where(counts > 0, beta_quantile(0.005, counts, planned - counts + 1), 0.0)
    high = np.where(counts < planned, beta_quantile(0.995, counts + 1, planned - counts), 1.0)
    band, floor = properties.DEFAULT_BAND, properties.UPPER_FLOOR
    passes = {
        study.DEFAULT_FAMILY: (low >= band[0]) & (high <= band[1]),
        study.UPPER_FAMILY: low >= floor,
        study.LOW_FAMILY: high < band[0],
        study.HIGH_FAMILY: low > band[1],
        study.OLD_FAMILY: high < band[0],
        "refusals": high < properties.REFUSAL_BOUND,
        "in scope": low >= properties.IN_SCOPE_FLOOR,
        "paired levels": low > 0.0,
    }[family]
    held = counts[passes]
    return int(held.min()), int(held.max())


def _miss(share: float, error: float, planned: int, family: str) -> float:
    """The probability that a cell misses its gate, over the error of its expected share."""
    at = np.clip(share + error * stats.norm.ppf((np.arange(400) + 0.5) / 400), 1e-9, 1 - 1e-9)
    least, most = _allowed(planned, family)
    inside = stats.binom.cdf(most, planned, at) - stats.binom.cdf(least - 1, planned, at)
    return float(1.0 - np.mean(inside))


#: Each property family and the limit whose coverage it reads.
LIMIT_OF = {
    study.DEFAULT_FAMILY: "0.95",
    study.UPPER_FAMILY: "0.975",
    study.LOW_FAMILY: "0.85",
    study.HIGH_FAMILY: "0.995",
    study.OLD_FAMILY: "old",
}


def miss_probabilities(plan: dict[str, int]) -> pd.Series:
    """The probability that each gated reading misses, by ``(family, cell)``.

    The cells of a fit share draws, so their misses are summed and not multiplied: the sum bounds
    the probability that any gate fails. The old rule's gap is far from normal, so its coverage is
    the plain share of the pilot's draws and not the expansion.
    """
    table = _pilot()
    out: dict[tuple[str, str], float] = {}
    for family, name in LIMIT_OF.items():
        expected = _expected(table, name)
        for cell in study.PROPERTY_CELLS[family]:
            fit, strength = cell.split("_")[0], cell.split("__")[1]
            if family in (study.DEFAULT_FAMILY, study.UPPER_FAMILY) and not study.gated(
                fit, strength
            ):
                continue
            share, error = float(expected[cell]), float(table.loc[cell, f"error_{name}"])
            if family == study.OLD_FAMILY:
                kept = float(table.loc[cell, "draws"] - table.loc[cell, "refused"])
                share = float(table.loc[cell, f"covered_{name}"]) / kept
                error = math.sqrt(share * (1.0 - share) / kept)
            out[family, cell] = _miss(share, error, plan[fit], family)
    gain = _expected(table, "0.975") - _expected(table, "0.95")
    for cell, row in table.iterrows():
        name = str(cell)
        planned = plan[name.split("_")[0]]
        # A share of the pilot's draws, with the half count of the Jeffreys prior.
        for family, count in (("refusals", row["refused"]), ("in scope", row["in_scope"])):
            share = (count + 0.5) / (row["draws"] + 1.0)
            error = math.sqrt(share * (1.0 - share) / row["draws"])
            out[family, name] = _miss(share, error, planned, family)
        out["paired levels", name] = _miss(float(gain[name]), 0.002, planned, "paired levels")
        if name.endswith(f"__{study.PRIMARY_STRENGTH}"):
            out["primary phase", name] = _primary_miss(row)
    return pd.Series(out)


def _primary_miss(row: pd.Series) -> float:
    """The probability that a primary row misses the bias margin or the coverage floor."""
    assert 0.90 < row["se_ratio"] < 1.10
    draws = study.PRIMARY_REPLICATES
    edge = study.STUDY.margins.standardized_bias - stats.norm.ppf(0.995) / math.sqrt(draws)
    spread = math.sqrt(1.0 / draws + 1.0 / row["draws"])
    inside = stats.norm.cdf((edge - row["bias"]) / spread) - stats.norm.cdf(
        (-edge - row["bias"]) / spread
    )
    z = stats.norm.ppf(0.975) * row["se_ratio"]
    coverage = stats.norm.cdf(z - row["bias"]) - stats.norm.cdf(-z - row["bias"])
    assert coverage > 0.93
    return float(1.0 - inside)


def test_the_run_passes_with_probability_at_least_90_percent() -> None:
    missed = miss_probabilities(properties.PROPERTY_REPLICATES)
    assert 1.0 - missed.sum() >= JOINT_FLOOR, missed.sort_values().tail(12).to_string()
    # The control of the calculation: at 2,000 draws the gates fail too often.
    small = miss_probabilities(dict.fromkeys(study.CELLS, 2_000))
    assert 1.0 - small.sum() < JOINT_FLOOR


def test_no_cell_is_expected_outside_its_gate() -> None:
    """The declared rule for cutting a claim: a 99% interval wholly below 0.925 or 0.958."""
    table = _pilot()
    for name, edge in (("0.95", 0.925), ("0.975", 0.958)):
        upper = _expected(table, name) + stats.norm.ppf(0.995) * table[f"error_{name}"]
        assert upper.min() > edge, upper.idxmin()


def test_the_pilot_reads_every_cell() -> None:
    table = _pilot()
    assert tuple(table.index) == study.PROPERTY_CELLS[study.DEFAULT_FAMILY]
    fits = table.index.str.split("_").str[0]
    assert dict(zip(fits, table["draws"], strict=True)) == pilot.PILOT_DRAWS
    for family, name in LIMIT_OF.items():
        held = set(table.index[table[f"mean_{name}"].notna()])
        assert held == set(study.PROPERTY_CELLS[family])


def test_the_expected_coverage_agrees_with_the_shares() -> None:
    """The expansion against the plain shares, pooled over the cells of each limit."""
    table = _pilot()
    for name, tolerance in (("0.95", 1e-3), ("0.975", 1e-3), ("0.85", 1.5e-3), ("0.995", 1e-3)):
        held = table.loc[table[f"mean_{name}"].notna()]
        shares = held[f"covered_{name}"] / (held["draws"] - held["refused"])
        difference = shares - _expected(table, name)
        assert abs(difference.mean()) < tolerance, name
        # No cell departs from its share by more than the noise of 4,000 draws allows.
        noise = np.sqrt(shares * (1.0 - shares) / held["draws"])
        assert (difference.abs() < 4.5 * np.maximum(noise, 5e-4)).all(), name


def test_the_expected_coverage_of_a_skewed_gap() -> None:
    """Against a gamma variable, whose skewness the normal reading misses."""
    shape = 100.0
    exact = stats.gamma.sf(shape - 1.645 * math.sqrt(shape), shape)
    skew = 2.0 / math.sqrt(shape)
    found = pilot.expected_coverage(1.645, 1.0, skew)
    # What is left is the next term of the expansion, a tenth of what the normal reading misses.
    assert abs(found - exact) < 1e-3 < 5e-3 < abs(stats.norm.cdf(1.645) - exact)


def test_the_adaptive_cells_reach_the_rate_regime() -> None:
    """The learners' error product falls with n, so a shortfall there can be told from theirs."""
    table = pd.read_csv(pilot.NUISANCE_CSV).set_index(["study_cell", "n"])
    for cell in ADAPTIVE:
        small, large = (table.loc[(cell, n), "root_n_error_product"] for n in (2_000, 8_000))
        assert large < 0.8 * small
