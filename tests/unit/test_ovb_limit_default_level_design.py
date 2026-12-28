"""The declared constants of ``ovb-limit-default-level``, recomputed without a run.

The rows, levels, gates, seeds and shards are checked against the design. The harness is run on
single draws: the limit stored under each level is the package's at that level, and a harness that
reads 0.975 for 0.95 is caught twice. The probability that every gate passes is computed from the
draws the two earlier studies stored and from the committed pilot
(``tests/studies/ovb_limit_default_level_pilot.csv``).
"""

from __future__ import annotations

import math
from collections import Counter
from functools import cache
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly.sensitivity import omitted_variable as ov
from cleverly.utils.quantiles import beta_quantile
from tests.canonical.ovb_limit_default_level.regenerate import RUN
from tests.studies import _learned_rule_ovb_limits_law as rules
from tests.studies import ovb_limit_coverage as regimes
from tests.studies import ovb_limit_default_level as study
from tests.studies import ovb_limit_default_level_pilot as pilot
from tests.studies import ovb_limit_default_level_properties as properties
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import schema
from tests.studies.evidence.failures import FAILURE_COLUMNS
from tests.studies.evidence.seeds import stream_seed
from tests.unit._moved_mean_support import moved_mean_sides

pytestmark = pytest.mark.xdist_group("ovb_limit_default_level_design")

#: A sample and a fold seed outside every declared stream.
PROBE_SEEDS = (77, 5)

#: The least probability that the whole run passes.
JOINT_FLOOR = 0.90


# --------------------------------------------------------------------------------- the design


def test_the_rows_are_the_designs() -> None:
    assert len(study.END_NAMES) == 46
    assert len(study.GATED_ENDS) == 44
    assert sum(end.startswith("O") for end in study.GATED_ENDS) == 18
    assert set(study.END_NAMES) - set(study.GATED_ENDS) == {"O2_cde_z1_lower", "O2_cde_z1_upper"}
    sizes = {family: len(cells) for family, cells in study.PROPERTY_CELLS.items()}
    # Each coverage family holds 88 gated cells and 4 diagnostic ones.
    assert sizes == {
        study.DEFAULT_FAMILY: 92,
        study.UPPER_FAMILY: 92,
        study.LOW_FAMILY: 44,
        study.HIGH_FAMILY: 44,
    }
    assert sum(len(rows) for rows in study.SCENARIOS.values()) == 40
    assert "S5" not in study.SCENARIOS and study.SCENARIOS["O2"] == ("cde_z0_lower", "cde_z0_upper")
    assert study.PRIMARY_REPLICATES == 4_000
    assert dict.fromkeys(study.CELLS, 20_000) == properties.PROPERTY_REPLICATES


def test_the_strengths_and_levels_are_the_packages_and_the_studies() -> None:
    signature = ov.omitted_variable_bounds.__kwdefaults__
    assert signature["level"] == study.DEFAULT_LEVEL
    result = rules.fit("S7", rules.draw("S7", 400, 1), 1)
    name = rules.PARAMETERS["S7"][0].name
    default = ov.omitted_variable_bounds(result, name)
    assert (default.cf_y, default.cf_d, default.rho) == study.STRENGTHS["default"]
    assert study.STRENGTHS["measured"] == rules.CALIBRATION_STRENGTH
    assert {(cell.cf_y, cell.cf_d, 1.0) for cell in regimes.CELLS.values()} == {
        study.STRENGTHS["measured"]
    }
    assert rules.LIMIT_LEVEL == study.MEASURED_LEVEL


def test_the_gates_are_declared() -> None:
    assert properties.DEFAULT_BAND == (0.92, 0.98)
    assert properties.UPPER_FLOOR == 0.955
    assert properties.IN_SCOPE_FLOOR == 0.90
    assert properties.refusal_bound("S5_z0_lower__default") == 0.12
    others = {properties.refusal_bound(end) for end in study.END_NAMES if not end.startswith("S5")}
    assert others == {0.015}
    assert set(study.RED_CELL_READINGS) >= set(study.FAMILIES)
    assert set(study.EXPECTED_SHORT) <= set(study.GATED_ENDS)
    assert all(
        properties.DEFAULT_BAND[0] < share < study.DEFAULT_LEVEL
        for share in study.EXPECTED_SHORT.values()
    )
    record = study.STUDY
    assert record.failure_bound == {record.implementation: properties.FAILURE_BOUND}
    assert record.truth_varies_by_replicate and record.publication_policy == "gated"


def test_the_manifest_lists_every_module_the_study_imports() -> None:
    from tests.unit.test_study_provenance import _required_from

    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required <= set(study.STUDY.modules), sorted(required - set(study.STUDY.modules))
    assert len(set(study.STUDY.modules)) == len(study.STUDY.modules)


# -------------------------------------------------------------------------------- the harness


@cache
def _readings(cell: str) -> dict[str, study.Reading]:
    sample, fold = PROBE_SEEDS
    return study.measured(cell, study.draw(cell, study.PRIMARY_N, sample), fold)


@pytest.mark.parametrize(("cell", "label"), [("O1", "ey1"), ("O3", "coin"), ("O5", "plus1")])
def test_a_moved_mean_reads_both_sides_of_its_end(cell: str, label: str) -> None:
    """The package reports the outer limit alone, so only this test sees the inner one."""
    frame = study.draw(cell, study.PRIMARY_N, PROBE_SEEDS[0])
    result, name = regimes.parameter_result(cell, regimes.fit(cell, frame), label)
    estimate, elements = result[name], ov.sensitivity_elements(result, name)
    assert estimate.interval_scale == "range_logit"
    bounds = ov.omitted_variable_bounds(result, name, cf_y=0.3, cf_d=0.2, level=0.975)
    strength, leverage = bounds.confounding_strength, estimate.leverage
    factor = 1.0 if leverage is None else leverage.multiplier
    own, moved = np.asarray(estimate.influence_curve), strength * np.asarray(elements.psi_max_bias)
    for side in (-1.0, 1.0):
        errors = tuple(
            math.sqrt(regimes.influence_variance(curve, None) * factor)
            for curve in (own, moved, own + side * moved)
        )
        distances = moved_mean_sides(estimate, strength * elements.max_bias, errors, side, 0.975)
        center, std_error, (low, high) = study._regime_end(result, name, elements, bounds, side)
        assert std_error == pytest.approx(errors[2], rel=1e-12)
        assert (center - low, high - center) == pytest.approx(distances, rel=1e-9)
        assert abs(distances[0] - distances[1]) > 1e-5


@pytest.mark.parametrize("cell", ["O1", "O5", "S1", "S5", "S7"])
def test_each_stored_limit_is_the_packages_at_its_level(cell: str) -> None:
    sample, fold = PROBE_SEEDS
    frame = study.draw(cell, study.PRIMARY_N, sample)
    fitted = rules.fit(cell, frame, fold) if cell in study.RULE_CELLS else regimes.fit(cell, frame)
    for label, reading in _readings(cell).items():
        # The estimates of S1 to S6 have read experimental since X332, and that alone withholds
        # their license.
        fault = "" if cell not in study.RULE_CELLS or cell in rules.SUPPORTED else "estimate"
        assert reading.refusal is None and reading.scope_fault == fault
        if cell in study.RULE_CELLS:
            parameter = rules.parameter(cell, label)
            result, name = rules.result_of(fitted, cell, parameter), parameter.name
        else:
            result, name = regimes.parameter_result(cell, fitted, label)
        assert set(reading.ends) == {(s, end) for s in study.STRENGTHS for end in study.ENDS}
        for (strength, end), read in reading.ends.items():
            cf_y, cf_d, rho = study.STRENGTHS[strength]
            assert tuple(read.limits) == study.READS[strength]
            for level, stored in read.limits.items():
                bounds = ov.omitted_variable_bounds(
                    result, name, cf_y=cf_y, cf_d=cf_d, rho=rho, level=level
                )
                assert stored == (bounds.ci_lower if end == "lower" else bounds.ci_upper)
            # The limits widen strictly with the level, so no two levels hold one limit.
            side = study.ENDS[end]
            ordered = [side * read.limits[level] for level in sorted(read.limits)]
            assert all(low < high for low, high in pairwise(ordered))


def _confused(result: Any, name: str, strength: str, level: float) -> Any:
    """The mutation: 0.975 read where 0.95 was asked."""
    asked = study.MEASURED_LEVEL if level == study.DEFAULT_LEVEL else level
    cf_y, cf_d, rho = study.STRENGTHS[strength]
    return ov.omitted_variable_bounds(result, name, cf_y=cf_y, cf_d=cf_d, rho=rho, level=asked)


def test_a_harness_that_reads_975_for_95_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "package_limit", _confused)
    with pytest.raises(rules.HarnessMismatch, match=r"asked at 0\.95"):
        study.measured("O1", study.draw("O1", study.PRIMARY_N, 77), 5)


def test_the_targets_are_the_two_studies() -> None:
    truths = regimes.truths("O3")
    for label, reading in _readings("O3").items():
        for end in study.ENDS:
            read = reading.ends["measured", end]
            assert read.target == pytest.approx(truths[f"{label}_{end}"], rel=1e-12)
            assert read.exact == read.target
    sample, fold = PROBE_SEEDS
    theirs = rules.measured("S6", rules.draw("S6", rules.N, sample), fold)
    strength = rules.strength_of(*rules.CALIBRATION_STRENGTH)
    for label, reading in _readings("S6").items():
        old = theirs.readings[label]
        for end in study.ENDS:
            read = reading.ends["measured", end]
            assert read.target == old.truth.target(end, strength)
            assert read.exact == old.truth.exact(end, strength)
            assert read.center == old.calibration[end].center
            assert read.std_error == old.calibration[end].std_error
            assert read.limits[study.MEASURED_LEVEL] == old.calibration[end].limit
            assert read.interval == old.calibration[end].interval


def test_a_fit_no_row_covers_is_out_of_scope() -> None:
    """The control of the in-scope share: O2's CDE at ``Z = 1``, whose interval is experimental."""
    readings = _readings("O2")
    assert readings["cde_z0"].scope_fault == ""
    assert readings["cde_z1"].scope_fault == "configuration"
    assert readings["cde_z0"].status == "influence_curve"
    assert readings["cde_z1"].status == "sparse_arm_plugin"
    causes = SimpleNamespace(configuration=False, width="wide", estimate=True)
    bounds = SimpleNamespace(limit_reading=SimpleNamespace(causes=causes))
    assert study.scope_fault(bounds) == "width wide+estimate"
    # The level and the strength are what the study measures, so they are no fault.
    causes = SimpleNamespace(
        configuration=False, width=None, estimate=False, levels=(0.975,), strength=0.27
    )
    assert study.scope_fault(SimpleNamespace(limit_reading=SimpleNamespace(causes=causes))) == ""


@pytest.mark.parametrize("cell", ["O2", "S1"])
def test_a_primary_row_holds_both_975_limits_about_one_center(cell: str) -> None:
    key = (cell, 0, study.PRIMARY_N)
    frame = study._sample(key)
    rows = study._primary(key, frame)
    assert tuple(row["estimand"] for row in rows) == study.SCENARIOS[cell]
    assert all(set(schema.REPLICATE_COLUMNS) <= set(row) for row in rows)
    assert {row["inference_scale"] for row in rows} <= schema.INFERENCE_SCALES
    fold = stream_seed(study.STUDY, "fold_partition", "primary", cell, 0)
    readings = study.measured(cell, frame, fold)
    for row in rows:
        label, end = row["estimand"].rsplit("_", 1)
        read = readings[label].ends["default", end]
        own = row["ci_lower"] if end == "lower" else row["ci_upper"]
        assert own == pytest.approx(read.limits[study.MEASURED_LEVEL], rel=1e-10)
        assert row["ci_lower"] < row["estimate"] < row["ci_upper"]
        assert row["truth"] == read.target


def test_a_refused_limit_is_withheld_and_stops_no_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rules, "refusal_key", lambda bounds: "fold_norm_precision")
    readings = study.measured("S1", study.draw("S1", study.PRIMARY_N, 77), 5)
    rows = pd.DataFrame(properties.rows_of("S1", 0, 1, readings))
    assert (rows["withheld"] == 1).all() and (rows["refusal"] == "fold_norm_precision").all()
    assert rows["std_error"].isna().all() and rows["estimate"].notna().all()
    assert not rows[["covered", "covered_975", "in_scope"]].to_numpy().any()
    assert properties.reported_rows(rows).empty
    with pytest.raises(rules.LimitRefused):
        study._primary(("S1", 0, study.PRIMARY_N), study.draw("S1", study.PRIMARY_N, 77))


# -------------------------------------------------------------------------------- the verdicts


#: The parameters of the synthetic run: one O cell, and the cell with refusals.
SYNTHETIC = (("O1", "ate"), ("S5", "z0"))


def _synthetic(
    draws: int = 1_000,
    *,
    refused: float = 0.05,
    outside: float = 0.0,
    bias: float = 0.0,
    confused: bool = False,
) -> pd.DataFrame:
    """Rows of normal errors at a known level, through :func:`properties.rows_of`.

    The errors are the normal quantiles of a permuted grid, so each cell's coverage is its
    level's to within one draw.
    """
    rng = np.random.default_rng(3)
    grid = stats.norm.ppf((np.arange(draws) + 0.5) / draws)
    errors = {(c, e): rng.permutation(grid) + bias for c, _ in SYNTHETIC for e in study.ENDS}
    rows = []
    for cell, label in SYNTHETIC:
        for replicate in range(draws):
            gone = cell == "S5" and replicate < refused * draws
            ends = {}
            for strength, levels in study.READS.items():
                for end, side in study.ENDS.items():
                    error = float(errors[cell, end][replicate])
                    read_at = {
                        level: study.MEASURED_LEVEL
                        if confused and level == study.DEFAULT_LEVEL
                        else level
                        for level in levels
                    }
                    limits = {k: error + side * stats.norm.ppf(at) for k, at in read_at.items()}
                    ends[strength, end] = study.End(
                        0.0,
                        0.0,
                        error,
                        math.nan if gone else 1.0,
                        {} if gone else limits,
                        (0.0, 0.0),
                    )
            fault = "estimate" if replicate >= (1.0 - outside) * draws else ""
            reading = study.Reading(
                ends, "fold_norm_precision" if gone else None, fault, "influence_curve"
            )
            rows += properties.rows_of(cell, replicate, draws, {label: reading})
    return pd.DataFrame(rows).loc[:, [*properties.REPLICATE_COLUMNS, *properties.ROW_COLUMNS]]


def _failing(summary: pd.DataFrame) -> set[tuple[str, str]]:
    """The ``(cell, clause)`` pairs that fail, by the study's own checks."""
    return {
        (str(row["cell"]), name)
        for _, row in summary.iterrows()
        for name, check in properties.CHECKS[str(row["property"])].items()
        if not check(row)
    }


def test_a_calibrated_run_passes_every_gate() -> None:
    summary = properties.summarize_properties(_synthetic())
    assert set(summary["property"]) == set(study.FAMILIES)
    assert len(summary) == 8 + 8 + 4 + 4
    assert summary["passed"].all() and summary["property_passed"].all()
    wide = summary.set_index(["property", "cell"])["coverage"]
    cell = "O1_ate_lower__measured"
    for family, level in properties.LEVELS.items():
        assert wide[family, cell] == pytest.approx(level, abs=2e-3)
    s5 = summary.loc[summary["cell"] == "S5_z0_upper__default"].iloc[0]
    assert (s5["refusal_rate"], s5["refusal_rate_draws"], s5["replicates"]) == (0.05, 1_000, 950)
    assert set(summary.loc[summary["property"] == study.LOW_FAMILY, "role"]) == {"control"}


@pytest.mark.parametrize(
    ("options", "clause"),
    [
        ({"refused": 0.13}, "refusal rate"),
        ({"outside": 0.10}, "in-scope share"),
        ({"bias": 0.5}, "coverage band"),
        ({"bias": 0.5}, "coverage floor"),
        ({"bias": -0.9}, "coverage below the band"),
        ({"bias": 1.0}, "coverage above the band"),
    ],
)
def test_each_gate_fails_on_its_own_fault(options: dict[str, Any], clause: str) -> None:
    rows = _synthetic(**options)
    summary = properties.summarize_properties(rows)
    failing = _failing(summary)
    assert clause in {name for _, name in failing}
    if "bias" not in options:
        assert {name for _, name in failing} == {clause}
    red = set(summary.loc[~summary["passed"], "cell"])
    assert red == {cell for cell, _ in failing}
    # The rules that the failure accounting reads give the same verdicts.
    ctx = pf.module_context(study.STUDY, rows, summary, {}, properties)
    wrong = pf.differential(summary, ctx, module=properties)
    assert wrong.empty, wrong.to_string()


def refusal_witness_rows() -> list[pd.DataFrame]:
    """The rows that bind the refusal clause: S5 refusing none of its draws, then 13%.

    ``clause-binding-reasons.csv`` names this function: no kind of the property differential
    changes the ``refusal`` text, so only rows built for the clause make it decide.
    """
    return [_synthetic(refused=share) for share in (0.0, 0.13)]


def test_the_refusal_clause_is_bound_by_its_witness_rows() -> None:
    with pf.reduced(study.STUDY) as cheap:
        frames = refusal_witness_rows()
        family, clause = study.DEFAULT_FAMILY, "refusal rate"
        assert pf.decides_both_ways(properties, cheap, frames, family, clause) == []
        assert pf.decides_both_ways(properties, cheap, frames[:1], family, clause)


@pytest.mark.parametrize("column", ["covered_975", "covered_850", "covered_995"])
def test_a_missing_flag_stops_the_summary(column: str) -> None:
    """A missing flag would count as a miss, which the low control asks for."""
    rows = _synthetic(200)
    rows.loc[rows["cell"] == "O1_ate_lower__measured", column] = math.nan
    with pytest.raises(rules.HarnessMismatch, match=f"lacks a {column} flag"):
        properties.summarize_properties(rows)


def test_the_confused_levels_pass_the_band_alone() -> None:
    """Why the paired check is there: a 0.975 limit read as 0.95 stays inside the band."""
    rows = _synthetic(10_000, confused=True)
    summary = properties.summarize_properties(rows)
    assert {name for _, name in _failing(summary)} == {"paired levels"}
    assert not summary.loc[summary["property"] == study.DEFAULT_FAMILY, "passed"].any()
    ctx = pf.module_context(study.STUDY, rows, summary, {}, properties)
    assert pf.differential(summary, ctx, module=properties).empty


def test_the_declared_rules_agree_with_the_summary_under_every_perturbation() -> None:
    rows = _synthetic(200)
    with pf.reduced(study.STUDY) as cheap:
        for kind in (*pf.PERTURBATIONS, *pf.extra_perturbations(rows)):
            moved = pf.perturbed(rows, kind, alpha=cheap.margins.alpha)
            summary = properties.summarize_properties(moved)
            ctx = pf.module_context(cheap, moved, summary, {}, properties)
            wrong = pf.differential(summary, ctx, module=properties)
            assert wrong.empty, (kind, wrong.to_string())


def test_a_lost_draw_costs_every_family_of_its_cell() -> None:
    rows = _synthetic()
    names = [f"{study.DEFAULT_FAMILY}/{cell}" for cell in set(rows["cell"]) if cell[:2] == "O1"]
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
    gone = stamped["cell"].str.startswith("O1") & (stamped["replicate"] == 17)
    stamped = stamped.loc[~gone].reset_index(drop=True)
    pf.reconcile(stamped, record)
    summary = properties.summarize_properties(stamped)
    accounting = pf.property_accounting(
        stamped, record, summary, record=study.STUDY, module=properties
    )
    o1 = accounting.loc[accounting["cell"].str.startswith("O1")]
    assert set(o1["property"]) == set(study.FAMILIES)
    assert set(accounting["cell"]) == set(o1["cell"])
    default = o1.loc[o1["property"] == study.DEFAULT_FAMILY]
    assert {"coverage band", "refusal rate", "in-scope share", "paired levels"} <= set(
        default["leg"]
    )
    assert (o1["failed"] == 1).all() and o1["gate_passed"].all()


# ----------------------------------------------------------------------------- the run's keys


def test_no_sample_is_read_twice() -> None:
    assert pilot.repeated_law(study.STUDY) is None
    # The control: an earlier study's cell read under its own seeds is a repeat.
    cell = "S1"
    assert pilot.earlier_seeds(cell) and pilot.earlier_seeds(cell) == pilot.earlier_seeds(cell)
    own = set(pilot.own_seeds(study.STUDY, cell))
    assert len(own) == pilot.PILOT_DRAWS[cell] + pilot.MOST_DRAWS[cell] + 4_000
    assert not own & pilot.earlier_seeds(cell)
    assert {c for cells, _ in pilot.LAWS.values() for c in cells} == set(study.CELLS)


def test_two_shards_hold_every_key_once() -> None:
    whole = properties.shard_payloads(None)
    parts = [properties.shard_payloads((index, 2)) for index in (1, 2)]
    assert len(whole) == sum(properties.PROPERTY_REPLICATES.values())
    assert sorted(parts[0] + parts[1]) == sorted(whole)
    for part in parts:
        counts = Counter(key[0] for key in part)
        assert counts == {cell: n // 2 for cell, n in properties.PROPERTY_REPLICATES.items()}
    files = [RUN.checkpoint_files(4, shard) for shard in ((1, 2), (2, 2))]
    primary = 4 * len(study.SCENARIOS)
    assert len(files[0]) == 2 * len(study.CELLS)
    assert len(files[1]) == 2 * len(study.CELLS) + primary
    assert set(files[0]) | set(files[1]) == set(RUN.checkpoint_files(4, None))
    assert not set(files[0]) & set(files[1])


# --------------------------------------------------------------------------------- the sizing


def _predictive(share: float, draws: int, planned: int, passes: Any) -> float:
    """The probability that a share's exact interval passes, given ``share`` of ``draws``.

    The planned count is binomial, with the share integrated over its posterior under a uniform
    prior.
    """
    counts = np.arange(planned + 1)
    low = np.where(counts > 0, beta_quantile(0.005, counts, planned - counts + 1), 0.0)
    high = np.where(counts < planned, beta_quantile(0.995, counts + 1, planned - counts), 1.0)
    allowed = counts[passes(low, high)]
    if not allowed.size:
        return 0.0
    levels = np.linspace(0.0025, 0.9975, 200)
    p = beta_quantile(levels, share * draws + 1, (1.0 - share) * draws + 1)
    inside = stats.binom.cdf(allowed.max(), planned, p) - stats.binom.cdf(
        allowed.min() - 1, planned, p
    )
    return float(np.mean(inside))


def pass_probabilities(plan: dict[str, int]) -> dict[str, float]:
    """The probability that each family passes at the planned draws of each cell."""
    table = pd.read_csv(pilot.PILOT_CSV).set_index("end")
    stored = pilot.stored_draws()
    out = dict.fromkeys((*study.FAMILIES, "refusals", "in scope", "paired", "primary"), 1.0)
    low, high = properties.DEFAULT_BAND
    gates = {
        study.DEFAULT_FAMILY: lambda a, b: (a >= low) & (b <= high),
        study.UPPER_FAMILY: lambda a, b: a >= properties.UPPER_FLOOR,
        study.LOW_FAMILY: lambda a, b: b < low,
        study.HIGH_FAMILY: lambda a, b: a > high,
    }
    for end in study.GATED_ENDS:
        draws, row = stored[end], table.loc[end]
        planned = plan[end.split("_", 1)[0]]
        kept = int(row["draws"] - row["refused"])
        for strength in study.STRENGTHS:
            change = {}
            if strength == "default":
                change = {"bias_change": row["bias_change"], "factor": row["se_ratio_factor"]}
            covered = {}
            read = len(draws) + kept
            for level in study.READS[strength]:
                at = f"{strength}_{level:g}"
                carried = pilot.expected_coverage(
                    end, draws, row[f"intercept_{at}"], row[f"slope_{at}"], **change
                )
                covered[level] = (carried * len(draws) + row[f"covered_{at}"]) / read
            for family, level in properties.LEVELS.items():
                if level in covered:
                    out[family] *= _predictive(covered[level], read, planned, gates[family])
            gain = covered[study.MEASURED_LEVEL] - covered[study.DEFAULT_LEVEL]
            out["paired"] *= _predictive(gain, read, planned, lambda a, b: a > 0.0)
            # The two strengths refuse together and share their scope, so they pass together.
        bound = properties.refusal_bound(end)
        reported = planned
        if end.startswith("S5"):
            refused = 4_000 - len(draws) + row["refused"]
            total = 4_000 + int(row["draws"])
            out["refusals"] *= _predictive(
                refused / total, total, planned, lambda a, b, bound=bound: b < bound
            )
            reported = round(planned * len(draws) / 4_000)
        else:
            assert row["refused"] == 0 and len(draws) == 4_000
            out["refusals"] *= _predictive(
                0.0, 4_000 + int(row["draws"]), planned, lambda a, b, bound=bound: b < bound
            )
        out["in scope"] *= _predictive(
            row["in_scope"] / kept, kept, reported, lambda a, b: a >= properties.IN_SCOPE_FLOOR
        )
        if not end.startswith("S5"):
            error = (draws["estimate"] - draws["truth"]).to_numpy(dtype=float)
            bias = error.mean() / error.std(ddof=1) + row["bias_change"]
            half = stats.norm.ppf(0.995) / math.sqrt(study.PRIMARY_REPLICATES)
            spread = math.sqrt(
                1 / study.PRIMARY_REPLICATES + 1 / len(draws) + row["bias_change_se"] ** 2
            )
            edge = study.STUDY.margins.standardized_bias - half
            out["primary"] *= stats.norm.cdf((edge - bias) / spread) - stats.norm.cdf(
                (-edge - bias) / spread
            )
            ratio = draws["std_error"].mean() / error.std(ddof=1) * row["se_ratio_factor"]
            assert 0.90 < ratio < 1.10, (end, ratio)
    return out


def test_the_run_passes_with_probability_at_least_90_percent() -> None:
    chances = pass_probabilities(properties.PROPERTY_REPLICATES)
    joint = float(np.prod(list(chances.values())))
    assert joint >= JOINT_FLOOR, (joint, chances)
    # The control of the calculation: at 2,000 draws the band alone fails too often.
    assert (
        np.prod(list(pass_probabilities(dict.fromkeys(study.CELLS, 2_000)).values())) < JOINT_FLOOR
    )


def test_the_pilot_reads_every_end_at_both_strengths() -> None:
    table = pd.read_csv(pilot.PILOT_CSV)
    assert tuple(table["end"]) == study.END_NAMES
    assert (
        dict(zip(table["end"].str.split("_").str[0], table["draws"], strict=True))
        == pilot.PILOT_DRAWS
    )
    assert np.isfinite(table.drop(columns="end").to_numpy(dtype=float)).all()


def test_the_expected_coverage_is_the_stored_one() -> None:
    """At the measured strengths and level, the calculation gives what the earlier study stored."""
    table = pd.read_csv(pilot.PILOT_CSV).set_index("end")
    draws = pilot.stored_draws()
    assert set(draws) == set(study.END_NAMES)
    for end in study.GATED_ENDS:
        if "one_sided_limit" not in draws[end]:
            continue
        stored = draws[end]["limit_covers"].astype(float).mean()
        line = table.loc[end, ["intercept_measured_0.975", "slope_measured_0.975"]]
        found = pilot.expected_coverage(end, draws[end], *line)
        assert found == pytest.approx(stored, abs=2e-3), end


def test_the_expected_coverage_follows_a_shift() -> None:
    draws = pilot.stored_draws()
    lower, upper = "O1_ate_lower", "O1_ate_upper"
    plain = pilot.expected_coverage(lower, draws[lower], 1.645)
    # A lower limit misses when its center is too high, and an upper one when it is too low.
    assert pilot.expected_coverage(lower, draws[lower], 1.645, bias_change=0.3) < plain
    assert pilot.expected_coverage(lower, draws[lower], 1.645, factor=0.8) < plain
    plain = pilot.expected_coverage(upper, draws[upper], 1.645)
    assert pilot.expected_coverage(upper, draws[upper], 1.645, bias_change=0.3) > plain
