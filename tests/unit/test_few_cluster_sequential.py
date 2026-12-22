"""Test 18 of X54 (l) plan 5.8: the sequential looks of the S-l2 and S-l3 property runs.

(a) pins the boundaries by numerical integration; (b) are deterministic witnesses on
constructed moments, each failing under a named wrong implementation; (c) checks that the clause
bounds are the moments' delta-method bounds recomputed from per-look blocks.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from tests.studies import few_cluster_moments as fm
from tests.studies import few_cluster_sequential as seq

ARMS = (fm.POSITIVE_ARM, fm.CONTROL_ARM)


def _records(
    n: int,
    *,
    bias: float = 0.0,
    sc: float = 1.0,
    si: float = 0.5,
    coverage: float = 0.95,
    start: int = 0,
) -> pd.DataFrame:
    """``n`` constructed draws: errors at the normal quantiles (sd 1) shifted by ``bias``, a
    constant cluster SE ``sc`` and IID SE ``si``, and the first ``coverage`` share covered."""
    e = norm.ppf((np.arange(n) + 0.5) / n) + bias
    hits = np.zeros(n)
    hits[: round(coverage * n)] = 1.0
    frame = pd.DataFrame(
        {
            "cell": "c",
            "replicate": np.arange(start, start + n),
            "truth": 0.0,
            "estimate": e,
        }
    )
    for arm, se in ((fm.POSITIVE_ARM, sc), (fm.CONTROL_ARM, si)):
        frame[f"std_error__{arm}"] = se
        frame[f"withheld__{arm}"] = 0
        frame[f"covered__{arm}"] = hits
        frame[f"rejected__{arm}"] = 0.0
        frame[f"half_width__{arm}"] = 1.0
    return frame


def _row(records: pd.DataFrame) -> dict[str, float]:
    moments = fm.combine([fm.moments(records, arms=ARMS, audit=0)], blocks=False)
    return moments.drop(columns=["cell"]).iloc[0].to_dict()


def _path(make, *, licensed: bool = True, lost=lambda look: 0) -> list[seq.Decision]:
    return [
        seq.decide(_row(make(look)), look=look, lost=lost(look), licensed=licensed)
        for look in seq.LOOKS
    ]


# ------------------------------------------------------------------------------------- (a)


def test_boundaries_hold_the_pass_error() -> None:
    assert (seq.Z_INTERIM, seq.Z_FAIL) == (3.89, 3.29)
    assert seq.final_z() == pytest.approx(seq.Z_FINAL, abs=0.002)
    assert seq.pass_probability(seq.Z_FINAL) == pytest.approx(seq.PASS_ERROR, abs=0.0002)
    # The fixed-R level would exceed the error over five looks.
    assert seq.pass_probability(float(norm.isf(seq.PASS_ERROR))) > seq.PASS_ERROR


# ------------------------------------------------------------------------------------- (b)


def test_final_g1_between_the_fixed_and_the_sequential_level_reads_red() -> None:
    """Catches the fixed-R level (2.576) at the final look."""
    n = seq.LOOKS[-1]

    def lower(hits: int, z: float) -> float:
        return seq.coverage_bound({f"hits__{fm.POSITIVE_ARM}": hits}, n, z).toward_pass

    hits = next(
        h for h in range(7000, 8000) if lower(h, 2.576) >= 0.90 and lower(h, seq.Z_FINAL) < 0.90
    )
    row = _row(_records(n, coverage=hits / n))
    assert seq.decide(row, look=n, lost=0, licensed=True).decision == seq.FAIL
    assert seq.imputed_pass(row, n, 0, 2.576, ("G1",))["G1"]


def test_a_verdict_locks_at_its_first_deciding_look() -> None:
    passed = seq.Decision(seq.PASS, 2_000, 0, 20, {})
    later = seq.Decision(seq.FAIL, 8_000, 0, 80, {})
    opened = seq.Decision(seq.OPEN, 1_000, 0, 10, {})
    assert seq.locked([opened, passed, later]) is passed


def test_a_configuration_with_one_undecided_cell_continues() -> None:
    passed = seq.Decision(seq.PASS, 1_000, 0, 10, {})
    assert seq.configuration_open({"a": passed, "b": None})
    assert not seq.configuration_open({"a": passed})


def test_a_clause_2_failure_fails_from_3000_only() -> None:
    path = _path(lambda n: _records(n, sc=1.6))
    assert [d.decision for d in path[:2]] == [seq.OPEN, seq.OPEN]
    assert path[2].decision == seq.FAIL


@pytest.mark.parametrize("bias", [0.30, -0.30])
def test_each_bias_half_fails_from_3000_only(bias: float) -> None:
    """Catches a sign error in either half of G2."""
    path = _path(lambda n: _records(n, bias=bias))
    assert [d.decision for d in path[:2]] == [seq.OPEN, seq.OPEN]
    verdict = seq.locked(path)
    assert verdict is not None
    assert verdict.decision == seq.FAIL
    assert verdict.look >= seq.FIRST_FAIL_LOOK


def test_clause_1_gates_on_a_licensed_law_only() -> None:
    licensed = _path(lambda n: _records(n, si=0.95), licensed=True)
    unlicensed = _path(lambda n: _records(n, si=0.95), licensed=False)
    assert seq.locked(licensed).decision == seq.FAIL
    assert seq.locked(unlicensed).decision == seq.PASS
    assert "C1_point" in unlicensed[0].statistics


def test_the_lost_share_decides_with_its_own_error_control() -> None:
    """Interim looks read exact bounds against 0.01: at most (0, 4, 10, 24) losses pass and at
    least 50 and 76 fail; the final look takes the registered allowance of 80 and no fewer."""
    healthy = {n: _row(_records(n, coverage=0.99)) for n in seq.LOOKS}

    def decision(look: int, lost: int) -> str:
        return seq.decide(healthy[look], look=look, lost=lost, licensed=True).decision

    for look, most in zip(seq.LOOKS[:4], (0, 4, 10, 24), strict=True):
        assert (decision(look, most), decision(look, most + 1)) == (seq.PASS, seq.OPEN)
    for look, least in ((3_000, 50), (5_000, 76)):
        assert (decision(look, least - 1), decision(look, least)) == (seq.OPEN, seq.FAIL)
    assert decision(2_000, 400) == seq.OPEN
    assert (decision(8_000, 80), decision(8_000, 81)) == (seq.PASS, seq.FAIL)


def test_the_g1_denominator_counts_lost_draws() -> None:
    """Coverage that clears the floor on the kept draws alone is red with 80 lost."""
    n, lost = 8_000, 80
    kept = _records(n - lost, coverage=0.912)
    row = _row(kept)
    assert seq._clears("G1", seq.coverage_bound(row, n - lost, seq.Z_FINAL).toward_pass)
    assert seq.decide(row, look=n, lost=lost, licensed=True).decision == seq.FAIL


@pytest.mark.parametrize(
    ("look", "wrong", "level", "direction"),
    [(1_000, 3.29, seq.Z_INTERIM, "toward_pass"), (3_000, 2.0, seq.Z_FAIL, "toward_fail")],
)
def test_an_interim_reading_between_two_levels_stays_open(
    look: int, wrong: float, level: float, direction: str
) -> None:
    """A coverage that a laxer pass or fail level would decide is still undecided."""

    def decides(hits: int, z: float) -> bool:
        bound = getattr(seq.coverage_bound({f"hits__{fm.POSITIVE_ARM}": hits}, look, z), direction)
        return bool(seq._clears("G1", bound)) == (direction == "toward_pass")

    hits = next(h for h in range(look) if decides(h, wrong) and not decides(h, level) and (
        direction == "toward_pass" or h > 0.85 * look
    ))  # fmt: skip
    row = _row(_records(look, coverage=hits / look))
    assert seq.decide(row, look=look, lost=0, licensed=True).decision == seq.OPEN


def test_the_ratio_imputation_takes_the_surviving_extremes() -> None:
    """Sixty lost draws at the largest surviving SE lift clause 2 over its ceiling; at the
    typical SE they would not."""
    n, lost = 8_000, 60
    records = _records(n - lost, sc=1.14, coverage=0.99)
    column = f"std_error__{fm.POSITIVE_ARM}"
    records.loc[0, column] = 12.0
    row = _row(records)
    assert seq.imputed_pass(row, n, 0, seq.Z_FINAL, ("C2",))["C2"]
    assert not seq.imputed_pass(row, n, lost, seq.Z_FINAL, ("C2",))["C2"]
    typical = seq._with_points(row, lost, 0.0, 1.14, 0.5)
    assert seq._clears("C2", seq.ratio_bound(typical, seq.Z_FINAL, paired=False).toward_pass)
    # Clause 1: a surviving large control SE lifts the paired ratio likewise.
    records = _records(n - lost, si=0.77, coverage=0.99)
    records.loc[0, f"std_error__{fm.CONTROL_ARM}"] = 9.0
    row = _row(records)
    assert seq.imputed_pass(row, n, 0, seq.Z_FINAL, ("C1",))["C1"]
    assert not seq.imputed_pass(row, n, lost, seq.Z_FINAL, ("C1",))["C1"]


def test_the_ratio_errors_carry_the_covariances() -> None:
    """The delta-method SEs against the influence functions, on SEs correlated with the squared
    error and with each other: dropping either covariance moves the SE by over 5%."""
    rng = np.random.default_rng(11)
    n = 4_000
    e = rng.standard_normal(n)
    sc = np.sqrt(0.5 + 0.5 * e**2)
    si = 0.5 * sc * rng.gamma(50, 1 / 50, n)
    records = _records(n)
    records["estimate"] = e
    records[f"std_error__{fm.POSITIVE_ARM}"] = sc
    records[f"std_error__{fm.CONTROL_ARM}"] = si
    row = _row(records)
    square = (e - e.mean()) ** 2
    parts = {
        False: (sc / sc.mean(), -square / (2 * square.mean())),
        True: (si / si.mean(), -sc / sc.mean()),
    }
    for paired, (one, other) in parts.items():
        bound = seq.ratio_bound(row, 2.0, paired=paired)
        half = math.log(bound.toward_pass / bound.point) / 2.0
        assert half == pytest.approx(float(np.std(one + other)) / math.sqrt(n), rel=1e-6)
        dropped = math.sqrt((np.var(one) + np.var(other)) / n)
        assert abs(dropped / half - 1.0) > 0.05


def test_heavy_tailed_standard_errors_pass_at_the_final_look_only() -> None:
    n = 1_000
    records = _records(n, coverage=0.99)
    column = f"std_error__{fm.POSITIVE_ARM}"
    records[column] = np.where(np.arange(n) % 2, 0.95, 1.05)
    calm = _row(records)
    values = records[column].to_numpy()
    assert seq.se_kurtosis(calm) == pytest.approx(1.0)
    assert seq.decide(calm, look=n, lost=0, licensed=True).decision == seq.PASS
    # The pilot's flag holds a cell whose own draws have not shown the tail.
    assert seq.decide(calm, look=n, lost=0, licensed=True, heavy=True).decision == seq.OPEN
    assert seq.decide(calm, look=n, lost=0, licensed=True, heavy=True, final=True).decision == (
        seq.decide(calm, look=n, lost=0, licensed=True, final=True).decision
    )
    # Its own draws hold it too: one SE of 6 clears every bound but reads a kurtosis over 20.
    records.loc[3, column] = 6.0
    values = records[column].to_numpy()
    tail = _row(records)
    centred = values - values.mean()
    assert seq.se_kurtosis(tail) == pytest.approx(np.mean(centred**4) / np.mean(centred**2) ** 2)
    assert seq.heavy_tailed(tail)
    assert all(seq.imputed_pass(tail, n, 0, seq.Z_INTERIM, seq.COMPONENTS).values())
    assert seq.decide(tail, look=n, lost=0, licensed=True).decision == seq.OPEN


def test_imputed_legs_read_at_the_looks_level() -> None:
    """A bias near the interim edge passes complete-case but not with losses at the extremes."""
    n = 1_000
    row = _row(_records(n, bias=0.10))
    assert seq.imputed_pass(row, n, 0, seq.Z_INTERIM, ("G2+",))["G2+"]
    assert not seq.imputed_pass(row, n, 10, seq.Z_INTERIM, ("G2+",))["G2+"]
    assert seq.imputed_pass(row, n, 10, 1.0, ("G2+",))["G2+"]


def test_a_cell_at_095_passes_at_the_first_look() -> None:
    path = _path(lambda n: _records(n, coverage=0.95))
    assert path[0].decision == seq.PASS


# ------------------------------------------------------------------------------------- (c)


def test_clause_bounds_are_the_delta_method_bounds_from_the_look_blocks() -> None:
    rng = np.random.default_rng(5)
    frames = []
    for start, stop in zip((0, *seq.LOOKS[:-1]), seq.LOOKS[:2], strict=False):
        part = _records(stop - start, start=start)
        part[f"std_error__{fm.POSITIVE_ARM}"] = rng.gamma(20, 0.05, stop - start)
        part[f"std_error__{fm.CONTROL_ARM}"] = rng.gamma(20, 0.03, stop - start)
        part["estimate"] = rng.normal(0.0, 1.0, stop - start)
        frames.append(part)
    blocks = [fm.moments(f, arms=ARMS, audit=0) for f in frames]
    whole = pd.concat(frames, ignore_index=True)
    joined = fm.combine(blocks, blocks=False).drop(columns=["cell"]).iloc[0].to_dict()
    direct = _row(whole)
    z = seq.Z_INTERIM
    level = 1.0 - 2.0 * float(norm.sf(z))
    for paired, reader in ((False, fm.se_ratio), (True, fm.paired_ratio)):
        bound = seq.ratio_bound(joined, z, paired=paired)
        expected = reader(direct, level)
        assert bound.toward_pass == pytest.approx(expected.high, rel=1e-9)
        assert bound.toward_fail == pytest.approx(expected.low, rel=1e-9)
        assert math.isfinite(bound.point)


# ---------------------------------------------------------------------------------- (d), (e)

KEY = ("k2_l2_censored_end", "equal40", 4)
SMALL_LOOKS = (3, 6)


def _run(tmp: Path) -> dict:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    return looks.run_key(
        KEY,
        spec=designs.S_L2,
        output=tmp / "out",
        scratch=tmp / "scratch",
        gates=lambda stem: looks.Gate(),
        looks=SMALL_LOOKS,
        stream="probe",
    )


def test_a_run_killed_before_its_state_write_resumes_with_the_same_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.studies import few_cluster_longitudinal_looks as looks

    whole = _run(tmp_path / "whole")
    real, calls = looks._write_state, []

    def dying(path: Path, state: dict) -> None:
        calls.append(state["look"])
        if len(calls) == 2:
            raise KeyboardInterrupt
        real(path, state)

    monkeypatch.setattr(looks, "_write_state", dying)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path / "killed")
    assert not (tmp_path / "killed" / "out" / "done").exists()
    monkeypatch.setattr(looks, "_write_state", real)
    # A second copy, restored without its first slice, starts over to the same result.
    shutil.copytree(tmp_path / "killed", tmp_path / "partial")
    (tmp_path / "partial" / "scratch" / "slice-000000.json").unlink()
    assert repr(_run(tmp_path / "partial")) == repr(whole)
    # Compared as text: an unreadable cell's statistics are NaN, which never equals itself.
    assert repr(_run(tmp_path / "killed")) == repr(whole)
    for name in ("property-looks.csv", "property-lost.csv"):
        parts = [(tmp_path / run / "out" / name).read_text() for run in ("whole", "killed")]
        assert parts[0] == parts[1]
    moments = [
        pd.read_parquet(tmp_path / run / "out" / "property-moments.parquet")
        for run in ("whole", "killed")
    ]
    pd.testing.assert_frame_equal(*moments)


def test_a_keys_decisions_equal_a_recomputation_from_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows are refitted whole, so the slices, the block sums and the lost counts are all
    checked; slices of two draws put several in each look interval."""
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    monkeypatch.setattr(looks, "SLICE", 2)
    state = _run(tmp_path)
    rows = designs.key_rows(KEY, stream="probe", replicates=SMALL_LOOKS[-1])
    wide = fm.wide(rows, arms=looks.ARM_NAMES)
    lost = pd.DataFrame(rows.attrs["lost"], columns=list(designs.LOST_COLUMNS))
    name, sizes, clusters = KEY
    stems = looks.stems_by_fit(KEY, designs.S_L2)
    assert {r["cell"] for r in state["records"]} == {c for cells in stems.values() for c in cells}
    for look in SMALL_LOOKS:
        moments = fm.moments(wide.loc[wide["replicate"] < look], arms=looks.ARM_NAMES, audit=0)
        by_cell = moments.drop(columns=["block"]).set_index("cell").to_dict("index")
        missed = lost.loc[lost["replicate"] < look]
        for record in (r for r in state["records"] if r["look"] == look):
            count = sum(
                looks.stem_of(r.fit, name, r.estimand, sizes, clusters) == record["cell"]
                if r.estimand
                else record["cell"] in stems[r.fit]
                for r in missed.itertuples()
            )
            again = seq.decide(
                by_cell.get(record["cell"]) or looks.empty_row(),
                look=look,
                lost=count,
                licensed=True,
                final=look == SMALL_LOOKS[-1],
            )
            assert (again.decision, again.lost) == (record["decision"], record["lost"])
            for statistic, value in again.statistics.items():
                assert record[statistic] == pytest.approx(value, rel=1e-9, abs=1e-12, nan_ok=True)
    kept = pd.read_parquet(tmp_path / "out" / "property-moments.parquet")
    audit = pd.read_parquet(tmp_path / "out" / "property-audit-rows.parquet")
    assert set(kept["block"]) == {0, 2} or set(kept["block"]) == {0}
    assert set(audit["replicate"]) <= set(range(SMALL_LOOKS[-1]))


def test_reshift_recentres_the_se_powers() -> None:
    records = _records(50)
    records[f"std_error__{fm.POSITIVE_ARM}"] = np.linspace(0.5, 2.0, 50)
    from tests.studies import few_cluster_longitudinal_looks as looks

    own = fm.moments(records, arms=ARMS, audit=0)
    moved = looks.reshift(own, pd.Series({"c": 0.3})).iloc[0]
    centred = np.linspace(0.5, 2.0, 50) - 0.3
    for k in range(1, 5):
        assert moved[f"pd{k}"] == pytest.approx(float((centred**k).sum()), rel=1e-10)
    assert moved["shift"] == 0.3


def _gate_table() -> pd.DataFrame:
    from tests.studies import few_cluster_longitudinal_designs as designs

    names = ["fit", "design", "sizes", "clusters", "estimand"]
    rows = [(*key, e.name) for *key, e in designs.declared_cells(designs.S_L2)]
    table = pd.DataFrame(rows, columns=names)
    return table.assign(
        gated=True, licensed=table["sizes"] == "equal40", heavy=False, deferred=False
    )


def test_the_gates_refuse_an_undeclared_cell_and_a_flag_that_is_not_one(tmp_path: Path) -> None:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    table = _gate_table()
    path = tmp_path / "gates.csv.gz"
    table.to_csv(path, index=False)
    gates = looks.gates_of(pd.read_csv(path), designs.S_L2)
    first = table.iloc[0]
    for sizes in ("equal40", "unequal40"):
        cell = looks.stem_of(first.fit, first.design, first.estimand, sizes, 20)
        assert gates(cell) == looks.Gate(gated=True, licensed=sizes == "equal40", heavy=False)
    with pytest.raises(ValueError, match="no declared gate"):
        looks.gates_of(table.iloc[1:], designs.S_L2)
    with pytest.raises(ValueError, match="repeats"):
        looks.gates_of(pd.concat([table, table.iloc[:1]]), designs.S_L2)
    for bad in (math.nan, "no", 2):
        wrong = table.iloc[:1].assign(licensed=pd.Series([bad], dtype=object))
        with pytest.raises(ValueError, match="not a flag"):
            looks.gates_of(wrong, designs.S_L2)


STEP_RULE = "ey_regimen[rule]"


def _step_table() -> pd.DataFrame:
    """``_gate_table`` with step rows on one size law, on which the in-sample rule mean joins."""
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    pair = ("k1_l2_none_end", "unequal40_step")
    step = looks.declared(designs.S_L2, looks.step_keys(designs.S_L2, [pair]))
    joined = (step["family"] == "ltmle_in_sample") & (step["estimand"] == STEP_RULE)
    step = step[list(looks.CELL_NAMES)].assign(
        gated=joined, licensed=joined, heavy=False, deferred=False
    )
    return pd.concat([_gate_table(), step], ignore_index=True)


def test_step_rows_add_the_keys_of_the_families_they_gate() -> None:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    spec, table = designs.S_L2, _step_table()
    keys = looks.property_keys(spec, table)
    own = designs.keys(spec)
    assert keys[: len(own)] == own
    # The cross-fitted ladder's counts of 4 and 5 gate nothing there.
    ladder = designs.LADDERS["ltmle_in_sample"]
    assert keys[len(own) :] == [("k1_l2_none_end", "unequal40_step", c) for c in ladder]
    gates = looks.gates_of(table, spec)
    fits = {f"ltmle_in_sample_{m}" for m in designs.MECHANISMS}
    for key in keys[len(own) :]:
        stems = looks.stems_by_fit(key, spec, gates)
        assert {fit for fit, cells in stems.items() if cells} == fits
        assert all(STEP_RULE in cell for cells in stems.values() for cell in cells)
        assert looks.excluded(key, spec, gates) == {}  # every regimen stays in the fit
    cells = looks.study_cells(spec, table)
    assert int(cells["sizes"].eq("unequal40_step").sum()) == len(fits) * len(ladder)


def test_malformed_step_and_deferral_rows_are_refused() -> None:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    table = _step_table()
    mine = (table["sizes"] == "unequal40_step") & table["gated"]
    first = table.index[mine][0]

    def refused(match: str, frame: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match=match):
            looks.gates_of(frame, designs.S_L2)

    def change(rows: object, **values: bool) -> pd.DataFrame:
        out = table.copy()
        out.loc[rows, list(values)] = list(values.values())
        return out

    refused("no declared gate", table.drop(index=first))
    refused("some counts or mechanisms only", change(first, gated=False))
    known = mine & (table["fit"] == "ltmle_in_sample_known")
    refused("some counts or mechanisms only", change(known, gated=False))
    refused("only where clause 1 is licensed", change(first, licensed=False))
    refused("not gated", change(table.index[~table["gated"]][0], deferred=True))
    refused("no declared cell", table.replace({"sizes": {"unequal40_step": "unequal40-step"}}))
    refused("not a flag", table.astype({"deferred": object}).assign(deferred=math.nan))
    # A whole estimate can leave.
    assert looks.gates_of(change(mine, gated=False), designs.S_L2)


def test_a_step_key_draws_its_own_stream_and_reads_the_licensed_estimate_only(
    tmp_path: Path,
) -> None:
    from tests.studies import clustered_panel_laws as law
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    spec = designs.S_L2
    key, fit = ("k1_l2_none_end", "unequal40_step", 10), "ltmle_in_sample_known"
    scaled = ("k1_l2_none_end", "unequal40", 10)

    def gates(cell: str) -> looks.Gate:
        if "_step__" in cell:
            return looks.Gate(gated=cell.startswith(fit) and STEP_RULE in cell)
        return looks.Gate(gated="adverse" not in cell)

    assert looks.stream_of(scaled) == "property"
    looks.run_key(
        key, spec=spec, output=tmp_path / "o", scratch=tmp_path / "s", gates=gates, looks=(3,)
    )
    state = json.loads((tmp_path / "o" / looks.STATE).read_text())
    assert state["stamp"]["stream"] == "property-step"
    assert state["stamp"]["stream"] not in ("pilot", "step", "property")
    cell = looks.stem_of(fit, key[0], STEP_RULE, key[1], 10)
    assert list(state["verdicts"]) == [cell]
    # The scaled key's gates leave the adverse rule out of the step fit, and nothing else.
    moments = pd.read_parquet(tmp_path / "o" / "property-moments.parquet").set_index("cell")
    kept = [e.name for e in spec.estimands(key[0]) if "adverse" not in e.name]
    assert set(moments.index) == {looks.stem_of(fit, key[0], e, key[1], 10) for e in kept}
    # The estimates are those of the step latent's draws, seeded by the step key.
    seeds = [designs.draw_seed(key[0], key[1], 10, r, "property-step", spec.seed) for r in range(3)]
    design, total = law.DESIGNS_BY_NAME[key[0]], 0.0
    for replicate, seed in enumerate(seeds):
        frame = law.draw(design, 10, "unequal40", seed, latent="step")
        rows, _ = designs.fit_rows(
            fit, design, "unequal40", 10, replicate, frame, requested=3, exclude=("adverse",)
        )
        total += next(
            row["estimate"]
            for row in rows
            if STEP_RULE in row["cell"] and row["cell"].endswith("__t_reference")
        )
    assert moments.loc[cell, "psi_sum"] == pytest.approx(total, rel=1e-12)
    # What the scaled key's gates say is part of the step key's declaration.
    other = lambda c: looks.Gate(gated="_step__" not in c or gates(c).gated)  # noqa: E731
    assert looks.gates_digest(key, spec, other) != looks.gates_digest(key, spec, gates)


def test_a_deferred_regimen_stays_in_the_fit_with_the_same_estimates(tmp_path: Path) -> None:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    key = ("k1_l2_none_end", "equal40", 10)

    def moments(deferred: bool) -> pd.DataFrame:
        def gates(cell: str) -> looks.Gate:
            return looks.Gate(deferred=deferred and "adverse" in cell)

        assert looks.excluded(key, designs.S_L2, gates) == {}
        here = tmp_path / str(deferred)
        looks.run_key(
            key, spec=designs.S_L2, output=here, scratch=tmp_path / "s", gates=gates, looks=(3,)
        )
        return pd.read_parquet(here / "property-moments.parquet")

    pd.testing.assert_frame_equal(moments(True), moments(False))
    digests = {
        looks.gates_digest(key, designs.S_L2, lambda c, d=d: looks.Gate(deferred=d))
        for d in (True, False)
    }
    assert len(digests) == 2


def test_a_removed_regimen_leaves_the_cells_and_the_fit() -> None:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    key = ("k1_l2_none_end", "equal40", 10)
    fit = "ltmle_in_sample_known"

    def gates(cell: str) -> looks.Gate:
        return looks.Gate(gated=not (cell.startswith(fit) and "adverse" in cell))

    assert looks.excluded(key, designs.S_L2, gates) == {fit: ("adverse",)}
    kept = looks.stems_by_fit(key, designs.S_L2, gates)
    whole = looks.stems_by_fit(key, designs.S_L2)
    assert set(whole[fit]) - set(kept[fit]) == {c for c in whole[fit] if "adverse" in c}
    assert {f: v for f, v in kept.items() if f != fit} == {
        f: v for f, v in whole.items() if f != fit
    }
    with pytest.raises(ValueError, match="gated in part"):
        looks.excluded(key, designs.S_L2, lambda c: looks.Gate("ate_regimen[adverse vs n" not in c))
    # The others' rows are those of the whole fit, and nothing is recorded lost.
    fits = (fit, "ltmle_in_sample_estimated")
    left = {fit: ("adverse",)}
    all_rows = designs.key_rows(key, stream="probe", replicates=2, fits=fits)
    some = designs.key_rows(key, stream="probe", replicates=2, fits=fits, exclude=left)
    assert not some.attrs["lost"]
    gone = all_rows["cell"].str.startswith(fit) & all_rows["cell"].str.contains("adverse")
    columns = ["cell", "replicate", "estimate", "std_error", "covered", "withheld"]
    pd.testing.assert_frame_equal(
        some[columns], all_rows.loc[~gone, columns].reset_index(drop=True), rtol=1e-12
    )


def test_pilot_costs_sum_a_keys_expected_seconds() -> None:
    from tests.studies import few_cluster_longitudinal_looks as looks

    timing = pd.DataFrame(
        {
            "design": "d",
            "sizes": "equal40",
            "clusters": [4, 4, 6],
            "fit": ["a", "b", "a"],
            "replicates": 400,
            "cpu_seconds": [400.0, 800.0, 200.0],
            "share": [1.0, 0.125, 0.5],
        }
    )
    assert looks.pilot_costs(timing) == {
        ("d", "equal40", 4): 8_000 + 2_000.0,
        ("d", "equal40", 6): 2_000.0,
    }


def test_a_machine_failure_is_not_a_lost_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    from tests.studies import few_cluster_longitudinal_designs as designs

    def out_of_memory(*_: object, **__: object) -> None:
        raise MemoryError

    spec = dataclasses.replace(designs.S_L2, fit_rows=out_of_memory)
    with pytest.raises(MemoryError):
        designs.key_rows(("k1_l2_none_end", "equal40", 10), stream="probe", replicates=1, spec=spec)


def test_a_non_finite_estimate_is_never_a_pass() -> None:
    row = _row(_records(3_000)) | {"nonfinite": 1.0}
    assert seq.decide(row, look=1_000, lost=0, licensed=True).decision == seq.OPEN
    assert seq.decide(row, look=3_000, lost=0, licensed=True).decision == seq.FAIL


# ------------------------------------------------------------------------------ the replay

REPLAY_KEY = ("k1_lc_none_end", "equal40", 10)
#: Per configuration of the constructed run: the coverage, the share of fits lost whole, and the
#: share of draws on which the first coefficient alone is lost.
SCRIPT = {
    "ltmle_in_sample_estimated_identity": (0.96, 0.0, 0.0),  # passes at the first look
    "ltmle_in_sample_estimated_log": (0.913, 0.0, 0.0),  # runs past the first fail look
    "ltmle_in_sample_estimated_logit": (0.80, 0.0, 0.0),  # fails at 3,000
    "ltmle_cross_fitted_estimated_identity": (0.96, 0.03, 0.0),  # fails on lost fits
    "ltmle_cross_fitted_estimated_log": (0.96, 0.002, 0.002),  # passes with some lost
    "ltmle_cross_fitted_estimated_logit": (0.96, 0.0, 0.03),  # one cell fails on its losses
}


def _gates(cell: str):
    from tests.studies import few_cluster_longitudinal_looks as looks

    return looks.Gate(licensed="_log-" not in cell)


def _constructed_rows(key, *, first=0, replicates, fits, **_: object) -> pd.DataFrame:
    """Arm rows of the scripted configurations, a function of the draw index alone."""
    from tests.studies import few_cluster_longitudinal_looks as looks
    from tests.studies import few_cluster_longitudinal_msm as msm

    draws = np.arange(first, replicates)
    frames, lost, cpu = [], [], []
    for number, fit in enumerate(msm.FITS):
        if fit not in fits:
            continue
        coverage, whole, single = SCRIPT[fit]
        cells = looks.stems_by_fit(key, msm.S_L3)[fit]
        names = [e.name for e in msm.S_L3.estimands(key[0])]
        table = np.stack([np.random.default_rng([number, int(r)]).random(24) for r in draws])
        gone = table[:, 0] < whole
        record = dict(zip(("design", "sizes", "clusters"), key, strict=True))
        for position, (cell, name) in enumerate(zip(cells, names, strict=True)):
            alone = (table[:, 1] < single) & ~gone if position == 0 else np.zeros_like(gone)
            keep = ~(gone | alone)
            lost += [
                {"fit": fit, **record, "replicate": int(r), "error": "e", "estimand": name}
                for r in draws[alone]
            ]
            error = norm.ppf(table[keep, 2 + position])
            covered = table[keep, 10 + position] < coverage
            for arm in looks.ARM_NAMES:
                spread = 0.5 if arm == fm.CONTROL_ARM else 1.0
                frames.append(
                    pd.DataFrame(
                        {
                            "cell": f"{cell}__{arm}",
                            "replicate": draws[keep],
                            "truth": 0.0,
                            "estimate": error,
                            "std_error": spread * (0.9 + 0.2 * table[keep, 16 + position]),
                            "withheld": 0,
                            "covered": covered.astype(int),
                            "rejected": 0,
                            "half_width": 2.0,
                        }
                    )
                )
        lost += [
            {"fit": fit, **record, "replicate": int(r), "error": "e", "estimand": ""}
            for r in draws[gone]
        ]
        cpu += [{"fit": fit, "replicate": int(r), "cpu_seconds": 0.0} for r in draws]
    out = pd.concat(frames, ignore_index=True)
    out.attrs.update(lost=lost, cpu=cpu)
    return out


@pytest.fixture(scope="module")
def constructed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A whole five-look run of the driver on constructed draws."""

    root = tmp_path_factory.mktemp("constructed")
    with pytest.MonkeyPatch.context() as patch:
        _drive(patch, root)
    return root / "out"


def _drive(patch: pytest.MonkeyPatch, root: Path, gates=_gates, rows=_constructed_rows) -> None:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks
    from tests.studies import few_cluster_longitudinal_msm as msm

    patch.setattr(designs, "key_rows", rows)
    patch.setattr(designs, "audit_rows", lambda rows, below: pd.DataFrame({"replicate": [0]}))
    looks.run_key(
        REPLAY_KEY, spec=msm.S_L3, output=root / "out", scratch=root / "scratch", gates=gates
    )


def _stop_after(patch: pytest.MonkeyPatch, looks_done: int) -> None:
    """Kill the driver once ``looks_done`` looks have written their state."""
    from tests.studies import few_cluster_longitudinal_looks as looks

    real = looks._write_state

    def dying(path: Path, state: dict) -> None:
        if state["look"] > looks_done:
            raise KeyboardInterrupt
        real(path, state)

    patch.setattr(looks, "_write_state", dying)


def _differences(directory: Path, gates=_gates) -> list[str]:
    from tests.studies import few_cluster_longitudinal_looks as looks
    from tests.studies import few_cluster_longitudinal_msm as msm

    return looks.replay_differences(REPLAY_KEY, directory, spec=msm.S_L3, gates=gates)


def test_the_committed_record_replays_every_verdict(constructed: Path) -> None:
    ran = pd.read_csv(constructed / "key.csv").set_index("fit")["replicates"]
    # The script stops the configurations at different looks, so the replay reads every kind.
    assert ran["ltmle_in_sample_estimated_identity"] == 1_000
    assert ran["ltmle_in_sample_estimated_log"] > 3_000
    assert ran["ltmle_in_sample_estimated_logit"] == 3_000
    assert ran["ltmle_cross_fitted_estimated_identity"] == 3_000
    assert ran["ltmle_cross_fitted_estimated_logit"] == 3_000
    stored = pd.read_csv(constructed / "property-looks.csv")
    assert set(stored["decision"]) == {seq.PASS, seq.FAIL, seq.OPEN}
    assert _differences(constructed) == []


def _tamper(name: str, change) -> object:
    def apply(directory: Path) -> None:
        path = directory / name
        if path.suffix == ".parquet":
            change(pd.read_parquet(path)).to_parquet(path, index=False)
        else:
            change(pd.read_csv(path)).to_csv(path, index=False)

    return apply


def _flip(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[frame.index[frame["decision"] == seq.FAIL][0], "decision"] = seq.PASS
    return frame


def _uncover(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[frame.index[frame["block"] == 1][0], f"hits__{fm.POSITIVE_ARM}"] -= 1
    return frame


@pytest.mark.parametrize(
    ("tamper", "names"),
    [
        (_tamper("property-looks.csv", _flip), "decision"),
        (_tamper("property-looks.csv", lambda f: f.iloc[1:]), "looks differ"),
        (_tamper("property-looks.csv", lambda f: f.assign(G1_point=f["G1_point"] + 1e-6)), "G1"),
        (_tamper("property-moments.parquet", _uncover), "G1_point"),
        (_tamper("property-moments.parquet", lambda f: f.loc[f["block"] != 2]), "differ"),
        (_tamper("property-lost.csv", lambda f: f.iloc[1:]), "kept and lost"),
        (
            _tamper("property-moments.parquet", lambda f: f.assign(rid1=f["rid1"] + 1)),
            "miss the count",
        ),
        (lambda d: (d / "property-audit-rows.parquet").unlink(), "audit rows"),
        (_tamper("key.csv", lambda f: f.assign(replicates=f["replicates"] + 1)), "ran"),
    ],
)
def test_a_record_that_its_moments_do_not_support_is_caught(
    constructed: Path, tmp_path: Path, tamper, names: str
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(constructed, copy)
    tamper(copy)
    assert names in " ".join(_differences(copy))


def test_the_replay_reads_the_declared_gates(constructed: Path) -> None:
    from tests.studies import few_cluster_longitudinal_looks as looks

    assert _differences(constructed, gates=lambda cell: looks.Gate())
    assert _differences(
        constructed, gates=lambda c: looks.Gate(licensed="_log-" not in c, heavy=True)
    )


def test_a_restart_under_another_declaration_is_refused(tmp_path: Path) -> None:
    """The state, the slices alone, and the finished key each carry the declaration."""
    from tests.studies import few_cluster_longitudinal_looks as looks

    other = lambda cell: looks.Gate()  # noqa: E731
    with pytest.MonkeyPatch.context() as patch:
        _stop_after(patch, 1)
        with pytest.raises(KeyboardInterrupt):
            _drive(patch, tmp_path)
    with pytest.MonkeyPatch.context() as patch, pytest.raises(ValueError, match="gates differ"):
        _drive(patch, tmp_path, gates=other)
    shutil.copytree(tmp_path / "scratch", tmp_path / "stateless" / "scratch")
    (tmp_path / "stateless" / "scratch" / looks.STATE).unlink()
    with pytest.MonkeyPatch.context() as patch, pytest.raises(ValueError, match="stamp differ"):
        _drive(patch, tmp_path / "stateless", gates=other)
    with pytest.MonkeyPatch.context() as patch:
        _drive(patch, tmp_path)
    with pytest.MonkeyPatch.context() as patch, pytest.raises(ValueError, match="gates differ"):
        _drive(patch, tmp_path, gates=other)


@pytest.mark.parametrize("name", ["slice-000400.parquet", "slice-000000.json", "audit.parquet"])
def test_a_partly_restored_key_starts_over_to_the_same_record(
    constructed: Path, tmp_path: Path, name: str
) -> None:
    from tests.studies import few_cluster_longitudinal_looks as looks

    with pytest.MonkeyPatch.context() as patch:
        _stop_after(patch, 2)
        with pytest.raises(KeyboardInterrupt):
            _drive(patch, tmp_path)
    (tmp_path / "scratch" / name).unlink()
    with pytest.MonkeyPatch.context() as patch:
        _drive(patch, tmp_path)
    for published in (looks.LOOKS_FILE, "property-lost.csv", "key.csv"):
        assert (tmp_path / "out" / published).read_text() == (constructed / published).read_text()
    assert _differences(tmp_path / "out") == []


def test_draws_that_vanish_without_a_record_stop_the_run(tmp_path: Path) -> None:
    def leaky(key, **kwargs: object) -> pd.DataFrame:
        rows = _constructed_rows(key, **kwargs)
        kept = rows.loc[rows["replicate"] != 7].reset_index(drop=True)
        kept.attrs = rows.attrs
        return kept

    with pytest.MonkeyPatch.context() as patch, pytest.raises(RuntimeError, match="999 kept"):
        _drive(patch, tmp_path, rows=leaky)


def test_a_key_killed_inside_its_first_slice_never_reads_another_declarations_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row checkpoints are written before any state: rows drawn under other gates, another
    commit or another bound are not picked up."""
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    seen: list[Path] = []

    def killed(*_: object, checkpoint: Path, **__: object) -> pd.DataFrame:
        seen.append(checkpoint)
        raise KeyboardInterrupt

    def start(gates=_gates) -> Path:
        with pytest.MonkeyPatch.context() as patch, pytest.raises(KeyboardInterrupt):
            _drive(patch, tmp_path, gates=gates, rows=killed)
        return seen[-1]

    first = start()
    assert start() == first  # the same declaration resumes its own rows
    others = {start(lambda cell: looks.Gate())}
    with monkeypatch.context() as patch:
        patch.setattr(looks, "_commit", lambda: "another")
        others.add(start())
    with monkeypatch.context() as patch:
        patch.setitem(designs.G_BOUNDS, "estimated", (1e-8, 1.0))
        others.add(start())
    assert first not in others and len(others) == 3


def test_the_driver_leaves_a_removed_regimen_out_of_the_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    fit, real, asked = "ltmle_in_sample_known", designs.key_rows, []

    def recording(*args: object, **kwargs: object) -> pd.DataFrame:
        asked.append(kwargs["exclude"])
        return real(*args, **kwargs)

    monkeypatch.setattr(designs, "key_rows", recording)
    looks.run_key(
        ("k1_l2_none_end", "equal40", 10), spec=designs.S_L2, output=tmp_path / "out",
        scratch=tmp_path / "scratch", looks=(3,), stream="probe",
        gates=lambda cell: looks.Gate(gated=not (cell.startswith(fit) and "adverse" in cell)),
    )  # fmt: skip
    assert asked == [{fit: ("adverse",)}]
    cells = pd.read_parquet(tmp_path / "out" / "property-moments.parquet")["cell"]
    adverse = cells[cells.str.contains("adverse")]
    assert len(adverse) and not adverse.str.startswith(fit).any()


def test_a_property_shard_refuses_a_changed_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    monkeypatch.setattr(looks, "_commit", lambda: "abc+changes")
    timing = pd.DataFrame(
        [(*key, "f", 400, 1.0, 1.0) for key in designs.keys(designs.S_L2)],
        columns=["design", "sizes", "clusters", "fit", "replicates", "cpu_seconds", "share"],
    )
    with pytest.raises(RuntimeError, match="clean"):
        looks.run_shard(
            designs.S_L2, shard=0, shards=1, output=Path("o"), scratch=Path("s"), timing=timing,
            table=pd.DataFrame(),
        )  # fmt: skip
