"""Test 18 of X54 (l) plan 5.8: the sequential looks of the S-l2 and S-l3 property runs.

(a) pins the boundaries by numerical integration; (b) are deterministic witnesses on
constructed moments, each failing under a named wrong implementation; (c) checks that the clause
bounds are the moments' delta-method bounds recomputed from per-look blocks.
"""

from __future__ import annotations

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


def test_losses_decide_by_the_looks_own_allowance() -> None:
    """11 losses at 1,000 and 25 at 3,000 is not red at 3,000; 31 at 3,000 is red there."""
    within = _path(lambda n: _records(n), lost=lambda n: {1_000: 11, 2_000: 21}.get(n, 25))
    assert within[0].decision == seq.OPEN
    assert seq.locked(within).decision == seq.PASS
    assert seq.locked(within).look == 3_000
    over = _path(lambda n: _records(n), lost=lambda n: {1_000: 11, 2_000: 21}.get(n, 31))
    assert seq.locked(over).decision == seq.FAIL
    assert seq.locked(over).look == 3_000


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
        licensed=lambda stem: True,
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
                by_cell.get(record["cell"]) or looks._empty_row(),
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


def test_licensing_refuses_an_undeclared_cell() -> None:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    rows = {
        (fit, name, sizes, e.name)
        for fit, name, sizes, _, e in designs.declared_cells(designs.S_L2)
    }
    table = pd.DataFrame(sorted(rows), columns=["fit", "design", "sizes", "estimand"])
    table["licensed"] = table["sizes"] == "equal40"
    gate = looks.licensing(table, designs.S_L2)
    first = table.iloc[0]
    assert gate(looks.stem_of(first.fit, first.design, first.estimand, "equal40", 20))
    assert not gate(looks.stem_of(first.fit, first.design, first.estimand, "unequal40", 20))
    with pytest.raises(ValueError, match="no declared licensing"):
        looks.licensing(table.iloc[1:], designs.S_L2)


def test_pilot_costs_sum_a_keys_configurations_per_draw() -> None:
    from tests.studies import few_cluster_longitudinal_looks as looks

    timing = pd.DataFrame(
        {
            "design": "d",
            "sizes": "equal40",
            "clusters": [4, 4, 6],
            "fit": ["a", "b", "a"],
            "replicates": 400,
            "cpu_seconds": [400.0, 800.0, 200.0],
        }
    )
    assert looks.pilot_costs(timing) == {("d", "equal40", 4): 3.0, ("d", "equal40", 6): 0.5}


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
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks
    from tests.studies import few_cluster_longitudinal_msm as msm

    root = tmp_path_factory.mktemp("constructed")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(designs, "key_rows", _constructed_rows)
        patch.setattr(designs, "audit_rows", lambda rows, below: pd.DataFrame({"replicate": [0]}))
        looks.run_key(
            REPLAY_KEY, spec=msm.S_L3, output=root / "out", scratch=root / "scratch",
            licensed=lambda cell: "_log-" not in cell,
        )  # fmt: skip
    return root / "out"


def _differences(directory: Path, licensed=lambda cell: "_log-" not in cell) -> list[str]:
    from tests.studies import few_cluster_longitudinal_looks as looks
    from tests.studies import few_cluster_longitudinal_msm as msm

    return looks.replay_differences(REPLAY_KEY, directory, spec=msm.S_L3, licensed=licensed)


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


def test_the_replay_reads_the_declared_licensing(constructed: Path) -> None:
    assert any(
        d.startswith("licensed") or "looks differ" in d
        for d in _differences(constructed, licensed=lambda cell: True)
    )
