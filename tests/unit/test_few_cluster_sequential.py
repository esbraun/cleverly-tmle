"""Test 18 of X54 (l) plan 5.8: the sequential looks of the S-l2 and S-l3 property runs.

(a) pins the boundaries by numerical integration; (b) are deterministic witnesses on
constructed moments, each failing under a named wrong implementation; (c) checks that the clause
bounds are the moments' delta-method bounds recomputed from per-look blocks.
"""

from __future__ import annotations

import math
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
    real = looks._write_state
    calls = {"n": 0}

    def dying(path: Path, state: dict) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        real(path, state)

    monkeypatch.setattr(looks, "_write_state", dying)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path / "killed")
    monkeypatch.setattr(looks, "_write_state", real)
    resumed = _run(tmp_path / "killed")
    assert resumed["records"] == whole["records"]
    assert resumed["verdicts"] == whole["verdicts"]
    assert resumed["lost"] == whole["lost"]


def test_a_keys_decisions_equal_a_recomputation_from_its_rows(tmp_path: Path) -> None:
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_looks as looks

    state = _run(tmp_path)
    chunks = sorted((tmp_path / "scratch").glob("look-*/chunk-*.parquet"))
    rows = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True)
    lost = pd.read_csv(tmp_path / "out" / "property-lost.csv")
    stems = looks.stems_by_fit(KEY, designs.S_L2)
    assert state["records"]
    for record in state["records"]:
        look = int(record["look"])
        upto = rows.loc[rows["replicate"] < look]
        moments = fm.from_rows(upto, arms=looks.ARM_NAMES)
        moments = fm.combine([moments], blocks=False)
        own = moments.loc[moments["cell"] == record["cell"]]
        row = own.drop(columns=["cell"]).iloc[0].to_dict() if len(own) else looks._empty_row()
        name, sizes, clusters = KEY
        missed = lost.loc[lost["replicate"] < look]
        count = sum(
            1
            for r in missed.itertuples()
            if (not isinstance(r.estimand, str) and record["cell"] in stems[r.fit])
            or (
                isinstance(r.estimand, str)
                and looks.stem_of(r.fit, name, r.estimand, sizes, clusters) == record["cell"]
            )
        )
        again = seq.decide(row, look=look, lost=count, licensed=True, final=look == SMALL_LOOKS[-1])
        assert again.decision == record["decision"]
        assert again.lost == record["lost"]
        assert again.statistics["G1_point"] == pytest.approx(record["G1_point"], nan_ok=True)
