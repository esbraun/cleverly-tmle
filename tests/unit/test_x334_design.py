"""Design review before a draw. External diagnostic samples are optional in CI."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.studies import x334_design as design
from tests.studies import x334_fits as fits
from tests.studies import x334_gates as gates
from tests.studies import x334_nested as nested
from tests.studies import x334_parts as parts
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.properties import ratio_intervals
from tests.studies.mtp_boundary_pilot import CELLS, pilot_seed


@pytest.mark.parametrize("slug", fits.RECORDS)
def test_from_resampled_pilots(slug: str, tmp_path: Path) -> None:
    directory = os.environ.get("X334_PILOTS")
    if not directory:
        pytest.skip("Design review needs the external diagnostic fit tables")
    cache = Path(os.environ.get("X334_DESIGN_CACHE", str(tmp_path)))
    table = design.project(slug, Path(directory), cache)
    print(table.to_string(index=False))
    assert table.probability.between(0, 1).all()
    summary = table.iloc[-1]
    if summary.gate == "available_joint":
        assert slug == fits.m.STUDY.slug
        print("Awaiting the remaining LTMLE boundary diagnostics")
    if summary.probability < 0.9:
        print("Return to the plan owner before a registered draw")
        print(table[table.probability < 1].to_string(index=False))
    assert summary.probability <= table.probability.min()


@pytest.mark.parametrize("slug", fits.RECORDS)
def test_independent_draw_streams(slug: str) -> None:
    settings = list(fits.cells(slug))
    seeds = [spec.seed(i) for spec in settings for i in (0, 1)]
    assert len(seeds) == len(set(seeds))
    assert min(seeds) > np.iinfo(np.uint32).max
    assert not set(seeds).intersection(pilot_seed(cell, i) for cell in CELLS for i in range(1000))


def test_exact_count_inversion_at_both_coverage_edges() -> None:
    for k in (3723, 3724, 3895, 3896):
        bounds = clopper_pearson(k, 4000, confidence_level=0.99)
        assert design.floor(k, 4000) == (bounds.low >= 0.92)
        assert design.ceiling(k, 4000) == (bounds.high <= 0.98)


def test_nested_multiplicities_preserve_the_paired_percentiles() -> None:
    rng = np.random.default_rng(19)
    x = rng.normal(size=40)
    se = np.exp(x * 0.2)
    draws = rng.integers(40, size=(3, 83))
    result = nested.intervals(x, se, draws, 342, replicates=295)
    for i, indices in enumerate(draws):
        direct = ratio_intervals(
            pd.DataFrame(
                {"estimate": x[indices], "truth": 0.0, "std_error": se[indices], "n": 100}
            ),
            replicates=295,
            confidence_level=0.99,
            seed=342,
            bound=10.0,
        )
        for j, key in enumerate(("se_ratio", "efficiency_empirical", "efficiency_reported")):
            np.testing.assert_allclose(
                result[j, :, i], [direct[key].low, direct[key].high], rtol=1e-12
            )


def test_unflagged_count_and_supported_count_are_distinct() -> None:
    d = pd.DataFrame(
        {
            "rep": np.arange(4000),
            "estimate": np.linspace(-1, 1, 4000),
            "truth": 0.0,
            "flag": False,
            "label": "experimental",
            "lost": 0,
            "se": 1.0,
            "reported": 1.0,
            "parts": True,
            "lower": -1.0,
            "upper": 1.0,
            "lo": -1.0,
            "hi": 1.0,
        }
    )
    d.loc[:1999, "label"] = "supported"

    def result(cell: str, suffix: str) -> dict[str, Any]:
        return next(x for x in gates.extra(cell, d, len(d)) if x["cell"] == cell + suffix)

    assert result("multinode_rule", "__supported")["passed"]
    d.loc[5, "lost"] = 1
    assert not result("multinode_rule", "__supported")["passed"]
    assert result("policy_pair", "__unflagged")["count"] == 3999
    d.loc[0, "parts"] = False
    assert not result("multinode_rule", "__parts")["passed"]
    d.loc[2000:, "reported"] = 3.0
    assert not result("multinode_policy", "__length")["passed"]


def test_a_supported_band_shortfall_cannot_hide_in_the_whole_family() -> None:
    d = pd.DataFrame(
        {"rep": np.arange(5000), "lost": 0, "label": "experimental", "shown": True, "base": True}
    )
    d.loc[:1999, "label"] = "supported"
    d.loc[:199, "shown"] = False
    checks = {r["cell"]: r["passed"] for r in gates.extra(gates.BAND, d, len(d))}
    assert checks[gates.BAND + "__reported"]
    assert not checks[gates.BAND + "__supported"]


def test_controls_do_not_get_credit_for_losses() -> None:
    rows = pd.DataFrame(
        {
            "replicate": np.arange(3700),
            "withheld": 0,
            "interval_scale": "skew_t",
            "none_covered": np.arange(3700) < 3600,
            "plain_covered": np.arange(3700) < 3600,
        }
    )
    assert not any(row["passed"] for row in gates.contrast("two_stochastic", rows, 4000))
    rows.loc[0, "interval_scale"] = "mover"
    with pytest.raises(ValueError):
        gates.contrast("two_stochastic", rows, 4000)


def test_cancellation_requires_shared_credit(monkeypatch: pytest.MonkeyPatch) -> None:
    pieces = [(0, 1, np.array([1.0, 0.0]), 0.9), (1, -1, np.array([1.0, 0.0]), 0.9)]
    arm = SimpleNamespace(splits=(), population=SimpleNamespace(nodes=(0, 1), weights=np.ones(2)))
    monkeypatch.setattr(parts, "groups", lambda a, b: pieces)
    assert parts.variance(arm, arm) > 0
    assert parts.variance(arm, arm, plain=True) == 0


def test_largest_cut_cannot_split_a_tie() -> None:
    order = np.array([2.0, 2.0, 1.0])
    assert parts.reach(order, np.ones(3), np.array([0.0, 1.0, 1.0])) == 0
    assert parts.reach(order, np.ones(3), np.array([0.0, np.nan, 1.0])) == pytest.approx(1.95)


def test_flag_and_parts_on_a_nonzero_fit() -> None:
    spec = next(x for x in fits.cells(fits.c.STUDY.slug) if x.label == "half_hidden")
    data = fits.sample(spec.label, pilot_seed(spec.label, 0))
    e, _ = fits.fitted(*data)
    assert e._hidden > 0 and parts.verify(e)
    assert not parts.verify(fits.bare(e))


def test_boundary_handoff_reuses_saved_fits_and_rejects_a_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from tests.studies import mtp_boundary_pilot as handoff

    cell = CELLS[0]
    stored = pd.DataFrame(
        [
            {"cell": cell, "seed": pilot_seed(cell, i), "rep": i, "seconds": 1.0, "lost": 1}
            for i in range(373)
        ]
    )
    stored.to_parquet(tmp_path / f"{cell}.parquet")
    args = ["pilot", cell, str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*args, "--shard", "1"])
    monkeypatch.setattr(handoff, "draw", lambda *args: pytest.fail("repeated draw"))
    handoff.main()
    assert (tmp_path / f"{cell}-1.ndjson").stat().st_size == 0
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="First missing draw 373"):
        handoff.main()
    stored.loc[372, "seed"] += 1
    stored.to_parquet(tmp_path / f"{cell}.parquet")
    with pytest.raises(ValueError, match="Invalid or duplicate draw 372"):
        handoff.main()


def test_shard_refuses_another_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.studies import x334_driver as runner

    slug = fits.c.STUDY.slug
    monkeypatch.setattr(runner, "identity", lambda *args: {"study": slug, "revision": "new"})
    (tmp_path / "0").mkdir()
    (tmp_path / "0" / "manifest.json").write_text('{"revision":"old"}')
    with pytest.raises(ValueError, match="Wrong shard manifest 0"):
        runner.collect(tmp_path, slug)


def test_flagged_share_is_an_upper_bound_on_all_fits() -> None:
    n = 4000
    d = pd.DataFrame(
        {
            "rep": np.arange(n),
            "lost": 0,
            "flag": np.arange(n) < 1740,
            "label": "experimental",
            "truth": 0.0,
            "estimate": np.linspace(-1, 1, n),
            "reported": 1.0,
            "se": 1.0,
            "lower": -1.0,
            "upper": 1.0,
            "lo": -1.0,
            "hi": 1.0,
            "parts": True,
        }
    )
    rows = gates.extra("none_hidden", d, n)
    share = next(x for x in rows if x["cell"] == "none_hidden__flag_share")
    assert share["value"] < 0.45 < share["upper"]
    assert not share["passed"]
