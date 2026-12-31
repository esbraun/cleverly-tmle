"""The replay controls of the X94 part D2 screen (``tests/studies/deep_ltmle_stack_screen.py``).

One draw at n = 300 with a two-member, two-epoch network is cached and replayed, which checks
the screen's three controls before any reading: the member average, the replay against the live
fits, and the null candidates against JS.  A non-null candidate and a foreign network key are the
deliberate-mutation witnesses: each must move or refuse.  The bins and the isotonic map are
checked on synthetic arrays, without a network.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from tests.studies import deep_ltmle_stack as study
from tests.studies import deep_ltmle_stack_pilot as pilot
from tests.studies import deep_ltmle_stack_screen as screen
from tests.unit._torch_support import import_torch

N = 300
SMALL = {"n_networks": 2, "max_epochs": 2, "d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16}


@pytest.fixture(scope="module")
def replayed(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    import_torch()
    cache = tmp_path_factory.mktemp("sd2-cache")
    screen.cache_draw(0, cache, n=N, network_params=SMALL)
    rows, report = screen.replay_draw(0, cache, "A", candidates=["Hlin"], controls=True)
    return {"cache": cache, "rows": rows, "report": report}


@pytest.mark.torch
class TestTheReplayControls:
    def test_the_members_average_to_the_cached_ensemble(self, replayed: dict[str, Any]) -> None:
        draw = screen.load_draw(screen.draw_path(replayed["cache"], 0))
        assert draw["meta"]["n_members"] == 2 and draw["meta"]["n"] == N
        for sets in draw["folds"]:
            mean = screen._member_mean([sets["m0"], sets["m1"]])
            for name in screen.PREDICTION_FIELDS:
                gap = np.max(np.abs(getattr(mean, name) - getattr(sets["ens"], name)))
                assert gap <= screen.MEMBER_TOL
            # The members differ, so the average is not one member read twice.
            assert np.max(np.abs(sets["m0"].q_regimen - sets["m1"].q_regimen)) > 1e-6

    def test_the_replayed_live_arms_equal_the_live_fits(self, replayed: dict[str, Any]) -> None:
        report = replayed["report"]
        expected = {f"{a}/{t}" for a in screen.LIVE_ARMS for t in study.TARGETS}
        assert set(report["replay"]) == expected
        assert report["max_replay_gap"] <= screen.REPLAY_TOL
        live = json.loads(screen.live_path(replayed["cache"], 0).read_text())
        assert all(row["error"] == "" for row in live)

    def test_the_null_candidates_equal_js(self, replayed: dict[str, Any]) -> None:
        report = replayed["report"]
        assert len(report["null"]) == len(screen.NULL_CONTROLS) * len(study.TARGETS)
        assert report["max_null_gap"] <= screen.REPLAY_TOL

    def test_a_live_candidate_moves_the_estimate(self, replayed: dict[str, Any]) -> None:
        by = {(row["arm"], row["target"]): row for row in replayed["rows"]}
        gaps = [abs(by[("Hlin", t)]["estimate"] - by[("JS", t)]["estimate"]) for t in study.TARGETS]
        assert max(gaps) > 1e-6

    def test_the_rows_carry_the_pilot_columns_and_the_readings(
        self, replayed: dict[str, Any]
    ) -> None:
        row = next(r for r in replayed["rows"] if r["arm"] == "KS")
        assert {"estimate", "q_n1", "wratio_n1", "r2", "r2_n5", "d4_n1", "icgap_var"} <= set(row)
        # Under the declared true mechanism the exact remainder is zero at every node.
        assert all(abs(r["r2"]) < 1e-12 for r in replayed["rows"] if r["arm"] == "KS")

    def test_a_foreign_network_key_is_refused(self, replayed: dict[str, Any]) -> None:
        draw = screen.load_draw(screen.draw_path(replayed["cache"], 0))
        draw["meta"]["network_key"] = "0" * 64
        frame = screen.base.sample(N, screen.screen_seed(0))
        with screen.replayed_networks(draw), pytest.raises(RuntimeError, match="network key"):
            study.fit_arm("JS", frame, screen.screen_fit_seed(0))


class TestTheBins:
    def test_equal_count_bins_merge_a_bin_without_a_root(self) -> None:
        x = np.arange(400.0)
        outcome = np.where(x < 300, 0.3, 0.0)  # the top quarter's mean outcome is 0
        edges = screen.bin_edges(x, np.ones_like(x), outcome, 4)
        assert edges.tolist() == pytest.approx([99.75, 199.5])

    def test_a_small_kish_bin_merges(self) -> None:
        x = np.arange(400.0)
        weights = np.ones_like(x)
        weights[300] = 20.0  # the top bin's Kish size is 119**2 / 499, about 28
        edges = screen.bin_edges(x, weights, np.full(400, 0.4), 4)
        assert len(edges) == 2

    def test_ties_share_a_bin(self) -> None:
        x = np.repeat([0.0, 1.0], 200)
        edges = screen.bin_edges(x, np.ones_like(x), np.full(400, 0.4), 4)
        index = np.searchsorted(edges, x, side="right")
        assert len(set(index[x == 0.0])) == 1 and len(set(index[x == 1.0])) == 1

    def test_the_permuted_basis_permutes_the_at_risk_rows_only(self) -> None:
        weights = np.r_[np.linspace(1.0, 5.0, 50), np.zeros(10)]
        x = screen.node_x(weights, label="always", time=2, permuted=False)
        shuffled = screen.node_x(weights, label="always", time=2, permuted=True)
        assert sorted(shuffled[:50]) == pytest.approx(sorted(x[:50]))
        assert not np.allclose(shuffled[:50], x[:50]) and np.all(np.isneginf(shuffled[50:]))


class TestTheIsotonicMap:
    def test_end_blocks_reach_kish_size_30(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.uniform(size=400)
        y = (rng.uniform(size=400) < x).astype(float)
        mapped = screen.isotonic_map(x, y)
        order = np.argsort(x)
        values = mapped(x[order])
        assert np.all(np.diff(values) >= -1e-12)
        assert np.sum(values == values[0]) >= 30 and np.sum(values == values[-1]) >= 30
        assert mapped(np.array([-1.0, 2.0])).tolist() == [values[0], values[-1]]

    def test_the_map_is_cross_fitted(self) -> None:
        x = np.linspace(0.0, 1.0, 200)
        y = (x > 0.5).astype(float)
        assignment = np.arange(200) % 2
        at_risk = np.ones(200, dtype=bool)
        mapped, _ = screen._cross_fitted(x, None, y, at_risk, assignment, np.ones(200))
        # Fold 0's rows read fold 1's map: flipping a fold-0 outcome leaves them unchanged.
        flipped = y.copy()
        flipped[0] = 1.0
        again, _ = screen._cross_fitted(x, None, flipped, at_risk, assignment, np.ones(200))
        assert np.array_equal(again[assignment == 0], mapped[assignment == 0])


def test_the_screen_streams_are_disjoint_from_the_pilot() -> None:
    draws = range(200)
    mine = {screen.screen_seed(r) for r in draws} | {screen.screen_fit_seed(r) for r in draws}
    mine |= {screen.screen_law_seed(r) for r in draws}
    theirs = {pilot.pilot_seed(r) for r in range(study.EXTENSION_DRAWS)}
    theirs |= {pilot.pilot_fit_seed(r) for r in range(study.EXTENSION_DRAWS)}
    theirs |= {pilot.law_seed(r) for r in range(study.EXTENSION_DRAWS)}
    assert len(mine) == 3 * len(draws) and not mine & theirs


def test_the_stage_arms() -> None:
    assert screen.stage_arms("A") == ["JI", "JS", "JS0", "KS", "Hlin", "H2", "H4", "ISO"]
    stage_b = screen.stage_arms("B", ["H4", "ISO"])
    assert {"JSn", "JSn-H4", "KS-H4", "XH-H4", "JSn-ISO", "KS-ISO", "ISO-shuf"} <= set(stage_b)
    assert all(screen.SCREEN_ARMS[label].base in study.ARMS for label in screen.SCREEN_ARMS)


def test_the_cache_refuses_a_path_in_the_repository() -> None:
    with pytest.raises(SystemExit, match="outside the repository"):
        screen.main(["cache", "--cache", str(study.ROOT / "sd2-cache"), "--n", "300"])


def test_one_bin_is_the_shipped_fluctuation() -> None:
    """The node patch takes every argument the library passes, and one bin changes nothing.

    At visit 2 a row of weight 0 disagrees with every weighted follower of one regimen, so
    dropping the observation weights on the way changes the solve.
    """
    from cleverly.longitudinal import LTMLE
    from tests.unit.test_positive_weight_nodes import PANEL, _est, _sample

    frame = _sample()
    shipped = _est(LTMLE).fit(frame, **PANEL)
    with screen.strata_fluctuation(1):
        patched = _est(LTMLE).fit(frame, **PANEL)
    for result in (shipped, patched):
        fit = result.fits["a @ t=2"]
        step = next(step for step in fit.steps if step.time == 2)
        live = step.trained_on & (fit.obs_weights > 0.0)
        assert step.trained_on.sum() > live.sum() > 0
        # Every follower with weight is event-free, so the shared solve has nothing to move.
        assert step.fluctuation.n_iter == 0
        assert not step.initial[live].any() and not step.targeted[live].any()
    assert [(e.psi, e.inference) for e in patched.estimates.values()] == [
        (e.psi, e.inference) for e in shipped.estimates.values()
    ]
