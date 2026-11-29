"""Law H of the ``mtp-ratio-second-order`` study: its truth, ratio, influence function and oracles.

Each check is on the exact law, before any run.  The truth is checked twice, by doubling every
quadrature order and by an independent simulation of the law.  The ratio is checked by the change
of variables it encodes, with a non-trivial test function, so a wrong Jacobian, a dropped hold
or a mis-split piece fails.  The law's point is that the true log ratio is not quadratic in the
dose; a witness shows that, and that the continuous law of ``longitudinal-mtp`` is.
"""

from __future__ import annotations

import itertools
import json
from typing import Any

import numpy as np
import pytest

from tests.studies import longitudinal_mtp_common as continuous
from tests.studies import mtp_ratio_second_order_law as law
from tests.studies import mtp_ratio_second_order_read as reader
from tests.studies import mtp_ratio_second_order_run as runner

#: Histories ``(W1, W2, W3, A1)`` spanning the law: both W1, central and tail W2, both ends of
#: W3, low and high earlier doses.
HISTORIES = (
    (0.0, 0.0, 0.5, 3.0),
    (1.0, 1.0, 0.2, 2.0),
    (0.0, -1.0, 0.9, 4.0),
    (1.0, 2.5, 0.05, 1.0),
)


def _fine_rule(points: tuple[float, ...], order: int = 64) -> tuple[np.ndarray, np.ndarray]:
    base, weights = np.polynomial.legendre.leggauss(order)
    nodes, scaled = [], []
    for low, high in itertools.pairwise(sorted(set(points))):
        half = 0.5 * (high - low)
        nodes.append(low + half * (base + 1.0))
        scaled.append(half * weights)
    return np.concatenate(nodes), np.concatenate(scaled)


def test_the_truth_is_the_quadrature_and_stable_under_doubling_every_order() -> None:
    base = law.means_under(law.ORDERS)
    doubled = law.means_under(tuple(2 * k for k in law.ORDERS))  # type: ignore[arg-type]
    for label in law.LABELS:
        assert base[label] == pytest.approx(law.TRUTH[label], abs=1e-14), label
        assert abs(doubled[label] - base[label]) < 1e-10, label
    for label in law.MOVING:
        assert abs(law.contrast_truth(label)) > 0.015, label


def test_the_truth_matches_a_simulation_of_the_law() -> None:
    """Ten million units, drawn by the sampler's inverse distribution functions, an
    implementation independent of the quadrature's density.  Each plan's mean of the outcome
    regression at the moved dose lies within four Monte Carlo standard errors of the truth."""
    rng = np.random.default_rng(20261128)
    sums = dict.fromkeys(law.LABELS, 0.0)
    squares = dict(sums)
    total = 0
    for _ in range(10):
        n = 1_000_000
        w1 = rng.integers(0, 2, n).astype(float)
        w2 = rng.normal(size=n)
        w3 = rng.uniform(size=n)
        a1 = law.dose_draw(rng, 1, w1, w2, w3)
        l2 = rng.binomial(1, law.p_l2(w1, w2, w3, a1)).astype(float)
        a2 = law.dose_draw(rng, 2, w1, w2, w3, a1)
        for label in law.LABELS:
            q = law.outcome_mean(w1, w2, w3, a1, l2, law.MAPS[label](a2))
            sums[label] += float(q.sum())
            squares[label] += float(np.sum(q**2))
        total += n
    for label in law.LABELS:
        mean = sums[label] / total
        se = np.sqrt((squares[label] / total - mean**2) / total)
        assert abs(mean - law.TRUTH[label]) < 4.0 * se, label


def test_the_density_integrates_to_one() -> None:
    nodes, weights = _fine_rule((0.0, 1.5, 3.0, 4.5, 6.0))
    for w1, w2, w3, a1 in HISTORIES:
        for node in (1, 2):
            mass = float(np.sum(weights * law.dose_pdf(nodes, node, w1, w2, w3, a1)))
            assert mass == pytest.approx(1.0, abs=1e-12), (node, w1, w2, w3, a1)


@pytest.mark.parametrize("label", law.MOVING)
def test_the_ratio_is_the_change_of_variables_of_its_plan(label: str) -> None:
    """``E[r(A) f(A) | h] = E[f(d(A)) | h]`` for a test function that separates every piece.

    ``f(a) = sin(2a) + a`` is not constant on any piece, so a wrong Jacobian, a dropped hold
    above the cap or a moved piece reaching past the cap moves the left side.  The deliberate
    mutation drops the Jacobian of ``scale`` (or the hold of ``up``) and must fail.
    """
    points = (0.0, 0.5, 4.4, 5.0, 5.5, 6.0)
    nodes, weights = _fine_rule(points)
    move = law.MAPS[label]

    def f(a: np.ndarray) -> np.ndarray:
        return np.sin(2.0 * a) + a

    for history in HISTORIES:
        g = law.dose_pdf(nodes, 2, *history)
        r = law.node_ratio(label, nodes, *history)
        left = float(np.sum(weights * g * r * f(nodes)))
        right = float(np.sum(weights * g * f(move(nodes))))
        assert left == pytest.approx(right, abs=1e-10), history
        held = (move(nodes) == nodes).astype(float)
        # scale: the Jacobian 1 / 1.25 dropped; up: the hold above the cap dropped.
        mutated = held + law.FACTOR * (r - held) if label == "scale" else r - held
        wrong = float(np.sum(weights * g * mutated * f(nodes)))
        assert abs(wrong - right) > 1e-3, history


def test_the_true_log_ratio_is_not_quadratic_in_the_dose() -> None:
    """The witness of the law's purpose: on the moving region of ``scale``, the best quadratic
    in the dose leaves a root-mean-square residual above 0.03 at every history, while on the
    truncated-normal continuous law it is exact."""
    a = np.linspace(0.2, 4.39, 400)
    design = np.column_stack([np.ones_like(a), a, a**2])

    def residual(log_ratio: np.ndarray) -> float:
        coef = np.linalg.lstsq(design, log_ratio, rcond=None)[0]
        return float(np.sqrt(np.mean((log_ratio - design @ coef) ** 2)))

    for history in HISTORIES[:3]:
        assert residual(np.log(law.node_ratio("scale", a, *history))) > 0.03, history
    earlier = np.full_like(a, 3.0)
    mean = continuous.mean2(0.0, earlier, 1.0)
    location_scale = continuous._node_ratio("scale at 2", 2, a, mean, earlier)
    assert residual(np.log(location_scale)) < 1e-10


def test_the_influence_function_has_mean_zero() -> None:
    frame = law.sample(200_000, 20261129)
    for label in law.LABELS:
        values = law.eif(label, frame)
        assert abs(values.mean()) < 4.0 * values.std() / np.sqrt(len(values)), label


def test_the_first_regression_is_the_outcome_regression_averaged_over_the_dose() -> None:
    """The quadrature first regression against a simulation of ``A2`` and ``L2`` at fixed
    histories, within four Monte Carlo standard errors."""
    rng = np.random.default_rng(20261130)
    n = 400_000
    for w1, w2, w3, a1 in HISTORIES:
        a2 = law.dose_draw(rng, 2, np.full(n, w1), w2, w3, a1)
        l2 = rng.binomial(1, law.p_l2(w1, w2, w3, np.full(n, a1))).astype(float)
        for label in law.LABELS:
            q = law.outcome_mean(w1, w2, w3, a1, l2, law.MAPS[label](a2))
            exact = float(law.first_regression(label, w1, w2, w3, a1)[0])
            assert abs(q.mean() - exact) < 4.0 * q.std() / np.sqrt(n), (label, w1, w2, w3, a1)


def test_the_oracle_arm_reads_the_designs_it_assumes() -> None:
    """One H3 fit at n = 2,000: the oracles accept the route's designs, the node-1 ratio is one,
    the node-2 ratio tracks the exact one, and each contrast lands near its truth."""
    frame = runner.frame_for("pilot", 2_000, 0)
    result, _ = runner.fit("H3", frame)
    w1, w2, w3, a1, _, a2, _ = law._columns(frame)
    for label in law.MOVING:
        node1, node2 = runner._clever(result, label)
        true = law.node_ratio(label, a2, w1, w2, w3, a1)
        np.testing.assert_allclose(node1, 1.0, atol=1e-8)
        assert np.corrcoef(node2, true)[0, 1] > 0.99, label
        reached = true > 0.05
        assert float(np.median(np.abs(node2[reached] / true[reached] - 1.0))) < 0.1, label
        est = result[f"ate_regimen[{label} vs natural]"]
        assert abs(est.psi - law.contrast_truth(label)) < 4.0 * est.std_error, label


def test_every_arm_shares_each_draw_and_the_phases_are_disjoint() -> None:
    assert runner.seed("pilot", 2_000, 3) == runner.seed("pilot", 2_000, 3)
    top = reader.R_LADDER[-1]
    seeds = {runner.seed(p, n, r) for p in runner.PHASES for n in runner.SIZES for r in range(top)}
    assert len(seeds) == len(runner.PHASES) * len(runner.SIZES) * top


def test_a_fit_refuses_the_wrong_ensembles() -> None:
    old = {
        "width": 8,
        "grouped": True,
        "rows_per_code": 2,
        "attempted": ["lasso"],
        "failed": [],
        "names": ["lasso"],
    }
    new = {
        "width": 8,
        "grouped": True,
        "rows_per_code": 2,
        "attempted": ["lasso", "dose_second_order_c1"],
        "failed": ["dose_second_order_c1"],
    }
    node1 = {"width": 4, "attempted": ["lasso"], "failed": [], "names": ["lasso"]}
    runner.check_ensembles("H1", [node1, old])
    runner.check_ensembles("H2", [node1, new])  # a failed candidate fit still counts as present
    with pytest.raises(RuntimeError, match="lacks"):
        runner.check_ensembles("H2", [old, new])
    with pytest.raises(RuntimeError, match="holds"):
        runner.check_ensembles("H1", [new])
    with pytest.raises(RuntimeError, match="no node-2"):
        runner.check_ensembles("H4", [node1])
    with pytest.raises(RuntimeError, match="without unit groups"):
        runner.check_ensembles("H1", [node1, {**old, "grouped": False}])
    with pytest.raises(RuntimeError, match="do not pair"):
        runner.check_ensembles("H1", [node1, {**old, "rows_per_code": 1}])


def test_the_pre_change_arm_is_the_old_default_library() -> None:
    library = runner.pre_change_default().library
    assert library is not None
    names = tuple(name for name, _ in library)
    assert names == runner.PRE_CHANGE_LIBRARY


def _synthetic_run(
    directory: Any,
    *,
    h2_se_factor: float = 1.0,
    h1_cov: float = 0.0,
    h2_noise: float = 0.0,
    draws: int = 400,
) -> None:
    """Draws of every arm from a law whose remainder is second order: ``R`` has SD ``c / n``
    while ``P_n D0`` has SD ``s / sqrt(n)``, every SE is ``s / sqrt(n)`` and every curve is
    ``s^2``.  H2 is H3's copy with its SE scaled by ``h2_se_factor``; H1 adds ``h1_cov P_n D0``
    to its remainder, so a negative value puts its ``net`` below the oracle's, as the old
    default's is; H2 adds independent noise of SD ``h2_noise`` times ``s / sqrt(n)``.
    H4 and H5 are copies of H3."""
    s, c = 0.3, 1.5
    rng = np.random.default_rng(7)
    for n in runner.SIZES:
        rows = []
        for rep in range(draws):
            contrasts = {}
            for label in law.MOVING:
                pn = rng.normal(0.0, s / np.sqrt(n))
                remainder = rng.normal(0.0, c / n)
                extra = rng.normal(0.0, h2_noise * s / np.sqrt(n))
                contrasts[label] = {
                    "estimate": 0.02 + pn + remainder,
                    "se": s / np.sqrt(n),
                    "truth": 0.02,
                    "curve_var": s**2,
                    "pn_d0": pn,
                    "var_d0": s**2,
                    "ratio_max": 5.0,
                    "ratio_ess": 1300.0,
                    "extra": extra,
                }
            rows.append(
                {
                    "replicate": rep,
                    "n": n,
                    "phase": "full",
                    "commit": "abc1234ff",
                    "contrasts": contrasts,
                }
            )
        for arm in runner.ARMS:
            with open(directory / f"{arm}_n{n}.jsonl", "w") as handle:
                for row in rows:
                    line = json.loads(json.dumps(dict(row, arm=arm)))
                    for value in line["contrasts"].values():
                        if arm == "H2":
                            value["se"] *= h2_se_factor
                            value["estimate"] += value["extra"]
                        if arm == "H1":
                            value["estimate"] += h1_cov * value["pn_d0"]
                    handle.write(json.dumps(line) + "\n")


COUNTS = {(pair, n): 400 for pair in ("H123", "H45") for n in runner.SIZES}


def test_the_reading_passes_a_working_remedy_and_fails_a_low_standard_error(tmp_path: Any) -> None:
    good = tmp_path / "good"
    good.mkdir()
    _synthetic_run(good)
    result = reader.readings(good, COUNTS, "abc1234")
    assert result["decision"], [k for k, ok in result["pass"].items() if not ok]
    bad = tmp_path / "bad"
    bad.mkdir()
    _synthetic_run(bad, h2_se_factor=0.9)
    failed = {k for k, ok in reader.readings(bad, COUNTS, "abc1234")["pass"].items() if not ok}
    assert any(k.startswith("3 H2/H3") and "SE ratio" in k for k in failed)
    assert any(k.startswith("5 H2/H1") and "SE-ratio distance" in k for k in failed)


def test_reading_five_passes_a_remedy_when_the_old_default_sits_below_the_oracle(
    tmp_path: Any,
) -> None:
    """Design review B1: the old default's ``net`` is below the oracle's.  A remedy equal to the
    oracle passes reading 5, and the declared plan's form ``net(H2) - net(H1)`` would not."""
    _synthetic_run(tmp_path, h1_cov=-0.3)
    result = reader.readings(tmp_path, COUNTS, "abc1234")
    keys = [k for k in result["pass"] if k.startswith("5 ") and "net(H2)" in k]
    assert keys and all(result["pass"][k] for k in keys)
    stats = result["values"]["H2/H3 scale n=2000 stats"]
    old = reader.stats_of(
        reader._fields(
            [reader.load(tmp_path, "full", "H1", 2_000, 400, "abc1234")[r] for r in range(400)],
            "scale",
        ),
        2_000,
    )
    assert stats["X"]["net"] - old["net"] > reader.COMPARATIVE_MARGIN


def test_reading_five_fails_a_remedy_farther_from_the_oracle_than_the_old_default(
    tmp_path: Any,
) -> None:
    """H1 equal to the oracle and H2 with extra variance: reading 5's net part fails, and so
    does reading 1 at the noise that puts H2's net 0.05 above the oracle's."""
    _synthetic_run(tmp_path, h2_noise=0.35)
    failed = {k for k, ok in reader.readings(tmp_path, COUNTS, "abc1234")["pass"].items() if not ok}
    assert any(k.startswith("5 H2/H1") and "net(H2)" in k for k in failed)
    assert any(k.startswith("1 H2/H3") for k in failed)


def _scale_curve(
    directory: Any, arm: str, n: int, factor: float, *, se: float = 1.0, noise: float = 0.0
) -> None:
    """Scale an arm's curves by ``factor`` and SEs by ``se`` at size ``n``, and add independent
    estimate noise of SD ``noise`` times the SE."""
    path = directory / f"{arm}_n{n}.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    rng = np.random.default_rng(23)
    for line in lines:
        for value in line["contrasts"].values():
            value["curve_var"] *= factor
            value["estimate"] += rng.normal(0.0, noise * value["se"])
            value["se"] *= se
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_a_new_default_equal_to_a_defective_old_one_fails_only_at_the_large_size(
    tmp_path: Any,
) -> None:
    """H1 and H2 both with the defect (curve 0.8 of the oracle's, SE 0.9 of it): at 2,000 only,
    every miss is reported and the decision passes; at 8,000 it fails through reading 3 alone
    (reading 5 compares H2 with an H1 that is as defective)."""
    for n, passes in ((2_000, True), (8_000, False)):
        run = tmp_path / str(n)
        run.mkdir()
        _synthetic_run(run)
        for arm in ("H1", "H2"):
            _scale_curve(run, arm, n, 0.8, se=0.9)
        result = reader.readings(run, COUNTS, "abc1234")
        failed = {k for k, ok in result["pass"].items() if not ok}
        assert result["decision"] is passes, failed
        if not passes:
            assert any("SE ratio" in k for k in failed) and any("curve" in k for k in failed)
            assert all(k.startswith("3 H2/H3") and "n=8000" in k for k in failed)


def test_h4s_net_is_reported_at_the_small_size_and_gated_at_the_large(tmp_path: Any) -> None:
    for n, passes in ((2_000, True), (8_000, False)):
        run = tmp_path / str(n)
        run.mkdir()
        _synthetic_run(run)
        _scale_curve(run, "H4", n, 1.0, noise=0.5)
        result = reader.readings(run, COUNTS, "abc1234")
        failed = {k for k, ok in result["pass"].items() if not ok}
        assert result["decision"] is passes, failed
        if passes:
            assert any(
                k.startswith("1 H4/H5") and k.endswith("(reported)") for k in result["values"]
            )
        else:
            assert any(k.startswith("1 H4/H5") and "n=8000" in k for k in failed)


def test_reading_three_gates_at_the_large_size_only(tmp_path: Any) -> None:
    """Plan rev 3: a curve 0.2 below the oracle's at 2,000 is reported and the decision passes;
    the same miss at 8,000 fails it.  The same holds for H4."""
    small = tmp_path / "small"
    small.mkdir()
    _synthetic_run(small)
    for arm in ("H2", "H4"):
        _scale_curve(small, arm, 2_000, 0.8)
    result = reader.readings(small, COUNTS, "abc1234")
    assert result["decision"], [k for k, ok in result["pass"].items() if not ok]
    reported = [k for k in result["values"] if k.startswith("3 ") and "n=2000" in k]
    assert reported and all(k.endswith("(reported)") and k not in result["pass"] for k in reported)
    for arm in ("H2", "H4"):
        large = tmp_path / f"large_{arm}"
        large.mkdir()
        _synthetic_run(large)
        _scale_curve(large, arm, 8_000, 0.8)
        result = reader.readings(large, COUNTS, "abc1234")
        assert not result["decision"]
        failed = {k for k, ok in result["pass"].items() if not ok}
        assert failed and all(k.startswith(f"3 {arm}/") and "n=8000" in k for k in failed)


def test_reading_two_fails_a_remainder_that_does_not_shrink(tmp_path: Any) -> None:
    """H2's extra noise is first order (SD proportional to ``1 / sqrt(n)``), so its remainder
    share does not fall from 2,000 to 8,000 and sits far from the oracle's: reading 2 fails.
    A remainder equal to the oracle's passes by the escape clause, as in the working remedy."""
    _synthetic_run(tmp_path, h2_noise=0.35)
    result = reader.readings(tmp_path, COUNTS, "abc1234")
    rate = [k for k in result["pass"] if k.startswith("2 H2")]
    assert rate and not any(result["pass"][k] for k in rate)


def test_the_reader_refuses_a_short_or_mixed_run(tmp_path: Any) -> None:
    _synthetic_run(tmp_path, draws=10)
    with pytest.raises(SystemExit, match="not replicates"):
        reader.load(tmp_path, "full", "H2", 2_000, 11, "abc1234")
    with pytest.raises(SystemExit, match="a line of"):
        reader.load(tmp_path, "pilot", "H2", 2_000, 10, "abc1234")
    with pytest.raises(SystemExit, match="written at"):
        reader.load(tmp_path, "full", "H2", 2_000, 10, "def5678")
    assert len(reader.load(tmp_path, "full", "H2", 2_000, 10, "abc1234")) == 10


def test_an_oracle_outside_check_zero_stops_the_reading(tmp_path: Any) -> None:
    _synthetic_run(tmp_path)
    path = tmp_path / "H3_n2000.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    for line in lines:
        line["contrasts"]["scale"]["estimate"] += 0.5 * line["contrasts"]["scale"]["se"]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    result = reader.readings(tmp_path, COUNTS, "abc1234")
    assert result["decision"] is None
    assert not result["oracle stop"]["H3 scale n=2000"]["ok"]


def test_the_sizing_rule_sizes_the_matched_law_at_its_own_noise() -> None:
    """At the matched law's own noise (ratio 1) and an old-default net distance like its own
    (lower bounds 0.08 at 2,000, 0.02 at 8,000), the H1-H3 pair needs 400 draws at both sizes,
    and H4's net at 8,000, carrying 4c's +0.0325 gap, needs more.  A noisier law raises R, a
    quieter one cannot lower it, and an old default at the oracle's net leaves reading 5 no
    slack."""
    unit = {(k, n): 1.0 for k in ("net", "curve", "efficiency") for n in runner.SIZES}
    matched = {2_000: 0.08, 8_000: 0.02}
    chosen = reader.size(unit, matched)
    assert chosen["H123 n=2000"] == 400 and chosen["H123 n=8000"] == 400
    assert chosen["H45 n=8000"] == 800
    assert chosen["H45 n=2000"] == 400  # nothing of H4 is gated at 2,000
    loud = reader.size(dict.fromkeys(unit, 2.0), matched)
    assert loud["H123 n=2000"] is None or loud["H123 n=2000"] > 400
    assert reader.size(dict.fromkeys(unit, 0.5), matched) == chosen
    near = reader.size(unit, {2_000: 0.0, 8_000: 0.0})
    assert near["H123 n=2000"] is None or near["H123 n=2000"] > 400


def _synthetic_pilot(
    directory: Any,
    *,
    old_net_shift: float,
    old_curve: float = 0.07,
    curve_noise: float = 0.0,
    phase: str = "pilot",
) -> None:
    """50 pilot draws of H1 and H3 per size; H1's estimate carries ``old_net_shift P_n D0``."""
    rng = np.random.default_rng(11)
    for n in runner.SIZES:
        rows: dict[str, list[dict[str, Any]]] = {"H1": [], "H3": []}
        for rep in range(reader.PILOT_R):
            c1, c3 = {}, {}
            for label in law.MOVING:
                pn = rng.normal(0.0, 0.3 / np.sqrt(n))
                rem = rng.normal(0.0, 1.5 / n)
                row = {
                    "se": 0.3 / np.sqrt(n),
                    "truth": 0.02,
                    "pn_d0": pn,
                    "var_d0": 0.09,
                    "ratio_max": 5.0,
                    "ratio_ess": 1300.0,
                }
                c3[label] = dict(
                    row, estimate=0.02 + pn + rem, curve_var=0.09 + rng.normal(0.0, curve_noise)
                )
                c1[label] = dict(
                    row,
                    estimate=0.02 + pn + rem + old_net_shift * pn,
                    curve_var=old_curve + rng.normal(0.0, curve_noise),
                )
            for arm, contrasts in (("H1", c1), ("H3", c3)):
                rows[arm].append(
                    {
                        "arm": arm,
                        "replicate": rep,
                        "n": n,
                        "phase": phase,
                        "commit": "abc1234ff",
                        "contrasts": contrasts,
                    }
                )
        for arm, lines in rows.items():
            text = "".join(json.dumps(line) + "\n" for line in lines)
            (directory / f"{arm}_n{n}.jsonl").write_text(text)


def _synthetic_remedy(
    directory: Any, *, noise: float, h4_noise: float | None = None, shift: float = 0.0
) -> None:
    """H2, H4 and H5 pilot draws, written at another commit, on the H3 pilot's frames: H5 is H3,
    and H2 and H4 add independent noise of SD ``noise`` (H4: ``h4_noise``) times the SE.  H2 and
    H4 also add ``shift`` times ``P_n D0``, which moves their ``net`` from the oracle's."""
    rng = np.random.default_rng(13)
    for n in runner.SIZES:
        lines = [json.loads(x) for x in (directory / f"H3_n{n}.jsonl").read_text().splitlines()]
        for arm in ("H2", "H4", "H5"):
            sd = noise if arm == "H2" or h4_noise is None else h4_noise
            out = []
            for line in lines:
                row = json.loads(json.dumps(dict(line, arm=arm, commit="def5678ff")))
                if arm != "H5":
                    for value in row["contrasts"].values():
                        value["estimate"] += rng.normal(0.0, sd * value["se"])
                        value["estimate"] += shift * value["pn_d0"]
                out.append(json.dumps(row) + "\n")
            (directory / f"{arm}_n{n}.jsonl").write_text("".join(out))


def test_the_remedy_pilot_sizes_on_the_remedys_own_noise(tmp_path: Any) -> None:
    """A remedy as quiet as the oracle sizes at the matched floor; a noisy one needs more draws
    at some size, and the old pilot's H1 noise does not enter readings 1, 3 and 4."""
    chosen = {}
    for noise in (0.0, 0.6):
        run = tmp_path / str(noise)
        run.mkdir()
        _synthetic_pilot(run, old_net_shift=-0.6)
        _synthetic_remedy(run, noise=noise)
        result = reader.remedy_pilot(run, run, "abc1234", "def5678")
        # A remedy with this much extra variance is past reading 1's margin: the stop fires.
        assert result["stopped"] is (noise > 0.0)
        assert set(result["R"]) == {f"{p} n={n}" for p in ("H123", "H45") for n in runner.SIZES}
        chosen[noise] = result["R"]
    order = [400, 800, 1_200, 1_600, None]
    assert all(order.index(chosen[0.6][k]) >= order.index(chosen[0.0][k]) for k in chosen[0.0])
    assert chosen[0.6] != chosen[0.0]


def test_the_pilot_sees_a_defect_and_sizes_on_the_old_defaults_distance(tmp_path: Any) -> None:
    _synthetic_pilot(tmp_path, old_net_shift=-0.6)
    result = reader.pilot(tmp_path, "abc1234")
    assert result["sees the defect"]  # curve 0.07 / 0.09 against 1.0
    assert all(
        v > 0.0
        for v in result["8000 detector: lower gap less the margin and the power allowance"].values()
    )
    blind = tmp_path / "blind"
    blind.mkdir()
    _synthetic_pilot(blind, old_net_shift=-0.6, old_curve=0.087)  # a gap of 0.033
    assert not reader.pilot(blind, "abc1234")["sees the defect"]
    # Gaps of 0.054 and 0.067 with noisy curves: past the margin as points, but
    # not with the noise allowance, so the law does not see the defect.
    near = tmp_path / "near"
    near.mkdir()
    _synthetic_pilot(near, old_net_shift=-0.6, old_curve=0.0865, curve_noise=0.005)
    noisy = reader.pilot(near, "abc1234")
    assert not noisy["sees the defect"]
    assert all(abs(noisy[f"{k} n=8000"]["curve gap"]) > 0.05 for k in law.MOVING)
    assert all(v > 0.0 for v in result["old default's net distance, lower bound"].values())
    assert set(result["R"]) == {f"{p} n={n}" for p in ("H123", "H45") for n in runner.SIZES}


def test_an_oracle_whose_only_miss_is_its_standard_error_does_not_stop(tmp_path: Any) -> None:
    _synthetic_run(tmp_path)
    path = tmp_path / "H3_n2000.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    for line in lines:
        line["contrasts"]["scale"]["se"] *= 0.8
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    result = reader.readings(tmp_path, COUNTS, "abc1234")
    check = result["oracle stop"]["H3 scale n=2000"]
    assert check["ok"] and check["se_ratio_99"][1] < 1.0


def test_a_lane_refuses_a_file_of_another_run_and_drops_a_cut_line(tmp_path: Any) -> None:
    path = tmp_path / "lane.jsonl"
    done = {"arm": "H3", "phase": "pilot", "n": 2_000, "replicate": 0}
    path.write_text(json.dumps(dict(done, arm="H1")) + "\n")
    with pytest.raises(SystemExit, match="holds a line"):
        runner.run("H3", "pilot", 2_000, 0, 1, 1, str(path))
    path.write_text(json.dumps(done) + '\n{"arm": "H')
    runner.run("H3", "pilot", 2_000, 0, 1, 1, str(path))  # replicate 0 is done: nothing to fit
    assert [json.loads(line) for line in path.read_text().splitlines()] == [done]


def test_the_remedy_inflation_raises_r(monkeypatch: Any) -> None:
    """A remedy whose 50-draw SD is 1.2 times the matched law's, before the inflation: with the
    declared factors H4-H5 at 8,000 needs more draws than with none."""
    unit = {(k, n): 1.0 for k in ("net", "curve", "efficiency") for n in runner.SIZES}
    gap = {2_000: 0.08, 8_000: 0.02}
    m = reader.MATCHED
    base = {(k, n): m[f"sd {k} {n}"] for k in ("net", "curve") for n in runner.SIZES}
    base[("efficiency", 2_000)] = base[("efficiency", 8_000)] = m["sd efficiency 8000"]
    sds = {k: v * np.sqrt(8.0) * 1.2 / reader.REMEDY_INFLATION[k] for k, v in base.items()}
    declared = reader.size(unit, gap, {"H123": sds, "H45": sds})
    monkeypatch.setattr(reader, "REMEDY_INFLATION", dict.fromkeys(reader.REMEDY_INFLATION, 1.0))
    monkeypatch.setattr(reader, "REMEDY_INFLATION_H45", reader.REMEDY_INFLATION)
    bare = reader.size(unit, gap, {"H123": sds, "H45": sds})
    assert bare["H45 n=8000"] == 800
    assert declared["H45 n=8000"] in (1_200, 1_600, None)
    assert declared["H123 n=8000"] == 800 and bare["H123 n=8000"] == 400


def test_the_remedy_sizing_reads_each_pairs_own_noise_and_not_h1s(tmp_path: Any) -> None:
    """H4 noisy and H2 quiet moves only H4-H5; H1's noise does not enter readings 1, 3 and 4 of
    the remedy sizing."""
    quiet, loud = tmp_path / "quiet", tmp_path / "loud"
    for d, h4 in ((quiet, 0.0), (loud, 1.0)):
        d.mkdir()
        _synthetic_pilot(d, old_net_shift=-0.6)
        _synthetic_remedy(d, noise=0.0, h4_noise=h4)
    a = reader.remedy_pilot(quiet, quiet, "abc1234", "def5678")["R"]
    b = reader.remedy_pilot(loud, loud, "abc1234", "def5678")["R"]
    assert a["H123 n=2000"] == b["H123 n=2000"] and a["H123 n=8000"] == b["H123 n=8000"]
    assert a["H45 n=8000"] != b["H45 n=8000"]
    unit = {(k, n): 1.0 for k in ("net", "curve", "efficiency") for n in runner.SIZES}
    sds = dict.fromkeys(unit, 0.05)
    p1 = reader.predict(unit, 400, {2_000: 0.08, 8_000: 0.02}, sds)
    p5 = reader.predict(dict.fromkeys(unit, 5.0), 400, {2_000: 0.08, 8_000: 0.02}, sds)
    assert all(p1[k] == p5[k] for k in p1 if not k.startswith("5 "))


def test_the_remedy_pilot_refuses_other_frames_and_commits_and_stops_a_clear_failure(
    tmp_path: Any,
) -> None:
    _synthetic_pilot(tmp_path, old_net_shift=-0.6)
    _synthetic_remedy(tmp_path, noise=0.0, shift=1.5)
    result = reader.remedy_pilot(tmp_path, tmp_path, "abc1234", "def5678")
    assert result["stopped"] and any(
        k.startswith("1 H123")
        for k in result["stop check (excess over margin, pilot SD)"]["stopped by"]
    )
    with pytest.raises(SystemExit, match="written at"):
        reader.remedy_pilot(tmp_path, tmp_path, "abc1234", "abc1234")
    path = tmp_path / "H2_n2000.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for line in lines:
        for value in line["contrasts"].values():
            value["pn_d0"] += 1e-3
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    with pytest.raises(SystemExit):
        reader.remedy_pilot(tmp_path, tmp_path, "abc1234", "def5678")


def test_the_ensemble_log_passes_unit_codes_to_the_super_learner() -> None:
    """The route hands ``groups`` only to a fit that names it; the logger must name it too."""
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.linear_model import LogisticRegression

    from cleverly.learners import SuperLearner
    from cleverly.learners._fitting import accepts_groups

    seen: list[Any] = []

    class Recording(ClassifierMixin, BaseEstimator):
        def fit(self, X: Any, y: Any, sample_weight: Any = None, groups: Any = None) -> Any:
            seen.append(groups)
            self.model_ = LogisticRegression().fit(X, y)
            self.classes_ = self.model_.classes_
            return self

        def predict_proba(self, X: Any) -> Any:
            return self.model_.predict_proba(X)

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 2))
    y = np.r_[np.zeros(100), np.ones(100)]
    units = np.r_[np.arange(100), np.arange(100)]
    ensemble = SuperLearner(
        library=[("a", Recording()), ("b", LogisticRegression())],
        task="classification",
        n_folds=2,
    )
    with runner.ensemble_log() as log:
        assert accepts_groups(ensemble)
        ensemble.fit(x, y, groups=units)
    assert len(log) == 1 and log[0]["grouped"]
    assert seen and all(g is not None for g in seen)


def test_the_route_logs_only_grouped_ensembles_and_refuses_a_hiding_logger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A small fit through ``classifier_ratio`` logs grouped ensembles whose codes pair each
    unit's copies.  Mutation: the pre-fix ``*args, **kwargs`` logger hides ``groups``, and the
    route now refuses the fit rather than fitting on split inner folds."""
    from sklearn.linear_model import LogisticRegression

    from cleverly.exceptions import DataError
    from cleverly.learners import SuperLearner
    from cleverly.learners.crossfit import make_folds
    from cleverly.learners.density_ratio import classifier_ratio

    rng = np.random.default_rng(0)
    n = 300
    h = rng.normal(size=(n, 1))
    a = 2.0 + h[:, 0] + rng.normal(size=n)
    ensemble = SuperLearner(
        library=[("logit", LogisticRegression())], task="classification", n_folds=2
    )

    def ratio() -> Any:
        return classifier_ratio(
            ensemble,
            h,
            a,
            ((1.0, a + 0.5),),
            np.ones(n),
            make_folds(n, 2, random_state=0),
            evaluate_at=[a],
        )

    with runner.ensemble_log() as log:
        ratio()
    assert log and all(e["grouped"] and e["rows_per_code"] >= 2 for e in log)

    original = SuperLearner.fit

    def hiding(self: SuperLearner, X: Any, y: Any, *args: Any, **kwargs: Any) -> Any:
        return original(self, X, y, *args, **kwargs)

    monkeypatch.setattr(SuperLearner, "fit", hiding)
    with pytest.raises(DataError, match="without unit groups"):
        ratio()


def test_the_ensemble_log_reads_codes_that_do_not_pair_the_copies() -> None:
    """Mutation: codes of ``np.arange(2n)`` give each row its own unit; the logger records one
    row per code and the check refuses it, while paired codes pass."""
    from sklearn.linear_model import LogisticRegression

    from cleverly.learners import SuperLearner

    rng = np.random.default_rng(0)
    n = 100
    x = rng.normal(size=(2 * n, runner.NODE2_WIDTH))
    y = np.r_[np.zeros(n), np.ones(n)]
    ensemble = SuperLearner(
        library=[("logit", LogisticRegression())], task="classification", n_folds=2
    )
    with runner.ensemble_log() as log:
        ensemble.fit(x, y, groups=np.r_[np.arange(n), np.arange(n)])
        ensemble.fit(x, y, groups=np.arange(2 * n))
    paired, unpaired = log
    assert paired["rows_per_code"] == 2 and unpaired["rows_per_code"] == 1
    node1 = {"width": 1, "attempted": [], "failed": []}
    runner.check_ensembles("H3", [node1, paired])
    with pytest.raises(RuntimeError, match="do not pair"):
        runner.check_ensembles("H3", [node1, unpaired])


def test_the_reader_reads_the_repilot_phase_and_refuses_the_other(tmp_path: Any) -> None:
    """The grouped-harness re-run of the pilot is its own phase: the reader reads it when told,
    and refuses its lines when asked for the void ``pilot`` phase (mutation control)."""
    _synthetic_pilot(tmp_path, old_net_shift=-0.6, phase="repilot")
    _synthetic_remedy(tmp_path, noise=0.0)
    assert reader.pilot(tmp_path, "abc1234", "repilot")["sees the defect"]
    assert set(reader.remedy_pilot(tmp_path, tmp_path, "abc1234", "def5678", "repilot")["R"])
    with pytest.raises(SystemExit, match="repilot"):
        reader.pilot(tmp_path, "abc1234")
