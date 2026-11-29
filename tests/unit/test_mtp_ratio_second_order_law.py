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
    seeds = {runner.seed(p, n, r) for p in runner.PHASES for n in runner.SIZES for r in range(400)}
    assert len(seeds) == len(runner.PHASES) * len(runner.SIZES) * 400


def test_the_pre_change_arm_is_the_old_default_library() -> None:
    library = runner.pre_change_default().library
    assert library is not None
    names = tuple(name for name, _ in library)
    assert names == runner.PRE_CHANGE_LIBRARY


def _synthetic_run(
    directory: Any, *, h2_se_factor: float = 1.0, h1_cov: float = 0.0, draws: int = 400
) -> None:
    """Draws of every arm from a law whose remainder is second order: ``R`` has SD ``c / n``
    while ``P_n D0`` has SD ``s / sqrt(n)``, every SE is ``s / sqrt(n)`` and every curve is
    ``s^2``.  H2 is H3's copy with its SE scaled by ``h2_se_factor``; H1 adds ``h1_cov P_n D0``
    to its remainder, so a negative value puts its ``net`` below the oracle's, as the old
    default's is; H4 and H5 are copies."""
    s, c = 0.3, 1.5
    rng = np.random.default_rng(7)
    for n in runner.SIZES:
        rows = []
        for rep in range(draws):
            contrasts = {}
            for label in law.MOVING:
                pn = rng.normal(0.0, s / np.sqrt(n))
                remainder = rng.normal(0.0, c / n)
                contrasts[label] = {
                    "estimate": 0.02 + pn + remainder,
                    "se": s / np.sqrt(n),
                    "truth": 0.02,
                    "curve_var": s**2,
                    "pn_d0": pn,
                    "var_d0": s**2,
                    "ratio_max": 5.0,
                    "ratio_ess": 1300.0,
                }
            rows.append({"replicate": rep, "n": n, "phase": "full", "contrasts": contrasts})
        for arm in runner.ARMS:
            with open(directory / f"{arm}_n{n}.jsonl", "w") as handle:
                for row in rows:
                    line = json.loads(json.dumps(dict(row, arm=arm)))
                    for value in line["contrasts"].values():
                        if arm == "H2":
                            value["se"] *= h2_se_factor
                        if arm == "H1":
                            value["estimate"] += h1_cov * value["pn_d0"]
                    handle.write(json.dumps(line) + "\n")


COUNTS = {(pair, n): 400 for pair in ("H123", "H45") for n in runner.SIZES}


def test_the_reading_passes_a_working_remedy_and_fails_a_low_standard_error(tmp_path: Any) -> None:
    good = tmp_path / "good"
    good.mkdir()
    _synthetic_run(good)
    result = reader.readings(good, COUNTS)
    assert result["decision"], [k for k, ok in result["pass"].items() if not ok]
    bad = tmp_path / "bad"
    bad.mkdir()
    _synthetic_run(bad, h2_se_factor=0.9)
    failed = {k for k, ok in reader.readings(bad, COUNTS)["pass"].items() if not ok}
    assert any(k.startswith("3 H2/H3") and "SE ratio" in k for k in failed)
    assert any(k.startswith("5 H2/H1") and "SE-ratio distance" in k for k in failed)


def test_reading_five_passes_a_remedy_when_the_old_default_sits_below_the_oracle(
    tmp_path: Any,
) -> None:
    """Design review B1: the old default's ``net`` is below the oracle's.  A remedy equal to the
    oracle passes reading 5, and the declared plan's form ``net(H2) - net(H1)`` would not."""
    _synthetic_run(tmp_path, h1_cov=-0.3)
    result = reader.readings(tmp_path, COUNTS)
    keys = [k for k in result["pass"] if k.startswith("5 ") and "net(H2)" in k]
    assert keys and all(result["pass"][k] for k in keys)
    stats = result["values"]["H2/H3 scale n=2000 stats"]
    old = reader.stats_of(
        reader._fields(
            [reader.load(tmp_path, "full", "H1", 2_000, 400)[r] for r in range(400)], "scale"
        ),
        2_000,
    )
    assert stats["X"]["net"] - old["net"] > reader.COMPARATIVE_MARGIN


def test_the_reader_refuses_a_short_or_mixed_run(tmp_path: Any) -> None:
    _synthetic_run(tmp_path, draws=10)
    with pytest.raises(SystemExit, match="not replicates"):
        reader.load(tmp_path, "full", "H2", 2_000, 11)
    with pytest.raises(SystemExit, match="a line of"):
        reader.load(tmp_path, "pilot", "H2", 2_000, 10)
    assert len(reader.load(tmp_path, "full", "H2", 2_000, 10)) == 10


def test_an_oracle_outside_check_zero_stops_the_reading(tmp_path: Any) -> None:
    _synthetic_run(tmp_path)
    path = tmp_path / "H3_n2000.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    for line in lines:
        line["contrasts"]["scale"]["estimate"] += 0.5 * line["contrasts"]["scale"]["se"]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    result = reader.readings(tmp_path, COUNTS)
    assert result["decision"] is None
    assert not result["oracle stop"]["H3 scale n=2000"]["ok"]


def test_the_sizing_rule_sizes_the_matched_law_at_its_own_noise() -> None:
    """At the matched law's own noise (ratio 1) the rule needs more than 400 draws only where
    the matched law's own bootstrap said so: reading 5 at 2,000 (0.86 at 400)."""
    chosen = reader.size({"net": 1.0, "curve": 1.0, "efficiency": 1.0})
    assert chosen["H123 n=8000"] == 400
    assert chosen["H123 n=2000"] in {800, 1_200}
    p = reader.predict({"net": 1.0, "curve": 1.0, "efficiency": 1.0}, 400)
    assert 0.8 < p["5 net n=2000"] < 0.9
