"""Independent deterministic witnesses for X314 predictive sizing, revision 2."""

import hashlib
import itertools
import json
import math
import sys

import numpy as np
import pytest
from scipy.stats import beta, betabinom, binom, norm, t

from tests.studies import drtmle_sparse_support_predictive as pred
from tests.studies.evidence.inference import clopper_pearson


def _cp(k, n):
    return clopper_pearson(k, n, confidence_level=0.99)


@pytest.mark.parametrize(
    "kind,n,low,high",
    [
        ("detection", 4400, 0.99, None),
        ("yield", 4400, 0.99, None),
        ("incremental", 4400, 0.5, None),
        ("coverage", 4400, 0.92, 0.98),
        ("primary", 1200, 0.90, None),
        ("negative", 1200, None, 0.92),
    ],
)
def test_both_sides_of_exact_integer_boundaries(kind, n, low, high):
    a, b = pred.cutoffs(n, kind)
    assert 0 <= a <= b <= n
    if low is None:
        assert a == 0
    else:
        assert _cp(a - 1, n).low < low <= _cp(a, n).low
    if high is None:
        assert b == n
    elif kind == "negative":
        assert _cp(b, n).high < high <= _cp(b + 1, n).high
    else:
        assert _cp(b, n).high <= high < _cp(b + 1, n).high


def test_empty_acceptance_perfect_pilots_and_direct_rare_tails():
    assert pred.cutoffs(400, "yield")[0] > 400
    assert pred.count_miss(400, 400, "yield", 400, 400, rate=1.0)["miss"] == 1
    assert pred.count_miss(4400, 4400, "detection", 400, 400, rate=1.0)["miss"] == 0
    miss = pred.count_miss(4400, 4400, "detection", 400, 400)["miss"]
    assert miss > 0
    assert miss == pytest.approx(betabinom.cdf(4372, 4400, 400.5, 0.5), rel=1e-8)
    # A difference from one loses this strict control tail entirely.
    leg = pred.count_miss(1200, 1200, "negative", 280, 400, rate=0.70)
    assert leg["left"] == 0
    assert leg["right"] == pytest.approx(binom.sf(leg["high"], 1200, 0.70), rel=1e-9, abs=0)
    assert 0 < leg["miss"] == leg["right"] < 1e-16


@pytest.mark.parametrize("fixed", [False, True])
def test_worst_conditional_coverage_is_one_sum_at_one_admitted_denominator(fixed):
    # Enumerate both tails by PMF, without subtracting either from one.
    rows = []
    for n in range(4373, 4401):
        a = int(binom.isf(0.005, n, 0.92)) + 1
        b = int(binom.ppf(0.005, n, 0.98)) - 1
        law = binom(n, 0.95) if fixed else betabinom(n, 6061.5, 319.5)
        left = law.pmf(np.arange(a)).sum()
        right = law.pmf(np.arange(b + 1, n + 1)).sum()
        rows.append((left + right, n, a, b, left, right))
    miss, n, a, b, left, right = max(rows)
    leg = pred.count_miss(4373, 4400, "coverage", 6061, 6380, rate=0.95 if fixed else None)
    assert (leg["worst_n"], leg["low"], leg["high"]) == (n, a, b)
    assert (leg["miss"], leg["left"], leg["right"]) == pytest.approx(
        (miss, left, right), rel=2e-8, abs=0
    )
    # Force a witness for maximizing the tails separately. With the same
    # accepted failure counts at adjacent n, the two tails move oppositely.
    for prev, cur in itertools.pairwise(rows):
        if cur[2] == prev[2] + 1 and cur[3] == prev[3] + 1:
            witness = pred.count_miss(
                prev[1], cur[1], "coverage", 6061, 6380, rate=0.95 if fixed else None
            )
            assert witness["miss"] == pytest.approx(max(prev[0], cur[0]), rel=2e-8, abs=0)
            assert witness["miss"] < cur[4] + prev[5]
            break
    else:
        pytest.fail("No adjacent denominators with unchanged failure cutoffs")


@pytest.mark.parametrize("x", [(0.0, 0.0), (0.028, -0.017)])
def test_same_arms_from_joint_posterior_precision(x):
    v = np.array([0.8**2 / 6400, 0.94**2 / 6300])
    pair = pred.pair(x[0], v[0], x[1], v[1])
    # Chi-square(1) quantiles via the absolute normal. Marginalizing the
    # flat grand mean leaves a penalty on the arm contrast alone.
    q20, q50 = norm.ppf([0.6, 0.75]) ** 2
    h = (max(q50 * v.sum(), (x[0] - x[1]) ** 2) / q20 - v.sum()) / 2
    assert pair["H"] == pytest.approx(h, rel=1e-10)
    precision = np.diag(1 / v) + np.array([[1, -1], [-1, 1]]) / (2 * h)
    covariance = np.linalg.inv(precision)
    b = covariance @ (np.array(x) / v)
    for i in range(2):
        assert pair["pooled"][i] == pytest.approx((b[i], covariance[i, i]), abs=1e-13)
        assert 0 < covariance[i, i] < v[i]
    assert pair["historical"] == pytest.approx((np.mean(x), h + v.sum() / 4))
    assert pair["historical"][1] < pair["M"] + h


def test_future_interval_uses_future_width_only_and_both_order_sums():
    d, a, s = 0.067, 0.00018, 0.013
    j = np.arange(2049)
    u = beta.ppf((j / 2048) ** 2, 50, 9951)
    values = norm.sf((d + s * norm.ppf(u)) / math.sqrt(a + s * s))
    weights = (2 * j[1:] - 1) / 2048**2
    upper, lower = pred.ratio_tail(d, a, s)
    assert upper > lower
    assert (upper, lower) == pytest.approx((values[:-1] @ weights, values[1:] @ weights), abs=1e-12)
    analytic, grid = pred.ratio_limit(d, a)
    assert analytic == pytest.approx(norm.sf(d / math.sqrt(a)), rel=1e-11)
    assert grid == pytest.approx(analytic + (1 - analytic) / 2048**2, abs=1e-14)
    assert pred.ratio_limit(d, 0) == pytest.approx((0.0, 1 / 2048**2))
    assert pred.ratio_limit(-d, 0) == pytest.approx((1.0, 1.0))
    assert pred.ratio_limit(0, 0) == pytest.approx(
        (9951 / 10001, (1 - u[:-1]) @ weights), abs=1e-12
    )


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("n,delta,negative", [(1200, 0.11, False), (3200, -0.35, True)])
def test_standardized_bias_variance_and_inward_t_margin(fixed, n, delta, negative):
    leg = pred.bias_miss(delta, 400, n, negative=negative, fixed=fixed)
    sd = math.sqrt((1 + delta**2 / 2) * (1 / n + (0 if fixed else 1 / 400)))
    width = t.isf(0.005, n - 1) / math.sqrt(n)
    left = 0 if negative else norm.cdf((-0.25 + width - delta) / sd)
    right = norm.sf(((-0.25 if negative else 0.25) - width - delta) / sd)
    assert (leg["miss"], leg["left"], leg["right"]) == pytest.approx(
        (left + right, left, right), rel=1e-9, abs=0
    )
    assert pred.bias_miss(0.0, 400, 20)["miss"] == 1


def test_exact_equality_is_excluded_only_by_strict_control(monkeypatch):
    # Inject representable CP boundary values to distinguish < from <=.
    n = 1237
    low, high = _cp(1120, n).low, _cp(1140, n).high
    with monkeypatch.context() as m:
        m.setitem(pred.BANDS, "coverage", (low, high))
        m.setitem(pred.BANDS, "negative", (None, high))
        try:
            assert pred.cutoffs(n, "coverage") == (1120, 1140)
            assert pred.cutoffs(n, "negative") == (0, 1139)
        finally:
            pred.cutoffs.cache_clear()


def test_exterior_center_and_limiting_count_boundaries():
    # A fixed outside center becomes worse at larger n; looking only at K fails.
    leg = pred.ratio_miss(4373, 4400, math.log(0.935), 0.0, 0.8, low=None, high=0.93)
    assert leg["worst_n"] == 4400
    assert 0 < leg["right_sum"] < leg["miss"] < 1
    for p in (0.92, 0.98):
        assert pred.count_limit("coverage", 380, 400, rate=p)["miss"] == 0.995
    assert pred.count_limit("coverage", 380, 400)["miss"] == pytest.approx(
        beta.cdf(0.92, 380.5, 20.5) + beta.sf(0.98, 380.5, 20.5)
    )


def _rate(x, n):
    return {"count": x, "denominator": n, "fraction": x / n if n else None}


def _scale(ratio, bias):
    return {
        "sd": 0.02,
        "resolved": True,
        "mean": ratio,
        "median": ratio,
        "standardized_bias": bias,
        "bootstrap": {
            "attempted": 10000,
            "valid": 10000,
            "mean": {"tau": 0.62},
            "median": {"tau": 0.72},
        },
    }


def _group(n, total, bias=0.0, ratio=1.0):
    return {
        "share": _rate(n, total),
        "coverage": _rate(round(n * (0.83 if ratio == 0.7 else 0.95)), n),
        "original": _scale(ratio, bias),
        "inference": _scale(ratio, bias),
    }


def _pilots():
    # Algebraic fixtures only. Leave all numerical exits in the pilot counts.
    pilots = {}
    for name in ("S4000", "S", "S16000", "SW", "D", "W", "DA", "L", "Dprimary", "Dnegative"):
        fresh = name in ("D", "W")
        sparse = name in ("S", "SW", "S4000", "S16000")
        p = 6400 if fresh else 400
        n = {"S4000": 4000, "S16000": 16000, "L": 4000}.get(name, 8000)
        row = {
            "setting": name,
            "n": n,
            "draws": p,
            "phase": "extension" if fresh else "pilot",
            "numerical_failures": 0,
            "bypasses": 20,
            "converged": _rate(p - 4, p),
        }
        for target in ("EY1", "ATE"):
            groups = {
                "all": _group(p, p, -0.60 if name == "L" else 0.0),
                "final_sparse": _group(p if sparse else 0, p),
                "final_unlabelled": _group(0 if sparse else p, p),
            }
            row[target] = {
                "groups": groups,
                "incremental": _rate(280 if sparse else 0, p),
                "superseded": _rate(0, p),
            }
            if name == "Dnegative":
                row[target]["negative"] = _group(p, p, ratio=0.70)
        pilots[name] = row
    return pilots


def test_subset_denominators_guard_pairing_and_statistic_specific_dispersions():
    pilots = _pilots()
    report = pilots["W"]["EY1"]
    report["superseded"] = _rate(20, 6400)
    g = report["groups"]["final_unlabelled"] = _group(6380, 6400)
    g["inference"]["median"] = 1.027
    g["inference"]["bootstrap"]["median"]["tau"] = 0.94
    pred.validate(pilots)
    cells = pred.project(pilots, 4400, "unpooled")["cells"]
    legs = cells["W/EY1/final_unlabelled"]["legs"]
    coverage = legs["coverage"]
    assert (coverage["first_n"], coverage["last_n"], coverage["x"], coverage["pilot_n"]) == (
        4373,
        4400,
        6061,
        6380,
    )
    assert coverage["miss"] == pred.count_miss(4373, 4400, "coverage", 6061, 6380)["miss"]
    assert (
        cells["W/EY1/yield"]["legs"]["yield"]["miss"]
        == pred.count_miss(4400, 4400, "yield", 6380, 6400)["miss"]
    )
    assert cells["W/EY1/all"]["legs"]["coverage"]["first_n"] == 4400
    for stat, tau, c, ratio in (("mean", 0.62, 0.80, 1.0), ("median", 0.94, 0.94, 1.027)):
        leg = legs[stat]
        assert (leg["tau"], leg["c"], leg["pilot_n"], leg["worst_n"]) == (tau, c, 6380, 4373)
        assert (leg["b"], leg["a"], leg["s"]) == pytest.approx(
            (math.log(ratio), c**2 / 6380, c / math.sqrt(4373))
        )
    pooled = pred.project(pilots, 4400, "pooled")["cells"]
    expected = pred.pair(0.0, 0.8**2 / 6400, math.log(1.027), 0.94**2 / 6380)["pooled"]
    for i, name in enumerate(("D", "W")):
        subset = pooled[f"{name}/EY1/final_unlabelled"]["legs"]
        assert (subset["median"]["b"], subset["median"]["a"]) == pytest.approx(expected[i])
        assert subset["mean"]["b"] == 0
        assert pooled[f"{name}/EY1/all"]["legs"]["median"]["b"] == 0
        assert pooled[f"{name}/ATE/final_unlabelled"]["legs"]["median"]["b"] == 0


def test_primary_uses_original_points_and_delivered_coverage_in_the_correct_stream():
    pilots = _pilots()
    for name, ratio, bias, tau in (("D", 1.031, 0.03, 0.91), ("Dprimary", 0.967, -0.09, 0.86)):
        g = pilots[name]["EY1"]["groups"]["all"]
        g["original"] = _scale(ratio, bias)
        g["original"]["bootstrap"]["mean"]["tau"] = tau
    for mode, separate, p, ratio, bias, c in (
        ("pooled", False, 6400, 1.031, 0.03, 0.91),
        ("unpooled", True, 400, 0.967, -0.09, 0.86),
        ("plugin", False, 400, 0.967, -0.09, 0.86),
        ("target", False, 6400, 1.0, 0.0, 0.91),
        ("target", True, 400, 1.0, 0.0, 0.86),
    ):
        cells = pred.project(pilots, 4400, mode, separate=separate)["cells"]
        legs = cells["Dprimary/EY1"]["legs"]
        a = 0 if mode in ("target", "plugin") else c * c / p
        mean = legs["mean"]
        assert (mean["pilot_n"], mean["worst_n"], mean["c"]) == (p, 1200, c)
        assert (mean["b"], mean["a"]) == pytest.approx((math.log(ratio), a))
        assert (legs["bias"]["delta"], legs["bias"]["pilot_n"]) == (bias, p)
        assert (legs["coverage"]["x"], legs["coverage"]["pilot_n"]) == (round(0.95 * p), p)
        assert cells["D/EY1/all"]["legs"]["mean"]["b"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        "phase",
        "bypasses",
        "numerical_failures",
        "superseded",
        "coverage",
        "valid",
        "tau",
        "resolved",
        "sd",
    ],
)
def test_invalid_pilot_leg_blocks_sizing(bad):
    pilots = _pilots()
    row = pilots["D"]
    target = row["EY1"]
    group = target["groups"]["final_unlabelled"]
    scale = group["inference"]
    if bad in ("phase", "bypasses", "numerical_failures"):
        row[bad] = {"phase": "pooled", "bypasses": 19, "numerical_failures": 1}[bad]
    elif bad == "superseded":
        target[bad] = _rate(1, 6400)
    elif bad == "coverage":
        group[bad] = _rate(380, 400)
    elif bad == "valid":
        scale["bootstrap"][bad] = 9999
    elif bad == "tau":
        scale["bootstrap"]["median"][bad] = math.nan
    elif bad == "resolved":
        scale[bad] = False
    else:
        scale[bad] = 0.0
    with pytest.raises(ValueError):
        pred.validate(pilots)


def _inventory():
    expected = {"L/ATE": {"bias"}}
    calibration = set()
    for target in ("EY1", "ATE"):
        expected[f"S/{target}"] = {"detection", "incremental"}
        expected[f"SW/{target}"] = {"detection"}
        expected[f"Dprimary/{target}"] = {"coverage", "mean", "bias"}
        expected[f"Dnegative/{target}"] = {"coverage", "mean", "median"}
        for law in ("D", "W"):
            key = f"{law}/{target}"
            expected[f"{key}/yield"] = {"yield"}
            for group in ("all", "final_unlabelled"):
                name = f"{key}/{group}"
                calibration.add(name)
                expected[name] = {"coverage", "mean", "median"}
                if group != "all":
                    expected[name].add("resample")
    return expected, calibration


def test_each_statistical_leg_and_resample_charge_enters_each_applicable_bound_once(monkeypatch):
    # At the design yield the resampling bound underflows. Make all charges
    # measurable, including the four coincident subset charges and rare controls.
    assert pred.resample_miss(40, 12) == pytest.approx(10000 * binom.cdf(1, 40, 0.30))
    assert pred.resample_miss(40, 1) == 1

    def resample(r, k):
        assert (r, k) == (4400, 4373)
        return 0.002

    monkeypatch.setattr(pred, "resample_miss", resample)

    def charged(fn):
        def leg(*args, **kwargs):
            return {**fn(*args, **kwargs), "miss": 0.001}

        return leg

    for f in ("count_miss", "ratio_miss", "bias_miss"):
        monkeypatch.setattr(pred, f, charged(getattr(pred, f)))
    result = pred.project(_pilots(), 4400, "target")
    expected, calibration = _inventory()
    assert result["cells"].keys() == expected.keys()
    assert len(expected) == 21 and len(calibration) == 8
    for key, names in expected.items():
        cell = result["cells"][key]
        assert cell["legs"].keys() == names
        misses = [0.002 if name == "resample" else 0.001 for name in names]
        assert cell["pass_lower"] == pytest.approx(1 - sum(misses), abs=1e-14)
    assert result["calibration_lower"] == pytest.approx(1 - 24 * 0.001 - 4 * 0.002, abs=1e-14)
    assert result["joint_lower"] == pytest.approx(1 - 47 * 0.001 - 4 * 0.002, abs=1e-14)
    assert result["passes"]
    cells = result["cells"]
    # An omitted primary bias would have no effect in the centered fixed case.
    # Here even one omitted charge must be rejected by the inventory guard.
    del cells["Dprimary/EY1"]["legs"]["bias"]
    with pytest.raises(ValueError):
        pred._aggregate(cells, sorted(calibration))


def test_search_keeps_every_smaller_candidate_and_requires_all_three_predictions():
    pilots = _pilots()
    result = pred.search(pilots)
    r = result["candidate"]
    assert r is not None and 4400 <= r <= 20000
    steps = result["steps"]
    assert [s["r"] for s in steps if s["r"] <= r] == list(range(400, r + 1, 400))
    passing = []
    for step in steps:
        ok = True
        for mode in ("pooled", "unpooled", "target"):
            p = step[mode]
            meets = (
                p["minimum_cell"] >= 0.90
                and p["calibration_lower"] >= 0.95
                and p["joint_lower"] >= 0.90
            )
            assert p["passes"] == meets
            ok &= meets
        assert step["passes"] == ok
        if ok:
            passing.append(step["r"])
    assert min(passing) == r
    assert min(step["r"] for step in steps if step["target"]["passes"]) == 4400
    # Neither the historical new-arm penalty nor plug-in success may bind.
    assert pred.project(pilots, 4400, "plugin")["passes"]
    assert not pred.project(pilots, 4400, "unpooled")["passes"]
    assert not pred.project(pilots, r, "historical")["passes"]
    for size in (r - 400, r):
        assert all(
            pred.project(pilots, size, m)["passes"] for m in ("pooled", "unpooled", "target")
        ) == (size == r)


def test_limits_keep_fixed_controls_and_distinguish_unknown_activation():
    pilots = _pilots()
    finite = pred.project(pilots, 4400, "pooled")
    for entry in finite["activation"].values():
        assert entry["max_nonlabels_on_pass"] == 27
        assert entry["additional_miss_bound"] == 0
    for limit in ("analytic", "grid"):
        reading = pred.project(pilots, 20000, "pooled", limit=limit)
        assert reading["excludes_conditional_activation"]
        assert all("unknown" in row["eventual"] for row in reading["activation"].values())
        for cell in ("Dprimary/EY1", "Dprimary/ATE", "Dnegative/EY1", "Dnegative/ATE", "L/ATE"):
            assert reading["cells"][cell] == finite["cells"][cell]
    # Outside the reviewed ladder, nonlabels can trigger the extra gate even
    # on detection success. Use a hypothetical K that admits just one count.
    assert pred._activation(6000, 3000, 200, 400, 0.50) == pytest.approx(binom.pmf(3000, 6000, 0.5))
    assert pred._activation(6000, 3001, 200, 400, 0.50) == 0


def test_no_common_pass_preserves_ceiling_and_both_limits(monkeypatch):
    # Isolate the search from the arithmetic. At each step exactly one
    # binding prediction fails, while both nonbinding sensitivities pass.
    modes = ("pooled", "unpooled", "target")

    def staggered(pilots, r, mode, *, separate=False, limit=None):
        ok = mode != modes[(r // 400) % 3] or limit == "analytic"
        return {
            "passes": ok,
            "joint_lower": 0.91 if ok else 0.89,
            "minimum_cell": 0.99,
            "calibration_lower": 0.96,
            "below_90": [],
            "limiting_legs": [],
            "limit": limit,
        }

    monkeypatch.setattr(pred, "project", staggered)
    result = pred.search(_pilots())
    assert result["candidate"] is None
    assert [s["r"] for s in result["steps"]] == list(range(400, 20001, 400))
    assert {"4400", "20000"} <= result["details"].keys()
    for limit in ("analytic", "grid"):
        assert result["limits"][limit]["target"]["limit"] == limit
    assert result["quadrature_loss"][modes[50 % 3]]["changes_pass"]
    assert result["reviewed_shortfalls"] == []


def test_cli_pins_raw_summary_uses_fresh_blocks_and_protects_output(tmp_path, monkeypatch, capsys):
    pilots = _pilots()
    for seed, row in enumerate(pilots.values(), start=1):
        n = row["draws"]
        row.update(
            bootstrap_seed=seed,
            exits={"limit": 4, "tolerance": n - 4},
            warned=_rate(0, n),
            warnings={},
        )

    def descriptive(phase, n):
        return {
            law: {
                "setting": law,
                "phase": phase,
                "draws": n,
                "numerical_failures": 0,
                "bootstrap_seed": n + i,
            }
            for i, law in enumerate(("D", "W"))
        }

    fresh = {law: pilots[law] for law in ("D", "W")}
    flags = {
        f"{law}/{target}/{group}": [f"flag-{law}-{target}-{group}"]
        for law in fresh
        for target in ("EY1", "ATE")
        for group in ("all", "final_unlabelled")
    }
    summary = {
        "original": {**pilots, **descriptive("pilot", 400)},
        "fresh": fresh,
        "pooled": descriptive("pooled", 6800),
        "diagnostics": {k: {"flags": v} for k, v in flags.items()},
        "run": "synthetic",
        "draws_sha256": "a" * 64,
    }
    path = tmp_path / "summary.json"
    output = tmp_path / "projection.json"
    raw = json.dumps(summary, indent=3).encode() + b"\r\n"
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    calls = []

    def search(selected):
        assert selected == pilots
        calls.append(True)
        return {"candidate": 8000}

    monkeypatch.setattr(pred, "search", search)

    def invoke(pin):
        monkeypatch.setattr(
            sys,
            "argv",
            ["predictive", "--summary", str(path), "--sha256", pin, "--output", str(output)],
        )
        pred.main()

    with pytest.raises(SystemExit) as refusal:
        invoke("0" * 64)
    assert refusal.value.code == 2 and "SHA-256 mismatch" in capsys.readouterr().err
    assert not calls and not output.exists()

    invoke(digest)
    result = json.loads(output.read_bytes())
    assert calls == [True] and result["candidate"] == 8000
    assert result["summary_sha256"] == digest
    assert result["inputs"]["draws_sha256"] == summary["draws_sha256"]
    assert result["extension_flags"] == flags
    for law, row in fresh.items():
        assert result["inputs"]["settings"][law]["bootstrap_seed"] == row["bootstrap_seed"]

    output.write_bytes(b"prior result")
    with pytest.raises(FileExistsError):
        invoke(digest)
    assert output.read_bytes() == b"prior result"
