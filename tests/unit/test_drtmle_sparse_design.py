"""X314 prospective arithmetic and audit mutations. No estimator fits."""

import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.stats import binom, norm

from tests.studies import drtmle_sparse_support_metrics as metrics
from tests.studies import drtmle_sparse_support_sizing as sizing
from tests.studies.drtmle_sparse_support import CELLS
from tests.studies.evidence.inference import clopper_pearson


def _cp(k, n):
    return clopper_pearson(k, n, confidence_level=0.99)


def test_binding_integer_endpoints_and_every_admitted_sample_size():
    assert {key: v[1] for key, v in CELLS.items()} == metrics.REGISTERED
    assert sum(metrics.REGISTERED.values()) == 32800
    for p, k, alternative, bound in ((0.99, 4373, 0.999, 5e-14), (0.50, 2286, 0.70, 5e-139)):
        assert sizing.minimum(4400, p) == k
        assert _cp(k - 1, 4400).low < p <= _cp(k, 4400).low
        assert 0 < binom.cdf(k - 1, 4400, alternative) < bound
    worst = 0.0
    for r in range(4356, 4401):
        low = int(binom.isf(0.005, r, 0.92)) + 1
        high = int(binom.ppf(0.005, r, 0.98)) - 1
        assert _cp(low - 1, r).low < 0.92 <= _cp(low, r).low
        assert _cp(high, r).high <= 0.98 < _cp(high + 1, r).high
        if r == 4356:
            assert (low, high) == (4054, 4243)
        miss = binom.cdf(low - 1, r, 0.95) + binom.sf(high, r, 0.95)
        if r >= 4373:
            worst = max(worst, miss)
    projection = sizing.coverage_miss(4400, 0.95, subset=True)
    assert projection["first_n"] == 4373 and projection["last_n"] == 4400
    assert projection["miss"] == pytest.approx(worst, abs=1e-16)
    assert sizing.coverage_miss(4400, 0.95, subset=False)["miss"] == pytest.approx(miss, abs=1e-16)


def test_prospective_family_and_controls_include_bootstrap_precision():
    zero_noise = sum(
        norm.cdf(norm.isf(0.005) + sign * math.sqrt(4356) * math.log(limit) / 0.8)
        for sign, limit in ((1, 0.93), (-1, 1.07))
    )
    assert zero_noise == pytest.approx(0.001647, abs=0.000002)
    assert sizing.ratio_miss(4356, 1.0, 0.8) > zero_noise
    projection = sizing.power()
    assert projection["bootstrap_order"] == 50
    assert projection["first_400_step"] == 4400
    assert not sizing._project(None, 4000, observed=False)["meets_target"]
    at = projection["at_target"]
    assert at["calibration_lower"] >= 0.95 and at["joint_lower"] >= 0.90
    assert at["meets_target"] and not at["below_90"]
    cells = at["cells"]
    assert len(cells) == 21
    for key in ("L/ATE", "Dnegative/EY1", "Dnegative/ATE"):
        assert cells[key]["pass_lower"] > 0.99999
    k = cells["Dprimary/EY1"]["legs"]["coverage"]["required"]
    assert _cp(k - 1, 1200).low < 0.90 <= _cp(k, 1200).low
    k = cells["Dnegative/EY1"]["legs"]["coverage"]["maximum"]
    assert _cp(k, 1200).high < 0.92 <= _cp(k + 1, 1200).high


def _row(i):
    def target(truth, scale):
        point = truth + (0.01 if i else -0.01)
        before = {
            "label_count": 4000.0,
            "margin": 0.0,
            "df": 100,
            "interval": "range_logit" if scale == "logit" else "mover",
            "multiplier": 1.0,
            "point": point,
            "se": 0.012,
            "lower": point - 0.025,
            "upper": point + 0.025,
        }
        return {
            **before,
            "truth": truth,
            "before": {**before, "status": "influence_curve"},
            "arms": {
                arm: {
                    "m": 4000,
                    "raw": 4000.0,
                    "calibrated": 4000.0,
                    "coefficient": 4000.0,
                    "t_calibrated": 0.0,
                    "t_coefficient": 0.0,
                }
                for arm in (["1"] if scale == "logit" else ["0", "1"])
            },
            "scale": scale,
            "status": "influence_curve",
            "support": "supported",
            "old": False,
            "calibrated": False,
            "floors": False,
            "final": False,
            "superseded": False,
        }

    return {
        "phase": "smoke",
        "setting": "D",
        "n": 8000,
        "draw": i,
        "check_bypass": True,
        "diagnostics": {
            "bypass": True,
            "converged": i == 1,
            "warnings": [],
            "numerical_identity": True,
            "rule_agreement": True,
            "exit_reason": "ok" if i else "limit",
            "rounds": 3,
            "fallbacks": [],
            "crossings": [],
        },
        "EY1": target(0.38, "logit"),
        "ATE": target(0.0, "identity"),
    }


def test_superseded_reports_still_require_matching_sparse_statuses():
    row = _row(0)
    target = row["EY1"]
    target.update(superseded=True, status="reduced_regression_plugin")
    metrics.validate_row(row)

    target["before"]["status"] = "sparse_arm_plugin"
    with pytest.raises(ValueError, match="status mismatch"):
        metrics.validate_row(row)
    target["before"]["status"] = "influence_curve"

    # The sensitivity decision is internally consistent, but the saved
    # final status disagrees with the label that the live audit requires.
    arm = target["arms"]["1"]
    arm.update(coefficient=40.0, t_coefficient=math.sqrt(1 / 40 - 1 / 4000))
    target["final"] = True
    with pytest.raises(ValueError, match="status mismatch"):
        metrics.validate_row(row)


def test_registered_denominator_drift_stops_replay(monkeypatch):
    monkeypatch.setitem(metrics.REGISTERED, "D", CELLS["D"][1] - 1)
    with pytest.raises(ValueError, match="registered denominator mismatch"):
        metrics.summarize("D", [], phase="registered", bootstrap_seed=73)


def test_pool_preserves_block_keys_reselects_and_audits_both_bypasses(monkeypatch):
    seeds = []
    monkeypatch.setattr(metrics, "_bootstrap", lambda p, s, mask, seed: seeds.append(seed) or {})
    rows = []
    for phase, n in (("extension", 6400), ("pilot", 400)):
        for i in range(n):
            row = _row(i)
            row.update(phase=phase, check_bypass=i < 20)
            row["diagnostics"]["bypass"] = i < 20
            rows.append(row)
    fresh = metrics.summarize("D", rows[:6400], phase="extension", bootstrap_seed=71)
    assert fresh["bypasses"] == 20 and set(seeds) == {71}
    seeds.clear()
    pooled = metrics.summarize("D", rows, phase="pooled", bootstrap_seed=73)
    assert pooled["bypasses"] == 40 and set(seeds) == {73}
    assert pooled["ATE"]["groups"]["all"]["coverage"]["denominator"] == 6800
    assert pooled["ATE"]["groups"]["all"]["original"]["bias"] == pytest.approx(0.01 * 6796 / 6800)
    rows[-1] = rows[399]
    with pytest.raises(ValueError, match="denominator"):
        metrics.summarize("D", rows, phase="pooled", bootstrap_seed=73)


def test_audit_refuses_hidden_failures_and_wrong_denominators(monkeypatch):
    def summarize(rows):
        return metrics.summarize("D", rows, phase="smoke", bootstrap_seed=73)

    for bad in ([_row(0)], [_row(0), _row(0)], [_row(0), _row(1), _row(2)]):
        with pytest.raises(ValueError, match="denominator"):
            summarize(bad)
    for key, value in [
        ("truth", 0.4),
        ("point", 0.35),
        ("se", 0.01),
        ("lower", np.nan),
        ("scale", "identity"),
        ("old", True),
    ]:
        row = _row(0)
        row["EY1"][key] = value
        with pytest.raises(ValueError):
            metrics.validate_row(row)
    for key in ("bypass", "numerical_identity", "rule_agreement"):
        row = _row(0)
        row["diagnostics"][key] = False
        with pytest.raises(ValueError):
            metrics.validate_row(row)
    row = _row(0)
    arm = row["EY1"]["arms"]["1"]
    arm["coefficient"] = 40.0
    arm["t_coefficient"] = math.sqrt(1 / 40 - 1 / 4000)
    with pytest.raises(ValueError, match="wrong decision"):
        metrics.validate_row(row)
    row["EY1"].update(final=True, status="sparse_arm_plugin")
    metrics.validate_row(row)
    with pytest.raises(KeyError):
        metrics.validate_row({"setting": "D", "failure": "fit"})
    monkeypatch.setattr(metrics, "_bootstrap", lambda *args: {})
    result = summarize([_row(0), _row(1)])
    assert result["converged"]["fraction"] == 0.5
    assert result["EY1"]["groups"]["all"]["coverage"]["denominator"] == 2
    assert "gates" not in result["EY1"]


def test_reselect_and_recompute_median_and_within_subset_sd(monkeypatch):
    # Two deterministic full-draw index sequences give four and three selected
    # rows. The last row lies far outside the selected range.
    class Fixed:
        def integers(self, n, size):
            assert n == 5 and size == (2, 5)
            return np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 4]])

    monkeypatch.setattr(metrics.np.random, "default_rng", lambda seed: Fixed())
    monkeypatch.setattr(metrics, "BOOTSTRAPS", 2)
    records = [
        {"truth": 0.4, "point": p, "se": se, "lower": 0.01, "upper": 0.99, "scale": "logit"}
        for p, se in zip([0.2, 0.3, 0.4, 0.5, 0.95], [0.01, 0.02, 0.03, 0.12, 0.14], strict=True)
    ]
    selected = np.array([True, True, True, True, False])
    group = metrics._groups(records, {"unlabelled": selected}, 57)["unlabelled"]
    assert group["share"]["fraction"] == 0.8 and group["coverage"]["denominator"] == 4
    y = np.array([0.2, 0.3, 0.4, 0.5])
    s = np.array([0.01, 0.02, 0.03, 0.12])
    for scale in ("original", "inference"):
        if scale == "inference":
            s = s / y / (1 - y)
            y = np.log(y / (1 - y))
        report = group[scale]
        expected = [np.median(s[i:]) / np.std(y[i:], ddof=1) for i in (0, 1)]
        assert report["median"] == pytest.approx(expected[0])
        assert report["rms"] != pytest.approx(expected[0])
        assert report["bootstrap"]["median"]["ci"] == pytest.approx(
            np.quantile(expected, [0.005, 0.995])
        )


def _group(n=4400, total=4400):
    return {
        "share": metrics._rate(n, total),
        "coverage": metrics._rate(round(0.95 * n), n),
        "inference": {
            "resolved": True,
            "standardized_bias": 0.0,
            "bias_ci": [-0.1, 0.1],
            "mean": 1.0,
            "median": 1.0,
            "bootstrap": {k: {"ci": [0.95, 1.05], "tau": 0.75} for k in ("mean", "median", "rms")},
        },
    }


def test_indiscriminate_rules_and_each_calibration_leg_are_detected():
    report = {
        "groups": {k: _group() for k in ("all", "final_unlabelled", "final_sparse")},
        "incremental": metrics._rate(3300, 4400),
    }
    for law, group in (
        ("D", "final_unlabelled"),
        ("W", "final_unlabelled"),
        ("S", "final_sparse"),
        ("SW", "final_sparse"),
    ):
        assert all(metrics.gates(law, "EY1", report).values())
        changed = deepcopy(report)
        changed["groups"][group]["share"] = metrics._rate(0, 4400)
        assert not all(metrics.gates(law, "EY1", changed).values())
    for key in ("all", "final_unlabelled"):
        for leg in ("mean", "median", "coverage"):
            changed = deepcopy(report)
            view = changed["groups"][key]
            if leg == "coverage":
                view["coverage"]["ci"][0] = 0.91
            else:
                view["inference"]["bootstrap"][leg]["ci"][0] = 0.92
            assert not all(metrics.gates("D", "EY1", changed).values())


def test_at_target_and_plugin_use_each_pilot_dispersion_and_do_not_excuse_departures():
    pilots = {
        law: {
            "phase": "pilot",
            "setting": law,
            "draws": 400,
            "numerical_failures": 0,
            "converged": metrics._rate(400, 400),
        }
        for law in CELLS
    }
    with pytest.raises(ValueError, match="settings"):
        sizing.power({"D": pilots["D"]})
    for row in pilots.values():
        for target in metrics.TARGETS:
            sparse = row["setting"] in ("S", "SW")
            row[target] = {
                "groups": {
                    "all": _group(400, 400),
                    "final_unlabelled": _group(0 if sparse else 400, 400),
                    "final_sparse": _group(400 if sparse else 0, 400),
                },
                "incremental": metrics._rate(300 if sparse else 0, 400),
                "negative": _group(400, 400),
            }
    broken = deepcopy(pilots)
    broken["D"]["ATE"]["groups"]["final_unlabelled"]["coverage"]["denominator"] = 399
    with pytest.raises(ValueError, match="denominator"):
        sizing.power(broken)
    changed = pilots["D"]["ATE"]["groups"]["final_unlabelled"]["inference"]
    changed["median"] = 0.83
    changed["bootstrap"]["median"]["tau"] = 1.6
    result = sizing.power(pilots)
    name = "D/ATE/final_unlabelled"
    assert name in result["extend_or_diagnose"]
    leg = result["at_target"]["cells"][name]["legs"]["median"]
    assert leg["tau"] == 1.6 and leg["ratio"] == 1.0 and leg["pilot_ratio"] == 0.83
    assert result["plugin"]["cells"][name]["legs"]["median"]["ratio"] == 0.83
    assert not result["at_target"]["meets_target"] and result["first_400_step"] > 4400
    with pytest.raises(ValueError, match="denominator"):
        sizing.power(pilots, extension=True)
    for law in ("D", "W"):
        row = pilots[law]
        row.update(phase="extension", draws=6400, converged=metrics._rate(6400, 6400))
        for target in metrics.TARGETS:
            report = row[target]
            report["incremental"] = metrics._rate(0, 6400)
            for key in report["groups"]:
                report["groups"][key] = _group(0 if key == "final_sparse" else 6400, 6400)
    power = sizing.power(pilots, extension=True)
    assert power["plugin"]["main_r"] == 4400
    assert power["plugin"]["cells"][name]["legs"]["median"]["ratio"] == 1.0
    pilots["W"].update(phase="pooled", draws=6800)
    with pytest.raises(ValueError, match="denominator"):
        sizing.power(pilots, extension=True)


def test_truths_against_separate_integrals():
    from tests.studies.drtmle_sparse_support_laws import truths
    from tests.studies.sparse_arm_support_laws import law_truths

    witness = law_truths({"type": "mix"}, {})
    for name in metrics.TARGETS:
        assert truths("S")[name] == pytest.approx(witness[name.lower()], abs=1e-12)
    for law in ("D", "DA", "Dnegative", "Dprimary", "SW", "W"):
        assert truths(law) == pytest.approx({"EY1": 0.7 * 0.2 + 0.3 * 0.8, "ATE": 0.0}, abs=1e-12)
    # Independent one-dimensional normal integral instead of L's tensor product.
    z, w = np.polynomial.hermite_e.hermegauss(200)

    def mean(a):
        return float(
            w @ (1 / (1 + np.exp(0.2 - 0.5 * a - math.sqrt(5) * z))) / math.sqrt(2 * math.pi)
        )

    assert truths("L") == pytest.approx({"EY1": mean(1), "ATE": mean(1) - mean(0)}, abs=1e-11)


@pytest.mark.parametrize("mover", [False, True])
def test_negative_covariance_and_report_scales(mover):
    from scipy.stats import t

    from tests.studies.drtmle_sparse_support_readings import control_reports

    def control(a):
        return control_reports(
            np.array([[0.0009, 0.0003], [0.0003, 0.0004]]),
            factor=a,
            points=(0.45, 0.35),
            multipliers=(1.04, 1.09),
            dfs=(41, 51, 61, 71),
            margins=(0.002, 0.003),
            mover=mover,
        )

    unit, shrunk = control(1), control(0.70)

    def endpoint(p, s, df, sign, margin=0.0):
        odds = p / (1 - p) * math.exp(sign * (t.isf(0.025, df) * s + margin) / p / (1 - p))
        return odds / (1 + odds)

    for factor, report in ((1.0, unit), (0.70, shrunk)):
        ey, ate = report["EY1"], report["ATE"]
        assert ate["correlation"] == pytest.approx(0.50)
        sy = 0.03 * factor * math.sqrt(1.04)
        sa = math.sqrt(0.0007 * 1.09) * factor
        assert ey["se"] == pytest.approx(sy)
        assert ate["se"] == pytest.approx(sa)
        for sign, field in ((-1, "lower"), (1, "upper")):
            assert ey[field] == pytest.approx(endpoint(0.45, sy, 41, sign, 0.002), abs=1e-12)
            if mover:
                a = endpoint(0.45, 0.03 * factor * math.sqrt(1.09), 61, sign) - 0.45
                b = endpoint(0.35, 0.02 * factor * math.sqrt(1.09), 71, -sign) - 0.35
                radius = math.sqrt(a * a + b * b + a * b)
            else:
                radius = t.isf(0.025, 51) * sa
            assert ate[field] == pytest.approx(0.10 + sign * (radius + 0.003), abs=1e-12)
    for target in metrics.TARGETS:
        a, b = unit[target], shrunk[target]
        assert a["lower"] < b["lower"] < b["upper"] < a["upper"]
        assert b["se"] == pytest.approx(0.70 * a["se"])


def test_w_main_only_falsifier_at_the_population_limits():
    p = np.array([0.25, 0.75])
    wrong = np.array([0.15, 0.85])

    def variance(arm, main_only):
        g, h = (p, wrong) if arm else (1 - p, 1 - wrong)
        k = 2 / g - 1 / h if main_only else 1 / g
        return 0.16 * (np.array([0.7, 0.3]) @ (g * k**2))

    def ratio(ate):
        def total(main_only):
            return variance(True, main_only) + (variance(False, main_only) if ate else 0.0756)

        return math.sqrt(total(True) / total(False))

    assert ratio(False) == pytest.approx(0.591, abs=0.001)
    assert ratio(True) == pytest.approx(0.629, abs=0.001)


def test_exit_strata_preserve_singletons_and_cross_final_flags():
    from tests.studies.drtmle_sparse_support_confirmation import _exit_strata

    rows = [_row(0), _row(1), _row(2)]
    for i, row in enumerate(rows):
        row["diagnostics"].update(
            exit_reason="cap" if i < 2 else "stall",
            scores={"mean": [-0.024, 0.01], "reduction": [0, 0], "mechanism": [0, 0]},
        )
    rows[0]["diagnostics"]["warnings"] = ["slow"]
    rows[0]["ATE"]["lower"] = 0.001
    failed, closed, stall = _exit_strata(rows)
    assert [s["draws"] for s in (failed, closed, stall)] == [1, 1, 1]
    assert not failed["converged"] and closed["converged"] and stall["exit_reason"] == "stall"
    assert failed["warnings"] == {"slow": 1}
    assert failed["scores"]["mean"] == [0.024] * 5
    assert failed["ATE"]["score_over_se_quantiles"]["mean"] == [2.0] * 5
    assert failed["ATE"]["coverage"] == metrics._rate(0, 1)
    assert failed["ATE"]["sd"] is None
    rows[0]["diagnostics"]["scores"]["mean"][0] = np.inf
    with pytest.raises(ValueError, match="scores"):
        _exit_strata(rows)


def test_extension_diagnostic_distinguishes_direction_exclusion_and_resolution():
    from tests.studies.drtmle_sparse_support_confirmation import _diagnostic

    old, new = _group(400, 400), _group(6400, 6400)
    old["inference"]["mean"] = 1.03
    new["inference"]["mean"] = 1.02
    new["inference"]["bootstrap"]["mean"]["ci"] = [1.01, 1.05]
    new["coverage"] = metrics._rate(5600, 6400)
    result = _diagnostic(old, new, 0.89, {"yield": False})
    assert result["legs"]["mean"]["fresh_exclusion_in_original_direction"]
    assert not result["legs"]["median"]["fresh_exclusion_in_original_direction"]
    assert set(result["flags"]) == {
        "inadequate_yield",
        "plugin_below_90",
        "mean_excludes_reference",
        "coverage_excludes_reference",
    }
    unresolved = {
        "share": metrics._rate(0, 6400),
        "coverage": metrics._rate(0, 0),
        "inference": {"resolved": False},
    }
    flags = _diagnostic(old, unresolved, 0.90, {"yield": False})["flags"]
    assert "plugin_below_90" not in flags and "fewer_than_3000" in flags
    assert all(f"{leg}_unresolved" in flags for leg in ("mean", "median", "coverage"))


def test_extension_uses_only_fresh_overlap_for_power(monkeypatch):
    from tests.studies import drtmle_sparse_support_confirmation as confirmation

    prior = {k: {"bootstrap_seed": i} for i, k in enumerate(CELLS, start=1)}
    old = {k: [_row(0)] for k in CELLS}
    new = {k: [_row(1)] for k in ("D", "W")}
    boot = {"D": 11, "W": 12, "pool_D": 13, "pool_W": 14}
    cells = {}
    for law in new:
        for target in metrics.TARGETS:
            groups = {k: _group() for k in ("all", "final_unlabelled")}
            prior[law][target] = {"groups": groups}
            for key in groups:
                cells[f"{law}/{target}/{key}"] = {"pass_lower": 0.90}

    def summarize(k, rows, *, phase, bootstrap_seed):
        pooled = phase == "pooled"
        assert rows == (old[k] + new[k] if pooled else new[k])
        assert bootstrap_seed == boot["pool_" + k if pooled else k]
        return {**prior[k], "phase": phase, "bootstrap_seed": bootstrap_seed}

    def power(summaries, *, extension):
        assert extension and summaries.keys() == prior.keys()
        for k, report in summaries.items():
            if k in new:
                assert report["phase"] == "extension"
            else:
                assert report is prior[k]
        return {"plugin": {"cells": cells}}

    monkeypatch.setattr(confirmation, "summarize", summarize)
    monkeypatch.setattr(confirmation, "power", power)
    monkeypatch.setattr(confirmation, "_exit_strata", len)
    report = confirmation.extension_report(old, {"summaries": prior}, new, boot)
    assert report["original"] is prior and report["diagnostics"].keys() == cells.keys()
    assert report["exit_strata"]["pooled"] == {"D": 2, "W": 2}
    boot["pool_D"] = boot["D"]
    with pytest.raises(ValueError, match="bootstrap"):
        confirmation.extension_report(old, {"summaries": prior}, new, boot)
