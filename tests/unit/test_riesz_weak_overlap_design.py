"""The pre-run design of the ``riesz-weak-overlap`` draft (R1 plan 5.5).

Recomputed here: law WO's truths at each overlap rung by two quadrature routes, the reach of
its true propensity (about 0.11, 0.03 and 0.01), the declared threshold rule and the firing
rule on synthetic statistics (each must move the way the plan says), the extreme-representer
statistics against a hand computation on a live fit, and the seeds. The pilot checks (the
thresholds the rule gives and the response and coverage gates' pass probabilities) read
:data:`tests.studies.riesz_weak_overlap_pilot.DRAWS_CSV` and skip until the pilot is committed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from tests.studies import _riesz_laws as laws
from tests.studies import riesz_sizing as sizing
from tests.studies import riesz_study_tools as tools
from tests.studies import riesz_weak_overlap as study
from tests.studies import riesz_weak_overlap_pilot as pilot
from tests.studies import riesz_weak_overlap_properties as properties
from tests.studies.evidence.registry import registered

pytestmark = pytest.mark.xdist_group("riesz_weak_overlap_design")

ROUTE_TOLERANCE = 1e-5
#: The plan rounds the propensity's reach to two digits.
REACH_TOLERANCE = 0.006
GATE_PROBABILITY = 0.95


@pytest.mark.parametrize("rung", study.RUNGS)
def test_the_truths_agree_by_two_routes(rung: str) -> None:
    law = laws.overlap_law(rung)
    coarse = laws.arm_truths(law)
    dense = laws.arm_truths(law, laws.DENSE, dense=True)
    for key, value in coarse.items():
        assert dense[key] == pytest.approx(value, abs=ROUTE_TOLERANCE), (rung, key)
    assert study.TRUTHS[rung] == coarse


def test_the_propensity_reach_grows_with_the_scale() -> None:
    reach = {}
    for rung in study.RUNGS:
        law = laws.overlap_law(rung)
        grid = laws.arm_grid(law, laws.DENSE, dense=True)
        g = law.g(grid.w1, grid.w2, grid.w3)
        reach[rung] = float(min(g.min(), (1.0 - g).min()))
    # The logit's least value is -2.1 s, at the corner W = (-1, 1, 0), which the Gauss nodes
    # approach to 2e-3: the plan's "about 0.11, 0.03 and
    # 0.01" read 0.109, 0.022 and 0.0042 exactly.
    for rung, scale in laws.OVERLAP_SCALES.items():
        assert reach[rung] == pytest.approx(float(expit(-2.1 * scale)), rel=2e-3), rung
    assert reach["moderate"] == pytest.approx(0.11, abs=REACH_TOLERANCE)
    variances = [study.TRUTHS[rung]["var_ate"] for rung in study.RUNGS]
    assert variances == sorted(variances)


def test_the_threshold_rule_is_the_declared_midpoint() -> None:
    rng = np.random.default_rng(3)
    rows = []
    for rung, centre in (("moderate", 5.0), ("severe", 40.0)):
        for arm in study.ARMS:
            ratio = np.exp(rng.normal(np.log(centre), 0.2, 400))
            share = (
                rng.uniform(0.0, 0.001, 400) if rung == "moderate" else rng.uniform(0.01, 0.03, 400)
            )
            kish = rng.uniform(0.8, 0.9, 400) if rung == "moderate" else rng.uniform(0.2, 0.4, 400)
            rows.append(
                pd.DataFrame(
                    {
                        "rung": rung,
                        "arm": arm,
                        "max_over_median": ratio,
                        "share_above_20": share,
                        "kish_share": kish,
                    }
                )
            )
    table = pd.concat(rows, ignore_index=True)
    thresholds = study.thresholds_from_pilot(table)
    moderate, severe = table[table["rung"] == "moderate"], table[table["rung"] == "severe"]
    a = np.quantile(moderate["max_over_median"], study.MODERATE_QUANTILE)
    b = np.quantile(severe["max_over_median"], study.SEVERE_QUANTILE)
    assert thresholds["max_over_median"] == pytest.approx(np.sqrt(a * b))
    assert a < thresholds["max_over_median"] < b
    assert moderate["kish_share"].min() > thresholds["kish_share"] > severe["kish_share"].max()
    assert (
        moderate["share_above_20"].max()
        < thresholds["share_above_20"]
        < severe["share_above_20"].min()
    )
    fired = {
        rung: np.mean([tools.fires(row, thresholds) for row in group.to_dict("records")])
        for rung, group in table.groupby("rung")
    }
    assert fired["moderate"] < 0.02 and fired["severe"] > 0.98


def test_the_diagnostic_fires_on_any_statistic() -> None:
    thresholds = {"max_over_median": 10.0, "share_above_20": 0.002, "kish_share": 0.6}
    quiet = {"max_over_median": 5.0, "share_above_20": 0.0, "kish_share": 0.9}
    assert not tools.fires(quiet, thresholds)
    for key, value in (("max_over_median", 11.0), ("share_above_20", 0.003), ("kish_share", 0.5)):
        assert tools.fires(quiet | {key: value}, thresholds), key


def test_the_statistics_read_the_observed_representer() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        readings = {}
        for rung in ("moderate", "severe"):
            frame = laws.overlap_law(rung).draw(study.N, 41)
            result = study.fit("analytic", frame, 42)
            readings[rung] = tools.overlap_statistics(result)
            treated = frame["A"].to_numpy() == 1
            by_hand = {"max_over_median": 0.0, "share_above_20": 0.0, "kish_share": 1.0}
            for stage in result.stacks[0]:
                alpha = np.abs(np.asarray(stage.omega_observed, dtype=float))
                cell = alpha[alpha != 0.0]
                assert cell.size in (treated.sum(), (~treated).sum())
                ess = cell.sum() ** 2 / np.sum(cell**2)
                by_hand["max_over_median"] = max(
                    by_hand["max_over_median"], cell.max() / np.median(cell)
                )
                by_hand["share_above_20"] = max(by_hand["share_above_20"], np.mean(cell > 20.0))
                by_hand["kish_share"] = min(by_hand["kish_share"], ess / cell.size)
            assert readings[rung] == pytest.approx(by_hand, rel=1e-12)
    for key in ("max_over_median", "share_above_20"):
        assert readings["severe"][key] > readings["moderate"][key], key
    assert readings["severe"]["kish_share"] < readings["moderate"]["kish_share"]


def test_the_response_rows_fail_until_the_thresholds_are_fixed() -> None:
    assert study.THRESHOLDS is None
    rows = pd.DataFrame(
        {
            "cell": list(study.RESPONSE_CELLS),
            "max_over_median": 1.0,
            "share_above_20": 0.0,
            "kish_share": 1.0,
        }
    )
    frame = properties.response_rows(rows, ["property", "cell", "passed"])
    assert not frame["passed"].any()


def test_the_declared_cells_are_what_the_driver_writes() -> None:
    written = {
        (family, name) for rung in study.RUNGS for family, name, *_ in properties._cells(rung)
    }
    declared = {(f, c) for f, cells in study.PROPERTY_CELLS.items() for c in cells}
    assert written == declared
    assert set(study.RESPONSE_CELLS) <= {name for _, name in written}


def test_the_seeds_are_fresh() -> None:
    roots = {r.seed for r in registered()} | {r.resampling_seed for r in registered()}
    assert study.SEED not in roots and study.RESAMPLING_SEED not in roots
    assert study.SLUG not in {r.slug for r in registered()}


# ---------------------------------------------------------------------------- pilot readings


def _pilot() -> pd.DataFrame:
    if not pilot.DRAWS_CSV.exists():
        pytest.skip("the weak-overlap threshold pilot is not committed yet")
    return pd.read_csv(pilot.DRAWS_CSV)


def test_the_declared_thresholds_are_the_rule_on_the_pilot() -> None:
    table = _pilot()
    assert study.THRESHOLDS is not None, "fix THRESHOLDS from the pilot in the declaration"
    assert study.thresholds_from_pilot(table) == pytest.approx(dict(study.THRESHOLDS))


def test_the_response_and_coverage_gates_pass_with_probability_95() -> None:
    table = _pilot()
    thresholds = study.thresholds_from_pilot(table)
    for (rung, arm), group in table.groupby(["rung", "arm"]):
        draws = len(group)
        fired = sum(tools.fires(row, thresholds) for row in group.to_dict("records"))
        if rung == "severe":
            p = sizing.proportion_gate(
                fired, draws, study.PROPERTY_REPLICATES, lower=study.SEVERE_FIRING_FLOOR
            )
            assert p >= GATE_PROBABILITY, (arm, rung, p)
        if rung == "moderate":
            p = sizing.proportion_gate(
                fired, draws, study.PROPERTY_REPLICATES, upper=study.MODERATE_FIRING_CEILING
            )
            assert p >= GATE_PROBABILITY, (arm, rung, p)
            covered = int(group["covered"].sum())
            p = sizing.proportion_gate(covered, draws, study.PROPERTY_REPLICATES, lower=0.90)
            assert p >= GATE_PROBABILITY, (arm, "coverage", p)
