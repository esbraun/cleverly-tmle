"""The pre-run design of the ``riesz-weak-overlap`` study (R1 plan 5.5).

Recomputed here: law WO's truths at each overlap rung by two quadrature routes, the reach of
its true propensity (about 0.11, 0.03 and 0.01), the declared threshold rule and the firing
rule on synthetic statistics (each must move the way the plan says), the extreme-representer
statistics against a hand computation on a live fit, and the seeds. The pilot checks (the
thresholds the rule gives and the response and coverage gates' pass probabilities) read
:data:`tests.studies.riesz_weak_overlap_pilot.DRAWS_CSV` and skip until the pilot is committed.
"""

from __future__ import annotations

import functools
import warnings
from pathlib import Path
from typing import Any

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
    draws = study.THRESHOLD_DRAWS
    rows = []
    for rung, centre in (("moderate", 5.0), ("severe", 40.0)):
        for arm in study.ARMS:
            ratio = np.exp(rng.normal(np.log(centre), 0.2, draws))
            share = (
                rng.uniform(0.0, 0.001, draws)
                if rung == "moderate"
                else rng.uniform(0.01, 0.03, draws)
            )
            kish = (
                rng.uniform(0.8, 0.9, draws) if rung == "moderate" else rng.uniform(0.2, 0.4, draws)
            )
            rows.append(
                pd.DataFrame(
                    {
                        "rung": rung,
                        "replicate": np.arange(draws),
                        "arm": arm,
                        "max_over_median": ratio,
                        "share_above_20": share,
                        "kish_share": kish,
                    }
                )
            )
    table = pd.concat(rows, ignore_index=True)
    # The moderate extension's draws must not move the thresholds: extreme rows past
    # THRESHOLD_DRAWS would shift every statistic if the rule read them.
    extension = table[table["rung"] == "moderate"].assign(
        replicate=lambda frame: frame["replicate"] + draws,
        max_over_median=1e3,
        share_above_20=0.5,
        kish_share=0.05,
    )
    thresholds = study.thresholds_from_pilot(pd.concat([table, extension], ignore_index=True))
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


def _response_frame(severe: float, moderate: float, thresholds: Any) -> pd.DataFrame:
    """Response rows over 400 draws per cell whose shipped flag fires at the given rates, and
    whose study statistics would fire everywhere."""
    draws = 400
    rows = pd.DataFrame(
        [
            {
                "cell": name,
                "replicate": r,
                "failed_replicates": 0,
                "tails_extreme": float(r < (severe if "severe" in name else moderate) * draws),
                "max_over_median": 1e6,
                "share_above_20": 1.0,
                "kish_share": 0.0,
            }
            for name in study.RESPONSE_CELLS
            for r in range(draws)
        ]
    )
    return properties.response_rows(rows, ["property", "cell", "passed"], thresholds=thresholds)


def test_the_response_gate_reads_the_shipped_flag() -> None:
    """B2: the gate reads ``Tails.extreme``; the study statistics are reported beside it and
    never move the verdict (they fire everywhere here, which would fail the moderate cells)."""
    frame = _response_frame(1.0, 0.0, study.THRESHOLDS).set_index("cell")
    assert frame["passed"].all()
    assert (frame["study_firing_rate"] == 1.0).all()
    unset = _response_frame(1.0, 0.0, None).set_index("cell")
    assert unset["passed"].all() and unset["study_firing_rate"].isna().all()
    quiet = _response_frame(0.5, 0.0, study.THRESHOLDS).set_index("cell")
    noisy = _response_frame(1.0, 0.2, study.THRESHOLDS).set_index("cell")
    for name in study.RESPONSE_CELLS:
        severe = "severe" in name
        assert quiet.loc[name, "passed"] != severe, name
        assert noisy.loc[name, "passed"] == severe, name


def test_the_shipped_flag_is_the_fit_diagnostics() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flags = {}
        for rung in ("moderate", "severe"):
            result = study.fit("direct", laws.overlap_law(rung).draw(study.N, 41), 42)
            stages = [stage.diagnostics.tails for stage in result.stacks[0]]
            reading = tools.library_tails(result)
            assert reading["tails_extreme"] == float(any(t.extreme for t in stages))
            assert reading["tails_leverage"] == max(t.leverage for t in stages)
            flags[rung] = reading["tails_extreme"]
    assert flags == {"moderate": 0.0, "severe": 1.0}


def test_the_declared_cells_are_what_the_driver_writes() -> None:
    written = {
        (family, name) for rung in study.RUNGS for family, name, *_ in properties._cells(rung)
    }
    declared = {(f, c) for f, cells in study.PROPERTY_CELLS.items() for c in cells}
    assert written == declared
    assert set(study.RESPONSE_CELLS) <= {name for _, name in written}


def test_the_seeds_are_the_study_s_own() -> None:
    """The study is registered once, and no other registered study shares its seed roots."""
    others = [r for r in registered() if r.slug != study.SLUG]
    roots = {r.seed for r in others} | {r.resampling_seed for r in others}
    assert study.SEED not in roots and study.RESAMPLING_SEED not in roots
    assert [r.slug for r in registered()].count(study.SLUG) == 1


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
    """The response gate on the shipped flag (B2), refitted on the committed pilot draws."""
    table = _pilot()
    for (rung, arm), group in table.groupby(["rung", "arm"]):
        draws = len(group)
        fired = int(group["tails_extreme"].sum())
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


def _moderate(table: pd.DataFrame, arm: str) -> pd.DataFrame:
    return table.loc[(table["rung"] == "moderate") & (table["arm"] == arm)].sort_values("replicate")


def test_the_moderate_pilot_is_extended_to_1200_draws() -> None:
    table = _pilot()
    for arm in study.ARMS:
        assert len(_moderate(table, arm)) == pilot.DRAWS["moderate"] == 1_200
    for rung in ("weak", "severe"):
        assert (table["rung"] == rung).sum() == len(study.ARMS) * pilot.PILOT_DRAWS


@functools.cache
def _moderate_moments(mutate: str | None) -> sizing.OracleMoments:
    law = laws.overlap_law("moderate")
    truths = study.TRUTHS["moderate"]
    return sizing.pooled_moments(
        tools.arm_phi(law, pilot.draw("moderate", r), truths, mutate)[study.ESTIMAND]
        for r in range(pilot.DRAWS["moderate"])
    )


def test_the_oracle_condition_holds_on_the_pilot_rows_and_its_mutations_fail() -> None:
    _pilot()
    var_eff = study.TRUTHS["moderate"][f"var_{study.ESTIMAND}"]
    assert sizing.oracle_condition(_moderate_moments(None), var_eff)["passed"]
    assert not sizing.oracle_condition(_moderate_moments(None), 0.96 * var_eff)["passed"]
    for mutate in tools.ORACLE_MUTATIONS:
        assert not sizing.oracle_condition(_moderate_moments(mutate), var_eff)["passed"], mutate


def test_the_moderate_control_variate_ratio_is_inside_the_band() -> None:
    """Reported (5.5: the direct SE about 2.5% below the estimator's SD, ratio about 0.975)."""
    table = _pilot()
    var_eff = study.TRUTHS["moderate"][f"var_{study.ESTIMAND}"]
    ratios = {}
    for arm in study.ARMS:
        group = _moderate(table, arm)
        ratios[arm] = sizing.cv_ratio(
            group["estimate"].to_numpy(),
            group["std_error"].to_numpy(),
            group["oracle"].to_numpy(),
            var_eff,
            study.N,
        )
        assert sizing.SE_BAND[0] < ratios[arm] < sizing.SE_BAND[1], (arm, ratios[arm])
    assert ratios["direct"] < ratios["analytic"]


# ---------------------------------------------------------------- failure accounting (review B1)


@functools.cache
def _accounted() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A synthetic run (1,000 draws) that lost draw 4 of the moderate and severe rungs."""
    from tests.studies.evidence import property_failures as pf

    cells = [
        tools.SyntheticCell(
            family,
            name,
            role,
            rung,
            study.N,
            study.TRUTHS[rung][study.ESTIMAND],
            float(np.sqrt(study.TRUTHS[rung][f"var_{study.ESTIMAND}"] / study.N)),
            extra={
                "tails_extreme": float(rung == "severe"),
                "tails_ess_share": 0.5,
                "tails_leverage": 0.01,
                "max_over_median": 5.0,
                "share_above_20": 0.0,
                "kish_share": 0.9,
            },
        )
        for rung in study.RUNGS
        for family, name, role, _ in properties._cells(rung)
    ]
    rows = tools.synthetic_rows(cells, 1_000, seed=4)
    kept, records = tools.lose_draws(rows, cells, ("moderate", "severe"), replicate=4)
    kept = pf.stamp(kept, records)
    summary = properties.summarize_properties(kept)
    accounting = pf.property_accounting(
        kept, records, summary, record=study.STUDY, module=properties
    )
    return summary, accounting


@pytest.mark.parametrize(
    ("family", "leg", "cells"),
    [
        ("coverage_floor", "coverage floor", 2),
        ("diagnostic_response", "firing rate", 4),
        ("oracle_condition", "oracle condition", 2),
    ],
)
def test_a_lost_draw_is_accounted_on_the_family_rule(family: str, leg: str, cells: int) -> None:
    """B1: a lost draw is accounted on the family's own statistic and leaves the rows green."""
    from tests.studies.evidence import property_failures as pf

    summary, accounting = _accounted()
    gated = summary.loc[summary["property"] == family]
    assert len(gated) == cells and gated["passed"].astype(bool).all()
    rows = accounting.loc[accounting["property"] == family]
    assert set(rows["cell"]) == set(gated["cell"])
    assert pf.NOT_ACCOUNTABLE_LEG not in set(rows["leg"])
    assert rows["gate_passed"].all() and (rows["reason"] == pf.WITHIN_BOUND).all()
    clause = rows.loc[rows["leg"] == leg]
    assert len(clause) == cells
    if family != "oracle_condition":
        # The lost draw's split moves the interval: the worst case is below the complete one.
        assert (clause["worst_case"] < clause["complete_case"]).all()


# ---------------------------------------------------------------------------- the declaration


def test_the_record_lists_every_study_specific_module_before_the_run() -> None:
    """The declared run's manifest hashes exactly ``modules``, so a missing one cannot be added
    later (as ``test_study_provenance`` checks a registered study's manifest)."""
    from tests.unit.test_study_provenance import _required_from

    record = study.STUDY
    required = _required_from(record.runner_module, record.properties_module)
    assert "tests/studies/riesz_sizing.py" in required
    assert required <= set(record.modules), sorted(required - set(record.modules))


def test_the_declared_run_form_regenerates_the_study() -> None:
    """The entry point is the declared run form, and the driver reads the declared sizes."""
    import inspect

    from tests.canonical.riesz_weak_overlap import regenerate

    source = inspect.getsource(regenerate)
    assert "from tests.canonical.declared_run import run" in source
    assert (study.PRIMARY_REPLICATES, study.PRIMARY_N) == (1_200, study.N)
    assert study.STUDY.artifacts.resolve() == Path(regenerate.__file__).resolve().parent
