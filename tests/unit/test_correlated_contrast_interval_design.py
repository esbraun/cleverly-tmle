"""Check the declared gates on artificial replication rows, without fitting a law."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm

from tests.studies import asymmetric_wald as sizing
from tests.studies import correlated_contrast_interval as study


def _rows(n):
    i = np.arange(n)
    return pd.DataFrame(
        {
            "property": "contrast_interval",
            "cell": "hidden_side",
            "role": "positive",
            "requested_replicates": 4000,
            "failed_replicates": 4000 - n,
            "n": 6000,
            "replicate": i,
            "interval_scale": "skew_t",
            "withheld": 0,
            "estimate": np.sin(i),
            "truth": 0.0,
            "std_error": 0.7,
            "covered": i < 3800,
            "rejected": i >= 3800,
            "none_covered": i < 3700,
            "below": i >= 3900,
            "above": (i >= 3800) & (i < 3900),
            "length": np.where(i % 2, 2.2, 10.0),
            "none_length": np.where(i % 2, 1.0, 10.0),
        }
    )


@pytest.mark.parametrize(("cell", "ratio"), [("hidden_side", 2.2), ("two_ways", 1.08)])
def test_short_intervals_count_equally(cell, ratio):
    rows = _rows(4000)
    rows.loc[rows.none_length == 1, "length"] = ratio
    assert not study.gates(cell, rows)["length"]
    rows["length"] = rows.none_length
    assert study.gates(cell, rows)["length"]


def test_a_control_cannot_win_by_losing_fits():
    rows = _rows(3970)
    assert not study.gates("hidden_side", rows)["none"]
    rows.loc[0, "interval_scale"] = "mover"
    with pytest.raises(ValueError, match="skew_t"):
        study.gates("graded_pair", rows)
    rows["interval_scale"] = "mover"
    with pytest.raises(ValueError, match="skew_t"):
        study.gates("two_stochastic", rows)


def test_a_loss_can_break_either_tail():
    rows = _rows(3999)
    rows["above"] = rows.replicate < 193
    rows["below"] = rows.replicate >= 3806
    gates = study.gates("primary", rows)
    assert not gates["above"] and not gates["below"]


def test_property_readings_reach_the_verdict():
    rows = _rows(3970)
    summary = study.summarize_properties(rows)
    line = summary.iloc[0]
    assert line.length == pytest.approx(1.6)
    assert not line.none_passed and not line.length_passed
    assert not line.passed and not line.property_passed


def test_probability_of_clearing_the_gates():
    # Design pilot rates. Bound the family error by the sum of marginal
    # errors, without assuming independent readings on the same draws.
    n = study.STUDY.replicates
    k = np.arange(n + 1)
    limits = study._limits("primary")
    lower = int(k[sizing.cp_low(k, n) >= limits["floor"][0]].min())
    upper = int(k[sizing.cp_high(k, n) <= limits["ceiling"][0]].max())
    tail = sizing.max_tail(n, limits["above"][0])
    rates = {
        "primary": (0.955, 0.019, 0.026),
        "rare_tilt": (0.955, 0.019, 0.026),
        "rare_tilt_down": (0.957, 0.025, 0.018),
        "small_tilt": (0.951, 0.024, 0.025),
        "policy_pair": (0.964, 0.013, 0.024),
        "static_pair": (0.955, 0.024, 0.022),
        "thin_tilt": (0.964, 0.016, 0.021),
        "subset_pair": (0.960, 0.024, 0.016),
        "two_ways": (0.960, 0.020, 0.020),
    }
    risk = 0.0
    # The two new stochastic laws have a separate projection in x334_design.
    assert rates.keys() | study.FLOOR_ONLY | {"none_hidden", "half_hidden"} == study.SIZES.keys()
    for cell in rates.keys() | study.FLOOR_ONLY:
        if cell in study.FLOOR_ONLY:
            # The lowest floor-only coverage and largest control coverage
            # in the design review, allowing both controls on the same law.
            risk += binom.cdf(lower - 1, n, 0.995) + 2 * binom.sf(lower - 1, n, 0.911)
        else:
            p, below, above = rates[cell]
            risk += binom.cdf(lower - 1, n, p) + binom.sf(upper, n, p)
            risk += binom.sf(tail, n, below) + binom.sf(tail, n, above)
    for p in (0.139, 0.083):
        risk += binom.cdf(tail, n, p)
    # The pilot SE of the hidden-side mean ratio is .016. The paired
    # misses are nested in the pilot approximation for thin_tilt.
    risk += norm.sf((study._limits("hidden_side")["length"][0] - 1.42) / 0.016)
    # The independent sizing review puts each remaining length error
    # below .001 (ratios 1.87 at small_tilt and 1.019 at two_ways).
    risk += 2 * 0.001
    for key, gain in (("wald_above", 0.031), ("reverse_above", 0.022)):
        margin = study._limits("thin_tilt")[key][0]
        se = np.sqrt(gain * (1 - gain) / n)
        risk += norm.cdf(norm.isf(0.005) - (gain - margin) / se)
    assert 1 - risk > 0.90


def test_lost_and_withheld_have_different_bounds():
    lost = _rows(3800)
    lost["none_covered"] = False
    assert not study.gates("graded_pair", lost)["failure_bound"]
    kept = _rows(4000)
    kept.loc[kept.replicate >= 3800, "withheld"] = 1
    assert study.gates("graded_pair", kept)["failure_bound"]


def test_primary_failure_accounting_retains_the_tail_gate():
    rows = _rows(3999)
    rows["above"] = rows.replicate < 193
    audit = study.gates("primary", rows)
    assert audit["failure_bound"] and not audit["above"]
    rows["above"] = False
    assert all(study.gates("primary", rows).values())


@pytest.mark.parametrize("lost", [40, 41])
def test_shared_property_failure_bound(lost):
    rows = _rows(4000 - lost)
    rows["length"] = rows.none_length
    rows["none_covered"] = False
    summary = study.summarize_properties(rows)
    records = pd.DataFrame(
        [
            {
                "scenarios": "contrast_interval/hidden_side",
                "replicates": ";".join(str(j) for j in range(len(rows), 4000)),
                "group_id": "test",
            }
        ]
    )
    accounting = study.pf.property_accounting(
        rows, records, summary, record=study.STUDY, module=study, n_jobs=1
    )
    corrected = study.pf.correct_properties(summary, accounting, module=study)
    assert bool(corrected.passed.iloc[0]) == (lost == 40)
