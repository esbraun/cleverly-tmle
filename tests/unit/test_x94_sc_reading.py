"""The reading of X94 S-c that the documents quote (``tests/diagnostics/x94_sc/``).

The committed tables must recompute from the committed draws, and the readings the joint
learner's documentation states must hold on them: J's interval is conservative on every target
(its 99% SE-ratio interval lies above 1, with coverage at or above nominal), K's is calibrated,
and every mutation control moves the estimate it breaks.  K and the controls are what make J's
excess a reading of the joint fit and not of the harness: the same draws, folds and networks give
a calibrated K, and a broken seam is visible on every target.  The excess is a symptom of error in
J's initial sequential means: with the mechanism estimated, the plug-in variance omits the
projection that estimating it removes, and the same error leaves a second-order bias.  A variance
correction alone would remove the first and keep the second, so the remedy is a better initial fit
(plan D of roadmap X94: ``td_lambda``, ``n_networks`` and ``joint_initial="stack"``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
from scipy.stats import binomtest, ttest_1samp

from tests.diagnostics.x94_sc import reading
from tests.studies import deep_ltmle_crossfit as study


@pytest.fixture(scope="module")
def committed() -> pd.DataFrame:
    return pd.read_csv(reading.READING)


def _arm(table: pd.DataFrame, arm: str) -> pd.DataFrame:
    return table[table["arm"] == arm].set_index("target")


#: The bootstrap interval columns depend on NumPy's generator stream, which NumPy does not
#: promise across versions, so they are compared to the resampling noise rather than exactly.
BOOTSTRAP_COLUMNS = ["se_ratio_lower", "se_ratio_upper"]


def _same(fresh: pd.DataFrame, held: pd.DataFrame) -> None:
    exact = [name for name in held.columns if name not in BOOTSTRAP_COLUMNS]
    pdt.assert_frame_equal(fresh[exact], held[exact], rtol=1e-9, atol=1e-12)
    pdt.assert_frame_equal(fresh[BOOTSTRAP_COLUMNS], held[BOOTSTRAP_COLUMNS], rtol=0, atol=0.01)


def test_the_pilot_reading_recomputes(committed: pd.DataFrame) -> None:
    _same(reading.pilot_reading(), committed)


def test_the_confirm_reading_recomputes() -> None:
    held = pd.read_csv(reading.CONFIRM_READING)
    _same(reading.confirm_reading(), held)
    # The confirming J refit is the pilot's J, draw for draw.
    assert held["max_gap"].max() == 0.0


def test_the_statistics_match_independent_formulas(committed: pd.DataFrame) -> None:
    """Oracles for the formulas of :mod:`reading`: a wrong formula would otherwise be committed
    and recomputed alike."""
    rows = reading.pilot.load_rows()
    wide = rows.pivot_table(index=["replicate", "target"], columns="arm", values="estimate")
    for row in committed.itertuples():
        group = rows[(rows["arm"] == row.arm) & (rows["target"] == row.target)]
        inside = (group["ci_lower"] <= group["truth"]) & (group["truth"] <= group["ci_upper"])
        assert row.coverage == pytest.approx(inside.mean(), abs=1e-12)
        interval = binomtest(int(inside.sum()), len(group)).proportion_ci(0.99, "exact")
        assert row.coverage_lower == pytest.approx(interval.low, abs=1e-9)
        assert row.coverage_upper == pytest.approx(interval.high, abs=1e-9)
        ratio = group["std_error"].mean() / group["estimate"].std(ddof=1)
        assert row.se_ratio == pytest.approx(ratio, rel=1e-12)
        if row.arm in study.CONTROL_BASE:
            paired = (wide[row.arm] - wide[study.CONTROL_BASE[row.arm]]).xs(row.target, level=1)
            assert row.shift_z == pytest.approx(ttest_1samp(paired, 0.0).statistic, rel=1e-9)


def _reference() -> str:
    """The technical reference's text on one line."""
    page = Path(__file__).resolve().parents[2] / "docs/technical-reference/longitudinal-tmle.md"
    return " ".join(page.read_text(encoding="utf-8").split())


def test_the_technical_reference_states_the_committed_ranges(committed: pd.DataFrame) -> None:
    page = _reference()
    joint, declared = _arm(committed, "J"), _arm(committed, "K")
    excess = [round(100 * (value - 1)) for value in _range(joint["se_ratio"], 2)]
    median = [round(100 * (value - 1)) for value in _range(joint["median_se_ratio"], 2)]
    low, high = _range(joint["coverage"], 3)
    ratio = _range(declared["se_ratio"], 2)
    for phrase in (
        f"a standard error {excess[0]} to {excess[1]}% above the spread",
        f"with coverage {low:.3f} to {high:.3f}",
        f"median standard error is {median[0]} to {median[1]}% above",
        f"is calibrated: SE ratio {ratio[0]:.2f} to {ratio[1]:.2f}",
    ):
        assert phrase in page, phrase


def _range(values: pd.Series, digits: int) -> tuple[float, float]:
    return round(float(values.min()), digits), round(float(values.max()), digits)


def test_the_confirming_arm_reads_as_quoted() -> None:
    """The technical reference: a smooth fitted g leaves J's excess in place, "SE ratio 1.09
    against 1.10 on 120 of the draws", the six-target means."""
    held = pd.read_csv(reading.CONFIRM_READING)
    means = held.groupby("arm")["se_ratio"].mean().round(2)
    assert means["JG"] == 1.09
    assert means["J"] == 1.10
    assert set(held["draws"]) == {120}
    assert f"{means['JG']:.2f} against {means['J']:.2f} on 120 of the draws" in _reference()


def test_every_draw_of_every_arm_fitted(committed: pd.DataFrame) -> None:
    assert set(committed["draws"]) == {study.EXTENSION_DRAWS}
    assert committed["failed"].sum() == 0
    assert set(committed["target"]) == set(study.TARGETS)
    assert set(committed["arm"]) == set(study.ARMS)


def test_the_joint_fit_is_conservative_on_every_target(committed: pd.DataFrame) -> None:
    joint = _arm(committed, "J")
    assert (joint["se_ratio_lower"] > 1.0).all()
    assert (joint["coverage"] >= 0.95).all()
    # The quoted range: "8 to 16% above", coverage "0.954 to 0.964".
    assert joint["se_ratio"].min().round(2) == 1.08
    assert joint["se_ratio"].max().round(2) == 1.16
    assert joint["coverage"].min().round(3) == 0.954
    assert joint["coverage"].max().round(3) == 0.964
    # "the median standard error is 2 to 10% above": a right tail carries part of the excess.
    assert joint["median_se_ratio"].min().round(2) == 1.02
    assert joint["median_se_ratio"].max().round(2) == 1.10


def test_the_declared_mechanism_arm_is_calibrated(committed: pd.DataFrame) -> None:
    for arm in ("K", "K0"):
        table = _arm(committed, arm)
        assert ((table["se_ratio_lower"] < 1.0) & (table["se_ratio_upper"] > 1.0)).all(), arm
        assert (table["coverage_upper"] >= 0.95).all(), arm
    declared = _arm(committed, "K")["se_ratio"]
    assert declared.min().round(2) == 0.97
    assert declared.max().round(2) == 1.01


def test_every_mutation_control_moves_its_estimate(committed: pd.DataFrame) -> None:
    controls = committed[committed["arm"].isin(study.CONTROL_ARMS)]
    assert len(controls) == len(study.CONTROL_ARMS) * len(study.TARGETS)
    assert (controls["shift_z"].abs() > 30).all()
    assert np.isnan(committed.loc[~committed["arm"].isin(study.CONTROL_ARMS), "shift_z"]).all()
