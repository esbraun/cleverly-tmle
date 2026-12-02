"""The reading of X94 S-c that the documents quote (``tests/diagnostics/x94_sc/``).

The committed tables must recompute from the committed draws, and the readings the joint
learner's documentation states must hold on them: J's interval is conservative on every target
(its 99% SE-ratio interval lies above 1, with coverage at or above nominal), K's is calibrated,
and every mutation control moves the estimate it breaks.  K and the controls are what make J's
excess a reading of the joint fit's variance and not of the harness: the same draws, folds and
networks give a calibrated K, and a broken seam is visible on every target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from tests.diagnostics.x94_sc import reading
from tests.studies import deep_ltmle_crossfit as study


@pytest.fixture(scope="module")
def committed() -> pd.DataFrame:
    return pd.read_csv(reading.READING)


def _arm(table: pd.DataFrame, arm: str) -> pd.DataFrame:
    return table[table["arm"] == arm].set_index("target")


def test_the_pilot_reading_recomputes(committed: pd.DataFrame) -> None:
    pdt.assert_frame_equal(reading.pilot_reading(), committed, rtol=1e-9, atol=1e-12)


def test_the_confirm_reading_recomputes() -> None:
    held = pd.read_csv(reading.CONFIRM_READING)
    pdt.assert_frame_equal(reading.confirm_reading(), held, rtol=1e-9, atol=1e-12)
    # The confirming J refit is the pilot's J, draw for draw.
    assert held["max_gap"].max() == 0.0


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
