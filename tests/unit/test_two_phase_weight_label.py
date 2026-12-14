"""A two-phase fit with non-constant user weights matches no row (X151-F12).

No two-phase cell passed ``weights=``, so the support key records whether the user weights vary
over the phase-two rows. Constant weights rescale to the unweighted fit and keep its row.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.datasets import make_binary_outcome

ROW = "T-two-phase-tmle.case-cohort.declared"


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    data, _ = make_binary_outcome(n=1200, seed=3)
    rng = np.random.default_rng(3)
    data["pi"] = np.where(data["Y"] == 1, 0.8, 0.3)
    data["C"] = (rng.random(len(data)) < data["pi"]).astype(float)
    data.loc[data["C"] == 0, "W3"] = np.nan
    data["w"] = rng.integers(1, 3, len(data)).astype(float)
    data["constant"] = 3.0
    return data


def _support(frame: pd.DataFrame, **design: Any) -> Any:
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2", "W3"),
            phase_two="C",
            phase_one=("W1", "W2", "Y", "A"),
            sampling_probability="pi",
            **design,
        ),
    )
    glm = LogisticRegression(C=1e6, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.estimate(
            ATE(),
            outcome_learner=glm,
            treatment_learner=glm,
            phase_one_learner=LinearRegression(),
            cross_fit=False,
            random_state=0,
        )
    return result["ate"].support


@pytest.mark.usefixtures("without_sparse_arm_label")
def test_non_constant_user_weights_match_no_row(frame: pd.DataFrame) -> None:
    unweighted = _support(frame)
    assert unweighted.label == "supported" and unweighted.row == ROW
    weighted = _support(frame, weights="w")
    assert weighted.label == "experimental" and weighted.row is None
    assert ROW in weighted.reason and "user_weights" in weighted.reason


@pytest.mark.usefixtures("without_sparse_arm_label")
def test_constant_user_weights_keep_the_row(frame: pd.DataFrame) -> None:
    constant = _support(frame, weights="constant")
    assert constant.label == "supported" and constant.row == ROW
