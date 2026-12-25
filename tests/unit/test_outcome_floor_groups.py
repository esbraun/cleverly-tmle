"""The groups that set the outcome floor: a rare mean inside a common arm keeps its own floor.

Each law gives one group a mean 2,000 times below the rest of its arm, a true outcome model and
a wrong propensity.  The fit at ``submodel_alpha="auto"`` must agree with a fit whose floor is
``1e-9``, and a fit with the floor of the treatment arms alone must not.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

from cleverly.estimators import TMLE
from cleverly.interventions import Rule, Static, Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen
from cleverly.msm import MSM
from cleverly.utils.bounds import OUTCOME_FLOOR_CAP, resolve_outcome_floor
from tests.unit.test_outcome_floor_fits import Known, KnownClass, half

pytestmark = pytest.mark.filterwarnings("ignore")

UPPER, LOW, HIGH = 1e4, 0.02, 40.0


def arm_alpha(y: np.ndarray, arm: np.ndarray, upper: float = UPPER) -> float:
    """The ``submodel_alpha`` of a floor that knows the arms and nothing smaller."""
    scaled = y / upper
    ones = np.ones(len(y))
    # The initial fit is left out, so that only the mean of each arm enters.
    floor = resolve_outcome_floor(
        "auto",
        scaled,
        np.zeros(len(y)),
        ones,
        groups=[arm == level for level in np.unique(arm)],
        cap=OUTCOME_FLOOR_CAP,
    )
    return 1.0 - floor.lower


def assert_group_kept(run: Callable[[float | str], Any], name: str, arms: float) -> None:
    rule, tiny, coarse = (run(alpha)[name] for alpha in ("auto", 1.0 - 1e-9, arms))
    error = tiny.plugin_std_error
    assert abs(rule.psi - tiny.psi) < 0.5 * error
    assert abs(coarse.psi - tiny.psi) > error


def point_law(table: Mapping[tuple[int, int], float]) -> tuple[pd.DataFrame, Any]:
    rng = np.random.default_rng(11)
    n = 6000
    s = rng.binomial(1, 0.1, n)
    a = rng.binomial(1, np.where(s == 1, 0.3, 0.6))
    means = np.array([[table[arm, level] for level in (0, 1)] for arm in (0, 1)])

    def mean(x: np.ndarray) -> np.ndarray:
        return np.asarray(means[x[:, 0].astype(int), x[:, 1].astype(int)])

    y = rng.gamma(4.0, mean(np.column_stack([a, s])) / 4.0)
    return pd.DataFrame({"y": y, "a": a, "s": s, "w": rng.normal(size=n)}), Known(mean, UPPER)


def cells(arm: Any, frame: Any) -> np.ndarray:
    s = np.asarray(frame["s"], dtype=float)
    a = np.broadcast_to(np.asarray(arm, dtype=float), s.shape)
    return np.column_stack([(1 - a) * (1 - s), (1 - a) * s, a * (1 - s), a * s])


POINT: dict[str, tuple[dict[tuple[int, int], float], dict[str, Any], str]] = {
    "rule": (
        {(0, 0): LOW, (1, 1): LOW, (1, 0): HIGH, (0, 1): HIGH},
        {
            "interventions": (
                Static(0.0, name="never"),
                Rule(lambda frame: np.asarray(frame["s"]), name="rule", rule_kind="known"),
            )
        },
        "ey_regime[rule]",
    ),
    "policy": (
        {(0, 0): LOW, (1, 1): LOW, (1, 0): HIGH, (0, 1): HIGH},
        {
            "interventions": (
                Static(0.0, name="never"),
                Stochastic(
                    lambda frame: np.where(
                        np.asarray(frame["s"])[:, None] == np.array([0, 1]), 1 - 1e-5, 1e-5
                    ),
                    name="policy",
                    density_kind="known",
                ),
            )
        },
        "ey_regime[policy]",
    ),
    "modifier level": (
        {(0, 0): HIGH, (1, 0): HIGH, (0, 1): LOW, (1, 1): LOW},
        {
            "msm": MSM(
                design=cells,
                terms=("c00", "c01", "c10", "c11"),
                design_kind="known",
            )
        },
        "msm[c01]",
    ),
}


@pytest.mark.parametrize("case", POINT)
def test_a_point_fit(case: str) -> None:
    table, settings, name = POINT[case]
    frame, learner = point_law(table)

    def run(alpha: float | str) -> Any:
        return (
            TMLE(
                outcome_learner=learner,
                treatment_learner=half(),
                q_bounds=(0.0, UPPER),
                cross_fit=False,
                alpha=alpha,
                random_state=0,
                **settings,
            )
            .fit(frame, outcome="y", treatment="a", covariates=["s", "w"])
            .single()
        )

    assert_group_kept(run, name, arm_alpha(frame["y"].to_numpy(), frame["a"].to_numpy()))


def low_or_high(low: np.ndarray) -> np.ndarray:
    return np.asarray(np.where(low, LOW, HIGH))


def panel_law(low: Callable[..., np.ndarray]) -> pd.DataFrame:
    rng = np.random.default_rng(12)
    n = 6000
    s = rng.binomial(1, 0.1, n)
    a1, a2 = rng.binomial(1, 0.35 + 0.3 * s, (2, n))
    y = rng.gamma(4.0, low_or_high(low(s, a1, a2)) / 4.0)
    return pd.DataFrame({"y": y, "s": s, "a1": a1, "a2": a2})


def label_cells(label: Any, horizon: Any, frame: Any) -> np.ndarray:
    s = np.asarray(frame["s"], dtype=float)
    a = float(label == "always")
    return np.column_stack([(1 - a) * (1 - s), (1 - a) * s, a * (1 - s), a * s])


ALMOST_NEVER = Stochastic(
    lambda history: np.tile([1 - 1e-5, 1e-5], (len(history), 1)),
    "almost never",
    density_kind="known",
)

#: The law's low cells and the fit.
PANEL: dict[str, tuple[Any, dict[str, Any], str]] = {
    "regimen": (
        lambda s, a1, a2: a1 + a2 == 0,
        {"regimens": {"always": 1, "never": 0}},
        "ey_regimen[never]",
    ),
    "rare draw of the common arm": (
        lambda s, a1, a2: a1 + a2 == 0,
        {
            "regimens": {
                "always": 1,
                "policy": DynamicRegimen("policy", (ALMOST_NEVER, ALMOST_NEVER)),
            }
        },
        "ey_regimen[policy]",
    ),
    "modifier level": (
        lambda s, a1, a2: s == 1,
        {
            "regimens": {"always": 1, "never": 0},
            "msm": MSM(design=label_cells, terms=("c00", "c01", "c10", "c11"), design_kind="known"),
        },
        "msm_regimen[c01]",
    ),
}


@pytest.mark.parametrize("case", PANEL)
def test_an_iterated_mean_fit(case: str) -> None:
    low, settings, name = PANEL[case]
    frame = panel_law(low)

    def run(alpha: float | str) -> Any:
        return LTMLE(
            **settings,
            # A full tree on 0/1 columns is the table of cell means.
            outcome_learner=DecisionTreeRegressor(),
            pseudo_learner=DecisionTreeRegressor(),
            treatment_learner=half(),
            q_bounds=(0.0, UPPER),
            n_folds=1,
            alpha=alpha,
        ).fit(frame, outcome="y", treatment=["a1", "a2"], baseline=["s"], time_varying=[[], []])

    assert_group_kept(run, name, arm_alpha(frame["y"].to_numpy(), frame["a2"].to_numpy()))


def hazard(visit: Any, w: Any) -> np.ndarray:
    return np.asarray(np.where(np.asarray(visit) < 1.5, 1e-4, 0.3) * np.exp(0.3 * np.asarray(w)))


def hazard_frame(n: int = 20000) -> pd.DataFrame:
    rng = np.random.default_rng(13)
    w = rng.uniform(-1.0, 1.0, n)
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-w)))
    first = rng.uniform(size=n) < hazard(1, w)
    second = first | (rng.uniform(size=n) < hazard(2, w))
    return pd.DataFrame({"w": w, "a": a, "y1": first.astype(int), "y2": second.astype(int)})


class ByVisit(KnownClass):
    """The true hazard of the visit whose event rate the fit saw."""

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> ByVisit:
        super().fit(x, y)
        self.visit_ = 1 if np.mean(y) < 0.01 else 2
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        p = hazard(self.visit_, np.asarray(x)[:, 0])
        return np.column_stack([1.0 - p, p])


@pytest.mark.parametrize("targeting", ["iterative", "one_step"])
def test_a_rare_first_visit_of_a_hazard_fit(targeting: str) -> None:
    frame = hazard_frame()
    coarse = arm_alpha(frame["y2"].to_numpy(float), frame["a"].to_numpy(), 1.0)

    def run(alpha: float | str) -> Any:
        return LTMLE(
            {"treated": 1, "control": 0},
            horizons=[1, 2],
            survival_model="hazard",
            # A one-step walk that cannot solve its score runs to its long limit.
            targeting="iterative" if alpha == coarse else targeting,
            outcome_learner=ByVisit(None),
            treatment_learner=half(),
            n_folds=1,
            alpha=alpha,
            max_iter=5,
        ).fit(frame, outcome=["y1", "y2"], treatment="a", baseline=["w"])

    assert_group_kept(run, "risk_regimen[control @ t=1]", coarse)
