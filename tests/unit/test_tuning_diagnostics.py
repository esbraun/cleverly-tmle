"""``result.diagnostics.tuning()`` and ``TuningEdgeWarning`` (X75 part (a), plan 2.1).

Law Q2A (``tests/law_q_atoms.py``) declares atoms at 0 and 1, and ``Shift(1.0)`` moves atom
0 onto atom 1 wherever the cap reaches 1.  A dose quantile above 1 then sits a distance
from the image ``b_0 = 1``, which the record reports in units of the sample tuner standard
error :math:`\\sqrt{q(1-q)/n_r}/\\hat f_c(\\theta_n)` (condition A4), beside the distance of
the level to the edges of the nearest atom's jump in units of :math:`\\sqrt{q(1-q)/n_r}`
(condition A3).  T75-a4 (iii) checks the values against a longhand on a sample 4 tuner SEs
above the image, where nothing warns; (iv) checks the warning on a sample of the law 1 SE
above it.  M75-a4b, the distance in dose units, is caught by (iii).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression, QuantileRegressor

from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, TuningEdgeWarning
from cleverly.interventions import DoseQuantile, LinearQuantileRegression, Shift, SupportBoundary
from cleverly.interventions.tuning import TuningRecord

from .. import law_q_atoms as law_atoms
from .test_tuned_caps_atoms import STEP_Q, _columns, _silverman

CAUGHT = 1e-4
#: Law Q2A with a dose quantile 1 tuner SE (at n = 2,000) above the image ``b_0 = 1``.
ONE_SE_Q = 0.802


def _fit(
    frame: pd.DataFrame, cap: Any, target: str = "population", **overrides: Any
) -> tuple[Any, list[Any]]:
    settings: dict[str, Any] = {
        "q_bounds": (0.0, 1.0),
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=500),
        "density_bins": 20,
        "random_state": 1,
        "simultaneous": False,
        "n_folds": 2,
        "cross_fit": False,
        **overrides,
    }
    policies = [
        Shift(1.0, cap=cap, target=target if hasattr(cap, "q") else None, name="tuned"),
        Shift(0.0, cap=None),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = TMLE(policies=policies, **settings).fit(frame, **_columns(law_atoms.Q2A))
    return result.single(), [w for w in caught if issubclass(w.category, TuningEdgeWarning)]


def _sub_density(doses: np.ndarray, theta: float) -> float:
    """:math:`\\hat f_c(\\theta)`: the kernel over the doses off the atoms, divided by n."""
    continuous = doses[~np.isin(doses, (0.0, 1.0))]
    h = _silverman(continuous)
    z = (theta - continuous) / h
    return float(np.sum(np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)) / (h * doses.size))


@pytest.fixture(scope="module")
def step_frame() -> pd.DataFrame:
    return law_atoms.sample(2000, 21, law_atoms.Q2A)


def test_t75_a4_iii_the_record_is_the_longhand_and_nothing_warns(step_frame: Any) -> None:
    result, caught = _fit(step_frame, DoseQuantile(STEP_Q))
    (record,) = result.diagnostics.tuning()
    assert isinstance(record, TuningRecord)
    assert not caught
    a = step_frame["A"].to_numpy()
    n = a.size
    theta = float(np.quantile(a, STEP_Q, method="inverted_cdf"))
    se = np.sqrt(STEP_Q * (1.0 - STEP_Q) / n)
    below, at = float(np.mean(a < 1.0)), float(np.mean(a <= 1.0))
    assert record.case == "continuous"
    assert record.theta == pytest.approx(theta, abs=1e-12)
    assert (record.nearest_atom, record.n_at_risk) == (1.0, n)
    assert (record.below, record.at) == pytest.approx((below, at), abs=1e-12)
    assert record.edge_distance == pytest.approx(
        min(abs(STEP_Q - below), abs(STEP_Q - at)) / se, rel=1e-10
    )
    longhand = abs(theta - 1.0) * _sub_density(a, theta) / se
    assert record.image_distance == pytest.approx(longhand, rel=1e-10)
    assert record.image_distance > 2.0 and record.conditions == ()
    # M75-a4b: the distance in dose units differs from the reported one and would warn.
    assert abs(abs(theta - 1.0) - record.image_distance) > CAUGHT
    assert abs(theta - 1.0) < 2.0


def test_t75_a4_iv_a_cap_one_se_above_the_image_warns_and_names_a4() -> None:
    frame = law_atoms.sample(2000, 22, law_atoms.Q2A)
    result, caught = _fit(frame, DoseQuantile(ONE_SE_Q))
    (record,) = result.diagnostics.tuning()
    assert record.image_distance is not None and record.image_distance < 2.0
    assert "A4" in record.conditions
    messages = [str(item.message) for item in caught]
    assert any("condition A4" in text for text in messages)
    assert all("estimate is unchanged" in text for text in messages)


def test_a_level_near_a_jump_edge_warns_with_a3_alone() -> None:
    """On this draw the level sits 1.9 level SEs from the top of atom 1's jump and the cap
    2.3 tuner SEs above the image, so A3 fires and A4 does not."""
    frame = law_atoms.sample(2000, 28, law_atoms.Q2A)
    result, caught = _fit(frame, DoseQuantile(ONE_SE_Q))
    (record,) = result.diagnostics.tuning()
    assert record.conditions == ("A3",)
    assert record.edge_distance is not None and record.edge_distance < 2.0
    assert record.image_distance is not None and record.image_distance > 2.0
    assert [("condition A3" in str(item.message)) for item in caught] == [True]


def test_a_boundary_reports_its_shares_near_the_atoms_and_images(step_frame: Any) -> None:
    """The share of rows whose boundary lies within one Powell bandwidth of each atom and
    image, longhand.  A boundary that crosses the image has a material share there, which is
    the regular case of the atom term, so it warns on no share."""
    q = 0.6
    result, caught = _fit(step_frame, SupportBoundary(LinearQuantileRegression(("W",)), q))
    (record,) = result.diagnostics.tuning()
    assert (record.tuner, record.case, record.theta) == ("boundary", "boundary", None)
    assert record.conditions == () and not caught
    w = step_frame[["W"]].to_numpy()
    a = step_frame["A"].to_numpy()
    boundary = QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(w, a).predict(w)
    h = _silverman(a - boundary, power=1.0 / 3.0)
    shares = {v: float(np.mean(np.abs(boundary - v) <= h)) for v in (0.0, 1.0)}
    assert dict(record.atom_share) == pytest.approx(shares, abs=2.0 / a.size)
    assert dict(record.image_share) == pytest.approx({1.0: shares[1.0]}, abs=2.0 / a.size)
    assert shares[1.0] > 0.05


def test_a_fold_average_target_records_each_fold_map(step_frame: Any) -> None:
    result, _ = _fit(step_frame, DoseQuantile(STEP_Q), target="fold_average", cross_fit=True)
    records = result.diagnostics.tuning()
    assert [record.fold for record in records] == [1, 2]
    assert all(record.policy == "tuned, fold average" for record in records)
    assert all(record.n_at_risk < step_frame.shape[0] for record in records)


def test_a_fit_without_a_tuned_cap_has_no_record(step_frame: Any) -> None:
    result, _ = _fit(step_frame, 1.0)
    with pytest.raises(CapabilityError, match="no data-tuned cap"):
        result.diagnostics.tuning()


def test_a_regimen_records_each_tuned_node_and_component() -> None:
    from cleverly.longitudinal import LTMLE

    from .. import law_q_vector as qv
    from . import test_mtp_tuned_components as components

    data = components._two_atom_frame(qv.sample(1500, 11))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = LTMLE([components._atom_node2()], **components._settings(n_folds=1)).fit(
            data, dose_atoms={"A2": (0.0, 1.0)}, **components.COLUMNS
        )
    first, second = result.diagnostics.tuning()
    assert (first.node, first.component, first.tuner) == (1, None, "dose_quantile")
    assert (second.node, second.component, second.tuner) == (2, "A2", "boundary")
    assert first.policy == second.policy == "tuned"
    assert dict(second.image_share).keys() == {1.0}
