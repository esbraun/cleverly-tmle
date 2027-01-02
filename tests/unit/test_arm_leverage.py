"""The arm leverage correction and the sparse-arm label of a point-treatment fit (X151-F5).

``docs/technical-reference/inference.md`` (section "Arm leverage correction") states the rule:
an inverse-propensity arm estimate's variance takes ``1 + (2 + b) / c_fac``, its degrees of
freedom are capped at ``c_lab - 1``, and an estimate whose label count is under the floor takes
``sparse_arm_plugin``. Every term below can vanish at a convenient value (a weight of 1, an
unbinding bound, one arm, no cluster), so each test reads a fit where it does not, and pairs the
exact value with the wrong readings it must differ from.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LogisticRegression

from cleverly._inference_status import (
    ARM_COUNT_UNAVAILABLE_REASON,
    ARM_DF_CAP_SCOPE,
    ARM_LEVERAGE_ALLOWANCE,
    ARM_LEVERAGE_EXACT,
    ARM_SUPPORT_FLOOR,
    ARM_SUPPORT_FLOOR_IN_SAMPLE,
    ATT_ARM_FLOOR,
    SPARSE_ARM_STATUS,
    STATUS_RECORDS,
)
from cleverly.data import CausalData
from cleverly.estimators import CTMLE, DRTMLE, TMLE, _arm_leverage
from cleverly.estimators._arm_leverage import (
    UNCORRECTED_ARM_REASON,
    ArmCount,
    arm_counts,
    estimand_floor,
    sparse_arm_floor,
    with_arm_leverage,
)
from cleverly.estimators._nuisance import Propensity
from cleverly.estimators.iptw import AdaptiveIPTW
from cleverly.inference import make_estimate
from cleverly.inference.influence import (
    LeverageCorrection,
    ParameterEstimate,
    apply_leverage,
    arm_variance_share,
    with_components,
)
from cleverly.targets.base import stratum_alias
from tests.conftest import FAST_KWARGS

#: The module itself: ``cleverly.estimators.tmle`` names the convenience function there.
TMLE_MODULE = sys.modules[TMLE.__module__]

BINARY_NAMES = ("ey1", "ey0", "ate", "att", "atc", "rr", "or")
F44 = STATUS_RECORDS[SPARSE_ARM_STATUS].reopened_by


def _vs(h: np.ndarray) -> float:
    """The row count, written out: ``(sum h^2)^2 / sum h^4``."""
    squares = np.asarray(h, dtype=float) ** 2
    return float(squares.sum() ** 2 / (squares**2).sum())


def _vs_cl(h: np.ndarray, cluster: np.ndarray) -> float:
    """The cluster count, written out: ``(sum h^2)^2 / sum_g (sum_{i in g} h_i^2)^2``."""
    squares = np.asarray(h, dtype=float) ** 2
    sums = [squares[cluster == g].sum() for g in np.unique(cluster)]
    return float(squares.sum() ** 2 / np.sum(np.square(sums)))


# ---------------------------------------------------------------------------- the count


def test_arm_variance_share_is_the_squared_weight_kish_count() -> None:
    h = np.array([1.0, 2.0, 3.0, 4.0])
    assert arm_variance_share(h) == pytest.approx(900.0 / 354.0, rel=1e-14)
    clustered = arm_variance_share(h, np.array([0, 0, 1, 1]))
    assert clustered == pytest.approx(900.0 / 650.0, rel=1e-14)
    assert clustered < arm_variance_share(h)
    # The count is scale-free, and a 0 weight carries nothing.
    assert arm_variance_share(7.0 * h) == pytest.approx(arm_variance_share(h), rel=1e-14)
    assert math.isinf(arm_variance_share(np.zeros(3)))
    assert math.isinf(arm_variance_share(np.array([])))


def test_the_count_is_exact_on_the_sparse_arm_vectors() -> None:
    """28 treated rows at g = 0.02 and 540 at g = 0.9, the ATT weight, a weighted and a
    clustered twin, each against the closed form and the reading a wrong weight gives."""
    sparse, dense = np.full(28, 1.0 / 0.02), np.full(540, 1.0 / 0.9)
    treated = np.concatenate([sparse, dense])
    s2, s4 = 28 * 50.0**2 + 540 / 0.9**2, 28 * 50.0**4 + 540 / 0.9**4
    assert arm_variance_share(treated) == pytest.approx(s2**2 / s4, rel=1e-14)
    assert 28.0 < arm_variance_share(treated) < 29.0
    # The ATT reads the control rows at g / (1 - g): 500 rows at g = 0.3 and 20 at g = 0.9.
    g = np.concatenate([np.full(500, 0.3), np.full(20, 0.9)])
    a2, a4 = 500 * (3.0 / 7.0) ** 2 + 20 * 81.0, 500 * (3.0 / 7.0) ** 4 + 20 * 81.0**2
    att = arm_variance_share(g / (1.0 - g))
    assert att == pytest.approx(a2**2 / a4, rel=1e-12)
    assert not math.isclose(att, arm_variance_share(1.0 / (1.0 - g)), rel_tol=1e-6)
    # A weight of 2 on the sparse rows multiplies their h.
    weighted = arm_variance_share(np.concatenate([2.0 * sparse, dense]))
    w2, w4 = 28 * 100.0**2 + 540 / 0.9**2, 28 * 100.0**4 + 540 / 0.9**4
    assert weighted == pytest.approx(w2**2 / w4, rel=1e-14)
    assert weighted < arm_variance_share(treated)
    # Two sparse rows share a cluster; every other row is its own.
    cluster = np.arange(treated.size)
    cluster[1] = cluster[0]
    clustered = arm_variance_share(treated, cluster)
    assert clustered == pytest.approx(s2**2 / (s4 + 2 * 50.0**4), rel=1e-14)
    assert clustered < arm_variance_share(treated)


def test_the_constants_are_the_d5_selection() -> None:
    """Pinned so a change to the D5 selection (X151-F5, plans commit 83106aa1) or the D6 selection
    (plans commit 71d1882a) is a reviewed edit."""
    assert ARM_LEVERAGE_ALLOWANCE == 0.0
    assert ARM_SUPPORT_FLOOR == 20.0
    assert ARM_SUPPORT_FLOOR_IN_SAMPLE == 160.0
    assert sparse_arm_floor(True) == ARM_SUPPORT_FLOOR
    assert sparse_arm_floor(False) == ARM_SUPPORT_FLOOR_IN_SAMPLE
    # The 0.2.12 selection (X151-F5 0.2.12, step 5e; the corrected rule v3 of diagnosis-5c.md,
    # results-v3.md): the weighted scope, the derived factor. The shape is
    # inert at kappa 0 and stays the bracket.
    assert ARM_DF_CAP_SCOPE == "weighted"
    assert ARM_LEVERAGE_EXACT is True


def test_the_att_floor_is_the_d7_selection() -> None:
    """Pinned at 24, the D7 selection (X151-F5, plans rows/X151/fixes/F5/d7). An ATT or an ATC
    reads the larger of it and its fit's floor; every other estimand its fit's."""
    assert ATT_ARM_FLOOR == 24.0
    for name in ("att", "atc", "att[1 vs 0]", "atc[b vs a][x=1]"):
        assert estimand_floor(name, True) == ATT_ARM_FLOOR
        assert estimand_floor(name, False) == ARM_SUPPORT_FLOOR_IN_SAMPLE
    for name in ("ate", "ey1", "ey0", "rr[1 vs 0]", "par"):
        assert estimand_floor(name, True) == ARM_SUPPORT_FLOOR
        assert estimand_floor(name, False) == ARM_SUPPORT_FLOOR_IN_SAMPLE


def test_the_att_floor_labels_an_att_the_arm_floor_would_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A label count between the two floors labels the ATT and leaves the ATE (the mutation:
    the arm floor alone, which X151-F15 found under its coverage bar)."""
    estimate = _difference()
    count = ArmCount(22.0, 22.0, 22.0)
    out = with_arm_leverage(
        {"att": estimate, "ate": estimate},
        [{"att": count, "ate": count}],
        cross_fit=True,
        classification=None,
    )
    assert out["att"].inference == SPARSE_ARM_STATUS
    assert out["ate"].inference == estimate.inference
    monkeypatch.setattr(_arm_leverage, "ATT_ARM_FLOOR", ARM_SUPPORT_FLOOR)
    mutated = with_arm_leverage(
        {"att": estimate}, [{"att": count}], cross_fit=True, classification=None
    )["att"]
    assert mutated.inference == estimate.inference
    assert mutated.ci == out["att"].ci


# ---------------------------------------------------------------------------- the correction


def _difference(n: int = 30) -> ParameterEstimate:
    t = np.arange(n, dtype=float)
    curve = np.sin(1.7 * t) + 0.3 * np.cos(0.4 * t)
    return make_estimate("ate", 0.2, curve - curve.mean(), n=n, rule_widened=False)


def test_the_correction_scales_the_variance_and_caps_the_df_at_allowance_two() -> None:
    """A nonzero allowance and a finite cap, each against the reading that drops it."""
    estimate = _difference()
    corrected = apply_leverage(estimate, LeverageCorrection(20.0, 20.0, 2.0))
    assert corrected.psi == estimate.psi
    assert corrected.variance == pytest.approx(estimate.variance * 1.2, rel=1e-14)
    assert corrected.effective_df == 19.0
    half = (corrected.ci[1] - corrected.ci[0]) / 2.0
    se = math.sqrt(estimate.variance)
    expected = stats.t.ppf(0.975, 19.0) * se * math.sqrt(1.2)
    assert half == pytest.approx(expected, rel=1e-10)
    wrong = {
        "HC2 (1 + 1/c)": stats.t.ppf(0.975, 19.0) * se * math.sqrt(1.05),
        "allowance dropped (1 + 2/c)": stats.t.ppf(0.975, 19.0) * se * math.sqrt(1.1),
        "df at the count": stats.t.ppf(0.975, 20.0) * se * math.sqrt(1.2),
        "normal reference": stats.norm.ppf(0.975) * se * math.sqrt(1.2),
    }
    for reading, value in wrong.items():
        assert not math.isclose(half, value, rel_tol=1e-6), reading
    with pytest.raises(ValueError, match="already carries"):
        apply_leverage(corrected, LeverageCorrection(20.0, 20.0, 2.0))


def test_the_multiplier_and_cap_guards() -> None:
    record = LeverageCorrection(factor_count=0.5, label_count=1.5, allowance=1.0)
    assert record.multiplier == pytest.approx(1.0 + 3.0 / 1.01)
    assert record.df == 1.0
    small = LeverageCorrection(factor_count=4.0, label_count=4.0, allowance=1.0)
    assert apply_leverage(_difference(), small).effective_df == 5.0


#: (factor count, label count, allowance) of each equivalence row: equal counts, a factor count
#: above the label count, one below it, and a cap above every curve's own df.
EQUIVALENCE_COUNTS = ((12.0, 12.0, 1.0), (30.0, 8.0, 2.0), (6.0, 30.0, 1.0), (6.0, 200.0, 1.0))


def _equivalence_cases() -> dict[str, ParameterEstimate]:
    """Fixed estimates of each interval shape the correction keeps, from closed-form curves."""
    n = 40
    t = np.arange(n, dtype=float)
    y1 = np.exp(np.sin(1.3 * t))
    y1 = 0.8 * (y1 - y1.mean())
    y0 = 0.6 * np.cos(0.7 * t)
    y0 = y0 - y0.mean()
    level = {"rule_widened": False, "scale": "level", "bounds": (0.0, 1.0)}
    m1 = make_estimate("ey1", 0.62, y1, n=n, **level)  # type: ignore[arg-type]
    m0 = make_estimate("ey0", 0.41, y0, n=n, **level)  # type: ignore[arg-type]
    difference = make_estimate("ate", 0.21, y1 - y0, n=n, rule_widened=False, bounds=(-1.0, 1.0))
    cluster = np.repeat(np.arange(10), 4)
    return {
        "range_logit_mean": make_estimate("ey1", 0.3, y1, n=n, **level),  # type: ignore[arg-type]
        "mover_difference": with_components(difference, m1, m0),
        "ratio": make_estimate(
            "rr", 1.4, 2.0 * y1, n=n, rule_widened=False, scale="ratio", log_psi=math.log(1.4)
        ),
        "clustered": make_estimate(
            "ate", 0.2, y1 - y0, n=n, rule_widened=False, cluster=cluster, reference_df=9.0
        ),
        "clustered_without_reference": make_estimate(
            "ate", 0.2, y1 - y0, n=n, rule_widened=False, cluster=cluster
        ),
        "gaussian_curve_t": make_estimate(
            "ey1",
            2.0,
            y1,
            n=n,
            rule_widened=False,
            scale="level",
            outcome_family="gaussian",
            curve_t_reference=True,
        ),
        "identity_difference": make_estimate("ate", 0.2, y1 - y0, n=n, rule_widened=False),
    }


#: ``(lower, upper, df)`` of ``d4.emulate`` on each case at each row of EQUIVALENCE_COUNTS.
#: Computed with ``rows/X151/fixes/F5/d4/d4.py`` of the plans repository against cleverly at
#: this change: for each case and row, ``d4.emulate(e, d4.multiplier(c_fac, b),
#: max(c_lab - 1, 1))`` (``d4.py`` puts its own directory and ``../d3`` on ``sys.path`` and
#: imports ``d3``, ``d4cells`` and ``d4laws``), and the interval's ``lower`` and ``upper`` with
#: the df it returns. ``emulate`` forms the corrected interval from the shipped
#: ``interval_reference``: the variance times the multiplier, the clustered reference at
#: ``min(reference_df or inf, cap)``, the curve t at the cap otherwise, and a MOVER difference
#: over its components' t limits. The selection read these intervals, so the library must
#: reproduce them. ``emulate`` does not form a skew-t interval (it refuses the change of
#: shape), so no gaussian estimate without ``curve_t_reference`` is listed.
EMULATED: dict[str, tuple[tuple[float, float, float], ...]] = {
    "range_logit_mean": (
        (0.11211441828417998, 0.5926007463663396, 11.0),
        (0.10934881118399825, 0.5993636309755519, 7.0),
        (0.10995242062375492, 0.5978780657465491, 29.0),
        (0.11439012764885664, 0.5871184959309422, 199.0),
    ),
    "mover_difference": (
        (-0.09753178370688542, 0.46114513111792316, 11.0),
        (-0.10423472017224872, 0.4656390931618037, 7.0),
        (-0.1027626741786467, 0.46465488816911027, 29.0),
        (-0.09209474540229234, 0.45747632427482643, 199.0),
    ),
    "ratio": (
        (0.8379655422844308, 2.338998325225546, 11.0),
        (0.8281385075712017, 2.3667538486386386, 7.0),
        (0.8302917936770935, 2.3606158882045487, 29.0),
        (0.8459791227865534, 2.3168420439785744, 199.0),
    ),
    "clustered": (
        (-0.08322270089980327, 0.4832227008998033, 9.0),
        (-0.08189751661244826, 0.4818975166124483, 7.0),
        (-0.11025492416072191, 0.5102549241607219, 9.0),
        (-0.11025492416072191, 0.5102549241607219, 9.0),
    ),
    "clustered_without_reference": (
        (-0.07556394928390187, 0.4755639492839019, 11.0),
        (-0.08189751661244826, 0.4818975166124483, 7.0),
        (-0.08050330805762251, 0.48050330805762254, 29.0),
        (-0.07045390043911959, 0.4704539004391196, 199.0),
    ),
    "gaussian_curve_t": (
        (1.7433747325204991, 2.256625267479501, 11.0),
        (1.7374764522337947, 2.2625235477662056, 7.0),
        (1.7387748410260664, 2.2612251589739336, 29.0),
        (1.7463568525350448, 2.253643147464955, 92.76811380173679),
    ),
    "identity_difference": (
        (-0.09810596200004823, 0.49810596200004825, 11.0),
        (-0.10495763540026931, 0.5049576354002694, 7.0),
        (-0.1034493761248994, 0.5034493761248995, 29.0),
        (-0.09257789481020107, 0.4925778948102011, 199.0),
    ),
}


@pytest.mark.parametrize("case", sorted(EMULATED))
def test_the_library_reproduces_the_selection_emulation(case: str) -> None:
    estimate = _equivalence_cases()[case]
    for (factor, label, allowance), (lower, upper, df) in zip(
        EQUIVALENCE_COUNTS, EMULATED[case], strict=True
    ):
        corrected = apply_leverage(estimate, LeverageCorrection(factor, label, allowance))
        assert corrected.interval_scale == estimate.interval_scale
        assert corrected.ci == pytest.approx((lower, upper), rel=1e-9, abs=1e-12)
        assert corrected.effective_df == pytest.approx(df, rel=1e-12)
        assert corrected.reference_df == estimate.reference_df


# ---------------------------------------------------------------------------- the counts


def _binary_frame(n: int = 90) -> pd.DataFrame:
    i = np.arange(n)
    p1 = 0.02 + 0.96 * ((i * 37) % n) / (n - 1)
    return pd.DataFrame(
        {
            "x": p1,
            "a": ((i * 7) % 5 < 2).astype(int),
            "y": (i % 3 == 0).astype(float),
            "w": 0.5 + (i % 4) / 2.0,
            "delta": (i % 7 != 0).astype(int),
            "p1": p1,
            "id": i // 6,
            "s": i % 2,
        }
    )


def _stub(p1: np.ndarray, missingness: np.ndarray | None = None) -> SimpleNamespace:
    """The nuisance fields :func:`arm_counts` reads, around a real :class:`Propensity`."""
    propensity = Propensity(np.column_stack([1.0 - p1, p1]), arms=(0.0, 1.0))
    return SimpleNamespace(
        riesz=None,
        propensity=propensity,
        bounded_propensity=propensity.bounded,
        bounded_missingness=lambda lower: (
            None if missingness is None else np.clip(missingness, lower, 1.0)
        ),
    )


CONFIG = SimpleNamespace(
    g_bounds=(0.1, 0.9), g_bounds_conditional=(0.25, 0.75), missingness_bound=0.3
)


def test_the_counts_read_each_estimands_weight_at_its_bounds() -> None:
    frame = _binary_frame()
    data = CausalData.from_frame(
        frame, outcome="y", treatment="a", covariates=["x"], weights="w", delta="delta"
    )
    p1 = frame["p1"].to_numpy()
    i = np.arange(len(frame))
    pi = np.column_stack([0.2 + 0.6 * ((i * 11) % 9) / 8, 0.25 + 0.7 * ((i * 5) % 7) / 6])
    counts = arm_counts(_stub(p1, pi), data, CONFIG, reference=0.0)  # type: ignore[arg-type]
    assert counts is not None
    a = frame["a"].to_numpy()
    w = frame["w"].to_numpy()
    seen = frame["delta"].to_numpy() == 1
    g1 = np.clip(p1, *CONFIG.g_bounds)
    c1 = np.clip(p1, *CONFIG.g_bounds_conditional)
    pib = np.clip(pi, CONFIG.missingness_bound, 1.0)
    one, zero = seen & (a == 1), seen & (a == 0)
    att_h = w[zero] * c1[zero] / (1 - c1[zero]) / pib[zero, 0]
    atc_h = w[one] * (1 - c1[one]) / c1[one] / pib[one, 1]
    flat_one, flat_zero = w[one] / pib[one, 1], w[zero] / pib[zero, 0]
    single = {
        "ey1": _vs(w[one] / g1[one] / pib[one, 1]),
        "ey0": _vs(w[zero] / (1 - g1[zero]) / pib[zero, 0]),
        "att": _vs(att_h),
        "atc": _vs(atc_h),
    }
    for name in ("ate", "rr", "or"):
        single[name] = min(single["ey1"], single["ey0"])
    expected = {name: (value, value) for name, value in single.items()}
    # The ATT and the ATC label on the contrast column pooled over both arms; the factor stays
    # on the reweighted arm.
    expected["att"] = (single["att"], _vs(np.r_[flat_one, att_h]))
    expected["atc"] = (single["atc"], _vs(np.r_[flat_zero, atc_h]))
    for name, pair in expected.items():
        assert counts[name][:2] == pytest.approx(pair, rel=1e-12), name
        assert counts[name].row_factor_count == counts[name].factor_count, name
    # Each component is a witness: the bound binds, the weights and the observation
    # probability vary, and the ATT reads the reference rows at the conditional bounds.
    wrong = {
        "ey1 unbounded": _vs(w[one] / p1[one] / pib[one, 1]),
        "ey1 at 1 - g": _vs(w[one] / (1 - g1[one]) / pib[one, 1]),
        "ey1 on the other arm": _vs(w[zero] / g1[zero] / pib[zero, 1]),
        "ey1 unweighted": _vs(1.0 / g1[one] / pib[one, 1]),
        "ey1 without missingness": _vs(w[a == 1] / g1[a == 1]),
        "att at the marginal bounds": _vs(w[zero] * g1[zero] / (1 - g1[zero]) / pib[zero, 0]),
        "att on the treated rows": _vs(w[one] * c1[one] / (1 - c1[one]) / pib[one, 1]),
    }
    for reading, value in wrong.items():
        target = counts["ey1" if reading.startswith("ey1") else "att"][0]
        assert not math.isclose(target, value, rel_tol=1e-6), reading


def test_a_clustered_fit_reads_the_cluster_count_as_the_factor_count() -> None:
    frame = _binary_frame()
    data = CausalData.from_frame(frame, outcome="y", treatment="a", covariates=["x"], id="id")
    p1 = frame["p1"].to_numpy()
    counts = arm_counts(_stub(p1), data, CONFIG, reference=0.0)  # type: ignore[arg-type]
    assert counts is not None
    one = frame["a"].to_numpy() == 1
    h = 1.0 / np.clip(p1, *CONFIG.g_bounds)[one]
    factor, label, row_factor, varies, *_ = counts["ey1"]
    assert label == pytest.approx(_vs(h), rel=1e-12)
    assert row_factor == label
    assert varies
    assert factor == pytest.approx(_vs_cl(h, frame["id"].to_numpy()[one]), rel=1e-12)
    assert factor < label


def test_a_stratified_fit_reads_each_stratums_rows() -> None:
    frame = _binary_frame()
    data = CausalData.from_frame(
        frame, outcome="y", treatment="a", covariates=["x", "s"], strata=["s"]
    )
    p1 = frame["p1"].to_numpy()
    counts = arm_counts(_stub(p1), data, CONFIG, reference=0.0)  # type: ignore[arg-type]
    assert counts is not None
    g1 = np.clip(p1, *CONFIG.g_bounds)
    a = frame["a"].to_numpy()
    for code in range(data.n_strata):
        rows = np.asarray(data.strata) == code
        name = stratum_alias("ey1", data.stratum_label(code))
        mask = rows & (a == 1)
        assert counts[name][1] == pytest.approx(_vs(1.0 / g1[mask]), rel=1e-12)
        assert not math.isclose(counts[name][1], counts["ey1"][1], rel_tol=1e-6)


def test_an_asymmetric_contrast_takes_the_smaller_arms_count() -> None:
    """vs1 = 18 and vs0 = 400 exactly (equal weights): the ATE, RR and OR read 18."""
    n1, n0 = 18, 400
    frame = pd.DataFrame(
        {
            "x": np.linspace(0.0, 1.0, n1 + n0),
            "a": np.r_[np.ones(n1, dtype=int), np.zeros(n0, dtype=int)],
            "y": np.arange(n1 + n0) % 2,
        }
    )
    data = CausalData.from_frame(frame, outcome="y", treatment="a", covariates=["x"])
    counts = arm_counts(_stub(np.full(n1 + n0, 0.3)), data, CONFIG, reference=0.0)  # type: ignore[arg-type]
    assert counts is not None
    assert counts["ey1"][:2] == pytest.approx((18.0, 18.0), rel=1e-12)
    assert counts["ey0"][:2] == pytest.approx((400.0, 400.0), rel=1e-12)
    declared = 1.0 + (2.0 + ARM_LEVERAGE_ALLOWANCE) / 18.0
    for name in ("ate", "rr", "or"):
        record = LeverageCorrection(*counts[name][:2], ARM_LEVERAGE_ALLOWANCE)
        assert record.multiplier == pytest.approx(declared, rel=1e-12), name
        assert record.df == pytest.approx(17.0, rel=1e-12), name
    share = 0.5
    wrong = {
        "control count": 1.0 + 3.0 / 400.0,
        "share-weighted count": 1.0 + 3.0 * (share / 18.0 + (1.0 - share) / 400.0),
    }
    for reading, value in wrong.items():
        assert not math.isclose(declared, value, rel_tol=1e-6), reading


#: Conditional bounds wide enough that the control odds below are not clipped.
WIDE = SimpleNamespace(
    g_bounds=(0.01, 0.99), g_bounds_conditional=(0.01, 0.99), missingness_bound=0.3
)


def _att_counts(n_treated: int, odds: list[float]) -> tuple[float, float]:
    """``(factor, label)`` of the ATT on ``n_treated`` treated rows and one control row per odds."""
    odds_array = np.asarray(odds, dtype=float)
    n = n_treated + odds_array.size
    frame = pd.DataFrame(
        {
            "x": np.linspace(0.0, 1.0, n),
            "a": np.r_[np.ones(n_treated, dtype=int), np.zeros(odds_array.size, dtype=int)],
            "y": np.arange(n) % 2,
        }
    )
    p1 = np.r_[np.full(n_treated, 0.5), odds_array / (1.0 + odds_array)]
    data = CausalData.from_frame(frame, outcome="y", treatment="a", covariates=["x"])
    counts = arm_counts(_stub(p1), data, WIDE, reference=0.0)  # type: ignore[arg-type]
    assert counts is not None
    factor, label, *_ = counts["att"]
    return factor, label


def test_the_att_label_reads_the_pooled_contrast_column(monkeypatch: pytest.MonkeyPatch) -> None:
    """A nonzero witness: the control block alone reads under the floor, the pooled column above.

    Five control rows at odds 4 dominate the control block (S = 83.8, Q = 1280.2, count 5.5), but
    the ATT's single fluctuation also carries 100 flat treated rows: (100 + S)^2 / (100 + Q) is
    24.5. The label is withheld, the factor stays on the control block, and the control-only
    label, D4's count, would have stamped the estimate.
    """
    factor, label = _att_counts(100, [4.0] * 5 + [0.2] * 95)
    s, q = 5 * 16.0 + 95 * 0.04, 5 * 256.0 + 95 * 0.2**4
    assert factor == pytest.approx(s**2 / q, rel=1e-12)
    assert label == pytest.approx((100 + s) ** 2 / (100 + q), rel=1e-12)
    floor = 20.0
    assert factor < floor <= label
    monkeypatch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", floor)
    monkeypatch.setattr(_arm_leverage, "ATT_ARM_FLOOR", floor)
    estimate = _difference()
    pooled = with_arm_leverage(
        {"att": estimate},
        [{"att": ArmCount(factor, label, factor)}],
        cross_fit=True,
        classification=None,
    )["att"]
    assert pooled.inference == estimate.inference
    assert pooled.leverage is not None
    assert pooled.leverage.multiplier == pytest.approx(
        1.0 + (2.0 + ARM_LEVERAGE_ALLOWANCE) / factor
    )
    assert pooled.leverage.df == pytest.approx(label - 1.0)
    # The mutation: the control-only label count.
    control_only = with_arm_leverage(
        {"att": estimate},
        [{"att": ArmCount(factor, factor, factor)}],
        cross_fit=True,
        classification=None,
    )["att"]
    assert control_only.inference == SPARSE_ARM_STATUS


def _treated_counts(treatment: np.ndarray, p1: np.ndarray) -> dict[str, ArmCount]:
    """Every arm count of a binary fit with treatment ``treatment`` and propensity ``p1``."""
    n = treatment.size
    frame = pd.DataFrame({"x": np.linspace(0.0, 1.0, n), "a": treatment, "y": np.arange(n) % 2})
    data = CausalData.from_frame(frame, outcome="y", treatment="a", covariates=["x"])
    counts = arm_counts(_stub(p1), data, WIDE, reference=0.0)  # type: ignore[arg-type]
    assert counts is not None
    return counts


def test_the_atc_on_arm_flipped_data_reads_as_the_att(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ATC is the ATT with the arms swapped: D7 selects one floor for both on ATT cells.

    Forty-five treated rows at 0.5 and a hundred controls, ten of them at odds 3, give the ATT a
    pooled label count of 21.6, between the arm floor and the ATT floor. Flipping the treatment and the
    propensity (symmetric bounds) must give the ATC the same factor count, label count and label.
    The witnesses: the unflipped ATC reads other counts (the swap is not the identity), and the
    ATC at the arm floor alone loses the label (the ATT floor is the one that sets it).
    """
    odds = np.r_[np.full(10, 3.0), np.full(90, 0.1)]
    treatment = np.r_[np.ones(45, dtype=int), np.zeros(odds.size, dtype=int)]
    p1 = np.r_[np.full(45, 0.5), odds / (1.0 + odds)]
    original = _treated_counts(treatment, p1)
    flipped = _treated_counts(1 - treatment, 1.0 - p1)
    att, atc = original["att"], flipped["atc"]
    assert (atc.factor_count, atc.label_count) == pytest.approx(
        (att.factor_count, att.label_count), rel=1e-12
    )
    assert ARM_SUPPORT_FLOOR <= att.label_count < ATT_ARM_FLOOR
    assert original["atc"].label_count != pytest.approx(att.label_count, rel=1e-3)
    estimate = _difference()
    by_att = with_arm_leverage(
        {"att": estimate}, [{"att": att}], cross_fit=True, classification=None
    )
    by_atc = with_arm_leverage(
        {"atc": estimate}, [{"atc": atc}], cross_fit=True, classification=None
    )
    assert by_att["att"].inference == by_atc["atc"].inference == SPARSE_ARM_STATUS
    assert by_att["att"].ci == by_atc["atc"].ci
    monkeypatch.setattr(_arm_leverage, "ATT_ARM_FLOOR", ARM_SUPPORT_FLOOR)
    mutated = with_arm_leverage(
        {"atc": estimate}, [{"atc": atc}], cross_fit=True, classification=None
    )["atc"]
    assert mutated.inference == estimate.inference


def test_a_dominant_control_row_still_labels_the_att() -> None:
    """One control row at odds 9 against three treated rows: the pooled count stays near 1."""
    factor, label = _att_counts(3, [9.0] + [0.05] * 97)
    assert factor < label < 2.0 < ARM_SUPPORT_FLOOR


def test_a_large_count_reduces_to_the_uncorrected_interval() -> None:
    """At a count above 10^4 the correction is within 2e-4; at about 20 it moves by over 4%."""
    estimate = _difference()
    se = math.sqrt(estimate.variance)
    half = (estimate.ci[1] - estimate.ci[0]) / 2.0
    large = apply_leverage(estimate, LeverageCorrection(2.0e4, 2.0e4, ARM_LEVERAGE_ALLOWANCE))
    assert math.sqrt(large.variance) / se == pytest.approx(1.0, abs=2e-4)
    large_half = (large.ci[1] - large.ci[0]) / 2.0
    gap = stats.t.ppf(0.975, 2.0e4 - 1.0) / stats.norm.ppf(0.975) - 1.0
    assert large_half / half - 1.0 <= 2e-4 + gap
    small = apply_leverage(estimate, LeverageCorrection(20.0, 20.0, ARM_LEVERAGE_ALLOWANCE))
    assert math.sqrt(small.variance) / se > 1.04
    assert (small.ci[1] - small.ci[0]) / 2.0 / half > 1.04


# ---------------------------------------------------------------------------- fits


def _known_frame(n: int = 200, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p1 = np.clip(1.0 / (1.0 + np.exp(-(-1.5 + 2.0 * x))), 0.1, 0.9)
    a = rng.binomial(1, p1)
    return pd.DataFrame(
        {
            "x": x,
            "a": a,
            "y": rng.binomial(1, 0.3 + 0.3 * a),
            "w": rng.uniform(0.5, 2.0, size=n),
            "p1": p1,
            "p0": 1.0 - p1,
            "g": np.arange(n) // 10,
        }
    )


KNOWN = {"treatment_probabilities": {1: "p1", 0: "p0"}}


def _estimator(**options: Any) -> TMLE:
    return TMLE(**{**FAST_KWARGS, "estimands": BINARY_NAMES, "g_bounds": (0.05, 0.95), **options})


@pytest.fixture(scope="module")
def weighted_fit() -> Iterator[tuple[Any, dict[str, Any]]]:
    """A weighted fit of a known mechanism, with the arguments ``with_arm_leverage`` saw."""
    seen: dict[str, Any] = {}
    original = TMLE_MODULE.with_arm_leverage

    def recording(estimates: Any, counts: Any, **options: Any) -> Any:
        seen.update(estimates=dict(estimates), counts=list(counts), **options)
        return original(estimates, counts, **options)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE_MODULE, "with_arm_leverage", recording)
        result = (
            _estimator()
            .fit(
                _known_frame(),
                outcome="y",
                treatment="a",
                covariates=["x"],
                weights="w",
                mechanism_law="target",
                **KNOWN,
            )
            .single()
        )
    yield result, seen


def test_a_fit_corrects_each_arm_estimate_at_its_weights_count(
    weighted_fit: tuple[Any, dict[str, Any]],
) -> None:
    result, _ = weighted_fit
    frame = _known_frame()
    a, w = frame["a"].to_numpy(), frame["w"].to_numpy()
    p1 = frame["p1"].to_numpy()
    g1 = np.clip(p1, *result.config.g_bounds)
    c1 = np.clip(p1, *result.config.g_bounds_conditional)
    one, zero = a == 1, a == 0
    att_h, atc_h = w[zero] * c1[zero] / (1 - c1[zero]), w[one] * (1 - c1[one]) / c1[one]
    expected = {
        "ey1": _vs(w[one] / g1[one]),
        "ey0": _vs(w[zero] / (1 - g1[zero])),
        "att": _vs(att_h),
        "atc": _vs(atc_h),
    }
    for name in ("ate", "rr", "or"):
        expected[name] = min(expected["ey1"], expected["ey0"])
    pooled = {"att": _vs(np.r_[w[one], att_h]), "atc": _vs(np.r_[w[zero], atc_h])}
    for name in BINARY_NAMES:
        record = result.estimates[name].leverage
        assert record is not None, name
        assert record.factor_count == pytest.approx(expected[name], rel=1e-10), name
        assert record.label_count == pytest.approx(pooled.get(name, expected[name]), rel=1e-10)
        assert record.allowance == ARM_LEVERAGE_ALLOWANCE
    assert not math.isclose(expected["ey1"], _vs(1.0 / g1[one]), rel_tol=1e-6)
    assert not math.isclose(expected["ey1"], _vs(w[one] / (1 - g1[one])), rel_tol=1e-6)
    assert not math.isclose(expected["ey1"], expected["ey0"], rel_tol=1e-6)
    row = result.to_frame().set_index("estimand").loc["ey1"]
    assert row["arm_count"] == pytest.approx(expected["ey1"], rel=1e-10)
    # The shipped factor is the derived one (step 5e of the 0.2.12 selection), written out from
    # w and h = 1 / g (X151-F5 0.2.12 plan, section 4.3); the first-order factor is the
    # mutation it must differ from.
    first_order = 1.0 + (2.0 + ARM_LEVERAGE_ALLOWANCE) / expected["ey1"]
    h, ww = 1.0 / g1[one], w[one]
    s_, t_ = np.sum(ww * h**2), np.sum(ww**2 * h**2)
    ell, q = ww * h**2 / s_, ww**2 * h**2 / t_
    big_a, big_b = float(np.sum(ell * q)), float(np.sum(ell**2))
    derived = (1.0 + (1.0 + ARM_LEVERAGE_ALLOWANCE) * big_b) / (1.0 - 2.0 * big_a + big_b)
    (arm,) = result.estimates["ey1"].leverage.arms
    assert arm.factor(ARM_LEVERAGE_ALLOWANCE) == pytest.approx(derived, rel=1e-10)
    assert arm.count == pytest.approx(expected["ey1"], rel=1e-10)
    assert row["leverage_multiplier"] == pytest.approx(derived, rel=1e-10)
    assert not math.isclose(derived, first_order, rel_tol=1e-3)
    # A weighted fit is inside the cap scope: the df cap reads the Satterthwaite count c_S.
    assert result.estimates["ey1"].leverage.cap_count == pytest.approx(1.0 / np.sum(q**2))


def test_the_corrected_variance_is_the_uncorrected_times_the_multiplier(
    weighted_fit: tuple[Any, dict[str, Any]],
) -> None:
    result, seen = weighted_fit
    for name in BINARY_NAMES:
        before, after = seen["estimates"][name], result.estimates[name]
        assert after.psi == before.psi, name
        assert after.variance == pytest.approx(
            before.variance * after.leverage.multiplier, rel=1e-12
        ), name


def test_a_sweep_at_the_fit_bound_reports_the_corrected_estimate(
    weighted_fit: tuple[Any, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The truncation curve and the derived risk ratio retarget under the fit's correction.

    Their row at the fit's bound is the reported estimate. The control drops the correction
    from the sweep, which moves both away from the report.
    """
    result, _ = weighted_fit

    def sweeps(fit: Any) -> tuple[float, float]:
        table = fit.diagnostics.truncation_curve().to_frame()
        fitted = table[table["is_fitted_bound"] & (table["estimand"] == "ate")]
        return float(fitted["std_err"].iloc[0]), fit.sensitivity.evalue("ate").limit

    std_error, limit = sweeps(result)
    assert std_error == pytest.approx(result["ate"].std_error, rel=1e-9)
    assert limit == pytest.approx(result.sensitivity.evalue("rr").limit, rel=1e-10)
    monkeypatch.setattr(TMLE, "_retarget_leverage", lambda self, fit, estimates, **_: estimates)
    bare = replace(result)
    std_error, limit = sweeps(bare)
    assert std_error == pytest.approx(
        result["ate"].std_error / math.sqrt(result["ate"].leverage.multiplier), rel=1e-9
    )
    assert not math.isclose(limit, result.sensitivity.evalue("rr").limit, rel_tol=1e-6)


# ---------------------------------------------------------------- the selection's emulation


def _emulate(estimate: ParameterEstimate, multiplier: float, cap: float) -> tuple[float, float]:
    """The corrected interval as the selection formed it: ``d4.emulate`` of the plans repository.

    A port of ``emulate`` in ``rows/X151/fixes/F5/d4/d4.py`` (with its helpers ``_with_df``,
    ``_t_df`` and ``_mover_t``), which builds the interval from the uncorrected estimate through
    the shipped ``interval_reference`` rather than through ``apply_leverage``. The closed-form
    table EMULATED pins that this port and ``d4.emulate`` agree; the fit tests below compare the
    library against it on estimates a fit produced.
    """
    from cleverly.inference.influence import implied_correlation, interval_reference, mover_ci

    def with_df(e: ParameterEstimate, df: float) -> ParameterEstimate:
        object.__setattr__(e, "small_sample_df", float(df))
        return e

    def t_df(e: ParameterEstimate) -> float:
        if e.curve_t_reference and e.small_sample_df is not None:
            return min(float(e.small_sample_df), cap)
        return cap

    if estimate.n_clusters < estimate.n:
        reference = cap if estimate.reference_df is None else min(estimate.reference_df, cap)
        shown = interval_reference(
            replace(estimate, variance=estimate.variance * multiplier, reference_df=reference)
        )
        return float(shown.lower), float(shown.upper)
    if estimate.interval_scale == "mover":
        assert estimate.components is not None
        first, second = (
            with_df(replace(c, variance=c.variance * multiplier, curve_t_reference=True), t_df(c))
            for c in estimate.components
        )
        difference = replace(
            estimate, variance=estimate.variance * multiplier, components=(first, second)
        )
        rho = implied_correlation(
            difference._default_variance(),
            first._default_variance(),
            second._default_variance(),
        )
        lower, upper = mover_ci(
            float(first.psi),
            (float(first.ci[0]), float(first.ci[1])),
            float(second.psi),
            (float(second.ci[0]), float(second.ci[1])),
            correlation=rho,
        )
        return float(lower), float(upper)
    scaled = replace(estimate, variance=estimate.variance * multiplier, curve_t_reference=True)
    shown = interval_reference(with_df(scaled, t_df(estimate)))
    return float(shown.lower), float(shown.upper)


def test_the_emulation_port_is_the_selections() -> None:
    cases = _equivalence_cases()
    for case, rows in EMULATED.items():
        for (factor, label, allowance), (lower, upper, _) in zip(
            EQUIVALENCE_COUNTS, rows, strict=True
        ):
            multiplier = 1.0 + (2.0 + allowance) / max(factor, 1.01)
            assert _emulate(cases[case], multiplier, max(label - 1.0, 1.0)) == pytest.approx(
                (lower, upper), rel=1e-9, abs=1e-12
            ), case


def _assert_fit_reproduces_the_emulation(result: Any, seen: dict[str, Any]) -> None:
    compared = 0
    for name, after in result.estimates.items():
        record = after.leverage
        if record is None:
            continue
        before = seen["estimates"][name]
        if record.exact:
            # The derived factor and its cap (X151-F5 0.2.12); the interval built from them is
            # the selection's emulation.
            multiplier, df = record.multiplier, record.df
            assert df == max(min(record.label_count, record.cap_count or math.inf) - 1.0, 1.0)
        else:
            multiplier = 1.0 + (2.0 + record.allowance) / max(record.factor_count, 1.01)
            df = max(record.label_count - 1.0, 1.0)
            assert record.multiplier == pytest.approx(multiplier, rel=1e-12)
        emulated = _emulate(before, multiplier, df)
        assert after.interval_scale == before.interval_scale, name
        assert after.ci == pytest.approx(emulated, rel=1e-9, abs=1e-12), name
        # The uncorrected interval and the multiplier-only interval both differ: the variance
        # factor and the df cap each move the reproduced interval.
        assert not np.allclose(after.ci, before.ci, rtol=1e-6), name
        compared += 1
    assert compared >= 3


def test_a_weighted_fit_reproduces_the_selection_emulation(
    weighted_fit: tuple[Any, dict[str, Any]],
) -> None:
    result, seen = weighted_fit
    assert {result.estimates[n].interval_scale for n in BINARY_NAMES} >= {"mover"}
    _assert_fit_reproduces_the_emulation(result, seen)


def test_a_clustered_fit_reproduces_the_selection_emulation() -> None:
    """The replay switch keeps the first-order rule the selection studies ran. The reported rule
    of a clustered fit is checked in ``test_clustered_leverage.py``."""
    seen: dict[str, Any] = {}
    original = TMLE_MODULE.with_arm_leverage

    def recording(estimates: Any, counts: Any, **options: Any) -> Any:
        seen.update(estimates=dict(estimates))
        return original(estimates, counts, **options)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE_MODULE, "with_arm_leverage", recording)
        patch.setattr(_arm_leverage, "ARM_LEVERAGE_EXACT", False)
        result = (
            _estimator()
            .fit(
                _known_frame(seed=7), outcome="y", treatment="a", covariates=["x"], id="g", **KNOWN
            )
            .single()
        )
    assert all(e.n_clusters < e.n for e in result.estimates.values())
    _assert_fit_reproduces_the_emulation(result, seen)


def _floor_between(counts: Any) -> float:
    one, zero = counts[0]["ey1"][1], counts[0]["ey0"][1]
    assert not math.isclose(one, zero, rel_tol=1e-3)
    return (one + zero) / 2.0


def test_the_label_reads_the_floor(
    weighted_fit: tuple[Any, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, seen = weighted_fit
    estimates, counts = seen["estimates"], seen["counts"]
    sparse = "ey1" if counts[0]["ey1"][1] < counts[0]["ey0"][1] else "ey0"
    dense = "ey0" if sparse == "ey1" else "ey1"
    monkeypatch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", _floor_between(counts))
    labelled = with_arm_leverage(
        estimates, counts, cross_fit=True, classification=seen["classification"]
    )
    for name in (sparse, "ate", "rr", "or"):
        assert labelled[name].inference == SPARSE_ARM_STATUS, name
        assert labelled[name].supplies_inference, name
        assert labelled[name].support.label == "experimental", name
        assert F44 in labelled[name].support.evidence, name
        assert "effective rows" in labelled[name].support.reason, name
    assert labelled[dense].inference == estimates[dense].inference
    monkeypatch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 0.0)
    monkeypatch.setattr(_arm_leverage, "ATT_ARM_FLOOR", 0.0)
    plain = with_arm_leverage(
        estimates, counts, cross_fit=True, classification=seen["classification"]
    )
    for name in BINARY_NAMES:
        assert plain[name].inference == estimates[name].inference, name
        assert plain[name].psi == labelled[name].psi, name
        assert plain[name].variance == labelled[name].variance, name
        assert plain[name].ci == labelled[name].ci, name


def test_an_in_sample_fit_reads_the_in_sample_floor(
    weighted_fit: tuple[Any, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, seen = weighted_fit
    estimates, counts = seen["estimates"], seen["counts"]
    monkeypatch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 0.0)
    monkeypatch.setattr(_arm_leverage, "ATT_ARM_FLOOR", 0.0)
    monkeypatch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR_IN_SAMPLE", _floor_between(counts))
    options = {"classification": seen["classification"]}
    crossed = with_arm_leverage(estimates, counts, cross_fit=True, **options)
    in_sample = with_arm_leverage(estimates, counts, cross_fit=False, **options)
    assert crossed["ate"].inference == estimates["ate"].inference
    assert in_sample["ate"].inference == SPARSE_ARM_STATUS


def test_a_clustered_fit_caps_the_cluster_reference() -> None:
    frame = _known_frame()
    fitted = _estimator().fit(frame, outcome="y", treatment="a", covariates=["x"], id="g", **KNOWN)
    result = fitted.single()
    one = frame["a"].to_numpy() == 1
    g1 = np.clip(frame["p1"].to_numpy(), *result.config.g_bounds)
    h, cluster = 1.0 / g1[one], frame["g"].to_numpy()[one]
    estimate = result.estimates["ey1"]
    assert estimate.leverage is not None
    assert estimate.leverage.label_count == pytest.approx(_vs(h), rel=1e-10)
    assert estimate.leverage.factor_count == pytest.approx(_vs_cl(h, cluster), rel=1e-10)
    assert estimate.leverage.factor_count < estimate.leverage.label_count
    reference = math.inf if estimate.reference_df is None else estimate.reference_df
    assert estimate.leverage.cluster_df is not None
    capped = min(estimate.leverage.label_count - 1.0, estimate.leverage.cluster_df)
    assert estimate.effective_df == pytest.approx(min(reference, max(capped, 1.0)), rel=1e-12)


def test_a_three_arm_fit_takes_the_smaller_arm_count() -> None:
    rng = np.random.default_rng(5)
    n = 240
    x = rng.normal(size=n)
    shift = 0.1 * np.tanh(x)
    probabilities = np.column_stack([0.5 - shift, 0.3 + shift, np.full(n, 0.2)])
    a = np.array([rng.choice(3, p=row) for row in probabilities])
    frame = pd.DataFrame(
        {
            "x": x,
            "a": a,
            "y": rng.binomial(1, 0.3 + 0.1 * a),
            **{f"p{k}": probabilities[:, k] for k in range(3)},
        }
    )
    known = {k: f"p{k}" for k in range(3)}
    estimator = TMLE(**{**FAST_KWARGS, "g_bounds": (0.05, 0.95)})
    result = estimator.fit(
        frame, outcome="y", treatment="a", covariates=["x"], treatment_probabilities=known
    ).single()
    arm_count = {k: _vs(1.0 / probabilities[a == k, k]) for k in range(3)}
    for k in range(3):
        record = result.estimates[f"ey[{k:.1f}]"].leverage
        assert record is not None
        assert record.label_count == pytest.approx(arm_count[k], rel=1e-10)
    contrast = result.estimates["ate[2.0 vs 0.0]"].leverage
    assert contrast is not None
    assert contrast.label_count == pytest.approx(min(arm_count[2], arm_count[0]), rel=1e-10)
    assert not math.isclose(arm_count[2], arm_count[0], rel_tol=1e-6)


def _scope_fit(kind: str) -> Any:
    """One fit of each estimator class the plan names, on its own accepted configuration."""
    three = {"estimands": ("ey1", "ey0", "ate")}
    point = {"outcome": "y", "treatment": "a", "covariates": ["x"]}
    frame = _known_frame()
    if kind == "two_phase":
        from sklearn.linear_model import LinearRegression

        from tests.unit import _two_phase_support as law

        logistic = LogisticRegression(max_iter=1000)
        estimator = TMLE(
            outcome_learner=logistic,
            treatment_learner=logistic,
            sampling_learner=logistic,
            phase_one_learner=LinearRegression(),
            cross_fit=False,
            random_state=0,
            # The count below is rebuilt from the fitted mechanism; the calibrated variance
            # propensity's count has its own tests (test_propensity_calibration.py).
            calibrate_propensity=False,
        )
        return estimator.fit(
            law.cohort(3000, 3),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            phase_two="C",
            phase_one=["W1", "Y"],
        ).single()
    if kind == "one_step":
        return (
            TMLE(**{**FAST_KWARGS, **three, "targeting": "one_step"}).fit(frame, **point).single()
        )
    if kind == "drtmle":
        return DRTMLE(**{**FAST_KWARGS, **three}).fit(frame, **point).single()
    if kind == "ctmle":
        # One full candidate: the admitted configuration, which shows an interval.
        options = {"strategy": "discrete", "candidates": (("x",),)}
        return CTMLE(**{**FAST_KWARGS, **three, **options}).fit(frame, **point).single()
    assert kind == "adaptive_iptw"
    # A fitted mechanism withholds the adaptive interval (estimated_mechanism_plugin); a known
    # one shows it.
    return AdaptiveIPTW(**{**FAST_KWARGS, **three}).fit(frame, **point, **KNOWN).single()


@pytest.mark.parametrize("kind", ["one_step", "drtmle", "ctmle", "adaptive_iptw", "two_phase"])
def test_each_estimator_of_the_scope_takes_the_correction_and_the_label(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Section 4 item 4 of the plan: every estimator with an inverse-propensity arm curve.

    The floors are patched above every count, so each fit's ATE must read the label; the
    two-phase fit reads the phase-two weight in its count, against the reading without it.
    """
    monkeypatch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 1e9)
    monkeypatch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR_IN_SAMPLE", 1e9)
    result = _scope_fit(kind)
    estimate = result.estimates["ate"]
    assert estimate.leverage is not None
    assert estimate.leverage.scales_variance
    assert estimate.supplies_inference
    assert estimate.inference == SPARSE_ARM_STATUS
    assert estimate.support.label == "experimental"
    if kind == "two_phase":
        weights = np.asarray(result.data.weights, dtype=float)
        a = np.asarray(result.data.treatment, dtype=float)
        nuisance = result.repeats[0].nuisance
        g = np.asarray(nuisance.bounded_propensity(result.config.g_bounds), dtype=float)
        column = nuisance.propensity.column_for(1.0)
        one = (a == 1.0) & (weights > 0)
        record = result.estimates["ey1"].leverage
        assert record is not None
        assert record.label_count == pytest.approx(_vs(weights[one] / g[one, column]), rel=1e-10)
        unweighted = _vs(1.0 / g[one, column])
        assert not math.isclose(record.label_count, unweighted, rel_tol=1e-6)


def test_a_jackknife_fit_keeps_its_variance_and_takes_the_cap() -> None:
    estimator = _estimator(
        estimands=("ey1", "ey0", "ate"),
        outcome_learner=LogisticRegression(max_iter=1000),
        cluster_variance="jackknife",
    )
    result = estimator.fit(
        _known_frame(seed=4), outcome="y", treatment="a", covariates=["x"], id="g", **KNOWN
    ).single()
    frame = result.to_frame().set_index("estimand")
    for estimate in result.estimates.values():
        # The leave-one-cluster-out refits take the sparse-arm label from their own counts,
        # which does not withhold their values, so every jackknife variance stands.
        assert estimate.jackknife is not None
        assert estimate.supplies_inference
        assert estimate.leverage is not None
        assert estimate.leverage.scales_variance is False
        assert estimate.effective_df is not None
        assert estimate.effective_df <= estimate.leverage.df
        assert frame.loc[estimate.name, "leverage_multiplier"] == 1.0
    # The rule itself: the refit record keeps its variance under the correction.
    shown = replace(result.estimates["ate"], leverage=None)
    record = apply_leverage(shown, LeverageCorrection(10.0, 10.0, 1.0))
    assert record.variance == shown.variance
    assert record.leverage is not None and not record.leverage.scales_variance


def test_a_riesz_fit_takes_the_label_without_a_count() -> None:
    from tests.unit import _riesz_kinds

    result = _riesz_kinds.fit_direct_ate()
    result = result.single() if hasattr(result, "single") else result
    estimate = result.estimates["ate"]
    assert estimate.leverage is None
    assert estimate.inference == SPARSE_ARM_STATUS
    assert estimate.support.reason.endswith(ARM_COUNT_UNAVAILABLE_REASON)
    assert UNCORRECTED_ARM_REASON not in estimate.support.reason


def test_the_band_scales_each_half_width_and_keeps_its_critical_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cleverly.datasets import make_binary_outcome

    frame = make_binary_outcome(300, seed=11)[0]
    options = {**FAST_KWARGS, "estimands": ("ey1", "ey0", "ate"), "simultaneous": True}
    corrected = TMLE(**options).fit(frame, outcome="Y", treatment="A").single()
    monkeypatch.setattr(
        TMLE_MODULE, "with_arm_leverage", lambda estimates, counts, **_: dict(estimates)
    )
    plain = TMLE(**options).fit(frame, outcome="Y", treatment="A").single()
    assert corrected.simultaneous is not None and plain.simultaneous is not None
    assert corrected.simultaneous.critical_value == pytest.approx(
        plain.simultaneous.critical_value, rel=1e-12
    )
    for name, estimate in corrected.estimates.items():
        assert estimate.psi == plain.estimates[name].psi
        assert estimate.leverage is not None and estimate.leverage.multiplier > 1.0
        assert estimate.std_error / plain.estimates[name].std_error == pytest.approx(
            math.sqrt(estimate.leverage.multiplier), rel=1e-12
        )


def test_a_sparse_arm_refit_keeps_its_value_in_the_jackknife_and_the_replicate_refit() -> None:
    """A refit on fewer rows takes the label from its own arm counts; the label only shows an
    interval, so the refit's value still enters the jackknife and the replicate variance.
    Mutation control: a parameter status that does say the value is not the estimator's still
    withholds."""
    from cleverly.inference import cluster_jackknife, replicate

    estimate = make_estimate("mean[1]", 0.0, np.array([1.0, -1.0, 0.5]), n=3, rule_widened=False)
    assert replicate.refit_withheld is cluster_jackknife.refit_withheld
    refit_withheld = cluster_jackknife.refit_withheld
    assert not refit_withheld(replace(estimate, inference=SPARSE_ARM_STATUS))
    assert refit_withheld(replace(estimate, inference="constant_arm_cell_plugin"))


def test_a_linearized_restamp_of_a_corrected_estimate_takes_the_df_cap_only() -> None:
    """Restamping a corrected estimate on a replicate design replaces its variance with the
    linearized replicate variance, which reads a t at the design df. The arm leverage record
    stays for its degrees-of-freedom cap and label, without the multiplier: the replicate-weight
    study measured that variance calibrated as it is, and the multiplier widened it 12% to 29%
    (X151-F5). Mutation control: the restamp that applies the multiplier again is a different
    variance."""
    from cleverly.data.replicates import ReplicateDesign, resolve_replicates
    from cleverly.inference.replicate import replicate_variance, with_linearized

    estimate = _difference()
    n = estimate.n
    columns = np.full((n, n), n / (n - 1.0))
    np.fill_diagonal(columns, 0.0)
    design = ReplicateDesign(columns=tuple(f"jk{j}" for j in range(n)), type="JK1", combined=False)
    rw = resolve_replicates(columns, np.ones(n), design, None)
    record = LeverageCorrection(20.0, 20.0, 2.0)
    restamped = with_linearized(apply_leverage(estimate, record), rw)
    uncorrected = replicate_variance(np.asarray(estimate.influence_curve), rw)
    assert restamped.leverage is not None and not restamped.leverage.scales_variance
    assert restamped.leverage.label_count == record.label_count
    assert restamped.leverage.multiplier == pytest.approx(record.multiplier, rel=1e-14)
    assert restamped.variance == pytest.approx(uncorrected, rel=1e-14)
    assert restamped.replicate is not None and restamped.replicate.route == "linearized"
    # Mutation control: the multiplier applied again moves the variance.
    assert not math.isclose(uncorrected * record.multiplier, restamped.variance, rel_tol=1e-6)
    # A refit record (scales_variance false) is restamped the same way.
    refit = with_linearized(apply_leverage(estimate, replace(record, scales_variance=False)), rw)
    assert refit.variance == pytest.approx(restamped.variance, rel=1e-14)
    # An estimate without a record is restamped as it was.
    assert with_linearized(estimate, rw).variance == pytest.approx(uncorrected, rel=1e-14)


def test_a_contrast_of_corrected_means_does_not_take_the_multiplier_twice(
    weighted_fit: tuple[Any, dict[str, Any]],
) -> None:
    """A user difference of two corrected means takes its MOVER interval from the means' own
    corrected variances: each already holds its multiplier, so the difference's record supplies
    only its df cap. Mutation control: the interval whose means take the difference's
    multiplier again is a different one."""
    from cleverly.inference.influence import implied_correlation, mover_ci

    result, _ = weighted_fit
    difference = result.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"])
    record = difference.leverage
    assert difference.interval_scale == "mover" and record is not None
    assert difference.components is not None
    one, zero = difference.components
    assert one.leverage is not None and zero.leverage is not None

    def interval(factor: float) -> tuple[float, float]:
        arms = [
            replace(arm, variance=arm.variance * factor, leverage=record, rule_widened=False)
            for arm in (one, zero)
        ]
        return mover_ci(
            arms[0].psi,
            arms[0].ci,
            arms[1].psi,
            arms[1].ci,
            correlation=implied_correlation(
                difference.variance, arms[0].variance, arms[1].variance
            ),
        )

    margin = difference.residual_margin
    low, high = interval(1.0)
    assert difference.ci == pytest.approx((low - margin, high + margin), rel=1e-12, abs=1e-14)
    twice = interval(record.multiplier)
    assert not np.allclose(difference.ci, (twice[0] - margin, twice[1] + margin), rtol=1e-7)


def _replay_fit(
    *,
    n: int = 300,
    treated: float = 0.03,
    clusters: int | None = None,
    names: tuple[str, ...] = ("ate",),
    **settings: Any,
) -> Any:
    rng = np.random.default_rng([427190731, 1, 51, 73])
    x = rng.normal(size=n)
    a = rng.binomial(1, treated, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-0.3 * x - 0.4 * a)))
    frame = pd.DataFrame({"X": x, "A": a, "Y": y})
    if clusters:
        frame["C"] = np.arange(n) * clusters // n
    return (
        TMLE(
            estimands=names,
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            random_state=1,
            simultaneous=False,
            **settings,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["X"], id="C" if clusters else None)
        .single()
    )


def _replay(fit: Any, index: int = 0, **settings: Any) -> Any:
    return fit.estimator.retarget(
        fit.data,
        fit.repeats[index].nuisance,
        estimands=fit.config.estimands,
        conditions=fit.config.support_conditions,
        **settings,
    )[0]


def _same_report(actual: Any, expected: Any) -> None:
    assert actual.psi == pytest.approx(expected.psi, abs=1e-10, rel=1e-10)
    np.testing.assert_allclose(
        actual.influence_curve, expected.influence_curve, atol=1e-10, rtol=1e-10
    )
    assert actual.inference == expected.inference
    assert actual.support.label == expected.support.label
    assert actual.leverage is not None
    for name in ("factor_count", "label_count", "multiplier", "df"):
        assert getattr(actual.leverage, name) == pytest.approx(
            getattr(expected.leverage, name), rel=1e-10
        )
    assert actual.variance == pytest.approx(expected.variance, abs=1e-10, rel=1e-10)
    assert actual.effective_df == pytest.approx(expected.effective_df, rel=1e-10)
    assert actual.ci == pytest.approx(expected.ci, abs=1e-10, rel=1e-10)
    assert actual.pvalue == pytest.approx(expected.pvalue, abs=1e-10, rel=1e-10)


@pytest.mark.parametrize("known", [False, True])
def test_retarget_recovers_the_two_arm_variance(known: bool) -> None:
    frame = pd.DataFrame(
        {
            "A": np.repeat([1, 0], [12, 288]),
            "Y": [0, 1] * 6 + [0, 0, 0, 1] * 72,
            "X": [0, 0, 1, 1] * 3 + [0] * 144 + [1] * 144,
        }
    )
    fit = (
        TMLE(
            g_bounds=(0.01, 0.99),
            estimands=("ate",),
            cross_fit=False,
            simultaneous=False,
            random_state=427190731,
            outcome_learner=LogisticRegression(C=1e8, tol=1e-12),
            treatment_learner=LogisticRegression(C=1e8, tol=1e-12),
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["X"],
            treatment_probabilities=np.tile([0.96, 0.04], (300, 1)) if known else None,
        )
        .single()
    )
    inputs = (fit.nuisance.propensity.values, fit.data.weights, fit["ate"].influence_curve)
    before = [x.copy() for x in inputs]
    e = _replay(fit)["ate"]
    _same_report(e, fit["ate"])
    assert e.psi == pytest.approx(0.25, abs=1e-7)
    # Twelve treated and 288 controls, each arm contributes its own residual sum.
    variance = (1875 * 13 / 11 + 58.59375 * 289 / 287) / (300 * 299)
    assert e.variance == pytest.approx(variance, abs=1e-10)
    with pytest.raises(ValueError, match="already carries"):
        apply_leverage(e, e.leverage)
    for original, current in zip(before, inputs, strict=True):
        np.testing.assert_array_equal(original, current)


@pytest.mark.parametrize(("lower", "endpoint"), [(0.01, -0.182371), (0.20, 0.183332)])
def test_retarget_uses_the_requested_bounds(lower: float, endpoint: float) -> None:
    from cleverly.estimators.serialize import dumps, loads

    fit = loads(dumps(_replay_fit(cross_fit=False)))
    bounds = (lower, 1 - lower)
    e = _replay(fit, g_bounds=bounds)["ate"]
    _same_report(e, _replay_fit(cross_fit=False, g_bounds=bounds)["ate"])
    assert e.ci[0] == pytest.approx(endpoint, abs=1e-6)


def test_retarget_conditional_bounds_leave_the_population_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = ("ate", "att", "atc")
    fit = _replay_fit(cross_fit=False, names=names)
    changed = _replay_fit(cross_fit=False, names=names, g_bounds=(0.2, 0.8))
    leverage = TMLE._leveraged

    def check_bounds(
        self: Any, estimates: Any, data: Any, config: Any, *args: Any, **kwargs: Any
    ) -> Any:
        # The stored variance mechanism can hide a stale bound in the count configuration.
        assert config.g_bounds == fit.config.g_bounds
        assert config.g_bounds_conditional == (0.2, 0.8)
        return leverage(self, estimates, data, config, *args, **kwargs)

    monkeypatch.setattr(TMLE, "_leveraged", check_bounds)
    out = _replay(fit, g_bounds_conditional=(0.2, 0.8))
    _same_report(out["ate"], fit["ate"])
    for name in ("att", "atc"):
        _same_report(out[name], changed[name])
        assert out[name].ci != fit[name].ci


def test_retarget_counts_the_supplied_response_mechanism() -> None:
    from tests.unit._capability_sweep_support import fit_missing

    fit = fit_missing()
    n = fit.nuisance
    p = np.full_like(n.missingness, 0.9)
    p[::6] = 0.12
    original = p.copy()
    options = {"nuisance_bound": 0.15, "alpha_sig": 0.1}
    e = _replay(fit, missingness=p, **options)["ate"]
    saved = replace(fit.repeats[0], nuisance=replace(n, missingness=p))
    _same_report(e, _replay(replace(fit, _repeats=(saved,)), **options)["ate"])
    np.testing.assert_array_equal(original, p)
    assert e.ci == pytest.approx((0.593718, 1.410377), abs=1e-6)
    assert e.leverage.label_count != _replay(fit, **options)["ate"].leverage.label_count


@pytest.mark.parametrize(
    ("cross", "treated", "rows"), [(False, 0.03, 8), (True, 0.03, 8), (False, 0.5, 142.771)]
)
def test_public_retarget_carries_each_reading_once(
    cross: bool, treated: float, rows: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit = _replay_fit(treated=treated, cross_fit=cross, n_folds=5)
    finish = TMLE._leveraged
    calls = []

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return finish(*args, **kwargs)

    monkeypatch.setattr(TMLE, "_leveraged", counted)
    replay = fit.estimator.retarget(
        fit.data, fit.nuisance, estimands=("ate",), conditions=fit.config.support_conditions
    )[0]["ate"]
    assert calls == [1]
    assert replay.variance == fit["ate"].variance
    assert replay.cautions == fit["ate"].cautions
    readings = {(c.code, c.where): c for c in replay.cautions}
    assert len(readings) == len(replay.cautions)
    row = readings["few_rows", "ate arm"]
    assert row.name == "thin_data" and round(row.count, 3) == rows
    if treated == 0.03:
        assert readings["few_events", "arm 1"].count == 2
        assert readings["poor_overlap", "arm 1"].count == pytest.approx(
            4.041895189057677 if cross else 4.01031585220197
        )
    else:
        assert set(readings) == {("few_rows", "ate arm")}


@pytest.mark.parametrize(
    ("cap", "steps", "failure"),
    [(6, 6, "max_iter_reached"), (10, 9, None)],
)
def test_retarget_checks_its_own_iteration_limit(cap: int, steps: int, failure: str | None) -> None:
    fit = _replay_fit(
        n=2000, treated=0.4, n_folds=5, step_bound=0.001, max_iter=cap, g_bounds=(0.49, 0.51)
    )
    assert fit.repeats[0].fluctuations["mean"].converged
    out, fluctuations = fit.estimator.retarget(
        fit.data,
        fit.nuisance,
        estimands=("ate",),
        g_bounds=(0.01, 0.99),
        conditions=fit.config.support_conditions,
    )
    walk = fluctuations["mean"]
    assert (walk.n_iter, walk.failure, walk.converged) == (steps, failure, failure is None)
    assert [(c.where, c.count) for c in out["ate"].cautions if c.code == "not_solved"] == (
        [("mean", 6)] if failure else []
    )
    assert ("targeting step did not finish" in " ".join(str(out["ate"].summary()).split())) == bool(
        failure
    )
    assert out["ate"].ci == pytest.approx((0.074717, 0.161404), abs=1e-6)


@pytest.mark.parametrize("mode", ["weighted", "reversed", "units", "tail"])
def test_retarget_reads_weighted_rows_on_the_outcome_scale(mode: str) -> None:
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng([427190731, 82, 51, 73])
    x = rng.normal(size=300)
    frame = pd.DataFrame(
        {
            "X": x,
            "A": rng.binomial(1, 0.14, 300),
            "Y": x + rng.normal(size=300),
            "W": np.arange(300) % 4,
        }
    )
    if mode == "reversed":
        frame = frame.iloc[::-1].reset_index(drop=True)
    elif mode == "units":
        frame.Y = 100 * frame.Y + 7
    elif mode == "tail":
        frame.loc[1, "Y"] = 1e5
    fit = (
        TMLE(
            estimands=("ate",),
            cross_fit=False,
            simultaneous=False,
            random_state=427190731,
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["X"], weights="W")
        .single()
    )
    e = _replay(fit)["ate"]
    _same_report(e, fit["ate"])
    if mode != "tail":
        assert e.psi == pytest.approx(-25.760618 if mode == "units" else -0.257606, abs=1e-6)
    if mode == "weighted":
        _same_report(e, fit.estimator.refit(fit.data)["ate"])


def test_retarget_uses_only_the_saved_split() -> None:
    from cleverly.estimators.serialize import dumps, loads
    from cleverly.learners.crossfit import SplitPlan

    fit = loads(dumps(_replay_fit(n_folds=5, repeats=3)))
    second = _replay(fit, 1)["ate"]
    assert second.psi == pytest.approx(0.309456, abs=1e-6)
    assert fit["ate"].psi == pytest.approx(0.305929, abs=1e-6)
    assert second.ci == pytest.approx((-0.238697, 0.517745), abs=1e-6)
    settings = {"n_folds": 5, "treated": 0.4, "g_bounds": (0.01, 0.99)}
    repeated = _replay_fit(repeats=3, **settings)
    counts = []
    for index, draw in enumerate(repeated.repeats):
        plan = SplitPlan.from_folds([draw.nuisance.folds])
        single = _replay_fit(split_plan=plan, **settings)
        e = _replay(repeated, index)["ate"]
        counts.append(e.leverage.label_count)
        assert e.ci == pytest.approx(single["ate"].ci, abs=1e-10, rel=1e-10)
        assert e.leverage.label_count == pytest.approx(single["ate"].leverage.label_count)
    assert len(set(counts)) == 3


def test_retarget_linearizes_a_replicate_refit() -> None:
    from tests.unit._capability_sweep_support import fit_replicate_brr, fit_replicate_brr_refit

    refit = fit_replicate_brr_refit()
    e = _replay(refit)["ate"]
    linear = fit_replicate_brr()["ate"]
    assert e.psi == refit["ate"].psi
    assert e.leverage is not None and not e.leverage.scales_variance
    assert e.variance == linear.variance
    assert e.ci == pytest.approx(linear.ci)
    assert e.ci == pytest.approx((1.403178, 1.894568), abs=1e-6)
    assert refit["ate"].ci == pytest.approx((1.398062, 1.899684), abs=1e-6)


@pytest.mark.parametrize("kind", ["constant_arm_cell", "iptw", "ctmle_oat"])
def test_retarget_keeps_withheld_inference(kind: str) -> None:
    from cleverly.exceptions import CapabilityError
    from tests.unit._capability_sweep_support import KINDS

    fit = KINDS[kind].fit()
    out = _replay(fit)
    assert not fit["ate"].supplies_inference
    for name, e in out.items():
        expected = fit[name]
        assert e.inference == expected.inference
        assert e.psi == pytest.approx(expected.psi)
        if expected.supplies_inference:
            _same_report(e, expected)
        else:
            with pytest.raises(CapabilityError):
                _ = e.ci


def test_retarget_finishes_once_and_sweeps_finish_after_combining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cleverly.sensitivity._derived import _derived_risk_ratio

    fit = _replay_fit(n=600, treated=0.4, clusters=100, repeats=3, n_folds=5)
    sizes = []
    records = []
    leverage = TMLE._leveraged
    record = TMLE_MODULE.record_fit

    def count(
        self: Any, estimates: Any, data: Any, config: Any, nuisances: Any, *args: Any, **kwargs: Any
    ) -> Any:
        sizes.append(len(nuisances))
        return leverage(self, estimates, data, config, nuisances, *args, **kwargs)

    def observe(*args: Any, **kwargs: Any) -> Any:
        records.append(kwargs["estimates"]["ate"].leverage)
        return record(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(TMLE_MODULE, "record_fit", observe)
        m.setattr(TMLE, "_leveraged", count)
        raw, _ = fit.estimator._retarget_draw(fit.data, fit.nuisance, estimands=("ate",))
        assert raw["ate"].leverage is None and not sizes
        report = _replay(fit)["ate"]
        assert sizes == [1] and report.leverage is not None
        assert records == [None, report.leverage]
    monkeypatch.setattr(TMLE, "_leveraged", count)
    fit.diagnostics.truncation_curve(bounds=[0.01, 0.2])
    assert sizes == [1, 3, 3]
    ratio = _derived_risk_ratio(fit, "ate")
    assert ratio.leverage is not None
    assert sizes == [1, 3, 3, 3]
