"""The shared joint-coverage row builder and its verdict rule."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from scipy.stats import t as student_t

from cleverly.inference import simultaneous_bands
from cleverly.inference.influence import make_estimate
from tests.studies.evidence import simultaneous
from tests.studies.evidence.property_verdicts import simultaneous_coverage_verdicts
from tests.studies.evidence.registry import Margins
from tests.studies.evidence.simultaneous import (
    REFUSED_MARGIN,
    _normal_equivalent,
    inference_scale,
    joint_coverage_rows,
    refused_critical_value,
    skipped_band_members,
)

N = 400
POINTWISE = float(norm.ppf(0.975))


class _Result:
    def __init__(self, estimates: dict[str, object], bands: object) -> None:
        self._estimates = estimates
        self.simultaneous = bands

    def __getitem__(self, name: str) -> object:
        return self._estimates[name]


def _fit(truth_shift: float) -> tuple[_Result, dict[str, float], float]:
    rng = np.random.default_rng(20261002)
    curves = rng.standard_normal((N, 2)) @ np.array([[1.0, 0.3], [0.0, 1.0]])
    curves -= curves.mean(axis=0)
    estimates = {
        "ate": make_estimate("ate", 0.1, curves[:, 0], n=N, rule_widened=False),
        "rr": make_estimate(
            "rr", 1.0, curves[:, 1] * 8.0, n=N, scale="ratio", log_psi=0.0, rule_widened=False
        ),
    }
    bands = simultaneous_bands(estimates, random_state=0)
    critical = float(bands.critical_value)
    truth = {
        "ate": 0.1 + truth_shift * critical * estimates["ate"].std_error,
        "rr": math.exp(truth_shift * critical * estimates["rr"].std_error),
    }
    return _Result(estimates, bands), truth, critical


def _rows(result: _Result, truth: dict[str, float]) -> list[dict[str, object]]:
    return joint_coverage_rows(
        result,
        truth,
        ("ate", "rr"),
        label="pair",
        replicate=3,
        n=N,
        requested=10,
        pointwise_critical=POINTWISE,
    )


def test_a_truth_between_the_two_critical_values_is_covered_by_the_band_alone() -> None:
    result, truth, critical = _fit(0.95)
    assert critical > POINTWISE
    band, control = _rows(result, truth)
    assert band["cell"] == "pair__simultaneous_band" and band["role"] == "positive"
    assert control["cell"] == "pair__pointwise_joint_control" and control["role"] == "control"
    assert (band["covered"], band["rejected"]) == (1, 0)
    assert (control["covered"], control["rejected"]) == (0, 1)
    assert band["std_error"] == critical and control["std_error"] == POINTWISE
    assert band["truth"] == control["truth"] == 0.0
    assert band["estimate"] == pytest.approx(0.95 * critical)


def test_a_ratio_is_read_on_the_log_scale_its_band_is_built_on() -> None:
    """The scale witness: the ratio truth is inside the exponentiated band.

    The same truth is outside ``psi +- c * se`` on the natural scale.  A builder that read the
    ratio there would call this replication uncovered and report a larger statistic.
    """
    result, truth, critical = _fit(0.95)
    ratio = result["rr"]
    natural_upper = ratio.psi + critical * ratio.std_error
    assert truth["rr"] > natural_upper
    low, high = result.simultaneous.bands["rr"]
    assert low <= truth["rr"] <= high
    target, point = inference_scale(ratio, truth["rr"])
    assert (target, point) == (pytest.approx(math.log(truth["rr"])), 0.0)
    band, _ = _rows(result, truth)
    assert band["covered"] == 1


def test_a_truth_outside_the_band_is_covered_by_neither() -> None:
    result, truth, _ = _fit(1.05)
    band, control = _rows(result, truth)
    assert (band["covered"], control["covered"]) == (0, 0)


def test_a_band_over_another_family_is_refused() -> None:
    result, truth, _ = _fit(0.5)
    with pytest.raises(AssertionError, match="band covers"):
        joint_coverage_rows(
            result,
            truth,
            ("ate",),
            label="pair",
            replicate=0,
            n=N,
            requested=1,
            pointwise_critical=POINTWISE,
        )
    result.simultaneous = None
    with pytest.raises(AssertionError, match="no simultaneous band"):
        _rows(result, truth)


@pytest.mark.parametrize(
    ("role", "low", "high", "passed"),
    [
        ("positive", 0.93, 0.96, True),
        ("positive", 0.92, 0.98, True),
        ("control", 0.90, 0.95, False),
        ("positive", 0.91, 0.94, False),
        ("positive", 0.96, 0.985, False),
        ("control", 0.80, 0.949, True),
        ("control", 0.90, 0.951, False),
    ],
)
def test_the_joint_verdict_reads_each_role_against_its_own_rule(
    role: str, low: float, high: float, passed: bool
) -> None:
    summary = pd.DataFrame(
        {
            "property": ["simultaneous_coverage"],
            "role": [role],
            "coverage_ci_lower": [low],
            "coverage_ci_upper": [high],
            "passed": [None],
        }
    )
    simultaneous_coverage_verdicts(summary, margins=Margins())
    assert bool(summary.loc[0, "passed"]) is passed


@pytest.mark.parametrize(
    ("band", "pointwise", "calibrated"),
    [
        ((0.92389435, 0.93734089), (0.92389435, 0.93734089), True),
        ((0.923, 0.932), (0.934, 0.944), True),
        ((0.71098950, 0.73462163), (0.92389435, 0.93734089), False),
    ],
)
def test_joint_coverage_rules_do_not_require_a_gain(
    band: tuple[float, float], pointwise: tuple[float, float], calibrated: bool
) -> None:
    """Equal, reversed and swapped survival intervals exercise the two marginal rules."""
    summary = pd.DataFrame(
        {
            "property": "simultaneous_coverage",
            "role": ["positive", "control"],
            "coverage_ci_lower": [band[0], pointwise[0]],
            "coverage_ci_upper": [band[1], pointwise[1]],
            "passed": [None, None],
        }
    )
    simultaneous_coverage_verdicts(summary, margins=Margins())
    assert summary["passed"].tolist() == [calibrated, True]


def test_the_cross_fitted_competing_study_fits_no_band() -> None:
    """The shared generator adds joint cells for the ordinary competing study alone.

    The cross-fitted study passes ``joint_cells=False``, so its fit function is still called
    with the frame and the configuration only, and it declares no joint cell.
    """
    from tests.studies import canonical_ltmle_competing, ltmle_competing_properties

    assert "simultaneous_coverage" not in canonical_ltmle_competing.property_cells(crossfit=True)
    assert "simultaneous_coverage" in canonical_ltmle_competing.property_cells(crossfit=False)
    calls: list[dict[str, object]] = []

    def spy(frame: pd.DataFrame, configuration: str, **options: object) -> object:
        calls.append(options)
        return ltmle_competing_properties.fit(frame, configuration, n_folds=5)

    payload = ("interval_calibration", "correctly_specified", 0, 4_000, 1, 7, "both_correct")
    rows = ltmle_competing_properties._fit_replication(
        payload, study=ltmle_competing_properties.STUDY, fit_fn=spy
    )
    assert calls == [{}]
    assert {row["property"] for row in rows} == {"interval_calibration"}


def test_the_multi_arm_cells_keep_their_integer_roots() -> None:
    """The joint pair is appended on its own stream; the sampled cells are unchanged."""
    from tests.studies import multi_arm_tmle_properties

    sampled = multi_arm_tmle_properties.cells()
    declared = multi_arm_tmle_properties.declared_cells()

    def key(cell: object) -> tuple[object, ...]:
        return tuple(
            getattr(cell, name)
            for name in ("property", "cell", "n", "replicates", "seed", "role", "estimand")
        )

    assert [key(cell) for cell in declared[: len(sampled)]] == [key(cell) for cell in sampled]
    joint = declared[len(sampled) :]
    assert [cell.cell for cell in joint] == [
        "arms__simultaneous_band",
        "arms__pointwise_joint_control",
    ]
    assert {cell.seed for cell in joint}.isdisjoint({cell.seed for cell in sampled})
    batches = multi_arm_tmle_properties.sampling_batches()
    assert [key(cell) for cell in batches[0].cells] == [key(cell) for cell in sampled]


def _constant_arm_fit() -> tuple[Any, Mapping[str, float]]:
    """The calibration fit of ``stratified-incremental-msm`` property replicate 398.

    In its sample the treated arm of stratum ``V=2`` has a single observed outcome value, so
    the package marks four ``V=2`` estimates ``constant_arm_cell_plugin`` and builds no band.
    """
    from tests.studies import stratified_incremental_msm_properties as study

    frame = study.law.sample(2000, study._seed("interval_calibration", "ipsi", 398))
    result = study.fit_cleverly(
        frame,
        outcome_learner=study.logistic(),
        treatment_learner=study.logistic(),
        simultaneous=True,
    )
    return result, study.law.truths()


def test_a_band_skipped_over_a_constant_arm_cell_is_a_miss() -> None:
    """The witness: the package skips the band, and the row counts the family as not covered.

    Before this rule the row builder raised, which stopped the whole property phase.
    """
    result, truth = _constant_arm_fit()
    assert result.simultaneous is None
    constant = skipped_band_members(result, dict(result.estimates))
    assert constant and all(name.endswith("[V=2]") for name in constant)
    band, control = joint_coverage_rows(
        result,
        truth,
        tuple(result.estimates),
        label="ipsi_strata",
        replicate=398,
        n=2000,
        requested=2000,
        pointwise_critical=POINTWISE,
    )
    assert (band["covered"], band["rejected"]) == (0, 1)
    assert band["estimate"] == pytest.approx(band["std_error"] + REFUSED_MARGIN)
    assert band["std_error"] == pytest.approx(
        refused_critical_value(result, dict(result.estimates))
    )
    assert (control["covered"], control["rejected"]) == (0, 1)


def test_a_band_built_over_a_constant_arm_cell_is_refused() -> None:
    """The mutation control: a fit that builds the band anyway does not pass silently."""
    result, truth = _constant_arm_fit()
    banded = {
        name: estimate for name, estimate in result.estimates.items() if estimate.supplies_inference
    }
    forged: Any = _Result(dict(result.estimates), simultaneous_bands(banded, random_state=0))
    forged.estimates = dict(result.estimates)
    with pytest.raises(AssertionError, match="constant arm cells"):
        joint_coverage_rows(
            forged,
            truth,
            tuple(result.estimates),
            label="ipsi_strata",
            replicate=398,
            n=2000,
            requested=2000,
            pointwise_critical=POINTWISE,
        )


class _TReference:
    """An estimate stub whose symmetric interval reads a t at ``df`` (``None``: the normal)."""

    def __init__(self, df: float | None) -> None:
        self.df = df

    def _test_df(self) -> float | None:
        return self.df

    def _curve_df(self) -> float | None:
        return self.df


@pytest.mark.parametrize("scale", ["identity", "log", "range_logit"])
def test_a_t_reference_statistic_is_read_on_the_normal_scale(scale: str) -> None:
    """X151 F5 witness: under a t reference (an arm leverage df cap) a pointwise interval holds
    the truth for a statistic between ``z`` and ``t_df``.  Read raw, that statistic lands outside
    the control's ``z`` while ``covered`` is true; mapped through its own t tail it lands inside,
    and ``t_df`` itself maps to ``z``."""
    df = 39.0
    critical = float(student_t.ppf(0.975, df))
    between = 0.5 * (POINTWISE + critical)
    assert between > POINTWISE
    assert _normal_equivalent(_TReference(df), between, scale) < POINTWISE
    assert math.isclose(
        _normal_equivalent(_TReference(df), critical, scale), POINTWISE, rel_tol=1e-9
    )
    assert _normal_equivalent(_TReference(df), critical + 0.01, scale) > POINTWISE


@pytest.mark.parametrize(
    "estimate,scale",
    [(_TReference(None), "identity"), (_TReference(10.0), "mover"), (_TReference(10.0), "skew_t")],
)
def test_a_normal_or_inverted_statistic_passes_unchanged(estimate: _TReference, scale: str) -> None:
    assert _normal_equivalent(estimate, 2.1, scale) == 2.1


@pytest.mark.parametrize("remaining", [0, 1, 2])
def test_constant_nodes_cost_only_the_band(remaining: int, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(19)
    family = {
        str(i): make_estimate(str(i), 0.1, rng.normal(size=N), n=N, rule_widened=False)
        for i in range(4)
    }
    truth = {key: value.psi + value.std_error for key, value in family.items()}
    options = {
        "random_state": 13,
        "n_replicates": 1000,
        "kind": "rademacher",
        "band_scale": "identity",
    }
    full = simultaneous_bands(family, **options)
    result: Any = _Result(family, full)
    result.estimator = SimpleNamespace(
        random_state=13, n_multiplier=1000, multiplier_kind="rademacher"
    )

    def read() -> list[dict[str, Any]]:
        return joint_coverage_rows(
            result,
            truth,
            tuple(family),
            label="nodes",
            replicate=1,
            n=N,
            requested=10,
            pointwise_critical=POINTWISE,
        )

    original, control = read()
    assert original["covered"] == control["covered"] == 1
    kept = dict(list(family.items())[:remaining])
    for key in family.keys() - kept.keys():
        family[key] = replace(family[key], inference="constant_node_plugin")
    result.simultaneous = simultaneous_bands(kept, **options) if remaining >= 2 else None
    observations: list[dict[str, Any]] = []
    monkeypatch.setattr(simultaneous, "BAND_OBSERVER", observations)
    band, point = read()
    assert point == control
    assert band["covered"] == 0 and band["rejected"] == 1
    assert band["std_error"] == full.critical_value
    assert band["estimate"] == full.critical_value + REFUSED_MARGIN
    assert observations[0]["incomplete"]
    assert observations[0]["subset_covered"] is (True if remaining >= 2 else None)
    if remaining >= 2:
        result.simultaneous = None
        with pytest.raises(AssertionError, match="no simultaneous band"):
            read()
    if remaining == 0:
        family["3"] = replace(family["3"], psi=math.nan)
        with pytest.raises(AssertionError, match="non-finite"):
            read()
    if remaining == 1:
        family["3"] = replace(family["3"], inference="out_of_range_plugin")
        with pytest.raises(AssertionError, match="no simultaneous band"):
            read()
    if remaining == 2:
        family["3"] = replace(family["3"], inference="influence_curve")
        result.simultaneous = simultaneous_bands(kept, **options)
        with pytest.raises(AssertionError, match="band covers"):
            read()
