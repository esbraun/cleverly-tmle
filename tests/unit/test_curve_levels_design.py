"""X316 Wave A inventory and owner routing, without drawing a sample or fitting a model."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from cleverly._support import Target
from tests.studies import curve_levels as study
from tests.studies import point_survival_curve_properties as hazard
from tests.studies import point_survival_properties as mean

# Independent transcription of the appendix. Each tuple gives the scored plans and the
# full visit range. G17 scores only arm1 even though its owner fits all three arms.
_BINARY = {"arm0": "0", "arm1": "1"}
_THREE = {"arm0": "0", "arm1": "1", "arm2": "2"}
_POLICY = {"arm0": "0", "rule": "rule", "policy": "stochastic"}
_EXPECTED = {
    ("G15", 2000): (_BINARY, 5),
    ("G31.weighted", 2000): (_BINARY, 5),
    ("G31.weighted_per_horizon", 2000): (_BINARY, 5),
    ("G14.three_arm", 2000): (_THREE, 3),
    ("G17.three_arm", 2000): ({"arm1": "1"}, 3),
    ("G31.three_arm", 2000): (_POLICY, 3),
    ("G14.three_arm", 16000): (_THREE, 3),
    ("G17.three_arm", 16000): ({"arm1": "1"}, 3),
}

# Law, draw label, fit label, split and algorithm.
_ROUTES = {
    "G15": ("survival", "weighted_t5", "weighted_t5", 1, "iterative"),
    "G31.weighted": ("survival", "weighted_t5", "weighted_t5", 1, "one_step"),
    "G31.weighted_per_horizon": (
        "survival",
        "weighted_t5_per_horizon",
        "weighted_t5_per_horizon",
        1,
        "iterative",
    ),
    "G14.three_arm": ("three_arm", "three_arm_t3", "three_arm_t3", 1, "iterative"),
    "G17.three_arm": ("three_arm", "three_arm_t3", "three_arm_t3", 5, "iterative"),
    "G31.three_arm": ("three_arm_s3", "three_arm", "rule_t3", 1, "one_step"),
}


def test_exact_inventory() -> None:
    assert len({d.slug for d in study.WAVE_A}) == len(study.WAVE_A) == len(_EXPECTED)
    assert {(d.row, d.n) for d in study.WAVE_A} == set(_EXPECTED)
    for d in study.WAVE_A:
        plans, last = _EXPECTED[d.row, d.n]
        assert len(d.levels) == len(plans) * last
        assert {(v.name, v.plan, v.descriptor, v.visit, v.cause, v.kind) for v in d.levels} == {
            (f"risk_regimen[{plan} @ t={t}]", plan, code, t, 0, "wald")
            for plan, code in plans.items()
            for t in range(1, last + 1)
        }


@pytest.mark.parametrize("design", study.WAVE_A, ids=lambda d: d.slug)
def test_one_owner_fit_per_vector(design: study.Design) -> None:
    owner = hazard if design.row.startswith("G31.") else mean
    law, draw, fit, folds, targeting = _ROUTES[design.row]
    assert (design.law, design.targeting) == (law, targeting)
    assert design.owner == ("hazard" if owner is hazard else "iterated_mean")
    with patch.object(owner, "draw") as sampler, patch.object(owner, "fit_label") as fitter:
        frame = study.draw_from_seed(design, design.n, 32)
        result = study.fit(design, frame)
        sampler.assert_called_once_with(draw, design.n, 32)
        fitter.assert_called_once_with(
            fit,
            sampler.return_value,
            configuration="both_correct",
            simultaneous=False,
            n_folds=folds,
        )
        assert result is fitter.return_value


def test_stream_partition() -> None:
    stages: tuple[study.Stage, ...] = ("primary", "pilot", "interval_calibration", "diagnostic")
    assert set(stages) == set(study._OFFSETS)
    roots = [study.stage_root(d, s) for d in study.WAVE_A for s in stages]
    assert 3160503 not in roots
    assert len(set(roots)) == len(roots) and min(roots) > 0
    seeds = set()
    for d in study.WAVE_A:
        expected = [d.seed + i for i in range(4)]
        if (d.row, d.n) == ("G17.three_arm", 2000):
            expected[2] = 3160511
        assert [study.stage_root(d, s) for s in stages] == expected
        for i in (*range(6), 4799):
            words = np.random.SeedSequence(expected[2], spawn_key=(0, i)).generate_state(4)
            assert study.sample_seed(d, "interval_calibration", i) == sum(
                int(word) << (32 * j) for j, word in enumerate(words)
            )
        for i in (0, 1, 399, 1599, 4799):
            primary = np.random.SeedSequence(d.seed, spawn_key=(0, i))
            assert study.sample_seed(d, "primary", i) == int(primary.generate_state(1)[0])
            for stage in stages:
                seed = study.sample_seed(d, stage, i)
                assert seed and seed not in seeds
                seeds.add(seed)
        for invalid in (-1, 2**32):
            with pytest.raises(ValueError, match="replicate"):
                study.sample_seed(d, "pilot", invalid)


def _report(d: study.Design) -> Any:
    plans, last = _EXPECTED[d.row, d.n]
    law, _, _, folds, targeting = _ROUTES[d.row]
    if d.row == "G17.three_arm":
        plans = _THREE
    result = MagicMock(n=d.n)
    result.config = SimpleNamespace(
        estimator="tmle",
        outcome_kind="survival",
        survival_model="hazard" if d.row.startswith("G31.") else "iterated_mean",
        targeting=targeting,
        n_folds=folds,
        reference="arm0",
        horizons=tuple(range(1, last + 1)),
        g_bounds_spec="auto",
        random_state=0,
        support_key=SimpleNamespace(weighting="fixed" if law == "survival" else "none"),
    )
    targets = {
        f"risk_regimen[{p} @ t={t}]": Target("level", (code,), t)
        for p, code in plans.items()
        for t in range(1, last + 1)
    }
    result._targets.return_value = targets
    estimates = {
        name: SimpleNamespace(
            name=name,
            support=SimpleNamespace(row=d.row),
            inference="influence_curve",
            alpha=0.05,
            psi=i / 20,
            std_error=i / 100,
            ci=(i / 30, i / 12),
        )
        for i, name in enumerate(targets, 1)
    }
    result.__getitem__.side_effect = estimates.__getitem__
    return result


@pytest.mark.parametrize("design", study.WAVE_A, ids=lambda d: d.slug)
def test_release_preserves_names_pairing_and_actual_endpoints(design: study.Design) -> None:
    report = _report(design)
    vector = study.extract(design, report)
    assert tuple(obs.level for obs in vector) == design.levels
    for obs in vector:
        source = report[obs.level.name]
        assert (obs.estimate, obs.std_error, obs.lower, obs.upper) == (
            source.psi,
            source.std_error,
            *source.ci,
        )


@pytest.mark.parametrize("change", ["missing", "extra", "substituted"])
@pytest.mark.parametrize("design", study.WAVE_A, ids=lambda d: d.slug)
def test_full_fitted_plan_contract(design: study.Design, change: str) -> None:
    report = _report(design)
    targets = report._targets()
    # Includes the unscored arm0 and arm2 of G17, where checking only arm1 would pass.
    for key, original in targets.copy().items():
        if change == "missing":
            del targets[key]
        elif change == "extra":
            targets["alias"] = original
        else:
            targets[key] = Target(
                "level", ("0" if original.regimens != ("0",) else "1",), original.visit
            )
        with pytest.raises(ValueError, match="unexpected target set"):
            study.extract(design, report)
        targets.pop("alias", None)
        targets[key] = original


@pytest.mark.parametrize("visit", [1, 2, 3])
def test_missing_or_substituted_target_fails_whole_vector(visit: int) -> None:
    design = next(d for d in study.WAVE_A if d.row == "G31.three_arm")
    result = _report(design)
    name = f"risk_regimen[policy @ t={visit}]"
    targets = result._targets()
    targets.pop(name)
    with pytest.raises(ValueError, match="unexpected target"):
        study.extract(design, result)
    targets[name] = Target("level", ("rule",), visit)
    with pytest.raises(ValueError, match="unexpected target"):
        study.extract(design, result)


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("support", SimpleNamespace(row="G31.weighted")),
        ("inference", "withheld"),
        ("std_error", 0),
        ("psi", np.nan),
        ("ci", (0.5, 0.2)),
        ("ci", (0.2, np.inf)),
    ],
)
def test_wrong_owner_or_invalid_interval_blocks_extraction(attribute: str, value: Any) -> None:
    design = next(d for d in study.WAVE_A if d.row == "G15")
    report = _report(design)
    setattr(report["risk_regimen[arm0 @ t=4]"], attribute, value)
    error = ValueError if attribute in {"support", "inference"} else study.InvalidInterval
    with pytest.raises(error, match="arm0 @ t=4"):
        study.extract(design, report)
