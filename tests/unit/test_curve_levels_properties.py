"""Deterministic, fit-free checks for the Wave A property factory."""

from dataclasses import replace
from math import sqrt

import numpy as np
import pandas as pd
import pytest

from cleverly.validation._failures import recordable
from tests.studies import curve_levels as curves
from tests.studies import curve_levels_properties as properties
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence import replication
from tests.unit.test_curve_levels_design import _report

DESIGN = curves.WAVE_A[4]


@pytest.mark.parametrize("design", curves.WAVE_A, ids=lambda d: d.slug)
def test_every_target_has_the_full_instrument(design: curves.Design) -> None:
    module = properties.CurveProperties(design, replicates=713)
    cells = module.declared_cells()
    assert len(cells) == 6 * len(design.levels)
    assert module.FAILURE_BOUND == 0.01
    assert module.STUDY.margins.bootstrap_replicates == 10000
    assert properties.EFFICIENCY_RATIO_BAND == (0.90, 1.10)
    assert {f for rule in module.PROPERTY_RULES for f in rule.families} == {
        "curve_level_primary_bias",
        "interval_calibration",
        "curve_level_displaced_interval",
    }
    for level in design.levels:
        label = f"{level.plan}_t{level.visit}"
        assert module.EFFICIENCY_SD[label] == level.efficiency_sd
        target = [c for c in cells if c.estimand == level.name]
        assert all(c.n == design.n and c.dgp.truth()[c.estimand] == level.truth for c in target)
        assert {(c.cell, c.role, c.replicates, c.seed) for c in target} == {
            (f"{label}__{suffix}", role, count, curves.sample_seed(design, stage, 0))
            for suffix, role, count, stage in (
                ("primary", "positive", 1600, "primary"),
                ("bias_control", "control", 1600, "primary"),
                ("correctly_specified", "positive", 713, "interval_calibration"),
                ("shrunken_se_control", "control", 713, "interval_calibration"),
                ("noise_control", "control", 713, "interval_calibration"),
                ("displaced_control", "control", 713, "interval_calibration"),
            )
        }


def _vector(i: int) -> tuple[curves.Observation, ...]:
    return tuple(
        curves.Observation(v, v.truth + (i - 2) * 0.005, 0.01, v.truth - 0.014, v.truth + 0.023)
        for v in DESIGN.levels
    )


def _primary() -> replication.PhaseResult:
    rows = pd.DataFrame(
        [
            {
                "scenario": DESIGN.scenario,
                "implementation": "cleverly",
                "replicate": i,
                "estimand": o.level.name,
                "truth": o.level.truth,
                "estimate": o.estimate,
                "n": DESIGN.n,
                "std_error": o.std_error,
                "ci_lower": o.lower,
                "ci_upper": o.upper,
                "covered": 1,
            }
            for i in (0, 1, 3, 4)
            for o in _vector(i)
        ]
    )
    failures = pd.DataFrame(
        [
            {
                "scenario": DESIGN.scenario,
                "implementation": "cleverly",
                "replicates": "2",
                "scenarios": DESIGN.scenario,
                "group_id": "primary",
                "class": "invalid_result",
                "stage": "row check",
                "call": "isolated",
                "message": "lost",
                "seed": str(curves.sample_seed(DESIGN, "primary", 2)),
            }
        ]
    )
    return replication.PhaseResult(rows, failures=failures)


def _calibration_reports(module: properties.CurveProperties) -> pd.DataFrame:
    """Pass synthetic reports through real extraction, with one bad middle SE."""
    kept = []
    lost = []
    for i in range(module.replicates):
        report = _report(DESIGN)
        for obs in _vector(i):
            estimate = report[obs.level.name]
            estimate.psi = obs.estimate
            estimate.std_error = obs.std_error
            estimate.ci = (obs.lower, obs.upper)
        if i == 1:
            report[DESIGN.levels[1].name].std_error = 0
        try:
            vector = curves.extract(DESIGN, report)
        except curves.InvalidInterval as error:
            assert recordable(error)
            invalid = pd.DataFrame(module._calibration_rows(i, report))
            assert properties._row_error(invalid) == str(error)
            assert set(invalid.cell) == {
                f"{v.plan}_t{v.visit}__correctly_specified" for v in DESIGN.levels
            }
            lost.append(i)
        else:
            valid = module._calibration_rows(i, report)
            assert valid == module._positive(i, vector, properties.CALIBRATION)
            assert properties._row_error(pd.DataFrame(valid)) is None
            kept.extend(valid)
    assert lost == [1]
    return pd.DataFrame(kept)


def test_paired_primary_and_calibration_ledgers_reject_corruption() -> None:
    # Construct both arms entirely in memory. No worker, generator, estimator or
    # checkpoint dispatch belongs in this test, even under a process-based backend.
    module = properties.CurveProperties(DESIGN, replicates=6)
    module.STUDY = replace(module.STUDY, replicates=5)
    primary = _primary()
    bias_rows = module._primary_rows(primary)
    calibration = _calibration_reports(module)
    records = pd.DataFrame(
        [
            {
                "group_id": family,
                "scenarios": ";".join(module._names(family)),
                "replicates": lost,
                "class": "invalid_result",
                "stage": "row check",
                "seed": str(
                    curves.sample_seed(
                        DESIGN,
                        "primary" if family == properties.BIAS else "interval_calibration",
                        int(lost),
                    )
                ),
            }
            for family, lost in ((properties.BIAS, "2"), (properties.CALIBRATION, "1"))
        ]
    )
    rows = pf.stamp(
        pd.concat(
            [calibration, bias_rows, module._derived(calibration, bias_rows)], ignore_index=True
        ),
        records,
    )
    assert len(rows) == (4 * 2 + 5 * 4) * 3
    assert (rows.failed_replicates == 1).all()
    for level in DESIGN.levels:
        label = f"{level.plan}_t{level.visit}"

        def arm(suffix: str, label: str = label) -> pd.DataFrame:
            return rows.loc[rows.cell == f"{label}__{suffix}"].set_index("replicate")

        bias = arm("primary")
        calibrated = arm("correctly_specified")
        assert list(bias.index) == [0, 1, 3, 4]
        assert list(calibrated.index) == [0, 2, 3, 4, 5]
        for suffix in ("shrunken_se_control", "noise_control", "displaced_control"):
            assert arm(suffix).index.equals(calibrated.index)
        np.testing.assert_allclose(
            arm("bias_control").estimate - bias.estimate, level.efficiency_sd / sqrt(DESIGN.n)
        )
        np.testing.assert_allclose(arm("shrunken_se_control").std_error, 0.007)
        np.testing.assert_allclose(
            arm("displaced_control").shifted_lower,
            level.truth - 0.014 + 2 * level.efficiency_sd / sqrt(DESIGN.n),
        )
        assert not np.allclose(arm("noise_control").estimate, calibrated.estimate)
    module.validate_artifact(rows.iloc[::-1], primary, records)
    wrong = records.copy()
    wrong.loc[0, ["class", "stage"]] = ["fitting_failure", "cleverly fit"]
    with pytest.raises(ValueError, match="diagnosis"):
        module.validate_artifact(rows, primary, wrong)
    for index in records.index:
        changed = records.copy()
        changed.at[index, "stage"] = "cleverly fit"
        with pytest.raises(ValueError, match="class or stage"):
            module.validate_artifact(rows, primary, changed)
        for seed in (None, "0", int(records.at[index, "seed"])):
            changed = records.astype({"seed": object})
            changed.at[index, "seed"] = seed
            with pytest.raises(ValueError, match="property failure seed"):
                module.validate_artifact(rows, primary, changed)
        # Preserve every expanded cell and count while splitting the lost fit.
        first, rest = records.at[index, "scenarios"].split(";", 1)
        changed = pd.concat(
            [
                records.drop(index),
                records.loc[[index]].assign(scenarios=first),
                records.loc[[index]].assign(scenarios=rest, group_id="split"),
            ],
            ignore_index=True,
        )
        with pytest.raises(ValueError, match="full arm-risk vector"):
            module.validate_artifact(rows, primary, changed)
    with pytest.raises(ValueError, match="incomplete arm-risk failure ledger"):
        module.validate_artifact(rows, primary, records.drop(columns="seed"))
    for suffix in ("primary", "bias_control", "noise_control", "shrunken_se_control"):
        changed = rows.copy()
        changed.loc[changed.cell.str.endswith(f"__{suffix}"), "estimate"] += 0.001
        with pytest.raises(ValueError):
            module.validate_artifact(changed, primary, records)
    with pytest.raises(ValueError):
        module.validate_artifact(rows.iloc[1:], primary, records)
    with pytest.raises(ValueError):
        module.validate_artifact(rows, replace(primary, rows=primary.rows.iloc[1:]), records)
    with pytest.raises(ValueError):
        module.validate_artifact(rows, replace(primary, failures=None), records)


def test_primary_diagnosis_and_fatal_structural_mismatch() -> None:
    module = properties.CurveProperties(DESIGN, replicates=6)
    failures = _primary().failures
    assert failures is not None
    item = failures.to_dict("records")[0]
    invalid = module._primary_loss(item)
    assert properties._row_error(invalid) == "lost"
    assert set(invalid.cell) == {f"{v.plan}_t{v.visit}__primary" for v in DESIGN.levels}
    with pytest.raises(replication._Recorded, match="fitting_failure: lost"):
        module._primary_loss({**item, "class": "fitting_failure", "stage": "cleverly fit"})
    report = _report(DESIGN)
    report[DESIGN.levels[1].name].std_error = 0
    report[DESIGN.levels[-1].name].alpha = 0.10
    with pytest.raises(ValueError, match="unexpected target or inference"):
        module._calibration_rows(1, report)
