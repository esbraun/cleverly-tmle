"""Provisional X335 sizing checks and deliberate faults on synthetic attempts."""

from contextlib import ExitStack
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import norm

from cleverly.inference.fold_covariance import FoldTransfer
from tests.diagnostics.x335_fold_covariance.run import pass_chance
from tests.studies import _learned_regimen_fold_covariance_law as law
from tests.studies import learned_regimen_fold_covariance as study
from tests.studies import learned_regimen_fold_covariance_properties as props
from tests.studies import learned_rule_fold_covariance as rule
from tests.studies.evidence.inference import se_ratio_for_coverage
from tests.studies.evidence.registry import pending
from tests.studies.learned_rule_fold_covariance_pilot import chance_to_pass

PILOT = pd.read_csv(
    Path(study.__file__).with_name("learned_regimen_fold_covariance_pilot.csv")
).set_index("cell", verify_integrity=True)


def test_declaration() -> None:
    assert study.STUDY in pending()
    assert study.STUDY.properties() is props
    assert PILOT.study.to_dict() == {name: cell.provisional for name, cell in study.CELLS.items()}
    assert study.STUDY.replicates == PILOT.loc["primary", "study"]
    assert set(props.FAMILY) == set(PILOT.index)
    assert sorted(props.shard_checkpoints(None, 3)) == sorted(
        key for i in (1, 2) for key in props.shard_checkpoints((i, 2), 3)
    )


def test_chance_to_pass_together() -> None:
    misses = 0.0
    for name in study.GATED:
        row = PILOT.loc[name]
        misses += 1 - pass_chance(
            name, row.coverage, row.ratio, row.relative, int(row.sizing), int(row.study)
        )
    assert misses <= 0.10


@pytest.mark.parametrize("name", ["N1", "N2"])
def test_control_power(name: str) -> None:
    # The plan gives only squared-transfer coverage. Its constant-SE
    # normal equivalent is a provisional sensitivity calculation.
    row = PILOT.loc[name]
    squared = name == "N2"
    ratio = row.ratio
    if squared and pd.isna(ratio):
        ratio = se_ratio_for_coverage(row.coverage, alpha=study.STUDY.margins.alpha)
    pilot = pd.Series(
        {
            "property": rule.NECESSITY,
            "cell": rule.SQUARED_TRANSFERS if squared else rule.CURVE_ALONE,
            "covered": round(row.coverage * row.sizing),
            "draws": row.sizing,
            "se_ratio": ratio,
            "log_ratio_sd": row.relative,
        }
    )
    power = chance_to_pass(pilot, int(row.study))
    boundary = pilot.copy()
    if squared:
        boundary["se_ratio"] = study.STUDY.margins.calibration_se_ratio[1]
    else:
        boundary["covered"] = round(study.STUDY.margins.calibration_coverage[0] * row.sizing)
    assert chance_to_pass(boundary, int(row.study)) < power <= 1


def test_o1_truth_by_normal_quadrature() -> None:
    x, w = np.polynomial.legendre.leggauss(40)
    z, v = np.polynomial.hermite.hermgauss(40)
    expected = 0.0
    for b in (0, 1):
        l2 = 0.5 * x[:, None] + 0.2 * b + np.sqrt(2) * z
        q = expit(-0.2 + 0.6 * x[:, None] - 0.2 * b + 0.3 * l2)
        expected += 10 * (w @ q @ v) / (4 * np.sqrt(np.pi))
    with ExitStack() as stack:
        two = law.configure("O1", stack)
        assert 10 * two.static_values.__wrapped__()[0.0, 0.0] == pytest.approx(expected, abs=1e-4)


def test_u6_truth_by_enumeration() -> None:
    x, w = np.polynomial.legendre.leggauss(40)
    expected = 0.0
    for b, l, m in product((0, 1), repeat=3):
        p = expit((2 * l - 1) * (0.4 * x + 0.3 * b))
        q = expit((2 * m - 1) * (-0.2 + 0.5 * x + 0.6 * l))
        expected += w @ (p * q * expit(-0.3 - 0.3 * x - 0.2 * b + 0.3 * l + 0.3 * m)) / 4
    with ExitStack() as stack:
        three = law.configure("U6", stack)
        assert three.rule_value(three.static_rules((1, 1, 1))).value == pytest.approx(
            expected, abs=1e-6
        )


def _attempts(fault: str | None) -> pd.DataFrame:
    # Asymmetric transfers distinguish the product from the sum of squares.
    transfers = np.array([[0.0, 1.0], [0.25, 0.0]])
    folds = FoldTransfer((transfers,), (np.array([0, 1]),), influence_variance=0.5)
    added = {
        "none": 0.0,
        "half": folds.added / 2,
        "double": 2 * folds.added,
        "squares": np.sum(transfers**2),
    }.get(fault or "", folds.added)
    se = np.sqrt(folds.influence_variance + added)
    n = 2000
    error = norm.ppf((np.arange(n) + 0.5) / n)
    covered = np.abs(error) <= norm.ppf(0.975) * se
    rows = pd.DataFrame(
        {
            "property": props.FAMILY["R1"],
            "cell": "R1",
            "role": "positive",
            "n": study.CELLS["R1"].n,
            "replicate": np.arange(n),
            "requested_replicates": n,
            "failed_replicates": 0,
            "shown": True,
            "status": "influence_curve",
            "cause": "",
            "fallback": False,
            "corrected": True,
            "plugin": covered,
            "covered": covered,
            "estimate": error,
            "truth": 0.0,
            "std_error": se,
        }
    )
    affected = rows.index % 100 < 3
    if fault == "withheld":
        rows.loc[affected, ["shown", "status", "cause"]] = [False, "withheld", "bound"]
    if fault == "fallback":
        rows.loc[affected, ["fallback", "corrected"]] = [True, False]
    return rows


@pytest.mark.parametrize(
    ("fault", "leg"),
    [
        ("none", "SE ratio"),
        ("half", "SE ratio"),
        ("double", "SE ratio"),
        ("squares", "SE ratio"),
        ("withheld", "without interval"),
        ("fallback", "pair fallback"),
    ],
)
def test_r1_mutation(fault: str | None, leg: str) -> None:
    clean = props.summarize_properties(_attempts(None)).iloc[0]
    assert clean.passed and clean.property_passed
    bad = props.summarize_properties(_attempts(fault)).iloc[0]
    assert bad.cell == "R1" and leg in bad.red
    assert not bad.passed and not bad.property_passed
    assert bad.after_diagnosis == "wait"


def test_refusal_is_an_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise law.DataError("empty arm")

    monkeypatch.setattr(law, "fit", refuse)
    keys = [key for key in props._payloads(cap=2) if key[0] == "R1"]
    rows = props._fit(keys, 1)
    summary = props.summarize_properties(rows).iloc[0]
    assert summary.attempts == summary.refused == 2
    assert "empty arm" in summary.causes
    assert not summary.passed
