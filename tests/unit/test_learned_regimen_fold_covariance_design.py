"""The sizes that the sizing pilot gives, and deliberate faults on synthetic attempts."""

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
from tests.diagnostics.x335_fold_covariance.run import CONTROLS, pass_chance
from tests.studies import _learned_regimen_fold_covariance_law as law
from tests.studies import learned_regimen_fold_covariance as study
from tests.studies import learned_regimen_fold_covariance_properties as props
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.registry import registered

PILOT = pd.read_csv(
    Path(study.__file__).with_name("learned_regimen_fold_covariance_pilot.csv")
).set_index("cell", verify_integrity=True)


def test_declaration() -> None:
    assert study.STUDY in registered()
    assert study.STUDY.properties() is props
    assert PILOT.study.to_dict() == {name: cell.draws for name, cell in study.CELLS.items()}
    assert study.STUDY.replicates == PILOT.loc["primary", "study"]
    assert set(props.FAMILY) == set(PILOT.index)
    assert sorted(props.shard_checkpoints(None, 3)) == sorted(
        key for i in (1, 2) for key in props.shard_checkpoints((i, 2), 3)
    )


def _chance(name: str, *, conservative: bool = True) -> float:
    # The primary has U1's law and is read from U1's pilot.
    row = PILOT.loc["U1" if name == "primary" else name]
    size = int(PILOT.loc[name, "study"])
    return pass_chance(
        name,
        row.coverage,
        row.ratio,
        row.relative,
        int(row.sizing),
        size,
        conservative=conservative,
    )


def _forecast(pilot: pd.DataFrame) -> set[tuple[str, str]]:
    """The gated legs that the pilot's readings miss, as ``(cell, leg)``."""
    gated = pilot.loc[[name for name in study.GATED if name != "U8"]]
    return {(name, "without interval") for name in pilot.index[pilot.missing > 0.02]} | {
        (name, "SE ratio") for name in gated.index[~gated.ratio.between(0.93, 1.07)]
    }


def test_only_the_declared_red_legs_are_forecast() -> None:
    """The pilot misses the 2% limit in R1 alone, and the ratio band in U10 alone."""
    declared = {(name, leg) for name, legs in study.EXPECTED_RED.items() for leg in legs}
    assert _forecast(PILOT) == declared
    # A second miss of a cell that is already red counts too.
    second = PILOT.copy()
    second.loc["U10", "missing"] = 0.03
    assert _forecast(second) == declared | {("U10", "without interval")}


@pytest.mark.parametrize("name", ["P1", "P2"])
def test_a_calibration_row_reads_green_nine_times_in_ten(name: str) -> None:
    assert _chance(name, conservative=False) >= 0.90


def test_no_undeclared_action_together() -> None:
    """The chance that any cell needs more than its declared reading is at most 0.10.

    The sum runs over the primary, the gated cells and the controls. A conservative P1 or P2 is a
    declared reading. The declared red legs of R1 and U10 are certain and do not count.
    """
    assert sum(1 - _chance(name) for name in ("primary", *study.GATED, *CONTROLS)) <= 0.10


@pytest.mark.parametrize(
    ("name", "coverage", "ratio"), [("N1", 0.9486, 0.8), ("N2", 0.95, 1.0115), ("primary", 0.88, 1)]
)
def test_a_design_without_its_effect_has_no_chance(
    name: str, coverage: float, ratio: float
) -> None:
    """A control that reads like U1, or a primary below its floor, clears no gate."""
    assert pass_chance(name, coverage, ratio, 0.7071, 8000, study.CELLS[name].draws) < 0.01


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


def test_a_broken_flag_stops_the_summary() -> None:
    """A missing hit of N1 would leave the sum and stay in the count, and turn the control green."""
    rows = _attempts(None).assign(cell="N1", property="controls", role="control")
    props.summarize_properties(rows)
    lost = rows.astype({"covered": float})
    lost.loc[0, "covered"] = np.nan
    with pytest.raises(ValueError, match="does not say whether it covers"):
        props.summarize_properties(lost)
    lost.loc[0, "shown"] = False
    assert props.summarize_properties(lost).iloc[0].withheld == 1
    for broken in (rows.shown.astype(str), rows.shown.astype(float).where(rows.index > 0)):
        for read in (props.summarize_properties, props.summary_rows):
            with pytest.raises(ValueError, match="whether its interval is shown"):
                read(rows.assign(shown=broken))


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


def _reading(name: str, ratio: float, cause: str = "") -> dict[str, Any]:
    rows = _attempts("withheld" if name == "R1" else None).rename(columns={"std_error": "se"})
    rows["se"] *= ratio / (rows.se.mean() / rows.estimate.std(ddof=1))
    rows.loc[~rows.shown, "cause"] = cause
    return study.summarize(name, rows)


def test_a_declared_red_ends_as_a_limit_for_its_own_reason_only() -> None:
    limit = "declared limit with owner"
    assert _reading("R1", 1.0, study.WITHHELD)["after_diagnosis"] == limit
    assert _reading("R1", 1.0, "refused")["after_diagnosis"] == "wait"
    assert _reading("U10", 1.11)["after_diagnosis"] == limit
    assert _reading("U10", 1.30)["after_diagnosis"] == "revert term"
    assert _reading("U9", 1.11)["after_diagnosis"] != limit


def share_witness_rows() -> list[pd.DataFrame]:
    """Rows that bind the two 2% clauses: none, then 5% withheld, then 5% with a fallback pair.

    The clauses read the ``shown`` and ``fallback`` flags, which no perturbation of the property
    differential moves. ``clause-binding-reasons.csv`` names this function when the study
    registers. Every other gate passes on each frame.
    """
    n = 4000
    middle = (np.arange(n) + 0.5) / n
    order = np.random.default_rng(335).permutation(n)
    frames = []
    for fault in (None, "withheld", "fallback"):
        hit = np.arange(n) % 20 == 0 if fault else np.zeros(n, dtype=bool)
        cells = []
        for name in ("primary", "P1", "U1", "N1", "N2"):
            family = props.FAMILY[name]
            cells.append(
                pd.DataFrame(
                    {
                        "property": family,
                        "cell": name,
                        "role": "control" if family == "controls" else "positive",
                        "replicate": range(n),
                        "n": study.CELLS[name].n,
                        "requested_replicates": n,
                        "failed_replicates": 0,
                        "truth": 0.0,
                        "estimate": norm.ppf(middle)[order],
                        "std_error": 1.5 if name == "N2" else 1.0,
                        "covered": (middle < (0.85 if name == "N1" else 0.95)).astype(float),
                        "rejected": 0.0,
                        "status": "influence_curve",
                        "cause": "",
                        "shown": ~hit if fault == "withheld" else True,
                        "corrected": True,
                        "fallback": hit if fault == "fallback" else False,
                        "plugin": 1.0,
                    }
                )
            )
        frames.append(pd.concat(cells, ignore_index=True))
    return frames


@pytest.mark.parametrize("family", ["primary", "calibration", "coverage", "controls"])
def test_the_share_clauses_bind_on_their_witness_rows(family: str) -> None:
    frames = share_witness_rows()
    rule = pf.rule_for(family, props)
    assert rule is not None
    with pf.reduced(study.STUDY) as cheap:
        for clause in (props.MISSING_CLAUSE, props.FALLBACK_CLAUSE):
            assert clause in rule.clauses
            assert pf.decides_both_ways(props, cheap, frames, family, clause.name) == []
