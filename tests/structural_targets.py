"""The static targets scored by the three structural nested mean studies.

Rebuild the placements from the study declarations and audit the individual records before
taking a union. In particular a passing check on S2 cannot hide a missing five-fold check.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from cleverly._support import Descriptor, SupportRow, Target, TargetInterval
from cleverly.longitudinal import structural
from tests.studies import canonical_structural_nested_mean as base
from tests.studies import snmm_clustered_thin as thin
from tests.studies import structural_nested_mean_laws as laws
from tests.studies import structural_nested_mean_repeated as repeated
from tests.studies.support_cases import CASES, _run_until, _Stopped

BASE = "structural-nested-mean"
REPEATED = "structural-nested-mean-repeated"
THIN = "snmm-clustered-thin"
_SINGLE = {
    **dict.fromkeys(("s2", "h", "p", "m", "n"), "G42.two_nodes"),
    "s3": "G42.three_nodes",
    "k": "G42.categorical",
    "c": "G42.dose",
    "l": "G42.covariate_feature",
    "s2w": "G42.weighted",
    "s2c": "G42.clustered",
}
_REPEAT = {
    **dict.fromkeys(("s2", "h", "p", "m"), "G42.repeated"),
    "l": "G42.repeated_covariate_feature",
}
_THIN_PLANS = {"a": [1.0, 1.0], "n": [0.0, 0.0]}
_FIRST = "blip[A1:1.0:intercept]"
_SECOND = "blip[A2:1.0:intercept]"
_PAIR = (_FIRST, _SECOND)
_BLIPS = {
    **dict.fromkeys(("s2", "m", "n"), _PAIR),
    "h": (*_PAIR, "blip[A1:1.0:W]", "blip[A2:1.0:W]", "blip[A2:1.0:A1]"),
    "p": (*_PAIR, "blip[A2:1.0:A1]"),
    "s3": (*_PAIR, "blip[A3:1.0:intercept]"),
    "k": (*_PAIR, "blip[A1:2.0:intercept]", "blip[A2:2.0:intercept]"),
    "c": ("blip[A1:dose:intercept]", "blip[A2:dose:intercept]"),
    "l": (*_PAIR, "blip[A2:1.0:S2]"),
    "s2w": (_FIRST,),
    "s2c": (_FIRST,),
}


def check_resolution() -> None:
    """Read actual static codes and reference at the study fit's reference selection."""

    def capture(model: Any, plans: Any) -> None:
        reference = original(model, plans)
        raise _Stopped(
            ({p.label: list(p.codes) for p in plans}, reference.label if reference else "")
        )

    original = structural.StructuralNestedMean._reference
    checked = set()
    for case in CASES:
        if case.slug not in (BASE, REPEATED, THIN):
            continue
        scenario = case.cell.removesuffix("_k5")
        if case.slug == THIN:
            expected = _THIN_PLANS, "n"
        else:
            setup = laws.setup(scenario.upper())
            expected = setup.regimens, setup.reference
        assert (
            _run_until(case, structural.StructuralNestedMean, "_reference", capture) == expected
        ), case
        checked.add((case.slug, case.cell))
    assert checked == {
        *((BASE, s) for s in ("s2", "s3", "k", "c", "l", "s2w", "s2c")),
        *((REPEATED, s) for s in ("s2", "l", "s2_k5", "l_k5")),
        *((THIN, s) for s in ("spread0", "spread1", "packed")),
    }


def _target(name: str, plans: dict[str, list[float]], reference: str, dose: bool = False) -> Target:
    """Resolve the estimand against the study paths, without decoding digits in a name."""

    def descriptor(label: str) -> Descriptor:
        path = tuple(f"dose={x!r}" if dose else str(int(x)) for x in plans[label])
        return path[0] if len(set(path)) == 1 else path

    for label, path in plans.items():
        if name == f"ey_regimen[{label}]":
            return Target("level", (descriptor(label),), len(path))
        if name == f"ate_regimen[{label} vs {reference}]":
            return Target("difference", (descriptor(label), descriptor(reference)), len(path))
    raise AssertionError(name)


@dataclass(frozen=True)
class Check:
    scenario: str
    estimand: str
    row: str | None
    truth: float
    target: Target | None
    cell: str = ""  # empty for a primary
    cited: bool = False


def _ordinary(slug: str) -> list[Check]:
    rows = _SINGLE if slug == BASE else _REPEAT
    study = base if slug == BASE else repeated
    assert set(rows) == set(study.SETUP_OF)
    checks = []
    for scenario, row in rows.items():
        setup = laws.setup(study.SETUP_OF[scenario])
        other = (*_BLIPS[scenario], "ey_reference")
        assert set(other) <= set(setup.estimands)
        # The reference mean is the level of the all-zero plan, so its checks score that level.
        # Each setup with regimens fits that plan, as its reference.
        assert not any(setup.regimens.get(setup.reference, ()))
        for name in setup.estimands:
            level = f"ey_regimen[{setup.reference}]" if name == "ey_reference" else name
            target = (
                _target(level, setup.regimens, setup.reference, scenario == "c")
                if setup.regimens and name not in _BLIPS[scenario]
                else None
            )
            truth = laws.truth(setup.name, name)
            checks.append(Check(scenario, name, row, truth, target))
            label = study.label_of(setup.name, name)
            for suffix in ("", "_k5") if slug == REPEATED else ("",):
                placed = _SINGLE[scenario] if suffix else row
                cell = f"interval_calibration/{label}{suffix}__correctly_specified"
                checks.append(Check(scenario, name, placed, truth, target, cell, scenario != "n"))
    return checks


def _thin() -> list[Check]:
    checks = []
    assert thin.TARGETS == ("first", "second", "modifier", "contrast")
    assert tuple(thin.ESTIMATES[label] for label in thin.TARGETS) == (
        "blip[A1:1:intercept]",
        "blip[A2:1:intercept]",
        "blip[A2:1:A1]",
        "ate_regimen[a vs n]",
    )
    assert thin.ESTIMATES["level_a"] == "ey_regimen[a]"
    for scenario in ("spread0", "spread1", "packed", "sizes", "dense", "dense40"):
        cell = thin.CELLS[scenario]
        # Unequal clusters and the 40-cluster switch check fall outside this row.
        row = "G42.clustered" if len(set(cell.sizes)) == 1 and len(cell.sizes) >= 200 else None
        for label in thin.TARGETS:
            name = thin.ESTIMATES[label]
            target = _target(name, _THIN_PLANS, "n") if label == "contrast" else None
            checks.append(Check(scenario, name, row, thin.TRUTHS[label], target))
        for label in sorted(set(cell.gated) | set(cell.widths)):
            name = thin.ESTIMATES[label]
            cited = row is not None and label in cell.gated
            target = None
            if cited and label in ("contrast", "level_a"):
                target = _target(name, _THIN_PLANS, "n")
            key = f"{thin.FAMILY}/{thin.property_cell(scenario, label)}"
            checks.append(Check(scenario, name, row, thin.TRUTHS[label], target, key, cited))
    return checks


def check_citations(rows: Mapping[str, SupportRow], studies: dict[str, list[Check]]) -> None:
    """Join both bare and study-prefixed calibration cells, including non-regimen gates."""
    expected: Counter[tuple[str, str]] = Counter()
    for slug, checks in studies.items():
        for check in checks:
            if check.row is not None:
                assert slug in rows[check.row].evidence
            if check.cited:
                assert check.row is not None
                prefix = f"{slug}:" if "_k5__" in check.cell else ""
                expected[check.row, prefix + check.cell] += 1
    actual = Counter(
        (row.id, cell)
        for row in rows.values()
        if row.id.startswith("G42.")
        for cell in row.cells
        if cell.split(":")[-1].startswith(("interval_calibration/", f"{thin.FAMILY}/"))
    )
    assert actual == expected, ("calibration citations", expected - actual, actual - expected)


def _check_records(
    slug: str, checks: list[Check], artifact: Callable[[str, str], pd.DataFrame]
) -> None:
    primary = artifact(slug, "performance-tests.csv")
    summary = artifact(slug, "summary.csv")
    primaries = [(c.scenario, c.estimand) for c in checks if not c.cell]
    cells = [c.cell for c in checks if c.cell]
    assert len(set(primaries)) == len(primaries)
    assert len(set(cells)) == len(cells)
    primary = primary[primary["implementation"].str.startswith("cleverly")]
    summary = summary[summary["implementation"].str.startswith("cleverly")]
    for table in (primary, summary):
        assert sorted(zip(table["scenario"], table["estimand"], strict=True)) == sorted(
            primaries
        ), slug
    assert primary["passed"].eq(True).all(), (slug, "primary failed")
    truths = summary.set_index(["scenario", "estimand"])["truth"]
    props = artifact(slug, "properties.csv")
    props = props[
        props["property"].isin(("interval_calibration", thin.FAMILY)) & props["role"].eq("positive")
    ]
    names = props["property"] + "/" + props["cell"]
    assert sorted(names) == sorted(cells), (slug, "calibration multiplicity")
    assert props["passed"].eq(True).all(), (slug, "calibration failed")
    calibrated = props.set_index(names)["truth"]
    for check in checks:
        # level_a has no primary. Its truth comes straight from the thin study.
        truth = (
            check.truth
            if check.estimand == "ey_regimen[a]"
            else truths.at[(check.scenario, check.estimand)]
        )
        assert math.isclose(truth, check.truth, abs_tol=1e-8), (slug, check)
        if check.cell:
            assert math.isclose(calibrated.at[check.cell], truth, abs_tol=1e-8), (slug, check)


def scored(
    rows: Mapping[str, SupportRow], artifact: Callable[[str, str], pd.DataFrame]
) -> dict[str, list[tuple[Target, TargetInterval, str, bool]]]:
    """Only return scores after all the individual checks pass, including uncited N."""
    studies = {BASE: _ordinary(BASE), REPEATED: _ordinary(REPEATED), THIN: _thin()}
    check_citations(rows, studies)
    found: defaultdict[str, list[tuple[Target, TargetInterval, str, bool]]] = defaultdict(list)
    for slug, checks in studies.items():
        _check_records(slug, checks, artifact)
        for check in checks:
            if check.row and check.target and (not check.cell or check.cited):
                found[check.row].append((check.target, "wald", check.cell or check.estimand, True))
    for row, scores in found.items():
        # Neither an uncited booster primary nor a width-only check can license an interval.
        assert {t for t, _, _, _ in scores} == {t for t, _, name, _ in scores if "/" in name}, row
    return dict(found)
