"""Cautions follow the displayed estimate through exports and figures."""

import re

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import _cautions as ca
from cleverly.estimators.tmle import TMLE
from tests.unit._capability_sweep_support import KINDS


def _fit(labels, rare=True):
    rng = np.random.default_rng(73185)
    a = np.arange(600) % len(labels)
    y = rng.binomial(1, 0.5, len(a))
    if rare:
        y[a == 1] = 1
        y[np.flatnonzero(a == 1)[:5]] = 0
    data = pd.DataFrame({"y": y, "a": np.asarray(labels)[a], "w": rng.normal(size=len(a))})
    fits = TMLE(
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        cross_fit=False,
    ).fit(data, outcome="y", treatment="a", covariates=["w"])
    return fits[None]


@pytest.mark.parametrize("labels", [("placebo", "high [dose]", "low"), (40, 20, 30), (False, True)])
def test_named_levels(labels):
    fit = _fit(labels)
    places = {
        r["where"]
        for e in fit.estimates.values()
        for r in e.to_dict()["caution_counts"]
        if r["code"] == "few_events"
    }
    assert f"arm {labels[1]}" in places
    assert f"arm {labels[1]}" in str(fit.summary())


def test_equal_forest_rows():
    from cleverly import plotting

    a, b = _fit([0, 1]), _fit([0, 1], False)
    for rows in ((a["ate"], b["ate"]), (a, b)):
        notes = " ".join(plotting.notes(plotting.forest(*rows)))
        assert "5 non-events" in notes and "(1)" in notes


def test_truncation_direction():
    from cleverly import plotting
    from cleverly.plotting._sensitivity import truncation

    fit = _fit([0, 1])
    curve = fit.diagnostics.truncation_curve()
    notes = " ".join(plotting.notes(truncation(curve, estimand="ate")))
    assert "5 non-events" in str(fit.summary()) and "5 non-events" in notes
    for r in fit["ate"].to_dict()["caution_counts"]:
        assert ca.Caution(ca.CODES[r["code"]][0], **r) in fit["ate"].cautions


@pytest.mark.parametrize("kind", list(KINDS))
def test_sweep_caution_block(kind):
    from cleverly.exceptions import MethodConfigurationError

    try:
        fit = KINDS[kind].fit()
    except MethodConfigurationError as error:
        assert "cross-fits one split" in str(error)
        return
    for e in getattr(fit, "estimates", {}).values():
        if not e.supplies_inference:
            assert not ca.lines({e.name: e})
    notes = str(fit.summary()).split("Notes:")[-1]
    blocks = [
        b
        for b in re.split(r"\n(?=\[\d+\] )", notes)
        if "Read the caution" in b or "Assumptions:" in b
    ]
    assert sum(len(b.splitlines()) for b in blocks) <= 25
    assert not re.search(
        r"w / |prod g| @ t=[^.]{0,20}visit|(ate|rr|or|att) arm|ey_regimen\[[^\]]*\], visit",
        " ".join(" ".join(blocks).split()),
    )


def test_groups_preserve_measurements():
    import json
    from types import SimpleNamespace

    events = [
        ca.Caution("thin_data", "few_events", n, 10, f"arm {k}")
        for k, n in enumerate([4, 7, 9, 2, 3])
    ]
    other = [
        ca.Caution("thin_data", "few_events", 5, 10, "arm two", non_events=True),
        ca.Caution("thin_data", "few_rows", 13, 20, "arm three"),
        ca.Caution("thin_data", "few_rows", 8, 20, "arm four"),
        ca.Caution("thin_data", "few_events", 0, 10, "arm five", level_outcome=(1, 39)),
        ca.Caution("thin_data", "few_events", 0.366, 0.4, "early"),
        ca.Caution("thin_data", "few_events", 0.88, 0.85, "late"),
    ]
    item = SimpleNamespace(cautions=events + other, assumptions=())
    records = json.loads(json.dumps(ca.export(item)["caution_counts"]))
    rebuilt = [ca.Caution(ca.CODES[r["code"]][0], **r) for r in records]
    assert [c.sentence() for c in rebuilt] == [c.sentence() for c in item.cautions]
    for values in (item.cautions, list(reversed(rebuilt))):
        lines = ca.lines([("row", SimpleNamespace(cautions=values, assumptions=()))])
        assert len(lines) == 6
        for text in ("2 events", "5 non-events", "8 effective rows", "39", "37%", "88%"):
            assert sum(text in line for line in lines) == 1
        assert all(line.count("this note appears") <= 1 for line in lines)
    with pytest.raises(TypeError):
        ca.lines([("row", object())])


def test_places_read_as_sentences():
    from types import SimpleNamespace

    def line(name, *args, **kwargs):
        item = SimpleNamespace(
            cautions=[ca.Caution("thin_data", *args, **kwargs)], assumptions=(), n=400
        )
        return ca.lines([(name, item)])[0]

    att = ("arm high among the people of arm low",)
    assert "people of arm low so unlikely to get arm high that" in line(
        "att", "poor_overlap", 5, 12, *att
    )
    # A share has no head count: arm low is not the whole sample of 400.
    assert line("att", "poor_overlap", 2, 1, *att, share=0.95).startswith(
        "att: 95.0% of the people of arm low were so unlikely to get arm high that"
    )
    assert line("ey1", "poor_overlap", 2, 1, "arm high", share=0.035).startswith(
        "ey1: 3.5% of the target population were so unlikely to get arm high that"
    )
    assert "unlikely to follow plan never up to visit 2 that" in line(
        "ey_regimen[never]", "poor_overlap", 5, 12, "plan never up to visit 2"
    )
    recorded = line("paf", "poor_overlap", 1, 12, "observed outcome")
    assert "so unlikely to have a recorded outcome that" in recorded
    assert "expected to have one" in recorded and "treatment" not in recorded
    name = "cate_projection[W1]"
    assert line(name + "[V=0]", "few_rows", 25, 40, name).startswith(
        name + "[V=0]: about 25 effective rows decide this estimate"
    )


def test_unchecked_limits_are_not_claimed():
    from types import SimpleNamespace

    def text(*notes):
        return ca.lines([("ate", SimpleNamespace(cautions=(), assumptions=notes))])[0]

    overlap = "poor_overlap not checked for plan a. No expected count exists."
    assert "limits" not in text(overlap)
    assert "limits" in text(overlap, "limits_bind not checked for plan a.")
    assert "limits" in text("poor_overlap and limits_bind not checked for iie.")


@pytest.mark.parametrize("target,group", [("att", 1), ("atc", 0)])
def test_grouped_overlap_names_the_estimate_behind_the_share(target, group):
    from tests.unit.test_cautions import _rare_group

    frame, options = _rare_group()
    if group:
        frame.A = 1 - frame.A
    frame["wt"] = 1 + 0.1 * frame.X
    frame["S"] = frame.index % 2
    fit = (
        TMLE(**options, cross_fit=False, calibrate_propensity=False, estimands=(target,))
        .fit(frame, outcome="Y", treatment="A", covariates=["X", "S"], weights="wt", strata=["S"])
        .single()
    )
    marks = {
        key: next(c for c in e.cautions if c.code == "poor_overlap" and c.line == 1)
        for key, e in fit.estimates.items()
    }
    assert len({c.share for c in marks.values()}) == 3
    owner = max(marks, key=lambda key: marks[key].count)
    shown = " ".join(str(fit.summary()).split())
    assert f"for {owner}, {marks[owner].share:.1%} of the people of arm {group}" in shown
    for key, mark in marks.items():
        records = fit[key].to_dict()["caution_counts"]
        assert any(record["share"] == mark.share for record in records)
        assert f"{mark.share:.1%} of the people of arm {group}" in " ".join(
            str(fit[key].summary()).split()
        )


def test_shared_tilt_findings_do_not_assign_one_share_to_the_first_name():
    from types import SimpleNamespace

    tilt = SimpleNamespace(
        cautions=(
            ca.Caution("thin_data", "poor_overlap", 2, 1, "arm 1", share=0.03),
            ca.Caution("thin_data", "poor_overlap", 3, 1, "arm 0", share=0.04),
        ),
        assumptions=(),
    )
    for names in (("ey1", "ey0"), ("ey0", "ey1")):
        text = ca.lines(dict.fromkeys(names, tilt))[0]
        assert text.startswith(f"{names[0]}, {names[1]}: 4.0% of the target population")
