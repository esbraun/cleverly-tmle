"""Regression checks for the measured G14 difference only."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import cleverly
from cleverly import _studied_widths
from cleverly._design_width import (
    G14Scope,
    RegressionWidth,
    WidthUnit,
    _Candidate,
    longitudinal_advice,
    open_regressions,
)
from cleverly._studied_widths import G14_TERMINAL
from cleverly._support import (
    Kind,
    Support,
    Target,
    TargetInterval,
    registered_rows,
    under_width,
    with_width,
)
from cleverly._support_rows import DESIGN_WIDTH_LIMIT
from cleverly.longitudinal import LTMLE
from cleverly.longitudinal._node_widths import NodeRatio, NodeWidths
from cleverly.longitudinal.estimator import _FitWidths, _refit_bound
from tests.studies import curve_levels_recount as audit
from tests.studies import longitudinal_width_counts as counts
from tests.studies import point_survival_common as common
from tests.studies.curve_levels_replay import seed

ROW = audit.ROW
NAME = audit.SOURCE[2]
TAIL = {84, 97, 124, 305, 986, 1364, 1417, 1585}
ROOT = Path(audit.__file__).parent


def fit(
    n: int,
    stream: int,
    names: tuple[str, ...] = ("arm0", "arm1", "arm2"),
    reference: int = 0,
    **kw: Any,
) -> Any:
    law = common.THREE_ARM
    return LTMLE(
        dict(zip(names, range(3), strict=True)),
        reference=names[reference],
        outcome_learner=common.CellMeans("static", law),
        pseudo_learner=common.CellMeans("static", law),
        treatment_learner=common.CellProbabilities(),
        censoring_learner=common.CellMeans("retention", law),
        **(
            {"n_folds": 1, "simultaneous": False, "max_iter": 100, "tol": 1e-10, "random_state": 0}
            | kw
        ),
    ).fit(law.container(law.draw(n, stream)))


@under_width
def replay(record: Support) -> Support:
    return record


def test_live(tmp_path: Path) -> None:
    result = fit(2000, seed(0))
    x = result.estimates[NAME]
    assert x.support.label == "supported", x.support
    assert {r.columns for r in x.support.width.ratios if r.visit == 3} == {31}
    for name, e in result.estimates.items():
        if name != NAME:
            assert e.support.label == "experimental"
        for child in e.components or ():
            assert child.support.label == "experimental"
    y = fit(2000, seed(124)).estimates[NAME]
    assert y.support.label == "experimental"
    assert [
        (r.unit, r.units)
        for r in open_regressions(y.support.width.ratios, "wald", "wald", y.support.width.scope)
    ] == [("events", 156)]
    reverse = fit(2000, seed(0), ("zero", "one", "two"), 2).estimates[
        "ate_regimen[zero vs two @ t=3]"
    ]
    assert reverse.support.label == "supported"
    assert reverse.pvalue == x.pvalue
    assert reverse.psi == -x.psi and reverse.std_error == x.std_error
    np.testing.assert_allclose(reverse.influence_curve, -x.influence_curve)
    np.testing.assert_allclose(reverse.ci, -np.asarray(x.ci)[::-1])
    big = fit(7000, 5)
    for copy in (big, cleverly.load(big.save(tmp_path / "big.cleverly"))):
        s = copy.estimates[NAME].support
        same = _refit_bound(copy, copy.repeats[0], copy.config.g_bounds).estimates[NAME]
        assert same.support.label == "supported" and same.support.width == s.width
        assert copy.repeats[0].estimates[NAME].support.width == s.width
        assert replay(s).label == s.label == "supported"
        assert [(r.plan, r.unit, r.units) for r in s.width.ratios if r.visit == 3] == [
            ("arm2", "plan_rows", 1389),
            ("arm2", "events", 784),
            ("arm0", "events", 1292),
        ]


def regression(r: dict[str, Any]) -> RegressionWidth:
    return RegressionWidth(
        r["role"],
        f"arm{r['plan']}",
        r["cause"],
        r["visit"],
        r["horizon"],
        r["shared"],
        r["columns"],
        r["units"],
        r["unit"],
        r["limit"],
        r["lower_bound"],
        ROW,
        False,
        longitudinal_advice("tmle", needs_bounds=False),
        r["unread"],
    )


def state(view: Any, items: Any, reverse: bool, amended: bool) -> Any:
    target = Target(**(view["target"] | {"regimens": tuple(view["target"]["regimens"])}))
    plans = tuple(map(str, view["plans"]))
    if reverse:
        plans = plans[::-1]
        target = replace(target, regimens=target.regimens[::-1])
    labels = tuple("arm" + p for p in plans)
    ids = [
        j
        for label in labels
        for j in view["reads"]
        if items[j].plan == label and items[j].excess > 1 + 1e-9
    ]
    ratios = tuple(items[j] for j in ids)
    scope = None
    if amended and target.visit == 3 and target.statistic == "difference":
        fits: tuple[Any, ...] = tuple(
            SimpleNamespace(regimen=SimpleNamespace(label=k), cause=None, horizon=3) for k in labels
        )
        nodes = tuple(
            NodeRatio(
                r.role,
                r.plan,
                r.cause,
                None if r.shared else r.horizon,
                r.visit,
                _Candidate(r.columns, r.units, r.unit, r.limit),
                r.lower_bound,
            )
            for r in items
        )
        widths = _FitWidths(
            NodeWidths(nodes),
            {NAME: fits},
            ROW,
            False,
            items[0].advice,
            {NAME: target},
            {k: (p,) * 3 for k, p in zip(labels, plans, strict=True)},
        )
        scope = widths.scope(NAME)
        assert widths.ratios(NAME) == ratios
    before = Support(**view["before"])
    result = with_width(before, ratios, view["kind"], view["interval"], scope)
    pending = open_regressions(ratios, view["kind"], view["interval"], scope)
    assert result.evidence == (
        before.evidence
        if result.label == "supported"
        else ()
        if before.label == "supported"
        else before.evidence
    )
    return {
        "label": result.label,
        "reason": result.reason,
        "open": [j for j in ids if items[j] in pending],
    }


def test_census(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (
        hashlib.sha256((ROOT / "g14_views.json.gz").read_bytes()).hexdigest()
        == "ac591b7ece55957a4e8a34a8f16d34099fe77a2b551432e29fd9517df2173461"
    )
    audit.check_history()
    views, records = counts.g14_views()
    archive = ROOT.parent / "canonical" / "point_survival"
    prop = pd.read_csv(archive / "properties.csv")
    positive = prop[
        (prop.cell == counts.G14_SOURCE[1].split("/")[1])
        & (prop.property == "interval_calibration")
    ]
    assert positive.passed.item() and positive.property_passed.item()
    rows = pd.read_parquet(
        archive / "property-replicates.parquet", filters=[("cell", "=", positive.cell.item())]
    ).sort_values("replicate")
    assert len(rows) == 1600
    cells = pd.read_csv(ROOT / "g14_cells_v1.csv")
    assert cells.id.tolist() == list(range(1600))
    assert (cells.frozen == 0).all()
    designs = pd.read_csv(ROOT / "g14_designs_v1.csv")
    assert designs.values.tolist() == [
        [ROW, "wald", "wald", "difference", "2-0|0-2", 3, 0, "outcome", 3, 3, False, u, 31, n, i]
        for u, n, i in (("plan_rows", 348, 90), ("events", 164, 580))
    ]
    assert dict(G14_TERMINAL) == {x.unit: (x.columns, x.minimum) for x in designs.itertuples()}
    from tests.unit.test_measured_target_inventory import CELLS

    assert CELLS[ROW] == ((*audit.SOURCE, "wald"),)
    monkeypatch.setattr(
        counts, "scored", lambda: {counts.G14_SOURCE: {(ROW, "wald", "wald", NAME)}}
    )
    old, cell = counts.derive([])
    assert set(map(tuple, old.values)) == {(ROW, "wald", "wald", *d) for d in audit.CAPS}
    assert cell.values.tolist() == [[ROW, "wald", "wald", *audit.SOURCE, 1600, 0.0, 0.995]]
    draws = []
    changes = 0
    for i, (record, row) in enumerate(zip(records, rows.to_dict("records"), strict=True)):
        assert record["seed"] == seed(i) == cells.seed[i]
        assert row["replicate"] == i and row["failed_replicates"] == 0
        for k in ("estimate", "std_error", "truth"):
            assert row[k] == pytest.approx(record["row"][k], abs=1e-15)
        assert all(
            r["cause_index"] == 0 and r["fitted_horizon"] == r["horizon"] and not r["shared"]
            for r in record["catalog"]
        )
        items = [regression(r) for r in record["catalog"]]
        old_items = [replace(r, columns=c) for r, c in zip(items, record["old"], strict=True)]
        draws.append(audit._past(tuple(items[j] for j in views[15]["reads"])))
        for key in designs.itertuples():
            if i == key.witness:
                assert any(
                    r.unit == key.unit and r.visit == 3 and r.units == key.minimum for r in items
                )
        for _phase in ("report", "repeat"):
            expected = iter(record["changes"])
            for j, v in enumerate(views):
                for rev in [False, True] if j == 15 else [False]:
                    new = state(v, items, rev, True)
                    if v["target"]["visit"] < 3:
                        assert (
                            new
                            == state(v, old_items, False, False)
                            == state(v, items, False, False)
                        )
                        assert new["label"] == "experimental"
                        continue
                    w = next(expected)
                    assert w["reverse_projection"] == rev
                    assert new == w["proposal"]
                    assert state(v, items, rev, False) == w["head"]
                    assert state(v, old_items, rev, False) == w["base"]
                    if j == 15:
                        assert w["head"]["label"] == "experimental"
                        assert (
                            new["label"]
                            == w["base"]["label"]
                            == ("experimental" if i in TAIL else "supported")
                        )
                        assert cells.amended[i] == int(new["label"] == "supported")
                        assert new["open"] == w["base"]["open"]
                        assert (new["reason"] != w["base"]["reason"]) == (
                            i in {124, 305, 986, 1364}
                        )
                        if i in (389, 713):
                            assert ('"arm0"' if rev else '"arm2"') in w["head"]["reason"]
                    else:
                        assert w["head"] == new and new["label"] == "experimental"
                        assert w["base"]["reason"] != new["reason"]
                        changes += int(w["base"]["open"] != new["open"])
            assert next(expected, None) is None
    assert changes == 2 * 12798
    pairs, tail = audit.derive(draws)
    assert set(tail) == TAIL
    assert set(pairs) == {(*d[:4], 31 if d[2] == 3 else 15, d[5]) for d in audit.CAPS}
    assert {i for i, d in enumerate(draws) if not audit._kept(d, pairs)} == TAIL


@pytest.mark.parametrize("order", [("2", "0"), ("0", "2")])
@pytest.mark.parametrize("arm", ["arm0", "arm2"])
@pytest.mark.parametrize(("unit", "minimum"), [("events", 164), ("plan_rows", 348)])
def test_guards(
    order: Any, arm: str, unit: Any, minimum: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = Target("difference", order, 3, 0)
    scope = G14Scope(t, order, tuple("arm" + p for p in order), True)
    item = RegressionWidth(
        "outcome", arm, None, 3, 3, False, 31, minimum, unit, 0.02, False, ROW, False, ""
    )

    def matches(
        r: RegressionWidth = item, s: G14Scope = scope, k: str = "wald", interval: str = "wald"
    ) -> bool:
        return s.answers(r, k, interval)

    assert matches()
    assert not matches(k="bootstrap") and not matches(interval="percentile")
    read_mutations: dict[str, list[Any]] = {
        "row": ["G14.survival"],
        "role": ["hazard", "continuation", None],
        "plan": ["arm1", None],
        "cause": ["other"],
        "shared": [True],
        "visit": [None, 2, 4],
        "horizon": [2, 4],
        "unit": ["rows"],
        "columns": [0, 32, None],
        "unread": ["missing"],
        "lower_bound": [True],
        "units": [minimum - 1, float("inf"), float("nan")],
    }
    for attr, values in read_mutations.items():
        for value in values:
            assert not matches(replace(item, **{attr: value})), (attr, value)
    target_mutations: dict[str, list[Any]] = {
        "statistic": ["level", "risk_ratio"],
        "visit": [2, 4],
        "cause": [1],
    }
    for attr, values in target_mutations.items():
        for value in values:
            assert not matches(s=replace(scope, target=replace(t, **{attr: value})))
    for pair in [
        (order[0], "1"),
        ("1", order[1]),
        ("2", "2"),
        ("0", "0"),
        ("2",),
        (("2", "1"), "0"),
    ]:
        assert not matches(s=replace(scope, plans=pair, target=replace(t, regimens=pair)))
    assert not matches(s=replace(scope, plans=order[::-1]))
    assert not matches(s=replace(scope, mates=False))
    boundary = minimum * (1 - 1e-9)
    for u in (minimum + 1, boundary):
        assert matches(replace(item, units=u))
    assert not matches(replace(item, units=math.nextafter(boundary, 0)))
    for columns in range(23, 33):
        r = replace(item, columns=columns)
        assert bool(open_regressions([r], "wald", "wald")) == (columns > 23)
        assert bool(open_regressions([r], "wald", "wald", scope)) == (columns > 31)
    early = replace(item, visit=2, columns=15, units=448 if unit == "plan_rows" else 432.61)
    assert not open_regressions([early], "wald", "wald", scope)
    for bad in (
        replace(early, columns=16),
        replace(early, units=math.nextafter(early.units * (1 - 1e-9), 0)),
    ):
        assert open_regressions([bad], "wald", "wald", scope)
    assert not matches(replace(item, unit="plan_rows", units=200))
    for u in (160, 164, 168):
        assert matches(replace(item, unit="events", units=u)) == (u >= 164)
    before = Support(**counts.g14_views()[0][15]["before"])
    assert with_width(before, [item], "wald", "wald", scope).label == "supported"
    assert (
        with_width(replace(before, row="G14.survival"), [item], "wald", "wald", scope).label
        == "experimental"
    )
    assert with_width(before, [item], "wald", "wald").label == "experimental"
    instruments: tuple[tuple[Kind, TargetInterval], ...] = (
        ("bootstrap", "percentile"),
        ("band", "wald"),
        ("derived", "wald"),
    )
    for kind, interval in instruments:
        assert open_regressions([item], kind, interval, scope)
    assert not open_regressions([item], "wald", "point", scope)
    monkeypatch.setattr(_studied_widths, "G14_TERMINAL", {"events": (31, 124)})
    assert not matches(replace(item, unit="events", units=123.99999995))
    assert matches(replace(item, unit="events", units=124))


def test_width_limits() -> None:
    row = next(row for row in registered_rows() if row.id == ROW)
    limits = " ".join(row.limits)
    for sentence in (
        "For the visit-3 Wald risk difference between arms 2 and 0 in either direction",
        "up to 31 columns with at least 348 effective plan rows and "
        "41 effective events or non-events, whichever is fewer.",
        "The regressions at visits 1 and 2 keep their tighter limits.",
        "The three-arm study measured 2 minus 0 on simulated samples of 2,000 people.",
        "Every fit in the study had 31 columns at visit 3.",
        "No smaller width was tested, and no fit was at both limits at once.",
        "Both limits come from arm 2. Arm 0 never had fewer than 443 plan rows or 63 events.",
        "The opposite direction is the same number with its sign changed, and was not studied separately.",
        "The limits were set so that all but eight of the 1,600 fits qualify.",
        "This exception does not cover either arm's risk alone.",
        "The study used an earlier interval calculation.",
        "Support does not guarantee coverage on your data.",
        "(third and first treatment levels in data order)",
        "You choose and validate your nuisance fits. Use the assessment tools to check them.",
    ):
        assert sentence in limits


@pytest.mark.parametrize(
    ("unit", "count", "past"),
    [
        ("plan_rows", 1549, True),
        ("plan_rows", 1550, False),
        ("events", 387, True),
        ("events", 388, False),
    ],
)
def test_ordinary_limit(unit: WidthUnit, count: int, past: bool) -> None:
    units = 4 * count if unit == "events" else count
    ratio = _Candidate(31, units, unit, DESIGN_WIDTH_LIMIT)
    assert NodeRatio("outcome", "arm2", None, 3, 3, ratio).past == past


def test_contributors() -> None:
    labels = ("arm2", "arm0")
    fits = tuple(
        SimpleNamespace(regimen=SimpleNamespace(label=k), cause=None, horizon=3) for k in labels
    )
    sizes: tuple[tuple[WidthUnit, int], ...] = (("plan_rows", 348), ("events", 164))
    nodes = tuple(
        NodeRatio("outcome", k, None, 3, 3, _Candidate(31, u, unit, 0.02))
        for k in labels
        for unit, u in sizes
    )

    def check(reads: Any = nodes, contributors: Any = fits) -> bool:
        widths = _FitWidths(
            NodeWidths(reads),
            {NAME: contributors},
            ROW,
            False,
            "",
            {NAME: Target("difference", ("2", "0"), 3)},
            {"arm2": ("2",) * 3, "arm0": ("0",) * 3},
        )
        scope = widths.scope(NAME)
        return bool(scope and scope.answers(widths.ratios(NAME)[-1], "wald", "wald"))

    assert check()
    # Only arm 2 exceeds the ordinary limit. Arm 0 still needs an exact count.
    one_outside = tuple(
        replace(node, ratio=replace(node.ratio, units=units))
        for node, units in zip(nodes, (400, 200, 5000, 5000), strict=True)
    )
    assert check(one_outside)
    assert not check(tuple(replace(n, lower_bound=n.plan == "arm0") for n in one_outside))
    assert not check(nodes[1:])
    node_mutations: dict[str, list[Any]] = {
        "horizon": [None, 2, 4],
        "cause": ["other"],
        "plan": [None, "arm0", "arm1"],
        "visit": [None, 2, 4],
        "role": ["hazard"],
    }
    for field, values in node_mutations.items():
        for value in values:
            assert not check((replace(nodes[0], **{field: value}), *nodes[1:]))
    assert not check((replace(nodes[0], ratio=replace(nodes[0].ratio, columns=30)), *nodes[1:]))
    for fit in (
        SimpleNamespace(**(vars(fits[0]) | delta))
        for delta in (
            {"cause": "other"},
            {"horizon": 2},
            {"horizon": 4},
            {"regimen": SimpleNamespace(label="arm1")},
        )
    ):
        assert not check(contributors=(fit, fits[1]))
    assert not check(contributors=fits[::-1])


def test_other_views_and_removed_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    result = fit(2000, seed(0), simultaneous=True)
    s = result.estimates[NAME].support
    assert result.simultaneous.support.label == "experimental"
    assert s.label == "supported"
    layer = s.width
    for removed in G14_TERMINAL:
        with monkeypatch.context() as patch:
            patch.setattr(
                _studied_widths,
                "G14_TERMINAL",
                {u: v for u, v in G14_TERMINAL.items() if u != removed},
            )
            changed = replay(s)
            assert changed.label == "experimental"
            assert {
                r.unit for r in open_regressions(layer.ratios, "wald", "wald", layer.scope)
            } == {removed}
    assert (
        with_width(s, layer.ratios, "bootstrap", "percentile", layer.scope).label == "experimental"
    )
    assert with_width(s, layer.ratios, "wald", "point", layer.scope).label == "supported"
    combined = result.contrast(
        lambda values: values[0] - values[1], [NAME, "ate_regimen[arm1 vs arm0 @ t=3]"]
    )
    assert combined.support.label == "experimental"
    assert combined.support.width is None or combined.support.width.scope is None
    split = fit(2000, seed(0), n_folds=5).estimates[NAME]
    assert split.support.row != ROW and split.support.width is None


def test_negative_neighbours() -> None:
    # Vary the target independently of the pre-width label to expose leaked answers.
    before = Support("supported", "Original", ("point-treatment-survival",), row=ROW)
    t = Target("difference", ("2", "0"), 3)
    scope = G14Scope(t, t.regimens, ("arm2", "arm0"), True)
    sizes: tuple[tuple[WidthUnit, int], ...] = (("plan_rows", 500), ("events", 400))
    items = tuple(
        RegressionWidth("outcome", label, None, 3, 3, False, 24, n, u, 0.02, False, ROW, False, "")
        for label in scope.labels
        for u, n in sizes
    )
    assert with_width(before, items, "wald", "wald").label == "experimental"
    assert with_width(before, items, "wald", "wald", scope).label == "supported"
    for j, r in enumerate(items):
        for bad in (
            replace(r, columns=32),
            replace(r, units=347 if r.unit == "plan_rows" else 163),
        ):
            ratios = (*items[:j], bad, *items[j + 1 :])
            assert open_regressions(ratios, "wald", "wald", scope) == (bad,)
            assert with_width(before, ratios, "wald", "wald", scope).label == "experimental"
    for outside in (
        replace(t, visit=4),
        replace(t, regimens=("1", "0")),
        replace(t, statistic="level", regimens=("2",)),
    ):
        assert (
            with_width(
                before,
                items,
                "wald",
                "wald",
                replace(scope, target=outside, plans=outside.regimens),
            ).label
            == "experimental"
        )
    other = replace(before, label="experimental", reason="Other limitation.")
    assert with_width(other, items, "wald", "wald", scope).label == "experimental"


def test_partial_counts_and_full_source_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    shown = (ROW, "wald", "wald")
    target = (*shown, NAME)
    other = ("other-study", "primary/example")
    sources = {other: {("G11", "wald", "wald", "example")}, counts.G14_SOURCE: {target}}
    monkeypatch.setattr(counts, "scored", lambda: sources)

    def line(source: tuple[str, str], row: str, name: str) -> str:
        return json.dumps(
            {
                "study": source[0],
                "cell": source[1],
                "row": row,
                "draw": 0,
                "unread": None,
                "reads": {name: [0]},
                "ratios": [["outcome", "arm0", None, 1, 1, 1, 100, "plan_rows", 0.02, False]],
            }
        )

    assert counts.collect([]) == {}
    assert counts.collect([line(other, "G11", "example")]) == {
        ("G11", "wald", "wald"): {(*other, "example"): [{}]}
    }
    with pytest.raises(ValueError, match="duplicate historical G14 source"):
        counts.derive([line(counts.G14_SOURCE, ROW, NAME)])
    del sources[counts.G14_SOURCE]
    with pytest.raises(ValueError, match="exactly one scored G14 source"):
        counts.derive([])


def test_replay_checks_fit_scope() -> None:
    from tests.studies.curve_levels_replay import _view
    from tests.unit.test_cautions import level

    order = ("2", "0")
    target = Target("difference", order, 3, 0)
    scope = G14Scope(target, order, ("arm2", "arm0"), True)
    item = RegressionWidth(
        "outcome", "arm2", None, 3, 3, False, 31, 164, "events", 0.02, False, ROW, False, ""
    )
    widths = SimpleNamespace(
        contributors={
            NAME: [
                SimpleNamespace(regimen=SimpleNamespace(label=k), cause=None, horizon=3)
                for k in scope.labels
            ]
        },
        ratios=lambda name: (item,),
        scope=lambda name: scope,
    )
    ratios = [
        {
            "plan": 2,
            "horizon": 3,
            "visit": 3,
            "past": True,
            "columns": 31,
            "units": 164,
            "unit": "events",
        }
    ]
    before = replace(level(NAME), support=Support("supported", "Covered.", (), row=ROW))

    def overlay(s: G14Scope) -> Any:
        return replace(before, support=with_width(before.support, [item], "wald", "wald", s))

    view = _view(widths, before, overlay(scope), ratios, target)
    assert not view["decisions"]["0"]["open"]
    with pytest.raises(ValueError, match="width overlay"):
        _view(widths, before, overlay(replace(scope, mates=False)), ratios, target)
