"""The reading that chose the limits of a moved binary mean (X326).

``tests/diagnostics/x326_moved_mean_limits`` compared the rules on common to rare outcomes and on
unequal arms. The tests read the lowest coverages off the committed reading, hold the table of the
inference page to them, and refit draws to check that the diagnostic's rule is the shipped one.
"""

from __future__ import annotations

import pandas as pd
import pytest

from cleverly._inference_status import UNREPORTED_INTERVAL_STATUSES
from cleverly.sensitivity import omitted_variable as ov
from tests.diagnostics.x326_moved_mean_limits import run as diagnostic
from tests.studies.evidence.registry import ROOT


def _lowest(level: float = 0.95) -> pd.DataFrame:
    """The lowest coverage of each rule over the ends and strengths of each arm mean."""
    rows = pd.read_csv(diagnostic.HERE / "reading.csv")
    cells = 2 * len(diagnostic.STRENGTHS)
    columns = [f"{rule}_{level}" for rule in diagnostic.RULES]
    # The file keeps four digits, so read the count of draws first and round once.
    draws = rows["draws"].to_numpy()[:, None]
    rows[columns] = (rows[columns] * draws).round() / draws
    arms = rows.groupby(["law", "estimand"])
    assert set(arms.size()) == {cells} and arms.ngroups == 2 * len(diagnostic.LAWS)
    out = arms[["n", "draws", "events", "other_events"]].first().join(arms[columns].min())
    return out.rename(columns=dict(zip(columns, diagnostic.RULES, strict=True)))


def test_the_inference_page_states_the_lowest_coverages() -> None:
    page = (ROOT / "docs" / "technical-reference" / "inference.md").read_text(encoding="utf-8")
    for _, row in _lowest().iterrows():
        cells = (
            f"{row['n']:,.0f}",
            f"{row['events']:.0f}",
            f"{row['other_events']:.0f}",
            f"{row['shipped']:.3f}",
            f"{row['logit_at_end']:.3f}",
        )
        assert f"| {' | '.join(cells)} |" in page


def test_the_shipped_rule_covers_best_over_all_the_laws() -> None:
    lowest = _lowest()
    worst = lowest[list(diagnostic.RULES)].min()
    assert worst.drop("shipped").max() < worst["shipped"]
    # The old rule and the root both fail where the other arm has almost no outcome.
    assert worst["logit_at_end"] < 0.65 and worst["root"] < 0.75


def test_the_pages_state_where_the_limits_still_cover_too_little() -> None:
    lowest = _lowest()
    fewest = lowest[["events", "other_events"]].min(axis=1)
    assert lowest.loc[fewest > 4.4, "shipped"].min() >= 0.91
    few = lowest.loc[fewest < 2.0, "shipped"]
    assert len(few) == 2 and few.between(0.865, 0.885).all()


@pytest.mark.parametrize("at", [0, 3, 6])
def test_the_shipped_column_is_the_packages_limit(at: int) -> None:
    result, _ = diagnostic.fit(0, diagnostic.LAWS[at])
    gaps = []
    for name in ("ey1", "ey0"):
        if result[name].inference in UNREPORTED_INTERVAL_STATUSES:
            continue
        bounds = ov.omitted_variable_bounds(result, name, cf_y=0.5, cf_d=0.5)
        ends = ((-1, bounds.lower, bounds.ci_lower), (1, bounds.upper, bounds.ci_upper))
        for side, end, limit in ends:
            read = diagnostic.half_widths(result, name, bounds.confounding_strength, side, 0.95)
            assert read["end"] == pytest.approx(end, rel=1e-12)
            assert side * (limit - end) == pytest.approx(read["shipped"], rel=1e-9)
            gaps.append(abs(read["shipped"] - read["logit_at_end"]) / read["normal"])
    # Not vacuous: the old rule gives another limit here.
    assert max(gaps) > 0.02


def test_a_committed_draw_gives_the_columns_of_the_reading() -> None:
    rows = pd.DataFrame(diagnostic.one(0, 0) + diagnostic.one(1, 0))
    committed = pd.read_csv(diagnostic.HERE / "reading.csv")
    built = diagnostic.reading(rows)
    assert list(built.columns) == list(committed.columns)
    assert set(built["mean"]) == set(committed.loc[committed["law"] == 0, "mean"])
