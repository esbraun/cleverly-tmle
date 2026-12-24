"""The reading that chose the limits of a moved binary mean (X326).

``tests/diagnostics/x326_moved_mean_limits`` compared five rules on common to rare outcomes. The
tests read the lowest coverages off the committed reading, hold the table of the inference page to
them, and refit two draws to check that the rule called ``joined`` is the one the package ships.
"""

from __future__ import annotations

import pandas as pd
import pytest

from cleverly.sensitivity import omitted_variable as ov
from tests.diagnostics.x326_moved_mean_limits import run as diagnostic
from tests.studies.evidence.registry import ROOT

#: By sample size and draws, the lowest coverage of each rule in the order of ``RULES``.
LOWEST = {
    (1000, 3680): (0.901, 0.878, 0.855, 0.896, 0.905),
    (1000, 3840): (0.917, 0.927, 0.921, 0.934, 0.939),
    (2000, 2800): (0.848, 0.935, 0.922, 0.940, 0.943),
    (2000, 3160): (0.917, 0.940, 0.941, 0.941, 0.942),
}


def _lowest(level: float = 0.95) -> pd.DataFrame:
    """The lowest coverage of each rule over the 20 ends and strengths of each law."""
    rows = pd.read_csv(diagnostic.HERE / "reading.csv")
    assert set(rows.groupby(["n", "draws"]).size()) == {20}
    columns = [f"{rule}_{level}" for rule in diagnostic.RULES]
    # The file keeps four digits, so read the count of draws first and round once.
    draws = rows["draws"].to_numpy()[:, None]
    rows[columns] = (rows[columns] * draws).round() / draws
    out = rows.groupby(["n", "draws"])[columns].min()
    out.columns = list(diagnostic.RULES)
    return out


def test_the_lowest_coverages_are_those_the_page_states() -> None:
    lowest = _lowest()
    assert {key: tuple(row.round(3)) for key, row in lowest.iterrows()} == LOWEST


def test_the_inference_page_states_them() -> None:
    page = (ROOT / "docs" / "technical-reference" / "inference.md").read_text(encoding="utf-8")
    reading = pd.read_csv(diagnostic.HERE / "reading.csv")
    events = reading.groupby(["n", "draws"])["events"].min()
    for key, lowest in LOWEST.items():
        old, joined = lowest[0], lowest[-1]
        assert f"| {key[0]:,} | {events[key]:.0f} | {joined:.3f} | {old:.3f} |" in page


def test_the_shipped_rule_is_the_best_that_keeps_the_interval_at_zero_strength() -> None:
    lowest = _lowest()
    for rule in ("transport", "mover"):
        assert (lowest["joined"] >= lowest[rule]).all()
    # The old rule loses most at a rare outcome, and no rule is exact on the rarest law.
    assert lowest["logit_at_end"].min() < 0.85 < 0.90 < lowest["joined"].min() < 0.91


@pytest.mark.parametrize(("intercept", "n"), [(-0.5, 2000), (-4.6, 1000)])
def test_the_joined_rule_is_the_packages_limit(intercept: float, n: int) -> None:
    result, _ = diagnostic.fit(0, intercept, n)
    gaps = []
    for name in ("ey1", "ey0"):
        bounds = ov.omitted_variable_bounds(result, name, cf_y=0.5, cf_d=0.5)
        ends = ((-1, bounds.lower, bounds.ci_lower), (1, bounds.upper, bounds.ci_upper))
        for side, end, limit in ends:
            read = diagnostic.half_widths(result, name, bounds.confounding_strength, side, 0.95)
            assert read["end"] == pytest.approx(end, rel=1e-12)
            assert side * (limit - end) == pytest.approx(read["joined"], rel=1e-10)
            gaps.append(abs(read["joined"] - read["logit_at_end"]) / read["normal"])
    # Not vacuous: the old rule gives another limit here.
    assert max(gaps) > 0.02


def test_a_committed_draw_gives_the_columns_of_the_reading() -> None:
    rows = pd.DataFrame(diagnostic.one(0, -0.5, 2000) + diagnostic.one(1, -0.5, 2000))
    committed = pd.read_csv(diagnostic.HERE / "reading.csv")
    built = diagnostic.reading(rows, 2)
    assert set(built.columns) == set(committed.columns)
    law = committed.loc[(committed["n"] == 2000) & (committed["draws"] == 3160)]
    assert set(built["mean"]) == set(law["mean"])
