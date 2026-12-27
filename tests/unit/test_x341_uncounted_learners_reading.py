"""What the reference page says about limits with learners that have no column count (X341).

``tests/diagnostics/x341_uncounted_learners`` measured them. The tests hold the table and the
stated ranges of the page to the committed file.
"""

from __future__ import annotations

import re

import pandas as pd
import pytest

from tests.diagnostics import x341_uncounted_learners as diagnostic
from tests.studies.evidence.registry import ROOT

HEADING = "### Learners with no column count"


@pytest.fixture(scope="module")
def section() -> str:
    page = ROOT / "docs" / "technical-reference" / "validation-methods.md"
    text = page.read_text(encoding="utf-8").split(HEADING)[1]
    return re.split(r"\n#{2,4} ", text)[0]


def _rows(group: str, **values: object) -> pd.DataFrame:
    rows = diagnostic.summary()
    rows = rows[rows["group"] == group]
    for name, value in values.items():
        rows = rows[rows[name] == value]
    return rows


def test_the_page_holds_the_table(section: str) -> None:
    _, body = section.split("| ATE upper |\n")
    table = body.split("\n\n")[0].splitlines()[1:]
    assert table == diagnostic.table()


def test_the_page_states_the_boosted_coverages(section: str) -> None:
    rows = _rows("plain", n=2000, strength="measured")
    rows = rows[rows["learner"].isin(["boost", "boost_g"])]
    ranges = rows.groupby("target")["coverage"].agg(["min", "max"]).round(2)
    for target in ("atc", "ate"):
        low, high = ranges.loc[target]
        assert f"{target.upper()} limits" in section or f"the {target.upper()} limits" in section
        assert f"{low:.2f} to {high:.2f}" in section, target
    default = _rows("plain", n=2000, strength="default", learner="boost")
    stated = re.search(
        r"\$c_y = c_d = 0\.03\$, .* at 2,000 rows cover (0\.\d+) or more", " ".join(section.split())
    )
    assert stated is not None
    assert default["coverage"].min() == pytest.approx(float(stated[1]), abs=5e-4)


def test_the_page_states_the_default_booster(section: str) -> None:
    text = " ".join(section.split())
    rows = _rows("plain", learner="boost_default")
    bounds = rows[rows["strength"] != "none"]
    assert set(rows["target"]) == {"ate", "att", "atc", "ey1", "ey0"}
    assert set(bounds["target"]) == {"ey0"}, "the other four were refused in every draw"
    assert set(rows.loc[rows["strength"] == "none", "draws"]) == {150}
    assert set(bounds["draws"]) == {87} and set(bounds["refused"]) == {63}
    found = bounds.set_index(["strength", "end"])["coverage"].round(3)
    assert found["measured", "lower"] == 0.483 and found["measured", "upper"] == 0.586
    assert set(found["default"]) == {0.851}
    for stated in (
        "In all 150 fits",
        "got none in 63. In the other 87",
        "lower limit covered 0.483 and its upper limit 0.586, and both covered 0.851",
    ):
        assert stated in text


def test_the_page_states_the_other_two_groups(section: str) -> None:
    rule = _rows("learned_rule", strength="measured").set_index(["law", "end"])
    moves = rule["beyond"].abs().round(2)
    text = " ".join(section.split())
    assert set(moves["S1"]) == {0.02} and "boosting added 0.02 standard errors" in text
    low, high = moves["constant rule"].min(), moves["constant rule"].max()
    assert f"the move was {low:.2f} to {high:.2f}, and the limits covered" in text
    for law, stated in (("S1", "in 1,499 draws"), ("constant rule", "in the 874 of 1,160 draws")):
        draws = set(rule.loc[law, "draws"])
        assert draws == {int(re.findall(r"[\d,]+", stated)[0].replace(",", ""))} and stated in text
    for law, stated in (("S1", ("0.945",)), ("constant rule", ("0.923", "0.930"))):
        found = {f"{value:.3f}" for value in rule.loc[law, "coverage"]}
        assert found == set(stated) and all(value in section for value in stated)
    # An end moves toward the estimate: up at the lower one and down at the upper one.
    assert (rule.xs("lower", level="end")["beyond"] > 0).all()
    assert (rule.xs("upper", level="end")["beyond"] < 0).all()
    tilt = _rows("tilt", strength="gamma 2")
    assert f"{tilt['shift'].min():.2f} to {tilt['shift'].max():.2f} standard errors" in section
    assert f"{tilt['coverage'].min():.2f} to {tilt['coverage'].max():.2f}" in section


def test_the_page_states_the_draws_with_no_bound(section: str) -> None:
    """The table prints the draws of the ATE, and two of its lines have fewer for the ATC."""
    rows = diagnostic.summary().set_index(["law", "learner", "n", "target", "strength", "end"])
    missed = {}
    for law, learner, n, *_ in diagnostic.LINES:
        for target in ("ate", "atc"):
            lost = int(rows.loc[(law, learner, n, target, "measured", "lower"), "refused"])
            if lost:
                missed[law, learner, target] = lost
    assert missed == {("C5", "boost", "atc"): 2, ("AC10", "boost", "atc"): 1}
    text = " ".join(section.split())
    assert "no ATC bound in 2 of the 4,000 continuous draws and 1 of the 600 nonlinear ones" in text


def test_the_treatment_model_alone_pulls_the_ends_in() -> None:
    """The direction that the rows rest on, for each estimand of the table."""
    for learner, sign in (("boost_g", 1), ("forest_g", 1), ("boost_q", -1)):
        rows = _rows("plain", learner=learner, strength="measured")
        rows = rows[rows["target"].isin(["ate", "atc"])]
        inward = rows["beyond"].where(rows["end"] == "lower", -rows["beyond"])
        assert len(rows) == 4 and (sign * inward > 0.1).all(), learner
