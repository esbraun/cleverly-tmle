"""The pages that explain an E-value print the numbers and the reading of their own fits.

The library's half, that the reading and the curve agree and that a battery row keeps the whole
reading, is in :mod:`tests.unit.test_plotting_evalue`.
"""

from __future__ import annotations

from typing import Any

import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly._summary import number_text
from cleverly.datasets import make_linear_ate
from tests.documents import ROOT
from tests.unit.test_plotting_evalue import factor, printed, quickstart_fit, summary_row

pytestmark = pytest.mark.xdist_group("evalue_pages")


@pytest.fixture(scope="module")
def quickstart() -> Any:
    return quickstart_fit()


@pytest.fixture(scope="module")
def guide() -> Any:
    """The fit of the sensitivity guide."""
    frame, _ = make_linear_ate(1000, seed=1)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4"))
    return CausalStudy(frame, design=design).estimate(
        ATE(),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        cross_fit=False,
        random_state=1,
    )


def _paragraphs(path: str, *, after: str, before: str) -> str:
    """The text of a page from one phrase up to another, on one line."""
    text = " ".join((ROOT / path).read_text(encoding="utf-8").split())
    assert text.count(after) == 1
    start = text.index(after)
    return text[start : text.index(before, start)]


class TestThePagesPrintTheirFits:
    def test_the_diagnostics_guide_prints_the_quickstart_row(self, quickstart: Any) -> None:
        page = (ROOT / "docs/user-guide/assessment.md").read_text(encoding="utf-8")
        assert summary_row(page, "E-value") == summary_row(quickstart.assess().summary(), "E-value")

    def test_the_sensitivity_guide_prints_its_row_and_its_pair_rule(self, guide: Any) -> None:
        page = (ROOT / "docs/user-guide/sensitivity.md").read_text(encoding="utf-8")
        row = summary_row(guide.sensitivity.run_all().summary(), "E-value")
        assert summary_row(page, "E-value") == row
        evalue = guide.sensitivity.evalue()
        text = _paragraphs(
            "docs/user-guide/sensitivity.md",
            after="An E-value of 1 means",
            before="Some setups have no simulation study",
        )
        assert printed(r"both links below ([\d.]+),", text) == number_text(evalue.point, 1)
        assert printed(r"either link below about ([\d.]+) ", text) == number_text(
            evalue.risk_ratio, 1
        )
        assert printed(r"two links of ([\d.]+) each", text) == number_text(evalue.limit, 2)

    def test_the_readme_prints_this_fit(self, quickstart: Any) -> None:
        point = number_text(quickstart.sensitivity.evalue().point, 2)
        text = _paragraphs(
            "README.md", after="The assessment's E-value of", before="`effect.available_methods()`"
        )
        assert printed(r"E-value of ([\d.]+) is an approximate risk ratio", text) == point
        assert printed(r"tied equally strongly .* would need ([\d.]+) with each", text) == point
        assert "A weaker tie to one needs a stronger tie to the other." in text

    def test_the_quickstart_prints_this_fit_and_its_pairs(self, quickstart: Any) -> None:
        evalue = quickstart.sensitivity.evalue()
        ratio = evalue.risk_ratio
        text = _paragraphs(
            "docs/getting-started/quickstart.md",
            after="The E-value row asks the same question",
            before="[Sensitivity analysis](../user-guide/sensitivity.md)",
        )
        assert "the conclusion stands" not in text
        assert "tied equally strongly" in text and "approximate" in text
        assert printed(r"about ([\d.]+) to explain", text) == number_text(evalue.point, 1)
        assert printed(r"both ties below ([\d.]+),", text) == number_text(evalue.point, 1)
        assert printed(r"about ([\d.]+) here", text) == number_text(ratio, 2)
        assert printed(r"either tie below ([\d.]+),", text) == number_text(ratio, 2)
        assert printed(r"equal ties of about ([\d.]+) each", text) == number_text(evalue.limit, 2)
        # The unequal pair: the partner of a tie of 3 on the level set of the estimate.
        partner = ratio * (3.0 - 1.0) / (3.0 - ratio)
        assert factor(3.0, partner) == pytest.approx(ratio, rel=1e-12)
        assert printed(r"3 with one and about ([\d.]+) with the other", text) == number_text(
            partner, 1
        )
        # Ties that leave the estimate standing can still move the interval to the null.
        assert evalue.risk_ratio_ci[0] < factor(3.45, 3.45) < ratio

    def test_the_reference_limits_the_one_link_rule_to_a_single_factor(self) -> None:
        text = _paragraphs(
            "docs/technical-reference/validation-methods.md",
            after="### E-value ",
            before="VanderWeele (2010) assumes",
        )
        assert "For a single bounding factor and $RR>1$" in text
        assert "one with either association below $RR$" in text
        assert "One link below the risk ratio is not enough to rule it out." in text
        # The witness of the last line, at a ratio of 4: one link of 1.5 is below the ratio and
        # below its square root, and the product of the two arms' factors still passes it.
        assert factor(1.5, 9.0) * factor(10.0, 10.0) > 4.0
