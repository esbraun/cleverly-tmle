"""Unit-level checks of the sensitivity formulas.

The E-value and the omitted-variable-bias parameterisation both have published
reference values, so they are checked against those rather than against the
implementation.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly._summary.vocabulary import NOTE_TEXTS
from cleverly.assessment import _structural_sensitivity_rows
from cleverly.datasets import make_linear_ate
from cleverly.sensitivity import evalue_from_rr
from cleverly.sensitivity.evalue import EValue, _evalue_for_limit
from cleverly.sensitivity.omitted_variable import _confounding_strength


def _report(
    risk_ratio: float, interval: tuple[float, float], *, approximate: bool = False
) -> EValue:
    """An E-value built from a risk ratio and its interval, as ``evalue()`` builds one."""
    above = risk_ratio >= 1.0
    limit = _evalue_for_limit(interval[0] if above else interval[1], above_null=above)
    point = evalue_from_rr(risk_ratio)
    return EValue("rr", "risk ratio", risk_ratio, interval, point, limit, approximate)


class TestEValue:
    @pytest.mark.parametrize(
        "risk_ratio,expected",
        [
            (1.0, 1.0),
            (2.0, 3.4142135624),  # 2 + sqrt(2 * 1)
            (3.0, 5.4494897428),  # 3 + sqrt(3 * 2)
            (1.5, 2.3660254038),  # 1.5 + sqrt(1.5 * 0.5)
        ],
    )
    def test_matches_the_published_formula(self, risk_ratio: float, expected: float) -> None:
        assert evalue_from_rr(risk_ratio) == pytest.approx(expected, rel=1e-8)

    def test_is_symmetric_under_inversion(self) -> None:
        # A protective effect of 1/RR needs a confounder just as strong as a harmful
        # effect of RR, so the E-value must be invariant.
        for rr in (1.2, 2.0, 5.0):
            assert evalue_from_rr(rr) == pytest.approx(evalue_from_rr(1.0 / rr))

    def test_increases_with_effect_size(self) -> None:
        values = [evalue_from_rr(rr) for rr in (1.0, 1.5, 2.0, 4.0, 8.0)]
        assert values == sorted(values)

    def test_a_null_risk_ratio_needs_no_confounding(self) -> None:
        assert evalue_from_rr(1.0) == 1.0

    @pytest.mark.parametrize("edge", [0.0, np.inf])
    def test_an_edge_ratio_has_an_infinite_e_value(self, edge: float) -> None:
        # No finite confounder explains away a ratio of 0 or infinity (X176-F10).
        assert evalue_from_rr(edge) == np.inf

    @pytest.mark.parametrize("bad", [-1.0, np.nan])
    def test_invalid_input_is_refused(self, bad: float) -> None:
        with pytest.raises(ValueError, match="risk_ratio"):
            evalue_from_rr(bad)

    def test_a_limit_crossing_the_null_gives_one(self) -> None:
        # If the interval already includes 1, no unmeasured confounding is needed.
        assert _evalue_for_limit(0.9, above_null=True) == 1.0
        assert _evalue_for_limit(1.1, above_null=False) == 1.0

    def test_a_limit_away_from_the_null_uses_the_formula(self) -> None:
        assert _evalue_for_limit(2.0, above_null=True) == pytest.approx(evalue_from_rr(2.0))

    def test_summary_qualifies_equal_strength_and_allows_a_tradeoff(self) -> None:
        evalue = evalue_from_rr(2.0)
        assert evalue == pytest.approx(2.0 + np.sqrt(2.0))
        assert 3.0 < evalue < 4.0
        assert pytest.approx(2.0) == 3.0 * 4.0 / (3.0 + 4.0 - 1.0)
        report = EValue("rr", "risk ratio", 2.0, (1.5, 2.5), evalue, evalue_from_rr(1.5), False)
        summary = report.summary()
        assert summary.note("sensitivity_assumption").text == NOTE_TEXTS["assumption_evalue"]
        assert "taken as equal" in NOTE_TEXTS["assumption_evalue"]
        assert "Unequal strengths can trade off" in NOTE_TEXTS["assumption_evalue"]
        assert summary.reading == (
            "With equal links to the treatment and the outcome, an unmeasured confounder would "
            "need a risk ratio of 3.41 with each, beyond the measured covariates, to explain "
            "away the estimate, and 2.37 to move the interval to the null; a weaker link to one "
            "needs a stronger link to the other, and sensitivity.evalue(...).plot() draws the "
            "pairs."
        )

    @pytest.mark.parametrize(
        "risk_ratio,interval,trades",
        [
            (2.0, (1.5, 2.5), True),
            (0.5, (0.4, 0.7), True),
            # An E-value of 1 or infinity leaves no pair to trade, and its plot refuses.
            (1.0, (0.8, 1.2), False),
            (0.0, (0.0, 0.7), False),
        ],
    )
    def test_the_reading_trades_only_where_a_pair_exists(
        self, risk_ratio: float, interval: tuple[float, float], trades: bool
    ) -> None:
        reading = _report(risk_ratio, interval).summary().reading
        assert ("a weaker link to one needs a stronger link to the other" in reading) is trades
        assert (".plot() draws the pairs" in reading) is trades
        assert reading.endswith(".") and "{" not in reading

    @pytest.mark.parametrize("low,reached", [(1.5, True), (0.9, False)])
    def test_the_reading_says_whether_the_interval_reaches_the_null(
        self, low: float, reached: bool
    ) -> None:
        reading = _report(2.0, (low, 2.5)).summary().reading
        assert ("and 2.37 to move the interval to the null;" in reading) is reached
        assert ("and the interval already includes the null;" in reading) is not reached

    @pytest.mark.parametrize("approximate", [True, False])
    def test_the_reading_says_when_the_ratio_is_a_conversion(self, approximate: bool) -> None:
        reading = _report(2.0, (1.5, 2.5), approximate=approximate).summary().reading
        assert ("(approximate, because the effect was converted" in reading) is approximate

    def test_both_capability_rows_name_equal_strengths(self) -> None:
        frame, _ = make_linear_ate(n=300, seed=1)
        fitted = CausalStudy(
            frame,
            design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")),
        ).estimate(
            ATE(),
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            random_state=0,
        )
        (structural,) = [r for r in _structural_sensitivity_rows() if r.operation == "evalue"]
        for row in (fitted.sensitivity.capability("evalue"), structural):
            assert "equal-strength" in row.interpretation
            assert "minimum" not in row.interpretation


class TestConfoundingStrength:
    def test_matches_the_doubleml_parameterisation(self) -> None:
        # |rho| * sqrt(cf_y * cf_d / (1 - cf_d))
        cf_y, cf_d, rho = 0.04, 0.09, 0.8
        expected = 0.8 * np.sqrt(0.04 * 0.09 / 0.91)
        assert _confounding_strength(cf_y, cf_d, rho) == pytest.approx(expected)

    def test_zero_confounding_gives_zero_bias(self) -> None:
        assert _confounding_strength(0.0, 0.0, 1.0) == 0.0
        assert _confounding_strength(0.5, 0.0, 1.0) == 0.0
        assert _confounding_strength(0.0, 0.5, 1.0) == 0.0

    def test_grows_in_every_argument(self) -> None:
        base = _confounding_strength(0.03, 0.03, 1.0)
        assert _confounding_strength(0.06, 0.03, 1.0) > base
        assert _confounding_strength(0.03, 0.06, 1.0) > base
        assert _confounding_strength(0.03, 0.03, 0.5) < base

    def test_diverges_as_cf_d_approaches_one(self) -> None:
        # A confounder that fully determines treatment can produce unbounded bias: the
        # cf_d factor is sqrt(cf_d / (1 - cf_d)), so going from 0.5 to 0.99 multiplies
        # the bound by sqrt(99).
        near_one = _confounding_strength(0.03, 0.99, 1.0)
        half = _confounding_strength(0.03, 0.5, 1.0)
        assert near_one / half == pytest.approx(np.sqrt(99.0), rel=1e-9)
        assert _confounding_strength(0.03, 0.9999, 1.0) > 30.0 * half

    def test_is_finite_at_a_full_outcome_share(self) -> None:
        # cf_y is the share eta^2 in [0, 1], and Theorem 2 stays finite at eta^2 = 1. A
        # clipped benchmark gain of 1 is therefore a valid worst case for cf_y.
        assert _confounding_strength(1.0, 0.2, 1.0) == pytest.approx(np.sqrt(0.2 / 0.8))
        assert _confounding_strength(1.0, 0.2, 1.0) > _confounding_strength(0.99, 0.2, 1.0)

    def test_rho_sign_does_not_matter(self) -> None:
        assert _confounding_strength(0.03, 0.03, -1.0) == pytest.approx(
            _confounding_strength(0.03, 0.03, 1.0)
        )

    @pytest.mark.parametrize(
        "cf_y,cf_d,rho",
        [(-0.1, 0.03, 1.0), (1.01, 0.03, 1.0), (0.03, 1.0, 1.0), (0.03, 0.03, 1.5)],
    )
    def test_out_of_range_parameters_are_refused(
        self, cf_y: float, cf_d: float, rho: float
    ) -> None:
        with pytest.raises(ValueError):
            _confounding_strength(cf_y, cf_d, rho)
