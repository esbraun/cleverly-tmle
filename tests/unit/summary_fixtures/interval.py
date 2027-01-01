"""Coverage in the fitted population and at changed risks."""

from sklearn.dummy import DummyClassifier

from tests.unit.summary_fixtures import Case
from tests.unit.test_interval_check import _data, _fit


def _comparison():
    return _fit(_data()).check_interval(n_draws=2, random_state=5)


def _omitted():
    data = _data()
    fit = _fit(data, ("ey1",), outcome_learner=DummyClassifier(strategy="most_frequent"))
    return fit.check_interval(n_draws=2, random_state=5)


def _numbers(check, text):
    assert f"{check.estimate:.3f} ({check.interval[0]:.3f} to {check.interval[1]:.3f})" in text
    for group in check.groups:
        assert f"{group.people} {group.expected:.2f} {group.followers} {group.events}" in " ".join(
            text.split()
        )
    for row in check.rows:
        low, high = row.coverage_range
        risks = " ".join(f"{r:.2f}" for r in row.group_risks)
        coverage = (
            f"{row.coverage:.1%} ({100 * low:.1f} to {100 * high:.1f})"
            if row.shown
            else "none shown"
        )
        line = f"{risks} {row.truth:.3f} {coverage} {row.shown} {row.failed} {row.withheld}"
        if any(r.failed or r.withheld for r in check.rows):
            line += f" {row.coverage_all:.1%}"
        assert line in " ".join(text.split())


FIXTURES = {
    "omitted": Case(_omitted, fidelity=_numbers, sectioned=False),
    "comparison": Case(_comparison, fidelity=_numbers, sectioned=False),
}
