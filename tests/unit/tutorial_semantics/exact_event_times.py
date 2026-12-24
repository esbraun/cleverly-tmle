"""The reviewed semantic callback for ``docs/examples/exact-event-times``.

``tests/unit/test_documentation_runtime.py`` runs the tutorial at its documented size and
passes the resulting namespace to :func:`check`, and the slow tier adds :func:`check_refits`.
Each assertion pins a reading the prose makes about this draw.  A relation on one draw certifies
no method.  The true values come from :func:`cleverly.datasets.exact_readmission_truth`, whose
own test (``tests/unit/test_datasets_exact_times.py``) checks them against a Monte Carlo draw of
the potential event times.  The repeated-draw numbers the readings quote come from the page's
probe, ``reviews/notebook-review/probes/exact-event-times``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from cleverly.datasets import (
    exact_readmission_protocol,
    exact_readmission_truth,
    longitudinal_navigation_protocol,
    make_exact_readmission,
)
from cleverly.survival.result import continuous_bootstrap_support
from tests.documents import ROOT
from tests.unit.tutorial_semantics import (
    EXAMPLES,
    assert_protocol_recorded,
    changed_fields,
    covers,
)

#: The refit cells the rule derives from this notebook today, in notebook order.  A change here is
#: a change in what the fast gate skips, so it shows in the diff of the pull request that causes it.
REFIT_CELLS = ("refutation", "bootstrap")

NOTEBOOK = EXAMPLES / "exact-event-times.ipynb"

_PROBE = ROOT / "reviews/notebook-review/probes/exact-event-times"
_SUMMARY = "reviews/notebook-review/probes/exact-event-times/summary.log"

#: Decimals the readings write that no stored output prints, each with its source.
UNPRINTED_DECIMALS = {
    "0.0339": f"mean SE of the month-3 readmission difference, 100 draws: {_SUMMARY}",
    "0.0326": f"SD of the month-3 readmission difference, 100 draws: {_SUMMARY}",
}

#: The lines of the probe summary the readings quote.
_QUOTED = (
    "two ate_regimen[offered vs not offered, readmission @ t=3]: truth -0.2125, bias 0.0007",
    "emp SD 0.0326, mean SE 0.0339, SE/SD 1.04",
    "one risk_regimen[offered @ t=3]: truth 0.2357",
)

#: The probe row whose coverage the deaths reading quotes ("97 times"), and that coverage.
_ONE_OFFERED = ("one risk_regimen[offered @ t=3]:", "coverage 0.970")

#: Decimals a reading quotes from a code cell outside its own section, by reading cell, then
#: literal, then the code cell that prints it.
NARRATION_SOURCES: dict[str, dict[str, str]] = {"plan": {"1.5": "data"}}

READMISSION_3 = "ate_regimen[offered vs not offered, readmission @ t=3]"
DEATH_3 = "ate_regimen[offered vs not offered, death @ t=3]"


def _check_data(namespace: dict[str, Any]) -> None:
    frame, truth = namespace["frame"], namespace["truth"]
    fresh, fresh_truth = make_exact_readmission(n=1_000, seed=2026)
    pd.testing.assert_frame_equal(frame, fresh, check_exact=True)
    assert truth == fresh_truth == exact_readmission_truth((1.5, 3.0), restricted_horizons=(3.0,))
    assert list(frame.columns) == ["time", "event", "offered", "risk_score"]


def _check_association(namespace: dict[str, Any]) -> None:
    frame, truth = namespace["frame"], namespace["truth"]
    means = frame.groupby("offered")["risk_score"].mean()
    # "Offered patients had a higher risk score".
    assert means[1] > means[0]
    simple = {}
    for code, cause in ((1, "readmission"), (2, "death")):
        recorded = frame["event"].eq(code) & frame["time"].le(3.0)
        shares = recorded.groupby(frame["offered"]).mean()
        simple[cause] = shares[1] - shares[0]
    # "far smaller in size than the true -0.2125" and "larger than the true -0.0586".
    assert truth[READMISSION_3] < simple["readmission"] < 0.0
    assert simple["death"] < truth[DEATH_3] < 0.0


def _check_fit(namespace: dict[str, Any]) -> None:
    protocol, result, truth = namespace["protocol"], namespace["result"], namespace["truth"]
    # "By month 1.5 about half of the recorded events had happened, and by month 3 about three
    # quarters".
    first, second = namespace["shares"]
    assert 0.45 < first < 0.55 and 0.70 < second < 0.80
    assert protocol == exact_readmission_protocol()
    assert changed_fields(protocol, longitudinal_navigation_protocol()) == {
        "time_zero",
        "treatment_strategies",
        "treatment_versions",
        "outcome",
        "horizon",
        "intercurrent_event_handling",
        "assumption_rationale",
    }
    assert_protocol_recorded(NOTEBOOK, "protocol", protocol, result)
    table = result.to_frame().set_index("estimand")
    # "Each label reads supported" and "each interval contains its value", for every printed row.
    printed = [name for name in table.index if name.startswith(("cif_regimen", "ate_regimen"))]
    assert len(printed) == 12
    for name in printed:
        assert table.loc[name, "support"] == "supported"
        assert covers(result[name].ci, truth[name])
    # The band "reads experimental".
    assert result.simultaneous.support.label == "experimental"
    # "The data cannot tell whether it changes death by month 3": the interval holds 0 and the
    # true fall alike.
    death = result[DEATH_3]
    assert covers(death.ci, 0.0) and covers(death.ci, truth[DEATH_3]) and truth[DEATH_3] < -0.05
    # The restricted means and the ratio.
    for name in ("gained", "saved", "ratio"):
        estimate = namespace[name]
        assert estimate.support.label == "supported"
        assert covers(estimate.ci, truth[estimate.name])


def _check_assessment(namespace: dict[str, Any]) -> None:
    checks = namespace["checks"].set_index("check")["status"]
    assert checks["score_equations"] == "passed"
    for name in ("omitted_confounding", "marginal_bounds", "missingness"):
        assert checks[name] == "unavailable"
    support = namespace["support"]
    assert support.bounded_share == 0.0


def _check_sensitivity(namespace: dict[str, Any]) -> None:
    evalue = namespace["evalue"]
    assert evalue.point > evalue.limit > 1.0
    assert evalue.limit_descriptive


def _check_deaths(namespace: dict[str, Any]) -> None:
    one, result = namespace["one_event_result"], namespace["result"]
    death_free, truth = namespace["death_free"], namespace["truth"]
    assert death_free == exact_readmission_truth((1.5, 3.0), death_prevented=True)
    for plan in ("offered", "not offered"):
        shortcut = one[f"risk_regimen[{plan} @ t=3]"]
        both = result[f"cif_regimen[{plan}, readmission @ t=3]"]
        # "The shortcut is larger".
        assert shortcut.psi > both.psi
        assert (
            death_free[f"risk_regimen[{plan} @ t=3]"]
            > truth[f"cif_regimen[{plan}, readmission @ t=3]"]
        )
    # "the lower end ... sits just above its true value": within a hundredth, whichever side it falls.
    assert (
        abs(one["risk_regimen[offered @ t=3]"].ci[0] - death_free["risk_regimen[offered @ t=3]"])
        < 0.01
    )
    assert covers(
        one["risk_regimen[not offered @ t=3]"].ci, death_free["risk_regimen[not offered @ t=3]"]
    )


def _check_hook() -> None:
    # "It still reads experimental": the in-sample study ran, and the label waits on the theorem
    # it rests on.  When a label changes, this fails and the lesson's reading changes with it.
    for cross_fitted in (False, True):
        support = continuous_bootstrap_support(kind="bootstrap", cross_fitted=cross_fitted)
        assert support.label == "experimental"


def _check_probe() -> None:
    summary = (_PROBE / "summary.log").read_text()
    for line in _QUOTED:
        assert line in summary, line
    row, coverage = _ONE_OFFERED
    assert coverage in next(line for line in summary.splitlines() if line.startswith(row))


def check(namespace: dict[str, Any]) -> None:
    _check_data(namespace)
    _check_association(namespace)
    _check_fit(namespace)
    _check_assessment(namespace)
    _check_sensitivity(namespace)
    _check_deaths(namespace)
    _check_hook()
    _check_probe()


def _check_bootstrap(namespace: dict[str, Any]) -> None:
    """The lesson "A second interval from resampled patients" under "Go deeper"."""
    in_sample, result = namespace["in_sample"], namespace["result"]
    # "None of the 500 refits failed".
    assert in_sample.bootstrap_status == "ran"
    assert in_sample.bootstrap.n_requested == 500 and in_sample.bootstrap.n_failed == 0
    differences = [
        in_sample[f"ate_regimen[offered vs not offered, {cause} @ t={month}]"]
        for cause in ("readmission", "death")
        for month in (1.5, 3)
    ]
    table = in_sample.to_frame().set_index("estimand")
    for estimate in differences:
        # The usual intervals read supported; "It still reads experimental".
        assert estimate.support.label == "supported"
        assert estimate.bootstrap.support.label == "experimental"
        assert estimate.bootstrap.interval == "percentile"
        assert len(in_sample.bootstrap.draws[estimate.name]) == 500
        # "The two intervals nearly agree": each bootstrap limit within 0.015 of the usual one,
        # and the bootstrap SE within a quarter of the usual one.
        usual, resampled = estimate.ci, estimate.bootstrap.ci
        assert max(abs(usual[0] - resampled[0]), abs(usual[1] - resampled[1])) < 0.015
        ratio = table.loc[estimate.name, "bootstrap_std_err"] / estimate.std_error
        assert 0.8 < ratio < 1.25
    # A nonzero witness: the bootstrap interval is not the usual one under another name.  The
    # stored gap is 0.012, at the readmission difference by month 1.5.
    assert max(abs(e.ci[1] - e.bootstrap.ci[1]) for e in differences) > 0.005
    # "The estimates differ slightly from the main fit's".
    moved = abs(in_sample[READMISSION_3].psi - result[READMISSION_3].psi)
    assert 0.0 < moved < 0.01
    # "both keep the readmission difference by month 3 below zero".
    readmission = differences[1]
    assert readmission.ci[1] < 0 and readmission.bootstrap.ci[1] < 0


def check_refits(namespace: dict[str, Any]) -> None:
    _check_bootstrap(namespace)
    frame = namespace["refutation"].to_frame().set_index("test")
    # "no pass or fail": the study's fits had three target times and no restricted mean.
    assert frame.loc["placebo", "verdict"] == "descriptive"
    assert frame.loc["subset", "verdict"] == "descriptive"
    # "the refits spread less than the standard error predicts".
    assert frame.loc["subset", "statistic"] < 1.0
    # "the noise column barely moves the estimate", with no pass or fail.
    assert frame.loc["random_common_cause", "verdict"] not in ("passed", "failed")
    assert abs(frame.loc["random_common_cause", "statistic"]) < 0.5
