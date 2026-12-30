"""The reviewed semantic callback for ``docs/examples/discharge-to-readmission``.

``tests/unit/test_documentation_runtime.py`` runs the tutorial at its documented size and
passes the resulting namespace to :func:`check`, and the slow tier adds :func:`check_refits`.
Each assertion pins a reading the prose makes about this draw.  A relation on one draw certifies
no method; the repeated-sampling numbers the prose quotes come from the committed review probe,
which :func:`_check_probe_log` reads.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from tests.unit.tutorial_semantics import (
    EXAMPLES,
    ROOT,
    assert_protocol_recorded,
    assert_weights_lesson,
    cap_moves,
    changed_fields,
    covers,
    figure_title,
)

#: The refit cells the rule derives from this notebook today, in notebook order.  A change here is
#: a change in what the fast gate skips, so it shows in the diff of the pull request that causes it.
REFIT_CELLS = ("refute", "refute-generated", "simulated-confounding")


NOTEBOOK = EXAMPLES / "discharge-to-readmission.ipynb"

_PROBE_NAME = "reviews/notebook-review/probes/discharge-to-readmission/probe.log"
_PROBE = ROOT / _PROBE_NAME

#: Decimals the readings quote from the committed review probe, which no cell prints.
UNPRINTED_DECIMALS = dict.fromkeys(
    ("-0.1294", "-0.1556", "0.9600", "0.9915", "0.7131"),
    f"a value of the review probe log, {_PROBE_NAME}",
)


#: Decimals a reading quotes from a code cell outside its own section, by reading cell, then
#: literal, then the code cell that prints it (tests.unit.tutorial_semantics.narration_scopes).
NARRATION_SOURCES: dict[str, dict[str, str]] = {
    "assessment-reading": {"0.01": "estimate"},
    "method-evidence": {"-0.1539": "data"},
    "interpret": {"2.15": "evalue", "4.1": "sensitivity"},
}

#: Decimals a reading writes in another form than the cell prints them.
DERIVED_DECIMALS = {"team-models-reading: 16.1": ("team-models", "0.161", "percent")}


def _check_probe_log() -> None:
    """Each quoted probe number appears in the committed probe log, in its line."""
    text = _PROBE.read_text(encoding="utf-8")
    lines = {
        "-0.1294": "simple difference: mean -0.1294",
        "-0.1556": "fitted difference: mean -0.1556",
        "0.9600": "coverage 0.9600",
        "0.9915": "teams declared: mean -0.1296, SD 0.0258, mean SE 0.0256, SE over SD 0.9915",
        "0.7131": "SE over SD 0.7131",
    }
    for literal, line in lines.items():
        assert literal in UNPRINTED_DECIMALS
        assert line in text, f"{line!r} is not in {_PROBE_NAME}"
    # "the team interval contained the true value in about 95% of them and the independent one in
    # only 83%".
    assert "SE over SD 0.9915, coverage 0.9525" in text
    assert "SE over SD 0.7131, coverage 0.8275" in text
    assert round(100 * 0.9525) == 95 and round(100 * 0.8275) == 83
    # "about a sixth of the effect short, and more data would not remove that gap": the bias of
    # the simple difference is a sixth of the true value, and the fitted difference has almost none.
    assert "bias 0.0246" in text and "true value -0.1539" in text
    assert 0.14 < 0.0246 / 0.1539 < 0.19
    assert "bias -0.0017" in text


def _check_data(namespace: dict[str, Any]) -> None:
    frame, truth, known = namespace["frame"], namespace["truth"], namespace["known"]
    assert frame.shape == (2_000, 5)
    assert list(frame.columns) == ["lives_alone", "prior_admissions", "offer", "readmitted", "day"]
    assert set(frame["prior_admissions"]) == {0.0, 1.0, 2.0, 3.0}
    # "such as 9.3 for row 1"; the other head rows are a dropout after day 30 and two patients
    # who reached day 90 without a readmission.
    assert frame.loc[1, "readmitted"] == 1 and frame.loc[1, "day"] == pytest.approx(9.3, abs=0.05)
    assert frame.loc[2, "readmitted"] == 0 and frame.loc[2, "day"] == 30.0
    for row in (0, 3):
        assert frame.loc[row, "readmitted"] == 0 and frame.loc[row, "day"] == 90.0
    # Every censoring time sits on a check day, which the grid requires.
    censored = frame.loc[frame["readmitted"].eq(0), "day"]
    assert set(censored) <= set(namespace["checks"])
    left = frame["readmitted"].eq(0) & frame["day"].lt(90.0)
    assert int(left.sum()) == 275
    for day, k in namespace["horizons"].items():
        row = known.set_index("day").loc[day]
        assert row["difference"] == truth[f"ate_regimen[arm1 vs arm0 @ t={k}]"]
        assert row["offered"] - row["not_offered"] == pytest.approx(row["difference"], abs=1e-12)


def _check_association(namespace: dict[str, Any]) -> None:
    frame, known, naive = namespace["frame"], namespace["known"], namespace["naive"]
    means = frame.groupby("offer")[["lives_alone", "prior_admissions"]].mean()
    # "Offered patients more often lived alone ... and had more prior admissions".
    assert (means.loc[1.0] > means.loc[0.0]).all()
    # "which pulls the simple difference toward zero" at every day, on this draw.
    for day, value in naive.items():
        assert known.set_index("day").loc[day, "difference"] < value < 0.0


def _check_first_fit(namespace: dict[str, Any]) -> None:
    from cleverly.datasets import navigation_protocol

    protocol, result = namespace["protocol"], namespace["result"]
    assert changed_fields(protocol, navigation_protocol()) == {
        "outcome",
        "horizon",
        "intercurrent_event_handling",
    }
    assert_protocol_recorded(NOTEBOOK, "protocol", protocol, result)
    assert namespace["design"].grid == (15.0, 30.0, 60.0, 90.0)
    # "Every row reads experimental (note [1])": the study scored the difference at its last check.
    for name in result.to_frame()["estimand"]:
        support = result[name].support
        assert support.label == "experimental" and support.row == "G14.continuous_time"
    assert result.data.n_times == 4 and result.data.treatment_held
    assert figure_title(namespace["risk_fig"]) == "Risk over time"

    differences, rows = namespace["differences"], namespace["rows"]
    previous = 0.0
    for day, row in zip(namespace["horizons"], rows, strict=True):
        difference = differences[day]
        # "lowers readmission at every check ... and no interval comes near zero".
        assert difference.ci[1] < -0.05
        assert difference.psi < previous
        previous = difference.psi
        # At a glance: "each interval contains its true value".
        assert covers(difference, row["true_difference"])
        names = [namespace["risk"]("offered", day), namespace["risk"]("not offered", day)]
        assert difference.psi == pytest.approx(
            result[names[0]].psi - result[names[1]].psi, abs=1e-12
        )
    # "the fitted day-90 difference lies farther from the truth than the simple one, though inside
    # its interval".
    day90, true90 = differences[90.0], rows[-1]["true_difference"]
    assert abs(day90.psi - true90) > abs(namespace["naive"][90.0] - true90)
    assert covers(day90, true90)


def _check_assessment(namespace: dict[str, Any]) -> None:
    assessment, support = namespace["assessment"], namespace["support"]
    assert not assessment.attention
    ledger = assessment.to_frame().set_index("check")["status"]
    assert ledger["score_equations"] == "passed"
    # "The largest weight is 4.3, among the patients not offered in the last interval".  Node 4
    # is the interval from day 60 to day 90; `n_followed` counts the patients at risk entering it.
    top = support.loc[support["max_weight"].idxmax()]
    assert top["regimen"] == "not offered" and top["time"] == 4
    assert round(float(top["max_weight"]), 1) == 4.3
    assert (support["share_truncated"] == 0.0).all()
    assert namespace["ratio"] >= 0.915
    frame = namespace["frame"]
    # "515 offered patients were still in follow-up and not yet readmitted when the last interval
    # ... began".
    last = support[support["regimen"].eq("offered") & support["time"].eq(4)]["n_followed"]
    assert set(last) == {515} == {int((frame["offer"].eq(1) & frame["day"].gt(60.0)).sum())}
    assert bool(support["converged"].all())


def _check_teams(namespace: dict[str, Any]) -> None:
    from cleverly.datasets import longitudinal_navigation_protocol

    teams, team_truth = namespace["teams"], namespace["team_truth"]
    assert teams.shape == (4_000, 9)
    assert teams["team"].nunique() == 100 and teams.groupby("team").size().eq(40).all()
    # "as in row 2"; "Row 3 left follow-up between day 30 and day 90".
    assert teams.loc[2, "readmitted_30"] == 1 and teams.loc[2, "readmitted_90"] == 1
    assert teams.loc[3, "followed_30"] == 1 and teams.loc[3, "followed_90"] == 0
    assert math.isnan(teams.loc[3, "readmitted_90"])

    team_protocol, team_result = namespace["team_protocol"], namespace["team_result"]
    assert changed_fields(team_protocol, longitudinal_navigation_protocol()) == {
        "treatment_strategies",
        "treatment_versions",
        "outcome",
        "horizon",
        "intercurrent_event_handling",
        "assumption_rationale",
    }
    assert_protocol_recorded(NOTEBOOK, "team-identify", team_protocol, team_result)

    clustered, independent = namespace["clustered"], namespace["independent"]
    truth = team_truth["ate_regimen[always vs never]"]
    assert namespace["team_target_truth"] == truth
    assert clustered.support.label == "supported" and clustered.support.row == "G05.cross_fitted"
    assert independent.support.label == "supported" and independent.support.row == "G02"
    assert team_result.data.cluster is not None and len(np.unique(team_result.data.cluster)) == 100
    # "each interval contains its true value", and the effect is clear of zero.
    assert covers(clustered, truth) and clustered.ci[1] < 0.0
    # "nearly the same estimate, but the independent fit's standard error is 0.72 times".
    assert independent.psi == pytest.approx(clustered.psi, abs=0.002)
    assert round(namespace["se_ratio"], 2) == 0.72
    low, high = independent.ci
    assert clustered.ci[0] < low and high < clustered.ci[1]
    # "The weight check still finds nothing that needs attention, no patient at the floor, and
    # every group worth at least 64.3% of its size."
    assert not namespace["team_assessment"].attention
    team_support = namespace["team_support"]
    assert (team_support["share_truncated"] == 0.0).all()
    assert round(namespace["team_ratio"], 3) == 0.643
    # "The largest weight, 58.2 among patients who got neither".
    top = team_support.loc[team_support["max_weight"].idxmax()]
    assert top["regimen"] == "neither" and round(float(top["max_weight"]), 1) == 58.2
    assert namespace["largest"].idxmax() == "neither"
    _check_few_teams(namespace)


def _check_few_teams(namespace: dict[str, Any]) -> None:
    """ "With fewer than 40 teams the interval widens ..., and with very few teams `cleverly`
    labels it experimental or reports none".  On this contrast the floor is 5 teams, and the
    t reference starts at 3.  The page's own five-fold method labels 5 teams experimental and
    refuses 4, which make four folds at most.  In sample, 3 teams are experimental and 2 give no
    interval."""
    from dataclasses import replace

    from cleverly import CausalStudy, CrossFitting, RegimeContrast
    from cleverly._inference_status import (
        CLUSTER_INTERVAL_FLOORS,
        FEW_CLUSTER_THRESHOLD,
        MINIMUM_T_REFERENCE_CLUSTERS,
    )
    from cleverly.exceptions import CapabilityError, MethodConfigurationError

    assert FEW_CLUSTER_THRESHOLD == 40 and MINIMUM_T_REFERENCE_CLUSTERS == 3
    assert CLUSTER_INTERVAL_FLOORS["ltmle_cross_fitted"] == 5
    teams, target = namespace["teams"], namespace["target"]
    method = namespace["team_method"]
    in_sample = replace(method, cross_fitting=CrossFitting(enabled=False))

    def first_teams(count: int, chosen: Any) -> Any:
        study = CausalStudy(teams[teams["team"] < count], design=namespace["team_design"])
        contrast = RegimeContrast(namespace["schedules"], reference="neither")
        return study.identify(contrast).estimate(method=chosen)[target]

    with pytest.raises(MethodConfigurationError, match="one split of 4 folds"):
        first_teams(4, method)
    for estimate in (first_teams(5, method), first_teams(3, in_sample)):
        assert estimate.support.label == "experimental" and estimate.std_error > 0
    with pytest.raises(CapabilityError, match="fewer than 3 effective clusters"):
        first_teams(2, in_sample).std_error  # noqa: B018


def _check_evalue(namespace: dict[str, Any]) -> None:
    bound, result, risk = namespace["bound"], namespace["result"], namespace["risk"]
    offered, not_offered = (result[risk(plan, 90.0)].psi for plan in ("offered", "not offered"))
    # "the offered risk is 0.714 times the not-offered risk"; "2.15 ... and 1.87".
    assert bound.scale == "risk ratio" and not bound.approximate
    assert bound.risk_ratio == pytest.approx(offered / not_offered, rel=1e-9)
    assert round(bound.risk_ratio, 3) == 0.714
    assert round(bound.point, 2) == 2.15 and round(bound.limit, 2) == 1.87
    # The limit is the interval end nearest no effect, which a ratio below 1 puts at the top.
    assert bound.risk_ratio_ci[1] < 1.0 and bound.limit < bound.point
    # "the missing confounder does not change who leaves follow-up"; "read it as a description".
    assert "does not affect censoring" in bound.note
    assert "read it as descriptive" in str(bound.summary())
    # "0.714 times ... (95% CI 0.650 to 0.784)"; the ratio "reads `experimental`".
    ratio = namespace["risk_ratio"]
    assert ratio.psi == pytest.approx(bound.risk_ratio, rel=1e-9)
    assert ratio.ci[1] == pytest.approx(bound.risk_ratio_ci[1], rel=1e-9)
    assert round(ratio.ci[0], 3) == 0.650 and ratio.support.label == "experimental"


def _check_sensitivity(namespace: dict[str, Any]) -> None:
    from cleverly import RegimeContrast
    from cleverly.exceptions import CapabilityError
    from cleverly.sensitivity import ConfounderStrengthGrid

    # "because about half the patients were offered".
    assert 0.4 < namespace["frame"]["offer"].mean() < 0.6
    # "The replay refuses the team fit"; the refusal comes before any draw or refit.
    with pytest.raises(CapabilityError, match=r"simulated_confounding(.|\n)*has no outcome"):
        namespace["team_result"].sensitivity.simulated_confounding(
            namespace["target"],
            grid=ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0,)),
            latent_level="cluster",
        )
    # "no check yet for a missing cause of dropout on either fit (the ledger's `missingness` and
    # `tipping_gamma` rows are unavailable)".
    for fit in (namespace["result"], namespace["team_result"]):
        status = fit.assess().to_frame().set_index("check")["status"]
        assert status["missingness"] == "unavailable" and status["tipping_gamma"] == "unavailable"
    # "A time-to-event fit takes none yet": the refusal comes before any refit.
    survival_fit = (
        namespace["study"]
        .identify(RegimeContrast(namespace["plans"], reference="not offered", horizons=(90.0,)))
        .estimate(method=namespace["method"])
    )
    with pytest.raises(CapabilityError, match="negative-control outcome on a survival"):
        survival_fit.diagnostics.refute(
            estimand="ate_regimen[offered vs not offered @ t=4]",
            tests=("negative_control_outcome",),
            negative_control_outcome=np.zeros(len(namespace["frame"])),
            n_replicates=2,
        )
    moves = namespace["moves"]
    by_name = {(move["fit"], move["left out"]): move["move in SEs"] for move in moves}
    # "Leaving out discharge_risk moves the team estimate ... 4.1 standard errors"; "Every other
    # move is under one standard error, and in the first program the larger one is ... for
    # prior_admissions".
    assert by_name["team program", "discharge_risk"] > 4.0
    others = [abs(v) for k, v in by_name.items() if k != ("team program", "discharge_risk")]
    assert max(others) < 1.0
    first = {k[1]: v for k, v in by_name.items() if k[0] == "first program"}
    assert max(first, key=lambda name: abs(first[name])) == "prior_admissions"


def check(namespace: dict[str, Any]) -> None:
    """Pin the readings of the two fits on their seeded draws."""
    _check_probe_log()
    _check_data(namespace)
    _check_association(namespace)
    _check_first_fit(namespace)
    _check_assessment(namespace)
    _check_evalue(namespace)
    _check_teams(namespace)
    _check_sensitivity(namespace)
    _check_weights_lesson(namespace)
    _check_overlap(namespace)
    _check_team_models(namespace)
    _check_restricted(namespace)


def _check_overlap(namespace: dict[str, Any]) -> None:
    """The overlap figure and the offer model's numbers beside it."""
    offer_model, lowest = namespace["offer_model"], namespace["lowest"]
    assert offer_model["role"] == "treatment" and round(float(offer_model["auc"]), 2) == 0.64
    # "the smallest is 0.233, one over the largest weight".
    assert round(float(lowest.min()), 3) == 0.233
    assert lowest.idxmin() == "not offered"
    assert [text for text in namespace["below"] if "below" in text] == ["0% below", "0% below"]
    assert figure_title(namespace["overlap_fig"]) == "Predicted probability of treatment, by group"


def _check_team_models(namespace: dict[str, Any]) -> None:
    """Out-of-fold model checks of the team fit, the unpenalized witness, and the team count."""
    models = namespace["team_models"]
    assert set(models["evaluation"]) == {"out_of_fold"}
    # One treatment row per decision time; (role, time) alone is not unique, because the
    # outcome has a row per regimen at time 2.
    slopes = models[models["role"].eq("treatment")].set_index("time")["calibration_slope"]
    # "The treatment models calibrate (slopes 1.00 at both decisions)".
    assert slopes.index.is_unique
    assert all(round(float(slopes[t]), 2) == 1.00 for t in (1, 2))
    # "the censoring slopes ... sit within about one standard error of 1".
    censoring = models[models["role"].eq("censoring")]
    gap = (censoring["calibration_slope"] - 1).abs() / censoring["calibration_slope_se"]
    assert (gap < 1.0).all()
    # "slopes of 1.30 and 1.28": the outcome predictions are too compressed.
    outcome = models[models["role"].eq("outcome")]["calibration_slope"]
    assert sorted(outcome) == pytest.approx([1.28, 1.30], abs=0.006)
    # The witness: "With almost no penalty the slopes fall to 0.98 and 0.97, and the estimate
    # moves from -0.1319 to -0.1317".
    assert sorted(namespace["loose_slopes"]) == pytest.approx([0.97, 0.98], abs=0.006)
    assert namespace["loose_estimate"].psi == pytest.approx(-0.1317, abs=6e-5)
    assert abs(namespace["loose_estimate"].psi - namespace["clustered"].psi) < 0.001
    # "every patient readmitted by day 30, 16.1% of the day-90 rows, is readmitted by day 90".
    early = namespace["early"]
    assert early.loc[early["readmitted_30"].eq(1), "readmitted_90"].eq(1).all()
    assert round(float(early["readmitted_30"].mean()), 3) == 0.161
    # "26.9 effective teams of 100", below the 100 / 3 of normally spread team totals.
    row = namespace["team_influence"].iloc[0]
    assert row["n"] == 100 and round(float(row["kish"]), 1) == 26.9 and row["kish"] < 100 / 3


def _check_restricted(namespace: dict[str, Any]) -> None:
    """Readmission-free days on the grid and on exact days, and the hazard fit."""
    grid_days, exact_days = namespace["grid_days"], namespace["exact_days"]
    plans = ("offered", "not offered")
    grid = [grid_days.rmst(plan, 90.0).psi for plan in plans]
    exact = [exact_days.rmst(plan, 90.0).psi for plan in plans]
    assert [round(v, 2) for v in grid] == [73.53, 65.78]
    assert [round(v, 2) for v in exact] == [68.28, 58.32]
    # The grid adds days to each plan, more to the plan with more readmissions, so the gain shrinks.
    assert grid[0] > exact[0] and grid[1] > exact[1]
    assert grid[1] - exact[1] > grid[0] - exact[0]
    assert round(grid[0] - grid[1], 2) == 7.75 and round(exact[0] - exact[1], 2) == 9.96
    # Each grid mean exceeds the exact one by less than the longest gap between checks (30 days).
    assert all(0 < g - e < 30 for g, e in zip(grid, exact, strict=True))
    for days_fit in (grid_days, exact_days):
        assert all(days_fit.rmst(plan, 90.0).support.label == "experimental" for plan in plans)
    # "Both fits estimate the same risks: by day 90 they differ only in the fourth decimal".
    for grid_risk, exact_risk in zip(
        namespace["grid_risks"], namespace["exact_risks"], strict=True
    ):
        assert abs(grid_risk - exact_risk) < 0.001
    # The hazard fit "cannot fall", agrees to 0.0003, and reads experimental for its options;
    # isotonic moves none.
    hazard, both = namespace["hazard_result"], namespace["both"]
    assert float((both["hazard fit"] - both["default"]).abs().max()) == pytest.approx(
        3e-4, abs=6e-5
    )
    for plan in plans:
        values = [hazard[namespace["risk"](plan, day)].psi for day in namespace["horizons"]]
        assert values == sorted(values)
    support = hazard[both.index[0]].support
    assert support.label == "experimental" and "one_step" in support.reason
    assert len(namespace["projected"].isotonic_moves) == 0


def _check_surface(namespace: dict[str, Any]) -> None:
    """The made-up confounder surface on the first program's day-90 difference."""
    surface, day90_name = namespace["surface"], namespace["day90_name"]
    assert surface.estimand == day90_name and surface.complete and not surface.failures
    assert surface.held_decision and surface.root_seed == 41
    # The one treatment column gives each cell a one-entry tuple of treatment strengths.
    cells = {(*cell.treatment_strength, cell.outcome_strength): cell for cell in surface.cells}
    assert len(cells) == 12
    # "With both strengths at 0 the estimate is the original -0.1753".
    anchor = cells[0.0, 0.0]
    assert anchor.estimate == pytest.approx(namespace["contrast_fit"][day90_name].psi, abs=1e-12)
    assert round(anchor.estimate, 4) == -0.1753
    # "in every cell the hidden value's correlation with the offer stays at 0.0207 or below".
    associations = [abs(cell.induced_treatment_association[0]) for cell in cells.values()]
    assert round(max(associations), 4) == 0.0207
    # "0.1897 for `lives_alone` and 0.2147 for `prior_admissions`", on the outcome axis's scale.
    calibration = surface.calibration_frame().set_index(["covariate", "role"])["strength"]
    assert round(calibration["lives_alone", "outcome"], 4) == 0.1897
    assert round(calibration["prior_admissions", "outcome"], 4) == 0.2147
    methods = surface.calibration_frame().set_index("role")["method"]
    assert all("log-odds per standard deviation" in m for m in methods.loc[["outcome"]])
    # "The treatment rows measure something else, the share of predicted offers that change".
    assert all("class-prediction change" in m for m in methods.loc[["treatment"]])
    # "A hidden cause of readmission that strong (0.2) moves the estimate by 0.0011, and one five
    # times stronger (1.0) moves it to -0.1392".
    assert round(cells[0.0, 0.2].displacement, 4) == 0.0011
    assert round(cells[0.0, 1.0].estimate, 4) == -0.1392
    # "Flipping the recorded offer of 20% of patients moves it to -0.0848, and no cell reaches zero".
    assert round(cells[0.2, 0.0].estimate, 4) == -0.0848
    assert max(cell.estimate for cell in cells.values()) < 0.0
    # "at outcome strength 1.0, about 36% of the replayed readmissions are new ones ..., and about
    # 5% of the replayed patient-checks fall after a patient's last check".
    for treatment in (0.0, 0.1, 0.2):
        cell = cells[treatment, 1.0]
        assert round(100 * cell.new_event_share) == 36
        assert round(100 * cell.extended_share) == 5


def check_refits(namespace: dict[str, Any]) -> None:
    """The made-up confounder surface, and the refutation and generated-outcome refits."""
    contrast_fit, day90_name = namespace["contrast_fit"], namespace["day90_name"]
    day90 = namespace["day90"]
    # The typed contrast that the surface and `refute` read is the `result.contrast` difference.
    assert contrast_fit[day90_name].psi == pytest.approx(day90.psi, abs=1e-6)
    assert contrast_fit[day90_name].std_error == pytest.approx(day90.std_error, abs=1e-6)
    _check_surface(namespace)
    reports = namespace["refutations"]
    assert list(reports) == ["first program", "team program"]
    for report in reports.values():
        tests = {test.name: test for test in report.tests}
        assert list(tests) == ["placebo", "subset", "random_common_cause"]
        for test in tests.values():
            assert test.verdict == "descriptive" and test.passed is None
            assert test.n_replicates == 20
        # "The random offers give means near zero, and the noise column barely moves either".
        assert abs(tests["placebo"].mean) < 0.01
        assert tests["placebo"].statistic_pvalue > 0.05
        assert abs(tests["random_common_cause"].statistic) < 0.05
        # "spread about as the standard error predicts ... 20 refits leave wide room".
        assert 0.7 < tests["subset"].statistic < 1.4
        # "The placebo's study fitted a time-to-event outcome ..., with out-of-fold predictions".
        assert "out-of-fold predictions in 5 folds" in tests["placebo"].evidence
        assert "a survival outcome" in tests["placebo"].evidence
    # "The first program differs in its in-sample fit and its four checks; the team program in its
    # end-of-study outcome and its 100 teams."  No row pins a learner (X129).
    first, team = (
        {test.name: test for test in report.tests}["placebo"].evidence.split(
            "Where this fit differs"
        )[1]
        for report in reports.values()
    )
    for phrase in ("no out-of-fold predictions", "4 time points"):
        assert phrase in first
    for phrase in ("another kind of outcome (binary)", "100 clusters"):
        assert phrase in team
    assert "learner" not in first + team

    generated = namespace["generated_tests"]
    assert list(generated) == ["dummy_outcome", "simulated_outcome"]
    for test in generated.values():
        assert test.verdict == "descriptive" and test.n_replicates == 20
        # "Each mean estimate lands near its true value"; "Twenty refits give intervals far
        # wider than that zone".
        bias = test.readings[0]
        assert bias.lower < 0.0 < bias.upper
        assert bias.lower < bias.band[0] and bias.band[1] < bias.upper
        assert abs(test.mean - test.declared_effect) < 0.01
    assert generated["dummy_outcome"].declared_effect == 0.0
    # "A verdict needs at least 400 refits, and no simulation study yet backs one for a fit with
    # several checks, so even 400 would read `descriptive`".
    from cleverly.validation._readings import DEFAULT_BAND_REPLICATES

    assert DEFAULT_BAND_REPLICATES == 400
    for test in generated.values():
        assert "no simulation study backs a verdict for this kind of fit" in test.evidence


def _check_weights_lesson(namespace: dict[str, Any]) -> None:
    """The "Weights and balance check by check" lesson under "Go deeper"."""
    assert_weights_lesson(namespace, feedback=False)
    balance = namespace["balance_by_check"]
    censoring = balance[balance["diagnostic"].eq("censoring")]
    worst = censoring.loc[censoring["after"].idxmax()]
    # "falls from 0.41 to 0.13, which is living alone at day 30".
    assert worst["covariate"] == "lives_alone" and worst["exposure"] == "censoring at 30"
    assert (censoring.drop(index=worst.name)["after"] < 0.1).all()
    # "The weights stay at 4.284 or below for both plans".
    assert namespace["weight_rows"]["max_weight"].max() < 4.3
    # "raising it to 0.02 or 0.05 moves no risk".
    assert cap_moves(namespace).abs().max().max() < 1e-9
