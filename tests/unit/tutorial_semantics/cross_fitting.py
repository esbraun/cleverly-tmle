"""The reviewed semantic callback for ``docs/examples/cross-fitting``.

``tests/unit/test_documentation_runtime.py`` runs the tutorial at its documented size and
passes the resulting namespace to :func:`check`.  The tutorial is a notebook, so its narrated
decimals are also compared against its stored outputs.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly.datasets import navigation_protocol
from cleverly.datasets.synthetic import nonlinear_bounded_dgp
from cleverly.inference import median_estimates
from cleverly.validation.nuisance import _critical_value
from tests.documents import ROOT
from tests.unit.tutorial_semantics import (
    EXAMPLES,
    assert_protocol_recorded,
    changed_fields,
    covers,
    figure_title,
    stored_output,
)

#: The refit cells the rule derives from this notebook today, in notebook order.  A change here is
#: a change in what the fast gate skips, so it shows in the diff of the pull request that causes it.
REFIT_CELLS = (
    "fold-check",
    "team-plasmode",
    "team-bootstrap",
)


NOTEBOOK = EXAMPLES / "cross-fitting.ipynb"

_PROBE = "reviews/notebook-review/probes/cross-fitting-final"
_REFUTATION = "reviews/notebook-review/probes/cross-fitting-refutation"

#: Decimals the readings write that no stored output prints, each with its source.
UNPRINTED_DECIMALS = {
    "0.93": f"cross-fitted mean SE over empirical SD, 200 draws: {_PROBE}/summary.log",
    "0.77": f"in-sample mean SE over empirical SD, 200 draws: {_PROBE}/summary.log",
    "-0.0024": f"in-sample mean estimate minus the truth, 200 draws: {_PROBE}/summary.log",
    "0.0003": f"cross-fitted mean estimate minus the truth, 200 draws: {_PROBE}/summary.log",
    "0.82": f"95% quantile of the in-sample/cross-fitted SE ratio: {_PROBE}/summary.log",
    "0.76": f"5% quantile of the in-sample/cross-fitted SE ratio: {_PROBE}/summary.log",
    "0.90": f"5% quantile of the propensity calibration slope: {_PROBE}/summary.log",
    "1.01": f"95% quantile of the propensity calibration slope: {_PROBE}/summary.log",
    "1.9": f"share (0.0188) of the law's true propensity below 0.1: {_PROBE}/truth.log",
    "4.83": f"the law's nu^2 = E[1/(g(1-g))], 4.8287 by Monte Carlo: {_PROBE}/truth.log",
    "4.50": f"mean doubly robust nu^2 over 200 draws, 4.504: {_PROBE}/summary.log",
    "0.409": f"RV of the shown draw at the law's nu^2, by summarize.py: {_PROBE}/summary.log",
    "0.06185": f"upper end of that bias interval: {_REFUTATION}/main_generated.log",
    "-0.03615": f"main bounded generated-outcome bias reading: {_REFUTATION}/main_generated.log",
    "-0.1341": f"lower end of that bias interval: {_REFUTATION}/main_generated.log",
}


#: Decimals a reading derives from a printed number: by "cell: literal", the code cell, the
#: printed text, and the derivation (tests.unit.tutorial_semantics.derived_mismatches).
DERIVED_DECIMALS = {
    "assessment-reading: 0.6": ("assessment", "0.0063", "percent"),
    "plasmode-reading: 94.75": ("team-plasmode", "0.9475", "percent"),
}


#: Decimals a reading quotes from a code cell outside its own section, by reading cell, then
#: literal, then the code cell that prints it (tests.unit.tutorial_semantics.narration_scopes).
NARRATION_SOURCES: dict[str, dict[str, str]] = {
    "assessment-heading": {"0.0114": "estimate", "0.9886": "estimate"},
}


def _law_nu2(n: int = 400_000) -> float:
    """``nu^2 = E[1 / {g (1 - g)}]`` of the law behind ``navigation_data``, by Monte Carlo."""
    law = nonlinear_bounded_dgp()
    g = law.propensity(np.random.default_rng(1).standard_normal((n, law.n_latent)))
    return float(np.mean(1.0 / (g * (1.0 - g))))


def _teams_spanned(result: Any, teams: pd.Series) -> int:
    """The largest number of outer folds any one team spans in ``result``'s split plan."""
    labels = pd.Series(result.split_plan.assignments[0], index=teams.index)
    return int(labels.groupby(teams).nunique().max())


def _assert_unprinted_sources() -> None:
    """Each repeated-draw and study number the prose quotes equals its committed source."""
    summary = (ROOT / _PROBE / "summary.log").read_text()
    truth = (ROOT / _PROBE / "truth.log").read_text()
    fits = summary[summary.index("  cross-fitted\n") : summary.index("Step 9,")]
    cross_fitted, in_sample = fits.split("  in-sample\n")[:2]
    # Estimate and in-sample sections: SE/SD 0.93 and 0.77, bias +0.0003 and -0.0024, coverage 189
    # and 168 of 200, and the in-sample/cross-fitted SE ratio between 0.76 and 0.82 on 90% of
    # draws.
    assert "bias +0.0003 " in cross_fitted and "SE/SD 0.93" in cross_fitted
    assert "189 of 200" in cross_fitted
    assert "bias -0.0024 " in in_sample and "SE/SD 0.77" in in_sample
    assert "168 of 200" in in_sample
    assert "in-sample SE / cross-fitted SE, 5% / 50% / 95%: [0.76, 0.79, 0.82]" in summary
    # Check the fit: slope 0.90 to 1.01; fitted tail share under the law's on 196 draws; in-sample
    # minimum ESS ratio above the cross-fitted one on all 200.
    assert "propensity calibration slope, 5% / 50% / 95%: [0.9, 0.96, 1.01]" in summary
    assert re.search(r"under the law's share, 0\.0188 .*196 of 200", summary)
    assert re.search(
        r"in-sample minimum ESS ratio above the cross-fitted one: .*200 of 200", summary
    )
    # Missing confounder: mean nu^2 4.50, the law's 4.83, and the shown draw's RV 0.409 at the
    # law's nu^2.
    assert "nu^2 (doubly robust) mean 4.504" in summary
    assert re.search(r"law +nu\^2 4\.8287: .*rv 0\.409", summary)
    # The law's quantities: share below 0.1 is 1.9%, nu^2 is 4.83, 46% of teams lose.
    assert re.search(r"navigation nu2 +4\.828", truth)
    assert re.search(r"navigation share g < 0\.10 +0\.0188", truth)
    assert "P(u < -0.1000): 0.4602" in truth


def check(namespace: dict[str, Any]) -> None:
    """The seeded relations the cross-fitting notebook narrates, at its documented size."""
    _assert_unprinted_sources()
    first = namespace["cross_fitted"]
    cross_fitted = first["ate"]
    in_sample = namespace["in_sample"]["ate"]
    truth = namespace["truth"]["ate"]
    assert np.isclose(truth, 0.1629, atol=1e-4)

    # The data come from the shared helper under the program's names.
    assert list(namespace["frame"].columns) == [
        "transition_score",
        "transition_navigation",
        "discharge_risk",
        "prior_utilization",
        "medication_burden",
        "age",
    ]

    # Why a simple comparison misleads: the unadjusted difference overstates the truth because
    # the offered arm has the higher mean discharge risk.
    assert round(float(namespace["unadjusted"]), 3) == 0.185 > round(truth, 3)
    by_arm = namespace["by_arm"]
    assert by_arm.loc[1.0, "discharge_risk"] > 0 > by_arm.loc[0.0, "discharge_risk"]

    # The protocol is the program's, unchanged, so this page and the point-treatment page print
    # one fingerprint.
    assert namespace["protocol"] == navigation_protocol()
    assert_protocol_recorded(NOTEBOOK, "protocol", namespace["protocol"], first)
    point_output = stored_output(EXAMPLES / "point-treatment-tmle.ipynb", "protocol")
    assert all(line in point_output for line in namespace["protocol"].summary_lines())

    # Estimate: the construction line, and one draw whose interval contains the truth.
    assert dict(first.summary().header)["Out-of-fold predictions"] == "5 folds"
    assert first.config.estimator_name == "stacked CV-TMLE (Levy)"
    assert covers(cross_fitted, truth)

    # In-sample fit: "close" points; the in-sample SE is 0.81 times the cross-fitted one; both
    # cover, and the truth lies 1.9 in-sample and 1.0 cross-fitted standard errors away.  Each
    # window brackets the narrated decimal.  The coverage claims are the probe's, not this draw's.
    assert dict(namespace["in_sample"].summary().header)["Out-of-fold predictions"] == "no"
    assert abs(in_sample.psi - cross_fitted.psi) < 0.01
    assert 0.805 <= in_sample.std_error / cross_fitted.std_error < 0.815
    assert covers(in_sample, truth)
    assert 1.65 <= abs(truth - in_sample.psi) / in_sample.std_error < 1.75
    assert 0.95 <= abs(truth - cross_fitted.psi) / cross_fitted.std_error < 1.05

    # Navigator teams: points that differ "only because the folds change"; "1.54 times larger".
    # The law is the binary clustered one: its outcome support is known, so the team fits cross-fit
    # without a declared support and the fold count has a split to read.  The team protocol changes
    # only the outcome field, and the cell prints its fingerprint.
    assert changed_fields(namespace["team_protocol"], namespace["protocol"]) == {"outcome"}
    assert_protocol_recorded(
        NOTEBOOK,
        "team-clusters",
        namespace["team_protocol"],
        namespace["ignoring"],
        namespace["clustered"],
    )
    ignoring = namespace["ignoring"]
    clustered = namespace["clustered"]
    team_truth = namespace["team_truth"]["ate"]
    assert np.isclose(team_truth, 0.104, atol=1e-3)
    assert abs(ignoring["ate"].psi - clustered["ate"].psi) < 0.005
    assert ignoring["ate"].psi != clustered["ate"].psi
    assert ignoring.provenance.fold_fingerprint != clustered.provenance.fold_fingerprint
    assert 1.4 < clustered["ate"].std_error / ignoring["ate"].std_error < 1.7
    assert covers(ignoring["ate"], team_truth) and covers(clustered["ate"], team_truth)
    assert clustered.data.n_clusters == 200
    # "This fit has 200 teams, so it reports a normal-reference interval."
    assert clustered.inference_status == "influence_curve"

    # "Without the declaration, one team spans 5 outer folds ... With it, each team spans 1 fold."
    # The unclustered fit is the nonzero witness for the grouped split.
    teams = namespace["team_frame"]["navigator_team"]
    assert _teams_spanned(clustered, teams) == 1
    assert _teams_spanned(ignoring, teams) == 5
    assert list(namespace["team_comparison"]["folds one team spans"]) == [5, 1]

    # Check the fit: the models need attention for the outcome slope "0.96, interval 0.94 to
    # 0.99"; the treatment slope 0.9611 is near 1; no unit truncated; the treated arm has the
    # smaller ratio (82.5%); the fitted share below 0.1 (0.0063) is under the law's 1.9%; the
    # in-sample minimum ratio (89.6%) exceeds the cross-fitted one.
    assessment = namespace["assessment"]
    assert tuple(item.name for item in assessment.attention) == ("nuisance_models",)
    outcome = namespace["nuisance"]["outcome"].metrics
    half = _critical_value(namespace["nuisance"]._family_size)
    half *= outcome["calibration_slope_se"]
    assert round(outcome["calibration_slope"], 2) == 0.96
    assert round(outcome["calibration_slope"] - half, 2) == 0.94
    assert round(outcome["calibration_slope"] + half, 2) == 0.99
    assert assessment.validation["score_equations"].status.value == "passed"
    nuisance = assessment.report("nuisance_models")
    assert nuisance is namespace["nuisance"]
    assert assessment.report("score_equations") is namespace["scores"]
    assert 0.9 < nuisance["propensity"].metrics["calibration_slope"] < 1.1
    assert "1 finding about the models; see the warnings." in stored_output(NOTEBOOK, "assessment")
    support = namespace["support"]
    assert assessment.report("support") is support
    assert 0.0 < support.propensity_quantiles["overall"][0.0] < 0.05
    assert support.truncated["count"] == 0
    assert 0.0 < support.tail_mass[0.1]["below"] < 0.0188
    ess = support.effective_sample_size
    assert min(ess, key=lambda arm: ess[arm]["ratio"]) == "treated"
    assert 0.82 < ess["treated"]["ratio"] < 0.83
    in_sample_support = namespace["in_sample"].diagnostics.support()
    in_sample_ratios = [row["ratio"] for row in in_sample_support.effective_sample_size.values()]
    assert min(in_sample_ratios) > ess["treated"]["ratio"]

    # "In the figure ... no patient reaches the dotted limits": the out-of-fold overlap figure,
    # and no unit beyond either limit.
    assert figure_title(namespace["overlap_fig"]) == "Predicted probability of treatment, by group"
    assert support.truncated["count"] == 0

    # "The first line counts the model fits before they run: 30, ten per split."
    assert namespace["planned"].total_fits == 30

    # Fold split: reconstruct the median and its within-plus-between variance from the three
    # retained draws. This seed gives nonzero displacement even though the median happens to equal
    # the within-only median, so the controlled mutation below makes that term result-determining.
    # The diagnostic row must describe that same headline estimate.
    repeated = namespace["repeated"]
    assert len(repeated.to_frame()) == 1
    assert "median over 3 random splits" in repeated.summary().note("repeated_splits").text
    draw_estimates, fluctuations = [], []
    for draw in repeated.repeats:
        estimates, fluctuation, _ = repeated.estimator._retarget_detailed(
            repeated.data,
            draw.nuisance,
            estimands=("ate",),
            g_bounds=repeated.config.g_bounds,
            g_bounds_conditional=repeated.config.g_bounds_conditional,
        )
        draw_estimates.append(estimates["ate"])
        fluctuations.append(fluctuation)
    points = np.asarray([estimate.psi for estimate in draw_estimates])
    centre = float(np.median(points))
    assert repeated["ate"].psi == centre
    displacements = (points - centre) ** 2
    assert np.count_nonzero(displacements) == 2
    expected_variance = float(
        np.median(
            [
                estimate.variance + displacement
                for estimate, displacement in zip(draw_estimates, displacements, strict=True)
            ]
        )
    )
    combined = median_estimates([{"ate": estimate} for estimate in draw_estimates])["ate"]
    assert np.isclose(combined.variance, expected_variance, rtol=1e-12, atol=0.0)
    # X151-F5: the fit applies the arm leverage correction to the combined estimate, after the
    # median over draws, so the reported variance is the restated median under that correction.
    # The counts read the calibrated chances each draw's curve reads (X151-F18).
    leveraged = repeated.estimator._retarget_leverage(
        repeated, {"ate": combined}, fluctuations=fluctuations
    )["ate"]
    assert leveraged.variance > combined.variance
    assert np.isclose(repeated["ate"].variance, leveraged.variance, rtol=1e-12, atol=0.0)
    mutation_parts = [
        {"ate": replace(draw_estimates[0], psi=draw_estimates[0].psi + shift)}
        for shift in (-0.1, 0.0, 0.2)
    ]
    mutation_witness = median_estimates(mutation_parts)["ate"]
    assert mutation_witness.psi == draw_estimates[0].psi
    assert np.isclose(
        mutation_witness.variance,
        draw_estimates[0].variance + 0.01,
        rtol=1e-12,
        atol=1e-15,
    )
    assert mutation_witness.variance != draw_estimates[0].variance
    assert figure_title(namespace["repeats_fig"]) == "Estimate across repeated splits"
    spread = namespace["repeated_nuisance"].repeat_spread
    assert [row.n_repeats for row in spread] == [3]
    assert np.isclose(spread[0].standard_deviation, np.std(points, ddof=1))
    assert spread[0].reported_standard_error == repeated["ate"].std_error
    assert np.isclose(
        spread[0].ratio_to_standard_error,
        spread[0].standard_deviation / repeated["ate"].std_error,
    )
    # "Across these three draws, the estimate moved much less than its standard error."
    assert spread[0].standard_deviation < 0.1 * spread[0].reported_standard_error

    _check_refutation(namespace)
    _check_robustness(namespace)
    _check_team_uncertainty(namespace)


def _check_team_uncertainty(namespace: dict[str, Any]) -> None:
    """The team influence curve and the team robustness value."""
    clustered = namespace["clustered"]
    team = clustered["ate"]
    # Influence: the printed shares are the figure's curve.  The top 2 of 200 teams carry 0.043
    # and the top 20 carry 0.293; the Kish count is 111 of 200.  The figure's subtitle names the
    # same top-1% share, so the printed companion and the figure read one curve.
    squares = namespace["squares"]
    assert len(squares) == clustered.data.n_clusters == 200
    top2 = float(squares.iloc[:2].sum() / squares.sum())
    top20 = float(squares.iloc[:20].sum() / squares.sum())
    assert round(top2, 3) == 0.043 and round(top20, 3) == 0.293
    assert top20 > 0.1  # uneven: above an even spread
    subtitle = " ".join(text.get_text() for text in namespace["influence_fig"].texts)
    assert "the top 1% of clusters (2 of 200) carry 4.3%" in " ".join(subtitle.split())
    kish = float(namespace["influence_row"]["kish"])
    assert 105 < kish < 115
    assert figure_title(namespace["influence_fig"]) == "Concentration of the uncertainty"

    # Team sensitivity: the robustness value 0.115 is below the first fit's,
    # and its limit value is below it.
    # "the interval that treats patients as independent missed the truth too often, and the one
    # with teams declared did not": the registered cells' direction.
    study = pd.read_csv(
        ROOT / "tests/canonical/lmtp_clustered_tmle/properties.csv", float_precision="round_trip"
    )
    coverage = study.set_index("cell")["coverage"]
    assert coverage["iid_control"] < 0.9 < coverage["cluster_robust"]
    _check_team_weights(namespace)
    robustness = namespace["team_robustness"]
    assert 0.10 < robustness["rv"] < 0.13
    assert 0 < robustness["rva"] < robustness["rv"] < namespace["robustness"]["rv"]
    # "smaller because this effect is smaller next to the outcome's leftover variation": nu^2
    # agrees within 10% across the two fits, while psi^2 / sigma^2 falls more than tenfold.
    team_elements = clustered.sensitivity.elements(estimand="ate")
    first_elements = namespace["elements"]
    assert abs(team_elements.nu2 / first_elements.nu2 - 1) < 0.1
    first_psi = namespace["cross_fitted"]["ate"].psi
    team_ratio = team.psi**2 / team_elements.sigma2
    assert team_ratio < 0.1 * first_psi**2 / first_elements.sigma2
    ess = namespace["team_support"].effective_sample_size
    assert 0.8 < ess["treated"]["ratio"] < 0.9 and 0.8 < ess["control"]["ratio"] < 0.9


def _check_robustness(namespace: dict[str, Any]) -> None:
    """The robustness value and nu^2, which the fast tier reads without a refit."""
    cross_fitted = namespace["cross_fitted"]["ate"]
    first = namespace["cross_fitted"]
    # The default (doubly robust) nu^2 runs with no refusal; it is positive, below the law's
    # 4.83, and within 10% of it.  The law's nu^2 is recomputed here, so a drift in the law
    # fails loudly.
    elements = namespace["elements"]
    robustness = namespace["robustness"]
    law_nu2 = _law_nu2()
    assert abs(law_nu2 - 4.83) < 0.01
    assert elements.nu2_estimator == "doubly_robust"
    assert 0.9 * law_nu2 < elements.nu2 < law_nu2
    assert robustness["rva"] < robustness["rv"]
    assert 0.40 < robustness["rv"] < 0.45
    # "the law's nu^2 gives a robustness value of 0.409 rather than 0.419": a larger nu^2 gives
    # a larger bias scale, so a smaller robustness value.  The formula is the one the fit used,
    # since it reproduces the printed value at the fitted nu^2 (the nonzero witness).
    for nu2, expected in ((elements.nu2, robustness["rv"]), (law_nu2, 0.409)):
        t2 = cross_fitted.psi**2 / (elements.sigma2 * nu2)
        assert abs((np.sqrt(t2**2 + 4.0 * t2) - t2) / 2.0 - expected) < 5e-4
    at_rv = first.sensitivity.omitted_confounding(
        cf_y=robustness["rv"], cf_d=robustness["rv"], rho=1.0
    )
    assert abs(at_rv.lower) < 1e-3
    # "Unequal strengths can: a confounder that explained all of the score's remaining variation
    # would erase it with a weight-side strength of about 0.23": at cf_y = 1 the adjusted point
    # estimate changes sign between 0.22 and 0.24, both below the robustness value.
    at_full = [
        first.sensitivity.omitted_confounding(cf_y=1.0, cf_d=strength, rho=1.0)
        for strength in (0.22, 0.24)
    ]
    assert at_full[0].lower > 0 > at_full[1].lower
    assert robustness["rv"] > 0.24
    # The printed root lies in that bracket and is a zero of the same lower end.
    break_even = namespace["break_even"]
    assert 0.22 < break_even < 0.24 and round(break_even, 2) == 0.23
    assert abs(namespace["lower_end"](break_even)) < 1e-6


def _check_team_weights(namespace: dict[str, Any]) -> None:
    """The team fit needs no attention, and both arms' inverse weights pass.

    "These data were simulated from a logistic model in the two traits, the model this fit
    uses, and the weights pass": the law's propensity is expit(0.3 W1 + 0.6 W2)
    (``clustered_dgp``). Both arms are tested (a nonzero witness that the reading ran), neither
    is flagged, and neither is the oracle member on the true chances.
    """
    from scipy.special import expit

    from cleverly.validation._weight_calibration import member

    assert namespace["team_attention"] == ()
    clustered = namespace["clustered"]
    reading = clustered.diagnostics.nuisance_models().weight_calibration
    assert sorted(test.name for test in reading.tests) == ["propensity[0]", "propensity[1]"]
    assert all(test.p_value is not None for test in reading.tests)
    assert not [test for test in reading.tests if test.finding]

    frame = namespace["team_frame"]
    offered = np.asarray(frame["transition_navigation"], dtype=float)
    teams = np.asarray(frame["navigator_team"])
    true = expit(
        0.3 * np.asarray(frame["patient_trait_1"]) + 0.6 * np.asarray(frame["patient_trait_2"])
    )
    for indicator, score in ((offered, true), (1.0 - offered, 1.0 - true)):
        oracle = member(
            "oracle",
            "propensity",
            "1",
            "declared",
            indicator,
            score,
            np.ones(len(score)),
            teams,
            bound=(0.0, 1.0),
            clipped=np.zeros(len(score), dtype=bool),
        )
        assert oracle.p_value > reading.level


def _check_team_bootstrap(namespace: dict[str, Any]) -> None:
    """The team bootstrap, a refit cell the slow tier runs."""
    team = namespace["clustered"]["ate"]
    # Bootstrap: the same fit with 200 team resamples.  Its point and its influence-curve
    # interval equal the team fit's; the bootstrap SE sits close to the team SE; cleverly marks
    # the bootstrap interval experimental.
    boot = namespace["team_bootstrap"]["ate"]
    assert boot.psi == team.psi
    assert boot.std_error == team.std_error and boot.ci == team.ci
    frame = namespace["team_bootstrap"].to_frame().iloc[0]
    assert frame["bootstrap_support"] == "experimental"
    # "because no simulation study covers it for this kind of fit"
    assert "No validation study covers the bootstrap interval" in str(
        namespace["team_bootstrap"].summary()
    )
    assert 0.8 < frame["bootstrap_std_err"] / team.std_error < 1.0
    assert team.ci[0] < frame["bootstrap_ci_lower"] < frame["bootstrap_ci_upper"] < team.ci[1]
    assert figure_title(namespace["bootstrap_fig"]) == "Bootstrap replicates"


def check_refits(namespace: dict[str, Any]) -> None:
    """The refits: the fold check, the team plasmode and the team bootstrap."""
    _check_team_bootstrap(namespace)
    cross_fitted = namespace["cross_fitted"]
    original = cross_fitted["ate"].psi
    se = cross_fitted["ate"].std_error
    tests = {test.name: test for test in namespace["fold_check"].tests}
    assert list(tests) == ["placebo", "random_common_cause", "subset"]
    # "the subset check is a reading on every point fit"
    assert "The subset test gives no verdict on this fit." in tests["subset"].scope_sentence
    extras = dict(tests["random_common_cause"].extras)
    assert round(extras["spread across seeds with no noise column (SE units)"], 4) == 0.2031
    for test in tests.values():
        # "descriptive": neither check has a calibration row that covers this fit.
        assert test.passed is None and test.rung == "L0" and len(test.values) == 5
        assert test.original == pytest.approx(original)
    # Placebo: the five shuffled-offer refits average -0.0038, near zero next to the 0.1573
    # estimate and under one standard error from zero; their small spread makes t = -3.1606.
    placebo = np.asarray(tests["placebo"].values)
    assert round(float(placebo.mean()), 4) == -0.0038
    assert abs(placebo.mean()) < se
    assert round(tests["placebo"].statistic, 4) == -3.1606
    # Random common cause: a paired shift of -0.160 SE, smaller in size than the 0.2031 SE
    # that new fold seeds give with no noise column.
    shift = (np.asarray(tests["random_common_cause"].values) - original) / se
    assert round(float(shift.mean()), 3) == -0.160
    assert round(float(np.std(shift, ddof=1)), 4) == 0.2779
    assert abs(shift.mean()) < 0.2031
    # "spread by 0.2779, somewhat more than the 0.2031 a new split alone gives ... about a third
    # of a standard error": the refits keep the folds, and a typical refit moves 0.25 to 0.4 SE.
    assert np.std(shift, ddof=1) > 0.2031
    assert 0.25 < float(np.sqrt(np.mean(shift**2))) < 0.4
    # "the placebo's study used 20 refits where this check runs 5": no row pins a learner (X129).
    assert tests["placebo"].scope_sentence.endswith("This fit differs on replicate count 5.")
    # Subset: "rho is 0.9463, near 1".  The reference is the sampling SD of a 2100-of-3000
    # subsample, so it scales the reported SE by sqrt((n/m - 1) n/(n - 1)).
    scatter = float(np.std(tests["subset"].values, ddof=1))
    reference = float(se * np.sqrt((3000 / 2100 - 1) * 3000 / 2999))
    assert round(reference, 6) == 0.003524
    assert round(scatter / reference, 4) == 0.9463 == round(tests["subset"].statistic, 4)

    # The team plasmode runs at the 400 draws of the equivalence bands, so it prints a verdict.
    # The page's 0.1161 truth is the declared law's, and the estimate is the team fit's.
    plasmode = namespace["team_plasmode"].tests[0]
    assert plasmode is namespace["plasmode"]
    assert plasmode.passed is True and plasmode.rung == "L2" and len(plasmode.values) == 400
    assert plasmode.original == pytest.approx(namespace["clustered"]["ate"].psi)
    readings = {reading.name: reading for reading in plasmode.readings}
    assert list(readings) == ["bias", "se_ratio", "coverage"]
    assert all(reading.lower >= reading.band[0] for reading in readings.values())
    assert all(reading.upper <= reading.band[1] for reading in readings.values())
    assert round(readings["coverage"].estimate, 4) == 0.9475


def _check_refutation(namespace: dict[str, Any]) -> None:
    """The refutation prints, read from the stored outputs and committed logs."""
    fold_output = stored_output(NOTEBOOK, "fold-check")
    assert "spread across seeds with no noise column (SE units): 0.2031" in fold_output
    plasmode_output = stored_output(NOTEBOOK, "team-plasmode")
    assert "400 draws, level L2, verdict passed" in plasmode_output
    assert "true value 0.1161, mean estimate 0.1165" in plasmode_output
    assert "bias      0.0213 in (-0.0767, 0.1193), band (-0.2, 0.2)" in plasmode_output
    assert "se_ratio  1.0030 in (0.9358, 1.0751), band (0.85, 1.15)" in plasmode_output
    assert "coverage  0.9475 in (0.9209, 0.9672), band (0.88, 0.99)" in plasmode_output
    _assert_refutation_probe()


def _assert_refutation_probe() -> None:
    """The committed 400-draw logs of the pre-X151-F5 team plasmode.

    The page's readings now quote the re-executed cell (X151-F5 widened the team intervals);
    these logs stay as the probe that first set the bands.
    """
    log = (ROOT / _REFUTATION / "team.log").read_text()
    assert "bias 0.02134 [-0.07666, 0.1193] inside [-0.2, 0.2]" in log
    assert "se_ratio 0.9906 [0.9242, 1.062] inside [0.85, 1.15]" in log
    assert "coverage 0.945 [0.9179, 0.9652] inside [0.88, 0.99]" in log
    assert "team plasmode R=400: 27.8 s" in log
    main = (ROOT / _REFUTATION / "main_generated.log").read_text()
    assert "bias -0.03615 [-0.1341, 0.06185] inside [-0.2, 0.2]" in main
    assert "R=400: 2071.1 s" in main
