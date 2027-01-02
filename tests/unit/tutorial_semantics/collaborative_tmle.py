"""The reviewed semantic callback for ``docs/examples/collaborative-tmle``.

``tests/unit/test_documentation_runtime.py`` runs the tutorial at its documented size and
passes the resulting namespace to :func:`check`.  The tutorial is a notebook, so its narrated
decimals are also compared against its stored outputs, and every decimal it writes is printed.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from cleverly._summary import vocabulary
from cleverly.datasets import navigation_protocol
from cleverly.exceptions import CapabilityError
from cleverly.sensitivity import omitted_variable_bounds
from tests.studies.oat_per_arm_laws import BINARY_ACTIVE
from tests.unit.tutorial_semantics import (
    EXAMPLES,
    ROOT,
    assert_protocol_recorded,
    changed_fields,
    covers,
    figure_title,
    stored_output,
)

#: The refit cells the rule derives from this notebook today, in notebook order.  A change here is
#: a change in what the fast gate skips, so it shows in the diff of the pull request that causes it.
REFIT_CELLS = (
    "refutation",
    "sensitivity",
    "generated",
    "stress",
)


NOTEBOOK = EXAMPLES / "collaborative-tmle.ipynb"

_PROBE = "reviews/notebook-review/probes/collaborative-tmle-oat/summary.log"
_TRUTH = "reviews/notebook-review/probes/collaborative-tmle-oat/truth.log"
_REFUTE = "reviews/notebook-review/probes/collaborative-tmle-refuters/probe.log"

# Integer counts the readings quote, which the decimal gate does not read:
# 1,936 and 1,887 of 2,000 draws come from _PROBE.

#: Decimals the readings write that no stored output prints, each with its source.
UNPRINTED_DECIMALS = {
    "method-evidence: 0.1": "a bound of the probe measure (share of g outside 0.1 to 0.9), not a result",
    "method-evidence: 0.9": "a bound of the probe measure (share of g outside 0.1 to 0.9), not a result",
    "balance-intro: 0.1": "the usual threshold for a small standardized difference, the dashed line of plotting.balance, not a result",
    "generated-intro: 0.45": "intercept=0.45 of BernoulliAdjustmentOutcome in the generated cell, a setting of the simulated law",
    "generated-intro: 0.3": "adjustment_scale=0.3 of BernoulliAdjustmentOutcome in the generated cell, a setting of the simulated law",
    "+0.0006": f"mean error of both fits (+0.00055), 2,000 draws: {_PROBE}",
    "0.0358": f"ordinary TMLE empirical SD (0.03583), 2,000 draws: {_PROBE}",
    "0.0297": f"OAT C-TMLE empirical SD (0.02969), 2,000 draws: {_PROBE}",
    "1.03": f"ordinary TMLE mean SE over SD (1.0271), 2,000 draws: {_PROBE}",
    "0.98": f"OAT C-TMLE mean SE over SD (0.9774), 2,000 draws: {_PROBE}",
    "0.0134": f"median |OAT - TMLE| (0.0134), 2,000 draws: {_PROBE}",
    "0.038": f"95th percentile of |OAT - TMLE| (0.0381), 2,000 draws: {_PROBE}",
    "0.013": "the size of the printed noise-column shift, -0.0132 standard errors (refutation cell)",
    "1.3": "the printed tipping weight-side strength over readiness's printed cf_d, 0.0567 / 0.0451",
    "0.0016": f"twice the Monte Carlo SE of the mean error (2 x 0.0358 / sqrt(2000)): {_PROBE}",
    "10.14": f"population nu2 of the full set (10.136): {_TRUTH}",
    "9.14": f"population nu2 of the full set, g clipped at the page bounds (9.142): {_TRUTH}",
    "4.12": f"population nu2 without staffing (4.122): {_TRUTH}",
    "0.193": f"ordinary TMLE mean share of g outside (0.1, 0.9) (0.1933): {_PROBE}",
    "0.0002": f"OAT C-TMLE mean share of g outside (0.1, 0.9) (0.0002): {_PROBE}",
    "1.02": f"ordinary TMLE placebo ratio of mean reported SE over SD (1.016), 400 refits: {_REFUTE}",
    "1.01": f"OAT C-TMLE placebo ratio of mean reported SE over SD (1.011), 400 refits: {_REFUTE}",
}


#: Decimals a reading quotes from a code cell outside its own section, by reading cell, then
#: literal, then the code cell that prints it (tests.unit.tutorial_semantics.narration_scopes).
NARRATION_SOURCES: dict[str, dict[str, str]] = {
    "plan": {"0.7": "protocol"},
}


def _probe(pattern: str, path: str = _PROBE) -> list[float]:
    """The numbers of the one line of a committed probe log that ``pattern`` matches."""
    text = (ROOT / path).read_text(encoding="utf-8")
    match = re.search(pattern, text, re.MULTILINE)
    assert match is not None, f"{path} has no line matching {pattern!r}"
    return [float(value) for value in match.groups()]


def _check_committed_sources() -> None:
    """Each probe and study number of UNPRINTED_DECIMALS, read from its committed file."""
    for name, sd, ratio, covered in (
        ("tmle", 0.0358, 1.03, 1936),
        ("oat", 0.0297, 0.98, 1887),
    ):
        bias, empirical, mean_ratio, count = _probe(
            rf"^{name}\s+bias ([+-][\d.]+)\s+empirical sd ([\d.]+).*mean se / sd ([\d.]+)"
            r"\s+covered (\d+) of 2000$"
        )
        assert round(bias, 4) == 0.0006 and round(empirical, 4) == sd
        assert round(mean_ratio, 2) == ratio and count == covered
    assert round(_probe(r"^gcomp\s+bias [+-][\d.]+\s+empirical sd ([\d.]+)")[0], 4) == 0.0297
    assert _probe(r"^oat se below tmle se on (\d+) of 2000 draws$") == [2000.0]
    tails = (
        _probe(rf"^{name}\s+mean share of g outside \(0\.1, 0\.9\) ([\d.]+);")[0]
        for name in ("tmle", "oat")
    )
    assert [round(value, 4) for value in tails] == [0.1933, 0.0002]
    assert _probe(r"^\|oat - tmle\| median ([\d.]+), 95th percentile ([\d.]+)$") == [0.0134, 0.0381]
    # "about 0.0016": twice the Monte Carlo SE of the larger mean error's SD over 2,000 draws.
    assert round(2 * 0.03583 / np.sqrt(2000), 4) == 0.0016
    for label, value in (
        (r"full set", 10.14),
        (r"full set, clipped at the page bounds", 9.14),
        (r"without staffing", 4.12),
    ):
        assert round(_probe(rf"^{label}: nu2 = ([\d.]+)$", _TRUTH)[0], 2) == value
    # "about 1.02 and 1.01": the 400-refit placebo ratios of the fits, from the refutation probe.
    for name, ratio, said in (("tmle", 1.016, 1.02), ("oat", 1.011, 1.01)):
        (probed,) = _probe(rf"^{name} placebo t -[\d.]+ mean se / sd ([\d.]+);", _REFUTE)
        assert probed == ratio and round(probed, 2) == said


def check(namespace: dict[str, Any]) -> None:
    """Both fits target one ATE; staffing makes only the ordinary g extreme."""
    _check_committed_sources()
    frame, truth = namespace["frame"], namespace["truth"]

    # "This is the law `binary_active` of the registered study ... at the same sample size":
    # the page's sampler reproduces the registered sampler row for row, and its quadrature
    # reproduces the registered truth.
    registered, registered_truth = BINARY_ACTIVE.sample(1_500, 44)
    page = frame[["baseline_readiness", "coordination_need", "navigator_staffing"]].to_numpy()
    np.testing.assert_array_equal(page, registered[["W1", "W2", "W3"]].to_numpy())
    np.testing.assert_array_equal(frame["transition_navigation"], registered["A"])
    np.testing.assert_array_equal(frame["transition_success"], registered["Y"])
    for key in ("ey0", "ey1", "ate"):
        assert abs(truth[key] - registered_truth[key]) < 1e-12

    # Step 3: the crude contrast overstates the effect, and both readiness and staffing differ
    # between arms while need does not.
    by_arm = namespace["by_arm"]
    assert namespace["unadjusted"] > truth["ate"] + 0.03
    gap = by_arm.loc[1.0] - by_arm.loc[0.0]
    assert gap["navigator_staffing"] > gap["baseline_readiness"] > 0.2
    assert abs(gap["coordination_need"]) < 0.1

    # Step 4: three fields change.
    base, protocol = navigation_protocol(), namespace["protocol"]
    assert changed_fields(protocol, base) == {
        "outcome",
        "intercurrent_event_handling",
        "assumption_rationale",
    }
    assert "composite strategy" in protocol.intercurrent_event_handling[2]
    assert protocol.intercurrent_event_handling[1] == base.intercurrent_event_handling[1]
    assert protocol.assumption_rationale[2:] == base.assumption_rationale[1:]
    tmle, collaborative = namespace["tmle"], namespace["collaborative"]
    assert_protocol_recorded(NOTEBOOK, "protocol", protocol, tmle, collaborative)

    # The two fits use the same design. Check the cells that carry the weight.
    assert tmle.identified_effect is collaborative.identified_effect
    ordinary, oat = tmle["ate"], collaborative["ate"]
    assert ordinary.inference == "sparse_arm_plugin"
    assert {(c.code, c.where): c.count for c in ordinary.cautions} == {
        ("few_rows", "ate arm"): pytest.approx(46.0, rel=0.03),
        ("poor_overlap", "arm 0"): pytest.approx(1.0, abs=0.1),
    }
    assert not oat.cautions
    assert oat.inference == "influence_curve"
    stacked = collaborative.summary().note("stacked_interval").text
    assert "one stacked estimating equation" in stacked
    assert not namespace["in_sample"].enabled
    # "The interval contains the true 0.1186 on this draw", for each fit.
    assert covers(ordinary, truth["ate"])
    assert covers(oat, truth["ate"])
    # "The estimates differ by 0.015."
    assert 0.01 < abs(ordinary.psi - oat.psi) < 0.02

    # "What staffing does to each treatment model": staffing puts the ordinary g in the tails, and the OAT g has none there.
    weights = {name: fit.diagnostics.support() for name, fit in namespace["fits"].items()}
    ordinary_support, oat_support = weights["standard TMLE"], weights["collaborative TMLE"]
    assert ordinary_support.tail_mass[0.1]["below"] > 0.05
    assert ordinary_support.tail_mass[0.1]["above"] > 0.05
    assert ordinary_support.truncated["fraction"] > 0.0
    assert oat_support.tail_mass[0.1]["below"] == oat_support.tail_mass[0.1]["above"] == 0.0
    assert oat_support.truncated["fraction"] == 0.0
    # "The remaining weight variation comes from readiness": the OAT ESS ratios are below 1 in
    # at least one arm, the nonzero witness that the OAT g is not an empty g.
    oat_ess = oat_support.effective_sample_size
    assert min(oat_ess["treated"]["ratio"], oat_ess["control"]["ratio"]) < 0.99
    assert oat_support.clever_covariate_max["mean"] > 2.0
    for arm in ("treated", "control"):
        ordinary_ratio = ordinary_support.effective_sample_size[arm]["ratio"]
        assert ordinary_ratio < 0.75 < oat_ess[arm]["ratio"]
    assert (
        ordinary_support.clever_covariate_max["mean"] > 5 * oat_support.clever_covariate_max["mean"]
    )
    assert namespace["se_ratio"] < 0.9
    # "about 14% of patients get a predicted offer probability below 0.1 or above 0.9".
    tails = ordinary_support.tail_mass[0.1]
    assert round(tails["below"] + tails["above"], 2) == 0.14
    assert figure_title(namespace["overlap_fig"]) == "Predicted probability of treatment, by group"

    # "Check the fit": the working mechanisms read the outcome prediction only, so they discriminate
    # the offer weakly.  The ordinary g, which holds staffing, discriminates it well.
    assessment = namespace["assessment"]
    assert tuple(assessment.attention) == ()
    nuisance = namespace["nuisance"]
    assert nuisance.treatment_role == "collaborative_working_model"
    for index in (0, 1):
        assert 0.5 < nuisance[f"propensity[{index}]"].metrics["auc"] < 0.6
    ordinary_auc = tmle.diagnostics.nuisance_models()["propensity"].metrics["auc"]
    assert ordinary_auc > 0.8
    ledger = assessment.to_frame().set_index(["surface", "check"])["status"]
    assert ledger[("validation", "score_equations")] == "passed"
    stored = stored_output(NOTEBOOK, "assessment")
    assert "unavailable" not in stored and "not_applicable" not in stored

    _check_refutation_stored(namespace)
    _check_bound_limit(namespace)
    _check_balance(namespace)
    _check_crossfit(namespace)
    _check_other_strategies(namespace)


def _check_balance(namespace: dict[str, Any]) -> None:
    """The standard weights balance every characteristic; the collaborative weights do not."""
    from cleverly.sensitivity import covariate_balance

    tables = {
        name: covariate_balance(fit).to_frame().set_index("covariate")
        for name, fit in namespace["fits"].items()
    }
    standard, collaborative = tables["standard TMLE"], tables["collaborative TMLE"]
    # "Standard TMLE's weights bring all three differences to 0.004."
    assert (standard["smd_weighted"].abs() < 0.01).all()
    assert (standard["smd_unweighted"].abs().max()) > 1.0
    # "leave staffing at 1.159, as before weighting": the per-arm mechanisms do not read staffing.
    staffing = collaborative.loc["navigator_staffing"]
    assert staffing["smd_weighted"] > 1.0
    assert abs(staffing["smd_weighted"] - staffing["smd_unweighted"]) < 0.01
    # "take readiness only to 0.256": a nonzero witness that the collaborative weights move it.
    readiness = collaborative.loc["baseline_readiness"]
    assert 0.1 < readiness["smd_weighted"] < 0.35
    assert readiness["smd_weighted"] < readiness["smd_unweighted"]
    # "widen the need difference from -0.029 to -0.099".
    need = collaborative.loc["coordination_need"]
    assert abs(need["smd_weighted"]) > 2 * abs(need["smd_unweighted"])
    assert figure_title(namespace["balance_fig"]) == "Covariate balance before and after weighting"


def _check_crossfit(namespace: dict[str, Any]) -> None:
    """The five-fold collaborative fit keeps the stacked interval and its study row."""
    crossfitted, collaborative = namespace["crossfitted"], namespace["collaborative"]
    point = crossfitted["ate"]
    assert point.inference == "influence_curve"
    assert point.support.label == "supported" and point.support.row == "C11.stacked"
    assert namespace["crossfit_method"].cross_fitting.n_folds == 5
    # A witness that this is a new fit, not the in-sample object read twice.
    assert crossfitted is not collaborative and point.std_error != collaborative["ate"].std_error
    assert abs(point.psi - collaborative["ate"].psi) < 0.01
    assert covers(point, namespace["truth"]["ate"])


def _check_other_strategies(namespace: dict[str, Any]) -> None:
    """The greedy search drops staffing and withholds its interval; the derivative fit keeps one."""
    greedy, search = namespace["greedy"], namespace["search"]
    assert search.strategy == "greedy" and len(search.path) == 4
    chosen = search.path[search.selected]
    assert set(chosen) == {"coordination_need", "baseline_readiness"}
    assert "navigator_staffing" in search.path[-1]
    assert search.cv_risk[-1] > search.cv_risk[search.selected]
    # "`cleverly` reports no interval for this strategy".
    assert greedy["ate"].inference == "working_mechanism_plugin"
    with pytest.raises(CapabilityError):
        _ = greedy["ate"].ci
    assert figure_title(namespace["search_fig"]) == "Treatment model selection"

    derivative = namespace["derivative"]
    point = derivative["ate"]
    # The derivative fit also depends on few patients.
    assert point.inference == "sparse_arm_plugin"
    assert {(c.code, c.where): c.count for c in point.cautions} == {
        ("few_rows", "ate arm"): pytest.approx(36.4, rel=0.03),
        ("poor_overlap", "arm 0"): pytest.approx(1.2, abs=0.1),
    }
    assert covers(point, namespace["truth"]["ate"])
    # "between the standard 0.1629 and the collaborative 0.1483 on this draw".
    low, high = sorted((namespace["tmle"]["ate"].psi, namespace["collaborative"]["ate"].psi))
    assert low < point.psi < high
    rv = namespace["derivative_rv"]
    assert 0.0 < rv["rva"] < rv["rv"] < 1.0
    # "Its treatment model is a lasso logistic regression": the fit records the lasso source and
    # no collaborative search.
    record = derivative.extra["ctmle"]
    assert type(record).__name__ == "CTMLEDerivativeFit" and record.source == "lasso"


def check_refits(namespace: dict[str, Any]) -> None:
    """The refit cells: the refutation, the bound, the generated outcome, and the stress surface."""
    _check_refutation(namespace)
    _check_bound(namespace)
    _check_generated_outcome(namespace)
    _check_stress_surface(namespace)


def _check_refutation(namespace: dict[str, Any]) -> None:
    """Three descriptive refits of each fit, and the scope sentence that says why."""
    refutations, fits = namespace["refutations"], namespace["fits"]
    assert list(refutations) == list(fits)
    for name, fit in fits.items():
        report = refutations[name]
        tests = {test.name: test for test in report.tests}
        assert list(tests) == ["placebo", "random_common_cause", "subset"]
        original = fit["ate"].psi
        for test in tests.values():
            # "No check prints a verdict": no registry row covers either fit.
            assert test.passed is None and test.rung == "L0"
            assert len(test.values) == 20 and test.original == pytest.approx(original)
        assert report.passed is None
        # The nearest registry row is a TMLE row this fit differs from.
        compared = report.summary(detail="full").section(vocabulary.SECTION_COMPARED).lines
        summary = " ".join(compared)
        assert "no out-of-fold predictions" in summary
        assert "1,500 rows (fewer than 2,000)" in summary
        differs_on_method = "another method (CTMLE[oat:per_arm])" in summary
        assert differs_on_method == (fit is namespace["collaborative"])
        # The regenerated registry (X151) records the nearest row's interval: the in-sample TMLE's
        # plug-in standard error differs from it, the collaborative fit's interval does not.
        plug_in = "no out-of-fold predictions, an interval from a plug-in standard error and"
        assert (plug_in in summary) == (not differs_on_method)
        # A nonzero witness: a placebo that kept the observed offers would return the original
        # estimate, so the null reading would sit near 0.15 and not near zero.
        values = np.asarray(tests["placebo"].values)
        assert abs(values.mean()) < 0.1 * original
        assert tests["placebo"].statistic_pvalue > 0.05
        # "run 11% and 12% short of the spread of their 20 estimates".
        ratio = np.mean(tests["placebo"].standard_errors) / values.std(ddof=1)
        assert round(1 - ratio, 2) == {"standard TMLE": 0.11, "collaborative TMLE": 0.12}[name]
        # "Both reported standard errors are on the scale that the refits show".
        se = fit["ate"].std_error
        reference = float(se * np.sqrt(1 / 0.7 - 1))
        scatter = float(np.std(tests["subset"].values, ddof=1))
        assert 0.8 < scatter / reference < 1.0
        shift = (np.asarray(tests["random_common_cause"].values) - original) / se
        assert 0.0 < abs(shift.mean()) < 0.05
        # "moves each estimate by 0.013 standard errors or less".
        assert abs(tests["random_common_cause"].statistic) < 0.0135


def _check_refutation_stored(namespace: dict[str, Any]) -> None:
    """What the registry says about the refutation, read without a refit."""
    from cleverly.validation import refute

    assert "descriptive" in stored_output(NOTEBOOK, "refutation")
    # The page says the registry holds one C-TMLE point row, the greedy placebo cell C1.
    from cleverly.validation import _interpretation as registry

    c_tmle_rows = [
        row
        for row in registry.VERDICT_EVIDENCE
        if any(method.startswith("CTMLE") for method in row.scope.methods or ())
        and row.scope.outcome_families == frozenset({"binomial"})
    ]
    assert [(row.instrument, sorted(row.scope.methods or ())) for row in c_tmle_rows] == [
        ("placebo", ["CTMLE[greedy]"])
    ]
    assert all(row.scope.n_min == 2000 for row in c_tmle_rows)
    # "these data have none": the five simulated columns and no other measure.
    assert list(namespace["frame"].columns) == [
        "transition_success",
        "transition_navigation",
        "baseline_readiness",
        "coordination_need",
        "navigator_staffing",
    ]
    with pytest.raises(ValueError, match="negative_control_outcome"):
        refute(namespace["collaborative"], tests=("negative_control_outcome",))


def _check_generated_outcome(namespace: dict[str, Any]) -> None:
    """The generated Bernoulli law has ATE 0.12, and 400 draws state a pass."""
    law = namespace["generated_law"]
    # An identity link gives an arm contrast that does not vary with W: the truth is the effect.
    assert law.link == "identity" and law.effect == 0.12
    for name, report in namespace["generated"].items():
        (test,) = report.tests
        assert test.name == "simulated_outcome" and test.rung == "L2"
        assert test.passed is True and report.passed is True
        assert len(test.values) == 400
        # "0.12194 and 0.12191": the mean of the generated estimates sits at the law's truth.
        spread = np.std(test.values, ddof=1) / np.sqrt(400)
        assert abs(np.mean(test.values) - 0.12) < 3 * spread
        # The generated truth is not the page's ATE.
        assert abs(namespace["fits"][name]["ate"].psi - 0.12) > 0.02


def _check_stress_surface(namespace: dict[str, Any]) -> None:
    """The stress surface induces no confounding at this nearly balanced offer."""
    surfaces = namespace["surfaces"]
    treated_share = float(namespace["frame"]["transition_navigation"].mean())
    assert 0.45 < treated_share < 0.55
    for name, surface in surfaces.items():
        cells = surface.to_frame()
        assert len(cells) == 16
        zero = cells[(cells["treatment_strength"] == 0.0) & (cells["outcome_strength"] == 0.0)]
        assert float(zero["displacement"].iloc[0]) == 0.0
        # "The printed associations stay between -0.0071 and 0.0122 in every cell."
        association = cells["induced_treatment_association"]
        assert association.min() == pytest.approx(-0.0071, abs=5e-5)
        assert association.max() == pytest.approx(0.0122, abs=5e-5)
        assert abs(association).max() < 0.05
        # "The cells on the diagonal ... return near zero": a nonzero witness against the
        # off-diagonal cells, which move the estimate by several times as much.
        diagonal = cells[
            (cells["treatment_strength"] == cells["outcome_strength"])
            & (cells["treatment_strength"] > 0.0)
        ]["displacement"]
        assert (diagonal > 0).all() and diagonal.max() < 0.04
        # The outcome-only column moves the estimate further as the strength grows.
        column = cells[cells["treatment_strength"] == 0.0].sort_values("outcome_strength")
        movement = column["displacement"].to_numpy()
        assert (np.diff(movement) < 0).all()
        original = namespace["fits"][name]["ate"].psi
        if name == "standard TMLE":
            assert abs(movement[-1]) > original
        else:
            assert 0.5 * original < abs(movement[-1]) < original
    assert (
        surfaces["standard TMLE"].to_frame()["induced_treatment_association"].to_numpy()
        == surfaces["collaborative TMLE"].to_frame()["induced_treatment_association"].to_numpy()
    ).all()
    calibration = (
        surfaces["standard TMLE"].calibration_frame().set_index(["covariate", "role"])["strength"]
    )
    assert calibration[("baseline_readiness", "outcome")] == pytest.approx(0.4267, abs=5e-5)
    assert calibration[("navigator_staffing", "treatment")] == pytest.approx(0.3727, abs=5e-5)
    assert calibration.max() < 0.5


def _check_bound_limit(namespace: dict[str, Any]) -> None:
    """The bound refuses the per-arm OAT fit even under the declaration."""
    collaborative = namespace["collaborative"]
    with pytest.raises(CapabilityError, match="per-arm"):
        omitted_variable_bounds(collaborative, "ate", assume_consistent_mechanism=True)
    with pytest.raises(CapabilityError, match="assume_consistent_mechanism=True"):
        omitted_variable_bounds(collaborative, "ate")
    # The ordinary TMLE fit gives the bound the page reads.
    assert omitted_variable_bounds(namespace["tmle"], "ate").lower < namespace["tmle"]["ate"].psi


def _check_bound(namespace: dict[str, Any]) -> None:
    """The bound on the standard fit, benchmarked against every recorded characteristic."""
    # nu2 sits above the 4 of a propensity near one half, because staffing drives the offer.
    elements, robustness = namespace["elements"], namespace["robustness"]
    assert elements.nu2 > 6.0
    # "The fit slightly underestimates nu^2": a probe of the simulated population puts it at 9.14
    # with the propensities capped as in the fit.
    assert elements.nu2 < 9.14
    assert 0.0 < robustness["rva"] < robustness["rv"] < 1.0
    sensitivity, records = namespace["sensitivity"], namespace["records"]
    assert list(records) == list(namespace["covariates"])
    readiness, need, staffing = (
        records[name] for name in ("baseline_readiness", "coordination_need", "navigator_staffing")
    )
    # Readiness is the strongest recorded confounder: both of its strengths are below the
    # robustness value, and its bound keeps the lower limit above zero.  Staffing, which drives
    # the offer, carries almost all of the weight side, and its bound crosses zero: the nonzero
    # witness that the benchmark reads each covariate's own strengths.
    assert readiness.cf_y < robustness["rv"] and readiness.cf_d < robustness["rv"]
    assert sensitivity.omitted_confounding(benchmark=readiness).ci_lower > 0.0
    assert need.cf_d == 0.0 and sensitivity.omitted_confounding(benchmark=need).bias == 0.0
    assert staffing.cf_d > 0.9 and staffing.cf_y < 0.01
    assert sensitivity.omitted_confounding(benchmark=staffing).ci_lower < 0.0
    # "A weight-side strength of 0.057, about 1.3 times readiness's 0.045, pulls it to zero".
    tipping_cf_d, tipping_cf_y = namespace["tipping_cf_d"], namespace["tipping_cf_y"]
    assert round(tipping_cf_d / readiness.cf_d, 1) == 1.3
    # The benchmark's weight-side value is a gain; staffing's share of the weights' mean square is
    # gain / (1 + gain), about one half ("At its actual share, 0.48, the limit is 0.027").
    share = namespace["staffing_share"]
    assert share == pytest.approx(staffing.cf_d / (1 + staffing.cf_d)) and round(share, 2) == 0.48
    at_share = namespace["at_share"]
    assert at_share.ci_lower > 0.0 and round(at_share.ci_lower, 3) == 0.027
    # "would need a success-side strength of only 0.0073 to reach zero".
    assert staffing.cf_y < tipping_cf_y < 0.01
    assert round(tipping_cf_y, 4) == 0.0073
    assert round(tipping_cf_d, 3) == 0.057
    for cf_y, cf_d in ((readiness.cf_y, tipping_cf_d), (tipping_cf_y, share)):
        assert abs(sensitivity.omitted_confounding(cf_y=cf_y, cf_d=cf_d).ci_lower) < 1e-6
    _check_declared_bound(namespace)


def _check_declared_bound(namespace: dict[str, Any]) -> None:
    """The collaborative point bound under the declared consistent mechanism."""
    from sklearn.linear_model import LogisticRegression

    collaborative, robustness = namespace["collaborative"], namespace["robustness"]
    declared = namespace["declared"]
    assert declared["assume_consistent_mechanism"] is True
    collaborative_rv = namespace["collaborative_rv"]
    # "0.111, against 0.122": a point robustness value, with no limit counterpart.
    assert 0.0 < collaborative_rv["rv"] < robustness["rv"]
    assert "rva" not in collaborative_rv
    bound, standard = namespace["collaborative_bound"], namespace["standard_bound"]
    # The range is centred on the collaborative estimate, not copied from the standard fit.
    assert bound.psi == pytest.approx(collaborative["ate"].psi)
    assert abs(bound.psi - standard.psi) > 0.01
    assert bound.lower == pytest.approx(bound.psi - bound.bias)
    assert bound.upper == pytest.approx(bound.psi + bound.bias)
    assert bound.lower > 0.0
    # "nearly the same outcome model, so ... shifts each estimate by 0.0918": sigma^2 reads each
    # fit's own targeted regression, so the shifts agree closely but not exactly.
    assert abs(bound.bias / standard.bias - 1.0) < 1e-3
    # "the collaborative range ... sits below the standard" range.
    assert bound.lower < standard.lower and bound.upper < standard.upper
    # "has no sampling limits".
    with pytest.raises(CapabilityError):
        _ = bound.ci_lower
    # A deliberate-mutation witness that the bound reads the declared learner: a heavily
    # penalized model of the offer changes nu^2, and the shift moves.
    readiness = namespace["readiness"]
    mutated = collaborative.sensitivity.omitted_confounding(
        cf_y=readiness.cf_y,
        cf_d=readiness.cf_d,
        assume_consistent_mechanism=True,
        mechanism_learner=LogisticRegression(C=0.01, max_iter=1000),
    )
    assert abs(mutated.bias / bound.bias - 1.0) > 1e-3
