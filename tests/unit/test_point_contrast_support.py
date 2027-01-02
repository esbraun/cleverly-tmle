"""Point inference support follows the operation measured on the registered fit."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from cleverly import plotting
from cleverly._summary._estimates import plain_support_reason
from cleverly._support import RATE_CONDITION_SENTENCE, TRUNCATION_OPENING, Support
from cleverly.estimators import TMLE
from cleverly.inference import Transform
from cleverly.inference.results import ratio_contrast, smooth_contrast
from tests.unit.test_outcome_tail import BINARY

SEED = 47610
PAIR = ("ey1", "ey0")
GAP = "No registered study checks this point contrast and its interval construction."
TARGETS = (*PAIR, "ate", "rr", "or")


def _frame(n: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    w, z = rng.standard_normal((2, n))
    a = rng.binomial(1, expit(0.65 * w - 0.4 * z))
    y = rng.binomial(1, expit(-1 + 0.75 * a + 0.5 * w - 0.5 * z))
    return pd.DataFrame({"A": a, "W": w, "Z": z, "Y": y})


def _fit(
    stacked: bool = False, *, frame: Any = None, weights: str | None = None, **options: Any
) -> Any:
    settings = {
        "cross_fit": stacked,
        "n_folds": 10,
        "simultaneous": stacked,
        "estimands": TARGETS,
        "n_jobs": 1,
        "random_state": SEED,
        "outcome_learner": LogisticRegression(max_iter=1000, random_state=SEED),
        "treatment_learner": LogisticRegression(max_iter=1000, random_state=SEED),
        **options,
    }
    return (
        TMLE(**settings)
        .fit(
            # Keep the stacked audit sample. The same 1,200 rows leave the
            # control arm below the higher in-sample effective-count floor.
            _frame(1200 if stacked else 3600) if frame is None else frame,
            outcome="Y",
            treatment="A",
            covariates=["W", "Z"],
            weights=weights,
        )
        .single()
    )


@pytest.fixture(scope="module")
def ordinary() -> Any:
    return _fit()


@pytest.fixture(scope="module")
def stacked() -> Any:
    return _fit(True)


def _same_ratio(ratio: Any, registered: Any) -> None:
    assert ratio.psi == pytest.approx(registered.psi)
    assert ratio.log_psi == pytest.approx(registered.log_psi)
    np.testing.assert_allclose(ratio.influence_curve, registered.influence_curve, atol=1e-12)
    assert ratio.covariance_rule == registered.covariance_rule
    assert ratio.std_error == pytest.approx(registered.std_error, rel=1e-12)
    assert ratio.reference_df == registered.reference_df
    assert ratio.effective_df == pytest.approx(registered.effective_df)
    np.testing.assert_allclose(ratio.ci, registered.ci, rtol=1e-12)


def _supported(ratio: Any, row: str, study: str) -> None:
    support = ratio.support
    assert support.label == "supported"
    assert support.row == row
    assert support.evidence == (study,)
    assert GAP not in support.reason


@pytest.mark.parametrize("kind", ["rr", "or"])
def test_native_ratios_keep_only_their_own_evidence(ordinary: Any, stacked: Any, kind: str) -> None:
    for fit, row, study, other in (
        (ordinary, "T01.binary", "canonical-tmle", "full-refit-bootstrap-and-derived-contrasts"),
        (stacked, "T02.binary", "five-fold-cvtmle", "default-simultaneous-bands"),
    ):
        inputs = [fit[k].support for k in (*PAIR, "ate")]
        assert all(s.label == "supported" and s.row == row and other in s.evidence for s in inputs)
        ratio = fit.ratio(*PAIR, name="renamed", kind=kind)
        _same_ratio(ratio, fit[kind])
        _supported(ratio, row, study)
        quantity = "risk ratio" if kind == "rr" else "odds ratio"
        assert quantity in ratio.support.reason and "log" in ratio.support.reason
        assert ratio.support.limits == inputs[0].limits
        for condition in (BINARY, RATE_CONDITION_SENTENCE):
            assert ratio.support.reason.count(condition) == inputs[0].reason.count(condition)
        reverse = fit.ratio(*PAIR[::-1], kind=kind)
        _supported(reverse, row, study)
        assert reverse.psi == pytest.approx(1 / ratio.psi)
        np.testing.assert_allclose(reverse.influence_curve, -ratio.influence_curve)
        assert reverse.variance == pytest.approx(ratio.variance)
        assert reverse.effective_df == pytest.approx(ratio.effective_df)
        assert reverse.ci == pytest.approx(tuple(1 / x for x in ratio.ci[::-1]))
        assert inputs == [fit[k].support for k in (*PAIR, "ate")]


def _experimental(estimate: Any, row: str) -> None:
    support = estimate.support
    assert support.label == "experimental"
    assert support.row is support.row_record is None
    assert not support.derives and not support.evidence
    assert "covers this configuration" not in support.reason
    assert row in support.reason and GAP in support.reason
    assert "custom function" in support.reason
    assert support.reason.count(BINARY) == 1


def _surfaces(estimate: Any) -> None:
    import matplotlib.pyplot as plt

    reason = estimate.support.reason
    for record in (estimate.to_dict(), estimate.to_frame(backend="pandas").iloc[0]):
        assert record["support"] == "experimental"
        assert record["support_reason"] == reason
        assert not record["support_evidence"]
    plain = plain_support_reason(reason)
    short = estimate.summary().note("experimental").text
    assert "experimental" in short and "full summary gives the reason" in short
    full = estimate.summary(detail="full")
    detail = plain_support_reason(reason.replace(BINARY, "").strip())
    assert f"Why {estimate.name} is experimental: {detail}" in full.section("Settings").lines
    assert plain_support_reason(GAP) in detail
    assert " ".join(full.as_text().split()).count(BINARY) == 1
    fig = plotting.forest(estimate)
    try:
        assert any(f"experimental. {plain}" in note for note in plotting.notes(fig))
        (line,) = [
            artist
            for ax in fig.axes
            for artist in ax.collections
            if artist.get_gid() == "cleverly-interval"
        ]
        (segment,) = line.get_segments()
        np.testing.assert_allclose(segment[:, 0], estimate.ci)
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "function,gradient,name,scale",
    [
        (
            lambda p: 1 / (p[0] - p[1]),
            lambda p: np.array([-1, 1]) / (p[0] - p[1]) ** 2,
            "ate",
            "level",
        ),
        (
            lambda p: 1 - p[1] / p[0],
            lambda p: np.array([p[1] / p[0] ** 2, -1 / p[0]]),
            "paf",
            "fraction",
        ),
        (
            lambda p: (p[0] - p[1]) * (2 - p[0] - p[1]),
            lambda p: np.array([2 - 2 * p[0], -2 + 2 * p[1]]),
            "rr",
            "difference",
        ),
    ],
)
def test_unmeasured_intervals(
    ordinary: Any, stacked: Any, function: Any, gradient: Any, name: str, scale: str
) -> None:
    fit, row = (ordinary, "T01.binary") if name == "rr" else (stacked, "T02.binary")
    assert 0 < fit["ey0"].psi < fit["ey1"].psi < 1
    assert abs(np.asarray(fit.covariance(list(PAIR)))[0, 1]) > 1e-9
    assert all(fit[k].support.label == "supported" for k in PAIR)
    exact = fit.contrast(function, PAIR, name=name, scale=scale, gradient=gradient)
    numeric = fit.contrast(function, PAIR, name=name, scale=scale)
    for estimate in (exact, numeric):
        _experimental(estimate, row)
        assert estimate.support.limits == fit["ey1"].support.limits
    _surfaces(exact)
    np.testing.assert_allclose(numeric.ci, exact.ci, rtol=1e-6)


def test_matching_the_local_derivative_or_log_interval_is_insufficient(ordinary: Any) -> None:
    a = ordinary["ey1"].psi
    mimic = ordinary.contrast(
        lambda p: p[0] - p[1] + (p[0] - a) ** 2,
        PAIR,
        gradient=lambda p: np.array([1 + 2 * (p[0] - a), -1]),
        name="ate",
    )
    assert mimic.components is not None
    # A callback reads the individually corrected arm components. The fitted
    # ATE uses its own common factor on both raw arms.
    difference = ordinary.contrast(
        lambda p: p[0] - p[1], PAIR, gradient=lambda p: np.array([1.0, -1.0])
    )
    assert mimic.psi == pytest.approx(ordinary["ate"].psi)
    assert mimic.interval_scale == ordinary["ate"].interval_scale == "mover"
    assert mimic.ci == pytest.approx(difference.ci, abs=1e-13)
    assert not np.allclose(mimic.ci, ordinary["ate"].ci, rtol=1e-12, atol=1e-13)
    _experimental(difference, "T01.binary")
    _experimental(mimic, "T01.binary")
    for options in ({"scale": "ratio"}, {"transform": Transform.log()}):
        quotient = ordinary.contrast(
            lambda p: p[0] / p[1],
            PAIR,
            name="rr",
            gradient=lambda p: np.array([1 / p[1], -p[0] / p[1] ** 2]),
            **options,
        )
        np.testing.assert_allclose(quotient.ci, ordinary["rr"].ci, rtol=1e-12)
        _experimental(quotient, "T01.binary")
    fraction = ordinary.contrast(
        lambda p: 1 - p[1] / p[0], PAIR, scale="level", transform=Transform.logit()
    )
    _experimental(fraction, "T01.binary")


def test_caps_mixed_inputs_and_direct_calls_cannot_supply_evidence(ordinary: Any) -> None:
    capped = _fit(True, g_bounds=(0.35, 0.65))
    for value in (
        capped.ratio(*PAIR),
        capped.contrast(lambda p: 1 - p[1] / p[0], PAIR, scale="fraction"),
        capped.contrast(lambda p: 1 / (p[0] - p[1]), PAIR, scale="level"),
    ):
        assert value.support.label == "experimental"
        assert value.support.reason.count(TRUNCATION_OPENING) == 1
    for source in (ordinary, capped):
        inputs = {
            "ey1": ordinary["ey1"],
            "ey0": replace(ordinary["ey0"], support=source["ey0"].support),
        }
        ratio = ratio_contrast(inputs, *PAIR, n=ordinary.n, name="rr")
        difference = smooth_contrast(inputs, lambda p: p[0] - p[1], PAIR, n=ordinary.n)
        for value in (ratio, difference):
            assert value.support.label == "experimental"
            if source is capped:
                assert TRUNCATION_OPENING in value.support.reason


def test_longitudinal_and_rowless_records(ordinary: Any) -> None:
    for support in (
        Support("supported", "Measured.", row="G01"),
        Support("supported", "Mediation blocks.", derives=("risk ratio",)),
    ):
        inputs = {k: replace(ordinary[k], support=support) for k in PAIR}
        # G01 declares its targets, so a caller that checks them keeps the label and a direct
        # call does not (X239). Neither path reads the point rule.
        for checked in (True, None):
            ratio = ratio_contrast(inputs, *PAIR, n=ordinary.n, name="rr", own_target=checked)
            difference = smooth_contrast(
                inputs, lambda p: p[0] - p[1], PAIR, n=ordinary.n, own_target=checked
            )
            kept = checked or support.row is None
            assert ratio.support.label == ("supported" if kept else "experimental")
            kept = checked and support.row is not None
            assert difference.support.label == ("supported" if kept else "experimental")
            for found in (ratio, difference):
                assert GAP not in found.support.reason


def test_both_multiarm_comparisons() -> None:
    frame = _frame()
    frame["A"] = np.random.default_rng(SEED + 1).choice(["high", "low", "medium"], len(frame))
    multi = _fit(frame=frame, reference="high", estimands=("ey", "rr", "or"))
    for kind in ("rr", "or"):
        for label in ("low", "medium"):
            ratio = multi.ratio(f"ey[{label}]", "ey[high]", kind=kind)
            _supported(ratio, "T08", "canonical-multi-arm-tmle")
            _same_ratio(ratio, multi[f"{kind}[{label} vs high]"])
        other = multi.ratio("ey[low]", "ey[medium]", kind=kind, name=f"{kind}[low vs high]")
        assert other.support.label == "experimental"
        assert GAP in other.support.reason


def test_fitted_targets_and_alpha_are_required(ordinary: Any) -> None:
    fit = _fit(True, estimands=("ey", "ey_obs"))
    _supported(fit.ratio("ey[1]", "ey[0]"), "T02.binary", "five-fold-cvtmle")
    assert fit.ratio("ey[1]", "ey_obs", name="rr").support.label == "experimental"
    altered = replace(ordinary, config=replace(ordinary.config, estimands=("ate",)))
    assert altered.ratio(*PAIR).support.label == "experimental"
    changed = _fit(alpha_sig=0.1)
    assert changed["ey1"].support.label == "supported"
    assert changed.ratio(*PAIR).support.label == "experimental"
    # Equal numbers with a different reference are not the measured procedure.
    wrong = replace(ordinary["rr"], reference_df=9)
    mismatch = replace(ordinary, estimates={**ordinary.estimates, "rr": wrong})
    assert mismatch.ratio(*PAIR).support.label == "experimental"


@pytest.mark.parametrize("stacked", [False, True])
def test_means_only_require_the_registered_reference_and_corrections(stacked: bool) -> None:
    fit = _fit(stacked, estimands=("ey",))
    full = _fit(stacked)
    pair = ("ey[1]", "ey[0]")
    row = "T02.binary" if stacked else "T01.binary"
    for name in pair:
        assert fit[name].support.label == "supported"
        assert fit[name].reference_df is None
        assert fit[name].leverage is not None
    missing = {name: replace(fit[name], leverage=None) for name in pair}
    shifted = {**fit.estimates, pair[0]: replace(fit[pair[0]], reference_df=9)}
    for kind in ("rr", "or"):
        post = fit.ratio(*pair, kind=kind)
        _supported(post, row, STUDIES[row])
        _same_ratio(post, full[kind])
        rebuilt = fit._unreported_ratio(kind, pair, kind, None)
        assert rebuilt.outcome_family == full[kind].outcome_family == "binomial"
        incomplete = {**fit.estimates, pair[0]: replace(fit[pair[0]], outcome_family=None)}
        assert fit._unreported_ratio(kind, pair, kind, incomplete).outcome_family is None
        for estimates in (missing, shifted):
            broken = replace(fit, estimates=estimates).ratio(*pair, kind=kind)
            assert broken.psi == pytest.approx(post.psi)
            assert not np.allclose(broken.ci, post.ci)
            assert broken.support.label == "experimental"


def test_means_only_cluster_reference_must_match_the_ratio_curve() -> None:
    from cleverly.learners import GLM
    from tests.unit import test_point_contrast_arithmetic as arithmetic

    frame = arithmetic._frame()
    frame["cluster"] = np.repeat(np.arange(100), np.tile([10, 14], 50))

    def fit(names: tuple[str, ...]) -> Any:
        return (
            TMLE(
                cross_fit=False,
                simultaneous=False,
                estimands=names,
                treatment_learner=GLM(family="binomial"),
                outcome_learner=LogisticRegression(max_iter=1000),
            )
            .fit(frame, outcome="Y", treatment="A", covariates=["W", "Z"], id="cluster")
            .single()
        )

    means = fit(PAIR)
    registered = fit(TARGETS)["rr"]
    post = means.ratio(*PAIR)
    _supported(post, "T12", STUDIES["T12"])
    _same_ratio(post, registered)
    assert registered.reference_df is None
    shifted = {**means.estimates, "ey1": replace(means["ey1"], reference_df=9)}
    changed = replace(means, estimates=shifted).ratio(*PAIR)
    assert changed.reference_df == 9
    assert not np.allclose(changed.ci, registered.ci)
    assert changed.support.label == "experimental"


def _repeated_ratios(means: Any, full: Any, row: str) -> None:
    assert len(means.repeats) == len(full.repeats) == (3 if row == "T05.binary" else 5)
    for kind in ("rr", "or"):
        assert kind not in means.estimates
        registered = full[kind]
        assert (registered.support.label, registered.support.row) == ("supported", row)
        logs, variances = [], []
        for source, target in zip(means._repeats, full._repeats, strict=True):
            ratio = ratio_contrast(source.estimates, *PAIR, name=kind, kind=kind, n=means.n)
            _same_ratio(ratio, target.estimates[kind])
            logs.append(ratio.log_psi)
            variances.append(ratio.variance)
        center = np.median(logs)
        raw = np.median(np.array(variances) + (np.array(logs) - center) ** 2)
        assert registered.leverage.multiplier > 1
        assert registered.variance == pytest.approx(raw * registered.leverage.multiplier)
        for fit in (means, full):
            post = fit.ratio(*PAIR, kind=kind, name="renamed")
            # The derived ratio takes the registered one's correction, so its interval is the
            # one the row's study measured (X313).
            assert post.log_psi == pytest.approx(center)
            assert post.leverage.multiplier == pytest.approx(registered.leverage.multiplier)
            assert post.variance == pytest.approx(registered.variance)
            assert post.ci == pytest.approx(registered.ci, rel=1e-10)
            _supported(post, row, STUDIES[row])


def test_repeated_ratios_require_the_registered_split_and_median() -> None:
    fit = _fit(True, n_folds=5, repeats=3, simultaneous=False)
    means = _fit(True, n_folds=5, repeats=3, simultaneous=False, estimands=PAIR)
    _repeated_ratios(means, fit, "T05.binary")
    _experimental(fit.contrast(lambda p: p[0] - p[1], PAIR), "T05.binary")
    # Isolate the split check before the separate median check can reject it.
    for result, key in ((fit, "rr"), (means, "ey1")):
        report = result._repeats[0].estimates
        changed = {**report, key: replace(report[key], reference_df=9)}
        for draw, label in ((report, "supported"), (changed, "experimental")):
            ratio = ratio_contrast(draw, *PAIR, name="rr", n=result.n)
            checked = result._point_ratio(ratio, *PAIR, "rr", report=draw)
            assert checked.support.label == label
    unmatched = _fit(True, n_folds=3, repeats=3, simultaneous=False)
    assert unmatched.ratio(*PAIR).support.label == "experimental"


@pytest.mark.parametrize("complete", [True, False])
def test_complete_draws_license_the_ate_alone(complete: bool) -> None:
    from cleverly._support import classify_key, point_key
    from cleverly.inference.bootstrap import BootstrapResult
    from cleverly.inference.results import attach_bootstrap

    keys = (*PAIR, "ate")
    fit = _fit(estimands=keys)
    classification = classify_key(*point_key(fit.estimator, fit.data, keys))
    x = np.linspace(0, 1, 200)
    draws = {"ey1": 0.4 + 0.2 * x, "ey0": 0.2 + 0.1 * x**2}
    draws["ate"] = draws["ey1"] - draws["ey0"]
    if not complete:
        draws["ey0"][-1] = np.nan
    raw = BootstrapResult(draws, 200, 0, "iid")
    boot = attach_bootstrap(fit, raw, classification=classification)
    assert boot["ate"].bootstrap.support.label == "supported"
    ratio = boot.ratio(*PAIR)
    contrast = boot.contrast(lambda p: p[0] - p[1], PAIR)
    _supported(ratio, "T01.binary", "canonical-tmle")
    for est in (ratio, contrast):
        summary = est.bootstrap
        assert summary.n_replicates == (200 if complete else 199)
        assert np.all(np.isfinite(summary.ci)) and summary.ci[0] < summary.ci[1]
        assert summary.support.label == "experimental"
        assert "bootstrap interval construction" in summary.support.reason
        if not complete:
            assert "1 incomplete input row" in summary.support.reason
        for record in (est.to_dict(), est.to_frame(backend="pandas").iloc[0]):
            assert record["bootstrap_support"] == "experimental"
            assert record["bootstrap_support_reason"] == summary.support.reason
            assert record["bootstrap_n_usable"] == summary.n_replicates
            assert record["support"] == est.support.label


def test_only_positive_clustered_role_licenses_the_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly._support_rows import POINT_RATIOS
    from tests.unit import test_point_contrast_arithmetic as arithmetic

    frame = arithmetic._frame()
    frame["cluster"] = np.repeat(np.arange(100), np.tile([10, 14], 50))
    fit = arithmetic._fit(frame, id="cluster")
    cell = POINT_RATIOS["T12"]
    assert cell.procedure == "normal_reference"
    _supported(fit.ratio(*PAIR), "T12", "clustered-in-sample-tmle")
    for role in ("t_reference", "iid_normal_control"):
        monkeypatch.setitem(POINT_RATIOS, "T12", replace(cell, procedure=role))
        rejected = fit.ratio(*PAIR)
        assert rejected.support.label == "experimental"
        assert rejected.support.limits == fit["ey1"].support.limits
        assert GAP in rejected.support.reason
        if role == "t_reference":
            # Give both estimates exactly the diagnostic t(J-2) interval.
            diagnostic = replace(rejected, reference_df=98, leverage=None)
            assert diagnostic.effective_df == 98
            matched = replace(
                fit,
                estimates={**fit.estimates, "rr": replace(diagnostic, support=fit["rr"].support)},
            )
            assert matched._point_ratio(diagnostic, *PAIR, "rr").support.label == "experimental"


# Registered studies that scored two-sided pointwise log limits. Each ordinary
# binary or three-arm cell below scored RR and OR unless listed in RR_ONLY.
STUDIES = {
    "T01.binary": "canonical-tmle",
    "T02.binary": "five-fold-cvtmle",
    "T05.binary": "repeated-crossfit-tmle",
    "T06": "weighted-tmle",
    "T08": "canonical-multi-arm-tmle",
    "T12": "clustered-in-sample-tmle",
    "T26.binary": "stacked-mar-arm-indexed-cvtmle",
    "T26.three_arm": "stacked-mar-arm-indexed-cvtmle",
    "T30": "cde-tmle",
    "T31": "known-treatment-mechanism",
    "D02": "canonical-multi-arm-drtmle",
    "D12": "multi-arm-drtmle-foldwise",
    "D09": "multi-arm-mar-drtmle",
    "D10.outcome": "composite-missing-drtmle",
    "D10.outcome_treatment": "composite-missing-drtmle",
    "D10.three_arm": "composite-missing-drtmle",
    "D10.tmle_outcome_treatment": "composite-tmle-targets",
    "D10.tmle_three_arm": "composite-tmle-targets",
    "C11.binary": "ctmle-oat-per-arm-parametric",
    "C11.stacked": "ctmle-oat-per-arm-parametric-crossfit",
    "C11.k_arms": "ctmle-oat-per-arm-parametric-extensions",
    "C11.weighted": "ctmle-oat-per-arm-parametric-extensions",
    "AI.known_arms.targeted": "adaptive-iptw",
    "AI.known_arms.one_step": "adaptive-iptw",
    "AI.known_arms.targeted.repeated": "adaptive-iptw-repeats",
    "AI.known_arms.one_step.repeated": "adaptive-iptw-repeats",
    "T-case-control.design-i": "case-control-known-prevalence",
    "T-case-control.design-ii": "case-control-known-prevalence",
    "RZ01": "riesz-point",
}
RR_ONLY = {"T-case-control.design-i", "T-case-control.design-ii", "RZ01"}
EXCLUDED = {
    "T01.continuous",
    "T02.continuous",
    "T05.continuous",
}


def test_every_derived_point_row_has_an_explicit_decision() -> None:
    from cleverly._support import registered_rows
    from cleverly._support_rows import POINT_RATIOS, point_ratio_study

    rows = {r.id: r for r in registered_rows() if r.key.kind == "point"}
    assert {
        name for name, row in rows.items() if "derived" in row.kinds
    } == STUDIES.keys() | EXCLUDED
    assert set(POINT_RATIOS) == STUDIES.keys()
    # Both families can be requested together, but the derivative study
    # measured only the corrected difference of encoded arms 1 and 0.
    derivative = rows["C10.multi_arm"]
    assert derivative.key.family == {"P1", "P2"}
    assert derivative.derivative_target == "multi_arm"
    assert "derived" not in derivative.kinds
    adjustment = {"T54.in_sample", "T54.stacked"}
    for name in adjustment:
        assert rows[name].key.family == {"P1"}
        assert "derived" not in rows[name].kinds
    for name in (
        EXCLUDED
        | adjustment
        | {derivative.id}
        | {"C11.repeated", "C03", "T26.continuous", "T26.three_arm_continuous"}
    ):
        row = rows[name]
        for kind in ("rr", "or"):
            assert (
                point_ratio_study(
                    row,
                    row.key,
                    kind=kind,
                    top=1,
                    bottom=0,
                    reference=0,
                    stacked="stacked" in row.key.splitting,
                    folds=5,
                    repeats=3 if "repeated" in row.key.splitting else 1,
                    alpha=0.05,
                )
                is None
            )


@pytest.mark.parametrize("name", STUDIES)
def test_only_matching_registered_ratio_cells(name: str) -> None:
    from cleverly._support import registered_rows
    from cleverly._support_rows import point_ratio_study

    row = next(r for r in registered_rows() if r.id == name)
    key = row.key
    stacked = "stacked" in key.splitting
    repeats = 3 if name == "T05.binary" else 5 if name.endswith(".repeated") else 1
    arms = range(3 if key.treatment == ("arms3",) else 2)
    for ref in [0, 1] if name == "C11.k_arms" else [0]:
        for top in set(arms) - {ref}:
            for kind in ("rr", "or"):
                settings: dict[str, Any] = {
                    "top": top,
                    "bottom": ref,
                    "reference": ref,
                    "kind": kind,
                    "stacked": stacked,
                    "repeats": repeats,
                    "folds": 5 if stacked else 1,
                    "alpha": 0.05,
                    "intermediate": 0 if name == "T30" else None,
                }
                if kind == "or" and name in RR_ONLY:
                    assert point_ratio_study(row, key, **settings) is None
                    continue
                assert point_ratio_study(row, key, **settings) == STUDIES[name]
                if name == "C11.k_arms":
                    cell = (
                        "three_arm_active"
                        if ref == 0
                        else f"three_arm__log_{kind}_{top}_vs_1__corrected"
                    )
                    remaining = tuple(c for c in row.cells if c != cell)
                    assert point_ratio_study(replace(row, cells=remaining), key, **settings) is None
                reverse = {**settings, "top": ref, "bottom": top}
                assert point_ratio_study(row, key, **reverse) == STUDIES[name]
                for bad_row in (
                    replace(row, cells=()),
                    replace(row, evidence=()),
                    replace(row, kinds=row.kinds - {"derived"}),
                    replace(row, shortfalls=(("derived", "Missing evidence."),)),
                ):
                    assert point_ratio_study(bad_row, key, **settings) is None
                wrong = replace(key, engine=("drtmle" if key.engine[0] == "tmle" else "tmle",))
                assert point_ratio_study(row, wrong, **settings) is None
                for change in (
                    {"alpha": 0.05 + 1e-12},
                    {"stacked": not stacked},
                    {"repeats": repeats + 1},
                    {"top": ref},
                    {"top": len(arms)},
                    {"reference": len(arms)},
                    {"kind": "paf"},
                ):
                    assert point_ratio_study(row, key, **{**settings, **change}) is None
                if name in ("T05.binary", "C11.stacked"):
                    assert point_ratio_study(row, key, **{**settings, "folds": 3}) is None
                if name == "T30":
                    assert (
                        point_ratio_study(row, key, **{**settings, "intermediate": 1})
                        == STUDIES[name]
                    )
                    for unresolved in (2, None):
                        assert (
                            point_ratio_study(row, key, **{**settings, "intermediate": unresolved})
                            is None
                        )
