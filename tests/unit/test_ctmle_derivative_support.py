"""Derivative C-TMLE support follows the measured difference and completed interval."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import (
    ATE,
    CausalStudy,
    CollaborativeTMLEMethod,
    CounterfactualMean,
    CrossFitting,
    Inference,
    ModelSpec,
    OddsRatio,
    PointTreatment,
    RiskRatio,
    Targeting,
    _support,
)
from cleverly.estimators import CTMLE
from tests.studies import canonical_ctmle_derivative as study
from tests.studies import ctmle_derivative_laws as laws

BINARY = ("in_sample", "stacked", "missing_outcome", "clustered")
DESIGNS = (*BINARY, "multi_arm")
ALL = ("ate", "ey", "rr", "or")
SLUG = "ctmle-derivative"
FIRST = "ate[1.0 vs 0.0]"
SECOND = "ate[2.0 vs 0.0]"
PROCEDURE = "did not check this interval procedure"


def _frame(design: str) -> Any:
    if design == "missing_outcome":
        return laws.MISSING_OUTCOME.sample(2000, 420615)
    if design == "clustered":
        return laws.CLUSTERED.sample(2000, 420616)
    if design == "multi_arm":
        frame = laws.THREE_ARM.sample(3000, 420613)
        # Break treatment-confounder association for a dense control on all three arms.
        frame["A"] = np.arange(len(frame), dtype=float) % 3
        return frame
    return laws.PRIMARY.sample(2000, 420614)


def _fit(design: str, names: tuple[str, ...], *, frame: Any = None, **options: Any) -> Any:
    missing = design == "missing_outcome"
    settings: dict[str, Any] = {
        "strategy": "derivative",
        "lambdas": study.declared_pair(),
        "learner_folds": 10,
        "outcome_learner": study.outcome_learner(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "missingness_learner": LogisticRegression(max_iter=1000) if missing else None,
        "cross_fit": design in ("stacked", "clustered"),
        "n_folds": 5,
        "estimands": names,
        "reference": 0.0,
        "simultaneous": False,
        "g_bounds": laws.G_BOUNDS,
        "stratify_folds": "none",
        "max_iter": 100,
        "tol": 1e-10,
        "random_state": 0,
    }
    return (
        CTMLE(**{**settings, **options})
        .fit(
            _frame(design) if frame is None else frame,
            outcome="Y",
            treatment="A",
            covariates=list(laws.COVARIATES),
            delta="Delta" if missing else None,
            id="cluster" if design == "clustered" else None,
        )
        .single()
    )


def _check(estimate: Any, design: str, *, measured: bool = False, sparse: bool = False) -> None:
    record = estimate.support
    assert record.row == "C10." + design, record
    assert np.isfinite(estimate.ci).all()
    assert (estimate.inference == "sparse_arm_plugin") == sparse
    assert ("F44" in record.evidence) == sparse
    if sparse:
        assert f"{estimate.leverage.label_count:.0f} effective rows" in record.reason
    else:
        assert estimate.inference == "influence_curve"
    positive = measured and not sparse
    assert record.label == ("supported" if positive else "experimental"), record
    assert (SLUG in record.evidence) == positive
    target = "second and first encoded arms" if design == "multi_arm" else "binary ATE"
    assert (target in record.reason) == (not measured)
    if measured:
        assert PROCEDURE not in record.reason


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("stem", ALL)
def test_public_request(design: str, stem: str) -> None:
    missing = design == "missing_outcome"
    data = CausalStudy(
        _frame(design),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=laws.COVARIATES,
            missingness="Delta" if missing else None,
            cluster="cluster" if design == "clustered" else None,
        ),
    )
    request = {
        "ate": ATE(reference=0),
        "ey": CounterfactualMean(),
        "rr": RiskRatio(reference=0),
        "or": OddsRatio(reference=0),
    }[stem]
    method = CollaborativeTMLEMethod(
        strategy="derivative",
        lambdas=study.declared_pair(),
        models=ModelSpec(
            outcome_learner=study.outcome_learner(),
            missingness_learner=LogisticRegression(max_iter=1000) if missing else None,
        ),
        cross_fitting=CrossFitting(
            enabled=design in ("stacked", "clustered"), n_folds=5, learner_folds=10
        ),
        targeting=Targeting(g_bounds=laws.G_BOUNDS, max_iter=100, tol=1e-10),
        inference=Inference(simultaneous=False),
    )
    fit = data.identify(request).estimate(method=method, random_state=0)
    arms = 3 if design == "multi_arm" else 2
    assert len(fit) == (arms if stem == "ey" else arms - 1)
    for name, estimate in fit.items():
        if design in BINARY and stem in ("rr", "or"):
            _unmatched(estimate)
        else:
            _check(estimate, design, measured=name in ("ate", FIRST))


def _unmatched(estimate: Any) -> None:
    assert estimate.support.row is None and estimate.support.label == "experimental"
    assert SLUG not in estimate.support.evidence
    assert "No registered study" in estimate.support.reason


@pytest.mark.parametrize("design", DESIGNS)
def test_mixed_and_separate_requests(design: str) -> None:
    alone = _fit(design, ("ate",))
    mixed = _fit(design, ALL)
    classification = _support.classify(mixed.estimator, mixed.data, ALL)
    assert classification.key.family == {"P1", "P2"}
    assert classification.row is not None
    assert classification.row.key.family == ({"P1"} if design in BINARY else {"P1", "P2"})
    eligible = FIRST if design == "multi_arm" else "ate"
    assert len(mixed) == (9 if design == "multi_arm" else 5)
    for name, estimate in mixed.items():
        _check(estimate, design, measured=name == eligible)
    for name, estimate in alone.items():
        _check(estimate, design, measured=name == eligible)
        assert estimate.support == mixed[name].support
        assert estimate.ci == pytest.approx(mixed[name].ci, rel=1e-10)
    for names in (("ey",), ("rr",), ("or",)):
        separate = _fit(design, names)
        assert separate
        for estimate in separate.values():
            if design in BINARY and names != ("ey",):
                _unmatched(estimate)
            else:
                _check(estimate, design)
    if design in BINARY:
        aliases = _fit(design, ("ate", "ey0", "ey1"))
        for name in ("ey0", "ey1"):
            _check(aliases[name], design)
        assert aliases["ate"].support == alone["ate"].support
        for number in (0.9995, study.ALPHA):
            mismatch = _fit(design, ALL, alpha=number)
            _unmatched(mismatch["ate"])
            assert "submodel_alpha" in mismatch["ate"].support.reason
        tight = _fit(design, ALL, g_bounds=(0.1, 0.9))
        assert tight["ate"].support.label == "experimental"
        assert "narrower" in tight["ate"].support.reason.lower()


@pytest.mark.parametrize(("seed", "sparse"), [(78021, 2), (420613, 1), (None, 0)])
def test_each_operand_controls_sparsity(seed: int | None, sparse: int) -> None:
    if seed is None:
        frame = _frame("multi_arm")
        frame["A"] = np.repeat([0.0, 1.0, 2.0], [100, 1450, 1450])
        fit = _fit("multi_arm", ALL, frame=frame)
    else:
        fit = _fit("multi_arm", ALL, frame=laws.THREE_ARM.sample(2000, seed), lambdas=None)
    levels = [fit[f"ey[{i}.0]"] for i in range(3)]
    counts = [e.leverage.label_count for e in levels]
    assert [i for i, count in enumerate(counts) if count < 160] == [sparse]
    for i, level in enumerate(levels):
        _check(level, "multi_arm", sparse=i == sparse)
    for i in (1, 2):
        for stem in ("ate", "rr", "or"):
            pair = fit[f"{stem}[{i}.0 vs 0.0]"]
            assert pair.leverage.label_count == pytest.approx(min(counts[0], counts[i]))
            _check(pair, "multi_arm", measured=i == 1 and stem == "ate", sparse=sparse in (0, i))
    if seed == 78021:
        _sweep(fit)


def _sweep(fit: Any) -> None:
    table = fit.diagnostics.truncation_curve(bounds=[0.025, 0.1]).to_frame()
    fitted = table[table["is_fitted_bound"]].set_index("estimand")
    assert set(fitted.index) == set(fit)
    for name, e in fit.items():
        row = fitted.loc[name]
        assert (row["ci_lower"], row["ci_upper"]) == pytest.approx(e.ci, rel=1e-9)
        if e.support.label == "experimental":
            assert row["support"] == "experimental"
            assert row["support_reason"] == e.support.reason
        else:
            assert row["support"] != "experimental"
    narrow = table[~table["is_fitted_bound"]]
    assert set(narrow["estimand"]) == set(fit)
    assert set(narrow["support"]) == {"experimental"}
    assert all("narrower" in reason for reason in narrow["support_reason"])


def test_native_identity_survives_cache_hits_and_rejects_ambiguity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = _fit("in_sample", ("ate",), reference=None)
    _check(binary["ate"], "in_sample", measured=True)
    reverse = _fit("in_sample", ("ate",), reference=1)
    _check(reverse["ate"], "in_sample")
    frame = _frame("multi_arm")
    frame["A"] = frame["A"].map({0.0: "0", 1.0: "01 vs 0", 2.0: "1"})
    relabelled = _fit("multi_arm", ("ate",), frame=frame, reference="0")
    _check(relabelled["ate[01 vs 0 vs 0]"], "multi_arm", measured=True)
    _check(relabelled["ate[1 vs 0]"], "multi_arm")
    changed = _fit("multi_arm", ("ate",), reference=2)
    for e in changed.values():
        _check(e, "multi_arm")
    fit = _fit("multi_arm", ("ate",))
    _check(fit[FIRST], "multi_arm", measured=True)
    resolve = _support._derivative_estimands
    assert resolve(fit.estimator, fit.data, ("ate",)) == {FIRST}
    for missing in ((), ("ey",), (FIRST,), ("ate", "ate")):
        assert not resolve(fit.estimator, fit.data, missing)
    monkeypatch.setattr(type(fit.data), "arm_label", lambda self, code: min(code, 1.0))
    assert not resolve(fit.estimator, fit.data, ("ate",))


def test_procedure_is_required_even_with_a_measured_name() -> None:
    fit = _fit("in_sample", ("ate",))
    e = fit["ate"]
    classification = _support.classify(fit.estimator, fit.data, ("ate",))
    one, zero = e.components

    def check(candidate: Any, kind: Any = "wald") -> Any:
        return _support.support_for(
            classification,
            candidate.inference,
            kind=kind,
            estimand="ate",
            completed_estimate=candidate,
        )

    assert check(e) == e.support and e.support.label == "supported"
    for mutated in (
        replace(e, alpha=0.1),
        replace(e, rule_widened=True),
        replace(e, components=(replace(one, rule_widened=True), zero)),
        replace(e, reference_df=10.0),
        replace(e, scale="level"),
        replace(e, components=None),
        replace(e, components=(zero, one)),
        replace(e, components=(replace(one, name="other"), zero)),
        replace(e, leverage=None),
    ):
        record = check(mutated)
        assert record.label == "experimental" and PROCEDURE in record.reason
        assert SLUG not in record.evidence
    for kind in ("point", "wald_t", "bootstrap", "band", "derived"):
        assert check(e, kind).label == "experimental"
    from cleverly.sensitivity._derived import _derived_risk_ratio

    _unmatched(_derived_risk_ratio(fit, "ate"))


def test_only_the_completed_headline_and_equivalent_sweep_qualify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importlib import import_module

    tmle = import_module("cleverly.estimators.tmle")

    fit = _fit("stacked", ALL)
    _check(fit["ate"], "stacked", measured=True)
    (draw,) = fit.repeats
    raw, fluctuations = fit.estimator._retarget_draw(fit.data, draw.nuisance, estimands=ALL)

    def provisional(e: Any) -> None:
        assert e.support.label == "experimental" and PROCEDURE in e.support.reason
        assert "F44" not in e.support.evidence and SLUG not in e.support.evidence

    for report in (draw.estimates, raw):
        provisional(report["ate"])
        assert report["ate"].leverage is None
        provisional(report["rr"])
        assert "binary ATE" in report["rr"].support.reason
    correct = fit.estimator._retarget_leverage
    completed = correct(fit, raw, requested_stems=ALL, fluctuations=[fluctuations])
    assert completed["ate"].support == fit["ate"].support
    assert completed["ate"].ci == pytest.approx(fit["ate"].ci, rel=1e-9)
    for settings in (
        {"requested_stems": ALL},
        {"fluctuations": [fluctuations]},
        {"requested_stems": ALL, "fluctuations": [{}]},
        {"requested_stems": ALL, "fluctuations": [{"mean": None}]},
        {
            "requested_stems": ALL,
            "fluctuations": [{"mean": replace(fluctuations["mean"], targeted=None)}],
        },
    ):
        assert correct(fit, raw, **settings)["ate"].support.label == "experimental"
    with monkeypatch.context() as patch:
        patch.setattr(tmle, "arm_counts", lambda *args, **kwargs: {})
        skipped = correct(fit, raw, requested_stems=ALL, fluctuations=[fluctuations])
        provisional(skipped["ate"])
    with monkeypatch.context() as patch:
        patch.setattr(
            tmle, "score_reason", lambda check: "Unsolved equation in the regression control."
        )
        unsolved = _fit("stacked", ALL)
        provisional(unsolved.repeats[0].estimates["ate"])
        assert "Unsolved equation" in unsolved["ate"].support.reason
        assert unsolved["ate"].support.label == "experimental"
        _sweep(unsolved)
    repeated = _fit("stacked", ("ate",), repeats=3)
    assert len(repeated.repeats) == 3
    assert repeated["ate"].support.label == "experimental"
    assert SLUG not in repeated["ate"].support.evidence


def test_mixed_reporting_and_persistence(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    from cleverly import load
    from cleverly.plotting import _core

    fit = _fit("multi_arm", ALL, simultaneous=True)
    assert fit.simultaneous is not None
    assert fit.simultaneous.support.label == "experimental"
    assert SLUG not in fit.simultaneous.support.evidence
    renamed = fit.contrast(lambda v: v[0] - v[1], ["ey[2.0]", "ey[0.0]"], name=FIRST)
    assert renamed.support.label == "experimental" and SLUG not in renamed.support.evidence
    _check(fit[FIRST], "multi_arm", measured=True)
    frame = fit.to_frame().set_index("estimand")
    for name, e in fit.items():
        record = e.support
        assert _support.before_target_check(record) == record
        assert frame.loc[name, "support"] == record.label
        assert frame.loc[name, "support_limits"] == ";".join(record.limits)
        if name != FIRST:
            assert frame.loc[name, "support_reason"] == record.reason
            assert frame.loc[name, "support_evidence"] == ";".join(record.evidence)
    for summary in (fit.summary(), fit.summary(detail="full")):
        assert [cell.value for cell in summary.table("estimates").column("support")] == [
            e.support.label for e in fit.values()
        ]
    assert "second and first encoded arms" in str(fit.summary(detail="full"))
    fig = fit.plot()
    try:
        assert {t.get_text() for ax in fig.axes for t in ax.get_yticklabels()} == set(fit)
        notes = _core.note_text(fig)
        assert "experimental" in notes and "second and first encoded arms" in notes
        assert FIRST not in notes
        assert all(name in notes for name in fit if name != FIRST)
    finally:
        plt.close(fig)
    path = tmp_path / "mixed.joblib"
    fit.save(path)
    restored = load(path)
    for name, e in fit.items():
        assert restored[name].support == e.support
        assert restored[name].ci == e.ci
    _sweep(restored)


def test_restriction_changes_no_estimates(monkeypatch: pytest.MonkeyPatch) -> None:
    restricted = _fit("multi_arm", ALL)
    classify = _support.classify_key

    def unrestricted(*args: Any, **kwargs: Any) -> Any:
        result = classify(*args, **kwargs)
        if result.row is not None and result.row.id == "C10.multi_arm":
            return replace(result, row=replace(result.row, derivative_target=None))
        return result

    monkeypatch.setattr(_support, "classify_key", unrestricted)
    control = _fit("multi_arm", ALL)
    assert control[SECOND].support.label == "supported"
    assert restricted[SECOND].support.label == "experimental"
    for name, e in restricted.items():
        other = control[name]
        assert e.inference == other.inference
        np.testing.assert_allclose(e.influence_curve, other.influence_curve, rtol=1e-12, atol=1e-14)
        assert (e.psi, e.std_error, *e.ci) == pytest.approx(
            (other.psi, other.std_error, *other.ci), rel=1e-12, abs=1e-14
        )


@pytest.mark.parametrize("design", ["stacked", "missing_outcome"])
def test_derivative_retarget_requires_the_measured_procedure(design: str) -> None:
    from cleverly.estimators._nuisance import UnfittedPropensity
    from cleverly.exceptions import CapabilityError, DataError

    fit = _fit(design, ALL)
    n = fit.nuisance

    def replay(cache: Any, names: tuple[str, ...] = ALL, **kwargs: Any) -> Any:
        return fit.estimator.retarget(
            fit.data, cache, estimands=names, conditions=fit.config.support_conditions, **kwargs
        )[0]

    intact = replay(n)
    assert intact["ate"].support == fit["ate"].support
    assert intact["ate"].support.label == "supported"
    assert intact["ate"].ci == pytest.approx(fit["ate"].ci, rel=1e-10)
    assert intact["rr"].support.label == "experimental"

    if design == "missing_outcome":
        bare = replace(n, missingness=None)
        removed = replay(bare)["ate"]
        assert removed.support.label == "experimental"
        assert removed.psi == pytest.approx(0.1394982, abs=1e-7)
        restored = replay(bare, missingness=n.missingness)["ate"]
        assert restored.support == intact["ate"].support
        assert restored.ci == pytest.approx(intact["ate"].ci, rel=1e-10)
        return

    plain = replay(replace(n, treatment_partner=None, targeting_outcome=None))["ate"]
    assert plain.leverage is not None
    assert plain.support.label == "experimental"
    assert PROCEDURE in plain.support.reason and SLUG not in plain.support.evidence
    assert plain.ci == pytest.approx((0.08398, 0.17682), abs=5.1e-6)
    unfitted = UnfittedPropensity(np.full_like(n.propensity.values, np.nan), n.propensity.arms)
    with pytest.raises(ValueError, match="never fitted"):
        replay(replace(n, propensity=unfitted))

    assignment = n.folds.assignment

    def with_folds(labels: np.ndarray, count: int = 5) -> Any:
        return replace(n, folds=replace(n.folds, assignment=labels, n_folds=count))

    assert replay(with_folds(assignment[:-1]))["ate"].support.label == "experimental"
    with pytest.raises(DataError, match="fold"):
        replay(with_folds(assignment % 4, 4))
    for labels in (assignment[::-1], 4 - assignment):
        estimate = replay(with_folds(labels))["ate"]
        assert estimate.support == intact["ate"].support
        assert estimate.psi == intact["ate"].psi
    for names in (("ate",), ALL[::-1], ("rr",), ("ate", "att")):
        supported = {k for k, e in replay(n, names).items() if e.support.label == "supported"}
        assert supported == ({"ate"} if names in (("ate",), ALL[::-1]) else set())
    with pytest.raises(CapabilityError):
        replay(n, ("ate", "msm"))
