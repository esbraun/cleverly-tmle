"""Derivative C-TMLE support follows the measured difference and completed interval."""

from __future__ import annotations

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
        "alpha": study.ALPHA,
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
        targeting=Targeting(
            g_bounds=laws.G_BOUNDS, submodel_alpha=study.ALPHA, max_iter=100, tol=1e-10
        ),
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
        mismatch = _fit(design, ALL, alpha=0.9995)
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
