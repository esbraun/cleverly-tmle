"""Counterfactual designs built per fold are the full designs' rows, byte for byte.

:meth:`CausalData.counterfactual_rows` replaced ``counterfactual_design`` wherever a cross-fit
predicts at a counterfactual treatment, so that a fit no longer holds one ``(n, width)`` copy
of the covariates per arm, level and policy for the whole outcome fit (X106 part K1).  The
change is meant to move no number.  These tests hold it to that: the rows themselves, then the
fitted nuisances and estimates of whole fits against the materialized route, then the
refusals, then a deliberately wrong row builder that the fit-level comparison must catch.
"""

from __future__ import annotations

import dataclasses
import pickle
import tracemalloc
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CapabilityError, DataError
from cleverly.data import CausalData, causal_data
from cleverly.data.causal_data import RowDesign
from cleverly.dose_response import DoseResponse
from cleverly.estimators import DRTMLE, TMLE, AdaptiveIPTW, DoseResponseTMLE, _nuisance
from cleverly.interventions import JointPolicy, LearnedRule, Shift
from cleverly.interventions.tuning import DoseQuantile

LOGIT = LogisticRegression(max_iter=1000)


def _frame(n: int = 600, *, arms: int = 2, seed: int = 11, p: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, p))
    if arms == 2:
        a = rng.binomial(1, expit(0.3 * w[:, 0] - 0.2 * w[:, 1]))
    else:
        logits = np.column_stack([np.zeros(n)] + [0.2 * k * w[:, 0] for k in range(1, arms)])
        prob = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        a = (prob.cumsum(axis=1) > rng.uniform(size=(n, 1))).argmax(axis=1)
    y = rng.binomial(1, expit(-0.3 + 0.4 * a + 0.3 * w[:, 0] - 0.2 * w[:, 1]))
    frame = pd.DataFrame(w, columns=[f"W{k}" for k in range(p)])
    frame["A"] = a
    frame["Y"] = y.astype(float)
    return frame


def _covariates(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("W")]


def _layout(array: np.ndarray) -> tuple[bool, bool]:
    """Memory order, which a learner's BLAS call can read: it must match too."""
    return bool(array.flags.c_contiguous), bool(array.flags.f_contiguous)


def _vector_frame(*, arms: int = 2, z: bool = False, delta: bool = False) -> pd.DataFrame:
    """``A`` with ``arms`` levels and a dose ``D`` that reads it: a vector treatment (X142 9ab)."""
    frame = _frame(arms=arms)
    rng = np.random.default_rng(12)
    frame["D"] = rng.normal(1.0 + 0.3 * frame["W0"] + 0.2 * frame["A"], 0.7)
    if z:
        # Reads both components, so a block built from the wrong treatment moves its model.
        frame["Z"] = rng.binomial(1, expit(-0.2 + 0.6 * frame["A"] + 0.3 * frame["D"]))
        frame["Z"] = frame["Z"].astype(float)
    if delta:
        frame["R"] = (rng.uniform(size=len(frame)) >= 0.15).astype(float)
        frame.loc[frame["R"] == 0.0, "Y"] = np.nan
    return frame


def _vector_data(frame: pd.DataFrame, **declared: Any) -> CausalData:
    data = CausalData.from_frame(
        frame,
        outcome="Y",
        treatment=["A", "D"],
        covariates=_covariates(frame),
        continuous_treatment=["D"],
        **declared,
    )
    assert data.treatment_kind == "vector"
    return data


def _moved(data: CausalData) -> np.ndarray:
    """Component values unlike the observed ones on every row, in both components."""
    assert data.treatment_components is not None
    values = data.treatment_components.copy()
    levels = len(data.component_levels[0])
    values[:, 0] = (values[:, 0] + 1.0) % levels
    values[:, 1] += 0.5
    assert np.all(values != data.treatment_components)
    return values


# --- the rows -----------------------------------------------------------------------------


def _row_cases() -> Iterator[tuple[str, CausalData, Any, float | None]]:
    binary = _frame()
    yield (
        "binary",
        CausalData.from_frame(binary, outcome="Y", treatment="A", covariates=_covariates(binary)),
        1.0,
        None,
    )
    three = _frame(arms=3)
    data3 = CausalData.from_frame(three, outcome="Y", treatment="A", covariates=_covariates(three))
    yield "three arms", data3, 2.0, None
    per_row = np.asarray(three["A"], dtype=float)[::-1].copy()
    yield "per-row arms", data3, per_row, None
    dose = _frame()
    rng = np.random.default_rng(5)
    dose["A"] = np.where(rng.uniform(size=len(dose)) < 0.2, 0.0, rng.uniform(0.0, 3.0, len(dose)))
    data_dose = CausalData.from_frame(
        dose,
        outcome="Y",
        treatment="A",
        covariates=_covariates(dose),
        treatment_kind="continuous",
    ).with_dose_declarations(dose_atoms=(0.0,))
    yield "dose atom, per-row shift", data_dose, np.asarray(dose["A"]) + 0.5, None
    yield "dose atom, fixed dose", data_dose, 0.0, None
    yield "dose atom, fixed dose off the atom", data_dose, 1.5, None
    plain = CausalData.from_frame(
        dose, outcome="Y", treatment="A", covariates=_covariates(dose), treatment_kind="continuous"
    )
    yield "continuous, fixed dose", plain, 1.5, None
    cde = _frame()
    cde["Z"] = np.random.default_rng(6).binomial(1, 0.5, len(cde)).astype(float)
    data_z = CausalData.from_frame(
        cde, outcome="Y", treatment="A", covariates=_covariates(cde), intermediate="Z"
    )
    yield "intermediate level", data_z, 1.0, 0.0
    for arms in (2, 3):
        vector = _vector_data(_vector_frame(arms=arms))
        yield f"vector, {arms} arms + dose", vector, _moved(vector), None
    vector_z = _vector_data(_vector_frame(arms=3, z=True), intermediate="Z")
    yield "vector, intermediate level", vector_z, _moved(vector_z), 0.0


@pytest.mark.parametrize("case", list(_row_cases()), ids=lambda case: case[0])
def test_rows_are_the_full_designs_rows(case: tuple[str, CausalData, Any, float | None]) -> None:
    _, data, value, level = case
    full = data.counterfactual_design(value, intermediate_value=level)
    lazy = data.counterfactual_rows(value, intermediate_value=level)
    assert isinstance(lazy, RowDesign)
    assert lazy.shape == full.shape
    rng = np.random.default_rng(1)
    indices = [
        np.arange(data.n),
        rng.permutation(data.n)[: data.n // 3],
        np.array([7]),
        np.array([], dtype=np.intp),
        np.sort(rng.choice(data.n, 50, replace=False)),
    ]
    for index in indices:
        built = lazy.rows(index)
        expected = full[index]
        assert built.dtype == expected.dtype
        assert built.shape == expected.shape
        assert _layout(built) == _layout(expected)
        assert built.tobytes() == expected.tobytes()
    whole = lazy.rows(None)
    assert whole.tobytes() == full.tobytes()
    assert _layout(whole) == _layout(full)


def _observed_cases() -> Iterator[tuple[str, CausalData, dict[str, Any]]]:
    binary = _frame()
    yield (
        "binary",
        CausalData.from_frame(binary, outcome="Y", treatment="A", covariates=_covariates(binary)),
        {},
    )
    three = _frame(arms=3)
    yield (
        "three arms",
        CausalData.from_frame(three, outcome="Y", treatment="A", covariates=_covariates(three)),
        {},
    )
    unrecorded = _frame(arms=3)
    unrecorded["DeltaA"] = (np.arange(len(unrecorded)) % 5 != 0).astype(float)
    unrecorded.loc[unrecorded["DeltaA"] == 0.0, "A"] = np.nan
    data = CausalData.from_frame(
        unrecorded,
        outcome="Y",
        treatment="A",
        covariates=_covariates(unrecorded),
        treatment_delta="DeltaA",
    )
    yield "unrecorded treatment, filled", data, {"missing_as": 2.0}
    yield "unrecorded treatment, left NaN", data, {}
    cde = _frame()
    # Half ones, and unlike every other column, so a dropped or misplaced column shows.
    cde["Z"] = np.random.default_rng(6).binomial(1, 0.5, len(cde)).astype(float)
    data_z = CausalData.from_frame(
        cde, outcome="Y", treatment="A", covariates=_covariates(cde), intermediate="Z"
    )
    yield "intermediate", data_z, {"include_intermediate": True}
    yield "intermediate present, not asked", data_z, {}
    for arms in (2, 3):
        yield f"vector, {arms} arms + dose", _vector_data(_vector_frame(arms=arms)), {}
    vector_z = _vector_data(_vector_frame(arms=3, z=True), intermediate="Z")
    yield "vector, intermediate", vector_z, {"include_intermediate": True}
    yield "vector, intermediate present, not asked", vector_z, {}


@pytest.mark.parametrize("case", list(_observed_cases()), ids=lambda case: case[0])
def test_observed_rows_are_the_observed_designs_rows(
    case: tuple[str, CausalData, dict[str, Any]],
) -> None:
    _, data, options = case
    full = data.treatment_design(**options)
    lazy = data.observed_rows(**options)
    assert isinstance(lazy, RowDesign)
    assert lazy.covariates is data.covariates
    assert lazy.shape == full.shape
    rng = np.random.default_rng(2)
    for index in (
        np.arange(data.n),
        rng.permutation(data.n)[: data.n // 3],
        np.array([7]),
        np.array([], dtype=np.intp),
    ):
        built = lazy.rows(index)
        assert built.dtype == full.dtype
        assert _layout(built) == _layout(full[index])
        assert built.tobytes() == full[index].tobytes()
    assert lazy.rows(None).tobytes() == full.tobytes()
    assert _layout(lazy.rows(None)) == _layout(full)
    back = pickle.loads(pickle.dumps(lazy))
    assert back.rows(None).tobytes() == full.tobytes()


def test_observed_rows_refuse_as_the_observed_design() -> None:
    frame = _frame()
    data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=_covariates(frame))
    with pytest.raises(DataError, match="no intermediate"):
        data.observed_rows(include_intermediate=True)
    with pytest.raises(DataError):
        data.treatment_design(missing_as=5.0)
    with pytest.raises(DataError):
        data.observed_rows(missing_as=5.0)
    vector = _vector_data(_vector_frame())
    for call in (vector.treatment_design, vector.observed_rows):
        with pytest.raises(DataError, match="no intermediate"):
            call(include_intermediate=True)
        with pytest.raises(CapabilityError):
            call(missing_as=0.0)


@pytest.mark.parametrize("case", list(_row_cases()), ids=lambda case: case[0])
def test_a_pickled_row_design_builds_the_same_rows(
    case: tuple[str, CausalData, Any, float | None],
) -> None:
    _, data, value, level = case
    lazy = data.counterfactual_rows(value, intermediate_value=level)
    back = pickle.loads(pickle.dumps(lazy))
    index = np.array([4, 0, 9])
    assert back.rows(index).tobytes() == lazy.rows(index).tobytes()
    assert back.rows(None).tobytes() == lazy.rows(None).tobytes()
    assert _layout(back.rows(None)) == _layout(lazy.rows(None))


def test_a_constant_row_design_pickles_as_one_row() -> None:
    # A worker process is sent one row per key, not n: the covariates dominate the payload.
    frame = _frame(n=20_000)
    data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=_covariates(frame))
    constant = len(pickle.dumps(data.counterfactual_rows(1.0)))
    per_row = len(pickle.dumps(data.counterfactual_rows(np.ones(data.n))))
    covariates = len(pickle.dumps(data.covariates))
    assert constant < covariates + 2_000
    assert per_row > covariates + 8 * data.n


def test_the_row_design_holds_no_copy_of_the_covariates() -> None:
    frame = _frame()
    data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=_covariates(frame))
    design = data.counterfactual_rows(1.0)
    assert isinstance(design, RowDesign)
    assert design.covariates is data.covariates


def test_a_constant_value_holds_one_treatment_row() -> None:
    # X106 D2a: one value for everybody keeps one row of the treatment block, broadcast and
    # read-only, so a dose-response fit's thousands of node designs hold O(K) bytes.
    frame = _frame()
    frame["A"] = np.random.default_rng(3).uniform(0.0, 3.0, len(frame))
    data = CausalData.from_frame(
        frame,
        outcome="Y",
        treatment="A",
        covariates=_covariates(frame),
        treatment_kind="continuous",
    )
    for design in (data.counterfactual_rows(1.5), data.counterfactual_rows(np.array([1.5]))):
        assert isinstance(design, RowDesign)
        assert design.treatment.strides[0] == 0
        assert not design.treatment.flags.writeable
        with pytest.raises(ValueError):
            design.treatment[0, 0] = 2.0
        assert design.rows(np.array([0, 3])).flags.writeable
    per_row = data.counterfactual_rows(np.asarray(frame["A"]) + 0.1)
    assert per_row.treatment.strides[0] != 0


# --- refusals -----------------------------------------------------------------------------


def _refusing_cases() -> Iterator[tuple[str, CausalData, Any, float | None]]:
    binary = _frame()
    data = CausalData.from_frame(binary, outcome="Y", treatment="A", covariates=_covariates(binary))
    yield "unknown arm", data, 3.0, None
    yield "wrong length", data, np.zeros(data.n - 1), None
    yield "level without an intermediate", data, 1.0, 1.0
    dose = _frame()
    dose["A"] = np.random.default_rng(2).uniform(0.0, 3.0, len(dose))
    data_dose = CausalData.from_frame(
        dose, outcome="Y", treatment="A", covariates=_covariates(dose), treatment_kind="continuous"
    )
    yield "non-finite dose", data_dose, np.full(data_dose.n, np.nan), None
    yield "non-finite constant dose", data_dose, np.nan, None
    yield "constant level without an intermediate", data_dose, 1.0, 1.0
    vector = _vector_data(_vector_frame())
    yield "vector, one value for everybody", vector, 1.0, None
    yield "vector, one row of values", vector, np.array([1.0, 0.5]), None
    yield "vector, joint codes", vector, np.zeros(vector.n), None
    yield "vector, too few rows", vector, _moved(vector)[1:], None
    non_finite = _moved(vector)
    non_finite[3, 1] = np.nan
    yield "vector, non-finite dose", vector, non_finite, None
    yield "vector, level without an intermediate", vector, _moved(vector), 1.0


@pytest.mark.parametrize("case", list(_refusing_cases()), ids=lambda case: case[0])
def test_refusals_are_the_full_designs_refusals(
    case: tuple[str, CausalData, Any, float | None],
) -> None:
    _, data, value, level = case
    with pytest.raises(Exception) as full:
        data.counterfactual_design(value, intermediate_value=level)
    with pytest.raises(Exception) as lazy:
        data.counterfactual_rows(value, intermediate_value=level)
    assert type(lazy.value) is type(full.value)
    assert str(lazy.value) == str(full.value)
    assert isinstance(full.value, (DataError, CapabilityError))


# --- whole fits against the materialized route -------------------------------------------


def _materialized(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route every counterfactual design back through the full matrix."""

    def full(self: CausalData, value: Any, *, intermediate_value: float | None = None) -> Any:
        return self.counterfactual_design(value, intermediate_value=intermediate_value)

    def observed(
        self: CausalData, *, include_intermediate: bool = False, missing_as: float | None = None
    ) -> Any:
        return self.treatment_design(
            include_intermediate=include_intermediate, missing_as=missing_as
        )

    monkeypatch.setattr(CausalData, "counterfactual_rows", full)
    monkeypatch.setattr(CausalData, "observed_rows", observed)


def _arrays(value: Any, path: str = "") -> Iterator[tuple[str, bytes]]:
    """Every float or integer array reachable from a result, by path."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "fiub":
            yield path, value.dtype.str.encode() + repr(value.shape).encode() + value.tobytes()
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for item in dataclasses.fields(value):
            try:
                field = getattr(value, item.name)
            except CapabilityError:  # an outcome-free fit's outcome accessors refuse
                continue
            yield from _arrays(field, f"{path}.{item.name}")
    elif isinstance(value, dict):
        for key in sorted(value, key=repr):
            yield from _arrays(value[key], f"{path}[{key!r}]")
    elif isinstance(value, (tuple, list)):
        for k, item in enumerate(value):
            yield from _arrays(item, f"{path}[{k}]")
    elif isinstance(value, (float, int, np.floating, np.integer)):
        yield path, repr(float(value)).encode()


def _fingerprint(result: Any) -> dict[str, bytes]:
    results = result.results.values() if hasattr(result, "results") else [result]
    out: dict[str, bytes] = {}
    for k, single in enumerate(results):
        for name, estimate in single.estimates.items():
            out.update(
                {f"{k}:{name}{p}": b for p, b in _arrays(estimate)}
                | {f"{k}:{name}.psi": repr(estimate.psi).encode()}
            )
        nuisances = getattr(single, "nuisances", None)
        if nuisances is None:
            nuisance = getattr(single, "nuisance", None)
            nuisances = () if nuisance is None else (nuisance,)
        for nuisance in nuisances:
            out.update({f"{k}:nuisance{p}": b for p, b in _arrays(nuisance)})
    return out


def _binary_fit() -> Any:
    frame = _frame()
    return TMLE(
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        n_folds=3,
        random_state=4,
        estimands=("ate", "att", "rr"),
        simultaneous=False,
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))


def _single_fold_fit() -> Any:
    frame = _frame()
    return TMLE(
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        cross_fit=False,
        random_state=4,
        estimands=("ate",),
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))


def _three_arm_fit() -> Any:
    frame = _frame(arms=3)
    return TMLE(
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        n_folds=3,
        random_state=4,
        simultaneous=False,
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))


def _intermediate_fit() -> Any:
    frame = _frame()
    rng = np.random.default_rng(8)
    frame["Z"] = rng.binomial(1, expit(-0.2 + 0.6 * frame["A"] + 0.3 * frame["W0"])).astype(float)
    return TMLE(
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        intermediate_learner=LOGIT,
        n_folds=3,
        random_state=4,
        estimands=("ate",),
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame), intermediate="Z")


def _missing_outcome_fit() -> Any:
    frame = _frame()
    rng = np.random.default_rng(9)
    frame["R"] = (rng.uniform(size=len(frame)) >= 0.15).astype(float)
    frame.loc[frame["R"] == 0.0, "Y"] = np.nan
    return TMLE(
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        missingness_learner=LOGIT,
        n_folds=3,
        random_state=4,
        estimands=("ate",),
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame), delta="R")


def _parallel_fit() -> Any:
    frame = _frame()
    return TMLE(
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        n_folds=3,
        random_state=4,
        estimands=("ate",),
        n_jobs=2,
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))


def _shift_fit() -> Any:
    frame = _frame()
    rng = np.random.default_rng(10)
    frame["A"] = rng.normal(1.0 + 0.3 * frame["W0"], 0.7)
    return TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LinearRegression(),
        policies=[Shift(0.4, cap=None)],
        ratio="classifier",
        n_folds=3,
        random_state=4,
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))


def _foldwise_drtmle_fit() -> Any:
    frame = _frame()
    return DRTMLE(
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        reduced_outcome_learner=LinearRegression(),
        reduced_treatment_learner=LOGIT,
        reduced_mechanism_residual_learner=LinearRegression(),
        reduced_crossfit="foldwise",
        n_folds=3,
        random_state=4,
        estimands=("ate", "ey1", "ey0"),
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))


def _dose_response_fit() -> Any:
    """Quadrature doses are predicted stacked, many designs per learner call."""
    rng = np.random.default_rng(7)
    a = rng.uniform(0.0, 4.0, 800)
    frame = pd.DataFrame({"A": a, "W0": rng.normal(size=a.size)})
    frame["Y"] = 0.5 * a + 0.3 * frame["W0"] + rng.normal(scale=0.3, size=a.size)
    curve = DoseResponse(doses=(1.0, 2.5), bandwidths=(0.6,), support=(0.5, 3.5))
    return DoseResponseTMLE(
        curve,
        outcome_learner=LinearRegression(),
        treatment_learner=DummyClassifier(strategy="prior"),
        n_folds=2,
        fluctuation="linear",
        q_bounds=(-5, 5),
        n_replicates=100,
        random_state=7,
    ).fit(frame, outcome="Y", treatment="A", covariates=["W0"])


def _learned_rule_fit() -> Any:
    """A plug-in rule reads every fold's model at every row of each arm's design."""
    frame = _frame()
    return TMLE(
        learned_rule=LearnedRule(),
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        n_folds=3,
        random_state=4,
        simultaneous=False,
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))


def _adaptive_iptw_fit() -> Any:
    """``fit_fold_mechanisms`` reads the missingness model at each arm's design."""
    frame = _frame()
    rng = np.random.default_rng(12)
    frame["R"] = (rng.uniform(size=len(frame)) >= 0.15).astype(float)
    frame.loc[frame["R"] == 0.0, "Y"] = np.nan
    return AdaptiveIPTW(
        outcome_learner=LinearRegression(),
        treatment_learner=LOGIT,
        missingness_learner=LOGIT,
        n_folds=3,
        random_state=4,
        estimands=("ate",),
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame), delta="R")


def _tuned_cap_fit() -> Any:
    """A data-tuned cap reads the outcome regression at probe doses."""
    frame = _frame()
    rng = np.random.default_rng(13)
    frame["A"] = rng.normal(1.0 + 0.3 * frame["W0"], 0.7)
    return TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LinearRegression(),
        policies=[Shift(0.5, cap=DoseQuantile(0.5), target="population", name="tuned")],
        ratio="classifier",
        n_folds=3,
        random_state=4,
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))


def _dose_response_single_fold_fit() -> Any:
    """The stacked path at ``rows=None``: every quadrature design built whole once."""
    rng = np.random.default_rng(14)
    a = rng.uniform(0.0, 4.0, 600)
    frame = pd.DataFrame({"A": a, "W0": rng.normal(size=a.size)})
    frame["Y"] = 0.5 * a + 0.3 * frame["W0"] + rng.normal(scale=0.3, size=a.size)
    curve = DoseResponse(doses=(1.5,), bandwidths=(0.6,), support=(0.5, 3.5))
    return DoseResponseTMLE(
        curve,
        outcome_learner=LinearRegression(),
        treatment_learner=DummyClassifier(strategy="prior"),
        cross_fit=False,
        fluctuation="linear",
        q_bounds=(-5, 5),
        n_replicates=100,
        random_state=7,
    ).fit(frame, outcome="Y", treatment="A", covariates=["W0"])


def _learned_rule_intermediate_fit() -> Any:
    """Rule companions at every ``(arm, level)`` of a binary intermediate."""
    frame = _frame()
    rng = np.random.default_rng(15)
    frame["Z"] = rng.binomial(1, expit(-0.2 + 0.6 * frame["A"] + 0.3 * frame["W0"])).astype(float)
    return TMLE(
        learned_rule=LearnedRule(),
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        intermediate_learner=LOGIT,
        n_folds=3,
        random_state=4,
        simultaneous=False,
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame), intermediate="Z")


def _vector_shift_fit() -> Any:
    """X143-C12d's composition: a vector treatment, a dose shift, the classifier ratio."""
    frame = _vector_frame(arms=3)
    return TMLE(
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        policies=[JointPolicy("up", components={"D": Shift(0.5, cap=None)}, policy_kind="known")],
        ratio="classifier",
        n_folds=3,
        random_state=4,
    ).fit(_vector_data(frame))


def _vector_coarsened_fit() -> Any:
    """A vector with ``delta=`` and ``intermediate=``: the mechanisms read at the policy.

    In sample: cross-fitting with missing outcomes covers discrete treatments only.
    """
    frame = _vector_frame(z=True, delta=True)
    return TMLE(
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        missingness_learner=LOGIT,
        intermediate_learner=LOGIT,
        policies=[JointPolicy("up", components={"D": Shift(0.5, cap=None)}, policy_kind="known")],
        ratio="classifier",
        cross_fit=False,
        random_state=4,
    ).fit(_vector_data(frame, delta="R", intermediate="Z"))


FITS: dict[str, Callable[[], Any]] = {
    "vector, policy shift": _vector_shift_fit,
    "vector, delta + intermediate": _vector_coarsened_fit,
    "learned rule, intermediate": _learned_rule_intermediate_fit,
    "tuned cap, probe doses": _tuned_cap_fit,
    "dose response, single fold": _dose_response_single_fold_fit,
    "learned rule, plug-in": _learned_rule_fit,
    "adaptive IPTW, missing outcomes": _adaptive_iptw_fit,
    "dose response, stacked": _dose_response_fit,
    "binary": _binary_fit,
    "single fold": _single_fold_fit,
    "three arms": _three_arm_fit,
    "intermediate": _intermediate_fit,
    "missing outcomes": _missing_outcome_fit,
    "process pool": _parallel_fit,
    "policy shift": _shift_fit,
    "foldwise DR-TMLE": _foldwise_drtmle_fit,
}


@pytest.mark.parametrize("name", list(FITS))
def test_fits_are_bitwise_the_materialized_fits(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[int] = []
    rows = RowDesign.rows

    def counting(self: RowDesign, index: Any = None) -> Any:
        built.append(1)
        return rows(self, index)

    with monkeypatch.context() as patch:
        patch.setattr(RowDesign, "rows", counting)
        lazy = _fingerprint(FITS[name]())
    # The row route was taken (a process pool builds its rows in the workers, out of sight).
    assert built or name == "process pool"
    with monkeypatch.context() as patch:
        _materialized(patch)
        full = _fingerprint(FITS[name]())
    assert lazy.keys() == full.keys()
    assert len(lazy) > 4
    assert [key for key in lazy if lazy[key] != full[key]] == []


def test_a_wrong_row_builder_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation control: rows that keep the observed treatment must move the fit."""
    reference = _fingerprint(_binary_fit())

    def observed_rows(self: RowDesign, index: Any = None) -> Any:
        # The observed design's treatment block in place of the counterfactual one.
        frame_codes = np.asarray(_frame()["A"], dtype=float).reshape(-1, 1)
        treatment = frame_codes if index is None else frame_codes[index]
        covariates = self.covariates if index is None else self.covariates[index]
        return np.hstack([treatment, covariates])

    monkeypatch.setattr(RowDesign, "rows", observed_rows)
    mutated = _fingerprint(_binary_fit())
    assert any(mutated[key] != reference[key] for key in reference)


@pytest.mark.parametrize("fit", [_intermediate_fit, _vector_coarsened_fit])
def test_a_dropped_intermediate_column_is_caught(
    fit: Callable[[], Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation control: an observed design that loses ``Z`` must move the fit."""
    reference = _fingerprint(fit())
    rows = RowDesign.rows

    def without_z(self: RowDesign, index: Any = None) -> Any:
        built = rows(self, index)
        if isinstance(self.level, np.ndarray):
            built[:, -1] = 0.0
        return built

    monkeypatch.setattr(RowDesign, "rows", without_z)
    mutated = _fingerprint(fit())
    assert any(mutated[key] != reference[key] for key in reference)


# --- what it saves ------------------------------------------------------------------------


def _memory_fit() -> Any:
    frame = _frame(20_000, p=50, seed=3)
    return TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LOGIT,
        n_folds=3,
        random_state=4,
        estimands=("ate",),
        simultaneous=False,
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))


def _peak(fit: Callable[[], Any]) -> int:
    tracemalloc.start()
    try:
        fit()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_the_counterfactual_designs_are_not_held_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fit peaks at least 60% of the two counterfactual designs below the full route.

    Both routes run here, in one process on one set of library versions, so the bound reads
    the change and not a library's allocations.  The full route holds both ``(n, 1 + p)``
    counterfactual designs through the outcome fit; the row route holds one fold's rows of
    one design at a time.
    """
    n, p = 20_000, 50
    design_bytes = 2 * n * (1 + p) * 8
    lazy = _peak(_memory_fit)
    with monkeypatch.context() as patch:
        _materialized(patch)
        full = _peak(_memory_fit)
    assert full - lazy >= 0.6 * design_bytes


def test_no_design_reaches_the_outcome_cross_fit_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The outcome regression's training design and every predicted key are ``RowDesign``.

    The observed design is built by rows too (X136): a fold builds its own training rows, and
    a worker process is sent the covariates once.
    """
    seen: list[dict[str, Any]] = []
    original = _nuisance.cross_fit_companion

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append({"training": args[1], **kwargs["predict_designs"]})
        return original(*args, **kwargs)

    monkeypatch.setattr(_nuisance, "cross_fit_companion", spy)
    _binary_fit()
    outcome = [designs for designs in seen if "observed" in designs and len(designs) > 2]
    assert outcome, "the outcome regression was not seen"
    for designs in outcome:
        assert designs["training"] is designs["observed"]
        assert all(isinstance(design, RowDesign) for design in designs.values())


#: Fits whose counterfactual designs reach more than the outcome regression, and the least
#: number of cross-fits each must hand a ``RowDesign``.
SECONDARY_ROUTES = {
    "missing outcomes": 2,  # the outcome regression and the missingness mechanism
    "intermediate": 2,  # the outcome regression and the intermediate mechanism
    "adaptive IPTW, missing outcomes": 1,  # fit_fold_mechanisms' missingness slabs
    "foldwise DR-TMLE": 2,  # the outcome regression and fit_inner_designs
    "vector, policy shift": 1,  # the outcome regression
    "vector, delta + intermediate": 1,  # the outcome regression
}


@pytest.mark.parametrize("name", list(SECONDARY_ROUTES))
def test_every_reader_of_the_designs_gets_rows(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each cross-fit that predicts at a counterfactual treatment is handed a ``RowDesign``.

    The whole-fit equality above would pass if one of these readers went back to whole
    designs, so the route is counted per reader here.
    """
    routed: list[int] = []
    original = _nuisance.cross_fit_companion

    def spy(*args: Any, **kwargs: Any) -> Any:
        designs = kwargs["predict_designs"].values()
        if any(isinstance(design, RowDesign) for design in designs):
            routed.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_nuisance, "cross_fit_companion", spy)
    FITS[name]()
    assert len(routed) >= SECONDARY_ROUTES[name]


def test_a_vector_fits_mechanisms_are_read_from_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The missingness and intermediate mechanisms predict at the policy from ``RowDesign``.

    They go through ``cross_fit_predictions``, which the readers above do not see, and the
    whole-fit equality would pass if they went back to whole designs (X142 9ab).
    """
    shifted: list[Any] = []
    original = _nuisance.cross_fit_predictions

    def spy(*args: Any, **kwargs: Any) -> Any:
        designs = kwargs.get("predict_designs") or {}
        shifted.extend(design for key, design in designs.items() if key != "observed")
        return original(*args, **kwargs)

    monkeypatch.setattr(_nuisance, "cross_fit_predictions", spy)
    _vector_coarsened_fit()
    assert len(shifted) >= 2  # one per mechanism
    assert all(isinstance(design, RowDesign) for design in shifted)


def test_a_process_pool_fit_takes_the_row_route(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pool builds rows in its workers; the parent must still have made row designs."""
    made: list[int] = []
    original = CausalData.counterfactual_rows

    def counting(self: CausalData, *args: Any, **kwargs: Any) -> Any:
        made.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CausalData, "counterfactual_rows", counting)
    _parallel_fit()
    assert made


def test_the_observed_design_is_not_held_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    """X136: the outcome fit holds no ``(n, 1 + p)`` observed design beside its fold's rows.

    Only the observed design is materialized here, so the difference reads that change alone.
    Mutation control: on the full route the bound fails, since the whole observed design is
    held through the outcome fit.
    """
    n, p = 20_000, 50
    design_bytes = n * (1 + p) * 8

    def full_observed(
        self: CausalData, *, include_intermediate: bool = False, missing_as: float | None = None
    ) -> Any:
        return self.treatment_design(
            include_intermediate=include_intermediate, missing_as=missing_as
        )

    lazy = _peak(_memory_fit)
    with monkeypatch.context() as patch:
        patch.setattr(CausalData, "observed_rows", full_observed)
        full = _peak(_memory_fit)
    assert full - lazy >= 0.5 * design_bytes


def test_the_outcome_learner_is_fitted_from_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each outcome fold fit receives the ``RowDesign``, and only its training rows are built."""
    designs: list[Any] = []
    widths: list[tuple[int, int]] = []
    original = _nuisance.fit_on_rows
    rows = RowDesign.rows

    def spy(learner: Any, design: Any, *args: Any, **kwargs: Any) -> Any:
        designs.append(design)
        return original(learner, design, *args, **kwargs)

    def counting(self: RowDesign, index: Any = None) -> Any:
        built = rows(self, index)
        widths.append(built.shape)
        return built

    monkeypatch.setattr(_nuisance, "fit_on_rows", spy)
    monkeypatch.setattr(RowDesign, "rows", counting)
    _binary_fit()
    n = len(_frame())
    outcome = [design for design in designs if isinstance(design, RowDesign)]
    # Three folds of the outcome regression; the treatment mechanism reads W itself.
    assert len(outcome) == 3
    assert all(design.shape == (n, 4) for design in outcome)
    assert not any(isinstance(design, np.ndarray) and design.shape == (n, 4) for design in designs)
    # No call built every row: training and held-out rows only.
    assert widths and all(shape[0] < n for shape in widths)


def _backend_fits() -> Iterator[tuple[str, Callable[[int], Any]]]:
    def binary(n_jobs: int) -> Any:
        frame = _frame()
        return TMLE(
            outcome_learner=LOGIT,
            treatment_learner=LOGIT,
            n_folds=3,
            random_state=4,
            estimands=("ate", "att"),
            n_jobs=n_jobs,
        ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))

    def intermediate(n_jobs: int) -> Any:
        frame = _frame()
        rng = np.random.default_rng(8)
        frame["Z"] = rng.binomial(1, expit(-0.2 + 0.6 * frame["A"] + 0.3 * frame["W0"]))
        frame["Z"] = frame["Z"].astype(float)
        return TMLE(
            outcome_learner=LOGIT,
            treatment_learner=LOGIT,
            intermediate_learner=LOGIT,
            n_folds=3,
            random_state=4,
            estimands=("ate",),
            n_jobs=n_jobs,
        ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame), intermediate="Z")

    def foldwise(n_jobs: int) -> Any:
        frame = _frame()
        return DRTMLE(
            outcome_learner=LOGIT,
            treatment_learner=LOGIT,
            reduced_outcome_learner=LinearRegression(),
            reduced_treatment_learner=LOGIT,
            reduced_mechanism_residual_learner=LinearRegression(),
            reduced_crossfit="foldwise",
            n_folds=3,
            random_state=4,
            estimands=("ate", "ey1", "ey0"),
            n_jobs=n_jobs,
        ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))

    def vector(n_jobs: int) -> Any:
        frame = _vector_frame(arms=3)
        return TMLE(
            outcome_learner=LOGIT,
            treatment_learner=LOGIT,
            policies=[
                JointPolicy("up", components={"D": Shift(0.5, cap=None)}, policy_kind="known")
            ],
            ratio="classifier",
            n_folds=3,
            random_state=4,
            n_jobs=n_jobs,
        ).fit(_vector_data(frame))

    yield "binary", binary
    yield "intermediate", intermediate
    yield "vector", vector
    yield "foldwise DR-TMLE", foldwise


@pytest.mark.parametrize("case", list(_backend_fits()), ids=lambda case: case[0])
def test_row_built_fits_agree_across_backends(case: tuple[str, Callable[[int], Any]]) -> None:
    """The same bytes serially, in a process pool and on threads (X136)."""
    import joblib

    _, fit = case
    serial = _fingerprint(fit(1))
    processes = _fingerprint(fit(2))
    with joblib.parallel_config(backend="threading"):
        threads = _fingerprint(fit(2))
    assert len(serial) > 4
    assert processes == serial
    assert threads == serial


@pytest.mark.parametrize("chunk_rows", [1, 7, 64])
def test_rows_are_gathered_in_chunks_without_a_seam(
    chunk_rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``RowDesign.rows`` copies the covariates in row chunks; no chunk boundary moves a byte."""
    cases = [(data, value, level) for _, data, value, level in _row_cases()]
    for data, value, level in cases:
        p = data.covariates.shape[1]
        monkeypatch.setattr(causal_data, "_GATHER_BYTES", chunk_rows * p * 8)
        full = data.counterfactual_design(value, intermediate_value=level)
        lazy = data.counterfactual_rows(value, intermediate_value=level)
        rng = np.random.default_rng(4)
        for index in (rng.permutation(data.n)[:200], np.arange(data.n), np.array([3, 3, 1])):
            built = lazy.rows(index)
            assert built.tobytes() == full[index].tobytes()
            assert _layout(built) == _layout(full[index])
    for _, data, options in _observed_cases():
        monkeypatch.setattr(causal_data, "_GATHER_BYTES", chunk_rows * data.covariates.shape[1] * 8)
        full = data.treatment_design(**options)
        index = np.random.default_rng(5).permutation(data.n)[:301]
        assert data.observed_rows(**options).rows(index).tobytes() == full[index].tobytes()


def test_a_boolean_index_selects_its_rows() -> None:
    frame = _frame()
    data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=_covariates(frame))
    mask = np.zeros(data.n, dtype=bool)
    mask[[2, 9]] = True
    full = data.treatment_design()
    assert data.observed_rows().rows(mask).tobytes() == full[mask].tobytes()
    with pytest.raises(IndexError, match="boolean row index"):
        data.observed_rows().rows(mask[:-1])


def test_gathering_rows_holds_no_second_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gather peaks near its result, not at twice it as ``np.hstack`` of blocks would.

    Mutation control: ``np.hstack([treatment[index], covariates[index]])`` holds the gathered
    covariates and the stacked result at once and fails the bound.
    """
    frame = _frame(20_000, p=50, seed=3)
    data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=_covariates(frame))
    design = data.observed_rows()
    monkeypatch.setattr(causal_data, "_GATHER_BYTES", 64 << 10)
    index = np.arange(0, data.n, 2)
    result_bytes = index.size * design.shape[1] * 8
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        built = design.rows(index)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    assert built.nbytes == result_bytes
    assert peak < 1.5 * result_bytes
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        np.hstack([design.treatment[index], design.covariates[index]])
        stacked = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    assert stacked >= 1.5 * result_bytes


def test_a_vector_treatment_gets_rows_and_no_copy_of_the_covariates() -> None:
    """A vector's designs hold its component block and the covariates by reference (9ab)."""
    data = _vector_data(_vector_frame(arms=3))
    for design in (data.observed_rows(), data.counterfactual_rows(_moved(data))):
        assert isinstance(design, RowDesign)
        assert design.covariates is data.covariates
        assert design.treatment.shape == (data.n, data.component_design().shape[1])


# --- a plug-in rule's every-fold, every-row designs (X161-F1) ------------------------------


def _learned_rule_three_arm_fit() -> Any:
    """A plug-in rule over three arms: one rule design per arm."""
    frame = _frame(arms=3)
    return TMLE(
        learned_rule=LearnedRule(),
        outcome_learner=LOGIT,
        treatment_learner=LOGIT,
        n_folds=3,
        random_state=4,
        simultaneous=False,
    ).fit(frame, outcome="Y", treatment="A", covariates=_covariates(frame))


#: Each plug-in-rule fit and the number of rule designs (arms x intermediate levels) its
#: outcome cross-fit predicts every fold's model at.
RULE_FITS: dict[str, tuple[Callable[[], Any], int]] = {
    "two arms": (_learned_rule_fit, 2),
    "three arms": (_learned_rule_three_arm_fit, 3),
    # The engine fit takes the rule at both levels of the binary intermediate.
    "intermediate": (_learned_rule_intermediate_fit, 4),
}


@pytest.mark.parametrize("name", list(RULE_FITS))
def test_no_rule_design_reaches_the_cross_fit_whole(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each arm's rule design is the arm's ``RowDesign``, not a materialized ``(n, width)`` copy.

    Built whole, these held one extra design per arm for the whole outcome cross-fit, about
    three designs above the input against the ATE's one (X161-F1). The bitwise comparison
    above passes either way, so the route is checked here.
    """
    fit, count = RULE_FITS[name]
    seen: list[dict[str, dict[str, Any]]] = []
    original = _nuisance.cross_fit_companion

    def spy(*args: Any, **kwargs: Any) -> Any:
        routes = ("companion_designs", "predict_designs")
        rules = {
            route: {k: v for k, v in kwargs[route].items() if k.startswith("rule@")}
            for route in routes
        }
        if rules["companion_designs"]:
            seen.append(rules)
        return original(*args, **kwargs)

    monkeypatch.setattr(_nuisance, "cross_fit_companion", spy)
    fit()
    whole, *pairs = seen
    assert len(whole["companion_designs"]) == count
    assert all(isinstance(design, RowDesign) for design in whole["companion_designs"].values())
    # The rules learned without a pair of the 3 folds: one call for each fold but the last. The
    # designs of every row are ``RowDesign``, and the companion holds the rows of one fold.
    assert len(pairs) == 2
    for pair in pairs:
        assert len(pair["predict_designs"]) == len(pair["companion_designs"]) == count
        assert all(isinstance(design, RowDesign) for design in pair["predict_designs"].values())
        assert all(design.shape[0] == 200 for design in pair["companion_designs"].values())


@pytest.mark.parametrize("name", list(RULE_FITS))
def test_rule_designs_predicted_in_chunks_move_no_number(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Predicting a rule design a few rows at a time gives the fit of one call per fold."""
    fit, _ = RULE_FITS[name]
    reference = _fingerprint(fit())
    blocks: list[int] = []
    block = RowDesign.block

    def counting(self: RowDesign, start: int, stop: int) -> Any:
        blocks.append(stop - start)
        return block(self, start, stop)

    with monkeypatch.context() as patch:
        # Blocks of 7 or 9 rows: 600 rows leave a shorter last block.
        patch.setattr(_nuisance, "_COMPANION_CHUNK_CELLS", 37)
        patch.setattr(RowDesign, "block", counting)
        chunked = _fingerprint(fit())
    assert blocks and max(blocks) < 10 and min(blocks) < max(blocks)
    assert len(reference) > 4
    assert [key for key in reference if reference[key] != chunked[key]] == []


class _Rows:
    """A row source without ``block``: the gathered-rows fallback."""

    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix

    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix.shape  # type: ignore[return-value]

    def rows(self, index: Any = None) -> np.ndarray:
        return self.matrix if index is None else self.matrix[index]


@pytest.mark.parametrize("columns", [1, 3])
@pytest.mark.parametrize("source", ["row design", "fallback"])
def test_a_chunked_companion_predicts_every_row_once_in_order(
    source: str, columns: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each row's prediction comes back once, in row order, through a short last block."""
    n = 103
    covariates = np.asfortranarray(np.arange(n, dtype=float).reshape(-1, 1) * np.ones((1, 4)))
    design: Any = (
        RowDesign(np.broadcast_to(np.ones((1, 2)), (n, 2)), covariates, None)
        if source == "row design"
        else _Rows(np.hstack([np.ones((n, 2)), covariates]))
    )
    monkeypatch.setattr(_nuisance, "_COMPANION_CHUNK_CELLS", 6 * 10)  # blocks of 10 rows

    def predict(model: Any, matrix: np.ndarray) -> np.ndarray:
        ids = matrix[:, 2]
        return ids if columns == 1 else np.column_stack([ids] * columns)

    out = _nuisance._companion_predictions(predict, None, design, 0)
    expected = np.arange(n, dtype=float)
    assert np.array_equal(out if columns == 1 else out[:, 0], expected)
    assert out.shape == ((n,) if columns == 1 else (n, columns))


def _block_cases() -> Iterator[tuple[str, Any, Any]]:
    for name, data, value, level in _row_cases():
        yield (
            name,
            data.counterfactual_design(value, intermediate_value=level),
            data.counterfactual_rows(value, intermediate_value=level),
        )
    frame = _frame()
    frame["Z"] = np.random.default_rng(9).binomial(1, 0.4, len(frame)).astype(float)
    data = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=_covariates(frame), intermediate="Z"
    )
    observed = data.observed_rows(include_intermediate=True)
    yield "observed, intermediate", observed.rows(None), observed


@pytest.mark.parametrize("case", list(_block_cases()), ids=lambda case: case[0])
def test_a_row_block_is_the_full_designs_rows(case: tuple[str, Any, Any]) -> None:
    """A block has the whole design's values and memory order, which a learner's BLAS reads."""
    _, full, lazy = case
    n = full.shape[0]
    for start, stop in ((0, n), (0, 7), (5, 301), (n - 3, n)):
        built = lazy.block(start, stop)
        assert np.array_equal(built, full[start:stop])
        assert _layout(built) == _layout(np.array(full[start:stop], order="K"))
