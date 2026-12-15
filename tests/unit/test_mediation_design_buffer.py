"""Mediation holds one design per block set and rewrites it for each arm (X136 B2a, X162-F2).

``_ArmDesign`` builds its buffer with :func:`arm_design` and rewrites every column at each call
(the outcome design at a confounder level takes the level in place of the observed one), so
every learner input equals the fresh ``arm_design`` the fit built before, value for value and
layout for layout. The reference here is that old path, run in the same session: a stand-in
that returns a fresh ``arm_design`` on every call. A fit through the buffer must equal it bit
for bit, and the traced peak must fall below the old path's.
"""

from __future__ import annotations

import tracemalloc
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cleverly.data.mediation_data import MediationData
from cleverly.estimators import _mediation_nuisance, _mediation_targeting
from cleverly.estimators._mediation_nuisance import _ArmDesign, arm_design
from cleverly.estimators.mediation import MediationTMLE
from cleverly.interventions import Incremental

pytestmark = pytest.mark.xdist_group("mediation_design_buffer")


def _data(arms: int, with_z: bool, *, n: int = 600, p: int = 3, seed: int = 7) -> MediationData:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, p))
    a = rng.integers(0, arms, n)
    z = (rng.random(n) < 1 / (1 + np.exp(-(w[:, 0] + 0.5 * a)))).astype(int)
    m1 = w[:, 1] + 0.7 * a + (0.5 * z if with_z else 0) + rng.normal(size=n)
    m2 = (rng.random(n) < 0.4 + 0.1 * a).astype(int)
    eta = 0.3 * m1 + 0.5 * m2 + w[:, 2] + 0.4 * a
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    names = [f"W{j}" for j in range(p)]
    frame = pd.concat(
        [
            pd.DataFrame({"Y": y, "A": a, "Z": z, "M1": m1, "M2": m2}),
            pd.DataFrame(w, columns=names),
        ],
        axis=1,
    )
    return MediationData.from_design(
        frame,
        outcome="Y",
        treatment="A",
        covariates=names,
        mediators=["M1", "M2"],
        confounder="Z" if with_z else None,
    )


def _learners() -> dict[str, Any]:
    return {
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "intermediate_learner": LogisticRegression(),
        "mediated_treatment_learner": LogisticRegression(),
        "mediated_intermediate_learner": LogisticRegression(),
        "pseudo_learner": LinearRegression(),
    }


CASES: dict[str, dict[str, Any]] = {
    "natural-cross-fitted": {"arms": 2, "with_z": False, "functional": "natural"},
    "natural-in-sample": {"arms": 2, "with_z": False, "functional": "natural", "cross_fit": False},
    "interventional-confounder": {"arms": 2, "with_z": True, "functional": "interventional"},
    "interventional-three-arm": {
        "arms": 3,
        "with_z": True,
        "functional": "interventional",
        "treated": 2,
    },
    "incremental-confounder": {
        "arms": 2,
        "with_z": True,
        "functional": "incremental",
        "interventions": [Incremental(2.0)],
    },
    "incremental": {
        "arms": 2,
        "with_z": False,
        "functional": "incremental",
        "interventions": [Incremental(2.0)],
    },
}


class _Fresh:
    """The old path: a fresh ``arm_design`` on every call."""

    def __init__(self, data: MediationData, *blocks: Any) -> None:
        self._data = data
        self._blocks = [np.asarray(block) for block in blocks]

    def at(self, codes: Any, lead: Any = None) -> np.ndarray:
        blocks = list(self._blocks)
        if lead is not None:
            blocks[0] = np.asarray(lead).reshape(self._data.n, -1)
        return arm_design(self._data, codes, *blocks)


def _use(monkeypatch: pytest.MonkeyPatch, cls: Any) -> None:
    monkeypatch.setattr(_mediation_nuisance, "_ArmDesign", cls)
    monkeypatch.setattr(_mediation_targeting, "_ArmDesign", cls)


def _in_place_learners() -> dict[str, Any]:
    # ``StandardScaler(copy=False)`` scales the array it predicts on in place.
    return {
        name: make_pipeline(StandardScaler(copy=False), learner)
        for name, learner in _learners().items()
    }


def _fit(case: str, learners: dict[str, Any] | None = None, **data_kwargs: Any) -> Any:
    settings = dict(CASES[case])
    data = _data(settings.pop("arms"), settings.pop("with_z"), **data_kwargs)
    chosen = _learners() if learners is None else learners
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MediationTMLE(n_folds=3, random_state=3, **chosen, **settings).fit(data)


def _outputs(result: Any) -> list[bytes]:
    out = [result.to_frame().to_csv(float_format="%.17g").encode()]
    for estimate in result.estimates.values():
        out.append(np.ascontiguousarray(estimate.influence_curve).tobytes())
    for view in result.nuisance.views:
        out.extend(np.ascontiguousarray(getattr(view, name)).tobytes() for name in "gqhrb")
    out.extend(np.ascontiguousarray(du).tobytes() for du in result.nuisance.du)
    return out


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_fit_equals_the_fresh_design_path_bit_for_bit(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    buffered = _outputs(_fit(case))
    _use(monkeypatch, _Fresh)
    assert buffered == _outputs(_fit(case))


@pytest.mark.parametrize("case", ["natural-cross-fitted", "interventional-confounder"])
def test_a_learner_that_scales_its_input_in_place_reaches_no_later_design(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A rewrite of only the treatment columns would leave the scaled blocks in the buffer
    # for every later prediction and training gather (implementation review 5, finding 1).
    buffered = _outputs(_fit(case, _in_place_learners()))
    _use(monkeypatch, _Fresh)
    assert buffered == _outputs(_fit(case, _in_place_learners()))


class _FreezingLogistic(LogisticRegression):
    """A learner that marks its prediction input read-only, as CatBoost's ``predict`` does."""

    def predict_proba(self, X: Any) -> np.ndarray:
        out = super().predict_proba(X)
        if isinstance(X, np.ndarray):
            X.setflags(write=False)
        return out


class _FreezingLinear(LinearRegression):
    def predict(self, X: Any) -> np.ndarray:
        out = super().predict(X)
        if isinstance(X, np.ndarray):
            X.setflags(write=False)
        return out


@pytest.mark.parametrize("case", ["natural-cross-fitted", "interventional-confounder"])
def test_a_learner_that_freezes_its_input_does_not_stop_the_rewrite(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    learners = {
        name: _FreezingLinear() if name == "pseudo_learner" else _FreezingLogistic()
        for name in _learners()
    }
    buffered = _outputs(_fit(case, learners))
    _use(monkeypatch, _Fresh)
    assert buffered == _outputs(_fit(case, learners))


@pytest.mark.parametrize("arms", [2, 3])
@pytest.mark.parametrize("with_z", [False, True])
def test_every_rewrite_equals_arm_design_in_value_and_layout(arms: int, with_z: bool) -> None:
    data = _data(arms, with_z)
    covariates = np.asarray(data.covariates, dtype=float)
    mediators = np.asarray(data.mediators, dtype=float)
    treatment = np.asarray(data.treatment, dtype=float)
    block_sets: list[tuple[np.ndarray, ...]] = [(covariates,), (mediators, covariates)]
    if with_z:
        block_sets.append(
            (np.asarray(data.confounder, dtype=float)[:, None], mediators, covariates)
        )
    for blocks in block_sets:
        design = _ArmDesign(data, *blocks)
        sequence = [treatment, *(np.full(data.n, float(code)) for code in data.arm_codes)]
        for codes in [*sequence, treatment]:
            got = design.at(codes)
            expected = arm_design(data, codes, *blocks)
            assert got.dtype == expected.dtype
            assert got.strides == expected.strides
            assert got.tobytes(order="A") == expected.tobytes(order="A")
        if with_z and len(blocks) == 3:
            for level in (np.zeros(data.n), np.ones(data.n)):
                got = design.at(treatment, lead=level)
                expected = arm_design(data, treatment, level[:, None], *blocks[1:])
                assert got.dtype == expected.dtype
                assert got.strides == expected.strides
                assert got.tobytes(order="A") == expected.tobytes(order="A")
            # A call without a level after one with it restores the observed level.
            got = design.at(treatment)
            expected = arm_design(data, treatment, *blocks)
            assert got.tobytes(order="A") == expected.tobytes(order="A")


def test_main_builds_a_fortran_point_design() -> None:
    # The order the buffer must keep: since X136 B1 the covariates are Fortran-ordered, so
    # ``[A | W]`` is too, and a C-ordered buffer moves influence curves in the last bits.
    data = _data(2, False)
    design = arm_design(data, np.asarray(data.treatment, float), np.asarray(data.covariates))
    assert design.flags.f_contiguous and not design.flags.c_contiguous


class _COrder(_Fresh):
    """Mutation: the old values in C order."""

    def at(self, codes: Any, lead: Any = None) -> np.ndarray:
        return np.ascontiguousarray(super().at(codes, lead))


class _SkipsLevel(_Fresh):
    """Mutation: the outcome design at a confounder level keeps the observed level."""

    def at(self, codes: Any, lead: Any = None) -> np.ndarray:
        return super().at(codes, None)


@pytest.mark.parametrize(
    ("mutant", "case"),
    [(_COrder, "natural-cross-fitted"), (_SkipsLevel, "interventional-confounder")],
)
def test_a_mutated_design_changes_the_fit(
    mutant: Any, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = _outputs(_fit(case))
    _use(monkeypatch, mutant)
    assert _outputs(_fit(case)) != reference


def _peak(n: int, p: int) -> float:
    data = _data(2, False, n=n, p=p, seed=11)
    covariates = np.asarray(data.covariates, dtype=float)
    mediators = np.asarray(data.mediators, dtype=float)
    size = arm_design(data, np.asarray(data.treatment, float), mediators, covariates).nbytes
    # Learners that keep no copy of the design, so the trace reads the library's own memory.
    learners = {
        "outcome_learner": DummyClassifier(strategy="prior"),
        "treatment_learner": DummyClassifier(strategy="prior"),
        "mediated_treatment_learner": DummyClassifier(strategy="prior"),
        "pseudo_learner": DummyRegressor(),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tracemalloc.start()
        try:
            MediationTMLE(functional="natural", n_folds=10, random_state=3, **learners).fit(data)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return peak / size


def test_a_fit_holds_one_design_beside_its_training_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Wide enough that the design, not the per-row nuisance vectors, sets the peak.
    buffered = _peak(8_000, 400)
    _use(monkeypatch, _Fresh)
    fresh = _peak(8_000, 400)
    # Measured: about 2.4 designs against the fresh path's 3.3 (one buffer, one training
    # gather, the kept per-fold nuisances). A relative bound, since a learner library that
    # starts copying its input moves both paths alike.
    assert fresh - buffered > 0.6, (buffered, fresh)
