"""``keep_learners=True``: every point estimator keeps every nuisance's learner of every fold.

The cases are the planned-fits fixtures (:mod:`tests.unit.test_planned_fits`), whose counting
learners say how many fits each role made, plus a dose-response and a structural nested
mean fit. Each case is fitted with ``keep_learners`` on and off, at ``n_jobs=1`` and
``n_jobs=2``, and the tests check:

(a) every kept nuisance holds a learner for every fold label of its draw;
(b) per role, the fits filed under a keeping frame are the kept learners, and they and the
    fits filed under a ``not_kept`` frame are every fit the role made, which the planned-fits
    tests equate with ``planned_fits()``; every ``not_kept`` fit names its reason, a case
    fits under ``not_kept`` for the listed reasons only, and the nuisances the result's
    ``nuisance_models()`` reports are nuisances of the store;
(c) the store has the same keys and labels at ``n_jobs=1`` and ``n_jobs=2``;
(d) a fold's learner never trained on that fold's rows: moving a covariate on them leaves
    every learner that held the fold out bitwise unchanged and moves every other one;

and that keeping changes no reported number, that ``keep_learners=False`` is the default,
and the refusals of the estimators that do not keep their learners yet.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import pickle
import sys
import threading
import types
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any

import cloudpickle
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly.estimators import CTMLE, DRTMLE, TMLE, AdaptiveIPTW
from cleverly.estimators._nuisance import ConstantFit, KnownPropensity
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, MethodConfigurationError, RefusalReason
from cleverly.learners import _keeping
from cleverly.learners._keeping import KeepingError
from cleverly.learners.crossfit import Folds
from cleverly.learners.kept import FittedLearners, FoldFits, LearnerKey
from cleverly.learners.super_learner import SuperLearner
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    ParametricGFormula,
    SequentialGComputation,
    SequentialIPW,
)
from cleverly.longitudinal.collaborative import SurvivalCTMLE
from cleverly.longitudinal.drift import SurvivalDRTMLE
from cleverly.methods import Runtime, TMLEMethod
from cleverly.validation.nuisance import NuisanceDiagnostics

from . import _planned_fits_support as support
from . import test_planned_fits as routes

pytestmark = pytest.mark.filterwarnings("ignore")

# ------------------------------------------------------------------------------ cases

Fit = Callable[[bool, int], Any]


def _point(settings: Callable[[], dict[str, Any]], frame: Any, columns: Any, engine: Any) -> Fit:
    def fit(keep: bool, jobs: int) -> Any:
        data = frame()
        named = columns or routes._arm_columns(data)
        return engine(**settings(), keep_learners=keep, n_jobs=jobs).fit(data, **named)

    return fit


def _study(effect: Callable[[], Any], method: Any, settings: Callable[[], dict[str, Any]]) -> Fit:
    def fit(keep: bool, jobs: int) -> Any:
        values = settings()
        named = values.pop("method", method)
        if named is None or isinstance(named, str):
            values["n_jobs"] = jobs
            if keep:
                values["keep_learners"] = True
        else:
            named = named.with_overrides(n_jobs=jobs, **({"keep_learners": True} if keep else {}))
        return effect().estimate(named, **values)

    return fit


def _dose(keep: bool, jobs: int) -> Any:
    from .test_dose_response import FIT_CURVE, _fit, _sample

    return _fit(_sample(400, 3), FIT_CURVE, keep_learners=keep, n_jobs=jobs)


def _structural(keep: bool, jobs: int) -> Any:
    from cleverly.longitudinal.structural import StructuralNestedMean

    from .test_structural_nested_mean import GLMS, REGIMENS, SIM, _simulated

    estimator = StructuralNestedMean(REGIMENS, **GLMS, n_folds=3, keep_learners=keep, n_jobs=jobs)
    return estimator.fit(_simulated(), **SIM)


CASES: dict[str, Fit] = {
    **{
        f"tmle:{name}": _point(settings, frame, columns, TMLE)
        for name, (settings, frame, columns) in routes.ROUTES.items()
    },
    **{
        f"{engine.__name__.lower()}:{name}": _point(settings, frame, columns, engine)
        for name, (engine, settings, frame, columns, _) in routes.VARIANT_ROUTES.items()
        if engine is not CTMLE
    },
    **{
        f"study:{name}": _study(effect, method, settings)
        for name, (effect, method, settings) in routes.STUDY_ROUTES.items()
    },
    "dose_response": _dose,
    "structural": _structural,
}

#: The longitudinal estimators, which keep their learners
#: (:mod:`tests.unit.test_keep_learners_longitudinal`).
LONGITUDINAL = (
    LTMLE,
    SDR,
    IPSI,
    SequentialGComputation,
    SequentialIPW,
    ParametricGFormula,
    SurvivalCTMLE,
    SurvivalDRTMLE,
)

#: Cases whose fixtures count their fits by role, so (b) applies.
COUNTED = sorted(name for name in CASES if name.split(":")[0] != name)
#: One case per estimator and path for the loky rows (A-TMLE fits its folds serially).
PARALLEL = sorted(
    {
        "tmle:ate_cross_fit",
        "tmle:outcome_by_arm",
        "tmle:missing_outcome",
        "tmle:vector_density",
        "tmle:tuned_cap_learner_strata",
        "tmle:learned_rule_ep_cv",
        "tmle:constant_binary_arm",
        "drtmle:drtmle_by_arm",
        "adaptiveiptw:iptw_cross_fit",
        "study:ep_cv",
        "dose_response",
        "structural",
    }
)


def _results(result: Any) -> list[Any]:
    inner = getattr(result, "results", None)
    return list(inner.values()) if isinstance(inner, dict) else [result]


def _stores(result: Any) -> list[FittedLearners | None]:
    """Every draw's store, of every result the fit returned."""
    stores: list[FittedLearners | None] = []
    for item in _results(result):
        repeats = getattr(item, "repeats", None)
        if repeats and hasattr(repeats[0], "nuisance"):
            stores.extend(repeat.nuisance.fitted_learners for repeat in repeats)
        elif repeats and hasattr(repeats[0], "fitted_learners"):
            stores.extend(repeat.fitted_learners for repeat in repeats)
        else:
            stores.append(item.fitted_learners)
    # The levels of a controlled direct effect share their draws' stores.
    unique = {id(store): store for store in stores}
    return list(unique.values()) if None not in stores else stores


def _labels(folds: Folds | None) -> tuple[set[Any], set[Any]]:
    k = 1 if folds is None else folds.n_folds
    return set(range(k)), {(i, j) for i in range(k) for j in range(i + 1, k)}


def _label(model: Any) -> str | None:
    """The counting label of a filed learner, or of the learner a guard wraps."""
    label = getattr(type(model), "label", None)
    if label is None and type(model).__name__ == "_NoWeightLinear":
        return "tuner"
    if label is None and hasattr(model, "learner"):
        return _label(model.learner)
    return label


def _check_every_fold(store: FittedLearners) -> None:
    """(a): each nuisance holds a learner for every label of its draw's folds."""
    assert len(store) > 0
    for key, fits in store.items():
        assert isinstance(key, LearnerKey) and isinstance(fits, FoldFits)
        assert fits.role, key
        labels = set(fits)
        singles, pairs = _labels(fits.folds)
        if fits.folds is None or fits.folds.n_folds == 1:
            assert labels == {0}, (key, labels)
            continue
        ints = {label for label in labels if isinstance(label, int)}
        tuples = {label for label in labels if isinstance(label, tuple)}
        assert labels <= singles | pairs | {"all"}, (key, labels)
        assert ints in (set(), singles), (key, labels)
        assert tuples in (set(), pairs), (key, labels)
        for model in fits.values():
            assert model is not None
            assert hasattr(model, "predict") or hasattr(model, "predict_proba"), (key, model)


def _shape(store: FittedLearners | None) -> Any:
    if store is None:
        return None
    return sorted((repr(key), fits.role, sorted(map(repr, fits))) for key, fits in store.items())


@contextlib.contextmanager
def _filings() -> Iterator[list[tuple[str | None, str | None, Any]]]:
    """Record each ``file_fit`` call's frame mode, ``not_kept`` reason and model."""
    calls: list[tuple[str | None, str | None, Any]] = []
    original = _keeping.file_fit

    def spy(model: Any) -> None:
        frame = _keeping._FRAME.get()
        calls.append((None if frame is None else frame.mode, getattr(frame, "reason", None), model))
        original(model)

    with pytest.MonkeyPatch.context() as patch:
        for module in list(sys.modules.values()):
            if getattr(module, "file_fit", None) is original:
                patch.setattr(module, "file_fit", spy)
        yield calls


_FITTED: dict[tuple[str, bool, int], Any] = {}


def _fitted(name: str, keep: bool, jobs: int = 1) -> Any:
    key = (name, keep, jobs)
    if key not in _FITTED:
        _FITTED[key] = CASES[name](keep, jobs)
    return _FITTED[key]


# ------------------------------------------------------------------------- coverage


def test_every_keeping_estimator_is_covered_or_refused() -> None:
    """The meta-check: every estimator and method that fits learners is listed here."""
    from cleverly.estimators.dose_response import DoseResponseTMLE
    from cleverly.estimators.ep import EPEstimator
    from cleverly.estimators.mediation import MediationTMLE
    from cleverly.longitudinal.blip import BlipProjection
    from cleverly.longitudinal.structural import StructuralNestedMean
    from cleverly.survival import ContinuousLongitudinalTMLE, ContinuousSurvivalTMLE

    covered = {
        TMLE,
        DRTMLE,
        AdaptiveIPTW,
        DoseResponseTMLE,
        EPEstimator,
        StructuralNestedMean,
        *LONGITUDINAL,
    }
    # MediationTMLE takes no keep_learners keyword, and its method route refuses the option
    # (tests/unit/test_mediation_refusals.py). BlipProjection takes no keep_learners keyword
    # either, and no method routes to it.
    refused = {
        CTMLE,
        ContinuousSurvivalTMLE,
        ContinuousLongitudinalTMLE,
        MediationTMLE,
        BlipProjection,
    }
    public = {
        value
        for module in (cleverly, cleverly.estimators, cleverly.longitudinal, cleverly.survival)
        for value in vars(module).values()
        if inspect.isclass(value)
        and callable(getattr(value, "fit", None))
        and any(name.endswith("_learner") for name in inspect.signature(value).parameters)
    }
    unlisted = public - covered - refused - {SuperLearner}
    assert not unlisted, sorted(cls.__name__ for cls in unlisted)
    import cleverly.methods as methods

    for name, value in vars(methods).items():
        if not (inspect.isclass(value) and name.endswith("Method")) or name.startswith("_"):
            continue
        if value is methods.EstimationMethod:
            continue
        for longitudinal in (False, True):
            try:
                value().estimator_kwargs(longitudinal=longitudinal)
            except MethodConfigurationError:
                continue  # the method has no such route at all
            method = value(runtime=Runtime(keep_learners=True))
            kwargs = method.estimator_kwargs(longitudinal=longitudinal)
            assert kwargs.get("keep_learners") is True, (name, longitudinal)


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_nuisance_keeps_every_fold(name: str) -> None:
    stores = _stores(_fitted(name, True))
    assert stores and all(store is not None for store in stores)
    for store in stores:
        assert store is not None
        _check_every_fold(store)


#: The cases that fit a learner under a ``not_kept`` frame, and its reasons. Every other
#: counted case keeps every fit it makes.
NOT_KEPT: dict[str, set[str]] = {
    **{
        name: {"bootstrap replicate"}
        for name in (
            "drtmle:drtmle_bootstrap",
            "tmle:bootstrap_no_binding_cap",
            "tmle:bootstrap_repeats",
            "tmle:cde_bootstrap",
        )
    },
    **{
        name: {"EP size selection"}
        for name in ("study:ep_cv", "study:ep_cv_inner_cap", "study:ep_cv_least_squares")
    },
    **{
        name: {"tuned cap preflight"}
        for name in (
            "tmle:tuned_cap_learner",
            "tmle:tuned_cap_learner_strata",
            "tmle:tuned_cap_weight_retry",
        )
    },
    "tmle:learned_rule_blip": {"learned rule's inner cross-fit"},
    "tmle:learned_rule_ep_fixed": {"learned rule's inner cross-fit"},
    "tmle:learned_rule_ep_cv": {"EP rule's size step", "learned rule's inner cross-fit"},
}


@pytest.mark.parametrize("name", COUNTED)
def test_the_kept_and_not_kept_fits_are_every_fit_each_role_made(name: str) -> None:
    """(b), with the static check's runtime half: every not_kept fit carries a reason.

    A case fits under ``not_kept`` only for the reasons :data:`NOT_KEPT` names, so a keeping
    frame replaced by a ``not_kept`` one fails here, and every nuisance the result's
    ``nuisance_models()`` reports is a nuisance of the store.
    """
    support.reset()
    with _filings() as calls:
        result = CASES[name](True, 1)
    counts = Counter(support.COUNTS)
    kept: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    reasons = {reason for mode, reason, _ in calls if mode == "not_kept"}
    assert reasons == NOT_KEPT.get(name, set()), reasons
    for each in _results(result):
        report = each.diagnostics.nuisance_models()
        if isinstance(report, NuisanceDiagnostics):
            # A multi-arm report names one row per arm, ``propensity[arm]``; a declared
            # mechanism has a row and no learner.
            models = {str(model).split("[")[0] for model in report.to_frame()["model"]}
            repeats = getattr(each, "repeats", None)
            if repeats and isinstance(repeats[0].nuisance.propensity, KnownPropensity):
                models.discard("propensity")
            assert models <= {key.nuisance for key in each.fitted_learners}, models
    for mode, reason, model in calls:
        label = _label(model)
        if mode == "not_kept":
            assert isinstance(reason, str) and reason.strip(), reason
        if label is None or ":" in label or mode == "inside":
            continue
        assert mode in ("keep", "not_kept"), (mode, label)
        (kept if mode == "keep" else excluded)[label] += 1
    stored: Counter[str] = Counter()
    for store in _stores(result):
        assert store is not None
        for fits in store.values():
            for model in fits.values():
                label = _label(model)
                if not isinstance(model, ConstantFit) and label is not None:
                    stored[label] += 1
    assert stored == kept, (dict(stored), dict(kept))
    retried = {"tuner"} if "retry" in name else set()
    for label in set(counts) | set(kept):
        if ":" in label or label.endswith("#ensemble"):
            continue
        realized = support.realized_fits(counts, label)
        filed = kept[label] + excluded[label]
        if label in retried:
            # A boundary tuner retried without weights fits twice and files once.
            assert filed <= realized <= 2 * filed, (label, realized, filed)
        else:
            assert realized == filed, (label, realized, dict(kept), dict(excluded))


@pytest.mark.xdist_group("keep-learners-loky")
@pytest.mark.parametrize("name", PARALLEL)
def test_the_store_is_the_same_at_one_and_two_jobs(name: str) -> None:
    one = [_shape(store) for store in _stores(_fitted(name, True, 1))]
    two = [_shape(store) for store in _stores(_fitted(name, True, 2))]
    assert one == two


def test_the_store_is_the_same_under_the_threading_backend() -> None:
    one = [_shape(store) for store in _stores(_fitted("tmle:ate_cross_fit", True, 1))]
    with joblib.parallel_config(backend="threading"):
        threads = [_shape(store) for store in _stores(CASES["tmle:ate_cross_fit"](True, 2))]
    assert one == threads


# ---------------------------------------------------------------------- neutrality

_SKIP = {
    "fitted_learners",
    "provenance",
    "estimator",
    "data",
    "assessment_cache",
    "identified_effect",
    "method",
    "fit_warnings",
    "config",
}


def _numbers(value: Any, path: str = "", seen: set[int] | None = None) -> Iterator[tuple[str, Any]]:
    """Every array and number a result reports, by path."""
    seen = set() if seen is None else seen
    if isinstance(value, (bool, int, float, np.number)):
        yield path, value
        return
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "biufc":
            yield path, value
        return
    if isinstance(value, (str, bytes)) or value is None or id(value) in seen:
        return
    seen.add(id(value))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for item in dataclasses.fields(value):
            if item.name not in _SKIP:
                try:
                    field = getattr(value, item.name, None)
                except Exception:  # a field the result refuses to read
                    continue
                yield from _numbers(field, f"{path}.{item.name}", seen)
    elif isinstance(value, dict):
        for key in sorted(value, key=repr):
            yield from _numbers(value[key], f"{path}[{key!r}]", seen)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _numbers(item, f"{path}[{index}]", seen)
    elif isinstance(value, pd.DataFrame):
        yield from _numbers(value.select_dtypes("number").to_numpy(), path, seen)


def _same_numbers(left: Any, right: Any) -> None:
    a = list(_numbers(_results(left)))
    b = list(_numbers(_results(right)))
    assert [p for p, _ in a] == [p for p, _ in b]
    assert len(a) > 3
    for (path, x), (_, y) in zip(a, b, strict=True):
        assert np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True), path


#: Cases with no seed, whose two fits draw different folds whatever they keep.
UNSEEDED = {name for name in CASES if "unseeded" in name}


@pytest.mark.parametrize("name", sorted(set(CASES) - UNSEEDED))
def test_keeping_changes_no_reported_number(name: str) -> None:
    _same_numbers(_fitted(name, True), _fitted(name, False))
    assert all(store is None for store in _stores(_fitted(name, False)))


@pytest.mark.xdist_group("keep-learners-loky")
@pytest.mark.parametrize("name", PARALLEL)
def test_keeping_changes_no_reported_number_at_two_jobs(name: str) -> None:
    _same_numbers(_fitted(name, True, 2), _fitted(name, False, 2))


def _provenance(result: Any) -> Any:
    record = getattr(_results(result)[0], "provenance", None)
    return None if record is None else dataclasses.replace(record, created_utc="")


@pytest.mark.parametrize("name", ["tmle:ate_cross_fit", "drtmle:drtmle_by_arm", "study:ep_cv"])
def test_keep_learners_false_written_out_is_the_default(name: str) -> None:
    if name.startswith("study:"):
        effect, method, settings = routes.STUDY_ROUTES[name.split(":")[1]]
        values = settings()
        named = values.pop("method", method)
        explicit = effect().estimate(named, keep_learners=False, **values)
        omitted = effect().estimate(named, **settings())
    else:
        prefix, route = name.split(":")
        if prefix == "tmle":
            settings, frame, columns = routes.ROUTES[route]
            engine: Any = TMLE
        else:
            engine, settings, frame, columns, _ = routes.VARIANT_ROUTES[route]
        data = frame()
        named_columns = columns or routes._arm_columns(data)
        explicit = engine(**settings(), keep_learners=False).fit(data, **named_columns)
        omitted = engine(**settings()).fit(data, **named_columns)
    _same_numbers(explicit, omitted)
    assert _provenance(explicit) == _provenance(omitted)


def test_runtime_defaults_to_not_keeping() -> None:
    assert Runtime().keep_learners is False
    assert Runtime(keep_learners=False) == Runtime()
    default = TMLEMethod().estimator_kwargs()
    assert "keep_learners" not in default
    assert TMLEMethod(runtime=Runtime(keep_learners=True)).estimator_kwargs()["keep_learners"]
    with pytest.raises(MethodConfigurationError, match="keep_learners must be True or False"):
        Runtime(keep_learners="yes")  # type: ignore[arg-type]


# --------------------------------------------------------------------- the learners


def _ate() -> tuple[Any, pd.DataFrame, dict[str, Any]]:
    settings, frame, columns = routes.ROUTES["ate_cross_fit"]
    data = frame()
    named = columns or routes._arm_columns(data)
    result = TMLE(**settings(), keep_learners=True).fit(data, **named).single()
    return result, data, named


def test_fold_k_learner_predicts_fold_k_held_out_rows_as_stitched() -> None:
    result, data, _ = _ate()
    nuisance = result.repeats[0].nuisance
    fits = result.fitted_learners["propensity"]
    folds = fits.folds
    x = data[list(nuisance.treatment_covariates)].to_numpy()
    values = np.asarray(nuisance.propensity.values, dtype=float)
    stitched = values if values.ndim == 1 else values[:, -1]
    for k in range(folds.n_folds):
        rows = np.flatnonzero(folds.assignment == k)
        predicted = fits[k].predict_proba(x[rows])[:, 1]
        inside = (stitched[rows] > stitched.min()) & (stitched[rows] < stitched.max())
        assert inside.sum() > 10
        assert np.allclose(predicted[inside], stitched[rows][inside], rtol=1e-12, atol=0)
        # Deliberate mutation: the next fold's learner does not predict fold k as stitched.
        other = fits[(k + 1) % folds.n_folds].predict_proba(x[rows])[:, 1]
        assert not np.allclose(other[inside], stitched[rows][inside], rtol=1e-6)


#: One case per fold loop of the point family, and the covariate each one moves.
ISOLATED: dict[str, str] = {
    "tmle:ate_cross_fit": "W1",
    "tmle:outcome_by_arm": "W1",
    "tmle:ensembles": "W1",
    "tmle:three_arms_one_vs_rest": "W1",
    "tmle:mtp_density": "W1",
    "tmle:vector_density": "W",
    "tmle:mtp_classifier_two_branches": "W1",
    "tmle:learned_rule_blip": "W1",
    "tmle:tuned_cap_learner": "W",
    "drtmle:drtmle_foldwise": "W1",
    "adaptiveiptw:iptw_cross_fit": "W1",
    "adaptiveiptw:iptw_regime_missing_cross_fit": "W1",
    "study:atmle_cv": "W",
    "study:ep_cv": "W2",
}
_STUDY_FRAMES: dict[str, tuple[Callable[[], pd.DataFrame], Callable[[pd.DataFrame], Any]]] = {
    "atmle_cv": (routes._trial_frame, routes._trial_effect),
    "ep_cv": (routes._ep_frame, routes._ep_effect),
}


def _isolation_fit(name: str, change: Callable[[pd.DataFrame], pd.DataFrame]) -> Any:
    family, route = name.split(":")
    if family == "study":
        frame, effect = _STUDY_FRAMES[route]
        _, method, settings = routes.STUDY_ROUTES[route]
        return _study(lambda: effect(change(frame())), method, settings)(True, 1)
    if family == "tmle":
        engine: Any = TMLE
        settings, frame, columns = routes.ROUTES[route]
    else:
        engine, settings, frame, columns, _ = routes.VARIANT_ROUTES[route]
    data = change(frame())
    named = columns or routes._arm_columns(data)
    return engine(**settings(), keep_learners=True).fit(data, **named)


def _holds_out(label: Any, fold: int) -> bool:
    """Whether the learner under ``label`` held fold ``fold`` out of its training rows."""
    if isinstance(label, tuple):
        return fold in label
    return label == fold


@pytest.mark.parametrize("name", sorted(ISOLATED))
def test_a_fold_learner_never_saw_its_held_out_rows(name: str) -> None:
    """Fold isolation: move a covariate on fold ``k``'s rows and refit.

    Every learner filed under a label that holds fold ``k`` out is bitwise unchanged, and
    every other one moves. A model filed under the wrong fold's label fails one of the two:
    the label ``k`` then holds a model that trained on the moved rows. A later round of an
    iterated fit reads the pooled targeting step, which reads every row, so only round 0
    takes part, and a pooled reduced regression, whose design is every row's out-of-fold
    prediction, is left out the same way.
    """
    fold = 1
    column = ISOLATED[name]
    store = _stores(_isolation_fit(name, lambda frame: frame))[0]
    assert store is not None
    assignment = next(iter(store.values())).folds.assignment
    assert assignment is not None
    moved = np.flatnonzero(np.asarray(assignment) == fold)

    def change(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        frame.loc[frame.index[moved], column] += 0.37
        return frame

    again = _stores(_isolation_fit(name, change))[0]
    assert again is not None

    def first(store: FittedLearners) -> set[LearnerKey]:
        # The alternation's length moves with the data; its first round does not.
        return {key for key in store if key.round in (None, 0)}

    assert first(again) == first(store)
    checked = 0
    for key in first(store):
        fits = store[key]
        assert np.array_equal(again[key].folds.assignment, assignment), key
        for label, model in fits.items():
            same = cloudpickle.dumps(model) == cloudpickle.dumps(again[key][label])
            assert same is _holds_out(label, fold), (key, label, same)
            checked += 1
    assert checked >= 2 * len(first(store))


def test_a_one_class_fold_keeps_its_constant() -> None:
    stores = _stores(_fitted("tmle:constant_binary_arm", True))
    constants = [
        model
        for store in stores
        if store is not None
        for fits in store.values()
        for model in fits.values()
        if isinstance(model, ConstantFit)
    ]
    assert constants
    for model in constants:
        x = np.zeros((4, 2))
        assert np.array_equal(model.predict(x), np.full(4, model.value))
        assert np.array_equal(model.predict_proba(x)[:, 1], np.full(4, model.value))


def test_a_super_learner_names_its_refitted_candidates() -> None:
    store = _stores(_fitted("tmle:ensembles", True))[0]
    assert store is not None
    ensembles = [(key, k) for key, fits in store.items() for k in fits]
    assert ensembles
    for key, k in ensembles:
        model = store[key][k]
        if not isinstance(model, SuperLearner):
            continue
        members = store.candidates(key, k)
        assert list(members) == list(model.learner_names_)
        assert all(hasattr(member, "predict") for member in members.values())
    plain = _ate()[0].fitted_learners
    with pytest.raises(TypeError, match="not a SuperLearner"):
        plain.candidates("propensity", 0)


def test_string_lookup_select_and_size() -> None:
    store = _ate()[0].fitted_learners
    assert store["outcome"] is store[LearnerKey("outcome")]
    assert list(store.select(nuisance="outcome")) == [LearnerKey("outcome")]
    assert store.pickled_size() > 0
    with pytest.raises(KeyError):
        store["missing"]


def test_the_tuner_and_ep_final_learner_are_kept_on_every_row() -> None:
    tuners = _stores(_fitted("tmle:tuned_cap_learner_strata", True))[0]
    assert tuners is not None
    assert all("all" in fits for key, fits in tuners.items() if key.nuisance == "tuner")
    assert any(key.stratum for key in tuners)
    ep = _stores(_fitted("study:ep_cv", True))[0]
    assert ep is not None
    assert list(ep["final"]) == ["all"]
    assert {"propensity", "outcome"} <= {key.nuisance for key in ep}


# -------------------------------------------------------------------------- frames


class _Owner:
    keep_learners = True


def test_a_fit_with_no_key_no_label_or_a_twin_raises() -> None:
    owner = _Owner()
    folds = Folds(np.array([0, 1, 0, 1]), 2)
    model = LinearRegression()
    with _keeping.keeping(owner, True), _keeping.draw(folds, owner):
        with pytest.raises(KeepingError), _keeping.held_out(0, folds):
            _keeping.file_fit(model)
        with pytest.raises(KeepingError), _keeping.kept_as(nuisance="outcome", role="r"):
            _keeping.file_fit(model)
        with _keeping.kept_as(nuisance="outcome", role="r"), _keeping.held_out(0, folds):
            _keeping.file_fit(model)
            with pytest.raises(KeepingError):
                _keeping.file_fit(model)
        with pytest.raises(KeepingError), _keeping.held_out(0, Folds(np.array([1, 0, 1, 0]), 2)):
            pass


def test_the_frames_are_inert_at_the_default() -> None:
    assert _keeping._FRAME.get() is None
    with _keeping.kept_as(nuisance="x"), _keeping.held_out(0, Folds.single(3)):
        _keeping.file_fit(LinearRegression())
        assert _keeping._FRAME.get() is None
    with _keeping.not_kept("why"), _keeping.engine_fit(), _keeping.in_sample():
        assert _keeping._FRAME.get() is None


@pytest.mark.parametrize(
    ("module", "frame"),
    [
        ("cleverly.estimators._nuisance", "kept_as"),
        ("cleverly.estimators._nuisance", "held_out"),
        ("cleverly.estimators.reduced", "held_out"),
    ],
)
def test_a_site_without_its_frame_fails_the_fit(module: str, frame: str) -> None:
    """Deliberate mutations: an unkeyed site, and fold loops whose labels are dropped."""
    case = "tmle:ate_cross_fit" if module.endswith("_nuisance") else "drtmle:drtmle_by_arm"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys.modules[module], frame, lambda *a, **k: contextlib.nullcontext())
        with pytest.raises(KeepingError):
            CASES[case](True, 1)


def test_an_unmarked_nested_fit_raises() -> None:
    owner = _Owner()
    settings, frame, columns = routes.ROUTES["ate_cross_fit"]
    data = frame()
    with _keeping.keeping(owner, True), pytest.raises(KeepingError, match="defect"):
        TMLE(**settings()).fit(data, **(columns or routes._arm_columns(data)))


def test_replicates_and_post_fit_refits_open_no_store() -> None:
    before = _keeping.stores_opened
    result = _fitted("tmle:bootstrap_repeats", True)
    assert _keeping.stores_opened - before in (0, 1)
    before = _keeping.stores_opened
    CASES["tmle:bootstrap_repeats"](True, 1)
    assert _keeping.stores_opened == before + 1
    single = result.single()
    single.estimator.refit(single.data, random_state=3)
    assert _keeping.stores_opened == before + 1


def test_a_bootstrap_without_not_kept_would_draw_inside_the_store() -> None:
    """The control: the replicate frame is what keeps a replicate out of the store."""
    import cleverly.inference.bootstrap as bootstrap

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bootstrap, "not_kept", lambda reason: contextlib.nullcontext())
        # Each replicate then raises KeepingError, which the bootstrap re-raises: a defect
        # is never a dropped replicate.
        with pytest.raises(KeepingError):
            CASES["tmle:bootstrap_repeats"](True, 1)


# ------------------------------------------------------------------- save and load


def test_save_and_load_round_trip_the_learners() -> None:
    result, data, _ = _ate()
    loaded = loads(dumps(result))
    x = data[list(result.repeats[0].nuisance.treatment_covariates)].to_numpy()
    for k in result.fitted_learners["propensity"]:
        assert np.array_equal(
            loaded.fitted_learners["propensity"][k].predict_proba(x),
            result.fitted_learners["propensity"][k].predict_proba(x),
        )


@pytest.mark.parametrize("keep", [True, False])
def test_a_learner_whose_module_is_gone_names_it_on_load(keep: bool) -> None:
    module = types.ModuleType("keep_learners_vanishing")
    learner = type("Vanishing", (LogisticRegression,), {"__module__": module.__name__})
    module.Vanishing = learner  # type: ignore[attr-defined]
    sys.modules[module.__name__] = module
    try:
        settings, frame, columns = routes.ROUTES["ate_cross_fit"]
        data = frame()
        values = {**settings(), "treatment_learner": learner(max_iter=1000)}
        result = TMLE(**values, keep_learners=keep).fit(
            data, **(columns or routes._arm_columns(data))
        )
        blob = dumps(result.single())
    finally:
        del sys.modules[module.__name__]
    with pytest.raises(ImportError, match="keep_learners_vanishing") as caught:
        loads(blob)
    assert ("keeps its fitted fold learners" in str(caught.value)) is keep


# ------------------------------------------------------------------------ refusals


class _Locked(LinearRegression):
    """A learner whose fitted state cannot be pickled."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _Locked:
        super().fit(X, y, sample_weight)
        self.lock_ = threading.Lock()
        return self


def _locked(keep: bool, jobs: int) -> Any:
    settings, frame, columns = routes.ROUTES["ate_cross_fit"]
    data = frame()
    values = {**settings(), "outcome_learner": _Locked()}
    return TMLE(**values, keep_learners=keep, n_jobs=jobs).fit(
        data, **(columns or routes._arm_columns(data))
    )


@pytest.mark.xdist_group("keep-learners-loky")
def test_an_unpicklable_learner_is_refused_from_a_worker_process() -> None:
    with pytest.raises(MethodConfigurationError, match="cannot be pickled") as caught:
        _locked(True, 2)
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert _stores(_locked(True, 1))[0] is not None
    with joblib.parallel_config(backend="threading"):
        assert _stores(_locked(True, 2))[0] is not None


def test_ctmle_refuses() -> None:
    with pytest.raises(MethodConfigurationError, match="not available on CTMLE") as caught:
        CTMLE(keep_learners=True)
    assert caught.value.refusal.reason is RefusalReason.IMPLEMENTATION_GAP


def test_the_results_that_keep_nothing_say_none() -> None:
    from cleverly.exposure_ranking import ExposureRankingResult
    from cleverly.study import CausalResult
    from cleverly.survival.longitudinal_result import ContinuousLongitudinalResult
    from cleverly.survival.result import ContinuousSurvivalResult

    assert "fitted_learners" in CausalResult.__annotations__
    for cls in (
        ContinuousLongitudinalResult,
        ContinuousSurvivalResult,
        ExposureRankingResult,
    ):
        assert cls.fitted_learners is None


def test_a_ranking_refuses() -> None:
    from cleverly.exposure_ranking import rank_exposures

    settings, frame, _ = routes.ROUTES["ate_cross_fit"]
    data = frame()
    with pytest.raises(MethodConfigurationError, match="not yet available for rank_exposures"):
        rank_exposures(
            data,
            outcome="Y",
            candidates=["A"],
            covariates=["W1"],
            estimator=TMLE(**settings(), keep_learners=True),
        )


# ------------------------------------------------------- classes defined at run time

#: What the run-time learner's ``fit`` appends to, read through its module globals.
RUNTIME_CALLS: list[int] = []


def _runtime_class() -> type:
    """A learner class defined at run time, which cloudpickle pickles by value."""

    class RunTime(LogisticRegression):
        def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
            RUNTIME_CALLS.append(1)
            return super().fit(X, y, sample_weight=sample_weight)

    return RunTime


def _runtime_fit(cls: type, keep: bool, jobs: int) -> Any:
    settings, frame, columns = routes.ROUTES["ate_cross_fit"]
    data = frame()
    # No counting learner: the control rebuilds every run-time class the fit keeps.
    values = {
        **settings(),
        "treatment_learner": cls(max_iter=1000),
        "outcome_learner": LinearRegression(),
    }
    return TMLE(**values, keep_learners=keep, n_jobs=jobs).fit(
        data, **(columns or routes._arm_columns(data))
    )


def _unchanged(cls: type, fit: Any) -> bool:
    return cls.fit is fit and cls.fit.__globals__ is globals()  # type: ignore[attr-defined]


@pytest.mark.xdist_group("keep-learners-loky")
def test_a_worker_keeps_a_run_time_class_as_it_is() -> None:
    """A learner kept in a loky worker leaves the parent's run-time class unchanged."""
    cls = _runtime_class()
    fit = cls.fit  # type: ignore[attr-defined]
    result = _runtime_fit(cls, True, 2).single()
    assert _unchanged(cls, fit)
    assert isinstance(result.fitted_learners["propensity"][0], cls)
    before = len(RUNTIME_CALLS)
    cls(max_iter=1000).fit(np.zeros((4, 1)), np.array([0, 1, 0, 1]))
    assert len(RUNTIME_CALLS) == before + 1
    # A save and load in the same session leaves it unchanged too.
    loads(dumps(result))
    assert _unchanged(cls, fit)


@pytest.mark.xdist_group("keep-learners-loky")
def test_a_plain_unpickler_would_rebuild_the_run_time_class() -> None:
    """The control: loading the worker's bytes with pickle replaces the class's methods."""
    cls = _runtime_class()
    fit = cls.fit  # type: ignore[attr-defined]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_keeping, "load_kept", pickle.loads)
        _runtime_fit(cls, True, 2)
    assert not _unchanged(cls, fit)


def test_the_cloudpickle_names_the_loader_wraps_exist() -> None:
    """A cloudpickle release that renames them fails here, not silently in a user's session."""
    from cloudpickle import cloudpickle as pickler

    for name in (
        *_keeping._SKELETONS,
        "_class_setstate",
        "_DYNAMIC_CLASS_TRACKER_BY_ID",
        "_DYNAMIC_CLASS_TRACKER_LOCK",
    ):
        assert hasattr(pickler, name), name
    for name, position in _keeping._SKELETONS.items():
        parameters = list(inspect.signature(getattr(pickler, name)).parameters)
        assert parameters[position] == "class_tracker_id", name


class _MembershipUnpickler(_keeping._KeepingUnpickler):
    """The mutation: a class counts as existing when the weak registry lists its id."""

    def _skeleton(self, make: Callable[..., Any], position: int) -> Callable[..., Any]:
        from cloudpickle import cloudpickle as pickler

        def skeleton(*args: Any) -> Any:
            tracker = args[position]
            with pickler._DYNAMIC_CLASS_TRACKER_LOCK:
                held = tracker in pickler._DYNAMIC_CLASS_TRACKER_BY_ID
            cls = make(*args)
            if held:
                self._existing.add(id(cls))
            return cls

        return skeleton


def _load_after_collecting_the_old_class(load: Callable[[bytes], Any]) -> type:
    """Load a run-time class whose earlier copy is collected while cloudpickle rebuilds it."""
    import gc

    from cloudpickle import cloudpickle as pickler

    blob = cloudpickle.dumps(_runtime_class()(max_iter=1000))
    first = load(blob)
    tracker = pickler._DYNAMIC_CLASS_TRACKER_BY_CLASS[type(first)]
    enabled = gc.isenabled()
    gc.disable()
    try:
        del first
        # The old class is now cyclic garbage that the weak registry still lists.
        assert tracker in pickler._DYNAMIC_CLASS_TRACKER_BY_ID
        build = types.new_class

        def collecting(*args: Any, **kwargs: Any) -> Any:
            gc.collect()  # an automatic collection during the allocation
            return build(*args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(types, "new_class", collecting)
            return type(load(blob))
    finally:
        if enabled:
            gc.enable()


def test_a_class_collected_during_the_load_still_takes_its_state() -> None:
    cls = _load_after_collecting_the_old_class(_keeping.load_kept)
    assert "fit" in vars(cls)
    # Deliberate mutation: deciding "existing" by registry membership leaves it empty.
    import io

    mutated = _load_after_collecting_the_old_class(
        lambda blob: _MembershipUnpickler(io.BytesIO(blob)).load()
    )
    assert "fit" not in vars(mutated)


def test_a_run_time_enum_is_kept_as_it_is() -> None:
    import enum

    def make() -> Any:
        class Colour(enum.Enum):
            RED = 1

            def shade(self) -> str:
                return "red"

        return Colour

    colour = make()
    shade = colour.shade
    blob = cloudpickle.dumps(colour.RED)
    assert _keeping.load_kept(blob) is colour.RED
    assert colour.shade is shade
    pickle.loads(blob)
    assert colour.shade is not shade  # the control: a plain load replaces the method


# ------------------------------------------------- learners that fit cleverly learners


def _policy_frame() -> pd.DataFrame:
    return routes.lawp.sample(240, 11)


def _tuned_by_a_super_learner(keep: bool) -> Any:
    from sklearn.ensemble import GradientBoostingRegressor

    from cleverly.interventions import Shift, SupportBoundary

    library = SuperLearner(
        library=[
            (
                "gb",
                GradientBoostingRegressor(
                    loss="quantile", alpha=0.5, n_estimators=5, random_state=0
                ),
            ),
            ("lr", LinearRegression()),
        ],
        n_folds=3,
        random_state=0,
    )
    cap = SupportBoundary(library, 0.5, features=("W",))
    return TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=3,
        random_state=0,
        q_bounds=(0.0, 1.0),
        density_bins=10,
        policies=[Shift(1.0, cap=cap, target="fold_average", name="tuned"), Shift(0.0, cap=None)],
        keep_learners=keep,
    ).fit(
        _policy_frame(), outcome="Y", treatment="A", covariates=["W"], treatment_kind="continuous"
    )


def _fitted_policy_with_a_super_learner(keep: bool) -> Any:
    from cleverly.interventions import FittedPolicy, Shift

    def fit(train: pd.DataFrame) -> Any:
        library = SuperLearner(
            library=[("a", LinearRegression()), ("b", LinearRegression(fit_intercept=False))],
            n_folds=3,
            random_state=0,
        )
        library.fit(train[["W"]].to_numpy(), train["Y"].to_numpy())
        return Shift(0.5, cap=None)

    return TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=3,
        random_state=0,
        q_bounds=(0.0, 1.0),
        density_bins=10,
        policies=[FittedPolicy("fp", fit=fit, target="fold_average"), Shift(0.0, cap=None)],
        keep_learners=keep,
    ).fit(
        _policy_frame(), outcome="Y", treatment="A", covariates=["W"], treatment_kind="continuous"
    )


@pytest.mark.parametrize("fit", [_tuned_by_a_super_learner, _fitted_policy_with_a_super_learner])
def test_a_learner_that_fits_a_super_learner_keeps_the_outer_fit_only(fit: Any) -> None:
    """The boundary learner's and the fitted policy's own fits run inside the learner."""
    off = fit(False).single()
    on = fit(True).single()
    _same_numbers(on, off)
    store = on.fitted_learners
    tuners = [key for key in store if key.nuisance == "tuner"]
    if fit is _tuned_by_a_super_learner:
        assert tuners and all(
            isinstance(store[key][k], SuperLearner) for key in tuners for k in store[key]
        )
    else:
        assert not tuners


def test_a_super_learner_raises_a_keeping_defect_rather_than_dropping_a_candidate() -> None:
    """The control: without its guard, the tuner's candidates raise KeepingError, not DataError."""
    import cleverly.interventions.tuning as tuning

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tuning, "inside_learner", contextlib.nullcontext)
        with pytest.raises(KeepingError):
            _tuned_by_a_super_learner(True)


# ------------------------------------------------------------ the sampling designs


def _two_phase_study() -> Any:
    from cleverly import CausalStudy, PointTreatment
    from cleverly.datasets import make_binary_outcome

    frame, _ = make_binary_outcome(n=600, seed=3)
    rng = np.random.default_rng(3)
    frame["C"] = (rng.random(600) < np.where(frame["Y"] == 1, 0.8, 0.3)).astype(float)
    frame.loc[frame["C"] == 0, "W3"] = np.nan
    design = PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2", "W3"),
        phase_two="C",
        phase_one=("W1", "W2", "Y", "A"),
    )
    return CausalStudy(frame, design=design)


def _case_control_study() -> Any:
    from cleverly import CaseControl, CausalStudy, PointTreatment
    from cleverly.datasets import make_binary_outcome

    frame, _ = make_binary_outcome(n=600, seed=5)
    design = PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2", "W3"),
        case_control=CaseControl(prevalence=0.3),
    )
    return CausalStudy(frame, design=design)


def _jk1_study() -> Any:
    from cleverly import CausalStudy, PointTreatment, ReplicateDesign
    from cleverly.datasets import make_binary_outcome

    frame, _ = make_binary_outcome(n=320, seed=4)
    rng = np.random.default_rng(4)
    frame["w"] = rng.uniform(0.5, 2.0, 320)
    psu = np.arange(320) % 16
    frame["psu"] = psu
    columns = {f"r{k}": frame["w"].to_numpy() * np.where(psu == k, 0.0, 16 / 15) for k in range(16)}
    frame = pd.concat([frame, pd.DataFrame(columns)], axis=1)
    design = PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2", "W3"),
        weights="w",
        cluster="psu",
        replicates=ReplicateDesign(columns=tuple(columns), type="JK1"),
    )
    return CausalStudy(frame, design=design)


#: The two-phase design's own learners, light so the routes stay fast.
_DESIGN_LEARNERS = {
    "sampling_learner": LogisticRegression(max_iter=1000),
    "phase_one_learner": LinearRegression(),
}

#: Each design route, its study and its options, and the nuisances its store keeps.
DESIGNS: dict[str, tuple[Callable[[], Any], dict[str, Any], set[LearnerKey]]] = {
    "two_phase_in_sample": (
        _two_phase_study,
        {"cross_fit": False, **_DESIGN_LEARNERS},
        {
            LearnerKey("sampling"),
            LearnerKey("propensity", scope="first-pass"),
            LearnerKey("outcome", scope="first-pass"),
            LearnerKey("propensity"),
            LearnerKey("outcome"),
        },
    ),
    "two_phase_cross_fit": (
        _two_phase_study,
        {"n_folds": 2, **_DESIGN_LEARNERS},
        {
            LearnerKey("sampling"),
            LearnerKey("propensity", scope="first-pass"),
            LearnerKey("outcome", scope="first-pass"),
            LearnerKey("propensity"),
            LearnerKey("outcome"),
        },
    ),
    "case_control": (_case_control_study, {}, {LearnerKey("propensity"), LearnerKey("outcome")}),
    "jk1_refit": (
        _jk1_study,
        {"cross_fit": False, "replicate_variance": "refit"},
        {LearnerKey("propensity"), LearnerKey("outcome")},
    ),
}


def _design_fit(name: str, keep: bool, **runtime: Any) -> Any:
    from cleverly import ATE

    study, options, _ = DESIGNS[name]
    return study().estimate(
        ATE(),
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        random_state=0,
        keep_learners=keep,
        **options,
        **runtime,
    )


@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_a_sampling_design_or_replicate_refit_keeps_its_learners_and_no_number_moves(
    name: str,
) -> None:
    """Each design pass files into the fit's one draw; a replicate refit keeps nothing (X151).

    A two-phase fit keeps its sampling model, its first pass under scope ``"first-pass"``,
    one phase-one regression per basis curve (``term``) and its second pass, whose
    nuisances the result reads.  Every number, the replicate interval included, is bitwise
    the one the fit reports without keeping.
    """
    on = _design_fit(name, True)
    off = _design_fit(name, False)
    _same_numbers(on, off)
    estimate = on["ate"]
    assert np.isfinite(estimate.std_error)
    assert estimate.std_error == off["ate"].std_error
    assert all(store is None for store in _stores(off))
    store = on.fitted_learners
    assert store is not None
    _check_every_fold(store)
    keys = {key for key in store if key.nuisance != "phase_one"}
    assert keys == DESIGNS[name][2], keys
    phase_one = sorted(key.term for key in store if key.nuisance == "phase_one")
    if name.startswith("two_phase"):
        basis = on.extra["two_phase"]["basis"]
        assert phase_one == list(range(len(basis))) and phase_one
        assert store.select(nuisance="sampling")
    else:
        assert phase_one == []


def test_a_replicate_refit_without_not_kept_would_draw_inside_the_store() -> None:
    """The control: the replicate frame is what lets every refit run and the interval stand."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            sys.modules["cleverly.estimators.tmle"],
            "not_kept",
            lambda reason: contextlib.nullcontext(),
        )
        result = _design_fit("jk1_refit", True)
    estimate = result["ate"]
    assert estimate.inference == "replicate_refit_plugin"
    failures = estimate.replicate.failures
    assert len(failures) == 16
    assert all(text.startswith("KeepingError: ") for _, text in failures), failures
    with pytest.raises(
        CapabilityError, match=r"whose refit under a replicate weight column raised"
    ):
        _ = estimate.std_error


@pytest.mark.xdist_group("keep-learners-loky")
@pytest.mark.parametrize("name", ["two_phase_cross_fit", "case_control"])
def test_a_sampling_design_changes_no_reported_number_at_two_jobs(name: str) -> None:
    on = _design_fit(name, True, n_jobs=2)
    _same_numbers(on, _design_fit(name, False, n_jobs=2))
    assert _shape(on.fitted_learners) == _shape(_design_fit(name, True).fitted_learners)


def test_a_reopened_engine_block_files_under_the_engine_scope() -> None:
    """An engine's targeting step keeps its scope, and drops every other field of the frame."""
    owner, engine = _Owner(), _Owner()
    with (
        _keeping.keeping(owner, True) as store,
        _keeping.draw(Folds.single(4), owner),
        _keeping.engine_fit("x"),
        _keeping.keeping(engine, False),
    ):
        with _keeping.draw(None, engine) as handle:
            pass
        with (
            _keeping.kept_as(component="c"),
            _keeping.reopened(handle),
            _keeping.kept_as(nuisance="q", role="outcome_learner"),
            _keeping.in_sample(),
        ):
            _keeping.file_fit(LinearRegression())
    assert store is not None
    (key,) = store.draws[0].learners
    assert key == LearnerKey("q", scope="x")


@pytest.mark.parametrize("name", ["two_phase_in_sample", "case_control"])
def test_a_design_pass_without_engine_fit_fails_the_fit(name: str) -> None:
    """The control: without the engine frame, a design pass is a nested fit and raises."""
    from cleverly.estimators import two_phase

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(two_phase, "_as_engine", lambda *a, **k: contextlib.nullcontext())
        with pytest.raises(KeepingError):
            _design_fit(name, True)
