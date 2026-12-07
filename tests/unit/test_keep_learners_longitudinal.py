"""``keep_learners=True`` on the longitudinal family: every nuisance's learner of every fold.

The cases are the longitudinal planned-fits routes
(:mod:`tests.unit.test_planned_fits_longitudinal`), whose counting learners say how many fits
each role made, and a cross-fitted tuned cap, a working model, a learned regimen and a
clustered jackknife fit. The checks are those of :mod:`tests.unit.test_keep_learners`:

(a) every kept nuisance holds a learner for every fold label of its draw, in every draw;
(b) per role, the kept fits and the fits under a ``not_kept`` frame are every fit the role
    made, each case fits under ``not_kept`` for its listed reasons only, and every nuisance row
    of the result's ``nuisance_models()`` is a kept key;
(c) the store is the same at ``n_jobs=1`` and ``n_jobs=2``;
(d) a fold's learner never trained on that fold's rows;

and that keeping changes no reported number, that fold ``k``'s learner predicts fold ``k``'s
held-out rows as the fit stitched them, and the deliberate mutations that drop a frame.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import sys
from collections import Counter
from collections.abc import Callable
from typing import Any

import cloudpickle
import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor

from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
from cleverly.estimators._nuisance import ConstantFit
from cleverly.interventions import LinearQuantileRegression, Shift, SupportBoundary
from cleverly.learners import _keeping
from cleverly.learners._keeping import KeepingError
from cleverly.learners.crossfit import Folds
from cleverly.learners.kept import FittedLearners, LearnerKey
from cleverly.longitudinal import DynamicRegimen
from cleverly.longitudinal.pooled_hazards import stacked_design
from cleverly.validation.longitudinal import LongitudinalNuisanceDiagnostics
from tests import law_q_tuned as lawq

from . import _planned_fits_support as support
from . import test_keep_learners as point
from . import test_planned_fits_longitudinal as routes

pytestmark = pytest.mark.filterwarnings("ignore")

Fit = Callable[[bool, int], Any]

# ------------------------------------------------------------------------------ cases


def _estimate(effect: Any, method: Any, values: dict[str, Any], keep: bool, jobs: int) -> Any:
    if method is None or isinstance(method, str):
        values = {**values, "n_jobs": jobs, **({"keep_learners": True} if keep else {})}
        return effect.estimate(method, **values)
    named = method.with_overrides(n_jobs=jobs, **({"keep_learners": True} if keep else {}))
    return effect.estimate(named, **values)


def _route(name: str, change: Callable[[Any], Any] | None = None) -> Fit:
    factory, estimand, method, settings = routes.STUDY_ROUTES[name]

    def fit(keep: bool, jobs: int) -> Any:
        study = factory()
        if change is not None:
            study = CausalStudy(change(study.data), design=study.design)
        return _estimate(study.identify(estimand), method, settings(), keep, jobs)

    return fit


def _tuned_study(change: Callable[[Any], Any] | None = None) -> CausalStudy:
    study = CausalStudy(
        lawq.sample(600, 11),
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], ["L2"]],
            continuous_treatment=["A1", "A2"],
        ),
    )
    return study if change is None else CausalStudy(change(study.data), design=study.design)


def _tuned(target: str, method: str | None, repeats: int = 1) -> Callable[..., Fit]:
    """A cap tuned by a counting boosted quantile regression, or by a linear program."""

    def build(change: Callable[[Any], Any] | None = None) -> Fit:
        def fit(keep: bool, jobs: int) -> Any:
            tuner: Any = (
                LinearQuantileRegression(("W",))
                if target == "population"
                else support.counting(GradientBoostingRegressor, "tuner")(
                    loss="quantile", alpha=0.5, n_estimators=20, random_state=0
                )
            )
            features = () if target == "population" else ("W",)
            cap = SupportBoundary(tuner, 0.5, features=features)
            regimen = DynamicRegimen(
                "t", (Shift(1.0, cap=cap, target=target), Shift(0.0, cap=None))
            )
            effect = _tuned_study(change).identify(
                RegimeMean({"t": regimen, "natural": Shift(0.0, cap=None)})
            )
            settings = routes._learners(
                outcome_learner=support.linear("outcome_learner"),
                density_bins=10,
                q_bounds=(0, 1),
                repeats=repeats,
            )
            return _estimate(effect, method, settings, keep, jobs)

        return fit

    return build


def _msm(keep: bool, jobs: int) -> Any:
    from .test_cross_fitted_longitudinal_msm import end_of_study_frame, fit_dose

    return fit_dose(end_of_study_frame(n=400), keep_learners=keep, n_jobs=jobs)


def _learned(keep: bool, jobs: int) -> Any:
    from .test_longitudinal_learned_regimen import fit, panel

    return fit(panel(400), keep_learners=keep, n_jobs=jobs)


def _jackknife(keep: bool, jobs: int) -> Any:
    from .test_cluster_jackknife import fit_longitudinal, longitudinal_learners, panel

    settings = longitudinal_learners(n_folds=5, cluster_variance="jackknife")
    return fit_longitudinal(panel(10), **settings, keep_learners=keep, n_jobs=jobs)


TUNED: dict[str, Callable[..., Fit]] = {
    "tuned_fold_average": _tuned("fold_average", None),
    "tuned_fold_average_sdr": _tuned("fold_average", "sdr"),
    "tuned_population_repeats": _tuned("population", None, repeats=2),
}

CASES: dict[str, Fit] = {
    **{f"long:{name}": _route(name) for name in routes.STUDY_ROUTES},
    **{f"long:{name}": build() for name, build in TUNED.items()},
    "msm": _msm,
    "learned_regimen": _learned,
    "jackknife": _jackknife,
}

#: Cases whose fixtures count their fits by role, so (b) applies.
COUNTED = sorted(name for name in CASES if name.startswith("long:"))
#: One case per path for the loky rows.
PARALLEL = sorted(
    {
        "long:ltmle_cross_fitted",
        "long:sdr_cross_fitted",
        "long:ipsi_two_deltas",
        "long:survival_pooled",
        "long:hazard_time_varying",
        "long:mtp_classifier",
        "long:tuned_fold_average",
        "learned_regimen",
    }
)

#: The cases that fit a learner under a ``not_kept`` frame, and its reasons.
NOT_KEPT: dict[str, set[str]] = {
    "long:ltmle_bootstrap": {"bootstrap replicate"},
    "learned_regimen": {"learned rule's inner cross-fit"},
    "jackknife": {"cluster jackknife refit"},
}

_FITTED: dict[tuple[str, bool, int], Any] = {}


def _fitted(name: str, keep: bool, jobs: int = 1) -> Any:
    key = (name, keep, jobs)
    if key not in _FITTED:
        _FITTED[key] = CASES[name](keep, jobs)
    return _FITTED[key]


def _stores(result: Any) -> list[FittedLearners | None]:
    return [repeat.fitted_learners for repeat in result.repeats]


# ------------------------------------------------------------------------- coverage


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_nuisance_keeps_every_fold(name: str) -> None:
    stores = _stores(_fitted(name, True))
    assert stores and all(store is not None for store in stores)
    for store in stores:
        assert store is not None
        point._check_every_fold(store)


#: A continuous node's treatment mechanism is kept as its density or its ratio classifier.
_NAMES = {"treatment": {"treatment", "density", "ratio"}}
#: The reported nuisances a case fits by no learner: SurvivalCTMLE's main-term logistic
#: treatment and censoring mechanisms, fitted by Newton's method.
_UNLEARNED = {"long:survival_ctmle": {"treatment", "censoring"}}


def _covers(store: FittedLearners, row: Any) -> bool:
    """Whether a kept key is the nuisance of one ``nuisance_models()`` row."""
    for key in store:
        if key.nuisance not in _NAMES.get(row.role, {row.role}) or key.scope is not None:
            continue
        if key.node not in (None, row.time):
            continue
        if any(
            getattr(row, field) is not None and getattr(key, field) != getattr(row, field)
            for field in ("regimen", "cause", "horizon")
        ):
            continue
        return True
    return False


@pytest.mark.parametrize("name", [*COUNTED, "msm", "learned_regimen"])
def test_the_store_covers_every_nuisance_the_result_reports(name: str) -> None:
    result = _fitted(name, True)
    report = result.diagnostics.nuisance_models()
    assert isinstance(report, LongitudinalNuisanceDiagnostics)
    store = result.fitted_learners
    assert store is not None
    missing = [
        (row.role, row.time, row.regimen, row.cause, row.horizon)
        for row in report.rows
        if row.role not in _UNLEARNED.get(name, set()) and not _covers(store, row)
    ]
    assert report.rows and not missing, missing


@pytest.mark.parametrize("name", COUNTED)
def test_the_kept_and_not_kept_fits_are_every_fit_each_role_made(name: str) -> None:
    """(b): per role, the kept and the not-kept filings are every fit the role made."""
    support.reset()
    with point._filings() as calls:
        result = CASES[name](True, 1)
    _FITTED[(name, True, 1)] = result
    counts = Counter(support.COUNTS)
    reasons = {reason for mode, reason, _ in calls if mode == "not_kept"}
    assert reasons == NOT_KEPT.get(name, set()), reasons
    kept: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    for mode, reason, model in calls:
        label = point._label(model)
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
                label = point._label(model)
                if not isinstance(model, ConstantFit) and label is not None:
                    stored[label] += 1
    assert stored == kept, (dict(stored), dict(kept))
    assert kept, "a counted case keeps a counted learner"
    for label in set(counts) | set(kept):
        if ":" in label or label.endswith("#ensemble"):
            continue
        realized = support.realized_fits(counts, label)
        assert realized == kept[label] + excluded[label], (label, realized, dict(kept))


@pytest.mark.xdist_group("keep-learners-loky")
@pytest.mark.parametrize("name", PARALLEL)
def test_the_store_is_the_same_at_one_and_two_jobs(name: str) -> None:
    one = [point._shape(store) for store in _stores(_fitted(name, True, 1))]
    two = [point._shape(store) for store in _stores(_fitted(name, True, 2))]
    assert one == two


# ---------------------------------------------------------------------- neutrality


@pytest.mark.parametrize("name", sorted(CASES))
def test_keeping_changes_no_reported_number(name: str) -> None:
    point._same_numbers(_fitted(name, True), _fitted(name, False))
    assert all(store is None for store in _stores(_fitted(name, False)))


@pytest.mark.xdist_group("keep-learners-loky")
@pytest.mark.parametrize("name", PARALLEL)
def test_keeping_changes_no_reported_number_at_two_jobs(name: str) -> None:
    point._same_numbers(_fitted(name, True, 2), _fitted(name, False, 2))


def test_keep_learners_false_written_out_is_the_default() -> None:
    factory, estimand, _, settings = routes.STUDY_ROUTES["sdr_cross_fitted"]
    effect = factory().identify(estimand)
    explicit = effect.estimate("sdr", keep_learners=False, **settings())
    omitted = effect.estimate("sdr", **settings())
    point._same_numbers(explicit, omitted)
    assert explicit.fitted_learners is None
    assert point._provenance(explicit) == point._provenance(omitted)


# --------------------------------------------------------------------- the learners


def _interior(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    inside = (values[rows] > values.min()) & (values[rows] < values.max())
    assert inside.sum() > 10
    return inside


def _check_stitched(
    fits: Any, folds: Any, predict: Callable[[Any, int], np.ndarray], stitched: np.ndarray
) -> None:
    """Fold ``k``'s learner predicts fold ``k``'s rows as stitched, and fold ``k + 1``'s does not."""
    for k in range(folds.n_folds):
        rows = np.flatnonzero(np.asarray(folds.assignment) == k)
        inside = _interior(stitched, rows)
        assert np.allclose(predict(fits[k], k)[inside], stitched[rows][inside], rtol=1e-12, atol=0)
        # Deliberate mutation: the next fold's learner does not predict fold k as stitched.
        other = predict(fits[(k + 1) % folds.n_folds], k)
        assert not np.allclose(other[inside], stitched[rows][inside], rtol=1e-6)


def test_fold_k_mechanism_predicts_fold_k_held_out_rows_as_stitched() -> None:
    result = _fitted("long:ltmle_cross_fitted", True)
    data, mechanism = result.data, result.repeats[0].mechanism
    for time in (1, 2):
        fits = result.fitted_learners[LearnerKey("treatment", node=time)]
        design = data.history_design(time)

        def treated(
            model: Any, k: int, design: np.ndarray = design, folds: Any = fits.folds
        ) -> np.ndarray:
            rows = np.flatnonzero(np.asarray(folds.assignment) == k)
            return np.asarray(model.predict_proba(design[rows])[:, 1])

        _check_stitched(fits, fits.folds, treated, mechanism.treatment_observed[time - 1][:, 1])


def test_a_pooled_censoring_learner_predicts_its_stacked_held_out_rows_as_stitched() -> None:
    """The tiled split: fold ``k`` of every node block is the draw's fold ``k``."""
    result = _fitted("long:survival_pooled", True)
    data, mechanism = result.data, result.repeats[0].mechanism
    fits = result.fitted_learners[LearnerKey("censoring")]
    nodes = tuple(range(1, data.n_times + 1))
    stacked = stacked_design(data, nodes).rows()
    for time in nodes:
        block = stacked[(time - 1) * data.n : time * data.n]

        def retained(model: Any, k: int, block: np.ndarray = block) -> np.ndarray:
            rows = np.flatnonzero(np.asarray(fits.folds.assignment) == k)
            return np.asarray(model.predict_proba(block[rows])[:, 1])

        stitched = np.asarray(mechanism.censoring_observed[time - 1], dtype=float)
        if np.ptp(stitched) > 0:
            _check_stitched(fits, fits.folds, retained, stitched)


def test_a_training_fold_mechanism_is_fold_k_own_mechanism() -> None:
    """The SDR scope ``"training-fold"``: fold ``k``'s learner is fold ``k``'s own mechanism."""
    result = _fitted("long:sdr_cross_fitted", True)
    data = result.data
    fits = result.fitted_learners[LearnerKey("treatment", node=2, scope="training-fold")]
    design = data.history_design(2)
    for k, own in enumerate(result.repeats[0].fold_mechanisms):
        expected = own.mechanism.treatment_observed[1][:, 1]
        at = np.isfinite(expected) & (expected > 0) & (expected < 1)
        predicted = fits[k].predict_proba(design)[:, 1]
        assert np.allclose(predicted[at], expected[at], rtol=1e-12, atol=0)
        other = fits[(k + 1) % len(fits)].predict_proba(design)[:, 1]
        assert not np.allclose(other[at], expected[at], rtol=1e-6)


#: One case per longitudinal fold loop, and its covariate.
ISOLATED: dict[str, Callable[[Callable[[Any], Any]], Fit]] = {
    **{
        f"long:{name}": (lambda change, name=name: _route(name, change))
        for name in (
            "ltmle_cross_fitted",
            "sdr_cross_fitted",
            "ipsi_two_deltas",
            "survival_pooled",
            "competing",
            "hazard_pooled",
            "hazard_time_varying",
            "sdr_mtp_density",
            "mtp_classifier",
        )
    },
    "long:tuned_fold_average": TUNED["tuned_fold_average"],
}


@pytest.mark.parametrize("name", sorted(ISOLATED))
def test_a_fold_learner_never_saw_its_held_out_rows(name: str) -> None:
    """Fold isolation: move the first baseline covariate on fold ``k``'s rows and refit.

    Every learner filed under a label that holds fold ``k`` out is bitwise unchanged, and every
    other one moves. A model filed under the wrong fold's label fails one of the two.
    """
    fold = 1
    store = ISOLATED[name](None)(True, 1).fitted_learners  # type: ignore[arg-type]
    assert store is not None
    assignment = np.asarray(next(iter(store.values())).folds.assignment)
    moved = assignment == fold

    def change(data: Any) -> Any:
        baseline = np.array(data.baseline, dtype=float, copy=True)
        baseline[moved, 0] += 0.37
        return dataclasses.replace(data, baseline=baseline)

    again = ISOLATED[name](change)(True, 1).fitted_learners
    assert again is not None and set(again) == set(store)
    checked = 0
    for key, fits in store.items():
        assert np.array_equal(again[key].folds.assignment, assignment), key
        for label, model in fits.items():
            same = cloudpickle.dumps(model) == cloudpickle.dumps(again[key][label])
            if key.regimen == "natural" and same:
                # The natural course's classifier tells apart two copies of each row, so it
                # learns nothing that the moved covariate could change.
                continue
            assert same is point._holds_out(label, fold), (key, label, same)
            checked += 1
    assert checked >= len(store)


def test_the_tuners_are_kept_on_every_row_and_per_fold() -> None:
    store = _fitted("long:tuned_fold_average", True).fitted_learners
    tuners = [key for key in store if key.nuisance == "tuner"]
    assert tuners
    for key in tuners:
        assert key.regimen and key.node is not None
        assert set(store[key]) == {"all", 0, 1, 2}


def test_each_draw_of_a_repeated_tuned_fit_keeps_its_own_learners() -> None:
    result = _fitted("long:tuned_population_repeats", True)
    stores = _stores(result)
    assert len(stores) == 2 and stores[0] is not stores[1]
    # The result's own store is the first draw's, as its ``fits`` are.
    assert result.fitted_learners is stores[0]
    for store, repeat in zip(stores, result.repeats, strict=True):
        assert store is not None
        assert all(
            np.array_equal(fits.folds.assignment, repeat.folds.assignment)
            for fits in store.values()
        )


def test_a_g_formula_keeps_its_models_beside_the_mechanism() -> None:
    store = _fitted("long:parametric_gformula", True).fitted_learners
    scoped = {key.nuisance for key in store if key.scope == "g-formula"}
    assert {"covariate", "outcome"} <= scoped
    assert LearnerKey("treatment", node=1) in store


def test_a_hazard_backward_pass_keeps_its_continuations() -> None:
    store = _fitted("long:hazard_time_varying", True).fitted_learners
    continuations = [key for key in store if key.nuisance == "continuation"]
    assert {key.regimen for key in continuations} == {"a1", "a0"}
    assert all(set(store[key]) == {0, 1, 2} for key in continuations)


# ------------------------------------------------------------------ constant targets


def _one_event(data: Any) -> Any:
    """Keep the first observed event and set every other observed outcome to 0.

    An outer fold that holds that unit out trains each regression on zeros, and a regimen the
    unit does not follow sees zeros in every fold: both take the constant shortcut.
    """
    y = np.array(data.outcome, dtype=float, copy=True)
    observed = np.isfinite(y)
    first = int(np.flatnonzero(observed & (y == 1.0))[0])
    out = np.where(observed, 0.0, y)
    out[first] = 1.0
    return dataclasses.replace(data, outcome=out)


def _constant_labels(store: FittedLearners) -> dict[LearnerKey, set[Any]]:
    return {
        key: {label for label, model in fits.items() if isinstance(model, ConstantFit)}
        for key, fits in store.items()
    }


def test_a_fold_whose_regression_target_is_constant_keeps_a_constant_fit() -> None:
    """S1's witness: a constant fold, and a constant node, keep a ``ConstantFit`` per label."""
    fit = _route("ltmle_cross_fitted", _one_event)
    store = fit(True, 1).fitted_learners
    assert store is not None
    labels = set(range(next(iter(store.values())).folds.n_folds))
    assert all(set(fits) == labels for fits in store.values())
    constant = _constant_labels(store)
    regressions = [key for key in store if key.nuisance in ("outcome", "pseudo_outcome")]
    # One fold of a regimen the unit follows, and every fold of one it does not.
    partial = [key for key in regressions if 0 < len(constant[key]) < len(labels)]
    whole = [key for key in regressions if constant[key] == labels]
    assert partial and whole
    for key in regressions:
        for label in constant[key]:
            assert store[key][label].value == 0.0
    # The control: without the filing, the constant fold's label and the constant node's
    # key are gone.
    from cleverly.longitudinal import sequential

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sequential, "file_constant", lambda model, folds: None)
        bare = fit(True, 1).fitted_learners
    assert bare is not None
    for key in partial:
        assert set(bare[key]) == labels - constant[key]
    assert not any(key in bare for key in whole)


def test_a_constant_continuation_keeps_a_constant_fit() -> None:
    """A backward-pass continuation whose fractions are all zero keeps a ``ConstantFit``."""
    from cleverly.longitudinal import hazard_backward

    fit = _route("hazard_time_varying")
    original = hazard_backward.fit_continuation

    def zero_pseudo(data: Any, node: Any, pseudo: Any, *args: Any, **kwargs: Any) -> Any:
        return original(data, node, np.zeros_like(pseudo), *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hazard_backward, "fit_continuation", zero_pseudo)
        store = fit(True, 1).fitted_learners
        assert store is not None
        continuations = [key for key in store if key.nuisance == "continuation"]
        assert continuations
        for key in continuations:
            assert set(store[key]) == {0, 1, 2}
            assert all(isinstance(model, ConstantFit) for model in store[key].values())
        # The control: without the filing the continuations keep nothing.
        patch.setattr(hazard_backward, "file_constant", lambda model, folds: None)
        bare = fit(True, 1).fitted_learners
    assert bare is not None
    assert not any(key.nuisance == "continuation" for key in bare)


def test_a_one_class_categorical_g_formula_model_keeps_its_class() -> None:
    """A g-formula model of a categorical response with one class present keeps that class."""
    from cleverly.estimators._nuisance import ConstantClassFit

    # The package exports a ``gformula`` function, so the module is imported by its path.
    gformula = importlib.import_module("cleverly.longitudinal.gformula")

    n = 12
    owner = point._Owner()

    def fit_one_class() -> FittedLearners:
        with (
            _keeping.keeping(owner, True) as store,
            _keeping.draw(Folds.single(n), owner),
            _keeping.in_sample(),
        ):
            gformula._fit_response(
                key="covariate:2:L2",
                label="L2",
                role="covariate_learner",
                response="multi",
                template=None,
                x=np.arange(2.0 * n).reshape(n, 2),
                y=np.full(n, 2.0),
                weights=np.ones(n),
                rows=np.ones(n, dtype=bool),
                n_classes=3,
                task="classification",
            )
        assert store is not None
        learners = store.draws[0].learners
        assert learners is not None
        return learners

    store = fit_one_class()
    key = LearnerKey("covariate", node=2, component="L2", scope="g-formula")
    model = store[key][0]
    assert isinstance(model, ConstantClassFit)
    assert model.predict_proba(np.zeros((3, 2))).tolist() == [[0.0, 0.0, 1.0]] * 3
    assert model.predict(np.zeros((2, 2))).tolist() == [2, 2]
    # The control: without the filing the model has no key.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gformula, "file_fit", lambda model: None)
        assert key not in fit_one_class()


# -------------------------------------------------------------------------- nesting


def test_refits_and_replicates_open_no_store() -> None:
    before = _keeping.stores_opened
    result = CASES["long:ltmle_bootstrap"](True, 1)
    assert _keeping.stores_opened == before + 1
    result.estimator.refit(result.data, random_state=3)
    assert _keeping.stores_opened == before + 1
    before = _keeping.stores_opened
    _jackknife(True, 1)
    assert _keeping.stores_opened == before + 1


def test_a_jackknife_without_not_kept_would_draw_inside_the_store() -> None:
    """The control: the refit frame is what keeps a jackknife refit out of the store."""
    from cleverly.longitudinal import estimator

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(estimator, "not_kept", lambda reason: contextlib.nullcontext())
        # The refit then raises KeepingError, which the jackknife re-raises: a defect is
        # never a failed refit.
        with pytest.raises(KeepingError):
            _jackknife(True, 1)


@pytest.mark.parametrize(
    ("module", "frame", "case"),
    [
        ("cleverly.longitudinal.sequential", "kept_as", "long:ltmle_cross_fitted"),
        ("cleverly.longitudinal.sequential", "held_out", "long:ltmle_cross_fitted"),
        ("cleverly.longitudinal.sdr", "kept_as", "long:sdr_cross_fitted"),
        ("cleverly.longitudinal.sdr", "held_out", "long:sdr_cross_fitted"),
        ("cleverly.longitudinal.ipsi", "held_out", "long:ipsi_two_deltas"),
        ("cleverly.longitudinal.hazard", "kept_as", "long:hazard_node"),
        ("cleverly.longitudinal.hazard_backward", "held_out", "long:hazard_time_varying"),
        ("cleverly.longitudinal.regimen", "held_out", "long:tuned_fold_average"),
        ("cleverly.longitudinal.gformula", "kept_as", "long:parametric_gformula"),
    ],
)
def test_a_site_without_its_frame_fails_the_fit(module: str, frame: str, case: str) -> None:
    """Deliberate mutations: an unkeyed site, an unscoped twin and unlabelled fold loops."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys.modules[module], frame, lambda *a, **k: contextlib.nullcontext())
        with pytest.raises(KeepingError):
            CASES[case](True, 1)


def test_a_stacked_single_fold_takes_the_outer_label() -> None:
    """One fold of any rows adds no label; a split that is not the draw's raises."""
    owner = point._Owner()
    outer = Folds(np.array([0, 1, 0, 1]), 2)
    with _keeping.keeping(owner, True), _keeping.draw(outer, owner):
        with (
            _keeping.kept_as(nuisance="hazard", role="r"),
            _keeping.held_out(1, outer),
            _keeping.held_out(0, Folds.single(12)),
        ):
            assert _keeping._FRAME.get().label == (1,)  # type: ignore[union-attr]
        with (
            _keeping.kept_as(nuisance="hazard", role="r"),
            _keeping.held_out(0, outer),
            _keeping.held_out(0, Folds.single(7)),
        ):
            assert _keeping._FRAME.get().label == (0,)  # type: ignore[union-attr]
        with (
            pytest.raises(KeepingError),
            _keeping.held_out(0, Folds(np.array([0, 1, 1, 0, 0, 1]), 2)),
        ):
            pass
