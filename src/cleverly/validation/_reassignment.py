r"""The reassignment law of the ``reassignment`` refutation (roadmap X130, Part A3).

The law keeps every fitted row once, in its order, with its covariates and its observed outcome.
It draws a new binary treatment for each row from a cross-fitted propensity model of the real
treatment, chosen by out-of-fold log loss over a fixed library and the fit's own propensity
learner. The other arm's outcome is imputed by a one-parameter shift: a constant reference
effect for a continuous outcome, and a constant-ratio thinning or flip for a binary one. Each
row's two expected potential outcomes ``m_{a i}`` are therefore known, and the truth of every
shipped target is an exact finite sum over the rows (X130 plan A3, sections 2.1 and 2.2).

The pipeline's error on this law is the finite-population remainder

.. math::

    \hat\psi - \psi_n = \frac1n \sum_i (D^*_i - E[D^*_i \mid S]) + \frac1n \sum_i b_i,

with ``b_i = (e_i - g_i)\{(m_{1i} - Q_{1i})/g_i + (m_{0i} - Q_{0i})/(1 - g_i)\}`` for the ATE
(plan section 2.3). :meth:`FrozenReassignment.remainder` computes ``b`` and the centred effect
term ``t`` of each shipped target, and from them the withheld variance

.. math:: U_n = \frac{1}{n^2} \sum_i (t_i + b_i - \bar b)^2,

the variance between samples that draws conditional on one sample do not show, and the coverage
jitter ``J_n = max(0, Delta_n + 2 Cov_n(t, b)/n)``.

``U_n`` is a first-order, conservative plug-in, not an exact variance. It is evaluated at the
refits' averaged nuisances. For the levels and the ATE the expected squared estimating
equation is exactly ``V_c + U_n``. For the ATT and ATC the estimating equation at
``psi_n + mean(b)`` centres each row at ``t_i + b_i - e_i mean(b) / mean(e)`` rather than at
``t_i + b_i - mean(b)``, so the two differ by a term in ``mean(b)``; with a constant effect the
difference is of order ``mean(b)^2``. A ratio's terms are the delta-method combination of its
levels', so its ``U_n`` is first order as well.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal

import numpy as np

from .._refusal import Refusal, RefusalReason
from ..exceptions import CapabilityError
from ._point_generated import PLASMODE_G_BOUNDS, PointTarget

__all__ = [
    "DEFAULT_FOLDS",
    "SCOPE_SENTENCE",
    "SHIPPED_TARGETS",
    "FrozenReassignment",
    "PropensitySelection",
    "ReassignmentLaw",
    "RemainderTerms",
    "default_library",
    "reassignment_refusal",
    "reassignment_target",
]

#: Folds of the cross-fitted propensity and of the reference AIPW (plan 2.1).
DEFAULT_FOLDS: Final = 10

#: The name the fit's own propensity learner takes in the selection table.
YOURS: Final = "yours"

#: The name of a single learner passed as ``propensity=``.
GIVEN: Final = "propensity"

#: The log loss clips a predicted probability to this distance from 0 and 1.
_LOSS_CLIP: Final = 1e-6

#: A default member whose dense expansion would pass this many bytes is skipped, unless four
#: copies of the design are larger. The bound keeps the selection's peak inside the
#: memory budget of eight designs.
EXPANSION_FLOOR_BYTES: Final = 2**30

#: The multiple of the design's bytes that an expansion may reach when it passes the floor.
_EXPANSION_DESIGN_MULTIPLE: Final = 4

#: The peak memory of a member's fit per byte of its expanded training fold: the spline member's
#: ``LogisticRegressionCV`` slices the expanded matrix for its own folds and expands the test
#: fold; the pairwise member holds the scaled and the expanded copy.
_EXPANSION_PEAK: Final[dict[str, float]] = {"pairwise": 1.5, "spline": 2.0}

#: Columns per encoded column of the default spline member (five knots, cubic).
_SPLINE_COLUMNS: Final = 7

#: The targets whose remainder and withheld variance are derived (plan 2.3): the parameter
#: key's estimand and the kind of :class:`PointTarget` it takes.
SHIPPED_TARGETS: Final[dict[str, str]] = {
    "ate": "difference",
    "att": "difference",
    "atc": "difference",
    "ey": "level",
    "ey1": "level",
    "ey0": "level",
    "rr": "rr",
    "or": "or",
}

#: What the readings cannot show (plan section 2.6).
SCOPE_SENTENCE: Final = (
    "The readings describe your pipeline on your own rows with a new treatment drawn from a "
    "propensity model fitted to your treatment, and with each row's other potential outcome "
    "imputed by a reference effect, so the truth is known exactly. Your covariates and outcomes "
    "are real; the treatment assignment and the imputed outcomes are not. Your outcome model's "
    "error can show in the bias reading only through structure in the generated propensity "
    "that your propensity model misses: where your propensity model recovers it (see "
    '"propensity recovery"), the bias reading is silent about your outcome model, and the '
    "outcome-only line is the one to read. How much the reading can see depends on whether the "
    "candidate propensity models can represent your real propensity, which neither you nor the "
    "tool can check: where none can, the generated propensity is smoother than the real one and "
    "a misspecified pipeline reads less biased here than on the real law. The generated law has "
    "no unmeasured confounding; its effect heterogeneity is the reference effect's, and for a "
    "binary outcome it follows the propensity; the two potential outcomes share one noise term, "
    "so arm-specific noise is not kept. The intervals include the variation that comes from "
    "this sample's own outcomes, so a misspecification smaller than about one standard "
    "deviation of your estimate is usually not shown confidently, which is typical of binary "
    "outcomes at moderate sample sizes. A reading whose interval lies wholly outside its band "
    "is reported as a confident fail and is strong evidence of a problem on a law like your "
    "data. The check never reports a pass: a reading inside or near its band says nothing about "
    "whether your learners are adequate, and the size of a reading does not bound your "
    "pipeline's error on the real law."
)


def _spline_keywords() -> dict[str, Any]:
    """Pin ``LogisticRegressionCV``'s defaults where scikit-learn warns that they will change.

    From scikit-learn 1.8 the defaults of ``l1_ratios``, ``scoring`` and
    ``use_legacy_attributes`` are a ``"warn"`` sentinel. Each is passed its pre-1.8 meaning
    (an L2 penalty scored by accuracy, as the pilot ran) only where the sentinel exists.
    """
    import inspect

    from sklearn.linear_model import LogisticRegressionCV

    old = {"l1_ratios": (0.0,), "scoring": None, "use_legacy_attributes": False}
    parameters = inspect.signature(LogisticRegressionCV).parameters
    return {
        name: value
        for name, value in old.items()
        if name in parameters and parameters[name].default == "warn"
    }


def _expanded_columns(name: str, k: int) -> int:
    """The dense columns the default member ``name`` builds from ``k`` encoded columns."""
    if name == "pairwise":
        return k + k * (k - 1) // 2
    return _SPLINE_COLUMNS * k


def _expansion_text(columns: int, kind: str, rows: int) -> str:
    return f"skipped: {columns:,} {kind} columns for {rows:,} training rows"


def skipped_members(n: int, k: int, folds: int) -> dict[str, str]:
    """The default expanding members past the selection's memory budget, each with its reason.

    Parameters
    ----------
    n : int
        The fit's rows.
    k : int
        The encoded mechanism columns.
    folds : int
        The selection's folds.

    Returns
    -------
    dict
        ``{name: reason}`` for each of ``"pairwise"`` and ``"spline"`` whose dense expansion
        of one training fold, times its peak factor, passes ``max(4 x design bytes, 1 GiB)``.
    """
    rows = n - n // max(int(folds), 1)
    bound = max(_EXPANSION_DESIGN_MULTIPLE * n * k * 8, EXPANSION_FLOOR_BYTES)
    kinds = {"pairwise": "interaction", "spline": "spline"}
    skipped: dict[str, str] = {}
    for name, peak in _EXPANSION_PEAK.items():
        columns = _expanded_columns(name, k)
        if rows * columns * 8 * peak > bound:
            skipped[name] = _expansion_text(columns, kinds[name], rows)
    return skipped


def _user_expansion_note(name: str, learner: Any, n: int, k: int, folds: int) -> str | None:
    """A note when a user member's recognized expansion step passes the memory bound."""
    from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

    steps = [step for _, step in getattr(learner, "steps", ())]
    width = k
    for step in steps:
        if isinstance(step, PolynomialFeatures):
            from math import comb

            degree = int(step.degree) if isinstance(step.degree, int) else int(step.degree[1])
            if step.interaction_only:
                width = sum(comb(width, d) for d in range(1, degree + 1))
            else:
                width = comb(width + degree, degree) - 1
            width += int(bool(step.include_bias))
        elif isinstance(step, SplineTransformer):
            width *= int(step.n_knots) + int(step.degree) - 1 - (0 if step.include_bias else 1)
    if width == k:
        return None
    rows = n - n // max(int(folds), 1)
    bound = max(_EXPANSION_DESIGN_MULTIPLE * n * k * 8, EXPANSION_FLOOR_BYTES)
    if rows * width * 8 <= bound:
        return None
    return (
        f"The reassignment candidate {name!r} expands {k:,} columns into {width:,} for "
        f"{rows:,} training rows, about {rows * width * 8 / 2**30:,.1f} GiB per fold; only the "
        "default library drops members this large."
    )


def default_library(seed: int) -> tuple[tuple[str, Any], ...]:
    """The default propensity library, without the fit's own learner.

    Parameters
    ----------
    seed : int
        The seed of the gradient-boosting member.

    Returns
    -------
    tuple of tuple
        ``(name, learner)`` pairs: main-terms logistic, pairwise-interaction logistic on
        standardized columns (``C = 100``), additive cubic splines with five knots into
        ``LogisticRegressionCV``, and gradient boosting with early stopping.
        :meth:`ReassignmentLaw.fit` drops the pairwise and spline members when their
        expansion would pass the selection's memory budget, the larger of four designs and
        1 GiB (:func:`skipped_members`).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

    from ..learners._sklearn_logistic import logistic_regression

    return (
        ("main", LogisticRegression(max_iter=2000)),
        (
            "pairwise",
            make_pipeline(
                StandardScaler(),
                PolynomialFeatures(2, interaction_only=True, include_bias=False),
                logistic_regression(C=100.0, max_iter=5000),
            ),
        ),
        (
            "spline",
            make_pipeline(
                SplineTransformer(n_knots=5, degree=3),
                LogisticRegressionCV(max_iter=2000, **_spline_keywords()),
            ),
        ),
        ("hgb", HistGradientBoostingClassifier(early_stopping=True, random_state=seed)),
    )


@dataclass(frozen=True)
class PropensitySelection:
    """How the generated propensity was chosen.

    Parameters
    ----------
    names : tuple of str
        The candidates, the fit's own propensity learner last as ``"yours"``. A fit that
        declares a known mechanism holds the one name ``"known mechanism"``.
    log_loss : tuple of float
        Each candidate's out-of-fold log loss on the real treatment.
    paired_se : tuple of float
        The standard error of each candidate's log-loss difference from the chosen one: the
        standard deviation of the per-row loss differences over ``sqrt(n)``.
    chosen : str
        The candidate whose out-of-fold predictions are the generated propensity.
    yours_tied : bool
        Whether ``"yours"`` was chosen or lies within one paired standard error of the chosen
        loss, so the bias reading cannot see the outcome model. Always true for a known
        mechanism, which the refits use as their propensity.
    clipped_share : float
        The share of rows whose generated propensity sits at the clip.
    skipped : tuple of tuple
        ``(name, reason)`` of each default member left out because its dense expansion would
        pass the selection's memory budget; empty when every candidate ran.
    """

    names: tuple[str, ...]
    log_loss: tuple[float, ...]
    paired_se: tuple[float, ...]
    chosen: str
    yours_tied: bool
    clipped_share: float
    skipped: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class RemainderTerms:
    """The finite-population terms of one target on the reassignment law (plan 2.3).

    Parameters
    ----------
    truth : float
        ``psi_n`` on the reading scale (log for a ratio).
    effect : numpy.ndarray
        The centred effect term ``t_i`` of each row, whose mean is zero.
    remainder : numpy.ndarray
        The remainder term ``b_i`` of each row at the given nuisances.

    Attributes
    ----------
    withheld_variance : float
    effect_spread : float
    remainder_spread : float
    jitter_variance : float
    """

    truth: float
    effect: np.ndarray
    remainder: np.ndarray

    @property
    def withheld_variance(self) -> float:
        """``U_n = (1/n^2) sum (t_i + b_i - mean b)^2``, a first-order plug-in (module notes)."""
        n = self.effect.size
        centred = self.remainder - self.remainder.mean()
        return float(np.sum((self.effect + centred) ** 2) / n**2)

    @property
    def effect_spread(self) -> float:
        """``Delta_n = (1/n^2) sum t_i^2``."""
        return float(np.sum(self.effect**2) / self.effect.size**2)

    @property
    def remainder_spread(self) -> float:
        """The ``b``-spread part of ``U_n``, ``(1/n^2) sum (b_i - mean b)^2``."""
        centred = self.remainder - self.remainder.mean()
        return float(np.sum(centred**2) / self.effect.size**2)

    @property
    def jitter_variance(self) -> float:
        """``J_n = max(0, Delta_n + 2 Cov_n(t, b)/n)``, the coverage jitter (plan 2.3, item 4)."""
        n = self.effect.size
        centred = self.remainder - self.remainder.mean()
        return max(0.0, self.effect_spread + 2.0 * float(np.sum(self.effect * centred)) / n**2)


@dataclass(frozen=True)
class ReassignmentLaw:
    """How the ``reassignment`` test builds its law from a fit.

    Parameters
    ----------
    propensity : estimator or None
        ``None`` selects the generated propensity by out-of-fold log loss over ``library``
        and the fit's own propensity learner. A classifier is cross-fitted alone; the fit's
        own learner is still cross-fitted and scored, so the blind note can apply.
    library : tuple of tuple or None
        ``(name, classifier)`` pairs to select from. ``None`` is :func:`default_library`,
        less any member :func:`skipped_members` names for the fit's size; the selection
        lists the skipped ones. A library you pass runs as given. The fit's own learner joins
        as ``"yours"``.
    folds : int
        Stratified folds of the cross-fitted propensity and of the reference AIPW.
    effect : {"constant", "cate"} or 0.0
        The imputed effect. ``"constant"`` shifts by the reference effect, ``"cate"`` by the
        reference learner's cross-fitted effect of each row recentred on it (continuous
        outcomes only), and ``0.0`` imputes the null. Any other value is refused.
    reference_learner : estimator or None
        The per-arm outcome learner of the reference AIPW. ``None`` is gradient boosting per
        arm. It never sees the pipeline under test.
    """

    propensity: Any = None
    library: tuple[tuple[str, Any], ...] | None = None
    folds: int = DEFAULT_FOLDS
    effect: Literal["constant", "cate"] | float = "constant"
    reference_learner: Any = None

    def members(self, seed: int) -> tuple[tuple[str, Any], ...]:
        """The candidates other than the fit's own learner.

        Parameters
        ----------
        seed : int
            The law's seed.

        Returns
        -------
        tuple of tuple
            ``(name, learner)`` pairs.
        """
        if self.propensity is not None:
            return ((GIVEN, self.propensity),)
        return default_library(seed) if self.library is None else tuple(self.library)

    def skipped(self, n: int, k: int) -> dict[str, str]:
        """The default members this law leaves out at ``n`` rows and ``k`` encoded columns.

        Parameters
        ----------
        n : int
            The fit's rows.
        k : int
            The encoded mechanism columns.

        Returns
        -------
        dict
            ``{name: reason}``; empty for a library or propensity you passed.
        """
        if self.propensity is not None or self.library is not None:
            return {}
        return skipped_members(n, k, int(self.folds))

    def candidates(self, seed: int, n: int, k: int) -> tuple[tuple[str, Any], ...]:
        """The members the selection fits: :meth:`members` less :meth:`skipped`.

        Parameters
        ----------
        seed : int
            The law's seed.
        n : int
            The fit's rows.
        k : int
            The encoded mechanism columns.

        Returns
        -------
        tuple of tuple
            ``(name, learner)`` pairs.
        """
        skipped = self.skipped(n, k)
        return tuple(member for member in self.members(seed) if member[0] not in skipped)

    def preparation_notes(self, result: Any) -> tuple[str, ...]:
        """Notes on candidates whose expansion would be large on ``result``.

        Parameters
        ----------
        result : TMLEResult
            The fit.

        Returns
        -------
        tuple of str
            One note per default member :meth:`skipped` drops, and one per member of a
            library you passed whose ``PolynomialFeatures`` or ``SplineTransformer`` step
            passes the same bound.
        """
        if getattr(result.data, "known_treatment", None) is not None:
            return ()
        n, k = _mechanism_shape(result.data)
        notes = [
            f"The reassignment selection drops its default {name!r} member ({reason})."
            for name, reason in self.skipped(n, k).items()
        ]
        if self.library is not None or self.propensity is not None:
            for name, learner in self.members(0):
                note = _user_expansion_note(name, learner, n, k, int(self.folds))
                if note is not None:
                    notes.append(note)
        return tuple(notes)

    def preparation_fits(self, result: Any) -> int:
        """The learner fits :meth:`fit` makes on ``result``: selection and reference.

        Parameters
        ----------
        result : TMLEResult
            The fit.

        Returns
        -------
        int
            ``K`` per candidate and ``2 K`` for the reference.
        """
        known = getattr(result.data, "known_treatment", None) is not None
        candidates = 0 if known else len(self.candidates(0, *_mechanism_shape(result.data))) + 1
        return int(self.folds) * (candidates + 2)

    def fit(self, result: Any, *, seed: int = 0) -> FrozenReassignment:
        """Freeze the law on a fit.

        Parameters
        ----------
        result : TMLEResult
            A point fit with a binary arm, admitted by :func:`reassignment_refusal`.
        seed : int
            The seed of the folds and of the seeded learners.

        Returns
        -------
        FrozenReassignment
            The frozen law.

        Raises
        ------
        CapabilityError
            If a binary outcome's reference arm mean is 0 or 1.
        """
        data = result.data
        codes = tuple(float(code) for code in data.arm_codes)
        treated = np.asarray(data.treatment, dtype=float) == codes[1]
        arm = treated.astype(int)
        outcome = np.asarray(data.outcome, dtype=float)
        binary = str(data.family) == "binomial"
        bounds = _g_bounds(result)
        known = data.known_treatment
        if known is not None:
            column = np.asarray(known.values, dtype=float)[:, 1]
            e = np.asarray(column, dtype=float)
            selection = PropensitySelection(
                names=("known mechanism",),
                log_loss=(_log_loss(arm, e).mean(),),
                paired_se=(0.0,),
                chosen="known mechanism",
                yours_tied=True,
                clipped_share=0.0,
            )
        else:
            x = np.asarray(data.mechanism_covariates, dtype=float)
            n, k = _mechanism_shape(data)
            e, selection = select_propensity(
                x,
                arm,
                self.candidates(seed, n, k),
                _yours(result, seed),
                folds=int(self.folds),
                seed=seed,
                bounds=bounds,
            )
            skipped = self.skipped(n, k)
            if skipped:
                selection = replace(selection, skipped=tuple(skipped.items()))
        p0, p1, per_row, note = reference_means(
            np.asarray(data.covariates, dtype=float),
            arm,
            outcome,
            e,
            learner=self.reference_learner,
            folds=int(self.folds),
            seed=seed,
            binary=binary,
        )
        if binary and not (0.0 < p0 < 1.0 and 0.0 < p1 < 1.0):
            bad, value = (0, p0) if not 0.0 < p0 < 1.0 else (1, p1)
            raise CapabilityError(
                "the binary imputation needs both reference arm means strictly between 0 and "
                f"1; in the declared sample, arm {data.treatment_levels[bad]!r}'s mean is "
                f"{value:g}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        effect = self.effect
        tau: np.ndarray | None = None
        if effect == "cate":
            spread = per_row[:, 1] - per_row[:, 0]
            tau = spread + ((p1 - p0) - float(spread.mean()))
        bounds_q = _q_bounds(result)
        means = unit_means(arm, outcome, p0, p1, binary=binary, tau=tau, q_bounds=bounds_q)
        if not isinstance(effect, str):
            means = np.column_stack([means[:, 0], means[:, 0]])
        return FrozenReassignment(
            propensity=e,
            selection=selection,
            reference_effect=(p0, p1) if binary else p1 - p0,
            unit_means=means,
            data=data,
            arm_codes=codes,
            observed_arm=arm,
            binary=binary,
            null=not isinstance(effect, str),
            reference_note=note,
            g_bounds=bounds,
            q_bounds=bounds_q,
        )


def _mechanism_shape(data: Any) -> tuple[int, int]:
    """The rows and encoded columns of the mechanism covariates the selection expands."""
    shape = np.shape(data.mechanism_covariates)
    return int(shape[0]), int(shape[1]) if len(shape) > 1 else 1


def _g_bounds(result: Any) -> tuple[float, float]:
    recorded = getattr(getattr(result, "config", None), "g_bounds", None)
    if isinstance(recorded, tuple) and len(recorded) == 2:
        return (float(recorded[0]), float(recorded[1]))
    return PLASMODE_G_BOUNDS


def _q_bounds(result: Any) -> tuple[float, float] | None:
    if str(result.data.family) == "binomial":
        return None
    bounds = getattr(result.estimator, "q_bounds", None)
    if bounds is None:
        return None
    return (float(bounds[0]), float(bounds[1]))


def _yours(result: Any, seed: int) -> Any:
    """The fit's own propensity learner, resolved as the estimator resolves it."""
    from ..learners.super_learner import resolve_learner

    estimator = result.estimator
    return resolve_learner(
        getattr(estimator, "treatment_learner", None),
        task="classification",
        n_folds=int(getattr(estimator, "learner_folds", 5)),
        random_state=seed,
    )


def _log_loss(arm: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), _LOSS_CLIP, 1.0 - _LOSS_CLIP)
    return np.asarray(-(arm * np.log(q) + (1 - arm) * np.log(1.0 - q)), dtype=float)


def _stratified_folds(arm: np.ndarray, folds: int, seed: int) -> list[tuple[Any, Any]]:
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed % (2**31 - 1))
    return list(splitter.split(np.zeros((arm.size, 1)), arm))


def out_of_fold(
    learner: Any, x: np.ndarray, y: np.ndarray, splits: Sequence[tuple[Any, Any]], task: str
) -> np.ndarray:
    """Out-of-fold predictions of ``learner``: the probability of 1 or the mean.

    Parameters
    ----------
    learner : estimator
        A template, cloned per fold.
    x : numpy.ndarray
        Features.
    y : numpy.ndarray
        Target.
    splits : sequence of tuple
        ``(train, test)`` index pairs.
    task : {"classification", "regression"}
        The task.

    Returns
    -------
    numpy.ndarray
        One prediction per row.
    """
    from ..learners._fitting import as_target, fit_learner, predict_mean

    out = np.empty(y.size, dtype=float)
    for train, test in splits:
        labels = y[train]
        if task == "classification" and np.unique(labels).size == 1:
            out[test] = float(labels[0])
            continue
        model = fit_learner(learner, x[train], as_target(labels, task))  # type: ignore[arg-type]
        out[test] = predict_mean(model, x[test], task)  # type: ignore[arg-type]
    return out


def select_propensity(
    x: np.ndarray,
    arm: np.ndarray,
    members: Sequence[tuple[str, Any]],
    yours: Any,
    *,
    folds: int,
    seed: int,
    bounds: tuple[float, float],
) -> tuple[np.ndarray, PropensitySelection]:
    """Cross-fit every candidate and keep the one with the smallest out-of-fold log loss.

    Parameters
    ----------
    x : numpy.ndarray
        The mechanism covariates.
    arm : numpy.ndarray
        ``1`` on the treated arm, ``0`` elsewhere.
    members : sequence of tuple
        ``(name, classifier)`` pairs other than the fit's own learner.
    yours : estimator
        The fit's own propensity learner, scored as ``"yours"``.
    folds : int
        Stratified folds, shared by every candidate.
    seed : int
        Seed of the folds.
    bounds : tuple of float
        The clip of the chosen predictions.

    Returns
    -------
    tuple
        The clipped generated propensity ``e`` and the selection table. A single member
        passed as ``propensity=`` is always the chosen one.
    """
    splits = _stratified_folds(arm, folds, seed)
    candidates = [*members, (YOURS, yours)]
    losses: dict[str, np.ndarray] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, learner in candidates:
        predictions[name] = out_of_fold(learner, x, arm, splits, "classification")
        losses[name] = _log_loss(arm, predictions[name])
    names = [name for name, _ in candidates]
    if len(members) == 1 and members[0][0] == GIVEN:
        chosen = GIVEN
    else:
        chosen = min(names, key=lambda name: float(losses[name].mean()))
    n = arm.size
    paired = {
        name: float(np.std(losses[name] - losses[chosen], ddof=1) / np.sqrt(n)) for name in names
    }
    gap = float(losses[YOURS].mean() - losses[chosen].mean())
    tied = bool(chosen == YOURS or gap <= paired[YOURS])
    e = np.clip(predictions[chosen], bounds[0], bounds[1])
    selection = PropensitySelection(
        names=tuple(names),
        log_loss=tuple(float(losses[name].mean()) for name in names),
        paired_se=tuple(paired[name] for name in names),
        chosen=chosen,
        yours_tied=tied,
        clipped_share=float(np.mean((e <= bounds[0]) | (e >= bounds[1]))),
    )
    return e, selection


def _reference_learner(learner: Any, binary: bool, seed: int) -> Any:
    if learner is not None:
        return learner
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    if binary:
        return HistGradientBoostingClassifier(random_state=seed % (2**31 - 1))
    return HistGradientBoostingRegressor(random_state=seed % (2**31 - 1))


def reference_means(
    x: np.ndarray,
    arm: np.ndarray,
    outcome: np.ndarray,
    e: np.ndarray,
    *,
    learner: Any,
    folds: int,
    seed: int,
    binary: bool,
) -> tuple[float, float, np.ndarray, str]:
    """The cross-fitted AIPW of both arm means with a per-arm learner (plan 2.1, item 3).

    Parameters
    ----------
    x : numpy.ndarray
        The outcome covariates.
    arm : numpy.ndarray
        ``1`` on the treated arm.
    outcome : numpy.ndarray
        The observed outcome.
    e : numpy.ndarray
        The generated propensity, which weights the residuals.
    learner : estimator or None
        The per-arm learner; ``None`` is gradient boosting.
    folds : int
        Stratified folds.
    seed : int
        The law's seed; the folds use ``seed + 1``.
    binary : bool
        Whether the outcome is binary.

    Returns
    -------
    tuple
        ``P0_hat``, ``P1_hat``, the ``(n, 2)`` cross-fitted arm predictions, and ``"aipw"``
        or ``"plug-in fallback"`` when a binary AIPW mean left ``(0, 1)`` and that arm's
        plug-in mean replaced it.
    """
    from ..learners._fitting import as_target, fit_learner, predict_mean

    task = "classification" if binary else "regression"
    template = _reference_learner(learner, binary, seed)
    per_row = np.empty((arm.size, 2), dtype=float)
    for train, test in _stratified_folds(arm, folds, seed + 1):
        for level in (0, 1):
            rows = train[arm[train] == level]
            labels = outcome[rows]
            if binary and np.unique(labels).size == 1:
                per_row[test, level] = float(labels[0])
                continue
            model = fit_learner(template, x[rows], as_target(labels, task))  # type: ignore[arg-type]
            per_row[test, level] = predict_mean(model, x[test], task)  # type: ignore[arg-type]
    p1 = float(np.mean(per_row[:, 1] + arm * (outcome - per_row[:, 1]) / e))
    p0 = float(np.mean(per_row[:, 0] + (1 - arm) * (outcome - per_row[:, 0]) / (1.0 - e)))
    note = "aipw"
    if binary and not (0.0 < p0 < 1.0 and 0.0 < p1 < 1.0):
        note = "plug-in fallback"
        p0 = p0 if 0.0 < p0 < 1.0 else float(per_row[:, 0].mean())
        p1 = p1 if 0.0 < p1 < 1.0 else float(per_row[:, 1].mean())
    return p0, p1, per_row, note


def _binary_rates(p0: float, p1: float) -> tuple[float, float]:
    """The thinning ratio and the flip-up rate of the binary imputation."""
    if p1 >= p0:
        return p0 / p1, (p1 - p0) / (1.0 - p0)
    return p1 / p0, (p0 - p1) / (1.0 - p1)


def unit_means(
    arm: np.ndarray,
    outcome: np.ndarray,
    p0: float,
    p1: float,
    *,
    binary: bool,
    tau: np.ndarray | None = None,
    q_bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Each row's expected potential outcomes ``m_{a i}`` (plan 2.1, item 4).

    Parameters
    ----------
    arm : numpy.ndarray
        ``1`` on the treated arm.
    outcome : numpy.ndarray
        The observed outcome, kept as the potential outcome of the row's own arm.
    p0, p1 : float
        The reference arm means.
    binary : bool
        Whether the outcome is binary.
    tau : numpy.ndarray or None
        A per-row effect (``effect="cate"``); ``None`` shifts by ``p1 - p0``.
    q_bounds : tuple of float or None
        The fit's outcome bounds, which clip a continuous potential outcome.

    Returns
    -------
    numpy.ndarray
        ``(n, 2)``: column ``a`` holds ``m_{a i}``.
    """
    a = np.asarray(arm, dtype=float)
    y = np.asarray(outcome, dtype=float)
    if not binary:
        shift = (p1 - p0) if tau is None else np.asarray(tau, dtype=float)
        means = np.column_stack([y - a * shift, y + (1.0 - a) * shift])
        if q_bounds is not None:
            means = np.clip(means, q_bounds[0], q_bounds[1])
        return np.asarray(means, dtype=float)
    ratio, up = _binary_rates(p0, p1)
    means = np.empty((y.size, 2), dtype=float)
    if p1 >= p0:
        means[:, 1] = np.where(a == 1, y, y + (1.0 - y) * up)
        means[:, 0] = np.where(a == 1, y * ratio, y)
    else:
        means[:, 0] = np.where(a == 0, y, y + (1.0 - y) * up)
        means[:, 1] = np.where(a == 0, y * ratio, y)
    return means


def draw_potential_outcomes(
    arm: np.ndarray,
    outcome: np.ndarray,
    p0: float,
    p1: float,
    uniform: np.ndarray,
) -> np.ndarray:
    """One draw of both binary potential outcomes: the thinning and the flip (plan 2.1).

    Parameters
    ----------
    arm : numpy.ndarray
        ``1`` on the treated arm.
    outcome : numpy.ndarray
        The observed 0/1 outcome.
    p0, p1 : float
        The reference arm means.
    uniform : numpy.ndarray
        One uniform draw per row, which decides that row's one imputed outcome.

    Returns
    -------
    numpy.ndarray
        ``(n, 2)`` draws of ``Y~(0)`` and ``Y~(1)``.
    """
    a = np.asarray(arm, dtype=float)
    y = np.asarray(outcome, dtype=float)
    ratio, up = _binary_rates(p0, p1)
    flipped = np.maximum(y, (uniform < up).astype(float))
    thinned = y * (uniform < ratio)
    if p1 >= p0:
        y1 = np.where(a == 1, y, flipped)
        y0 = np.where(a == 1, thinned, y)
    else:
        y0 = np.where(a == 0, y, flipped)
        y1 = np.where(a == 0, thinned, y)
    return np.column_stack([y0, y1])


@dataclass(frozen=True, eq=False)
class FrozenReassignment:
    """The reassignment law frozen on one fit.

    Parameters
    ----------
    propensity : numpy.ndarray
        The generated propensity ``e_i`` of the treated arm, clipped, one per row.
    selection : PropensitySelection
        How it was chosen.
    reference_effect : float or tuple of float
        ``tau_hat`` for a continuous outcome, or ``(P0_hat, P1_hat)`` for a binary one.
    unit_means : numpy.ndarray
        ``(n, 2)`` expected potential outcomes ``m_{a i}``, column 0 for the first arm code.
    data : CausalData
        The fitted rows.
    arm_codes : tuple of float
        The two arm codes; the second is the treated arm of ``propensity``.
    observed_arm : numpy.ndarray
        ``1`` where the real treatment is the second arm.
    binary : bool
        Whether the outcome is binary.
    null : bool
        Whether ``effect=0.0`` set both potential outcomes to the arm-0 value.
    reference_note : str
        ``"aipw"`` or ``"plug-in fallback"``.
    g_bounds : tuple of float
        The clip of the generated propensity.
    q_bounds : tuple of float or None
        The fit's outcome bounds.
    """

    propensity: np.ndarray
    selection: PropensitySelection
    reference_effect: float | tuple[float, float]
    unit_means: np.ndarray
    data: Any = field(repr=False)
    arm_codes: tuple[float, float] | tuple[float, ...] = (0.0, 1.0)
    observed_arm: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    binary: bool = False
    null: bool = False
    reference_note: str = "aipw"
    g_bounds: tuple[float, float] = PLASMODE_G_BOUNDS
    q_bounds: tuple[float, float] | None = None

    def arm_probability(self, code: float) -> np.ndarray:
        """The generated probability of arm ``code`` at each row.

        Parameters
        ----------
        code : float
            An arm code.

        Returns
        -------
        numpy.ndarray
            ``e`` for the second arm and ``1 - e`` for the first.
        """
        return self.propensity if float(code) == self.arm_codes[1] else 1.0 - self.propensity

    def _means(self) -> dict[float, np.ndarray]:
        return {self.arm_codes[0]: self.unit_means[:, 0], self.arm_codes[1]: self.unit_means[:, 1]}

    def _weights(self, target: PointTarget) -> np.ndarray:
        code = target.population_code()
        if code is None:
            return np.ones(self.propensity.size, dtype=float)
        return self.arm_probability(code)

    def truth(self, target: PointTarget | str) -> float:
        """The exact value of the target on this law, on its own scale.

        Parameters
        ----------
        target : PointTarget or str
            A shipped target, or the name of a shipped estimand on a ``(0, 1)``-coded arm
            (``"ate"``, ``"att"``, ``"atc"``, ``"ey1"``, ``"ey0"``, ``"rr"`` or ``"or"``).

        Returns
        -------
        float
            The finite sum over the rows. A ratio is returned as a ratio; the readings take
            its log.
        """
        resolved = self._target(target)
        return float(resolved.truth(self._means(), self._weights(resolved)))

    def _target(self, target: PointTarget | str) -> PointTarget:
        if isinstance(target, PointTarget):
            return target
        value, reference = self.arm_codes[1], self.arm_codes[0]
        kind = SHIPPED_TARGETS[target]
        if kind == "level":
            code = reference if target == "ey0" else value
            return PointTarget(kind="level", population="all", value_code=code, reference_code=None)
        population = {"att": "value", "atc": "reference"}.get(target, "all")
        return PointTarget(
            kind=kind,  # type: ignore[arg-type]
            population=population,  # type: ignore[arg-type]
            value_code=value,
            reference_code=reference,
        )

    def remainder(self, target: PointTarget | str, q: np.ndarray, g: np.ndarray) -> RemainderTerms:
        """The truth, the centred effect term and the remainder term of each row (plan 2.3).

        Parameters
        ----------
        target : PointTarget or str
            A shipped target.
        q : numpy.ndarray
            ``(n, 2)`` outcome predictions per arm, column 0 for the first arm code: the
            refits' initial outcome fits averaged over draws.
        g : numpy.ndarray
            The predicted probability of the second arm, averaged over draws.

        Returns
        -------
        RemainderTerms
            ``psi_n`` on the reading scale, ``t`` and ``b``. A level, the ATE and the ATC
            and ATT estimating equations have exact conditional expectations (I1); a ratio's
            terms are the delta-method combination of its levels'.
        """
        resolved = self._target(target)
        g = np.asarray(g, dtype=float)
        q = np.asarray(q, dtype=float)
        means = self._means()
        predicted = {self.arm_codes[0]: q[:, 0], self.arm_codes[1]: q[:, 1]}
        fitted = {self.arm_codes[0]: 1.0 - g, self.arm_codes[1]: g}

        def level(code: float) -> tuple[float, np.ndarray, np.ndarray]:
            p, h = self.arm_probability(code), fitted[code]
            psi = float(means[code].mean())
            return psi, means[code] - psi, (p - h) * (means[code] - predicted[code]) / h

        if resolved.kind == "level":
            assert resolved.value_code is not None
            psi, t, b = level(resolved.value_code)
            return RemainderTerms(psi, t, b)
        assert resolved.value_code is not None and resolved.reference_code is not None
        v, r = resolved.value_code, resolved.reference_code
        if resolved.kind == "difference" and resolved.population == "all":
            psi_v, t_v, b_v = level(v)
            psi_r, t_r, b_r = level(r)
            return RemainderTerms(psi_v - psi_r, t_v - t_r, b_v - b_r)
        if resolved.kind == "difference":
            # ATT (population v) or ATC (population r), with the contrast v - r.
            own, other = (v, r) if resolved.population == "value" else (r, v)
            sign = 1.0 if resolved.population == "value" else -1.0
            p_own = self.arm_probability(own)
            share = float(p_own.mean())
            contrast = means[v] - means[r]
            psi = float(np.sum(p_own * contrast) / np.sum(p_own))
            t = p_own * (contrast - psi) / share
            b = (
                sign
                * (p_own - fitted[own])
                * (means[other] - predicted[other])
                / (fitted[other] * share)
            )
            return RemainderTerms(psi, t, b)
        psi_v, t_v, b_v = level(v)
        psi_r, t_r, b_r = level(r)
        if resolved.kind == "rr":
            scale_v, scale_r = psi_v, psi_r
            value = float(np.log(psi_v / psi_r))
        else:
            scale_v, scale_r = psi_v * (1.0 - psi_v), psi_r * (1.0 - psi_r)
            value = float(np.log(psi_v / (1.0 - psi_v)) - np.log(psi_r / (1.0 - psi_r)))
        return RemainderTerms(value, t_v / scale_v - t_r / scale_r, b_v / scale_v - b_r / scale_r)

    def withheld_variance(self, target: PointTarget | str, q: np.ndarray, g: np.ndarray) -> float:
        """``U_n`` of the target at the averaged nuisances (plan 2.3, item 3).

        Parameters
        ----------
        target : PointTarget or str
            A shipped target.
        q : numpy.ndarray
            ``(n, 2)`` averaged outcome predictions per arm.
        g : numpy.ndarray
            The averaged predicted probability of the second arm.

        Returns
        -------
        float
            The withheld variance, on the reading scale.
        """
        return self.remainder(target, q, g).withheld_variance

    def draw(self, seed: int) -> Any:
        """One reassignment data set: a new treatment, and the potential outcome it reveals.

        Parameters
        ----------
        seed : int
            The draw's seed.

        Returns
        -------
        CausalData
            The fitted rows in their order, with every field but the treatment and the
            outcome unchanged. A declared known mechanism is carried, since the draw follows
            it.
        """
        rng = np.random.default_rng(seed)
        n = self.propensity.size
        for _ in range(1000):
            treated = rng.random(n) < self.propensity
            if 0 < int(treated.sum()) < n:
                break
        else:  # pragma: no cover - a 1000-fold failure needs a propensity at 0 or 1
            raise RuntimeError("the reassignment draw left an arm empty 1000 times")
        outcome = np.asarray(self.data.outcome, dtype=float)
        if self.binary:
            assert isinstance(self.reference_effect, tuple)
            p0, p1 = self.reference_effect
            pair = draw_potential_outcomes(self.observed_arm, outcome, p0, p1, rng.random(n))
            if self.null:
                pair = np.column_stack([pair[:, 0], pair[:, 0]])
        else:
            pair = self.unit_means
        drawn = np.where(treated, pair[:, 1], pair[:, 0])
        codes = np.where(treated, self.arm_codes[1], self.arm_codes[0])
        sample = self.data.with_treatment(codes)
        if self.data.known_treatment is not None:
            sample = replace(sample, known_treatment=self.data.known_treatment)
        return sample.with_outcome(drawn, family=str(self.data.family))


# ------------------------------------------------------------------------------- refusals


def _gap(text: str, roadmap: str = "X130", alternative: str | None = None) -> Refusal:
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        text,
        alternative=alternative
        or (
            "Read the out-of-fold nuisance fits with diagnostics.nuisance_models(), and run "
            "the declared-process plasmode with refute(tests=('plasmode',))."
        ),
        roadmap=roadmap,
    )


def _later_part(structure: str, part: str | None = None) -> Refusal:
    owner = f"is X130 Part {part}" if part is not None else "is not built (X130)"
    return _gap(
        f"the reassignment law for {structure} {owner}; A3 covers point binary treatments. "
        'Until it ships, the declared-process plasmode (tests=("plasmode",)) runs on this fit.',
        alternative="Run refute(tests=('plasmode',)) with a declared outcome process.",
    )


def reassignment_target(result: Any, estimand: str) -> PointTarget | Refusal:
    """The point target of ``estimand``, or the refusal of a target A3 does not derive.

    Parameters
    ----------
    result : TMLEResult
        The fit.
    estimand : str
        The reported alias.

    Returns
    -------
    PointTarget or Refusal
        The target with its arm codes and population, or the record that refuses it.
    """
    from ..study import ParameterKey
    from .refute import _contrast_codes, _resolve_arm_code

    keys = dict(getattr(result, "parameter_keys", None) or {})
    if not keys:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "reassignment needs identification metadata for its target; this result records "
            "none. Fit through CausalStudy",
        )
    key = keys.get(estimand)
    if type(key) is not ParameterKey:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"reassignment needs a structured parameter key for {estimand!r}; choose one of "
            f"{list(keys)}",
        )
    kind = SHIPPED_TARGETS.get(key.estimand)
    if kind is None or key.stratum is not None:
        what = f"a stratum of {key.estimand}" if kind is not None else key.estimand
        return _gap(
            "the reassignment law's withheld variance and remainder are derived for targets "
            "built from the two arm means (the levels, ATE, ATT, ATC, RR and OR); "
            f"{what} changes the treatment law itself or weights it, so its remainder under a "
            "reassigned treatment is not derived, and no pilot reads it.",
            alternative="Refute an arm level, the ATE, ATT, ATC, RR or OR of the same fit.",
        )
    data = result.data
    try:
        if kind == "level":
            endpoint = key.value
            if endpoint is None:
                endpoint = 1 if key.estimand == "ey1" else 0
            code = _resolve_arm_code(data, endpoint, "the parameter key value", "reassignment")
            return PointTarget(kind="level", population="all", value_code=code, reference_code=None)
        value, reference = _contrast_codes(data, key, "reassignment")
    except CapabilityError as caught:
        return caught.refusal
    population = {"att": "value", "atc": "reference"}.get(key.estimand, "all")
    return PointTarget(
        kind=kind,  # type: ignore[arg-type]
        population=population,  # type: ignore[arg-type]
        value_code=value,
        reference_code=reference,
    )


def reassignment_refusal(
    result: Any, estimand: str, law: Any, draws: int, bands: Any
) -> Refusal | None:
    """The record that refuses a ``reassignment`` request, or ``None`` when it runs (plan 5).

    Parameters
    ----------
    result : TMLEResult
        The fit.
    estimand : str
        The alias the test reads.
    law : ReassignmentLaw or None
        The requested law; ``None`` is the default.
    draws : int
        The draws.
    bands : EquivalenceBands
        The requested bands.

    Returns
    -------
    Refusal or None
        The record.
    """
    from ._learner_refusals import learner_tools_refusal
    from ._readings import BANDS_SUBCLASS_REFUSAL, DEFAULT_BAND_REPLICATES, EquivalenceBands
    from .refute import _MINIMUM_BAND_DRAWS

    chosen = ReassignmentLaw() if law is None else law
    if not isinstance(chosen, ReassignmentLaw):
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"reassignment= must be a ReassignmentLaw; got {type(chosen).__name__}",
        )
    family = str(getattr(result, "assessment_family", "point"))
    refusal = learner_tools_refusal(result, "the reassignment test")
    # A non-TMLE fit meets its redirect first; a TMLE family that a later part of X130
    # reaches meets that part's text (plan section 5).
    if refusal is not None and refusal.reason is RefusalReason.API_REDIRECTION:
        return refusal
    if family == "longitudinal":
        return _later_part("a longitudinal fit", "C")
    if family != "point":
        # The families X130 Part D reaches run the learner tools but have no reassignment law.
        return _gap(
            f"the reassignment law for a {family.replace('_', ' ')} fit is not built (X130); A3 "
            "covers point binary treatments.",
            alternative="Read the out-of-fold nuisance fits with diagnostics.nuisance_models().",
        )
    data = result.data
    if family == "point" and not bool(getattr(data, "has_arms", True)):
        return _later_part("a continuous treatment")
    # A sampling design weights rows by the outcome or a phase; its own record names why
    # an imputed outcome breaks it, ahead of the learner tools' sampling-design text, which
    # names the share refits this test does not make, and the generic weighted-fit text (X7).
    if getattr(data, "two_phase", None) is not None or getattr(data, "case_control", None):
        from ..estimators import two_phase as design

        if getattr(data, "two_phase", None) is not None:
            return design.TWO_PHASE_GENERATED_REFUSAL
        return design.CASE_CONTROL_GENERATED_REFUSAL
    # A replicate-weight design is a weighted fit, so it meets the weighted-fit text, which
    # names what breaks here.
    replicates = getattr(data, "replicates", None) is not None
    if refusal is not None and not replicates:
        return refusal
    if data.is_weighted or replicates:
        return _gap(
            "reassignment keeps each row once, and a weighted fit's rows describe a "
            "reweighted law that a reassigned treatment does not follow.",
            roadmap="X82",
            alternative="Refute an unweighted fit, or use tests=('subset',).",
        )
    if refusal is not None:
        return refusal
    for present, structure in (
        (data.has_missing_outcome, "a missing outcome"),
        (data.has_missing_treatment, "a missing treatment"),
        (data.has_intermediate, "an intermediate"),
        (data.cluster is not None, "a clustered fit"),
    ):
        if present:
            return _later_part(structure)
    if len(tuple(data.arm_codes)) != 2:
        return _gap(
            "the reassignment law imputes one other arm per row with one reference effect; "
            "more arms need an effect per arm pair and a multinomial selection, which A3 does "
            "not build."
        )
    outcome_family = str(data.family)
    if outcome_family not in ("gaussian", "binomial"):
        return _gap(
            "a shift by a reference effect does not keep a count's support; the imputation "
            f"for {outcome_family} is not built."
        )
    effect = chosen.effect
    if isinstance(effect, str):
        if effect not in ("constant", "cate"):
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                f"effect must be 'constant', 'cate' or 0.0; got {effect!r}",
            )
    elif isinstance(effect, bool) or not isinstance(effect, (int, float)) or float(effect) != 0.0:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"effect must be 'constant', 'cate' or 0.0; got {effect!r}",
        )
    if effect == "cate" and outcome_family == "binomial":
        return _gap(
            "a fitted effect for a binary outcome needs a coupling of the two potential "
            "outcomes; the fitted couplings tried lost most of the reading's sensitivity, so "
            "A3 imputes binary outcomes with the constant-ratio flip only.",
            alternative="Use effect='constant' or effect=0.0.",
        )
    if isinstance(chosen.folds, bool) or not isinstance(chosen.folds, (int, np.integer)):
        return Refusal(
            RefusalReason.INVALID_DECLARATION, f"folds must be an integer; got {chosen.folds!r}"
        )
    if chosen.folds < 2:
        return Refusal(
            RefusalReason.INVALID_DECLARATION, f"folds must be at least 2; got {chosen.folds}"
        )
    arm_sizes = np.unique(np.asarray(data.treatment, dtype=float), return_counts=True)[1]
    if int(arm_sizes.min()) < chosen.folds:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"the smaller arm holds {int(arm_sizes.min())} row(s), fewer than the "
            f"{chosen.folds} folds the propensity selection splits each arm into; pass "
            "ReassignmentLaw(folds=) no larger than the smaller arm",
        )
    if chosen.propensity is not None and chosen.library is not None:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "pass propensity= (one learner, cross-fitted alone) or library= (selection), not both",
        )
    for name, learner in chosen.members(0):
        if name == YOURS:
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                "the library name 'yours' is reserved for the fit's own propensity learner",
            )
        if not hasattr(learner, "predict_proba"):
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                f"library member {name!r}: its learner {type(learner).__name__} cannot predict "
                "probabilities for a binary node; pass a classifier",
            )
    target = reassignment_target(result, estimand)
    if isinstance(target, Refusal):
        return target
    if type(bands) is not EquivalenceBands:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            BANDS_SUBCLASS_REFUSAL,
        )
    if draws < _MINIMUM_BAND_DRAWS:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"reassignment was asked for {draws} draw(s); its equivalence intervals need at "
            f"least {_MINIMUM_BAND_DRAWS}. Raise n_replicates to at least "
            f"{_MINIMUM_BAND_DRAWS} ({DEFAULT_BAND_REPLICATES} is the calibrated minimum)",
        )
    return None


#: The callable the refutation reads per refit: the clipped propensity and the initial outcome
#: fits of both arms, unscaled.
NuisanceReader = Callable[[Any], np.ndarray]


def read_nuisance(refitted: Any, codes: Sequence[float], bounds: tuple[float, float]) -> np.ndarray:
    """The refit's clipped propensity and initial outcome fits, as a ``(3, n)`` array.

    Parameters
    ----------
    refitted : TMLEResult
        A refit on a reassignment draw.
    codes : sequence of float
        The two arm codes.
    bounds : tuple of float
        The clip of the propensity.

    Returns
    -------
    numpy.ndarray
        Rows ``g`` (the probability of the second arm), ``Q_0`` and ``Q_1``, with ``Q`` read
        from ``nuisance.outcome.arms`` and unscaled through ``nuisance.scaler``.
    """
    nuisance = refitted.nuisance
    scaler = nuisance.scaler
    q = [
        np.asarray(scaler.lower + scaler.range * np.asarray(nuisance.outcome.arms[code]), float)
        for code in codes
    ]
    g = np.clip(np.asarray(nuisance.propensity.arm(codes[1]), dtype=float), *bounds)
    return np.vstack([g, q[0], q[1]])
