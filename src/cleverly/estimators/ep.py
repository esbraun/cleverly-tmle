r"""The EP learner of a conditional contrast curve (P1 part (b)).

van der Laan, Carone and Luedtke (arXiv:2402.01972v2, a preprint; "EPL" below) build an
efficient plug-in (EP) learner of a conditional contrast in three steps.

1. **Nuisances.**  Cross-fitted outcome regressions :math:`\mu_n(a, W)`, the treatment
   mechanism :math:`\pi_n(a \mid W)` and, with missing outcomes, the observation mechanism
   :math:`\Pi_n(a, W)`, each row with its own out-of-fold fit.  They come from the shipped
   point-treatment nuisance fit (:class:`~cleverly.TMLE`), so the learners, folds, weights,
   clusters, truncation and outcome scaling are the ones every point fit uses.
2. **Debiasing** (EPL Algorithm 2, App C.1; Method 1).  One pooled logistic regression of the
   scaled outcome :math:`Y \in [0, 1]` on the features below, with offset
   :math:`\operatorname{logit}\mu_n(A_i, W_i)` and weight
   :math:`\Delta_i w_i / \{\pi_n(A_i \mid W_i)\,\Pi_n(A_i, W_i)\}`.  Its score
   :math:`\sum_i \Delta_i w_i x_i (Y_i - \mu^*_i) / (\pi_n \Pi_n)` is zero at the fit, which
   are EPL's equations (6), and :math:`\mu^*` stays inside :math:`(0, 1)`.

   - difference (CATE): :math:`x = (\mathbb 1\{A = t\} - \mathbb 1\{A = r\})\,\varphi_k(V)`,
     so :math:`\operatorname{logit}\mu^*(t, W) = \operatorname{logit}\mu_n(t, W) +
     \varphi_k^\top b` and :math:`\operatorname{logit}\mu^*(r, W) =
     \operatorname{logit}\mu_n(r, W) - \varphi_k^\top b`;
   - log ratio (log CRR): :math:`x = (\mathbb 1\{A \in \{t, r\}\}\,\varphi_k,
     \mathbb 1\{A = t\}\,\varphi_k)`, which span the two blocks :math:`H_1 = 1` and
     :math:`H_2 = -a` of EPL eq (3).

3. **Final stage** (EPL Algorithm 3).  On the difference scale, least squares of
   :math:`\mu^*(t, W) - \mu^*(r, W)` on the sieve basis (or any regressor the caller
   declares); on the log-ratio scale, the logistic regression of
   :math:`\mu^*_t / (\mu^*_t + \mu^*_r)` on the basis with weight :math:`\mu^*_t + \mu^*_r`.

The sieve size is fixed, read from a declared schedule ``k(n)``, or chosen by EPL Algorithm 4
(cross-validation of the one-step risk).  The cross-validation refits the nuisances by an
inner cross-fit of each training fold, so no nuisance and no curve that is evaluated on a
held-out fold saw that fold: EPL's own remedy for the leakage it notes after Algorithm 4.

The curve carries no interval.  EPL proves rates and the efficiency of the risk, not a limit
law for the curve (Section 5), so :meth:`cleverly.effect_curves.EffectCurveResult.predict`
refuses ``interval=True`` on an EP curve (R1 of the P1 plan).
"""

from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import expit, logit

from .._cost_check import cost_checked, fit_threads, nested
from .._support import truncation_reason
from .._typing import FloatArray, IntArray
from .._warnings import attach
from ..bases import Constant, Modifiers, Sieve, resolve
from ..data.causal_data import CausalData
from ..data.known_mechanism import divides_by_declaration
from ..effect_modification import (
    EffectModification,
    effect_modification_ep_refusal,
    modifier_frame,
)
from ..exceptions import CapabilityError, DataError, Refusal, RefusalReason
from ..learners._fitting import clone_learner, fit_learner, seed_unset
from ..learners._keeping import (
    check_keep_learners,
    draw,
    engine_fit,
    in_sample,
    keeps_learners,
    kept_as,
    not_kept,
)
from ..learners._settled import fits_a_copy
from ..learners._threads import carries_threads, check_threads_per_fit
from ..learners.parametric import logistic_newton
from ._outcome_floor import floor_source
from .two_phase import refuse_design_estimator

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._planned_fits import PlannedFits

__all__ = [
    "EP_INTERVAL_REFUSAL",
    "EP_MEASURED",
    "EP_MEASURED_FOLDS",
    "EP_MEASURED_SCHEDULE_N",
    "EP_RATIO_LEARNER_API_REFUSAL",
    "INNER_FOLDS",
    "Debiasing",
    "DebiasingScores",
    "EPCurve",
    "EPEstimator",
    "EPFit",
    "RatioLearner",
    "SieveRecord",
    "cross_validated_risks",
    "curve_from_pieces",
    "debias",
    "debias_features",
    "ep_status",
    "final_stage",
    "fit_ratio_learner",
    "follows_measured_schedule",
    "measured_schedule",
    "nuisance_pieces",
    "one_step_risk",
    "ratio_learner_refusal",
    "refit_seed",
    "sieve_member",
    "size_refusal",
]

#: Inner folds of the cross-fit that refits the nuisances inside each training fold of the
#: sieve-size cross-validation (the shipped rule-learner count).
INNER_FOLDS = 5

#: R1 of the P1 plan: no interval for an EP curve.
EP_INTERVAL_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "The EP learner reports the conditional effect curve without confidence intervals. Its "
    "source (van der Laan, Carone and Luedtke, arXiv:2402.01972v2, Section 5) proves rates "
    "and the efficiency of the risk, not a limit law for the curve, and an interval for a "
    "nonparametric conditional effect at a point or over a range needs a limit theorem of a "
    "new kind.",
    alternative=(
        "Declare a finite working model, ConditionalContrast(..., model=...), and fit "
        "method='tmle': its coefficients and its projection curve carry intervals."
    ),
    roadmap="F42",
)

#: How far a log-ratio learner's class-1 probability may pass the hull of the fractional
#: labels before the fit counts the row as clipped (the clip itself is exact).
CLIP_TOLERANCE = 1e-8

#: R-ep-learner-api: a log-ratio final learner must fit a weighted log loss on two labels.
EP_RATIO_LEARNER_API_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "A log-ratio final learner must be a classifier with predict_proba whose fit names "
    "sample_weight: the final stage is a weighted log loss on two labels, and the weights "
    "carry the targeted means, so a fit(**kwargs) that may drop them would fit another curve.",
    alternative=(
        "Pass a classifier such as LogisticRegression or HistGradientBoostingClassifier, or "
        "leave final_learner=None."
    ),
)


# ---------------------------------------------------------------- the debiasing step


def debias_features(
    design: FloatArray, treatment: FloatArray, pair: tuple[float, float], scale: str
) -> FloatArray:
    """The debiasing features at each row's observed treatment.

    Parameters
    ----------
    design : ndarray
        ``(n, k)`` sieve basis :math:`\\varphi_k(V_i)`.
    treatment : ndarray
        ``(n,)`` arm codes.
    pair : tuple of float
        The arm codes ``(t, r)``.
    scale : {"difference", "log_ratio"}
        The contrast's scale.

    Returns
    -------
    ndarray
        ``(n, k)`` on the difference scale, ``(n, 2k)`` on the log-ratio scale.  Rows of an
        arm outside the pair carry 0.
    """
    phi = np.asarray(design, dtype=float)
    a = np.asarray(treatment, dtype=float)
    t, r = pair
    at_t = (a == t).astype(float)
    at_r = (a == r).astype(float)
    if scale == "difference":
        return phi * (at_t - at_r)[:, None]
    return np.column_stack([phi * (at_t + at_r)[:, None], phi * at_t[:, None]])


def _arm_increments(
    design: FloatArray, coefficients: FloatArray, scale: str
) -> tuple[FloatArray, FloatArray]:
    """The logit increments of arm ``t`` and arm ``r`` at every row."""
    phi = np.asarray(design, dtype=float)
    b = np.asarray(coefficients, dtype=float)
    k = phi.shape[1]
    if scale == "difference":
        step = phi @ b
        return step, -step
    common = phi @ b[:k]
    return common + phi @ b[k:], common


@dataclass(frozen=True)
class Debiasing:
    """One pooled debiasing regression and the targeted arm regressions it gives.

    Parameters
    ----------
    coefficients : ndarray
        The fitted coefficients :math:`b`, ``k`` on the difference scale and ``2k`` on the
        log-ratio scale.
    targeted_t : ndarray
        :math:`\\mu^*(t, W_i)` on the scaled outcome.
    targeted_r : ndarray
        :math:`\\mu^*(r, W_i)` on the scaled outcome.
    score_before : ndarray
        The weighted mean score of each feature at the initial fit.
    score_after : ndarray
        The same at the debiased fit; zero up to the solver's tolerance.
    """

    coefficients: FloatArray
    targeted_t: FloatArray
    targeted_r: FloatArray
    score_before: FloatArray
    score_after: FloatArray

    @property
    def contrast(self) -> FloatArray:
        """:math:`\\mu^*(t, W) - \\mu^*(r, W)` on the scaled outcome."""
        return self.targeted_t - self.targeted_r


def debias(
    *,
    y: FloatArray,
    treatment: FloatArray,
    observed: FloatArray,
    initial_observed: FloatArray,
    initial_t: FloatArray,
    initial_r: FloatArray,
    weight: FloatArray,
    design: FloatArray,
    pair: tuple[float, float],
    scale: str,
) -> Debiasing:
    """The pooled offset-logistic debiasing regression (EPL Algorithm 2, Method 1).

    Parameters
    ----------
    y : ndarray
        The scaled outcome in ``[0, 1]``; any value where ``observed`` is 0.
    treatment : ndarray
        Arm codes.
    observed : ndarray
        The outcome observation indicator :math:`\\Delta`.
    initial_observed : ndarray
        :math:`\\mu_n(A_i, W_i)`, inside ``(0, 1)``.
    initial_t : ndarray
        :math:`\\mu_n(t, W_i)`, inside ``(0, 1)``.
    initial_r : ndarray
        :math:`\\mu_n(r, W_i)`, inside ``(0, 1)``.
    weight : ndarray
        :math:`w_i / \\{\\pi_n(A_i \\mid W_i)\\,\\Pi_n(A_i, W_i)\\}`; the observation indicator
        is applied here.
    design : ndarray
        ``(n, k)`` sieve basis.
    pair : tuple of float
        The arm codes ``(t, r)``.
    scale : {"difference", "log_ratio"}
        The contrast's scale.

    Returns
    -------
    Debiasing
        The coefficients and the targeted arm regressions.
    """
    seen = np.asarray(observed, dtype=float) > 0.5
    x = debias_features(design, treatment, pair, scale)
    target = np.where(seen, np.asarray(y, dtype=float), 0.0)
    w = np.where(seen, np.asarray(weight, dtype=float), 0.0)
    offset = logit(np.asarray(initial_observed, dtype=float))
    total = float(np.sum(w))
    before = x.T @ (w * (target - np.asarray(initial_observed, dtype=float))) / total
    keep = np.flatnonzero(np.any(x != 0.0, axis=0))
    coefficients = np.zeros(x.shape[1])
    if keep.size:
        fitted, _ = logistic_newton(
            x[:, keep], target, w, label="EP debiasing regression", offset=offset
        )
        coefficients[keep] = fitted
    up_t, up_r = _arm_increments(design, coefficients, scale)
    targeted_t = expit(logit(np.asarray(initial_t, dtype=float)) + up_t)
    targeted_r = expit(logit(np.asarray(initial_r, dtype=float)) + up_r)
    after = x.T @ (w * (target - expit(offset + x @ coefficients))) / total
    return Debiasing(coefficients, targeted_t, targeted_r, before, after)


# ---------------------------------------------------------------- the final stage


@dataclass(frozen=True)
class EPCurve:
    """The fitted EP curve, which predicts the conditional contrast at new rows.

    Parameters
    ----------
    basis : Basis
        The sieve member the debiasing regression used, at the chosen size.
    modifiers : Modifiers
        The modifier schema.
    scale : {"difference", "log_ratio"}
        The contrast's scale.
    terms : tuple of str
        The basis terms.
    beta : ndarray or None
        The final stage's coefficients on the basis, on the scaled outcome, or ``None`` when a
        declared final learner fitted the curve.
    learner : Any
        The fitted final learner, or ``None`` for the default final stage.  On the log ratio
        it is a :class:`RatioLearner`, whose prediction is already the log ratio.
    width : float
        ``b - a``, the outcome range the scaled contrast is multiplied by.
    clip : bool
        Whether predictions are clipped to ``[-(b - a), b - a]``: the default with
        ``model=None`` on the difference scale, where the target lies in that range.
    """

    basis: Any
    modifiers: Modifiers
    scale: str
    terms: tuple[str, ...]
    beta: FloatArray | None
    learner: Any
    width: float
    clip: bool

    def design(self, frame: Any) -> FloatArray:
        """The sieve basis at the rows of ``frame``, checked against the modifier schema.

        Parameters
        ----------
        frame : dataframe or mapping
            Rows holding the modifier columns.

        Returns
        -------
        ndarray
            ``(m, k)`` design.
        """
        return np.asarray(self.basis.evaluate(frame, self.modifiers), dtype=float)

    def raw(self, frame: Any) -> FloatArray:
        """The curve before the outcome-range clip, at the rows of ``frame``, on its own scale.

        A log-ratio final learner's value is already clipped to the hull of its fractional
        labels (:class:`RatioLearner`); only the difference scale's range clip is left out.

        Parameters
        ----------
        frame : dataframe or mapping
            Rows holding the modifier columns.

        Returns
        -------
        ndarray
            One prediction per row.
        """
        return self._raw(frame, None)

    def _raw(self, frame: Any, design: FloatArray | None) -> FloatArray:
        """:meth:`raw`, reading ``design`` (this member's basis at the rows) when given."""
        if self.learner is None:
            assert self.beta is not None
            value = (self.design(frame) if design is None else design) @ self.beta
        else:
            values = self.modifiers.values(frame, self.modifiers.columns)
            value = np.asarray(self.learner.predict(_learner_input(values)), dtype=float)
        if self.scale == "difference":
            return self.width * value
        return value

    def predict(self, frame: Any) -> FloatArray:
        """The curve at the rows of ``frame``, clipped when :attr:`clip` is set.

        Parameters
        ----------
        frame : dataframe or mapping
            Rows holding the modifier columns.

        Returns
        -------
        ndarray
            One prediction per row, on the outcome's own scale (a difference of means, or a
            log ratio).
        """
        return self._predict(frame, None)

    def _predict(self, frame: Any, design: FloatArray | None) -> FloatArray:
        """:meth:`predict`, reading ``design`` (this member's basis at the rows) when given."""
        value = self._raw(frame, design)
        if self.clip:
            return np.clip(value, -self.width, self.width)
        return value


def _learner_input(values: dict[str, np.ndarray]) -> Any:
    """The modifier frame a declared final learner reads, columns in declaration order."""
    import pandas as pd

    return pd.DataFrame({name: np.asarray(column) for name, column in values.items()})


@dataclass(frozen=True)
class RatioLearner:
    r"""A classifier fitted to the doubled log-ratio data, read as a log ratio.

    The log-ratio final stage minimises :math:`\sum_i w_i T_i\,\ell(p_i, \operatorname{expit}
    f(V_i))` with :math:`T_i = Q^*_{t,i} + Q^*_{r,i}` and :math:`p_i = Q^*_{t,i}/T_i`
    (arXiv:2402.01972v2, Section 3.2).  That risk is the weighted log loss of the doubled set
    :math:`\{(V_i, 1, w_i Q^*_{t,i}), (V_i, 0, w_i Q^*_{r,i})\}`, which ``classifier`` was
    fitted on.  The curve is the logit of its class-1 probability, clipped to the hull
    ``[low, high]`` of the fit's own fractional labels.  A learner saturated in the
    modifiers is never clipped at the fit's rows, because its minimiser at each observed
    ``v`` averages the :math:`p_i` there.  A smoother class (a logistic line on three
    levels, say) or an extrapolation beyond the observed modifiers can leave the hull, and
    the clip then moves the curve off the class's own minimiser; the fit records the share
    of its rows that moved (``EffectCurveResult.ep_clipped_share``).

    Parameters
    ----------
    classifier : Any
        The fitted classifier, with ``predict_proba`` and ``classes_``.
    low : float
        The smallest fractional label :math:`\min_i p_i` of the fit.
    high : float
        The largest fractional label :math:`\max_i p_i` of the fit.
    """

    classifier: Any
    low: float
    high: float

    def probability(self, x: Any) -> FloatArray:
        """The unclipped class-1 probability at the rows of ``x``, read through ``classes_``.

        Parameters
        ----------
        x : dataframe
            The modifier columns.

        Returns
        -------
        ndarray
            One probability per row.
        """
        proba = np.asarray(self.classifier.predict_proba(x), dtype=float)
        classes = np.asarray(getattr(self.classifier, "classes_", np.array([0.0, 1.0])))
        column = np.flatnonzero(classes.astype(float) == 1.0)
        if column.size != 1:
            raise DataError(
                "the log-ratio final learner was fitted on labels 0 and 1 and must report "
                f"class 1 in classes_; got {classes.tolist()}"
            )
        return proba[:, int(column[0])]

    def clipped(self, x: Any) -> np.ndarray:
        """Whether each row's class-1 probability lies outside ``[low, high]``.

        A probability within :data:`CLIP_TOLERANCE` of the hull counts as inside: a
        learner saturated in the modifiers reaches the end points up to its solver's
        tolerance.

        Parameters
        ----------
        x : dataframe
            The modifier columns.

        Returns
        -------
        ndarray of bool
            One flag per row.
        """
        p = self.probability(x)
        return (p < self.low - CLIP_TOLERANCE) | (p > self.high + CLIP_TOLERANCE)

    def predict(self, x: Any) -> FloatArray:
        """The log ratio at the rows of ``x``: the logit of the clipped class-1 probability.

        Parameters
        ----------
        x : dataframe
            The modifier columns.

        Returns
        -------
        ndarray
            One log ratio per row.
        """
        return np.asarray(logit(np.clip(self.probability(x), self.low, self.high)), dtype=float)


def fit_ratio_learner(
    learner: Any,
    values: dict[str, np.ndarray],
    targeted_t: FloatArray,
    targeted_r: FloatArray,
    weights: FloatArray,
) -> RatioLearner:
    """Fit a declared classifier to the doubled log-ratio data (EPL Section 3.2).

    Each row becomes a pair: label 1 with weight ``w Q*_t`` and label 0 with weight
    ``w Q*_r``.  The pair shares one group code, so a learner whose ``fit`` names ``groups``
    (a :class:`~cleverly.learners.SuperLearner`) keeps both rows in one inner fold.

    Parameters
    ----------
    learner : Any
        The declared classifier, unfitted.
    values : dict of str to ndarray
        The modifier columns.
    targeted_t : ndarray
        ``(n,)`` the debiased regression at arm ``t``.
    targeted_r : ndarray
        ``(n,)`` the debiased regression at arm ``r``.
    weights : ndarray
        ``(n,)`` observation weights.

    Returns
    -------
    RatioLearner
        The fitted classifier and the hull of the fractional labels.
    """
    import pandas as pd

    q_t = np.asarray(targeted_t, dtype=float)
    q_r = np.asarray(targeted_r, dtype=float)
    w = np.asarray(weights, dtype=float)
    n = q_t.size
    frame = _learner_input(values)
    doubled = pd.concat([frame, frame], ignore_index=True)
    labels = np.concatenate([np.ones(n), np.zeros(n)])
    # The weights are never unit here: they carry the targeted means.
    sample_weight = np.concatenate([w * q_t, w * q_r])
    groups = np.concatenate([np.arange(n), np.arange(n)])
    fitted = fit_learner(clone_learner(learner), doubled, labels, sample_weight, groups=groups)
    # Rows of weight 0 do not enter the loss, so they do not widen the hull.
    share = (q_t / (q_t + q_r))[w > 0]
    return RatioLearner(fitted, float(np.min(share)), float(np.max(share)))


def ratio_learner_refusal(learner: Any) -> Refusal | None:
    """R-ep-learner-api: the refusal of a log-ratio final learner, or ``None``.

    Parameters
    ----------
    learner : Any
        The declared final learner.

    Returns
    -------
    Refusal or None
        :data:`EP_RATIO_LEARNER_API_REFUSAL` when the learner has no ``predict_proba`` or its
        ``fit`` does not name ``sample_weight``; a ``fit(**kwargs)`` is refused because the
        weights carry the targeted means and nothing shows that it reads them.
    """
    from ..learners._fitting import names_sample_weight

    if not hasattr(learner, "predict_proba") or not names_sample_weight(learner):
        return EP_RATIO_LEARNER_API_REFUSAL
    return None


def final_stage(
    debiased: Debiasing,
    design: FloatArray,
    weights: FloatArray,
    scale: str,
    *,
    learner: Any = None,
    values: dict[str, np.ndarray] | None = None,
) -> tuple[FloatArray | None, Any]:
    """Fit the final stage on the debiased arm regressions (EPL Algorithm 3).

    Parameters
    ----------
    debiased : Debiasing
        The debiasing step's targeted arm regressions.
    design : ndarray
        ``(n, k)`` sieve basis at the fit rows.
    weights : ndarray
        ``(n,)`` observation weights.
    scale : {"difference", "log_ratio"}
        The contrast's scale.
    learner : Any
        A declared final learner, or ``None`` for the default: a regressor on the difference
        scale, a classifier fitted to the doubled data on the log ratio
        (:func:`fit_ratio_learner`).
    values : dict of str to ndarray or None
        The modifier columns a declared learner reads.

    Returns
    -------
    tuple
        The basis coefficients (or ``None``) and the fitted learner (or ``None``).
    """
    w = np.asarray(weights, dtype=float)
    if scale == "difference":
        contrast = debiased.contrast
        if learner is not None:
            assert values is not None
            # Unit weights are no weights. Passing them changes no fit, but it sends
            # scikit-learn's histogram booster through weighted-percentile binning, which
            # doubles its cost (tests/unit/test_learned_rule_ep_declared_design.py).
            unit = bool(np.all(w == 1.0))
            fitted = fit_learner(
                clone_learner(learner), _learner_input(values), contrast, None if unit else w
            )
            return None, fitted
        root = np.sqrt(w)
        beta = np.linalg.lstsq(design * root[:, None], contrast * root, rcond=None)[0]
        return np.asarray(beta, dtype=float), None
    if learner is not None:
        assert values is not None
        fitted_ratio = fit_ratio_learner(
            learner, values, debiased.targeted_t, debiased.targeted_r, w
        )
        return None, fitted_ratio
    total = debiased.targeted_t + debiased.targeted_r
    share = debiased.targeted_t / total
    beta, _ = logistic_newton(design, share, w * total, label="EP log-ratio final stage")
    return np.asarray(beta, dtype=float), None


def one_step_risk(
    prediction: FloatArray,
    d_t: FloatArray,
    d_r: FloatArray,
    scale: str,
    weights: FloatArray | None = None,
) -> float:
    """The one-step (doubly robust) risk of a curve, the loss EPL Algorithm 4 compares.

    Difference: :math:`P_n[\\theta^2 - 2\\theta(D_t - D_r)]`.  Log ratio:
    :math:`P_n[(D_t + D_r)\\log(1 + e^\\theta) - D_t\\theta]`.  ``D_a`` are the AIPW
    pseudo-outcomes of each arm, so the risk is EPL Theorem 1's one-step estimator at a fixed
    curve.

    Parameters
    ----------
    prediction : ndarray
        The curve at the rows, on the outcome's own scale.
    d_t : ndarray
        Pseudo-outcome of arm ``t``.
    d_r : ndarray
        Pseudo-outcome of arm ``r``.
    scale : {"difference", "log_ratio"}
        The contrast's scale.
    weights : ndarray or None
        Observation weights.

    Returns
    -------
    float
        The weighted mean loss.
    """
    theta = np.asarray(prediction, dtype=float)
    w = np.ones_like(theta) if weights is None else np.asarray(weights, dtype=float)
    if scale == "difference":
        loss = theta**2 - 2.0 * theta * (d_t - d_r)
    else:
        loss = (d_t + d_r) * np.logaddexp(0.0, theta) - d_t * theta
    return float(np.sum(w * loss) / np.sum(w))


#: One training fold's curves at a size, predicted at the fold's held-out modifier rows.
FoldPredictor = Callable[[int, dict[str, Any]], FloatArray]


def cross_validated_risks(
    splits: Sequence[tuple[int, IntArray, IntArray]],
    sizes: Sequence[int],
    fit_fold: Callable[[int, IntArray], FoldPredictor],
    frame: Mapping[str, Any],
    d_t: FloatArray,
    d_r: FloatArray,
    scale: str,
    weights: FloatArray,
) -> tuple[float, ...]:
    """The weighted cross-validated one-step risk of each sieve size (EPL Algorithm 4).

    Each split ``(key, train, test)`` refits its curves through ``fit_fold(key, train)``,
    which sees the training rows only, and scores each size's curve on ``test`` against the
    pseudo-outcomes there.  A size's risk is the weight-pooled mean of its held-out losses.
    Both the EP learner's size step and the EP rule learner's read this one loop.

    Parameters
    ----------
    splits : sequence of tuple
        ``(key, train, test)`` per training fold, with integer row indices.
    sizes : sequence of int
        The sieve sizes compared.
    fit_fold : callable
        ``fit_fold(key, train)`` returns ``predict(size, held)``, the curve of that size at the
        held-out modifier columns ``held``, on the scale the pseudo-outcomes are on.
    frame : mapping
        The modifier columns of every row.
    d_t : ndarray
        Pseudo-outcome of arm ``t`` at every row.
    d_r : ndarray
        Pseudo-outcome of arm ``r`` at every row.
    scale : {"difference", "log_ratio"}
        The contrast's scale.
    weights : ndarray
        The row weights.

    Returns
    -------
    tuple of float
        The risk of each size, in the order of ``sizes``.
    """
    totals = np.zeros(len(sizes))
    mass = 0.0
    for key, train, test in splits:
        predict = fit_fold(key, train)
        held = {name: np.asarray(column)[test] for name, column in frame.items()}
        held_weights = weights[test]
        total = float(np.sum(held_weights))
        for position, size in enumerate(sizes):
            totals[position] += (
                one_step_risk(predict(size, held), d_t[test], d_r[test], scale, held_weights)
                * total
            )
        mass += total
        # Release this fold's curves and cached designs before the next fold's nuisance fit.
        del predict, held
    return tuple(float(value / mass) for value in totals)


# ---------------------------------------------------------------- records and status


@dataclass(frozen=True)
class SieveRecord:
    """How the sieve size was set, and what the cross-validation read.

    Parameters
    ----------
    mode : {"fixed", "schedule", "cv"}
        The size rule.
    family : str
        The sieve family's basis, by repr.
    sizes : tuple of int
        The sizes tried; one for a fixed size or a schedule.
    cv_risks : tuple of float
        The cross-validated one-step risk at each size, or empty.
    chosen : int
        The size of the reported curve.
    inner_seeds : tuple of int
        The seed of each training fold's inner refit, or empty.
    inner_warnings : tuple of str
        The distinct warnings the inner refits raised.
    """

    mode: str
    family: str
    sizes: tuple[int, ...]
    cv_risks: tuple[float, ...]
    chosen: int
    inner_seeds: tuple[int, ...] = ()
    inner_warnings: tuple[str, ...] = ()


#: The EP configurations a registered study measured, by ``(scale, mode, target)``, each with
#: the outcome types it was measured on and the study that measured each (P1 plan 2.6, X159).
#: ``ep-cate`` measured the CATE curve at a declared schedule on a continuous outcome and the EP
#: coefficients of a declared model at a fixed size on conditional-projection's binary outcome;
#: ``ep-crr`` measured the log-CRR curve at a declared schedule on a binary outcome; and
#: ``ep-outcome-types`` measured the first two on the outcome type their study did not draw.
#: Each study fitted one outcome regression per arm, a binary treatment, iid rows, complete
#: outcomes and the default final stage, so a fit that departs from any of these, or whose
#: outcome type no study drew (X159-F1), reads experimental.
EP_MEASURED: dict[tuple[str, str, str], dict[str, str]] = {
    ("difference", "schedule", "curve"): {
        "continuous": "ep-cate",
        "binary": "ep-outcome-types",
    },
    ("difference", "fixed", "projection"): {
        "binary": "ep-cate",
        "continuous": "ep-outcome-types",
    },
    ("log_ratio", "schedule", "curve"): {"binary": "ep-crr"},
}

#: The outer folds of every cell of the three studies. The debiasing regression pools the rows, so
#: more folds only train each nuisance on more rows, and a fit of this many folds or more reads
#: the table; one of fewer reads experimental.
EP_MEASURED_FOLDS: int = 5

#: The sample sizes at which the registered studies ran the declared schedule (``ep-cate`` and
#: ``ep-crr`` gate the curve at 1,000 and 4,000 and read it at 2,000).
EP_MEASURED_SCHEDULE_N: tuple[int, ...] = (1_000, 2_000, 4_000)


def measured_schedule(n: int) -> int:
    """The one sieve schedule the registered EP studies measured: ``3 + floor(log2(n / 1000))``.

    ``ep-cate`` and ``ep-crr`` fit 3, 4 and 5 terms per component at 1,000, 2,000 and 4,000 rows
    and gate the curve's growth across them (X159-F3).  A fit reads ``supported`` at a schedule
    only when its schedule gives these sizes there and at its own ``n``.

    Parameters
    ----------
    n : int
        The sample size.

    Returns
    -------
    int
        The number of terms per component, at least 1.
    """
    return max(1, 3 + math.floor(math.log2(n / 1000.0) + 1e-9))


def follows_measured_schedule(sieve: Any, n: int) -> bool:
    """Whether ``sieve``'s schedule gives the measured sizes at the studies' ``n`` and at ``n``.

    Parameters
    ----------
    sieve : Sieve
        A sieve whose size is a declared schedule.
    n : int
        The fit's sample size.

    Returns
    -------
    bool
        ``True`` when :func:`measured_schedule` and the sieve agree at every size checked.
    """
    for rows in (*EP_MEASURED_SCHEDULE_N, int(n)):
        try:
            if int(sieve.size_at(rows)) != measured_schedule(rows):
                return False
        except Exception:
            # A user's schedule that fails at a size the check reads is not the measured one.
            return False
    return True


def ep_status(
    *,
    scale: str,
    mode: str,
    target: str,
    outcome: str,
    declared_learner: bool,
    weighted: bool,
    clustered: bool,
    missing: bool,
    by_arm: bool,
    n_folds: int,
    arms: int,
    known_mechanism: bool,
    measured_rule: bool,
    truncation: str | None = None,
) -> tuple[str, str]:
    """The support label of an EP curve and its reason (P1 plan 2.6).

    A fit reads ``supported`` when its configuration is one of :data:`EP_MEASURED` on an outcome
    type a study measured it on, and it departs from the measured composition in nothing.
    Otherwise it reads ``experimental``, with every reason that applies.

    Parameters
    ----------
    scale : {"difference", "log_ratio"}
        The contrast's scale.
    mode : {"fixed", "schedule", "cv"}
        The sieve size rule.
    target : {"curve", "projection"}
        ``"curve"`` for ``model=None``; ``"projection"`` when the estimand declared a model.
    outcome : {"binary", "continuous"}
        The outcome type: ``"binary"`` for a binomial outcome, ``"continuous"`` otherwise.
    declared_learner : bool
        Whether a declared final learner fitted the curve.
    weighted : bool
        Whether the fit has observation weights.
    clustered : bool
        Whether the fit has clusters.
    missing : bool
        Whether the fit has missing outcomes.
    by_arm : bool
        Whether the outcome regression is fitted per arm (``outcome_by_arm=True``).
    n_folds : int
        The realized outer folds of the nuisance fit's split, ``1`` for an in-sample fit. Below
        :data:`EP_MEASURED_FOLDS` the fit reads ``experimental``.
    arms : int
        The number of treatment arms.
    known_mechanism : bool
        Whether the design declares the treatment probabilities.
    measured_rule : bool
        Under a schedule, whether it is :func:`measured_schedule` (see
        :func:`follows_measured_schedule`); ignored for a fixed size or cross-validation.
    truncation : str or None, default None
        The sentences of :func:`cleverly._support.truncation_reason` when the pseudo-outcomes
        divide by a propensity truncated at a fixed bound narrower than the studies ran.

    Returns
    -------
    tuple of str
        The label, ``"supported"`` or ``"experimental"``, and its reason.
    """
    reasons = []
    if mode == "cv":
        reasons.append(
            "The sieve size is chosen by cross-validation, which the EP learner's theorems do "
            "not cover (arXiv:2402.01972v2, Section 5.1). F42 in docs/roadmap.md holds the "
            "missing argument."
        )
    if declared_learner:
        reasons.append(
            "The theorems cover empirical risk minimization over a declared convex class, and "
            "the package cannot check that this final learner is one (arXiv:2402.01972v2, "
            "Section 7.1). F42 in docs/roadmap.md holds the missing argument."
        )
    extras = [
        name
        for name, present in (
            ("observation weights", weighted),
            ("clusters", clustered),
            ("missing outcomes", missing),
            ("more than two arms", arms > 2),
            ("declared treatment probabilities", known_mechanism),
        )
        if present
    ]
    if extras:
        reasons.append(
            f"The EP curve with {' and '.join(extras)} is implemented and not measured by a study."
        )
    if not by_arm:
        reasons.append(
            "The fit pools the arms in one outcome regression, and the registered EP studies "
            "measure one outcome regression per arm (outcome_by_arm=True)."
        )
    if n_folds < 2:
        reasons.append(
            "The nuisances are fitted in sample, and the registered EP studies cross-fit."
        )
    elif n_folds < EP_MEASURED_FOLDS:
        reasons.append(
            f"The fit's split has {n_folds} folds; the registered EP studies measured no fewer "
            f"than {EP_MEASURED_FOLDS}."
        )
    if mode != "cv" and not declared_learner and (scale, mode, target) not in EP_MEASURED:
        if scale == "log_ratio" and mode == "fixed":
            reasons.append(
                "No registered study measures the log-ratio EP curve at a fixed size, and at a "
                "fixed size its debiasing does not solve the projection's efficient score."
            )
        else:
            reasons.append(
                "No registered study measures the EP curve with model=None at a fixed size: the "
                "ep-cate study measures a fixed size with a declared model, and the curve at a "
                "declared schedule."
            )
    if mode == "schedule" and not declared_learner and not measured_rule:
        reasons.append(
            "The registered EP studies measure one schedule, 3 + floor(log2(n / 1000)) terms "
            "per component (3, 4 and 5 at 1,000, 2,000 and 4,000 rows), and this declared "
            "schedule gives other sizes."
        )
    measured_outcomes = EP_MEASURED.get((scale, mode, target), {})
    if (
        mode != "cv"
        and not declared_learner
        and measured_outcomes
        and outcome not in measured_outcomes
    ):
        (measured_outcome, measured_by), *_ = measured_outcomes.items()
        reasons.append(
            f"The registered {measured_by} study measures this configuration on a "
            f"{measured_outcome} outcome only, and this outcome is {outcome}."
        )
    if truncation is not None:
        reasons.append(truncation)
    if reasons:
        return "experimental", " ".join(reasons)
    study = EP_MEASURED[(scale, mode, target)][outcome]
    if mode == "fixed":
        claim = (
            f"The registered {study} study measures the EP coefficients of a declared model at "
            f"a fixed size on a {outcome} outcome, the projection of the CATE onto the model's "
            "span; the curve has no interval."
        )
    else:
        claim = (
            f"The registered {study} study measures the EP curve at a declared sieve schedule "
            f"on a {outcome} outcome against the oracle learner of arXiv:2402.01972v2, "
            "Theorem 5, whose conditions C1 to C6 the user must judge; the curve has no interval."
        )
    claim += (
        " The studies ran Sieve.default's additive cosines (and Linear at a fixed size) on "
        "continuous modifiers at 1,000 to 4,000 rows; "
        "the sieve family, the modifiers, the law and n are not in the key, so another family "
        "(BSpline, Tensor, Indicators), another law or another n reads supported and rests on "
        "the theory alone."
    )
    return "supported", claim


def sieve_member(family: Any, size: int, modifiers: Modifiers) -> Any:
    """The member of ``size`` terms per component of the sieve family ``family``.

    Parameters
    ----------
    family : Basis
        The sieve family's largest member.
    size : int
        The size; 0 is the constant.
    modifiers : Modifiers
        The schema the member's level sets are read from.

    Returns
    -------
    Basis
        The truncated, resolved basis.
    """
    if size == 0:
        basis: Any = Constant()
    elif int(size) == int(family.max_size):
        basis = family
    else:
        basis = family.truncate(int(size))
    return resolve(basis, modifiers)


def size_refusal(size: int, family: Any, n: int) -> CapabilityError | None:
    """The refusal of a declared sieve size above the family's largest member, or ``None``.

    Parameters
    ----------
    size : int
        The declared size at ``n`` rows.
    family : Basis
        The sieve family's largest member.
    n : int
        The rows the size is declared for.

    Returns
    -------
    CapabilityError or None
        The refusal, which names the size and the family.
    """
    largest = int(family.max_size)
    if size <= largest:
        return None
    return _refuse(
        f"The sieve declares {size} terms per component at n = {n}, and its family "
        f"{family!r} has at most {largest}. Fitting the {largest}-term member would replace the "
        "declared size, which is the size the EP learner's rate claims name.",
        alternative=(
            f"Declare a size of at most {largest}, or a larger family "
            "(Sieve.default(..., max_size=...))."
        ),
    )


def _nests(basis: Any) -> bool:
    """Whether every truncation of ``basis`` computes its columns as ``basis`` does.

    A cosine's ``j``-th column, a linear term and an indicator are the same function, computed
    by the same operations, at every size; sums and products of such bases keep that.  A
    B-spline's truncation moves its knots, so its columns change with the size.
    """
    from ..bases import Additive, Cosine, Indicators, Interactions, Linear, Tensor

    # Exact types: a subclass may compute its columns differently at each size.
    kind = type(basis)
    if kind in (Constant, Linear, Cosine, Indicators):
        return True
    if kind is Additive:
        return all(_nests(component) for component in basis.bases)
    if kind is Tensor:
        return _nests(basis.left) and _nests(basis.right)
    if kind is Interactions:
        return _nests(basis.basis)
    return False  # BSpline (its knots move with the size), UserBasis and any other type


def _equal(left: Any, right: Any) -> bool:
    """``left == right`` as a plain truth value; ``False`` where the comparison cannot give one
    (a subclass field holding an array)."""
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def nested_columns(family: Any, member: Any) -> IntArray | None:
    """The positions of ``member``'s design columns in ``family``'s design, or ``None``.

    The positions exist when ``member`` is ``family`` itself, or when both are built from
    bases whose columns do not depend on the size (:func:`_nests`) and every term of
    ``member`` names a term of ``family``.  Then ``family.evaluate(frame)[:, positions]``
    equals ``member.evaluate(frame)`` bit for bit, because each column is computed by the
    same operations on the same values.

    Parameters
    ----------
    family : Basis
        The sieve family's largest member, resolved.
    member : Basis
        A member of the family, resolved.

    Returns
    -------
    ndarray or None
        Integer column positions, or ``None`` when the member must be evaluated itself.
    """
    terms = tuple(family.terms)
    if member is family or (type(member) is type(family) and _equal(member, family)):
        return np.arange(len(terms), dtype=np.intp)
    if not (_nests(family) and _nests(member)):
        return None
    position = {term: index for index, term in enumerate(terms)}
    if len(position) != len(terms):
        return None
    try:
        return np.asarray([position[term] for term in member.terms], dtype=np.intp)
    except KeyError:
        return None


class SieveDesigns:
    """The sieve family's design at one set of rows, from which each member's columns are read.

    Built only where two or more sizes are read on the same rows (the size step's folds and
    ``check`` under cross-validation); a single size evaluates its own member.  The family is
    evaluated once, on first use, and stored read-only; a member whose columns nest in it
    (:func:`nested_columns`) is read off those columns, any other member is evaluated
    itself.  If the family's evaluation raises, every member is evaluated itself, so a
    refusal names the member that today's per-size evaluation would have named.

    Parameters
    ----------
    family : Basis or None
        The resolved largest member, or ``None`` to evaluate every member itself.
    modifiers : Modifiers
        The modifier schema.
    frame : mapping
        The rows' modifier columns.
    """

    def __init__(self, family: Any, modifiers: Modifiers, frame: Any) -> None:
        self.family = family
        self.modifiers = modifiers
        self.frame = frame
        self._design: FloatArray | None = None
        self._unusable = False

    def at(self, member: Any) -> FloatArray:
        """The design of ``member`` at the rows.

        Parameters
        ----------
        member : Basis
            A resolved member of the family.

        Returns
        -------
        ndarray
            ``(n, k)`` design.
        """
        positions = (
            None if self._unusable or self.family is None else nested_columns(self.family, member)
        )
        if positions is not None and self._design is None:
            try:
                design = np.asarray(self.family.evaluate(self.frame, self.modifiers), dtype=float)
            except (CapabilityError, DataError):
                self._unusable = True
            else:
                # Every size reads this array; none may write into it.
                design.flags.writeable = False
                self._design = design
        if positions is None or self._design is None:
            return np.asarray(member.evaluate(self.frame, self.modifiers), dtype=float)
        if positions.size == self._design.shape[1] and np.array_equal(
            positions, np.arange(positions.size)
        ):
            return self._design
        # take, not fancy indexing: a[:, positions] is Fortran-ordered, and LAPACK and BLAS
        # may round a Fortran-ordered design differently from the C-ordered one evaluate gives.
        return self._design.take(positions, axis=1)


def read_only_pieces(pieces: _Pieces) -> _Pieces:
    """Return ``pieces`` with every array replaced by a read-only view.

    The inputs several sizes share: a size step that wrote into one would change every later
    size.  A view, so the nuisance fit's own arrays keep their flags.

    Parameters
    ----------
    pieces : _Pieces
        The debiasing inputs (:func:`nuisance_pieces`).

    Returns
    -------
    _Pieces
        The same values, read-only.
    """
    views: dict[str, Any] = {}
    for name in _PIECE_ARRAYS:
        view = np.asarray(getattr(pieces, name)).view()
        view.flags.writeable = False
        views[name] = view
    return replace(pieces, **views)


#: The array fields of :class:`_Pieces`.
_PIECE_ARRAYS = (
    "y",
    "treatment",
    "observed",
    "initial_observed",
    "initial_t",
    "initial_r",
    "weight",
    "rows",
)


class FitState:
    """What every sieve size reads off one nuisance fit: its rows, designs and pieces.

    Both the EP learner's size step and the EP rule learner's build one per nuisance fit.  The
    pieces are read on first use, after the first design, in the order a single size's curve
    reads them, and handed out as read-only views (:func:`read_only_pieces`).

    Parameters
    ----------
    reader : callable
        ``reader()`` returns the debiasing inputs of the nuisance fit.
    designs : SieveDesigns
        The sieve designs at the fit's rows.
    values : dict of str to ndarray
        The fit's modifier columns.
    width : float
        ``b - a``, the outcome range.
    """

    def __init__(
        self, reader: Callable[[], _Pieces], designs: SieveDesigns, values: Any, width: float
    ) -> None:
        self.reader = reader
        self.designs = designs
        self.values = values
        self.width = width
        self._pieces: _Pieces | None = None

    @property
    def pieces(self) -> _Pieces:
        """The debiasing inputs of the nuisance fit, read once."""
        if self._pieces is None:
            self._pieces = read_only_pieces(self.reader())
        return self._pieces


# ---------------------------------------------------------------- the estimator


def _refuse(text: str, alternative: str | None = None) -> CapabilityError:
    return CapabilityError(text, reason=RefusalReason.INVALID_DECLARATION, alternative=alternative)


@dataclass(frozen=True)
class _Pieces:
    """The arrays one EP fit reads from a nuisance fit, on the scaled outcome."""

    y: FloatArray
    treatment: FloatArray
    observed: FloatArray
    initial_observed: FloatArray
    initial_t: FloatArray
    initial_r: FloatArray
    weight: FloatArray
    rows: FloatArray
    pair: tuple[float, float]


def nuisance_pieces(
    data: CausalData,
    nuisance: Any,
    *,
    pair: tuple[float, float],
    g_bounds: tuple[float, float],
    alpha: float | str,
    missingness_bound: float | None = None,
) -> _Pieces:
    """Read the debiasing inputs of one EP fit off cross-fitted nuisances.

    The part (b) curve reads the nuisances of its projection TMLE, and the ``loss="ep"`` rule
    learner of part (c) reads the inner cross-fit of each outer training fold; both go through
    this function, so the two cannot diverge.

    Parameters
    ----------
    data : CausalData
        The rows the nuisances were fitted on.
    nuisance : NuisanceEstimates
        Cross-fitted nuisances of those rows, one out-of-fold prediction per row.
    pair : tuple of float
        The arm codes ``(t, r)``.
    g_bounds : tuple of float
        The truncation bounds of the treatment mechanism.
    alpha : float or "auto"
        The outcome bound of the logit fluctuation (``TMLE(alpha=...)``), which keeps the
        offset finite.
    missingness_bound : float or None
        The lower bound of the observation mechanism, read when the nuisances carry one.

    Returns
    -------
    _Pieces
        The arrays of the debiasing regression, on the scaled outcome.
    """
    floor = floor_source(data, nuisance, "effect_modification", alpha).at()
    shrunk = nuisance.outcome.started(floor)
    treatment = np.asarray(data.treatment, dtype=float)
    observed = np.asarray(data.observed, dtype=float)
    scaled = nuisance.scaler.scale(np.where(observed > 0.5, np.asarray(data.outcome), 0.0))
    y = np.clip(np.where(observed > 0.5, scaled, 0.0), 0.0, 1.0)
    g = np.asarray(nuisance.propensity.bounded(tuple(g_bounds)), dtype=float)
    missingness = (
        None if missingness_bound is None else nuisance.bounded_missingness(missingness_bound)
    )
    weight = np.zeros(data.n)
    for arm in pair:
        column = nuisance.propensity.column_for(arm)
        at = treatment == arm
        density = g[:, column]
        if missingness is not None:
            m = np.asarray(missingness, dtype=float)
            density = density * (m[:, column] if m.ndim == 2 else m)
        weight[at] = 1.0 / density[at]
    rows = np.asarray(data.weights, dtype=float)
    return _Pieces(
        y=y,
        treatment=treatment,
        observed=observed,
        initial_observed=np.asarray(shrunk.observed, dtype=float),
        initial_t=np.asarray(shrunk.arms[pair[0]], dtype=float),
        initial_r=np.asarray(shrunk.arms[pair[1]], dtype=float),
        weight=rows * weight,
        rows=rows,
        pair=(float(pair[0]), float(pair[1])),
    )


def _pieces(fit: Any) -> _Pieces:
    """Read the debiasing inputs off a projection TMLE's nuisances and resolved bounds."""
    config = fit.config
    return nuisance_pieces(
        fit.data,
        fit.nuisance,
        pair=tuple(fit.nuisance.effect_modification.pair),
        g_bounds=tuple(config.g_bounds),
        alpha=config.alpha,
        missingness_bound=float(config.missingness_bound),
    )


def curve_from_pieces(
    pieces: _Pieces,
    design: FloatArray,
    *,
    basis: Any,
    modifiers: Modifiers,
    scale: str,
    width: float,
    clip: bool,
    final_learner: Any = None,
    values: dict[str, np.ndarray] | None = None,
) -> tuple[EPCurve, Debiasing]:
    """Debias and fit the final stage at one sieve member (EPL Algorithms 2 and 3).

    Parameters
    ----------
    pieces : _Pieces
        The debiasing inputs (:func:`nuisance_pieces`).
    design : ndarray
        ``(n, k)`` the member's basis at the rows.
    basis : Basis
        The member, which the curve evaluates at new rows.
    modifiers : Modifiers
        The modifier schema.
    scale : {"difference", "log_ratio"}
        The contrast's scale.
    width : float
        ``b - a``, the outcome range.
    clip : bool
        Whether the curve clips its predictions to ``[-(b - a), b - a]``.
    final_learner : Any
        A declared final learner, or ``None`` for least squares on the basis: a regressor on
        the difference scale, a classifier with ``predict_proba`` on the log-ratio scale.
    values : dict of str to ndarray or None
        The modifier columns a declared final learner reads.

    Returns
    -------
    tuple
        The curve and its debiasing regression.
    """
    debiased = debias(
        y=pieces.y,
        treatment=pieces.treatment,
        observed=pieces.observed,
        initial_observed=pieces.initial_observed,
        initial_t=pieces.initial_t,
        initial_r=pieces.initial_r,
        weight=pieces.weight,
        design=design,
        pair=pieces.pair,
        scale=scale,
    )
    beta, learner = final_stage(
        debiased,
        design,
        pieces.rows,
        scale,
        learner=final_learner,
        values=values if final_learner is not None else None,
    )
    curve = EPCurve(
        basis=basis,
        modifiers=modifiers,
        scale=scale,
        terms=tuple(basis.terms),
        beta=beta,
        learner=learner,
        width=float(width),
        clip=clip,
    )
    return curve, debiased


@dataclass(frozen=True)
class DebiasingScores:
    """The weighted mean score of each debiasing feature, before and after the regression.

    Parameters
    ----------
    features : tuple of str
        One name per debiasing feature: ``(A)*<term>`` on the difference scale, and
        ``pair*<term>`` then ``t*<term>`` on the log-ratio scale.
    before : ndarray
        The score at the initial outcome regression.
    after : ndarray
        The score at the debiased one; the regression solves these equations.
    backend : str
        The dataframe backend of the producing fit's data, which :meth:`to_frame` emits in.
    """

    features: tuple[str, ...]
    before: FloatArray
    after: FloatArray
    backend: str = "pandas"

    @classmethod
    def of(cls, fit: EPFit, backend: str = "pandas") -> DebiasingScores:
        """The report of one EP fit.

        Parameters
        ----------
        fit : EPFit
            The fit.
        backend : str, default "pandas"
            The dataframe backend of the fit's data.

        Returns
        -------
        DebiasingScores
            Its debiasing scores.
        """
        terms = fit.curve.terms
        if fit.curve.scale == "difference":
            names = tuple(f"(A)*{term}" for term in terms)
        else:
            names = (*(f"pair*{term}" for term in terms), *(f"t*{term}" for term in terms))
        return cls(names, fit.debiasing.score_before, fit.debiasing.score_after, backend)

    @property
    def max_after(self) -> float:
        """The largest absolute score after the debiasing regression."""
        return float(np.max(np.abs(self.after))) if self.after.size else 0.0

    def to_frame(self) -> Any:
        """One row per feature, in the producing fit's backend.

        Returns
        -------
        dataframe
            The scores before and after.
        """
        from ..utils.frames import frame_from_dict

        return frame_from_dict(
            {"feature": np.asarray(self.features), "before": self.before, "after": self.after},
            backend=self.backend,
        )

    def __repr__(self) -> str:
        return f"DebiasingScores(features={len(self.features)}, max_after={self.max_after:.3g})"


@dataclass(frozen=True, eq=False)
class EPFit:
    """One EP fit: its nuisance fit, its debiasing, its final stage and its sieve record.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    nuisance_fit : TMLEResult
        The projection TMLE whose cross-fitted nuisances the EP fit read.  Its own targeted
        coefficients are not reported.
    estimator : EPEstimator
        The estimator, which :meth:`refit` reruns.
    curve : EPCurve
        The fitted curve.
    debiasing : Debiasing
        The debiasing regression at the chosen size.
    sieve : SieveRecord
        How the size was set.
    """

    data: CausalData
    nuisance_fit: Any
    estimator: EPEstimator
    curve: EPCurve
    debiasing: Debiasing
    sieve: SieveRecord

    @property
    def nuisance(self) -> Any:
        """The cross-fitted nuisances the EP fit read."""
        return self.nuisance_fit.nuisance

    @property
    def fitted_learners(self) -> Any:
        """The fitted fold learners under ``keep_learners=True``, else ``None``.

        The nuisance fit's learners and the final learner at the chosen size, under
        ``"all"`` (:class:`~cleverly.learners.kept.FittedLearners`).
        """
        return self.nuisance_fit.nuisance.fitted_learners

    @property
    def config(self) -> Any:
        """The resolved settings of the nuisance fit: bounds, folds, scaling."""
        return self.nuisance_fit.config

    @property
    def diagnostics(self) -> Any:
        """The nuisance fit's diagnostics: support and held-out nuisance fits."""
        return self.nuisance_fit.diagnostics

    def effect_curve(self) -> Any:
        """The fit as an :class:`~cleverly.effect_curves.EffectCurveResult`.

        Returns
        -------
        EffectCurveResult
            The curve, its in-sample predictions and its label.
        """
        return self.estimator._result(self)


class EPEstimator:
    """The EP learner of one conditional contrast, configured and refittable.

    Parameters
    ----------
    tmle_kwargs : dict
        The keyword arguments of the point nuisance fit, from the method.
    effect_modification : EffectModification
        The modifiers, scale and pair, with the sieve family's basis (the largest member).
    size : int, "cv", callable or tuple
        The sieve size rule, as :class:`cleverly.bases.Sieve` holds it.
    target : {"curve", "projection"}
        ``"curve"`` for ``model=None``; ``"projection"`` when the estimand declared a model.
    final_learner : Any
        A declared final learner, or ``None``: a regressor on the difference scale, a
        classifier with ``predict_proba`` whose ``fit`` names ``sample_weight`` on the
        log-ratio scale.
    identified_effect : Any
        The identified effect the fit came from.
    """

    def __init__(
        self,
        tmle_kwargs: dict[str, Any],
        effect_modification: EffectModification,
        size: Any,
        *,
        target: str,
        final_learner: Any = None,
        identified_effect: Any = None,
    ) -> None:
        self.tmle_kwargs = dict(tmle_kwargs)
        # Kept by this fit's own store; its nuisance TMLE runs as an engine of it.
        self.keep_learners = check_keep_learners(self.tmle_kwargs.pop("keep_learners", False))
        self.threads_per_fit = check_threads_per_fit(self.tmle_kwargs.get("threads_per_fit"))
        self.effect_modification = effect_modification
        self.size = size
        self.target = target
        self.final_learner = final_learner
        self.identified_effect = identified_effect

    # ------------------------------------------------------------ declarations

    @property
    def sieve(self) -> Sieve:
        """The sieve: the family's basis and the size rule."""
        return Sieve(self.effect_modification.basis, self.size)

    @property
    def mode(self) -> str:
        """``"fixed"``, ``"schedule"`` or ``"cv"``."""
        if isinstance(self.size, str):
            return "cv"
        if isinstance(self.size, int) and not isinstance(self.size, bool):
            return "fixed"
        return "schedule"

    def member(self, size: int) -> Any:
        """The sieve member of ``size`` terms per component, resolved against the modifiers.

        Parameters
        ----------
        size : int
            The size; 0 is the constant.

        Returns
        -------
        Basis
            The truncated basis.
        """
        return sieve_member(
            self.effect_modification.basis, size, self.effect_modification.modifiers
        )

    def sizes(self, n: int) -> tuple[int, ...]:
        """The sizes the fit tries at ``n`` rows.

        Parameters
        ----------
        n : int
            The sample size.

        Returns
        -------
        tuple of int
            ``1, ..., max_size`` under cross-validation; otherwise the declared size.
        """
        if self.mode == "cv":
            return tuple(range(1, int(self.effect_modification.basis.max_size) + 1))
        return (int(self.sieve.size_at(n)),)

    def _nuisance_kwargs(self, **changes: Any) -> dict[str, Any]:
        spec = self.effect_modification
        kwargs = {
            **self.tmle_kwargs,
            "estimands": (spec.target,),
            "reference": None,
            "effect_modification": EffectModification(
                Constant(),
                spec.modifiers,
                spec.scale,
                treatment=spec.treatment,
                reference=spec.reference,
            ),
        }
        kwargs.update(changes)
        return kwargs

    # ------------------------------------------------------------ fitting

    def check(self, data: CausalData) -> None:
        """Evaluate every sieve member on the rows, before any learner.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Raises
        ------
        CapabilityError
            If the data hold a missing treatment, baseline strata or an intermediate
            (R7-ep-mt, R7-ep-strata, R-ep-int), a log-ratio final learner lacks the weighted
            log loss (R-ep-learner-api), a fixed or scheduled size exceeds the family's largest
            member, or a basis reads an undeclared domain or level (R3).
        DataError
            If a row breaks the modifier schema, or a member is collinear on the rows.
        """
        refuse_design_estimator(data)
        data_refusal = effect_modification_ep_refusal(data)
        if data_refusal is not None:
            raise CapabilityError.from_refusal(data_refusal)
        if self.effect_modification.scale == "log_ratio" and self.final_learner is not None:
            learner_refusal = ratio_learner_refusal(self.final_learner)
            if learner_refusal is not None:
                raise CapabilityError.from_refusal(learner_refusal)
        frame = modifier_frame(data, tuple(self.effect_modification.modifiers.columns))
        sizes = self.sizes(data.n)
        designs = self._designs(frame, shared=len(sizes) > 1)
        for size in sizes:
            refusal = size_refusal(size, self.effect_modification.basis, data.n)
            if refusal is not None:
                raise refusal
            design = designs.at(self.member(size))
            if np.linalg.matrix_rank(design) < design.shape[1]:
                raise DataError(
                    f"the sieve member of size {size} is collinear on the rows of the modifiers "
                    f"({design.shape[1]} terms, rank {np.linalg.matrix_rank(design)})"
                )

    def _nuisance_engine(self, **changes: Any) -> Any:
        """The TMLE whose nuisances the EP step reads, at any fold count.

        The refusal of one split of two to four folds covers the TMLE's own estimates. The EP
        curve has its own correction, and its support label states its own fold count.
        """
        from .tmle import TMLE

        engine = TMLE(**self._nuisance_kwargs(**changes))
        engine._exempt_fold_floor = True
        return engine

    def _nuisances(self, data: CausalData, **changes: Any) -> Any:
        return self._nuisance_engine(**changes).fit(data).single()

    def _designs(self, frame: Any, *, shared: bool) -> SieveDesigns:
        """The sieve designs at the rows of ``frame``: the family shared across sizes when
        ``shared`` (two or more sizes read these rows), each member evaluated itself otherwise."""
        spec = self.effect_modification
        # Resolving the largest member can raise only for an Indicators with no levels, which
        # the public call refuses before any fit; and only under CV, where no size refusal fires.
        family = self.member(int(spec.basis.max_size)) if shared else None
        return SieveDesigns(family, spec.modifiers, frame)

    def _state(self, nuisance_fit: Any, *, shared: bool = False) -> FitState:
        """What every size's curve reads off ``nuisance_fit``, computed once."""
        columns = tuple(self.effect_modification.modifiers.columns)
        values = modifier_frame(nuisance_fit.data, columns)
        lower, upper = nuisance_fit.nuisance.scaler.unscale_levels(np.array([0.0, 1.0]))
        designs = self._designs(values, shared=shared)
        return FitState(lambda: _pieces(nuisance_fit), designs, values, float(upper - lower))

    def _curve_at(
        self, nuisance_fit: Any, size: int, state: FitState | None = None
    ) -> tuple[EPCurve, Debiasing]:
        """Debias and fit the final stage at ``size`` from the nuisances of ``nuisance_fit``.

        ``state`` is :meth:`_state` of ``nuisance_fit``, passed when several sizes read it.
        """
        if state is None:
            state = self._state(nuisance_fit)
        spec = self.effect_modification
        basis = self.member(size)
        design = state.designs.at(basis)
        curve, debiased = curve_from_pieces(
            state.pieces,
            design,
            basis=basis,
            modifiers=spec.modifiers,
            scale=spec.scale,
            width=state.width,
            clip=self.target == "curve" and spec.scale == "difference",
            final_learner=seed_unset(self.final_learner, self.tmle_kwargs.get("random_state")),
            values=state.values,
        )
        return curve, debiased

    def _cross_validate(
        self, data: CausalData, outer: Any, sizes: tuple[int, ...]
    ) -> tuple[int, tuple[float, ...], tuple[int, ...], tuple[str, ...]]:
        """EPL Algorithm 4 with the nuisances refitted inside each training fold."""
        from ..effect_curves import _pseudo_outcomes

        spec = self.effect_modification
        config = outer.config
        pseudo = _pseudo_outcomes(
            outer.nuisance,
            data,
            tuple(outer.nuisance.effect_modification.pair),
            g_bounds=tuple(config.g_bounds),
            missingness_bound=float(config.missingness_bound),
        )
        _, _, d_t, d_r = pseudo
        assignment = np.asarray(outer.nuisance.folds.assignment)
        weights = np.asarray(data.weights, dtype=float)
        frame = modifier_frame(data, tuple(spec.modifiers.columns))
        seeds: list[int] = []
        messages: list[str] = []
        base = self.tmle_kwargs.get("random_state")
        splits = [
            (int(fold), np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold))
            for fold in np.unique(assignment)
        ]

        def fit_fold(fold: int, train: Any) -> FoldPredictor:
            seed = refit_seed(base, fold)
            seeds.append(seed)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                inner = self._nuisances(
                    data.subset(train), n_folds=INNER_FOLDS, random_state=seed, split_plan=None
                )
            messages.extend(str(item.message) for item in caught)
            state = self._state(inner, shared=len(sizes) > 1)
            held_designs: list[tuple[Any, SieveDesigns]] = []

            def predict(size: int, held: Any) -> FloatArray:
                curve = self._curve_at(inner, size, state)[0]
                if curve.learner is not None:
                    return curve.predict(held)  # a declared learner reads no basis
                # cross_validated_risks passes one held-out mapping for every size of a fold.
                if not held_designs or held_designs[-1][0] is not held:
                    held_designs[:] = [(held, self._designs(held, shared=len(sizes) > 1))]
                return curve._predict(held, held_designs[-1][1].at(curve.basis))

            return predict

        risks = cross_validated_risks(splits, sizes, fit_fold, frame, d_t, d_r, spec.scale, weights)
        chosen = sizes[int(np.argmin(risks))]
        return chosen, risks, tuple(seeds), tuple(dict.fromkeys(messages))

    @fits_a_copy
    @keeps_learners
    @carries_threads
    @cost_checked()
    def fit(self, data: CausalData) -> EPFit:
        """Fit the nuisances, choose or read the size, debias and fit the final stage.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Returns
        -------
        EPFit
            The fit.
        """
        self.check(data)
        with draw(None, self):
            with engine_fit():
                outer = self._nuisances(data)
            sizes = self.sizes(data.n)
            risks: tuple[float, ...] = ()
            seeds: tuple[int, ...] = ()
            messages: tuple[str, ...] = ()
            if self.mode == "cv":
                with not_kept("EP size selection"):
                    chosen, risks, seeds, messages = self._cross_validate(data, outer, sizes)
            else:
                chosen = sizes[0]
            nuisance = "ratio" if self.effect_modification.scale == "log_ratio" else "final"
            with kept_as(nuisance=nuisance, role="final_learner"), in_sample():
                curve, debiased = self._curve_at(outer, chosen)
        record = SieveRecord(
            mode=self.mode,
            family=repr(self.effect_modification.basis),
            sizes=sizes,
            cv_risks=risks,
            chosen=int(chosen),
            inner_seeds=seeds,
            inner_warnings=messages,
        )
        return EPFit(data, outer, self, curve, debiased, record)

    def _planned_fits(self, data: CausalData, *, nominal: bool = False) -> PlannedFits:
        """The learner fits :meth:`fit` would make on ``data``, counted unfitted.

        The outer nuisances are the point TMLE's preview.  Under ``size="cv"`` each outer
        fold previews its inner TMLE on the fold's training rows, with ``INNER_FOLDS``
        folds and the seed :func:`refit_seed` gives the fold.  A declared final learner
        fits once per size in each such fold, then once at the chosen size.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        nominal : bool
            Count every fit at the learners' nominal counts, with no constant-fold skip, so
            the counts bound a fit of any data drawn like ``data``; the point TMLE's
            previews take the same switch.

        Returns
        -------
        PlannedFits
            The record.
        """
        from .._planned_fits import Count, PlanBuilder, count_learner, point_shapes
        from .._summary._learners import learner_name

        self.check(data)
        engine = self._nuisance_engine()
        outer = engine._planned_refit(data, nominal=True) if nominal else engine._planned_fits(data)
        why = (
            "drawn-data refits are counted at the final learner's nominal counts"
            if nominal
            else None
        )
        builder = PlanBuilder()
        builder.absorb(outer, lambda scope: scope)
        for name, value in outer.multipliers:
            builder.multiply(name, value)
        sizes = self.sizes(data.n)
        fixed = outer.folds == "realized"
        final = (
            None
            if self.final_learner is None
            else seed_unset(self.final_learner, self.tmle_kwargs.get("random_state"))
        )
        label = learner_name(self.final_learner)
        ratio = self.effect_modification.scale == "log_ratio"

        def curves(n: int, times: int) -> Count:
            if final is None or times == 0:
                return Count()
            if ratio:
                # The doubled data: labels 1 then 0, each row's pair in one group.
                target = np.concatenate([np.ones(n), np.zeros(n)])
                groups = np.concatenate([np.arange(n), np.arange(n)])
                return count_learner(
                    final, target, groups=groups, seed_fixed=fixed, nominal=nominal
                ).scaled(times)
            return count_learner(
                final, np.linspace(0.0, 1.0, n), seed_fixed=fixed, nominal=nominal
            ).scaled(times)

        selection = 0
        if self.mode == "cv":
            folds, _ = engine._plan_draws(data)[0]
            assignment = np.asarray(folds.assignment)
            base = self.tmle_kwargs.get("random_state")
            for fold in np.unique(assignment):
                train = np.flatnonzero(assignment != fold)
                inner_engine = self._nuisance_engine(
                    n_folds=INNER_FOLDS,
                    random_state=refit_seed(base, int(fold)),
                    split_plan=None,
                )
                rows = data.subset(train)
                inner = (
                    inner_engine._planned_refit(rows, nominal=True)
                    if nominal
                    else inner_engine._planned_fits(rows)
                )
                builder.absorb(
                    inner, lambda scope: f"{scope}, EP size step's inner TMLE, per outer fold"
                )
                selection += inner.total_fits
                count = curves(train.size, len(sizes))
                builder.add(
                    "final_learner",
                    "EP final learner at each size, per outer fold",
                    label,
                    count,
                    upper=why,
                )
                selection += count.fits
            builder.multiply("sieve sizes", len(sizes))
            builder.search("EP sieve sizes", len(sizes), False, selection)
        builder.add(
            "final_learner",
            "EP final learner at the chosen size",
            label,
            curves(data.n, 1),
            upper=why,
        )
        return builder.build(outer.folds, shape=point_shapes(data), threads=fit_threads(self))

    @nested
    def refit(self, data: CausalData, *, random_state: int | None = None) -> EPFit:
        """Run the whole fit again on ``data``, nuisances and size selection included.

        Parameters
        ----------
        data : CausalData
            The prepared data, usually a subset of the fit's rows.
        random_state : int or None
            The seed of the refit; ``None`` keeps this estimator's own.

        Returns
        -------
        EPFit
            The refit.
        """
        return self._refit_estimator(random_state).fit(data)

    def _planned_refit(
        self, data: CausalData, *, random_state: int | None = None, nominal: bool = False
    ) -> PlannedFits:
        """The learner fits :meth:`refit` would make on the same arguments, counted unfitted.

        ``nominal`` counts at the learners' nominal counts, as :meth:`_planned_fits` does.
        """
        return self._refit_estimator(random_state)._planned_fits(data, nominal=nominal)

    def _refit_estimator(self, random_state: int | None) -> EPEstimator:
        """The configured copy :meth:`refit` fits."""
        estimator = copy.copy(self)
        estimator.tmle_kwargs = dict(self.tmle_kwargs)
        if random_state is not None:
            estimator.tmle_kwargs["random_state"] = random_state
        # A refit on other rows cannot reuse a split plan realised on these rows.
        estimator.tmle_kwargs["split_plan"] = None
        # A refit keeps nothing: the result's learners are the reported fit's.
        estimator.keep_learners = False
        return estimator

    def with_basis(self, basis: Any) -> EPEstimator:
        """A copy whose sieve family is ``basis``, with the same size rule.

        Parameters
        ----------
        basis : Basis
            The new family.

        Returns
        -------
        EPEstimator
            The copy.
        """
        estimator = copy.copy(self)
        estimator.effect_modification = replace(self.effect_modification, basis=basis)
        return estimator

    # ------------------------------------------------------------ the result

    def _result(self, fit: EPFit) -> Any:
        from ..effect_curves import EffectCurveResult

        data = fit.data
        spec = self.effect_modification
        values = modifier_frame(data, tuple(spec.modifiers.columns))
        raw = fit.curve.raw(values)
        in_sample = fit.curve.predict(values)
        label, reason = ep_status(
            scale=spec.scale,
            mode=self.mode,
            target=self.target,
            outcome="binary" if str(data.family) == "binomial" else "continuous",
            declared_learner=self.final_learner is not None,
            weighted=bool(data.is_weighted),
            clustered=data.cluster is not None,
            missing=bool(np.any(np.asarray(data.observed) < 0.5)),
            by_arm=bool(self.tmle_kwargs.get("outcome_by_arm", False)),
            n_folds=int(fit.nuisance.folds.n_folds),
            arms=int(data.n_arms),
            known_mechanism=divides_by_declaration(data),
            measured_rule=self.mode != "schedule" or follows_measured_schedule(self.sieve, data.n),
            truncation=(
                None
                if divides_by_declaration(data)
                else truncation_reason(
                    [(tuple(fit.nuisance_fit.config.g_bounds), False)], float(data.effective_n)
                )
            ),
        )
        stem = (
            "conditional average treatment effect"
            if spec.scale == "difference"
            else "log conditional risk ratio"
        )
        given = ", ".join(spec.modifiers.columns)
        if self.target == "projection":
            sentence = (
                f"the projection of the {stem} given {given} onto the declared basis "
                f"({', '.join(fit.curve.terms)}), estimated by the EP learner"
            )
        elif self.final_learner is not None:
            sentence = (
                f"the {stem} given {given}, approximated within the declared final learner's class"
            )
        else:
            sentence = (
                f"the {stem} given {given}, approximated within the span of the sieve at its "
                f"chosen size ({fit.sieve.chosen} "
                f"{'term' if fit.sieve.chosen == 1 else 'terms'} per component)"
            )
        lower, upper = fit.nuisance.scaler.unscale_levels(np.array([0.0, 1.0]))
        clipped = float(np.mean(raw != in_sample)) if fit.curve.clip else 0.0
        learner = fit.curve.learner
        ratio_clipped = (
            float(np.mean(learner.clipped(_learner_input(values))))
            if isinstance(learner, RatioLearner)
            else 0.0
        )
        result = EffectCurveResult(
            estimand_name="cate" if spec.scale == "difference" else "log_crr",
            modifiers=spec.modifiers,
            model=fit.curve,
            scale=spec.scale,
            in_sample=in_sample,
            target_sentence=sentence,
            inference_status="no_interval",
            status=label,
            status_reason=reason,
            lower_bound=float(lower),
            upper_bound=float(upper),
            backend=str(data.backend),
            identified_effect=self.identified_effect,
            provenance=getattr(fit.nuisance_fit, "provenance", None),
            fit=fit,
            fitted_method="ep",
            sieve=fit.sieve,
            clipped_share=clipped,
            ep_clipped_share=ratio_clipped,
        )
        # The outer nuisance fit's warnings (positivity, convergence, weighting) are the EP
        # curve's own; the inner refits' stay on the sieve record.
        attach(result, getattr(fit.nuisance_fit, "fit_warnings", ()))
        register = getattr(self.identified_effect, "_register_curve", None)
        if register is not None:
            register(result.in_sample)
        return result


def refit_seed(base: int | None, fold: int) -> int:
    """The seed of fold ``fold``'s inner refit in the sieve-size cross-validation.

    Parameters
    ----------
    base : int or None
        The seed of the fit whose folds are cross-validated.
    fold : int
        The cross-validation fold, counted from 0.

    Returns
    -------
    int
        A seed in ``[0, 2**32 - 1]``.
    """
    entropy = [0 if base is None else int(base), 1_000_003, fold]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])
