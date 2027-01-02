r"""The value of a treatment rule learned inside each training fold.

A :class:`~cleverly.interventions.Rule` is a *known* function of the covariates, and a rule
learned from the analysis sample is refused there.  This module holds
the one learned-rule target the package estimates instead.  The target is data-adaptive.
The fold-evaluated report (``TMLE(cv_evaluation=True)``) targets

.. math::

    \tilde\psi_{0n} = \frac1V \sum_{v=1}^V \Psi_{d_{nv}}(P_0),

where :math:`d_{nv}` is the rule learned on the training rows of outer fold :math:`v`, and the
stacked report (``cv_evaluation=False``) targets
:math:`\tilde\psi^{s}_{0n} = \sum_v (W_v / W)\,\Psi_{d_{nv}}(P_0)`, with :math:`W_v` the weight
mass of validation fold :math:`v` (its row count without weights) and :math:`W` their sum.  The
two coincide at equal masses.  The
default rule is the plug-in rule
:math:`d_{nv}(w) = \arg\max_a \bar Q_{nv}(a, w)` of the outcome regression
:math:`\bar Q_{nv}` fitted on those rows, over every arm of the treatment, with a tie
assigned to the lowest arm code (polle, Nordland and Holst 2026).  At two arms it is
:math:`\mathbb 1\{\bar Q_{nv}(1, w) - \bar Q_{nv}(0, w) > 0\}`, and at more than two arms
(X11 (d)) it is the argmax over all of them.  ``LearnedRule(loss="blip")`` and
``LearnedRule(loss="weighted_classification")`` learn it with a declared learner from a doubly
robust pseudo-outcome instead (Luedtke and van der Laan 2016, *International Journal of
Biostatistics*, Sections 4.1 to 4.3), and ``LearnedRule(loss="ep", modifiers=...)`` from the EP
curve of the conditional effect given the declared modifiers (van der Laan, Carone and Luedtke,
arXiv:2402.01972v2; P1 part (c)), which :mod:`cleverly.interventions._rule_learners` fits.
The three losses are binary, so they refuse a treatment with more than two arms (X11 (d2)).  Van der
Laan and Luedtke (2015), Section 7 and Appendix B, define the target and its cross-validated
TMLE for any rule learned on the training rows, and polle's Algorithm 4 (Nordland and Holst
2026) gives the stacked weighting :math:`n_v / n`.  The estimator reuses the
regime fluctuation with one pooled :math:`\varepsilon`, and either the fold-evaluated report
with the cross-validated variance or the stacked report with the curve centred at the pooled
estimate.  This module adds the fold-local rule, the result record, the mean over a fixed
number of splits (:func:`mean_over_splits`) and the refusals.  No new submodel, fluctuation or
influence curve enters.  Known regimes declared beside the rule (X11 (c)) are more columns of
the same regime set, and a contrast's curve is the difference of the two columns' curves.
With a binary intermediate (``intermediate=``, X11 (j)) each level :math:`z` learns its own
plug-in fold rules :math:`d^z_{nv}(w) = \arg\max_a \bar Q_{nv}(a, z, w)` and targets
:math:`V^{-1}\sum_v E_0\bar Q_0(d^z_{nv}(W), z, W)` with the shipped controlled-direct-effect
covariate; both rule learners refuse there (X11 (j2)).
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ..exceptions import CapabilityError, DataError, Refusal, RefusalReason
from ..learners.crossfit import LEARNED_RULE_IN_SAMPLE
from ._rule_learners import InnerFit, inner_seed, rule_learner_pairs, rule_learner_treat
from .base import RegimeSet

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._support import Support
    from ..data.causal_data import CausalData
    from ..estimators._nuisance import NuisanceEstimates
    from ..inference.fold_covariance import PairFitError
    from ..inference.influence import ParameterEstimate
    from ..inference.regret import FoldSpread
    from ..learners.crossfit import Folds

__all__ = [
    "BLIP_QUANTILE_LEVELS",
    "CONTRAST_TARGETS",
    "EP_OPTIMAL_MODIFIERS_REFUSAL",
    "EP_RULE_MODIFIER_REFUSAL",
    "LEARNED_RULE_ARM_REMEDY",
    "LEARNED_RULE_CONFIGURATION",
    "LEARNED_RULE_EVALUE_REFUSAL",
    "LEARNED_RULE_REMEDY",
    "LEARNED_RULE_TILT_REFUSAL",
    "LOSSES",
    "NATURAL_COURSE_TARGET",
    "OPTIMAL_CONTRAST_TARGET",
    "OPTIMAL_REPLAY_TARGET_KIND",
    "OPTIMAL_RULE_DOUBLY_ROBUST_NU2",
    "OPTIMAL_RULE_TARGET",
    "OPTIMAL_TARGET_KIND",
    "RULE_CLASS",
    "SCHEMES",
    "TARGET_KIND",
    "FrozenLearnedRule",
    "LearnedRule",
    "LearnedRuleRecord",
    "LearnedRuleSplit",
    "adjustment_columns",
    "check_ep_rule_sieve",
    "check_fold_rules",
    "check_pair_rules",
    "fold_rules",
    "freeze_learned_rule",
    "frozen_data_refusal",
    "frozen_level_refusal",
    "frozen_rule_replay",
    "frozen_rules_in_place",
    "has_comparator",
    "in_sample_learner_condition",
    "learned_rule_benchmark_refusal",
    "learned_rule_configuration_refusal",
    "learned_rule_estimands",
    "learned_rule_pairs",
    "learned_rule_record",
    "learned_rule_retarget_refusal",
    "learned_rule_scheme_refusal",
    "learned_rule_split",
    "learned_rule_splits_refusal",
    "learned_rule_treat",
    "mean_over_splits",
    "natural_course_intermediate_refusal",
    "natural_course_of",
    "optimal_rule_requested",
    "pair_rules",
    "realized_arms",
    "refuse_learned_rule_composition",
    "reports_optimal_rule",
    "rule_inputs",
    "stacked_fold_estimates",
    "whole_pair_rules",
    "without_fold_covariance",
]

#: The loss of each rule learner, the ``loss=`` of :class:`LearnedRule`.
LOSSES: tuple[str, ...] = ("plug_in", "blip", "weighted_classification", "ep")

#: The rule class of each loss, in words.  The record quotes the one of its fit.  For the
#: pseudo-outcome losses, which read two arms only, ``1`` and ``0`` stand for the higher and
#: the lower of the two sorted arm codes.
_TIE = "where 1 is the higher arm code and 0 the lower; a tie assigns the lower arm code"
_PSEUDO = (
    "the doubly robust blip pseudo-outcome D = (2A - 1) / g(A | W) (Y - Qbar(A, W)) + "
    "Qbar(1, W) - Qbar(0, W) of each training row, on the scaled outcome, with Qbar and g "
    "from a 5-fold cross-fit inside the training rows (one fold per cluster when they hold "
    "fewer than 5 clusters) and g truncated at the fit's resolved g_bounds, resolved at the "
    "full sample's effective size, the value result.config records"
)
_WEIGHTED = (
    "Under weights= every fit inside the training rows is weighted, so the rule is the rule "
    "of the weighted population"
)
RULE_CLASS: dict[str, str] = {
    "plug_in": (
        "the plug-in rule argmax_a Qbar_v(a, W) of the outcome regression fitted on the "
        "training rows of each outer fold, over every arm of the treatment, where a tie "
        "between two or more arms assigns the lowest of their arm codes. At two arms it is "
        f"1{{Qbar_v(1, W) - Qbar_v(0, W) > 0}}, {_TIE}. Under weights= the regression is the "
        "weighted one, so the rule is the plug-in rule of the weighted population"
    ),
    "blip": (
        "the rule 1{b_v(W) > 0} of the declared learner b_v, a regression of "
        f"{_PSEUDO} on W, fitted on the training rows of each outer fold, {_TIE}. {_WEIGHTED}"
    ),
    "weighted_classification": (
        "the rule 1{P_v(D > 0 | W) > 1/2} of the declared classifier P_v of the sign of "
        f"{_PSEUDO}, fitted on the training rows of each outer fold with sample weights |D|, "
        f"{_TIE}. {_WEIGHTED}"
    ),
    "ep": (
        "the rule 1{theta_v(V) > 0} of the EP curve theta_v of the blip given the declared "
        "modifiers V (van der Laan, Carone and Luedtke, arXiv:2402.01972v2, a preprint), fitted "
        f"on the training rows of each outer fold, {_TIE}. The curve is the offset-logistic "
        "debiasing of the outcome regression along (2A - 1) phi_k(V), weighted by 1 / g(A | W), "
        "then least squares of the debiased blip on phi_k(V), with Qbar and g from a 5-fold "
        "cross-fit inside the training rows (one fold per cluster when they hold fewer than 5 "
        "clusters) and g truncated at the fit's resolved g_bounds. Under the default sieve, "
        "additive cosines of the continuous modifiers and indicators of the categorical ones, "
        "the size k is chosen by cross-validation of the one-step risk over the inner folds, "
        "with the nuisances refitted inside each inner training fold; a declared size or "
        f"schedule is read instead. {_WEIGHTED}"
    ),
}

#: What the reported value is under each report, keyed by :attr:`LearnedRuleSplit.scheme`.
#: The record and the summary quote it.
TARGET_KIND: dict[str, str] = {
    "fold_evaluated": "fold-average data-adaptive value",
    "stacked": "fold-mass-weighted data-adaptive value",
    "in_sample": "full-sample data-adaptive value",
}

#: The target that names the value of the optimal rule (X11 (f)).  A learned-rule fit reports
#: it in place of ``ey_learned_rule`` when ``estimands=`` names it, and then reports nothing
#: else.  The arithmetic is the learned-rule fit's, so the point and standard error are equal;
#: the interval adds the allowance for regret (:mod:`cleverly.inference.regret`).
OPTIMAL_RULE_TARGET = "ey_optimal_rule"

#: What the reported value is when the fit targets the value of the optimal rule.  It is
#: one fixed parameter under every report, so it does not depend on the scheme.
OPTIMAL_TARGET_KIND = "value of the optimal rule, a fixed parameter"

#: What the reported value is on a frozen-rule replay of a fit of the value of the optimal
#: rule (as ``refute`` subsets and the bootstrap build).  It keeps the estimand's name, so
#: that the estimates match, but its rules are fixed and learn nothing.
OPTIMAL_REPLAY_TARGET_KIND = (
    "replay of the frozen fold rules of a fit of the value of the optimal rule"
)

#: The three schemes of a learned-rule fit, the values of :attr:`LearnedRuleSplit.scheme`:
#: the two reports of a cross-fitted fit, and the in-sample fit of one rule learned on
#: every row (``cross_fit=False``), whose target is the value of that full-sample rule.
SCHEMES: tuple[str, ...] = tuple(TARGET_KIND)

#: The quantile levels of the top-two gap and of a rule learner's score that the record
#: keeps for each fold.
BLIP_QUANTILE_LEVELS: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)

#: The configuration that fits the learned-rule value.  Every refusal whose remedy is a
#: configuration names it, and ``tests/unit/test_learned_rule_refusals.py`` fits it.  Either
#: report fits, so the requirement names neither ``cv_evaluation`` value.  Its last clause
#: names the fold-evaluated report, because the default is the stacked report, which no
#: registered study covers.
LEARNED_RULE_CONFIGURATION = (
    "cross_fit=True on the engine, or CrossFitting(enabled=True) on the method, with n_folds "
    "of at least 2 and n_bootstrap=0 (Inference(n_bootstrap=0) on the method); "
    "cv_evaluation=True on the engine (CrossFitting(fold_evaluation=True) on the method) "
    "gives the fold-evaluated report that the registered studies cover"
)

#: The way out of a shared refusal that a drawn split raises.  The shared remedy is a bare
#: in-sample fit, and on a learned-rule fit that changes the target to the value of the
#: full-sample rule (X11 (a)), so this remedy names the change.
LEARNED_RULE_REMEDY = LEARNED_RULE_IN_SAMPLE

#: The way out of the arm minimum on a learned-rule fit.  The in-sample fit changes the
#: target, so the remedy that keeps the cross-fitted target comes first: more units at the
#: rare arm.  A one-unit arm gives no sound fit under either scheme.
LEARNED_RULE_ARM_REMEDY = f"collect more observations at the rare arm, or {LEARNED_RULE_IN_SAMPLE}"

#: The reason every sensitivity analysis of a learned-rule fit shares.  Each analysis
#: appends the roadmap row that holds its own missing work.
_LEARNED_RULE_TARGET = (
    "this sensitivity analysis of the learned-rule value is not implemented. The target is the "
    "value of the rules the fit learned, and a refit relearns them, so a refitted or perturbed "
    "fit estimates a different target"
)


def rule_inputs(rule: LearnedRule, covariates: Sequence[str]) -> tuple[str, ...]:
    """Return the covariates among ``covariates`` that the learned rule reads.

    Every loss but ``"ep"`` learns from the outcome regression or a pseudo-outcome given every
    adjustment covariate, so its rules read each one.  ``loss="ep"`` reads its ``modifiers``
    only.

    Parameters
    ----------
    rule : LearnedRule
        The declared rule.
    covariates : sequence of str
        Adjustment covariates, named as the fit's ``adjustment`` names them.

    Returns
    -------
    tuple of str
        The covariates the rule reads, in the order of ``covariates``.
    """
    if rule.loss != "ep":
        return tuple(covariates)
    modifiers = set(rule.modifiers.columns)
    return tuple(name for name in covariates if name in modifiers)


def learned_rule_benchmark_refusal(read: Sequence[str]) -> Refusal:
    """Return why a benchmark that drops covariates the learned rules read is refused.

    With the dropped covariates observed, the value of rules that read them is, on the short
    model, the value of the rules averaged over the dropped covariates given the rest, which
    is another target.  The benchmark reads the long and short fits as one functional under
    Assumption 2 and Theorem 2 of Chernozhukov et al. (arXiv:2112.13398v6, Sec 3.1), which
    need the functional at the short regression to read the remaining covariates only.

    Parameters
    ----------
    read : sequence of str
        The named covariates that the rules read, at least one.

    Returns
    -------
    Refusal
        An ``INVALID_DECLARATION`` record.
    """
    names = ", ".join(repr(name) for name in read)
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"benchmark refits the model without {names}, and this fit's learned rules read "
        f"{'it' if len(read) == 1 else 'them'}, so the short model would estimate another "
        "target: the value of the rules averaged over the dropped covariates given the rest, "
        "not the value of the rules. The benchmark compares two fits of one parameter.",
        alternative=(
            "Benchmark covariates the rules do not read: fit LearnedRule(loss='ep', "
            "modifiers=...) with modifiers that exclude them, or benchmark the value of the "
            "optimal rule (OptimalRuleValue), whose gains are uniform over rules of the "
            "remaining covariates."
        ),
    )


#: Why the E-value refuses a learned-rule fit.  No E-value of a regime contrast ships.
LEARNED_RULE_EVALUE_REFUSAL = (
    f"{_LEARNED_RULE_TARGET}. An E-value reads an arm contrast, and no bound maps a "
    "learned-rule contrast to one (F27 in docs/roadmap.md)"
)

#: Why the missingness tilt refuses a learned-rule fit, which refuses missing outcomes.
LEARNED_RULE_TILT_REFUSAL = (
    f"{_LEARNED_RULE_TARGET}. A learned-rule fit refuses missing outcomes before any "
    "learner, so it has no observation mechanism to tilt (F27 in docs/roadmap.md)"
)

_X11 = "X11 ({part}) in docs/roadmap.md"
_F27 = "F27 in docs/roadmap.md"

#: Why ``nu2_estimator="doubly_robust"`` refuses the bound of the optimal value with an
#: estimated mechanism (X11 (n2)).  With every mechanism known the estimate is exact and runs.
OPTIMAL_RULE_DOUBLY_ROBUST_NU2 = Refusal(
    RefusalReason.INFERENCE_GAP,
    "nu2_estimator='doubly_robust' on the bound of the value of the optimal rule with an "
    "estimated mechanism: the side the rule's value pushes reads the setting's nu^2_sup, the "
    "mean over W of the largest second moment over arms. A doubly robust estimate scores the "
    "arm at which the setting's second moment is largest under the estimated mechanism. Where "
    "two arms tie at that maximum, as at every row of a balanced randomized design, the "
    "estimated choice has no limit, so the estimate has no limiting influence curve. Near a "
    "tie it falls short of nu^2_sup by the regret of that choice, which is negligible only "
    "under a margin condition on the mechanism, an assumption the fit cannot check (F27 in "
    "docs/roadmap.md).",
    alternative=(
        "Pass nu2_estimator='auto', which reads the plug-in nu^2_sup for the point bound "
        "and the doubly robust majorant M_K >= nu^2_sup, which has a curve, for that side's "
        "limit. Without an intermediate, supplying the known treatment mechanism "
        "(treatment_probabilities=) makes the doubly robust estimate exact. With an "
        "intermediate its mechanism is always estimated, so 'auto' is the only route."
    ),
    roadmap="F27",
)


def reports_optimal_rule(result: Any) -> bool:
    """Whether a fitted result reports the value of the optimal rule (X11 (f)).

    Parameters
    ----------
    result : TMLEResult
        A fitted result.

    Returns
    -------
    bool
        ``True`` when the result's learned-rule record names :data:`OPTIMAL_RULE_TARGET`.
    """
    extra = getattr(result, "extra", None) or {}
    return getattr(extra.get("learned_rule"), "estimand", None) == OPTIMAL_RULE_TARGET


#: The estimator call that takes a fixed rule, the alternative of a learned-rule refusal that
#: a fixed rule does not meet.
_FIXED_RULE = "TMLE(interventions=[Rule(..., rule_kind='known')])"


def _gap(condition: str, alternative: str, roadmap: str) -> Refusal:
    """An ``IMPLEMENTATION_GAP`` record of the learned-rule refusal table.

    Parameters
    ----------
    condition : str
        The sentences that state the failed condition.
    alternative : str
        The sentence that names a working call.
    roadmap : str
        The ``docs/roadmap.md`` id that tracks the missing capability.

    Returns
    -------
    Refusal
        The record.
    """
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP, condition, alternative=alternative, roadmap=roadmap
    )


@dataclass(frozen=True)
class LearnedRule:
    """Declare the rule whose fold-average value a fit estimates.

    The rule is learned inside each outer training fold.  ``loss=`` picks how the rule is
    learned:

    - ``"plug_in"``, the default: the plug-in rule of the fit's own outcome regression,
      ``d_v(w) = argmax_a Qbar_v(a, w)`` over every arm, where ``Qbar_v`` is fitted on the
      training rows of fold ``v`` and a tie between arms assigns the lowest arm code.  At
      two arms it is ``1{Qbar_v(1, w) - Qbar_v(0, w) > 0}``.  It needs no learner beyond
      the outcome regression and no fit beyond the cross-fitted nuisances.
    - ``"blip"``: ``learner`` regresses a doubly robust blip pseudo-outcome on the
      covariates, and the rule treats where the fitted blip is positive.
    - ``"weighted_classification"``: ``learner`` classifies the sign of the same
      pseudo-outcome with its absolute value as the sample weight, and the rule treats where
      the fitted probability of a positive sign exceeds one half.
    - ``"ep"``: the EP learner (van der Laan, Carone and Luedtke, arXiv:2402.01972v2, a
      preprint) fits the curve of the conditional effect given the declared ``modifiers``
      from the same inner nuisances, and the rule treats where the curve is positive.
      ``sieve`` sets its basis and size, by default additive cosines of the continuous
      modifiers and indicators of the categorical ones with the size chosen by
      cross-validation; ``learner`` is an optional final regressor in place of least squares
      on the sieve.  The rule reads the modifiers only.

    The three losses that learn from the pseudo-outcome's nuisances read a binary treatment:
    ``1`` and ``0`` stand for the higher and the lower of the two sorted arm codes, a tie
    assigns the lower one, and a treatment with more than two arms refuses them (X11 (d2)).

    The pseudo-outcome of a training row is
    ``(2A - 1) / g(A | W) (Y - Qbar(A, W)) + Qbar(1, W) - Qbar(0, W)``, with ``Qbar`` and
    ``g`` from a 5-fold cross-fit inside the training rows that uses the fit's own outcome
    and treatment learners (Luedtke and van der Laan 2016, *International Journal of
    Biostatistics*, Sections 4.1 to 4.3).

    The object has no ``density`` method, so it never enters ``interventions=`` as a known
    regime.  Pass it as ``TMLE(learned_rule=LearnedRule())`` or
    ``LearnedRuleValue(rule=LearnedRule())``.  Known regimes passed beside it,
    ``TMLE(learned_rule=LearnedRule(), interventions=[Static(1)])``, are reported with their
    contrasts against the learned rule.

    Parameters
    ----------
    name : str
        The label that the reported parameter carries, as in
        ``ey_learned_rule[learned rule]``.
    loss : {"plug_in", "blip", "weighted_classification", "ep"}
        How the rule is learned.
    learner : object or None
        The rule learner of ``loss="blip"``, a regressor, or of
        ``loss="weighted_classification"``, a classifier whose ``fit`` takes
        ``sample_weight``.  For ``loss="ep"``, an optional final regressor of the EP curve.
        It is a template, cloned for each fold.  ``None`` for ``loss="plug_in"``, which
        refuses a learner.
    modifiers : Modifiers or None
        For ``loss="ep"``, required: the declared modifiers
        (:class:`cleverly.bases.Modifiers`), adjustment columns with declared domains and
        levels, that the curve and the rule read.  Every other loss refuses it.
    sieve : Sieve or None
        For ``loss="ep"``, the declared sieve (:class:`cleverly.bases.Sieve`), or ``None``
        for ``Sieve.default(modifiers)``, whose size is chosen by cross-validation.  Every
        other loss refuses it.
    fold_covariance : bool
        Whether a cross-fitted fit of at least three folds also learns the rule without each
        pair of folds, ``V (V - 1) / 2`` more fits, and adds the covariance between folds to
        the variance.  The rule of one fold is learned on the rows of every other fold, so
        the folds are not independent, and where effects are small the variance without that
        covariance is too small.  ``False`` skips the fits and leaves the covariance out.

    Raises
    ------
    DataError
        If ``name`` is empty, ``loss`` is not one of the four, or ``fold_covariance`` is not
        a boolean.
    CapabilityError
        If ``learner`` does not suit ``loss``: a learner for the plug-in rule, no learner
        for the blip or weighted classification, a classifier for the blip or the EP curve, a
        regressor for weighted classification, a classifier without ``sample_weight``, or a
        ``SuperLearner`` whose task or clip contradicts the loss; or if ``modifiers`` or
        ``sieve`` is missing where ``loss="ep"`` needs it or given where another loss reads
        none.

    See Also
    --------
    cleverly.LearnedRuleValue : The typed estimand that holds this rule.
    cleverly.interventions.Rule : A known rule, fixed before the fit.

    Examples
    --------
    >>> from cleverly.interventions import LearnedRule
    >>> LearnedRule().name
    'learned rule'

    A blip rule learned by a linear regression on the covariates:

    >>> from sklearn.linear_model import LinearRegression
    >>> LearnedRule(loss="blip", learner=LinearRegression()).loss
    'blip'

    A rule learned from the EP curve of the effect given one modifier with a declared domain:

    >>> from cleverly.bases import Modifiers
    >>> rule = LearnedRule(loss="ep", modifiers=Modifiers(["age"], domains={"age": (18, 90)}))
    >>> rule.modifiers.columns
    ('age',)
    """

    name: str = "learned rule"
    loss: str = field(default="plug_in", kw_only=True)
    learner: Any = field(default=None, kw_only=True)
    modifiers: Any = field(default=None, kw_only=True)
    sieve: Any = field(default=None, kw_only=True)
    fold_covariance: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise DataError(f"LearnedRule name= must be a non-empty string; got {self.name!r}")
        if self.loss not in LOSSES:
            raise DataError(f"LearnedRule loss= must be one of {list(LOSSES)}; got {self.loss!r}")
        if not isinstance(self.fold_covariance, bool):
            raise DataError(
                f"LearnedRule fold_covariance= must be True or False; got {self.fold_covariance!r}"
            )
        refusal = _ep_declaration_refusal(self.loss, self.modifiers, self.sieve)
        if refusal is None:
            refusal = _learner_refusal(self.loss, self.learner)
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)


def _ep_declaration_refusal(loss: str, modifiers: Any, sieve: Any) -> Refusal | None:
    """The refusal of ``modifiers=`` or ``sieve=`` that does not suit ``loss``, or ``None``."""
    from ..bases import Modifiers, Sieve

    def invalid(condition: str, alternative: str) -> Refusal:
        return Refusal(RefusalReason.INVALID_DECLARATION, condition, alternative=alternative)

    if loss != "ep":
        named = [
            name
            for name, value in (("modifiers=", modifiers), ("sieve=", sieve))
            if value is not None
        ]
        if not named:
            return None
        return invalid(
            f"LearnedRule(loss={loss!r}) takes no {' or '.join(named)}. Only the EP rule "
            "learner (loss='ep') reads declared modifiers and a sieve; this loss reads every "
            "covariate.",
            f"Drop {' and '.join(named)}, or pass loss='ep' to learn the rule from the EP "
            "curve given the modifiers.",
        )
    if not isinstance(modifiers, Modifiers):
        return invalid(
            "LearnedRule(loss='ep') needs modifiers=, a cleverly.bases.Modifiers that declares "
            "the columns the EP curve and the rule read, with a domain for each continuous "
            f"column and the levels of each categorical one; got {modifiers!r}.",
            "Pass modifiers=Modifiers([...], domains={...}, levels={...}).",
        )
    if sieve is not None and not isinstance(sieve, Sieve):
        return invalid(
            f"LearnedRule(loss='ep') sieve= takes a cleverly.bases.Sieve; got {sieve!r}.",
            "Pass sieve=Sieve(basis, size=...), or drop it for Sieve.default(modifiers).",
        )
    return None


def _learner_refusal(loss: str, learner: Any) -> Refusal | None:
    """The refusal of a rule learner that does not suit ``loss``, or ``None``."""
    from ..learners._fitting import estimator_type
    from ..learners.library import _validate_learner
    from ..learners.super_learner import SuperLearner

    def invalid(condition: str, alternative: str) -> Refusal:
        return Refusal(RefusalReason.INVALID_DECLARATION, condition, alternative=alternative)

    if loss == "plug_in":
        if learner is None:
            return None
        return invalid(
            "LearnedRule(loss='plug_in') takes no learner=. The plug-in rule reads the fit's "
            "own outcome regression, so a rule learner has no role in it.",
            "Drop learner=, or pass loss='blip' or loss='weighted_classification' to learn "
            "the rule with it.",
        )
    if loss == "ep":
        if learner is None:
            return None
        _validate_learner(learner, "LearnedRule learner=", optional=False)
        super_task = learner.task if isinstance(learner, SuperLearner) else None
        if estimator_type(learner) == "classifier" or super_task == "classification":
            return invalid(
                "LearnedRule(loss='ep') takes an optional final regressor of the EP curve, a "
                f"real-valued conditional effect, and {type(learner).__name__} is a classifier.",
                "Drop learner= for least squares on the sieve, or pass a regressor.",
            )
        if isinstance(learner, SuperLearner) and learner.clip is not None:
            return invalid(
                "LearnedRule(loss='ep') fits a conditional effect that takes both signs, and "
                f"this SuperLearner clips its predictions to {learner.clip}, which would move "
                "the sign of the curve.",
                "Pass a SuperLearner with clip=None, or drop learner=.",
            )
        return None
    if learner is None:
        return invalid(
            f"LearnedRule(loss={loss!r}) needs learner=, the model that learns the rule from "
            "the pseudo-outcome. No default applies, because the default nuisance library "
            "clips its predictions to [0, 1] and the blip takes negative values.",
            "Pass learner=, such as LinearRegression() for loss='blip' or "
            "LogisticRegression() for loss='weighted_classification'.",
        )
    _validate_learner(learner, "LearnedRule learner=", optional=False)
    super_task = learner.task if isinstance(learner, SuperLearner) else None
    if loss == "blip":
        if estimator_type(learner) == "classifier" or super_task == "classification":
            return invalid(
                "LearnedRule(loss='blip') regresses a real-valued pseudo-outcome, and "
                f"{type(learner).__name__} is a classifier.",
                "Pass a regressor, or loss='weighted_classification' for a classifier.",
            )
        if isinstance(learner, SuperLearner) and learner.clip is not None:
            return invalid(
                "LearnedRule(loss='blip') regresses a blip that takes both signs, and this "
                f"SuperLearner clips its predictions to {learner.clip}, which would move the "
                "sign of the fitted blip.",
                "Pass a SuperLearner with clip=None.",
            )
        return None
    if estimator_type(learner) == "regressor" or super_task == "regression":
        return invalid(
            "LearnedRule(loss='weighted_classification') classifies the sign of the "
            f"pseudo-outcome, and {type(learner).__name__} is a regressor.",
            "Pass a classifier, or loss='blip' for a regressor.",
        )
    unweighted = _unweighted_member(learner)
    if unweighted is not None:
        return invalid(
            "LearnedRule(loss='weighted_classification') weights each row by the absolute "
            f"pseudo-outcome, and {unweighted} takes no sample_weight. "
            "Fitted without the weights, the classifier learns the majority sign of the "
            "pseudo-outcome, which is a different rule.",
            "Pass a classifier whose fit takes sample_weight, such as LogisticRegression(), "
            "and for a SuperLearner a library whose every member's fit takes it.",
        )
    return None


def _unweighted_member(learner: Any) -> str | None:
    """Name the part of ``learner`` whose ``fit`` takes no ``sample_weight``, or ``None``.

    A ``SuperLearner`` passes ``sample_weight`` to each member that takes it, and fits a
    member that does not unweighted, with a warning.  So a ``SuperLearner`` with an
    explicit library is checked member by member.  Its default library takes weights.
    """
    from ..learners._fitting import supports_sample_weight
    from ..learners.super_learner import SuperLearner

    if not supports_sample_weight(learner):
        return f"{type(learner).__name__}.fit"
    if isinstance(learner, SuperLearner) and learner.library is not None:
        for member in learner.library:
            estimator = member[1] if isinstance(member, tuple) else member
            if not supports_sample_weight(estimator):
                return f"the SuperLearner member {type(estimator).__name__}, whose fit"
    return None


@dataclass(frozen=True)
class FrozenLearnedRule(LearnedRule):
    """The realized fold rules of a learned-rule fit, held fixed for a replay.

    A replay that relearns the rule inside each training fold estimates the value of other
    rules, so its target moves with the perturbation.  This rule carries the realized rule of
    every row of the original fit instead.  A refit with the original folds then evaluates
    the value of these fixed rules fold-wise, with the record's fold weights.  Simulated
    confounding and the refutations that refit read it as confounding of the value of these
    fixed rules, not of the learned-rule procedure.

    Parameters
    ----------
    name : str
        The label of the rule, as the original fit reported it.
    loss : str
        The loss of the original rule, kept so that the replay's record names it.  The
        replay learns no rule.
    learner : object or None
        The rule learner of the original rule, kept for the same reason.
    treat : numpy.ndarray
        One ``int8`` arm code per row of the original fit: the code
        (:attr:`~cleverly.data.CausalData.arm_codes`, ``0`` to ``K - 1`` in the sorted
        order of the treatment levels) of the arm that row's fold rule assigns.  A subset
        or resampled refit passes the value of each kept row's source row.
    levels : tuple
        The treatment levels of the original fit, in code order.  A refit whose levels
        differ refuses, because its codes would name other arms.  Empty skips the check.
    intermediate_level : float or None
        The level of the intermediate that the original result held, or ``None`` for a fit
        without one.  Each level of a controlled-direct-effect fit learns its own rules
        (X11 (j)), so a replay at another level, or without the intermediate, refuses
        (:func:`frozen_level_refusal`).
    fold_rules : tuple of numpy.ndarray or None
        Every fold's rule at every row, one ``(n, V)`` ``int8`` matrix of arm codes per split
        of the original fit, in the order of ``result.repeats``, or ``None`` for the replay
        of one realized rule per row.  With them a refit on the original folds evaluates the
        split's report with every fold rule held fixed, so the omitted-variable bound and
        :func:`~cleverly.sensitivity.benchmark` read the same combined regime as on the
        original fit (``freeze_learned_rule(result, fold_rules=True)``).  ``treat`` is then
        the realized rule of the first split.
    folds : tuple of Folds
        The outer folds of each split, the columns of the matching ``fold_rules`` matrix.
        A refit picks the matrix whose folds equal its own.  Empty without ``fold_rules``.
    source_fingerprint : str or None
        The data fingerprint (:func:`~cleverly.provenance.data_fingerprint`) of the fit the
        rules were frozen from, which :func:`freeze_learned_rule` records.  The rules are held
        by row position, so a replay on data that fingerprint differently, such as the same
        rows in another order, would give each row another row's rule; it refuses before any
        learner (:func:`frozen_data_refusal`).  ``None`` binds the rule to no data: the rule of
        selected rows (:meth:`rows`), and the replays that ``refute``,
        ``simulated_confounding`` and ``benchmark`` build on the fit's own rows, in place,
        with perturbed values.
    pair_rules : tuple of numpy.ndarray or None
        The rules learned without each pair of folds, one ``(n, V)`` ``int8`` matrix per
        split (:func:`pair_rules`), or ``None``.  A replay on the same folds reads the
        covariance between folds from them.  :func:`freeze_learned_rule` sets them.  The
        replays on perturbed values or on selected rows hold the rules fixed, so theirs is
        ``None``.
    pair_folds : tuple of Folds
        The outer folds of each split of ``pair_rules``.  Empty without it.
    """

    treat: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8), compare=False)
    levels: tuple[Any, ...] = field(default=(), compare=False)
    intermediate_level: float | None = field(default=None, compare=False)
    fold_rules: tuple[np.ndarray, ...] | None = field(default=None, compare=False)
    folds: tuple[Folds, ...] = field(default=(), compare=False)
    source_fingerprint: str | None = field(default=None, compare=False)
    pair_rules: tuple[np.ndarray, ...] | None = field(default=None, compare=False)
    pair_folds: tuple[Folds, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        values = np.asarray(self.treat)
        if values.ndim != 1 or values.dtype != np.int8 or np.any(values < 0):
            raise DataError("FrozenLearnedRule treat= holds one int8 arm code per row")
        object.__setattr__(self, "treat", values.copy())
        object.__setattr__(self, "levels", tuple(self.levels))
        object.__setattr__(self, "folds", tuple(self.folds))
        object.__setattr__(self, "pair_folds", tuple(self.pair_folds))
        if (self.pair_rules is None) != (not self.pair_folds):
            raise DataError("FrozenLearnedRule pair_rules= and pair_folds= go together")
        if self.pair_rules is not None:
            pairs = tuple(np.asarray(matrix).copy() for matrix in self.pair_rules)
            if len(pairs) != len(self.pair_folds) or any(
                matrix.dtype != np.int8 or matrix.shape != (values.size, int(folds.n_folds))
                for matrix, folds in zip(pairs, self.pair_folds, strict=False)
            ):
                raise DataError(
                    "FrozenLearnedRule pair_rules= holds one int8 matrix per split of "
                    "pair_folds=, with one row per row of treat= and one column per fold"
                )
            object.__setattr__(self, "pair_rules", pairs)
        if self.fold_rules is None:
            if self.folds:
                raise DataError("FrozenLearnedRule folds= goes with fold_rules= only")
            return
        matrices = tuple(np.asarray(matrix).copy() for matrix in self.fold_rules)
        if not matrices or len(matrices) != len(self.folds):
            raise DataError(
                "FrozenLearnedRule fold_rules= holds one matrix per split, and folds= the "
                f"folds of each; got {len(matrices)} matrices and {len(self.folds)} splits"
            )
        for matrix, folds in zip(matrices, self.folds, strict=True):
            shape = (values.size, int(folds.n_folds))
            if matrix.dtype != np.int8 or matrix.shape != shape or np.any(matrix < 0):
                raise DataError(
                    "each FrozenLearnedRule fold_rules= matrix holds int8 arm codes, one row "
                    f"per row of treat= and one column per fold: shape {shape}"
                )
        object.__setattr__(self, "fold_rules", matrices)

    def unbound(self, **changes: Any) -> FrozenLearnedRule:
        """Return the rule bound to no data and no folds, with ``changes`` applied.

        The refits on perturbed values or on selected rows hold the rules fixed: the rules
        did not read those values, so the covariance between folds is not theirs.

        Parameters
        ----------
        **changes : Any
            Fields to replace.

        Returns
        -------
        FrozenLearnedRule
            The rule without ``source_fingerprint``, ``pair_rules`` and ``pair_folds``.
        """
        return replace(self, **changes, source_fingerprint=None, pair_rules=None, pair_folds=())

    def rows(self, rows: np.ndarray) -> FrozenLearnedRule:
        """Return the frozen rule of the rows ``rows`` of the original fit, in that order.

        Parameters
        ----------
        rows : numpy.ndarray
            Integer positions in the original fit.  A position may repeat, and then the
            rule value repeats with it.

        Returns
        -------
        FrozenLearnedRule
            The rule of the selected rows.

        Raises
        ------
        DataError
            If the rule holds fold rules, whose columns are the original fit's folds.
        """
        if self.fold_rules is not None:
            raise DataError(
                "a FrozenLearnedRule with fold_rules= replays the rows of the original fit in "
                "place, because each matrix's columns are that fit's folds"
            )
        # The caller names each refit row's source row, so the positions are explicit and the
        # rule binds to no data fingerprint.
        return self.unbound(treat=self.treat[np.asarray(rows, dtype=int)])


def learned_rule_splits_refusal(
    operation: str,
    n_splits: int,
    *,
    reads: str = "reads one learned rule per row",
    instead: str = "One rule per row would answer for the target of one split instead.",
) -> Refusal | None:
    """Return the refusal of a surface that reads one split of a learned-rule fit, or ``None``.

    A learned-rule fit with ``repeats=R`` above 1 reports the mean over ``R`` splits.  Each
    split learns its own fold rules, so a row has ``R`` rules, not one.  A surface that
    freezes, reports or replays one rule per row would answer for the target of one split,
    and a surface that combines the splits by their median would answer for no defined
    parameter.

    Parameters
    ----------
    operation : str
        The surface, named as the caller writes it.
    n_splits : int
        How many splits the fit combines.
    reads : str
        What the surface reads, after its name.
    instead : str
        The sentence that names what the surface would answer for.

    Returns
    -------
    Refusal or None
        A ``DIFFERENT_ESTIMAND`` record whose remedy is a refit with ``repeats=1``, or
        ``None`` for a fit of one split.
    """
    if n_splits == 1:
        return None
    return Refusal(
        RefusalReason.DIFFERENT_ESTIMAND,
        f"{operation} {reads}, and this learned-rule fit reports the mean over {n_splits} "
        f"splits (repeats={n_splits}). Each split learns its own fold rules, so each row has "
        f"{n_splits} rules, and the reported target is the mean of the {n_splits} split "
        f"targets. {instead}",
        alternative=(
            "Refit with repeats=1 (CrossFitting(repeats=1) on the method), and run "
            f"{operation} on that fit, which reads the rules of its one split."
        ),
    )


def freeze_learned_rule(result: Any, *, fold_rules: bool = False) -> FrozenLearnedRule:
    """Return the realized fold rules of a learned-rule fit, one value per row.

    The rules are held by row position, so the rule records the fit's data fingerprint
    (:func:`~cleverly.provenance.data_fingerprint`), and a replay
    (``TMLE(learned_rule=freeze_learned_rule(result))``) on data that fingerprint
    differently refuses before any learner (:func:`frozen_data_refusal`): the same rows in
    another order would otherwise give each row another row's rule.

    Parameters
    ----------
    result : TMLEResult
        A learned-rule fit of one split, or of any number of splits with ``fold_rules``.
    fold_rules : bool
        Also hold every fold's rule at every row of every split, with the folds of each, so
        that a refit on those folds evaluates the fit's own report with its rules fixed.

    Returns
    -------
    FrozenLearnedRule
        The rule of :func:`frozen_rules_in_place`, with ``source_fingerprint`` set, and with
        the rules learned without each pair of folds when the fit holds them.

    Raises
    ------
    CapabilityError
        As :func:`frozen_rules_in_place`.
    """
    from ..provenance import data_fingerprint

    rule = frozen_rules_in_place(result, fold_rules=fold_rules)
    pairs = [_stored_pair_rules(repeat.nuisance) for repeat in result._repeats]
    held = tuple(matrix for matrix in pairs if matrix is not None)
    whole = len(held) == len(pairs)
    return replace(
        rule,
        source_fingerprint=data_fingerprint(result.data),
        pair_rules=held if whole else None,
        pair_folds=tuple(repeat.nuisance.folds for repeat in result._repeats) if whole else (),
    )


def frozen_data_refusal(rule: LearnedRule | None, data: CausalData) -> DataError | None:
    """Refuse a frozen-rule replay on data other than the fit's, or ``None``.

    Parameters
    ----------
    rule : LearnedRule or None
        The estimator's learned rule.
    data : CausalData
        The replay's prepared data.

    Returns
    -------
    DataError or None
        The error to raise when ``rule`` is a frozen rule bound to another data fingerprint.
    """
    if not isinstance(rule, FrozenLearnedRule) or rule.source_fingerprint is None:
        return None
    from ..provenance import data_fingerprint

    if data_fingerprint(data) == rule.source_fingerprint:
        return None
    return DataError(
        "this FrozenLearnedRule holds the rule of each row of the fit it was frozen from, by "
        "row position, and the replay's data differ from that fit's (outcome, treatment or "
        "covariates, or the same rows in another order). Each row would read another row's "
        "rule. Replay it on the fit's own frame, in the fit's row order, or refit the learned "
        "rule on these data."
    )


def frozen_rules_in_place(result: Any, *, fold_rules: bool = False) -> FrozenLearnedRule:
    """Return the realized fold rules of a learned-rule fit, for a replay on its own rows.

    The rule binds to no data fingerprint: ``refute``, ``simulated_confounding`` and
    :func:`~cleverly.sensitivity.benchmark` replay it on the fit's own rows, in place, with
    perturbed outcomes, covariates or columns, whose fingerprint differs by design.
    :func:`freeze_learned_rule` is the same rule bound to the fit's data.

    Parameters
    ----------
    result : TMLEResult
        A learned-rule fit of one split, or of any number of splits with ``fold_rules``.
    fold_rules : bool
        Also hold every fold's rule at every row of every split, with the folds of each, so
        that a refit on those folds evaluates the fit's own report with its rules fixed.
        :func:`~cleverly.sensitivity.benchmark` reads it.

    Returns
    -------
    FrozenLearnedRule
        The rule of the fit under its own name, loss and learner. ``treat`` is the arm
        code that each row's fold rule assigns (of the first split, with ``fold_rules``), and
        ``levels`` the fit's treatment levels.

    Raises
    ------
    CapabilityError
        If the fit combines more than one split and ``fold_rules`` is false
        (:func:`learned_rule_splits_refusal`), or if ``fold_rules`` is true and the fit
        stores no fold rule, as a replay of one realized rule per row does.
    """
    matrices: tuple[np.ndarray, ...] | None = None
    folds: tuple[Folds, ...] = ()
    if fold_rules:
        stored = [_stored_fold_rules(repeat.nuisance) for repeat in result._repeats]
        if any(matrix is None for matrix in stored):
            raise CapabilityError(
                "freeze_learned_rule(fold_rules=True) reads every fold's rule at every row, "
                "and this fit evaluates a FrozenLearnedRule of one realized rule per row, "
                "which stores no fold rule. Freeze the learned-rule fit it was frozen from.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        matrices = tuple(np.asarray(matrix, dtype=np.int8) for matrix in stored)
        folds = tuple(repeat.nuisance.folds for repeat in result._repeats)
    else:
        refusal = learned_rule_splits_refusal("freeze_learned_rule", result.n_repeats)
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)
    values = realized_arms(result._repeats[0].nuisance.regimes)
    rule = result.estimator.learned_rule
    level = getattr(result, "intermediate_value", None)
    return FrozenLearnedRule(
        rule.name,
        values,
        tuple(result.data.treatment_levels),
        None if level is None else float(level),
        matrices,
        folds,
        loss=rule.loss,
        learner=rule.learner,
        modifiers=rule.modifiers,
        sieve=rule.sieve,
        fold_covariance=rule.fold_covariance,
    )


def frozen_level_refusal(rule: LearnedRule | None, level: float | None) -> Refusal | None:
    """Refuse a frozen-rule replay at another level of the intermediate, or ``None``.

    A controlled-direct-effect fit learns the rules of each level from the outcome
    regression at that level (X11 (j)), so the frozen rules of one level are not the rules
    of another.  A replay holds them at the level they were learned at, and ``TMLE.fit``,
    which reports every level, refuses a frozen rule beside ``intermediate=``.

    Parameters
    ----------
    rule : LearnedRule or None
        The estimator's learned rule.
    level : float or None
        The level the replay holds the intermediate at, or ``None`` for a fit without one.

    Returns
    -------
    Refusal or None
        An ``INVALID_DECLARATION`` record when ``rule`` is a frozen rule of another level,
        else ``None``.
    """
    if not isinstance(rule, FrozenLearnedRule):
        return None
    frozen = rule.intermediate_level
    replay = None if level is None else float(level)
    if frozen == replay:
        return None

    def spell(value: float | None) -> str:
        return "no intermediate" if value is None else f"the intermediate at {value:g}"

    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"this FrozenLearnedRule holds the rules learned with {spell(frozen)}, and the replay "
        f"holds {spell(replay)}. Each level of the intermediate learns its own rules, so the "
        "frozen rules of one level are not the rules of another (X11 (j)).",
        alternative=(
            "Replay the frozen rule at the level it was frozen from, one level at a time, or "
            "refit LearnedRule() with intermediate= to learn the rules of every level."
        ),
    )


def frozen_rule_replay(estimator: Any, rule: FrozenLearnedRule, rows: Any = None) -> Any:
    """Return a copy of a learned-rule estimator that evaluates the frozen rule.

    Parameters
    ----------
    estimator : TMLE
        The estimator of the learned-rule fit.
    rule : FrozenLearnedRule
        The realized rules of the original rows.
    rows : numpy.ndarray or None
        The original row of each refit row, for a subset or a resample. ``None`` keeps
        every original row in place.

    Returns
    -------
    TMLE
        The replay estimator.
    """
    replay = copy.copy(estimator)
    replay.learned_rule = rule if rows is None else rule.rows(rows)
    return replay


def without_fold_covariance(estimator: Any) -> Any:
    """Return the estimator without the covariance between folds of its learned rule.

    A refit that is read for its point alone skips the rules of the fold pairs, which move no
    point estimate and cost one fit of the rule per pair.

    Parameters
    ----------
    estimator : TMLE
        Any estimator.

    Returns
    -------
    TMLE
        A copy whose :class:`LearnedRule` has ``fold_covariance=False``, or the estimator itself
        when it learns no rule.
    """
    rule = getattr(estimator, "learned_rule", None)
    if not isinstance(rule, LearnedRule) or not rule.fold_covariance:
        return estimator
    bare = copy.copy(estimator)
    bare.learned_rule = replace(rule, fold_covariance=False)
    return bare


def learned_rule_treat(
    data: CausalData,
    nuisance: NuisanceEstimates,
    rule: LearnedRule,
    *,
    fit_inner: InnerFit,
    g_bounds: tuple[float, float],
    seed: int,
    alpha: float | str | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, FoldSpread | None]:
    """Return the rule of every row of a learned-rule fit, its margin, and every fold's rule.

    A frozen rule returns its values.  The plug-in rule reads the out-of-fold predictions of
    the cross-fitted outcome regression at every arm or, in sample, those of the regression
    fitted on every row, and takes the best arm, a tie going to the lowest arm code.  A
    pseudo-outcome loss fits its rule learner inside each outer training fold, or on every row
    in sample (:func:`~cleverly.interventions._rule_learners.rule_learner_treat`),
    and never reads the outer out-of-fold predictions.

    Each fold's rule is also evaluated at every row while its fitted model is in memory: the
    plug-in rule by the outcome regression of the fold
    (:attr:`~cleverly.estimators._nuisance.NuisanceEstimates.fold_plug_in_rules`), and a
    rule learner by its fitted learner.  The omitted-variable bound reads that matrix, so it
    never refits a rule.

    Parameters
    ----------
    data : CausalData
        The prepared data of the fit.
    nuisance : NuisanceEstimates
        The split's cross-fitted nuisances, whose folds and scaler the rule reads.
    rule : LearnedRule
        The declared rule.
    fit_inner : callable
        The inner nuisance fit of a pseudo-outcome loss,
        ``(data, folds, seed) -> NuisanceEstimates``.
    g_bounds : tuple of float
        The fit's truncation bounds of the treatment mechanism.
    seed : int
        The split's seed.
    alpha : float, "auto" or None
        The fit's outcome shrinkage, which ``loss="ep"`` reads for its debiasing offset.

    Returns
    -------
    treat : numpy.ndarray
        One ``int8`` arm code per row (:attr:`~cleverly.data.CausalData.arm_codes`): the
        arm that the rule of the row's fold assigns.
    margin : numpy.ndarray or None
        For a pseudo-outcome loss, the score of the row's fold rule minus its threshold,
        :math:`\\hat b_v(W_i)`, :math:`\\hat P_v(\\tilde D > 0 \\mid W_i) - 1/2` or the EP
        curve :math:`\\hat\\theta_v(V_i)`.
        ``None`` for the plug-in rule, whose score is the top-two gap, and for a frozen
        rule.
    fold_rules : numpy.ndarray or None
        ``(n, V)`` ``int8`` arm codes: column ``v`` is fold ``v``'s rule at every row.
        ``None`` for a frozen rule, which holds one realized rule per row and no fold rule.
    spread : FoldSpread or None
        The spread between the folds of the effect their rules read, on the outcome's own
        scale: the outcome regression's for the plug-in rule, when the nuisance fit kept it
        (:attr:`~cleverly.estimators._nuisance.NuisanceEstimates.fold_effect_spread`), the
        regression of the pseudo-outcome for ``loss="blip"`` and the EP curve for
        ``loss="ep"``.  ``None`` for a frozen rule, one fold and a classifier, whose score is
        no effect.

    Raises
    ------
    DataError
        If a frozen rule holds another number of rows than the refit, or treatment levels
        other than the refit's, or if an inner training complement of a pseudo-outcome
        loss lacks an arm or an outcome class.
    RuntimeError
        If a plug-in rule meets nuisances fitted without every fold's rule.  No
        declaration reaches it.
    """
    if isinstance(rule, FrozenLearnedRule):
        n = np.asarray(nuisance.outcome.arms[nuisance.outcome.levels[0]]).shape[0]
        if rule.treat.shape != (n,):
            raise DataError(
                f"the frozen learned rule holds {rule.treat.size} rows, and the refit has {n}"
            )
        levels = tuple(data.treatment_levels)
        if rule.levels and rule.levels != levels:
            raise DataError(
                f"the frozen learned rule was fitted on the treatment levels "
                f"{list(rule.levels)}, and the refit has {list(levels)}, so its arm codes "
                "would name other arms"
            )
        if rule.fold_rules is not None:
            return (*_frozen_fold_rules(data, nuisance, rule), None)
        if int(np.max(rule.treat, initial=0)) >= data.n_arms:
            raise DataError(
                f"the frozen learned rule assigns an arm code above {data.n_arms - 1}, the "
                f"last code of the refit's {data.n_arms} arms"
            )
        return rule.treat, None, None, None
    if rule.loss == "plug_in":
        if nuisance.fold_plug_in_rules is None:
            raise RuntimeError(
                "a plug-in learned-rule fit reached its rule without every fold's rule at "
                "every row. This is a defect in cleverly: TMLE asks the nuisance fit for them."
            )
        realized, _ = _plug_in_rule(nuisance)
        spread = nuisance.fold_effect_spread
        return (
            realized,
            None,
            np.asarray(nuisance.fold_plug_in_rules, dtype=np.int8),
            # The regression predicts the outcome scaled to [0, 1].
            None if spread is None else spread.scaled(nuisance.scaler.range),
        )
    return rule_learner_treat(
        data,
        nuisance.folds,
        loss=rule.loss,
        learner=rule.learner,
        fit_inner=fit_inner,
        scaler=nuisance.scaler,
        g_bounds=g_bounds,
        seed=seed,
        modifiers=rule.modifiers,
        sieve=rule.sieve,
        alpha=alpha,
    )


def learned_rule_pairs(
    data: CausalData,
    nuisance: NuisanceEstimates,
    rule: LearnedRule,
    treat: np.ndarray,
    *,
    plug_in: np.ndarray | PairFitError | None,
    fit_inner: InnerFit,
    g_bounds: tuple[float, float],
    seed: int,
    alpha: float | str | None = None,
) -> tuple[np.ndarray | None, str | None]:
    """Return the rule learned without each pair of folds, at the rows of the two folds.

    Parameters
    ----------
    data : CausalData
        The prepared data of the fit.
    nuisance : NuisanceEstimates
        The split's cross-fitted nuisances, whose folds and scaler the rules read.
    rule : LearnedRule
        The declared rule.
    treat : numpy.ndarray
        The realized rule of every row (:func:`learned_rule_treat`).
    plug_in : numpy.ndarray or PairFitError or None
        For the plug-in rule, the matrix of
        :func:`~cleverly.estimators._nuisance.fit_pair_rules` or its failure.
    fit_inner : callable
        The inner nuisance fit of a pseudo-outcome loss.
    g_bounds : tuple of float
        The fit's truncation bounds of the treatment mechanism.
    seed : int
        The split's seed.
    alpha : float, "auto" or None
        The fit's outcome shrinkage, which ``loss="ep"`` reads.

    Returns
    -------
    rules : numpy.ndarray or None
        ``(n, V)`` ``int8`` arm codes: entry ``[i, u]`` of a row of fold ``v`` is the rule
        learned without ``u`` and ``v``, and at ``u = v`` the row's realized rule.  ``None``
        when the fit has none: ``fold_covariance=False``, fewer than three folds, a frozen
        rule without them, or a pair that cannot be fitted.
    gap : str or None
        Why a fit that asked for the pairs has none, for the warning.  ``None`` otherwise.
    """
    from ..inference.fold_covariance import PairFitError

    if not rule.fold_covariance:
        return None, None
    if isinstance(rule, FrozenLearnedRule):
        if rule.pair_rules is None:
            return None, None
        assignment = np.asarray(nuisance.folds.assignment)
        for matrix, folds in zip(rule.pair_rules, rule.pair_folds, strict=True):
            if folds.n_folds == nuisance.folds.n_folds and np.array_equal(
                np.asarray(folds.assignment), assignment
            ):
                return check_pair_rules(matrix, treat, nuisance.folds, n_arms=data.n_arms), None
        return None, (
            "the frozen rule was learned on other folds than this replay's. Replay it with "
            "the seed and the folds of the fit it was frozen from"
        )
    if nuisance.folds.n_folds < 3:
        return None, None
    if rule.loss == "plug_in":
        if isinstance(plug_in, PairFitError):
            return None, f"the rule cannot be learned {plug_in}"
        if plug_in is None:
            raise RuntimeError(
                "a plug-in learned-rule fit reached its rule without the rules of its fold "
                "pairs. This is a defect in cleverly: TMLE fits them."
            )
        matrix = np.array(plug_in, dtype=np.int8)
    else:
        try:
            matrix = rule_learner_pairs(
                data,
                nuisance.folds,
                loss=rule.loss,
                learner=rule.learner,
                fit_inner=fit_inner,
                scaler=nuisance.scaler,
                g_bounds=g_bounds,
                seed=seed,
                modifiers=rule.modifiers,
                sieve=rule.sieve,
                alpha=alpha,
            )
        except PairFitError as error:
            return None, f"the rule cannot be learned {error}"
    matrix[np.arange(data.n), np.asarray(nuisance.folds.assignment, dtype=int)] = treat
    return check_pair_rules(matrix, treat, nuisance.folds, n_arms=data.n_arms), None


def _frozen_fold_rules(
    data: CausalData, nuisance: NuisanceEstimates, rule: FrozenLearnedRule
) -> tuple[np.ndarray, None, np.ndarray]:
    """The stored fold rules of the split whose folds are the refit's, and its realized rule.

    A refit on the original folds (``refit(frozen_folds=...)``) draws, split by split, the
    folds that one stored matrix's columns follow, so the matrix is picked by its folds.
    """
    assert rule.fold_rules is not None
    assignment = np.asarray(nuisance.folds.assignment)
    matches = [
        matrix
        for matrix, folds in zip(rule.fold_rules, rule.folds, strict=True)
        if folds.n_folds == nuisance.folds.n_folds
        and np.array_equal(np.asarray(folds.assignment), assignment)
    ]
    if not matches or any(not np.array_equal(matrix, matches[0]) for matrix in matches[1:]):
        raise DataError(
            "the frozen learned rule holds the fold rules of the original folds, and this "
            "refit's folds are "
            + ("none of them" if not matches else "those of two splits with other rules")
            + ". Refit on the original folds (frozen_folds=) to replay them."
        )
    matrix = matches[0]
    if int(np.max(matrix, initial=0)) >= data.n_arms:
        raise DataError(
            f"the frozen learned rule assigns an arm code above {data.n_arms - 1}, the "
            f"last code of the refit's {data.n_arms} arms"
        )
    realized = matrix[np.arange(assignment.size), assignment.astype(int)]
    return np.asarray(realized, dtype=np.int8), None, matrix


@dataclass(frozen=True)
class LearnedRuleSplit:
    r"""Record one split of a learned-rule fit: its rules and its fold estimates.

    Parameters
    ----------
    seed : int
        The seed of the split's folds and learners, as ``result.repeats`` records it.
    scheme : str
        The scheme of the fit, one of :data:`SCHEMES`: ``"fold_evaluated"`` under
        ``cv_evaluation=True``, ``"stacked"`` under ``cv_evaluation=False``, and
        ``"in_sample"`` under ``cross_fit=False``, whose one pseudo-fold holds every row.
    estimate : float
        The split's estimate.  Under the fold-evaluated report it is
        :math:`(1/V)\sum_v \psi^*_{nv}`, and under the stacked report it is the pooled plug-in
        :math:`\sum_v (W_v/W)\psi^*_{nv}`, which :attr:`fold_weights` gives.  In sample it
        is the targeted plug-in of the full-sample rule on every row.
    fold_sizes : tuple of int
        The validation rows of each outer fold.
    fold_masses : tuple of float
        The observation-weight mass :math:`W_v` of each fold's validation rows, on the fit's
        mean-one weight scale.  Without weights it is the fold's row count.
    fold_estimates : tuple of float
        The targeted plug-in value :math:`\psi^*_{nv}` of each fold on its own validation rows.
        Under the fold-evaluated report each is a term of the estimate, and with baseline
        strata it is the share mixture of the fold's stratum plug-ins.  Under the stacked
        report it is descriptive: the weighted mean of :math:`\bar Q^*(d_i, W_i)` over the
        fold's rows at the fit's own fluctuation.  Pooled targeting does not solve each
        fold's score, so a fold value is not an estimate of :math:`\Psi_{d_{nv}}(P_0)`
        with its own interval, and only their weighted sum is reported.  In sample the one
        value is the estimate.
    arm_shares : tuple of tuple of float
        For each fold, the share of its validation rows that its rule assigns to each arm,
        in arm-code order (:attr:`LearnedRuleRecord.arms`).  Each fold's shares sum to 1.
        At two arms the second share is the share the rule treats.
    gap_quantiles : tuple of tuple of float
        For each fold, quantiles of the top-two gap of the outer outcome regression,
        :math:`\max_a \bar Q_v(a, W) - \max_{a \ne d_v(W)} \bar Q_v(a, W)`, on its
        validation rows, at :data:`BLIP_QUANTILE_LEVELS`, on the scale the outcome
        regression is fitted on.  At two arms it is the absolute blip
        :math:`|\bar Q_v(1, W) - \bar Q_v(0, W)|`.  For the plug-in rule it is the margin
        of the rule's own argmax, whose mass at 0 speaks to C3.  Under a pseudo-outcome
        loss it describes the outer outcome regression, not the rule.
    score_quantiles : tuple of tuple of float
        For a pseudo-outcome loss, for each fold, quantiles of the rule learner's score
        minus its threshold on the fold's validation rows, at :data:`BLIP_QUANTILE_LEVELS`:
        :math:`\hat b_v(w)` for ``loss="blip"``, :math:`\hat P_v(\tilde D > 0 \mid w) - 1/2`
        for ``loss="weighted_classification"``, and the EP curve :math:`\hat\theta_v(v)` of
        the declared modifiers for ``loss="ep"``, on the outcome's own scale (not the scaled
        blip).  The rule treats where this is positive, so its mass at 0 speaks to C3.  Empty
        for the plug-in rule and for a frozen rule.  An EP fold's chosen sieve size and its
        cross-validated risks are not recorded here; a refit of the fold through
        :func:`~cleverly.interventions._rule_learners.fit_fold_rule` with its
        :attr:`inner_seeds` entry returns them in ``FoldRule.ep``.
    inner_seeds : tuple of int
        For a pseudo-outcome loss, the seed of each fold's inner cross-fit and rule learner
        (:func:`~cleverly.interventions._rule_learners.inner_seed`), so that a refit of one
        fold's rule reproduces it.  Empty for the plug-in rule.
    rule_disagreement : float
        The share of the split's rows at which the fold rules do not all assign the same
        arm, read from every fold's rule at every row (:func:`fold_rules`).  Rules that
        converge to one limit agree almost everywhere, so a large share speaks against
        condition C3 and, for the value of the optimal rule, against a non-exceptional law.
        ``0.0`` in sample, where one rule serves every row, and ``nan`` for a frozen rule,
        which holds no fold rule.

    Attributes
    ----------
    n_folds : int
    fold_weights : tuple of float
    """

    seed: int
    scheme: str
    estimate: float
    fold_sizes: tuple[int, ...]
    fold_masses: tuple[float, ...]
    fold_estimates: tuple[float, ...]
    arm_shares: tuple[tuple[float, ...], ...]
    gap_quantiles: tuple[tuple[float, ...], ...]
    score_quantiles: tuple[tuple[float, ...], ...]
    inner_seeds: tuple[int, ...]
    rule_disagreement: float

    def __post_init__(self) -> None:
        if self.scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}; got {self.scheme!r}")

    @property
    def n_folds(self) -> int:
        """Return the number of outer folds of the split."""
        return len(self.fold_sizes)

    @property
    def fold_weights(self) -> tuple[float, ...]:
        r"""Return the weight of each fold in the split's target and estimate.

        ``1/V`` for every fold under the fold-evaluated report, and the fold's share
        :math:`W_v/W` of the weight mass under the stacked report (``n_v/n`` without weights).
        The one pseudo-fold of an in-sample fit has weight 1.
        """
        if self.scheme == "fold_evaluated":
            return tuple(1.0 / self.n_folds for _ in self.fold_sizes)
        total = float(sum(self.fold_masses))
        return tuple(float(mass) / total for mass in self.fold_masses)


@dataclass(frozen=True)
class LearnedRuleRecord:
    """Record what a learned-rule fit estimated, under ``result.extra["learned_rule"]``.

    The fitted fold models are not kept.  The realized rule of each row in split ``r`` is
    the arm whose entry of the one-hot density
    ``result.repeats[r].nuisance.regimes.values[:, :, 0]`` is 1
    (:func:`realized_arms`), and the folds, the learner templates and the seeds replay the
    fit.  A fit of ``repeats=R`` holds one
    :class:`LearnedRuleSplit` per split, and reports the mean of their estimates.

    Parameters
    ----------
    name : str
        The label of the rule.
    splits : tuple of LearnedRuleSplit
        One record per split, in the order of ``result.repeats``.
    loss : str
        The loss of the rule learner, one of :data:`LOSSES`.
    learner : str or None
        The plain name of the rule learner of a pseudo-outcome loss, or ``None`` for the
        plug-in rule.
    arms : tuple of str
        The treatment levels in arm-code order, the order of each split's
        :attr:`LearnedRuleSplit.arm_shares`.
    estimand : str
        The target the fit reports: ``"ey_learned_rule"``, the value of the learned rules,
        or :data:`OPTIMAL_RULE_TARGET`, the value of the optimal rule (X11 (f)), which the
        same arithmetic estimates under further conditions.
    intermediate_name : str or None
        The intermediate column of a controlled-direct-effect fit (X11 (j)), or ``None``.
    intermediate_level : float or None
        The level ``z`` at which this result holds the intermediate, or ``None``.  Each
        fold's rule is the plug-in rule of the fold's outcome regression at
        :math:`(a, z)`: the best treatment given :math:`Z = z`, one rule per level.
    intermediate_label : str or None
        The held level as a value of the intermediate column, for display.
        ``intermediate_level`` is its 0/1 code; the two differ on a column not coded 0/1.
    weighted : bool
        Whether the fit took observation weights (``weights=``), so that its target is the
        value on the population the weights describe.
    strata : tuple of str
        The baseline strata columns of the fit (``strata=``), or ``()``.
    known_regimes : tuple of str
        The names of the known regimes declared beside the rule (``interventions=``), or
        ``()``.
    natural_course : str or None
        The name of the :class:`~cleverly.interventions.NaturalCourse` declared beside the
        rule, or ``None``.

    Attributes
    ----------
    n_splits : int
    scheme : str
    rule : str
    target : str
    quantile_levels : tuple of float
    """

    name: str
    splits: tuple[LearnedRuleSplit, ...]
    loss: str
    learner: str | None
    arms: tuple[str, ...]
    estimand: str = "ey_learned_rule"
    intermediate_name: str | None = None
    intermediate_level: float | None = None
    intermediate_label: str | None = None
    weighted: bool = False
    strata: tuple[str, ...] = ()
    known_regimes: tuple[str, ...] = ()
    natural_course: str | None = None

    @property
    def n_splits(self) -> int:
        """Return the number of splits the reported mean combines."""
        return len(self.splits)

    @property
    def scheme(self) -> str:
        """Return the report of the fit, one of :data:`SCHEMES`, which every split shares."""
        return self.splits[0].scheme

    @property
    def rule(self) -> str:
        """Return the rule class of the fit's loss, in words (:data:`RULE_CLASS`)."""
        return RULE_CLASS[self.loss]

    @property
    def target(self) -> str:
        """Return what the reported value is under the fit's report.

        :data:`TARGET_KIND` of the scheme for the learned-rule value, and
        :data:`OPTIMAL_TARGET_KIND` for the value of the optimal rule, under every scheme.
        A frozen-rule replay of an optimal fit reads :data:`OPTIMAL_REPLAY_TARGET_KIND`.
        """
        if self.estimand == OPTIMAL_RULE_TARGET:
            return OPTIMAL_REPLAY_TARGET_KIND if self._frozen() else OPTIMAL_TARGET_KIND
        return TARGET_KIND[self.scheme]

    @property
    def quantile_levels(self) -> tuple[float, ...]:
        """Return the levels of each split's quantiles (:data:`BLIP_QUANTILE_LEVELS`)."""
        return BLIP_QUANTILE_LEVELS

    def describe(self) -> str:
        """Return the line that :meth:`~cleverly.TMLEResult.summary` prints for this fit.

        Returns
        -------
        str
            The target, the fold count, the source of the definition, how the rules are
            learned, which record field describes a rule learner's score, and the range of
            the treated share over the folds, or at more than two arms of each arm's share.
            The stacked report also gives the range of the fold weights.  A fit of several
            splits also names the split count, and gives both ranges over every split.  A fit
            of the value of the optimal rule says so instead, with the conditions it adds,
            the target of its composition (the weighted population's optimum, each
            stratum's optimal value, the contrasts with known regimes, the in-sample
            estimator, the optimum at a level of the intermediate) and the share of rows on
            which the fold rules disagree.  A fit with an intermediate also names the level
            the rules hold it at.
        """
        if self.estimand == OPTIMAL_RULE_TARGET:
            return self._describe_optimal()
        if self.scheme == "in_sample":
            return self._describe_in_sample() + self._describe_level()
        return self._describe_scheme() + self._describe_level()

    def _level_text(self) -> str:
        """The held level as display text: the column value, else its 0/1 code."""
        if self.intermediate_label is not None:
            return self.intermediate_label
        return f"{self.intermediate_level:g}"

    def _describe_level(self) -> str:
        """The sentence of a controlled-direct-effect fit's level (X11 (j)), or ``""``."""
        if self.intermediate_level is None:
            return ""
        name = self.intermediate_name or "Z"
        level = f"{name} = {self._level_text()}"
        if self._frozen():
            return (
                f" Every rule holds the intermediate at {level}, where the original fit "
                "learned it: the replay reads no outcome regression for the rules and holds "
                "the frozen rules of that level."
            )
        return (
            f" Every rule holds the intermediate at {level}: it reads the outcome regression "
            f"at that level, so it is the best treatment given {level}, not the best pair of "
            "treatment and intermediate, and each level has its own rules."
        )

    def _describe_scheme(self) -> str:
        """The summary line of a cross-fitted fit of the learned-rule value."""
        learned = {
            "plug_in": (
                "Each rule is the plug-in rule of the fold's outcome regression."
                if len(self.arms) == 2
                else "Each rule is the plug-in rule of the fold's outcome regression: the "
                f"arm of {len(self.arms)} with the highest predicted outcome, a tie going to "
                "the first arm in sorted order."
            ),
            "blip": (
                f"Each rule is learned by {self.learner}, a regression of a doubly robust "
                "blip pseudo-outcome on the covariates (loss='blip')."
            ),
            "weighted_classification": (
                f"Each rule is learned by {self.learner}, a classifier of the sign of a doubly "
                "robust blip pseudo-outcome weighted by its size "
                "(loss='weighted_classification')."
            ),
            "ep": (
                "Each rule treats where the fold's EP curve of the effect given the declared "
                "modifiers is positive (loss='ep')."
            ),
        }[self.loss]
        if self.loss != "plug_in":
            learned += (
                " The record's score_quantiles give the rule learner's score minus its "
                "threshold on each fold's validation rows, and its gap_quantiles describe "
                "the outer outcome regression, not the rule."
            )
        source = (
            "The target depends on the data, because the rules do (van der Laan and Luedtke "
            f"2015, Section 7). {learned}"
        )
        if self.scheme == "stacked":
            weights = [weight for split in self.splits for weight in split.fold_weights]
            # Each fold mass is the fold's row count exactly when no weights were passed.
            weighted = any(
                tuple(float(size) for size in split.fold_sizes) != split.fold_masses
                for split in self.splits
            )
            share = "the total weight" if weighted else "the rows"
            average = "the average of the values"
            weighting = (
                f", weighted by each fold's share of {share} (fold weights "
                f"{min(weights):.3g} to {max(weights):.3g})"
            )
            evaluated = (
                "each evaluated on the fold it did not train on and pooled over every "
                "validation row (the stacked report)"
            )
        else:
            average, weighting = "the average value", ""
            evaluated = "each estimated on the fold it did not train on"
        if self.n_splits == 1:
            return (
                f"Target: {average} of the {self.splits[0].n_folds} rules learned on the "
                f"training folds{weighting}, {evaluated}. "
                f"{source} {self._shares('by fold')}"
            )
        estimates = [split.estimate for split in self.splits]
        return (
            f"Target: the mean over {self.n_splits} random splits of {average} of "
            f"the rules learned on the training folds of each split{weighting}, {evaluated}. "
            f"{source} Estimate of each split: "
            f"{min(estimates):.4g} to {max(estimates):.4g}. "
            f"{self._shares('by fold over every split')}"
        )

    def _shares(self, over: str) -> str:
        """The sentence of the rules' arm shares: the treated share at two arms, else each arm's.

        ``over`` names what the range runs over, such as ``"by fold"``.  An in-sample fit
        (``over=""``) has one share per arm and no range.
        """
        columns = list(
            zip(*(fold for split in self.splits for fold in split.arm_shares), strict=True)
        )
        if len(self.arms) == 2:
            low, high = min(columns[1]), max(columns[1])
            if not over:
                return f"Unweighted share of rows the rule treats: {low:.3g}."
            return f"Unweighted share of rows the rules treat, {over}: {low:.3g} to {high:.3g}."
        if not over:
            parts = "; ".join(
                f"A = {arm}: {column[0]:.3g}"
                for arm, column in zip(self.arms, columns, strict=True)
            )
            return f"Unweighted share of rows the rule assigns to each arm: {parts}."
        parts = "; ".join(
            f"A = {arm}: {min(column):.3g} to {max(column):.3g}"
            for arm, column in zip(self.arms, columns, strict=True)
        )
        return f"Unweighted share of rows the rules assign to each arm, {over}: {parts}."

    def _frozen(self) -> bool:
        """Whether the record is a frozen-rule replay, whose disagreement share is nan."""
        return any(np.isnan(split.rule_disagreement) for split in self.splits)

    def _describe_optimal(self) -> str:
        """The summary line of a fit of the value of the optimal rule (X11 (f), (f3))."""
        folds = self.splits[0].n_folds
        report = {
            "fold_evaluated": f"the average of the values of the {folds} rules learned on "
            "the training folds, each estimated on the fold it did not train on",
            "stacked": f"the values of the {folds} rules learned on the training folds, "
            "evaluated on the folds they did not train on and pooled over every validation "
            "row (the stacked report)",
            "in_sample": "the value of the one rule learned on every row, estimated in "
            "sample on the same rows (cross_fit=False), whose interval needs the learners "
            "to keep the influence curve in a Donsker class (condition C5a, van der Laan and "
            "Luedtke 2015, Theorem 5)",
        }[self.scheme]
        splits = "" if self.n_splits == 1 else f", averaged over {self.n_splits} random splits"
        over = "" if self.scheme == "in_sample" else "by fold"
        if self._frozen():
            return (
                "Target: a replay of the frozen fold rules of a fit of the value of the "
                f"optimal rule. The rules are held fixed and learn nothing, so the estimate "
                f"is the value of those fixed rules, {report}{splits}. "
                f"{self._shares(over)}{self._describe_level()}{self._replay_composition()} The "
                "interval does not allow for the gap between those rules and the best rule."
            )
        shown = ""
        if self.scheme != "in_sample":
            disagreement = [split.rule_disagreement for split in self.splits]
            shown = (
                " The fold rules assign different arms to "
                + (
                    f"{min(disagreement):.3g} to {max(disagreement):.3g}"
                    if self.n_splits > 1
                    else f"{disagreement[0]:.3g}"
                )
                + " of the rows, a share that rules near one limit keep small."
            )
        if len(self.arms) == 2:
            tie = "the effect is zero for almost no unit"
            zero = "the effect is zero for a share of units"
        else:
            tie = "the best arm ties with another for almost no unit"
            zero = "the best arm ties with another for a share of units"
        if self.scheme == "in_sample":
            learned, fast = "rule converges", "the rule approaches"
        else:
            learned, fast = "rules converge", "the rules approach"
        return (
            f"Target: {self._optimal_target()}, a fixed parameter. The estimate is "
            f"{report}{splits}, as for the learned rule's value, and it estimates the "
            f"optimal value only when the learned {learned} to the optimal rule, {tie}, and "
            f"{fast} its limit fast enough (van der Laan and Luedtke 2015, "
            f"Section 7.2). Where {zero} the interval can "
            f"under-cover. {self._regret_sentence()}{self._optimal_composition()}{shown} "
            f"{self._shares(over)}"
        )

    def _regret_sentence(self) -> str:
        """Whether the interval allows for the regret of the learned rules, in words."""
        why = (
            "one rule learned on every row shows no difference between folds"
            if self.scheme == "in_sample"
            else "the package has no estimate of it at more than two arms"
            if len(self.arms) != 2
            else "a classifier's score is not an effect"
            if self.loss == "weighted_classification"
            else None
        )
        if why is not None:
            return (
                "The interval does not allow for the gap between the learned rules and the best "
                f"rule: {why}."
            )
        return (
            "The interval adds an estimate of the gap between the learned rules and the best "
            "rule, read from how much the folds' effects differ. That estimate can be far too "
            "low when the learner selects variables, and is unreliable with fewer than 5 folds."
        )

    def _optimal_target(self) -> str:
        """The optimal value a fit targets, in words, with the population and level it reads."""
        best = "the arm with the best mean outcome for each unit"
        if self.intermediate_level is not None:
            name = self.intermediate_name or "Z"
            level = f"{name} = {self._level_text()}"
            best = (
                f"the arm with the best mean outcome for each unit with the intermediate held "
                f"at {level}, the best treatment given {level} and not the best pair of "
                "treatment and intermediate"
            )
        if self.weighted:
            return (
                "the value of the optimal rule of the weighted population (weights=), "
                f"{best} under the law the weights describe, averaged over that population"
            )
        return f"the value of the optimal rule, {best}"

    def _replay_composition(self) -> str:
        """The weights and strata of a replay of an optimal fit, in words, or ``""``."""
        out = ""
        if self.weighted:
            out += (
                " The rows are weighted (weights=), so the values are those of the "
                "population the weights describe."
            )
        if self.strata:
            out += (
                f" Each stratum of {', '.join(self.strata)} reports the value of the fixed "
                "rules within the stratum."
            )
        return out

    def _optimal_composition(self) -> str:
        """The sentences of an optimal fit's weights, strata and known regimes, or ``""``."""
        out = ""
        if self.weighted:
            out += (
                " The weighted optimal value differs from the unweighted one. Its rule can "
                "differ from the unweighted optimal rule when the weights depend jointly on "
                "the treatment and the outcome, or, with a continuous outcome, on the "
                "outcome. Supplied treatment probabilities are read as the treatment "
                "mechanism of the weighted population, which equals the design "
                "probabilities only when the weights depend on the covariates alone."
            )
        if self.strata:
            out += (
                f" Each stratum of {', '.join(self.strata)} targets the optimal value within "
                "the stratum: the strata are baseline covariates, so the optimal rule "
                "restricted to a stratum is that stratum's optimal rule, and the marginal "
                "estimate is the share mixture of the stratum values."
            )
        comparators = (
            *self.known_regimes,
            *(() if self.natural_course is None else (self.natural_course,)),
        )
        if comparators:
            out += (
                " Each contrast ate_optimal_rule[...] targets the difference, in the order its "
                "name gives, between the optimal value and the value of a comparator "
                f"({', '.join(comparators)}), and it inherits "
                "the regret of the learned rules, while the comparator's value carries "
                "none."
            )
        return out

    def _describe_in_sample(self) -> str:
        """The summary line of an in-sample fit (``cross_fit=False``), which has one rule."""
        learned = {
            "plug_in": (
                "The rule is the plug-in rule of the outcome regression fitted on every row."
                + (
                    ""
                    if len(self.arms) == 2
                    else f" It assigns the arm of {len(self.arms)} with the highest predicted "
                    "outcome, a tie going to the first arm in sorted order."
                )
            ),
            "blip": (
                f"The rule is learned on every row by {self.learner}, a regression of a doubly "
                "robust blip pseudo-outcome on the covariates (loss='blip')."
            ),
            "weighted_classification": (
                f"The rule is learned on every row by {self.learner}, a classifier of the sign "
                "of a doubly robust blip pseudo-outcome weighted by its size "
                "(loss='weighted_classification')."
            ),
            "ep": (
                "The rule treats where the EP curve of the effect given the declared modifiers, "
                "fitted on every row, is positive (loss='ep')."
            ),
        }[self.loss]
        return (
            "Target: the value of the one rule learned on every row, estimated on the same "
            "rows (cross_fit=False). It is the value of that full-sample rule, a different "
            "target from the fold average of a cross-fitted fit (van der Laan and Luedtke "
            f"2015, Section 6). {learned} {self._shares('')}"
        )


def _split_support(parts: Sequence[ParameterEstimate]) -> Support | None:
    """Allow only the warning that a split cannot tell the policies apart to vary."""
    if all(part.support._ordinary == parts[0].support._ordinary for part in parts):
        return parts[0].support._ordinary

    # Start from a split that distinguishes the policies. Reapplying the other
    # splits' own component checks must reproduce their records exactly.
    distinct = []
    for part in parts:
        if part.components is None:
            return None
        one, zero = (arm._record for arm in part.components)
        if one is None or zero is None or not one.compatible(zero):
            return None
        if not one.identical(zero):
            distinct.append(part.support._ordinary)
    if not distinct or any(support != distinct[0] for support in distinct):
        return None
    base = distinct[0]
    if any(
        part.support._ordinary != base
        and replace(part, support=base).support._ordinary != part.support._ordinary
        for part in parts
    ):
        return None
    return base


def mean_over_splits(
    per_repeat: Sequence[Mapping[str, ParameterEstimate]],
    *,
    variance: Callable[[np.ndarray], float],
) -> dict[str, ParameterEstimate]:
    r"""Combine the split reports of a learned-rule fit by their mean.

    Each split :math:`r` estimates its own target :math:`\tilde\psi^{(r)}_{0n}` with
    :math:`\hat\psi_r - \tilde\psi^{(r)}_{0n} = n^{-1}\sum_i \phi_{r,i} + o_P(n^{-1/2})`,
    where :math:`\phi_{r,i}` is the split's stored curve (van der Laan and Luedtke 2015,
    Theorem 6, per split).  The reported target is the mean of the split targets, and by
    linearity over a fixed :math:`R`,

    .. math::

        \hat\psi = \frac1R\sum_r \hat\psi_r, \qquad
        \bar\phi_i = \frac1R\sum_r \phi_{r,i}.

    The variance is ``variance(phibar)``, the split's own rule applied to the averaged
    curve: :math:`n^{-2}\sum_i \bar\phi_i^2` for the fold-evaluated report, and
    :func:`~cleverly.inference.influence_variance`, the centred rule, for the
    stacked report.  A split that carries the covariance between its folds adds it, and the
    mean adds the average of the splits' terms when that is positive
    (:func:`~cleverly.inference.fold_covariance.mean_folds`).  The median of
    the split estimates estimates no defined parameter, so it is never used here.

    A parameter status of one split passes to the mean, as it passes to the median
    (:func:`~cleverly.inference.influence.restamp_parameter_statuses`), with the support
    record of a split that holds it. A contrast carries the warning that no row distinguishes
    its policies only if every split finds them indistinguishable. Otherwise the support
    record must agree across splits. The declaration fixes the remaining conditions before
    the first learner runs. In particular,
    the learned-rule target declares no case in which a fold cannot evaluate it, so every
    split reports it, and the fit status, the support record of that status and the level
    scale follow from the declaration and the data, which every split shares.  The guard
    below therefore finds a defect in the package, never a property of the data.

    Parameters
    ----------
    per_repeat : sequence of mappings
        One estimate mapping per split, each stamped by its own fit.
    variance : callable
        The variance rule of one split, applied to the averaged curve.

    Returns
    -------
    dict
        The mean estimate of each name, with the averaged curve, its variance, the averaged two
        means of a bounded difference and the average of the splits' allowances for regret. Every
        other field follows the first split except for the contrast warning described above.

    Raises
    ------
    RuntimeError
        When the splits report different names, fit statuses or incompatible support records, an
        estimate on a ratio or transformed scale, or an estimate that carries a validation
        partition (a clustered split).  No declaration or data reaches it.
    """
    from .._cautions import notes, repeated
    from ..inference.fold_covariance import mean_folds
    from ..inference.influence import restamp_parameter_statuses, with_components
    from ..inference.regret import mean_regret

    per_repeat = restamp_parameter_statuses(per_repeat)
    names = list(per_repeat[0])
    defect = (
        "This is a defect in cleverly, not in the data: the learned-rule value is a level "
        "that every split reports under one configuration."
    )
    if any(list(report) != names for report in per_repeat):
        raise RuntimeError(
            f"the splits of a learned-rule fit report different estimates "
            f"{[sorted(report) for report in per_repeat]}. {defect}"
        )
    out: dict[str, ParameterEstimate] = {}
    for name in names:
        parts = [report[name] for report in per_repeat]
        first = parts[0]
        support = _split_support(parts)
        if (
            len({part.inference for part in parts}) != 1
            or support is None
            or first.transform is not None
            or first.scale == "ratio"
        ):
            raise RuntimeError(
                f"{name} has different inference statuses or support records across the "
                f"splits, or is not on a level scale, so the mean over splits does not "
                f"apply. {defect}"
            )
        if any(part.partition is not None for part in parts):
            # The averaged curve has no single validation partition. Only a clustered
            # fold-evaluated split carries one, and refuse_learned_rule_composition refuses
            # repeats above 1 with clusters.
            raise RuntimeError(
                f"{name} carries a validation partition, which a mean over splits cannot "
                f"combine. {defect}"
            )
        curve = np.mean([np.asarray(part.influence_curve, dtype=float) for part in parts], axis=0)
        spread = float(variance(curve))
        from ..inference._hidden import split_record

        folds = mean_folds([part.folds for part in parts])
        if folds is not None:
            folds = folds.at(spread)
            spread = folds.variance
        out[name] = replace(
            first,
            psi=float(np.mean([part.psi for part in parts])),
            influence_curve=curve,
            variance=spread,
            folds=folds,
            support=support,
            _record=split_record([part._record for part in parts]),
            _readings=(),
            cautions=repeated(parts),
            assumptions=notes(parts),
            components=None,
            # The gap of the mean is the mean gap of the splits.
            regret=mean_regret([part.regret for part in parts]),
        )
        means = [part.components for part in parts if part.components is not None]
        if len(means) == len(parts):
            # The two means that the interval of a bounded difference reads are averaged as the
            # difference is. They are paired by name: where the difference is 0 in a split, that
            # split's order says nothing.
            pair = mean_over_splits(
                [
                    {mean.name: mean for mean in sorted(two, key=lambda item: item.name)}
                    for two in means
                ],
                variance=variance,
            )
            for first_mean, second_mean in itertools.permutations(pair.values(), 2):
                recorded = with_components(out[name], first_mean, second_mean)
                if recorded.components is not None:
                    out[name] = recorded
                    break
    return out


def _plug_in_rule(nuisance: NuisanceEstimates) -> tuple[np.ndarray, np.ndarray]:
    r"""The out-of-fold plug-in rule at every row and its top-two gap.

    Row ``i`` of fold ``v`` carries the predictions of the outcome regression fitted on the
    training complement of ``v`` at every arm, so the rule at a row never reads that row.
    The rule is :math:`\arg\max_a \bar Q_v(a, W_i)`, a tie going to the lowest arm code
    (:func:`~cleverly.estimators._nuisance.plug_in_arm`, the reduction the fold workers
    apply to :attr:`~cleverly.estimators._nuisance.NuisanceEstimates.fold_plug_in_rules`).
    The gap is the best prediction minus the second best, 0 at a tie, and at two arms the
    absolute blip.

    Returns
    -------
    tuple of numpy.ndarray
        The ``int8`` arm code of every row, and the gap of every row.
    """
    from ..estimators._nuisance import plug_in_arm

    predictions = [
        np.asarray(nuisance.outcome.arms[level], dtype=float) for level in nuisance.outcome.levels
    ]
    ordered = np.sort(np.vstack(predictions), axis=0)
    return plug_in_arm(predictions), ordered[-1] - ordered[-2]


def realized_arms(regimes: RegimeSet | None) -> np.ndarray:
    """Return the arm code of each row's realized rule, from the learned column's density.

    Parameters
    ----------
    regimes : RegimeSet
        The regime set of a learned-rule fit, whose column 0 is the one-hot density of each
        row's fold rule over the arms.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` ``int8`` arm codes, the arm whose density entry is 1.

    Raises
    ------
    ValueError
        If ``regimes`` is ``None``.
    """
    if regimes is None:
        raise ValueError("realized_arms needs the regime set of a learned-rule fit")
    return np.asarray(np.argmax(np.asarray(regimes.values[:, :, 0]), axis=1), dtype=np.int8)


@dataclass(frozen=True)
class _LearnedRuleRegimes(RegimeSet):
    """The regime set of a learned-rule fit, with every fold's rule and the rule learner's margin.

    Parameters
    ----------
    names : tuple of str
        The one regime label.
    values : numpy.ndarray
        ``(n, K, R)`` densities: column 0 is the one-hot density of each row's own fold rule
        over the ``K`` arms, and any further column a known regime's.
    reference : float
        The code of the one regime.
    margin : numpy.ndarray or None
        The score of each row's fold rule minus its threshold, for a pseudo-outcome loss
        (:func:`learned_rule_treat`), or ``None``.  :func:`learned_rule_split` records its
        quantiles.
    fold_rules : numpy.ndarray or None
        ``(n, V)`` ``int8`` arm codes, the arm fold ``v``'s rule assigns row ``i``, or
        ``None`` for a frozen rule.  Row ``i``'s entry at its own fold is its realized rule,
        the arm of the 1 in ``values[i, :, 0]``.  The omitted-variable bound reads every
        column (:func:`fold_rules`).
    spread : FoldSpread or None
        The spread between the folds of the effect each row's rules read, on the outcome's own
        scale, for the value of the optimal rule of a cross-fitted two-arm fit, or ``None``.
        The allowance for regret reads it (:mod:`cleverly.inference.regret`).
    pair_rules : numpy.ndarray or None
        ``(n, V)`` ``int8`` arm codes: entry ``[i, u]`` of a row of fold ``v`` is the rule
        learned without ``u`` and ``v`` (:func:`learned_rule_pairs`), or ``None`` when the
        fit adds no covariance between folds.
    """

    margin: np.ndarray | None = None
    fold_rules: np.ndarray | None = None
    spread: FoldSpread | None = None
    pair_rules: np.ndarray | None = None

    def subset(self, index: Any) -> RegimeSet:
        """The set on a row subset, with the spread of those rows."""
        out = cast("_LearnedRuleRegimes", super().subset(index))
        idx = np.asarray(index)
        return out if self.spread is None else replace(out, spread=self.spread.subset(idx))


def fold_rules(nuisance: NuisanceEstimates) -> np.ndarray | None:
    """Return the rule of every fold at every row of one split of a learned-rule fit.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The nuisances of one split, whose regime set the fit built.

    Returns
    -------
    numpy.ndarray or None
        ``(n, V)`` ``int8`` arm codes in the order of ``nuisance.folds``, or ``None`` when
        the split stores none: a frozen rule's replay, which holds one realized rule per row.

    Raises
    ------
    RuntimeError
        If the entry of some row at its own fold differs from the row's realized rule.  The
        fit evaluates both from one fitted model, so this is a defect in cleverly.
    """
    regimes = nuisance.regimes
    rules = getattr(regimes, "fold_rules", None)
    if rules is None:
        return None
    if regimes is None:
        raise ValueError("realized_arms needs the regime set of a learned-rule fit")
    values = np.asarray(regimes.values)
    return check_fold_rules(rules, realized_arms(regimes), nuisance.folds, n_arms=values.shape[1])


#: :func:`fold_rules` under a name that the ``fold_rules=`` keyword of
#: :func:`freeze_learned_rule` does not shadow.
_stored_fold_rules = fold_rules


def pair_rules(nuisance: NuisanceEstimates) -> np.ndarray | None:
    """Return the rules learned without each pair of folds of one split.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The nuisances of one split, whose regime set the fit built.

    Returns
    -------
    numpy.ndarray or None
        ``(n, V)`` ``int8`` arm codes, entry ``[i, u]`` of a row of fold ``v`` the rule
        learned without ``u`` and ``v``, or ``None`` when the split holds none.

    Raises
    ------
    RuntimeError
        If the matrix does not match the split (:func:`check_pair_rules`).
    """
    regimes = nuisance.regimes
    rules = getattr(regimes, "pair_rules", None)
    if regimes is None or rules is None:
        return None
    n_arms = int(np.asarray(regimes.values).shape[1])
    return check_pair_rules(rules, realized_arms(regimes), nuisance.folds, n_arms=n_arms)


def whole_pair_rules(nuisances: Sequence[NuisanceEstimates]) -> list[NuisanceEstimates]:
    """Drop the rules of the fold pairs from every split when some split holds none.

    One result adds the covariance between folds to every estimate or to none, so a pair that
    one split cannot fit takes it from the whole result.

    Parameters
    ----------
    nuisances : sequence of NuisanceEstimates
        The nuisances of every split.

    Returns
    -------
    list of NuisanceEstimates
        The same nuisances, with or without their pair rules.
    """
    held = [getattr(item.regimes, "pair_rules", None) is not None for item in nuisances]
    if all(held) or not any(held):
        return list(nuisances)

    def dropped(regimes: RegimeSet) -> RegimeSet:
        if not isinstance(regimes, _LearnedRuleRegimes):
            return regimes
        return replace(regimes, pair_rules=None)

    return [
        replace(
            item,
            regimes=None if item.regimes is None else dropped(item.regimes),
            regimes_by_level={
                level: dropped(value) for level, value in item.regimes_by_level.items()
            },
        )
        for item in nuisances
    ]


#: :func:`pair_rules` under a name that the ``pair_rules=`` keywords do not shadow.
_stored_pair_rules = pair_rules


def check_pair_rules(
    rules: np.ndarray, realized: np.ndarray, folds: Folds, *, n_arms: int | None = None
) -> np.ndarray:
    """Check the rules of the fold pairs against the split and each row's realized rule.

    Parameters
    ----------
    rules : numpy.ndarray
        ``(n, V)`` ``int8`` arm codes, as :func:`learned_rule_pairs` returns them.
    realized : numpy.ndarray
        ``(n,)`` ``int8`` arm codes, the rule of each row's own fold.
    folds : Folds
        The split whose folds the columns follow, of at least three folds.
    n_arms : int or None
        The number of arms, which every code must stay below, or ``None`` to skip that
        check.

    Returns
    -------
    numpy.ndarray
        ``rules``.

    Raises
    ------
    RuntimeError
        If the split has fewer than three folds, or as :func:`check_fold_rules`.
    """
    if folds.n_folds < 3:
        raise RuntimeError(
            f"a split of {folds.n_folds} folds stores rules of fold pairs. This is a defect in "
            "cleverly."
        )
    return check_fold_rules(rules, realized, folds, n_arms=n_arms)


def check_fold_rules(
    rules: np.ndarray, realized: np.ndarray, folds: Folds, *, n_arms: int | None = None
) -> np.ndarray:
    """Check every fold's rule at every row against each row's realized rule.

    The fit runs it when it builds the regime set, and :func:`fold_rules` runs it again on
    every read, because a saved result can be edited.

    Parameters
    ----------
    rules : numpy.ndarray
        ``(n, V)`` ``int8`` arm codes, column ``v`` the rule of fold ``v`` at every row.
    realized : numpy.ndarray
        ``(n,)`` ``int8`` arm codes, the rule of each row's own fold.
    folds : Folds
        The split whose folds the columns follow.
    n_arms : int or None
        The number of arms, which every code must stay below, or ``None`` to skip that
        check.

    Returns
    -------
    numpy.ndarray
        ``rules`` as ``int8`` arm codes.

    Raises
    ------
    RuntimeError
        If the dtype or the shape does not match the split, if a code names no arm, or if
        the entry of some row at its own fold differs from its realized rule.  The fit
        evaluates both from one fitted model, so this is a defect in cleverly.
    """
    rules = np.asarray(rules)
    assignment = np.asarray(folds.assignment, dtype=int)
    if rules.dtype != np.int8 or rules.shape != (assignment.size, folds.n_folds):
        raise RuntimeError(
            f"the stored fold rules have dtype {rules.dtype} and shape {rules.shape}, and the "
            f"split needs int8 arm codes for {assignment.size} rows and {folds.n_folds} "
            "folds. This is a defect in cleverly."
        )
    if np.any(rules < 0) or (n_arms is not None and np.any(rules >= n_arms)):
        named = (
            "a negative arm code" if n_arms is None else f"an arm code outside 0 to {n_arms - 1}"
        )
        raise RuntimeError(f"a stored fold rule names {named}. This is a defect in cleverly.")
    realized = np.asarray(realized, dtype=np.int8)
    own = rules[np.arange(assignment.size), assignment]
    if not np.array_equal(own, realized):
        raise RuntimeError(
            f"the stored rule of {int(np.sum(own != realized))} rows at their own fold differs "
            "from the realized rule. The fit evaluates both from one fitted model, so this is "
            "a defect in cleverly; report it."
        )
    return rules


def _learned_rule_regimes(
    treat: np.ndarray,
    name: str,
    margin: np.ndarray | None = None,
    fold_rules: np.ndarray | None = None,
    known: RegimeSet | None = None,
    reference: float = 0.0,
    *,
    n_arms: int = 2,
    spread: FoldSpread | None = None,
    pair_rules: np.ndarray | None = None,
) -> RegimeSet:
    """The fold-local rule of every row, then any known regimes, as a :class:`RegimeSet`.

    The density of the rule is one-hot over the arms: ``values[i, a, 0]`` is ``1`` for the
    arm code ``a`` that the rule of row ``i``'s fold assigns, and ``0`` at every other arm.
    The rule's column is built directly, so no regime declaration is checked: the rule is
    learned, and the target that reads it is the learned-rule value, not a regime mean.
    The known regimes of ``interventions=`` (X11 (c)) follow as codes ``1`` to ``K``, with
    the densities :meth:`RegimeSet.evaluate` gave them, so one fluctuation targets every
    column on the same folds.

    Parameters
    ----------
    treat : numpy.ndarray
        The ``int8`` arm code of the rule of every row (:func:`learned_rule_treat`).
    name : str
        The name of the regime, the rule's label.
    margin : numpy.ndarray or None
        The rule learner's score minus its threshold at every row, or ``None``.
    fold_rules : numpy.ndarray or None
        Every fold's rule at every row, ``(n, V)`` ``int8`` arm codes, or ``None`` for a
        frozen rule.
    known : RegimeSet or None
        The evaluated known regimes declared beside the rule, or ``None``.
    reference : float
        The code contrasts are taken against: ``0`` when ``reference=`` names the learned
        rule or no known regime is declared, and ``1`` otherwise, which the contrast target
        reads as "the learned rule minus each known regime".
    n_arms : int
        The number of arms of the treatment.
    spread : FoldSpread or None
        The spread of the folds' effects at every row, or ``None``.
    pair_rules : numpy.ndarray or None
        The rules learned without each pair of folds (:func:`learned_rule_pairs`), or
        ``None``.

    Returns
    -------
    RegimeSet
        The rule, named ``name``, then the known regimes, over the ``n_arms`` arms.
    """
    treat = np.asarray(treat, dtype=np.int8)
    values = np.zeros((treat.size, n_arms, 1), dtype=float)
    values[np.arange(treat.size), treat, 0] = 1.0
    names: tuple[str, ...] = (name,)
    if known is not None:
        values = np.concatenate([values, np.asarray(known.values, dtype=float)], axis=2)
        names = (name, *known.names)
    if margin is None and fold_rules is None and pair_rules is None:
        return RegimeSet(names, values, float(reference))
    return _LearnedRuleRegimes(
        names,
        values,
        float(reference),
        None if margin is None else np.asarray(margin, dtype=float),
        None if fold_rules is None else np.asarray(fold_rules, dtype=np.int8),
        spread,
        pair_rules,
    )


def stacked_fold_estimates(
    nuisance: NuisanceEstimates, targeted: Any, weights: np.ndarray
) -> tuple[float, ...]:
    r"""Return each fold's weighted mean of the targeted value of its rule, on the outcome scale.

    The stacked report's estimate is the pooled weighted mean of
    :math:`\bar Q^*(d_i, W_i)` over every validation row, which equals
    :math:`\sum_v (W_v/W)\psi^*_{nv}` with these fold values.  The values are descriptive:
    pooled targeting solves the pooled score, not each fold's.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The split's cross-fitted nuisances, whose folds and one-hot regime the values read.
    targeted : InitialFit
        The targeted outcome regression of the split's fluctuation, on the fitted scale.
    weights : numpy.ndarray
        The observation weights of the rows.

    Returns
    -------
    tuple of float
        One value per fold, in the order of ``nuisance.folds``.
    """
    assert nuisance.regimes is not None
    density = np.asarray(nuisance.regimes.values[:, :, 0], dtype=float)
    predictions = np.column_stack(
        [np.asarray(targeted.arms[level], dtype=float) for level in targeted.levels]
    )
    mixture = np.einsum("ij,ij->i", density, predictions)
    weights = np.asarray(weights, dtype=float)
    scaler = nuisance.scaler
    out = []
    for _, test in nuisance.folds:
        value = float(np.average(mixture[test], weights=weights[test]))
        out.append(value if scaler.is_identity else float(scaler.unscale_level(value)))
    return tuple(out)


def learned_rule_split(
    rule: LearnedRule,
    nuisance: NuisanceEstimates,
    fold_estimates: Sequence[float],
    *,
    seed: int,
    estimate: float,
    scheme: str,
    weights: np.ndarray,
) -> LearnedRuleSplit:
    """Build the record of one split of a learned-rule fit.

    Parameters
    ----------
    rule : LearnedRule
        The declared rule.
    nuisance : NuisanceEstimates
        The split's cross-fitted nuisances, whose folds and regimes the record reads.
    fold_estimates : sequence of float
        The fold plug-in values, in the order of ``nuisance.folds``: the fold-evaluated
        report's own, or :func:`stacked_fold_estimates` under the stacked report.
    seed : int
        The split's seed.
    estimate : float
        The split's estimate under its report.
    scheme : str
        The report, one of :data:`SCHEMES`.
    weights : numpy.ndarray
        The observation weights of the rows, whose fold sums are the fold masses.

    Returns
    -------
    LearnedRuleSplit
        The per-fold summaries of the split.
    """
    _, gap = _plug_in_rule(nuisance)
    assert nuisance.regimes is not None
    treat = realized_arms(nuisance.regimes)
    n_arms = int(np.asarray(nuisance.regimes.values).shape[1])
    tests = [np.asarray(test) for _, test in nuisance.folds]
    learns = rule.loss != "plug_in" and not isinstance(rule, FrozenLearnedRule)
    margin = getattr(nuisance.regimes, "margin", None) if learns else None
    weights = np.asarray(weights, dtype=float)
    return LearnedRuleSplit(
        seed=int(seed),
        scheme=scheme,
        estimate=float(estimate),
        fold_sizes=tuple(int(test.size) for test in tests),
        fold_masses=tuple(float(np.sum(weights[test])) for test in tests),
        fold_estimates=tuple(float(value) for value in fold_estimates),
        arm_shares=tuple(
            tuple(float(share) for share in np.bincount(treat[test], minlength=n_arms) / test.size)
            for test in tests
        ),
        gap_quantiles=tuple(
            tuple(float(value) for value in np.quantile(gap[test], BLIP_QUANTILE_LEVELS))
            for test in tests
        ),
        score_quantiles=(
            ()
            if margin is None
            else tuple(
                tuple(float(value) for value in np.quantile(margin[test], BLIP_QUANTILE_LEVELS))
                for test in tests
            )
        ),
        inner_seeds=(tuple(inner_seed(seed, fold) for fold in range(len(tests))) if learns else ()),
        rule_disagreement=_rule_disagreement(nuisance),
    )


def _rule_disagreement(nuisance: NuisanceEstimates) -> float:
    """The share of rows at which the fold rules of one split do not all agree.

    ``nan`` when the split stores no fold rule (a frozen rule's replay), and ``0.0`` for the
    one pseudo-fold of an in-sample fit.
    """
    rules = fold_rules(nuisance)
    if rules is None:
        return float("nan")
    rules = np.asarray(rules)
    return float(np.mean(np.any(rules != rules[:, :1], axis=1)))


def learned_rule_record(
    rule: LearnedRule,
    splits: Sequence[LearnedRuleSplit],
    arms: Sequence[Any],
    *,
    estimand: str = "ey_learned_rule",
    intermediate_name: str | None = None,
    intermediate_level: float | None = None,
    intermediate_label: str | None = None,
    weighted: bool = False,
    strata: Sequence[str] = (),
    known_regimes: Sequence[str] = (),
    natural_course: str | None = None,
) -> LearnedRuleRecord:
    """Build the record of a learned-rule fit from the records of its splits.

    Parameters
    ----------
    rule : LearnedRule
        The declared rule.
    splits : sequence of LearnedRuleSplit
        One record per split, in the order of ``result.repeats``.
    arms : sequence
        The treatment levels in arm-code order
        (:attr:`~cleverly.data.CausalData.treatment_levels`).
    estimand : str
        The target the fit reports, ``"ey_learned_rule"`` or :data:`OPTIMAL_RULE_TARGET`.
    intermediate_name : str or None
        The intermediate column of a controlled-direct-effect fit, or ``None``.
    intermediate_level : float or None
        The level of the intermediate the result holds, or ``None`` (X11 (j)).
    intermediate_label : str or None
        The held level as a value of the intermediate column, for display.
    weighted : bool
        Whether the fit took observation weights.
    strata : sequence of str
        The baseline strata columns, or ``()``.
    known_regimes : sequence of str
        The names of the known regimes beside the rule, or ``()``.
    natural_course : str or None
        The name of the natural course beside the rule, or ``None``.

    Returns
    -------
    LearnedRuleRecord
        The record, with the rule's loss and the plain name of its learner.
    """
    from .._summary._learners import learner_name

    return LearnedRuleRecord(
        name=rule.name,
        splits=tuple(splits),
        loss=rule.loss,
        learner=None if rule.learner is None else learner_name(rule.learner),
        arms=tuple(str(arm) for arm in arms),
        estimand=estimand,
        intermediate_name=intermediate_name if intermediate_level is not None else None,
        intermediate_level=None if intermediate_level is None else float(intermediate_level),
        intermediate_label=intermediate_label if intermediate_level is not None else None,
        weighted=bool(weighted),
        strata=tuple(str(name) for name in strata),
        known_regimes=tuple(str(name) for name in known_regimes),
        natural_course=None if natural_course is None else str(natural_course),
    )


def _arm_estimands(estimands: Any) -> tuple[str, ...]:
    """The requested estimand names that belong to another parameter axis."""
    from ..targets import TARGETS

    if estimands is None or estimands == "all":
        return ()
    names = (estimands,) if isinstance(estimands, str) else tuple(estimands)
    return tuple(
        name for name in names if name in TARGETS and TARGETS[name].parameter_axis != "learned_rule"
    )


#: The contrast of the value of the optimal rule with a known regime (X11 (f3)).  Its
#: arithmetic is ``ate_learned_rule``'s; its target is the optimal value minus the regime's.
OPTIMAL_CONTRAST_TARGET = "ate_optimal_rule"

#: The targets of a learned-rule fit that read a known regime declared beside the rule
#: (X11 (c), (f3)).  A fit without ``interventions=`` reports none, and refuses each by name.
#: No simultaneous band covers them: ``simultaneous_bands()`` refuses them with
#: :data:`~cleverly.inference.multiplier.KNOWN_REGIME_BAND_REFUSAL`, and a fit skips its
#: default band (X11 (c2)).
CONTRAST_TARGETS: tuple[str, ...] = (
    "ey_known_regime",
    "ate_learned_rule",
    OPTIMAL_CONTRAST_TARGET,
    "ey_natural_course",
)

#: The target of the natural-course mean declared beside a learned rule
#: (:class:`~cleverly.interventions.NaturalCourse`).  It is reported only when one is declared.
NATURAL_COURSE_TARGET = "ey_natural_course"


def natural_course_of(estimator: Any) -> Any:
    """The :class:`~cleverly.interventions.NaturalCourse` declared beside the rule, or ``None``.

    Parameters
    ----------
    estimator : TMLE
        The estimator.

    Returns
    -------
    NaturalCourse or None
        The declared natural course of a learned-rule fit, or ``None``.
    """
    if getattr(estimator, "learned_rule", None) is None:
        return None
    return getattr(estimator, "natural_course", None)


def has_comparator(estimator: Any) -> bool:
    """Whether a learned-rule fit declares any comparator beside the rule.

    A comparator is a known regime of ``interventions=`` or a natural course.  Every check
    of the learned-rule path that asks whether the fit reports contrasts reads this, so a
    fit whose one comparator is the natural course reports its contrast.

    Parameters
    ----------
    estimator : TMLE
        The estimator.

    Returns
    -------
    bool
        ``True`` when a known regime or a natural course is declared.
    """
    return bool(getattr(estimator, "interventions", ())) or natural_course_of(estimator) is not None


def natural_course_intermediate_refusal(
    intermediate_name: str, *, holder: str, level: Any = None
) -> Refusal:
    """The refusal of a natural course beside a learned rule that holds an intermediate.

    The learned rule's value holds the intermediate at a level, and the natural course reads
    the observed course, in which it is not held, so their difference is not a contrast of
    two interventions.

    Parameters
    ----------
    intermediate_name : str
        The name of the intermediate column.
    holder : str
        The declaration that holds the level, such as
        ``"LearnedRuleContrast(intermediate=1)"``.
    level : float or None
        The held level, or ``None`` when the fit holds each level in turn.

    Returns
    -------
    Refusal
        A ``different_estimand`` record.
    """
    held = (
        "at each level z"
        if level is None
        else f"at {level:g}"
        if isinstance(level, (int, float))
        else f"at {level}"
    )
    return Refusal(
        RefusalReason.DIFFERENT_ESTIMAND,
        f"{holder} holds {intermediate_name} {held} in the learned rule's value, and "
        f"NaturalCourse() reads the observed course, in which {intermediate_name} is not "
        "held. Their difference mixes a controlled value with an uncontrolled one, which is "
        "not a contrast of two interventions.",
        alternative=(
            "Compare with a known regime at the held level, such as Static(0), or drop "
            "intermediate= to compare with the natural course."
        ),
    )


def _comparator_names(estimator: Any) -> list[str]:
    """The names of the declared comparators: the known regimes, then the natural course."""
    names = [str(item.name) for item in tuple(getattr(estimator, "interventions", ()) or ())]
    natural = natural_course_of(estimator)
    if natural is not None:
        names.append(str(natural.name))
    return names


#: The names that read the learned column as the value of the learned rules.  A fit of the
#: value of the optimal rule reports none of them (X11 (f), (f3)).
_LEARNED_FAMILY: tuple[str, ...] = ("ey_learned_rule", "ate_learned_rule")
_OPTIMAL_FAMILY: tuple[str, ...] = (OPTIMAL_RULE_TARGET, OPTIMAL_CONTRAST_TARGET)


def learned_rule_estimands(estimator: Any, names: Sequence[str]) -> tuple[str, ...]:
    """Resolve the estimands of a learned-rule fit: the value first, then its contrasts.

    The learned-rule axis registers :data:`CONTRAST_TARGETS` in its default report, and they
    read the known regimes of ``interventions=``.  A fit without them reports the learned-rule
    value alone.  An explicit request of either without ``interventions=`` refuses first, in
    :func:`learned_rule_configuration_refusal`.  The learned-rule value is always reported,
    first: the record ``result.extra["learned_rule"]`` describes it, and every contrast
    reads it.

    Parameters
    ----------
    estimator : TMLE
        The estimator.
    names : sequence of str
        The resolved estimand names.

    A fit whose ``estimands=`` names :data:`OPTIMAL_RULE_TARGET` reports the value of the
    optimal rule first (:func:`optimal_rule_requested`).  Beside known regimes it also
    reports ``ey_known_regime`` and ``ate_optimal_rule`` (X11 (f3)): both when the caller
    names ``ey_optimal_rule`` alone, as ``estimands=None`` reports both learned-rule
    contrasts, and otherwise the ones the caller names.  Its configuration refusal has
    refused every other name.  No other fit reports it, so ``estimands="all"`` leaves it out.

    Returns
    -------
    tuple of str
        ``names`` with ``ey_learned_rule`` first, and without the contrast targets on a
        learned-rule fit with no known regime; for a fit that names ``ey_optimal_rule``,
        that name first and then its contrast targets.  Any other fit's ``names``
        unchanged.
    """
    if getattr(estimator, "learned_rule", None) is None:
        return tuple(names)
    known = has_comparator(estimator)
    natural = natural_course_of(estimator) is not None
    if optimal_rule_requested(estimator):
        if not known:
            return (OPTIMAL_RULE_TARGET,)
        written = _requested(getattr(estimator, "estimands", None))
        contrasts = (
            "ey_known_regime",
            *((NATURAL_COURSE_TARGET,) if natural else ()),
            OPTIMAL_CONTRAST_TARGET,
        )
        asked = tuple(name for name in contrasts if name in written)
        return (OPTIMAL_RULE_TARGET, *(asked or contrasts))
    rest = [
        name
        for name in names
        if name not in ("ey_learned_rule", OPTIMAL_RULE_TARGET)
        and (known or name not in CONTRAST_TARGETS)
        and (natural or name != NATURAL_COURSE_TARGET)
    ]
    return ("ey_learned_rule", *rest)


def optimal_rule_requested(estimator: Any) -> bool:
    """Whether a learned-rule estimator targets the value of the optimal rule (X11 (f)).

    The fit targets it when its ``estimands=`` names :data:`OPTIMAL_RULE_TARGET`.  The
    default report and ``estimands="all"`` target the learned-rule value.

    Parameters
    ----------
    estimator : TMLE
        The estimator.

    Returns
    -------
    bool
        ``True`` for a learned-rule fit that names ``ey_optimal_rule``.
    """
    if getattr(estimator, "learned_rule", None) is None:
        return False
    return OPTIMAL_RULE_TARGET in _requested(getattr(estimator, "estimands", None))


def _requested(estimands: Any) -> tuple[str, ...]:
    """The estimand names a caller wrote, or ``()`` for the default or ``"all"``."""
    if estimands is None or estimands == "all":
        return ()
    return (estimands,) if isinstance(estimands, str) else tuple(estimands)


def learned_rule_retarget_refusal(estimator: Any, requested: Sequence[str]) -> Refusal | None:
    """The refusal of a retarget that asks a learned-rule fit for a target it cannot report.

    :meth:`~cleverly.estimators.TMLE.retarget` can name any target of the fit's axis, and a
    known-regime target on a fit without ``interventions=`` would otherwise return no
    estimate.  It refuses as the constructor refuses the same request.

    Parameters
    ----------
    estimator : TMLE
        The estimator.
    requested : sequence of str
        The targets the retarget names.

    Returns
    -------
    Refusal or None
        The ``INVALID_DECLARATION`` refusal, or ``None``.
    """
    if getattr(estimator, "learned_rule", None) is None:
        return None
    family = _family_refusal(estimator, requested)
    if family is not None:
        return family
    if has_comparator(estimator) and (
        natural_course_of(estimator) is not None or NATURAL_COURSE_TARGET not in requested
    ):
        return None
    if not any(name in CONTRAST_TARGETS for name in requested):
        return None
    return _contrast_refusal(estimator, requested)


def _family_refusal(estimator: Any, requested: Sequence[str]) -> Refusal | None:
    """Refuse a name that reads the learned column as the other target (X11 (f), (f3)).

    A fit of the value of the optimal rule reports ``ey_optimal_rule`` and
    ``ate_optimal_rule``; any other learned-rule fit reports ``ey_learned_rule`` and
    ``ate_learned_rule``.  A name of the other family would read the same estimate as the
    other target.
    """
    if optimal_rule_requested(estimator):
        foreign = [name for name in requested if name in _LEARNED_FAMILY]
        if not foreign:
            return None
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"{foreign} read the learned column as the value of the learned rules, and this "
            "fit reads it as the value of the optimal rule (ey_optimal_rule), a fixed "
            "parameter. One fit reports one of the two targets, and the contrast of the "
            "optimal value with a known regime is ate_optimal_rule.",
            alternative=(
                "Request estimands=['ey_optimal_rule'] with interventions= for the optimal "
                "value and its contrasts ate_optimal_rule, or estimands=None for the value "
                "of the learned rules and its contrasts ate_learned_rule."
            ),
        )
    foreign = [name for name in requested if name in _OPTIMAL_FAMILY]
    if not foreign:
        return None
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"{foreign} read the learned column as the value of the optimal rule, and this fit "
        "reads it as the value of the learned rules: its own estimands do not name "
        "ey_optimal_rule. A fit of the optimal value is declared with "
        "estimands=['ey_optimal_rule'], and its contrast with a known regime is "
        "ate_optimal_rule.",
        alternative=(
            "Request estimands=['ey_optimal_rule', 'ate_optimal_rule'] with interventions=, "
            "or estimands=None for the learned-rule contrasts ate_learned_rule."
        ),
    )


def _contrast_refusal(estimator: Any, requested: Sequence[str] | None = None) -> Refusal | None:
    """The refusal of a known-regime contrast that the learned-rule fit cannot report.

    Three declarations: a known-regime target without ``interventions=``, ``reference=``
    without ``interventions=``, and ``reference=`` naming a known regime, which would ask for
    a contrast of two known regimes.  A known regime that takes the learned rule's name is
    refused too, because every reported name would be ambiguous.  ``requested`` replaces
    the estimator's ``estimands=`` for a retarget, which names its own targets.
    """
    reference = getattr(estimator, "reference", None)
    rule = estimator.learned_rule
    names = _comparator_names(estimator)
    written = (
        _requested(getattr(estimator, "estimands", None)) if requested is None else tuple(requested)
    )
    if NATURAL_COURSE_TARGET in written and natural_course_of(estimator) is None:
        # R-d9: the natural-course mean is reported only beside a declared natural course.
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "estimands= names ey_natural_course, and interventions= declares no "
            "NaturalCourse(), so the fit has no natural-course mean to report.",
            alternative="Add NaturalCourse() to interventions= beside the learned rule.",
        )
    if not has_comparator(estimator):
        asked = [name for name in written if name in CONTRAST_TARGETS]
        if asked or reference is not None:
            named = [
                *([f"estimands={asked}"] if asked else []),
                *(["reference="] if reference is not None else []),
            ]
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                f"{' and '.join(named)} on a learned-rule fit read a comparator declared "
                "beside the rule with interventions=, a known regime or NaturalCourse(), and "
                "this fit declares none. Its one estimand is the value of its learned column, "
                "which has no contrast.",
                alternative=(
                    "Declare the comparators, for example interventions=[Static(1)] or "
                    "interventions=[NaturalCourse()], or drop "
                    f"{' and '.join(named)} to fit the learned-rule value alone."
                ),
            )
        return None
    if len(set(names)) != len(names):
        repeated = next(name for name in names if names.count(name) > 1)
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"two comparators of interventions= are both named {repeated!r}, so the reported "
            "values and contrasts could not tell them apart.",
            alternative="Give each comparator its own name=.",
        )
    if rule.name in names:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"the learned rule and a known regime of interventions= are both named "
            f"{rule.name!r}, so the reported values and contrasts could not tell them apart.",
            alternative=(
                "Give the learned rule another name, LearnedRule(name=...), or rename the regime."
            ),
        )
    if reference is not None and str(reference) != rule.name:
        if str(reference) in names:
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                f"reference={reference!r} names a known regime. On a learned-rule fit every "
                "contrast reads the learned rule: the learned rule minus each known regime by "
                "default, and each known regime minus the learned rule with reference= naming "
                "the learned rule. A contrast of two known regimes is a regime contrast, which "
                "a learned-rule fit does not report.",
                alternative=(
                    f"Leave reference=None, or pass reference={rule.name!r}. Fit the contrast "
                    "of two known regimes with "
                    "TMLE(interventions=[...], reference=...), a fit of its own."
                ),
            )
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"reference={reference!r} is neither the learned rule {rule.name!r} nor one of "
            f"the known regimes {names}.",
            alternative=f"Leave reference=None, or pass reference={rule.name!r}.",
        )
    return None


def learned_rule_configuration_refusal(estimator: Any) -> Refusal | None:
    """Return the refusal of a learned-rule estimator that no data can change, or ``None``.

    The first two rows of the learned-rule refusal table in
    ``docs/technical-reference/point-treatment-tmle.md``: a collaborative or doubly robust
    estimator, and ``learned_rule=`` beside another axis keyword or an arm estimand.  Known
    regimes beside the rule (``interventions=``, and ``reference=`` naming the learned rule)
    pass (X11 (c)); a contrast declaration they cannot report refuses here too.  The engine
    asks it at construction and again first in its preflight.

    Parameters
    ----------
    estimator : TMLE
        The estimator, with ``learned_rule`` set.

    Returns
    -------
    Refusal or None
        The refusal, an ``IMPLEMENTATION_GAP`` or ``INVALID_DECLARATION`` record, or
        ``None``.
    """
    method = getattr(estimator, "_assessment_method", "tmle")
    if method != "tmle":
        label = {"collaborative_tmle": "CTMLE", "drtmle": "DRTMLE"}[method]
        return _gap(
            f"{label} does not estimate the learned-rule value. No collaborative or doubly "
            f"robust learned-rule result was reviewed ({_F27}).",
            f"Fit the ordinary TMLE with learned_rule= and {LEARNED_RULE_CONFIGURATION}.",
            "F27",
        )
    axes = [
        keyword
        for keyword, value in (
            ("policies=", getattr(estimator, "policies", ())),
            ("incremental=", getattr(estimator, "incremental", ())),
            ("msm=", getattr(estimator, "msm", None) is not None),
        )
        if value
    ]
    if axes:
        return _gap(
            "learned_rule= estimates a data-adaptive value, and beside it known regimes of "
            f"interventions=. Another parameter axis ({', '.join(axes)}) needs a fit of its "
            "own, because one fluctuation cannot solve the score equations of two axes, and "
            f"{_X11.format(part='c2')} holds the joint fit.",
            f"Fit the learned-rule value without {' or '.join(axes)}, and fit the other "
            "target in a fit of its own.",
            "X11",
        )
    other = _arm_estimands(getattr(estimator, "estimands", None))
    regime = [name for name in other if name in ("ey_regime", "ate_regime")]
    if regime:
        return Refusal(
            RefusalReason.API_REDIRECTION,
            f"estimands={regime} are the estimands of a regime fit without learned_rule=. On "
            "a learned-rule fit, a known regime of interventions= reports its value as "
            "ey_known_regime and its contrast with the learned rule as ate_learned_rule.",
            alternative=(
                "Request estimands=['ey_learned_rule', 'ey_known_regime', 'ate_learned_rule'], "
                "or estimands=None for all three."
            ),
        )
    arm = [name for name in other if name not in regime]
    if arm:
        return Refusal(
            RefusalReason.API_REDIRECTION,
            f"learned_rule= reports the learned-rule value and its contrasts with known "
            f"regimes, and estimands={list(arm)} name arm estimands, which index the "
            "treatment arms rather than regimes. A contrast with a static arm is a contrast "
            "with the known regime that always assigns that arm.",
            alternative=(
                "Declare the arm as a static known regime beside the rule, "
                "interventions=[Static(1)] for the higher arm code, with estimands=None, and "
                "read ate_learned_rule[...] for the contrast."
            ),
        )
    if optimal_rule_requested(estimator):
        return _optimal_configuration_refusal(estimator)
    family = _family_refusal(estimator, _requested(getattr(estimator, "estimands", None)))
    if family is not None:
        return family
    return _contrast_refusal(estimator)


#: The fit of the value of the optimal rule and the settings it admits (X11 (f), (f3)).
_OPTIMAL_REMEDY = (
    "TMLE(learned_rule=LearnedRule(), estimands=['ey_optimal_rule']), which takes "
    "weights=, strata=, intermediate=, cross_fit=False and known regimes of interventions= "
    "beside the rule, each contrast reported as ate_optimal_rule"
)


def _optimal_configuration_refusal(estimator: Any) -> Refusal | None:
    """The declarations beside ``ey_optimal_rule`` that the fit cannot report (X11 (f), (f3)).

    The value of the optimal rule is the fit's estimand, and beside known regimes it reports
    their values (``ey_known_regime``) and its contrasts with them (``ate_optimal_rule``).
    A learned-rule name beside it would report the same number under two targets.  A
    contrast declaration without known regimes, or a ``reference=`` that names no learned
    rule, refuses as it does for the learned-rule value.
    """
    names = list(_requested(getattr(estimator, "estimands", None)))
    admitted = (
        OPTIMAL_RULE_TARGET,
        "ey_known_regime",
        NATURAL_COURSE_TARGET,
        OPTIMAL_CONTRAST_TARGET,
    )
    others = [name for name in names if name not in admitted]
    if others:
        contrast = (
            ", and the contrast of the optimal value with a known regime is ate_optimal_rule"
            if "ate_learned_rule" in others
            else ""
        )
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"estimands={names} names ey_optimal_rule beside {others}. A learned-rule fit "
            "has one estimate of its learned column, and ey_optimal_rule reads it as the "
            "value of the optimal rule, a fixed parameter, while ey_learned_rule reads it as "
            "the value of the rules the fit learned, a data-adaptive one. One fit reports "
            f"one of the two targets{contrast}.",
            alternative=(
                f"Request estimands=['ey_optimal_rule'] for the value of the optimal rule, "
                f"{_OPTIMAL_REMEDY}, or estimands=None for the value of the learned rules "
                "and its contrasts ate_learned_rule."
            ),
        )
    return _contrast_refusal(estimator)


def _data_refusal(
    data: CausalData,
    rule: LearnedRule | None = None,
    *,
    optimal: bool = False,
    natural_course: bool = False,
) -> Refusal | None:
    """The data rows of the learned-rule refusal table: the declarations no setting repairs.

    ``docs/technical-reference/point-treatment-tmle.md``, "Learned rules", holds the table.
    ``rule`` is the declared rule, which the row of a rule learner on more than two arms
    reads.  ``None`` skips that row.  ``optimal`` is whether the fit targets the value of
    the optimal rule, which the row of an EP rule's modifiers reads (R12).
    ``natural_course`` is whether a natural course is declared beside the rule, which the
    row of an intermediate reads.
    """
    if data.is_continuous_treatment:
        return _gap(
            "a learned rule over a continuous treatment is refused. No reviewed source "
            f"defines a learned rule over a dose for the learned-rule value ({_F27}). The "
            "learned-rule value needs an arm-coded treatment.",
            "A fit without learned_rule= can use "
            "TMLE(policies=[ModifiedPolicy(..., policy_kind='known')]) for a fixed policy on a "
            "continuous treatment.",
            "F27",
        )
    if (
        rule is not None
        and rule.loss == "ep"
        and not isinstance(rule, FrozenLearnedRule)
        and not data.is_binary_treatment
    ):
        return _gap(
            f"LearnedRule(loss='ep') over a treatment with {data.n_arms} arms is refused. "
            "loss='ep' learns one curve, the outcome-regression contrast of two arms projected "
            "onto the modifiers, and a rule over more arms needs a curve for each pair and a "
            f"rule that compares them, which is not built ({_X11.format(part='d2')}).",
            "LearnedRule() (loss='plug_in') learns the argmax rule over every arm from the "
            f"fit's own outcome regression, and {_FIXED_RULE} estimates a fixed rule on a "
            "categorical treatment.",
            "X11",
        )
    if (
        rule is not None
        and rule.loss != "plug_in"
        and not isinstance(rule, FrozenLearnedRule)
        and not data.is_binary_treatment
    ):
        return _gap(
            f"LearnedRule(loss={rule.loss!r}) over a treatment with {data.n_arms} arms is "
            "refused. Its pseudo-outcome (2A - 1) / g(A | W) (Y - Qbar(A, W)) + Qbar(1, W) - "
            "Qbar(0, W) and its rule 1{score > threshold} compare two arms, and no multi-arm "
            "loss is implemented (Luedtke and van der Laan 2016 state both losses for a "
            f"binary treatment; {_X11.format(part='d2')}).",
            "LearnedRule() (loss='plug_in') learns the argmax rule over every arm from the "
            f"fit's own outcome regression, and {_FIXED_RULE} estimates a fixed rule on a "
            "categorical treatment.",
            "X11",
        )
    if data.has_missing_outcome:
        return _gap(
            "a learned rule with missing outcomes (delta=) is refused. Van der Laan and "
            "Luedtke (2015) treat complete outcomes, and no audited result covers a "
            f"cross-fitted learned-rule fit with missing outcomes ({_F27}). "
            "The learned-rule value needs every outcome observed.",
            f"{_FIXED_RULE} takes delta= for a fixed rule.",
            "F27",
        )
    if (
        data.has_intermediate
        and rule is not None
        and rule.loss == "ep"
        and not isinstance(rule, FrozenLearnedRule)
    ):
        return _gap(
            "LearnedRule(loss='ep') with intermediate= is refused. loss='ep' builds its curve "
            "from the outcome regression given the treatment and the adjustment columns, and a "
            "rule's value with an intermediate also needs the regression given the "
            f"intermediate, which the EP fit does not build ({_X11.format(part='j2')}).",
            "LearnedRule() (loss='plug_in') learns the rule at each level z from the fit's own "
            "outcome regression at (a, z), and "
            f"{_FIXED_RULE} takes intermediate= for a fixed rule.",
            "X11",
        )
    if (
        data.has_intermediate
        and rule is not None
        and rule.loss != "plug_in"
        and not isinstance(rule, FrozenLearnedRule)
    ):
        return _gap(
            f"LearnedRule(loss={rule.loss!r}) with intermediate= is refused. Its "
            "pseudo-outcome (2A - 1) / g(A | W) (Y - Qbar(A, W)) + Qbar(1, W) - Qbar(0, W) "
            "does not read Z, so it would learn the rule of another blip. The rule at Z = z "
            "needs the pseudo-outcome 1{Z = z} (2A - 1) / (g(A | W) q(z | A, W)) "
            "(Y - Qbar(A, z, W)) + Qbar(1, z, W) - Qbar(0, z, W) and its own exact witness, "
            f"which are not built ({_X11.format(part='j2')}).",
            "LearnedRule() (loss='plug_in') learns the rule at each level z from the fit's own "
            "outcome regression at (a, z), and "
            f"{_FIXED_RULE} takes intermediate= for a fixed rule.",
            "X11",
        )
    ep_refusal = _ep_modifier_refusal(data, rule, optimal=optimal)
    if ep_refusal is not None:
        return ep_refusal
    if data.has_intermediate and natural_course:
        return natural_course_intermediate_refusal(
            str(data.intermediate_name or "Z"), holder="TMLE(learned_rule=...)"
        )
    if data.has_strata and data.cluster is not None:
        return _gap(
            "a learned rule with baseline strata (strata=) and clusters (id=) is refused under "
            "either report. Each stratum's variance would compare the cluster totals of its "
            "stratum, inside every validation fold under cv_evaluation=True and over the "
            "pooled validation rows under the stacked report, and neither variance nor its "
            "Student t reference has been checked (X28 in docs/roadmap.md).",
            "Fit the clustered learned-rule value without strata=, or the stratified "
            "learned-rule value without id=.",
            "X28",
        )
    return None


#: R6 for the EP rule learner: a modifier outside the adjustment columns.
EP_RULE_MODIFIER_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "Each modifier of LearnedRule(loss='ep') must be an adjustment column: the conditional "
    "effect given V is identified from the outcome regression given W only when V is part "
    "of W, and adding a column to W can break no unmeasured confounding.",
    alternative=(
        "Add the column to the adjustment set (covariates=, or PointTreatment(adjustment=...)) "
        "after checking that it is a baseline covariate, or drop it from the modifiers."
    ),
)

#: R12: the value of the optimal rule from an EP rule given fewer modifiers than ``W``.
EP_OPTIMAL_MODIFIERS_REFUSAL = Refusal(
    RefusalReason.DIFFERENT_ESTIMAND,
    "The EP rule learns the best rule given the modifiers, and the optimal value is defined "
    "over every adjustment column, so the two agree only when the modifiers are the whole "
    "adjustment set.",
    alternative=(
        "Declare modifiers equal to the adjustment columns, or request "
        "LearnedRuleValue(rule=LearnedRule(loss='ep', ...)) for the value of the learned rule."
    ),
)


def adjustment_columns(data: CausalData) -> tuple[str, ...]:
    """The adjustment columns of ``data`` as the caller named them.

    A categorical column that the data layer expanded into indicators is named once, by its
    own name, in place of its indicators.

    Parameters
    ----------
    data : CausalData
        The prepared data.

    Returns
    -------
    tuple of str
        The columns, in the order of the covariate matrix.
    """
    generated = {
        name: encoding.column for encoding in data.encodings for name in encoding.generated
    }
    out: list[str] = []
    for name in data.covariate_names:
        column = generated.get(name, name)
        if column not in out:
            out.append(column)
    return tuple(out)


def _ep_modifier_refusal(
    data: CausalData, rule: LearnedRule | None, *, optimal: bool
) -> Refusal | None:
    """R6 and R12 of the EP rule learner, or ``None`` (P1 plan section 1.4)."""
    if rule is None or rule.loss != "ep" or isinstance(rule, FrozenLearnedRule):
        return None
    adjustment = adjustment_columns(data)
    columns = tuple(rule.modifiers.columns)
    sources = data.covariate_sources
    twins = {
        sources.get(name, name): sources.get(twin, twin) for name, twin in data.duplicate_covariates
    }
    copies = [column for column in columns if column in twins and column not in adjustment]
    if copies:
        named = ", ".join(f"{column!r} copies {twins[column]!r}" for column in copies)
        return replace(
            EP_RULE_MODIFIER_REFUSAL,
            condition=(
                f"{copies} were dropped from the adjustment set as exact duplicates ({named}); "
                "declare the retained column as the modifier instead."
            ),
        )
    outside = [column for column in columns if column not in adjustment]
    if outside:
        return replace(
            EP_RULE_MODIFIER_REFUSAL,
            condition=f"{outside} are not adjustment columns. {EP_RULE_MODIFIER_REFUSAL.condition}",
        )
    if optimal and set(columns) != set(adjustment):
        missing = [column for column in adjustment if column not in columns]
        return replace(
            EP_OPTIMAL_MODIFIERS_REFUSAL,
            condition=(
                f"The modifiers leave out the adjustment columns {missing}. "
                f"{EP_OPTIMAL_MODIFIERS_REFUSAL.condition}"
            ),
        )
    return None


def outer_training_sizes(data: CausalData, estimator: Any) -> tuple[int, ...]:
    """Every size an outer training fold of ``estimator`` can have on ``data``, before the split.

    One fold (``cross_fit=False``, or no estimator) trains on every row.  Row folds of a
    ``V``-fold split hold ``floor(n / V)`` or ``ceil(n / V)`` rows.  Cluster folds hold whole
    clusters, so a held-out fold lies between the ``floor(C / V)`` smallest and the
    ``ceil(C / V)`` largest clusters.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    estimator : object or None
        The estimator, which carries ``cross_fit`` and ``n_folds``.

    Returns
    -------
    tuple of int
        The training sizes, ascending.
    """
    n = int(data.n)
    if estimator is None or not getattr(estimator, "cross_fit", True):
        return (n,)
    folds = int(getattr(estimator, "n_folds", 1) or 1)
    if folds <= 1:
        return (n,)
    if data.cluster is None:
        largest, smallest = -(-n // folds), n // folds
    else:
        _, counts = np.unique(np.asarray(data.cluster), return_counts=True)
        ordered = np.sort(counts)
        clusters = ordered.size
        largest = int(np.sum(ordered[::-1][: -(-clusters // folds)]))
        smallest = int(np.sum(ordered[: clusters // folds]))
    return tuple(range(max(n - largest, 1), n - smallest + 1))


def check_ep_rule_sieve(
    data: CausalData, rule: LearnedRule | None, training_sizes: tuple[int, ...] | None = None
) -> None:
    """Evaluate every member of an EP rule's sieve on the rows, before any learner.

    The check reads the modifier columns and the declared domains and levels, so a row
    outside a declared domain, an undeclared level, a basis that reads an undeclared domain
    (R3), a collinear member, or a declared size above the family's largest member refuses
    here rather than inside a fold.  A schedule is read at every size an outer training fold
    can have (:func:`outer_training_sizes`), since each fold's curve reads ``size_at`` of its
    own rows.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    rule : LearnedRule or None
        The declared rule; anything but an EP rule passes.
    training_sizes : tuple of int or None
        The outer training sizes, or ``None`` for ``data.n`` alone.

    Raises
    ------
    CapabilityError
        If a basis reads an undeclared domain or level, or a declared size exceeds the
        family's largest member at ``n`` or at an outer training size.
    DataError
        If a row breaks the modifier schema, or a member is collinear on the rows.
    """
    if rule is None or rule.loss != "ep" or isinstance(rule, FrozenLearnedRule):
        return
    from ..bases import Sieve
    from ..effect_modification import modifier_frame
    from ..estimators.ep import sieve_member, size_refusal

    modifiers = rule.modifiers
    sieve = rule.sieve if rule.sieve is not None else Sieve.default(modifiers)
    family = sieve.basis
    if sieve.chosen_by_cv:
        sizes: tuple[int, ...] = tuple(range(1, int(family.max_size) + 1))
    else:
        rows = (int(data.n),) if training_sizes is None else training_sizes
        declared: dict[int, int] = {}
        for m in rows:
            declared.setdefault(int(sieve.size_at(m)), m)
        for size, m in sorted(declared.items()):
            refusal = size_refusal(size, family, m)
            if refusal is not None:
                raise refusal
        sizes = tuple(sorted(declared))
    frame = modifier_frame(data, tuple(modifiers.columns))
    for size in sizes:
        design = np.asarray(sieve_member(family, size, modifiers).evaluate(frame, modifiers))
        rank = int(np.linalg.matrix_rank(design))
        if rank < design.shape[1]:
            raise DataError(
                f"the sieve member of size {size} of LearnedRule(loss='ep') is collinear on the "
                f"rows of the modifiers ({design.shape[1]} terms, rank {rank})"
            )


def learned_rule_scheme_refusal(estimator: Any, data: CausalData | None = None) -> Refusal | None:
    """Return the refusal of a learned-rule fit whose remedy is a setting, or ``None``.

    The setting rows of the learned-rule refusal table in
    ``docs/technical-reference/point-treatment-tmle.md``.  Each fold-policy row names the
    configuration that fits, :data:`LEARNED_RULE_CONFIGURATION`.  The row of
    ``repeats`` above 1 with clusters names ``repeats=1``, and it needs the data, so a
    caller without them skips it.

    ``repeats=R`` above 1 on rows is no refusal: the fit reports the mean over the ``R``
    splits (:func:`mean_over_splits`).  The median over splits estimates no defined
    parameter, so no setting reaches it.  ``cv_evaluation=False`` is no refusal either: the
    fit reports the stacked value, whose target weights fold :math:`v` by :math:`W_v/W`.
    Nor is ``cross_fit=False``: the fit reports the value of the one rule learned on every
    row (X11 (a)).  ``cross_fit=True`` with one fold meets the shared fold-policy refusal,
    whose in-sample offer names that change of target.

    Parameters
    ----------
    estimator : TMLE
        The estimator, with ``learned_rule`` set.
    data : CausalData or None
        The prepared data, or ``None`` before the data exist.

    Returns
    -------
    Refusal or None
        The refusal, or ``None``. The bootstrap row is an ``INFERENCE_GAP`` record, and
        the others are ``IMPLEMENTATION_GAP`` records.
    """
    if estimator.repeats != 1 and data is not None and data.cluster is not None:
        return _gap(
            f"the mean over {estimator.repeats} splits (repeats={estimator.repeats}) of a "
            "learned-rule value with clusters (id=) is refused. The averaged curve is centred "
            "on different cluster partitions, and it loses about 2V - V/R - 1 cluster degrees "
            "of freedom, for which no finite-sample correction is derived "
            f"({_X11.format(part='i2')}).",
            "Fit the clustered learned-rule value with repeats=1 (CrossFitting(repeats=1) on "
            "the method).",
            "X11",
        )
    if estimator.n_bootstrap:
        # The remedy keeps the caller's target and report: a cross-fitted caller keeps its
        # folds and its report (stacked or fold-evaluated, both registered), and an in-sample
        # caller (X11 (a)) keeps its in-sample fit. Only the bootstrap goes (X161-F4).
        alternative = (
            "Keep this fit and set n_bootstrap=0 (Inference(n_bootstrap=0) on the method). "
            "It reports the influence-curve interval under either report: the default stacked "
            "report (cv_evaluation=False) or the fold-evaluated one (cv_evaluation=True)."
            if estimator.cross_fit
            else "Fit the value of the full-sample rule with n_bootstrap=0 "
            "(Inference(n_bootstrap=0) on the method), which reports its influence-curve "
            "interval."
        )
        return Refusal(
            RefusalReason.INFERENCE_GAP,
            f"the learned-rule value refuses the full-refit bootstrap "
            f"(n_bootstrap={estimator.n_bootstrap}). Each resample relearns the rules, so each "
            f"draw has a different target ({_F27}).",
            alternative=alternative,
            roadmap="F27",
        )
    return None


#: The nuisance role of each learner-family option of an in-sample key, in words.
_FAMILY_ROLES: dict[str, str] = {
    "outcome_learner_family": "outcome learner",
    "treatment_learner_family": "treatment learner",
    "rule_learner_family": "rule learner",
}


def in_sample_learner_condition(estimator: Any, data: CausalData) -> Refusal | None:
    """Return the support condition of an in-sample learned-rule fit with an adaptive learner.

    An in-sample fit (``cross_fit=False``, X11 (a)) estimates the value of the one rule
    learned on every row.  Its interval needs condition C5a: the curve
    :math:`D^*(d_n, \bar Q^*_n, g_n)` lies in a :math:`P_0`-Donsker class with probability
    tending to one (van der Laan and Luedtke 2015, Section 6, Theorem 5).  A learner whose
    class :func:`~cleverly._support.nuisance_class` reads ``parametric``, ``donsker`` or
    ``known`` gives it, and an adaptive learner fitted on every row need not.  The fit runs,
    labelled experimental, and warns.

    Parameters
    ----------
    estimator : TMLE
        The estimator.
    data : CausalData
        The prepared data.

    Returns
    -------
    Refusal or None
        An ``INFERENCE_GAP`` condition that names the adaptive learners, or ``None`` for a
        cross-fitted fit, a fit that is not a learned-rule fit, or one whose learners all
        read ``donsker`` or ``known``.
    """
    if getattr(estimator, "learned_rule", None) is None or estimator.cross_fit:
        return None
    from .._support import in_sample_learned_rule_learners

    families = in_sample_learned_rule_learners(estimator, data)
    adaptive = [_FAMILY_ROLES[name] for name, family in families.items() if family == "adaptive"]
    if not adaptive:
        return None
    roles = " and ".join(adaptive)
    return Refusal(
        RefusalReason.INFERENCE_GAP,
        f"this in-sample learned-rule fit (cross_fit=False) uses an adaptive {roles}. The "
        "interval of the full-sample rule's value needs the influence curve at the fitted "
        "rule, outcome regression and treatment model to stay in a Donsker class (condition "
        "C5a; van der Laan and Luedtke 2015, Theorem 5), which an adaptive learner fitted on "
        "every row need not do, and then the interval can be too narrow",
        alternative=(
            "Cross-fitting (cross_fit=True with n_folds of at least 5; CrossFitting(enabled=True) "
            "on the method) removes condition C5a, and it estimates the cross-fitted "
            "learned-rule value, a different target. In "
            "sample, a learner from a Donsker class meets C5a: a fixed-dimension GLM such as "
            "LogisticRegression, LinearRegression or GLM, a penalized linear model such as "
            "LassoCV or RidgeCV, a pipeline of a fixed basis and such a model, or a class that "
            "declares cleverly_learner_family = 'donsker'."
        ),
    )


def refuse_learned_rule_composition(
    data: CausalData,
    estimator: Any = None,
    *,
    rule: LearnedRule | None = None,
    optimal: bool = False,
) -> None:
    """Refuse a learned-rule request that the learned-rule contract does not cover.

    The checks follow the refusal table of the learned-rule contract in
    ``docs/technical-reference/point-treatment-tmle.md``.  A refusal that no setting repairs comes
    before a refusal whose remedy is a setting.  So a caller who follows one remedy never meets an
    earlier refusal next.

    ======  ===================================================  ===================
    order   request                                              item
    ======  ===================================================  ===================
    1       ``CTMLE`` or ``DRTMLE``                              F27
    2       another axis keyword                                 X11 (c2)
            an arm estimand or ``ey_regime`` (a redirection)     none, a redirection
            a contrast declaration the fit cannot report         none, a declaration
            ``ey_optimal_rule`` beside a learned-rule name, or   none, a declaration
            ``ate_optimal_rule`` without ``ey_optimal_rule``
    3       a continuous treatment                               F27
    4       a rule learner (``loss="blip"``,                     X11 (d2)
            ``"weighted_classification"`` or ``"ep"``) on more
            than two arms
    5       missing outcomes, ``delta=``                         F27
    6       a rule learner with ``intermediate=``                X11 (j2)
            ``loss="ep"`` with a modifier outside ``W`` (R6)     none, a declaration
            ``ey_optimal_rule`` with ``loss="ep"`` and           none, another estimand
            modifiers narrower than ``W`` (R12)
            ``NaturalCourse()`` with ``intermediate=``           none, another estimand
    7       ``strata=`` with clusters, ``id=``                   X28
    8       ``repeats`` above 1 with clusters, ``id=``           X11 (i2)
    9       ``n_bootstrap`` above 0                              F27
    10      ``loss="blip"`` or ``"ep"`` with ``weights=`` and    none, a declaration
            a learner whose ``fit`` takes no ``sample_weight``
    ======  ===================================================  ===================

    After the table, an EP rule's sieve is evaluated on the rows
    (:func:`check_ep_rule_sieve`), which refuses a row outside a declared domain, an
    undeclared level or a collinear member before any learner.

    The simultaneous band is no row. A fit with known regimes skips the band over their
    values and contrasts, and ``summary()`` says why;
    :func:`~cleverly.inference.simultaneous_bands` called on them refuses (X11 (c2)).

    ``cross_fit=False`` is no row: it fits the value of the one rule learned on every row
    (X11 (a)).  ``cross_fit=True`` with one fold, and ``repeats`` above 1 without
    cross-fitting, meet the shared fold-policy refusals, whose in-sample offer names that
    change of target.

    More than two arms is no row: the plug-in rule is the argmax over every arm (X11 (d)).
    Nor is ``intermediate=`` with the plug-in rule: each level ``z`` learns its fold rules
    from the outcome regression at :math:`(a, z)` (X11 (j)).

    The value of the optimal rule (``ey_optimal_rule``) meets the rows of the learned-rule
    value with the same setting, and no row of its own but the declarations of row 2 and
    R12: it takes ``weights=``, ``strata=``, ``intermediate=``, ``cross_fit=False`` and known
    regimes beside it, whose contrasts it reports as ``ate_optimal_rule`` (X11 (f3)).

    ``TMLE`` runs it first in its preflight, before any learner.
    ``CausalStudy.identify`` runs it with no estimator and the estimand's rule, so the data
    rows refuse there.

    Parameters
    ----------
    data : CausalData
        The prepared data of the fit.
    estimator : TMLE or None
        The estimator, or ``None`` for the checks that read the data alone.
    rule : LearnedRule or None
        The declared rule when no estimator is passed, for the row of a rule learner on
        more than two arms.  The estimator's ``learned_rule`` otherwise.
    optimal : bool
        Whether the request targets the value of the optimal rule, when no estimator is
        passed (``CausalStudy.identify`` of an ``OptimalRuleValue``).  The estimator's
        ``estimands=`` decide it otherwise (:func:`optimal_rule_requested`).

    Raises
    ------
    CapabilityError
        If the request meets a row of the table.
    """
    refusal = None if estimator is None else learned_rule_configuration_refusal(estimator)
    if estimator is not None:
        rule = estimator.learned_rule
        optimal = optimal_rule_requested(estimator)
    mismatch = frozen_data_refusal(rule, data)
    if mismatch is not None:
        raise mismatch
    if refusal is None:
        natural = estimator is not None and natural_course_of(estimator) is not None
        refusal = _data_refusal(data, rule, optimal=optimal, natural_course=natural)
    if refusal is None and estimator is not None:
        refusal = learned_rule_scheme_refusal(estimator, data)
    if refusal is None and estimator is not None:
        refusal = _weighted_learner_refusal(estimator.learned_rule, data)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    check_ep_rule_sieve(data, rule, outer_training_sizes(data, estimator))


def _weighted_learner_refusal(rule: LearnedRule, data: CausalData) -> Refusal | None:
    """The last row of the table: a weighted blip fit whose learner takes no weights.

    Under ``weights=`` the rule is the rule of the weighted population, so the blip
    regression is weighted.  A learner whose ``fit`` takes no ``sample_weight`` would be fitted
    unweighted, and its rule would be the rule of the unweighted population.  Weighted
    classification refuses such a learner whatever the data, when the rule is declared.
    """
    if rule.loss not in ("blip", "ep") or rule.learner is None or not data.is_weighted:
        return None
    unweighted = _unweighted_member(rule.learner)
    if unweighted is None:
        return None
    if rule.loss == "ep":
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "LearnedRule(loss='ep') with weights= fits a weighted final stage of the EP curve, "
            f"so that the rule is the rule of the weighted population, and {unweighted} takes "
            "no sample_weight. Fitted without the weights, it would learn the curve of the "
            "unweighted population.",
            alternative=(
                "Drop learner= for weighted least squares on the sieve, or pass a regressor "
                "whose fit takes sample_weight."
            ),
        )
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        "LearnedRule(loss='blip') with weights= fits a weighted blip regression, so that "
        f"the rule is the rule of the weighted population, and {unweighted} takes no "
        "sample_weight. Fitted without the weights, it would learn the rule of the "
        "unweighted population.",
        alternative=(
            "Pass a regressor whose fit takes sample_weight, such as LinearRegression(), and "
            "for a SuperLearner a library whose every member's fit takes it."
        ),
    )
