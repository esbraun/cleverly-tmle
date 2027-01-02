r"""Omitted-variable-bias sensitivity analysis.

Positivity diagnostics tell you whether the data can support the estimate.  This
module answers a different question: *how strong would an unmeasured confounder
have to be to overturn the conclusion?*

Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2026) bound the bias from omitting a
confounder by a product of three interpretable pieces.  Their Theorem 2 gives the bias of a
linear functional, and Equation (14) in their Section 4 gives the bounds:

.. math::

    |\mathrm{bias}| \le |\rho| \sqrt{\frac{c_D^2}{1 - c_D^2}}\; c_Y\;
                       \underbrace{\sqrt{\sigma^2 \nu^2}}_{\text{bias scale}}

where, writing :math:`\alpha` for the Riesz representer of the target parameter,

* :math:`\sigma^2 = E[(Y - \bar Q(A, W))^2]` -- residual outcome variance,
* :math:`\nu^2 = E[\alpha(A, W)^2]` -- how hard the estimand has to work to
  extrapolate (it is large exactly when overlap is poor),
* ``cf_y`` -- the share of *residual* outcome variance the confounder would explain,
* ``cf_d`` -- the share of the Riesz representer's second moment that only the
  confounder adds; for the ATE, the gain in precision of the treatment model,
* ``rho`` -- how adversarially aligned those two are; ``rho = 1`` is the worst case.

:math:`\sqrt{\sigma^2 \nu^2}` is a scale, not the largest bias: the multiplier
``|rho| sqrt(cf_y cf_d / (1 - cf_d))`` exceeds 1 for strong confounders (about 2.85 at
``cf_y = cf_d = 0.9``).  The field that holds it keeps DoubleML's name, ``max_bias``.

Two things make this useful rather than merely formal.  First, the *robustness
value* :func:`robustness_value` inverts the bound: it reports the single number
``cf_y = cf_d = RV`` at which the conclusion would flip, so there is no need to
guess sensitivity parameters at all.  Second, :func:`benchmark` calibrates
``cf_y``/``cf_d`` against covariates you *did* measure -- "a confounder as strong as
age" is a claim a reader can evaluate, where "cf_y = 0.03" is not.

The parameterisation, including the definition of the benchmark gain statistics,
follows DoubleML's ``sensitivity_analysis``, so a strength means the same thing in both
libraries.  The confidence limits of an ATT or an ATC differ: this module adds the
influence term of the conditioning share to the curve of ``nu^2``, and
``DoubleMLIRM._sensitivity_element_est`` omits it (doubleml-for-py at ``b69f86ef``).  The
estimates differ too, because DoubleML fits a cross-fitted AIPW score and this package a
TMLE.

Inference.  Each bound has one-sided limits, from Theorem 4 in Section 4 of Chernozhukov et
al.  For the ATT and the ATC the curve of the doubly robust ``nu^2`` also carries
``-2 nu^2 (1{A = c} - p) / p``, the influence of the estimated share ``p`` of the
conditioning arm ``c``.  The paper gives this kind of term for the estimate only (Online
Appendix A, "Statistical Inference", Equation (15)).  :func:`_conditioning_share_influence`
holds this package's derivation.
The plug-in estimator of ``nu^2`` squares the fitted representer, so its curve needs the score
of the fitted treatment mechanism.  Its bounds publish limits when the mechanism is declared
known, or is a scikit-learn ``LogisticRegression`` with no penalty or a fixed L2 penalty,
in sample or cross-fitted (:mod:`cleverly.sensitivity._mechanism_stack`).  For such a
mechanism the bound reports the second-order corrected :math:`\hat\nu^2 - \hat B`
(:mod:`cleverly.sensitivity._second_order`) with the influence variance of the uncorrected
curve.  For any other learner it
reports the uncorrected :math:`E_n[\hat\alpha^2]` and publishes no limits
(docs/roadmap.md F26).

Scope: the bound applies to the linear functionals this library estimates -- the
counterfactual means, their contrasts against the reference arm, and the two conditional
effects.  With more than two arms those are named for the arms they are about, so the
estimand to ask for is ``"ate[medium vs low]"`` rather than ``"ate"``; it is one bound
per contrast, because :math:`\nu^2` is the second moment of *that contrast's* Riesz
representer.  Ratios are not linear functionals of the outcome regression, so use
:mod:`cleverly.sensitivity.evalue` for those.

Second mechanisms and strata (X82 part G).  A fit with a response mechanism, a declared
missing treatment, or an intermediate variable at a level ``z`` has a representer that also
divides by that mechanism: :math:`\Delta 1\{A = a\} / (g_a \pi_a)`, the composite
:math:`C_a / g_{c,a}`, or the controlled-direct-effect covariate with :math:`1\{Z = z\}`.
The functional is linear in the regression on the rows the representer reads, so
Theorem 2 of Chernozhukov et al. covers it.  :math:`\sigma^2` is then the mean over every
row of the residual masked to those rows, and ``cf_d`` measures a joint strength over the
treatment mechanism and the second one.  A stratum-conditional parameter restricts the
representer to the stratum and divides by its share, as the ATT divides by the share of its
arm, and the curve of ``nu^2`` carries the influence of that share.  The confidence limits
of these configurations resolve through the ``ovb_limit`` rows of
:mod:`cleverly.validation._interpretation`.  The ``ovb-limit-coverage`` study registers a
row for each single-feature rule and ``learned-rule-ovb-limits`` one for each learned-rule
feature set, on their measured configurations.  ``ovb-limit-default-level`` measured every
row at one-sided 95% and 97.5%, and any other fit or level prints its limits as descriptive.

Repeated cross-fitting (X82 part G).  A median fit has one bound per draw.
The reported bounds are the medians of the draws' bounds. Where available, each limit
combines variances and squared displacements by the median rule of the estimate. Each draw
is retargeted from its own nuisances for its influence curve.
:func:`sensitivity_elements` describes one draw,
named with ``repeat``.

Learned rules (X11 parts (n) and (n2)).  With every fold rule of every split held fixed,
each report of a learned-rule fit is a linear functional of the outcome regression: the
regime functional of :math:`g^\star(a \mid w) = \sum_v \omega_v 1\{a = d_v(w)\}`, with the
report's fold weights :math:`\omega_v` (``1/V`` fold-evaluated, :math:`W_v/W` stacked), over
every arm and at each level of an intermediate.  Its representer :math:`g^\star / g` is read
from the fit's stored matrix of every fold's rule at every row
(:mod:`cleverly.sensitivity._rule_bound`).  A stratum restricts it, a contrast subtracts the
comparator's representer (``1`` for the natural course), and the mean over ``R`` splits reads
:math:`\bar g^\star = R^{-1}\sum_r g^\star_r` as one draw.  The bound of the value of the
optimal rule reads the learned-rule bound of the same setting on one side and the largest
second moment over regimes on the side ``sup_side``.  The point bound's estimate of ``nu^2``
applies ``V - 1`` of the rules to rows they were learned on.  Its limits read instead the
fold-norm scale :math:`\bar\nu = \sum_v \omega_v \nu_v`, each :math:`\nu_v^2` scored only on
fold ``v``'s held-out rows (:func:`~cleverly.sensitivity._rule_bound.fold_norm_scale`), which
is at least the point scale in the population (each limit is clamped at its point end), and
the optimal value's other limit reads the exact known :math:`\nu^2_{\sup}` or the doubly
robust majorant
(:func:`~cleverly.sensitivity._rule_bound.majorant_weights`).  ``benchmark`` refits the short
model with every fold rule frozen and refuses a covariate that a rule reads; on the value of the
optimal rule it reads gains uniform over the regimes of the remaining covariates
(:func:`~cleverly.sensitivity._rule_bound.uniform_gains`).  A frozen-rule replay refuses
because it holds no fold rule.

Scope of the refusals: :data:`_FIT_WIDE_BOUND_RULES` refuses the fits below, for six
reasons.

* A DR-TMLE fit and a collaborative TMLE fit break a premise.  The ``nu^2`` score of
  Lemma 3 of Chernozhukov et al. and the standard error of their Theorem 4 assume a
  consistently estimated treatment mechanism.
* A fit indexed by a risk-ratio tilt mean is well posed.  Theorem 2 of Chernozhukov et al.
  covers it as a linear functional of the outcome regression, and no implementation is
  registered.  A regime, shift, MSM or learned-rule fit is covered (part G and X11 part
  (n)), and refuses only on the configurations :func:`_refuse_axis_configuration` and
  :func:`_refuse_learned_rule_bound` name.
* An ``ipsi`` fit is outside that theorem, because its estimand contains the treatment
  mechanism.
* A longitudinal fit has no registered derivation.
* A two-phase or case-control fit reports an augmented or stratum-centred curve, while the
  bound reads nuisance ``R^2`` and the i.i.d.-row variance of an ordinary fit.
* An arm-indexed fit that reports no counterfactual mean and no linear contrast has no
  parameter to bound.  A ratio-only fit, a population attributable risk or fraction, and
  a complete-outcome natural-course mean are such fits.

Every entry point in this module reaches those rules through :func:`sensitivity_elements`,
and :class:`~cleverly.assessment.SensitivityFacade` declares the same reason on the
matching capability rows, so a fit the bound refuses is never advertised as available.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ParamSpec, cast

import numpy as np
from scipy import optimize

from .. import _cautions as ca
from .._continuous_survival_family import refuse_continuous_survival
from .._inference_status import (
    UNREPORTED_INTERVAL_STATUSES,
    InferenceStatus,
    display_status,
    is_labelled,
)
from .._refusal import NO_ALTERNATIVE, Refusal, RefusalReason
from .._support import record_refusal_site, rule_conditions
from .._trial_family import refuse_augmented_trial
from .._typing import FloatArray, IntArray
from ..assessment import SENSITIVITY_ROUTES
from ..data.known_mechanism import known_score_fit, known_score_reader_refusal
from ..estimators.base import conditional_mass
from ..estimators.composite import composite_state
from ..estimators.ctmle import (
    CTMLEDerivativeFit,
    CTMLESelection,
    declares_no_selection,
    is_per_arm_oat,
)
from ..estimators.direct_effect import declares_intermediate, targeted_rows
from ..estimators.iptw import OPERATION_REFUSALS
from ..estimators.targeting import build_submodel
from ..exceptions import CapabilityError, DataError, refuse_inference
from ..inference.cluster import cross_validated_variance
from ..inference.cluster_jackknife import jackknife_fit
from ..inference.delta import one_sided_quantile
from ..inference.influence import ParameterEstimate, spread_name
from ..inference.replicate import REFIT_LIMIT_REFUSAL, refit_fit, variance_operator
from ..interventions.base import RegimeSet
from ..interventions.learned import (
    OPTIMAL_RULE_DOUBLY_ROBUST_NU2,
    OPTIMAL_RULE_TARGET,
    fold_rules,
    frozen_rule_replay,
    frozen_rules_in_place,
    learned_rule_benchmark_refusal,
    natural_course_of,
    reports_optimal_rule,
    rule_inputs,
    without_fold_covariance,
)
from ..learners._threads import carries_result_threads
from ..learners.crossfit import _FitSplits
from ..targets import parameter_stem
from ..targets.builtin import LEARNED_RULE_CODE
from ..utils.bounds import g_bounds_for
from ..utils.random import resolve_assessment_seed
from ._limits import bound_limits, moved_mean_half_width
from ._mechanism_stack import (
    MechanismRefusal,
    configuration_refusal,
    correction_refusal,
    plugin_mechanism_term,
)
from ._objects import RobustnessValue, SensitivityContour
from ._parameters import ArmParameter, reported_arm_parameters, stratum_parameter
from ._rule_bound import (
    FOLD_DISAGREEMENT_MIN,
    FOLD_T_MIN,
    NATURAL_COURSE_CODE,
    c6nu_failure,
    combined_rule_regimes,
    disagreement_counts,
    fold_norm_precision,
    fold_norm_scale,
    fold_weights,
    majorant_weights,
    split_mean_regimes,
    uniform_gains,
    vertex_moments,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._summary import Detail, Summary
    from ..data.causal_data import CausalData
    from ..estimators._nuisance import NuisanceEstimates, RepeatFit
    from ..estimators.base import TMLEResult
    from ..validation._interpretation import Resolution

__all__ = [
    "BenchmarkResult",
    "SensitivityBounds",
    "SensitivityElements",
    "benchmark",
    "omitted_variable_bounds",
    "robustness_value",
    "sensitivity_elements",
]

#: Targets for which the Riesz representer -- and therefore this bound -- is defined.
#:
#: Stems rather than reported names, since a multi-valued treatment names each parameter
#: for the arms it is about: ``ate[medium vs low]`` has a stem of ``ate`` and a
#: representer of its own.  :func:`~cleverly.sensitivity._parameters.arm_parameters` is
#: what turns a fit's arms into the names these stems produce.
LINEAR_ESTIMANDS: frozenset[str] = frozenset({"ate", "ey", "ey1", "ey0", "att", "atc"})

#: The stems of the regime, shift and MSM axes the bound covers (X82 part G).  Each is a
#: linear functional of the outcome regression with a known Riesz representer, read off
#: the fit's own clever covariate.  :func:`axis_parameters` turns a fit's codes into names.
AXIS_ESTIMANDS: frozenset[str] = frozenset(
    {
        "ey_regime",
        "ate_regime",
        "ey_policy",
        "ate_policy",
        "msm",
        "ey_learned_rule",
        "ey_optimal_rule",
        "ey_known_regime",
        "ate_learned_rule",
        "ate_optimal_rule",
        "cate_projection",
    }
)

#: The stem of a contrast of the learned rule with a known regime or the natural course
#: (X11 (c), (d)).  Its representer is the combined representer of the fold rules minus the
#: comparator's (X11 (n2)).
LEARNED_RULE_CONTRAST_STEM = "ate_learned_rule"

#: The stem of a contrast of the value of the optimal rule with a comparator (X11 (f3)).
OPTIMAL_RULE_CONTRAST_STEM = "ate_optimal_rule"

#: The stem of the natural course beside a learned rule.  Its mean reads the observed law
#: alone, so the bound refuses it as having nothing to bound.
NATURAL_COURSE_STEM = "ey_natural_course"

#: The stem of the learned-rule value (X11 part (n)).  With the fold rules held fixed it is
#: the regime functional of the stochastic regime that averages them, so it reuses the
#: regime fluctuation group and reads its representer from
#: :func:`~cleverly.sensitivity._rule_bound.combined_rule_regimes`.
LEARNED_RULE_STEM = "ey_learned_rule"

#: The stems whose representer reads the combined representer of the fit's fold rules: the
#: learned-rule value, the value of the optimal rule, whose lower side is that bound
#: (X11 (f3)), and the contrast of each with a comparator (X11 (n2)).
_RULE_VALUE_STEMS = frozenset(
    {LEARNED_RULE_STEM, OPTIMAL_RULE_TARGET, LEARNED_RULE_CONTRAST_STEM, OPTIMAL_RULE_CONTRAST_STEM}
)

#: The stems of the value of the optimal rule, whose side ``sup_side`` reads the largest
#: second moment over regimes (X11 (f3), (n2)).
_OPTIMAL_STEMS = frozenset({OPTIMAL_RULE_TARGET, OPTIMAL_RULE_CONTRAST_STEM})

#: The contrast stems of a learned-rule fit.
_RULE_CONTRAST_STEMS = frozenset({LEARNED_RULE_CONTRAST_STEM, OPTIMAL_RULE_CONTRAST_STEM})

#: The fluctuation group, and the part G feature, of each covered axis.
_AXIS_GROUPS: dict[str, tuple[str, str]] = {
    "regime": ("regime", "regime"),
    "policy": ("mtp", "shift"),
    "msm": ("msm", "msm"),
    "effect_modification": ("effect_modification", "projection"),
}

#: The two ratio scales an E-value answers for, and the pointer a refusal appends when a
#: request or a fit names one.  Offered for anything else, such as an attributable
#: fraction, the pointer sends the reader from one refusal to a second one.
_EVALUE_STEMS: frozenset[str] = frozenset({"rr", "or"})
_EVALUE_POINTER = " For a risk ratio or odds ratio use sensitivity.evalue()."

#: Accepted values of ``nu2_estimator``, in one place so the five docstrings that list
#: them and the refusal that rejects the rest cannot drift apart.
#: ``tests/unit/test_omitted_variable_refusals.py`` parses the ``{...}`` literal out of
#: every one of those docstrings and compares it with this tuple.
NU2_ESTIMATORS: tuple[str, ...] = ("auto", "doubly_robust", "plugin")

#: The capability rows :class:`~cleverly.assessment.SensitivityFacade` fills from this
#: module's refusal, named once so the tests that check those rows read the set rather
#: than respell it.  ``benchmark`` shares the refusal on every point fit.  On a
#: longitudinal fit it names its own missing derivation instead.  Read off
#: :data:`~cleverly.assessment.SENSITIVITY_ROUTES` rather than listed here, because that
#: table already says which operations this module answers, and a second list is the
#: registry its comment warns against.
OMITTED_VARIABLE_OPERATIONS: tuple[str, ...] = tuple(
    operation
    for operation, route in SENSITIVITY_ROUTES.items()
    if route.module == "omitted_variable"
)

#: What each non-arm parameter axis reports, named so the refusal says which functional
#: the bound is missing rather than which one the fit lacks.  ``ipsi`` is absent on
#: purpose: an incremental intervention is refused for a different reason, and
#: :func:`_refuse_non_arm_axis` states it separately.
_AXIS_NOUNS: dict[str, str] = {
    "rr_tilt": "A risk-ratio tilt mean",
}

#: The longitudinal stop. ``tests/unit/test_assessment_contract.py`` matches the declared
#: row against the raised error, and both read this one record. The citation names the
#: research-queue row that holds the missing law.
_LONGITUDINAL_BOUND_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "no longitudinal sensitivity derivation is registered: the bound needs a per-period "
    "latent law that identifies the bias of a sequential g-formula target "
    "(docs/roadmap.md F16 tracks this stop).",
    alternative=NO_ALTERNATIVE,
    roadmap="F16",
)

#: The clause both mechanism refusals end on.  Neither estimator assumes a consistent
#: treatment mechanism, and that assumption is what the published bound's ``nu^2`` and
#: its standard error are derived under.
_NO_NU2_DERIVATION = (
    "No derivation registered here gives nu^2, or the bound's standard error, for an "
    "estimator that does not assume a consistent treatment mechanism."
)

_DRTMLE_BOUND_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the omitted-variable bound has no nu^2 estimate for a 'drtmle' fit. The default "
    "estimator E[2 m(alpha_hat) - alpha_hat^2] equals nu_0^2 minus the squared error of "
    "the fitted representer, by the Riesz identity, so it falls exactly where the fitted "
    "mechanism is wrong, which is the case DR-TMLE guards against. The bound would be too "
    "narrow and the robustness value too large. " + _NO_NU2_DERIVATION,
    alternative=(
        "Pass assume_consistent_mechanism=True for a point bound that assumes a consistent "
        "treatment mechanism, or fit the ordinary TMLE on the same data for the bound and "
        "its limits."
    ),
    roadmap="X82",
)

_CTMLE_BOUND_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the omitted-variable bound has no nu^2 estimate for a 'collaborative_tmle' fit. The "
    "working mechanism conditions on a function V of W: the selected adjustment set W_S "
    "on the greedy, ordered and discrete paths, the selected candidate mechanism on the "
    "lasso and learners paths, and the fitted outcome regression under "
    "'oat'. Where the working mechanism is P(A | V) in the limit, the representer is "
    "E[alpha_W | A, V], whose second moment cannot exceed the second moment of alpha_W, "
    "while sigma^2 still comes from a regression on every "
    "declared covariate. The product sigma^2 nu^2 belongs to no single conditioning set, "
    "and the collaborative robustness value is optimistic by construction. " + _NO_NU2_DERIVATION,
    alternative=(
        "Pass assume_consistent_mechanism=True for a point bound that assumes a consistent "
        "treatment mechanism, or fit the ordinary TMLE on the same data for the bound and "
        "its limits."
    ),
    roadmap="X82",
)

#: The same refusal for the two collaborative fits that select nothing. Their mechanism
#: is fitted on every covariate, so the argument above does not apply to them, and the
#: sentence names the scope rule instead.
_CTMLE_FULL_CANDIDATE_BOUND_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the omitted-variable bound is not offered on a 'collaborative_tmle' fit. This fit "
    "selects nothing: a strategy='discrete' fit that declares one candidate, equal to the "
    "full adjustment set, or a strategy='learners' fit that declares no candidate, equals "
    "the ordinary TMLE fit. The bound reads the fitted method and has no collaborative "
    "route.",
    alternative="Fit the ordinary TMLE (TMLE, or TMLEMethod) on the same data for the bound.",
)

_ZERO_BIAS_LIMITS_REFUSAL = (
    "max_bias is zero: sqrt(sigma^2 nu^2) has no ordinary influence curve where "
    "sigma^2 nu^2 = 0, which holds when sigma^2 = 0 or nu^2 = 0, so the one-sided "
    "limits and confidence-limit robustness value are not available"
)

_UNREACHABLE_RV = "no equal strength reaches the null"


def _refuse_longitudinal(result: Any) -> Refusal | None:
    """Refuse any assessment family but ``point``.

    First in the table, and not by taste: :class:`~cleverly.longitudinal.LongitudinalData`
    declares no ``has_missing_outcome``, so a later rule would raise ``AttributeError`` on
    a longitudinal result instead of refusing it.
    """
    if getattr(result, "assessment_family", None) != "point":
        return _LONGITUDINAL_BOUND_REFUSAL
    return None


def _refuse_sampling_design(result: Any) -> Refusal | None:
    """Refuse a two-phase or case-control fit, whose curve is not the ordinary one (X7)."""
    from ..estimators.two_phase import BOUND_REFUSAL

    data = getattr(result, "data", None)
    if getattr(data, "two_phase", None) is not None or getattr(data, "case_control", None):
        return BOUND_REFUSAL
    return None


def _refuse_guarded_mechanism(result: Any) -> Refusal | None:
    """Refuse a DR-TMLE fit, whose estimator does not assume a consistent mechanism."""
    if result.fitted_method == "drtmle":
        return _DRTMLE_BOUND_REFUSAL
    return None


def _refuse_adaptive_iptw(result: Any) -> Refusal | None:
    """Refuse an AdaptiveIPTW fit, which has no outcome regression to take a residual from."""
    if result.fitted_method == "adaptive_iptw":
        return OPERATION_REFUSALS["omitted_variable"]
    return None


def _refuse_selected_mechanism(result: Any) -> Refusal | None:
    """Refuse a collaborative fit, whose representer comes from a selected working g.

    The fits that select nothing have their own sentence. The selection records the
    declared ``"discrete"`` list as its path, and a ``"learners"`` path is the declared list
    followed by the terminal candidate, so the path without its last entry stands for the
    declared ``"learners"`` list.

    A ``"derivative"`` fit (C-TMLE0) selects nothing and assumes a consistent mechanism as
    the ordinary TMLE does, so the bound admits it. Its ``benchmark`` refit meets the refit
    refusal of a fit that declared propensity arrays.
    """
    if result.fitted_method != "collaborative_tmle":
        return None
    selection = result.extra.get("ctmle")
    if isinstance(selection, CTMLEDerivativeFit):
        return None
    if isinstance(selection, CTMLESelection) and declares_no_selection(
        selection.strategy,
        selection.path,
        selection.path[:-1] if selection.strategy == "learners" else None,
        selection.covariates,
    ):
        return _CTMLE_FULL_CANDIDATE_BOUND_REFUSAL
    return _CTMLE_BOUND_REFUSAL


def _refuse_non_arm_axis(result: Any) -> Refusal | None:
    """Refuse a fit whose counterfactuals are indexed by anything but an arm.

    A regime, a shift, an MSM coefficient and a learned-rule value are covered, and pass
    unless their configuration refuses (:func:`_refuse_axis_configuration`,
    :func:`_refuse_learned_rule_bound`).  A risk-ratio tilt mean is a linear functional of
    the outcome regression with a Riesz representer, so its bound is well posed and
    unimplemented.  An incremental intervention builds its density out of the estimated
    mechanism, so the mechanism is part of the estimand rather than a nuisance the bound
    conditions on, and the regression-only bound does not cover it.
    """
    axis = result.config.parameter_axis
    if axis == "arm":
        return None
    if axis == "learned_rule":
        return _refuse_learned_rule_bound(result)
    if axis == "ipsi":
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "the omitted-variable bound does not cover a fit whose parameters are indexed "
            "by 'ipsi'. An incremental intervention tilts the treatment mechanism, so the "
            "mechanism is part of the estimand rather than a nuisance the bound conditions "
            "on. Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis (2026) bound the bias "
            "of a linear functional of the outcome regression alone.",
        )
    if axis in _AXIS_GROUPS:
        return _refuse_axis_configuration(result, axis)
    noun = _AXIS_NOUNS[axis]
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"the omitted-variable bound is not implemented for a fit whose parameters are "
        f"indexed by {axis!r}. {noun} is a linear functional of the outcome regression, "
        f"and it has a Riesz representer, so the bound is well posed here and no "
        f"implementation of it is registered. The implemented bound covers the "
        f"arm-indexed linear estimands {sorted(LINEAR_ESTIMANDS)} and the regime, shift "
        f"and MSM parameters {sorted(AXIS_ESTIMANDS)}.",
        alternative=NO_ALTERNATIVE,
        roadmap="X82",
    )


def _refuse_learned_rule_bound(result: Any) -> Refusal | None:
    r"""Refuse a learned-rule fit whose fold rules the bound cannot read.

    Every setting of a learned-rule fit has a combined representer once its fold rules are
    held fixed (:mod:`cleverly.sensitivity._rule_bound`), so only a fit of a
    :class:`~cleverly.interventions.FrozenLearnedRule` refuses: it holds one realized rule per
    row and no fold rule, so the stochastic regime that averages the fold rules has no value
    off the realized one.  The value of the optimal rule (X11 (f3)) reads the learned-rule
    bound on its lower side, so it shares the refusal.
    """
    if getattr(result._repeats[0].nuisance.regimes, "fold_rules", None) is None:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "the omitted-variable bound of a learned-rule value reads every fold's rule at "
            "every row, and this fit evaluates a FrozenLearnedRule, which holds one realized "
            "rule per row of the fit it was frozen from and no fold rule, so this fit has no "
            "combined regime of its own.",
            alternative=(
                "Run the bound on the learned-rule fit that the rule was frozen from, whose "
                "regime set holds every fold's rule."
            ),
        )
    return None


def _axis_gap(what: str, why: str) -> Refusal:
    """An implementation gap on a covered axis, in one sentence form."""
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"the omitted-variable bound covers a {what} only in its basic form, and {why}.",
        alternative=NO_ALTERNATIVE,
        roadmap="X82",
    )


def _refuse_axis_configuration(result: Any, axis: str) -> Refusal | None:
    """Refuse the regime, shift and MSM configurations whose representer is not derived.

    The bound reads the fit's own clever covariate.  A continuous-dose or non-identity MSM,
    and a randomized, fold-tuned or joint policy, change that covariate or the functional
    in a way that no derivation here covers.
    """
    nuisance = result._repeats[0].nuisance
    if axis == "effect_modification":
        return _refuse_projection_configuration(result)
    if axis == "msm":
        msm = nuisance.msm
        if msm is not None and msm.continuous:
            return _axis_gap(
                "working-model coefficient",
                "a continuous-dose MSM reads the treatment density at quadrature doses, "
                "whose representer and Gram matrix the bound does not rebuild",
            )
        if msm is not None and str(msm.link) != "identity":
            return _axis_gap(
                "working-model coefficient",
                f"under link={msm.link!r} the coefficient is not linear in the outcome "
                "regression, so it has no Riesz representer",
            )
    if axis == "policy":
        policies = nuisance.policies
        if policies is not None and any(
            getattr(policies, name) is not None
            for name in ("mixing", "component_rows", "curve_terms", "joint")
        ):
            return _axis_gap(
                "modified-policy mean",
                "a randomized, fold-tuned, fitted or joint policy set mixes components whose "
                "representers the bound does not combine",
            )
        if policies is not None and not _atomic_policy_doses(result.data, policies.shifted):
            return _axis_gap(
                "modified-policy mean",
                "a policy on a continuous dose reads a fitted conditional density, and the "
                "bound has no derived Riesz representer or nu^2 guarantee for it; declare "
                "dose_atoms that hold every observed and shifted dose",
            )
    return None


#: R-ovb-strata of the P1 PR 3 plan: a stratified projection reports stratum and marginal
#: coefficients, whose representers the bound does not rebuild.
PROJECTION_STRATA_BOUND_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the omitted-variable bound of a projection coefficient is not built for a stratified "
    "projection, whose stratum and marginal coefficients read different representers.",
    alternative="Fit the projection without strata=, with the stratum in the basis.",
    roadmap="X82",
)


def _refuse_projection_configuration(result: Any) -> Refusal | None:
    r"""Refuse the projections whose coefficient the bound has no representer for (P1 PR 3).

    A difference-scale coefficient :math:`e_j^\top M^{-1} E[\varphi(V)\{\bar Q(t, W) -
    \bar Q(r, W)\}]` is linear in the outcome regression for the fixed Gram matrix
    :math:`M = E[\varphi \varphi^\top]`, which reads only ``V``. A log-ratio coefficient is
    not linear in it (R-ovb-ratio), and a stratified projection's coefficients read other
    representers (R-ovb-strata).
    """
    spec = result._repeats[0].nuisance.effect_modification
    if spec is not None and str(spec.scale) != "difference":
        return _axis_gap(
            "projection coefficient",
            "a log-ratio coefficient is not linear in the outcome regression, so the "
            "linearized bound it would need is not derived",
        )
    if bool(getattr(result.data, "has_strata", False)):
        return PROJECTION_STRATA_BOUND_REFUSAL
    return None


def _atomic_policy_doses(data: Any, shifted: np.ndarray) -> bool:
    """Whether every observed dose and every shifted dose is a declared dose atom.

    The bound's representer for a shift is the density ratio of the induced law over the
    fitted law.  On a dose that the atoms carry, that ratio is a ratio of point masses.
    """
    atoms = np.asarray(getattr(data, "dose_atoms", ()), dtype=float)
    if atoms.size == 0:
        return False
    treatment = np.asarray(data.treatment, dtype=float)
    observed = getattr(data, "treatment_observed", None)
    if observed is not None:
        treatment = treatment[np.asarray(observed, dtype=bool)]
    doses = np.concatenate([treatment.reshape(-1), np.asarray(shifted, dtype=float).reshape(-1)])
    doses = doses[np.isfinite(doses)]
    return bool(np.all(np.isin(doses, atoms)))


def axis_parameters(result: TMLEResult) -> dict[str, ArmParameter]:
    """The reported regime, shift and MSM parameters the bound covers, by name.

    Composed forward through :func:`~cleverly.targets.parameter_name` from the codes the
    fit carries, as :mod:`cleverly.sensitivity.missingness` composes them for the tilt.
    Each parameter keeps its code in ``arm`` and its reference code in ``versus``.

    Parameters
    ----------
    result : TMLEResult
        A point-treatment result.

    Returns
    -------
    dict
        Each reported name and its parameter.  Empty on any other axis.
    """
    from ..targets import parameter_name

    axis = getattr(getattr(result, "config", None), "parameter_axis", None)
    if getattr(result, "assessment_family", None) != "point":
        return {}
    if axis == "learned_rule":
        regimes = result._repeats[0].nuisance.regimes
        if regimes is None:
            return {}
        # The learned-rule value, or the value of the optimal rule (X11 (f3)), then the value
        # of each known regime declared beside the rule (X11 (c)), which is a regime
        # parameter of its own column.
        optimal = reports_optimal_rule(result)
        rule_stem = OPTIMAL_RULE_TARGET if optimal else LEARNED_RULE_STEM
        contrast = OPTIMAL_RULE_CONTRAST_STEM if optimal else LEARNED_RULE_CONTRAST_STEM
        labels = dict(regimes.labels)
        natural = _natural_course_label(result)
        if natural is not None:
            labels[NATURAL_COURSE_CODE] = natural
        learned: dict[str, ArmParameter] = {}
        for code in regimes.codes:
            stem = rule_stem if code == 0.0 else "ey_known_regime"
            name = parameter_name(stem, arm=regimes.labels[code])
            if name in result.estimates:
                learned[name] = ArmParameter(name, stem, "regime", code)
        # Only the reported orientation owns the alias. Natural course has no column.
        for code in labels:
            if code == 0.0:
                continue
            flip = (
                result.estimator._natural_course_flip()
                if code == NATURAL_COURSE_CODE
                else regimes.reference == 0.0
            )
            arm, versus = (code, 0.0) if flip else (0.0, code)
            name = parameter_name(contrast, arm=labels[arm], versus=labels[versus])
            if name in result.estimates:
                learned[name] = ArmParameter(name, contrast, "regime", arm, versus)
        return learned
    if axis not in _AXIS_GROUPS:
        return {}
    group = _AXIS_GROUPS[axis][0]
    nuisance = result._repeats[0].nuisance
    estimates = result.estimates
    out: dict[str, ArmParameter] = {}
    if axis == "msm":
        msm = nuisance.msm
        if msm is None:
            return {}
        for code in msm.codes:
            name = parameter_name("msm", arm=msm.labels[code])
            if name in estimates:
                out[name] = ArmParameter(name, "msm", group, code)
        return out
    if axis == "effect_modification":
        spec = nuisance.effect_modification
        if spec is None or str(spec.scale) != "difference":
            return {}
        for code in spec.codes:
            name = parameter_name("cate_projection", arm=spec.labels[code])
            if name in estimates:
                out[name] = ArmParameter(name, "cate_projection", group, code)
        return out
    codes = nuisance.regimes if axis == "regime" else nuisance.policies
    if codes is None:
        return {}
    level, contrast = (
        ("ey_regime", "ate_regime") if axis == "regime" else ("ey_policy", "ate_policy")
    )
    labels = codes.labels
    reference = float(codes.reference)
    for code in codes.codes:
        name = parameter_name(level, arm=labels[code])
        if name in estimates:
            out[name] = ArmParameter(name, level, group, code)
        if code == reference:
            continue
        name = parameter_name(contrast, arm=labels[code], versus=labels[reference])
        if name in estimates:
            out[name] = ArmParameter(name, contrast, group, code, reference)
    return out


def _bound_parameters(result: TMLEResult) -> dict[str, ArmParameter]:
    """Every reported parameter the bound applies to: the arm ones and the axis ones."""
    return {**reported_arm_parameters(result), **axis_parameters(result)}


def _natural_course_label(result: Any) -> str | None:
    """The label of the natural course a learned-rule fit declares beside its rule, or ``None``."""
    estimator = getattr(result, "estimator", None)
    natural = None if estimator is None else natural_course_of(estimator)
    return None if natural is None else str(natural.name)


def _rule_stratum_parameter(result: TMLEResult, estimand: str) -> ArmParameter | None:
    """The stratum-conditional learned-rule parameter a reported alias names, or ``None``.

    A stratified learned-rule fit reports each value and contrast inside each baseline
    stratum under :func:`~cleverly.targets.base.stratum_alias`.  The parameter keeps the
    marginal one's codes and adds the stratum's, so the bound restricts the combined
    representer to the stratum's rows and divides by the pooled share.
    """
    from ..targets.base import stratum_alias

    data = result.data
    if not bool(getattr(data, "has_strata", False)) or estimand not in result.estimates:
        return None
    if getattr(getattr(result, "config", None), "parameter_axis", None) != "learned_rule":
        return None
    for marginal in axis_parameters(result).values():
        for code in range(int(data.n_strata)):
            if stratum_alias(marginal.name, data.stratum_label(code)) == estimand:
                return replace(marginal, name=estimand, stratum=code)
    return None


def _refuse_unbounded_parameters(result: Any) -> Refusal | None:
    """Refuse an arm-indexed fit that reports no parameter the bound applies to.

    The predicate is :func:`~cleverly.sensitivity._parameters.reported_arm_parameters`,
    which :func:`resolve_parameter` reads for the same fit, so no request can lift this
    rule.  A ratio-only fit, a population attributable risk or fraction, and a
    complete-outcome natural-course mean each report none, so every call on such a fit
    refuses, and the five rows read this rule.  The rule follows ``parameter_axis``,
    because its sentence describes an arm-indexed fit.  The E-value pointer is appended
    only on a fit that reports a risk ratio or an odds ratio, the two scales the E-value
    answers for.
    """
    if _bound_parameters(result):
        return None
    ratio = any(parameter_stem(name) in _EVALUE_STEMS for name in result.estimates)
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        "the omitted-variable bound applies to the arm-indexed linear estimands "
        f"{sorted(LINEAR_ESTIMANDS)}, and this arm-indexed fit reported none of them: "
        f"it reported {sorted(result.estimates)}. One bound is the second moment of "
        "one contrast's own Riesz representer, so ask the fit for a counterfactual "
        "mean or a contrast of arms.",
        alternative=_EVALUE_POINTER.strip() if ratio else None,
    )


#: Every omitted-variable refusal that the requested estimand cannot change, in the one
#: order the five entry points and the capability rows both use.  The table is ordered and
#: each rule assumes its predecessors returned ``None``: ``longitudinal`` establishes that
#: the result carries a point-treatment ``data`` and ``config`` at all, which every rule
#: after it reads.  ``bound_parameters`` follows ``parameter_axis``, because its sentence
#: names an arm-indexed fit.  A fit with ``repeats`` above one passes every rule: each draw
#: has its own bound, and :func:`omitted_variable_bounds` combines them by the median rule.
#: The names are the introspection contract; a test reads them to pin the order without
#: respelling a message.
_FIT_WIDE_BOUND_RULES: tuple[tuple[str, Callable[[Any], Refusal | None]], ...] = (
    ("longitudinal", _refuse_longitudinal),
    ("sampling_design", _refuse_sampling_design),
    ("drtmle", _refuse_guarded_mechanism),
    ("adaptive_iptw", _refuse_adaptive_iptw),
    ("collaborative_tmle", _refuse_selected_mechanism),
    ("parameter_axis", _refuse_non_arm_axis),
    ("bound_parameters", _refuse_unbounded_parameters),
)


def fit_wide_bound_refusal(result: Any) -> Refusal | None:
    """Return the first omitted-variable refusal that applies to the whole fit.

    Every boundary in :data:`_FIT_WIDE_BOUND_RULES` is reachable from capability reporting
    and from execution, and the requested estimand cannot change its verdict.  One helper
    answers both callers, so a fit the bound refuses is never advertised as available.
    Estimand-specific checks stay in :func:`resolve_parameter`.

    Parameters
    ----------
    result : Any
        Fitted result inspected by this module or by its assessment facade.

    Returns
    -------
    Refusal or None
        The first fit-wide refusal, or ``None`` when no fit-wide boundary applies.
    """
    for _name, rule in _FIT_WIDE_BOUND_RULES:
        refusal = rule(result)
        if refusal is not None:
            return refusal
    return None


@dataclass(frozen=True, repr=False)
class SensitivityElements:
    r"""The ingredients of the bias bound for one estimand.

    Parameters
    ----------
    estimand : str
        Alias of the estimand these elements describe.
    sigma2 : float
        :math:`E[R (Y - \bar Q^*(A, W))^2]`, the residual outcome variance, with ``R`` the
        indicator of the rows the representer reads, averaged over every row.  ``R`` is one
        on complete data, :math:`\Delta` with a response mechanism, and also
        :math:`1\{Z = z\}` or :math:`1\{S = s\}` for an intermediate or a stratum.
    nu2 : float
        :math:`E[\alpha(A, W)^2]`, the second moment of the Riesz representer.  Under the
        plug-in estimator with a correction, :math:`E_n[\hat\alpha^2] - \hat B`.
    max_bias : float
        :math:`\sqrt{\sigma^2 \nu^2}`, the bias scale. The bound multiplies it by
        ``|rho| sqrt(cf_y cf_d / (1 - cf_d))``, which can exceed 1, so it is not the
        largest bias. The name follows DoubleML.
    psi_sigma2 : ndarray
        Influence curve of ``sigma2``.
    psi_nu2 : ndarray or None
        Influence curve of ``nu2`` under the doubly robust estimator: the score of Lemma 3
        of Chernozhukov et al. (2026), plus the influence of the conditioning share for the
        ATT and the ATC.  Under the plug-in estimator it adds the term of the fitted mechanism.
        ``None`` under the plug-in estimator when the mechanism is neither declared known nor
        a qualifying ``LogisticRegression`` (docs/roadmap.md F26).
    psi_max_bias : ndarray or None
        Influence curve of ``max_bias``, as in Theorem 4 of the same paper, so the
        bias-adjusted bounds get confidence limits rather than being treated as known
        constants. ``None`` under the plug-in estimator or when ``max_bias`` is zero.
    cautions : tuple of Caution
        What may make the reported intervals misleading.
    assumptions : tuple of str
        What the reported intervals assume.

    riesz_representer : ndarray
        ``(n,)`` values of :math:`\\alpha(A, W)` for the targeted functional.
    nu2_estimator : str
        Which estimator of ``nu2`` produced these values.
    limit_refusal : MechanismRefusal or None
        Why the plug-in estimator publishes no limits on this fit, or ``None``.
    plugin_mechanism : str or None
        Under the plug-in estimator with limits, the mechanism whose score the curve
        carries: ``"known"`` or ``"logistic"``. ``None`` otherwise.
    nu2_correction : float or None
        :math:`\hat B`, the second-order bias the plug-in estimate subtracts.  ``None``
        under the doubly robust estimator and wherever the plug-in estimate is uncorrected.
    features : tuple of str, default=()
        The X82 part G configurations the bound reads (:func:`bound_features`).  Empty
        for the shipped bound.
    nu2_upper : float or None, default=None
        On a fit of the value of the optimal rule (X11 (f3), (n2)), :math:`\hat\nu^2_{\sup}`,
        the largest second moment over regimes in the parameter's setting
        (:math:`E[\max_a 1/g(a \mid W)]` for the plain value), which the side ``sup_side``
        of the bound reads: the plug-in estimate, or under ``nu2_estimator="doubly_robust"``
        with a known mechanism the doubly robust one at the known vertex regime.  ``nu2`` is
        then the learned-rule :math:`\nu^2` of the other side.  ``None`` on every other fit.
    max_bias_upper : float or None, default=None
        :math:`\sqrt{\sigma^2 \nu^2_{\sup}}`, the bias scale of the side ``sup_side``, with
        ``nu2_upper``.  ``None`` on every other fit.
    nu_limit : float or None, default=None
        On a cross-fitted learned-rule bound (X11 (n2)), the fold-norm scale
        :math:`\bar\nu = \sum_v \omega_v \hat\nu_v`
        (:func:`~cleverly.sensitivity._rule_bound.fold_norm_scale`) that the limits read in
        place of :math:`\hat\nu`.  Its target is at least :math:`\nu` by Minkowski.  The
        limits read this estimate as stored, and a limit that would fall inside its point
        bound is clamped at the point end instead (:func:`_limit`).  ``None`` where the
        limits read the point scale or C6nu refuses them.
    psi_nu_limit : ndarray or None, default=None
        The curve of ``nu_limit``.
    max_bias_limit : float or None, default=None
        :math:`\hat\sigma\bar\nu`, the bias scale of the limits, with ``nu_limit``.
    psi_max_bias_limit : ndarray or None, default=None
        The curve of ``max_bias_limit``.
    nu2_upper_limit : float or None, default=None
        On a fit of the value of the optimal rule, the scale the limit of side ``sup_side``
        reads: the exact :math:`\nu^2_{\sup}` when every mechanism is known, and the doubly
        robust majorant
        :math:`M_K \ge \nu^2_{\sup}` otherwise.
    psi_nu2_upper_limit : ndarray or None, default=None
        The curve of ``nu2_upper_limit``.
    max_bias_upper_limit : float or None, default=None
        :math:`\hat\sigma \sqrt{\text{nu2\_upper\_limit}}`.
    psi_max_bias_upper_limit : ndarray or None, default=None
        The curve of ``max_bias_upper_limit``.
    limit_scale : str or None, default=None
        What the limits read: ``"fold_norm_mean"`` on a learned-rule bound, and on the value
        of the optimal rule that joined by ``+`` with ``"exact_known"`` or ``"majorant"`` for
        the side ``sup_side``.  ``None`` where the limits read the point scale.
    sup_side : float, default=1.0
        The side that ``max_bias_upper`` bounds: ``1`` (the upper side) for a value and for
        the contrast of the optimal rule with a comparator, and ``-1`` (the lower side) for the
        reversed contrast, comparator minus rule, which a fit with ``reference=`` set to the
        rule reports.
    nu2_upper_estimator : str, default="plugin"
        How ``nu2_upper`` was estimated: ``"plugin"``, or ``"doubly_robust"`` at the known
        vertex regime.
    natural_course : bool, default=False
        Whether the parameter contrasts the optimal rule with the natural course.  Its
        strengths are read over every deterministic rule and the fold rules' average regime
        only: over every random regime the short model's own natural course gives a zero
        short representer, so no treatment share below 1 could hold.
    """

    estimand: str
    sigma2: float
    nu2: float
    max_bias: float
    psi_sigma2: FloatArray
    psi_nu2: FloatArray | None
    psi_max_bias: FloatArray | None
    riesz_representer: FloatArray
    nu2_estimator: str
    limit_refusal: MechanismRefusal | None = None
    plugin_mechanism: str | None = None
    nu2_correction: float | None = None
    features: tuple[str, ...] = ()
    nu2_upper: float | None = None
    max_bias_upper: float | None = None
    nu_limit: float | None = None
    psi_nu_limit: FloatArray | None = None
    max_bias_limit: float | None = None
    psi_max_bias_limit: FloatArray | None = None
    nu2_upper_limit: float | None = None
    psi_nu2_upper_limit: FloatArray | None = None
    max_bias_upper_limit: float | None = None
    psi_max_bias_upper_limit: FloatArray | None = None
    limit_scale: str | None = None
    sup_side: float = 1.0
    nu2_upper_estimator: str = "plugin"
    natural_course: bool = False
    cautions: tuple[ca.Caution, ...] = field(default=(), kw_only=True, compare=False, repr=False)
    assumptions: tuple[str, ...] = field(default=(), kw_only=True, compare=False, repr=False)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """Return the printed summary.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"full"`` adds the formal assumptions, the settings and the definitions.

        Returns
        -------
        Summary
            A ``str`` that prints the question, the numbers and how to read them, and
            keeps its header, tables and notes as data.
        """
        from ._summaries import elements_summary

        return elements_summary(self, detail)

    def __repr__(self) -> str:
        from ._summaries import elements_repr

        return elements_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


def sensitivity_elements(
    result: TMLEResult,
    estimand: str = "ate",
    *,
    nu2_estimator: str = "auto",
    repeat: int | None = None,
) -> SensitivityElements:
    r"""Compute :math:`\sigma^2`, :math:`\nu^2` and the bias scale for one estimand.

    This is where every entry point in this module meets
    :data:`_FIT_WIDE_BOUND_RULES`, so :func:`omitted_variable_bounds`,
    :func:`benchmark`, :func:`robustness_value`, and :func:`contour_data` share one
    refusal and none of them pays a learner before hearing it.

    The elements describe one draw of the cross-fitting split.  A fit with ``repeats``
    above one has one set per draw, so the call names the draw with ``repeat``.
    :func:`omitted_variable_bounds` combines the draws by the median rule.  A learned-rule
    fit with ``repeats`` above one reports the mean over splits, a linear functional with
    one representer :math:`\bar g^\star / g`, so its bare call returns that one draw: the
    means over splits of each split's elements, each read at the mean regime.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.
    estimand : str
        Alias to build the elements for.
    nu2_estimator : {"auto", "doubly_robust", "plugin"}
        ``"doubly_robust"`` uses :math:`E[2 m(O, \alpha) - \alpha^2]`, which is less
        sensitive to error in the estimated propensity than the plug-in
        :math:`E[\alpha^2]` (``"plugin"``).  Both are consistent; ``"auto"`` picks the
        doubly robust form wherever the functional's :math:`m(O, \alpha)` has a closed
        form, which is all of :data:`LINEAR_ESTIMANDS`.  Only the doubly robust form has
        a derived influence curve for any mechanism learner.  The plug-in form gives the
        bounds confidence limits only for a declared known mechanism or a qualifying
        ``LogisticRegression``, in sample or cross-fitted.
    repeat : int or None
        The draw of the cross-fitting split, from 0 to ``result.n_repeats - 1``.
        ``None`` means the only draw of a fit with one, and a fit with more refuses it,
        except the mean over splits of a learned-rule fit.

    Returns
    -------
    SensitivityElements
        The residual outcome variance, the Riesz second moment, the bias scale, and
        the influence curve of each, for the one draw.

    Raises
    ------
    ValueError
        If ``nu2_estimator`` is not one of :data:`NU2_ESTIMATORS`, or if ``repeat`` names
        no draw of the fit.  The checks run before any refusal and before any computation.
    CapabilityError
        If a rule of :data:`_FIT_WIDE_BOUND_RULES` refuses the fit, if the fit reports
        no parameter the bound applies to under ``estimand``, if ``repeat`` is omitted on a
        fit with several draws, or if the doubly robust estimate of :math:`\nu^2` is not
        positive.
    """
    refuse_augmented_trial(result, "sensitivity_elements", "bound")
    refuse_continuous_survival(result, "sensitivity_elements")
    _resolved_nu2_estimator(nu2_estimator)
    draw = _draw_index(result, repeat)
    refusal = fit_wide_bound_refusal(result)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    if draw is None and not _split_mean_fit(result):
        raise CapabilityError.from_refusal(repeat_required_refusal(result.n_repeats))
    parameter = resolve_parameter(result, estimand)
    if draw is None:
        return _split_mean_elements(result, parameter, nu2_estimator)
    return _elements_for(result, result._repeats[draw], parameter, nu2_estimator)


def repeat_required_refusal(n_repeats: int) -> Refusal:
    """The refusal of a bare elements request on a fit with several draws.

    Parameters
    ----------
    n_repeats : int
        How many draws of the cross-fitting split the fit combined.

    Returns
    -------
    Refusal
        An ``invalid_declaration`` refusal that names the ``repeat`` argument.
    """
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"this fit combined {n_repeats} draws of the cross-fitting split, and the elements "
        "of the bound describe one draw.",
        alternative=(
            f"Name the draw with repeat=0 to repeat={n_repeats - 1}. "
            "omitted_variable_bounds() combines the draws by the median rule."
        ),
    )


def _split_mean_fit(result: Any) -> bool:
    """Whether ``result`` is a learned-rule fit that reports the mean over several splits.

    Its estimate is one mean over splits, not a median of draws, so the bound reads one draw
    whose representer averages the fold rules of every split (:func:`_split_mean_elements`).
    """
    axis = getattr(getattr(result, "config", None), "parameter_axis", None)
    return axis == "learned_rule" and int(getattr(result, "n_repeats", 1)) > 1


def _split_mean_elements(
    result: TMLEResult, parameter: ArmParameter, nu2_estimator: str
) -> SensitivityElements:
    r"""The elements of the mean over splits of a learned-rule fit, as one draw.

    The reported mean :math:`R^{-1}\sum_r \hat\psi_r` estimates
    :math:`R^{-1}\sum_r\theta_r`, a linear functional with representer
    :math:`\bar g^\star / g`, :math:`\bar g^\star = R^{-1}\sum_r g^\star_r`.  Each split reads
    that one representer through its own cross-fitted mechanism, and the elements are the
    means over splits: :math:`\hat\sigma^2 = R^{-1}\sum_r \hat\sigma^2_r`,
    :math:`\hat\nu^2 = R^{-1}\sum_r P_n[2 m(O, \bar\alpha_r) - \bar\alpha_r^2]`, and the curves
    averaged.  The median of the split bounds would bound the median of the split estimates,
    which estimates no defined parameter.
    """
    nuisances = [repeat.nuisance for repeat in result._repeats]
    weights = [fold_weights(result, index) for index in range(len(nuisances))]
    regimes = split_mean_regimes(nuisances, weights)
    per_split = [
        _elements_for(result, repeat, parameter, nu2_estimator, rule_regimes=regimes)
        for repeat in result._repeats
    ]
    first = per_split[0]
    sigma2 = float(np.mean([item.sigma2 for item in per_split]))
    nu2 = float(np.mean([item.nu2 for item in per_split]))
    max_bias = float(np.sqrt(sigma2 * nu2))
    psi_sigma2 = np.mean([item.psi_sigma2 for item in per_split], axis=0)
    curves = [item.psi_nu2 for item in per_split]
    psi_nu2 = (
        None
        if any(curve is None for curve in curves)
        else np.mean(cast("list[FloatArray]", curves), axis=0)
    )
    limit_refusal = next((item.limit_refusal for item in per_split if item.limit_refusal), None)
    psi_max_bias = None
    if psi_nu2 is not None and limit_refusal is None and max_bias > 0.0:
        psi_max_bias = (sigma2 * psi_nu2 + nu2 * psi_sigma2) / (2.0 * max_bias)
    uppers = [item.nu2_upper for item in per_split]
    nu2_upper = None if first.nu2_upper is None else float(np.mean(cast("list[float]", uppers)))
    corrections = [item.nu2_correction for item in per_split]
    # The limits read the mean of the splits' fold-norm scales, (RV)^{-1} sum_{r,v} nu_rv
    # under the fold-evaluated report, and the mean of their upper scales, with the curves
    # averaged (X11 (n2)).
    limits = _limit_scales(
        sigma2,
        psi_sigma2,
        _mean_or_none([item.nu_limit for item in per_split]),
        _mean_or_none([item.psi_nu_limit for item in per_split]),
        _mean_or_none([item.nu2_upper_limit for item in per_split]),
        _mean_or_none([item.psi_nu2_upper_limit for item in per_split]),
    )
    return replace(
        first,
        **limits,
        sigma2=sigma2,
        nu2=nu2,
        max_bias=max_bias,
        psi_sigma2=psi_sigma2,
        psi_nu2=psi_nu2,
        psi_max_bias=psi_max_bias,
        riesz_representer=np.mean([item.riesz_representer for item in per_split], axis=0),
        limit_refusal=limit_refusal,
        limit_scale=first.limit_scale if limit_refusal is None else None,
        nu2_correction=(
            None
            if any(value is None for value in corrections)
            else float(np.mean(cast("list[float]", corrections)))
        ),
        nu2_upper=nu2_upper,
        max_bias_upper=None if nu2_upper is None else float(np.sqrt(sigma2 * nu2_upper)),
    )


def _draw_index(result: Any, repeat: int | None) -> int | None:
    """The draw ``repeat`` names, or ``None`` for a bare request on a fit with several."""
    n_repeats = int(getattr(result, "n_repeats", 1))
    if repeat is None:
        return 0 if n_repeats == 1 else None
    if isinstance(repeat, bool) or not isinstance(repeat, (int, np.integer)):
        raise ValueError(f"repeat must be an integer; got {repeat!r}")
    if not 0 <= int(repeat) < n_repeats:
        raise ValueError(f"repeat must lie in [0, {n_repeats - 1}] for this fit; got {repeat}")
    return int(repeat)


@dataclass(frozen=True)
class _Draw:
    """One draw's estimate, its influence curve, and its bound elements.

    ``widened`` is the estimate's ``rule_widened``: the draw's fit ran under a declared
    stopping rule, so its limits add the score the targeting left in its curve.
    """

    psi: float
    curve: FloatArray | None
    elements: SensitivityElements
    widened: bool = False
    covariance_rule: str = "centered"
    tests: tuple[IntArray, ...] = ()
    mass: FloatArray | None = None


def _estimate_draw(
    result: TMLEResult,
    repeat: RepeatFit,
    parameter: ArmParameter,
    estimate: ParameterEstimate,
    psi: float,
    elements: SensitivityElements,
) -> _Draw:
    """Keep each retargeted estimate paired with its own validation folds and mass."""
    tests: tuple[IntArray, ...] = ()
    mass = estimate.centring
    if estimate.covariance_rule == "fold_evaluated" and not _split_mean_fit(result):
        tests = tuple(test for _, test in repeat.nuisance.folds)
        if result.data.cluster is not None and mass is None:
            # The fold builder can store only the cluster terms. Reconstruct its
            # denominator once, before varying the strength in the limit solver.
            arm = parameter.conditions_on
            mass = result.data.weights if arm is None else conditional_mass(result.data, arm)
    return _Draw(
        psi,
        estimate.influence_curve,
        elements,
        estimate.rule_widened,
        estimate.covariance_rule,
        tests,
        mass,
    )


#: The fitted methods whose bound refusal ``assume_consistent_mechanism=True`` lifts.
CONSISTENT_MECHANISM_METHODS: tuple[str, ...] = ("drtmle", "collaborative_tmle")


def _consistent_mechanism_limits(method: str) -> MechanismRefusal:
    """Why the point bound of a DR-TMLE or C-TMLE fit has no confidence limits."""
    why = (
        "the DR-TMLE remainder is linear in the error of the mechanism it does not assume "
        "consistent"
        if method == "drtmle"
        else "the selected mechanism has no derived curve for nu^2"
    )
    return MechanismRefusal(
        key="consistent_mechanism",
        text=(
            f"assume_consistent_mechanism=True: the bound of a {method!r} fit is a point "
            f"bound, and no source this package cites gives its standard error, because {why}."
        ),
        alternative="Read the point bounds and the point robustness value, which stay available.",
        reason=RefusalReason.INFERENCE_GAP,
    )


def _lasso_fit(result: TMLEResult) -> bool:
    """Whether a collaborative fit selected its mechanism on a lasso penalty path."""
    selection = result.extra.get("ctmle")
    return isinstance(selection, CTMLESelection) and selection.strategy == "lasso"


def _consistent_mechanism_assumption(result: TMLEResult, mechanism_learner: Any = None) -> str:
    """The sentence a consistent-mechanism point bound prints beside its numbers."""
    if result.fitted_method == "drtmle":
        source = "the fit's primary treatment mechanism"
    elif mechanism_learner is not None:
        source = (
            f"one refit of the declared mechanism learner {mechanism_learner!r} on every "
            "mechanism covariate, not the selected mechanism. The bound holds only if that "
            "learner is consistent for the mechanism on those covariates; the package does "
            "not check it"
        )
    elif _lasso_fit(result):
        source = (
            "one refit of the lasso path's unpenalized member (lambda = 0) on every mechanism "
            "covariate, not the selected mechanism"
        )
    else:
        source = (
            "one refit of the fit's treatment learner on every mechanism covariate, not the "
            "selected mechanism"
        )
    return (
        "assume_consistent_mechanism=True: this point bound assumes no unmeasured confounding "
        f"beyond the stated strengths and a consistent treatment mechanism. Its representer "
        f"comes from {source}."
    )


def _mechanism_fingerprint(result: TMLEResult, mechanism_learner: Any) -> str | None:
    """The provenance name of a declared mechanism learner, or ``None``."""
    if mechanism_learner is None:
        return None
    from ..validation._interpretation import learner_fingerprint

    return learner_fingerprint(mechanism_learner, int(result.data.n))


@carries_result_threads
def _full_mechanism(result: TMLEResult, repeat: RepeatFit, mechanism_learner: Any = None) -> Any:
    """The fit's treatment learner refitted on every mechanism covariate, on the draw's folds.

    A C-TMLE fit conditions its mechanism on a selected function of the covariates.  The
    bound under an assumed consistent mechanism reads the mechanism on every covariate, which
    the fit never estimated, so it is fitted here once per draw.  A lasso fit never uses
    ``treatment_learner`` for its candidates, so its full mechanism is the path's own
    unpenalized member: :class:`~cleverly.learners._l1_logistic.L1Logistic` at
    ``lambda = 0``, on the ``glmnet`` objective the path solves.  A declared
    ``mechanism_learner`` replaces either.
    """
    from ..estimators._nuisance import Propensity, cross_fit_predictions
    from ..learners._l1_logistic import L1Logistic
    from ..learners.super_learner import resolve_learner

    estimator = result.estimator
    data = result.data
    nuisance = repeat.nuisance
    if mechanism_learner is None:
        mechanism_learner = L1Logistic(0.0) if _lasso_fit(result) else estimator.treatment_learner
    learner = resolve_learner(
        mechanism_learner,
        task="classification",
        n_folds=estimator.learner_folds,
        random_state=repeat.seed,
    )
    predictions, _ = cross_fit_predictions(
        learner,
        data.mechanism_covariates,
        data.treatment,
        data.weights,
        nuisance.folds,
        task="classification",
        predict_designs={"g": data.mechanism_covariates},
        groups=data.cluster,
        clip=(0.0, 1.0),
        classes=nuisance.arms,
        n_jobs=estimator.n_jobs,
    )
    return Propensity(predictions["g"], nuisance.arms)


def consistent_mechanism_refusal(result: Any, mechanism_learner: Any = None) -> Refusal | None:
    """Return the refusal of the point bound under ``assume_consistent_mechanism=True``.

    The bound and its assessment facade both read this predicate, so the facade lifts its
    fit-wide row for exactly the requests the bound runs.  A fit that the keyword does not
    lift returns ``None``, because the bound raises ``ValueError`` for it and the row it
    already has stays in force.

    Parameters
    ----------
    result : Any
        Fitted result inspected by this module or by its assessment facade.
    mechanism_learner : Any
        The declared mechanism learner, or ``None``.

    Returns
    -------
    Refusal or None
        The first refusal that applies, or ``None`` when the point bound runs.
    """
    method = getattr(result, "fitted_method", None)
    if method not in CONSISTENT_MECHANISM_METHODS:
        return None
    lifted = dict(_FIT_WIDE_BOUND_RULES)[method](result)
    if lifted is None or lifted is _CTMLE_FULL_CANDIDATE_BOUND_REFUSAL:
        # A fit that selects nothing is the ordinary TMLE fit, so the redirection stands.
        return lifted
    for name, rule in _FIT_WIDE_BOUND_RULES:
        refusal = None if name == method else rule(result)
        if refusal is not None:
            return refusal
    if result.estimator is None:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "assume_consistent_mechanism=True reads the fitted estimator, and this result "
            "carries none",
        )
    if method == "collaborative_tmle" and bool(
        getattr(result.data, "has_missing_treatment", False)
    ):
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "assume_consistent_mechanism=True refits the treatment mechanism of a CTMLE fit on "
            "every covariate, and no refit of the composite mechanism of a missing treatment "
            "is implemented.",
            alternative="Fit the ordinary TMLE on the same data for the bound.",
            roadmap="X82",
        )
    if (
        method == "collaborative_tmle"
        and is_per_arm_oat(result.estimator)
        and mechanism_learner is None
    ):
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "assume_consistent_mechanism=True refits the fit's treatment learner on every "
            "covariate, and a per-arm outcome-adaptive fit declares a learner that reads one "
            "column, the outcome prediction at one arm. The fit declares no learner for the "
            "mechanism on the full adjustment set, so the representer of the point bound has "
            "no source.",
            alternative=(
                "Declare that learner with mechanism_learner=, for example "
                "mechanism_learner=GLM(), or fit the ordinary TMLE on the same data."
            ),
        )
    return None


def _consistent_draws(
    result: TMLEResult, estimand: str, nu2_estimator: str, mechanism_learner: Any = None
) -> tuple[_Draw, ...]:
    """The point bound's draws under ``assume_consistent_mechanism=True``.

    The keyword lifts the one rule that refuses a DR-TMLE or a selecting C-TMLE fit.  Every
    other rule of :data:`_FIT_WIDE_BOUND_RULES` still applies.  ``sigma^2`` reads the fit's
    targeted outcome regression, and each bound centres on the fit's own estimate.  No draw
    carries a curve, so the bound has no limits.
    """
    _resolved_nu2_estimator(nu2_estimator)
    method = getattr(result, "fitted_method", None)
    rules = dict(_FIT_WIDE_BOUND_RULES)
    lifted = rules[method](result) if method in CONSISTENT_MECHANISM_METHODS else None
    if lifted is _CTMLE_FULL_CANDIDATE_BOUND_REFUSAL:
        # A fit that selects nothing is the ordinary TMLE fit, so the redirection stands.
        raise CapabilityError.from_refusal(lifted)
    if mechanism_learner is not None and method != "collaborative_tmle":
        if method == "drtmle":
            reason = (
                "A DRTMLE bound reads the fit's own primary mechanism and refits nothing. "
                "Omit mechanism_learner."
            )
        else:
            reason = (
                "This bound already reads the fit's own mechanism and refits nothing, so it "
                "needs neither keyword. Omit mechanism_learner and "
                "assume_consistent_mechanism."
            )
        raise ValueError(
            "mechanism_learner= declares the learner a selecting CTMLE fit refits for the "
            f"consistent-mechanism bound, and this is a {method!r} fit. {reason}"
        )
    if lifted is None:
        raise ValueError(
            "assume_consistent_mechanism=True lifts the bound's refusal of a DRTMLE fit and of "
            "a selecting CTMLE fit, and this fit meets neither. Omit the argument."
        )
    refusal = consistent_mechanism_refusal(result, mechanism_learner)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    parameter = resolve_parameter(result, estimand)
    limits = _consistent_mechanism_limits(str(method))
    draws = []
    for repeat in result._repeats:
        if method == "collaborative_tmle":
            refitted = replace(
                repeat.nuisance,
                propensity=_full_mechanism(result, repeat, mechanism_learner),
            )
            repeat = replace(repeat, nuisance=refitted)
        elements = _elements_for(result, repeat, parameter, nu2_estimator)
        elements = replace(elements, psi_max_bias=None, limit_refusal=limits)
        psi = float(result[estimand].psi) if result.n_repeats == 1 else float(repeat.psi[estimand])
        draws.append(_Draw(psi, None, elements))
    return tuple(draws)


# The parent fit already warned. Retargeting each draw or grid point is internal.
def _bound_draws(
    result: TMLEResult,
    estimand: str,
    nu2_estimator: str,
    *,
    consistent: bool = False,
    mechanism_learner: Any = None,
) -> tuple[_Draw, ...]:
    """Every draw's estimate, curve and elements, after the fit-wide refusals.

    A fit with one draw reads its reported estimate, so every quantity equals the shipped
    one bit for bit.  A fit with several draws keeps each draw's point estimate but not its
    curve, so each draw is retargeted from its own nuisances.  The retarget must reproduce
    the stored point estimate, which checks that it ran the fit's own targeting.
    ``consistent`` is ``assume_consistent_mechanism`` (:func:`_consistent_draws`), and
    ``mechanism_learner`` is the learner it declares.
    """
    if consistent:
        return _consistent_draws(result, estimand, nu2_estimator, mechanism_learner)
    if mechanism_learner is not None:
        raise ValueError(
            "mechanism_learner= declares the mechanism of the consistent-mechanism bound, "
            "so it needs assume_consistent_mechanism=True."
        )
    _resolved_nu2_estimator(nu2_estimator)
    refusal = fit_wide_bound_refusal(result)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    parameter = resolve_parameter(result, estimand)
    if result.n_repeats == 1 or _split_mean_fit(result):
        estimate = result[estimand]._as_input()
        elements = (
            _split_mean_elements(result, parameter, nu2_estimator)
            if _split_mean_fit(result)
            else _elements_for(result, result._repeats[0], parameter, nu2_estimator)
        )
        return (
            _estimate_draw(
                result, result._repeats[0], parameter, estimate, float(estimate.psi), elements
            ),
        )
    estimator = result.estimator
    if estimator is None:
        raise CapabilityError(
            "the omitted-variable bound of a fit with several draws retargets each draw, "
            "and this result carries no fitted estimator",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    keys = result.parameter_keys
    key = keys.get(estimand) if keys else None
    target = key.estimand if key is not None else parameter_stem(estimand)
    draws = []
    for index, repeat in enumerate(result._repeats):
        estimates, _ = estimator._retarget_draw(
            result.data,
            repeat.nuisance,
            estimands=(target,),
            intermediate_value=result.intermediate_value,
            g_bounds=result.config.g_bounds,
            g_bounds_conditional=result.config.g_bounds_conditional,
            nuisance_bound=result.config.missingness_bound,
            alpha_sig=result.config.alpha_sig,
            conditions=result.config.support_conditions,
        )
        estimate = estimates.get(estimand)
        stored = repeat.psi.get(estimand)
        if (
            estimate is None
            or stored is None
            or not np.isclose(estimate.psi, stored, rtol=1e-9, atol=1e-12)
        ):
            raise RuntimeError(
                f"retargeting draw {index} for {estimand!r} gave "
                f"{None if estimate is None else estimate.psi!r}, and the fit stored "
                f"{stored!r}. This is a package defect; report it."
            )
        elements = _elements_for(result, repeat, parameter, nu2_estimator)
        draws.append(_estimate_draw(result, repeat, parameter, estimate, float(stored), elements))
    return tuple(draws)


def _median_elements(result: TMLEResult, estimand: str, nu2_estimator: str) -> SensitivityElements:
    """The elements of one draw, or the medians of ``sigma2`` and ``nu2`` over several.

    :func:`benchmark` compares these two second moments with and without the named
    covariates.  It reads no curve, so it needs no retarget.  One draw returns its own
    elements unchanged.
    """
    _resolved_nu2_estimator(nu2_estimator)
    refusal = fit_wide_bound_refusal(result)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    parameter = resolve_parameter(result, estimand)
    if _split_mean_fit(result):
        return _split_mean_elements(result, parameter, nu2_estimator)
    per_draw = [
        _elements_for(result, repeat, parameter, nu2_estimator) for repeat in result._repeats
    ]
    if len(per_draw) == 1:
        return per_draw[0]
    sigma2 = float(np.median([elements.sigma2 for elements in per_draw]))
    nu2 = float(np.median([elements.nu2 for elements in per_draw]))
    return replace(per_draw[0], sigma2=sigma2, nu2=nu2, max_bias=float(np.sqrt(sigma2 * nu2)))


def _median_rule(points: FloatArray, std_errors: FloatArray) -> tuple[float, float]:
    r"""The median point and the split-adjusted standard error of several draws.

    The variance is :math:`\operatorname{median}_r\{\hat\sigma_r^2 + (\hat t_r -
    \tilde t)^2\}`, the rule :func:`~cleverly.inference.median_estimates` applies to the
    estimate.  One draw returns its own point and standard error unchanged.
    """
    if len(points) == 1:
        return float(points[0]), float(std_errors[0])
    center = float(np.median(points))
    variance = float(np.median(np.square(std_errors) + np.square(points - center)))
    return center, float(np.sqrt(variance))


_FOLD_MEDIAN_STOPPING = MechanismRefusal(
    key="fold_median_stopping",
    text=(
        "a declared stopping rule with a median of fold-evaluated estimates. "
        "The estimate widens its interval by the central score. As confounding strength "
        "changes, another draw can become central, so the bound needs protection across draws. "
        "Limits are unavailable at every strength, including zero."
    ),
    alternative="Read the point bounds and the point robustness value, which stay available.",
    reason=RefusalReason.INFERENCE_GAP,
)


def _combined_elements(
    draws: tuple[_Draw, ...], estimate: ParameterEstimate
) -> SensitivityElements:
    """The elements a combined bound reports: one draw's, or the medians over draws.

    The curves belong to one draw, so a combined record keeps the first draw's curves and
    only the summary fields of the combined bound read it: the bias scale, the estimator,
    the limit refusal and the features.
    """
    first = draws[0].elements
    if len(draws) == 1:
        return first
    refusal = next(
        (draw.elements.limit_refusal for draw in draws if draw.elements.limit_refusal),
        None,
    )
    corrections = [draw.elements.nu2_correction for draw in draws]
    combined = replace(
        first,
        sigma2=float(np.median([draw.elements.sigma2 for draw in draws])),
        nu2=float(np.median([draw.elements.nu2 for draw in draws])),
        max_bias=float(np.median([draw.elements.max_bias for draw in draws])),
        psi_max_bias=(
            None
            if any(draw.elements.psi_max_bias is None for draw in draws)
            else first.psi_max_bias
        ),
        limit_refusal=refusal,
        nu2_correction=(
            None
            if any(value is None for value in corrections)
            else float(np.median(cast("list[float]", corrections)))
        ),
        nu2_upper=_median_or_none([draw.elements.nu2_upper for draw in draws]),
        max_bias_upper=_median_or_none([draw.elements.max_bias_upper for draw in draws]),
    )
    if (
        refusal is None
        and estimate.covariance_rule == "fold_evaluated"
        and estimate.rule_widened
        and all(_has_limits(draw.elements) for draw in draws)
    ):
        return replace(
            combined,
            limit_refusal=_FOLD_MEDIAN_STOPPING,
            psi_max_bias=None,
            psi_max_bias_limit=None,
            psi_max_bias_upper_limit=None,
            limit_scale=None,
        )
    return combined


def _mean_or_none(values: list[Any]) -> Any:
    """The mean over splits of a scale or a curve, or ``None`` when any split has none."""
    if any(value is None for value in values):
        return None
    mean = np.mean(np.asarray(values, dtype=float), axis=0)
    return float(mean) if np.ndim(mean) == 0 else mean


def _median_or_none(values: list[float | None]) -> float | None:
    """The median of the draws' values, or ``None`` when any draw has none."""
    if any(value is None for value in values):
        return None
    return float(np.median(cast("list[float]", values)))


def _resolved_nu2_estimator(nu2_estimator: str) -> str:
    """The estimator ``nu2_estimator`` names, with ``"auto"`` resolved, or a ``ValueError``."""
    if nu2_estimator not in NU2_ESTIMATORS:
        raise ValueError(
            f"nu2_estimator must be one of {list(NU2_ESTIMATORS)}; got {nu2_estimator!r}"
        )
    return "doubly_robust" if nu2_estimator == "auto" else nu2_estimator


def resolve_parameter(result: TMLEResult, estimand: str) -> ArmParameter:
    """The arms a requested estimand is about, or a refusal that says why not.

    One bound is one linear functional, so this is where "which contrast" is decided --
    ``ate`` on a two-armed fit and ``ate[medium vs low]`` on a wider one, each with its
    own Riesz representer.  It reads the request alone.  The caller has already passed
    the fit through :func:`fit_wide_bound_refusal`, whose ``parameter_axis`` rule makes
    the fit arm-indexed and whose ``bound_parameters`` rule makes it report at least one
    parameter the bound applies to, since no estimand name can change either verdict.
    The order of the checks below matters.  A name this bound could never apply to is
    refused first, so that asking for a risk ratio is not reported as a missing
    estimand; the coverage message comes last.  A reported stratum-conditional alias
    resolves to the marginal parameter's arms with the stratum's code.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.
    estimand : str
        Alias the caller asked for.

    Returns
    -------
    ArmParameter
        The reported parameter and the arms it is a functional of.
    """
    stem = parameter_stem(estimand)
    if stem == NATURAL_COURSE_STEM:
        raise CapabilityError(
            f"the omitted-variable bound of {estimand!r} has nothing to bound: the natural "
            "course's mean E[Y] reads the observed outcomes alone and no outcome regression "
            "or treatment mechanism, so no omitted confounder biases it.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative=(
                "Bound ey_learned_rule[...] or ey_known_regime[...] of this fit, whose values "
                "an omitted confounder can bias."
            ),
        )
    if stem in ("att", "atc") and known_score_fit(result):
        raise CapabilityError.from_refusal(known_score_reader_refusal("the omitted-variable bound"))
    if stem not in LINEAR_ESTIMANDS | AXIS_ESTIMANDS:
        # The pointer is for the two ratio scales an E-value is defined on. Offered for
        # anything else -- an attributable fraction, say -- it sends the reader from one
        # refusal to a second one.
        pointer = _EVALUE_POINTER.strip() if stem in _EVALUE_STEMS else None
        raise CapabilityError(
            f"the omitted-variable bound applies to {sorted(LINEAR_ESTIMANDS)}, not "
            f"{estimand!r}: the bound is on the bias of a linear functional of the "
            f"outcome regression, and {estimand!r} is not one.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative=pointer,
        )
    available = _bound_parameters(result)
    if estimand in available:
        return available[estimand]
    # A stratum-conditional parameter has its own representer: the marginal one restricted
    # to the stratum and divided by the stratum's share (``_StratumScale``).
    conditional = stratum_parameter(result, estimand) or _rule_stratum_parameter(result, estimand)
    if conditional is not None:
        return conditional
    empty = _refuse_unbounded_parameters(result)
    if empty is not None:
        # Every entry point hears this sentence from the fit-wide table before it gets
        # here. A caller that resolves a parameter directly hears the same sentence.
        raise CapabilityError.from_refusal(empty)
    raise CapabilityError(
        f"estimand {estimand!r} was not requested in this fit. The bound is available for "
        f"{sorted(available)}, one per contrast, since nu^2 is the second moment of "
        "that contrast's own Riesz representer.",
        reason=RefusalReason.INVALID_DECLARATION,
    )


#: The registry instrument the confidence limits of a part G configuration resolve through.
OVB_LIMIT_INSTRUMENT = "ovb_limit"

#: The features of :func:`bound_features`, in the one order their rule joins them, and the
#: noun each second mechanism takes in the joint-strength sentence.  A feature with no noun
#: reads no second mechanism.
_FEATURE_MECHANISMS: dict[str, str | None] = {
    "response": "response",
    "missing_treatment": "recording",
    "intermediate": "intermediate",
    "regime": None,
    "learned_rule": None,
    "optimal_rule": None,
    "rule_contrast": None,
    "stacked_report": None,
    "shift": None,
    "msm": None,
    "projection": None,
    "stratum": None,
    "fold_evaluated_strata": None,
    "repeats": None,
    "split_mean": None,
}


def bound_features(result: TMLEResult, parameter: ArmParameter) -> tuple[str, ...]:
    """The X82 part G configurations a bound of ``parameter`` on ``result`` reads.

    Each feature changes the representer or the residual mask of the shipped bound, or, for
    ``repeats`` and ``fold_evaluated_strata``, the estimate the bound adjusts.  The
    ``+``-joined tuple is the ``ovb_limit`` rule its confidence limits resolve through, so
    a registered coverage cell licenses exactly the configuration it measured.

    Parameters
    ----------
    result : TMLEResult
        A point-treatment result that the fit-wide rules admit.
    parameter : ArmParameter
        The resolved parameter.

    Returns
    -------
    tuple of str
        The features in :data:`_FEATURE_MECHANISMS` order. Empty for the shipped bound.
    """
    data = result.data
    learned = parameter.stem in _RULE_VALUE_STEMS
    record = getattr(result, "extra", {}).get("learned_rule")
    present = {
        "response": bool(data.has_missing_outcome),
        "missing_treatment": bool(getattr(data, "has_missing_treatment", False)),
        "intermediate": declares_intermediate(result),
        "regime": parameter.group == "regime" and parameter.stem not in _RULE_VALUE_STEMS,
        "learned_rule": learned,
        # The value of the optimal rule reads a second, larger scale on its upper side.
        "optimal_rule": parameter.stem in _OPTIMAL_STEMS,
        "rule_contrast": parameter.stem in _RULE_CONTRAST_STEMS,
        # The stacked report weights each fold rule by its share of the weight mass.
        "stacked_report": learned and getattr(record, "scheme", None) == "stacked",
        "shift": parameter.group == "mtp",
        "msm": parameter.group == "msm",
        "projection": parameter.group == "effect_modification",
        "stratum": parameter.stratum is not None,
        # A fold-evaluated stratified fit (X28) reports the share mixture of fold-evaluated
        # stratum estimates, which no registered limit study measured.
        "fold_evaluated_strata": bool(data.has_strata) and result.extra.get("cv_tmle") is not None,
        # A learned-rule fit reports the mean over splits, which the bound reads as one draw
        # (split_mean); every other fit reports the median, which it combines by draws.
        "repeats": result.n_repeats > 1 and not _split_mean_fit(result),
        "split_mean": _split_mean_fit(result),
    }
    return tuple(name for name in _FEATURE_MECHANISMS if present[name])


def _limit_reading(
    result: TMLEResult,
    estimand: str,
    features: tuple[str, ...],
    nu2_estimator: str,
    strength: float | None,
    level: float,
) -> Resolution:
    """Ask the registry what the confidence limits of a bound may print.

    ``strength`` is the bias multiplier the limits are read at, and ``None`` when the limits
    have no single strength. ``level`` is the coverage of each one-sided limit. The rule is the
    bound's features joined. A bound with no feature takes the rule of its resolved
    ``nu2_estimator``, which no axis of a registry row names, so a study of one estimator never
    licenses the other. On two arms the mean ``ey[<level>]`` reads as ``ey1`` or ``ey0``, whose
    curve it shares. The import is local because :mod:`cleverly.validation` imports this
    package.
    """
    from ..validation._interpretation import (
        PLAIN_BOUND,
        PLUGIN_BOUND,
        fit_configuration,
        read_limits,
        width_fault,
    )

    try:
        support = result[estimand].support
    except (AttributeError, KeyError, TypeError):
        support = None
    width = width_fault(support)
    rule = "+".join(features) or (PLUGIN_BOUND if nu2_estimator == "plugin" else PLAIN_BOUND)
    try:
        fit = replace(fit_configuration(result, estimand), strength=strength)
        if not features and fit.arms == 2:
            parameter = resolve_parameter(result, estimand)
            if parameter.stem == "ey":
                fit = replace(fit, estimand_kind="ey1" if parameter.arm == 1.0 else "ey0")
    except (AttributeError, KeyError, TypeError, ValueError):
        # An unreadable configuration licenses only through an unrestricted, exact row.
        fit = None
    return read_limits(
        OVB_LIMIT_INSTRUMENT,
        rule,
        fit,
        level,
        width=width,
        supported=getattr(support, "label", None) == "supported",
    )


def _rva_strength(rva: float | None, rho: float) -> float | None:
    """The bias multiplier at which the confidence-limit robustness value is read.

    The value is the equal strength ``cf_y = cf_d = rva`` at which a limit reaches the null,
    so its multiplier is ``|rho| rva / sqrt(1 - rva)``. ``None`` when no value below one
    reaches the null, since the claim then spans every strength.
    """
    if rva is None or not np.isfinite(rva) or not 0.0 <= rva < 1.0:
        return None
    return float(abs(rho) * rva / np.sqrt(1.0 - rva))


def _bound_inputs(
    result: TMLEResult, repeat: RepeatFit, group: str
) -> tuple[CausalData, NuisanceEstimates, tuple[float, float]]:
    """The data, nuisances, and bounds the representer of ``group`` is built from.

    A composite fit (a declared missing treatment) was targeted along
    :math:`C_a / g_{c,a}` on the composite view, so the representer is read there, as
    :func:`~cleverly.sensitivity.positivity._group_submodel` reads it.  Every other fit
    reads its own data and the group's bounds.
    """
    bounds = g_bounds_for(group, result.config.g_bounds, result.config.g_bounds_conditional)
    data, nuisance = result.data, repeat.nuisance
    if result.extra.get("missing_data") == "composite":
        state = composite_state(
            data, nuisance, g_bounds=bounds, nuisance_bound=result.config.missingness_bound
        )
        return state.data, state.nuisance, state.bounds
    return data, nuisance, bounds


def _representer_rows(data: CausalData) -> FloatArray:
    r"""The observation indicator the submodel applies through the fluctuation's mask.

    :math:`\Delta` on a fit with a response mechanism, :math:`\Delta_A \Delta` on the
    composite view, and one on every row of complete data.  The clever covariate omits it,
    so the representer multiplies it in.
    """
    return np.where(np.asarray(data.observed, dtype=bool), 1.0, 0.0)


def _stratum_rows(result: TMLEResult, parameter: ArmParameter) -> FloatArray | None:
    """``1{S = s}`` for a stratum-conditional parameter, or ``None`` for a marginal one."""
    if parameter.stratum is None:
        return None
    return np.asarray(result.data.strata == parameter.stratum, dtype=float)


@dataclass(frozen=True)
class _BoundRows:
    """The rows one bound reads under one draw: its inputs, representer and ``m(O, alpha)``.

    Parameters
    ----------
    data : CausalData
        The bound's data view.
    nuisance : NuisanceEstimates
        The draw's nuisances, with a learned rule's regime set replaced by its combined one.
    bounds : tuple of float
        The bounded mechanism's limits.
    submodel : Any
        The rebuilt submodel.
    reference : Any
        The fit's reference arm.
    features : tuple of str
        :func:`bound_features` of the parameter.
    support : FloatArray
        The rows the representer reads.
    stratum : FloatArray or None
        The stratum's rows, or ``None``.
    axis : _AxisInputs or None
        The axis inputs of a projection or a policy parameter.
    representer : FloatArray
        The Riesz representer, restricted to the stratum.
    m_alpha : FloatArray or None
        ``m(O, alpha)`` when the doubly robust estimator reads it.
    share_indicator : FloatArray or None
        The indicator of the rows whose share the estimate divides by.
    share : float or None
        That share.
    conditioning_share : float or None
        The share of the arm an ATT or an ATC conditions on.
    """

    data: Any
    nuisance: Any
    bounds: Any
    submodel: Any
    reference: Any
    features: tuple[str, ...]
    support: FloatArray
    stratum: FloatArray | None
    axis: Any
    representer: FloatArray
    m_alpha: FloatArray | None
    share_indicator: FloatArray | None
    share: float | None
    conditioning_share: float | None


def _bound_rows(
    result: TMLEResult,
    repeat: RepeatFit,
    parameter: ArmParameter,
    doubly_robust: bool,
    rule_regimes: RegimeSet | None = None,
) -> _BoundRows:
    """The representer of ``parameter`` under ``repeat``, and what reads it.

    A learned-rule parameter reads ``rule_regimes`` (see :func:`_elements_for`); the fold
    scale of the limits passes the one-hot regime of a single fold rule.
    """
    data, nuisance, bounds = _bound_inputs(result, repeat, parameter.group)
    if parameter.stem in _RULE_VALUE_STEMS:
        # The fold rules held fixed are one stochastic regime, so the regime representer
        # and m(O, alpha) below read its density in place of the realized one-hot rule.
        if rule_regimes is None:
            split = next((index for index, item in enumerate(result._repeats) if item is repeat), 0)
            rule_regimes = combined_rule_regimes(nuisance, fold_weights(result, split))
        nuisance = replace(nuisance, regimes=rule_regimes)
    group = parameter.group
    reference = result.config.reference_arm
    if getattr(nuisance, "riesz", None) is not None:
        # A direct riesz_tmle fit learned its representer without a mechanism, so the
        # covariate is the stored representer of each arm mean (plan 6.2).
        from ..riesz.assessment import direct_submodel

        submodel = direct_submodel(nuisance.riesz, group)
    else:
        submodel = build_submodel(
            data,
            nuisance,
            group,
            bounds=bounds,
            nuisance_bound=result.config.missingness_bound,
            intermediate_value=result.intermediate_value,
            # The conditional-effect fluctuations contrast against the arm this fit
            # declared, so the covariate rebuilt here must be the one it was targeted with.
            reference=reference,
        )
    features = bound_features(result, parameter)
    weights = data.weights
    # The rows the representer reads: the observed outcome (Delta, or Delta_A Delta on the
    # composite view) at the targeted level of the intermediate.
    support = np.asarray(targeted_rows(data, result.intermediate_value), dtype=float)
    stratum = _stratum_rows(result, parameter)
    if stratum is not None:
        support = support * stratum
    # The weight of the arm the estimand *conditions on*: ``_m_alpha`` multiplies the
    # contrast by 1{A = c} / P(A = c), the observed membership of that arm over its share,
    # and never by a fitted g_c. ``None`` for a mean or an unconditional contrast, which
    # reweight nobody -- and the arm is read off the parameter rather than assumed to be
    # the other one, since with K arms ``att[medium vs low]`` and ``att[high vs low]``
    # condition on different populations.
    conditioning = parameter.conditions_on
    conditioning_indicator: FloatArray | None = None
    conditioning_share: float | None = None
    if conditioning is not None:
        conditioning_indicator = np.asarray(data.treatment == conditioning, dtype=float)
        conditioning_share = float(data.arm_fractions[nuisance.arms.index(conditioning)])

    axis = _AxisInputs.build(parameter, nuisance, weights)
    if axis is not None and axis.basis is not None:
        # A projection coefficient's representer reads the rows where e_j' M^{-1} phi(V) is
        # nonzero: every row for a Linear basis, the coefficient's strata for Indicators.
        # Relative to the largest value, because np.linalg.inv leaves +-2.2e-16 on strata an
        # intercept does not read, which an exact comparison would count as read.
        support = support * _read_rows(axis.basis @ axis.coefficient_rows(parameter))
    representer = _riesz_representer(parameter, submodel, axis) * _representer_rows(data)

    m_alpha: FloatArray | None = None
    if doubly_robust:
        m_alpha = _m_alpha(parameter, submodel, conditioning_indicator, conditioning_share, axis)
    # The share the estimate divides by, and the indicator of the rows it counts: the
    # conditioning arm's for an ATT or an ATC, and the stratum's when there is one.
    share_indicator, share = conditioning_indicator, conditioning_share
    if stratum is not None:
        representer, m_alpha, share_indicator, share = _restrict_to_stratum(
            representer, m_alpha, stratum, conditioning_indicator, conditioning_share, weights
        )
    return _BoundRows(
        data,
        nuisance,
        bounds,
        submodel,
        reference,
        features,
        support,
        stratum,
        axis,
        representer,
        m_alpha,
        share_indicator,
        share,
        conditioning_share,
    )


def _elements_for(
    result: TMLEResult,
    repeat: RepeatFit,
    parameter: ArmParameter,
    nu2_estimator: str,
    rule_regimes: RegimeSet | None = None,
) -> SensitivityElements:
    r"""The bound's pieces under one cross-fitting draw.

    Takes the targeted ``Qbar`` and the mechanism from the same
    :class:`~cleverly.estimators._nuisance.RepeatFit`, which is what makes ``sigma2`` the
    residual variance of the regression whose propensity ``nu2`` was computed from.

    The representer is the fit's own clever covariate times the indicator of the rows it
    reads: :math:`\Delta` for a response mechanism, :math:`\Delta 1\{Z = z\}` for an
    intermediate at ``z``, and :math:`\Delta_A \Delta` on the composite view.  The submodel
    applies :math:`\Delta` through the fluctuation's mask rather than in the covariate, so
    the product is taken here.  ``sigma2`` averages the residual masked to the same rows
    over every row.  On complete data the indicator is one everywhere and both are the
    shipped quantities.

    A stratum-conditional parameter restricts both to the stratum.  The representer and
    :math:`m(O, \alpha)` are rescaled from the marginal share to the stratum's, which is
    ``P(S = s)`` for a mean or a difference of means and ``P(A = c, S = s)`` for an
    effect that conditions on arm ``c``.

    A learned-rule parameter reads ``rule_regimes``, the stochastic regime of the fold rules
    held fixed (:mod:`cleverly.sensitivity._rule_bound`); ``None`` builds that of this draw's
    own split.  The mean over splits passes :math:`\bar g^\star` for every split.
    """
    optimal = parameter.stem in _OPTIMAL_STEMS
    method = _resolved_nu2_estimator(nu2_estimator)
    if method == "plugin":
        from ..riesz.assessment import plugin_nu2_refusal

        learned = plugin_nu2_refusal(result)
        if learned is not None:
            raise CapabilityError.from_refusal(learned)
    if optimal and nu2_estimator == "doubly_robust" and _estimated_mechanism(result):
        # The vertex of nu^2_sup is a maximum over arms of an estimated mechanism, whose
        # choice has no limit at ties of g (F27).
        raise CapabilityError.from_refusal(OPTIMAL_RULE_DOUBLY_ROBUST_NU2)
    rows = _bound_rows(result, repeat, parameter, method == "doubly_robust", rule_regimes)
    data, nuisance, bounds, submodel = rows.data, rows.nuisance, rows.bounds, rows.submodel
    reference, features, support, stratum = (
        rows.reference,
        rows.features,
        rows.support,
        rows.stratum,
    )
    axis, representer, m_alpha = rows.axis, rows.representer, rows.m_alpha
    share_indicator, share, conditioning_share = (
        rows.share_indicator,
        rows.share,
        rows.conditioning_share,
    )
    weights = data.weights
    scaler = nuisance.scaler
    fluctuation = repeat.fluctuations[parameter.group]
    # sigma^2: residual variance of the targeted outcome regression, on the original
    # outcome scale so the bound is reported in the units the estimate uses.
    scaled = scaler.scale(data.outcome)
    residual = np.where(support > 0.0, scaled - fluctuation.targeted.observed, 0.0)
    if not scaler.is_identity:
        residual = residual * scaler.range
    sigma2_element = residual**2
    sigma2 = float(np.average(sigma2_element, weights=weights))
    psi_sigma2 = (sigma2_element - sigma2) * weights

    if method == "doubly_robust":
        assert m_alpha is not None
        nu2_element = 2.0 * m_alpha - representer**2
        nu2 = float(np.average(nu2_element, weights=weights))
        # A representer that is zero at every row has nu^2 = 0 exactly, as a contrast of a
        # learned rule with a known regime that it equals on every row of a stratum does.
        if nu2 < 0 or (nu2 == 0 and np.any(representer != 0.0)):
            # A refusal rather than the plug-in value. By the Riesz identity this
            # estimator is nu_0^2 minus the squared error of the fitted representer, so a
            # nonpositive value reports a mechanism fit further from the truth than the
            # representer is large. The plug-in E[alpha_hat^2] is built from that same
            # fitted representer, so substituting it reports a second moment of the wrong
            # function under the name of the right one.
            # ``CapabilityError`` rather than ``ValueError``: ``run_all`` catches only the
            # refusal type, and a bare ``ValueError`` would abort the whole battery.
            raise CapabilityError(
                f"the {method!r} estimator of nu^2 returned {nu2:.6g} for "
                f"{parameter.name!r}, and a second moment cannot be negative. "
                f"E[2 m(alpha_hat) - alpha_hat^2] equals nu_0^2 minus the squared error of "
                f"the fitted representer, so this value reports a treatment mechanism the "
                f"bound's derivation does not cover. The plug-in E[alpha_hat^2] squares "
                f"that same fitted representer, so it is not a substitute. "
                f"(nu2_estimator={nu2_estimator!r} resolved to {method!r}.)",
                reason=RefusalReason.INVALID_DECLARATION,
            )
    else:
        nu2_element = representer**2
        nu2 = float(np.average(nu2_element, weights=weights))
    psi_nu2: FloatArray | None = None
    psi_max_bias: FloatArray | None = None
    limit_refusal: MechanismRefusal | None = None
    plugin_mechanism: str | None = None
    mechanism_term: FloatArray | None = None
    stacked: Any = None
    if method == "plugin":
        # E_n[alpha_hat^2] moves at first order with the fitted mechanism, so its curve
        # carries the mechanism score's term. Only a declared known mechanism or a fixed
        # logistic model gives that term (docs/roadmap.md F26); for any other learner an
        # array here would be a curve for a different estimator under this one's name.
        # A part G representer also reads a second mechanism or a stratum share, whose
        # term the stack does not carry.
        if features:
            limit_refusal = configuration_refusal(_configuration_phrase(features))
        else:
            stacked = plugin_mechanism_term(
                result, repeat, parameter, representer, bounds, conditioning_share
            )
            if isinstance(stacked, MechanismRefusal):
                limit_refusal = stacked
            else:
                mechanism_term = stacked.values
    if method == "doubly_robust" or mechanism_term is not None:
        psi_nu2 = (nu2_element - nu2) * weights
        if mechanism_term is not None:
            psi_nu2 = psi_nu2 + mechanism_term
        if share_indicator is not None:
            # The estimate divides by the estimated share of the conditioning arm or of the
            # stratum, so its curve carries that share's influence. See
            # _conditioning_share_influence.
            assert share is not None
            psi_nu2 = psi_nu2 + _conditioning_share_influence(nu2, share_indicator, share, weights)
        if axis is not None and axis.gram_inverse is not None:
            # The representer and m(O, alpha) read the estimated Gram matrix, so the curve
            # carries its influence (_gram_influence).
            psi_nu2 = psi_nu2 + _gram_influence(
                parameter, submodel, axis, representer, nu2, weights
            )
    nu2_correction: float | None = None
    if mechanism_term is not None:
        # The curve is that of E_n[alpha_hat^2]; the bound reports it less its second-order
        # bias and keeps the influence variance of that curve (_second_order).
        assert psi_nu2 is not None
        limit_refusal = stacked.refusal
        if limit_refusal is None:
            correction = float(stacked.correction)
            variance = variance_operator(data).variance(psi_nu2)
            limit_refusal = correction_refusal(nu2, correction, variance)
            if limit_refusal is None:
                nu2 = nu2 - correction
                nu2_correction = correction
                plugin_mechanism = nuisance.treatment_mechanism
                plugin_mechanism = "known" if plugin_mechanism == "known" else "logistic"
    nu_limit: float | None = None
    psi_nu_limit: FloatArray | None = None
    limit_scale: str | None = None
    if "learned_rule" in features and not _in_sample_learned_rule(result):
        # No curve of the point nu^2 is derived, because V - 1 of the V fold rules read rows
        # they were learned on.  The limits read the fold-norm scale, each fold's norm
        # estimated on that fold's own rows only (X11 (n2)).  An in-sample fit
        # (cross_fit=False, X11 (a)) has one rule, learned on every row, so its representer
        # is the known-regime representer at that rule and its limits read the point scale,
        # under the Donsker condition C5a that its interval already needs.
        psi_nu2 = None
        if limit_refusal is None and method == "doubly_robust":
            nu_limit, psi_nu_limit, limit_refusal = _fold_norm_limit(result, repeat, parameter)
            if nu_limit is not None:
                limit_scale = "fold_norm_mean"
    nu2_upper: float | None = None
    max_bias_upper: float | None = None
    nu2_upper_limit: float | None = None
    psi_nu2_upper_limit: FloatArray | None = None
    sup_side = 1.0
    natural_course = False
    upper_estimator = "plugin"
    if optimal:
        # The side sup_side of the bound of the value of the optimal rule (X11 (f3), (n2)):
        # the largest nu^2 over every regime in the parameter's setting, read under the same
        # bounded mechanisms as the representer.  Its limit reads a scale with a curve.
        upper = _sup_rule_nu2(
            result, data, nuisance, parameter, bounds, reference, weights, stratum
        )
        nu2_upper = upper.value
        if nu2_estimator == "doubly_robust":
            # Every mechanism is known, so the vertex regime is the known d*_0, and the
            # Lemma 3 score at it has mean nu^2_sup exactly.
            nu2_upper = _vertex_rule_nu2(result, repeat, parameter, nuisance, upper.vertex)
            upper_estimator = "doubly_robust"
        max_bias_upper = float(np.sqrt(sigma2 * nu2_upper))
        # The sup scale bounds the side on which the rule's value enters with a plus sign:
        # the upper side of the value and of rule minus comparator, the lower side of
        # comparator minus rule.
        sup_side = -1.0 if parameter.versus == LEARNED_RULE_CODE else 1.0
        natural_course = NATURAL_COURSE_CODE in (parameter.arm, parameter.versus)
        if limit_refusal is None:
            nu2_upper_limit, psi_nu2_upper_limit, upper_scale = _upper_limit_scale(
                result, upper, weights, stratum
            )
            limit_scale = "+".join(item for item in (limit_scale, upper_scale) if item)
    if limit_refusal is None and jackknife_fit(result):
        # The limits carry the influence curves of the estimate and the bias, and this fit
        # reports the delete-one-cluster jackknife variance instead (X54 (c)).
        psi_nu2 = None
        limit_refusal = _JACKKNIFE_LIMIT_REFUSAL
    if limit_refusal is None and refit_fit(result):
        # The same curves, and this fit reports the refitted replicate variance instead.
        psi_nu2 = None
        limit_refusal = _REFIT_LIMIT_REFUSAL
    max_bias = float(np.sqrt(sigma2 * nu2))
    # The square-root delta method requires a positive product. At sigma2=0 the
    # point bound is still defined, but its ordinary influence curve is not.
    if psi_nu2 is not None and limit_refusal is None and max_bias > 0.0:
        psi_max_bias = (sigma2 * psi_nu2 + nu2 * psi_sigma2) / (2.0 * max_bias)
    if limit_refusal is not None:
        nu_limit = psi_nu_limit = None
    limits = _limit_scales(
        sigma2,
        psi_sigma2,
        nu_limit,
        psi_nu_limit,
        nu2_upper_limit if optimal and limit_refusal is None else None,
        psi_nu2_upper_limit if optimal and limit_refusal is None else None,
    )
    return SensitivityElements(
        cautions=getattr(result.estimates.get(parameter.name), "cautions", ()),
        assumptions=getattr(result.estimates.get(parameter.name), "assumptions", ()),
        estimand=parameter.name,
        sigma2=sigma2,
        nu2=nu2,
        max_bias=max_bias,
        psi_sigma2=psi_sigma2,
        psi_nu2=psi_nu2,
        psi_max_bias=psi_max_bias,
        riesz_representer=representer,
        nu2_estimator=method,
        limit_refusal=limit_refusal,
        plugin_mechanism=plugin_mechanism,
        nu2_correction=nu2_correction,
        features=features,
        nu2_upper=nu2_upper,
        max_bias_upper=max_bias_upper,
        limit_scale=limit_scale if limit_refusal is None else None,
        **limits,
        sup_side=sup_side,
        nu2_upper_estimator=upper_estimator,
        natural_course=natural_course,
    )


def _comparator_code(parameter: ArmParameter) -> float | None:
    """The comparator of a learned-rule contrast, or ``None`` for a value."""
    if parameter.versus is None:
        return None
    return parameter.versus if parameter.arm == 0.0 else parameter.arm


def _sup_rule_nu2(
    result: TMLEResult,
    data: CausalData,
    nuisance: NuisanceEstimates,
    parameter: ArmParameter,
    bounds: tuple[float, float],
    reference: Any,
    weights: FloatArray,
    stratum: FloatArray | None,
) -> _SupScale:
    r"""The plug-in :math:`\hat\nu^2_{\sup}` of the parameter's setting, and its vertex regime.

    :math:`\nu^2_\pi = E\sum_a (\pi(a \mid W) - K(a \mid W))^2 c_a(W)` is convex in the
    regime :math:`\pi`, so its supremum over every regime measurable in :math:`W` is attained
    at a vertex, row by row (:func:`~cleverly.sensitivity._rule_bound.vertex_moments`).  The
    regime submodel is rebuilt with a density of one at every arm, so its counterfactual block
    at arm ``a`` is :math:`c_a`: :math:`1/g(a \mid W)` of a value, and
    :math:`1/(g(a \mid W) q(z \mid a, W))` at level ``z`` of an intermediate, under the bounded
    mechanisms the fit's own representer reads.  ``K`` is the comparator of a contrast: a
    known regime's density, or the natural course, whose contrast subtracts 1.  A stratum
    takes the mean over its rows divided by the square of its pooled share.
    """
    regimes = nuisance.regimes
    assert regimes is not None
    values = np.ones_like(np.asarray(regimes.values, dtype=float)[:, :, :1])
    # One column of unit density; its reference is that column, whatever the fit's is.
    unit = replace(nuisance, regimes=RegimeSet(regimes.names[:1], values, 0.0))
    submodel = build_submodel(
        data,
        unit,
        parameter.group,
        bounds=bounds,
        nuisance_bound=result.config.missingness_bound,
        intermediate_value=result.intermediate_value,
        reference=reference,
    )
    inverse = np.column_stack([submodel.arms[level][:, 0] for level in submodel.levels])
    code = _comparator_code(parameter)
    comparator = (
        None
        if code is None or code == NATURAL_COURSE_CODE
        else np.asarray(regimes.values, dtype=float)[:, :, int(code)]
    )
    natural = code == NATURAL_COURSE_CODE
    moment, vertex = vertex_moments(inverse, comparator, natural)
    # The unit regime's representer at the observed arm, 1/g(A | W) of a value and
    # 1{Z = z}/(g q) at a level, on the rows the fit's own representer reads.
    observed = np.asarray(submodel.observed[:, 0], dtype=float) * _representer_rows(data)
    arms = list(nuisance.arms)
    arm = np.array([arms.index(float(value)) for value in np.asarray(data.treatment)])
    rows = np.ones(len(moment)) if stratum is None else np.asarray(stratum, dtype=float)
    share = 1.0 if stratum is None else float(np.average(stratum, weights=weights))
    value = float(np.average(rows * moment, weights=weights)) / share**2
    return _SupScale(
        value, vertex, moment, inverse, comparator, natural, observed, arm, rows, share
    )


@dataclass(frozen=True)
class _SupScale:
    r"""The upper scale of the value of the optimal rule at one draw, and the rows it reads.

    Parameters
    ----------
    value : float
        The plug-in :math:`\hat\nu^2_{\sup}`.
    vertex : FloatArray
        ``(n, K)`` the one-hot vertex regime.
    moment : FloatArray
        ``(n,)`` the row's largest second moment over regimes.
    inverse : FloatArray
        ``(n, K)`` the per-arm second moments :math:`c_a`.
    comparator : FloatArray or None
        ``(n, K)`` a known comparator's density.
    natural : bool
        Whether the comparator is the natural course.
    observed : FloatArray
        ``(n,)`` the unit regime's representer at the observed arm.
    arm : IntArray
        ``(n,)`` the observed arm's position.
    rows : FloatArray
        ``(n,)`` the stratum's rows, or ones.
    share : float
        The stratum's pooled weight share, or 1.
    """

    value: float
    vertex: FloatArray
    moment: FloatArray
    inverse: FloatArray
    comparator: FloatArray | None
    natural: bool
    observed: FloatArray
    arm: Any
    rows: FloatArray
    share: float


def _share_term(value: float, rows: FloatArray, share: float, weights: FloatArray) -> FloatArray:
    """The curve term of a stratum share that ``value`` divides by twice, or 0 off strata."""
    if share == 1.0 and np.all(rows == 1.0):
        return np.zeros(rows.shape[0])
    return _conditioning_share_influence(value, rows, share, weights)


def _upper_limit_scale(
    result: TMLEResult, upper: _SupScale, weights: FloatArray, stratum: FloatArray | None
) -> tuple[float, FloatArray, str]:
    r"""The scale the upper limit of the value of the optimal rule reads, with its curve.

    With every mechanism known the row's largest second moment :math:`h(W)` is a known
    function, so :math:`\nu^2_{\sup} = P_n h` has the curve :math:`h - P_n h` and no nuisance
    remainder (``"exact_known"``).  With an estimated mechanism the maximum over arms has no
    limit at ties, and the limit reads the majorant
    :math:`M_K = E[\sum_a \kappa_a c_a] - E[k_0] \ge \nu^2_{\sup}`
    (:func:`~cleverly.sensitivity._rule_bound.majorant_weights`), whose doubly robust estimate
    is the mean of :math:`\sum_a \kappa_a (2 c_a - 1\{A = a\}\alpha_1^2) - k_0`, a sum of
    known-regime Lemma 3 scores with :math:`\alpha_1` the unit regime's representer
    (``"majorant"``).  A stratum divides by the square of its pooled share, whose term the
    curve carries.
    """
    if not _estimated_mechanism(result):
        rows = upper.rows * upper.moment / upper.share**2
        value, name = upper.value, "exact_known"
    else:
        n, k = upper.inverse.shape
        kappa, offset = majorant_weights(n, k, upper.comparator, upper.natural)
        observed = kappa[np.arange(n), upper.arm] * upper.observed**2
        score = np.sum(2.0 * kappa * upper.inverse, axis=1) - observed - offset
        rows = upper.rows * score / upper.share**2
        value, name = float(np.average(rows, weights=weights)), "majorant"
    curve = (rows - value) * weights + _share_term(value, upper.rows, upper.share, weights)
    return value, curve, name


def _fold_norm_limit(
    result: TMLEResult, repeat: RepeatFit, parameter: ArmParameter
) -> tuple[float | None, FloatArray | None, MechanismRefusal | None]:
    r"""The fold-norm scale :math:`\bar\nu` of one split, and its curve (X11 (n2)).

    Each fold's representer :math:`\alpha_v` is the setting's representer of the fold's rule
    alone, read through the split's cross-fitted mechanism, and its Lemma 3 score is averaged
    over that fold's rows only (:func:`~cleverly.sensitivity._rule_bound.fold_norm_scale`).  A
    stratum's score already divides by the square of the pooled share, so the curve adds that
    share's term once for :math:`\bar\nu`.

    C6nu is read in two steps.  The effective count of each fold's units that carry its norm
    (:data:`~cleverly.sensitivity._rule_bound.FOLD_DISAGREEMENT_MIN`, clusters on a clustered
    fit) is a floor, refused with ``_FOLD_NORM_LIMIT_REFUSAL``.  Then each fold's t-ratio
    (:data:`~cleverly.sensitivity._rule_bound.FOLD_T_MIN`): an estimate more than that many
    standard errors below 0 is refused as a mechanism fit, ``_FOLD_NORM_MECHANISM_REFUSAL``, and
    one within that many standard errors of 0 as not distinguishable from 0,
    ``_FOLD_NORM_PRECISION_REFUSAL``.
    """
    nuisance = repeat.nuisance
    rules = fold_rules(nuisance)
    assert rules is not None
    n_folds = rules.shape[1]
    split = next((index for index, item in enumerate(result._repeats) if item is repeat), 0)
    scores, informative, rows = [], [], None
    for fold in range(n_folds):
        unit = tuple(1.0 if other == fold else 0.0 for other in range(n_folds))
        rows = _bound_rows(result, repeat, parameter, True, combined_rule_regimes(nuisance, unit))
        assert rows.m_alpha is not None
        scores.append(2.0 * rows.m_alpha - rows.representer**2)
        # m(O, alpha_v) is zero exactly where the fold rule and a known comparator agree, and,
        # for the natural course, where the received arm is the rule's.
        informative.append(np.asarray(rows.m_alpha) != 0.0)
    assert rows is not None
    weights = rows.data.weights
    clusters = rows.data.cluster
    tests = [np.asarray(test) for _, test in nuisance.folds]
    counts = disagreement_counts(informative, tests, weights, clusters)
    failure = c6nu_failure(counts, *fold_norm_precision(scores, tests, weights, clusters))
    if failure is not None:
        return None, None, _C6NU_REFUSALS[failure]
    record = getattr(result, "extra", {}).get("learned_rule")
    stacked = getattr(record, "scheme", None) == "stacked"
    nu_bar, curve, _ = fold_norm_scale(scores, tests, weights, fold_weights(result, split), stacked)
    # Every fold mean is positive past the t-ratio check, so the scale is too.
    assert nu_bar > 0.0
    if rows.share_indicator is not None and rows.share is not None:
        curve = curve + _conditioning_share_influence(
            nu_bar / 2.0, rows.share_indicator, rows.share, weights
        )
    return nu_bar, curve, None


def _limit_scales(
    sigma2: float,
    psi_sigma2: FloatArray,
    nu_limit: float | None,
    psi_nu_limit: FloatArray | None,
    nu2_upper_limit: float | None,
    psi_nu2_upper_limit: FloatArray | None,
) -> dict[str, Any]:
    r"""The bias scales of the limits and their curves, by the delta method.

    :math:`\bar B = \sigma\bar\nu` has the curve
    :math:`\bar\nu\,\psi_{\sigma^2} / (2\sigma) + \sigma c_{\bar\nu}`, and the upper scale
    :math:`\sigma\sqrt{N}` of a squared scale :math:`N` has
    :math:`(N\psi_{\sigma^2} + \sigma^2\psi_N) / (2\sigma\sqrt N)`.  A zero
    :math:`\sigma` leaves the curves ``None``, as the zero-bias refusal reads.
    """
    sigma = float(np.sqrt(sigma2))
    out: dict[str, Any] = {
        "nu_limit": nu_limit,
        "psi_nu_limit": psi_nu_limit,
        "max_bias_limit": None,
        "psi_max_bias_limit": None,
        "nu2_upper_limit": nu2_upper_limit,
        "psi_nu2_upper_limit": psi_nu2_upper_limit,
        "max_bias_upper_limit": None,
        "psi_max_bias_upper_limit": None,
    }
    if nu_limit is not None and psi_nu_limit is not None:
        out["max_bias_limit"] = sigma * nu_limit
        if sigma > 0.0:
            out["psi_max_bias_limit"] = nu_limit * psi_sigma2 / (2.0 * sigma) + sigma * psi_nu_limit
    if nu2_upper_limit is not None and psi_nu2_upper_limit is not None:
        scale = float(np.sqrt(sigma2 * nu2_upper_limit))
        out["max_bias_upper_limit"] = scale
        if scale > 0.0:
            out["psi_max_bias_upper_limit"] = (
                nu2_upper_limit * psi_sigma2 + sigma2 * psi_nu2_upper_limit
            ) / (2.0 * scale)
    return out


def _vertex_rule_nu2(
    result: TMLEResult,
    repeat: RepeatFit,
    parameter: ArmParameter,
    nuisance: NuisanceEstimates,
    vertex: FloatArray,
) -> float:
    r"""The doubly robust :math:`\nu^2_{\sup}` with every mechanism known.

    The Lemma 3 score of the parameter's setting at the known vertex regime
    :math:`d^\star_0`, which :func:`_sup_rule_nu2` reads from the known mechanism, has mean
    :math:`\nu^2_{\sup}` exactly, because no nuisance is estimated.  It runs the learned-rule
    construction with column 0 of the regime set replaced by the vertex regime.
    """
    regimes = nuisance.regimes
    assert regimes is not None
    values = np.array(regimes.values, dtype=float)
    values[:, :, 0] = vertex
    stem = LEARNED_RULE_CONTRAST_STEM if parameter.versus is not None else LEARNED_RULE_STEM
    at_vertex = RegimeSet(regimes.names, values, regimes.reference)
    elements = _elements_for(
        result, repeat, replace(parameter, stem=stem), "doubly_robust", rule_regimes=at_vertex
    )
    return elements.nu2


def _estimated_mechanism(result: TMLEResult) -> bool:
    """Whether a mechanism that the upper side of the optimal bound reads is estimated.

    The treatment mechanism is known when the fit was given ``treatment_probabilities=``.  An
    intermediate's mechanism cannot be declared known, so a fit with one always estimates it.
    """
    if declares_intermediate(result):
        return True
    return any(repeat.nuisance.treatment_mechanism != "known" for repeat in result._repeats)


def _in_sample_learned_rule(result: Any) -> bool:
    """Whether ``result`` is an in-sample learned-rule fit (``cross_fit=False``, X11 (a))."""
    record = getattr(result, "extra", {}).get("learned_rule")
    return getattr(record, "scheme", None) == "in_sample"


#: Why a learned-rule bound has no limits when a fold norm fails C6nu (X11 (n2)).
_FOLD_NORM_LIMIT_REFUSAL = MechanismRefusal(
    key="fold_norm",
    text=(
        "a fold norm rests on too few held-out rows: the limits of a learned-rule bound read "
        "the fold-norm scale, the mean over folds of each fold rule's norm nu_v estimated on "
        "that fold's held-out rows. The rows that carry nu_v are those where the rule "
        "differs from the comparator, or, for a value, the fold's rows in the parameter's "
        "population, counted as clusters on a clustered fit. In at least one fold fewer than "
        f"{FOLD_DISAGREEMENT_MIN:g} effective units carry it, too few for a normal limit "
        "(condition C6nu). The bound publishes its limits as a pair, so both are withheld"
    ),
    alternative=(
        "Read the point bounds and the point robustness value, which stay available. A "
        "larger sample, a larger stratum, or a comparator the learned rule differs from on "
        "more rows gives each fold more such rows."
    ),
    reason=RefusalReason.INFERENCE_GAP,
    roadmap=None,
)

#: Why a learned-rule bound has no limits when a fold norm is within sampling error of 0.
_FOLD_NORM_PRECISION_REFUSAL = MechanismRefusal(
    key="fold_norm_precision",
    text=(
        "a fold norm is not distinguishable from 0 at this sample size: the limits of a "
        "learned-rule bound read each fold rule's norm nu_v^2 as the mean over that fold's "
        "held-out rows of 2 m(alpha_hat) - alpha_hat^2, and take its square root by the "
        "delta method. In at least one fold that estimate lies no more than "
        f"{FOLD_T_MIN:g} standard errors above 0, too close to 0, given its standard error, "
        "for a normal limit of the fold mean (condition C6nu). The bound publishes its limits "
        "as a pair, so both are withheld"
    ),
    alternative=(
        "Read the point bounds and the point robustness value, which stay available. A "
        "larger sample gives each fold's norm a smaller standard error."
    ),
    reason=RefusalReason.INFERENCE_GAP,
    roadmap=None,
)

#: Why a learned-rule bound has no limits when a fold's doubly robust norm is well below 0.
_FOLD_NORM_MECHANISM_REFUSAL = MechanismRefusal(
    key="fold_norm_mechanism",
    text=(
        "a fold norm estimate is well below 0: the limits of a learned-rule bound read each "
        "fold rule's norm nu_v^2 as the mean over that fold's held-out rows of "
        "2 m(alpha_hat) - alpha_hat^2, whose expectation is nu_v^2 minus the squared error "
        "of the fold's fitted representer. In at least one fold the estimate lies more than "
        f"{FOLD_T_MIN:g} standard errors below 0, which sampling noise rarely explains, so it "
        "points to a treatment mechanism fit that the bound's derivation does not cover. The "
        "bound publishes its limits as a pair, so both are withheld"
    ),
    alternative=(
        "Read the point bounds and the point robustness value, which stay available, and "
        "check the treatment model's fit; a better-specified treatment model may lift this."
    ),
    reason=RefusalReason.INFERENCE_GAP,
    roadmap=None,
)

#: The refusal of each part of C6nu, by the key that
#: :func:`~cleverly.sensitivity._rule_bound.c6nu_failure` returns.
_C6NU_REFUSALS = {
    refusal.key: refusal
    for refusal in (
        _FOLD_NORM_LIMIT_REFUSAL,
        _FOLD_NORM_PRECISION_REFUSAL,
        _FOLD_NORM_MECHANISM_REFUSAL,
    )
}

#: Why the bound of a ``cluster_variance="jackknife"`` fit has no confidence limit (X54 (c)).
_JACKKNIFE_LIMIT_REFUSAL = MechanismRefusal(
    key="jackknife",
    text=(
        "cluster_variance='jackknife': the confidence limits of a bias-adjusted bound carry "
        "the influence curves of the estimate and of the bias, and this fit reports the "
        "delete-one-cluster jackknife variance, which no derivation here carries to the bound."
    ),
    alternative=(
        "Read the point bounds and the point robustness value, which stay available, or "
        "refit with cluster_variance='influence_curve' for the limits."
    ),
    reason=RefusalReason.INFERENCE_GAP,
    roadmap="F28",
)


#: Why the bound of a ``replicate_variance="refit"`` fit has no confidence limit.
_REFIT_LIMIT_REFUSAL = MechanismRefusal(
    key="replicate_refit",
    text=REFIT_LIMIT_REFUSAL.condition,
    alternative=(
        "Read the point bounds and the point robustness value, which stay available, or "
        "refit with the default replicate_variance='linearized' for the limits."
    ),
    reason=REFIT_LIMIT_REFUSAL.reason,
    roadmap=REFIT_LIMIT_REFUSAL.roadmap,
)


def _configuration_phrase(features: tuple[str, ...]) -> str:
    """What a part G representer reads beyond the marginal treatment mechanism."""
    nouns = [noun for name in features if (noun := _FEATURE_MECHANISMS[name]) is not None]
    parts = []
    if nouns:
        parts.append(
            "also divides by the "
            + (nouns[0] if len(nouns) == 1 else f"{', '.join(nouns[:-1])} and {nouns[-1]}")
            + (" mechanism" if len(nouns) == 1 else " mechanisms")
        )
    axes = {
        "regime": "is the clever covariate of a declared regime",
        "shift": "is the clever covariate of a modified treatment policy",
        "msm": "is projected through the working model's Gram matrix",
        "projection": "is projected through the basis's Gram matrix",
    }
    parts.extend(phrase for name, phrase in axes.items() if name in features)
    if "stratum" in features:
        parts.append("is restricted to a baseline stratum and divides by its share")
    if "fold_evaluated_strata" in features:
        parts.append("is read against the share mixture of fold-evaluated stratum estimates")
    if "repeats" in features:
        parts.append("is combined over draws of the cross-fitting split by the median rule")
    if "learned_rule" in features:
        parts.append("averages the fit's fold rules")
    if "split_mean" in features:
        parts.append("averages the fold rules of every split")
    return " and ".join(parts)


def _restrict_to_stratum(
    representer: FloatArray,
    m_alpha: FloatArray | None,
    stratum: FloatArray,
    conditioning_indicator: FloatArray | None,
    conditioning_share: float | None,
    weights: FloatArray,
) -> tuple[FloatArray, FloatArray | None, FloatArray, float]:
    r"""The stratum's representer and :math:`m(O, \alpha)`, from the marginal ones.

    A stratum-conditional mean or difference of means is
    :math:`E[1\{S = s\} f(W) / p_s]` with :math:`p_s = P_w(S = s)`, so its representer is
    :math:`1\{S = s\} \alpha / p_s` and :math:`m(O, \alpha_s) = 1\{S = s\} m / p_s^2`.
    An effect that conditions on arm ``c`` divides by :math:`q = P_w(A = c, S = s)` in place
    of the marginal :math:`p_c`.  Its marginal representer is proportional to
    :math:`1 / p_c` and its marginal :math:`m` to :math:`1 / p_c^2`, so the stratum's
    pieces are the marginal ones times :math:`1\{S = s\} p_c / q` and
    :math:`1\{S = s\} (p_c / q)^2`.  Both forms give :math:`\nu^2 = F / \text{share}^2` with
    ``F`` free of the share, which is what :func:`_conditioning_share_influence` needs.

    Returns
    -------
    tuple
        The representer, :math:`m(O, \alpha)` (``None`` when ``m_alpha`` is ``None``), the
        indicator of the rows the share counts, and the share.
    """
    if conditioning_indicator is None:
        share = float(np.average(stratum, weights=weights))
        scaled_m = None if m_alpha is None else stratum * m_alpha / share**2
        return stratum * representer / share, scaled_m, stratum, share
    assert conditioning_share is not None
    indicator = conditioning_indicator * stratum
    share = float(np.average(indicator, weights=weights))
    ratio = conditioning_share / share
    scaled_m = None if m_alpha is None else stratum * m_alpha * ratio**2
    return stratum * representer * ratio, scaled_m, indicator, share


@dataclass(frozen=True)
class _AxisInputs:
    r"""The known arrays a regime or MSM representer reads beyond the clever covariate.

    Parameters
    ----------
    regimes : ndarray or None
        ``(n, K, R)`` regime densities :math:`g^\star_r(a \mid W)`, for the regime axis.
    design : ndarray or None
        ``(n, K, p)`` working-model design :math:`\varphi(a, V)`, for the MSM axis.
    model_weights : ndarray or None
        ``(n, K)`` working-model weights :math:`h(a, V)`, for the MSM axis.
    gram_inverse : ndarray or None
        ``(p, p)`` inverse of the observation-weighted Gram matrix
        :math:`M = P_n \sum_a h \varphi \varphi^\top`, which the coefficient inverts.
        For a conditional contrast's projection it is :math:`M = P_n \varphi \varphi^\top`.
    basis : ndarray or None
        ``(n, p)`` basis :math:`\varphi(V)` of a conditional contrast's projection, which
        its Gram matrix reads. :attr:`design` then holds the ``(n, K, p)`` arm numerators
        :math:`c_a(V) = s(a) \varphi(V)` and :attr:`model_weights` is one, so ``K b`` and
        :math:`m(O, \alpha)` read the numerators and the Gram matrix reads the basis.
        Feeding the numerators to the MSM Gram path would sum :math:`\varphi\varphi^\top`
        over both arms of the pair and give :math:`2M` (P1 PR 3 plan, 3.5).
    """

    regimes: FloatArray | None = None
    design: FloatArray | None = None
    model_weights: FloatArray | None = None
    gram_inverse: FloatArray | None = None
    basis: FloatArray | None = None

    @classmethod
    def build(
        cls, parameter: ArmParameter, nuisance: NuisanceEstimates, weights: FloatArray
    ) -> _AxisInputs | None:
        """The inputs of ``parameter``'s axis, or ``None`` for an arm parameter."""
        if parameter.group == "regime":
            assert nuisance.regimes is not None
            return cls(regimes=np.asarray(nuisance.regimes.values, dtype=float))
        if parameter.group == "effect_modification":
            spec = nuisance.effect_modification
            assert spec is not None
            basis = np.asarray(spec.design, dtype=float)
            numerators = np.asarray(spec.coefficients_at(None), dtype=float)
            w = np.asarray(weights, dtype=float)
            gram = np.einsum("ip,iq,i->pq", basis, basis, w) / float(w.sum())
            return cls(
                design=numerators,
                model_weights=np.ones(numerators.shape[:2]),
                gram_inverse=np.linalg.inv(gram),
                basis=basis,
            )
        if parameter.group != "msm":
            return None
        msm = nuisance.msm
        assert msm is not None
        design = np.asarray(msm.design, dtype=float)
        model_weights = np.asarray(msm.weights, dtype=float)
        w = np.asarray(weights, dtype=float)
        # The Gram matrix of cleverly.msm.solve_projection under the identity link.
        gram = np.einsum("ijp,ijq,ij,i->pq", design, design, model_weights, w) / float(w.sum())
        return cls(design=design, model_weights=model_weights, gram_inverse=np.linalg.inv(gram))

    def coefficient_rows(self, parameter: ArmParameter) -> FloatArray:
        """``b = M^{-1} e_j``, the row of the inverse Gram matrix coefficient ``j`` reads."""
        assert self.gram_inverse is not None
        return np.asarray(self.gram_inverse[:, int(parameter.arm)], dtype=float)


#: Below this share of the largest ``|phi(V)' M^{-1} e_j|`` a row is not read by coefficient ``j``.
_READ_TOLERANCE = 1e-10


def _read_rows(values: FloatArray) -> FloatArray:
    """``1`` where a coefficient reads a row, ``0`` where its representer is rounding noise."""
    scale = float(np.max(np.abs(values))) if values.size else 0.0
    return np.asarray(np.abs(values) > _READ_TOLERANCE * scale, dtype=float)


def _riesz_representer(
    parameter: ArmParameter, submodel: Any, axis: _AxisInputs | None = None
) -> FloatArray:
    r"""``alpha(A, W)`` for the requested estimand.

    The clever covariate *is* the Riesz representer -- that is why the same object
    both drives the targeting step and controls how much an omitted confounder can
    move the estimate.  Poor overlap inflates both simultaneously.

    Every column is reached by the arm it carries rather than by position, so
    ``ate[high vs low]`` reads the two arms it names out of a ``K``-column covariate
    instead of the two an implementation that counted to two would have found.

    A regime column targets one regime, and a contrast of regimes is a difference of two
    columns.  A policy column targets one policy, as an arm column targets one arm.  An MSM
    coefficient ``j`` reads :math:`e_j^\top M^{-1} H(A, W)`, the row of the coefficient's
    residual term in :func:`~cleverly.inference.influence.msm_coefficients`.
    """
    if parameter.group in ("msm", "effect_modification"):
        # A projection's observed covariate is phi(V) s(A) / g, so its coefficient j reads
        # the same row of the inverse Gram matrix as an MSM coefficient (P1 PR 3).
        assert axis is not None
        return np.asarray(submodel.observed @ axis.coefficient_rows(parameter), dtype=float)
    if parameter.group == "regime":
        column = _regime_column(submodel.observed, parameter.arm)
        if parameter.versus is None:
            return column
        return np.asarray(column - _regime_column(submodel.observed, parameter.versus), dtype=float)
    if parameter.group in ("att", "atc"):
        # One column per non-reference arm, and this parameter's is the one carrying the
        # contrast it is named for.
        return submodel.contrast_column_for(parameter.arm)
    if parameter.versus is None:
        return submodel.column_for(parameter.arm)
    return np.asarray(
        submodel.column_for(parameter.arm) - submodel.column_for(parameter.versus), dtype=float
    )


def _regime_column(covariate: FloatArray, code: float) -> FloatArray:
    """Column ``code`` of a regime clever covariate, or ``1`` for the natural course.

    The natural course's functional is :math:`E[\bar Q(A, W)]`, whose representer is 1.
    """
    if code == NATURAL_COURSE_CODE:
        return np.ones(covariate.shape[0], dtype=float)
    return np.asarray(covariate[:, int(code)], dtype=float)


def _m_alpha(
    parameter: ArmParameter,
    submodel: Any,
    conditioning_indicator: FloatArray | None,
    conditioning_share: float | None,
    axis: _AxisInputs | None = None,
) -> FloatArray:
    r"""The target functional applied to the Riesz representer, ``m(O, alpha)``.

    Used by the doubly robust estimator of :math:`\nu^2`, which relies on the Riesz
    identity :math:`E[m(O, \alpha)] = E[\alpha_0 \alpha]` for every :math:`\alpha`.  Put
    :math:`\hat\alpha` in it and :math:`E[2 m(O, \hat\alpha) - \hat\alpha^2]` equals
    :math:`\nu_0^2 - E[(\hat\alpha - \alpha_0)^2]`, which is what makes the estimator
    first-order insensitive to the fitted mechanism.

    The identity holds only when ``m`` is the functional's own score, with no fitted
    nuisance in it.  An ATT averages the contrast over the units that received the
    conditioning arm ``c``, so its score weights the contrast by the observed
    :math:`1\{A = c\} / P(A = c)`.  That is the ATT of Example 2 in Online Appendix A of
    Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis (2026), with
    :math:`\ell(W_s) = D / P(D = 1)`.  Item (2) of their Theorem 5 writes this :math:`m`
    and the representer.  That theorem establishes the bias formula; the score and the
    limits are Lemma 3 and Theorem 4.  DoubleML's
    ``DoubleMLIRM._sensitivity_element_est`` writes the same score, expanded, as
    :math:`D / (p^2 (1 - \hat m))`.  A fitted :math:`\hat g_c(W) / P(A = c)` in that
    place has the right mean only at :math:`\hat g = g_0`.  Anywhere else the identity
    fails, the estimator loses its insensitivity to the mechanism, and it can exceed
    :math:`\nu_0^2`.

    ``conditioning_indicator`` and ``conditioning_share`` belong to the arm the estimand
    conditions on -- the contrast arm for an ATT and the reference for an ATC -- rather
    than to arm 1 and its complement.  With two arms and the default reference those are
    the same two numbers; naming the arm is what keeps them right when a binary fit
    declares the other one, and what gives each of ``K - 1`` contrasts its own
    population.  They are ``None`` for a mean or an unconditional contrast, which
    reweight nobody.
    """
    if parameter.group in ("regime", "msm", "effect_modification"):
        assert axis is not None
        return _axis_m_alpha(parameter, submodel, axis)
    # ``arms[a][:, c]`` is the covariate at arm ``a`` in the column targeting arm ``c``:
    # the mean submodel has one column per arm, so both indices are arm levels and
    # neither is a positional 0 or 1.  A policy submodel has the same layout, with the
    # policy in place of the arm: ``arms[s][:, c]`` is the covariate at the dose that
    # policy ``s`` assigns, in the column targeting policy ``c``.
    if parameter.group in ("mean", "mtp"):
        columns = submodel.arm_columns
        at = parameter.arm
        if parameter.versus is None:
            return np.asarray(submodel.arms[at][:, columns[at]], dtype=float)
        versus = parameter.versus
        first, second = submodel.arms[at], submodel.arms[versus]
        return np.asarray(
            first[:, columns[at]]
            - first[:, columns[versus]]
            - (second[:, columns[at]] - second[:, columns[versus]]),
            dtype=float,
        )

    # ATT / ATC: the functional carries the observed arm-membership weight, since it
    # averages the contrast over the conditioning arm's subpopulation rather than over
    # everyone. The column is read by the arm whose contrast it carries, not as a literal 0.
    assert parameter.versus is not None
    assert conditioning_indicator is not None and conditioning_share is not None
    column = submodel.contrast_columns[parameter.arm]
    difference = np.asarray(
        submodel.arms[parameter.arm][:, column] - submodel.arms[parameter.versus][:, column],
        dtype=float,
    )
    return np.asarray((conditioning_indicator / conditioning_share) * difference, dtype=float)


def _axis_m_alpha(parameter: ArmParameter, submodel: Any, axis: _AxisInputs) -> FloatArray:
    r"""``m(O, alpha)`` for a regime parameter or an MSM coefficient.

    Both functionals are :math:`E[\sum_a c(a, W) \bar Q(a, W)]` with a known weight
    ``c``, so :math:`m(O, \alpha) = \sum_a c(a, W) \alpha(a, W)`.  A regime ``r`` has
    :math:`c = g^\star_r(a \mid W)`, and a contrast the difference of two regimes.  An
    MSM coefficient ``j`` has :math:`c = e_j^\top M^{-1} h(a, V) \varphi(a, V)`.  The
    counterfactual blocks ``submodel.arms[a]`` hold the clever covariate at arm ``a``.
    """
    total = np.zeros(submodel.n, dtype=float)
    if parameter.group in ("msm", "effect_modification"):
        # A projection coefficient has c = e_j' M^{-1} c_a(V), the arm numerator with h = 1.
        assert axis.design is not None and axis.model_weights is not None
        b = axis.coefficient_rows(parameter)
        for index, level in enumerate(submodel.levels):
            weight = axis.model_weights[:, index] * (axis.design[:, index, :] @ b)
            total += weight * (submodel.arms[level] @ b)
        return total
    assert axis.regimes is not None
    if NATURAL_COURSE_CODE in (parameter.arm, parameter.versus):
        # A contrast of the rule with the natural course: m(O, f) = sum_a g*(a) f(a, W) -
        # f(A, W), and the representer at arm a is c_rule(a) - 1.
        rule = int(
            cast(float, parameter.versus if parameter.arm == NATURAL_COURSE_CODE else parameter.arm)
        )
        for index, level in enumerate(submodel.levels):
            total += axis.regimes[:, index, rule] * (submodel.arms[level][:, rule] - 1.0)
        total -= submodel.observed[:, rule] - 1.0
        # The flipped contrast negates both the functional and the representer, so m(O, alpha)
        # is the same, as for a contrast of two regimes.
        return total
    code = int(parameter.arm)
    versus = None if parameter.versus is None else int(parameter.versus)
    for index, level in enumerate(submodel.levels):
        block = submodel.arms[level]
        weight = axis.regimes[:, index, code]
        alpha = block[:, code]
        if versus is not None:
            weight = weight - axis.regimes[:, index, versus]
            alpha = alpha - block[:, versus]
        total += weight * alpha
    return total


def _gram_influence(
    parameter: ArmParameter,
    submodel: Any,
    axis: _AxisInputs,
    representer: FloatArray,
    nu2: float,
    weights: FloatArray,
) -> FloatArray:
    r"""The influence of the estimated Gram matrix on the doubly robust ``nu^2`` of an MSM.

    With :math:`b = M^{-1} e_j`, the estimate is :math:`\hat\nu^2 = b^\top \hat K b`,
    where :math:`\hat K = P_n[2 \sum_a u_a v_a^\top - H H^\top]`, :math:`u_a = h \varphi`
    at arm ``a`` and :math:`v_a` and :math:`H` are the clever covariate at arm ``a`` and
    at the observed arm.  The Gram matrix :math:`\hat M = P_n \sum_a h \varphi
    \varphi^\top` is estimated whenever :math:`h` or :math:`\varphi` reads ``V``.  Since
    :math:`db = -M^{-1} dM\, b`, the delta method adds

    .. math::

        -2 w \Big[\sum_a h(a, V)\, (z^\top \varphi_a)(\varphi_a^\top b) - \nu^2\Big],
        \qquad z = M^{-1} K b ,

    to the curve.  For a marginal MSM the bracket is zero on every row, because each row's
    Gram contribution equals :math:`M`.  ``tests/unit/test_omitted_variable_axes.py``
    compares the curve with its Gateaux derivative on a design that reads ``V``.
    """
    assert axis.design is not None and axis.model_weights is not None
    w = np.asarray(weights, dtype=float)
    mass = float(w.sum())
    b = axis.coefficient_rows(parameter)
    # K b = P_n[2 sum_a u_a alpha(a) - H alpha], with alpha(a) = v_a' b and H' b = alpha.
    # ``representer`` carries the row mask R, and R^2 = R, so H (H' b) = observed * alpha.
    kb = -np.einsum("i,ip,i->p", w, submodel.observed, representer) / mass
    for index, level in enumerate(submodel.levels):
        u = axis.design[:, index, :] * axis.model_weights[:, index][:, None]
        kb += 2.0 * np.einsum("i,ip,i->p", w, u, submodel.arms[level] @ b) / mass
    assert axis.gram_inverse is not None
    z = axis.gram_inverse @ kb
    if axis.basis is not None:
        # A conditional contrast's projection: each row's Gram contribution is
        # phi(V) phi(V)', which differs from M row by row, so the term is nonzero.
        return np.asarray(-2.0 * w * ((axis.basis @ z) * (axis.basis @ b) - nu2), dtype=float)
    bracket = np.zeros(submodel.n, dtype=float)
    for index in range(len(submodel.levels)):
        phi = axis.design[:, index, :]
        bracket += axis.model_weights[:, index] * (phi @ z) * (phi @ b)
    return np.asarray(-2.0 * w * (bracket - nu2), dtype=float)


def _conditioning_share_influence(
    nu2: float, indicator: FloatArray, share: float, weights: FloatArray
) -> FloatArray:
    r"""The influence of the estimated conditioning share on the doubly robust ``nu^2``.

    For the ATT and the ATC, the representer and :math:`m(O, \alpha)` both divide by the
    share :math:`p = P_w(A = c)` of the arm :math:`c` that the parameter conditions on.  So
    the estimate is :math:`\hat F / \hat p^2`, where :math:`\hat F` is the weighted mean of
    :math:`\hat p^2 (2 m(O, \hat\alpha) - \hat\alpha^2)`.  At a fixed :math:`p`, the Riesz
    identity makes :math:`\hat F` insensitive at first order to the fitted mechanism, so its
    curve is the score of Lemma 3 of Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis
    (2026).  The weighted share :math:`\hat p` has the curve :math:`w (1\{A = c\} - p)`, and
    the derivative of :math:`F / p^2` in :math:`p` is :math:`-2 \nu^2 / p`.  The delta method
    therefore adds

    .. math::

        -2 \nu^2 w (1\{A = c\} - p) / p

    to the curve.  With ``K`` arms each contrast has its own :math:`c` and :math:`p`.  Under
    clustering the term enters the cluster sum of
    :func:`~cleverly.inference.cluster.influence_variance` like every other row term.

    The paper gives a term of this kind for the estimate only, in Online Appendix A,
    "Statistical Inference", Equation (15), and the estimate's own curve here carries it.
    It gives none for :math:`\nu^2`, so this is the package's derivation.  The R package
    ``dml.sensemakr`` carries the same term since commit ``d5293ecb``, and DoubleML's
    ``DoubleMLIRM._sensitivity_element_est`` omits it.  The weighted rows of the term sum
    to zero, so no check of a mean or of a point can see it.
    ``tests/unit/test_omitted_variable_standard_error.py`` compares the curve with its
    Gateaux derivative row by row.
    """
    return np.asarray(-2.0 * nu2 * (indicator - share) / share * weights, dtype=float)


_P = ParamSpec("_P")

#: The constructor arguments whose values the bound stores under a private field name.
_STORED_LIMITS: tuple[str, ...] = ("ci_lower", "ci_upper", "robustness_value_ci")


def _accepts_stored_limit_names(init: Callable[_P, None]) -> Callable[_P, None]:
    """Let the constructor take the private field names, so that ``replace()`` works.

    ``dataclasses.replace()`` and ``copy.replace()`` pass every field under its stored
    name, and :class:`SensitivityBounds` stores its three limits as ``_ci_lower``,
    ``_ci_upper`` and ``_robustness_value_ci`` so that the public names can refuse.  The
    wrapper renames those keywords to the public arguments, and a public argument passed
    beside its stored name wins, as in ``replace(bound, ci_lower=x)``.  ``functools.wraps``
    keeps the public signature for :func:`inspect.signature`, and the wrapped constructor
    raises its own ``TypeError`` on an unknown or a missing argument.
    """

    @functools.wraps(init)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> None:
        for name in _STORED_LIMITS:
            if f"_{name}" in kwargs:
                stored = kwargs.pop(f"_{name}")
                kwargs.setdefault(name, stored)
        init(*args, **kwargs)

    return wrapper


@dataclass(frozen=True, init=False, repr=False)
class SensitivityBounds:
    """Bias-adjusted bounds under an assumed confounder strength.

    Parameters
    ----------
    estimand : str
        Alias of the estimand these bounds describe.
    psi : float
        The unadjusted point estimate.
    cf_y : float
        Share of the residual outcome variation the assumed confounder explains.
    cf_d : float
        Share of the Riesz representer's second moment that only the assumed confounder
        adds. For the ATE it is the gain in precision of the treatment model.
    rho : float
        How adversarially the two are aligned. ``1.0`` is the worst case.
    confounding_strength : float
        The product those three imply, ``|rho| sqrt(cf_y cf_d / (1 - cf_d))``.
    max_bias : float
        The bias scale ``sqrt(sigma^2 nu^2)``. :attr:`bias` multiplies it by
        ``confounding_strength``, which can exceed 1. The name follows DoubleML.
    lower : float
        Bias-adjusted lower bound on the estimate.
    upper : float
        Bias-adjusted upper bound on the estimate.
    ci_lower : float
        Lower one-sided confidence limit of the adjusted bound. It refuses at a
        non-inferential status, where :attr:`plugin_interval_lower` keeps the diagnostic.
        It refuses under the plug-in estimator of ``nu^2`` for a mechanism that is neither
        declared known nor a qualifying ``LogisticRegression`` (docs/roadmap.md F26), and
        when the second-order correction of the plug-in ``nu^2`` does not hold
        (``truncation_active``, ``correction_unstable``, ``corrected_nonpositive``).
    ci_upper : float
        Upper one-sided confidence limit of the adjusted bound. It follows ``ci_lower``.
        Either limit of a probability can lie outside ``[0, 1]``, as the bound itself can.
    level : float
        Coverage level of those limits.
    robustness_value : float or None
        Equal confounding strength that moves the point estimate to the null. ``None``
        means no strength below one reaches it.
    robustness_value_ci : float or None
        The same strength for the confidence limit. It refuses with ``ci_lower``;
        :attr:`robustness_value_plugin_interval` keeps the diagnostic. ``None`` means
        the available limit does not reach the null at any equal strength below one.
    null_hypothesis : float
        The value the robustness values are measured against.
    inference : str, default="influence_curve"
        The inference status of the estimate the bound adjusts. One of
        :data:`~cleverly.inference.influence.InferenceStatus`, which the
        :doc:`inference reference </technical-reference/inference>` lists.
    nu2_estimator : str, default="doubly_robust"
        The resolved estimator of ``nu^2`` that built the bound.
    limit_refusal : MechanismRefusal or None, default=None
        Why the six limit accessors refuse under ``"plugin"``, or ``None`` when the fit's
        treatment mechanism is declared known or is a qualifying ``LogisticRegression``.
    plugin_mechanism : str or None, default=None
        ``"known"`` or ``"logistic"`` when a plug-in bound has limits, else ``None``.
    nu2_correction : float or None, default=None
        The second-order bias ``B`` that the plug-in ``nu^2`` subtracts. ``None`` under
        the doubly robust estimator and wherever the plug-in ``nu^2`` is uncorrected.
    features : tuple of str, default=()
        The X82 part G configurations the bound reads (:func:`bound_features`).  Empty
        for the shipped bound.
    limit_reading : Resolution or None, default=None
        What the registry licenses for the confidence limits of this bound, at ``level``.
        ``None`` means "not assessed", because the limits refuse.
    rva_reading : Resolution or None, default=None
        What the registry licenses for ``robustness_value_ci``, read at that value's own
        strength (:func:`robustness_value` reads the same). ``None`` where
        ``limit_reading`` is.
    assumption : str or None, default=None
        The assumption a ``DRTMLE`` or ``CTMLE`` point bound adds under
        ``assume_consistent_mechanism=True``, as the summary prints it.  ``None`` otherwise.
    mechanism_learner : str or None, default=None
        The fingerprint of the learner declared with ``mechanism_learner=``.  ``None`` when
        none was declared.
    max_bias_upper : float or None, default=None
        On a bound of the value of the optimal rule (X11 (f3), (n2)), the bias scale
        ``sqrt(sigma^2 nu^2_sup)`` of the side ``sup_side``, with ``nu^2_sup`` the largest
        second moment over regimes in the parameter's setting (``E[max_a 1/g(a | W)]`` for the
        plain value).  That side is ``psi`` moved by ``confounding_strength * max_bias_upper``,
        and the other side reads ``max_bias``, the learned-rule scale.  The strengths are read
        as limits that hold for every regime measurable in ``W``, stochastic included, except
        for a contrast with the natural course, where they hold for every deterministic rule
        and the fold rules' average regime.  ``None`` on every other bound, whose two sides
        read ``max_bias``.
    sup_side : float, default=1.0
        The side ``max_bias_upper`` bounds: ``1`` for the upper side, and ``-1`` for the lower
        side of the reversed contrast, comparator minus rule.
    nu2_upper_estimator : str, default="plugin"
        How the sup scale was estimated (:attr:`SensitivityElements.nu2_upper_estimator`).
    natural_course : bool, default=False
        Whether the bound is of a contrast of the optimal rule with the natural course, whose
        strengths hold over deterministic rules and the fold rules' average regime only.
    limit_scale : str or None, default=None
        What the one-sided limits read in place of the point scale
        (:attr:`SensitivityElements.limit_scale`): the fold-norm scale of a cross-fitted
        learned-rule bound, and the exact or majorant upper scale of the value of the optimal
        rule.  ``None`` where the limits read the point scale.
    limit_clamped : tuple of bool, default=(False, False)
        Whether the lower limit, and whether the upper limit, was moved to its end of the
        point bound, because the limit read from ``limit_scale`` fell inside the point bound.
    rule_conditions : tuple of str, default=()
        The conditions the estimate carries on a learned rule that gives nearly every row the
        same treatment. The bounds and limits read that estimate, so the summary prints them.
    cautions : tuple of Caution
        What may make the reported intervals misleading.
    assumptions : tuple of str
        What the reported intervals assume.
    """

    estimand: str
    psi: float
    cf_y: float
    cf_d: float
    rho: float
    confounding_strength: float
    max_bias: float
    lower: float
    upper: float
    #: ``None`` when no derivation in a source this package cites gives the limits, so two
    #: identical plug-in bounds, and a pickle round trip of one, compare equal.  A NaN here
    #: compared unequal to itself.
    _ci_lower: float | None
    _ci_upper: float | None
    level: float
    robustness_value: float | None
    _robustness_value_ci: float | None
    null_hypothesis: float
    inference: InferenceStatus = "influence_curve"
    nu2_estimator: str = "doubly_robust"
    limit_refusal: MechanismRefusal | None = None
    plugin_mechanism: str | None = None
    nu2_correction: float | None = None
    features: tuple[str, ...] = ()
    limit_reading: Resolution | None = None
    assumption: str | None = None
    mechanism_learner: str | None = None
    max_bias_upper: float | None = None
    limit_scale: str | None = None
    limit_clamped: tuple[bool, bool] = (False, False)
    sup_side: float = 1.0
    nu2_upper_estimator: str = "plugin"
    natural_course: bool = False
    rva_reading: Resolution | None = None
    rule_conditions: tuple[str, ...] = ()
    cautions: tuple[ca.Caution, ...] = field(default=(), kw_only=True, compare=False, repr=False)
    assumptions: tuple[str, ...] = field(default=(), kw_only=True, compare=False, repr=False)

    @_accepts_stored_limit_names
    def __init__(
        self,
        estimand: str,
        psi: float,
        cf_y: float,
        cf_d: float,
        rho: float,
        confounding_strength: float,
        max_bias: float,
        lower: float,
        upper: float,
        ci_lower: float | None,
        ci_upper: float | None,
        level: float,
        robustness_value: float | None,
        robustness_value_ci: float | None,
        null_hypothesis: float,
        inference: InferenceStatus = "influence_curve",
        nu2_estimator: str = "doubly_robust",
        limit_refusal: MechanismRefusal | None = None,
        plugin_mechanism: str | None = None,
        nu2_correction: float | None = None,
        features: tuple[str, ...] = (),
        limit_reading: Resolution | None = None,
        assumption: str | None = None,
        mechanism_learner: str | None = None,
        max_bias_upper: float | None = None,
        limit_scale: str | None = None,
        limit_clamped: tuple[bool, bool] = (False, False),
        sup_side: float = 1.0,
        nu2_upper_estimator: str = "plugin",
        natural_course: bool = False,
        rva_reading: Resolution | None = None,
        rule_conditions: tuple[str, ...] = (),
        cautions: tuple[ca.Caution, ...] = (),
        assumptions: tuple[str, ...] = (),
    ) -> None:
        # Preserve the public constructor while guarding its inferential values.
        for name, value in (
            ("cautions", cautions),
            ("assumptions", assumptions),
            ("estimand", estimand),
            ("psi", psi),
            ("cf_y", cf_y),
            ("cf_d", cf_d),
            ("rho", rho),
            ("confounding_strength", confounding_strength),
            ("max_bias", max_bias),
            ("lower", lower),
            ("upper", upper),
            ("_ci_lower", ci_lower),
            ("_ci_upper", ci_upper),
            ("level", level),
            ("robustness_value", robustness_value),
            ("_robustness_value_ci", robustness_value_ci),
            ("null_hypothesis", null_hypothesis),
            ("inference", inference),
            ("nu2_estimator", nu2_estimator),
            ("limit_refusal", limit_refusal),
            ("plugin_mechanism", plugin_mechanism),
            ("nu2_correction", nu2_correction),
            ("features", tuple(features)),
            ("limit_reading", limit_reading),
            ("assumption", assumption),
            ("mechanism_learner", mechanism_learner),
            ("max_bias_upper", max_bias_upper),
            ("limit_scale", limit_scale),
            ("limit_clamped", (bool(limit_clamped[0]), bool(limit_clamped[1]))),
            ("sup_side", sup_side),
            ("nu2_upper_estimator", nu2_upper_estimator),
            ("natural_course", natural_course),
            ("rva_reading", rva_reading),
            ("rule_conditions", tuple(rule_conditions)),
        ):
            object.__setattr__(self, name, value)

    @property
    def limit_descriptive(self) -> bool:
        """Whether the one-sided limits print without coverage evidence.

        Returns
        -------
        bool
            ``True`` when :attr:`limit_reading` holds a resolution the registry does not
            license. ``False`` when it is ``None``, which means "not assessed" and not
            "licensed".
        """
        return self.limit_reading is not None and not self.limit_reading.licensed

    @property
    def rva_descriptive(self) -> bool:
        """Whether the confidence-limit robustness value prints without coverage evidence.

        Returns
        -------
        bool
            ``True`` when :attr:`rva_reading` holds a resolution the registry does not
            license. It reads the limits at the value's own strength, which can differ from
            the strength of the bound's limits.
        """
        return self.rva_reading is not None and not self.rva_reading.licensed

    @property
    def _limits_derived(self) -> bool:
        """Whether a derivation gives the standard error of these limits."""
        return self.limit_refusal is None and self.max_bias > 0.0

    def _limit_reason(self) -> str | None:
        """The estimator or zero-bias reason for withholding limit inference."""
        if self.limit_refusal is not None:
            return self.limit_refusal.text
        if self.max_bias == 0.0:
            return _ZERO_BIAS_LIMITS_REFUSAL + "."
        return None

    def _limit_refusal(self, operation: str, *, diagnostic: bool = False) -> None:
        """Refuse a limit accessor, in the one order every accessor uses.

        The inference status comes first, because it is a property of the estimate the
        bound adjusts.  A diagnostic accessor skips it, since it exists to report the
        spread at a non-inferential status.  The estimator of ``nu^2`` comes second, and no
        name escapes it, because a limit without a derived standard error is not a
        diagnostic of anything.
        """
        if not diagnostic:
            refuse_inference(self.inference, operation=operation)
        reason = self._limit_reason()
        if reason is not None:
            if self.limit_refusal is not None:
                record_refusal_site(
                    "omitted_variable.limit_estimator",
                    self.limit_refusal.reason,
                    self.limit_refusal.roadmap,
                )
                raise CapabilityError(
                    f"{operation} is not defined under {reason}",
                    reason=self.limit_refusal.reason,
                    alternative=self.limit_refusal.alternative,
                    roadmap=self.limit_refusal.roadmap,
                )
            record_refusal_site("omitted_variable.limit_reason", RefusalReason.INFERENCE_GAP, None)
            raise CapabilityError(
                f"{operation} is not defined under {reason}",
                reason=RefusalReason.INFERENCE_GAP,
                alternative="Read the point bounds and the robustness value, which stay available.",
            )

    def _guarded(self, name: str, stored: float | None, *, diagnostic: bool = False) -> float:
        """One stored limit, after :meth:`_limit_refusal` has let it through."""
        operation = f"SensitivityBounds.{name}"
        self._limit_refusal(operation, diagnostic=diagnostic)
        if stored is None:  # pragma: no cover - a derived bound always stores its limits
            raise CapabilityError(
                f"{operation} was not stored on this bound",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        return stored

    @property
    def ci_lower(self) -> float:
        """Lower confidence limit, when this bound supplies inference."""
        return self._guarded("ci_lower", self._ci_lower)

    @property
    def ci_upper(self) -> float:
        """Upper confidence limit, when this bound supplies inference."""
        return self._guarded("ci_upper", self._ci_upper)

    @property
    def robustness_value_ci(self) -> float | None:
        """Robustness value for a confidence limit, when inference is supplied."""
        self._limit_refusal("SensitivityBounds.robustness_value_ci")
        return self._robustness_value_ci

    @property
    def plugin_interval_lower(self) -> float:
        """Lower plug-in limit, a diagnostic at a non-inferential status."""
        return self._guarded("plugin_interval_lower", self._ci_lower, diagnostic=True)

    @property
    def plugin_interval_upper(self) -> float:
        """Upper plug-in limit, a diagnostic at a non-inferential status."""
        return self._guarded("plugin_interval_upper", self._ci_upper, diagnostic=True)

    @property
    def robustness_value_plugin_interval(self) -> float | None:
        """Robustness value from the plug-in limit, a diagnostic when inference is absent."""
        self._limit_refusal("SensitivityBounds.robustness_value_plugin_interval", diagnostic=True)
        return self._robustness_value_ci

    @property
    def bias(self) -> float:
        """Magnitude of the bias the assumed confounder could produce.

        On a bound of the value of the optimal rule, the larger bias of its side ``sup_side``.
        """
        scale = self.max_bias if self.max_bias_upper is None else self.max_bias_upper
        return self.confounding_strength * scale

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation.

        At a non-inferential :attr:`inference` the mapping carries ``inference``, and
        the three quantities read off the influence curve take the names
        :func:`~cleverly.inference.influence.spread_name` gives them:
        ``plugin_interval_lower``, ``plugin_interval_upper`` and
        ``robustness_value_plugin_interval``.  When the plug-in estimator has no curve for the
        fit's mechanism, the mapping carries ``nu2_estimator`` and ``limit_refusal`` and omits
        those three keys under every name.  Under ``"plugin"`` it always carries
        ``nu2_correction``, which is ``None`` where the plug-in ``nu^2`` is uncorrected.  With
        limits, it carries ``limit_scale`` where the limits read a scale other than the point
        scale, and ``limit_clamped`` as ``[lower, upper]`` where the clamp at the point end
        moved either limit.

        Returns
        -------
        dict
            A JSON-compatible mapping of every reported field.
        """
        status = self.inference
        row: dict[str, Any] = {"estimand": self.estimand}
        if is_labelled(status):
            row["inference"] = display_status(status)
        if self.nu2_estimator != "doubly_robust":
            row["nu2_estimator"] = self.nu2_estimator
            row["nu2_correction"] = self.nu2_correction
        reason = self._limit_reason()
        if reason is not None:
            row["limit_refusal"] = reason
        row |= {
            "psi": self.psi,
            "cf_y": self.cf_y,
            "cf_d": self.cf_d,
            "rho": self.rho,
            "max_bias": self.max_bias,
            **({} if self.max_bias_upper is None else {"max_bias_upper": self.max_bias_upper}),
            **({} if self.sup_side > 0.0 else {"sup_side": self.sup_side}),
            "bias": self.bias,
            "lower": self.lower,
            "upper": self.upper,
        }
        if self._limits_derived:
            row |= {
                spread_name("ci_lower", status): self.plugin_interval_lower,
                spread_name("ci_upper", status): self.plugin_interval_upper,
            }
        row["robustness_value"] = self.robustness_value
        if self._limits_derived:
            row[spread_name("robustness_value_ci", status)] = self.robustness_value_plugin_interval
            if self.limit_scale is not None:
                row["limit_scale"] = self.limit_scale
            if any(self.limit_clamped):
                row["limit_clamped"] = list(self.limit_clamped)
        if self.features:
            row["features"] = "+".join(self.features)
        if self.assumption is not None:
            row["assumption"] = self.assumption
        if self.mechanism_learner is not None:
            row["mechanism_learner"] = self.mechanism_learner
        if self.limit_reading is not None and self._limits_derived:
            row |= {
                "limit_rung": self.limit_reading.rung,
                "limit_licensed": self.limit_reading.licensed,
                "limit_sentence": self.limit_reading.sentence,
            }
        if self.rva_reading is not None and self._limits_derived:
            row |= {
                "rva_limit_licensed": self.rva_reading.licensed,
                "rva_limit_sentence": self.rva_reading.sentence,
            }
        row.update(ca.export(self))
        return row

    def summary(self, *, detail: Detail = "short") -> Summary:
        """Return the printed summary.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"full"`` adds the formal assumptions, the settings and the definitions.

        Returns
        -------
        Summary
            A ``str`` that prints the question, the numbers and how to read them, and
            keeps its header, tables and notes as data.
        """
        from ._summaries import bounds_summary

        return bounds_summary(self, detail)

    def __repr__(self) -> str:
        from ._summaries import bounds_repr

        return bounds_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


def _confounding_strength(cf_y: float, cf_d: float, rho: float) -> float:
    """``|rho| sqrt(cf_y cf_d / (1 - cf_d))``, the multiplier on the bias scale.

    ``cf_y`` is the share ``eta^2`` of residual outcome variation, so it lies in ``[0, 1]``
    and the bound is finite at ``cf_y = 1`` (Theorem 2 of Chernozhukov et al., 2026).
    ``cf_d = 1`` divides by zero, so ``cf_d`` lies in ``[0, 1)``.
    """
    for name, value in (("cf_y", cf_y), ("cf_d", cf_d), ("rho", rho)):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a number; got the boolean {value!r}")
    if not 0.0 <= cf_y <= 1.0:
        raise ValueError(f"cf_y must lie in [0, 1]; got {cf_y}")
    if not 0.0 <= cf_d < 1.0:
        raise ValueError(f"cf_d must lie in [0, 1); got {cf_d}. At cf_d = 1 the bound is unbounded")
    if not 0.0 <= abs(rho) <= 1.0:
        raise ValueError(f"|rho| must lie in [0, 1]; got {rho}")
    return float(abs(rho) * np.sqrt(cf_y * cf_d / (1.0 - cf_d)))


def _one_sided_quantile(level: float) -> float:
    """Validate the one-sided coverage level and return its normal quantile.

    The limits themselves read the estimate's own interval rule through
    :func:`~cleverly.inference.interval_reference`; this checks the level up front.
    """
    if not 0.5 < level < 1.0:
        raise ValueError(
            f"level must lie in (0.5, 1); got {level}. At 0.5 a one-sided limit is the bound itself"
        )
    return one_sided_quantile(level)


def _benchmark_strengths(
    result: TMLEResult,
    estimand: str,
    benchmark: BenchmarkResult,
    cf_y: float | None,
    cf_d: float | None,
) -> tuple[float, float]:
    """The ``(cf_y, cf_d)`` a benchmark of this fit and estimand assigns to the bound.

    The gains enter unchanged.  Remark 8 of Appendix E.5 of Chernozhukov et al.
    (arXiv:2112.13398v6) states that, with ``k_Y = k_D = 1``, the gain metrics serve as
    proxies for the sensitivity parameters themselves.  ``share = gain / (1 + gain)`` would
    be a different, narrower calibration that no cited source gives.
    """
    if not isinstance(benchmark, BenchmarkResult):
        raise TypeError(f"benchmark must be a BenchmarkResult; got {type(benchmark).__name__}")
    supplied = [name for name, value in (("cf_y", cf_y), ("cf_d", cf_d)) if value is not None]
    if supplied:
        raise ValueError(
            f"benchmark= sets cf_y and cf_d, so {' and '.join(supplied)} cannot also be passed"
        )
    if benchmark.estimand != estimand:
        raise ValueError(
            f"the benchmark is of {benchmark.estimand!r}, and this bound is of {estimand!r}. "
            f"Pass estimand={benchmark.estimand!r}, or benchmark {estimand!r}"
        )
    if benchmark.psi_long != result[estimand].psi:
        raise ValueError(
            f"the benchmark was computed on another fit: its full-fit estimate is "
            f"{benchmark.psi_long!r}, and this fit reports {result[estimand].psi!r}"
        )
    if benchmark.cf_d >= 1.0:
        raise ValueError(
            f"a confounder as strong as {list(benchmark.covariates)} has a cf_d gain of "
            f"{benchmark.gain_d:.4g}. The bound is unbounded at cf_d = 1, so this benchmark "
            "calibrates no finite bound"
        )
    return benchmark.cf_y, benchmark.cf_d


def omitted_variable_bounds(
    result: TMLEResult,
    estimand: str = "ate",
    *,
    cf_y: float | None = None,
    cf_d: float | None = None,
    rho: float = 1.0,
    level: float = 0.95,
    null_hypothesis: float = 0.0,
    nu2_estimator: str = "auto",
    benchmark: BenchmarkResult | None = None,
    assume_consistent_mechanism: bool = False,
    mechanism_learner: Any = None,
) -> SensitivityBounds:
    """Bias-adjusted bounds and robustness values for one estimand.

    Defaults follow the convention of assuming a confounder with ``cf_y = cf_d = 0.03``,
    with worst-case alignment (``rho = 1``).  Prefer
    reading :attr:`SensitivityBounds.robustness_value`, which needs no assumption at
    all.  ``benchmark=`` takes the strengths from a :func:`benchmark` of this fit
    instead.  Its gain statistics are the published proxies for the two shares
    (Chernozhukov et al., arXiv:2112.13398v6, Appendix E.5, Remark 8), so they enter the
    bound unchanged.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.
    estimand : str
        Alias to bound.
    cf_y : float or None
        Assumed share of residual outcome variation the confounder explains, in
        ``[0, 1]``.  ``None`` means 0.03, or the benchmark's ``cf_y`` with ``benchmark=``.
    cf_d : float or None
        Assumed share of the Riesz representer's second moment that only the confounder
        adds, in ``[0, 1)``. For the ATE it is the gain in precision of the treatment
        model.  ``None`` means 0.03, or the benchmark's ``cf_d`` with ``benchmark=``.
    rho : float
        How adversarially the two are aligned. ``1.0`` is the worst case.  A benchmark
        does not set it.  Pass ``rho=benchmark.rho`` to use the benchmark's alignment.
    level : float
        Coverage of each one-sided limit, in ``(0.5, 1)``. The registered studies measured the
        limits at some levels only, and ``limit_reading`` marks them descriptive at another.
    null_hypothesis : float
        Value the robustness values are measured against.
    nu2_estimator : {"auto", "doubly_robust", "plugin"}
        Which estimator of the Riesz second moment to use.
    benchmark : BenchmarkResult or None
        A benchmark of this fit and this estimand.  Its ``cf_y`` and ``cf_d`` become the
        assumed strengths, so ``cf_y=`` and ``cf_d=`` must be omitted.  The limits and
        ``limit_reading`` take the two numbers as fixed.  They leave out the sampling error of
        the benchmark, so they do not state coverage for a confounder as strong as the
        covariate is in the population.
    assume_consistent_mechanism : bool
        ``True`` lifts the refusal of a ``DRTMLE`` fit and of a selecting ``CTMLE`` fit, and
        reports a point bound that assumes a consistent treatment mechanism.  The representer
        reads the DR-TMLE primary mechanism, or one refit of the C-TMLE treatment learner on
        every mechanism covariate.  The bound has no confidence limits.  ``False`` keeps the
        refusal.  Any other fit raises ``ValueError`` when it is ``True``.
    mechanism_learner : learner or None
        With ``assume_consistent_mechanism=True`` on a selecting ``CTMLE`` fit, the learner
        refitted on every mechanism covariate in place of the fit's treatment learner.  A
        per-arm outcome-adaptive fit needs it, because its treatment learner reads one
        column.  ``None`` keeps the default refit.  On any other call it raises
        ``ValueError``.

    Returns
    -------
    SensitivityBounds
        Adjusted bounds, their confidence limits, and the robustness values. The limits follow
        the interval rule of the estimate. A bound of a binary mean can lie outside ``[0, 1]``,
        and so can its limit, which reads the mean and the bias term each on its own scale. Under
        ``nu2_estimator="plugin"`` the bounds, ``max_bias`` and the point robustness value
        are reported, and the one-sided limits and the confidence-limit robustness value
        refuse when read, unless the mechanism is declared known or is a qualifying
        ``LogisticRegression`` (docs/roadmap.md F26). A zero bias scale also leaves the point
        bounds available but refuses the limits, whose square-root derivative is undefined.
        An unreachable robustness threshold is ``None``. ``limit_reading`` says whether a
        registered study covers the limits of this kind of fit, and marks them descriptive where
        none does. ``features`` names what the fit adds to the bound of a point treatment, such
        as a response mechanism, a missing treatment, an intermediate variable, a stratum
        parameter, or fold evaluation with baseline strata (X28). On a median fit each bound
        is the median of the draws' bounds and ``max_bias`` the median of their bias scales.

    Raises
    ------
    ValueError
        If ``nu2_estimator`` is not one of :data:`NU2_ESTIMATORS`, if ``cf_y`` lies
        outside ``[0, 1]`` or ``cf_d`` outside ``[0, 1)``, if ``|rho|`` exceeds one, if
        ``cf_y``, ``cf_d`` or ``rho`` is a boolean, or if ``level`` lies outside
        ``(0.5, 1)``.  With ``benchmark=``, also if ``cf_y=`` or
        ``cf_d=`` is passed, or if the benchmark is of another estimand or another fit.
    CapabilityError
        On every refusal :func:`sensitivity_elements` raises: a fit the rule table
        refuses, an estimand the bound does not cover, or a doubly robust estimate of
        ``nu^2`` that is not positive.

    Notes
    -----
    Each fold-evaluated draw takes the variance of the estimate curve plus the signed
    bias curve, using the estimate's fold masses for clusters. At zero bias, available
    limits match the estimate's two-sided interval at ``level = 1 - alpha / 2``.
    A single draw, including a learned rule's mean over splits, uses that combined curve
    for its interval reference. For a median, the variance combines the draw variances
    and squared displacements from the median bound. The reference keeps the estimate's
    original central curve and design degrees of freedom as strength changes.

    Under a declared stopping rule a fold-evaluated median widens its interval by the
    central score. The central draw can change with strength, so this margin cannot
    protect the bound across draws. Only point bounds and point robustness are available
    at every strength, including zero.

    A fit made with ``treatment_adjustment=`` (``treatment_covariates=`` in
    :meth:`cleverly.TMLE.fit`) lets the treatment mechanism read a subset of the adjustment
    set. The Riesz representer of the bound uses that fitted mechanism. So the bound reads the
    statistical-model restriction that the fit's summary prints, and it is claimed only under
    that restriction. Collaborative fits stay refused. If a later release admits a collaborative
    fit that selects nothing, the same statement covers it.
    """
    refuse_augmented_trial(result, "omitted_variable_bounds", "bound")
    refuse_continuous_survival(result, "omitted_variable_bounds")
    _one_sided_quantile(level)
    if benchmark is not None:
        cf_y, cf_d = _benchmark_strengths(result, estimand, benchmark, cf_y, cf_d)
    cf_y = 0.03 if cf_y is None else cf_y
    cf_d = 0.03 if cf_d is None else cf_d
    draws = _bound_draws(
        result,
        estimand,
        nu2_estimator,
        consistent=assume_consistent_mechanism,
        mechanism_learner=mechanism_learner,
    )
    estimate = result[estimand]._as_input()
    elements = _combined_elements(draws, estimate)
    strength = _confounding_strength(cf_y, cf_d, rho)
    psis = np.array([draw.psi for draw in draws])
    scales = np.array([_side_scale(draw.elements, -1.0) for draw in draws])

    # Each draw's bound, then the median over draws. One draw is the shipped bound. The
    # bound of the value of the optimal rule reads a larger scale on its sup side.
    lower, _ = _median_rule(psis - strength * scales, np.zeros(len(draws)))
    upper_scales = np.array([_side_scale(draw.elements, 1.0) for draw in draws])
    upper, _ = _median_rule(psis + strength * upper_scales, np.zeros(len(draws)))

    # One-sided limits on each end, Theorem 4 in Section 4 of Chernozhukov et al. (2026).
    # The curve adds the uncertainty of the bias term to that of the estimate. The plug-in
    # has no curve, so its bound stores no limit and its accessors refuse. Several draws
    # combine each draw's limit by the median rule of the estimate.
    ci_lower: float | None = None
    ci_upper: float | None = None
    clamped = (False, False)
    if _has_limits(elements):
        ci_lower, clamped_lower = _clamped_limit(draws, result, strength, -1.0, estimate, level)
        ci_upper, clamped_upper = _clamped_limit(draws, result, strength, 1.0, estimate, level)
        clamped = (clamped_lower, clamped_upper)

    rv, rva = _robustness_values(
        result, draws, float(estimate.psi), rho, level, null_hypothesis, estimate
    )
    # A bound whose limits refuse has nothing for the registry to license.
    reading = rva_reading = None
    if ci_lower is not None:
        reading = _limit_reading(
            result, estimand, elements.features, elements.nu2_estimator, strength, level
        )
        rva_reading = _limit_reading(
            result,
            estimand,
            elements.features,
            elements.nu2_estimator,
            _rva_strength(rva, rho),
            level,
        )
    return SensitivityBounds(
        cautions=estimate.cautions,
        assumptions=estimate.assumptions,
        estimand=estimand,
        psi=estimate.psi,
        cf_y=cf_y,
        cf_d=cf_d,
        rho=rho,
        confounding_strength=strength,
        max_bias=elements.max_bias,
        max_bias_upper=elements.max_bias_upper,
        limit_scale=elements.limit_scale if ci_lower is not None else None,
        limit_clamped=clamped,
        sup_side=elements.sup_side,
        nu2_upper_estimator=elements.nu2_upper_estimator,
        natural_course=elements.natural_course,
        lower=lower,
        upper=upper,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        level=level,
        robustness_value=rv,
        robustness_value_ci=rva,
        null_hypothesis=null_hypothesis,
        inference=estimate.inference,
        nu2_estimator=elements.nu2_estimator,
        limit_refusal=elements.limit_refusal,
        plugin_mechanism=elements.plugin_mechanism,
        nu2_correction=elements.nu2_correction,
        features=elements.features,
        limit_reading=reading,
        rva_reading=rva_reading,
        rule_conditions=rule_conditions(estimate.support.reason),
        assumption=(
            _consistent_mechanism_assumption(result, mechanism_learner)
            if assume_consistent_mechanism
            else None
        ),
        mechanism_learner=_mechanism_fingerprint(result, mechanism_learner),
    )


def _bound_std_error(
    psi_estimate: FloatArray,
    psi_bias: FloatArray,
    result: TMLEResult,
    draw: _Draw,
    centring: FloatArray | None,
    added: float = 0.0,
) -> float:
    """Apply the draw's variance rule to the estimate curve plus the signed bias curve.

    ``added`` is the covariance between folds of a learned rule
    (:attr:`~cleverly.inference.fold_covariance.FoldTransfer.added`), which belongs to every
    standard error that holds the estimate and not to the bias curve's own.

    Both curves represent full-sample means. For each partition undo the fold
    scaling on the combined curve and sum second moments by fold, including
    for independent rows. Clusters keep the target's denominator shares within each
    fold at every strength. A learned rule's mean over splits has no single
    partition, so it uses the uncentred squares of the mean curve.
    A known regime takes the same rule as its standalone estimate. Stacked and in-sample
    reports retain the headline centring mass and the fit's variance operator, including replicates.
    """
    combined = np.asarray(psi_estimate, dtype=float) + np.asarray(psi_bias, dtype=float)
    if draw.covariance_rule == "fold_evaluated":
        n = combined.size
        cluster = result.data.cluster
        if _split_mean_fit(result):
            return float(np.sqrt(np.sum(combined**2) / n**2 + added))
        fold_curve = np.empty(n)
        for test in draw.tests:
            fold_curve[test] = combined[test] * len(draw.tests) * test.size / n
        variance = cross_validated_variance(fold_curve, draw.tests, cluster, centring=draw.mass)
        return float(np.sqrt(variance + added))
    variance = variance_operator(result.data).variance(combined, centring=centring)
    return float(np.sqrt(variance + added))


def _limit_scale(elements: SensitivityElements, side: float) -> tuple[float, FloatArray | None]:
    r"""The bias scale one limit reads, and its curve, or ``None`` when it has none.

    The limits of a cross-fitted learned-rule bound read the fold-norm scale, and the limit
    of side ``sup_side`` of the value of the optimal rule its exact or majorant scale
    (X11 (n2)); every other limit reads the point scale.  The scale returned is the estimate
    stored in the elements, paired with its own curve, so a reader who rebuilds a limit from
    ``max_bias_limit`` or ``max_bias_upper_limit`` gets the number :func:`_limit` starts from.
    """
    if elements.max_bias_upper is not None and side * elements.sup_side > 0.0:
        if elements.max_bias_upper_limit is None:
            return elements.max_bias_upper, None
        return elements.max_bias_upper_limit, elements.psi_max_bias_upper_limit
    if elements.limit_scale is not None and elements.max_bias_limit is not None:
        return elements.max_bias_limit, elements.psi_max_bias_limit
    return elements.max_bias, elements.psi_max_bias


def _reads_limit_scale(elements: SensitivityElements, side: float) -> bool:
    """Whether one limit reads a scale other than the point scale of its side."""
    if elements.max_bias_upper is not None and side * elements.sup_side > 0.0:
        return elements.max_bias_upper_limit is not None
    return elements.limit_scale is not None and elements.max_bias_limit is not None


def _has_limits(elements: SensitivityElements) -> bool:
    """Whether both limits of the bound have a curve."""
    return (
        _limit_scale(elements, -1.0)[1] is not None and _limit_scale(elements, 1.0)[1] is not None
    )


def _side_scale(elements: SensitivityElements, side: float) -> float:
    """The bias scale of one side: ``max_bias_upper`` on the side ``sup_side`` when it is set.

    Only the bound of the value of the optimal rule (X11 (f3)) sets it, so every other bound
    reads ``max_bias`` on both sides.  It bounds the upper side of the value and of the
    contrast rule minus comparator, and the lower side of the reversed contrast.
    """
    if elements.max_bias_upper is not None and side * elements.sup_side > 0.0:
        return elements.max_bias_upper
    return elements.max_bias


def _edge(draws: tuple[_Draw, ...], signed_strength: float) -> float:
    """The median over draws of ``psi + signed_strength * max_bias`` of the side it moves."""
    points = np.array(
        [draw.psi + signed_strength * _side_scale(draw.elements, signed_strength) for draw in draws]
    )
    return _median_rule(points, np.zeros(len(draws)))[0]


def _limit(
    draws: tuple[_Draw, ...],
    result: TMLEResult,
    strength: float,
    side: float,
    estimate: ParameterEstimate,
    level: float,
) -> float:
    r"""The one-sided limit of the bound at ``strength``, by the median rule.

    ``side`` names the end: ``-1`` for the lower bound, which the limit extends downward,
    and ``1`` for the upper.  It is separate from the strength, which can be zero.

    The limit reads the interval rule of the bounded estimate
    (:func:`~cleverly.inference.interval_reference`) about the bound and its standard error:
    its t reference, the skew-widened t of a continuous outcome, and the MOVER multiples of a
    bounded difference.  The end of the bound of an unclustered bounded mean is not itself a
    mean, so its limit does not read the range-logit scale there.  It moves the estimate on
    its own range-logit scale and the bias term on the log scale
    (:func:`~cleverly.sensitivity._limits.moved_mean_half_width`), and it can lie outside
    ``[0, 1]``, as the bound can.  At zero strength on one draw the two limits are the one-sided
    limits of the estimate's own interval, so at ``level = 1 - alpha / 2`` they are its
    :attr:`~cleverly.inference.ParameterEstimate.ci`.

    One draw supplies its signed curve for the reference, except for an unclustered bounded
    mean, which reads the reference of its own curve. On ordinary repeats the
    original central curve and design degrees of freedom stay fixed while the bound and
    its median-rule variance change. A fold-evaluated draw uses the estimate's
    :attr:`~cleverly.inference.ParameterEstimate.residual_margin`, including score offsets.
    The bias term has no targeting residual. Under declared stopping a fold-evaluated
    median has no limits, since the central score need not cover a change of central
    draw. Other repeated median fits retain the largest absolute residual mean.

    A limit that reads a scale other than the point scale (:func:`_limit_scale`) is clamped
    at its point end: the lower limit is at most, and the upper at least, the end of the
    point bound on that side.  Each such scale is at least its point scale in the population
    (Minkowski for :math:`\bar\nu \ge \nu`, and :math:`M_K \ge \nu^2_{\sup}` row by row), but
    its estimate can fall below the point estimate.  The clamp only moves a limit outward,
    so each one-sided limit stays at least as conservative for its target
    :math:`\theta \pm S\sigma\bar\nu`, and it keeps every limit outside its point bound.
    It binds only when the point scale's lead over the limit scale exceeds the limit's
    sampling margin (:math:`z\,\widehat{\rm se}` on the identity scale, its transformed
    counterpart for a bounded mean or difference), which has a small probability
    where the two population scales are equal and a vanishing one where the limit scale is
    larger.  It is conservative, not exact, at that boundary.
    :attr:`SensitivityBounds.limit_clamped` records which limits it moved.

    An estimate with an allowance for regret
    (:attr:`~cleverly.inference.ParameterEstimate.regret`) then moves each limit outward by the
    allowance of its side, at every strength.  Like the bound, the moved limit is not cut at the
    range of the estimate, where :attr:`~cleverly.inference.ParameterEstimate.ci` is.
    """
    return _clamped_limit(draws, result, strength, side, estimate, level)[0]


def _clamped_limit(
    draws: tuple[_Draw, ...],
    result: TMLEResult,
    strength: float,
    side: float,
    estimate: ParameterEstimate,
    level: float,
) -> tuple[float, bool]:
    """The limit of :func:`_limit`, and whether the clamp at the point end moved it."""
    signed_strength = side * strength
    # The allowance for regret is an amount on the reported scale, so it goes on the finished
    # limit once. The rule below is read without it: it is read at several points, and the
    # half-width of a bounded mean carries what it reads by a ratio of standard errors.
    allowance = 0.0
    if estimate.regret is not None:
        allowance = side * (estimate.regret.below if side < 0 else estimate.regret.above)
        estimate = replace(estimate, regret=None)
    # The estimate's arm leverage correction (X151-F5) multiplies its variance, so the limits
    # take the same multiplier: at zero strength they are the estimate's own interval.
    leverage = estimate.leverage
    inflation = 1.0 if leverage is None or not leverage.scales_variance else leverage.multiplier
    # A bounded mean moved by the bias term is no longer a mean, so its limit moves the
    # estimate and the bias term each on its own scale, from the standard error of each part.
    moved_mean = (
        estimate.interval_scale == "range_logit"
        and estimate.inference not in UNREPORTED_INTERVAL_STATUSES
    )
    # The rules of the folds move with the sample at every strength. The bias curve reads them
    # too, but the covariance of its own fold means is not estimated.
    between = 0.0 if estimate.folds is None else estimate.folds.added
    points, errors = [], []
    own_errors, biases, bias_errors = [], [], []
    margin = estimate.residual_margin if estimate.covariance_rule == "fold_evaluated" else 0.0
    for draw in draws:
        scale, psi_bias = _limit_scale(draw.elements, side)
        assert psi_bias is not None and draw.curve is not None
        points.append(draw.psi + signed_strength * scale)
        bias_curve = signed_strength * np.asarray(psi_bias, dtype=float)
        still = np.zeros_like(bias_curve)

        def spread(
            own: FloatArray, bias: FloatArray, added: float = 0.0, draw: _Draw = draw
        ) -> float:
            return _bound_std_error(own, bias, result, draw, estimate.centring, added)

        errors.append(spread(draw.curve, bias_curve, between))
        if moved_mean:
            own_errors.append(spread(draw.curve, still, between))
            biases.append(strength * scale)
            bias_errors.append(spread(still, bias_curve))
        if draw.widened and draw.covariance_rule != "fold_evaluated":
            margin = max(margin, abs(float(np.mean(draw.curve))))
    # The fit corrects the combined variance, including displacement between splits.
    factor = float(np.sqrt(inflation))
    center, error = _median_rule(np.array(points), np.array(errors))
    error *= factor
    if moved_mean:
        own_points = np.array([draw.psi for draw in draws])
        own_error = _median_rule(own_points, np.array(own_errors))[1] * factor
        bias, bias_error = _median_rule(np.array(biases), np.array(bias_errors))
        limit = center + side * moved_mean_half_width(
            estimate,
            level=level,
            std_error=own_error,
            bias=bias,
            bias_std_error=bias_error * factor,
            end_std_error=error,
            end=side,
            side=side,
            margin=margin,
        )
    else:
        curve = None
        if len(draws) == 1:
            psi_bias = _limit_scale(draws[0].elements, side)[1]
            assert psi_bias is not None and draws[0].curve is not None
            curve = np.asarray(draws[0].curve, dtype=float) + signed_strength * np.asarray(
                psi_bias, dtype=float
            )
        read = bound_limits(
            estimate,
            level=level,
            sided="one",
            psi=center,
            std_error=error,
            influence_curve=curve,
            margin=margin,
        )
        limit = read.lower if side < 0 else read.upper
    if any(_reads_limit_scale(draw.elements, side) for draw in draws):
        point_end = _edge(draws, signed_strength)
        if side * (point_end - limit) > 0.0:
            return point_end + allowance, True
    return limit + allowance, False


def _robustness_values(
    result: TMLEResult,
    draws: tuple[_Draw, ...],
    psi: float,
    rho: float,
    level: float,
    null_hypothesis: float,
    estimate: ParameterEstimate,
) -> tuple[float | None, float | None]:
    """Solve for ``cf_y = cf_d = v`` at which a bound reaches the null.

    The side of the bound that faces the null is the one solved, with its own bias scale:
    on the bound of the value of the optimal rule the side ``sup_side`` reads
    ``max_bias_upper`` and the other side ``max_bias``.  The point value is ``None`` when no
    equal strength in ``[0, 1)`` reaches the null.
    The limit value is also ``None`` when its influence curve is unavailable; callers
    omit and refuse that accessor rather than interpreting it as an unreachable limit.
    On several draws both solve for the median bound and its median-rule limit.  The
    median of the draws' bounds reaches the null where the median draw's bound does.
    """
    side = 1.0 if null_hypothesis > psi else -1.0
    elements = _combined_elements(draws, estimate)
    psi_bias = _limit_scale(elements, side)[1]
    alignment = abs(rho)
    if not 0.0 <= alignment <= 1.0:
        raise ValueError(f"|rho| must lie in [0, 1]; got {rho}")
    _one_sided_quantile(level)

    def equal_share(strength: float) -> float:
        assert alignment > 0.0
        if strength <= alignment:
            ratio = strength / alignment
            value = float(2.0 * ratio / (np.hypot(ratio, 2.0) + ratio))
        else:
            inverse_ratio = alignment / strength
            value = float(2.0 / (1.0 + np.sqrt(1.0 + 4.0 * inverse_ratio**2)))
        if strength > 0.0 and (not np.isfinite(value) or not 0.0 < value < 1.0):
            raise CapabilityError(
                "the equal-strength robustness threshold exists but is not representable "
                "inside [0, 1) at floating-point precision",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        return value

    distance = abs(psi - null_hypothesis)
    # The side that moves toward the null reads its own scale, which differs only on the
    # bound of the value of the optimal rule (X11 (f3)).
    scale = _side_scale(elements, side)
    if distance == 0.0:
        rv = 0.0
    elif alignment == 0.0 or scale == 0.0:
        rv = None
    elif len(draws) == 1:
        rv = equal_share(distance / scale)
    else:
        rv = _median_point_root(draws, side, null_hypothesis, equal_share)
    if psi_bias is None:
        return rv, None

    # The solver receives the fit as an argument rather than in a closure: scipy's root
    # finders wrap the function in a self-referencing closure, and a closure over the fit
    # would keep its design alive until the cycle collector runs (X160-F2).
    gap_arguments = (draws, result, side, estimate, level, null_hypothesis)

    def signed_gap(strength: float) -> float:
        return _signed_limit_gap(strength, *gap_arguments)

    # A baseline one-sided limit already on the null side needs no confounding.
    # Squared-error minimisation misses this case and reports a small positive value.
    if signed_gap(0.0) >= 0.0:
        return rv, 0.0
    if alignment == 0.0:
        return rv, None
    high = max(1.0, distance / max(_limit_scale(elements, side)[0], scale))
    if not np.isfinite(high):
        raise CapabilityError(
            "the confidence-limit robustness root exceeds finite precision",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    while signed_gap(high) < 0.0:
        if high > np.finfo(float).max / 2.0:
            raise CapabilityError(
                "the confidence-limit robustness root exceeds finite precision",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        high *= 2.0
    strength = float(optimize.brentq(_signed_limit_gap, 0.0, high, args=gap_arguments))
    return rv, equal_share(strength)


def _signed_limit_gap(
    strength: float,
    draws: tuple[_Draw, ...],
    result: TMLEResult,
    side: float,
    estimate: ParameterEstimate,
    level: float,
    null_hypothesis: float,
) -> float:
    """How far the one-sided limit at ``strength`` sits past the null, on the null's side."""
    return side * (_limit(draws, result, strength, side, estimate, level) - null_hypothesis)


def _median_point_root(
    draws: tuple[_Draw, ...],
    side: float,
    null_hypothesis: float,
    equal_share: Callable[[float], float],
) -> float | None:
    """The equal-strength value at which the median bound of several draws meets the null.

    Each draw's bound moves toward the null at the rate of its bias scale, so the median
    bound is monotone in the strength.  It never reaches the null when half the draws or
    more have a zero bias scale and stay on the far side.
    """

    def gap(strength: float) -> float:
        return side * (_edge(draws, side * strength) - null_hypothesis)

    high = 1.0
    while gap(high) < 0.0:
        if high > np.finfo(float).max / 2.0:
            return None
        high *= 2.0
    return equal_share(float(optimize.brentq(gap, 0.0, high)))


@dataclass(frozen=True, repr=False)
class BenchmarkResult:
    """Confounder strengths calibrated against covariates that *were* observed.

    Interpretation: ``cf_y`` and ``cf_d`` are the sensitivity parameters an unobserved
    confounder would need in order to be "as important as" the benchmark covariates,
    measured by how much dropping those covariates degrades the outcome regression and
    the Riesz representer.  ``delta_psi`` is how much the estimate actually moved when
    they were dropped, and ``rho`` is the implied degree of adversity -- a value well
    below 1 says the worst-case ``rho = 1`` is pessimistic for confounders like these.
    On the value of the optimal rule the record is the uniform benchmark: ``nu2_long`` and
    ``nu2_short`` are read at the regime of the remaining covariates that maximizes their
    ratio, ``rho`` is 1, and ``psi_short`` is the optimal value learned without the
    covariates (X11 (n2)).

    Parameters
    ----------
    estimand : str
        Alias of the estimand benchmarked.
    covariates : tuple of str
        The observed covariates the strength is calibrated against.
    cf_y : float
        Gain in explained outcome variation from adjusting for those covariates,
        ``(R^2_long - R^2_short) / (1 - R^2_long)``, clipped to ``[0, 1]``.  The raw value
        is :attr:`gain_y`.
    cf_d : float
        Gain in the Riesz representer's second moment from adjusting for those
        covariates, ``(nu2_long - nu2_short) / nu2_short``, clipped to ``[0, 1]``.  The raw
        value is :attr:`gain_d`.  Both gains are the benchmark convention of Chernozhukov
        et al. (arXiv:2112.13398v6, Appendix E.5, Remark 8) and of DoubleML.  Remark 8
        states that they serve as proxies for the shares that
        :func:`omitted_variable_bounds` takes, so they enter it unchanged.  Pass the
        whole record as ``benchmark=``.
    rho : float
        The implied alignment of the two, or 1 on the uniform benchmark.
    delta_psi : float
        How far the estimate moved when they were dropped.
    psi_long : float
        Estimate with the benchmark covariates adjusted for.
    psi_short : float
        Estimate with them dropped.
    sigma2_long : float
        Residual outcome variance with them adjusted for.
    sigma2_short : float
        Residual outcome variance with them dropped.
    nu2_long : float
        Riesz second moment with them adjusted for.
    nu2_short : float
        Riesz second moment with them dropped.
    random_state : int or None
        Seed this benchmark ran under.  Pass it back to :func:`benchmark` to obtain the
        benchmark again.  ``None`` only on a record built without a seed.
    features : tuple of str
        The second mechanisms and the stratum that the representer carries, as
        :attr:`SensitivityElements.features` names them.  On such a fit ``cf_d`` measures a
        joint strength, and :meth:`summary` says so.

    Attributes
    ----------
    gain_y : float
    gain_d : float
    """

    estimand: str
    covariates: tuple[str, ...]
    cf_y: float
    cf_d: float
    rho: float
    delta_psi: float
    psi_long: float
    psi_short: float
    sigma2_long: float
    sigma2_short: float
    nu2_long: float
    nu2_short: float
    #: Seed the short refit ran under, resolved rather than requested: an explicit seed,
    #: else the fit's own, else one drawn here.  A benchmark refits, so an estimator
    #: carrying no seed would otherwise give a different answer to the same question and
    #: cache the first one.
    random_state: int | None = None
    features: tuple[str, ...] = ()

    @property
    def gain_y(self) -> float:
        """The unclipped outcome gain, ``sigma2_short / sigma2_long - 1``.

        A value above 1 says that a confounder as strong as the benchmark covariates would
        explain all of the remaining outcome variation.  ``cf_y`` then holds the largest
        share, 1.
        """
        if self.sigma2_long <= 0.0:
            return float("inf")
        return float(self.sigma2_short / self.sigma2_long - 1.0)

    @property
    def gain_d(self) -> float:
        """The unclipped Riesz gain, ``nu2_long / nu2_short - 1``.

        A value of 1 or more gives ``cf_d = 1``, at which the bound is unbounded.
        """
        if self.nu2_short <= 0.0:
            return float("inf")
        return float(self.nu2_long / self.nu2_short - 1.0)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation.

        Returns
        -------
        dict
            A JSON-compatible mapping of every reported field.
        """
        values: dict[str, Any] = {
            "estimand": self.estimand,
            "covariates": ", ".join(self.covariates),
            "cf_y": self.cf_y,
            "cf_d": self.cf_d,
            "gain_y": self.gain_y,
            "gain_d": self.gain_d,
            "rho": self.rho,
            "delta_psi": self.delta_psi,
            "psi_long": self.psi_long,
            "psi_short": self.psi_short,
        }
        if self.features:
            values["features"] = "+".join(self.features)
        return values

    def summary(self, *, detail: Detail = "short") -> Summary:
        """Return the printed summary.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"full"`` adds the formal assumptions, the settings and the definitions.

        Returns
        -------
        Summary
            A ``str`` that prints the question, the numbers and how to read them, and
            keeps its header, tables and notes as data.
        """
        from ._summaries import benchmark_summary

        return benchmark_summary(self, detail)

    def __repr__(self) -> str:
        from ._summaries import benchmark_repr

        return benchmark_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def _cache_token(self) -> dict[str, Any]:
        """The content an assessment cache key reads when this record is an argument.

        ``omitted_confounding(benchmark=record)`` is cached by its arguments, and the repr is
        a rounded one-line summary that two benchmarks can share.
        """
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def _projection_modifiers(result: Any) -> frozenset[str]:
    """The modifier columns a conditional contrast's projection reads, as covariate names."""
    spec = getattr(result._repeats[0].nuisance.effect_modification, "spec", None)
    if spec is None:
        return frozenset()
    columns = set(spec.modifiers.columns)
    sources = result.data.indicator_sources
    return frozenset(sources.get(name, name) for name in columns)


def _benchmark_covariates(data: Any) -> tuple[str, ...]:
    """The covariates a benchmark can name, in fit order, with an encoded covariate once.

    An encoded categorical covariate enters the fit as a block of indicator columns. One
    indicator alone is not a covariate, so the column name stands for the whole block.
    """
    sources = data.indicator_sources
    return tuple(dict.fromkeys(sources.get(name, name) for name in data.covariate_names))


def _benchmark_columns(data: Any, names: tuple[str, ...]) -> tuple[str, ...]:
    """The design columns that the covariate ``names`` stand for, in request order."""
    sources = data.indicator_sources
    return tuple(
        column
        for name in names
        for column in data.covariate_names
        if sources.get(column, column) == name
    )


def _benchmark_names(result: TMLEResult, covariates: Any) -> tuple[str, ...]:
    """The covariate names a ``covariates=`` value requests, one bare name included.

    A malformed request is reported before any refusal: an empty one, an indicator column
    of an encoded covariate, and a name the fit does not adjust for.  :func:`benchmark`
    and the ``benchmark`` method of :class:`~cleverly.assessment.SensitivityFacade` each
    call this first, and :func:`benchmark_refusal` returns ``None`` where it raises.

    Parameters
    ----------
    result : TMLEResult
        The fitted result whose covariates the names must be.
    covariates : str or sequence of str
        The requested covariate names.  An encoded categorical covariate is named by its
        column, not by one of its indicator columns.

    Returns
    -------
    tuple of str
        The requested names, in request order.

    Raises
    ------
    DataError
        If the request names no covariate, names one twice, names an indicator column,
        names a column dropped as a copy of another, or names a covariate the fit does not
        adjust for.
    """
    names = tuple([covariates] if isinstance(covariates, str) else covariates)
    if not names:
        raise DataError(
            "benchmark needs at least one covariate to drop; covariates= names none, and a "
            "refit that drops nothing measures nothing"
        )
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise DataError(f"covariates= names {repeated} more than once; name each covariate once")
    sources = result.data.indicator_sources
    for name in names:
        if name in sources:
            raise DataError(
                f"{name!r} is an indicator column of the encoded covariate {sources[name]!r}. "
                f"Name {sources[name]!r} to drop its whole encoded block"
            )
    kept = result.data.covariate_sources
    # A categorical copy is dropped indicator by indicator: key the pair by the caller's names.
    twin_of = {
        kept.get(name, name): kept.get(twin, twin)
        for name, twin in result.data.duplicate_covariates
    }
    for name in names:
        if name in twin_of:
            raise DataError(
                f"{name!r} was dropped at ingestion as an exact copy of {twin_of[name]!r}, so "
                f"this fit never adjusted for it, and a refit without it is the same fit. Name "
                f"{twin_of[name]!r} to drop the information both columns carry"
            )
    fitted = _benchmark_covariates(result.data)
    unknown = sorted(set(names).difference(fitted))
    if unknown:
        raise DataError(f"unknown covariates {unknown}; this fit adjusts for {list(fitted)}")
    return names


def benchmark_refusal(
    result: TMLEResult, covariates: Any = None, estimand: str | None = None
) -> Refusal | None:
    """Return the refusal a :func:`benchmark` request meets for its ``covariates``.

    :func:`benchmark` raises the sentence this function returns, and the ``benchmark``
    capability row of :class:`~cleverly.assessment.SensitivityFacade` quotes it for the
    same request.  The short model is a refit without the named covariates.  A request
    that names every covariate of the fit leaves the refit nothing to adjust for, and
    this package fits no TMLE without a covariate, so the request is refused.  The
    unadjusted comparison is well posed, and no estimator here computes it.

    Parameters
    ----------
    result : TMLEResult
        A fitted point-treatment result.
    covariates : str, sequence of str, or None
        The requested covariate names.  ``None`` stands for the omitted argument, which
        no value can lift on a fit with one covariate.
    estimand : str or None
        The requested estimand, or ``None`` when the request names none.  On a learned-rule
        fit a stratum value refuses a covariate of its strata.

    Returns
    -------
    Refusal or None
        The refusal, or ``None`` when the covariates leave one to adjust for or
        form a malformed request.  :func:`benchmark` reports a malformed request itself,
        before any refusal.
    """
    design = _refuse_sampling_design(result)
    if design is not None:
        return design
    if getattr(result.config, "parameter_axis", None) == "learned_rule" and not (
        reports_optimal_rule(result)
    ):
        # The benchmark holds every fold rule fixed, which is the value of one parameter on
        # both models only when no rule reads a dropped covariate (Assumption 2 of
        # Chernozhukov et al.).  The value of the optimal rule is uniform over rules of the
        # remaining covariates, so it passes.
        fitted = _benchmark_covariates(result.data)
        try:
            named = fitted[:1] if covariates is None else _benchmark_names(result, covariates)
        except DataError:
            return None
        rule = getattr(result.estimator, "learned_rule", None)
        read = () if rule is None else rule_inputs(rule, [n for n in fitted if n in named])
        if read:
            return learned_rule_benchmark_refusal(read)
    stratum = _stratum_benchmark_refusal(result, covariates, estimand)
    if stratum is not None:
        return stratum
    if result.data.known_treatment is not None:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "benchmark compares the treatment mechanism with and without the named "
            "covariates, and this fit's data declares the mechanism known, so dropping a "
            "covariate cannot change it. A known design mechanism leaves no omitted "
            "confounder of the treatment to calibrate against. The same holds under "
            'mechanism_law="sample", where the design randomized in the rows as drawn and a '
            "refit without the covariates would still divide by the declared mechanism that "
            "reads them.",
        )
    fitted = _benchmark_covariates(result.data)
    try:
        dropped = set(fitted[:1] if covariates is None else _benchmark_names(result, covariates))
    except DataError:
        return None
    if getattr(result.config, "parameter_axis", None) == "effect_modification":
        # The basis reads the modifiers, so a short model without one would project onto
        # another basis and estimate another target (P1 PR 3).
        modifiers = _projection_modifiers(result)
        named = tuple(name for name in fitted if name in dropped and name in modifiers)
        if named:
            return _axis_benchmark_refusal("effect_modification", named)
    from ..riesz.assessment import dictionary_columns

    declared = dictionary_columns(result)
    named = tuple(name for name in fitted if name in dropped and name in declared)
    if named:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"benchmark refits the model without {list(named)}, and the declared Riesz "
            "dictionary reads them by name, so the short refit cannot evaluate it.",
            alternative="Name covariates the dictionary does not read, or fit the default "
            "dictionary, which the refit builds from the covariates it keeps.",
        )
    if any(name not in dropped for name in fitted):
        return None
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"benchmark cannot drop every covariate of this fit, {list(fitted)}. The short "
        "model would adjust for nothing, and a fit needs at least one covariate.",
        alternative=(
            "Name a proper subset of the covariates, which exists only when the fit "
            "adjusts for two or more."
        ),
        roadmap="X82",
    )


def _stratum_benchmark_refusal(
    result: TMLEResult, covariates: Any, estimand: str | None
) -> Refusal | None:
    """Why a benchmark of a strata covariate on a stratum value is refused, on every axis."""
    if estimand is None or covariates is None or not result.data.has_strata:
        return None
    try:
        parameter = resolve_parameter(result, estimand)
        named = _benchmark_names(result, covariates)
    except (CapabilityError, DataError):
        return None
    if parameter.stratum is None:
        return None
    # A stratum declared by a column dropped as an exact copy is read through its retained
    # twin, so benchmarking the twin drops the stratum's values too (X147-F13).
    strata = tuple(name for name in named if name in result.data.strata_covariates)
    if not strata:
        return None
    listed = ", ".join(repr(name) for name in strata)
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"benchmark refits the model without {listed}, which this fit's strata read, and "
        f"{estimand!r} is a value within one stratum, where that covariate is constant. Left "
        "out, it cannot confound that value, and the short model would pool its regressions "
        "across the strata, so the gains would describe another population.",
        alternative=(
            "Benchmark it on the marginal value, or benchmark covariates that are not strata "
            "on the stratum value."
        ),
    )


def _axis_benchmark_refusal(axis: str, names: tuple[str, ...]) -> Refusal:
    """Why a benchmark that drops a covariate the declared intervention reads is refused."""
    noun = {
        "regime": "regime",
        "policy": "policy",
        "msm": "working model",
        "effect_modification": "basis of the modifiers",
    }[axis]
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"benchmark refits the model without {list(names)}, and the declared {noun} reads "
        f"them, so the short model would estimate another target. The benchmark compares "
        f"two fits of one parameter.",
        alternative=f"Name covariates that the declared {noun} does not read.",
    )


def _axis_target_moved(result: TMLEResult, short: TMLEResult) -> bool:
    """Whether the short refit evaluated the declared intervention to other values."""
    long, other = result._repeats[0].nuisance, short._repeats[0].nuisance
    axis = result.config.parameter_axis
    if axis == "regime" and long.regimes is not None and other.regimes is not None:
        return not np.array_equal(long.regimes.values, other.regimes.values)
    if axis == "msm" and long.msm is not None and other.msm is not None:
        return not (
            np.array_equal(long.msm.design, other.msm.design)
            and np.array_equal(long.msm.weights, other.msm.weights)
        )
    if axis == "policy" and long.policies is not None and other.policies is not None:
        return not np.array_equal(long.policies.shifted, other.policies.shifted)
    if (
        axis == "effect_modification"
        and long.effect_modification is not None
        and other.effect_modification is not None
    ):
        # The basis reads only modifiers, so this is false in every admitted case (P1 PR 3).
        return not (
            np.array_equal(long.effect_modification.design, other.effect_modification.design)
            and np.array_equal(result.data.weights, short.data.weights)
        )
    return False


def _with_parameter_keys(short: TMLEResult, result: TMLEResult) -> TMLEResult:
    """The short refit, carrying the fit's parameter keys where the refit has none.

    The study layer, not ``estimator.refit``, attaches the keys, and a stratum value such as
    ``ate[S=1]`` resolves through its key (:func:`stratum_parameter`).  The refit runs the
    same estimator on the same rows, and ``CausalData.without_covariates`` keeps the strata,
    so the short refit reports the same aliases and the fit's keys name the same parameters
    on it.
    """
    keys = getattr(result, "parameter_keys", None)
    if not keys or getattr(short, "parameter_keys", None):
        return short
    return replace(short, parameter_keys=dict(keys))


def benchmark(
    result: TMLEResult,
    covariates: Any,
    *,
    estimand: str = "ate",
    nu2_estimator: str = "auto",
    random_state: int | None = None,
    nu_regressor: Any = None,
) -> BenchmarkResult:
    r"""Calibrate ``cf_y`` and ``cf_d`` against observed covariates.

    Refits the whole model *without* the named covariates (the "short" model) and
    compares it with the full fit.  The resulting gain statistics say how strong a
    confounder like the dropped ones would be, on the ``cf_y``/``cf_d`` scale, which
    turns an abstract sensitivity parameter into a concrete comparison.

    Note this is a genuine refit, so it costs about as much as the original fit.

    On a fit with ``repeats`` above one, each of ``sigma2`` and ``nu2`` is the median of that
    moment over the draws, taken separately for the full fit and for the refit.  The two
    medians need not come from one draw.  A learned-rule fit reports the mean over its
    splits, and both moments are then the elements of that mean.

    On a learned-rule fit the refit holds every fold rule of every split fixed on the fit's
    own folds, so the short model estimates the value of the same rules, and the gains are
    the formulas above at the combined representer.  That is one parameter on both models only
    when no rule reads a dropped covariate: every loss but ``"ep"`` reads every covariate, and
    ``"ep"`` reads its ``modifiers``, so naming a covariate the rules read is refused.

    On a fit of the value of the optimal rule the bound is uniform over regimes, and so is
    its benchmark: ``gain_d`` is :math:`\lambda^\star - 1`, with :math:`\lambda^\star` the
    largest ratio :math:`\nu^2_{L,\pi} / \nu^2_{s,\pi}` over the regimes :math:`\pi` of the
    remaining covariates, the regimes the short model defines.  The long second moment of
    :math:`\pi` reads :math:`r_a = E[h_a \mid W_{-j}]`, a cross-fitted regression of the fit's
    per-arm second moment :math:`h_a` (:math:`1/g(a \mid W)` for a value) on the remaining
    covariates by ``nu_regressor``, and the short one reads the refit's.  The contrast with the
    natural course is uniform over the deterministic rules only, since over stochastic
    regimes the ratio is unbounded.  ``nu2_long`` and ``nu2_short`` hold the two moments at
    the maximizing regime, so ``gain_d`` follows from them as above.  ``psi_short`` is the
    refit's estimate, which relearns the rule without the named covariates, and ``rho`` is
    1, the uniform worst case, since no single regime defines it.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.
    covariates : sequence of str
        Observed covariates to calibrate against.  An encoded categorical covariate is
        named by its column, and the refit drops its whole block of indicator columns.
    estimand : str
        Alias to benchmark.
    nu2_estimator : {"auto", "doubly_robust", "plugin"}
        Which estimator of the Riesz second moment to use.
    random_state : int or None
        Seed for the short refit.  ``None`` uses the seed the fit was run with.  A fit
        with no seed draws one.  Either way the result records it under ``random_state``,
        and passing that value back repeats the benchmark.
    nu_regressor : estimator or None
        The regressor of the fit's per-arm second moment on the remaining covariates, for
        the benchmark of the value of the optimal rule or its contrasts only.  ``None`` uses
        the package's default library for a continuous outcome.  It is a template, cloned
        for each fold of the fit's first split.

    Returns
    -------
    BenchmarkResult
        The sensitivity parameters a confounder as important as those covariates
        would need, and how far the estimate moved without them.

    Raises
    ------
    DataError
        If ``covariates`` is empty, names a covariate twice, names an indicator column of an
        encoded covariate, or names a covariate the fit does not adjust for.  The argument
        is checked before any refusal.
    ValueError
        If ``nu2_estimator`` is not one of :data:`NU2_ESTIMATORS`, or if ``nu_regressor`` is
        given for an estimand other than the value of the optimal rule or its contrast.
    CapabilityError
        If the result carries no fitted estimator, on every refusal
        :func:`sensitivity_elements` raises for the full fit or the short refit, and on
        the refusal of ``benchmark_refusal``.  The full fit and the covariates are
        checked before the refit runs.  The value of the optimal rule and each of its
        contrasts also refuse when the short mechanism gives some arm probability 0, where
        the short second moment is infinite and the gain is undefined.
    RuntimeError
        If the refit of a learned-rule fit evaluated other fold rules than the fit's, which
        is a defect in cleverly.
    """
    refuse_augmented_trial(result, "benchmark", "bound")
    refuse_continuous_survival(result, "benchmark")
    names = _benchmark_names(result, covariates)
    estimator = result.estimator
    if estimator is None:
        raise CapabilityError(
            "benchmark needs the fitted estimator that produced the result",
            reason=RefusalReason.INVALID_DECLARATION,
        )

    # The short model is a refit, so it carries the same reproducibility question a
    # refutation does: an estimator with no ``random_state`` redraws its folds every time,
    # and the result is cached on the fit and survives ``save``.  Resolve one seed, run the
    # refit under it, and report it.  Same convention as ``cleverly.validation.refute``.
    seed = resolve_assessment_seed(result, random_state)

    axis = result.config.parameter_axis
    # The uniform benchmark reads plug-in second moments and sigma^2 alone from the elements,
    # so nu2_estimator does not reach it, and "doubly_robust" is read as "plugin" there.
    optimal = axis == "learned_rule" and reports_optimal_rule(result)
    moments = "plugin" if optimal and nu2_estimator == "doubly_robust" else nu2_estimator
    long_elements = _median_elements(result, estimand, moments)
    refusal = benchmark_refusal(result, names, estimand)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    parameter = resolve_parameter(result, estimand)
    uniform = axis == "learned_rule" and parameter.stem in _OPTIMAL_STEMS
    if not uniform:
        moments = nu2_estimator
        if optimal and nu2_estimator == "doubly_robust":
            long_elements = _median_elements(result, estimand, nu2_estimator)
    if nu_regressor is not None and not uniform:
        raise ValueError(
            "nu_regressor= is the regressor of the uniform benchmark of the value of the "
            f"optimal rule, and {estimand!r} on this fit is not that value or its contrast"
        )
    short_data = result.data.without_covariates(_benchmark_columns(result.data, names))
    if axis == "learned_rule":
        short_result = _learned_rule_refit(result, short_data, names, seed)
    else:
        try:
            short_result = estimator.refit(
                short_data, intermediate_value=result.intermediate_value, random_state=seed
            )
        except (KeyError, DataError) as error:
            if axis not in _AXIS_GROUPS:
                raise
            # The refit evaluates the declared regime, policy or working model again on the
            # short data, and the declaration reads a covariate the request drops.
            raise CapabilityError.from_refusal(_axis_benchmark_refusal(axis, names)) from error
        if _axis_target_moved(result, short_result):
            raise CapabilityError.from_refusal(_axis_benchmark_refusal(axis, names))
    short_result = _with_parameter_keys(short_result, result)
    short_elements = _median_elements(short_result, estimand, moments)
    if uniform:
        return _uniform_benchmark(
            result,
            short_result,
            parameter,
            long_elements,
            short_elements,
            estimand,
            names,
            nu_regressor,
            seed,
        )

    var_y = float(np.var(result.data.outcome[result.data.observed]))
    r2_long = 1.0 - long_elements.sigma2 / var_y
    r2_short = 1.0 - short_elements.sigma2 / var_y
    r2_riesz = short_elements.nu2 / long_elements.nu2

    cf_y = float(np.clip((r2_long - r2_short) / (1.0 - r2_long), 0.0, 1.0))
    cf_d = float(np.clip((1.0 - r2_riesz) / r2_riesz, 0.0, 1.0)) if r2_riesz > 0 else 1.0

    delta = short_result[estimand].psi - result[estimand].psi
    var_g = short_elements.sigma2 - long_elements.sigma2
    var_riesz = long_elements.nu2 - short_elements.nu2
    if var_g > 0 and var_riesz > 0:
        rho = float(np.clip(abs(delta) / np.sqrt(var_g * var_riesz), 0.0, 1.0)) * float(
            np.sign(delta)
        )
    else:
        rho = float(np.sign(delta))

    return BenchmarkResult(
        estimand=estimand,
        covariates=names,
        cf_y=cf_y,
        cf_d=cf_d,
        rho=rho,
        delta_psi=delta,
        psi_long=result[estimand].psi,
        psi_short=short_result[estimand].psi,
        sigma2_long=long_elements.sigma2,
        sigma2_short=short_elements.sigma2,
        nu2_long=long_elements.nu2,
        nu2_short=short_elements.nu2,
        random_state=seed,
        features=long_elements.features,
    )


def _learned_rule_refit(
    result: TMLEResult, short_data: CausalData, names: tuple[str, ...], seed: int | None
) -> TMLEResult:
    """The short refit of a learned-rule fit, with its rules held fixed or relearned.

    A learned-rule fit refits with every fold rule of every split frozen on the fit's own
    folds (``frozen_rules_in_place(result, fold_rules=True)``), so the short model evaluates the
    same rules, and the refit's fold rules must equal the fit's.  The value of the optimal rule
    relearns its rule on the short data, with an EP rule's modifiers reduced to the remaining
    covariates.  The known regimes declared beside the rule are evaluated on the short data
    and must keep their densities, else they read a dropped covariate.
    """
    estimator = result.estimator
    known = tuple(getattr(estimator, "interventions", None) or ())
    if known:
        regimes = result._repeats[0].nuisance.regimes
        assert regimes is not None  # a fit with known regimes stores their densities
        stored = np.asarray(regimes.values, dtype=float)[:, :, 1:]
        try:
            short_known = RegimeSet.evaluate(known, short_data)
        except (KeyError, DataError) as error:
            raise CapabilityError.from_refusal(_axis_benchmark_refusal("regime", names)) from error
        if not np.array_equal(np.asarray(short_known.values, dtype=float), stored):
            raise CapabilityError.from_refusal(_axis_benchmark_refusal("regime", names))
    level = result.intermediate_value
    if reports_optimal_rule(result):
        # The benchmark reads the points of the short fit alone.
        replay = without_fold_covariance(_short_optimal_estimator(estimator, names))
        return replay.refit(short_data, intermediate_value=level, random_state=seed)
    replay = frozen_rule_replay(estimator, frozen_rules_in_place(result, fold_rules=True))
    short = replay.refit(
        short_data,
        intermediate_value=level,
        random_state=seed,
        frozen_folds=_FitSplits(repeat.nuisance.folds for repeat in result._repeats),
    )
    pairs = zip(result._repeats, short._repeats, strict=True)
    matrices = [(fold_rules(long.nuisance), fold_rules(other.nuisance)) for long, other in pairs]
    if any(
        stored is None or refitted is None or not np.array_equal(stored, refitted)
        for stored, refitted in matrices
    ):
        raise RuntimeError(
            "the benchmark refit of a learned-rule fit evaluated other fold rules than the "
            "fit's, and it holds them fixed. This is a defect in cleverly; report it."
        )
    return short


def _short_optimal_estimator(estimator: Any, names: tuple[str, ...]) -> Any:
    """The estimator of the value of the optimal rule on the covariates that remain.

    The EP rule of the optimal value reads every adjustment covariate as a modifier, so the
    short rule reads the remaining ones.  A declared sieve is a basis of the declared
    modifiers, which no basis of the remaining ones replaces, so the short rule takes the
    default sieve of the remaining modifiers.  The treatment gain reads the short mechanism,
    which no rule enters; the short rule enters ``psi_short``, which the uniform benchmark
    reports and does not read, and the short outcome variance only through its targeting
    step.
    """
    rule = estimator.learned_rule
    if rule.loss != "ep":
        return estimator
    modifiers = rule.modifiers
    kept = tuple(column for column in modifiers.columns if column not in names)
    short_modifiers = type(modifiers)(
        kept,
        domains={key: value for key, value in modifiers.domains if key in kept},
        levels={key: value for key, value in modifiers.levels if key in kept},
        outside=modifiers.outside,
    )
    short = copy.copy(estimator)
    short.learned_rule = replace(rule, modifiers=short_modifiers, sieve=None)
    return short


def _sup_moments(result: TMLEResult, parameter: ArmParameter) -> tuple[_SupScale, FloatArray]:
    """The upper scale of the first split, and the per-arm second moments averaged over splits.

    The moments are unmasked: a stratum's rows and share apply afterwards.
    """
    scales = []
    for repeat in result._repeats:
        data, nuisance, bounds = _bound_inputs(result, repeat, parameter.group)
        scales.append(
            _sup_rule_nu2(
                result,
                data,
                nuisance,
                parameter,
                bounds,
                result.config.reference_arm,
                data.weights,
                _stratum_rows(result, parameter),
            )
        )
    return scales[0], np.mean([scale.inverse for scale in scales], axis=0)


@carries_result_threads
def _uniform_benchmark(
    result: TMLEResult,
    short_result: TMLEResult,
    parameter: ArmParameter,
    long_elements: SensitivityElements,
    short_elements: SensitivityElements,
    estimand: str,
    names: tuple[str, ...],
    nu_regressor: Any,
    seed: int | None,
) -> BenchmarkResult:
    r"""The benchmark of the value of the optimal rule, uniform over regimes of the rest.

    The long per-arm second moment :math:`h_a` is regressed on the remaining covariates,
    cross-fitted on the fit's first split, so a regime of those covariates reads
    :math:`r_a = E[h_a \mid W_{-j}]` on the long model.  The short model reads its own
    :math:`h^s_a`.  :func:`~cleverly.sensitivity._rule_bound.uniform_gains` returns the largest
    ratio and the regime attaining it.
    """
    from ..estimators._nuisance import cross_fit_predictions

    long, inverse = _sup_moments(result, parameter)
    short, short_inverse = _sup_moments(short_result, parameter)
    data = short_result.data
    weights = np.asarray(result.data.weights, dtype=float)
    learner = result.estimator._resolve_learner(nu_regressor, task="regression", seed=seed)
    design = np.asarray(data.covariates, dtype=float)
    folds = result._repeats[0].nuisance.folds
    regressed = np.column_stack(
        [
            np.asarray(
                cross_fit_predictions(
                    learner,
                    design,
                    inverse[:, arm],
                    weights,
                    folds,
                    task="regression",
                    predict_designs={"rows": design},
                    groups=data.cluster,
                )[0]["rows"],
                dtype=float,
            )
            for arm in range(inverse.shape[1])
        ]
    )
    scale = (long.rows / long.share**2)[:, None]
    gains = uniform_gains(
        regressed * scale,
        short_inverse * (short.rows / short.share**2)[:, None],
        weights,
        comparator=long.comparator,
        natural=scale[:, 0] if long.natural else None,
    )
    var_y = float(np.var(result.data.outcome[result.data.observed]))
    r2_long = 1.0 - long_elements.sigma2 / var_y
    r2_short = 1.0 - short_elements.sigma2 / var_y
    cf_y = float(np.clip((r2_long - r2_short) / (1.0 - r2_long), 0.0, 1.0))
    gain_d = gains.nu2_long / gains.nu2_short - 1.0 if gains.nu2_short > 0.0 else np.inf
    psi_long = result[estimand].psi
    psi_short = short_result[estimand].psi
    return BenchmarkResult(
        estimand=estimand,
        covariates=names,
        cf_y=cf_y,
        cf_d=float(np.clip(gain_d, 0.0, 1.0)),
        rho=1.0,
        delta_psi=psi_short - psi_long,
        psi_long=psi_long,
        psi_short=psi_short,
        sigma2_long=long_elements.sigma2,
        sigma2_short=short_elements.sigma2,
        nu2_long=gains.nu2_long,
        nu2_short=gains.nu2_short,
        random_state=seed,
        features=long_elements.features,
    )


def robustness_value(
    result: TMLEResult,
    estimand: str = "ate",
    *,
    rho: float = 1.0,
    level: float = 0.95,
    null_hypothesis: float = 0.0,
    nu2_estimator: str = "auto",
    assume_consistent_mechanism: bool = False,
    mechanism_learner: Any = None,
) -> RobustnessValue:
    """The confounding strength that would explain the effect away.

    Returns ``{"rv": ..., "rva": ...}``: the value of ``cf_y = cf_d`` at which the point
    estimate reaches ``null_hypothesis``, and the value at which its confidence bound
    does. ``None`` means no equal strength below one reaches the null. A confidence
    limit that already crosses the null has ``rva = 0``. This is the single most useful
    number in this module, because it requires no
    guess about how strong an unmeasured confounder might be -- it reports the
    threshold and lets the reader judge whether it is plausible.

    The limit search uses the signed bound curve and the same interval rule as
    :func:`omitted_variable_bounds`. One draw, including a learned split mean, supplies
    that curve to the reference. A median retains the estimate's central curve and
    design degrees of freedom. Under declared stopping, its central score cannot
    protect against changes of rank across fold-evaluated draws. For that median the
    mapping gives ``"rv"`` and ``"limit_refusal"`` and omits the limit threshold at every
    strength, including zero.

    The confidence bound uses the estimate's influence curve, so at a
    non-inferential status ``"rva"`` takes the name
    :func:`~cleverly.inference.influence.spread_name` gives it, ``"rv_plugin_interval"``,
    and the mapping opens with ``"inference"`` naming the status, as
    :meth:`SensitivityBounds.to_dict` does.  Under ``nu2_estimator="plugin"`` the
    mapping carries ``"nu2_estimator"``.  It carries ``"limit_refusal"`` and no
    confidence-limit value under any name when the mechanism is neither declared known nor a
    qualifying ``LogisticRegression`` (docs/roadmap.md F26).

    Parameters
    ----------
    result : TMLEResult
        A fitted result.
    estimand : str
        Alias to report on.
    rho : float
        How adversarially the two sensitivity parameters are aligned.
    level : float
        Coverage of the one-sided limit that the confidence-limit value reads, in ``(0.5, 1)``.
    null_hypothesis : float
        Value the strength is measured against.
    nu2_estimator : {"auto", "doubly_robust", "plugin"}
        Which estimator of the Riesz second moment to use.
    assume_consistent_mechanism : bool
        ``True`` lifts the refusal of a ``DRTMLE`` fit and of a selecting ``CTMLE`` fit, as
        :func:`omitted_variable_bounds` states.  The point values remain, and no limit does.
    mechanism_learner : learner or None
        The learner of the consistent-mechanism refit, as :func:`omitted_variable_bounds`
        states.

    Returns
    -------
    RobustnessValue
        A ``dict``: the strength that moves the point estimate to the null, the one that moves the
        confidence limit there, and ``max_bias``. A threshold is ``None`` when unreachable.
        At a non-inferential status, also the
        status under ``"inference"``. Under the plug-in estimator, ``"nu2_estimator"``, and
        ``"limit_refusal"`` in place of the confidence-limit value when the mechanism does not
        qualify. Where the limit is computed, also ``"limit_licensed"`` and
        ``"limit_sentence"``, which say whether a registered study covers it, and why it is
        descriptive when none does.
        On a fit of the value of the optimal rule, also ``"side"``, the side of the
        asymmetric bound that faces the null, and ``"max_bias"`` and ``"nu2_estimator"``
        are that side's, as ``contour_data(..., bound=side)`` reports them.

    Raises
    ------
    ValueError
        If ``nu2_estimator`` is not one of :data:`NU2_ESTIMATORS`, or if ``|rho|``
        exceeds one, or if ``level`` lies outside ``(0.5, 1)``.
    CapabilityError
        On every refusal :func:`sensitivity_elements` raises: a fit the rule table
        refuses, an estimand the bound does not cover, or a doubly robust estimate of
        ``nu^2`` that is not positive.
    """
    refuse_augmented_trial(result, "robustness_value", "bound")
    refuse_continuous_survival(result, "robustness_value")
    draws = _bound_draws(
        result,
        estimand,
        nu2_estimator,
        consistent=assume_consistent_mechanism,
        mechanism_learner=mechanism_learner,
    )
    estimate = result[estimand]._as_input()
    elements = _combined_elements(draws, estimate)
    rv, rva = _robustness_values(
        result, draws, float(estimate.psi), rho, level, null_hypothesis, estimate
    )
    status = estimate.inference
    values: dict[str, Any] = {"inference": display_status(status)} if is_labelled(status) else {}
    # On the bound of the value of the optimal rule (X11 (f3)) the value is solved on the side
    # that faces the null, and it records that side's scale and estimator of nu^2, which are
    # the ones contour_data(..., bound=side) reports.
    side: str | None = None
    scale, estimator, correction = (
        elements.max_bias,
        elements.nu2_estimator,
        elements.nu2_correction,
    )
    if elements.max_bias_upper is not None:
        side = "upper" if null_hypothesis > float(estimate.psi) else "lower"
        if (side == "upper") == (elements.sup_side > 0.0):
            scale, correction = elements.max_bias_upper, None
            estimator = elements.nu2_upper_estimator
            values["sup_scale"] = True
        if elements.natural_course:
            values["natural_course"] = True
    if "learned_rule" in elements.features:
        # The summary prints how a rule's bound reads, and how its limits read their scale.
        values["learned_rule"] = True
        if conditions := rule_conditions(estimate.support.reason):
            values["rule_conditions"] = list(conditions)
        if _has_limits(elements) and elements.limit_scale is not None:
            values["rule_limits"] = elements.limit_scale
    if estimator != "doubly_robust":
        values["nu2_estimator"] = estimator
        values["nu2_correction"] = correction
    if side is not None:
        values["side"] = side
    context: dict[str, Any] = {
        "estimand": estimand,
        "psi": float(estimate.psi),
        "rho": rho,
        "level": level,
        "null_hypothesis": null_hypothesis,
    }
    if not _has_limits(elements):
        refusal = elements.limit_refusal
        values |= {
            "rv": rv,
            "max_bias": scale,
            "limit_refusal": (
                refusal.text if refusal is not None else _ZERO_BIAS_LIMITS_REFUSAL + "."
            ),
        }
        return RobustnessValue(values, **context, refusal=refusal)
    values |= {"rv": rv, spread_name("rva", status): rva, "max_bias": scale}
    reading = _limit_reading(
        result,
        estimand,
        elements.features,
        elements.nu2_estimator,
        _rva_strength(rva, rho),
        level,
    )
    values |= {"limit_licensed": reading.licensed, "limit_sentence": reading.sentence}
    context["causes"] = reading.causes
    return RobustnessValue(values, **context)


def contour_data(
    result: TMLEResult,
    estimand: str = "ate",
    *,
    rho: float = 1.0,
    grid_size: int = 20,
    grid_bounds: tuple[float, float] = (0.15, 0.15),
    bound: str = "lower",
    nu2_estimator: str = "auto",
    assume_consistent_mechanism: bool = False,
    mechanism_learner: Any = None,
) -> Any:
    """A ``cf_d`` x ``cf_y`` grid of bias-adjusted bounds, for a contour plot.

    Returned as an object whose ``to_frame()`` is a long-format frame (``cf_d``, ``cf_y``,
    ``value``) rather than a plot, so it can be rendered with whatever plotting stack the
    caller already uses, and whose ``summary()`` prints part of the grid.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.
    estimand : str
        Alias to build the grid for.
    rho : float
        How adversarially the two sensitivity parameters are aligned.
    grid_size : int
        Points along each axis of the grid.
    grid_bounds : tuple of float
        Largest ``cf_d`` and largest ``cf_y`` the grid reaches.
    bound : {"lower", "upper"}
        Which end of the bias-adjusted interval each cell reports.
    nu2_estimator : {"auto", "doubly_robust", "plugin"}
        Which estimator of the Riesz second moment to use.
    assume_consistent_mechanism : bool
        ``True`` lifts the refusal of a ``DRTMLE`` fit and of a selecting ``CTMLE`` fit, as
        :func:`omitted_variable_bounds` states.  The point values remain, and no limit does.
    mechanism_learner : learner or None
        The learner of the consistent-mechanism refit, as :func:`omitted_variable_bounds`
        states.

    Returns
    -------
    SensitivityContour
        The grid, whose ``to_frame()`` has one row per grid cell, in the frame library the
        fit was given, with columns ``cf_d``, ``cf_y``, and ``value``.

    Raises
    ------
    ValueError
        If ``bound`` is not ``"lower"`` or ``"upper"``, if ``nu2_estimator`` is not one
        of :data:`NU2_ESTIMATORS`, if a ``cf_y`` value lies outside ``[0, 1]`` or a
        ``cf_d`` value outside ``[0, 1)``, if ``|rho|`` exceeds one or ``rho`` is a
        boolean, or if ``grid_size`` is not an integer of at least 2.
    CapabilityError
        On every refusal :func:`sensitivity_elements` raises: a fit the rule table
        refuses, an estimand the bound does not cover, or a doubly robust estimate of
        ``nu^2`` that is not positive.
    """
    refuse_augmented_trial(result, "contour_data", "bound")
    refuse_continuous_survival(result, "contour_data")
    if bound not in ("lower", "upper"):
        raise ValueError(f"bound must be 'lower' or 'upper'; got {bound!r}")
    if isinstance(grid_size, (bool, np.bool_)) or not isinstance(grid_size, (int, np.integer)):
        raise ValueError(f"grid_size must be an integer of at least 2; got {grid_size!r}")
    if grid_size < 2:
        raise ValueError(
            "grid_size must be at least 2, so each axis runs from zero to its bound; "
            f"got {grid_size}"
        )
    draws = _bound_draws(
        result,
        estimand,
        nu2_estimator,
        consistent=assume_consistent_mechanism,
        mechanism_learner=mechanism_learner,
    )
    sign = -1.0 if bound == "lower" else 1.0
    elements = _combined_elements(draws, result[estimand])
    # The side that reads the sup scale of the value of the optimal rule (X11 (f3), (n2)).
    upper_side = elements.max_bias_upper is not None and sign * elements.sup_side > 0.0

    cf_d_grid = np.linspace(0.0, grid_bounds[0], grid_size)
    cf_y_grid = np.linspace(0.0, grid_bounds[1], grid_size)
    rows_d, rows_y, values = [], [], []
    for cf_d in cf_d_grid:
        for cf_y in cf_y_grid:
            strength = _confounding_strength(float(cf_y), float(cf_d), rho)
            rows_d.append(float(cf_d))
            rows_y.append(float(cf_y))
            values.append(_edge(draws, sign * strength))
    return SensitivityContour.build(
        {"cf_d": rows_d, "cf_y": rows_y, "value": values},
        backend=result.data.backend,
        estimand=estimand,
        psi=float(result[estimand].psi),
        bound=bound,
        rho=rho,
        scale=str(result[estimand].scale),
        # The upper side of the bound of the value of the optimal rule reads its own scale.
        max_bias=_side_scale(elements, sign),
        nu2=elements.nu2_upper if upper_side and elements.nu2_upper is not None else elements.nu2,
        nu2_estimator=elements.nu2_upper_estimator if upper_side else elements.nu2_estimator,
        n_repeats=len(draws),
        assumption=(
            _consistent_mechanism_assumption(result, mechanism_learner)
            if assume_consistent_mechanism
            else None
        ),
    )
