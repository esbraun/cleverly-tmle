"""The estimands a classic point-treatment fit reports.

Each is a thin adapter over the influence-function builders in
:mod:`cleverly.inference.influence`, which are unchanged: this module says *which*
functional and *on what scale*, and the arithmetic stays where its derivation and
its Gateaux tests already are.

Registration order is report order.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .._typing import FloatArray
from ..exceptions import DataError
from ..fluctuation.submodel import Submodel
from ..inference.delta import log_odds_ratio_influence, log_ratio_influence
from ..inference.fold_covariance import FoldTransfer
from ..inference.influence import (
    ArmMean,
    ParameterEstimate,
    atc_estimate,
    att_estimate,
    influence_variance,
    unscale,
)
from ..inference.regret import RegretAllowance, combined_regret, regret_estimate
from .base import (
    OUTCOME_REGRESSION,
    TREATMENT_MECHANISM,
    Identification,
    Interpretation,
    Target,
    TargetContext,
    parameter_name,
)

__all__ = [
    "BUILTIN_TARGETS",
    "COMPLETE_OUTCOME_PREFIX",
    "CONDITIONING_EVENT_PREFIX",
    "CONSISTENCY_PREFIX",
    "DR_DESIGN_CONDITIONAL_CLAUSE",
    "DR_MECHANISM_HEAD",
    "INTERMEDIATE_CAVEAT_PREFIX",
    "MISSINGNESS_CAVEAT_PREFIX",
    "NO_CONFOUNDING_PREFIX",
    "REFERENCE_ONLY_POSITIVITY_PREFIX",
    "TWO_ARM_POSITIVITY_PREFIX",
]

#: The opening words of the assumptions a study rewrites when a design narrows them.
#:
#: :class:`~cleverly.targets.Identification` says its assumptions are written "for a
#: reader, not for a parser", and :mod:`cleverly.study` nevertheless has to find the
#: sentence a narrower design replaces.  It matches on these prefixes, which is a
#: dependency on wording; exported here so the dependency points at this module rather
#: than at eight string literals copied into another one.  Rewording a sentence below its
#: prefix is free.  Rewording the prefix itself now fails
#: ``tests/unit/test_cde_identification_contract.py``, where each constant is checked to
#: match exactly one assumption of the target that owns it, instead of silently
#: cancelling the substitution.
CONSISTENCY_PREFIX = "consistency:"
NO_CONFOUNDING_PREFIX = "no unmeasured confounding:"
TWO_ARM_POSITIVITY_PREFIX = "positivity: 0 < P(A = 1 | W) < 1"
CONDITIONING_EVENT_PREFIX = "the conditioning event"
REFERENCE_ONLY_POSITIVITY_PREFIX = "positivity is only needed"
MISSINGNESS_CAVEAT_PREFIX = "with delta=:"
INTERMEDIATE_CAVEAT_PREFIX = "with intermediate=:"
COMPLETE_OUTCOME_PREFIX = "the observed outcome is complete"

_POSITIVITY = (
    "positivity: 0 < P(A = 1 | W) < 1 almost surely, so both counterfactual "
    "means are supported by data at every covariate value",
)
_NO_INTERFERENCE = (
    "no interference: one unit's potential outcome does not depend on other units' "
    "treatment assignments",
)
_POINT_TREATMENT = (
    "consistency: Y = Y^a when A = a",
    *_NO_INTERFERENCE,
    "no unmeasured confounding: Y^a is independent of A given W",
    *_POSITIVITY,
)

#: The opening clause of every ``dr_condition`` whose mechanism half is the treatment
#: mechanism alone.  A design that declares a response mechanism or fixes an intermediate
#: makes that half a product, so :mod:`cleverly.study` writes its own opening clause in
#: place of this one and keeps whatever the registered sentence says after it.
DR_MECHANISM_HEAD = "consistent if either Qbar(A, W) or g(W) is consistent"

#: The clause a registered ``dr_condition`` writes when the mechanism half depends on
#: mechanisms the registry cannot see.  A study sees them, so :mod:`cleverly.study`
#: *resolves* this clause: it states the product the declared design needs and drops the
#: condition.  What a registered sentence says outside the clause is a fact about the
#: estimand rather than about the design -- the extra conditioning-event term ``att`` and
#: ``atc`` carry, and the projection note ``msm`` carries -- so a study keeps it.
#: ``test_a_narrowed_remainder_keeps_what_the_target_says_about_its_own``, in
#: ``tests/unit/test_causal_study.py``, reads each tail off this registry and pins that a
#: narrowed record still ends with it.
DR_DESIGN_CONDITIONAL_CLAUSE = (
    "; with delta= the mechanism half becomes the product g * P(Delta = 1 | A, W), and "
    "with intermediate= the product g * P(Z = z | A, W) * P(Delta = 1 | A, W)"
)

_MEAN_ID = Identification(
    assumptions=_POINT_TREATMENT,
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=DR_MECHANISM_HEAD + DR_DESIGN_CONDITIONAL_CLAUSE,
    references=("van der Laan & Rubin (2006)", "Gruber & van der Laan (2010)"),
)

_CONDITIONAL_ID = Identification(
    assumptions=(
        *_POINT_TREATMENT,
        "the conditioning event (having received the arm the effect is reported among) "
        "has positive probability, so the parameter is defined",
        "positivity is only needed at the reference arm within that population: the "
        "conditioning arm's own outcomes are already drawn from it and are not reweighted, "
        "so these estimands are sensitive to a probability of the reference arm near zero, "
        "and the automatic probability limits for them are a fixed 0.025 and 0.975 rather "
        "than the sample-size rule",
    ),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        DR_MECHANISM_HEAD + "; the influence curve carries an extra term for the "
        "randomness of the conditioning event"
    ),
    references=("van der Laan (2010)",),
)


_REGIME_ID = Identification(
    assumptions=(
        "consistency: Y = Y^a when A = a",
        *_NO_INTERFERENCE,
        "no unmeasured confounding: Y^a is independent of A given W",
        "positivity *for the regime*: g(a | W) > 0 wherever the regime assigns arm a "
        "with positive probability, a weaker requirement than positivity for every "
        "arm when the regime is deterministic, and a different one",
        "the regime is a known function of W: g* does not depend on the observed-data "
        "law, so the influence function carries no term for estimating it. An "
        "intervention defined *through* the estimated mechanism is a different "
        "parameter with a further term, and is ey_ipsi",
    ),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        DR_MECHANISM_HEAD + "; the mechanism half picks up P(Delta = 1 | A, W) and "
        "P(Z = z | A, W) as a product exactly as the arm-indexed means do"
    ),
    references=("Robins (2004)", "Diaz & van der Laan (2012)", "van der Laan (2013)"),
)


#: The learned-rule value.  Its assumptions are the conditions C1 to C6 of the
#: contract in ``docs/roadmap.md`` and ``docs/technical-reference/point-treatment-tmle.md``.
#: The data cannot confirm C2 to C4.  No assumption opens with the two-arm positivity
#: prefix, because a study binds that sentence to an arm scope and this target has none.
_LEARNED_RULE_ID = Identification(
    assumptions=(
        "consistency: Y = Y^a when A = a",
        *_NO_INTERFERENCE,
        "no unmeasured confounding: Y^a is independent of A given W",
        "the target is data-adaptive: it is a weighted average over the outer folds of the "
        "value of the rule learned on each fold's training rows, with weight 1/V under "
        "fold evaluation (cv_evaluation=True) and the fold's share of the rows, or of the "
        "weight mass under weights=, under the stacked report (cv_evaluation=False), so it "
        "depends on the realized split and on the fitted rules. It is not the value of one "
        "rule fitted on all rows, and it is not the value of the optimal rule",
        "C1, a bounded outcome: Y lies in [0, 1] after the declared transform, so a binary "
        "outcome or a continuous one with a declared q_bounds",
        "C2, strong positivity: g0(a | W) >= delta > 0 for every arm almost surely; "
        "g_bounds regularizes the fitted denominator only",
        "C3, a limiting rule: the fold curves converge in L2(P0) to the curve of one fixed "
        "rule d1 (van der Laan and Luedtke 2015, Theorem 6). It holds when the limit blip "
        "of the outcome learner, or the limit score of a declared rule learner, sits at "
        "its threshold on a set of probability zero, and it fails at an exceptional law "
        "with a consistent learner, where the interval can under-cover. With more than two "
        "arms the plug-in rule is the argmax of the outcome learner over the arms, and C3 "
        "asks that the limit's top two arms tie only on a set of probability zero (its "
        "best arm is unique almost surely), the package's own step: the sources are "
        "silent on multi-arm exceptional laws. For loss='ep' the limit score is the EP "
        "limit theta_1 over the declared modifiers, and C3 asks that theta_1(V) = 0 only on "
        "a set of probability zero. At a declared fixed size, least squares on the sieve "
        "converges to the projection of the blip onto that member's span, and because the "
        "EP risk is doubly robust it does so when either the inner outcome fit or the inner "
        "treatment fit is consistent. With the size chosen by cross-validation over a finite "
        "family (the default, sizes 1 to 6), theta_1 is the projection onto the largest "
        "member's span, the package's own step: the EP paper proves no limit for the "
        "selected size. A schedule reads the closure of the family under the EP paper's "
        "conditions, which the user judges, and a declared final learner carries no limit "
        "claim",
        "C4, the remainder: the mean over the folds of the double-robust remainder along "
        "each fold's rule is o_P(n^-1/2); alternatively, Corollary 3 requires Theorem 6 "
        "with g = g0, a negligible remainder-replacement error, and the remainder "
        "linearization in Equation (14). Under these conditions, a maximum-likelihood "
        "mechanism fit in a correctly specified model gives a conservative interval",
        "C5: no Donsker condition is needed, so the learners may be flexible",
        "C6: iid rows; or, under id=, iid clusters of bounded size whose number grows "
        "with n, with a fixed number of folds and at least 2 clusters in every validation "
        "fold; bounded observation weights under weights=, known and fixed, or declared "
        "estimated (weights_estimated=True), when the target is the value on the population "
        "the supplied weights describe and the interval treats them as fixed; beside "
        "weights=, supplied treatment_probabilities are read as the treatment mechanism of "
        "that population, g_w(a | W) = g0(a | W) E[w | a, W] / E[w | W], which equals the "
        "design probabilities g0 only when the weights depend on the covariates alone, so "
        "with weights that depend on the treatment or the outcome g is estimated; no missing "
        "outcomes; an intermediate Z only held at a level z, where the rules are learned from "
        "the outcome regression at (a, z) and the assumptions of the intermediate apply",
    ),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        "the remainder is the fold average of the product of the outcome-regression and "
        "mechanism errors along each fold's learned rule (C4); Corollary 3 requires "
        "Theorem 6 with g = g0, negligible remainder replacement, and Equation (14)'s "
        "linearization. Under these conditions, maximum-likelihood mechanism fits in "
        "a correctly specified model give a conservative interval"
    ),
    references=(
        "van der Laan & Luedtke (2015)",
        "Montoya, van der Laan, Skeem & Petersen (2023)",
        "Luedtke & van der Laan (2016)",
    ),
)

#: The value of the optimal rule (X11 (f)).  A fixed parameter, estimated by the TMLE of
#: the learned-rule value with the same setting, so the point and standard error are that fit's,
#: and the interval adds the allowance for regret (:mod:`cleverly.inference.regret`).
#: The source is van der Laan and Luedtke (2015), Section 7.2, last paragraph, with known g.
#: Estimated g is the package's step from the decomposition of the error into the shipped
#: learned-rule claim and the regret.  The compositions of X11 (f3) (weights, strata, an
#: intermediate held at a level, the in-sample fit) apply the same decomposition under the
#: setting's law, with Theorem 5 in place of Theorem 6 in sample.
_OPTIMAL_RULE_ID = Identification(
    assumptions=(
        "consistency: Y = Y^a when A = a",
        *_NO_INTERFERENCE,
        "no unmeasured confounding: Y^a is independent of A given W",
        "the target is a fixed parameter, the value Psi_d0(P0) = E Qbar0(d0(W), W) of the "
        "optimal rule d0(w) = argmax_a Qbar0(a, w). It depends neither on the split nor on "
        "the fitted rules. Under weights= it is the optimal value of the population the "
        "weights describe, Psi^w_d0w(P_w) = E_Pw Qbar_w(d0^w(W), W) with dP_w = w dP / E[w] "
        "and d0^w(w) = argmax_a Qbar_w(a, w), the optimum under P_w. It equals d0 when the "
        "weight does not depend on the outcome, and with a binary outcome also when it "
        "depends on the covariates and the outcome alone; it can differ when the weight "
        "depends jointly on the treatment and the outcome, or, with a continuous outcome, on "
        "the outcome; with strata= "
        "each stratum's estimate targets E0[Qbar0(d0(W), W) | S = s], the optimal value "
        "within the stratum, because S is a function of W and d0 restricted to the stratum "
        "is the stratum's optimal rule; with an intermediate Z held at a level z it is "
        "Psi^z_d0z = E0 Qbar0(d0^z(W), z, W) with d0^z(w) = argmax_a Qbar0(a, z, w), the "
        "best treatment with Z held at z. The estimator is the TMLE of the learned-rule "
        "value with the same setting, cross-validated or, under cross_fit=False, in "
        "sample, so the point and the interval are those of ey_learned_rule on the same "
        "fit, read as an estimate of another target",
        "C1, a bounded outcome: Y lies in [0, 1] after the declared transform, so a binary "
        "outcome or a continuous one with a declared q_bounds",
        "C2, strong positivity: g0(a | W) >= delta > 0 for every arm almost surely; "
        "g_bounds regularizes the fitted denominator only",
        "C3 with d1 = d0: the fold rules converge to the optimal rule itself, so the outcome "
        "learner, or the declared rule learner, is consistent for the blip. A learner whose "
        "limit rule d1 differs from d0 estimates the value of d1, at most Psi_d0, and the "
        "interval need not cover Psi_d0",
        "a non-exceptional law (van der Laan and Luedtke 2015, condition (5)): the blip "
        "Qbar0(1, W) - Qbar0(0, W) is 0 with probability zero, and with more than two arms "
        "the top two arms of Qbar0 tie with probability zero, the package's own step. At an "
        "exceptional law Psi_d0 is not pathwise differentiable, nothing is guaranteed, and "
        "the interval can under-cover; the online estimator of Luedtke and van der Laan "
        "(2016) that is valid there is X11 (f2b)",
        "the regret: the fold average of Psi_d0(P0) - Psi_dnv(P0), which is at least 0, is "
        "o_P(n^-1/2). Lemma 1 of van der Laan and Luedtke (2015) gives it under the margin "
        "condition P0(0 < |blip| <= t) <= C t^alpha (moment condition (6)) and the rates of "
        "Table 1 for the outcome regression or the rule learner. With more than two arms the "
        "margin is read on the gap between the top two arms, P0(0 < Qbar0(d0(W), W) - "
        "max_{a != d0(W)} Qbar0(a, W) <= t) <= C t^alpha, the package's own step, since "
        "Lemma 1 is a two-arm result. Under id= the regret condition is read with clusters "
        "as units, the package's step. For the plug-in rule these conditions read only the "
        "outcome regression. For a pseudo-outcome rule learner the blip estimate is built "
        "with g_n (or the known g), so its rate, and with it this condition, also depends "
        "on g_n",
        "C4, the remainder: the mean over the folds of the double-robust remainder along "
        "each fold's rule is o_P(n^-1/2); alternatively, Corollary 3 requires Theorem 6 "
        "with g = g0, a negligible remainder-replacement error, and the remainder "
        "linearization in Equation (14)",
        "estimated g: the error splits as (psi_n - psi_0n) + (psi_0n - Psi_d0), with psi_0n "
        "the learned-rule value. The first term is the learned-rule claim, which covers an "
        "estimated g under C4 or Corollary 3, and the second is the regret. For the plug-in "
        "rule the regret reads only the outcome regression; for a pseudo-outcome rule "
        "learner its rate also depends on g_n through the learner's pseudo-outcome. The "
        "source states the result with g known (Section 7.2), so an estimated g is the "
        "package's step",
        "C5: the cross-fitted fit needs no Donsker condition, so the learners may be "
        "flexible. The in-sample fit (cross_fit=False) estimates the value of the one rule "
        "d_n learned on every row and needs condition C5a of van der Laan and Luedtke "
        "(2015), Theorem 5: the curve D*(d_n, Qbar*_n, g_n) lies in a P0-Donsker class with "
        "probability tending to one, which a parametric learner gives and an adaptive "
        "learner need not. The regret then reads the full-sample rule d_n in place of the "
        "fold rules, under the same margin and rate conditions",
        "C6: iid rows; or, under id=, iid clusters of bounded size whose number grows with "
        "n, with a fixed number of folds and at least 2 clusters in every validation fold; "
        "bounded observation weights under weights=, known and fixed, or declared "
        "estimated (weights_estimated=True), when the target is the optimal value on the "
        "tilt the supplied weights define and the interval treats them as fixed, and the "
        "regret and its margin and rate conditions are read under P_w; beside weights=, "
        "supplied treatment_probabilities are read as the treatment mechanism of P_w, "
        "g_w(a | W) = g0(a | W) E[w | a, W] / E[w | W], which equals the design "
        "probabilities g0 only when the weights depend on the covariates alone, so with "
        "weights that depend on the treatment or the outcome g is estimated; baseline strata "
        "S = s(W), with the regret of each stratum at most the marginal regret over "
        "P0(S = s) and the margin read within the stratum, and the marginal estimate the "
        "share mixture of the stratum values; no missing outcomes; an intermediate Z only "
        "held at a level z, where the rules are learned from the outcome regression at "
        "(a, z), the assumptions of the intermediate apply, and C3, the non-exceptional "
        "law and the regret are read on the level's blip Qbar0(1, z, W) - Qbar0(0, z, W). "
        "With repeats above 1 the fit reports the mean of estimators of this one fixed "
        "parameter. Luedtke and van der Laan (2016), Section 5.1, warn that an average over "
        "swapped sample splits fails under nonregularity; that warning concerns the "
        "exceptional laws, where this target makes no claim",
    ),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        "the remainder is the fold average of the product of the outcome-regression and "
        "mechanism errors along each fold's learned rule (C4), and the regret of the fold "
        "rules is o_P(n^-1/2) under the margin and rate conditions of Lemma 1. For the plug-in "
        "rule these read only the outcome regression; for a pseudo-outcome rule learner the "
        "blip estimate is built with g_n (or the known g), so its rate also depends on g_n"
    ),
    references=(
        "van der Laan & Luedtke (2015)",
        "Luedtke & van der Laan (2016)",
    ),
)

#: The two items a contrast of a learned column with a known regime adds (X11 (c)).
_KNOWN_REGIME_CONTRAST_ITEMS = (
    "positivity for each known regime: g0(a | W) > 0 wherever the regime assigns arm a "
    "with positive probability, and each known regime is a known function of W",
    "joint asymptotic linearity: the learned-rule estimator (Theorem 6 or Corollary 3) "
    "and each known-regime estimator are asymptotically linear on the same folds, so "
    "the stack is jointly normal and the contrast's curve is the difference of the two "
    "curves. No source states the joint result; it is the package's step from the two "
    "marginal results",
)

_LEARNED_RULE_CONTRAST_ID = Identification(
    assumptions=(*_LEARNED_RULE_ID.assumptions, *_KNOWN_REGIME_CONTRAST_ITEMS),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        "the remainder of each side is as for its own estimand; on Corollary 3's route "
        "(g a maximum-likelihood fit in a correct model), if Corollary 3's D_g term is the "
        "projection of D_j on the mechanism's tangent space, each true curve is D_j minus "
        "that projection, the projection is linear, and the contrast's variance from "
        "D_L - D_K would be conservative; that form of D_g is not checked (X11 (c)). "
        "Against a natural course (NaturalCourse()), whose mean reads no g, that argument does "
        "not apply: the true curve is (D_L - P) - D_N, P the projection of D_L, so the "
        "reported variance of D_L - D_N exceeds the true one by Var(P) - 2 Cov(D_N, P), which "
        "takes either sign; the interval is exact when Qbar is consistent or g is declared, "
        "and no conservativeness result holds otherwise"
    ),
    references=_LEARNED_RULE_ID.references,
)

#: The contrast of the value of the optimal rule with each known regime (X11 (f3)).  The
#: estimator is the learned-rule contrast ``ate_learned_rule``; only the target and the
#: regret item differ.
_OPTIMAL_RULE_CONTRAST_ID = Identification(
    assumptions=(
        *_OPTIMAL_RULE_ID.assumptions,
        *_KNOWN_REGIME_CONTRAST_ITEMS,
        "the regret of the contrast: the target is Psi_d0 - Psi_dk for each known regime "
        "d_k (Psi_dk - Psi_d0 when reference= names the learned rule), and the error of the "
        "estimate is the error of the learned-rule contrast minus the regret of the learned "
        "rules, because the known regime's value carries no regret. The interval covers "
        "the contrast exactly where the regret item above makes the regret o_P(n^-1/2)",
    ),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        "the remainder of each side is as for its own estimand, and the optimal side adds "
        "the regret of the learned rules, o_P(n^-1/2) under the margin and rate conditions "
        "of Lemma 1; the known side carries none"
    ),
    references=_OPTIMAL_RULE_ID.references,
)

#: The natural course declared beside a learned rule (``ey_natural_course``), the estimand of
#: ``ey_obs`` on the learned-rule axis.  It reads the observed law alone.
_NATURAL_COURSE_ID = Identification(
    assumptions=(
        "none beyond the observed law: E[Y] is a functional of the observed distribution; a "
        "learned-rule fit refuses missing outcomes, so every outcome is observed",
        "its contrast with the learned rule reads Y under the observed treatment as current "
        "practice, E[Y^{g0}] = E[Y], under consistency, beside the learned-rule conditions",
    ),
    # The nuisances of the fit that reports it, whose learned column needs both; the mean
    # itself reads neither, as dr_condition says.
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        "none: the mean is empirical and reads no nuisance. Its contrast's interval is exact "
        "when Qbar is consistent or g is declared; with a misspecified Qbar and a "
        "maximum-likelihood g the reported variance exceeds the true one by "
        "Var(P) - 2 Cov(D_N, P), P the projection of the learned curve on the mechanism's "
        "tangent space, which takes either sign, so no conservativeness result holds"
    ),
    references=_LEARNED_RULE_ID.references,
)

_IPSI_ID = Identification(
    assumptions=(
        "consistency: Y = Y^a when A = a",
        *_NO_INTERFERENCE,
        "no unmeasured confounding: Y^a is independent of A given W",
        "*no positivity assumption*: the clever covariate is delta_a/D at level a with "
        "D = sum_b delta_b*g_b (delta_a = delta and D = delta*g + 1 - g for A=1 and 1/D "
        "for A=0 on two levels), so it lies between min(delta)/max(delta) and "
        "max(delta)/min(delta) however small g is. This is the estimand's reason for "
        "existing, not an oversight in the list",
        "the intervention is a functional of the observed-data law: q_delta is built "
        "out of g, so the influence function carries a term for the pathwise derivative "
        "through it and the estimator updates the fitted treatment mechanism as well as Qbar",
    ),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        "NOT doubly robust, and the only target here that is not: g appears in the "
        "estimand itself, so every term of the second-order remainder carries "
        "(ghat - g0) as a factor. The remainder vanishes identically when the mechanism "
        "is consistent whatever Qbar does, and no accuracy in Qbar rescues an "
        "inconsistent mechanism; there the remainder is "
        "E[(mhat - m0)(Dhat - D0)/Dhat] with m the tilted mean and D = sum_b delta_b*g_b, "
        "which on two levels with Qbar correct is "
        "(delta - 1) delta E[(g0 - ghat)^2 (Qbar(1,W) - Qbar(0,W)) / (D0 Dhat^2)], "
        "second order but not zero. Read the interval as conditional on g being right. "
        "With delta= even that is not sufficient: the remainder gains a cross term in the "
        "error of the product g*pi, so it needs g right AND one of pi, Qbar right"
    ),
    references=("Kennedy (2019)",),
)


#: The two readings of the point policy functional (X40 part (d)).  Díaz, Williams, Hoffman
#: and Schenck (2023), Theorem 1: under strong sequential randomization (Assumption 3) the
#: functional is the policy effect, and under standard sequential randomization (Assumption
#: 2) it is the mean under the stochastic intervention that draws the dose from the law of
#: d(A, W).  At one node Assumption 3 has no later dose, so it reduces to Assumption 2, and
#: the two readings rest on one exchangeability assumption.
_ONE_NODE = (
    "at one node the strong and the standard sequential randomization coincide: Díaz, "
    "Williams, Hoffman & Schenck (2023), Assumption 3, has no later dose, so it reduces to "
    "Assumption 2"
)
_POLICY_INTERPRETATIONS = (
    Interpretation(
        label="modified treatment policy effect",
        meaning="the mean outcome had each unit's own dose a been replaced by d(a, w)",
        assumptions=(
            "strong sequential randomization: Y^b is independent of A given W for every "
            "dose b, so every common cause of the dose and the outcome is in W (the strong "
            f"exchangeability of Williams & Díaz 2025); {_ONE_NODE}",
        ),
        references=(
            "Diaz, Williams, Hoffman & Schenck (2023), Theorem 1 (ii) and Assumption 3",
            "Williams & Díaz (2025)",
        ),
    ),
    Interpretation(
        label="stochastic intervention (LMTP-SI)",
        meaning=(
            "the mean outcome had each unit's dose been drawn from the law of d(A, W) "
            "given its covariates"
        ),
        assumptions=(
            "standard sequential randomization: the dose and the outcome have no common "
            f"cause outside W; {_ONE_NODE}",
        ),
        references=("Diaz, Williams, Hoffman & Schenck (2023), Theorem 1 (i) and Assumption 2",),
    ),
)

_POLICY_ID = Identification(
    assumptions=(
        "consistency: Y = Y^a when A = a",
        *_NO_INTERFERENCE,
        "no unmeasured confounding: Y^a is independent of A given W",
        "positivity *for the assigned dose*: g(d(a, w) | w) > 0 wherever g(a | w) > 0, so "
        "the dose the policy assigns is one the data have seen at that covariate value. "
        "The policy must preserve conditional treatment support. An upper cap alone "
        "does not ensure this for negative shifts or support gaps. The fit warns when "
        "assigned doses leave the observed range in either direction. "
        "check_policy_support reports estimated zero density at assigned doses; "
        "it does not establish true conditional support or identification",
        "the policy is a known function of (A, W), and of a randomizer of known law when "
        "it is randomized: d does not depend on the observed-data law, so the influence "
        "function carries no term for estimating it. A cap read from the data is a "
        "declared tuner with a declared target instead: the population "
        "target adds the tuner's term to the curve, and the fold-average target fits each "
        "fold's map on its training rows. cap= is never defaulted to max(A)",
        "on a continuous treatment, d is piecewise smooth invertible (Diaz, Williams, "
        "Hoffman & Schenck 2023, Assumption 4): a policy that maps an interval to one dose "
        "is not pathwise differentiable and is refused",
        "with delta=: missingness at random given (A, W), and positivity for it *at the "
        "assigned dose*: P(Delta = 1 | A = d(a, w), W = w) > 0, not only at the dose "
        "observed. The final update of Qbar is a function of the dose, so obtaining "
        "Qbar*(d(A, W), W) reads the mechanism where the policy sends the unit",
        "with intermediate=: the same two statements for P(Z = z | A, W), plus that Delta "
        "is not caused by Z, the assumption missingness_design() states for an arm",
    ),
    required_nuisances=(OUTCOME_REGRESSION, "treatment_density"),
    dr_condition=(
        "consistent if either Qbar(A, W) or the treatment mechanism g(a | W) is "
        "consistent; the mechanism half is the ratio g^d(a | W) / g(a | W) of the density "
        "the policy induces to the observed one, so its error is the error in that ratio "
        "rather than in a probability. With delta= that half becomes the *product* of the "
        "ratio and P(Delta = 1 | A, W), and with intermediate= the ratio times "
        "P(Z = z | A, W) * P(Delta = 1 | A, W); so it is Qbar right OR the whole "
        "product right, exactly as on the arm path, and not either mechanism alone"
    ),
    references=(
        "Diaz & van der Laan (2012)",
        "Haneuse & Rotnitzky (2013)",
        "Diaz, Williams, Hoffman & Schenck (2023)",
    ),
    interpretations=_POLICY_INTERPRETATIONS,
)


_RR_TILT_ID = Identification(
    assumptions=(
        "consistency: Y = Y^a when A = a",
        *_NO_INTERFERENCE,
        "no unmeasured confounding: Y^a is independent of A given W",
        "positivity for the treated arm wherever the tilt keeps it: g(1 | w) > 0 where the "
        "risk ratio is below one, and g(0 | w) > 0 where it is above one",
        "the tilt draws a two-point randomizer of known law, independent of everything else, "
        "so the policy does not depend on the observed-data law (Hoffman et al. 2024, "
        "Example 8): its g enters only the estimator's update covariate, not the estimand",
    ),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        "consistent if either Qbar(A, W) or the treatment mechanism g(a | W) is consistent: "
        "the policy's law does not depend on P, so the remainder is a product of the two "
        "errors, as for every modified treatment policy. This is the difference from the "
        "odds-ratio tilt ey_ipsi, whose intervention is built out of g"
    ),
    references=("Hoffman et al. (2024)", "Diaz, Williams, Hoffman & Schenck (2023)"),
)


_MSM_ID = Identification(
    assumptions=(
        *_POINT_TREATMENT,
        "the working model and its weights are known functions of (a, V): neither phi "
        "nor h depends on the observed-data law, so the influence function carries no "
        "term for estimating them",
        "the weighted Gram matrix is invertible, so the projection is a single "
        "coefficient vector rather than a set of them",
    ),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        DR_MECHANISM_HEAD + ", exactly as for the arm-indexed means; beta is a smooth "
        "function of them and of nothing else. Note this says nothing about the working "
        "model being correct: beta is defined as a projection, so it is the same "
        "functional either way"
    ),
    references=(
        "Neugebauer & van der Laan (2007)",
        "van der Laan & Rose (2011), chapter 12",
    ),
)

#: The projection of a conditional contrast onto a declared basis of the modifiers
#: (``docs/technical-reference/conditional-effects.md``, Identification).  The positivity
#: sentence names the two compared arms and does not open with the two-arm prefix, which a
#: study would rebind to every arm.
_CONDITIONAL_CONTRAST_ID = Identification(
    assumptions=(
        "consistency: Y = Y^a when A = a",
        *_NO_INTERFERENCE,
        "no unmeasured confounding: Y^a is independent of A given W",
        "the modifiers V are adjustment columns: E[Y^t - Y^r | V] = E[tau(W) | V] with "
        "tau(W) = E[Y | A = t, W] - E[Y | A = r, W] only when V is part of W",
        "the working model is a known function of the modifiers: the basis phi(V), its "
        "domains, knots and levels are fixed before the fit, so the influence curve "
        "carries no term for estimating them",
        "the Gram matrix E[phi(V) phi(V)'] is invertible, so the projection is one "
        "coefficient vector",
        "C1, a bounded outcome: Y lies in a declared [a, b], a binary outcome or a continuous "
        "one with q_bounds; the log ratio also needs a = 0 and E[Y | A = a, W] > 0 for both "
        "compared arms",
        "C2, strong positivity for the compared arms: g(t | W) and g(r | W) are bounded "
        "away from 0 almost surely; g_bounds regularizes the fitted denominator only",
    ),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        DR_MECHANISM_HEAD + ", and the interval holds only when both converge at the "
        "product rate: the remainder is M^-1 P0[phi(V) sum_a s_a (g0 Pi0 - gn Pin)(a, W) / "
        "(gn Pin)(a, W) (Qbar0 - Qbar*)(a, W)], with Pi = 1 when every outcome is observed, "
        "a product of the two errors with no term first order in "
        "either; beta is a projection, so the working model need not be correct"
        + DR_DESIGN_CONDITIONAL_CLAUSE
    ),
    references=(
        "van der Laan, Carone & Luedtke (2024; v2 2026), arXiv:2402.01972v2 (preprint)",
        "Zheng & van der Laan (2011)",
    ),
)

_POPULATION_INTERVENTION_ID = Identification(
    assumptions=(
        *_POINT_TREATMENT,
        "the observed outcome is complete; under missingness at random the natural-course "
        "mean needs an additional outcome/missingness score equation",
    ),
    required_nuisances=(OUTCOME_REGRESSION, TREATMENT_MECHANISM),
    dr_condition=(
        "the intervention mean is consistent if either Qbar(A, W) or g(W) is consistent; "
        "the complete-data natural-course mean is empirical and needs neither nuisance"
    ),
    references=("Díaz Muñoz & van der Laan (2012)",),
)


def _ey(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y(a)]`` for every arm, always named with its label.

    The arm-general counterpart of ``ey1`` / ``ey0``, which name the two arms of a binary
    fit and cannot name a third.  Deliberately *not* collapsed to a bare stem on two
    arms: the names have to stay distinct from each other, and ``ey1`` / ``ey0`` are what
    a two-armed report uses anyway.
    """
    return [
        ctx.finish(
            parameter_name("ey", arm=ctx.label(arm)),
            mean.psi,
            mean.influence_curve,
            "level",
            reads=(arm,),
        )
        for arm, mean in sorted(ctx.means.items())
    ]


def _ey1(ctx: TargetContext) -> list[ParameterEstimate]:
    mean = ctx.means[1.0]
    return [ctx.finish("ey1", mean.psi, mean.influence_curve, "level", reads=(1.0,))]


def _ey0(ctx: TargetContext) -> list[ParameterEstimate]:
    mean = ctx.means[0.0]
    return [ctx.finish("ey0", mean.psi, mean.influence_curve, "level", reads=(0.0,))]


def _ey_obs(ctx: TargetContext) -> list[ParameterEstimate]:
    r"""The natural-course mean :math:`E[Y]`."""
    mean = ctx.observed_mean
    return [ctx.finish("ey_obs", mean.psi, mean.influence_curve, "level", reads=())]


def _par(ctx: TargetContext) -> list[ParameterEstimate]:
    r""":math:`E[Y] - E[Y^{a_0}]`, with ``reference=`` selecting :math:`a_0`."""
    observed = ctx.observed_mean
    intervention = ctx.means[ctx.reference]
    name = ctx.name_for("par", ctx.reference)
    return [
        replace(
            ctx.finish(
                name,
                observed.psi - intervention.psi,
                observed.influence_curve - intervention.influence_curve,
                "difference",
                reads=(ctx.reference,),
            ),
            skew_interval=True,
        )
    ]


def _paf(ctx: TargetContext) -> list[ParameterEstimate]:
    r""":math:`1 - E[Y^{a_0}]/E[Y]`, on its own identity inference scale."""
    observed = ctx.observed_mean
    intervention = ctx.means[ctx.reference]
    if observed.psi <= 0.0:
        # A DataError is a ValueError, so a fold-evaluated fit still drops the fold through
        # ``drop_undefined`` (``undefined_when`` below).
        raise DataError(
            f"paf is undefined: the observed outcome risk E[Y] is {observed.psi:g}, and the "
            "attributable fraction 1 - E[Y^a0]/E[Y] divides by it. Report the attributable "
            "risk PopulationAttributableRisk() instead, which is defined at zero risk."
        )
    psi = 1.0 - intervention.psi / observed.psi
    curve = (
        -intervention.influence_curve / observed.psi
        + intervention.psi * observed.influence_curve / observed.psi**2
    )
    return [
        replace(
            ctx.finish_unscaled(
                ctx.name_for("paf", ctx.reference), psi, curve, "fraction", reads=(ctx.reference,)
            ),
            skew_interval=True,
        )
    ]


def _difference_against_reference(ctx: TargetContext, stem: str) -> list[ParameterEstimate]:
    """``E[Y(a)] - E[Y(ref)]``, once per non-reference arm -- or regime.

    Shared by ``ate`` and ``ate_regime``, which are the same functional of whatever
    :attr:`~cleverly.targets.TargetContext.means` is keyed by.  The stem is a parameter
    rather than a constant only because a reported name has to say which of the two it
    came from; see :data:`BUILTIN_TARGETS`.
    """
    reference = ctx.means[ctx.reference]
    return [
        ctx.finish(
            ctx.name_for(stem, arm, versus=ctx.reference),
            ctx.means[arm].psi - reference.psi,
            ctx.means[arm].influence_curve - reference.influence_curve,
            "difference",
            reads=(arm, ctx.reference),
        )
        for arm in ctx.contrast_arms
    ]


def _level_per_code(ctx: TargetContext, stem: str) -> list[ParameterEstimate]:
    """``E[Y^{g}]`` for every code the fit's means are keyed by.

    The level-side counterpart of :func:`_difference_against_reference`, and shared by
    ``ey_regime``, ``ey_ipsi`` and ``ey_policy`` for the same reason: they are the same
    functional of whatever :attr:`~cleverly.targets.TargetContext.means` is keyed by, and
    what differs is one level down, in which mean function that property calls.  The stem
    is a parameter only because a reported name has to say which axis it came from.
    """
    return [
        ctx.finish(
            parameter_name(stem, arm=ctx.label(code)),
            mean.psi,
            mean.influence_curve,
            "level",
            reads=(code,),
        )
        for code, mean in sorted(ctx.means.items())
    ]


def _ate(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y(a)] - E[Y(ref)]``, once per non-reference arm."""
    return _difference_against_reference(ctx, "ate")


def _ey_regime(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^{g*}]`` for every declared regime."""
    return _level_per_code(ctx, "ey_regime")


def _ate_regime(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^{g*}] - E[Y^{g*_ref}]``, once per non-reference regime."""
    return _difference_against_reference(ctx, "ate_regime")


#: The regime code of the learned rule in a learned-rule fit's regime set.  The known
#: regimes of ``interventions=`` follow it, at codes ``1`` to ``K`` (X11 (c)).
LEARNED_RULE_CODE = 0.0


def _ey_learned_rule(ctx: TargetContext) -> list[ParameterEstimate]:
    """The fold-average value of the rule learned inside each training fold.

    On the fold-evaluated fit, ``ctx`` is one validation fold, and the context's regime
    density is that fold's own one-hot rule.  The regime mean of that density is the fold
    plug-in, and the estimator averages the folds with weight ``1/V``.  The learned rule
    is code ``0``, and a known regime declared beside it is reported by
    ``ey_known_regime``.
    """
    mean = ctx.means[LEARNED_RULE_CODE]
    return [
        ctx.finish(
            parameter_name("ey_learned_rule", arm=ctx.label(LEARNED_RULE_CODE)),
            mean.psi,
            mean.influence_curve,
            "level",
            reads=(LEARNED_RULE_CODE,),
            folds=ctx.fold_transfer,
        )
    ]


def _ey_optimal_rule(ctx: TargetContext) -> list[ParameterEstimate]:
    """The value of the optimal rule, estimated by the learned-rule fit (X11 (f)).

    The arithmetic is :func:`_ey_learned_rule`'s: the regime mean of the learned column,
    under the fit's report.  Only the target differs, :math:`\\Psi_{d_0}(P_0)` in place
    of the fold average of the learned rules' values, and so does the reported name.  The
    upper end of its interval allows for the regret of the learned rules (X331).
    """
    mean = ctx.means[LEARNED_RULE_CODE]
    return [
        ctx.finish(
            parameter_name("ey_optimal_rule", arm=ctx.label(LEARNED_RULE_CODE)),
            mean.psi,
            mean.influence_curve,
            "level",
            reads=(LEARNED_RULE_CODE,),
            regret=_optimal_regret(ctx),
            folds=ctx.fold_transfer,
        )
    ]


def _optimal_regret(ctx: TargetContext) -> RegretAllowance | None:
    """The allowance of the optimal value on the rows of ``ctx``, or ``None`` with no estimate."""
    if ctx.fold_spread is None:
        return None
    regret, unsettled = regret_estimate(ctx.fold_spread, ctx.weights)
    return RegretAllowance(below=0.0, above=regret, unsettled=unsettled)


def _ey_known_regime(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^{g*}]`` for every known regime declared beside a learned rule (X11 (c)).

    The known regimes are codes ``1`` to ``K`` of the learned-rule fit's regime set, on
    the folds of the learned rule.  A fit without ``interventions=`` has none, and its
    estimand list never holds this target.
    """
    return [
        ctx.finish(
            parameter_name("ey_known_regime", arm=ctx.label(code)),
            mean.psi,
            mean.influence_curve,
            "level",
            reads=(code,),
        )
        for code, mean in sorted(ctx.means.items())
        if code != LEARNED_RULE_CODE
    ]


def _ey_natural_course(ctx: TargetContext) -> list[ParameterEstimate]:
    r"""``E[Y]``, the natural course declared beside a learned rule.

    The estimand of ``ey_obs``, on the learned-rule axis.  The mean is
    :attr:`~cleverly.targets.TargetContext.observed_mean` of the context's rows, so a
    fold-evaluated fit averages the fold means :math:`\bar Y_v` with weight ``1/V`` and its
    curve is :math:`Y - \bar Y_{v(i)}`, and a stacked fit reports :math:`\bar Y`.  It
    reads no regime column and no fluctuation.  A fit without a natural course has none.
    """
    label = ctx.learned_natural_course
    if label is None:
        return []
    mean = ctx.observed_mean
    return [
        ctx.finish(
            parameter_name("ey_natural_course", arm=label),
            mean.psi,
            mean.influence_curve,
            "level",
            reads=(),
        )
    ]


def _ate_learned_rule(ctx: TargetContext) -> list[ParameterEstimate]:
    r"""The learned-rule value against each known regime, one contrast each (X11 (c)).

    By default each contrast is :math:`\tilde\psi_{0n} - \Psi_K(P_0)`, the learned rule
    minus the known regime :math:`K`.  ``reference=`` naming the learned rule makes the
    regime set's reference code ``0``, and each contrast is then
    :math:`\Psi_K(P_0) - \tilde\psi_{0n}`, with the same curve up to sign.  Every contrast
    reads the learned rule, so a contrast of two known regimes is never reported here.
    """
    return _learned_column_contrasts(ctx, "ate_learned_rule")


def _ate_optimal_rule(ctx: TargetContext) -> list[ParameterEstimate]:
    r"""The value of the optimal rule against each known regime (X11 (f3)).

    The arithmetic is :func:`_ate_learned_rule`'s, the learned column minus each known
    regime.  Only the target differs, :math:`\Psi_{d_0} - \Psi_K(P_0)` in place of
    :math:`\tilde\psi_{0n} - \Psi_K(P_0)`, and so does the reported name.  The interval allows
    for the regret of the learned rules on the side the optimal value lies on (X331).
    """
    return _learned_column_contrasts(ctx, "ate_optimal_rule", _optimal_regret(ctx))


def _learned_column_contrasts(
    ctx: TargetContext, stem: str, regret: RegretAllowance | None = None
) -> list[ParameterEstimate]:
    """The learned column against each comparator, under ``stem``, with the sign of ``ctx``.

    The known regimes come first, in code order, then the natural course, whose contrast
    reads the learned column only and takes its sign from
    :attr:`~cleverly.targets.TargetContext.natural_course_flip`.  ``regret`` is the allowance of
    the learned column's own value; each contrast takes it with the sign the column has there.
    """
    learned = ctx.means[LEARNED_RULE_CODE]
    flip = ctx.reference == LEARNED_RULE_CODE
    out = []
    for code, known in sorted(ctx.means.items()):
        if code == LEARNED_RULE_CODE:
            continue
        first, second = (known, learned) if flip else (learned, known)
        arm, versus = (code, LEARNED_RULE_CODE) if flip else (LEARNED_RULE_CODE, code)
        out.append(
            ctx.finish(
                parameter_name(stem, arm=ctx.label(arm), versus=ctx.label(versus)),
                first.psi - second.psi,
                first.influence_curve - second.influence_curve,
                "difference",
                reads=(arm, versus),
                regret=combined_regret([regret], [-1.0 if flip else 1.0]),
                folds=_contrast_folds(ctx, -1.0 if flip else 1.0, first, second),
            )
        )
    label = ctx.learned_natural_course
    if label is not None:
        natural = ctx.observed_mean
        rule = ctx.label(LEARNED_RULE_CODE)
        if ctx.natural_course_flip:
            first, second, named = natural, learned, (label, rule)
        else:
            first, second, named = learned, natural, (rule, label)
        out.append(
            ctx.finish(
                parameter_name(stem, arm=named[0], versus=named[1]),
                first.psi - second.psi,
                first.influence_curve - second.influence_curve,
                "difference",
                reads=(LEARNED_RULE_CODE,),
                regret=combined_regret([regret], [-1.0 if ctx.natural_course_flip else 1.0]),
                folds=_contrast_folds(ctx, -1.0 if ctx.natural_course_flip else 1.0, first, second),
            )
        )
    return out


def _contrast_folds(
    ctx: TargetContext, sign: float, first: ArmMean, second: ArmMean
) -> FoldTransfer | None:
    """The covariance between folds of the learned column's contrast, with its ``sign``.

    The comparator reads no learned rule, so it adds nothing. The curve variances of the two
    means set the scale on which the contrast's own curve variance reads as 0
    (:attr:`~cleverly.inference.fold_covariance.FoldTransfer.dropped`).
    """
    if ctx.fold_transfer is None:
        return None
    spread = sum(
        influence_variance(
            unscale(mean.psi, mean.influence_curve, ctx.scaler, "level")[1],
            positive_count=int(np.count_nonzero(ctx.weights)),
        )
        for mean in (first, second)
    )
    return replace(ctx.fold_transfer.scaled(sign), reference_variance=float(spread))


def _ey_ipsi(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^{q_delta}]`` for every declared tilt of the treatment mechanism."""
    return _level_per_code(ctx, "ey_ipsi")


def _ate_ipsi(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^{q_delta}] - E[Y^{q_ref}]``, once per non-reference tilt."""
    return _difference_against_reference(ctx, "ate_ipsi")


def _ey_rr_tilt(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^{d_delta}]`` for every declared risk-ratio tilt."""
    return _level_per_code(ctx, "ey_rr_tilt")


def _ate_rr_tilt(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^{d_delta}] - E[Y^{d_ref}]``, once per non-reference risk-ratio tilt."""
    return _difference_against_reference(ctx, "ate_rr_tilt")


def _ey_policy(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^{d}]`` for every declared modified treatment policy.

    The same shape as :func:`_ey_regime` because a policy is another thing
    :attr:`~cleverly.targets.TargetContext.means` can be keyed by.  What differs is one
    level down, in which mean function that property calls -- see its docstring.
    """
    return _level_per_code(ctx, "ey_policy")


def _ate_policy(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^{d}] - E[Y^{d_ref}]``, once per non-reference shift.

    The reference is usually the natural course (``delta=0``), which makes this the
    *effect* of shifting rather than a contrast of two policies -- but it is whichever
    shift the fit declared as reference, exactly as for arms and regimes.
    """
    return _difference_against_reference(ctx, "ate_policy")


def _msm(ctx: TargetContext) -> list[ParameterEstimate]:
    """One coefficient of the declared working model per term.

    :meth:`~cleverly.targets.TargetContext.finish_unscaled` rather than ``finish``,
    because a coefficient vector has no single scale to map back with and the projection
    was therefore solved on the outcome's own scale --
    :func:`~cleverly.inference.influence.msm_coefficients` sets out why.

    The declared ``scale`` is ``"level"`` for every coefficient, which is a statement
    about *inference* and not about the mapping back: a Wald interval on the coefficient
    itself, with no log transform.  That is right for a slope as much as for an intercept.
    """
    return [
        ctx.finish_unscaled(
            parameter_name("msm", arm=ctx.label(code)),
            coefficient.psi,
            coefficient.influence_curve,
            "level",
            reads=(code,),
            score_offset=coefficient.offset,
            deciding=coefficient.deciding,
        )
        for code, coefficient in sorted(ctx.means.items())
    ]


def _projection(stem: str) -> Callable[[TargetContext], list[ParameterEstimate]]:
    """One coefficient of a conditional contrast's projection per basis term.

    The coefficients are on the outcome's own scale already
    (:func:`~cleverly.inference.influence.effect_modification_coefficients`), so they are
    finished with :meth:`~cleverly.targets.TargetContext.finish_unscaled` and a Wald
    interval on the coefficient itself.
    """

    def build(ctx: TargetContext) -> list[ParameterEstimate]:
        return [
            ctx.finish_unscaled(
                parameter_name(stem, arm=ctx.label(code)),
                coefficient.psi,
                coefficient.influence_curve,
                "level",
                reads=(code,),
                score_offset=coefficient.offset,
                deciding=coefficient.deciding,
            )
            for code, coefficient in sorted(ctx.means.items())
        ]

    return build


def _ratio_contrasts(
    ctx: TargetContext,
    stem: str,
    influence: Callable[[float, FloatArray, float, FloatArray], tuple[float, FloatArray]],
) -> list[ParameterEstimate]:
    """Build a ratio family from its log-scale influence transformation."""
    static_rr = (
        stem == "rr"
        and ctx.cluster is None
        and ctx.regimes is None
        and ctx.policies is None
        and ctx.incremental is None
        and ctx.msm_design is None
        and ctx.effect_modification is None
    )
    reference = ctx.means[ctx.reference]
    out: list[ParameterEstimate] = []
    for arm in ctx.contrast_arms:
        mean = ctx.means[arm]
        log_psi, ic = influence(
            mean.psi, mean.influence_curve, reference.psi, reference.influence_curve
        )
        out.append(
            ctx.finish(
                ctx.name_for(stem, arm, versus=ctx.reference),
                float(np.exp(log_psi)),
                ic,
                "ratio",
                log_psi=log_psi,
                reads=(arm, ctx.reference),
            )
        )
        if static_rr:
            out[-1] = replace(out[-1], _static_rr=True)
    return out


def _rr(ctx: TargetContext) -> list[ParameterEstimate]:
    return _ratio_contrasts(ctx, "rr", log_ratio_influence)


def _or(ctx: TargetContext) -> list[ParameterEstimate]:
    return _ratio_contrasts(ctx, "or", log_odds_ratio_influence)


def _conditional(ctx: TargetContext, stem: str) -> list[ParameterEstimate]:
    """``E[Y^a - Y^r | A = c]``, once per non-reference arm.

    Shared by ``att`` and ``atc``, which differ only in the population ``c`` they
    condition on -- and that is a property of the *group*, so the estimate function is
    chosen by the stem and the arithmetic stays in
    :mod:`cleverly.inference.influence` beside its Gateaux test.

    The names collapse to the bare ``"att"`` / ``"atc"`` on a binary treatment, where
    there is one contrast and the historical short names are unambiguous.
    """
    estimate = att_estimate if stem == "att" else atc_estimate

    def effects_on(submodel: Submodel) -> dict[float, ArmMean]:
        return estimate(
            ctx.scaled,
            ctx.targeted,
            submodel,
            ctx.treatment,
            ctx.weights,
            ctx.observed,
            reference=ctx.reference,
            known_score=ctx.known_score,
        )

    effects = effects_on(ctx.submodel)
    for arm in effects:
        ctx.outcome_arms[ctx.name_for(stem, arm, versus=ctx.reference)] = frozenset(
            (arm, ctx.reference)
        )
    raw = None if ctx.raw_submodel is None else effects_on(ctx.raw_submodel)
    return [
        ctx.finish(
            ctx.name_for(stem, arm, versus=ctx.reference),
            effect.psi,
            effect.influence_curve
            if raw is None
            else ctx.aligned(effect.influence_curve, raw[arm].influence_curve),
            "difference",
        )
        for arm, effect in sorted(effects.items())
    ]


def _att(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^a - Y^r | A = a]``: the effect among the units that received ``a``."""
    return _conditional(ctx, "att")


def _atc(ctx: TargetContext) -> list[ParameterEstimate]:
    """``E[Y^a - Y^r | A = r]``: the same contrasts among the reference arm's units."""
    return _conditional(ctx, "atc")


#: In report order.
BUILTIN_TARGETS: tuple[Target, ...] = (
    Target(
        name="ate",
        bounded="difference",
        group="mean",
        scale="difference",
        build=_ate,
        identification=_MEAN_ID,
        in_default_set=True,
        description="average treatment effect, E[Y^1] - E[Y^0]",
    ),
    Target(
        name="att",
        bounded="difference",
        group="att",
        scale="difference",
        build=_att,
        identification=_CONDITIONAL_ID,
        in_default_set=True,
        default_arms="binary",
        undefined_when="the sample contains no units in the conditioning arm",
        description=(
            "average treatment effect on the treated, E[Y^1 - Y^0 | A = 1], and with "
            "more arms, E[Y^a - Y^ref | A = a] once per non-reference arm"
        ),
    ),
    Target(
        name="atc",
        bounded="difference",
        group="atc",
        scale="difference",
        build=_atc,
        identification=_CONDITIONAL_ID,
        in_default_set=True,
        default_arms="binary",
        undefined_when="the sample contains no units in the reference arm",
        description=(
            "average treatment effect on the controls, E[Y^1 - Y^0 | A = 0], and with "
            "more arms, E[Y^a - Y^ref | A = ref] once per non-reference arm"
        ),
    ),
    Target(
        name="ey",
        bounded="mean",
        group="mean",
        scale="level",
        build=_ey,
        identification=_MEAN_ID,
        in_default_set=True,
        default_arms="multi",
        description="counterfactual mean under each arm, E[Y^a]",
    ),
    Target(
        name="ey1",
        bounded="mean",
        group="mean",
        scale="level",
        build=_ey1,
        identification=_MEAN_ID,
        requires_binary_treatment=True,
        in_default_set=True,
        description="counterfactual mean under treatment, E[Y^1]",
    ),
    Target(
        name="ey0",
        bounded="mean",
        group="mean",
        scale="level",
        build=_ey0,
        identification=_MEAN_ID,
        requires_binary_treatment=True,
        in_default_set=True,
        description="counterfactual mean under control, E[Y^0]",
    ),
    Target(
        name="ey_obs",
        bounded="mean",
        group="mean",
        scale="level",
        build=_ey_obs,
        identification=_POPULATION_INTERVENTION_ID,
        description="natural-course outcome mean, E[Y]",
    ),
    Target(
        name="par",
        bounded="difference",
        group="mean",
        scale="difference",
        build=_par,
        identification=_POPULATION_INTERVENTION_ID,
        description="population attributable risk, E[Y] - E[Y^reference]",
    ),
    Target(
        name="paf",
        group="mean",
        scale="fraction",
        build=_paf,
        identification=_POPULATION_INTERVENTION_ID,
        requires_family="binomial",
        undefined_when="the observed outcome risk is zero, leaving the fraction undefined",
        description="population attributable fraction, 1 - E[Y^reference] / E[Y]",
    ),
    Target(
        name="rr",
        group="mean",
        scale="ratio",
        build=_rr,
        identification=_MEAN_ID,
        requires_family="binomial",
        # Undefined at zero: the log ratio needs both risks strictly positive.
        parameter_bounds=(0.0, float("inf")),
        undefined_when="a counterfactual risk is zero, leaving the log ratio undefined",
        description="risk ratio, E[Y^1] / E[Y^0]",
    ),
    Target(
        name="or",
        group="mean",
        scale="ratio",
        build=_or,
        identification=_MEAN_ID,
        requires_family="binomial",
        # Both risks must lie strictly inside (0, 1) for the odds to be finite.
        parameter_bounds=(0.0, float("inf")),
        undefined_when="a counterfactual risk is 0 or 1, leaving the odds undefined",
        description="odds ratio of the counterfactual risks",
    ),
    Target(
        name="ey_regime",
        bounded="mean",
        group="regime",
        scale="level",
        build=_ey_regime,
        identification=_REGIME_ID,
        parameter_axis="regime",
        in_default_set=True,
        description="counterfactual mean under each declared regime, E[Y^{g*}]",
    ),
    Target(
        name="ate_regime",
        bounded="difference",
        group="regime",
        scale="difference",
        build=_ate_regime,
        identification=_REGIME_ID,
        parameter_axis="regime",
        in_default_set=True,
        description="contrast of each regime against the reference regime",
    ),
    Target(
        name="ey_learned_rule",
        bounded="mean",
        group="regime",
        scale="level",
        build=_ey_learned_rule,
        identification=_LEARNED_RULE_ID,
        parameter_axis="learned_rule",
        in_default_set=True,
        description=(
            "weighted average over the outer folds of the value of the rule learned on each "
            "fold's training rows"
        ),
    ),
    Target(
        name="ey_optimal_rule",
        bounded="mean",
        group="regime",
        scale="level",
        build=_ey_optimal_rule,
        identification=_OPTIMAL_RULE_ID,
        parameter_axis="learned_rule",
        # Never in a default report: the fit's default target is the learned-rule value,
        # and the optimal value is a different target that a caller names.
        in_default_set=False,
        description=(
            "value of the optimal rule, E Qbar0(d0(W), W) with d0(w) = argmax_a Qbar0(a, w), "
            "a fixed parameter estimated by the TMLE of the learned-rule value"
        ),
    ),
    Target(
        name="ey_known_regime",
        bounded="mean",
        group="regime",
        scale="level",
        build=_ey_known_regime,
        identification=_REGIME_ID,
        parameter_axis="learned_rule",
        in_default_set=True,
        description=(
            "counterfactual mean under each known regime declared beside a learned rule, "
            "E[Y^{g*}], on the folds of the learned rule"
        ),
    ),
    Target(
        name="ey_natural_course",
        bounded="mean",
        group="regime",
        scale="level",
        build=_ey_natural_course,
        identification=_NATURAL_COURSE_ID,
        parameter_axis="learned_rule",
        in_default_set=True,
        description=(
            "natural-course outcome mean E[Y], the estimand of ey_obs, declared beside a "
            "learned rule with NaturalCourse() and reported under the rule's fold weights"
        ),
    ),
    Target(
        name="ate_learned_rule",
        bounded="difference",
        group="regime",
        scale="difference",
        build=_ate_learned_rule,
        identification=_LEARNED_RULE_CONTRAST_ID,
        parameter_axis="learned_rule",
        in_default_set=True,
        description=(
            "contrast of the learned-rule value with each known regime or natural course "
            "declared beside it, the learned rule minus the comparator unless reference= "
            "names the learned rule"
        ),
    ),
    Target(
        name="ate_optimal_rule",
        bounded="difference",
        group="regime",
        scale="difference",
        build=_ate_optimal_rule,
        identification=_OPTIMAL_RULE_CONTRAST_ID,
        parameter_axis="learned_rule",
        # Reported only beside ey_optimal_rule, which a caller names.
        in_default_set=False,
        description=(
            "contrast of the value of the optimal rule with each known regime declared "
            "beside it, Psi_d0 - Psi_dk unless reference= names the learned rule, "
            "estimated by the learned-rule contrast"
        ),
    ),
    Target(
        name="ey_ipsi",
        bounded="mean",
        group="ipsi",
        scale="level",
        build=_ey_ipsi,
        identification=_IPSI_ID,
        parameter_axis="ipsi",
        in_default_set=True,
        description=(
            "counterfactual mean under each declared tilt of the treatment mechanism, "
            "E[Y^{q_delta}] with q_delta the odds of each level of g multiplied by its factor"
        ),
    ),
    Target(
        name="ate_ipsi",
        bounded="difference",
        group="ipsi",
        scale="difference",
        build=_ate_ipsi,
        identification=_IPSI_ID,
        parameter_axis="ipsi",
        in_default_set=True,
        description="contrast of each tilt against the reference tilt",
    ),
    Target(
        name="ey_policy",
        bounded="mean",
        group="mtp",
        scale="level",
        build=_ey_policy,
        identification=_POLICY_ID,
        parameter_axis="policy",
        in_default_set=True,
        description="counterfactual mean under each declared policy, E[Y^{d}]",
    ),
    Target(
        name="ate_policy",
        bounded="difference",
        group="mtp",
        scale="difference",
        build=_ate_policy,
        identification=_POLICY_ID,
        parameter_axis="policy",
        in_default_set=True,
        description="contrast of each policy against the reference policy",
    ),
    Target(
        name="ey_rr_tilt",
        bounded="mean",
        group="mtp",
        scale="level",
        build=_ey_rr_tilt,
        identification=_RR_TILT_ID,
        parameter_axis="rr_tilt",
        requires_binary_treatment=True,
        in_default_set=True,
        description="counterfactual mean under each declared risk-ratio tilt, E[Y^{d_delta}]",
    ),
    Target(
        name="ate_rr_tilt",
        bounded="difference",
        group="mtp",
        scale="difference",
        build=_ate_rr_tilt,
        identification=_RR_TILT_ID,
        parameter_axis="rr_tilt",
        requires_binary_treatment=True,
        in_default_set=True,
        description="contrast of each risk-ratio tilt against the reference tilt",
    ),
    Target(
        name="cate_projection",
        group="effect_modification",
        scale="level",
        build=_projection("cate_projection"),
        identification=_CONDITIONAL_CONTRAST_ID,
        parameter_axis="effect_modification",
        # The declared scale chooses the one target a fit reports (TMLE._resolve_targets).
        in_default_set=False,
        description=(
            "coefficients of the best linear projection of the conditional effect "
            "E[Y^t - Y^r | V] onto a declared basis phi(V)"
        ),
    ),
    Target(
        name="log_crr_projection",
        group="effect_modification_ratio",
        scale="level",
        build=_projection("log_crr_projection"),
        identification=_CONDITIONAL_CONTRAST_ID,
        parameter_axis="effect_modification",
        in_default_set=False,
        description=(
            "coefficients of the projection of the conditional log risk ratio "
            "log E[Y^t | V] - log E[Y^r | V] onto a declared basis phi(V), under the "
            "log-CRR risk"
        ),
    ),
    Target(
        name="msm",
        group="msm",
        scale="level",
        build=_msm,
        identification=_MSM_ID,
        parameter_axis="msm",
        in_default_set=True,
        description=(
            "coefficients of the declared working model, the h-weighted projection of "
            "the counterfactual means onto m(a, V; beta)"
        ),
    ),
)
