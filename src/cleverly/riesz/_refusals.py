"""The refusal records of the Riesz engine, one per id of its catalog.

Each record states the reason, the condition, the alternative and the roadmap item of one
refusal the Riesz engine raises before any learner. The availability table
(:mod:`cleverly.riesz.adapters`), the method object (:class:`cleverly.RieszTMLEMethod`), the
representers and the contracts read them here, so a capability row and the raise quote one
record. A leaf module: it imports :mod:`cleverly._refusal` only.
"""

from __future__ import annotations

from typing import Final

from .._refusal import Refusal, RefusalReason

__all__ = [
    "ANALYTIC_MARGINAL",
    "ANALYTIC_TILT",
    "ANALYTIC_TRUNCATION",
    "DICTIONARY_LIMIT",
    "DIRECT_MARGINAL",
    "DIRECT_NO_BOUND",
    "DIRECT_NO_PROPENSITY",
    "DIRECT_PLUGIN_NU2",
    "DIRECT_POLICY_CONDITION",
    "DIRECT_REGIMEN_BALANCE",
    "DIRECT_SUPPORT_CONDITION",
    "DIRECT_TILT",
    "ENGINE_PENDING",
    "RIESZ_FITTED_LEARNERS",
    "RIESZ_LABEL_TEXT",
    "R_D1",
    "R_D2",
    "R_G1",
    "R_G2",
    "R_G3",
    "R_G4",
    "R_G5",
    "R_G6",
    "R_G7",
    "R_G8",
    "R_L1",
    "R_O1",
    "R_O2",
    "R_O3",
    "R_O4",
    "R_P1",
    "R_X1",
    "R_X2",
    "R_X4",
    "R_X5",
    "R_X6",
    "SIMULATED",
    "dictionary_size_refusal",
    "direct_conditions",
    "mechanism_learner_refusal",
    "no_adapter_refusal",
    "strategy_pending_refusal",
]

_TMLE: Final[str] = "Fit method='tmle'."

#: The record of a catalog cell whose Riesz adapter is not built. Every shipping cell of R1 is
#: built (``BUILT == SHIPPING``), so a fit meets it only when a later cell joins the catalog
#: before its adapter does.
ENGINE_PENDING: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the Riesz adapter of this catalog cell is not built.",
    alternative=_TMLE,
    roadmap="R2",
)


def strategy_pending_refusal(strategy: str) -> Refusal:
    """The record of a catalog cell whose adapter is built for another representer only.

    Parameters
    ----------
    strategy : str
        The representer's kind: ``"direct"`` or ``"provided"``.

    Returns
    -------
    Refusal
        An :attr:`~cleverly._refusal.RefusalReason.IMPLEMENTATION_GAP` record naming R2.
    """
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"the {strategy} representer of the Riesz engine is not implemented for this effect; "
        "its analytic representer is.",
        alternative="Pass representer=AnalyticRepresenter(), or fit method='tmle'.",
        roadmap="R2",
    )


def no_adapter_refusal(estimand: str) -> Refusal:
    """R-G0, the default deny: the record of a functional that no catalog row matches.

    Parameters
    ----------
    estimand : str
        The class name of the identified estimand.

    Returns
    -------
    Refusal
        An :attr:`~cleverly._refusal.RefusalReason.IMPLEMENTATION_GAP` record naming R2.
    """
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"the Riesz engine has no adapter for {estimand} on this design; its initial catalog "
        "is listed in the technical reference.",
        alternative=_TMLE,
        roadmap="R2",
    )


R_G1: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the ATT and ATC divide by an estimated arm share, and the Riesz engine has no ratio or "
    "conditional-functional stage; its variance audit is not done.",
    alternative=_TMLE,
    roadmap="R2",
)

R_G2: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a natural-course or attributable target composes the observed mean with counterfactual "
    "means under one parameter key, and that composition and its parameter-key audit are not "
    "done for the Riesz engine.",
    alternative=_TMLE,
    roadmap="R2",
)

R_G3: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a stochastic regime's representer is density-valued, and the direct Riesz loss for it is "
    "not audited.",
    alternative=_TMLE,
    roadmap="R2",
)

R_G4: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a marginal structural model projects several means onto a working model, and the Riesz "
    "engine has no projection stage or coefficient influence-curve adapter.",
    alternative="Fit method='tmle' with msm=.",
    roadmap="R2",
)

R_G5: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a regime on a point treatment needs the point engine's regime column in the Riesz "
    "adapter, and that adapter and its parity test are not built.",
    alternative=_TMLE,
    roadmap="R2",
)

R_G6: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "this policy is outside the Riesz engine's initial catalog: a longitudinal node, an "
    "atom-valued piece, a tuned cap, a vector dose, a randomized policy or a categorical label "
    "map has no Riesz adapter, and a tuned cap's variance term has no Riesz derivation.",
    alternative=_TMLE,
    roadmap="R2",
)

R_G7: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the value of a rule learned from the data is a data-adaptive parameter, and the Riesz "
    "engine has no rule-learning stage or audit of its fold-evaluated value.",
    alternative=_TMLE,
    roadmap="R2",
)

R_G8: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a treatment recorded on some rows only identifies the arm means through the composite "
    "recording indicator, and the Riesz engine has no recording component for its "
    "representer, no parity test against the shipped in-sample composite fit, and no "
    "cross-fitted counterpart of that fit.",
    alternative="Fit method='tmle' in sample, where the composite indicator is supported.",
    roadmap="R2",
)

R_X1: Final[Refusal] = Refusal(
    RefusalReason.API_REDIRECTION,
    "an incremental or risk-ratio-tilt intervention depends on the treatment mechanism, so the "
    "target is not a linear functional of the outcome regression and has no representer of "
    "the kind this engine fits (Balkus, Testa and Hejazi 2026, section 8).",
    alternative="Fit method='tmle' or method='ipsi'.",
)

R_X2: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a controlled direct effect fixes an intermediate variable, and its Riesz stage is outside "
    "the initial catalog.",
    alternative=_TMLE,
    roadmap="R2",
)

R_X4: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a survival, competing-risk, horizon or separable target needs an at-risk and event audit "
    "of each Riesz stage, which is not done.",
    alternative=_TMLE,
    roadmap="R2",
)

R_X5: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the kernel-smoothed dose-response curve is not a functional of the Riesz engine's initial "
    "catalog.",
    alternative=_TMLE,
    roadmap="R2",
)

R_X6: Final[Refusal] = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "a stage map must be a finite linear combination of evaluations of the stage regression "
    "with known weights; a nonlinear functional of the regression has no Riesz representer.",
    alternative="Declare a linear stage map, or fit a registered estimand.",
)

R_L1: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a single-fold longitudinal Riesz fit would run Algorithm 1 in sample, which differs from "
    "the shipped single-fold LTMLE that fits each node to the targeted later node, and neither "
    "parity nor a study covers it.",
    alternative="Keep cross-fitting on, or fit method='tmle'.",
    roadmap="R2",
)

R_D1: Final[Refusal] = Refusal(
    RefusalReason.INFERENCE_GAP,
    "a direct representer is a cross-fitted minimum-distance fit (Chernozhukov, Newey and "
    "Singh 2022, equation (3.7)); an in-sample fit has no rate or inference result.",
    alternative="Keep cross-fitting on, or use representer=AnalyticRepresenter().",
    roadmap="R2",
)

R_D2: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "learning the cumulative representer directly (Balkus, Testa and Hejazi 2026, Remark 1) "
    "needs the dictionary pushed through the earlier stages or the estimated earlier "
    "representer inside the moment, and no rate result for either was reviewed.",
    alternative="Use DirectRiesz(target='stage'), the default.",
    roadmap="R2",
)


def mechanism_learner_refusal(strategy: str) -> Refusal:
    """R-D3: a representer that fits no mechanism, beside a declared mechanism setting.

    Parameters
    ----------
    strategy : {"direct", "provided"}
        The representer strategy that would ignore the setting.

    Returns
    -------
    Refusal
        An :attr:`~cleverly._refusal.RefusalReason.INVALID_DECLARATION` record.
    """
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"a {strategy} representer fits no treatment, censoring or missingness model, so the "
        "declared learner would be ignored.",
        alternative="Drop the mechanism learner, or use representer=AnalyticRepresenter().",
    )


#: R-D3 for the default direct representer.
R_D3: Final[Refusal] = mechanism_learner_refusal("direct")

#: The most columns the minimum-distance solver accepts in one stage's dictionary (R-D4).
DICTIONARY_LIMIT: Final[int] = 4_096


def dictionary_size_refusal(stage: str, columns: int, *, default: bool = True) -> Refusal | None:
    """R-D4: why the dictionary of one stage is too large, or ``None``.

    The limit is the solver's, so it holds for a declared dictionary as for the default; each
    gets its own text and alternative (X155-F2).

    Parameters
    ----------
    stage : str
        The stage name.
    columns : int
        The number of columns of the stage's dictionary at its training size.
    default : bool, default True
        Whether the dictionary is the default sieve, rather than one the user declared.

    Returns
    -------
    Refusal or None
        An :attr:`~cleverly._refusal.RefusalReason.IMPLEMENTATION_GAP` record when
        ``columns`` exceeds :data:`DICTIONARY_LIMIT`, else ``None``.
    """
    if columns <= DICTIONARY_LIMIT:
        return None
    if not default:
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            f"the declared dictionary for stage {stage} has {columns} columns at this training "
            f"size, above the {DICTIONARY_LIMIT:,} the minimum-distance solver accepts.",
            alternative=(
                f"Pass a dictionary of at most {DICTIONARY_LIMIT:,} columns to "
                "DirectRiesz(dictionary=...), or use representer=AnalyticRepresenter()."
            ),
            roadmap="R2",
        )
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"the default dictionary for stage {stage} has {columns} columns at this training "
        f"size, above the {DICTIONARY_LIMIT:,} the minimum-distance solver accepts; a "
        "sparse-grid or interaction-order sieve that would scale has no reviewed rate.",
        alternative=(
            "Declare a smaller history, pass DirectRiesz(dictionary=...) (a non-dense dictionary "
            "withholds the interval), or use representer=AnalyticRepresenter()."
        ),
        roadmap="R2",
    )


R_O1: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the full-refit bootstrap is not evidenced for the Riesz engine.",
    alternative="Use the influence-curve interval, the default.",
    roadmap="R2",
)

R_O2: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "fold-evaluated and fold-targeted Riesz fits are not evidenced; the engine fits one pooled "
    "fluctuation per stage.",
    alternative="Use the pooled fluctuation, the default.",
    roadmap="R2",
)

R_O3: Final[Refusal] = Refusal(
    RefusalReason.INFERENCE_GAP,
    "independent nuisance folds for the regression and the representer change the "
    "remainder's empirical-process term, and no derivation of its diagnostic and variance "
    "consequences is reviewed.",
    alternative="Use one fold plan, the default.",
    roadmap="R2",
)

#: R-O4 quotes the refusal of :func:`cleverly.fluctuation.submodel.weighted_form`: no scalar
#: weight preserves the separate scores of overlapping clever-covariate columns.
R_O4: Final[Refusal] = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "submodel='weighted' requires each row to load at most one clever-covariate column, but "
    "several policies load every row in several score equations. Moving their summed "
    "magnitude into one scalar observation weight changes the column-wise scores.",
    alternative="Use submodel='covariate'.",
)

R_P1: Final[Refusal] = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "a provided representer must give alpha_star, the representer at the intervention state, "
    "for every stage; observed alpha is not a substitute.",
    alternative="Supply alpha_star for each stage.",
)


# ------------------------------------------------------------------ direct-fit conditions

#: The label text every supported ``riesz_tmle`` row's condition opens with (plan 6.4, X129):
#: what "supported" certifies, and the tools that check the nuisance condition it assumes. No
#: row names a nuisance learner class.
RIESZ_LABEL_TEXT: Final[str] = (
    "Supported means the estimator and this configuration passed a registered study "
    "(riesz-point, riesz-direct, riesz-regimen or riesz-weak-overlap); the interval assumes "
    "nuisance fits that meet the rate and product condition of the method page, which you "
    "check for your learner with result.diagnostics.nuisance_models(), the refute "
    "simulated-outcome and plasmode checks, and CoverageStudy."
)

#: The informational sentence of the direct row (plan 6.4): the learners its studies fitted.
#: It records what ran and certifies none of them.
RIESZ_FITTED_LEARNERS: Final[str] = (
    "The studies fitted correctly specified GLMs and FLEX, a cubic-spline sieve; this records "
    "what ran and validates no learner."
)

#: The support condition of a direct interval (plan 2.7 and 6.4), which the supported direct
#: rows state as their limits. CNS numbering is arXiv:1809.05224v5; the published numbering is
#: unchecked.
DIRECT_SUPPORT_CONDITION: Final[str] = (
    f"{RIESZ_LABEL_TEXT} "
    "The interval rests on Balkus, Testa and Hejazi (2026, Remark 2 (i)-(iii)): bounded "
    "representers, cross-fitting, and at every stage the rate product of the representer's "
    "and the regression's errors at o(n^{-1/2}), so both nuisances must be consistent. Each "
    "stage representer takes its rate from Chernozhukov, Newey and Singh (2022, "
    "arXiv:1809.05224v5, Theorem 1) under their Assumptions 1-6: a dictionary dense in L2 of the "
    "stage history (Assumption 1, the default cosine sieve), approximate sparsity of the true "
    "representer (2), a bounded largest eigenvalue and a sparse-eigenvalue lower bound (3), "
    "dictionary columns bounded uniformly in p (4), the penalty order met by the l(n) "
    "inflation and the polynomial schedule (5), and the moment rate (6). The variance needs "
    "their Assumption 7, absolutely summable coefficients (no trimming option ships). The "
    "outcome side needs their Assumptions 8-11: bounded moment-map columns (8), a bounded "
    "conditional variance and representer (9), an outcome learner consistent at the "
    "intervention state (10) and at a rate (11). The approximation-rate product of the "
    "projection error of the dictionary and the regression's error must be o(n^{-1/2}) at "
    "every stage. Studied with two "
    "continuous history columns and two joint categorical levels (point, MTP and weak-overlap "
    "laws), or one continuous column and two levels (regimen node 2), so p <= 51 per stage; "
    "the default dictionary has p = 1 + L J^{d_c} columns and refuses (R-D4) above 4,096, "
    "which at J = 4 means six continuous columns, or five with four categorical levels, and at "
    "J = 5 (3,125 to 7,775 training rows) five continuous columns with two levels, or four "
    f"with seven. {RIESZ_FITTED_LEARNERS}"
)

#: Where a direct fit's representer diagnostics are read (plan 6.2, 6.3).
_REPRESENTER_REPORT: Final[str] = (
    "Read result.diagnostics.nuisance_models().representer_frame(): each stage's largest and "
    "99th-percentile weight, effective sample share, leverage and held-out balance; "
    "plotting.weights(result) draws the weights."
)

#: A support or positivity report, or an overlap plot, of a direct fit (plan 6.2, 6.3).
DIRECT_NO_PROPENSITY: Final[Refusal] = Refusal(
    RefusalReason.API_REDIRECTION,
    "a direct fit has no propensity: its Riesz representer is learned without a treatment "
    "mechanism, so there is no propensity to tabulate or plot.",
    alternative=_REPRESENTER_REPORT,
)

#: The balance over time of a direct regimen fit (plan 6.3).
DIRECT_REGIMEN_BALANCE: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the balance over time weights each treatment cell by its fitted probability at each "
    "time point, and a direct regimen fit learns each regimen's cumulative representer "
    "without one; the balance under that representer, cell by cell, is not built.",
    alternative="Read the held-out balance of each time point's representer in "
    "result.diagnostics.nuisance_models().representer_frame(), or fit method='tmle' and call "
    "covariate_balance() on that fit.",
    roadmap="R2",
)

#: A truncation curve of a direct fit (plan 6.2).
DIRECT_NO_BOUND: Final[Refusal] = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "a direct representer has no mechanism bound to vary.",
    alternative=_REPRESENTER_REPORT,
)

#: A truncation curve of an analytic Riesz fit (plan 6.2).
ANALYTIC_TRUNCATION: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a bound sweep through the Riesz contract needs the representer rebuilt at each bound and "
    "its own replay test.",
    alternative="Fit method='tmle' and call truncation_curve() on that fit.",
    roadmap="R2",
)

#: The MNAR tilt of an analytic Riesz fit (plan 6.2).
ANALYTIC_TILT: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the tilt retargets the missingness mechanism, and the Riesz adapter for it is not built.",
    alternative="Fit method='tmle' and call missingness_tilt() on that fit.",
    roadmap="R2",
)

#: The MNAR tilt of a direct Riesz fit (plan 6.2).
DIRECT_TILT: Final[Refusal] = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "the tilt retargets a fitted missingness mechanism, and a direct Riesz representer learns "
    "the weights without one.",
    alternative="Fit method='tmle' and call missingness_tilt() on that fit.",
)

#: The marginal sensitivity model bounds of an analytic Riesz fit (plan 6.2).
ANALYTIC_MARGINAL: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the marginal sensitivity model bounds read a TMLE fit's outcome regression and treatment "
    "mechanism, and their adapter to a Riesz fit is not built.",
    alternative="Fit method='tmle' and call marginal_sensitivity_bounds() on that fit.",
    roadmap="R2",
)

#: The marginal sensitivity model bounds of a direct Riesz fit (plan 6.2).
DIRECT_MARGINAL: Final[Refusal] = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "the marginal sensitivity model bounds the odds of treatment through a fitted propensity, "
    "and a direct fit has none.",
    alternative="Fit method='tmle' and call marginal_sensitivity_bounds() on that fit.",
)

#: Simulated confounding of any Riesz fit (plan 6.2).
SIMULATED: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "simulated confounding perturbs the treatment and outcome laws a TMLE or LTMLE fit "
    "replays, and its adapter to a Riesz fit is not built.",
    alternative="Fit method='tmle' and call simulated_confounding() on that fit.",
    roadmap="R2",
)

#: The plug-in second moment of the omitted-variable bound on a direct fit (plan 6.2).
DIRECT_PLUGIN_NU2: Final[Refusal] = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "the plug-in second moment reads a fitted mechanism, and a direct fit has none.",
    alternative="Pass nu2_estimator='doubly_robust' (the default 'auto' resolves to it).",
)


#: What the supported direct modified-treatment-policy row adds to its condition (plan 6.4).
DIRECT_POLICY_CONDITION: Final[str] = (
    "The declared map is smooth on the support and maps the support onto itself (Díaz et al. "
    "2023, Assumption 4), so the density ratio is bounded (Remark 2 (i), CNS Assumption 9)."
)


def _condition(text: str) -> Refusal:
    return Refusal(
        RefusalReason.INFERENCE_GAP,
        text,
        alternative="Use DirectRiesz() with its defaults, or representer=AnalyticRepresenter().",
        roadmap="R2",
    )


def direct_conditions(
    *,
    kind: str,
    tuning: str,
    submodel: str,
    weighted: bool,
    clustered: bool,
    repeats: int,
    policy_reasons: tuple[str, ...] = (),
    missing_policy: bool = False,
) -> tuple[Refusal, ...]:
    """The conditions that label a direct fit experimental, in a fixed order (plan 6.4).

    Each is implemented, so none raises: the fit runs and its label states the reason.

    Parameters
    ----------
    kind : str
        The dictionary's kind.
    tuning : str
        The penalty tuning.
    submodel : str
        The fluctuation submodel.
    weighted : bool
        Whether the data carry observation weights.
    clustered : bool
        Whether the data carry clusters.
    repeats : int
        The cross-fitting draws.
    policy_reasons : tuple of str
        Why the declared policies are not a single covering piece
        (:func:`cleverly._support.riesz_policy_form`).
    missing_policy : bool
        Whether the fit is a modified treatment policy with a missing outcome.

    Returns
    -------
    tuple of Refusal
        The group-A conditions of the fit.
    """
    texts: list[str] = []
    if kind == "sieve_unbounded":
        texts.append(
            "the dictionary is a dense sieve whose columns are not bounded uniformly after "
            "scaling, so Chernozhukov, Newey and Singh's Assumption 4 fails as it grows and the "
            "rate theorems read do not cover it."
        )
    if kind == "saturated":
        texts.append("no registered study covers a direct fit on a saturated dictionary.")
    if tuning == "appendix":
        texts.append(
            "the appendix tuning's data-driven loadings (Chernozhukov, Newey and Singh 2022, "
            "Appendix A.1.1) are justified by analogy only, and no rate theorem read covers "
            "them."
        )
    if submodel == "weighted":
        texts.append("no registered study covers the weighted submodel with a direct representer.")
    if weighted or clustered:
        texts.append(
            "no registered study covers a direct fit with observation weights or clusters."
        )
    if repeats > 1:
        texts.append("no registered study covers repeated cross-fitting splits of a direct fit.")
    if missing_policy:
        texts.append(
            "no registered study covers a direct modified treatment policy with a missing outcome."
        )
    texts.extend(f"{reason}." for reason in policy_reasons)
    return tuple(_condition(text) for text in texts)
