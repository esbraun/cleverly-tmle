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
    "DICTIONARY_LIMIT",
    "ENGINE_PENDING",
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
    "dictionary_size_refusal",
    "mechanism_learner_refusal",
    "no_adapter_refusal",
    "strategy_pending_refusal",
]

_TMLE: Final[str] = "Fit method='tmle'."

#: The record of a catalog cell whose Riesz adapter is not built yet. R1 builds the cells of
#: its catalog commit by commit, and a cell refuses with this record until its commit lands.
ENGINE_PENDING: Final[Refusal] = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "the direct-Riesz engine and intervention-state representer are not implemented.",
    alternative=_TMLE,
    roadmap="R1",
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
        An :attr:`~cleverly._refusal.RefusalReason.IMPLEMENTATION_GAP` record naming R1.
    """
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"the {strategy} representer of the Riesz engine is not implemented for this effect; "
        "its analytic representer is.",
        alternative="Pass representer=AnalyticRepresenter(), or fit method='tmle'.",
        roadmap="R1",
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


def dictionary_size_refusal(stage: str, columns: int) -> Refusal | None:
    """R-D4: why the default dictionary of one stage is too large, or ``None``.

    Parameters
    ----------
    stage : str
        The stage name.
    columns : int
        The number of columns of the stage's default dictionary at its training size.

    Returns
    -------
    Refusal or None
        An :attr:`~cleverly._refusal.RefusalReason.IMPLEMENTATION_GAP` record when
        ``columns`` exceeds :data:`DICTIONARY_LIMIT`, else ``None``.
    """
    if columns <= DICTIONARY_LIMIT:
        return None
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
