r"""S-l1 ``few-cluster-point-estimands`` (X54 (l), plan 5.1): the fits, cells and truths.

Every other estimate of the four clustered point floor families, measured per kind below the
default floor. A draw of a law at a count is fitted once per configuration and option, and
every reported estimate writes the ``few_cluster_reference`` arms of
:mod:`tests.studies.few_cluster_floor` (the positive ``t_reference``, the control
``iid_t_control`` and the reported diagnostics) against its exact truth
(:mod:`tests.studies.few_cluster_point_laws`; the learned rule's per-draw truth from
:mod:`tests.studies.few_cluster_learned_rule`).

**Configurations** (:data:`CONFIGURATIONS`): in-sample and stacked ``TMLE`` with the known and
the estimated mechanism, the stacked five-covariate pair on the unequal binary laws, fold-
evaluated ``TMLE`` (equal laws only) and the declared-mechanism ``DRTMLE``, all through
:func:`tests.studies.few_cluster_floor_tmle.point_result`.

**Options** (:data:`OPTIONS`), each a fit per draw: the plain fit; one working model per link;
the ten-regime fit; IPSI; the risk-ratio tilt; the two projections; on the rule laws the
learned-rule fit; on the three-arm laws the multi-arm fit; on the dose laws the shift fit; on
the strata laws the row- and cluster-stratum fits. :func:`options_of` says which option runs
for which configuration and law, from the package's own refusals (``diag/l-step3`` and the
plan's 1.1): fold-evaluated fits refuse ``rr``, ``or``, ``msm=`` and the projections, and admit
ATT and ATC only on ``equal10_crd``, and refuse strata with clusters; ``DRTMLE`` runs the plain (no ATT, ATC), stratified and
difference-projection fits.

**Kinds.** Each row records the estimate's kind as the package reads it
(``cleverly.estimators._estimand_kinds.point_estimand_kind``), so the study's keys are the
package's by construction. An estimate shown with a zero standard error (a constant
learned rule against the matching static arm) is withheld (plan 5.0): a miss under G1, and out
of both control clauses.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import shutil
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from cleverly.bases import Linear, Modifiers
from cleverly.effect_modification import EffectModification
from cleverly.estimators._estimand_kinds import point_estimand_kind, point_model_scope
from cleverly.interventions import (
    Incremental,
    LearnedRule,
    NaturalCourse,
    RiskRatioTilt,
    Rule,
    Shift,
    Static,
    Stochastic,
)
from cleverly.interventions.learned import realized_arms
from cleverly.learners import GLM
from cleverly.msm import MSM
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_floor_tmle as source
from tests.studies import few_cluster_learned_rule as learned
from tests.studies import few_cluster_point_laws as laws
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord

#: The configurations and their floor families (``few_cluster_floor_tmle.FITS`` names).
CONFIGURATIONS: Final[dict[str, str]] = {
    fit: family for fit, family in source.FITS.items() if family != "ltmle_in_sample"
}
#: The package floor family of each study family.
PACKAGE_FAMILIES: Final[dict[str, str]] = dict(floor.PACKAGE_FAMILIES)
#: The ladder of each family (plan 5.1).
LADDERS: Final[dict[str, tuple[int, ...]]] = {
    "tmle_in_sample": (6, 7, 8, 9, 10, 15, 20, 30, 39),
    "tmle_stacked": (6, 7, 8, 9, 10, 15, 20, 30, 39),
    "tmle_fold_evaluated": (8, 9, 10, 15, 20, 30, 39),
    "drtmle_known": (8, 9, 10, 15, 20, 30, 39),
}
#: The laws by role (plan 5.1).
ATE_LAWS: Final[tuple[str, ...]] = ("equal10", "unequal_informative")
ARM_MEAN_LAWS: Final[tuple[str, ...]] = ("equal10_arms", "unequal_arms")
NEW_BINARY_LAWS: Final[tuple[str, ...]] = ("equal10_share", "unequal_share", "equal10_crd")
BINARY_LAWS: Final[tuple[str, ...]] = (*ATE_LAWS, *ARM_MEAN_LAWS, *NEW_BINARY_LAWS)
RULE_LAWS: Final[tuple[str, ...]] = (
    "equal10_rule",
    "unequal_rule",
    "equal10_ruleweak",
    "unequal_ruleweak",
    "equal10_ruleanti",
    "unequal_ruleanti",
)
THREE_ARM_LAWS: Final[tuple[str, ...]] = ("equal10_share3", "unequal_share3")
DOSE_LAWS: Final[tuple[str, ...]] = ("equal10_dose", "unequal_dose")
STRATA_LAWS: Final[tuple[str, ...]] = ("equal10_strata", "unequal_strata")
LAWS: Final[tuple[str, ...]] = (
    *BINARY_LAWS,
    *RULE_LAWS,
    *THREE_ARM_LAWS,
    *DOSE_LAWS,
    *STRATA_LAWS,
)
#: The plain fit's estimands, before each family's refusals.
PLAIN: Final[tuple[str, ...]] = (
    "ey0",
    "ey1",
    "ate",
    "att",
    "atc",
    "rr",
    "or",
    "ey_obs",
    "par",
    "paf",
)
LINKS: Final[tuple[str, ...]] = ("identity", "log", "logit")
SCALES: Final[tuple[str, ...]] = ("difference", "log_ratio")
#: The IPSI and tilt values, the natural course first so each contrast is against it.
DELTAS: Final[tuple[float, ...]] = (1.0, 2.0, 0.5)
#: The dose laws' shifts, the natural course first.
SHIFTS: Final[tuple[float, ...]] = (0.0, 0.5, -0.5)
#: The label of the learned rule in the fit's regimes.
LEARNED_RULE: Final[str] = "learned rule"
#: The withheld trigger of a shown estimate with a zero standard error (plan 5.0).
ZERO_SE: Final[str] = "zero standard error"
#: The estimates the learned-rule fit reports without a truth (plan 1.3).
REPORTED_ONLY: Final[tuple[str, ...]] = ("ey_optimal_rule", "ate_optimal_rule")
#: The learned-rule kinds, whose zero-SE estimates are withheld.
LEARNED_KINDS: Final[frozenset[str]] = frozenset(
    {
        "learned_rule_mean",
        "learned_rule_contrast_static",
        "learned_rule_contrast_natural",
        "known_regime_mean",
        "natural_course_mean",
    }
)


def law(name: str) -> laws.PointLaw:
    """The declared law ``name``."""
    return laws.LAWS[name]


def family_of(fit: str) -> str:
    """The floor family of a configuration."""
    return CONFIGURATIONS[fit]


def mechanism(fit: str) -> str:
    """``"known"`` or ``"estimated"``."""
    return "estimated" if fit.endswith("_estimated") else "known"


def ladder(fit: str) -> tuple[int, ...]:
    """The counts a configuration runs at."""
    return LADDERS[family_of(fit)]


# ------------------------------------------------------------------------------- the options


def _indicator(column: str, threshold: float, above: bool = True) -> Callable[[Any], np.ndarray]:
    def rule(w: Any) -> np.ndarray:
        values = np.asarray(w[column], dtype=float)
        return (values > threshold if above else values < threshold).astype(float)

    return rule


def _index_rule(spec: laws.PointLaw) -> Callable[[Any], np.ndarray]:
    coefficients = dict(zip(("W1", "W2", "V"), spec.propensity.tolist(), strict=True))

    def rule(w: Any) -> np.ndarray:
        index = sum(c * np.asarray(w[name], dtype=float) for name, c in coefficients.items() if c)
        return (np.asarray(index) < 0.0).astype(float)

    return rule


def _stochastic(intercept: float) -> Callable[[Any], np.ndarray]:
    def density(w: Any) -> np.ndarray:
        treated = expit(intercept + 0.5 * np.asarray(w["W1"], dtype=float))
        return np.column_stack([1.0 - treated, treated])

    return density


def regimes(spec: laws.PointLaw) -> list[Any]:
    """The regime fit's ten regimes, ``Static(1)`` first, labelled as
    :func:`~tests.studies.few_cluster_point_laws.regime_truth` keys them."""
    out: list[Any] = [Static(1.0, "treat"), Static(0.0, "never")]
    out += [
        Rule(_indicator("W1", t), f"w1 > {t:.4f}", rule_kind="known") for t in laws.RULE_THRESHOLDS
    ]
    out += [
        Stochastic(_stochastic(b), f"q {b:g}", density_kind="known")
        for b in laws.STOCHASTIC_INTERCEPTS
    ]
    out.append(Rule(_indicator("W1", 0.0, above=False), "w1 < 0", rule_kind="known"))
    out.append(Rule(_index_rule(spec), "index < 0", rule_kind="known"))
    return out


def _msm_design(a: Any, w: Any) -> np.ndarray:
    w1 = np.asarray(w["W1"], dtype=float)
    arm = float(a)
    return np.column_stack([np.ones_like(w1), np.full_like(w1, arm), w1, arm * w1])


def working_model(link: str) -> MSM:
    """The working model on :math:`(1, a, W_1, a W_1)` under ``link``."""
    return MSM(
        design=_msm_design,
        terms=("(intercept)", "a", "W1", "a:W1"),
        design_kind="known",
        link=link,
    )


@dataclasses.dataclass(frozen=True)
class Option:
    """One fit per draw.

    Parameters
    ----------
    name : str
        The option's tag in a cell name.
    overrides : callable
        The estimator overrides for a law.
    roles : callable or None
        Extra ``fit()`` roles for a law and configuration, or ``None``.
    clusters : int
        The multiple of the count the option's draw holds (2 for the cluster-stratum fit).
    """

    name: str
    overrides: Callable[[laws.PointLaw, str], dict[str, Any]]
    roles: Callable[[laws.PointLaw, str], dict[str, Any]] | None = None
    clusters: int = 1


def _plain(spec: laws.PointLaw, fit: str) -> dict[str, Any]:
    family = family_of(fit)
    names = list(PLAIN)
    if family == "drtmle_known" or (family == "tmle_fold_evaluated" and spec.name != "equal10_crd"):
        names = [n for n in names if n not in ("att", "atc")]
    if family == "tmle_fold_evaluated":
        names = [n for n in names if n not in ("rr", "or")]
    return {"estimands": tuple(names)}


def shift_classifier() -> LogisticRegression:
    """The classifier of the shift fit's ratio route: a near-unpenalized logistic regression.

    The plan named the package ``GLM`` classifier; on the dose laws its information matrix is
    singular (``diag/l-step3``), so the study declares this one, an estimator-isolating arm.
    """
    return LogisticRegression(C=1e6, max_iter=5000)


def _three_arm_roles(spec: laws.PointLaw, fit: str) -> dict[str, Any]:
    if mechanism(fit) != "known":
        return {}
    return {"treatment_probabilities": {float(a): f"g{int(a)}" for a in spec.arms}}


OPTIONS: Final[dict[str, Option]] = {
    "plain": Option("plain", _plain),
    **{
        f"msm_{link}": Option(
            f"msm_{link}",
            lambda spec, fit, link=link: {"estimands": None, "msm": working_model(link)},
        )
        for link in LINKS
    },
    "regime": Option(
        "regime", lambda spec, fit: {"estimands": None, "interventions": regimes(spec)}
    ),
    "ipsi": Option(
        "ipsi",
        lambda spec, fit: {
            "estimands": None,
            "incremental": [Incremental(d) for d in DELTAS],
            "g_bounds": "auto",
        },
    ),
    "tilt": Option(
        "tilt",
        lambda spec, fit: {"estimands": None, "policies": [RiskRatioTilt(d) for d in DELTAS]},
    ),
    **{
        f"projection_{scale}": Option(
            f"projection_{scale}",
            lambda spec, fit, scale=scale: {
                "estimands": None,
                "effect_modification": EffectModification(Linear(["W1"]), Modifiers(["W1"]), scale),
            },
        )
        for scale in SCALES
    },
    "learned_rule": Option(
        "learned_rule",
        lambda spec, fit: {
            "estimands": None,
            "learned_rule": LearnedRule(loss="plug_in"),
            "interventions": [Static(1.0, "treat"), NaturalCourse()],
            "outcome_learner": learned.outcome_learner(),
        },
    ),
    "three_arm": Option(
        "three_arm",
        lambda spec, fit: {
            "estimands": ("ey", "ate", "rr", "or")
            if family_of(fit) != "tmle_fold_evaluated"
            else ("ey", "ate"),
            "treatment_learner": GLM(family="multinomial"),
        },
        _three_arm_roles,
    ),
    "shift": Option(
        "shift",
        lambda spec, fit: {
            "estimands": None,
            "policies": [Shift(d, cap=None) for d in SHIFTS],
            "ratio": "classifier",
            "treatment_learner": shift_classifier(),
        },
        lambda spec, fit: {"treatment_kind": "continuous"},
    ),
    "stratum_row": Option("stratum_row", _plain, lambda spec, fit: {"strata": ["S_row"]}),
    "stratum_cluster": Option(
        "stratum_cluster", _plain, lambda spec, fit: {"strata": ["S_cluster"]}, clusters=2
    ),
}


def options_of(fit: str, name: str) -> tuple[str, ...]:
    """The options a configuration runs on law ``name`` (plan 5.1 and the package's refusals);
    on a clause-1 step law, its base law's step option only."""
    if name in laws.CLAUSE_ONE_STEP_LAWS:
        base = laws.CLAUSE_ONE_STEP_LAWS[name]
        step = laws.CLAUSE_ONE_STEP_BASES[base]
        return (step,) if step in options_of(fit, base) else ()
    family = family_of(fit)
    if family == "tmle_fold_evaluated" and not law(name).equal:
        return ()  # it refuses every estimand at unequal total mass
    if fit in source.D5_FITS:
        return ("plain",) if name in BINARY_LAWS and not law(name).equal else ()
    if name in BINARY_LAWS:
        if family == "drtmle_known":
            return ("plain", "projection_difference")
        out = ["plain"]
        if family in ("tmle_in_sample", "tmle_stacked"):
            out += [f"msm_{link}" for link in LINKS]
        out += ["regime", "ipsi", "tilt"]
        if family != "tmle_fold_evaluated":
            out += [f"projection_{scale}" for scale in SCALES]
        return tuple(out)
    if name in RULE_LAWS:
        return () if family == "drtmle_known" else ("learned_rule",)
    if name in THREE_ARM_LAWS:
        return ("three_arm",)
    if name in DOSE_LAWS or name in laws.DOSE_STEP_LAWS:
        return ("shift",) if family != "drtmle_known" and mechanism(fit) == "estimated" else ()
    if name in STRATA_LAWS:
        # Fold-evaluated fits refuse strata with clusters ("rows as the independent units"):
        # the step-3 probe adds that refusal to 1.1, and its cells drop.
        if family == "tmle_fold_evaluated":
            return ()
        return ("stratum_row", "stratum_cluster")
    raise KeyError(name)


#: How plan 5.0's clause-1 rule ends for each key that lacks a licensed estimate on a size type
#: it has (design review M1), read off the step pilot (``pilot-steps.csv``; test 13 recomputes
#: it): ``"step N"`` when latent step N is the first that licenses one there, :data:`CLAUSE_ONE_TERMINAL`
#: otherwise (the structural kinds, and keys no step licenses), when clause 1 is reported on the
#: missing size type with its computed power and gates only where a law licenses it.
CLAUSE_ONE_TERMINAL: Final[str] = "terminal"
CLAUSE_ONE_DISPOSITIONS: Final[dict[tuple[str, str], str]] = {
    ("drtmle_known", "arms3_mean"): "step 2",
    **{
        ("drtmle_known", kind): CLAUSE_ONE_TERMINAL
        for kind in ("stratum_ate", "stratum_ey_obs", "stratum_paf", "stratum_par")
    },
    ("tmle_fold_evaluated", "known_regime_mean"): "step 1",
    ("tmle_fold_evaluated", "learned_rule_contrast_natural"): CLAUSE_ONE_TERMINAL,
    ("tmle_fold_evaluated", "learned_rule_mean"): "step 1",
    ("tmle_fold_evaluated", "shift_contrast"): CLAUSE_ONE_TERMINAL,
    ("tmle_in_sample", "learned_rule_contrast_natural"): CLAUSE_ONE_TERMINAL,
    ("tmle_in_sample", "shift_contrast"): CLAUSE_ONE_TERMINAL,
    ("tmle_in_sample", "stratum_ey_obs"): CLAUSE_ONE_TERMINAL,
    ("tmle_stacked", "att"): "step 1",
    ("tmle_stacked", "known_regime_mean"): "step 1",
    ("tmle_stacked", "learned_rule_contrast_natural"): CLAUSE_ONE_TERMINAL,
    ("tmle_stacked", "learned_rule_mean"): "step 1",
    ("tmle_stacked", "shift_contrast"): CLAUSE_ONE_TERMINAL,
    ("tmle_stacked", "stratum_ey_obs"): CLAUSE_ONE_TERMINAL,
}
#: The step-law cells that join the study for a key whose clause-1 rule ends at a step: the
#: step's ``(law, estimate)`` pairs whose pilot paired ratio licenses clause 1 on the key's
#: missing size type (test 13 recomputes them). Only that key's estimate is declared on the
#: step law, and only the key's family fits it.
CLAUSE_ONE_STEP_CELLS: Final[dict[tuple[str, str], tuple[tuple[str, str], ...]]] = {
    ("drtmle_known", "arms3_mean"): (("equal10_share3_step2", "ey[2.0]"),),
    ("tmle_fold_evaluated", "known_regime_mean"): (
        ("equal10_ruleanti_step1", "ey_known_regime[treat]"),
    ),
    ("tmle_fold_evaluated", "learned_rule_mean"): (
        ("equal10_ruleweak_step1", "ey_learned_rule[learned rule]"),
    ),
    ("tmle_stacked", "att"): (("unequal_share_step1", "att"),),
    ("tmle_stacked", "known_regime_mean"): (("equal10_ruleanti_step1", "ey_known_regime[treat]"),),
    ("tmle_stacked", "learned_rule_mean"): (
        ("equal10_ruleweak_step1", "ey_learned_rule[learned rule]"),
        ("unequal_ruleweak_step1", "ey_learned_rule[learned rule]"),
    ),
}


def step_estimands(fit: str, name: str) -> frozenset[str]:
    """The estimates :data:`CLAUSE_ONE_STEP_CELLS` declares for ``fit`` on step law ``name``."""
    return frozenset(
        estimand
        for (family, _), pairs in CLAUSE_ONE_STEP_CELLS.items()
        if family == family_of(fit)
        for law_name, estimand in pairs
        if law_name == name
    )


def grid() -> tuple[tuple[str, str, str, int], ...]:
    """Every ``(configuration, option, law, J)`` of the study: the declared laws, then the
    step laws of :data:`CLAUSE_ONE_STEP_CELLS` for the families that declare cells there."""
    steps = sorted({name for pairs in CLAUSE_ONE_STEP_CELLS.values() for name, _ in pairs})
    return tuple(
        (fit, option, name, clusters)
        for fit in CONFIGURATIONS
        for name in LAWS
        for option in options_of(fit, name)
        for clusters in ladder(fit)
    ) + tuple(
        (fit, option, name, clusters)
        for fit in CONFIGURATIONS
        for name in steps
        if step_estimands(fit, name)
        for option in options_of(fit, name)
        for clusters in ladder(fit)
    )


# ------------------------------------------------------------------------------------ truths


@functools.cache
def truths(option: str, spec: laws.PointLaw) -> dict[str, float]:
    """The truth of every name ``option`` reports on ``spec`` (the learned-rule fit's value and
    contrasts per draw come from :func:`learned_rule_truths`). Cached: the integrals are
    computed once per process, and no caller mutates the result."""
    if option == "plain":
        return laws.binary_truth(spec)
    if option.startswith("msm_"):
        beta = laws.msm_truth(spec, option.removeprefix("msm_"))
        return {
            f"msm[{t}]": float(b)
            for t, b in zip(("(intercept)", "a", "W1", "a:W1"), beta, strict=True)
        }
    if option == "regime":
        means = laws.regime_truth(spec)
        out = {f"ey_regime[{label}]": value for label, value in means.items()}
        out.update(
            {
                f"ate_regime[{label} vs treat]": value - means["treat"]
                for label, value in means.items()
                if label != "treat"
            }
        )
        return out
    if option in ("ipsi", "tilt"):
        means = laws.ipsi_truth(spec) if option == "ipsi" else laws.tilt_truth(spec)
        stem = "ipsi" if option == "ipsi" else "rr_tilt"
        label = (lambda d: f"odds x{d:g}") if option == "ipsi" else (lambda d: f"rr {d:g}")
        out = {f"ey_{stem}[natural course]": means[1.0]}
        for d in DELTAS[1:]:
            out[f"ey_{stem}[{label(d)}]"] = means[d]
            out[f"ate_{stem}[{label(d)} vs natural course]"] = means[d] - means[1.0]
        return out
    if option.startswith("projection_"):
        scale = option.removeprefix("projection_")
        stem = "cate_projection" if scale == "difference" else "log_crr_projection"
        beta = laws.projection_truth(spec, scale)
        return {f"{stem}[(intercept)]": float(beta[0]), f"{stem}[W1]": float(beta[1])}
    if option == "three_arm":
        means = laws.three_arm_truth(spec)
        out = {f"ey[{a}]": m for a, m in means.items()}
        for a in (1.0, 2.0):
            out[f"ate[{a} vs 0.0]"] = means[a] - means[0.0]
            out[f"rr[{a} vs 0.0]"] = means[a] / means[0.0]
            out[f"or[{a} vs 0.0]"] = (means[a] / (1 - means[a])) / (means[0.0] / (1 - means[0.0]))
        return out
    if option == "shift":
        means = {d: laws.shift_truth(spec, d) for d in SHIFTS}
        out = {}
        for d, value in means.items():
            out[f"ey_policy[{_shift_label(d)}]"] = value
            if d:
                out[f"ate_policy[{_shift_label(d)} vs {_shift_label(0.0)}]"] = value - means[0.0]
        return out
    if option in ("stratum_row", "stratum_cluster"):
        level = option.removeprefix("stratum_")
        column = "S_row" if level == "row" else "S_cluster"
        out = {}
        for s in (0.0, 1.0):
            for name, value in laws.stratum_truth(spec, level, s).items():
                out[f"{name}[{column}={s}]"] = value
        return out
    raise KeyError(option)


def _shift_label(delta: float) -> str:
    return "natural course" if delta == 0.0 else f"{delta:+g}"


def learned_rule_truths(result: Any, spec: laws.PointLaw) -> tuple[dict[str, float], int]:
    """The learned-rule fit's per-draw truths and the folds that fell back to Monte Carlo."""
    rule = learned.harness(result, learned.outcome_learner(), spec, LEARNED_RULE)
    plain = truths("plain", spec)
    return (
        {
            f"ey_learned_rule[{LEARNED_RULE}]": rule.truth,
            "ey_known_regime[treat]": plain["ey1"],
            "ey_natural_course[natural course]": plain["ey_obs"],
            f"ate_learned_rule[{LEARNED_RULE} vs treat]": rule.truth - plain["ey1"],
            f"ate_learned_rule[{LEARNED_RULE} vs natural course]": rule.truth - plain["ey_obs"],
        },
        rule.fallbacks,
    )


# ----------------------------------------------------------------------------------- the fit


#: ``DRTMLE`` keeps the canonical propensity bounds on every law
#: (``few_cluster_floor_tmle.DRTMLE_G_BOUNDS``, 0.01): the bound also sets the truncation of a
#: reduced regression, so loosening it moves every draw's standard error (re-review finding 1:
#: 0.001 put the SE ratio at 1.2 to 1.7 on the V laws). A known mechanism outside the bounds is
#: refused by the package; on the V laws (propensity index SD about 1.04) a row falls outside on
#: up to about 1% of draws at 39 clusters, a positivity property of the law, not of the cluster
#: count. Those draws are replaced for the ``DRTMLE`` fits only (:func:`positivity_frame`), so
#: the ``drtmle_known`` cells read the law conditional on every row's propensity in the bounds,
#: and every replacement is recorded (plan 5.1).
POSITIVITY_BOUNDS: Final[tuple[float, float]] = source.DRTMLE_G_BOUNDS
#: The seed stream of a replacement draw, and the most replacements one draw may take.
POSITIVITY_STREAM: Final[str] = "positivity"
MAX_REPLACEMENTS: Final[int] = 50


#: The columns of a key's replacement record (:func:`positivity_frame`).
REPLACED_COLUMNS: Final[tuple[str, ...]] = (
    "law",
    "option",
    "clusters",
    "replicate",
    "replacements",
)


def replaced_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """A key's replacement record from :func:`key_rows`' ``attrs["replaced"]``."""
    return pd.DataFrame(rows.attrs.get("replaced", []), columns=list(REPLACED_COLUMNS))


def within_positivity(frame: pd.DataFrame) -> bool:
    """Whether every exact propensity column (``g0``, ``g1``, ``g2``) lies in
    :data:`POSITIVITY_BOUNDS` (a frame with none is within)."""
    low, high = POSITIVITY_BOUNDS
    columns = [c for c in ("g0", "g1", "g2") if c in frame.columns]
    values = frame[columns].to_numpy()
    return bool(((values >= low) & (values <= high)).all())


def positivity_frame(
    key: tuple[str, str, int], replicate: int, stream: str, frame: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """The draw the ``DRTMLE`` fits read at ``replicate``: ``frame`` when it is within
    :data:`POSITIVITY_BOUNDS`, else the first replacement on the ``positivity`` sub-stream that
    is, with the number of replacements taken. Refuses after :data:`MAX_REPLACEMENTS`."""
    name, option, clusters = key
    attempt = 0
    while not within_positivity(frame):
        attempt += 1
        if attempt > MAX_REPLACEMENTS:
            raise RuntimeError(f"{key} replicate {replicate}: no draw within the bounds")
        seed = draw_seed(
            name, option, clusters, replicate, f"{stream}/{POSITIVITY_STREAM}/{attempt}"
        )
        frame = draw(name, clusters, option, seed)
    return frame, attempt


def fit_result(
    fit: str,
    option: str,
    name: str,
    frame: pd.DataFrame,
    clusters: int,
    *,
    outcome_learner: Any = None,
) -> Any:
    """One fit of one draw; ``outcome_learner`` replaces the learned-rule fit's declared
    learner (the witness mutation, design review point 5)."""
    spec = law(name)
    chosen = OPTIONS[option]
    overrides = chosen.overrides(spec, fit)
    if outcome_learner is not None:
        overrides["outcome_learner"] = outcome_learner
    if family_of(fit) != "drtmle_known" and "g_bounds" not in overrides:
        overrides["g_bounds"] = source.G_BOUNDS if mechanism(fit) == "known" else "auto"
    roles = {} if chosen.roles is None else chosen.roles(spec, fit)
    if option == "shift":
        roles.pop("treatment_probabilities", None)
    columns = (
        (*spec.covariates, *source.NOISE_COLUMNS) if fit in source.D5_FITS else spec.covariates
    )
    # A baseline stratum is also an adjustment covariate (the package requires it).
    columns = (*columns, *roles.get("strata", ()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return source.point_result(
            fit, frame, clusters, covariate_columns=columns, roles=roles, **overrides
        )


_STEM_KINDS: Final[dict[str, str]] = {
    "ey0": "arm_mean",
    "ey1": "arm_mean",
    "ey_regime": "regime_mean",
    "ate_regime": "regime_contrast",
    "ey_ipsi": "ipsi_mean",
    "ate_ipsi": "ipsi_contrast",
    "ey_rr_tilt": "tilt_mean",
    "ate_rr_tilt": "tilt_contrast",
    "ey_known_regime": "known_regime_mean",
    "ey_natural_course": "natural_course_mean",
    "ey_learned_rule": "learned_rule_mean",
    "ey_policy": "shift_mean",
    "ate_policy": "shift_contrast",
    "cate_projection": "cate_projection",
    "log_crr_projection": "log_crr_projection",
}
_THREE_ARM_KINDS: Final[dict[str, str]] = {
    "ey": "arms3_mean",
    "ate": "arms3_contrast",
    "rr": "arms3_rr",
    "or": "arms3_or",
}


def declared_kind(option: str, estimand: str) -> str:
    """The kind a cell is keyed on: the package's kind of the estimate at the law's population
    magnitudes. A draw's realized magnitude can fall outside a kind's range (a rule declared at
    treated share 0.2 treats 0.19 of one draw's rows), where the package reads ``None`` for that
    draw; the row records both, and the cell keeps its declared kind (plan 1.2)."""
    stem, _, inside = estimand.partition("[")
    if option.startswith("msm_"):
        return option
    if option == "three_arm":
        return _THREE_ARM_KINDS[stem]
    if option.startswith("stratum_"):
        return f"stratum_{_STEM_KINDS.get(stem, stem)}"
    if stem == "ate_learned_rule":
        side = "natural" if inside.endswith("vs natural course]") else "static"
        return f"learned_rule_contrast_{side}"
    return _STEM_KINDS.get(stem, stem)


def cell_name(fit: str, option: str, estimand: str, name: str, clusters: int, arm: str) -> str:
    """The published name of one cell."""
    return f"{fit}-{option}-{estimand}__{name}__j{clusters}__{arm}"


class _OnIntervalScale:
    """An estimate read on its interval scale: ``psi`` is its ``inference_value``.

    A ratio (``rr``, ``or`` and their three-arm and stratum forms) reports ``psi`` on the ratio
    scale, but its standard error, influence curve and interval are on the log scale
    (``interval_scale="log"``). The arms read the point on the scale of the standard error,
    and the truth is transformed alike (:func:`on_interval_scale`); coverage is the same on
    either scale, and bias and the SE ratio are read where the interval is built.
    """

    def __init__(self, estimate: Any) -> None:
        self._estimate = estimate

    def __getattr__(self, name: str) -> Any:
        if name == "psi":
            return float(self._estimate.inference_value)
        return getattr(self._estimate, name)


#: The interval scales the study reads, and their transform of a truth.
INTERVAL_SCALES: Final[dict[str, Callable[[float], float]]] = {
    "identity": lambda value: value,
    "log": math.log,
}


def on_interval_scale(estimate: Any, truth: float) -> tuple[Any, float]:
    """The estimate and its truth on the estimate's interval scale (see
    :class:`_OnIntervalScale`). Refuses a scale the study does not declare."""
    scale = str(getattr(estimate, "interval_scale", "identity") or "identity")
    if scale not in INTERVAL_SCALES:
        raise ValueError(f"interval scale {scale!r} is not declared by the study")
    if scale == "identity":
        return estimate, truth
    return _OnIntervalScale(estimate), INTERVAL_SCALES[scale](truth)


def _readings(estimate: Any, clusters: int, fit: str) -> dict[str, Any]:
    """Every arm's reading of one estimate. A shown estimate with a standard error of exactly
    0 (a constant learned rule against the matching static arm; ``ey_obs`` on a draw whose
    cluster means coincide, as on ``equal10_crd`` when the latent makes the outcome follow the
    treatment) is withheld for that estimate alone (plan 5.0, extended to every kind by the
    S-l1 design review B1): a miss under G1 and out of both control clauses, never a covered
    zero-width interval, and the fit's other estimates keep their draw."""
    arms = [arm for arm, _ in source.arms(fit, clusters)]
    se = float(estimate.plugin_std_error)
    if math.isfinite(se) and se == 0.0 and not floor.trigger_of(estimate):
        df = float(estimate.reference_df) if estimate.reference_df is not None else math.inf
        reading = floor.Reading(float(estimate.psi), float("nan"), math.nan, df, ZERO_SE)
        return dict.fromkeys(arms, reading)
    return floor.reference_readings(
        estimate, clusters=clusters, covariates=len(source.covariates(fit)), arms=arms
    )


def fit_rows(
    fit: str,
    option: str,
    name: str,
    clusters: int,
    replicate: int,
    frame: pd.DataFrame,
    *,
    requested: int,
) -> list[dict[str, Any]]:
    """Every row of one fit of one draw: each reported estimate's arms, with its kind."""
    spec = law(name)
    count = clusters * OPTIONS[option].clusters
    result = fit_result(fit, option, name, frame, count)
    if option == "learned_rule":
        truth, fallbacks = learned_rule_truths(result, spec)
        treated = float(np.mean(realized_arms(result.nuisance.regimes) == 1))
    else:
        truth, fallbacks, treated = truths(option, spec), 0, math.nan
    rows = []
    names = list(result.estimates)
    scope = point_model_scope(result.nuisance, result.data)
    for estimand, estimate in result.estimates.items():
        if estimand.startswith(REPORTED_ONLY):
            continue  # an optimal-rule value is reported, not gated (plan 1.3)
        if option.startswith("stratum_") and "[" not in estimand:
            continue  # the plain fit gates the margins; this fit's count is the stratum's
        if estimand not in truth:
            raise KeyError(f"{fit} {option} on {name}: no truth for {estimand!r}")
        kind, _, follow = point_estimand_kind(
            estimand,
            estimator=result.estimator,
            data=result.data,
            regimes=getattr(result.nuisance, "regimes", None),
            names=names,
            scope=scope,
            family=PACKAGE_FAMILIES[family_of(fit)],
        )
        read, target = on_interval_scale(estimate, truth[estimand])
        readings = _readings(read, clusters, fit)
        for arm, role in source.arms(fit, clusters):
            row = floor.arm_row(
                readings[arm],
                cell=cell_name(fit, option, estimand, name, clusters, arm),
                role=role,
                replicate=replicate,
                n=len(frame),
                requested=requested,
                truth=target,
                clusters=clusters,
            )
            row.update(
                kind=declared_kind(option, estimand),
                package_kind=kind,
                follow_share=follow,
                treated_share=treated,
                fallbacks=fallbacks,
            )
            rows.append(row)
    return rows


def draw(name: str, clusters: int, option: str, seed: int) -> pd.DataFrame:
    """One draw for ``option`` (twice the clusters for the cluster-stratum fit), with the
    noise columns of the five-covariate configurations."""
    frame = laws.draw(name, clusters * OPTIONS[option].clusters, seed)
    return source.with_noise(frame, seed)


# --------------------------------------------------------------------------------- the runs

#: The study's seed (declared before any pilot; distinct from every registered study's and
#: from ``few_cluster_confirm.CONFIRM_SEED``, which a design test checks).
SEED: Final[int] = 20261130
#: The pilot's draws per cell (plan 5.0).
PILOT_REPLICATES: Final[int] = 400


def draw_seed(name: str, option: str, clusters: int, replicate: int, stream: str) -> int:
    """The seed of one draw: a child of :data:`SEED` keyed on the hashed labels. Every
    configuration of one ``(law, option, J, replicate)`` reads the same draw."""
    import hashlib

    joined = "\x1f".join((stream, name, option, str(clusters), str(replicate)))
    digest = hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest()
    sequence = np.random.SeedSequence(entropy=SEED, spawn_key=(int.from_bytes(digest, "big"),))
    return int(sequence.generate_state(1)[0])


def keys() -> list[tuple[str, str, int]]:
    """Every draw key ``(law, option, J)``, in a fixed order. A key holds every draw of each
    of its cells, which is why a shard takes whole keys (plan 5.7, rev 6.1)."""
    return sorted({(name, option, clusters) for _, option, name, clusters in grid()})


def estimated_cost(key: tuple[str, str, int]) -> float:
    """A key's CPU seconds per replicate before the pilot measures it: the per-fit planning
    rates of plan 5.1 by family, scaled by the option's weight and linearly in the count.
    Used only to pack the pilot's shards; the property run packs by the pilot's timings."""
    name, option, clusters = key
    per_fit = {
        "tmle_in_sample": 0.011,
        "tmle_stacked": 0.024,
        "tmle_fold_evaluated": 0.026,
        "drtmle_known": 0.8,
    }
    weight = {
        "regime": 3.6,
        "ipsi": 1.5,
        "tilt": 1.5,
        "learned_rule": 25.0,
        "shift": 6.0,
        "three_arm": 1.5,
        "stratum_cluster": 2.0,
    }.get(option, 1.0)
    scale = max(clusters, 6) / 20.0
    return sum(
        per_fit[family_of(fit)] * weight * scale
        for fit in CONFIGURATIONS
        if option in options_of(fit, name) and clusters in ladder(fit)
    )


#: One replicate's measured CPU seconds per key (the cells probe, replicate 0 of the ``cells``
#: stream; first calls include the one-time truth integrals), which packs the pilot's shards.
KEY_COSTS: Final[str] = "few_cluster_point_key_costs.csv"
#: Every declared estimate cell: ``(fit, option, law, clusters, estimand, kind)``, from the same
#: probe (review 6 m3). A lost fit is a lost draw of each of its cells listed here.
CELLS: Final[str] = "few_cluster_point_cells.csv"


def probe_costs() -> dict[tuple[str, str, int], float]:
    """:data:`KEY_COSTS` as a mapping; a key the probe lacks takes :func:`estimated_cost`."""
    from pathlib import Path

    table = pd.read_csv(Path(__file__).with_name(KEY_COSTS))
    measured = {
        (str(r.law), str(r.option), int(r.clusters)): float(r.cpu_seconds)
        for r in table.itertuples()
    }
    return {k: measured.get(k, estimated_cost(k)) for k in keys()}


@functools.cache
def _declared_estimands() -> dict[tuple[str, str, str, int], frozenset[str]]:
    table = declared_cells()
    out: dict[tuple[str, str, str, int], set[str]] = {}
    for row in table.itertuples():
        key = (str(row.fit), str(row.option), str(row.law), int(row.clusters))
        out.setdefault(key, set()).add(str(row.estimand))
    return {key: frozenset(names) for key, names in out.items()}


def declared_estimands(fit: str, option: str, name: str, clusters: int) -> frozenset[str]:
    """The declared estimands of one fit (:data:`CELLS`)."""
    return _declared_estimands().get((fit, option, name, clusters), frozenset())


def pilot_costs() -> dict[tuple[str, str, int], float]:
    """Each key's pilot CPU seconds per replicate (``pilot-timing.csv``), which packs the
    property run's shards (plan 5.7). Refuses a key the pilot did not time."""
    table = pd.read_csv(STUDY.artifacts / "pilot-timing.csv")
    measured = {
        (str(r.law), str(r.option), int(r.clusters)): float(r.cpu_seconds) / int(r.replicates)
        for r in table.itertuples()
    }
    missing = sorted(set(keys()) - set(measured))
    if missing:
        raise KeyError(f"{len(missing)} keys have no pilot timing, e.g. {missing[:3]}")
    return {key: measured[key] for key in keys()}


def declared_cells() -> pd.DataFrame:
    """:data:`CELLS` as a frame."""
    from pathlib import Path

    return pd.read_csv(Path(__file__).with_name(CELLS))


def pack(costs: dict[tuple[str, str, int], float], shards: int) -> list[list[tuple[str, str, int]]]:
    """Whole keys into ``shards`` bins, largest first into the lightest bin (ties by index)."""
    bins: list[list[tuple[str, str, int]]] = [[] for _ in range(shards)]
    loads = [0.0] * shards
    for key in sorted(costs, key=lambda k: (-costs[k], k)):
        at = min(range(shards), key=lambda i: (loads[i], i))
        bins[at].append(key)
        loads[at] += costs[key]
    return [sorted(b) for b in bins]


def key_label(key: tuple[str, str, int]) -> str:
    """A file-safe label of a draw key."""
    name, option, clusters = key
    return f"{name}__{option}__j{clusters}"


#: Replicates whose arm rows :func:`key_rows` holds as dicts before it turns them into a frame
#: (a key at 8,000 draws holds up to about 3.6 million arm rows).
ROW_CHUNK: Final[int] = 200


def key_rows(
    key: tuple[str, str, int],
    *,
    stream: str,
    replicates: int,
    every_fit: bool = False,
    checkpoint: Any = None,
) -> pd.DataFrame:
    """Every arm row of every draw of one key, each draw fitted by every configuration that
    runs it, with each fit's CPU seconds. A fit that raises writes no arm row at that draw (a
    lost draw of each of its cells, counted from ``requested_replicates``) and one row in the
    frame's ``attrs["lost"]``. On a clause-1 step law only the declared cells are fitted
    (:data:`CLAUSE_ONE_STEP_CELLS`), unless ``every_fit`` (the step pilot, :func:`run_steps`).

    With a ``checkpoint`` directory, each block of :data:`ROW_CHUNK` replicates is written there
    when it completes (``chunk-<start>.json`` with its lost and replaced records, then
    ``chunk-<start>.parquet`` as the completion mark), and a call finds the completed blocks and
    fits from the first missing one. Every draw is seeded by its replicate, so a resumed key
    reads the same rows as an uninterrupted one."""
    import json
    import time
    from pathlib import Path

    name, option, clusters = key
    rows: list[dict[str, Any]] = []
    lost: list[dict[str, Any]] = []
    fits = [f for f in CONFIGURATIONS if option in options_of(f, name) and clusters in ladder(f)]
    step = not every_fit and name in laws.CLAUSE_ONE_STEP_LAWS
    if step:  # a clause-1 step law: only its declared cells (CLAUSE_ONE_STEP_CELLS)
        fits = [f for f in fits if step_estimands(f, name)]
    replaced: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []
    folder = None if checkpoint is None else Path(checkpoint)
    start = 0
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        while start < replicates and (folder / f"chunk-{start:06d}.parquet").exists():
            frames.append(pd.read_parquet(folder / f"chunk-{start:06d}.parquet"))
            records = json.loads((folder / f"chunk-{start:06d}.json").read_text())
            lost += records["lost"]
            replaced += records["replaced"]
            start += ROW_CHUNK
    marks = (len(lost), len(replaced))

    def flush(first: int) -> None:
        # Bounded memory (dicts into a frame) and, with a checkpoint, one completed block.
        nonlocal rows, marks
        block = pd.DataFrame(rows)
        frames.append(block)
        rows = []
        if folder is not None:
            stem = folder / f"chunk-{first:06d}"
            records = {"lost": lost[marks[0] :], "replaced": replaced[marks[1] :]}
            stem.with_suffix(".json").write_text(json.dumps(records))
            block.to_parquet(stem.with_suffix(".partial"), index=False)
            stem.with_suffix(".partial").replace(stem.with_suffix(".parquet"))
        marks = (len(lost), len(replaced))

    for replicate in range(start, replicates):
        if replicate > start and replicate % ROW_CHUNK == 0:
            flush(replicate - ROW_CHUNK)
        frame = draw(name, clusters, option, draw_seed(name, option, clusters, replicate, stream))
        known: pd.DataFrame | None = None
        for fit in fits:
            read = frame
            if family_of(fit) == "drtmle_known":
                if known is None:
                    known, taken = positivity_frame(key, replicate, stream, frame)
                    if taken:
                        replaced.append(
                            {
                                "law": name,
                                "option": option,
                                "clusters": clusters,
                                "replicate": replicate,
                                "replacements": taken,
                            }
                        )
                read = known
            started = time.process_time()
            try:
                fitted = fit_rows(
                    fit, option, name, clusters, replicate, read, requested=replicates
                )
            except Exception as error:  # a lost fit is a miss; the accounting reads it
                lost.append(
                    {
                        "fit": fit,
                        "option": option,
                        "law": name,
                        "clusters": clusters,
                        "replicate": replicate,
                        "error": f"{type(error).__name__}: {str(error)[:200]}",
                        "estimand": "",
                    }
                )
                continue
            spent = time.process_time() - started
            prefix = f"{fit}-{option}-"
            if step:
                keep = step_estimands(fit, name)
                fitted = [
                    row
                    for row in fitted
                    if str(row["cell"]).split("__")[0].removeprefix(prefix) in keep
                ]
            for row in fitted:
                row["cpu_seconds"] = spent
            rows += fitted
            # A declared estimate the fit did not report (a fold that cannot evaluate it drops
            # it, as ``paf`` at a fold with no event) is a lost draw of that estimate's cells.
            reported = {str(row["cell"]).split("__")[0].removeprefix(prefix) for row in fitted}
            for estimand in sorted(declared_estimands(fit, option, name, clusters) - reported):
                lost.append(
                    {
                        "fit": fit,
                        "option": option,
                        "law": name,
                        "clusters": clusters,
                        "replicate": replicate,
                        "error": f"NotReported: the fit did not report {estimand}",
                        "estimand": estimand,
                    }
                )
    if start < replicates:
        flush(start + (replicates - 1 - start) // ROW_CHUNK * ROW_CHUNK)
    out = pd.concat([f for f in frames if not f.empty] or frames, ignore_index=True)
    out.attrs["lost"] = lost
    out.attrs["replaced"] = replaced
    return out


#: The columns of an audit row (plan 5.7: one row per estimate and draw), only those no arm
#: row derives (design review point 4): the estimate's fields, the positive arm's standard
#: error, degrees of freedom and trigger, and the IID control's standard error. Every arm row
#: is rebuilt from them by :func:`rebuild_rows` through the study's own readings.
AUDIT_FIELDS: Final[tuple[str, ...]] = (
    "n",
    "requested_replicates",
    "truth",
    "estimate",
    "kind",
    "package_kind",
    "follow_share",
    "treated_share",
    "fallbacks",
    "std_error",
    "reference_df",
    "trigger",
)
AUDIT_CONTROL_FIELD: Final[str] = "iid_std_error"
#: The kinds whose per-draw pilot rows test 13 reads (review 6 M3 (b)).
PILOT_DRAW_KINDS: Final[frozenset[str]] = frozenset(
    {
        "regime_mean",
        "regime_contrast",
        *LEARNED_KINDS,
    }
)


def _split(rows: pd.DataFrame) -> pd.DataFrame:
    stems = rows["cell"].str.rsplit("__", n=1)
    return rows.assign(estimate_cell=stems.str[0], arm=stems.str[1])


def audit_rows(rows: pd.DataFrame, *, below: int) -> pd.DataFrame:
    """One row per estimate cell and draw of replicates ``< below``: :data:`AUDIT_FIELDS` off
    the positive arm and the IID control's standard error (plan 5.7, re-review m6, design
    review point 4)."""
    frame = _split(rows.loc[rows["replicate"] < below])
    keys = ["estimate_cell", "replicate"]
    base = frame.loc[frame["arm"] == floor.REFERENCE_ARM, [*keys, *AUDIT_FIELDS]]
    control = frame.loc[frame["role"] == floor.CONTROL, [*keys, "std_error"]].rename(
        columns={"std_error": AUDIT_CONTROL_FIELD}
    )
    out = base.merge(control, on=keys, how="left", validate="one_to_one")
    return out.sort_values(keys, ignore_index=True)


def rebuild_rows(audit: pd.DataFrame) -> pd.DataFrame:
    """Every arm row of the audit block, rebuilt from :func:`audit_rows` through the readings
    :func:`fit_rows` takes (``floor.reference_readings`` swaps the quantile or the variance off
    the positive arm's standard error; the zero-SE rule withholds every arm)."""
    out: list[dict[str, Any]] = []
    for row in audit.itertuples(index=False):
        cell = str(row.estimate_cell)
        fit = cell.split("-", 1)[0]
        clusters = int(cell.rsplit("__j", 1)[1])
        trigger = "" if not isinstance(row.trigger, str) else row.trigger
        df = float(row.reference_df)
        arms = source.arms(fit, clusters)
        if trigger == ZERO_SE:
            readings = {
                arm: floor.Reading(float(row.estimate), math.nan, math.nan, df, ZERO_SE)
                for arm, _ in arms
            }
        else:
            readings = floor.readings_of(
                float(row.estimate),
                float(row.std_error),
                df,
                trigger,
                iid=float(getattr(row, AUDIT_CONTROL_FIELD)),
                clusters=clusters,
                covariates=len(source.covariates(fit)),
                arms=[arm for arm, _ in arms],
            )
        for arm, role in arms:
            built = floor.arm_row(
                readings[arm],
                cell=f"{cell}__{arm}",
                role=role,
                replicate=int(row.replicate),
                n=int(row.n),
                requested=int(row.requested_replicates),
                truth=float(row.truth),
                clusters=clusters,
            )
            built.update(
                kind=row.kind,
                package_kind=row.package_kind,
                follow_share=row.follow_share,
                treated_share=row.treated_share,
                fallbacks=row.fallbacks,
            )
            out.append(built)
    return pd.DataFrame(out)


def pilot_draws(rows: pd.DataFrame) -> pd.DataFrame:
    """The compact per-draw pilot file of the regime and learned-rule cells (review 6 M3)."""
    frame = _split(rows.loc[rows["kind"].isin(PILOT_DRAW_KINDS)])
    frame = frame.loc[frame["arm"] == floor.REFERENCE_ARM]
    return frame[
        [
            "estimate_cell",
            "replicate",
            "kind",
            "package_kind",
            "follow_share",
            "treated_share",
            "withheld",
            "trigger",
        ]
    ].assign(zero_se=frame["trigger"] == ZERO_SE)


def key_moments(rows: pd.DataFrame, *, audit: int) -> pd.DataFrame:
    """The cell moments of one key's rows (plan 5.7), each fit with its own arms."""
    from tests.studies import few_cluster_moments as moments

    frames = []
    fit_of = rows["cell"].str.split("-", n=1).str[0]
    for fit, group in rows.groupby(fit_of, sort=True):
        arms = [arm for arm, _ in source.arms(str(fit), 0)]
        frames.append(moments.from_rows(group, arms=arms, audit=audit))
    return pd.concat(frames, ignore_index=True)


def run_shard(
    *,
    stream: str,
    replicates: int,
    shard: int,
    shards: int,
    output: Any,
    scratch: Any,
    costs: dict[tuple[str, str, int], float] | None = None,
) -> list[str]:
    """Fit and summarize every key of one shard (plan 5.7, rev 6.1).

    Per key: fit every draw (the per-draw arm rows go to ``scratch``, outside ``output``, as the
    resumable checkpoint of a key), then run the registered summary on the key's complete rows
    and write to ``output/<label>/``: ``properties.csv``, ``property-failure-accounting.csv``,
    ``property-failures.csv`` (when a fit was lost), ``property-moments.parquet``,
    ``property-audit-rows.parquet`` (on the pilot stream ``pilot-draws.parquet`` in its place). A key
    whose ``output/<label>/done`` exists is skipped, so a stopped shard resumes. The scratch
    rows of a finished key are deleted. Returns the shard's key labels.
    """
    from pathlib import Path

    from tests.studies import few_cluster_point_estimands_properties as properties
    from tests.studies.evidence.manifest import write_csv

    out_root, scratch_root = Path(output), Path(scratch)
    scratch_root.mkdir(parents=True, exist_ok=True)
    chosen = pack(costs or probe_costs(), shards)[shard]
    audit = min(AUDIT_REPLICATES, replicates)
    for key in chosen:
        label = key_label(key)
        here = out_root / label
        if (here / "done").exists():
            continue
        rows_path = scratch_root / f"{label}.parquet"
        lost_path = scratch_root / f"{label}.lost.csv"
        replaced_path = scratch_root / f"{label}.replaced.csv"
        cached = rows_path.exists() and lost_path.exists() and replaced_path.exists()
        if cached:
            lost = pd.read_csv(lost_path, keep_default_na=False, na_values=[""])
            # Rows written before the unreported-estimate record (57f774ee) are refitted.
            cached = "estimand" in lost.columns
        if cached:
            rows = pd.read_parquet(rows_path)
            replaced = pd.read_csv(replaced_path)
        else:
            chunks = scratch_root / f"{label}.chunks"
            rows = key_rows(key, stream=stream, replicates=replicates, checkpoint=chunks)
            lost = pd.DataFrame(rows.attrs["lost"], columns=list(LOST_COLUMNS))
            replaced = replaced_frame(rows)
            rows.to_parquet(rows_path.with_suffix(".partial"), index=False)
            lost.to_csv(lost_path, index=False)
            replaced.to_csv(replaced_path, index=False)
            rows_path.with_suffix(".partial").replace(rows_path)
        summary, accounting, records = properties.summarize_shard(rows, lost, stream)
        here.mkdir(parents=True, exist_ok=True)
        write_csv(summary, here / "properties.csv")
        write_csv(accounting, here / "property-failure-accounting.csv")
        replaced.to_csv(here / "property-replacements.csv", index=False)
        if records is not None:
            write_csv(records, here / "property-failures.csv")
        key_moments(rows, audit=audit).to_parquet(here / "property-moments.parquet", index=False)
        if stream == "pilot":
            # The pilot keeps no audit block; test 13 reads its compact per-draw file.
            pilot_draws(rows).to_parquet(here / "pilot-draws.parquet", index=False)
        else:
            audit_rows(rows, below=audit).to_parquet(
                here / "property-audit-rows.parquet", index=False
            )
        fits = rows.assign(fit=rows["cell"].str.split("-", n=1).str[0])
        cpu = float(fits.drop_duplicates(["fit", "replicate"])["cpu_seconds"].sum())
        pd.DataFrame(
            [
                {
                    "law": key[0],
                    "option": key[1],
                    "clusters": key[2],
                    "replicates": replicates,
                    "lost": len(lost),
                    "cpu_seconds": cpu,
                }
            ]
        ).to_csv(here / "key.csv", index=False)
        (here / "done").write_text("done\n")
        rows_path.unlink(missing_ok=True)
        lost_path.unlink(missing_ok=True)
        replaced_path.unlink(missing_ok=True)
        shutil.rmtree(scratch_root / f"{label}.chunks", ignore_errors=True)
    return [key_label(k) for k in chosen]


def combine(output: Any) -> dict[str, pd.DataFrame]:
    """The record of a finished run: every key's outputs under ``output`` concatenated
    (plan 5.7, the combine step). Refuses a run with an unfinished key or a declared cell
    missing or repeated."""
    from pathlib import Path

    root = Path(output)
    return _collect_keys(root, keys(), set(published_cells()))


def _collect_keys(
    root: Path, chosen: list[tuple[str, str, int]], declared: set[str], *, exact: bool = False
) -> dict[str, pd.DataFrame]:
    """Require the exact completion set and one row per declared arm cell."""
    expected = {key_label(k) for k in chosen}
    found = {path.parent.name for path in root.glob("*/done")}
    if found != expected:
        missing, extra = sorted(expected - found), sorted(found - expected)
        raise RuntimeError(f"unfinished keys {missing[:5]} ({len(missing)}); unknown {extra[:5]}")
    parts: dict[str, list[pd.DataFrame]] = {}
    for label in sorted(found):
        here = root / label
        for name in ("properties.csv", "property-failure-accounting.csv", "property-failures.csv"):
            if (here / name).exists():
                parts.setdefault(name, []).append(
                    pd.read_csv(
                        here / name,
                        keep_default_na=False,
                        na_values=[""],
                        float_precision="round_trip" if exact else None,
                    )
                )
        for name in (
            "property-moments.parquet",
            "property-audit-rows.parquet",
            "pilot-draws.parquet",
            "key.csv",
            "property-replacements.csv",
        ):
            if (here / name).exists():
                reader = pd.read_csv if name.endswith(".csv") else pd.read_parquet
                parts.setdefault(name, []).append(reader(here / name))
    out = {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}
    summary = out["properties.csv"]
    cells = summary.loc[summary["property"] == FAMILY, "cell"]
    if cells.duplicated().any() or set(cells) != declared:
        raise RuntimeError(
            f"summary cells: {int(cells.duplicated().sum())} repeated, "
            f"{len(declared - set(cells))} missing, {len(set(cells) - declared)} undeclared"
        )
    out["properties.csv"] = summary.sort_values(["property", "cell"], ignore_index=True)
    return out


#: The run's per-key timing, committed beside the record (``key.csv`` of every key).
PROPERTY_TIMING: Final[str] = "property-timing.csv"
#: Each key's floor, route and red count (test 15).
POINT_FLOORS: Final[str] = "point-floors.csv"
#: The floors the first run read (:func:`registered_floors`).
REGISTERED_POINT_FLOORS: Final[str] = "point-floors-registered.csv"


def write_record(output: Any, artifacts: Any = None) -> None:
    """Combine the finished property run at ``output`` and write the committed record into
    ``artifacts`` (default ``STUDY.artifacts``): the summary, the failure accounting and
    records, the cell moments and the audit block (in parts), the replacements, the timing and
    the floors (plan 5.7's combine step)."""
    here = Path(artifacts) if artifacts is not None else STUDY.artifacts
    _write_tables(combine(output), here)


def _write_tables(record: dict[str, pd.DataFrame], here: Path) -> None:
    """Write one complete set of tables and recompute routes including lost fits."""
    from tests.studies import few_cluster_point_estimands_properties as properties
    from tests.studies.evidence.manifest import write_csv, write_rows

    write_csv(record["properties.csv"], here / "properties.csv")
    for name, order in (
        ("property-failure-accounting.csv", ["property", "cell", "leg"]),
        ("property-failures.csv", None),
        ("property-replacements.csv", list(REPLACED_COLUMNS)),
    ):
        frame = record[name]
        if order is not None:
            frame = frame.sort_values(order, ignore_index=True)
        write_csv(frame, here / name)
    write_rows(
        record["property-moments.parquet"].sort_values(["cell", "block"], ignore_index=True),
        here / "property-moments.parquet",
    )
    write_rows(
        record["property-audit-rows.parquet"].sort_values(
            ["estimate_cell", "replicate"], ignore_index=True
        ),
        here / "property-audit-rows.parquet",
    )
    write_csv(
        record["key.csv"].sort_values(["law", "option", "clusters"], ignore_index=True),
        here / PROPERTY_TIMING,
    )
    lost = floor.accounting_failures(here)
    routes = properties.routes(record["properties.csv"], lost)
    write_csv(properties.floor_table(routes), here / POINT_FLOORS)


#: The columns of a key's lost-fit table.
LOST_COLUMNS: Final[tuple[str, ...]] = (
    "fit",
    "option",
    "law",
    "clusters",
    "replicate",
    "error",
    "estimand",
)


# --------------------------------------------------------------------------------- the record

#: The resampling seed of the study's bootstrap streams (declared before any run).
RESAMPLING_SEED: Final[int] = 20261131
FAMILY: Final[str] = floor.FAMILY
#: The owner of the study's reds below a kind's floor (plan 5.5).
RED_OWNER: Final[str] = "X54-estimand-floor"
#: The property run's draws per cell (plan 5.0).
PROPERTY_REPLICATES: Final[int] = 8_000
#: The audit block: replicates below this keep their per-draw rows (plan 5.7).
AUDIT_REPLICATES: Final[int] = 100
#: The primary (plan 5.1): the first of stacked estimated ATT on ``unequal_share`` at 10, 20
#: and 39 clusters whose pilot predictive G1 pass probability at 3,000 reaches 0.90. Declared
#: here at its first candidate; the pilot's design test confirms or moves it before the
#: declaration.
PRIMARY_REPLICATES: Final[int] = 3_000
PRIMARY_FIT: Final[str] = "tmle_stacked_estimated"
PRIMARY_LAW: Final[str] = "unequal_share"
PRIMARY_ESTIMAND: Final[str] = "att"
PRIMARY_CANDIDATES: Final[tuple[int, ...]] = (10, 20, 39)
PRIMARY_CLUSTERS: Final[int] = PRIMARY_CANDIDATES[0]
SCENARIO: Final[str] = f"point_estimands_{PRIMARY_LAW}_j{PRIMARY_CLUSTERS}"
PRIMARY_N: Final[int] = 10 * PRIMARY_CLUSTERS


def arm_cells(row: Any) -> list[tuple[str, str]]:
    """``(cell name, role)`` of every arm of one declared estimate cell."""
    fit, option, name, clusters, estimand = (
        str(row.fit),
        str(row.option),
        str(row.law),
        int(row.clusters),
        str(row.estimand),
    )
    return [
        (cell_name(fit, option, estimand, name, clusters, arm), role)
        for arm, role in source.arms(fit, clusters)
    ]


@functools.cache
def published_cells() -> tuple[str, ...]:
    """Every published arm cell of the declared estimate cells."""
    return tuple(name for row in declared_cells().itertuples() for name, _ in arm_cells(row))


STUDY = StudyRecord(
    name="the clustered interval floors of the other point estimates",
    slug="few-cluster-point-estimands",
    artifacts=ROOT / "tests" / "canonical" / "few_cluster_point_estimands",
    document="docs/technical-reference/method-evidence/few-cluster-point-estimands.md",
    anchor="the-clustered-interval-floors-of-the-other-point-estimates",
    scenarios={SCENARIO: (PRIMARY_ESTIMAND,)},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly",
    reference=None,
    failure_bound={"cleverly": floor.PRIMARY_FAILURE_BOUND},
    truth_varies_by_replicate=True,
    modules=(
        "tests/studies/few_cluster_point_estimands.py",
        "tests/studies/few_cluster_point_estimands_properties.py",
        "tests/studies/few_cluster_point_estimands_pilot.py",
        "tests/studies/few_cluster_point_laws.py",
        "tests/studies/few_cluster_learned_rule.py",
        "tests/studies/few_cluster_moments.py",
        "tests/studies/few_cluster_floor_tmle.py",
        "tests/studies/few_cluster_floor.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_failures.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/seeds.py",
        "tests/conftest.py",
        "tests/studies/_learned_rule_law.py",
        "tests/studies/canonical_cvtmle.py",
        "tests/studies/canonical_drtmle.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/canonical_tmle.py",
        "tests/studies/clustered_few_cluster_properties.py",
        "tests/studies/clustered_few_cluster_tmle.py",
        "tests/studies/clustered_unequal_cvtmle.py",
        "tests/studies/clustered_unequal_laws.py",
        "tests/studies/fractional_glm.py",
        "tests/studies/point_study_helpers.py",
    ),
    runner_module="tests.studies.few_cluster_point_estimands",
    properties_module="tests.studies.few_cluster_point_estimands_properties",
    property_cells={FAMILY: published_cells()},
    publication_policy="reporting",
    record_kind="moments",
    moment_files=(
        "property-moments.parquet",
        "property-audit-rows.parquet",
        "property-replacements.csv",
    ),
)


#: The commit the committed property record's shards ran at (X313's rerun).
PROPERTY_RUN_COMMIT: Final[str] = "ffde0a0dd2e9edc1428c0ebf3fe26ae41e78031b"
#: The declared configuration the manifest records beside the run.
CONFIGURATION: Final[dict[str, Any]] = {
    "fits": dict(CONFIGURATIONS),
    "ladders": {family: list(counts) for family, counts in LADDERS.items()},
    "property_replicates": PROPERTY_REPLICATES,
    "audit_replicates": AUDIT_REPLICATES,
    "drtmle_positivity_bounds": list(POSITIVITY_BOUNDS),
    "drtmle_max_replacements": MAX_REPLACEMENTS,
    "record_kind": "moments",
    "primary": f"{SCENARIO}: {PRIMARY_FIT}, {PRIMARY_ESTIMAND}, {PRIMARY_CLUSTERS} clusters",
    # The commit the property shards ran at. The primary ran on it with the combined record
    # committed, so both used the same library code (``provenance-revisions.md``).
    "property_run_commit": PROPERTY_RUN_COMMIT,
}


def recorded_floors() -> dict[tuple[str, str], int]:
    """Each ``(package family, kind)`` floor the committed record reads (``point-floors.csv``),
    before the registry raises an entry to its family's ATE floor."""
    table = pd.read_csv(STUDY.artifacts / POINT_FLOORS)
    return {(str(row.package_family), str(row.kind)): int(row.floor) for row in table.itertuples()}


def registered_floors() -> dict[tuple[str, str], int]:
    """Each registered ``(package family, kind)`` floor, before the registry raises an entry to
    its family's ATE floor. A later reading of a study registered before this one takes the
    larger of its own floor and this one.

    These are the first run's floors (``fda49c30``), committed as :data:`REGISTERED_POINT_FLOORS`.
    A package entry is the larger of its floor here and in the current record
    (:func:`recorded_floors`)."""

    table = pd.read_csv(STUDY.artifacts / REGISTERED_POINT_FLOORS)
    return {(str(row.package_family), str(row.kind)): int(row.floor) for row in table.itertuples()}


@functools.cache
def measured_floors() -> Mapping[tuple[str, str], int]:
    """The point entries before the nine unverified designs reverted to 40.

    The earlier contrast study and both point records constrain every kind in
    a family, including the ATE itself. Neither rerun can lower an entry.
    """
    first, last = registered_floors(), recorded_floors()
    if first.keys() != last.keys():
        raise ValueError("point floor records disagree on the measured keys")
    return MappingProxyType(
        {
            (family, kind): max(
                floor.POINT_CONTRAST_FLOORS_BEFORE_L[family],
                first[family, "ate"],
                last[family, "ate"],
                first[family, kind],
                last[family, kind],
            )
            for family, kind in first
        }
    )


@functools.cache
def historical_floors() -> Mapping[tuple[str, str], int]:
    """The entries used for failure accounting after the last refit screen."""
    unverified = {
        ("tmle_fold_evaluated", "learned_rule_contrast_static"),
        ("tmle_fold_evaluated", "learned_rule_mean"),
        ("tmle_fold_evaluated", "regime_contrast"),
        ("tmle_fold_evaluated", "regime_mean"),
        ("tmle_in_sample", "regime_contrast"),
        ("tmle_in_sample", "regime_mean"),
        ("tmle_stacked", "learned_rule_contrast_static"),
        ("tmle_stacked", "regime_contrast"),
        ("tmle_stacked", "regime_mean"),
    }
    return MappingProxyType(dict(measured_floors()) | dict.fromkeys(unverified, 40))


# ------------------------------------------------------------------------------------ primary


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary draw: ``n // 10`` clusters of :data:`PRIMARY_LAW` (plan 5.0, the primary
    rule's pick from the pilot; ``pilot-sizing.csv``'s ``primary`` row)."""
    if scenario != SCENARIO:
        raise KeyError(scenario)
    seed_frame = draw(PRIMARY_LAW, n // 10, "plain", seed)
    return seed_frame, {PRIMARY_ESTIMAND: truths("plain", law(PRIMARY_LAW))[PRIMARY_ESTIMAND]}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary from this study's seed stream."""
    from tests.studies.evidence.seeds import draw_replicate

    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """The primary rows of one draw: the package's interval of :data:`PRIMARY_ESTIMAND` from
    :data:`PRIMARY_FIT`, as a user receives it.

    A draw whose estimate withholds its interval (an arm with one outcome value, F41) is a miss
    under the declared cell rule (plan 5.0: withheld draws count as misses). Its row carries the
    degenerate interval at the point, which covers only a truth equal to the point, and the
    retained plug-in standard error, as ``small-sample-wald`` publishes a withheld primary row.
    """
    import types

    from tests.studies.canonical_cvtmle import rows_from_result

    result = fit_result(PRIMARY_FIT, "plain", PRIMARY_LAW, frame, len(frame) // 10)
    estimate = result.estimates[PRIMARY_ESTIMAND]
    if not estimate.supplies_inference:
        psi, reference = float(estimate.psi), float(truth[PRIMARY_ESTIMAND])
        if estimate.scale == "ratio":
            raise ValueError(f"a withheld ratio primary is not declared: {estimate}")
        return [
            {
                "implementation": STUDY.implementation,
                "scenario": scenario,
                "replicate": replicate,
                "n": PRIMARY_N,
                "estimand": PRIMARY_ESTIMAND,
                "truth": reference,
                "estimate": psi,
                "inference_estimate": psi,
                "std_error": float(estimate.plugin_std_error),
                "ci_lower": psi,
                "ci_upper": psi,
                "inference_scale": "identity",
                "covered": int(psi == reference),
                "initial_estimate": math.nan,
            }
        ]
    # The primary law's cluster sizes vary by draw, so its row count does; the record's ``n`` is
    # the declared nominal size of 10 clusters of mean size 10.
    chosen = types.SimpleNamespace(estimates={PRIMARY_ESTIMAND: estimate}, n=PRIMARY_N)
    return rows_from_result(STUDY, chosen, truth, scenario, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = 1) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    from tests.studies.canonical_cvtmle import fitted_rows

    return fitted_rows(
        STUDY, draw_scenario, cleverly_rows, replicates=replicates, n=n, n_jobs=n_jobs
    )


def step_keys() -> list[tuple[str, str, int]]:
    """The draw keys of the clause-1 latent steps (plan 5.0, 5.1; design review point 2):
    the dose laws' shift fits, then every clause-1 step law's one option."""
    counts = sorted({count for ladder in LADDERS.values() for count in ladder})
    out = []
    for name in laws.STEP_LAWS:
        option = (
            "shift"
            if name in laws.DOSE_STEP_LAWS
            else laws.CLAUSE_ONE_STEP_BASES[laws.CLAUSE_ONE_STEP_LAWS[name]]
        )
        out += [
            (name, option, clusters)
            for clusters in counts
            if any(option in options_of(f, name) and clusters in ladder(f) for f in CONFIGURATIONS)
        ]
    return out


def step_cells(rows: pd.DataFrame) -> pd.DataFrame:
    """Per estimate cell of a step key: the positive's all-draw coverage and the control's
    paired ratio, the mean IID-control SE over the mean positive SE on the draws both show
    (the point of ``paired_se_ratio_interval``, which 5.0's clause-1 licensing reads)."""
    frame = _split(rows)
    out = []
    for cell, group in frame.groupby("estimate_cell", sort=True):
        positive = group.loc[group["arm"] == floor.REFERENCE_ARM].set_index("replicate")
        control = group.loc[group["role"] == floor.CONTROL].set_index("replicate")
        shown = positive.index[positive["withheld"] == 0].intersection(
            control.index[control["withheld"] == 0]
        )
        requested = int(positive["requested_replicates"].iloc[0])
        ratio = (
            float(control.loc[shown, "std_error"].mean() / positive.loc[shown, "std_error"].mean())
            if len(shown) >= 2
            else math.nan
        )
        out.append(
            {
                "estimate_cell": cell,
                "kind": str(positive["kind"].iloc[0]),
                "draws": requested,
                "hits": int(positive["covered"].sum()),
                "shown": len(shown),
                "paired_ratio": ratio,
            }
        )
    return pd.DataFrame(out)


#: The witness mutation's draws (design review point 5): two rule laws at 10 clusters, the
#: known-mechanism in-sample and stacked fits, 100 pilot-stream draws each.
MUTATION_LAWS: Final[tuple[str, ...]] = ("equal10_rule", "unequal_rule")
MUTATION_FITS: Final[tuple[str, ...]] = ("tmle_in_sample_known", "tmle_stacked_known")
MUTATION_CLUSTERS: Final[int] = 10
MUTATION_REPLICATES: Final[int] = 100


def main_terms_learner() -> Any:
    """The mutation's outcome learner: the declared learner without its treatment
    interactions, whose plug-in rule cannot vary with the covariates (constant rules)."""
    from sklearn.pipeline import Pipeline

    return Pipeline([("model", LogisticRegression(C=1e6, max_iter=5000, tol=1e-10))])


def witness_mutation_rows(name: str, fit: str, replicate: int) -> list[dict[str, Any]]:
    """The learned rule's treated share on one draw under the declared learner and under
    :func:`main_terms_learner`, through the study's own fit and :func:`realized_arms`."""
    clusters = MUTATION_CLUSTERS
    option = "learned_rule"
    frame = draw(name, clusters, option, draw_seed(name, option, clusters, replicate, "pilot"))
    out = []
    for label, learner in (("declared", None), ("main_terms", main_terms_learner())):
        result = fit_result(fit, option, name, frame, clusters, outcome_learner=learner)
        share = float(np.mean(realized_arms(result.nuisance.regimes) == 1))
        out.append(
            {
                "law": name,
                "fit": fit,
                "learner": label,
                "clusters": clusters,
                "replicate": replicate,
                "treated_share": share,
            }
        )
    return out


def run_witness_mutation(output: Any) -> None:
    """Write ``output/witness-mutation.csv`` (:func:`witness_mutation_rows` on every draw)."""
    from pathlib import Path

    rows = [
        row
        for name in MUTATION_LAWS
        for fit in MUTATION_FITS
        for replicate in range(MUTATION_REPLICATES)
        for row in witness_mutation_rows(name, fit, replicate)
    ]
    Path(output).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(output) / "witness-mutation.csv", index=False)


def run_steps(*, replicates: int, output: Any, keys_: list[tuple[str, str, int]]) -> None:
    """Fit the step keys ``keys_`` on the ``pilot`` stream and write each key's
    ``step-cells.csv`` (:func:`step_cells`) and ``key.csv`` under ``output/<label>/``, with a
    ``done`` file; a key with one is skipped."""
    from pathlib import Path

    root = Path(output)
    for key in keys_:
        folder = root / key_label(key)
        if (folder / "done").exists():
            continue
        rows = key_rows(key, stream="pilot", replicates=replicates, every_fit=True)
        folder.mkdir(parents=True, exist_ok=True)
        step_cells(rows).to_csv(folder / "step-cells.csv", index=False)
        replaced_frame(rows).to_csv(folder / "replacements.csv", index=False)
        name, option, clusters = key
        fits = rows.assign(fit=rows["cell"].str.split("-", n=1).str[0])
        spent = float(fits.drop_duplicates(["fit", "replicate"])["cpu_seconds"].sum())
        pd.DataFrame(
            [
                {
                    "law": name,
                    "option": option,
                    "clusters": clusters,
                    "replicates": replicates,
                    "lost": len(rows.attrs["lost"]),
                    "cpu_seconds": spent,
                }
            ]
        ).to_csv(folder / "key.csv", index=False)
        (folder / "done").write_text("")


# The declared replacement changes the gated variance, including the small-cluster
# coverage that sets an entry. Keep both mechanisms on each shared draw.
_RATIO = "projection_log_ratio"
_INHERITED = "7254b9abb44574107a1d44929cb75066aa7114195439355b4e4cc9ab1beafcaa"
_HISTORY = "a5448c0e57ab69bb83dc8fd604f504ccb98f0cc7756151956c2052a9001e733f"
# The replacement source stamp at 42b7b1aa, including its module hashes in sorted key order.
_REPLACEMENT = "8e9488454fe29e3a1ab145706784e197ceedc0d0bae63ffaec7bed5315c4c731"
_REASON = "invalidated: known log-ratio Jacobian affects the gated cluster floor"
#: The manifest's ``generation_mode``: whole draw keys replaced, every other row inherited.
RATIO_MODE = "targeted_key_replacement"
#: The digest of the inherited rows of each table with replaced keys, read off the baseline.
RETAINED_SHA256 = {
    "properties.csv": "f9a188ccc80152513b5354ab185d46b4096298c263024580df6959e861ffe97a",
    "property-failure-accounting.csv": "0eb026f73b45cd871fa921e51aa6eedb39d6bec899d07bd43566244aaa3eff0e",
    "property-failures.csv": "55300f8b91c194f395c9e4397a30e3fa48141f83444e31ae23ded8fb51baa033",
    "property-moments.parquet": "7e9131f154c3da528f98d1d8bea62b3047265912b33037aa3931e7dd48dc5c20",
    "property-audit-rows.parquet": "e9db3a04659c02f3aec0529c62538bb9ec4cb7525278e388ef2d7d6e15cc8b0c",
    "property-timing.csv": "d0e496489b89673308f200a236aea4b3418d8ddf79005576b6121a3ec3e0a218",
}
_Key = tuple[str, str, int]


def ratio_shards() -> list[list[_Key]]:
    """One law per shard, largest counts first for independent worker launches."""
    selected = [key for key in keys() if key[1] == _RATIO]
    if set(selected) != {
        (name, _RATIO, n) for name in BINARY_LAWS for n in (6, 7, 8, 9, 10, 15, 20, 30, 39)
    }:
        raise RuntimeError("changed ratio ladder")
    return [
        sorted((k for k in selected if k[0] == law), reverse=True) for law in sorted(BINARY_LAWS)
    ]


def _digest(path: Path) -> str:
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ratio_baseline() -> dict[str, Any]:
    """Verify all artifacts and the additional pilot, timing and historical floor tables."""
    import hashlib
    import json

    root = STUDY.artifacts
    path = root / "manifest.json"
    if _digest(path) != _INHERITED:
        raise RuntimeError("wrong baseline manifest")
    baseline = json.loads(path.read_text())
    if baseline["schema_version"] != 2 or baseline["configuration"]["seed"] != SEED:
        raise RuntimeError("wrong schema or seed")
    for field, value in CONFIGURATION.items():
        if baseline["configuration"][field] != value:
            raise RuntimeError(f"design changed: {field}")
    history = {
        p.name: _digest(p)
        for p in sorted(root.iterdir())
        if p.name.startswith(("pilot-", "point-floors", "property-timing"))
    }
    if hashlib.sha256("".join(k + v for k, v in history.items()).encode()).hexdigest() != _HISTORY:
        raise RuntimeError("historical tables changed")
    for name, digest in baseline["sha256"].items():
        if _digest(root / name) != digest:
            raise RuntimeError(f"cannot inherit {name}")
    return {
        "commit": "f692d5fe2474410363e82ca6718dda70aaa77f76",
        "manifest": baseline,
        "manifest_sha256": _INHERITED,
        "history": history,
    }


def _table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, keep_default_na=False, na_values=[""], float_precision="round_trip")


def _ratio_rows(frame: pd.DataFrame) -> pd.Series:
    """The entire option is replaced. Failure scenarios may span several arms."""
    if "option" in frame:
        return frame["option"].eq(_RATIO)
    if "scenarios" in frame:
        marked = frame["scenarios"].str.contains(f"-{_RATIO}-", regex=False)
        for scenarios in frame.loc[marked, "scenarios"]:
            if not all(f"-{_RATIO}-" in s for s in scenarios.split(";")):
                raise RuntimeError("mixed failure group")
        return marked
    name = "estimate_cell" if "estimate_cell" in frame else "cell"
    return frame[name].str.contains(f"-{_RATIO}-", regex=False)


def retained_digest(frame: pd.DataFrame) -> str:
    """The sha256 of the rows outside the replaced option, by value and in order.

    A column enters as numbers where every value is one, else as text, so a column whose
    integers a splice stored as floats keeps its digest. Seeds exceed a float's precision and
    enter as text.
    """
    import hashlib

    kept = frame.loc[~_ratio_rows(frame)]
    out = hashlib.sha256()
    for name in sorted(kept.columns):
        values = kept[name]
        out.update(f"{name}:{len(values)}:".encode())
        if pd.api.types.is_numeric_dtype(values) and name != "seed":
            numbers = values.to_numpy(dtype="<f8", na_value=np.nan)
            out.update(np.where(np.isnan(numbers), np.nan, numbers).tobytes())
        else:
            for start in range(0, len(values), 100_000):
                block = values.iloc[start : start + 100_000]
                out.update(
                    "\x1f".join(block.astype(object).where(block.notna(), "").map(str)).encode()
                )
    return out.hexdigest()


def replacement_findings(manifest: dict[str, Any]) -> list[str]:
    """What a composite manifest of this study says wrongly about its two sources."""
    if manifest.get("generation_mode") != RATIO_MODE:
        return [f"the manifest is not a {RATIO_MODE} composite"]
    composite = manifest["composite"]
    baseline, replacement = composite["baseline"], composite["replacement"]
    old, source = baseline["manifest"], replacement["subject"]
    revision = manifest["configuration"]["replacement_commit"]
    out = []

    def check(holds: bool, message: str) -> None:
        if not holds:
            out.append(message)

    import hashlib
    import json

    raw = (json.dumps(old, indent=2) + "\n").encode()
    check(
        baseline["manifest_sha256"] == _INHERITED == hashlib.sha256(raw).hexdigest(),
        "the baseline is not the inherited manifest",
    )
    history = "".join(k + v for k, v in baseline["history"].items()).encode()
    check(hashlib.sha256(history).hexdigest() == _HISTORY, "the historical tables differ")
    check(
        all(manifest[name] == old[name] for name in ("generated_with", "study_module_sha256")),
        "the primary's producer differs",
    )
    check(
        {k: v for k, v in manifest["configuration"].items() if k != "replacement_commit"}
        == old["configuration"],
        "the design differs from the baseline",
    )
    check(
        all(
            manifest["sha256"].get(name) == digest
            for name, digest in old["sha256"].items()
            if not name.startswith("propert") and name != POINT_FLOORS
        )
        and set(manifest["sha256"]) == set(old["sha256"]),
        "a file outside the property record changed",
    )
    commands = {
        key_label(key): [
            *("--replace-ratio", "worker", "--revision", revision, "--stream", "property"),
            *("--replicates", str(PROPERTY_REPLICATES), "--shards", "7"),
            *("--shard", str(shard), "--rank", str(rank), "--output", "$O"),
        ]
        for shard, keys_ in enumerate(ratio_shards())
        for rank, key in enumerate(keys_)
    }
    check(composite["selection"] == commands, "the selection is not the 63 declared keys")
    check(
        source["cleverly_commit"] == revision and source["cleverly_worktree_clean"] is True,
        "the replacement does not name one clean revision",
    )
    earlier = old["generated_with"]["subject"]
    check(
        all(
            source[field] == earlier[field]
            for field in ("python", "numpy", "scipy", "pandas", "scikit_learn", "joblib")
        ),
        "the two sources ran on different versions",
    )
    check(composite["analysis"].get("source") == replacement, "the analysis source differs")
    stamp = json.dumps(replacement, sort_keys=True).encode()
    check(hashlib.sha256(stamp).hexdigest() == _REPLACEMENT, "the replacement source differs")
    check(
        composite["reason"] == replacement["reason"] == _REASON
        and replacement["baseline"] == _INHERITED,
        "the reason or its baseline differs",
    )
    check(composite["retained_sha256"] == RETAINED_SHA256, "the inherited rows are not named")
    return out


def replaced_row_findings(name: str, frame: pd.DataFrame) -> list[str]:
    """Whether the rows of one table outside the replaced option are the baseline's."""
    same = retained_digest(frame) == RETAINED_SHA256[name]
    return [] if same else [f"{name}: an inherited row changed"]


def replacement_tables(summary: pd.DataFrame, diagnosis: pd.DataFrame) -> list[str]:
    """The two published tables on the replaced log-ratio projections.

    ``summary`` is ``properties.csv``. ``diagnosis`` is ``reading.csv`` of
    ``tests/diagnostics/x392_withheld_intervals``.
    """

    rows = summary.loc[
        (summary["role"] == "positive") & summary["cell"].str.contains(f"-{_RATIO}-", regex=False)
    ]
    rows = rows.assign(
        family=rows["cell"].str.split("-").str[0].map(family_of).map(PACKAGE_FAMILIES),
        withheld=rows["withheld_draws"] / rows["requested_draws"],
        known=rows["cell"].str.contains("_known-", regex=False),
        slope=rows["cell"].str.contains("[W1]", regex=False),
    )
    families = ("tmle_in_sample", "tmle_stacked")
    parts = [rows.loc[rows["family"] == family] for family in families]
    reds = [part.loc[~part["passed"].astype(bool)] for part in parts]
    entries = [historical_floors()[f, "log_crr_projection"] for f in families]
    counts = sorted(rows["clusters"].astype(int).unique())

    def span(red: pd.DataFrame, column: str) -> str:
        return f"{red[column].min():.3f} to {red[column].max():.3f}"

    def mean(part: pd.DataFrame, count: int) -> str:
        at = part.loc[part["known"] & part["slope"] & (part["clusters"] == count)]
        return f"{at['all_draw_coverage'].mean():.3f}"

    body: list[tuple[str, list[str]]] = [
        (
            "cells whose interval fails",
            [f"{len(r)} of {len(p)}" for r, p in zip(reds, parts, strict=True)],
        ),
        *(
            (f"of these, at {count} clusters", [str((r["clusters"] == count).sum()) for r in reds])
            for count in counts
            if any((r["clusters"] == count).any() for r in reds)
        ),
        ("of these, for the slope", [str(int(r["slope"].sum())) for r in reds]),
        (
            "coverage of the failing cells, over all draws",
            [span(r, "all_draw_coverage") for r in reds],
        ),
        (
            "coverage of the failing cells, over shown intervals",
            [span(r, "shown_coverage") for r in reds],
        ),
        ("share of draws they withhold", [span(r, "withheld") for r in reds]),
        ("clusters from which the interval is not experimental", [str(e) for e in entries]),
        (
            "lowest 99% coverage limit from there up",
            [
                f"{p.loc[p['clusters'] >= e, 'all_draw_ci_lower'].min():.3f}"
                for p, e in zip(parts, entries, strict=True)
            ],
        ),
        (
            "largest share withheld from there up",
            [
                f"{p.loc[p['clusters'] >= e, 'withheld'].max():.3f}"
                for p, e in zip(parts, entries, strict=True)
            ],
        ),
        *(
            (
                f"mean coverage of the slope, known probabilities, {count} clusters",
                [mean(p, count) for p in parts],
            )
            for count in (9, 10, 15)
        ),
    ]
    out = ["| log-ratio projections in the partial rerun | in-sample fit | stacked fit |"]
    out += ["| --- | --- | --- |", *(f"| {n} | {a} | {b} |" for n, (a, b) in body), ""]
    out += [
        "| 400 fresh draws of each design with a failing cell | known probabilities | estimated |",
        "| --- | --- | --- |",
    ]
    known = diagnosis["fit"].str.endswith("_known")
    halves = (diagnosis.loc[known], diagnosis.loc[~known])
    for label, column in (
        ("estimates shared before and after X392", "paired_before_after"),
        ("intervals shown, code of the earlier run", "shown_record"),
        ("intervals shown, before X392", "shown_before"),
        ("intervals shown, with X392", "shown_after"),
        ("withheld by X392", "lost_by_x392"),
        ("shown again by X392", "gained_by_x392"),
        ("intervals that cover, code of the earlier run", "hits_record"),
        ("intervals that cover, before X392", "hits_before"),
        ("intervals that cover, with X392", "hits_after"),
    ):
        out.append(
            f"| {label} | " + " | ".join(f"{half[column].sum():,}" for half in halves) + " |"
        )
    passes = all(
        p.loc[p["clusters"] >= e, "passed"].all() for p, e in zip(parts, entries, strict=True)
    )
    out += [
        "",
        f"The entries are {entries[0]} in sample and {entries[1]} for the stacked fit.",
        "Every positive from its entry up passes."
        if passes
        else "A positive from its entry up fails.",
    ]
    return out


def _splice(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Discard stale records even when the replacement has no failures."""
    kept = old.loc[~_ratio_rows(old)]
    if new.empty:
        return kept.reset_index(drop=True)
    # A key only carries the diagnostic arms of its own fit family.
    subset = "block" in old and set(new) <= set(old)
    if (not subset and set(new) != set(old)) or not _ratio_rows(new).all():
        raise RuntimeError("incorrect replacement table or key")
    return pd.concat([kept, new.reindex(columns=old.columns)], ignore_index=True)


def _verify_ratio(record: dict[str, pd.DataFrame], chosen: list[_Key]) -> None:
    """Check the draw IDs and audit against the complete per-key failure ledger."""
    from tests.studies import few_cluster_moments as moments

    timing = record["key.csv"]
    if (
        len(timing) != len(chosen)
        or set(timing[["law", "option", "clusters"]].itertuples(index=False, name=None))
        != set(chosen)
        or not timing["replicates"].eq(PROPERTY_REPLICATES).all()
    ):
        raise RuntimeError("incorrect key timing or draw count")
    summary = record["properties.csv"]
    arms = set(summary.cell)
    stems = {s.rsplit("__", 1)[0] for s in arms}
    if not record["property-replacements.csv"].empty:
        raise RuntimeError("no positivity redraws on the ratio option")
    if summary.cell.duplicated().any() or not summary.requested_draws.eq(PROPERTY_REPLICATES).all():
        raise RuntimeError("duplicate cell or incorrect draws")
    gone: dict[str, set[int]] = {stem: set() for stem in stems}
    failures = record.get("property-failures.csv", pd.DataFrame())
    for failure in failures.itertuples():
        j = int(failure.replicates)
        affected = set()
        for scenario in str(failure.scenarios).split(";"):
            arm = scenario.split("/", 1)[1]
            if arm not in arms or not 0 <= j < PROPERTY_REPLICATES:
                raise RuntimeError("undeclared failure")
            affected.add(arm.rsplit("__", 1)[0])
        for stem in affected:
            _, law_name, count = stem.rsplit("__", 2)
            if j in gone[stem] or failure.seed != draw_seed(
                law_name, _RATIO, int(count[1:]), j, "property"
            ):
                raise RuntimeError("duplicate failure or seed mismatch")
            gone[stem].add(j)
    if timing.lost.sum() != len(failures):
        raise RuntimeError("failure count mismatch")
    for row in summary.itertuples():
        if row.replicates != PROPERTY_REPLICATES - len(gone[str(row.cell).rsplit("__", 1)[0]]):
            raise RuntimeError("summary count mismatch")
    audit = record["property-audit-rows.parquet"]
    ids = audit.groupby("estimate_cell").replicate.agg(sorted).to_dict()
    expected = {s: sorted(set(range(AUDIT_REPLICATES)) - g) for s, g in gone.items()}
    if ids != {s: v for s, v in expected.items() if v}:
        raise RuntimeError("audit mismatch")
    blocks = record["property-moments.parquet"]
    whole = moments.combine([blocks], blocks=False)
    if set(whole.cell) != stems or blocks.duplicated(["cell", "block"]).any():
        raise RuntimeError("missing or repeated moment cells")
    full = range(PROPERTY_REPLICATES)
    first, second = sum(full), sum(j * j for j in full)
    for cell in whole.itertuples():
        lost = gone[str(cell.cell)]
        if cell.rid1 != first - sum(lost) or cell.rid2 != second - sum(j * j for j in lost):
            raise RuntimeError("replicate checksum mismatch")
    rebuilt = key_moments(rebuild_rows(audit), audit=AUDIT_REPLICATES)
    pd.testing.assert_frame_equal(
        rebuilt.reindex(columns=blocks.columns).set_index("cell").sort_index(),
        blocks.loc[blocks.block == 0].set_index("cell").sort_index(),
        check_dtype=False,
        rtol=1e-10,
        atol=1e-12,
        check_like=True,
    )


def _combine_ratio(root: Path, destination: Path) -> None:
    """Stage a complete record outside the checkout, retaining inherited rows exactly."""
    selected = [k for shard in ratio_shards() for k in shard]
    cells = {s for s in published_cells() if f"-{_RATIO}-" in s}
    fresh = _collect_keys(root, selected, cells, exact=True)
    _verify_ratio(fresh, selected)
    for name in ("property-replacements.csv", "property-failure-accounting.csv"):
        if name not in fresh:
            raise RuntimeError(f"missing {name}")
    tables = {}
    for name in (
        "properties.csv",
        "property-failure-accounting.csv",
        "property-failures.csv",
        "property-replacements.csv",
        "property-moments.parquet",
        "property-audit-rows.parquet",
        "key.csv",
    ):
        path = STUDY.artifacts / (PROPERTY_TIMING if name == "key.csv" else name)
        tables[name] = _splice(_table(path), fresh.get(name, pd.DataFrame()))
    summary = tables["properties.csv"]
    if summary.cell.duplicated().any() or set(summary.cell) != set(published_cells()):
        raise RuntimeError("incomplete combined cells")
    tables["properties.csv"] = summary.sort_values(["property", "cell"], ignore_index=True)
    _write_tables(tables, destination)
    for name in tables:
        filename = PROPERTY_TIMING if name == "key.csv" else name
        old = _table(STUDY.artifacts / filename)
        merged = _table(destination / filename)
        pd.testing.assert_frame_equal(
            old.loc[~_ratio_rows(old)].reset_index(drop=True),
            merged.loc[~_ratio_rows(merged)].reset_index(drop=True),
            check_exact=True,
            check_dtype=False,
        )


def _replace_ratio(args: Any) -> None:
    """One guarded worker per key. The separate analysis never starts a fit."""
    import json
    import os
    import sys

    import cleverly
    from tests.studies import few_cluster_point_estimands_properties as properties
    from tests.studies.evidence import manifest
    from tests.studies.evidence.property_failures import PROPERTY_BOUND_KEY

    runtime = manifest.provenance()
    if (
        not Path(cleverly.__file__).resolve().is_relative_to(ROOT / "src")
        or runtime["cleverly_worktree_clean"] is not True
        or runtime["cleverly_commit"] != manifest._git("rev-parse", "@{u}")
    ):
        raise RuntimeError("expected the local library and a clean checkout at its upstream")
    base = ratio_baseline()
    previous = base["manifest"]["generated_with"]["subject"]
    for field in ("python", "numpy", "scipy", "pandas", "scikit_learn", "joblib"):
        if previous[field] != runtime[field]:
            raise RuntimeError(f"wrong version of {field}")
    threads = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    if any(os.environ.get(name) != "1" for name in threads):
        raise RuntimeError("use one numerical thread")
    if not args.revision or runtime["cleverly_commit"] != args.revision:
        raise RuntimeError("expected the reviewed revision")
    root = args.output.resolve()
    if root.is_relative_to(ROOT):
        raise RuntimeError("stage replacement outside the checkout")
    shards = ratio_shards()
    modules = manifest.study_module_hashes(STUDY)
    stamp = {"subject": runtime, "modules": modules, "baseline": _INHERITED, "reason": _REASON}
    run = root / args.revision
    folder = run / "keys"
    if args.replace_ratio == "worker":
        if args.shard not in range(len(shards)) or args.rank not in range(len(shards[args.shard])):
            raise ValueError("expected a declared shard and rank")
        key = shards[args.shard][args.rank]
        here = folder / key_label(key)
        scratch = run / "chunks" / key_label(key)
        meta = here / "source.json"
        # A successor may resume on a machine with a different scratch root.
        worker = {**stamp, "command": [arg.replace(str(args.output), "$O") for arg in sys.argv[1:]]}
        if meta.exists():
            if worker != json.loads(meta.read_text()):
                raise RuntimeError("cannot resume another run")
        else:
            if here.exists() or scratch.exists():
                raise RuntimeError("unattributed checkpoint")
            here.mkdir(parents=True)
            meta.write_text(json.dumps(worker), newline="\n")
        run_shard(
            stream="property",
            replicates=PROPERTY_REPLICATES,
            shard=0,
            shards=1,
            output=folder,
            scratch=scratch,
            costs={key: 1.0},
        )
        print("completed", key_label(key), flush=True)
        return
    workers = {}
    if args.rank is not None:
        raise ValueError("a combiner has no rank")
    for shard in shards:
        for key in shard:
            label = key_label(key)
            entry = json.loads((folder / label / "source.json").read_text())
            workers[label] = entry.pop("command")
            for required in (
                "properties.csv",
                "property-failure-accounting.csv",
                "property-audit-rows.parquet",
                "property-moments.parquet",
                "property-replacements.csv",
                "key.csv",
                "done",
            ):
                if not (folder / label / required).is_file():
                    raise RuntimeError(f"missing {required} for {label}")
            timing = _table(folder / label / "key.csv")
            if (
                len(timing) != 1
                or key_label(tuple(timing[["law", "option", "clusters"]].iloc[0])) != label
            ):
                raise RuntimeError(f"wrong key for {label}")
            if entry != stamp:
                raise RuntimeError(f"wrong provenance on {label}")
    stage = run / "record"
    stage.mkdir()
    old = base["manifest"]
    for name in old["sha256"]:
        if not name.startswith("propert"):
            shutil.copyfile(STUDY.artifacts / name, stage / name)
    _combine_ratio(folder, stage)
    routes = properties.routes(_table(stage / "properties.csv"), floor.accounting_failures(stage))
    first = registered_floors()
    last = recorded_floors()

    maxima = {}
    owners = {}
    for (family, kind), route in routes.items():
        package = PACKAGE_FAMILIES[family]
        pair = (package, kind)
        maxima[f"{package}/{kind}"] = max(
            first[pair], last[pair], measured_floors()[package, "ate"], route.floor
        )
        owners.update(route.owners)
    analysis = {
        "command": [arg.replace(str(args.output), "$O") for arg in sys.argv[1:]],
        "source": stamp,
        "entries": maxima,
        "owners": owners,
        "inherited_rows": "exact comparison passed for every retained table",
        "timing": _digest(stage / PROPERTY_TIMING),
        "floors": _digest(stage / POINT_FLOORS),
    }
    composite = {
        "baseline": base,
        "selection": workers,
        "reason": _REASON,
        "replacement": stamp,
        "analysis": analysis,
        "retained_sha256": RETAINED_SHA256,
    }
    configuration = {
        **CONFIGURATION,
        PROPERTY_BOUND_KEY: float(properties.FAILURE_BOUND),
        "replacement_commit": args.revision,
    }
    manifest.write_manifest(
        stage / "manifest.json",
        STUDY,
        [stage / n for n in old["sha256"]],
        configuration=configuration,
        # The top level keeps the primary's producer; the composite names the replacement's.
        subject_provenance=old["generated_with"]["subject"],
        module_hashes=old["study_module_sha256"],
        carried={"generation_mode": RATIO_MODE, "composite": composite},
    )
    report = [
        "# Cluster floors after the log-ratio replacement",
        "",
        _REASON,
        "",
        "| Family and kind | Protected entry |",
        "| --- | --- |",
    ]
    report.extend(f"| {name} | {entry} |" for name, entry in sorted(maxima.items()))
    (run / "entries.md").write_text("\n".join(report) + "\n", newline="\n")
    print("combined manifest", _digest(stage / "manifest.json"), flush=True)


def main() -> None:
    """``python -m tests.studies.few_cluster_point_estimands --stream pilot --shard 0
    --shards 16 --output DIR``: fit one shard's keys, resuming from ``DIR/keys``."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stream", default="pilot")
    parser.add_argument("--replicates", type=int, default=PILOT_REPLICATES)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=None)
    parser.add_argument(
        "--steps",
        action="store_true",
        help="fit this shard of the clause-1 latent step laws (plan 5.0) instead",
    )
    parser.add_argument(
        "--witness-mutation",
        action="store_true",
        help="run the learned-rule witness mutation (design review point 5) instead",
    )
    parser.add_argument(
        "--combine",
        action="store_true",
        help="combine the finished property run at --output into the committed record",
    )
    parser.add_argument(
        "--keys",
        type=Path,
        default=None,
        help="a CSV of law,option,clusters: fit only these draw keys (a pilot rerun)",
    )
    parser.add_argument("--replace-ratio", choices=("worker", "combine"))
    parser.add_argument("--revision")
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    if args.replace_ratio:
        if args.keys or args.steps or args.witness_mutation or args.combine or args.scratch:
            parser.error("the replacement has fixed keys and its own checkpoint directory")
        if args.stream != "property" or args.replicates != PROPERTY_REPLICATES or args.shards != 7:
            parser.error("use --stream property --replicates 8000 --shards 7")
        _replace_ratio(args)
        return
    if args.combine:
        write_record(args.output)
        return
    if args.witness_mutation:
        run_witness_mutation(args.output)
        return
    if args.steps:
        chosen = step_keys()
        if args.keys is not None:  # a step-pilot rerun of the listed keys only
            listed = pd.read_csv(args.keys)
            wanted = set(
                zip(listed["law"], listed["option"], listed["clusters"].astype(int), strict=True)
            )
            chosen = [key for key in chosen if key in wanted]
        chosen = chosen[args.shard :: args.shards]
        run_steps(replicates=args.replicates, output=args.output, keys_=chosen)
        return
    if args.scratch is None:
        parser.error("--scratch is required")
    costs = pilot_costs() if args.stream == "property" else None
    if args.keys is not None:
        listed = pd.read_csv(args.keys)
        known = probe_costs()
        costs = {
            key: known[key]
            for key in zip(
                listed["law"], listed["option"], listed["clusters"].astype(int), strict=True
            )
        }
    run_shard(
        stream=args.stream,
        replicates=args.replicates,
        shard=args.shard,
        shards=args.shards,
        output=args.output,
        scratch=args.scratch,
        costs=costs,
    )


if __name__ == "__main__":
    main()
