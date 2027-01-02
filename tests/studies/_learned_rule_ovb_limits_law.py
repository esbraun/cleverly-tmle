r"""The laws, fits, truth harness and bound readings of ``learned-rule-ovb-limits`` (X11 (n2)).

The study measures the one-sided confidence limits of the omitted-variable bound of a
learned-rule value in every setting X11 part (n2) ships, and of the bound of the value of the
optimal rule (plan ``rows/X11/plan-n2.md`` rev 5, section 5, in the plans repository). Each
scenario reuses a shipped X11 law module without editing it:

====  =========================================  =================================================
cell  law module                                 fit
====  =========================================  =================================================
S1    :mod:`._learned_rule_law` non_exceptional   fold-evaluated, V = 10, estimated logistic ``g``
S2    :mod:`._learned_rule_stacked_law` ``rows``  the stacked report, ``cv_evaluation=False``
S3    :mod:`._learned_rule_split_mean_law`        ``repeats=5``
S4    :mod:`._learned_rule_strata_law`            ``strata=["S"]``, V = 5, its ``unweighted`` law
S5    :mod:`._learned_rule_intermediate_law`      ``intermediate="Z"``, both levels
S6    :mod:`._learned_rule_law` non_exceptional   ``interventions=[Static(0), NaturalCourse()]``
S7    :mod:`._learned_rule_optimal_law`           ``ey_optimal_rule``, known ``g``
S8    :mod:`._learned_rule_arms_law`              three arms
S9    :mod:`._learned_rule_law` non_exceptional   ``ey_optimal_rule``, estimated ``g``
S10   :mod:`._learned_rule_law` non_exceptional   ``ey_optimal_rule``, ``cross_fit=False``
====  =========================================  =================================================

Each law is written as a :class:`GridLaw`: the quadrature points of its covariates with their
probability masses, and at each point the treatment mechanism, the outcome mean and variance,
and the per-arm second-moment density of the setting. Every truth is a finite sum over that
grid, the trapezoid rule of the law module the scenario reuses.

**The target of each end** (plan section 5.1). Each end targets the conservative endpoint at
the fit's realized fold rules, :math:`\theta_n \pm S\sigma_0\bar\nu_n`, where
:math:`\theta_n` is the value (or contrast) of the combined fold regime
:math:`g^\star = \sum_v\omega_v 1\{a = d_v\}`, :math:`\sigma_0^2` the setting's masked residual
variance, and :math:`\bar\nu_n = \sum_v\omega_v\lVert\alpha_v\rVert` the fold-norm mean of the
setting's representer at each fold rule, with the law's own ``g`` (and ``q``) and true stratum
shares. The upper end of the value of the optimal rule targets
:math:`\theta_s + S\sigma_0\nu_{\sup}` with every mechanism known (S7) and
:math:`\theta_s + S\sigma_0\sqrt{M}` with an estimated one (S9, S10), where :math:`\theta_s` is
the value of the true blip-sign rule (:func:`optimal_truth`). The exact endpoints
:math:`\theta_n \pm S\sigma_0\nu_n`, with :math:`\nu_n = \lVert g^\star/g\rVert` the exact norm
at the combined regime, and :math:`\theta_s + S\sigma_0\nu_{\sup}`, are a diagnostic.

**The fold rules.** The harness refits each fold's rule with the law module's own refit (the
package's ``fit_on_rows`` on the fit's training rows) and requires it to equal the fit's stored
fold rule (:func:`~cleverly.interventions.learned.fold_rules`) on every row (rule L4 of the
RM30 studies), then evaluates it on the grid. A mismatch raises
:class:`~tests.studies._learned_rule_law.HarnessMismatch`, which stops the run.

**The self-check** ``scale_ordering`` (plan section 5.2). On every draw the harness asserts
:math:`\nu_n \le \bar\nu_n` for every learned-rule parameter (per stratum with the true share)
and :math:`\nu^2_{\sup} \le M` on the majorant ends, with the floor :data:`ORDER_FLOOR`. Both
hold for any representers, by Minkowski and pointwise, so a violation is an inconsistent truth
computation. It raises :class:`TruthInconsistency` and stops the run; it is not a property.

**The standard error of an end.** Each end's standard error is rebuilt here from the
estimate's curve plus the signed strength times the curve of the end's bias scale, under the
variance rule this module declares for the scenario (:data:`VARIANCE_RULES`, plan section 2.3):
:func:`~cleverly.inference.cluster.cross_validated_variance` of the fold curve for one
fold-evaluated split, the centred row rule for the stacked and in-sample reports, and the
uncentred second moment of the mean curve over five splits. The limit read at that standard
error under the estimate's interval rule must reproduce the reported one-sided limit to
:data:`LIMIT_TOLERANCE`, or the harness stops (:func:`end_reading`).

**The clamp.** A limit that reads a scale other than the point scale (the fold-norm scale, or
the exact or majorant scale of the optimal value's upper side) is clamped by the package at its
point end: the lower limit is at most, and the upper at least, ``psi +/- S * max_bias`` of its
side. The gate reads which limits the clamp moved from the bound
(``SensitivityBounds.limit_clamped``), requires the flag only on a limit that reads a non-point
scale, and reproduces the reported limit as the point end where it is set and as the rebuilt
read where it is not; each :class:`EndReading` carries the flag (``clamped``). Each row's
interval is the shipped rule's: both limits about the end's center at its rebuilt standard
error by :func:`~cleverly.sensitivity._limits.bound_limits`, or for a bounded mean by
:func:`~cleverly.sensitivity._limits.moved_mean_half_width`, the end's own side clamped
(:attr:`EndReading.interval`).

**Refusals.** A bound whose limits refuse on a draw (``SensitivityBounds.limit_refusal``) is an
outcome of the study, not a harness failure. :func:`measured` reads the refusal key from the
bound into :attr:`ParameterReading.refusal` and :attr:`Measured.refused`, computes the truth as
usual, and gives each end the point bound's end as its center, with no standard error or
limit. The property rows of such an end are withheld rows; the verdicts read the reported
limits only, and each gated cell's refusal rate is gated against its declared bound
(:data:`REFUSAL_BOUNDS`). The primary phase, whose schema has no withheld row, raises
:class:`LimitRefused`, which the shared failure accounting records.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd

from cleverly._inference_status import UNREPORTED_INTERVAL_STATUSES
from cleverly.estimators import TMLE
from cleverly.estimators._nuisance import fit_on_rows
from cleverly.exceptions import DataError, InSampleLearnerWarning
from cleverly.inference.cluster import cross_validated_variance, influence_variance
from cleverly.interventions import LearnedRule, NaturalCourse, Static
from cleverly.interventions.learned import fold_rules
from cleverly.sensitivity import omitted_variable as ov
from cleverly.sensitivity._limits import bound_limits, moved_mean_half_width
from tests.studies import _fold_evaluated_strata_law as e1
from tests.studies import _learned_rule_arms_law as arms
from tests.studies import _learned_rule_intermediate_law as intermediate
from tests.studies import _learned_rule_law as base
from tests.studies import _learned_rule_optimal_law as optimal
from tests.studies import _learned_rule_split_mean_law as split_mean
from tests.studies import _learned_rule_stacked_law as stacked
from tests.studies import _learned_rule_strata_law as strata
from tests.studies.evidence.schema import CONSTANT_LEVELS, reported_inference

HarnessMismatch = base.HarnessMismatch

#: The sample size of every cell (plan section 5.1: one n for the record).
N = 2_000

#: The calibration strengths ``(cf_y, cf_d, rho)`` of every gated and reporting row.
CALIBRATION_STRENGTH = (0.3, 0.2, 1.0)
#: The strengths of the necessity pairs (plan section 5.2).
NECESSITY_STRENGTH = (0.5, 0.5, 1.0)
STRENGTHS = (CALIBRATION_STRENGTH, NECESSITY_STRENGTH)

#: The one-sided level the harness reads each reported limit at: the one-sided half of the
#: two-sided 95% interval that every calibration row writes. The package's ``level`` is the
#: one-sided coverage level, so the plan's "0.975 at the default level=0.95" is this level.
LIMIT_LEVEL = 0.975

#: How closely the limit read at the rebuilt standard error must reproduce the reported one,
#: relative to ``max(1, |limit|)``.
LIMIT_TOLERANCE = 1e-10

#: How closely the hand-built fold-norm scale must reproduce the package's, relatively.
SCALE_TOLERANCE = 1e-9

#: The named floor of the ``scale_ordering`` self-check.
ORDER_FLOOR = 1e-12

#: The largest refusal rate each gated cell's limits may show: the 99% Clopper-Pearson upper
#: bound of a gated positive's property refusal rate must lie below it. S5's level ``z = 0``
#: refuses as ``fold_norm_precision`` on about 5% of fits at n = 2,000 (16 of 300 probe draws
#: on the frozen limits code, and ``z = 1`` on 2), because its density ``g q`` falls to 0.045
#: and the smallest fold t-ratio sits between 2 and 4 on two thirds of fits; every other gated
#: cell refused none. A 400-draw pilot cannot certify a rate below about 0.006 at 90%, so the
#: bound off S5 is 0.015, which a pilot with no refusal clears by construction; S5's is 0.12,
#: which its measured rate clears with room (:data:`REFUSAL_PROBE`).
REFUSAL_BOUNDS = {
    "S1": 0.015,
    "S2": 0.015,
    "S3": 0.015,
    "S4": 0.015,
    "S5": 0.12,
    "S6": 0.015,
    "S7": 0.015,
}

#: The refusals of the design probe on the frozen limits code, per S5 level: ``(refused,
#: draws)`` on 300 draws from seeds outside every declared stream (``777_004_000`` onwards).
#: The pilot's refusal check pools them with the pilot's own count.
REFUSAL_PROBE = {"S5": {"z0": (16, 300), "z1": (2, 300)}}

#: The standard-error factor of the ``inflated_se_control`` arm, whose interval is the
#: shipped rule's at the inflated standard error, or for a bounded mean its two distances
#: multiplied by the factor (:attr:`EndReading.inflated`).
INFLATED_SE_FACTOR = 1.5

#: The two ends of each bound, with their sign.
ENDS = {"lower": -1.0, "upper": 1.0}

#: The RM30 law of the scenarios that read :mod:`._learned_rule_law`.
RM30_LAW = "non_exceptional"

#: The diagnostic laws of the fold-norm gap (plan section 5.4), each fitted as S1.
GAP_LAWS = ("weak_blip", "exceptional")

#: The strata law of S4: the bounded outcome of ``learned-rule-strata``'s ``unweighted`` setting.
STRATA_SETTING = "unweighted"

#: Scenario names, gated first.
GATED = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
REPORTING = ("S8", "S9", "S10")
SCENARIOS = (*GATED, *REPORTING)

#: The variance rule of each scenario's estimate (plan section 2.3), declared here rather than
#: read off the fit, so the end's standard error is an independent rebuild.
VARIANCE_RULES = {
    "S1": "fold_evaluated",
    "S2": "stacked",
    "S3": "split_mean",
    "S4": "fold_evaluated",
    "S5": "fold_evaluated",
    "S6": "fold_evaluated",
    "S7": "fold_evaluated",
    "S8": "fold_evaluated",
    "S9": "fold_evaluated",
    "S10": "in_sample",
}


class LimitRefused(DataError):
    """A bound's confidence limits refused on one primary draw.

    A subclass of :class:`~cleverly.exceptions.DataError`, so the shared failure accounting
    (:func:`cleverly.validation._failures.recordable`) records it as a lost replicate of the
    cells its draw writes, with its refusal keys in the message, instead of stopping the run.
    The record's rate is read against the record's declared failure bound. The property phase
    reads a refusal as a withheld row instead (:attr:`ParameterReading.refusal`).
    """

    def __init__(self, scenario: str, refused: Mapping[str, str]) -> None:
        keys = ", ".join(f"{label}: {key}" for label, key in sorted(refused.items()))
        super().__init__(f"limit refusal in {scenario} ({keys})")
        self.scenario = scenario
        self.refused = dict(refused)

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.scenario, self.refused))


class TruthInconsistency(RuntimeError):
    """The ``scale_ordering`` self-check failed: the truth computation is inconsistent."""


# --------------------------------------------------------------------------- the grids


@dataclass(frozen=True)
class GridLaw:
    r"""One law as a finite grid of covariate points.

    Parameters
    ----------
    mass : ndarray
        ``(P,)`` probability mass of each point (the trapezoid rule times the covariate law).
    covariates : ndarray
        ``(P, p)`` covariates in the fit's layout, at which a fold rule is evaluated.
    g : ndarray
        ``(P, K)`` treatment probabilities ``g0(a | w)``.
    q : ndarray
        ``(P, K)`` outcome means: ``Qbar0(a, w)``, or ``Qbar0(a, z, w)`` at a level.
    variance : ndarray
        ``(P, K)`` conditional outcome variances at the same arguments.
    density : ndarray
        ``(P, K)`` the per-arm second-moment density of the setting: ``g0(a | w)``, or
        ``g0(a | w) q0(z | a, w)`` at level ``z``. A regime's representer norm is
        :math:`E\sum_a \pi(a)^2 / \text{density}(a)`.
    residual_weight : ndarray
        ``(P, K)`` the mask of the residual variance given ``(A, W)``: ``q0(z | a, w)`` at a
        level, 1 otherwise.
    stratum : ndarray or None
        ``(P,)`` stratum codes, or ``None``.
    """

    mass: np.ndarray
    covariates: np.ndarray
    g: np.ndarray
    q: np.ndarray
    variance: np.ndarray
    density: np.ndarray
    residual_weight: np.ndarray
    stratum: np.ndarray | None = None

    @property
    def arms(self) -> int:
        """``K``."""
        return int(self.g.shape[1])

    def rows(self, stratum: int | None) -> np.ndarray:
        """The mass of each point inside ``stratum`` (every point for ``None``)."""
        if stratum is None:
            return self.mass
        assert self.stratum is not None
        return self.mass * (self.stratum == stratum)

    def share(self, stratum: int | None) -> float:
        """``P(S = s)``, or 1."""
        return float(np.sum(self.rows(stratum)))

    def value(self, regime: np.ndarray, stratum: int | None = None) -> float:
        r""":math:`E[\sum_a \pi(a \mid W)\bar Q_0(a, W) \mid S = s]`."""
        mass = self.rows(stratum)
        return float(np.sum(mass * np.sum(regime * self.q, axis=1)) / self.share(stratum))

    def mean_outcome(self) -> float:
        """``E[Y]``, the natural course's value."""
        return float(np.sum(self.mass * np.sum(self.g * self.q, axis=1)))

    def moment(
        self,
        regime: np.ndarray,
        *,
        comparator: np.ndarray | None = None,
        natural: bool = False,
        stratum: int | None = None,
    ) -> float:
        r"""The setting's :math:`\nu^2` of the regime ``regime`` (``(P, K)``).

        :math:`E\sum_a (\pi(a) - K(a))^2/\text{density}(a)` against a known comparator,
        :math:`E\sum_a \pi(a)^2/\text{density}(a) - 1` against the natural course, and in a
        stratum the restricted mean over the true share squared.
        """
        shifted = regime if comparator is None else regime - comparator
        inside = np.sum(shifted**2 / self.density, axis=1)
        mass = self.rows(stratum)
        out = float(np.sum(mass * inside)) / self.share(stratum) ** 2
        return out - 1.0 if natural else out

    def sigma2(self, stratum: int | None = None) -> float:
        r"""The masked residual variance :math:`E[R (Y - \bar Q_0)^2]`, over every row."""
        inside = np.sum(self.g * self.residual_weight * self.variance, axis=1)
        return float(np.sum(self.rows(stratum) * inside))

    def sup_moment(self) -> float:
        r""":math:`\nu^2_{\sup} = E[\max_a 1/\text{density}(a)]` of the value."""
        return float(np.sum(self.mass * np.max(1.0 / self.density, axis=1)))

    def majorant(self) -> float:
        r"""The majorant :math:`M = E\sum_a 1/\text{density}(a) - (K - 1)` of the value."""
        return float(np.sum(self.mass * np.sum(1.0 / self.density, axis=1))) - (self.arms - 1)

    def onehot(self, codes: np.ndarray) -> np.ndarray:
        """The deterministic regime of arm codes ``codes`` (``(P,)``) as ``(P, K)``."""
        codes = np.asarray(codes, dtype=int)
        out = np.zeros((codes.size, self.arms))
        out[np.arange(codes.size), codes] = 1.0
        return out


def _trapezoid(points: np.ndarray) -> np.ndarray:
    weights = np.full(points.size, points[1] - points[0])
    weights[[0, -1]] /= 2.0
    return weights


def _binary(treated: np.ndarray) -> np.ndarray:
    return np.column_stack([1.0 - treated, treated])


@cache
def rm30_grid(law: str = RM30_LAW) -> GridLaw:
    """The RM30 law ``law`` on :data:`tests.studies._learned_rule_law.GRID` for each ``W2``."""
    blocks = []
    for w2 in base.W2_LEVELS:
        w1 = base.GRID
        g = _binary(base.g0(w1, w2))
        q = np.column_stack([base.qbar0(a, w1, w2, law) for a in (0.0, 1.0)])
        blocks.append((_trapezoid(w1) * 0.25, np.column_stack([w1, np.full_like(w1, w2)]), g, q))
    return _stack(blocks)


def _stack(blocks: Sequence[tuple[Any, ...]], **extra: Any) -> GridLaw:
    mass, covariates, g, q = (np.concatenate(parts) for parts in zip(*blocks, strict=True))
    variance = q * (1.0 - q)
    return GridLaw(
        mass=mass,
        covariates=covariates,
        g=g,
        q=q,
        variance=extra.pop("variance", variance),
        density=extra.pop("density", g),
        residual_weight=extra.pop("residual_weight", np.ones_like(g)),
        **extra,
    )


@cache
def strata_grid() -> GridLaw:
    """S4's law: each stratum's interval of ``W1`` on its own grid, ``S`` its code.

    The points and masses are those of ``learned-rule-strata``'s ``rule_moments``; the
    outcome is the bounded ``Beta(12 m, 12 (1 - m))`` law, whose variance is
    ``m (1 - m) / (1 + phi)``.
    """
    spec = strata.LAWS[STRATA_SETTING]
    if spec.outcome == "binary" or spec.weighted:
        raise RuntimeError(f"S4 reads an unweighted bounded law, not {spec}")
    blocks, codes = [], []
    for code in strata.STRATA:
        points = strata.grid(code)
        for w2 in base.W2_LEVELS:
            g = _binary(base.g0(points, w2))
            q = np.column_stack(
                [e1.qbar0(a, points, w2, spec.slope, spec.intercept) for a in (0.0, 1.0)]
            )
            blocks.append((_trapezoid(points) * 0.25, strata.grid_design(code, w2), g, q))
            codes.append(np.full(points.size, code))
    q = np.concatenate([block[3] for block in blocks])
    return _stack(
        blocks, variance=q * (1.0 - q) / (1.0 + e1.PHI), stratum=np.concatenate(codes).astype(int)
    )


@cache
def level_grid(z: float) -> GridLaw:
    """S5's law at level ``z``: ``Qbar0(a, z, W)``, and the density ``g0(a | W) q0(z | a, W)``."""
    blocks, densities = [], []
    for w2 in base.W2_LEVELS:
        w1 = base.GRID
        g = _binary(intermediate.g0(w1, w2))
        q = np.column_stack([intermediate.qbar0(a, z, w1, w2) for a in (0.0, 1.0)])
        densities.append(np.column_stack([intermediate.q0(z, a, w1) for a in (0.0, 1.0)]))
        blocks.append((_trapezoid(w1) * 0.25, np.column_stack([w1, np.full_like(w1, w2)]), g, q))
    level = np.concatenate(densities)
    g = np.concatenate([block[2] for block in blocks])
    return _stack(blocks, density=g * level, residual_weight=level)


@cache
def arms_grid() -> GridLaw:
    """S8's three-arm law on the RM30 grid."""
    blocks = []
    for w2 in base.W2_LEVELS:
        w1 = arms.GRID
        g = arms.g0(w1, w2).T
        q = np.column_stack([arms.qbar0(arm, w1, w2) for arm in arms.ARMS])
        blocks.append((_trapezoid(w1) * 0.25, np.column_stack([w1, np.full_like(w1, w2)]), g, q))
    return _stack(blocks)


# ------------------------------------------------------------------------ the parameters


@dataclass(frozen=True)
class Parameter:
    """One bounded parameter of a scenario.

    Parameters
    ----------
    label : str
        The row label, unique within the scenario.
    name : str
        The package's parameter name.
    level : float or None
        The intermediate level whose result reports it (S5), or ``None``.
    stratum : int or None
        Its stratum code, or ``None``.
    comparator : str or None
        ``"static0"`` for the contrast with ``Static(0)``, ``"natural"`` for the contrast with
        the natural course, ``None`` for a value.
    optimal : str or None
        For the value of the optimal rule, the upper scale its limit reads: ``"exact_known"`` or
        ``"majorant"``. ``None`` otherwise.
    """

    label: str
    name: str
    level: float | None = None
    stratum: int | None = None
    comparator: str | None = None
    optimal: str | None = None


_VALUE = base.ESTIMAND
_OPTIMAL = optimal.ESTIMAND

#: Every scenario's bounded parameters, in row order.
PARAMETERS: dict[str, tuple[Parameter, ...]] = {
    "S1": (Parameter("value", _VALUE),),
    "S2": (Parameter("value", _VALUE),),
    "S3": (Parameter("value", _VALUE),),
    "S4": (
        *(Parameter(f"s{code}", f"{_VALUE}[S={code}]", stratum=code) for code in strata.STRATA),
        Parameter("all", _VALUE),
    ),
    "S5": tuple(Parameter(f"z{int(z)}", _VALUE, level=z) for z in intermediate.LEVELS),
    "S6": (
        Parameter("value", _VALUE),
        Parameter("static0", "ate_learned_rule[learned rule vs always 0]", comparator="static0"),
        Parameter(
            "natural", "ate_learned_rule[learned rule vs natural course]", comparator="natural"
        ),
    ),
    "S7": (Parameter("optimal", _OPTIMAL, optimal="exact_known"),),
    "S8": (Parameter("value", _VALUE),),
    "S9": (Parameter("optimal", _OPTIMAL, optimal="majorant"),),
    "S10": (Parameter("optimal", _OPTIMAL, optimal="majorant"),),
}

#: The bound features each scenario's parameters must read, a guard that the study measures
#: the declared configuration: the registering change adds one ``ovb_limit`` row per gated
#: scenario keyed on these.
FEATURES: dict[str, dict[str, tuple[str, ...]]] = {
    "S1": {"value": ("learned_rule",)},
    "S2": {"value": ("learned_rule", "stacked_report")},
    "S3": {"value": ("learned_rule", "split_mean")},
    "S4": {
        **{f"s{code}": ("learned_rule", "stratum", "fold_evaluated_strata") for code in (0, 1, 2)},
        "all": ("learned_rule", "fold_evaluated_strata"),
    },
    "S5": {"z0": ("intermediate", "learned_rule"), "z1": ("intermediate", "learned_rule")},
    "S6": {
        "value": ("learned_rule",),
        "static0": ("learned_rule", "rule_contrast"),
        "natural": ("learned_rule", "rule_contrast"),
    },
    "S7": {"optimal": ("learned_rule", "optimal_rule")},
    "S8": {"value": ("learned_rule",)},
    "S9": {"optimal": ("learned_rule", "optimal_rule")},
    "S10": {"optimal": ("learned_rule", "optimal_rule")},
}

#: The ``limit_scale`` each parameter's limits must read.
LIMIT_SCALES = {"exact_known": "fold_norm_mean+exact_known", "majorant": "fold_norm_mean+majorant"}


def limit_scale(scenario: str, parameter: Parameter) -> str:
    """The limit scale the package must report for ``parameter`` of ``scenario``."""
    if parameter.optimal is None:
        return "fold_norm_mean"
    if scenario == "S10":
        # One rule learned on every row: the lower side reads the point scale (C5a).
        return "majorant"
    return LIMIT_SCALES[parameter.optimal]


def row_labels(scenario: str) -> tuple[str, ...]:
    """Each row of ``scenario``: ``<parameter>_<end>``."""
    return tuple(f"{p.label}_{end}" for p in PARAMETERS[scenario] for end in ENDS)


# --------------------------------------------------------------------------- the draws


def draw(scenario: str, n: int, seed: int) -> pd.DataFrame:
    """One sample of ``scenario`` (or of a :data:`GAP_LAWS` law, fitted as S1)."""
    if scenario in GAP_LAWS:
        return base.draw(scenario, n, seed)
    if scenario in ("S1", "S2", "S3", "S6", "S7", "S9", "S10"):
        return base.draw(RM30_LAW, n, seed)
    if scenario == "S4":
        return strata.draw(STRATA_SETTING, n, seed)
    if scenario == "S5":
        return intermediate.draw(n, seed)
    if scenario == "S8":
        return arms.draw(n, seed)
    raise KeyError(f"no scenario {scenario!r}")


def learner(scenario: str) -> Any:
    """The declared outcome learner of ``scenario``, each the law module's own."""
    if scenario == "S4":
        return strata.learner_of(STRATA_SETTING)
    if scenario == "S5":
        return intermediate.declared_learner()
    if scenario == "S8":
        return arms.outcome_learner()
    return base.outcome_learner()


def _rm30_estimator(fold_seed: int, **settings: Any) -> TMLE:
    return TMLE(
        learned_rule=LearnedRule(),
        n_folds=base.N_FOLDS,
        targeting_scheme="pooled",
        g_bounds="auto",
        outcome_learner=base.outcome_learner(),
        treatment_learner=base.treatment_learner(),
        random_state=fold_seed,
        **{"cv_evaluation": True, **settings},
    )


def fit(scenario: str, frame: pd.DataFrame, fold_seed: int) -> Any:
    """The declared fit of ``scenario``: a single result, or S5's result set by level."""
    covariates = list(base.COVARIATES)
    if scenario in ("S1", *GAP_LAWS):
        return base.fit(frame, base.outcome_learner(), fold_seed)
    if scenario == "S2":
        return stacked.fit(frame, "rows", base.outcome_learner(), fold_seed)
    if scenario == "S3":
        return split_mean.fit(frame, base.outcome_learner(), fold_seed)
    if scenario == "S4":
        return strata.fit(frame, STRATA_SETTING, fold_seed)
    if scenario == "S5":
        return intermediate.fit(frame, intermediate.declared_learner(), fold_seed)
    if scenario == "S6":
        estimator = _rm30_estimator(fold_seed, interventions=[Static(0), NaturalCourse()])
        return estimator.fit(frame, outcome="Y", treatment="A", covariates=covariates).single()
    if scenario in ("S7", "S9"):
        return optimal.fit(frame, base.outcome_learner(), fold_seed, known_g=scenario == "S7")
    if scenario == "S8":
        return arms.fit(frame, arms.outcome_learner(), fold_seed)
    if scenario == "S10":
        estimator = _rm30_estimator(
            fold_seed, estimands=["ey_optimal_rule"], cross_fit=False, cv_evaluation=False
        )
        with warnings.catch_warnings():
            # The declared learner is the law's fixed-dimension logistic pipeline, which meets
            # C5a, but a pipeline declares no learner family, so every fit warns.
            warnings.simplefilter("ignore", InSampleLearnerWarning)
            return estimator.fit(frame, outcome="Y", treatment="A", covariates=covariates).single()
    raise KeyError(f"no scenario {scenario!r}")


def result_of(fitted: Any, scenario: str, parameter: Parameter) -> Any:
    """The result that reports ``parameter``: the level's result in S5, the fit otherwise."""
    return fitted[parameter.level] if scenario == "S5" else fitted


# ------------------------------------------------------------------------- the fold rules


@dataclass(frozen=True)
class SplitRules:
    """The fold rules of one split on a grid, and the report's fold weights.

    Parameters
    ----------
    codes : ndarray
        ``(P, V)`` each fold rule's arm code at each grid point.
    omega : ndarray
        ``(V,)`` the report's fold weights.
    """

    codes: np.ndarray
    omega: np.ndarray


def _check_stored(refit: np.ndarray, stored: np.ndarray | None, fold: int, where: str) -> None:
    if stored is None:
        raise HarnessMismatch(f"{where}: the fit stores no fold rules")
    disagree = int(np.sum(np.asarray(refit, dtype=float) != np.asarray(stored[:, fold], float)))
    if disagree:
        raise HarnessMismatch(
            f"{where}, fold {fold}: the refit rule differs from the stored fold rule on "
            f"{disagree} of {stored.shape[0]} rows (rule L4)"
        )


def _omega(result: Any, split: int, nuisance: Any) -> np.ndarray:
    """The record's fold weights, checked against ``1/V`` or the fold shares ``n_v / n``."""
    record = result.extra["learned_rule"].splits[split]
    tests = [np.asarray(test) for _, test in nuisance.folds]
    if record.scheme == "stacked":
        expected = np.array([test.size for test in tests], dtype=float) / result.data.n
    else:
        expected = np.full(len(tests), 1.0 / len(tests))
    if not np.allclose(record.fold_weights, expected, rtol=0.0, atol=1e-12):
        raise HarnessMismatch(f"the {record.scheme} fold weights are {record.fold_weights}")
    return expected


def _rm30_rules(result: Any, grid: GridLaw, where: str) -> SplitRules:
    covariates = np.asarray(result.data.covariates, dtype=float)
    stored = fold_rules(result.nuisance)
    codes = []
    for fold in range(len(list(result.nuisance.folds))):
        rule = base.fold_rule(result, base.outcome_learner(), fold)
        _check_stored(rule(covariates), stored, fold, where)
        codes.append(np.asarray(rule(grid.covariates), dtype=int))
    return SplitRules(np.column_stack(codes), _omega(result, 0, result.nuisance))


def split_rules(scenario: str, fitted: Any, level: float | None = None) -> list[SplitRules]:
    """Every split's fold rules of ``fitted`` on its scenario's grid, each checked (rule L4)."""
    if scenario in ("S1", "S2", "S6", "S7", "S9", "S10", *GAP_LAWS):
        law = RM30_LAW if scenario not in GAP_LAWS else scenario
        return [_rm30_rules(fitted, rm30_grid(law), scenario)]
    if scenario == "S3":
        out = []
        for r, repeat in enumerate(fitted.repeats):
            view = split_mean.split_view(fitted, r)
            covariates = np.asarray(fitted.data.covariates, dtype=float)
            stored = fold_rules(repeat.nuisance)
            codes = []
            for fold in range(len(list(repeat.nuisance.folds))):
                rule = base.fold_rule(view, base.outcome_learner(), fold)
                _check_stored(rule(covariates), stored, fold, f"S3 split {r}")
                codes.append(np.asarray(rule(rm30_grid().covariates), dtype=int))
            out.append(SplitRules(np.column_stack(codes), _omega(fitted, r, repeat.nuisance)))
        if len(out) != split_mean.SPLITS:
            raise HarnessMismatch(f"S3 holds {len(out)} splits, not {split_mean.SPLITS}")
        return out
    if scenario == "S4":
        covariates = np.asarray(fitted.data.covariates, dtype=float)
        stored = fold_rules(fitted.nuisance)
        codes = []
        for fold in range(len(list(fitted.nuisance.folds))):
            rule = strata.fold_rule(fitted, learner("S4"), fold)
            _check_stored(rule(covariates), stored, fold, "S4")
            codes.append(np.asarray(rule(strata_grid().covariates), dtype=int))
        return [SplitRules(np.column_stack(codes), _omega(fitted, 0, fitted.nuisance))]
    if scenario == "S5":
        assert level is not None
        result = fitted[level]
        data = result.data
        design = np.asarray(data.treatment_design(include_intermediate=True), dtype=float)
        covariates = np.asarray(data.covariates, dtype=float)
        stored = fold_rules(result.nuisance)
        codes = []
        for fold, (train, _) in enumerate(result.nuisance.folds):
            model = fit_on_rows(
                learner("S5"),
                design,
                np.asarray(data.outcome, dtype=float),
                np.asarray(data.weights, dtype=float),
                np.asarray(train),
                "classification",
                None,
            )
            refit = intermediate.level_blip(model, level, covariates) > 0.0
            _check_stored(refit, stored, fold, f"S5 z = {level}")
            grid = level_grid(level).covariates
            codes.append((intermediate.level_blip(model, level, grid) > 0.0).astype(int))
        return [SplitRules(np.column_stack(codes), _omega(result, 0, result.nuisance))]
    if scenario == "S8":
        data = fitted.data
        design = np.asarray(data.treatment_design(), dtype=float)
        covariates = np.asarray(data.covariates, dtype=float)
        stored = fold_rules(fitted.nuisance)
        codes = []
        for fold, (train, _) in enumerate(fitted.nuisance.folds):
            model = fit_on_rows(
                learner("S8"),
                design,
                np.asarray(data.outcome, dtype=float),
                np.asarray(data.weights, dtype=float),
                np.asarray(train),
                "classification",
                None,
            )
            _check_stored(arms.argmax_rule(model, covariates), stored, fold, "S8")
            codes.append(arms.argmax_rule(model, arms_grid().covariates).astype(int))
        return [SplitRules(np.column_stack(codes), _omega(fitted, 0, fitted.nuisance))]
    raise KeyError(f"no scenario {scenario!r}")


def grid_of(scenario: str, parameter: Parameter) -> GridLaw:
    """The grid law that ``parameter`` of ``scenario`` is integrated on."""
    if scenario in GAP_LAWS:
        return rm30_grid(scenario)
    if scenario == "S4":
        return strata_grid()
    if scenario == "S5":
        assert parameter.level is not None
        return level_grid(parameter.level)
    if scenario == "S8":
        return arms_grid()
    return rm30_grid()


# ---------------------------------------------------------------------------- the truth


@dataclass(frozen=True)
class ParameterTruth:
    r"""The per-draw truth of one bounded parameter.

    Parameters
    ----------
    value : float
        :math:`\theta_n`, the parameter at the combined fold regime.
    sigma : float
        :math:`\sigma_0`, the square root of the masked residual variance.
    nu_bar : float
        :math:`\bar\nu_n`, the fold-norm mean of the setting's representer.
    nu : float
        :math:`\nu_n`, the norm at the combined regime.
    optimal_value : float or None
        :math:`\theta_s`, the value of the true blip-sign rule, for the value of the optimal
        rule; ``None`` otherwise.
    nu_sup : float or None
        :math:`\nu_{\sup}`, likewise.
    upper_nu : float or None
        The scale the upper limit targets: :math:`\nu_{\sup}` (``exact_known``) or
        :math:`\sqrt{M}` (``majorant``); ``None`` for a parameter without an optimal side.
    """

    value: float
    sigma: float
    nu_bar: float
    nu: float
    optimal_value: float | None = None
    nu_sup: float | None = None
    upper_nu: float | None = None

    def target(self, end: str, strength: float) -> float:
        """The conservative endpoint the end's limit targets."""
        if end == "upper" and self.upper_nu is not None:
            assert self.optimal_value is not None
            return self.optimal_value + strength * self.sigma * self.upper_nu
        return self.value + ENDS[end] * strength * self.sigma * self.nu_bar

    def exact(self, end: str, strength: float) -> float:
        """The exact endpoint: the realized-rule norm, or the exact sup scale."""
        if end == "upper" and self.nu_sup is not None:
            assert self.optimal_value is not None
            return self.optimal_value + strength * self.sigma * self.nu_sup
        return self.value + ENDS[end] * strength * self.sigma * self.nu

    @property
    def gap(self) -> float:
        r""":math:`\bar\nu_n / \nu_n - 1`, the fold-norm gap."""
        return self.nu_bar / self.nu - 1.0


def combined_regime(grid: GridLaw, splits: Sequence[SplitRules]) -> np.ndarray:
    r""":math:`\bar g^\star = R^{-1}\sum_r\sum_v\omega_{rv}1\{a = d_{rv}\}` on the grid."""
    total = np.zeros((grid.mass.size, grid.arms))
    for split in splits:
        for fold, weight in enumerate(split.omega):
            total += weight * grid.onehot(split.codes[:, fold])
    return total / len(splits)


@dataclass(frozen=True)
class OptimalTruth:
    r"""The fixed optimal-value quantities of a grid law (plan section 5, ``optimal_truth``).

    Parameters
    ----------
    value : float
        :math:`\theta_s`, the value of the true blip-sign rule.
    sigma2 : float
        :math:`\sigma_0^2`.
    nu2_sup : float
        :math:`\nu^2_{\sup} = E[\max_a 1/g_0(a \mid W)]`.
    majorant : float
        :math:`M`.
    """

    value: float
    sigma2: float
    nu2_sup: float
    majorant: float


def optimal_truth(law: str = RM30_LAW) -> OptimalTruth:
    """:class:`OptimalTruth` of the RM30 law ``law``: S7, S9 and S10 share it."""
    grid = rm30_grid(law)
    best = np.argmax(grid.q, axis=1)
    return OptimalTruth(
        value=grid.value(grid.onehot(best)),
        sigma2=grid.sigma2(),
        nu2_sup=grid.sup_moment(),
        majorant=grid.majorant(),
    )


def parameter_truth(
    scenario: str, parameter: Parameter, splits: Sequence[SplitRules]
) -> ParameterTruth:
    """The truth of ``parameter`` at the fold rules ``splits``, with the self-check.

    Raises
    ------
    TruthInconsistency
        When :math:`\\nu_n > \\bar\\nu_n` or :math:`\\nu^2_{\\sup} > M` beyond
        :data:`ORDER_FLOOR` (``scale_ordering``).
    """
    grid = grid_of(scenario, parameter)
    pi = combined_regime(grid, splits)
    comparator = None
    natural = parameter.comparator == "natural"
    if parameter.comparator == "static0":
        comparator = grid.onehot(np.zeros(grid.mass.size, dtype=int))
    stratum = parameter.stratum
    value = grid.value(pi, stratum)
    if comparator is not None:
        value -= grid.value(comparator, stratum)
    if natural:
        value -= grid.mean_outcome()

    def norm2(regime: np.ndarray) -> float:
        return grid.moment(regime, comparator=comparator, natural=natural, stratum=stratum)

    nu_bar = 0.0
    for split in splits:
        for fold, weight in enumerate(split.omega):
            nu_bar += weight * np.sqrt(norm2(grid.onehot(split.codes[:, fold])))
    nu_bar /= len(splits)
    nu = float(np.sqrt(norm2(pi)))
    if nu > nu_bar * (1.0 + ORDER_FLOOR) + ORDER_FLOOR:
        raise TruthInconsistency(
            f"{scenario} {parameter.label}: nu_n = {nu!r} exceeds nu_bar_n = {nu_bar!r}"
        )
    truth = ParameterTruth(
        value=value, sigma=float(np.sqrt(grid.sigma2(stratum))), nu_bar=nu_bar, nu=nu
    )
    if parameter.optimal is None:
        return truth
    fixed = optimal_truth(RM30_LAW)
    if fixed.nu2_sup > fixed.majorant * (1.0 + ORDER_FLOOR) + ORDER_FLOOR:
        raise TruthInconsistency(f"nu2_sup = {fixed.nu2_sup!r} exceeds M = {fixed.majorant!r}")
    nu_sup = float(np.sqrt(fixed.nu2_sup))
    upper = nu_sup if parameter.optimal == "exact_known" else float(np.sqrt(fixed.majorant))
    return ParameterTruth(
        value=value,
        sigma=truth.sigma,
        nu_bar=nu_bar,
        nu=nu,
        optimal_value=fixed.value,
        nu_sup=nu_sup,
        upper_nu=upper,
    )


# --------------------------------------------------------------------- the bound readings


@dataclass(frozen=True)
class EndReading:
    """One end of one bound at one strength.

    Parameters
    ----------
    center : float
        The estimate plus the signed strength times the end's bias scale: what the one-sided
        limit is centred on.
    std_error : float
        The end's standard error under the scenario's variance rule.
    limit : float
        The reported one-sided limit at :data:`LIMIT_LEVEL`, clamped where the package
        clamps it.
    interval : tuple of float
        The row's two-sided interval: both one-sided limits about ``center`` at ``std_error``
        under the estimate's interval rule, the end's own side clamped. Its own side is
        ``limit``.
    inflated : tuple of float
        The same at :data:`INFLATED_SE_FACTOR` times ``std_error``, or for a bounded mean at
        that multiple of both distances, the end's own side clamped.
    clamped : bool
        Whether the clamp at the point end moved the reported limit.
    """

    center: float
    std_error: float
    limit: float
    interval: tuple[float, float] = (float("nan"), float("nan"))
    inflated: tuple[float, float] = (float("nan"), float("nan"))
    clamped: bool = False


def strength_of(cf_y: float, cf_d: float, rho: float) -> float:
    """``|rho| sqrt(cf_y cf_d / (1 - cf_d))``."""
    return float(abs(rho) * np.sqrt(cf_y * cf_d / (1.0 - cf_d)))


def end_variance(scenario: str, result: Any, curve: np.ndarray) -> float:
    """The variance of an end's curve under the scenario's declared rule (plan section 2.3).

    ``curve`` is on the scale of the estimate's stored curve. One fold-evaluated split stores
    ``(n / (V n_v)) D_i`` and reads :func:`cross_validated_variance` of the fold curve ``D``;
    the split mean reads ``n^-2 sum_i curve_i^2``; the stacked and in-sample reports read the
    centred row rule.
    """
    rule = VARIANCE_RULES["S1" if scenario in GAP_LAWS else scenario]
    curve = np.asarray(curve, dtype=float)
    n = curve.size
    if rule == "fold_evaluated":
        tests = [np.asarray(test) for _, test in result.nuisance.folds]
        fold_curve = np.empty(n)
        for test in tests:
            fold_curve[test] = curve[test] * len(tests) * test.size / n
        return float(cross_validated_variance(fold_curve, tests, result.data.cluster))
    if rule == "split_mean":
        return float(np.sum(curve**2) / n**2)
    return float(influence_variance(curve, result.data.cluster))


def _end_scales(elements: Any, side: float) -> tuple[float, Any, float, bool]:
    """The end's limit scale and curve, its point scale, and whether the two differ.

    The package's ``_limit_scale`` and ``_reads_limit_scale``: the optimal value's side
    ``sup_side`` reads its exact or majorant scale against the point scale ``max_bias_upper``,
    a cross-fitted learned-rule limit its fold-norm scale against ``max_bias``, and every other
    limit the point scale.
    """
    if elements.max_bias_upper is not None and side * elements.sup_side > 0.0:
        point = float(elements.max_bias_upper)
        if elements.max_bias_upper_limit is None:
            return point, None, point, False
        return (
            float(elements.max_bias_upper_limit),
            elements.psi_max_bias_upper_limit,
            point,
            True,
        )
    point = float(elements.max_bias)
    if elements.limit_scale is not None and elements.max_bias_limit is not None:
        return float(elements.max_bias_limit), elements.psi_max_bias_limit, point, True
    return point, elements.psi_max_bias, point, False


def clamp(side: float, read: float, point_end: float, reads_limit_scale: bool) -> float:
    """The package's clamp: a limit on a non-point scale reaches at least its point end."""
    if reads_limit_scale and side * (point_end - read) > 0.0:
        return point_end
    return read


def clamp_flag(bounds: Any, side: float) -> bool:
    """Whether the bound reports that the clamp moved its limit on ``side``."""
    lower, upper = getattr(bounds, "limit_clamped", (False, False))
    return bool(lower if side < 0 else upper)


def end_reading(
    scenario: str,
    result: Any,
    parameter: Parameter,
    elements: Any,
    bounds: Any,
    end: str,
) -> EndReading:
    """The center, standard error, interval and reported limit of one end, with the gate.

    The bound's clamp flag of the end (:func:`clamp_flag`) says whether the reported limit is
    its point end. The gate requires the flag only where the end reads a non-point scale and
    the point end lies beyond the rebuilt read, and requires the reported limit to equal the
    point end where it is set and the limit read at the rebuilt standard error where it is not.
    The optimal value's allowance for the regret of its learned rules moves the finished limit
    outward (X331), so both comparisons add it after the clamp.

    Raises
    ------
    HarnessMismatch
        When the flag or the reported limit disagrees with the rebuilt reading.
    """
    side = ENDS[end]
    estimate = result[parameter.name]
    allowance = 0.0
    if estimate.regret is not None:
        allowance = side * (estimate.regret.below if side < 0 else estimate.regret.above)
        estimate = replace(estimate, regret=None)
    scale, bias_curve, point_scale, reads_limit_scale = _end_scales(elements, side)
    if bias_curve is None:
        raise HarnessMismatch(f"{scenario} {parameter.label}: the {end} end has no curve")
    signed = side * bounds.confounding_strength
    center = float(estimate.psi) + signed * scale
    point_end = float(estimate.psi) + signed * point_scale
    curve = np.asarray(estimate.influence_curve, dtype=float) + signed * np.asarray(bias_curve)
    # The covariance between folds of the rule (X332) belongs to the estimate, not to the bias.
    added = 0.0 if estimate.folds is None else float(estimate.folds.added)
    std_error = float(np.sqrt(end_variance(scenario, result, curve) + added))

    if not np.isfinite([center, std_error]).all():
        raise RuntimeError("non-finite bound end or standard error (rule L4)")
    if estimate.inference in CONSTANT_LEVELS:
        return EndReading(center=center, std_error=std_error, limit=np.nan)

    def half_widths(factor: float) -> tuple[float, float]:
        """The distances from the end to its two limits, at ``factor`` times its error."""
        if estimate.interval_scale == "range_logit" and (
            estimate.inference not in UNREPORTED_INTERVAL_STATUSES
        ):
            own = np.asarray(estimate.influence_curve, dtype=float)
            errors = {
                "std_error": float(np.sqrt(end_variance(scenario, result, own) + added)),
                "bias_std_error": float(
                    np.sqrt(end_variance(scenario, result, signed * np.asarray(bias_curve)))
                ),
                "end_std_error": std_error,
            }
            below, above = (
                moved_mean_half_width(
                    estimate,
                    level=bounds.level,
                    bias=bounds.confounding_strength * scale,
                    end=side,
                    side=way,
                    **errors,
                )
                for way in (-1.0, 1.0)
            )
            return factor * below, factor * above
        read = bound_limits(
            estimate,
            level=bounds.level,
            sided="one",
            psi=center,
            std_error=factor * std_error,
            influence_curve=curve,
            margin=0.0,
        )
        return float(read.lower_half_width), float(read.upper_half_width)

    def interval(factor: float) -> tuple[float, float, float]:
        below, above = half_widths(factor)
        own = center - below if side < 0 else center + above
        moved = clamp(side, own, point_end, reads_limit_scale)
        if side < 0:
            return moved + allowance, center + above, own
        return center - below, moved + allowance, own

    lower, upper, unclamped = interval(1.0)
    rebuilt = lower if side < 0 else upper
    flagged = clamp_flag(bounds, side)
    tie = abs(point_end - unclamped) <= LIMIT_TOLERANCE * max(1.0, abs(point_end))
    if flagged != (rebuilt != unclamped + allowance) and not tie:
        raise HarnessMismatch(
            f"{scenario} {parameter.label}: the bound's {end} clamp flag is {flagged}, but the "
            f"rebuilt read {unclamped!r} against the point end {point_end!r} says "
            f"{rebuilt != unclamped + allowance}"
        )
    reported = float(bounds.ci_lower if side < 0 else bounds.ci_upper)
    if not abs(rebuilt - reported) <= LIMIT_TOLERANCE * max(1.0, abs(reported)):
        raise HarnessMismatch(
            f"{scenario} {parameter.label}: the {end} limit at the rebuilt standard error is "
            f"{rebuilt!r} (read {unclamped!r}, point end {point_end!r}, allowance "
            f"{allowance!r}), not the reported "
            f"{reported!r}"
        )
    inflated_lower, inflated_upper, _ = interval(INFLATED_SE_FACTOR)
    return EndReading(
        center=center,
        std_error=std_error,
        limit=reported,
        interval=(lower, upper),
        inflated=(inflated_lower, inflated_upper),
        clamped=flagged,
    )


@dataclass(frozen=True)
class ParameterReading:
    """Everything one draw gives for one bounded parameter.

    Parameters
    ----------
    truth : ParameterTruth
        Its per-draw truth.
    calibration : dict
        End name to :class:`EndReading` at :data:`CALIBRATION_STRENGTH`.
    necessity : dict
        End name to :class:`EndReading` at :data:`NECESSITY_STRENGTH`.
    controls : dict
        ``(control, end)`` to the control's center at :data:`NECESSITY_STRENGTH`.
    support_label : str
        The bounded estimate's support label.
    min_fold_t : float
        The smallest fold t-ratio of the bound's fold-norm scale (:func:`fold_t_ratios`),
        ``nan`` where no limit reads one.
    refusal : str or None
        The key of the bound's limit refusal on this draw, or ``None``. A refused reading's
        ends carry the point bound's ends as centers and no standard error or limit.
    """

    truth: ParameterTruth
    calibration: dict[str, EndReading]
    necessity: dict[str, EndReading]
    controls: dict[tuple[str, str], float] = field(default_factory=dict)
    support_label: str = ""
    min_fold_t: float = float("nan")
    refusal: str | None = None
    constant_level: bool = False


def bounds_at(result: Any, name: str, strength: tuple[float, float, float]) -> Any:
    """``omitted_variable_bounds`` of ``name`` at ``strength`` and :data:`LIMIT_LEVEL`."""
    cf_y, cf_d, rho = strength
    return ov.omitted_variable_bounds(
        result, name, cf_y=cf_y, cf_d=cf_d, rho=rho, level=LIMIT_LEVEL
    )


@contextlib.contextmanager
def fold_t_ratios() -> Iterator[list[float]]:
    """Record the smallest fold t-ratio of each fold-norm scale the package reads meanwhile.

    The package's condition C6nu reads each fold's doubly robust norm and its standard error
    (``_rule_bound.fold_norm_precision``) and refuses at a t-ratio of at most ``FOLD_T_MIN``.
    The harness reads the same numbers by wrapping that function where the bound calls it, and
    recomputes nothing.
    """
    recorded: list[float] = []
    honest = ov.fold_norm_precision

    def recording(*args: Any, **kwargs: Any) -> Any:
        means, errors = honest(*args, **kwargs)
        with np.errstate(divide="ignore", invalid="ignore"):
            recorded.append(float(np.min(np.asarray(means) / np.asarray(errors))))
        return means, errors

    ov.fold_norm_precision = recording
    try:
        yield recorded
    finally:
        ov.fold_norm_precision = honest


def withheld_end(bounds: Any, end: str) -> EndReading:
    """The reading of an end whose limit refused: the point bound's end, and nothing else."""
    center = float(bounds.lower if ENDS[end] < 0 else bounds.upper)
    return EndReading(center=center, std_error=float("nan"), limit=float("nan"))


def refusal_key(bounds: Any) -> str | None:
    """The key of the bound's limit refusal, or ``None`` when its limits are available."""
    refusal = getattr(bounds, "limit_refusal", None)
    return None if refusal is None else str(refusal.key)


def _check_configuration(scenario: str, parameter: Parameter, bounds: Any) -> None:
    features = FEATURES["S1" if scenario in GAP_LAWS else scenario][parameter.label]
    if tuple(bounds.features) != features:
        raise HarnessMismatch(
            f"{scenario} {parameter.label}: the bound reads {bounds.features}, not {features}"
        )
    if refusal_key(bounds) is not None:
        return
    expected = limit_scale("S1" if scenario in GAP_LAWS else scenario, parameter)
    if bounds.limit_scale != expected:
        raise HarnessMismatch(
            f"{scenario} {parameter.label}: the limits read {bounds.limit_scale}, not {expected}"
        )


def level_fold_norm(result: Any, level: float, *, masked: bool) -> float:
    r"""The fold-norm scale of a level's value, rebuilt by hand from the fit's nuisances.

    Fold ``v``'s Lemma 3 score at its rule :math:`d_v`, over fold ``v``'s rows, with the fit's
    cross-fitted and bounded :math:`\hat g` and :math:`\hat q`:
    :math:`\varphi_v = 2/(\hat g(d_v)\hat q(z \mid d_v)) - 1\{Z = z\}1\{A = d_v\}/(\hat g\hat q)^2`.
    ``masked=False`` is the ``level_mask`` control: the representer :math:`1\{A = d_v\}/\hat g`
    of the value, without :math:`1\{Z = z\}/\hat q_z`, whose score is
    :math:`2/\hat g(d_v) - 1\{A = d_v\}/\hat g(A)^2`.
    """
    data = result.data
    nuisance = result.nuisance
    lower, upper = result.config.g_bounds
    a = np.asarray(data.treatment, dtype=float)
    g1 = np.clip(np.asarray(nuisance.propensity.arm(1.0), dtype=float), lower, upper)
    g = np.column_stack([1.0 - g1, g1])
    density = np.asarray(nuisance.intermediate_density(level, result.config.missingness_bound))
    at_level = (np.asarray(data.intermediate) == level).astype(float)
    rules = fold_rules(nuisance)
    assert rules is not None
    rows = np.arange(data.n)
    norms = []
    for fold, (_, test) in enumerate(nuisance.folds):
        test = np.asarray(test)
        d = rules[test, fold].astype(int)
        observed = a[test].astype(int)
        on_rule = (observed == d).astype(float)
        g_rule = g[rows[test], d]
        g_obs = g[rows[test], observed]
        if masked:
            denominator_rule = g_rule * density[rows[test], d]
            denominator_obs = g_obs * density[rows[test], observed]
            score = 2.0 / denominator_rule - at_level[test] * on_rule / denominator_obs**2
        else:
            score = 2.0 / g_rule - on_rule / g_obs**2
        norms.append(float(np.sqrt(np.mean(score))))
    return float(np.mean(norms))


def control_centers(
    scenario: str, fitted: Any, parameter: Parameter, strength: float
) -> dict[tuple[str, str], float]:
    """The necessity controls' centers of ``parameter`` at the necessity strength.

    ``stratum_share`` (S4): the stratum's estimate and masked :math:`\\hat\\sigma_s` with the
    marginal value's fold-norm scale, the representer without :math:`1\\{S = s\\}/p_s`.
    ``level_mask`` (S5): the level's estimate and :math:`\\hat\\sigma_z` with the fold-norm
    scale of :math:`1\\{A = d_v\\}/\\hat g`, rebuilt by :func:`level_fold_norm`, which must
    first reproduce the package's scale. ``difference_known`` and ``difference_natural_course``
    (S6): each contrast's estimate and :math:`\\hat\\sigma` with the value's fold-norm scale.
    ``upper_scale`` (S7, S9): the upper end on the learned-rule fold-norm scale in place of the
    optimal side's.
    """
    result = result_of(fitted, scenario, parameter)
    psi = float(result[parameter.name].psi)
    own = ov.sensitivity_elements(result, parameter.name)
    sigma = float(np.sqrt(own.sigma2))
    out: dict[tuple[str, str], float] = {}

    def scale(value: float | None, name: str) -> float | None:
        # A control borrows another parameter's limit scale, which refuses with that
        # parameter's limits: the control then has no center on this draw, and its pairs
        # are withheld (``refusal = "<control>_scale"``) while the parameter's own rows stay.
        return None if value is None else float(value)

    def both(control: str, nu_bar: float | None) -> None:
        if nu_bar is None:
            return
        for end, side in ENDS.items():
            out[control, end] = psi + side * strength * sigma * nu_bar

    if scenario == "S4" and parameter.stratum is not None:
        marginal = ov.sensitivity_elements(result, _VALUE)
        both("stratum_share", scale(marginal.nu_limit, "marginal nu_limit"))
    elif scenario == "S5":
        assert parameter.level is not None
        rebuilt = level_fold_norm(result, parameter.level, masked=True)
        reported = scale(own.nu_limit, "nu_limit")
        if reported is None:
            raise HarnessMismatch(f"S5 z = {parameter.level}: a read bound has no nu_limit")
        if not abs(rebuilt - reported) <= SCALE_TOLERANCE * reported:
            raise HarnessMismatch(
                f"S5 z = {parameter.level}: the hand-built fold-norm scale {rebuilt!r} is not "
                f"the package's {own.nu_limit!r}"
            )
        both("level_mask", level_fold_norm(result, parameter.level, masked=False))
    elif scenario == "S6" and parameter.comparator is not None:
        value = ov.sensitivity_elements(result, _VALUE)
        control = (
            "difference_known" if parameter.comparator == "static0" else "difference_natural_course"
        )
        both(control, scale(value.nu_limit, "value's nu_limit"))
    elif scenario in ("S7", "S9") and parameter.optimal is not None:
        limit = scale(own.max_bias_limit, "max_bias_limit")
        if limit is not None:
            out["upper_scale", "upper"] = psi + strength * limit
    return out


#: Each necessity control, the scenario it reads and the ends it pairs.
CONTROLS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "stratum_share": ("S4", ("s0", "s1", "s2"), ("lower", "upper")),
    "level_mask": ("S5", ("z0", "z1"), ("lower", "upper")),
    "difference_known": ("S6", ("static0",), ("lower", "upper")),
    "difference_natural_course": ("S6", ("natural",), ("lower", "upper")),
    "upper_scale": ("S7", ("optimal",), ("upper",)),
}

#: The reporting cell's control: ``upper_scale`` at S9's law (plan section 5.2).
REPORTING_CONTROLS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "upper_scale": ("S9", ("optimal",), ("upper",)),
}


@dataclass(frozen=True)
class Measured:
    """One draw's fit and readings.

    Parameters
    ----------
    readings : dict
        Parameter label to :class:`ParameterReading`.
    rows_checked : int
        The rows whose refit fold rules equal the stored ones in every fold and split: ``n``.
    solver_warnings : int
        The solver warnings of the fit and its refits.
    refused : dict
        Parameter label to the key of its limit refusal, for each parameter whose limits
        refused; its reading is withheld (:attr:`ParameterReading.refusal`).
    fold_t : dict
        Parameter label to the smallest fold t-ratio its bound read, refused ones included.
    """

    readings: dict[str, ParameterReading]
    rows_checked: int
    solver_warnings: int
    refused: dict[str, str] = field(default_factory=dict)
    fold_t: dict[str, float] = field(default_factory=dict)

    def raise_refusals(self, scenario: str) -> None:
        """Raise :class:`LimitRefused` when any parameter's limits refused on this draw.

        The primary phase's call: its rows have no withheld form.
        """
        if self.refused:
            raise LimitRefused(scenario, self.refused)


def measured(scenario: str, frame: pd.DataFrame, fold_seed: int) -> Measured:
    """Fit one draw of ``scenario``, refit its fold rules, and read every bound end.

    A :data:`GAP_LAWS` law is fitted and read as S1. Rule L4 stops the run on a non-finite
    estimate, a refit that differs from a stored fold rule, a configuration the bound does not
    read as declared, and a limit the rebuilt standard error does not reproduce: each raises an
    error that the property loop does not record. A parameter whose limits refuse keeps its
    truth and gets a withheld reading (:func:`withheld_end`); its refusal key goes to
    :attr:`ParameterReading.refusal` and :attr:`Measured.refused`.
    """
    cell = "S1" if scenario in GAP_LAWS else scenario
    readings: dict[str, ParameterReading] = {}
    refused: dict[str, str] = {}
    fold_t: dict[str, float] = {}
    with base.solver_warning_count() as count:
        fitted = fit(cell, frame, fold_seed)
        rules: dict[float | None, list[SplitRules]] = {}
        for parameter in PARAMETERS[cell]:
            if parameter.level not in rules:
                rules[parameter.level] = split_rules(scenario, fitted, parameter.level)
        for parameter in PARAMETERS[cell]:
            result = result_of(fitted, cell, parameter)
            estimate = result[parameter.name]
            reported_inference(estimate, strict=True)
            with fold_t_ratios() as ratios:
                at = {s: bounds_at(result, parameter.name, s) for s in STRENGTHS}
            fold_t[parameter.label] = min(ratios, default=float("nan"))
            for bounds in at.values():
                _check_configuration(scenario, parameter, bounds)
            keys = {refusal_key(bounds) for bounds in at.values()}
            if keys != {None}:
                if len(keys) != 1:
                    raise HarnessMismatch(
                        f"{scenario} {parameter.label}: the limits refuse at one strength only"
                    )
                key = str(keys.pop())
                refused[parameter.label] = key
                readings[parameter.label] = ParameterReading(
                    truth=parameter_truth(scenario, parameter, rules[parameter.level]),
                    calibration={end: withheld_end(at[CALIBRATION_STRENGTH], end) for end in ENDS},
                    necessity={end: withheld_end(at[NECESSITY_STRENGTH], end) for end in ENDS},
                    support_label=str(estimate.support.label),
                    min_fold_t=fold_t[parameter.label],
                    refusal=key,
                )
                continue
            truth = parameter_truth(scenario, parameter, rules[parameter.level])
            elements = ov.sensitivity_elements(result, parameter.name)
            calibration: dict[str, EndReading] = {}
            necessity: dict[str, EndReading] = {}
            for strength, out in (
                (CALIBRATION_STRENGTH, calibration),
                (NECESSITY_STRENGTH, necessity),
            ):
                for end in ENDS:
                    out[end] = end_reading(cell, result, parameter, elements, at[strength], end)
            readings[parameter.label] = ParameterReading(
                truth=truth,
                calibration=calibration,
                necessity=necessity,
                constant_level=estimate.inference in CONSTANT_LEVELS,
                controls=control_centers(cell, fitted, parameter, strength_of(*NECESSITY_STRENGTH)),
                support_label=str(estimate.support.label),
                min_fold_t=fold_t[parameter.label],
            )
    first = fitted[intermediate.LEVELS[0]] if cell == "S5" else fitted
    return Measured(
        readings=readings,
        rows_checked=int(first.data.n),
        solver_warnings=count[0],
        refused=refused,
        fold_t=fold_t,
    )


# ------------------------------------------------------------------------ the limit laws


def limit_codes(scenario: str, level: float | None = None) -> np.ndarray:
    """The arm codes of the declared learner's limit rule on the scenario's grid.

    Every declared outcome learner holds its law's linear predictor, so its limit rule is the
    true optimal rule: the argmax of ``Qbar0`` over the arms (at the level for S5).
    """
    grid = grid_of(scenario, Parameter("limit", _VALUE, level=level))
    return np.argmax(grid.q, axis=1)


def limit_truth(scenario: str, parameter: Parameter) -> ParameterTruth:
    """:class:`ParameterTruth` with every fold rule at the limit rule: ``nu_bar = nu``."""
    codes = limit_codes(scenario, parameter.level)
    split = SplitRules(np.column_stack([codes, codes]), np.array([0.5, 0.5]))
    return parameter_truth(scenario, parameter, [split])


def limit_unmasked_nu(z: float) -> float:
    """The ``level_mask`` control's scale at the limit: :math:`\\sqrt{E[1/g_0(d^z_0)]}`."""
    grid = level_grid(z)
    regime = grid.onehot(limit_codes("S5", z))
    return float(np.sqrt(np.sum(grid.mass * np.sum(regime**2 / grid.g, axis=1))))


def curve_variance(scenario: str, parameter: Parameter, codes: np.ndarray) -> float:
    r"""The variance of the estimate's efficient curve at the deterministic rule ``codes``.

    Value: :math:`E[\sum_a \pi(a)^2 v(a)/\text{density}(a)] + \mathrm{Var}(\theta(W))`,
    in its setting; a stratum divides its restricted curve by the share; a contrast subtracts
    the comparator's arm; the natural-course contrast's curve is
    :math:`(1\{A = d\}/g - 1)(Y - \bar Q(A, W)) + \bar Q(d, W) - \bar Q(A, W) - \theta_c`. It sizes
    the necessity displacements in each estimate's own SD; no verdict reads it.
    """
    grid = grid_of(scenario, parameter)
    pi = grid.onehot(codes)
    stratum = parameter.stratum
    share = grid.share(stratum)
    mass = grid.rows(stratum)
    if parameter.comparator == "natural":
        h = pi / grid.g - 1.0
        plug = np.sum(pi * grid.q, axis=1)[:, None] - grid.q
        theta = grid.value(pi) - grid.mean_outcome()
        inside = np.sum(grid.g * (h**2 * grid.variance + (plug - theta) ** 2), axis=1)
        return float(np.sum(grid.mass * inside))
    regime = pi
    if parameter.comparator == "static0":
        regime = pi - grid.onehot(np.zeros(grid.mass.size, dtype=int))
    # The residual part is pi(A) 1{Z = z} (Y - Qbar) / density(A): its second moment given W
    # is sum_a density(a) pi(a)^2 v(a) / density(a)^2.
    residual = np.sum(regime**2 * grid.variance / grid.density, axis=1)
    plug = np.sum(regime * grid.q, axis=1)
    theta = float(np.sum(mass * plug)) / share
    between = (plug - theta) ** 2
    return float(np.sum(mass * (residual + between))) / share**2


def limit_sd(scenario: str, parameter: Parameter) -> float:
    """The SD of the estimate at n = :data:`N` at the limit rule (:func:`curve_variance`)."""
    codes = limit_codes(scenario, parameter.level)
    return float(np.sqrt(curve_variance(scenario, parameter, codes) / N))


def parameter(scenario: str, label: str) -> Parameter:
    """The :class:`Parameter` of ``scenario`` labelled ``label``."""
    for item in PARAMETERS[scenario]:
        if item.label == label:
            return item
    raise KeyError(f"{scenario} has no parameter {label!r}")


def control_displacement(control: str, scenario: str, label: str, end: str) -> float:
    """A necessity control's exact-law displacement at the limit rule, in the estimate's SD.

    The positive centre targets :math:`\\theta \\pm S\\sigma\\bar\\nu`; the control's moves the
    bias scale to the mutated one, so the displacement is :math:`S\\sigma|\\bar\\nu - \\nu_c|`
    (or the upper scale against the learned-rule one) over :func:`limit_sd`.
    """
    item = parameter(scenario, label)
    truth = limit_truth(scenario, item)
    strength = strength_of(*NECESSITY_STRENGTH)
    if control == "stratum_share":
        mutated = limit_truth(scenario, parameter(scenario, "all")).nu_bar
        gap = abs(truth.nu_bar - mutated)
    elif control == "level_mask":
        assert item.level is not None
        gap = abs(truth.nu_bar - limit_unmasked_nu(item.level))
    elif control in ("difference_known", "difference_natural_course"):
        gap = abs(truth.nu_bar - limit_truth(scenario, parameter(scenario, "value")).nu_bar)
    elif control == "upper_scale":
        assert truth.upper_nu is not None
        gap = abs(truth.upper_nu - truth.nu_bar)
    else:
        raise KeyError(control)
    del end
    return strength * truth.sigma * gap / limit_sd(scenario, item)


def configurations(readings: Mapping[str, ParameterReading]) -> dict[str, str]:
    """Each parameter's support label, for the design record."""
    return {label: reading.support_label for label, reading in readings.items()}
