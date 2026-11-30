r"""Evidence for ``riesz_tmle`` on static and dynamic regimen means.

R1 plan 5.4 (rev 9), freeze 2. **Declared, not yet run or registered**: the declared run is
``tests/canonical/riesz_regimen/regenerate.py``. No draw of the declared seeds has been seen.
R = 3,200, sized from the committed pilot of :mod:`tests.studies.riesz_regimen_pilot` (:data:`PROPERTY_REPLICATES`).

**Law RL** (:mod:`tests.studies._riesz_regimen_law`): two nodes, censoring at node 2, with
``L1`` logit ``-0.3 + 2.5 A1 + 1.5 W`` and ``Y`` logit ``-1.5 + 0.6 A1 + 0.8 A2 + 4 L1 + 2 W
- 0.4 A2 L1`` (design review B1). The regimens are static ``s11 = (1, 1)`` and ``s00 = (0,
0)``, and dynamic ``d = (1(W > 0), L1)``. The estimands are the three means and the contrast
``s11 - s00``. The ladder is n = 1,000, 2,000 and 4,000. At n = 1,000 about 163 rows of an
outer training fold follow ``s00`` uncensored through node 2 (47 with ``L1 = 1``), enough for
per-fold GLMs. In about 7% of n = 1,000 draws some training fold has no ``Y = 0`` among the
``s00`` ``L1 = 1`` followers, so only the ``1e-8`` ridge holds that fold's ``L1`` coefficient;
every positive's pilot bias at n = 1,000 is at most 0.046 SD, so no bias is seen from it.

**Node 1 shows.** Node 1's curve term ``alpha_1 (Q_2^d - Q_1^d)`` holds 25-29% of each
estimand's efficient variance, so the SE ratio with it dropped is 0.84-0.86 (the design test's
witness requires at most 0.90 on every calibration estimand), and a missing node-1 term fails
calibration. On A-Qwrong a skipped node-1 fluctuation, or node 1 targeted toward node 2's
untargeted fit, moves ``s00``, ``d`` and the contrast by -4.2, +2.3 and +4.4 SDs at n = 4,000,
so it fails ``regimen_bias`` (the pilot records both readings, :func:`mutation_readings`).

**The node histories.** The engine's history at node ``t`` is the covariate history
``[W, L_1, ..., L_t]``, without past treatments (:func:`cleverly.riesz.longitudinal._stage_history`).
Node 1 reads ``W`` (``p = 1 + J``), and node 2 reads ``(W, L1)`` on the rows that followed
node 1, so the default dictionary crosses the cosine basis of ``W`` with the two levels of
``L1``: ``p = 1 + 2 J`` = 9 at ``J = 4``. The plan's ``p = 17`` crossed four ``(A1, L1)``
cells, but ``A1`` is constant on a static regimen's followers and a function of ``W`` on the
dynamic one's, so the four cells add no function the two-level span lacks. The design test
computes each node's exact projection error per rung on the span the engine builds; the plan
requires each below 0.10.

**Arms** (:data:`ARMS`). The arms of one draw share the fit seed, which fixes the outer folds:

===========  ==========================  ================================  =======================================================
arm          node-2 outcome              representer                       gate
===========  ==========================  ================================  =======================================================
A-both       correct GLM                 analytic, correct mechanisms      calibration (n = 2,000); bias at every rung
D-both       correct GLM                 direct, default dictionary        calibration (n = 2,000); bias at every rung
A-Qwrong     GLM without ``L1``          analytic, correct mechanisms      bias at every rung
D-Qwrong     GLM without ``L1``          direct, default dictionary        reported at every rung, no verdict
C-bothwrong  GLM without ``L1``          analytic, intercept-only          must fail bias at n = 4,000 (``s00``, ``d``, contrast)
C-invalid    correct GLM                 A-both with the plug-in-only SE   must fail calibration
===========  ==========================  ================================  =======================================================

Every arm's node-1 pseudo-outcome fit is the same fixed sieve (:class:`PseudoGLM`): ``Q_1^d(W)``
is a mixture of two logistic curves, which no GLM spans exactly, and the learner is a
quasi-binomial logistic fit on a sextic in ``W`` on each side of the jump of ``d``, whose
population error the design test bounds under ``1e-6``. The correct arms are therefore "correct
node-2 and mechanism GLMs; node-1 fixed sieve, population error under 1e-6" (plan 5.1, "What the
arms show"). A-Qwrong reads the union model's representer half: its outcome misses ``L1``, so
only the representer removes the bias. D-Qwrong is consistent too, but its standardized bias
does not vanish: it is the product of an outcome error of order 1 and the learned
representer's shrinkage, and the pilot reads 0.44, 0.42 and 0.34 SD on the contrast and
-0.38 to -0.32 on ``s00``, with the raw bias falling on the contrast and the static means. On
``d`` the bias sits at the fixed-dictionary limit across the ladder (about -0.0014: node 2's
``J = 4`` cosine span misses the jump of ``d``'s representer at ``W = 0``). Its cells are ``reported`` (bias, coverage and SE
ratio, no verdict). The study makes no outcome-misspecification robustness claim for the
direct arm: with a sieve representer the remainder is a product of rates, and the pilot shows
0.34-0.44 SD bias at n up to 4,000. C-bothwrong misses both halves. The study's
claim, the nested composition and the node-wise representers, is stated for these arms, and its
``limits`` name the GLMs it fitted, as information.

**Calibration family** (K = 6): A-both and D-both on ``s11``, ``d`` and ``contrast`` at
n = 2,000, read on the control-variate leg of plan 5.1 (``phi_0`` of law RL by enumeration over
``(A1, L1, C2, A2)`` and quadrature in ``W``). **Bias**: every ladder arm, estimand and rung
(``regimen_bias``, standardized-bias interval inside 0.25 SD), and the control's interval
wholly outside it. **Reported**: D-both's mean SE over A-both's on shared draws, per rung and
estimand.

**The oracle condition** (``oracle_condition``, plan 5.1) pools ``R x 2,000`` rows per
calibration row. ``phi_0`` here has kurtosis 5.7 (``d``), 9.2 (contrast) and 14.9 (``s11``),
so the variance leg's tolerance of 0.005 is 3.4 (``s11``), 4.4 (contrast) and 5.9 (``d``) SEs at R = 3,200, not the 7.6-14 that
:func:`tests.studies.riesz_sizing.oracle_condition` states for the freeze-1 laws. Its false-fail
chance is about 7e-4 on ``s11``, 1e-5 on the contrast and under 1e-8 on ``d``. The mean leg's 4-SE test fails falsely with probability 6e-5 per
estimand. A-both and D-both read the same draws, so their rows fail together. The condition's
false fail over the seven rows is about 1e-3, which the designed pass probability
includes.

**Reading, declared before any run.** guide/studies.md "Red cells", verbatim:

    A red calibration row is a finite-sample red only when the 99% interval of its SE ratio
    contains 1, the upper end of its coverage interval is at or above 0.95 (over-coverage
    alone is no defect), and the diagnosis finds no defect. It then goes to `reporting` with
    an owner in the roadmap's Red-cell owners table. An unfixed defect never ends as an owner
    row. Declare this reading before the run.

    Any other red row is a defect suspect: an SE-ratio interval wholly above 1.07, one wholly
    below 1 (the anti-conservative side keeps the full band test), or a conservative interval
    whose coverage is below the floor.

The SE ratio this reading names is the control-variate ratio the calibration verdict reads
(plan 5.1). No conservative reading is declared. A control that passes is a defect in the
study.

**Owner note: the direct rows.** At R = 3,200 no D-both calibration interval can contain 1:
the pilot reads 0.969 ± 0.007 (``s11``), 0.964 ± 0.005 (``d``) and 0.975 ± 0.007 (contrast). Any red D-both calibration row is therefore a defect
suspect by the rule above, never a finite-sample red. Its diagnosis is the paired A-both twin
on the same draws (built in: the same folds and outcome fits, so a defect specific to the
direct representer shows as D-both red with A-both green), and a shrinkage reading of the
node representers (the learned ``alpha_t`` against the analytic one per node, whose shortfall
in the representer's second moment is the SE deficit). The pilot shows the second-order trend
the diagnosis expects: D-both ``d``'s control-variate ratio 0.960, 0.964 and 0.971 at n = 1,000, 2,000 and
4,000, and D-both's mean SE over A-both's on the contrast 1.002, 0.979 and 0.987.

**The most likely single red: D-both on ``d``** (design review S1). Its control-variate ratio,
0.964, puts its normal-theory coverage at 0.941, near the coverage band's pass edge at R
(0.9325), so it passes with probability 0.978, the family's lowest. Read from the coverage the
pilot observed instead of the normal-theory centre, the family reads 0.48 on the 1,200 sizing
draws (D-both ``d`` covers 0.936, ``s11`` 0.941) and 0.82 on 2,000 fresh draws at n = 2,000
(D-both ``s11`` 0.947, ``d`` 0.940, contrast 0.951; A-both 0.948-0.960), which confirm D-both
``s11``'s coverage. A red D-both ``d`` is a defect suspect under the owner note above.

**Comparator.** None in this record. RieszCML 892c9b0's two-stage composed curve on A-both's
static ``s11`` mean at n = 2,000 joins in its own later change, after every merge-gating Python
item (R1 plan 5.6). That change adds the reference, its Dockerfile and runner, states its
learners, bounds and paired tolerance, and regenerates ``riesz-regimen``. A missing comparator
does not block the study (CLAUDE.md, "Theory and comparators"). The shipped ``LTMLE`` parity
is exact (T-PAR-L) and is not repeated here.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from cleverly.longitudinal import DynamicRegimen
from cleverly.riesz import AnalyticRepresenter, DirectRiesz
from cleverly.riesz.longitudinal import RieszLTMLE
from tests.parallel import STUDY_JOBS
from tests.studies import _riesz_flex as flex
from tests.studies import _riesz_regimen_law as law
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SLUG: Final = "riesz-regimen"
SEED: Final = 20261477
RESAMPLING_SEED: Final = 20261478

ESTIMANDS: Final[tuple[str, ...]] = law.ESTIMANDS
LADDER: Final[tuple[int, ...]] = (1_000, 2_000, 4_000)
CALIBRATION_N: Final = 2_000
CALIBRATION_ESTIMANDS: Final[tuple[str, ...]] = ("s11", "d", "contrast")
CONTROL_ESTIMAND: Final = "contrast"
#: The engine's parameter name of each estimand.
KEYS: Final[dict[str, str]] = {
    **{r: f"ey_regimen[{r}]" for r in law.REGIMENS},
    "contrast": f"ate_regimen[{law.CONTRAST[0]} vs {law.CONTRAST[1]}]",
}

# ------------------------------------------------------------------------------ the learners


def _jump(w: np.ndarray) -> np.ndarray:
    return (w > law.JUMP).astype(float)


#: The degree of node 1's pseudo-outcome polynomial on each side of the jump.
PSEUDO_DEGREE: Final = 6
#: Feature maps by the learner's input layout.
FEATURES: Final[dict[str, Callable[[np.ndarray], np.ndarray]]] = {
    # Node 2's outcome regression on the followers, X = (W, L1): (1, W, L1, 1(W > 0)).
    # Correct for every regimen: Q_2(W, d1(W), L1, d2(W, L1)) is logistic in these.
    "outcome": lambda X: np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1], _jump(X[:, 0])]),
    # Node 1's pseudo-outcome regression, X = (W,): a sextic on each side of the jump.
    "pseudo": lambda X: np.column_stack(
        [X[:, 0] ** k for k in range(PSEUDO_DEGREE + 1)]
        + [_jump(X[:, 0]) * X[:, 0] ** k for k in range(PSEUDO_DEGREE + 1)]
    ),
    # Every mechanism factor: main terms of its history, which are the law's.
    "mechanism": lambda X: np.column_stack([np.ones(len(X)), X]),
    # The misspecified node-2 outcome of the Qwrong arms: L1 dropped, (1, W, 1(W > 0)).
    "outcome_wrong": lambda X: np.column_stack([np.ones(len(X)), X[:, 0], _jump(X[:, 0])]),
    # The misspecified mechanisms of the both-wrong control: an intercept only.
    "intercept": lambda X: np.ones((len(X), 1)),
}


class RegimenGLM(ClassifierMixin, BaseEstimator):
    """An unpenalized logistic regression on a named feature map, fitted by Newton's method.

    Parameters
    ----------
    features : str
        A key of :data:`FEATURES`.
    """

    def __init__(self, features: str = "mechanism") -> None:
        self.features = features

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> RegimenGLM:
        """Maximum likelihood by Newton's method, with a ``1e-8`` ridge for stability only."""
        y = np.asarray(y, dtype=float)
        weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        basis = FEATURES[self.features](np.asarray(X, dtype=float))
        self.coef_ = flex.logistic_newton(basis, y, weight, 1e-8)
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """``[1 - p, p]`` at each row."""
        p = expit(FEATURES[self.features](np.asarray(X, dtype=float)) @ self.coef_)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        """The more probable class."""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(float)


class PseudoGLM(RegressorMixin, BaseEstimator):
    """A quasi-binomial logistic regression of a ``[0, 1]`` pseudo-outcome.

    Parameters
    ----------
    features : str
        A key of :data:`FEATURES`.
    """

    def __init__(self, features: str = "pseudo") -> None:
        self.features = features

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> PseudoGLM:
        """The logistic quasi-likelihood maximum, by Newton's method."""
        y = np.asarray(y, dtype=float)
        weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        basis = FEATURES[self.features](np.asarray(X, dtype=float))
        self.coef_ = flex.logistic_newton(basis, y, weight, 1e-8)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """The fitted mean."""
        return np.asarray(expit(FEATURES[self.features](np.asarray(X, dtype=float)) @ self.coef_))


# ---------------------------------------------------------------------------------- the arms


@dataclass(frozen=True)
class Arm:
    """One fitted configuration of the estimator.

    Parameters
    ----------
    name : str
        The cell's name in the plan.
    representer : {"analytic", "direct"}
        The representer strategy.
    outcome : str
        The node-2 outcome GLM's feature map (a key of :data:`FEATURES`).
    mechanism : str
        An analytic arm's treatment and censoring feature map.
    """

    name: str
    representer: str
    outcome: str = "outcome"
    mechanism: str = "mechanism"

    @property
    def direct(self) -> bool:
        """Whether the representer is learned."""
        return self.representer == "direct"


ARMS: Final[dict[str, Arm]] = {
    arm.name: arm
    for arm in (
        Arm("A-both", "analytic"),
        Arm("D-both", "direct"),
        Arm("A-Qwrong", "analytic", outcome="outcome_wrong"),
        Arm("D-Qwrong", "direct", outcome="outcome_wrong"),
        Arm("C-bothwrong", "analytic", outcome="outcome_wrong", mechanism="intercept"),
    )
}
#: The correctly specified arms: calibration and bias.
CORRECT_ARMS: Final[tuple[str, ...]] = ("A-both", "D-both")
#: The arms every ladder draw fits.
LADDER_ARMS: Final[tuple[str, ...]] = ("A-both", "D-both", "A-Qwrong", "D-Qwrong")
#: The ladder arms gated on ``regimen_bias``: the correct pair and the analytic union-half arm.
BIAS_ARMS: Final[tuple[str, ...]] = ("A-both", "D-both", "A-Qwrong")
#: The ladder arms whose cells are ``reported`` with no verdict: the direct union-half arm,
#: whose standardized bias does not vanish (see the module docstring).
REPORTED_ARMS: Final[tuple[str, ...]] = ("D-Qwrong",)
CONTROL_ARM: Final = "C-bothwrong"
CONTROL_N: Final = 4_000
#: The both-wrong control's estimands: ``s11`` is left out, as its limit bias is small.
CONTROL_ESTIMANDS: Final[tuple[str, ...]] = ("s00", "d", "contrast")


def regimens() -> dict[str, Any]:
    """The engine's regimens: the two static plans and the declared dynamic one."""
    dynamic = DynamicRegimen(
        "d",
        (
            lambda h: law.RULES["d"][0](h["W"].to_numpy(dtype=float)),
            lambda h: law.RULES["d"][1](
                h["W"].to_numpy(dtype=float), h["L1"].to_numpy(dtype=float)
            ),
        ),
        rule_kind="known",
    )
    return {"s11": (1, 1), "s00": (0, 0), "d": dynamic}


def fit_arm(arm: Arm, frame: pd.DataFrame, seed: int) -> Any:
    """Fit ``arm`` on a law-RL panel: the three regimens in one fit, ten outer folds.

    Warnings are the fit's own record and do not stop a draw.
    """
    kwargs: dict[str, Any] = {
        "reference": law.CONTRAST[1],
        "outcome_learner": RegimenGLM(arm.outcome),
        "pseudo_learner": PseudoGLM(),
        "n_folds": tools.N_FOLDS,
        "random_state": seed,
        "simultaneous": False,
    }
    if arm.direct:
        kwargs["representer"] = DirectRiesz()
    else:
        kwargs["representer"] = AnalyticRepresenter()
        kwargs["treatment_learner"] = RegimenGLM(arm.mechanism)
        kwargs["censoring_learner"] = RegimenGLM(arm.mechanism)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return RieszLTMLE(regimens(), **kwargs).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], ["L1"]],
            censoring=["O1", "O2"],
        )


def reading(result: Any, estimand: str) -> dict[str, float]:
    """``truth, estimate, std_error, covered, rejected`` of one estimand (identity scale)."""
    return tools.inference_row(result.estimates[KEYS[estimand]], TRUTHS[estimand], ratio=False)


def plugin_values(result: Any, estimand: str) -> np.ndarray:
    """Node 1's targeted plug-in ``Q_1^*(W, d_1(W))`` per row (a contrast's difference)."""

    def node1(regimen: str) -> np.ndarray:
        return np.asarray(result.fits[regimen].stages[-1].targeted_plugin, dtype=float)

    if estimand == "contrast":
        return node1(law.CONTRAST[0]) - node1(law.CONTRAST[1])
    return node1(estimand)


def plugin_only_row(result: Any, estimand: str) -> dict[str, float]:
    """C-invalid's reading: the targeted estimate with the plug-in-only SE.

    The plug-in-only SE is the SD over rows of node 1's targeted plug-in, divided by
    ``sqrt(n)``: the curve without its node-1 and node-2 residual terms. The interval is the
    normal one at the nominal level.
    """
    values = plugin_values(result, estimand)
    estimate = float(result.estimates[KEYS[estimand]].psi)
    std_error = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    z = float(norm.ppf(1.0 - tools.ALPHA / 2.0))
    low, high = estimate - z * std_error, estimate + z * std_error
    truth = TRUTHS[estimand]
    return {
        "truth": truth,
        "estimate": estimate,
        "std_error": std_error,
        "covered": int(low <= truth <= high),
        "rejected": int(low > 0.0 or high < 0.0),
    }


def _by_regimen(estimand: str, of: Callable[[str], np.ndarray]) -> np.ndarray:
    if estimand == "contrast":
        return of(law.CONTRAST[0]) - of(law.CONTRAST[1])
    return of(estimand)


def node1_term(result: Any, estimand: str) -> np.ndarray:
    """Node 1's term of the reported curve per row, ``omega_1 (Q_2^* - Q_1^*)`` on its
    followers, read from the stored stage arrays."""

    def of(regimen: str) -> np.ndarray:
        stage = result.fits[regimen].stages[-1]
        residual = stage.residual_source - stage.targeted_observed
        return np.where(stage.residual_rows, stage.omega_observed * residual, 0.0)

    return _by_regimen(estimand, of)


def mutation_readings(result: Any, estimand: str) -> dict[str, float]:
    """Readings of three broken node-1 steps on a fitted draw, without refitting.

    - ``se_without_node1``: the SE of the reported curve with node 1's term removed (the
      curve's own rows, exact).
    - ``estimate_without_node1_fluctuation``: node 1's untargeted plug-in mean, the estimate a
      skipped node-1 fluctuation reports (exact).
    - ``estimate_untargeted_handoff``: the estimate when node 1 is targeted toward node 2's
      untargeted plug-in in place of its targeted one, to first order: the estimate plus the
      mean of ``omega_1 (Q_2^{init} - Q_2^*)`` over node 1's followers.
    """
    influence = np.asarray(result.influence_curves[KEYS[estimand]], dtype=float)
    removed = influence - node1_term(result, estimand)
    n = len(influence)

    def initial(regimen: str) -> np.ndarray:
        return np.asarray(result.fits[regimen].stages[-1].initial_plugin, dtype=float)

    def handoff(regimen: str) -> np.ndarray:
        stages = result.fits[regimen].stages
        node1, node2 = stages[-1], stages[0]
        gap = node2.initial_plugin - node2.targeted_plugin
        return np.where(node1.residual_rows, node1.omega_observed * gap, 0.0)

    estimate = float(result.estimates[KEYS[estimand]].psi)
    return {
        "se_without_node1": float(np.std(removed, ddof=0) / np.sqrt(n)),
        "estimate_without_node1_fluctuation": float(np.mean(_by_regimen(estimand, initial))),
        "estimate_untargeted_handoff": estimate + float(np.mean(_by_regimen(estimand, handoff))),
    }


def c1_selections(result: Any) -> dict[str, list[float]]:
    """A direct fit's selected ``c1`` per outer fold, keyed ``<regimen>:node<t>``; empty if analytic."""
    out: dict[str, list[float]] = {}
    for regimen in law.REGIMENS:
        stages = result.fits[regimen].stages
        for stage in stages:
            if stage.direct is None:
                continue
            node = len(stages) - stage.stage
            out[f"{regimen}:node{node}"] = [
                float(f.c1) for member in stage.direct.members for f in member.fits
            ]
    return out


def c1_edges(result: Any) -> dict[str, float]:
    """The shares of a direct fit's ``c1`` selections at the grid's edges; ``NaN`` if analytic."""
    from cleverly.riesz.min_distance import GRID

    values = np.array([v for fold in c1_selections(result).values() for v in fold])
    if values.size == 0:
        return {"c1_low_edge": float("nan"), "c1_high_edge": float("nan")}
    return {
        "c1_low_edge": float(np.mean(np.isclose(values, min(GRID)))),
        "c1_high_edge": float(np.mean(np.isclose(values, max(GRID)))),
    }


def solved(result: Any) -> bool:
    """Whether every regimen's node score equations and direct solves met their tolerance."""
    return all(result.fits[regimen].solved for regimen in law.REGIMENS)


def oracle(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Each estimand's oracle columns (``L`` and the moments of ``phi_0``) on a draw."""
    return {e: tools.oracle_columns(law.phi(frame, e), TRUTHS[e]) for e in ESTIMANDS}


# --------------------------------------------------------------------------------- the record

#: The efficient variance of each estimand (``E[phi_0^2]``), by enumeration.
VAR_EFF: Final[dict[str, float]] = law.efficient_variances()
TRUTHS: Final[dict[str, float]] = law.truths()
#: A ceiling on the plug-in-only SE over the efficient SD of the contrast (0.145 at the law,
#: 0.152 in the pilot): the design test recomputes it and requires it far below the band.
PLUGIN_ONLY_CEILING: Final = 0.5

#: Replications of every property cell, sized from the pilot: the seed-averaged study reading
#: (the 36 bias positives jointly, the calibration family, the controls' power and the oracle
#: condition) is 0.963 at 3,200 and 0.929 at 2,800, so the sized R equals the floor of 3,200
#: (plan 5.1). D-both on ``d`` binds the calibration family (control-variate ratio 0.964).
#: ``test_riesz_regimen_design`` recomputes it.
PROPERTY_REPLICATES: Final = 3_200
#: The primary: A-both at n = 2,000, the comparator's scenario.
PRIMARY_REPLICATES: Final = 1_200
PRIMARY_N: Final = CALIBRATION_N
SCENARIO: Final = f"rl_n{PRIMARY_N}"
SCENARIOS: Final[dict[str, tuple[str, ...]]] = {SCENARIO: ESTIMANDS}

FAILURE_BOUND: Final = 0.01
RED_CELL_OWNER: Final = "R1-riesz-regimen-finite-sample"


def cell(arm: str, estimand: str, n: int, kind: str | None = None) -> str:
    """A property cell's name: ``<arm>_<estimand>_n<n>``, with a calibration kind suffix."""
    base = f"{arm}_{estimand}_n{n}"
    return base if kind is None else f"{base}__{kind}"


PROPERTY_CELLS: Final[dict[str, tuple[str, ...]]] = {
    "interval_calibration": (
        *(
            cell(arm, e, CALIBRATION_N, "declared")
            for arm in CORRECT_ARMS
            for e in CALIBRATION_ESTIMANDS
        ),
        cell("C-invalid", CONTROL_ESTIMAND, CALIBRATION_N, "plugin_only_control"),
    ),
    "regimen_bias": (
        *(cell(arm, e, n) for arm in BIAS_ARMS for e in ESTIMANDS for n in LADDER),
        *(cell(CONTROL_ARM, e, CONTROL_N) for e in CONTROL_ESTIMANDS),
    ),
    "reported": tuple(cell(arm, e, n) for arm in REPORTED_ARMS for e in ESTIMANDS for n in LADDER),
}

#: The efficient-influence-curve SD of each estimand.
EFFICIENCY_BOUNDS: Final[dict[str, float]] = {e: float(VAR_EFF[e] ** 0.5) for e in ESTIMANDS}

STUDY: Final = StudyRecord(
    name="Riesz TMLE static and dynamic regimen means",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "riesz_regimen",
    document="docs/technical-reference/method-evidence/riesz-regimen.md",
    anchor="riesz-tmle-static-and-dynamic-regimen-means",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-riesz-regimen",
    reference=None,
    failure_bound={"cleverly-riesz-regimen": FAILURE_BOUND},
    modules=(
        "tests/studies/riesz_regimen.py",
        "tests/studies/riesz_regimen_properties.py",
        "tests/studies/riesz_regimen_pilot.py",
        "tests/studies/_riesz_regimen_law.py",
        "tests/studies/riesz_study_tools.py",
        "tests/studies/riesz_sizing.py",
        "tests/studies/_riesz_flex.py",
        "tests/studies/_riesz_laws.py",
        "tests/studies/mtp_study_tools.py",
        "src/cleverly/riesz/longitudinal.py",
        "src/cleverly/riesz/direct.py",
        "src/cleverly/riesz/dictionary.py",
        "src/cleverly/riesz/min_distance.py",
        "src/cleverly/riesz/targeting.py",
        "src/cleverly/riesz/representers.py",
        "src/cleverly/riesz/result.py",
        "src/cleverly/longitudinal/estimator.py",
        "src/cleverly/longitudinal/sequential.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.riesz_regimen",
    properties_module="tests.studies.riesz_regimen_properties",
    property_cells=PROPERTY_CELLS,
    efficiency_bounds=EFFICIENCY_BOUNDS,
    bias_row_families=frozenset({"regimen_bias"}),
    publication_policy="gated",
)

CONFIGURATION: Final[dict[str, Any]] = {
    "law": "RL (tests/studies/_riesz_regimen_law.py), W ~ U(-1, 1), censoring at node 2",
    "estimator": (
        "RieszLTMLE (method='riesz_tmle'), regimens s11, s00, d, reference s00, "
        "n_folds=10, random_state=<fit seed>"
    ),
    "arms": {
        name: {"representer": arm.representer, "outcome": arm.outcome}
        | ({} if arm.direct else {"mechanism": arm.mechanism})
        for name, arm in ARMS.items()
    },
    "glms": (
        "unpenalized logistic regression by Newton: node-2 outcome on (1, W, L1, 1(W > 0)) "
        "('outcome') or (1, W, 1(W > 0)) ('outcome_wrong'); node-1 pseudo-outcome "
        "quasi-binomial on a sextic in W each side of 0; mechanisms on main terms "
        "('mechanism') or an intercept ('intercept')"
    ),
    "ladder": list(LADDER),
    "truths": dict(TRUTHS),
    "efficiency_bounds": dict(EFFICIENCY_BOUNDS),
    "fit_seed": "stream_seed(record, 'fit_seed', group, n, replicate)",
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, and every estimand's truth."""
    if scenario != SCENARIO:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    return law.draw(n, seed), dict(TRUTHS)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    seed = stream_seed(record, "fit_seed", "primary", scenario, replicate)
    result = fit_arm(ARMS["A-both"], frame, seed)
    rows = []
    for estimand in ESTIMANDS:
        estimate = result.estimates[KEYS[estimand]]
        row = reading(result, estimand)
        low, high = estimate.plugin_interval
        rows.append(
            {
                "implementation": record.implementation,
                "scenario": scenario,
                "replicate": replicate,
                "n": n,
                "estimand": estimand,
                "truth": TRUTHS[estimand],
                "estimate": float(estimate.psi),
                "inference_estimate": row["estimate"],
                "std_error": row["std_error"],
                "ci_lower": float(low),
                "ci_upper": float(high),
                "inference_scale": "identity",
                "covered": row["covered"],
                "initial_estimate": float("nan"),
            }
        )
    return rows


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, size = key
    return law.draw(size, replicate_seed(record, scenario, replicate))


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication of ``record`` (A-both at n = 2,000)."""
    outcomes = replication.fit_primary(
        [(scenario, r, n) for scenario in record.scenarios for r in range(replicates)],
        partial(_primary, record),
        draw=partial(_sample, record),
        rows_at=None,
        n_jobs=n_jobs,
        implementation=record.implementation,
        seed_of=lambda key: replicate_seed(record, key[0], key[1]),
    )
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])
