r"""Draft evidence for ``riesz_tmle`` on static and dynamic regimen means.

R1 plan 5.4 (rev 9), freeze 2. **An undeclared draft**: the record below is not in the
register, and no draw of the declared seeds has been seen. R = 3,200, sized from the committed
pilot of :mod:`tests.studies.riesz_regimen_pilot` (:data:`PROPERTY_REPLICATES`).

**Law RL** (:mod:`tests.studies._riesz_regimen_law`): two nodes, censoring at node 2. The
regimens are static ``s11 = (1, 1)`` and ``s00 = (0, 0)``, and dynamic ``d = (1(W > 0), L1)``.
The estimands are the three means and the contrast ``s11 - s00``. The ladder is n = 1,000,
2,000 and 4,000. At n = 1,000 about 160 rows of an outer training fold follow ``s00``
uncensored through node 2, enough for per-fold GLMs.

**The node histories.** The engine's history at node ``t`` is the covariate history
``[W, L_1, ..., L_t]``, without past treatments (:func:`cleverly.riesz.longitudinal._stage_history`).
Node 1 reads ``W`` (``p = 1 + J``), and node 2 reads ``(W, L1)`` on the rows that followed
node 1, so the default dictionary crosses the cosine basis of ``W`` with the two levels of
``L1``: ``p = 1 + 2 J`` = 9 at ``J = 4``. The plan's ``p = 17`` crossed four ``(A1, L1)``
cells, but ``A1`` is constant on a static regimen's followers and a function of ``W`` on the
dynamic one's, so the four cells add no function the two-level span lacks. The design test
computes each node's exact projection error per rung on the span the engine builds; the plan
requires each below 0.10.

**Arms** (:data:`ARMS`). Both arms fit the same correct outcome GLMs. The arms of one draw share
it, and the fit seed of the draw fixes the outer folds, so they share the regression phase:

==========  ==========================================  ===========================================
arm         representer                                 gate
==========  ==========================================  ===========================================
A-both      analytic (covariate submodel), correct GLMs  calibration (n = 2,000); bias at every rung
D-both      direct, default dictionary                  calibration (n = 2,000); bias at every rung
C-invalid   A-both with the plug-in-only SE             must fail calibration
==========  ==========================================  ===========================================

The outcome GLMs (:class:`RegimenGLM`) are correct for every regimen at node 2. Node 1's
pseudo-outcome regression ``Q_1^d(W)`` is a mixture of two logistic curves, which no GLM
spans exactly. The node-1 learner is a quasi-binomial logistic fit on a cubic in ``W`` on
each side of the jump of ``d``. The design test bounds its population error, which is under
``1e-6``. The arms are correctly specified only (plan 5.1, "What the arms show"). The
study's claim, the nested composition and the node-wise representers, is stated for them,
and its ``limits`` name the GLMs it fitted, as information.

**Calibration family** (K = 6): A-both and D-both on ``s11``, ``d`` and ``contrast`` at
n = 2,000, read on the control-variate leg of plan 5.1 (``phi_0`` of law RL by enumeration over
``(A1, L1, C2, A2)`` and quadrature in ``W``). **Bias**: every arm, estimand and rung
(``regimen_bias``, standardized bias within 0.25 SD). **Reported**: D-both's mean SE over
A-both's on shared draws, per rung and estimand.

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

**Comparator.** RieszCML 892c9b0's two-stage composed curve on A-both's static ``s11`` mean at
n = 2,000, the primary scenario, pending until the local R run (``pending_reference``). The
shipped ``LTMLE`` parity is exact (T-PAR-L) and is not repeated here.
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


#: Feature maps by the learner's input layout.
FEATURES: Final[dict[str, Callable[[np.ndarray], np.ndarray]]] = {
    # Node 2's outcome regression on the followers, X = (W, L1): (1, W, L1, 1(W > 0)).
    # Correct for every regimen: Q_2(W, d1(W), L1, d2(W, L1)) is logistic in these.
    "outcome": lambda X: np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1], _jump(X[:, 0])]),
    # Node 1's pseudo-outcome regression, X = (W,): a cubic on each side of the jump.
    "pseudo": lambda X: np.column_stack(
        [X[:, 0] ** k for k in range(4)] + [_jump(X[:, 0]) * X[:, 0] ** k for k in range(4)]
    ),
    # Every mechanism factor: main terms of its history, which are the law's.
    "mechanism": lambda X: np.column_stack([np.ones(len(X)), X]),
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
    """

    name: str
    representer: str

    @property
    def direct(self) -> bool:
        """Whether the representer is learned."""
        return self.representer == "direct"


ARMS: Final[dict[str, Arm]] = {
    arm.name: arm for arm in (Arm("A-both", "analytic"), Arm("D-both", "direct"))
}
LADDER_ARMS: Final[tuple[str, ...]] = tuple(ARMS)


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
        "outcome_learner": RegimenGLM("outcome"),
        "pseudo_learner": PseudoGLM(),
        "n_folds": tools.N_FOLDS,
        "random_state": seed,
        "simultaneous": False,
    }
    if arm.direct:
        kwargs["representer"] = DirectRiesz()
    else:
        kwargs["representer"] = AnalyticRepresenter()
        kwargs["treatment_learner"] = RegimenGLM("mechanism")
        kwargs["censoring_learner"] = RegimenGLM("mechanism")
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
#: The plug-in-only SE over the efficient SD of the contrast at the law: the design test
#: recomputes it and requires it far below the band.
PLUGIN_ONLY_CEILING: Final = 0.5

#: Replications of every property cell, sized from the pilot: the seed-averaged study reading
#: (the 24 bias cells jointly times the calibration family) is 0.968 at 3,200 and 0.939 at
#: 2,800, so the sized R equals the floor of 3,200 (plan 5.1). D-both on ``d`` binds the
#: calibration family (control-variate ratio 0.962). ``test_riesz_regimen_design`` recomputes
#: it.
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
            for arm in LADDER_ARMS
            for e in CALIBRATION_ESTIMANDS
        ),
        cell("C-invalid", CONTROL_ESTIMAND, CALIBRATION_N, "plugin_only_control"),
    ),
    "regimen_bias": tuple(
        cell(arm, e, n) for arm in LADDER_ARMS for e in ESTIMANDS for n in LADDER
    ),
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
    pending_reference="RieszCML 892c9b0",
    comparison="matching implementation",
    pending_reason=(
        "The RieszCML two-stage composed curve on A-both's static mean runs in the local R "
        "queue after every merge-gating Python item (R1 plan 5.6)."
    ),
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
    "arms": {name: {"representer": arm.representer} for name, arm in ARMS.items()},
    "glms": (
        "unpenalized logistic regression by Newton: node-2 outcome on (1, W, L1, 1(W > 0)); "
        "node-1 pseudo-outcome quasi-binomial on a cubic in W each side of 0; mechanisms on "
        "main terms"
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
