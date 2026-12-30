r"""The laws, fits and exact truths of ``replicate-thin-projections`` (X336).

A sample has 80 sampling units of 25 rows. The thin feature ``V`` is 1 on rows of a few units, which
are drawn at random with their rows, never from the outcome's noise. Treatment is Bernoulli with a
declared probability. ``W ~ N(0, 1)`` and ``X ~ U(-1, 1)``.

* *Point*: ``Y = 0.5 W + 0.3 X + 0.2 V + A (0.4 + 0.5 V + 0.6 X + 2 W + U) + e``, with ``A``
  Bernoulli(:data:`TREATED`) and ``U ~ N(0, 0.5^2)`` one draw a unit.
* *Longitudinal*: ``L = 0.4 A1 + 0.4 W + N(0, 1)`` and
  ``Y = 0.4 W + 0.4 L + 0.2 V + (A1 + A2) (0.3 + 0.3 V + 0.3 W + U) + e``, with fair treatments and
  ``U ~ N(0, 0.2^2)``.

``U`` makes the rows of a unit dependent through the effect of treatment. ``W`` and ``U`` are in no
basis, so the projection's own piece of the influence curve does not vanish at the truth.

**Designs.** Units ``2h`` and ``2h + 1`` are a stratum of two under JKn and balanced repeated replication
(64 half samples of a Hadamard matrix, for 40 strata), and units ``4h`` to ``4h + 3`` a stratum of four
under the bootstrap, which draws three units of each stratum with replacement, 200 times and anew for
each sample. The weights are 1, or lognormal and independent of everything else.

The truths are exact. ``W``, ``X`` and ``U`` have mean 0 and are independent of ``V``, so a contrast is
linear in ``V`` and ``X``, and each coefficient is read off the law. The risk difference of a score reads
the share of rows with ``V = 1``, which every sample of a law has exactly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.linalg import hadamard

from cleverly import CausalStudy, ConditionalContrast, PointTreatment, ReplicateDesign
from cleverly.bases import Linear, Modifiers
from cleverly.data import CausalData
from cleverly.effect_modification import EffectModification
from cleverly.estimators import TMLE
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, LongitudinalData
from cleverly.msm import MSM
from tests.studies.fold_floor import few_folds_allowed
from tests.studies.projection_thin_cells_law import TermsRegressor

UNITS: Final[int] = 80
PER_UNIT: Final[int] = 25
ROWS: Final[int] = UNITS * PER_UNIT
N_FOLDS: Final[int] = 5
TREATED: Final[float] = 0.4
SHARED: Final[float] = 0.5
SHARED_LONG: Final[float] = 0.2
LOG_WEIGHT_SD: Final[float] = 0.4
HALF_SAMPLES: Final[int] = 64
BOOTSTRAP: Final[int] = 200
#: Bounds far outside every outcome, which a cross-fitted fit asks for.
BOUNDS: Final[tuple[float, float]] = (-24.0, 24.0)

#: 55 rows in seven units, 54 in the six units of three strata, 90 in nine units, and 12 of the 25
#: rows of every unit.
SEVEN: Final[tuple[int, ...]] = (10, 10, 9, 8, 7, 6, 5)
FILLED: Final[tuple[int, ...]] = (9,) * 6
NINE: Final[tuple[int, ...]] = (10,) * 9
EVERY: Final[tuple[int, ...]] = (12,) * UNITS

FAMILIES: Final[tuple[str, ...]] = ("projection", "msm", "ltmle", "score")
DESIGNS: Final[tuple[str, ...]] = ("JK1", "JKn", "BRR", "bootstrap", "none")
VARIANCES: Final[tuple[str, ...]] = ("linearized", "refit", "jackknife")


@dataclass(frozen=True)
class Law:
    """What one fit set draws and fits.

    Parameters
    ----------
    family : {"projection", "msm", "ltmle", "score"}
        The estimator and its target.
    design : {"JK1", "JKn", "BRR", "bootstrap", "none"}
        The replicate-weight design, ``"none"`` for a clustered fit.
    thin : tuple of int
        The rows with ``V = 1`` in each unit that holds one.
    fills : bool
        Whether those units fill whole strata of two.
    weighted : bool
        Whether the full-sample weights are lognormal.
    terms : tuple of str
        The features of a point projection.
    variance : {"linearized", "refit", "jackknife"}
        How the fit reads its variance.
    """

    family: str
    design: str
    thin: tuple[int, ...]
    fills: bool = False
    weighted: bool = False
    terms: tuple[str, ...] = ("V",)
    variance: str = "linearized"

    @property
    def rows(self) -> int:
        """The rows of one sample."""
        return ROWS

    @property
    def share(self) -> float:
        """The share of rows with ``V = 1``."""
        return sum(self.thin) / ROWS


# ---- the draws -----------------------------------------------------------------------------------


def feature(law: Law, rng: np.random.Generator) -> np.ndarray:
    """``V``: the units that hold it, then their rows."""
    held = len(law.thin)
    if law.fills:
        strata = rng.permutation(UNITS // 2)[: held // 2]
        chosen = (2 * strata[:, None] + np.arange(2)).ravel()
    else:
        chosen = rng.permutation(UNITS)[:held]
    out = np.zeros(ROWS)
    for unit, count in zip(chosen, law.thin, strict=True):
        out[PER_UNIT * unit + rng.permutation(PER_UNIT)[:count]] = 1.0
    return out


def multipliers(design: str, rng: np.random.Generator) -> np.ndarray:
    """The ``(units, replicates)`` multipliers of a design."""
    unit = np.arange(UNITS)
    if design == "JK1":
        return np.where(np.eye(UNITS) > 0.0, 0.0, UNITS / (UNITS - 1))
    stratum = unit // 2
    if design == "JKn":
        own = stratum[:, None] == stratum
        return np.where(np.eye(UNITS) > 0.0, 0.0, np.where(own, 2.0, 1.0))
    if design == "BRR":
        half = hadamard(HALF_SAMPLES)[:, 1 : UNITS // 2 + 1][:, stratum].T > 0
        return np.where((unit % 2 == 0)[:, None] == half, 2.0, 0.0)
    drawn = rng.multinomial(3, [0.25] * 4, size=(UNITS // 4, BOOTSTRAP))
    return np.asarray(drawn.transpose(0, 2, 1).reshape(UNITS, BOOTSTRAP) * 4.0 / 3.0)


def replicate_design(design: str, count: int) -> ReplicateDesign:
    """The declaration of the replicate columns that :func:`draw` adds."""
    settings: dict[str, Any] = {"type": design}
    if design in ("JKn", "BRR"):
        settings["strata"] = "pair"
    elif design == "bootstrap":
        settings["strata"] = "four"
    return ReplicateDesign(columns=_columns(count), **settings)


def _columns(count: int) -> tuple[str, ...]:
    return tuple(f"rep{j}" for j in range(count))


def draw(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    """One sample of the law, with its weights and replicate weights."""
    psu = np.repeat(np.arange(UNITS), PER_UNIT)
    v, w = feature(law, rng), rng.normal(size=ROWS)
    shared, noise = rng.normal(size=UNITS)[psu], rng.normal(size=ROWS)
    if law.family == "ltmle":
        a1, a2 = (rng.random((2, ROWS)) < 0.5).astype(float)
        later = 0.4 * a1 + 0.4 * w + rng.normal(size=ROWS)
        effect = 0.3 + 0.3 * v + 0.3 * w + SHARED_LONG * shared
        y = 0.4 * w + 0.4 * later + 0.2 * v + (a1 + a2) * effect + noise
        frame = pd.DataFrame({"W": w, "V": v, "A1": a1, "L": later, "A2": a2, "Y": y})
    else:
        x, a = rng.uniform(-1.0, 1.0, ROWS), (rng.random(ROWS) < TREATED).astype(int)
        effect = 0.4 + 0.5 * v + 0.6 * x + 2.0 * w + SHARED * shared
        y = 0.5 * w + 0.3 * x + 0.2 * v + a * effect + noise
        frame = pd.DataFrame({"Y": y, "A": a, "W": w, "V": v, "X": x})
        frame["p0"], frame["p1"] = 1.0 - TREATED, TREATED
    frame["psu"], frame["pair"], frame["four"] = psu, psu // 2, psu // 4
    if law.design == "none":
        return frame
    weight = rng.lognormal(0.0, LOG_WEIGHT_SD, ROWS) if law.weighted else np.ones(ROWS)
    replicated = multipliers(law.design, rng)[psu] * weight[:, None]
    held = pd.DataFrame(replicated, columns=list(_columns(replicated.shape[1])))
    return pd.concat([frame.assign(wt=weight), held], axis=1)


# ---- the fits ------------------------------------------------------------------------------------


@few_folds_allowed()
def fit(law: Law, frame: pd.DataFrame) -> Any:
    """The declared fit of one sample, with its warnings raised to the caller."""
    return {"projection": _point, "msm": _point, "ltmle": _longitudinal, "score": _score}[
        law.family
    ](law, frame)


def _roles(law: Law, frame: pd.DataFrame) -> dict[str, Any]:
    if law.design == "none":
        return {"id": "psu"}
    count = sum(str(name).startswith("rep") for name in frame)
    return {"weights": "wt", "replicates": replicate_design(law.design, count)}


#: The three covariates enter each arm's regression, which holds every term of the law.
_POINT: Final[Mapping[str, Any]] = {
    "outcome_learner": GLM(),
    "treatment_learner": GLM(),
    "outcome_by_arm": True,
    "random_state": 1,
}
_MECHANISM: Final[Mapping[str, Any]] = {
    "treatment_probabilities": {0: "p0", 1: "p1"},
    "mechanism_law": "target",
}


def _point(law: Law, frame: pd.DataFrame) -> Any:
    settings: dict[str, Any] = {"simultaneous": False}
    if law.variance == "refit":
        settings |= {"replicate_variance": "refit", "cross_fit": False}
    else:
        settings |= {"n_folds": N_FOLDS, "q_bounds": BOUNDS}
    if law.variance == "jackknife":
        settings["cluster_variance"] = "jackknife"
    if law.family == "msm":
        settings |= {"msm": MSM.linear(modifiers=["V"]), "estimands": ["msm"]}
    else:
        names = list(law.terms)
        settings["effect_modification"] = EffectModification(
            Linear(names), Modifiers(names), "difference"
        )
    roles = _roles(law, frame) | dict(_MECHANISM)
    if law.design == "none":
        # A clustered fit has no weights, and so no target population to name.
        del roles["mechanism_law"]
    data = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=["W", "V", "X"], **roles
    )
    return TMLE(**_POINT, **settings).fit(data).single()


def _score(law: Law, frame: pd.DataFrame) -> Any:
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W", "V", "X"),
            **_roles(law, frame),
            **_MECHANISM,
        ),
    )
    effect = study.identify(ConditionalContrast(Modifiers(["V"]), model=Linear(["V"])))
    return effect.assess_score(
        "V",
        computed_from=["V"],
        score_kind="external",
        n_folds=N_FOLDS,
        q_bounds=BOUNDS,
        **_POINT,
    )


def regimen_model() -> MSM:
    """The working model on the regimen, V and their product."""

    def design(label: Any, horizon: Any, history: Any) -> np.ndarray:
        v = np.asarray(history["V"], dtype=float)
        d = float(label == "always")
        return np.column_stack([np.ones(v.size), np.full(v.size, d), v, d * v])

    return MSM(design=design, terms=("1", "d", "V", "d:V"), design_kind="known")


def _longitudinal(law: Law, frame: pd.DataFrame) -> Any:
    data = LongitudinalData.from_frame(
        frame,
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W", "V"],
        time_varying=[[], ["L"]],
        treatment_probabilities=np.full((ROWS, 2), 0.5),
        **_roles(law, frame),
    )
    return LTMLE(
        {"never": 0, "always": 1},
        msm=regimen_model(),
        # Among the followers of one regimen the law is linear in (W, V, L).
        outcome_learner=TermsRegressor(),
        pseudo_learner=TermsRegressor(),
        treatment_learner=GLM(),
        n_folds=N_FOLDS,
        random_state=1,
        simultaneous=False,
        q_bounds=BOUNDS,
    ).fit(data)


# ---- the exact truths ----------------------------------------------------------------------------


def truths(law: Law) -> Mapping[str, float]:
    """The estimands of the law by the study's short names, in the order the fit reports them."""
    if law.family == "projection":
        return {name: {"one": 0.4, "V": 0.5, "X": 0.6}[name] for name in ("one", *law.terms)}
    if law.family == "msm":
        return {"one": 0.0, "a": 0.4, "V": 0.2, "a_V": 0.5}
    if law.family == "ltmle":
        # Two doses of 0.3 + 0.3 V, and 0.4 of the 0.4 that A1 adds to L.
        return {"one": 0.0, "d": 0.76, "V": 0.2, "d_V": 0.6}
    # E[S^2 - 2 S tau(V)] + E[tau]^2 with S = V and tau(V) = 0.4 + 0.5 V.
    p = law.share
    risk = p - 2.0 * p * 0.9 + (0.4 + 0.5 * p) ** 2
    return {"risk": risk, "one": 0.4, "V": 0.5}
