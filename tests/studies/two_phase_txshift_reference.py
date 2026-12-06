r"""The R ``txshift`` comparator inputs of ``two-phase-tmle``, from a seed alone (X7 study S3).

A reference-only run (``tests/canonical/two_phase_tmle/regenerate.py --reference-only``)
re-draws each paired replicate of the shift family from its seed and hands R everything the
comparator needs.  Nothing here fits ``cleverly``.

**What pairs.**  Two of the gated record's arms on the shift family, ``augmented_declared`` and
``augmented_parametric``, against R ``txshift`` 0.4.0's augmented (IPCW-efficient) TMLE of the
same additive shift :data:`~tests.studies._two_phase_tmle_law.DELTA`.  Both sides read the same
nuisances wherever ``txshift`` can be handed them, so that the pairing reads the targeting and
the two-phase augmentation rather than two learners:

``pi__declared``, ``pi__parametric``
    The sampling probability each arm starts from, on every cohort row: the law's ``pi``, or the
    subject's sampling model (an unpenalised logistic regression of ``C`` on
    ``V = (W1, W2, W3, Y)``, as ``_flat()``), each clipped to the subject's bounds
    ``[5 / (sqrt(n) log n), 1 - 1e-6]`` (``two_phase.sampling_lower_bound``).  ``txshift`` takes
    it through ``samp_fit_ext``.
``g__down``, ``g__no``, ``g__up``, ``g__upup``
    The law's dose density ``A | W ~ N(2 (W2 + W3), 1)`` at ``A - delta``, ``A``, ``A + delta``
    and ``A + 2 delta`` on phase-two rows, through ``gn_exp_fit_ext``.  ``txshift`` reads only
    their ratios, after flooring the density at ``A`` to ``max(1 / n_2, 0.01)``
    (``est_Hn``, ``bound_propensity``); the subject floors no density on this law.  Every
    column is multiplied by one constant per replicate, ``1 / min(g(A | W))``, so the floor never
    binds and every ratio is unchanged.  The subject reads the same density on its 320-bin grid
    (:class:`~tests.studies._two_phase_tmle_law.OracleDoseDensity`); the grid moves a ratio by
    a relative ``1e-4`` or less, inside the agreement this pairing reports.
``V__*``
    The eleven distinct columns of the degree-2 polynomial in ``V`` (the binary squares equal
    their columns), whose linear span is the subject's ``phase_one_learner``
    (``PolynomialFeatures(2)`` then least squares).  ``txshift``'s ``eif_reg_type="glm"`` regresses
    the full-data curve on ``V``'s columns linearly among phase-two rows, unweighted, which is
    then the same fit.
The outcome regression is ``txshift``'s own ``glm`` route with ``Y ~ A + W1 + W2 + W3`` at
weights ``C / pi``: the subject's ``LogisticRegression(C=inf)`` on ``[A, W]`` in its first pass.

**Why this is a tolerance pairing, not exact parity.**  The two estimators solve the same
efficient influence curve equations (Hejazi et al. 2021, Eq. (3)) by different steps.  The subject
iterates its sampling tilt, with a constant direction, until the scores are below
``sigma / (sqrt(n) log n)``, then refits every nuisance at ``C / pi*`` in a second pass.
``txshift`` takes one logistic step of ``pi`` along ``E[D | V] / pi`` and refluctuates its
first-pass ``Q`` at ``C / pi*``; the runner reads that first loop pass (``.iter_res[1, ]``),
because the loop's later passes rescale ``Q*`` by its own range (``run_txshift.R``).  The two
solve the same equations up to their residuals: the subject's below its tolerance, ``txshift``'s
first-pass residual second order in the ``pi`` step.  Their difference is ``O_P(1 / n)`` from the
products of the ``pi`` and ``Q`` differences plus those residuals; the mirror's sweep put it at
0.21 standard errors or less on every draw.

**Verdict.**  The per-draw agreement, :data:`AGREEMENT_BOUND` and :data:`SE_RATIO_BAND` on every
paired draw, declared from that sweep, is the failing verdict.  The record's matching-
implementation margins are read as for any reference, but they cannot fail on a targeting error
that scatters the estimate without biasing it (the outcome model is correct), which per-draw
agreement catches.

**Mutations** (declared, a smoke step each; ``CLEVERLY_X7_MUTATION``):

``complete_case``
    ``txshift`` on the phase-two rows alone, with no sampling correction: the complete-case
    limit, whose bias on this law is exact (``COMPLETE_CASE_BIAS``) and 13 to 18 standard errors
    at ``n = 4,000``.
``no_augmentation``
    ``ipcw_efficiency=FALSE``: the reweighted IPCW-TMLE, which keeps the estimand and loses the
    augmentation.  Its standard error exceeds the subject's by the efficiency ratio (1.66 on this
    law) times ``sqrt(n / n_2)`` from ``txshift``'s ``var / n_2`` in ``eif()``; the smoke reads
    the ratio corrected for the second factor.
``reversed_ratio``
    The densities at ``A - delta`` and ``A + delta`` swapped, so the clever covariate is the
    ratio for the opposite shift, ``g(A + delta) / g(A)``, as a sign slip in the shift would
    make it: some draw must leave the agreement (about half leave the SE band on the mirror).

The runner brief (plans ``rows/X7/S3-txshift-brief.md``) runs each mutation as a
``--reference-prefix`` smoke and reads the paired rows.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from tests.studies import _two_phase_tmle_law as law
from tests.studies.evidence.parity import ReferenceSample
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.seeds import replicate_seed

#: The family this comparator pairs, and the arms (sampling routes) it reports.
FAMILY = "shift"
ARMS = ("augmented_declared", "augmented_parametric")
#: The mutation environment variable, and the declared mutations.
MUTATION_ENV = "CLEVERLY_X7_MUTATION"
MUTATIONS = {"none": 0, "complete_case": 1, "no_augmentation": 2, "reversed_ratio": 3}
REVERSED_RATIO = 3
#: The comparator's declared environment: no mutation.
ENVIRONMENT = {MUTATION_ENV: "none"}
#: The subject's upper sampling bound (``two_phase.UPPER_BOUND``).
UPPER_BOUND = 1.0 - 1e-6
#: The phase-one columns ``V`` and the distinct degree-2 columns of their polynomial.
PHASE_ONE = ("W1", "W2", "W3", "Y")
BINARY = frozenset({"W2", "W3", "Y"})


def lower_bound(n: int) -> float:
    """The subject's default sampling bound, ``5 / (sqrt(n) log n)`` at the cohort ``n``."""
    return 5.0 / (math.sqrt(n) * math.log(n))


def polynomial(frame: pd.DataFrame) -> pd.DataFrame:
    """The distinct columns of the degree-2 polynomial in ``V``, without the constant."""
    columns: dict[str, np.ndarray] = {
        f"V__{name}": frame[name].to_numpy(dtype=float) for name in PHASE_ONE
    }
    for i, left in enumerate(PHASE_ONE):
        for right in PHASE_ONE[i:]:
            if left == right and left in BINARY:
                continue  # a binary square is its own column
            product = frame[left].to_numpy(dtype=float) * frame[right].to_numpy(dtype=float)
            columns[f"V__{left}{right}"] = product
    return pd.DataFrame(columns, index=frame.index)


def sampling(frame: pd.DataFrame, route: str) -> np.ndarray:
    """The bounded sampling probability one arm starts from, on every cohort row."""
    if route == "declared":
        pi = frame["pi"].to_numpy(dtype=float)
    elif route == "parametric":
        design = frame.loc[:, list(PHASE_ONE)].to_numpy(dtype=float)
        model = LogisticRegression(C=np.inf, max_iter=5000).fit(design, frame["C"].to_numpy())
        pi = np.clip(model.predict_proba(design)[:, 1], 0.0, 1.0)
    else:
        raise KeyError(f"no sampling route {route!r}")
    return np.clip(pi, lower_bound(len(frame)), UPPER_BOUND)


def densities(frame: pd.DataFrame) -> pd.DataFrame:
    """The law's dose density at ``A + k delta``, ``k = -1, 0, 1, 2``, scaled past the floor."""
    selected = frame["C"].to_numpy() == 1.0
    mean = law.shift_dose_mean(frame["W2"].to_numpy(), frame["W3"].to_numpy())
    dose = frame["A"].to_numpy(dtype=float)
    values = {
        name: norm.pdf(dose + k * law.DELTA - mean)
        for name, k in (("g__down", -1), ("g__no", 0), ("g__up", 1), ("g__upup", 2))
    }
    scale = 1.0 / float(np.min(values["g__no"][selected]))
    return pd.DataFrame(
        {name: np.where(selected, value * scale, np.nan) for name, value in values.items()},
        index=frame.index,
    )


def mutation() -> int:
    """The declared mutation's code, from :data:`MUTATION_ENV` (``none`` when unset)."""
    name = os.environ.get(MUTATION_ENV, "none")
    if name not in MUTATIONS:
        raise ValueError(f"{MUTATION_ENV}={name!r}; expected one of {sorted(MUTATIONS)}")
    return MUTATIONS[name]


def columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Every column R reads, from one cohort frame."""
    out = frame.loc[:, ["W1", "W2", "W3", "A", "Y", "C"]].copy()
    for route in ("declared", "parametric"):
        out[f"pi__{route}"] = sampling(frame, route)
    code = mutation()
    density = densities(frame)
    if code == REVERSED_RATIO:
        # The density at A + delta where txshift reads A - delta, and the reverse: the clever
        # covariate becomes the opposite shift's ratio, as a sign slip in the shift would make it.
        density = density.rename(columns={"g__down": "g__up", "g__up": "g__down"})
    out = pd.concat([out, density, polynomial(frame)], axis=1)
    out["design__mutation"] = code
    return out


def sample(
    record: StudyRecord, scenario: str, n: int, replicate: int, labels: tuple[str, ...]
) -> ReferenceSample:
    """The R ``txshift`` input of one paired replicate, from ``record``'s seed stream."""
    if scenario != FAMILY:
        raise KeyError(f"the txshift comparator pairs {FAMILY!r} only, not {scenario!r}")
    frame = law.draw(scenario, n, replicate_seed(record, scenario, replicate))
    return ReferenceSample(columns(frame), dict.fromkeys(labels, law.TRUTH[scenario]))


#: The agreement this pairing declares, from the NumPy mirror's sweep of all 1,200 paired draws
#: before any R run (largest ``|psi_txshift - psi| / SE`` 0.21, standard-error ratio 0.957 to
#: 1.040). It is the pairing's failing verdict: the registration change pins it in a fast-tier
#: test on the committed rows (``tests/unit/test_two_phase_txshift_reference.py``), because the
#: record's margins cannot see a targeting error that scatters the estimate without biasing it.
AGREEMENT_BOUND = 0.5
SE_RATIO_BAND = (0.9, 1.1)
#: The R run against :func:`mirror` on the same draws, in subject standard errors: what the smoke
#: reads to show that R computed what the mirror computes (``glm``'s 1e-8 deviance rule leaves
#: far less than this).
MIRROR_BOUND = 1e-3
#: What each smoke reads (plans ``rows/X7/S3-txshift-brief.md``, stage 1), besides
#: :data:`MIRROR_BOUND` on every smoke.
SMOKE_READINGS = {
    "none": "largest_standardized <= 0.5 and SE ratio in [0.9, 1.1]",
    "complete_case": "smallest_standardized >= 5",
    "no_augmentation": "corrected_ratio_min >= 1.3 (SE ratio times sqrt(n_2 / n))",
    "reversed_ratio": "largest_standardized > 0.5 or SE ratio outside [0.9, 1.1]",
}
_NEG_EPS = np.finfo(float).eps / 2  # R's .Machine$double.neg.eps


# ----------------------------------------------------------------- the NumPy mirror of txshift


def _logistic(
    design: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Weighted logistic MLE by Newton's method, the fixed point ``glm(family = binomial)`` reaches."""
    weights = np.ones(len(y)) if weights is None else weights
    offset = np.zeros(len(y)) if offset is None else offset
    beta = np.zeros(design.shape[1])
    for _ in range(100):
        mean = expit(offset + design @ beta)
        hessian = (design * (weights * mean * (1.0 - mean))[:, None]).T @ design
        step = np.linalg.solve(hessian, design.T @ (weights * (y - mean)))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12:
            break
    return beta


def _bounded(values: np.ndarray) -> np.ndarray:
    """``bound_precision``: exact 0 and 1 moved in by ``.Machine$double.neg.eps``."""
    return np.where(values == 0.0, _NEG_EPS, np.where(values == 1.0, 1.0 - _NEG_EPS, values))


def _fluctuate(y, q_no, q_up, h_no, h_shift, weights):  # type: ignore[no-untyped-def]
    offset = logit(_bounded(q_no))
    epsilon = _logistic(h_no[:, None], y, weights, offset)[0]
    return expit(offset + epsilon * h_no), expit(logit(_bounded(q_up)) + epsilon * h_shift)


def _curve(y, q_no, q_shift, h_no, weights, selected, n):  # type: ignore[no-untyped-def]
    psi = float(np.sum(weights / weights.sum() * q_shift))
    core = h_no * (y - q_no) + (q_shift - psi)
    weighted, unweighted = np.zeros(n), np.zeros(n)
    weighted[selected] = weights * core
    unweighted[selected] = core
    return psi, weighted, unweighted


def _outcome(rows, design, y, weights):  # type: ignore[no-untyped-def]
    """The weighted logistic outcome fit at the observed and the shifted dose."""
    beta = _logistic(design, y, weights)
    shifted = design.copy()
    shifted[:, 1] += law.DELTA
    return expit(design @ beta), expit(shifted @ beta)


def plug_in(frame: pd.DataFrame, route: str) -> float:
    """The untargeted plug-in under ``route``: the IPCW mean of the initial shifted fit.

    The quantity :func:`mirror`'s first pass fluctuates; ``txshift`` publishes no plug-in, so
    the targeting witness reads it from here.
    """
    selected = frame["C"].to_numpy() == 1.0
    rows = frame.loc[selected]
    y = rows["Y"].to_numpy(dtype=float)
    weights = 1.0 / rows[f"pi__{route}"].to_numpy(dtype=float)
    design = np.column_stack(
        [np.ones(len(rows)), rows["A"].to_numpy(dtype=float), rows[["W1", "W2", "W3"]].to_numpy()]
    )
    _, q_shift = _outcome(rows, design, y, weights)
    return float(np.sum(weights / weights.sum() * q_shift))


@dataclass(frozen=True)
class MirrorFit:
    """One :func:`mirror` fit.

    Parameters
    ----------
    psi : float
        The estimate the runner reports: the first loop pass on the augmented path.
    std_error : float
        Its standard error, ``sqrt(var)``.
    passes : int
        The loop passes ``txshift`` takes at ``max_iter = 10`` (0 off the augmented path).
    final_psi : float
        ``txshift``'s returned ``psi`` after those passes, the rescale defect included.
    """

    psi: float
    std_error: float
    passes: int
    final_psi: float


def mirror(frame: pd.DataFrame, route: str, mutation_code: int | None = None) -> MirrorFit:
    """``txshift`` 0.4.0 on one replicate's R columns, in NumPy, as ``run_txshift.R`` calls it.

    ``tmle_txshift``, ``ipcw_eif_update``, ``fit_fluctuation``, ``eif`` and ``est_Hn`` with the
    standard fluctuation and ``eif_reg_type = "glm"``, reading only the columns R reads.  The
    mutation comes from the frame's ``design__mutation`` unless ``mutation_code`` is given.
    """
    code = int(frame["design__mutation"].iloc[0]) if mutation_code is None else mutation_code
    if code == MUTATIONS["complete_case"]:
        frame = frame.loc[frame["C"] == 1.0].assign(C=1.0, **{f"pi__{route}": 1.0})
    n = len(frame)
    selected = frame["C"].to_numpy() == 1.0
    indicator = frame["C"].to_numpy(dtype=float)
    pi = frame[f"pi__{route}"].to_numpy(dtype=float)
    rows = frame.loc[selected]
    y = rows["Y"].to_numpy(dtype=float)
    design = np.column_stack(
        [np.ones(len(rows)), rows["A"].to_numpy(dtype=float), rows[["W1", "W2", "W3"]].to_numpy()]
    )
    weights = (indicator / pi)[selected]
    q = _outcome(rows, design, y, weights)
    g_no = np.maximum(rows["g__no"].to_numpy(), max(1.0 / len(rows), 0.01))
    h_no = rows["g__down"].to_numpy() / g_no + (rows["g__up"].to_numpy() == 0.0)
    h_shift = g_no / rows["g__up"].to_numpy()
    if code in (MUTATIONS["complete_case"], MUTATIONS["no_augmentation"]):
        q_no, q_shift = _fluctuate(y, *q, h_no, h_shift, weights)
        psi, weighted, _ = _curve(y, q_no, q_shift, h_no, weights, selected, n)
        # eif(): var(eif) / length(Y), with Y the phase-two rows only.
        std_error = math.sqrt(np.var(weighted, ddof=1) / len(y))
        return MirrorFit(psi, std_error, 0, psi)
    basis = np.column_stack([np.ones(n), frame.filter(regex="^V__").to_numpy(dtype=float)])
    current, sampling = pi.copy(), indicator / pi
    mean, tolerance, passes = math.inf, 1.0 / n, 0
    first: tuple[float, float] | None = None
    while abs(mean) > tolerance and passes <= 10:
        passes += 1
        q_no, q_shift = _fluctuate(y, *q, h_no, h_shift, sampling[selected])
        _, _, unweighted = _curve(y, q_no, q_shift, h_no, sampling[selected], selected, n)
        coefficients, *_ = np.linalg.lstsq(basis[selected], unweighted[selected], rcond=None)
        predicted = basis @ coefficients
        offset = logit(_bounded(current))
        covariate = predicted / _bounded(current)
        step = _logistic(covariate[:, None], indicator, None, offset)[0]
        updated = expit(offset + step * covariate)
        component = (indicator - updated) / updated * predicted
        sampling = indicator / updated
        q_no, q_shift = _fluctuate(y, *q, h_no, h_shift, sampling[selected])
        psi, weighted, _ = _curve(y, q_no, q_shift, h_no, sampling[selected], selected, n)
        # The loop's defect: Q* rescaled by its own range, not the outcome's.
        q = tuple((v - v.min()) / (v.max() - v.min()) for v in (q_no, q_shift))
        current = updated
        influence = weighted - component
        mean = float(influence.mean())
        variance = float(np.var(influence, ddof=1)) / n
        tolerance = math.sqrt(variance) / max(10.0, math.log(n))
        if first is None:
            first = (psi, math.sqrt(variance))
    # txshift's convergence table has 10 rows: an eleventh pass errors there.
    assert first is not None and passes <= 10, passes
    return MirrorFit(first[0], first[1], passes, psi)


# ----------------------------------------------------------------- readings


def agreement(rows: pd.DataFrame, subject: str) -> pd.DataFrame:
    """Per paired cell: the draws, ``|difference| / SE`` extremes and the SE ratio range.

    ``rows`` is a ``replicates.parquet`` with the subject's and ``txshift``'s rows; the standard
    error in the denominator is the subject's.
    """
    shift = rows.loc[rows["scenario"] == FAMILY]
    wide = shift.pivot_table(
        index=["estimand", "replicate"], columns="implementation", values=["estimate", "std_error"]
    ).dropna()
    standardized = (wide[("estimate", "txshift")] - wide[("estimate", subject)]) / wide[
        ("std_error", subject)
    ]
    ratio = wide[("std_error", "txshift")] / wide[("std_error", subject)]
    table = pd.DataFrame({"standardized": standardized, "ratio": ratio}).reset_index()
    return (
        table.groupby("estimand")
        .agg(
            paired=("replicate", "size"),
            largest_standardized=("standardized", lambda v: float(np.max(np.abs(v)))),
            smallest_standardized=("standardized", lambda v: float(np.min(np.abs(v)))),
            ratio_min=("ratio", "min"),
            ratio_max=("ratio", "max"),
        )
        .reset_index()
    )


def mirror_check(rows: pd.DataFrame, record: StudyRecord, labels: tuple[str, ...]) -> pd.DataFrame:
    """Per paired cell: the R rows against :func:`mirror` on the same re-drawn replicates.

    Reads the mutation from :data:`MUTATION_ENV`, as the run did.  Also reports the
    ``no_augmentation`` reading's corrected SE ratio, ``txshift``'s SE times
    ``sqrt(n_2 / n)``, which undoes its ``var / n_2`` and leaves the efficiency loss alone.
    """
    reference = rows.loc[(rows["scenario"] == FAMILY) & (rows["implementation"] == "txshift")]
    subject = rows.loc[
        (rows["scenario"] == FAMILY) & (rows["implementation"] == record.implementation)
    ]
    subject = subject.set_index(["replicate", "estimand"])
    out = []
    for replicate in sorted(reference["replicate"].unique()):
        n = int(reference.loc[reference["replicate"] == replicate, "n"].iloc[0])
        frame = sample(record, FAMILY, n, int(replicate), labels).frame
        share = float(frame["C"].mean())
        for arm, label in zip(ARMS, labels, strict=True):
            r_row = reference.loc[
                (reference["replicate"] == replicate) & (reference["estimand"] == label)
            ]
            if r_row.empty:
                continue
            fitted = mirror(frame, arm.removeprefix("augmented_"))
            scale = float(subject.loc[(replicate, label), "std_error"])
            out.append(
                {
                    "estimand": label,
                    "estimate_gap": abs(float(r_row["estimate"].iloc[0]) - fitted.psi) / scale,
                    "se_gap": abs(float(r_row["std_error"].iloc[0]) - fitted.std_error) / scale,
                    "corrected_ratio": float(r_row["std_error"].iloc[0]) * math.sqrt(share) / scale,
                }
            )
    table = pd.DataFrame(out)
    return (
        table.groupby("estimand")
        .agg(
            mirror_estimate_gap=("estimate_gap", "max"),
            mirror_se_gap=("se_gap", "max"),
            corrected_ratio_min=("corrected_ratio", "min"),
        )
        .reset_index()
    )


if __name__ == "__main__":  # pragma: no cover - the runner brief's reading of a smoke or run
    import sys

    from tests.studies import two_phase_tmle

    replicates = pd.read_parquet(sys.argv[1])
    print(agreement(replicates, two_phase_tmle.STUDY.implementation).to_string(index=False))
    labels = tuple(two_phase_tmle.label(arm, FAMILY) for arm in ARMS)
    print(mirror_check(replicates, two_phase_tmle.STUDY, labels).to_string(index=False))
