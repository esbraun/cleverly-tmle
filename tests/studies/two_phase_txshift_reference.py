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
``txshift`` takes one logistic step of ``pi`` along ``E[D | V] / pi`` per loop pass, refluctuates
its first-pass ``Q`` at ``C / pi*``, and stops when ``|P_n D| <= sd(D) / (sqrt(n) max(10, log n))``.
Their difference is second order: ``O_P(1 / n)`` from the products of the ``pi`` and ``Q``
differences, plus the two stopping residuals, each a tenth of a standard error or less.  The
record's matching-implementation margins carry the verdict; the per-draw agreement
(``|psi_txshift - psi| / SE`` and the standard-error ratio) is reported.

**Mutations** (declared, a smoke step each; ``CLEVERLY_X7_MUTATION``):

``complete_case``
    ``txshift`` on the phase-two rows alone, with no sampling correction: the complete-case
    limit, whose bias on this law is exact (``COMPLETE_CASE_BIAS``) and several standard errors
    at ``n = 4,000``, so the paired difference must fail.
``no_augmentation``
    ``ipcw_efficiency=FALSE``: the reweighted IPCW-TMLE, which keeps the estimand and loses the
    augmentation, so its standard error must exceed the subject's by about the law's ratio
    ``PARAMETRIC_SE_RATIO`` on every draw.

The runner brief (plans ``rows/X7/S3-txshift-brief.md``) runs each mutation as a
``--reference-prefix`` smoke and reads the paired rows.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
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
MUTATIONS = {"none": 0, "complete_case": 1, "no_augmentation": 2}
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
    out = pd.concat([out, densities(frame), polynomial(frame)], axis=1)
    out["design__mutation"] = mutation()
    return out


def sample(
    record: StudyRecord, scenario: str, n: int, replicate: int, labels: tuple[str, ...]
) -> ReferenceSample:
    """The R ``txshift`` input of one paired replicate, from ``record``'s seed stream."""
    if scenario != FAMILY:
        raise KeyError(f"the txshift comparator pairs {FAMILY!r} only, not {scenario!r}")
    frame = law.draw(scenario, n, replicate_seed(record, scenario, replicate))
    return ReferenceSample(columns(frame), dict.fromkeys(labels, law.TRUTH[scenario]))


#: The agreement this pairing reports, declared before any R run from the NumPy mirror's sweep
#: of all 1,200 paired draws (largest ``|psi_txshift - psi| / SE`` 0.21, standard-error ratio
#: 0.957 to 1.040): every draw within these bounds, in both arms.
AGREEMENT_BOUND = 0.5
SE_RATIO_BAND = (0.9, 1.1)
#: What each smoke reads (plans ``rows/X7/S3-txshift-brief.md``, stage 1).
SMOKE_READINGS = {
    "none": "every draw: |difference| / SE <= 0.5 and SE ratio in [0.9, 1.1]",
    "complete_case": "every draw: |difference| / SE >= 5",
    "no_augmentation": "every draw: SE ratio >= 1.3",
}


def agreement(rows: pd.DataFrame, subject: str) -> pd.DataFrame:
    """Per arm: the paired draws, the largest ``|difference| / SE`` and the SE ratio range.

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


if __name__ == "__main__":  # pragma: no cover - the runner brief's reading of a smoke
    import sys

    from tests.studies import two_phase_tmle

    frame = pd.read_parquet(sys.argv[1])
    print(agreement(frame, two_phase_tmle.STUDY.implementation).to_string(index=False))
