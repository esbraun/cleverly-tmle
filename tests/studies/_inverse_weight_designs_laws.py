r"""The laws of X132 Part C's design pilot (plan C sections 2.6 and 5.2, plans repository).

Each law draws one sample of a survey design whose inverse-weight calibration and balance bands
the pilot reads at the truth, so every member and band is under its null.

- :func:`replicate_draw`: a stratified cluster sample with replicate weights of type ``JKn``,
  ``bootstrap`` (Rao-Wu) or ``BRR``. Each stratum's PSUs share a level ``Z_h``, a covariate
  mean ``c`` and a random effect ``u`` in the treatment's log-odds, and units are sampled with
  a weight that tilts ``W1``. The effect ``u`` is independent of ``(W1, W2, Z)``, so the score
  :math:`g(w, z) = \int \operatorname{expit}(\eta + u)\,\phi_{0.5}(u)\,du` (Gauss-Hermite) is
  the true ``P(A = 1 | W, Z)`` and the group moments have mean zero under any weights; the
  shared ``u`` makes them dependent within a PSU, which the replicate variance must carry.
- :func:`case_control_draw`: a case-control sample of a population law with a binary outcome,
  unmatched (the prevalence known or estimated from an outside sample) or matched on ``W1``
  (one case and three controls per set). The van der Laan (2008) design weights recover the
  population, so the propensity's moments have mean zero at the true score.
- :func:`two_phase_draw`: a cohort whose ``W2`` and ``A`` are recorded on a phase-two sample
  drawn on ``(W1, Y)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.linalg import hadamard
from scipy.special import expit

#: The random effect's standard deviation in the treatment's log-odds. At 1.0 the PSU effect is
#: large enough that a replicate variance which drops the clustering (the null-form control)
#: shows its failure at the pilot's key counts.
U_SD: Final[float] = 1.0
#: Gauss-Hermite nodes of the score's integral over the random effect.
NODES: Final[int] = 40


@dataclass(frozen=True)
class ReplicateLaw:
    """One replicate design: its type, strata, PSUs per stratum and replicates (bootstrap)."""

    type: str
    strata: int
    psus: int
    replicates: int | None = None

    @property
    def nu(self) -> int:
        """The design's degrees of freedom the member should read."""
        if self.type == "BRR":
            return self.strata
        return self.strata * (self.psus - 1)


REPLICATE_LAWS: Final[dict[str, ReplicateLaw]] = {
    "rep-jkn": ReplicateLaw("JKn", 30, 2),
    "rep-boot": ReplicateLaw("bootstrap", 30, 3, 200),
    "rep-brr": ReplicateLaw("BRR", 16, 2),
}


def _probabilists() -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.hermite_e.hermegauss(NODES)
    return nodes, weights / weights.sum()


def replicate_score(linear: np.ndarray) -> np.ndarray:
    """``P(A = 1 | W, Z)``: the treatment's log-odds without ``u``, integrated over ``u``."""
    nodes, weights = _probabilists()
    return np.asarray(expit(linear[:, None] + U_SD * nodes[None, :]) @ weights, dtype=float)


def _brr(psu: np.ndarray, stratum: np.ndarray, strata: int) -> np.ndarray:
    size = 1
    while size < strata + 1:
        size *= 2
    H = hadamard(max(size, 4))[:, 1 : strata + 1]
    up = (psu % 2 == 0)[:, None] == (H[:, stratum].T > 0)
    return np.where(up, 2.0, 0.0)


def _jkn(psu: np.ndarray, stratum: np.ndarray) -> np.ndarray:
    columns = []
    for g in np.unique(psu):
        h = stratum[psu == g][0]
        n_h = np.unique(psu[stratum == h]).size
        column = np.ones(psu.size)
        column[stratum == h] = n_h / (n_h - 1)
        column[psu == g] = 0.0
        columns.append(column)
    return np.column_stack(columns)


def _bootstrap(
    psu: np.ndarray, stratum: np.ndarray, replicates: int, rng: np.random.Generator
) -> np.ndarray:
    """Rao-Wu: ``n_h - 1`` PSUs drawn with replacement, a drawn PSU's multiplier its count
    times ``n_h / (n_h - 1)``."""
    columns = np.zeros((psu.size, replicates))
    for h in np.unique(stratum):
        members = np.unique(psu[stratum == h])
        counts = np.stack(
            [
                np.bincount(rng.integers(0, members.size, members.size - 1), minlength=members.size)
                for _ in range(replicates)
            ],
            axis=1,
        )
        for j, g in enumerate(members):
            columns[psu == g] = counts[j] * members.size / (members.size - 1)
    return columns


def replicate_draw(name: str, seed: int) -> dict[str, Any]:
    """One stratified cluster sample of design ``name`` and its resolved replicate weights.

    Returns the treatment ``A``, the true score ``g``, the base weights, the covariates
    ``[W1, W2, Z]``, the resolved :class:`~cleverly.data.replicates.ReplicateWeights` and the
    expected degrees of freedom.
    """
    from cleverly import ReplicateDesign
    from cleverly.data.replicates import resolve_replicates

    law = REPLICATE_LAWS[name]
    rng = np.random.default_rng(seed)
    count = law.strata * law.psus
    sizes = rng.integers(30, 51, size=count)
    psu = np.repeat(np.arange(count), sizes)
    stratum = psu // law.psus
    z = np.linspace(-1.5, 1.5, law.strata)[stratum]
    c = rng.normal(size=count)[psu]
    u = U_SD * rng.normal(size=count)[psu]
    n = psu.size
    w1 = rng.normal(c + 0.5, 1.0)
    w2 = rng.normal(size=n)
    weights = np.exp(-0.5 * (w1 - c) + 0.125)
    linear = -0.2 + 0.5 * w1 - 0.4 * w2 + 0.3 * z
    a = rng.binomial(1, expit(linear + u)).astype(float)
    if law.type == "JKn":
        columns = _jkn(psu, stratum)
    elif law.type == "bootstrap":
        assert law.replicates is not None
        columns = _bootstrap(psu, stratum, law.replicates, rng)
    else:
        columns = _brr(psu, stratum, law.strata)
    design = ReplicateDesign(
        columns=tuple(f"r{j}" for j in range(columns.shape[1])),
        type=law.type,
        combined=False,
        strata="st",
    )
    rw = resolve_replicates(columns, weights, design, None, stratum)
    return {
        "A": a,
        "g": replicate_score(linear),
        "weights": weights,
        "matrix": np.column_stack([w1, w2, z]),
        "replicates": rw,
        "nu": law.nu,
    }


# ---- case-control -------------------------------------------------------------------------------

#: The size of the outside sample that estimates the prevalence in ``cc-estimated``. At 200
#: (with :data:`CC_EFFECT`) the prevalence term is about a third of the score's variance, so a
#: reference that drops it (the no-se controls) fails visibly.
PREVALENCE_SAMPLE: Final[int] = 200
#: The treatment's log-odds ratio in the outcome's law. A strong effect makes the weighted
#: score lean on the prevalence, so the prevalence term and the matched-weight witness bind.
CC_EFFECT: Final[float] = 2.5


def cc_propensity(w1: Any, w2: Any) -> Any:
    """``P(A = 1 | W)`` in the population."""
    return expit(-0.3 + 0.8 * np.asarray(w2, dtype=float) + 0.5 * np.asarray(w1, dtype=float))


def cc_outcome(a: Any, w1: Any, w2: Any) -> Any:
    """``P(Y = 1 | A, W)`` in the population."""
    return expit(
        -2.2
        + CC_EFFECT * np.asarray(a, dtype=float)
        + 0.6 * np.asarray(w2, dtype=float)
        + 0.5 * np.asarray(w1, dtype=float)
    )


def cc_prevalence(w1: int | None = None) -> float:
    """``q0 = P(Y = 1)``, or ``q(m) = P(Y = 1 | W1 = m)``, by quadrature."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()
    total = 0.0
    for m in (0, 1) if w1 is None else (w1,):
        e = cc_propensity(m, nodes)
        mean = e * cc_outcome(1, m, nodes) + (1.0 - e) * cc_outcome(0, m, nodes)
        total += float(weights @ mean) * (0.5 if w1 is None else 1.0)
    return total


def _population(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    w1 = rng.binomial(1, 0.5, n).astype(float)
    w2 = rng.normal(size=n)
    a = rng.binomial(1, cc_propensity(w1, w2)).astype(float)
    y = rng.binomial(1, cc_outcome(a, w1, w2)).astype(float)
    return {"W1": w1, "W2": w2, "A": a, "Y": y}


def _take(rng: np.random.Generator, keep: Any, count: int) -> dict[str, np.ndarray]:
    """``count`` population rows that satisfy ``keep``, by rejection."""
    parts: list[dict[str, np.ndarray]] = []
    found = 0
    while found < count:
        batch = _population(8 * count + 1_000, rng)
        mask = keep(batch)
        parts.append({k: v[mask] for k, v in batch.items()})
        found += int(mask.sum())
    return {k: np.concatenate([p[k] for p in parts])[:count] for k in parts[0]}


def case_control_draw(name: str, seed: int) -> dict[str, Any]:
    """One case-control sample of design ``name`` in ``cc-unmatched``, ``cc-estimated``,
    ``cc-matched``: its rows, design weights (mean one), case flags, matched sets and the
    prevalence (and its standard error) the design declares."""
    rng = np.random.default_rng(seed)
    q0 = cc_prevalence()
    if name in ("cc-unmatched", "cc-estimated"):
        cases = _take(rng, lambda b: b["Y"] == 1.0, 1_000)
        controls = _take(rng, lambda b: b["Y"] == 0.0, 1_000)
        rows = {k: np.concatenate([cases[k], controls[k]]) for k in cases}
        se = 0.0
        q = q0
        if name == "cc-estimated":
            q = float(rng.binomial(PREVALENCE_SAMPLE, q0)) / PREVALENCE_SAMPLE
            se = float(np.sqrt(q * (1.0 - q) / PREVALENCE_SAMPLE))
        case = rows["Y"] == 1.0
        n, n1 = case.size, int(case.sum())
        weights = np.where(case, n * q / n1, n * (1.0 - q) / (n - n1))
        return {**rows, "case": case, "sets": None, "prevalence": q, "se": se, "weights": weights}
    if name != "cc-matched":
        raise ValueError(name)
    sets = 500
    controls_per_set = 3
    cases = _take(rng, lambda b: b["Y"] == 1.0, sets)
    by_level = {
        m: _take(
            rng,
            lambda b, m=m: (b["Y"] == 0.0) & (b["W1"] == m),
            controls_per_set * int((cases["W1"] == m).sum()),
        )
        for m in (0.0, 1.0)
    }
    used = {0.0: 0, 1.0: 0}
    blocks: list[dict[str, np.ndarray]] = []
    for s in range(sets):
        m = float(cases["W1"][s])
        start = used[m]
        used[m] += controls_per_set
        block = {
            k: np.concatenate([cases[k][s : s + 1], v[start : used[m]]])
            for k, v in by_level[m].items()
        }
        block["set"] = np.full(1 + controls_per_set, s, dtype=np.int64)
        blocks.append(block)
    rows = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    set_codes = rows.pop("set")
    case = rows["Y"] == 1.0
    q_m = np.array([cc_prevalence(0), cc_prevalence(1)])[rows["W1"].astype(int)]
    weights = np.where(case, 1.0, (1.0 - q_m) / (q_m * controls_per_set))
    weights = weights * (case.size / weights.sum())
    return {
        **rows,
        "case": case,
        "sets": set_codes,
        "prevalence": None,
        "se": 0.0,
        "weights": weights,
    }


# ---- two-phase ----------------------------------------------------------------------------------


def two_phase_draw(n: int, seed: int) -> pd.DataFrame:
    """A cohort of ``n`` rows whose ``W2`` and ``A`` are recorded on phase two (``C = 1``),
    sampled on ``(W1, Y)``."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = 0.5 * w1 + np.sqrt(0.75) * rng.normal(size=n)
    a = rng.binomial(1, expit(-0.2 + 0.6 * w1 + 0.5 * w2))
    y = rng.binomial(1, expit(-1.0 + 0.8 * a + 0.5 * w1 + 0.6 * w2))
    c = rng.binomial(1, expit(-1.0 + 1.5 * y + 0.5 * w1))
    return pd.DataFrame(
        {
            "W1": w1,
            "W2": np.where(c == 1, w2, np.nan),
            "A": np.where(c == 1, a, np.nan).astype(float),
            "Y": y.astype(float),
            "C": c.astype(float),
        }
    )


__all__ = [
    "REPLICATE_LAWS",
    "case_control_draw",
    "cc_prevalence",
    "replicate_draw",
    "two_phase_draw",
]
