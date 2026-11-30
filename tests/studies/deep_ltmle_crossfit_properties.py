r"""Property families of ``deep-ltmle-crossfit`` (X94 part (c), study S-c).

One family, ``interval_calibration``, with one cell per target of
:data:`~tests.studies.deep_ltmle_crossfit.TARGETS` and per arm.  Every arm fits each draw at
n = 2,000 with the same outer folds, and the arms that read a network share J's
(:func:`~tests.studies.deep_ltmle_crossfit.shared_networks`).

=====================  =====  =========================================================
cell kind              arm    rule
=====================  =====  =========================================================
``joint_default``      J      positive: the shared calibration rule on the 99% intervals
                              of the SE ratio and the coverage
``joint_declared``     K      positive: the same rule
``shipped_declared``   K0     diagnostic: published, no verdict (the red-cell diagnosis)
``wrong_treatment``    M      diagnostic: published, no verdict
``observed_pass_       X1     control where the pilot gates it (:data:`X_GATED`): the upper
control``                     99% bound of the coverage below the calibration band.
                              Diagnostic elsewhere
``shifted_read_        X2     as X1
control``
``observed_pass_k_     XK1    as X1, on K
control``
``shifted_read_k_      XK2    as X1, on K
control``
=====================  =====  =========================================================

Every row also carries the fit's warnings by kind
(:data:`~tests.studies.deep_ltmle_crossfit.WARNING_COLUMNS`).

**The paired shift.**  X94 plan 5.1 gates each mutation first on its paired shift against its
host, ``|mean(X - host)| > c * MCSE``, and second on its coverage.  The shared framework has no
paired family that reads another arm as its reference, so the declared run's verdicts gate the
coverage rule (:data:`~tests.studies.deep_ltmle_crossfit.X_GATED`), and the design test gates
the shift: it reads ``property-replicates.parquet`` and requires the declared sign and size at
every pair of :data:`~tests.studies.deep_ltmle_crossfit.SHIFT_GATED`, which the pilot selects
(:func:`tests.studies.deep_ltmle_crossfit_pilot.select_gates`).

**Shards.**  :func:`shard_payloads` splits the replicates into contiguous blocks, one per shard of
a split run (``tests/canonical/deep_ltmle_crossfit/regenerate.py --shard i/k``).

**Streams.**  Replicate ``r`` draws ``stream_seed(STUDY, "property_sample", r)`` and fits with
outer folds and the network seed ``stream_seed(STUDY, "property_fit", r)``.  The pilot draws
from ``stream_seed(STUDY, "pilot", ...)``, disjoint from both (the architecture invariant "Keep
feature selection separate from statistical certification").
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from scipy.stats import norm

from tests.parallel import STUDY_JOBS
from tests.studies import deep_ltmle_crossfit as study
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell, replicate_row
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    calibration_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
FAMILY = "interval_calibration"
N = study.PRIMARY_N
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: Each arm's cell kind.
KIND: dict[str, str] = {
    "J": "joint_default",
    "K": "joint_declared",
    "K0": "shipped_declared",
    "M": "wrong_treatment",
    "X1": "observed_pass_control",
    "X2": "shifted_read_control",
    "XK1": "observed_pass_k_control",
    "XK2": "shifted_read_k_control",
}
POSITIVE_KINDS = (KIND["J"], KIND["K"])


def role_of(arm: str, target: str) -> str:
    """A cell's role: a gated arm is positive, a gated X cell a control, the rest diagnostic."""
    if arm in study.GATED_ARMS:
        return "positive"
    if arm in study.CONTROL_ARMS and (arm, target) in study.X_GATED:
        return "control"
    return DIAGNOSTIC_ROLE


def cell(arm: str, target: str) -> str:
    return f"{target}__{KIND[arm]}"


def sample_seed(replicate: int) -> int:
    return stream_seed(STUDY, "property_sample", replicate)


def fit_seed(replicate: int) -> int:
    return stream_seed(STUDY, "property_fit", replicate) % (2**31 - 1)


def declared_replicates() -> int:
    """The declared count, refused until the pilot sets it."""
    if study.DECLARED_REPLICATES is None:
        raise RuntimeError(
            "deep-ltmle-crossfit is declared and not sized: run the pilot "
            "(python -m tests.studies.deep_ltmle_crossfit_pilot) and declare R before the run"
        )
    return study.DECLARED_REPLICATES


class DeclaredLaw:
    """The law of :mod:`tests.studies.deep_ltmle_crossfit`, as a cell's ``dgp``."""

    name = "deep_ltmle_survival"

    def truth(self) -> dict[str, float]:
        return dict(study.TRUTH)


def declared_cells(replicates: int | None = None) -> tuple[PropertyCell, ...]:
    """Every cell, with its role: positives J and K, gated X controls, diagnostics the rest."""
    count = study.DECLARED_REPLICATES or study.AT_TARGET_REPLICATES
    return tuple(
        PropertyCell(
            property=FAMILY,
            cell=cell(arm, target),
            dgp=DeclaredLaw(),
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=N,
            replicates=count if replicates is None else replicates,
            seed=sample_seed(0),
            role=role_of(arm, target),
            estimand=estimand,
        )
        for target, estimand in study.TARGETS.items()
        for arm in study.ARMS
    )


def rows_of(
    fits: dict[str, Any],
    replicate: int,
    requested: int,
    n: int = N,
    counts: dict[str, dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    """One draw's rows: every arm at every target, with the arm's warnings from ``counts``."""
    rows = []
    for target, estimand in study.TARGETS.items():
        for arm, result in fits.items():
            warned = (counts or {}).get(arm, dict.fromkeys(study.WARNING_COLUMNS, 0))
            rows.append(
                {
                    **replicate_row(
                        property_name=FAMILY,
                        cell=cell(arm, target),
                        role=role_of(arm, target),
                        replicate=replicate,
                        n=n,
                        requested=requested,
                        truth=study.TRUTH[estimand],
                        estimate=result[estimand],
                        alpha=STUDY.margins.alpha,
                    ),
                    **warned,
                }
            )
    return rows


_Key = tuple[int, int, int]


def _draw(key: _Key) -> pd.DataFrame:
    replicate, n, _ = key
    return study.sample(n, sample_seed(replicate))


def _fit(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    replicate, n, requested = key
    counts: dict[str, dict[str, int]] = {}
    fits = study.fit_all(frame, fit_seed(replicate), counts=counts)
    return rows_of(fits, replicate, requested, n, counts)


def _cells_of(key: _Key) -> list[str]:
    return [f"{FAMILY}/{cell(arm, target)}" for target in study.TARGETS for arm in study.ARMS]


def _cell_of(key: _Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: _Key) -> int:
    return key[0]


def payloads(budget: int | None = None, n: int = N) -> list[_Key]:
    """Every key of the run: the declared count, or ``budget`` draws (at ``n``) for a smoke."""
    requested = declared_replicates() if budget is None else budget
    return [(r, n, requested) for r in range(requested)]


def _fit_keys(keys: list[_Key], n_jobs: int) -> pd.DataFrame:
    outcomes = fit_properties(
        keys,
        _fit,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
        seed_of=lambda key: sample_seed(key[0]),
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    return rows.reindex(columns=[*REPLICATE_COLUMNS, *study.WARNING_COLUMNS]).sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every arm on each draw; ``budget`` caps the draws (a smoke keeps nothing)."""
    return _fit_keys(payloads(budget), n_jobs)


def block(index: int, total: int, count: int) -> range:
    """The ``index``-th of ``total`` contiguous blocks of ``range(count)``, sizes within one."""
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    return range((index - 1) * count // total, index * count // total)


def shard_payloads(shard: tuple[int, int], budget: int | None = None, n: int = N) -> list[_Key]:
    """The keys of shard ``(index, total)``: its contiguous block of the replicates."""
    keys = payloads(budget, n)
    return [keys[position] for position in block(*shard, len(keys))]


def generate_shard_rows(
    shard: tuple[int, int],
    *,
    n_jobs: int = STUDY_JOBS,
    budget: int | None = None,
    n: int = N,
) -> pd.DataFrame:
    """Fit one shard's keys (:func:`shard_payloads`), for a split run; a smoke shard may pass
    another ``n``."""
    if n != N and budget is None:
        raise ValueError(f"the declared run fits n = {N}; only a smoke shard sets n")
    return _fit_keys(shard_payloads(shard, budget, n), n_jobs)


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    """The ``(label, cell, replicate)`` of every property checkpoint of one shard, or the run."""
    keys = payloads(budget) if shard is None else shard_payloads(shard, budget)
    return [("properties", _cell_of(key), _replicate_of(key)) for key in keys]


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(summary, margins=STUDY.margins, positive_suffix=POSITIVE_KINDS)
    return finish(summary, rates)


#: The paired-shift gate's multiple of its Monte Carlo SE (X94 plan 5.1).
SHIFT_C = float(norm.ppf(0.995))


def shift_failures(
    rows: pd.DataFrame, gated: dict[tuple[str, str], int] | None = None
) -> list[str]:
    """Each shift-gated control whose run shift misses its gate, as a reason.

    For every ``(control, target)`` of ``gated`` (default
    :data:`~tests.studies.deep_ltmle_crossfit.SHIFT_GATED`), the paired difference of the
    control's and its host's estimates over the replicates both hold must satisfy
    ``sign * mean > SHIFT_C * sd / sqrt(R)`` in the declared sign.
    """
    gated = study.SHIFT_GATED if gated is None else gated
    estimates = rows.set_index(["cell", "replicate"])["estimate"]
    out = []
    for (arm, target), sign in sorted(gated.items()):
        control = estimates.xs(cell(arm, target), level="cell")
        host = estimates.xs(cell(study.CONTROL_BASE[arm], target), level="cell")
        paired = (control - host).dropna()
        if paired.size < 2:
            out.append(f"{arm} at {target}: {paired.size} paired replicates")
            continue
        mean = float(paired.mean())
        floor = SHIFT_C * float(paired.std(ddof=1)) / float(paired.size) ** 0.5
        if sign * mean <= floor:
            out.append(
                f"{arm} at {target}: shift {mean:+.5f} against {study.CONTROL_BASE[arm]} is not "
                f"beyond {floor:.5f} in the declared sign {sign:+d} over {paired.size} replicates"
            )
    return out


#: The failure accounting's declared rules: the shared calibration rule, with no efficiency band.
PROPERTY_RULES = (property_verdicts.calibration_rule(efficiency_band=None),)

__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "declared_cells",
    "generate_property_rows",
    "generate_shard_rows",
    "rows_of",
    "shard_checkpoints",
    "shard_payloads",
    "summarize_properties",
]
