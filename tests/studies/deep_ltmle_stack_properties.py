r"""Property families of ``deep-ltmle-stack`` (X94 part D, study S-d).

Declared in plans ``rows/X94/sd-declaration.md`` (rev 1, 2026-12-04) before any run draw.  Every
arm of :data:`~tests.studies.deep_ltmle_stack.RUN_ARMS` fits each draw at n = 2,000 with the
same outer folds, and the arms on the ensemble network share its fold networks
(:func:`tests.studies.deep_ltmle_crossfit.shared_networks`).

Two families:

``interval_calibration``
    One cell per arm and target.

    =========================  =====  =====================================================
    cell kind                  arm    rule
    =========================  =====  =====================================================
    ``stacked_initial``        JS     positive: the shared calibration rule on the 99%
                                      intervals of the SE ratio and the coverage
    ``stacked_declared``       KS     positive: the same rule
    ``network_initial``        JI     diagnostic: published, no verdict
    ``recursion_only``         JS0    diagnostic
    ``main_terms_library``     JSm    diagnostic
    ``previous_node_library``  JSn    diagnostic
    ``shifted_read_control``   XS1    control where :data:`X_GATED` gates it: the upper 99%
                                      bound of the coverage below the calibration band;
                                      diagnostic elsewhere
    ``worse_candidate_``       XS2    as XS1
    ``control``
    ``one_step_target_``       XS3    as XS1
    ``control``
    =========================  =====  =====================================================

``standardized_bias``
    JS and KS at every target, positive, read on their 99% bias interval inside
    ``+-Margins.standardized_bias`` (:func:`~tests.studies.evidence.property_verdicts.
    bias_role_verdicts`).  The rows repeat the calibration rows' estimates.

JS's calibration rows also publish their ``calibration_reading``
(:func:`~tests.studies.evidence.property_verdicts.calibration_reading_verdicts`).  The
declaration reads a red JS row by it, before the run: ``conservative`` and ``finite_sample``
register with owner X94, and ``defect_suspect`` is diagnosed.  A red JS bias row is a
learner-remainder limit only when KS's bias row at that target passes and the paired ``JS - KS``
mean's 99% interval lies wholly on the side of JS's bias (:func:`remainder_agreement`); its
``bias_reading`` (:func:`bias_readings`) says which.

Every row carries the fit's warnings by kind and the arm's initial Q error against the law
(``q_error``, :func:`tests.studies.deep_ltmle_stack.initial_errors`) and, for a stacked arm, its
mean network weight (``weight``): readings, never a verdict.

**The paired shift** is gated in the design test, as S-c's: :func:`shift_failures` reads the
run's rows against :data:`~tests.studies.deep_ltmle_stack.SHIFT_GATED`.

**Failures are per arm**, as S-c's: each draw is fitted once, every arm on it
(:func:`fit_draw`), kept under the checkpoint root (:func:`fits_file`), and each arm is read as
its own key, so a recordable error costs that arm's cells one replicate.

**Shards.**  :func:`shard_payloads` splits the replicates into contiguous blocks, one per shard
(``tests/canonical/deep_ltmle_stack/regenerate.py --shard i/k``).

**Streams.**  Replicate ``r`` draws ``stream_seed(STUDY, "property_sample", r)``, fits with
``stream_seed(STUDY, "property_fit", r)`` and reads the law with
``stream_seed(STUDY, "property_law", r)``.  The pilot's ``pilot`` streams and the screen's are
disjoint from all three.
"""

from __future__ import annotations

import contextlib
import functools
import gzip
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from cleverly.utils.parallel import map_parallel
from tests.parallel import STUDY_JOBS
from tests.studies import deep_ltmle_crossfit as base
from tests.studies import deep_ltmle_stack as study
from tests.studies.evidence import property_verdicts, replication
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell, replicate_row
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    bias_role_rule,
    bias_role_verdicts,
    calibration_reading_verdicts,
    calibration_verdicts,
    finish,
)
from tests.studies.evidence.replication import _Recorded, fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
FAMILY = "interval_calibration"
#: The bias family of the gated arms.
BIAS = "standardized_bias"
#: The per-row readings beside the warnings (no verdict reads them).
READING_COLUMNS = ("q_error", "weight")
N = study.PRIMARY_N
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: Each arm's cell kind.
KIND: dict[str, str] = {
    "JI": "network_initial",
    "JS": "stacked_initial",
    "JS0": "recursion_only",
    "JSm": "main_terms_library",
    "JSn": "previous_node_library",
    "KS": "stacked_declared",
    "XS1": "shifted_read_control",
    "XS2": "worse_candidate_control",
    "XS3": "one_step_target_control",
}
POSITIVE_KINDS = (KIND["JS"], KIND["KS"])


def role_of(arm: str, target: str) -> str:
    """A cell's role: a gated arm is positive, a gated X cell a control, the rest diagnostic."""
    if arm in study.GATED_ARMS:
        return "positive"
    if arm in study.CONTROL_ARMS and (arm, target) in study.X_GATED:
        return "control"
    return DIAGNOSTIC_ROLE


def cell(arm: str, target: str) -> str:
    return f"{target}__{KIND[arm]}"


def families_of(arm: str) -> tuple[str, ...]:
    """The families an arm's rows publish under: a gated arm adds the bias family."""
    return (FAMILY, BIAS) if arm in study.GATED_ARMS else (FAMILY,)


def sample_seed(replicate: int) -> int:
    return stream_seed(STUDY, "property_sample", replicate)


def fit_seed(replicate: int) -> int:
    return stream_seed(STUDY, "property_fit", replicate) % (2**31 - 1)


def law_seed(replicate: int) -> int:
    return stream_seed(STUDY, "property_law", replicate) % (2**31 - 1)


def declared_replicates() -> int:
    """The declared count, refused until the pilot sets it."""
    if study.DECLARED_REPLICATES is None:
        raise RuntimeError(
            "deep-ltmle-stack is declared and not sized: run the pilot "
            "(python -m tests.studies.deep_ltmle_stack_pilot) and declare R before the run"
        )
    return study.DECLARED_REPLICATES


class DeclaredLaw:
    """The law of :mod:`tests.studies.deep_ltmle_crossfit` (S-d draws its own streams), as a
    cell's ``dgp``."""

    name = "deep_ltmle_survival"

    def truth(self) -> dict[str, float]:
        return dict(study.TRUTH)


def declared_cells(replicates: int | None = None) -> tuple[PropertyCell, ...]:
    """Every cell, with its role: positives JS and KS, gated X controls, diagnostics the rest."""
    count = declared_replicates()
    return tuple(
        PropertyCell(
            property=family,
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
        for arm in study.RUN_ARMS
        for family in families_of(arm)
    )


def rows_of(
    fits: dict[str, Any],
    replicate: int,
    requested: int,
    n: int = N,
    counts: dict[str, dict[str, int]] | None = None,
    readings: dict[str, dict[str, dict[str, float]]] | None = None,
) -> list[dict[str, Any]]:
    """One draw's rows: every arm at every target and family, with the arm's warnings from
    ``counts`` and its per-target readings from ``readings``."""
    rows = []
    for target, estimand in study.TARGETS.items():
        for arm, result in fits.items():
            warned = (counts or {}).get(arm, dict.fromkeys(study.WARNING_COLUMNS, 0))
            read = (readings or {}).get(arm, {}).get(target, {})
            for family in families_of(arm):
                rows.append(
                    {
                        **replicate_row(
                            property_name=family,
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
                        **{name: read.get(name, float("nan")) for name in READING_COLUMNS},
                    }
                )
    return rows


_Key = tuple[int, int, int]
#: A property key: one arm of one draw.
_ArmKey = tuple[int, int, int, str]
#: Where the draws' fits sit under the checkpoint root, one file per draw.
FITS = "fits"


def _draw(key: _Key | _ArmKey) -> pd.DataFrame:
    replicate, n = key[0], key[1]
    return base.sample(n, sample_seed(replicate))


def fits_file(root: Path, key: _Key) -> Path:
    """The file that holds one draw's arms: each arm's rows, or its recorded failure."""
    replicate, n, requested = key
    return root / study.IMPLEMENTATION / FITS / f"r{replicate:06d}-n{n}-of{requested}.pkl.gz"


def arm_readings(result: Any, law: Any, noise: Any) -> dict[str, dict[str, float]]:
    """An arm's per-target readings: its initial Q error and, stacked, its mean weight.  A
    reading that raises is NaN, never a failure."""
    out: dict[str, dict[str, float]] = {target: {} for target in study.TARGETS}
    try:
        errors = study.initial_errors(result, law, noise)
    except Exception:  # a reading is never a failure
        errors = {}
    try:
        stacked = study.stack_readings(result)
    except Exception:  # a network arm has no stack, and a reading is never a failure
        stacked = {}
    for target in study.TARGETS:
        if target in errors:
            out[target]["q_error"] = float(errors[target][0])
        weights = stacked.get(target, {}).get("weights")
        if weights is not None:
            out[target]["weight"] = float(weights[0])
    return out


def fit_draw(key: _Key) -> dict[str, Any]:
    """Every arm of one draw, sharing the ensemble's fold networks: each arm's rows, or the
    :class:`~cleverly.validation.ReplicationFailure` of a recordable error in its fit.

    A failed arm costs its own rows and nothing else.  An error that is not recordable (a
    harness defect) stops the run.
    """
    from cleverly.validation import ReplicationFailure
    from cleverly.validation._failures import failure_call, recordable

    replicate, n, requested = key
    frame = _draw(key)
    try:
        law, noise = study.law_reference(frame, law_seed(replicate))
    except Exception:  # a reading is never a failure
        law = noise = None
    out: dict[str, Any] = {}
    with base.shared_networks():
        for arm in study.RUN_ARMS:
            counts: dict[str, int] = {}
            try:
                result = study.fit_arm(arm, frame, fit_seed(replicate), counts=counts)
            except Exception as error:
                if not recordable(error):
                    raise
                out[arm] = ReplicationFailure(
                    replicate=replicate,
                    seed=sample_seed(replicate),
                    error_type=type(error).__name__,
                    message=str(error),
                    call=failure_call(error),
                )
                continue
            read = {} if law is None else {arm: arm_readings(result, law, noise)}
            out[arm] = rows_of({arm: result}, replicate, requested, n, {arm: counts}, read)
    return out


def _fit_and_keep(key: _Key, root: Path) -> None:
    path = fits_file(root, key)
    if path.exists():
        return
    fitted = fit_draw(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with gzip.open(temporary, "wb") as handle:
        pickle.dump(fitted, handle)
    os.replace(temporary, path)


def _arm_rows(key: _ArmKey, frame: pd.DataFrame, root: Path) -> list[dict[str, Any]]:
    """One arm's rows of one draw, read from :func:`fit_draw`'s file; a failed arm raises its
    recorded failure, so it costs that arm's cells one replicate."""
    replicate, n, requested, arm = key
    with gzip.open(fits_file(root, (replicate, n, requested)), "rb") as handle:
        held = pickle.load(handle)  # the run's own scratch
    value = held[arm]
    if isinstance(value, list):
        return value
    raise _Recorded(value)


def _cells_of(key: _ArmKey) -> list[str]:
    arm = key[3]
    return [
        f"{family}/{cell(arm, target)}" for family in families_of(arm) for target in study.TARGETS
    ]


def _cell_of(key: _ArmKey) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: _Key | _ArmKey) -> int:
    return key[0]


def _arm_keys(keys: list[_Key]) -> list[_ArmKey]:
    return [(*key, arm) for key in keys for arm in study.RUN_ARMS]


def payloads(budget: int | None = None, n: int = N) -> list[_Key]:
    """Every draw of the run: the declared count, or ``budget`` draws (at ``n``) for a smoke."""
    requested = declared_replicates() if budget is None else budget
    return [(r, n, requested) for r in range(requested)]


def _checkpointed(key: _Key, root: Path | None) -> bool:
    """Whether every arm of the draw already has its property checkpoint (a resumed run, or a
    merge of shards, whose fits files stayed behind)."""
    if root is None:
        return False
    return all(
        (
            root
            / replication.checkpoint_file(
                study.IMPLEMENTATION, "properties", _cell_of(arm_key), key[0]
            )
        ).exists()
        for arm_key in _arm_keys([key])
    )


def _fit_keys(keys: list[_Key], n_jobs: int) -> pd.DataFrame:
    """Fit each draw's arms once (:func:`fit_draw`), then read each arm as its own property
    key, so each arm's failures are its own."""
    root = replication.checkpoint_root()
    with contextlib.ExitStack() as stack:
        fits_root = (
            root
            if root is not None
            else Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="deep-ltmle-stack-")))
        )
        pending = [key for key in keys if not _checkpointed(key, root)]
        # Wrapped, because ``map_parallel`` splats a tuple payload and a key is a tuple.
        map_parallel(
            functools.partial(_fit_and_keep, root=fits_root),
            [(key,) for key in pending],
            n_jobs=n_jobs,
        )
        outcomes = fit_properties(
            _arm_keys(keys),
            functools.partial(_arm_rows, root=fits_root),
            cells_of=_cells_of,
            cell_of=_cell_of,
            replicate_of=_replicate_of,
            n_jobs=n_jobs,
            draw=_draw,
            seed_of=lambda key: sample_seed(key[0]),
        )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    columns = [*REPLICATE_COLUMNS, *study.WARNING_COLUMNS, *READING_COLUMNS]
    return rows.reindex(columns=columns).sort_values(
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
    return [("properties", _cell_of(key), _replicate_of(key)) for key in _arm_keys(keys)]


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The calibration verdict of each cell, JS's calibration reading, the bias verdict of JS
    and KS, and JS's bias reading (:func:`bias_readings`)."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(summary, margins=STUDY.margins, positive_suffix=POSITIVE_KINDS)
    calibration_reading_verdicts(summary, rows, STUDY, positive_suffix=KIND["JS"], families=())
    bias_role_verdicts(summary, families=(BIAS,))
    summary["bias_reading"] = pd.Series([np.nan] * len(summary), dtype=object, index=summary.index)
    agreement = remainder_agreement(rows)
    keyed = summary.set_index(["property", "cell"]).index
    for target, reading in bias_readings(summary, agreement).items():
        index = summary.index[keyed.get_loc((BIAS, cell("JS", target)))]
        summary.at[index, "bias_reading"] = reading
    return finish(summary, rates)


#: The one-sided multiple of the paired interval (99% two-sided).
PAIRED_Z = float(norm.ppf(0.995))


def remainder_agreement(rows: pd.DataFrame) -> dict[str, Any]:
    """Per target, the paired ``JS - KS`` mean, its MCSE and 99% interval, and whether the
    interval lies wholly on the side of JS's bias: the declaration's second condition for
    reading a red JS bias row as a learner-remainder limit (plans ``rows/X94/sd-declaration.md``
    section 4).  JS and KS fit the same draw with the same network; KS declares the true
    mechanism, so the paired difference is what estimating it adds."""
    calibration = rows[rows["property"] == FAMILY]
    estimates = calibration.set_index(["cell", "replicate"])["estimate"]
    out: dict[str, Any] = {}
    for target in study.TARGETS:
        js = estimates.xs(cell("JS", target), level="cell")
        ks = estimates.xs(cell("KS", target), level="cell")
        truth = float(study.TRUTH[study.TARGETS[target]])
        paired = (js - ks).dropna()
        mean = float(paired.mean())
        mcse = float(paired.std(ddof=1)) / float(paired.size) ** 0.5
        js_bias = float(js.dropna().mean()) - truth
        low, high = mean - PAIRED_Z * mcse, mean + PAIRED_Z * mcse
        out[target] = {
            "js_bias": js_bias,
            "ks_bias": float(ks.dropna().mean()) - truth,
            "js_minus_ks": mean,
            "mcse": mcse,
            "interval": (low, high),
            "paired": int(paired.size),
            "agrees": bool(low > 0.0 if js_bias > 0 else high < 0.0),
        }
    return out


def bias_readings(summary: pd.DataFrame, agreement: dict[str, Any]) -> dict[str, str]:
    """Each JS bias row's reading: ``within`` when it passes; ``remainder_limit`` when it is red,
    KS's bias row at the target passes and the paired interval carries JS's bias
    (:func:`remainder_agreement`); ``defect_suspect`` otherwise."""
    rows = summary.set_index(["property", "cell"])
    out = {}
    for target in study.TARGETS:
        if bool(rows.loc[(BIAS, cell("JS", target)), "passed"]):
            out[target] = "within"
        elif bool(rows.loc[(BIAS, cell("KS", target)), "passed"]) and agreement[target]["agrees"]:
            out[target] = "remainder_limit"
        else:
            out[target] = "defect_suspect"
    return out


#: The paired-shift gate's multiple of its Monte Carlo SE (X94 plan 5.1).
SHIFT_C = float(norm.ppf(0.995))


def shift_failures(
    rows: pd.DataFrame, gated: dict[tuple[str, str], int] | None = None
) -> list[str]:
    """Each shift-gated control whose run shift misses its gate, as a reason.

    For every ``(control, target)`` of ``gated`` (default
    :data:`~tests.studies.deep_ltmle_stack.SHIFT_GATED`), the paired difference of the
    control's and its host's estimates over the replicates both hold must satisfy
    ``sign * mean > SHIFT_C * sd / sqrt(R)`` in the declared sign.
    """
    gated = study.SHIFT_GATED if gated is None else gated
    if "property" in rows.columns:
        # JS has a calibration and a bias row per replicate: pair the calibration rows only.
        rows = rows[rows["property"] == FAMILY]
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


#: The failure accounting's declared rules: the shared calibration rule, with no efficiency band,
#: and the bias rule of the gated arms.
PROPERTY_RULES = (
    property_verdicts.calibration_rule(efficiency_band=None),
    bias_role_rule((BIAS,)),
)

__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "bias_readings",
    "declared_cells",
    "generate_property_rows",
    "generate_shard_rows",
    "remainder_agreement",
    "rows_of",
    "shard_checkpoints",
    "shard_payloads",
    "summarize_properties",
]
