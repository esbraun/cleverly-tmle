r"""Design pilot P0-C of X132 Part C (plan C sections 2.6 and 5.2, plans repository).

The design members and balance bands ship descriptive (``_REPLICATE_FORM``,
``_TWO_PHASE_FORM``, ``_CASE_CONTROL_FORM`` and ``DESIGN_BAND_FORMS``) until this pilot
measures their size at the truth. Every key draws from :data:`PILOT_STREAM` (a smoke from
:data:`SMOKE_STREAM`), apart from the families pilot's streams; no declared group reads either.

================  ======  =========================================================================
group             keys    what it reads
================  ======  =========================================================================
``rep-jkn``       10,000  a stratified cluster sample (30 strata of 2 PSUs, JKn replicates,
                          ``nu = 30``, PSU effect ``U_SD = 1``) at the true score: both arms'
                          members with the default and the coarse grouping
                          (``F(G, nu - G + 1)``), and the ``t(nu)`` bands
``rep-boot``      10,000  the same with 30 strata of 3 PSUs and 200 Rao-Wu bootstrap replicates
                          (``nu = 60``)
``rep-brr``       10,000  the same with 16 strata of 2 PSUs and BRR replicates (``nu = 16``)
``cc-unmatched``  10,000  an unmatched case-control sample (1,000 cases, 1,000 controls, the
                          prevalence known) at the true propensity: both arms' members by the
                          bootstrap-t and by the stratified sandwich, and the sandwich bands
``cc-estimated``  10,000  the same with the prevalence estimated from an outside sample of
                          200 (its standard error declared, about a third of the variance)
``cc-matched``    10,000  500 sets of one case and three controls matched on ``W1``
``tp``            10,000  a cross-fitted two-phase fit (``n = 4000``; logistic propensity and
                          sampling, which are correct, and a linear phase-one regression
                          ``G_hat`` on ``(W1, Y)``, which is misspecified for the decile
                          indicator): every member's augmented chi-square p-value, the
                          calibration slopes of its family, and the bands' p-values,
                          with witness rows ``W1^2`` and ``W2^2`` outside the propensity's
                          terms
================  ======  =========================================================================

**Gates.** :func:`summarize` reads every gate of every form. A *candidate* gate decides whether
a form ships: each member form's reference gate (its rate below 0.0125 within 0.4 and 1.5 times
the level, 99% Clopper-Pearson, for every member of every group of its design) and family-wise
gate (any test of the family below 0.05 over the family, 99% upper bound at most 0.075; the
two-phase family holds its calibration slopes too), and each design band's family-wise gate
(any row below 0.05 over the family, the same ceiling). The two-phase bands also pass a
reference gate on each witness row: the propensity's fit balances ``W1`` and ``W2``, so those
rows never reject at the truth, and only the witness rows can show the reference at its
level. Their family therefore counts the two witness functions, and a ``tested`` verdict
rests on that configuration; the default table (family 2) holds only the balanced rows.
The first form whose candidate gates all pass ships, in the declared order of plan C
section 2.6: replicate, ``F`` with the default grouping (to ``G <= nu - 10``), else ``F``
with the coarse grouping (also ``G <= max(2, nu // 10)``), else numbers only; case-control,
the bootstrap-t, else the sandwich, else numbers only; two-phase, the augmented chi-square,
else numbers only.

A *stop* gate checks the pilot itself: every design's members are tested in at least 99% of
keys, every replicate key reads its design's degrees of freedom, every two-phase key's family
counts its slopes and members, and every mutation control fails. A control fails when its rate
below 0.0125 has a 99% lower bound above 1.5 times the level. The replicate control replaces
the replicate variance by the null form (no clustering) on every key. At ``U_SD = 1`` it
rejects about 3% of members on ``rep-jkn`` and ``rep-brr`` and about 13% on ``rep-boot``; a
group's two arms are correlated, and about 5,000 member tests already clear the floor. The
case-control controls fail by a wider margin and run on the first :data:`CONTROL_KEYS` keys:
the estimated prevalence's standard error set to zero (both forms, about 9-11%), and the
matched design at unit weights (all keys). The band control drops the phase-two sampling
term from the witness rows' band variance on the first :data:`CONTROL_KEYS` two-phase keys
(about 19% in a probe of 400 keys). ``stop`` lists the stop gates that failed.

**Expected decisions.** A design at level passes one reference gate with probability about
0.997 and all of its gates with probability about 0.98 (0.99 for two-phase), so some design
falls back falsely with probability about 4%, and a design at level ends at numbers only with
probability about 0.03%. The probes behind this declaration expect these outcomes:

- Replicate: numbers only. At ``U_SD = 1`` the replicate variance carries fewer effective
  degrees of freedom than ``nu``, and its tails are heavier than ``F(G, nu - G + 1)``: the
  default grouping rejects 0.017-0.022 on ``rep-jkn`` and ``rep-brr`` and about 0.03 on
  ``rep-boot``. The coarse grouping stands in for plan C section 2.6's floor of 40 rows per
  group, which never merges a group at these sizes. It reads fewer groups against the same
  ``nu``, so it does not correct the degrees of freedom, and ``rep-boot`` stays at about 0.03.
  The decision depends on the PSU effect: at ``U_SD = 0.5`` the default ``rep-jkn`` was at
  level.
- Case-control: likely numbers only. The treatment's log odds ratio
  (:data:`~tests.studies._inverse_weight_designs_laws.CC_EFFECT`) rose from 0.7 to 2.5 so
  that the zero-standard-error controls can fail. The size cells keep that law, which tests
  the references where the prevalence term and the matching weigh more than in a milder
  law; a form that passes there is not passed by a law chosen to suit it. In that law the
  sandwich rejects 0.020-0.025 on ``cc-estimated`` and ``cc-matched``, and the
  bootstrap-t 0.016-0.017 on one arm of each, so it ships with probability about 0.2-0.4.
- Two-phase: likely numbers only, refused on the low side. The members rejected
  0.0050-0.0057 at 0.0125 in probes of 1,400 keys, at the gate's lower edge of 0.005, so
  the chi-square ships with probability about 0.004-0.5. The calibration slopes of this
  law spread far less across keys than their standard errors (0.003-0.015 against
  0.04-0.08), so the family-wise rate comes from the members. The bands are likely
  descriptive: ``W1^2``, a function of the variable phase two samples on, rejected 0.017
  at 0.0125 in 1,000 keys (0.075 at 0.05, interval excluding 0.05), where one row passes
  with probability about 0.09; ``W2^2`` was at level.

**Running.** ``python -m tests.studies.inverse_weight_calibration_designs_pilot run --output
DIR --jobs J --part replicate|case_control|two_phase [--shard i/k] [--count K --smoke]``,
``merge --output OUT DIR1 ... DIRk`` and ``summary --output OUT``, as the families pilot
(:mod:`tests.studies.inverse_weight_calibration_families_pilot`): chunks are written
atomically, a rerun skips finished ones, and the merge refuses a missing or doubled chunk.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.studies import _inverse_weight_designs_laws as laws
from tests.studies.fold_floor import few_folds_allowed
from tests.studies.inverse_weight_calibration_families_pilot import (
    ALPHA,
    FAMILY_CEILING,
    HIGH,
    REFERENCE_LEVEL,
    _family_gate,
    _payloads,
    _rate,
    _reference_gate,
    _shard,
    _spread,
    _write,
    clean,
    fit_seed,
    sample_seed,
)

PILOT_STREAM: Final[str] = "x132-p0c-designs"
SMOKE_STREAM: Final[str] = "x132-p0c-designs-smoke"
#: The keys of each case-control and two-phase group that also run its mutation controls.
CONTROL_KEYS: Final[int] = 500
#: The share of keys whose members must be tested.
TESTED_SHARE: Final[float] = 0.99
#: The two-phase cohort's size.
TWO_PHASE_N: Final[int] = 4_000


def _square_w1(frame: Any) -> Any:
    return frame["W1"] ** 2


def _square_w2(frame: Any) -> Any:
    return frame["W2"] ** 2


#: The two-phase bands' witness rows: functions outside the logistic propensity's main terms.
#: That propensity's score equations balance ``W1`` and ``W2`` themselves, so their bands are
#: conservative by construction (a probe of 300 keys read no ``p`` below 0.05), and only rows
#: the fit does not balance can show whether the band's reference is at its level.
TWO_PHASE_WITNESSES: Final[Mapping[str, Any]] = {"W1^2": _square_w1, "W2^2": _square_w2}


@dataclass(frozen=True)
class PilotGroup:
    """One pilot group: its name (which labels its seeds and its law), kind and keys."""

    name: str
    kind: str
    keys: int


def _groups() -> dict[str, PilotGroup]:
    out = [
        *(PilotGroup(name, "replicate", 10_000) for name in laws.REPLICATE_LAWS),
        *(
            PilotGroup(name, "case_control", 10_000)
            for name in ("cc-unmatched", "cc-estimated", "cc-matched")
        ),
        PilotGroup("tp", "two_phase", 10_000),
    ]
    return {group.name: group for group in out}


GROUPS: Final[Mapping[str, PilotGroup]] = _groups()
PARTS: Final[Mapping[str, tuple[str, ...]]] = {
    kind: tuple(g for g, v in GROUPS.items() if v.kind == kind)
    for kind in ("replicate", "case_control", "two_phase")
}
CHUNK: Final[Mapping[str, int]] = {"replicate": 50, "case_control": 25, "two_phase": 10}


# ---- the records --------------------------------------------------------------------------------


def _test(test: Any) -> dict[str, Any]:
    p = float(test.p_value)
    return {
        "p": p if math.isfinite(p) else None,
        "tested": bool(test.tested),
        "reference": test.reference,
        "statistic": float(test.statistic) if math.isfinite(test.statistic) else None,
        "df": int(test.df),
        "design_df": None if test.design_df is None else int(test.design_df),
        "groups": len(test.groups),
        "omission": test.omission,
    }


def _arms(
    indicator: np.ndarray, score: np.ndarray, weights: np.ndarray, **kwargs: Any
) -> dict[str, Any]:
    """Both arms' members of a binary propensity, the family of two."""
    from cleverly.validation import _weight_calibration as wc

    out = {}
    for level, d, s in (("1", indicator, score), ("0", 1.0 - indicator, 1.0 - score)):
        name = f"propensity[{level}]"
        test = wc.member(
            name,
            "propensity",
            level,
            "declared",
            d,
            s,
            weights,
            None,
            bound=(0.0, 1.0),
            clipped=np.zeros(d.size, dtype=bool),
            family=2,
            **kwargs,
        )
        out[name] = _test(test)
    return out


def _bands(
    a: np.ndarray, g: np.ndarray, weights: np.ndarray, matrix: np.ndarray, **design: Any
) -> dict[str, Any]:
    from cleverly.sensitivity import _balance_bands as bb

    score = np.column_stack([1.0 - g, g])
    lay = bb.layout(score, score, weights, matrix, (bb.Contrast(1, (0,), None, (0, 1)),))
    treatment = a.astype(np.int64)
    observed = bb.smd(lay, treatment)[0]
    bands = bb.compute_bands(
        lay,
        treatment,
        observed,
        cluster=None,
        draws=None,
        seed_of=lambda: 0,
        design=bb.BandDesign(**design),
    )
    return {
        "p": [float(p) if math.isfinite(p) else None for p in bands.p],
        "family": int(bands.family),
        "reference": bands.reference,
        "df": None if bands.df is None else int(bands.df),
        "not_psd": len(bands.not_psd),
        "not_finite": len(bands.not_finite),
    }


def replicate_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    drawn = laws.replicate_draw(spec.name, sample_seed(stream, spec.name, index))
    a, g, w, rw = drawn["A"], drawn["g"], drawn["weights"], drawn["replicates"]
    payload: dict[str, Any] = {
        "nu": drawn["nu"],
        "n": int(a.size),
        "forms": {
            "default": _arms(a, g, w, replicates=rw, grouping="margin"),
            "coarse": _arms(a, g, w, replicates=rw, grouping="coarse"),
        },
        "bands": _bands(a, g, w, drawn["matrix"], replicates=rw),
    }
    payload["controls"] = {"null-form": _null_form_arms(a, g, w, rw)}
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


def _null_form_variance(
    indicator: np.ndarray, score: np.ndarray, weights: np.ndarray, code: np.ndarray, design: Any
) -> np.ndarray:
    """The null-form covariance of the group moments, which ignores the replicate design."""
    del design
    count = int(code.max()) + 1
    return np.diag(np.bincount(code, weights=weights**2 * (1.0 - score) / score, minlength=count))


def _null_form_arms(a: np.ndarray, g: np.ndarray, w: np.ndarray, rw: Any) -> dict[str, Any]:
    """The control: both arms' default members with the replicate variance replaced by the
    null form, which a clustered design must reject."""
    from cleverly.validation import _weight_calibration as wc

    shipped = wc._replicate_variance
    wc._replicate_variance = _null_form_variance
    try:
        return _arms(a, g, w, replicates=rw, grouping="margin")
    finally:
        wc._replicate_variance = shipped


def case_control_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    from cleverly.validation import _weight_calibration as wc

    drawn = laws.case_control_draw(spec.name, sample_seed(stream, spec.name, index))
    seed = fit_seed(stream, spec.name, index)
    a, w = drawn["A"], drawn["weights"]
    e = np.asarray(laws.cc_propensity(drawn["W1"], drawn["W2"]), dtype=float)

    def design(method: str, se: float | None = None) -> Any:
        return wc.CaseControlDesign(
            case=drawn["case"],
            sets=drawn["sets"],
            prevalence=drawn["prevalence"],
            prevalence_se=drawn["se"] if se is None else se,
            method=method,  # type: ignore[arg-type]
        )

    matrix = np.column_stack([drawn["W1"], drawn["W2"]])
    payload: dict[str, Any] = {
        "n": int(a.size),
        "forms": {
            "bootstrap": _arms(a, e, w, case_control=design("bootstrap"), seed=seed),
            "sandwich": _arms(a, e, w, case_control=design("sandwich")),
        },
        "bands": _bands(a, e, w, matrix, case_control=design("sandwich")),
    }
    if index < CONTROL_KEYS and spec.name == "cc-estimated":
        payload["controls"] = {
            "bootstrap-no-se": _arms(a, e, w, case_control=design("bootstrap", 0.0), seed=seed),
            "sandwich-no-se": _arms(a, e, w, case_control=design("sandwich", 0.0)),
        }
    if index < CONTROL_KEYS and spec.name == "cc-matched":
        unit = np.ones_like(w)
        payload["controls"] = {
            "sandwich-unit-weights": _arms(a, e, unit, case_control=design("sandwich"))
        }
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


@few_folds_allowed()
def two_phase_record(spec: PilotGroup, index: int, stream: str) -> dict[str, Any]:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.estimators import TMLE
    from cleverly.sensitivity import covariate_balance
    from cleverly.validation import inverse_weight_calibration

    seed = fit_seed(stream, spec.name, index)
    frame = laws.two_phase_draw(TWO_PHASE_N, sample_seed(stream, spec.name, index))
    estimator = TMLE(
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        sampling_learner=LogisticRegression(max_iter=1000),
        phase_one_learner=LinearRegression(),
        cross_fit=True,
        n_folds=3,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = estimator.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            phase_two="C",
            phase_one=["W1", "Y"],
        ).single()
        reading = inverse_weight_calibration(result, random_state=seed)
        table = covariate_balance(result, functions=dict(TWO_PHASE_WITNESSES))
        report = result.diagnostics.nuisance_models()
    payload = {
        "n": TWO_PHASE_N,
        "forms": {"augmented": {t.name: _test(t) for t in reading.tests}},
        "family": int(reading.family_size),
        "slopes": [
            {
                "slope": float(m.metrics["calibration_slope"]),
                "se": float(m.metrics["calibration_slope_se"]),
            }
            for m in report._calibration_tested
        ],
        "bands": {
            "p": [
                float(r.smd_weighted_p) if math.isfinite(r.smd_weighted_p) else None
                for r in table.rows
            ],
            "family": int(table.family_size),
            "reference": table.reference,
            "df": None if table.df is None else int(table.df),
            "witness": _witness_p(table),
        },
    }
    if index < CONTROL_KEYS:
        payload["controls"] = {"bands-no-sampling-term": _no_sampling_term_bands(result)}
    return {"payload": json.dumps(clean(payload), sort_keys=True)}


def _witness_p(table: Any) -> dict[str, float | None]:
    """Each witness row's p-value by its name (the first contrast's row when there are
    several)."""
    out: dict[str, float | None] = {}
    for r in table.rows:
        if r.covariate in TWO_PHASE_WITNESSES and r.covariate not in out:
            out[r.covariate] = float(r.smd_weighted_p) if math.isfinite(r.smd_weighted_p) else None
    return out


def _no_sampling_term_bands(result: Any) -> dict[str, Any]:
    """The control: the witness rows' bands with the phase-two sampling term of their
    variance dropped, which leaves only the population term and must reject."""
    from cleverly.sensitivity import covariate_balance
    from cleverly.validation import _weight_calibration as wc

    shipped = wc._two_phase_moment

    def dropped(target: np.ndarray, fitted: np.ndarray, design: Any) -> Any:
        moment, sampling = shipped(target, fitted, design)
        return moment, np.zeros_like(sampling)

    wc._two_phase_moment = dropped
    try:
        table = covariate_balance(result, functions=dict(TWO_PHASE_WITNESSES))
    finally:
        wc._two_phase_moment = shipped
    return {name: {"tested": True, "p": p} for name, p in _witness_p(table).items()}


READERS: Final = {
    "replicate": replicate_record,
    "case_control": case_control_record,
    "two_phase": two_phase_record,
}


# ---- chunks, runs and the merge -----------------------------------------------------------------


def chunks(group: str, count: int | None = None) -> list[tuple[str, int, int]]:
    """``(group, first, stop)`` of every chunk of one group, ``count`` keys at most."""
    spec = GROUPS[group]
    total = spec.keys if count is None else min(spec.keys, count)
    size = CHUNK[spec.kind]
    return [(group, first, min(first + size, total)) for first in range(0, total, size)]


def shard_chunks(
    groups: Iterable[str], shard: tuple[int, int] | None, count: int | None = None
) -> list[tuple[str, int, int]]:
    """The chunks of one shard: a contiguous block of every group's chunks."""
    index, total = (1, 1) if shard is None else shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    out = []
    for group in groups:
        every = chunks(group, count)
        out += [c for i, c in enumerate(every) if i * total // len(every) == index - 1]
    return out


def chunk_path(directory: Path, chunk: tuple[str, int, int]) -> Path:
    group, first, stop = chunk
    return directory / "chunks" / f"{group}__{first:05d}-{stop:05d}.parquet"


def run_chunk(chunk: tuple[str, int, int], stream: str) -> pd.DataFrame:
    """Every record of one chunk."""
    from threadpoolctl import threadpool_limits

    group, first, stop = chunk
    spec = GROUPS[group]
    reader = READERS[spec.kind]
    rows = []
    with threadpool_limits(1):
        for index in range(first, stop):
            start = time.perf_counter()
            row = reader(spec, index, stream)
            row.update(group=group, replicate=index, stream=stream)
            row["seconds"] = time.perf_counter() - start
            rows.append(row)
    return pd.DataFrame(rows)


def run(
    output: Path,
    *,
    jobs: int,
    part: str,
    shard: tuple[int, int] | None = None,
    count: int | None = None,
    smoke: bool = False,
) -> int:
    """Run the unfinished chunks of a part (of one shard) into ``output``; returns chunks run."""
    stream = SMOKE_STREAM if smoke else PILOT_STREAM
    every = shard_chunks(PARTS[part], shard, count)
    todo = [c for c in every if not chunk_path(output, c).exists()]
    output.mkdir(parents=True, exist_ok=True)
    log = output / "run.log"
    started = time.time()

    def note(text: str) -> None:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")

    note(f"start part={part} shard={shard} stream={stream} todo={len(todo)} of {len(every)}")
    done = len(every) - len(todo)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(run_chunk, c, stream): c for c in todo[: 2 * jobs]}
        queue = list(todo[2 * jobs :])
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                c = pending.pop(future)
                _write(future.result(), chunk_path(output, c))
                done += 1
                note(f"done {done}/{len(every)} {c[0]} {c[1]}-{c[2]} {time.time() - started:.0f}s")
                if queue:
                    nxt = queue.pop(0)
                    pending[pool.submit(run_chunk, nxt, stream)] = nxt
    note(f"finished part={part} {done}/{len(every)}")
    return len(todo)


def merge(output: Path, directories: Sequence[Path], count: int | None = None) -> pd.DataFrame:
    """Join every shard's chunks of all parts; refuse a missing or doubled chunk."""
    found: dict[str, Path] = {}
    for directory in directories:
        for path in sorted((directory / "chunks").glob("*.parquet")):
            if path.name in found:
                raise SystemExit(f"refused: chunk {path.name} in {found[path.name]} and {path}")
            found[path.name] = path
    expected = {chunk_path(Path("."), c).name for c in shard_chunks(GROUPS, None, count)}
    missing = sorted(expected - set(found))
    if missing:
        raise SystemExit(f"refused: {len(missing)} chunks missing, first {missing[0]}")
    frame = pd.concat(
        [pd.read_parquet(found[name]) for name in sorted(expected)], ignore_index=True
    )
    output.mkdir(parents=True, exist_ok=True)
    _write(frame, output / "p0c-designs-records.parquet")
    return frame


# ---- the summary: every gate read by code -------------------------------------------------------

#: Each design's member forms in fallback order, the last one shipping numbers only.
FORMS: Final[Mapping[str, tuple[tuple[str, str], ...]]] = {
    "replicate": (("default", "replicate_f"), ("coarse", "replicate_f_coarse")),
    "case_control": (
        ("bootstrap", "case_control_bootstrap"),
        ("sandwich", "case_control_sandwich"),
    ),
    "two_phase": (("augmented", "chi_square_two_phase"),),
}
BAND_REFERENCES: Final[Mapping[str, str]] = {
    "replicate": "replicate_t",
    "case_control": "normal_case_control, sandwich variance",
    "two_phase": "normal_two_phase, conservative on the propensity's terms",
}


def _member_hits(payloads: list[dict[str, Any]], form: str, name: str, level: float) -> list[bool]:
    """Whether each key's member ``name`` is below ``level``; a tested member with no
    p-value counts as below it, an untested one is left out."""
    hits = []
    for p in payloads:
        member = p["forms"][form].get(name)
        if member is None or not member["tested"]:
            continue
        hits.append(member["p"] is None or member["p"] < level)
    return hits


def _any_below(members: Mapping[str, Any], family: int) -> bool:
    return any(
        m["tested"] and (m["p"] is None or m["p"] < ALPHA / family) for m in members.values()
    )


def _slope_finding(slope: Mapping[str, float], family: int) -> bool:
    """Whether a calibration slope finds at the family's level: its Bonferroni interval lies
    above 0 and excludes 1 (the model check's rule)."""
    from scipy.stats import norm

    half = float(norm.ppf(1.0 - ALPHA / (2.0 * family))) * slope["se"]
    low, high = slope["slope"] - half, slope["slope"] + half
    return low > 0.0 and not low <= 1.0 <= high


def _family_hit(payload: Mapping[str, Any], form: str) -> bool:
    """Whether any test of a key's family finds: its members of ``form`` and, for a two-phase
    key, its calibration slopes, each at the level the family shares."""
    family = int(payload.get("family", 2))
    return _any_below(payload["forms"][form], family) or any(
        _slope_finding(s, family) for s in payload.get("slopes", ())
    )


def _control_hits(payloads: list[dict[str, Any]], control: str) -> list[bool]:
    """Whether each tested member of a control is below the reference level; a tested member
    with no p-value counts as not below it, so a control cannot fail on missing values."""
    return [
        m["p"] is not None and m["p"] < REFERENCE_LEVEL
        for p in payloads
        for m in p.get("controls", {}).get(control, {}).values()
        if m["tested"]
    ]


def summarize(records: pd.DataFrame) -> dict[str, Any]:
    """Every gate of the design pilot, read by code, and the decision each one makes.

    A gate's ``role`` is ``"stop"`` or ``"candidate"``. A candidate gate decides whether a
    form ships, and its failure selects the fallback. A stop gate checks the pilot itself;
    ``stop`` lists the stop gates that failed.
    """
    out: dict[str, Any] = {"gates": {}, "recorded": {}, "decisions": {}}
    gates, recorded, decisions = out["gates"], out["recorded"], out["decisions"]

    def gate(name: str, role: str, entry: dict[str, Any], passed: bool) -> bool:
        gates[name] = {**entry, "role": role, "pass": bool(passed)}
        return bool(passed)

    for kind, groups in PARTS.items():
        present = {g: _payloads(records, g) for g in groups}
        present = {g: v for g, v in present.items() if v}
        if not present:
            continue
        passed: dict[str, bool] = {}
        for form, _label in FORMS[kind]:
            verdicts = []
            for group, payloads in present.items():
                names = sorted({n for p in payloads for n in p["forms"][form]})
                tested = [
                    all(p["forms"][form].get(n, {}).get("tested", False) for n in names)
                    for p in payloads
                ]
                gate(
                    f"{group} {form} tested",
                    "stop",
                    {"share": float(np.mean(tested)), "floor": TESTED_SHARE},
                    bool(names) and float(np.mean(tested)) >= TESTED_SHARE,
                )
                for name in names:
                    rate = _rate(_member_hits(payloads, form, name, REFERENCE_LEVEL))
                    verdicts.append(
                        gate(
                            f"{group} {form} {name} reference",
                            "candidate",
                            {**rate, "level": REFERENCE_LEVEL},
                            _reference_gate(rate, REFERENCE_LEVEL),
                        )
                    )
                rate = _rate([_family_hit(p, form) for p in payloads])
                verdicts.append(
                    gate(
                        f"{group} {form} family-wise",
                        "candidate",
                        {**rate, "ceiling": FAMILY_CEILING},
                        _family_gate(rate),
                    )
                )
                recorded[f"{group} {form} omissions"] = sorted(
                    {
                        str(m["omission"])
                        for p in payloads
                        for m in p["forms"][form].values()
                        if m["omission"] is not None
                    }
                )
                recorded[f"{group} {form} groups"] = _spread(
                    [m["groups"] for p in payloads for m in p["forms"][form].values()]
                )
                recorded[f"{group} {form} references"] = sorted(
                    {str(m["reference"]) for p in payloads for m in p["forms"][form].values()}
                )
            passed[form] = bool(verdicts) and all(verdicts)
        decisions[f"{kind} member"] = next(
            (label for form, label in FORMS[kind] if passed[form]), "numbers_only"
        )

        for group, payloads in present.items():
            for control in sorted({c for p in payloads for c in p.get("controls", {})}):
                rate = _rate(_control_hits(payloads, control))
                gate(
                    f"{group} control {control}",
                    "stop",
                    {**rate, "level": REFERENCE_LEVEL, "floor": HIGH * REFERENCE_LEVEL},
                    rate["replicates"] > 0 and rate["low"] > HIGH * REFERENCE_LEVEL,
                )

        band_verdicts = []
        for group, payloads in present.items():
            hits = []
            for p in payloads:
                ps = p["bands"]["p"]
                family = p["bands"]["family"]
                hits.append(any(v is None or v < ALPHA / family for v in ps))
            rate = _rate(hits)
            band_verdicts.append(
                gate(
                    f"{group} bands family-wise",
                    "candidate",
                    {**rate, "ceiling": FAMILY_CEILING},
                    _family_gate(rate),
                )
            )
            if kind == "two_phase":
                for name in TWO_PHASE_WITNESSES:
                    rate = _rate(
                        [
                            p["bands"]["witness"][name] is None
                            or p["bands"]["witness"][name] < REFERENCE_LEVEL
                            for p in payloads
                            if name in p["bands"]["witness"]
                        ]
                    )
                    band_verdicts.append(
                        gate(
                            f"{group} bands witness {name} reference",
                            "candidate",
                            {**rate, "level": REFERENCE_LEVEL},
                            _reference_gate(rate, REFERENCE_LEVEL),
                        )
                    )
                complete = [
                    set(p["bands"]["witness"]) == set(TWO_PHASE_WITNESSES) for p in payloads
                ]
                gate(
                    f"{group} bands witness rows",
                    "stop",
                    {"share": float(np.mean(complete))},
                    all(complete),
                )
            recorded[f"{group} band references"] = sorted(
                {str(p["bands"]["reference"]) for p in payloads}
            )
            for field in ("not_psd", "not_finite"):
                recorded[f"{group} bands {field}"] = _spread(
                    [p["bands"].get(field) for p in payloads]
                )
            recorded[f"{group} seconds"] = _spread(
                records.loc[records["group"] == group, "seconds"].tolist()
            )
        decisions[f"{kind} bands ({BAND_REFERENCES[kind]})"] = (
            "tested" if all(band_verdicts) else "descriptive"
        )

        if kind == "replicate":
            for group, payloads in present.items():
                seen = sorted(
                    {
                        m["design_df"]
                        for p in payloads
                        for form in p["forms"].values()
                        for m in form.values()
                        if m["tested"]
                    }
                    | {p["bands"]["df"] for p in payloads}
                )
                expected = payloads[0]["nu"]
                gate(
                    f"{group} design degrees of freedom",
                    "stop",
                    {"seen": seen, "expected": expected},
                    seen == [expected],
                )
        if kind == "two_phase":
            for group, payloads in present.items():
                counted = [
                    p["family"]
                    == len(p["slopes"]) + sum(m["tested"] for m in p["forms"]["augmented"].values())
                    for p in payloads
                ]
                gate(
                    f"{group} family counted",
                    "stop",
                    {"share": float(np.mean(counted))},
                    all(counted),
                )
    out["stop"] = [
        name for name, entry in gates.items() if entry["role"] == "stop" and not entry["pass"]
    ]
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inverse_weight_calibration_designs_pilot")
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run")
    go.add_argument("--output", type=Path, required=True)
    go.add_argument("--jobs", type=int, default=1)
    go.add_argument("--part", choices=sorted(PARTS), required=True)
    go.add_argument("--shard", type=_shard, default=None)
    go.add_argument("--count", type=int, default=None)
    go.add_argument("--smoke", action="store_true")
    join = commands.add_parser("merge")
    join.add_argument("--output", type=Path, required=True)
    join.add_argument("--count", type=int, default=None)
    join.add_argument("directories", type=Path, nargs="+")
    report = commands.add_parser("summary")
    report.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    if arguments.command == "run":
        if not arguments.smoke and arguments.count is not None:
            raise SystemExit("refused: --count caps a smoke; pass --smoke")
        run(
            arguments.output,
            jobs=arguments.jobs,
            part=arguments.part,
            shard=arguments.shard,
            count=arguments.count,
            smoke=arguments.smoke,
        )
    elif arguments.command == "merge":
        merge(arguments.output, arguments.directories, arguments.count)
    else:
        records = pd.read_parquet(arguments.output / "p0c-designs-records.parquet")
        summary = clean(summarize(records))
        text = json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n"
        (arguments.output / "p0c-designs-summary.json").write_text(text, encoding="utf-8")
        sys.stdout.write(
            json.dumps({"decisions": summary["decisions"], "stop": summary["stop"]}) + "\n"
        )


if __name__ == "__main__":
    main()


__all__ = ["GROUPS", "PARTS", "chunks", "merge", "run", "shard_chunks", "summarize"]
