"""The pilot of the ``ep-outcome-types`` study (X159 plan rev 4, section 4).

A pilot, not a result.  It estimates, per group, the mean and SD of every statistic the sizing
rule and the design test read: each log ISE ratio against the oracle, the oracle's ISE (the
signal floor's denominator), the oracle Hessian check, the nuisance errors, the clipped share,
the per-replicate cost; on the rescue laws the unit-weight mutation of the debiasing (the 1/pi
witness) and, on (C), EP with the true regression (``c = 0``, the sanity cell); and on (B) each
estimator's error per coefficient, the mutation's included.
:func:`tests.studies.ep_outcome_types.design_numbers` reads the committed summary,
``ep_outcome_types_pilot.csv`` beside this module.

Every draw comes from ``stream_seed(STUDY, "pilot", label, r)``, disjoint from the run's
``property_sample`` stream and its primary ``SEED``.  The raw file is appended one replicate per
line, so a stopped pilot resumes where it stopped::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -m tests.studies.ep_outcome_types_pilot --raw <scratch>/pilot.jsonl --jobs 4
    python -m tests.studies.ep_outcome_types_pilot --raw <scratch>/pilot.jsonl --summarize

The signal floor's denominator, the oracle's mean ISE at n = 4,000, needs no nuisance fit, so a
separate oracle-only pilot reads it on :data:`~tests.studies.ep_outcome_types.FLOOR_DRAWS` draws
per law (stream ``floor_pilot``) into ``ep_outcome_types_floor.csv``::

    python -m tests.studies.ep_outcome_types_pilot --raw unused --floor --jobs 4
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import conditional_projection as projection
from tests.studies import ep_outcome_types as study
from tests.studies.evidence.seeds import stream_seed

STREAM = "pilot"

#: Pilot replicates per gated curve group, and of (B).
REPLICATES = 30
FIXED_REPLICATES = 300

PILOT_CSV = study.PILOT_CSV


def _ratio(values: dict[str, float], name: str) -> float:
    return math.log(values[name] / values["oracle"])


def curve_replicate(label: str, replicate: int) -> dict[str, Any]:
    group = study.GROUP_BY_LABEL[label]
    law = study.LAW_BY_LABEL[group.law]
    frame, _ = study.draw_from_seed(
        label, group.n, stream_seed(study.STUDY, STREAM, label, replicate)
    )
    start = time.process_time()
    fitted = study.fit_replicate(law, group.n, frame, replicate)
    out: dict[str, Any] = {"group": label, "r": replicate}
    out["seconds"] = time.process_time() - start
    ensemble = fitted["ensemble"]
    for name in ("ep", "t_learner", "dr_learner"):
        if name in ensemble:
            out[name] = _ratio(ensemble, name)
    out["oracle_ise"] = ensemble["oracle"]
    out["product"] = ensemble["mu_l2"] * ensemble["pi_l2"]
    for name in ("oracle_pd", "clipped"):
        if name in ensemble:
            out[name] = ensemble[name]
    for learner in law.rescue_learners:
        out[f"ep_{learner}"] = _ratio(fitted[learner], "ep")
        out[f"t_{learner}"] = _ratio(fitted[learner], "t_learner")
    if law.rescue:
        wrong = study.mutated(
            lambda: study.curves(
                law, frame, study.fit_ep(law, frame, "offset", replicate, size=study.schedule)
            )
        )
        out["ep_offset_unit_weight"] = _ratio(wrong, "ep")
        if law.outcome == study.NONNEGATIVE:
            true = study.curves(
                law, frame, study.fit_ep(law, frame, "offset_c0", replicate, size=study.schedule)
            )
            out["ep_offset_c0"] = _ratio(true, "ep")
    return out


def fixed_replicate(replicate: int) -> dict[str, Any]:
    label = study.FIXED_LABEL
    frame, _ = study.draw_from_seed(
        label, study.FIXED_N, stream_seed(study.STUDY, STREAM, label, replicate)
    )
    truth = study.fixed_truth()
    start = time.process_time()
    fitted = study.fit_fixed(frame, replicate)
    seconds = time.process_time() - start
    begin = time.process_time()
    study.fit_tmle(frame, replicate)
    tmle_seconds = time.process_time() - begin
    wrong = study.mutated(
        lambda: study._ep_coefficients(study.fit_fixed_ep(frame, "rescue", replicate))
    )
    out: dict[str, Any] = {"group": label, "r": replicate, "seconds": seconds}
    out["tmle_seconds"] = tmle_seconds
    for term in projection.TERMS:
        name = projection.TERM_LABELS[term]
        for estimator in ("ep", "tmle", "ep_rescue", "plug_in_rescue"):
            out[f"{estimator}_{name}"] = fitted[estimator][term] - truth[term]
        out[f"ep_rescue_unit_weight_{name}"] = wrong[term] - truth[term]
        out[f"ep_minus_tmle_{name}"] = fitted["ep"][term] - fitted["tmle"][term]
    return out


def one(task: tuple[str, int]) -> dict[str, Any]:
    label, replicate = task
    if label == study.FIXED_LABEL:
        return fixed_replicate(replicate)
    return curve_replicate(label, replicate)


def tasks(order: list[str] | None = None) -> list[tuple[str, int]]:
    """Every pilot task: (B) first, then the rescue laws, the other d = 3 laws, then d = 20."""
    out = [(study.FIXED_LABEL, r) for r in range(FIXED_REPLICATES)]

    def rank(law: study.Law) -> int:
        return 0 if law.rescue else (1 if law.dimension == 3 else 2)

    laws = sorted(study.LAWS, key=rank)
    if order is not None:
        laws = [law for law in laws if law.label in order]
    for law in laws:
        for r in range(REPLICATES):
            for n in law.gated_n:
                out.append((study.group_label(law.label, n), r))
    return out


def summarize(raw: Path) -> pd.DataFrame:
    """One row per group and statistic: replicates, mean and SD."""
    frame = pd.read_json(raw, lines=True)
    rows = []
    for label, group in frame.groupby("group"):
        for column in group.columns:
            if column in ("group", "r"):
                continue
            values = group[column].dropna().to_numpy(dtype=float)
            if values.size < 2:
                continue
            rows.append(
                {
                    "group": label,
                    "statistic": column,
                    "replicates": values.size,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                }
            )
    return pd.DataFrame(rows).sort_values(["group", "statistic"])


def floor_law(label: str) -> dict[str, Any]:
    law = study.LAW_BY_LABEL[label]
    values = study.oracle_ise_draws(law, 4_000, study.FLOOR_DRAWS)
    return {
        "law": label,
        "draws": values.size,
        "mean": float(np.mean(values)),
        "se": float(np.std(values, ddof=1) / math.sqrt(values.size)),
    }


def floor(jobs: int) -> None:
    """The oracle-only floor pilot: :data:`tests.studies.ep_outcome_types.FLOOR_CSV`."""
    with Pool(jobs) as pool:
        rows = pool.map(floor_law, [law.label for law in study.LAWS])
    pd.DataFrame(rows).to_csv(study.FLOOR_CSV, index=False, float_format="%.6g")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="the jsonl of replicates")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--laws", nargs="*", default=None, help="only these curve laws")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--floor", action="store_true", help="run the oracle-only floor pilot")
    arguments = parser.parse_args(argv)
    if arguments.floor:
        floor(arguments.jobs)
        return 0
    if arguments.summarize:
        summarize(arguments.raw).to_csv(PILOT_CSV, index=False, float_format="%.6g")
        return 0
    done = set()
    if arguments.raw.exists():
        for line in arguments.raw.read_text().splitlines():
            record = json.loads(line)
            done.add((record["group"], record["r"]))
    todo = [task for task in tasks(arguments.laws) if task not in done]
    with arguments.raw.open("a") as handle, Pool(arguments.jobs) as pool:
        for record in pool.imap_unordered(one, todo):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
    return 0


__all__ = ["PILOT_CSV", "REPLICATES", "STREAM"]

if __name__ == "__main__":
    raise SystemExit(main())
