"""The diagnosis probe of (C), the nonnegative outcome on the log ratio (X159 fix item).

Not a study and not a pilot of a run: (C) is declared and not run, because its pilot read EP
0.45 and 0.27 above the oracle at 4,000 on its complex laws
(:data:`tests.studies.ep_outcome_types.NOT_RUN_READING`).  This probe asks whether that excess
is an EP code defect or an estimator limit, on the two complex laws, with EP, the T-learner and
the oracle read on the same draws (stream ``c_probe``), 30 draws at 1,000 and 4,000:

1. nuisance isolation: the true regression with the estimated ``g`` (``true_mu``), the
   estimated regression with the true ``g`` (``true_g``), both true (``true_both``);
2. the ensemble's clip floor: 1e-3 (``ensemble``, the declaration's), 1e-2 (``floor_1e-2``) and
   the law's true minimum scaled mean (``floor_true_min``);
3. the sieve size: the schedule, ``k + 2`` (``size_plus2``) and ``k + 4`` (``size_plus4``);
4. an ``n`` ladder: the ensemble at 16,000 as well (``ensemble`` at ``n`` = 16,000);
5. the score equations after debiasing on every ``ensemble`` fit: the largest absolute
   weighted mean score of a debiasing feature before and after its regression.

Each line of the raw file is one (law, ``n``, draw, variant)::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -m tests.studies.ep_outcome_types_c_probe --raw <scratch>/c_probe.jsonl --jobs 4
    python -m tests.studies.ep_outcome_types_c_probe --raw <scratch>/c_probe.jsonl --summarize

The summary is ``ep_outcome_types_c_probe.csv`` beside this module.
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
from sklearn.base import BaseEstimator, ClassifierMixin

from tests.studies import ep_outcome_types as study
from tests.studies.evidence.seeds import stream_seed

STREAM = "c_probe"
LAWS = ("nonnegative_d3_complex_moderate", "nonnegative_d3_complex_limited")
DRAWS = 30
SIZES = (1_000, 4_000)
LADDER_N = 16_000
VARIANTS = (
    "ensemble",
    "true_mu",
    "true_g",
    "true_both",
    "floor_1e-2",
    "floor_true_min",
    "size_plus2",
    "size_plus4",
)
PROBE_CSV = Path(__file__).with_name("ep_outcome_types_c_probe.csv")


class TruePropensity(BaseEstimator, ClassifierMixin):
    """The law's true ``P(A = 1 | W)``; it reads ``[W1, W2, W3]`` and learns nothing."""

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, law: str = LAWS[0]) -> None:
        self.law = law

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> TruePropensity:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        p = study.propensity(study.LAW_BY_LABEL[self.law], np.asarray(X, dtype=float))
        return np.column_stack([1.0 - p, p])


def true_min_scaled_mean(law: study.Law, grid: int = 81) -> float:
    """The smallest true mean of ``Y / 10`` over a grid of ``[-1, 1]^3``, both arms."""
    axis = np.linspace(-1.0, 1.0, grid)
    w = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    one, zero = study.arm_means(law, w)
    return float(min(one.min(), zero.min()) / study.OUTCOME_SCALE)


def _fit(law: study.Law, frame: pd.DataFrame, variant: str, replicate: int) -> Any:
    from cleverly import CausalStudy, ConditionalContrast, PointTreatment
    from cleverly.bases import Sieve

    settings = study.learner_settings(law, "ensemble", replicate)
    size: Any = study.schedule
    # The declared family stops at SIEVE_MAX, which the schedule passes at the 16,000 ladder
    # rung; the probe widens the family to the schedule's size there (the declared run never
    # reaches 16,000).
    max_size = max(study.SIEVE_MAX, study.schedule(len(frame)))
    if variant in ("true_mu", "true_both"):
        settings["outcome_learner"] = study.OffsetRegressor(law.label, 0.0)
        settings["outcome_by_arm"] = False
    if variant in ("true_g", "true_both"):
        settings["treatment_learner"] = TruePropensity(law.label)
    if variant == "floor_1e-2":
        settings["outcome_learner"] = study.regression_ensemble((1e-2, 1.0))
    if variant == "floor_true_min":
        settings["outcome_learner"] = study.regression_ensemble((true_min_scaled_mean(law), 1.0))
    if variant.startswith("size_plus"):
        extra = int(variant.removeprefix("size_plus"))

        def size(n: int, extra: int = extra) -> int:
            return study.schedule(n) + extra

        max_size += 4
    effect = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=law.columns)
    ).identify(ConditionalContrast(study.modifiers(law), scale=law.scale))
    sieve = Sieve.default(study.modifiers(law), max_size=max_size, size=size)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return effect.estimate("ep", sieve=sieve, **settings)


def one(task: tuple[str, int, int, str]) -> dict[str, Any]:
    label, n, replicate, variant = task
    law = study.LAW_BY_LABEL[label]
    seed = stream_seed(study.STUDY, STREAM, label, n, replicate)
    frame = study.sample(law, n, np.random.default_rng(seed))
    start = time.process_time()
    fit = _fit(law, frame, variant, replicate)
    out = study.curves(law, frame, fit)
    record: dict[str, Any] = {
        "law": label,
        "n": n,
        "r": replicate,
        "variant": variant,
        "ep": math.log(out["ep"] / out["oracle"]),
        "t_learner": math.log(out["t_learner"] / out["oracle"]),
        "oracle_ise": out["oracle"],
        "ep_ise": out["ep"],
        "mu_l2": out["mu_l2"],
        "pi_l2": out["pi_l2"],
        "clipped": out["clipped"],
        "size": out["size"],
        "seconds": time.process_time() - start,
    }
    if variant == "ensemble":
        scores = fit.diagnostics.score_equations()
        record["score_before"] = float(np.max(np.abs(np.asarray(scores.before))))
        record["score_after"] = float(np.max(np.abs(np.asarray(scores.after))))
    return record


def tasks() -> list[tuple[str, int, int, str]]:
    out = [
        (label, n, r, variant)
        for r in range(DRAWS)
        for label in LAWS
        for n in SIZES
        for variant in VARIANTS
    ]
    out += [(label, LADDER_N, r, "ensemble") for r in range(DRAWS) for label in LAWS]
    return out


def summarize(raw: Path) -> pd.DataFrame:
    frame = pd.read_json(raw, lines=True)
    rows = []
    for (label, n, variant), group in frame.groupby(["law", "n", "variant"]):
        for column in group.columns:
            if column in ("law", "n", "r", "variant"):
                continue
            values = group[column].dropna().to_numpy(dtype=float)
            if values.size < 2:
                continue
            rows.append(
                {
                    "law": label,
                    "n": int(n),
                    "variant": variant,
                    "statistic": column,
                    "draws": values.size,
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                }
            )
    return pd.DataFrame(rows).sort_values(["law", "variant", "statistic", "n"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--summarize", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.summarize:
        summarize(arguments.raw).to_csv(PROBE_CSV, index=False, float_format="%.6g")
        return 0
    done = set()
    if arguments.raw.exists():
        for line in arguments.raw.read_text().splitlines():
            record = json.loads(line)
            done.add((record["law"], record["n"], record["r"], record["variant"]))
    todo = [task for task in tasks() if task not in done]
    with arguments.raw.open("a") as handle, Pool(arguments.jobs) as pool:
        for record in pool.imap_unordered(one, todo):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
