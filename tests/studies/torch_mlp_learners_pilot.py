"""The pilot of ``torch-mlp-learners`` (X94 S-a, design review S1).

Before the run, the gated ``mlp`` calibration cells and the ``oracle`` precondition cells are
read on pilot draws at the declared n = 2,000, with the declared fits of
:func:`tests.studies._torch_mlp_law.fit`. Each pilot draw takes its sample, folds and network
seeds from streams labelled ``"pilot"`` (:func:`pilot_seeds`), which no declared phase reads.
The seeds are 32-bit values, so distinct labels do not by themselves keep the values apart:
the design test enumerates them and pins the one value the pilot shares with a declared
stream (a pilot sample seed that is an oracle fold seed) and the one repeat among its own
network seeds.

The committed summary :data:`SUMMARY` holds one row per law and arm: the draws, the bias
against the exact truth 0.5, the SD of the estimates, the bias over the SD, the mean reported
SE, the SE ratio, its delta-method SE, the Wald coverage, the mean untargeted plug-in bias of
the ``mlp`` fits, and the mean CPU seconds per fit. Every ``mlp`` draw also carries the
influence-curve diagnosis of :func:`ic_diagnostics`, summarized over those draws
(``diagnosed``) by :func:`_diagnosis`. The design test reads it
(``tests/unit/test_torch_mlp_learners_design.py``).

**The defaults it ran at.** The ``mlp`` rows ran at the perceptrons' current defaults: SiLU,
``lr=3e-3`` and ``patience=40`` (commit d3582cc4f; ``src/`` changed after it only in its
docstrings and in the one-class classifier's parameter check, which no pilot fit reaches). They
replace a pilot at the earlier defaults (ReLU, ``lr=1e-3``, ``patience=20``) on the same
draws, seeds and streams, which read SE ratios of 0.995 (complete) and 1.038 (missing), each
+- 0.019, and an outcome-network RMSE against ``Q0`` of 0.241 and 0.260. At the new defaults
they read 1.001 and 1.032, each +- 0.020, and 0.193 and 0.214. The ``oracle`` rows fit no
network, so they are the earlier run's, kept unchanged.

The per-draw rows are committed as :data:`DRAWS_FILE`, compact: only the columns
:func:`summarize` reads for the figures the design test checks (:data:`DRAW_COLUMNS`). The
design test recomputes the summary from them, so a reviewer can redo every pilot check.

Run ``python -m tests.studies.torch_mlp_learners_pilot run --arm ARM --start S --draws D --out
FILE --jobs J`` per block (one thread per process; the ``mlp`` arm ran draws 0 to 1,599 in
blocks of 100 with two processes), and ``python -m tests.studies.torch_mlp_learners_pilot
summarize FILE...`` to write the summary and the compact per-draw rows.
"""

from __future__ import annotations

import argparse
import math
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import _torch_mlp_law as law
from tests.studies.evidence.seeds import stream_seed
from tests.studies.torch_mlp_learners import STUDY

#: The pilot draws per law: ``mlp`` 400 (S1) extended to 1,600 (plug-in pass probability below
#: 0.90 on both laws at 400), ``oracle`` extended past the reviewer's 1,000.
DRAWS = {"mlp": 1_600, "oracle": 4_000}
SUMMARY = Path(__file__).with_name("torch_mlp_learners_pilot.csv")
DRAWS_FILE = Path(__file__).with_name("torch_mlp_learners_pilot_draws.csv.gz")
PILOT = "pilot"


def pilot_seeds(target: str, arm: str, draw: int) -> tuple[int, int, law.LearnerSeeds]:
    """The sample seed, fold seed and network seeds of one pilot draw, on the pilot streams."""
    sample = stream_seed(STUDY, "property_sample", PILOT, target, arm, draw)
    fold = stream_seed(STUDY, "fold_partition", PILOT, target, arm, draw)
    seeds = law.LearnerSeeds(
        **{
            slot: stream_seed(STUDY, "learner_seed", PILOT, target, slot, draw)
            for slot in law.LEARNER_SLOTS
        }
    )
    return sample, fold, seeds


def _initialize() -> None:
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    warnings.simplefilter("ignore")
    from cleverly.learners import set_thread_limit

    set_thread_limit(1)


#: The influence-curve standard errors of :func:`ic_diagnostics`: which nuisance is estimated
#: (``n``) and which is the truth (``0``), in the order outcome, treatment, observation.
IC_VARIANTS = {
    "se_ic": "nnn",
    "se_ic_truth": "000",
    "se_ic_q_truth": "0nn",
    "se_ic_g_truth": "n0n",
    "se_ic_pi_truth": "nn0",
}


def ic_diagnostics(frame: pd.DataFrame, result: Any, target: law.Law) -> dict[str, float]:
    """The fit's influence-curve SE rebuilt from its nuisances, and with nuisances swapped.

    The efficient influence curve of the ATE, ``H (Y - Q(A, W)) + Q(1, W) - Q(0, W)`` with
    ``H = Delta [A / (g pi1) - (1 - A) / ((1 - g) pi0)]``, is evaluated on the fit's sample at
    its out-of-fold untargeted ``Qn``, ``gn`` (truncated at the fit's ``g_bounds``) and ``pin``
    (floored at its ``missingness_bound``), and with each of them replaced by the law's truth
    as :data:`IC_VARIANTS` lists. Each value is the curve's SD over ``sqrt(n)``. ``se_ic``
    reproduces the reported SE up to the targeting step, so a gap between the reported SE and
    the empirical SD that one swap closes is carried by that nuisance's error. The row also
    holds each nuisance's root-mean-square error against the truth on the sample, and the mean
    inverse weight ``1 / (g pi1) + 1 / ((1 - g) pi0)`` at the estimates and at the truth.
    """
    nuisance, config = result.nuisance, result.config
    n = len(frame)
    w = frame[list(law.COVARIATES)].to_numpy(dtype=float)
    a = frame["A"].to_numpy(dtype=float)
    control, treated = nuisance.outcome.levels
    estimated_q = (
        np.asarray(nuisance.scaler.unscale_levels(nuisance.outcome.arms[control]), dtype=float),
        np.asarray(nuisance.scaler.unscale_levels(nuisance.outcome.arms[treated]), dtype=float),
    )
    true_q = (law.outcome_mean(np.zeros(n), w), law.outcome_mean(np.ones(n), w))
    estimated_g = np.clip(nuisance.propensity.arm(1.0), *config.g_bounds)
    true_g = law.propensity(w)
    if target == "missing":
        delta = frame["Delta"].to_numpy(dtype=float)
        floor = config.missingness_bound
        estimated_pi = (
            np.maximum(nuisance.missingness[:, 0], floor),
            np.maximum(nuisance.missingness[:, 1], floor),
        )
        true_pi = (law.observation(np.zeros(n), w), law.observation(np.ones(n), w))
    else:
        delta = np.ones(n)
        estimated_pi = true_pi = (np.ones(n), np.ones(n))
    y = np.where(delta == 1, frame["Y"].to_numpy(dtype=float), 0.0)

    def curve_se(q: tuple[np.ndarray, ...], g: np.ndarray, pi: tuple[np.ndarray, ...]) -> float:
        at_a = np.where(a == 1, q[1], q[0])
        clever = delta * (a / (g * pi[1]) - (1 - a) / ((1 - g) * pi[0]))
        return float(np.std(clever * (y - at_a) + q[1] - q[0], ddof=1) / math.sqrt(n))

    choices = {
        "n": (estimated_q, estimated_g, estimated_pi),
        "0": (true_q, true_g, true_pi),
    }
    row = {
        name: curve_se(
            choices[code[0]][0],
            choices[code[1]][1],
            choices[code[2]][2],
        )
        for name, code in IC_VARIANTS.items()
    }

    def at_observed(pair: tuple[np.ndarray, ...]) -> np.ndarray:
        return np.where(a == 1, pair[1], pair[0])

    def weight(g: np.ndarray, pi: tuple[np.ndarray, ...]) -> float:
        return float(np.mean(1 / (g * pi[1]) + 1 / ((1 - g) * pi[0])))

    row["q_rmse"] = float(np.sqrt(np.mean((at_observed(estimated_q) - at_observed(true_q)) ** 2)))
    row["g_rmse"] = float(np.sqrt(np.mean((estimated_g - true_g) ** 2)))
    row["pi_rmse"] = float(
        np.sqrt(np.mean((at_observed(estimated_pi) - at_observed(true_pi)) ** 2))
    )
    row["weight"] = weight(estimated_g, estimated_pi)
    row["weight_truth"] = weight(true_g, true_pi)
    return row


#: The per-draw columns committed in :data:`DRAWS_FILE`. A summary from them carries NaN for
#: the columns it cannot compute (the untargeted bias, the CPU seconds, and the ``g`` and
#: ``pi`` errors), which no check reads.
DRAW_COLUMNS = (
    "arm",
    "law",
    "draw",
    "estimate",
    "std_error",
    "covered",
    *IC_VARIANTS,
    "q_rmse",
    "weight",
    "weight_truth",
)


def record(job: tuple[str, str, int]) -> dict[str, Any]:
    """One pilot fit."""
    arm, target, draw = job
    sample, fold, seeds = pilot_seeds(target, arm, draw)
    frame = law.draw(target, law.N, sample)  # type: ignore[arg-type]
    began = time.process_time()
    result = law.fit(frame, arm, target, fold, seeds if arm == "mlp" else None)  # type: ignore[arg-type]
    seconds = time.process_time() - began
    estimate = result[law.ESTIMAND]
    low, high = estimate.ci
    return {
        "arm": arm,
        "law": target,
        "draw": draw,
        "estimate": float(estimate.psi),
        "std_error": float(estimate.std_error),
        "covered": int(low <= law.TRUTH <= high),
        "initial_estimate": law.untargeted_ate(result) if arm == "mlp" else np.nan,
        "cpu_seconds": seconds,
        **ic_diagnostics(frame, result, target),  # type: ignore[arg-type]
    }


def run(arm: str, start: int, draws: int, out: Path, jobs: int) -> None:
    """Fit draws ``start`` to ``start + draws - 1`` of ``arm`` on both laws, writing as it goes."""
    work = [(arm, target, d) for d in range(start, start + draws) for target in law.LAWS]
    rows: list[dict[str, Any]] = []
    with Pool(jobs, initializer=_initialize) as pool:
        for row in pool.imap_unordered(record, work):
            rows.append(row)
            if len(rows) % 20 == 0:
                pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)


def _diagnosis(group: pd.DataFrame, sd: float) -> dict[str, float]:
    """The :func:`ic_diagnostics` of the draws that carry them, as ratios to the empirical SD.

    ``diagnosed`` counts those draws. Each ``<variant>_ratio`` is the mean of that
    influence-curve SE over the SD of all the group's estimates, so a swap that brings its
    ratio to that of ``se_ic_truth_ratio`` names the nuisance that carries the gap.
    ``diagnosed_se_ratio`` is the mean reported SE of the same draws over the same SD, so
    ``se_ic_ratio`` and it are paired: the rebuilt and the reported SE over one draw set. The
    error and weight columns are means over the same draws.
    """
    diagnosed = group.dropna(subset=["se_ic"]) if "se_ic" in group else group.iloc[:0]
    out: dict[str, float] = {"diagnosed": float(len(diagnosed))}
    out["diagnosed_se_ratio"] = (
        float(diagnosed["std_error"].mean()) / sd if len(diagnosed) else float("nan")
    )
    for name in IC_VARIANTS:
        out[f"{name}_ratio"] = (
            float(diagnosed[name].mean()) / sd if len(diagnosed) else float("nan")
        )
    for name in ("q_rmse", "g_rmse", "pi_rmse", "weight", "weight_truth"):
        out[name] = _mean(diagnosed, name)
    return out


def _mean(group: pd.DataFrame, column: str) -> float:
    """The column's mean, or NaN for an empty group or a column the rows do not carry."""
    return float(group[column].mean()) if column in group and len(group) else float("nan")


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per law and arm."""
    out = []
    for (arm, target), group in rows.groupby(["arm", "law"], sort=True):
        draws = len(group)
        sd = float(group["estimate"].std(ddof=1))
        mean_se = float(group["std_error"].mean())
        ratio = mean_se / sd
        # The delta-method SE of mean(SE) / SD from the SE's own spread and the estimates'
        # kurtosis; it has no covariance term between the mean SE and the SD.
        se_cv = float(group["std_error"].std(ddof=1)) / mean_se
        centred = group["estimate"] - group["estimate"].mean()
        kurtosis = float(np.mean(centred**4) / np.mean(centred**2) ** 2)
        ratio_se = ratio * float(np.sqrt((se_cv**2 + (kurtosis - 1.0) / 4.0) / draws))
        bias = float(group["estimate"].mean()) - law.TRUTH
        out.append(
            {
                "arm": arm,
                "law": target,
                "draws": draws,
                "bias": bias,
                "sd": sd,
                "bias_over_sd": bias / sd,
                "mean_se": mean_se,
                "se_ratio": ratio,
                "se_ratio_se": ratio_se,
                "coverage": float(group["covered"].mean()),
                "initial_bias": _mean(group, "initial_estimate") - law.TRUTH,
                "cpu_seconds": _mean(group, "cpu_seconds"),
                **_diagnosis(group, sd),
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    go = sub.add_parser("run")
    go.add_argument("--arm", choices=sorted(DRAWS), required=True)
    go.add_argument("--start", type=int, default=0)
    go.add_argument("--draws", type=int, required=True)
    go.add_argument("--out", type=Path, required=True)
    go.add_argument("--jobs", type=int, default=1)
    done = sub.add_parser("summarize")
    done.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        run(args.arm, args.start, args.draws, args.out, args.jobs)
    else:
        rows = pd.concat([pd.read_csv(f) for f in args.files], ignore_index=True)
        summarize(rows).to_csv(SUMMARY, index=False, float_format="%.6g")
        rows.sort_values(["arm", "law", "draw"]).loc[:, list(DRAW_COLUMNS)].to_csv(
            DRAWS_FILE,
            index=False,
            float_format="%.8g",
            compression={"method": "gzip", "mtime": 0},
        )


if __name__ == "__main__":
    main()
