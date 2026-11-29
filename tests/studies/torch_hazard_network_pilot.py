"""The pilot of ``torch-hazard-network`` (X94 S-b).

Before the run, the gated ``network`` calibration cells, the main-terms controls on the same
draws and the ``oracle`` precondition cells are read on pilot draws at the declared n = 2,000,
with the declared fits of :func:`tests.studies._torch_hazard_network_law.fit`. Each pilot draw
takes its sample, folds and network seeds from streams labelled ``"pilot"``
(:func:`pilot_seeds`), which no declared phase reads, so the pilot shares no seed with any
declared run whatever its size. A ``learners`` draw fits the ``network`` and the ``main_terms``
arm on one sample, as a declared draw does; an ``oracle`` draw fits the oracle on its own.

The committed summary :data:`SUMMARY` holds one row per arm and target: the draws, the bias
against the exact truth, the SD of the estimates, the bias over the SD, the mean reported SE,
the SE ratio, its delta-method SE, the Wald coverage, the mean untargeted plug-in bias, and the
mean CPU seconds per fit (the same for the six targets of a fit). :data:`NOISE` holds, per arm,
the covariance of the six SE ratios' pilot noise, from :data:`BOOTSTRAP` resamples of the
draws, which the sizing rule's pilot group reads. The design test reads both
(``tests/unit/test_torch_hazard_network_design.py``).

The ``network`` and ``main_terms`` rows of the committed summaries were measured at the
current defaults of both learners, those of
:data:`~tests.studies.torch_hazard_network.CONFIGURATION`: a
:class:`~cleverly.learners.torch.HazardNetwork` of four SiLU layers of 64 at ``lr=1e-3`` and
``patience=20``, and :class:`~cleverly.learners.torch.TorchMLPClassifier` slots of two SiLU
layers of 64 at ``lr=3e-3`` and ``patience=40``, on the ``src/`` of commit 3e2046010. The
``main_terms`` fits reproduce those of the first pilot (at the earlier two-layer ReLU defaults)
exactly. The ``oracle`` rows fit no network, so they are the first pilot's 2,000 draws, kept.

Run ``python -m tests.studies.torch_hazard_network_pilot run --group GROUP --start S --draws D
--out FILE`` per block, in this process on one thread, and ``python -m
tests.studies.torch_hazard_network_pilot summarize FILE...`` to write the summary. The per-draw
rows are not committed.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import _torch_hazard_network_law as law
from tests.studies.evidence.seeds import stream_seed
from tests.studies.torch_hazard_network import STUDY

#: The pilot draws per group: ``learners`` (the network arm, with the main-terms arm on the
#: same draws) from 400, the guide's starting size; ``oracle`` at 2,000.
DRAWS = {"learners": 400, "oracle": 2_000}
GROUP_ARMS: dict[str, tuple[law.Arm, ...]] = {
    "learners": ("network", "main_terms"),
    "oracle": ("oracle",),
}
SUMMARY = Path(__file__).with_name("torch_hazard_network_pilot.csv")
NOISE = Path(__file__).with_name("torch_hazard_network_pilot_noise.csv")
PILOT = "pilot"
#: The bootstrap resamples behind :data:`NOISE`, and their seed.
BOOTSTRAP = 2_000
BOOTSTRAP_SEED = 20261473


def pilot_seeds(group: str, draw: int) -> tuple[int, int, law.LearnerSeeds]:
    """The sample seed, fold seed and network seeds of one pilot draw, on the pilot streams."""
    sample = stream_seed(STUDY, "property_sample", PILOT, group, draw)
    fold = stream_seed(STUDY, "fold_partition", PILOT, group, draw)
    seeds = law.LearnerSeeds(
        **{
            slot: stream_seed(STUDY, "learner_seed", PILOT, group, slot, draw)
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


def record(group: str, draw: int) -> list[dict[str, Any]]:
    """The rows of one pilot draw: one per arm of the group and target."""
    sample, fold, seeds = pilot_seeds(group, draw)
    frame = law.draw(law.N, sample)
    truths = law.truths()
    rows: list[dict[str, Any]] = []
    for arm in GROUP_ARMS[group]:
        began = time.process_time()
        result = law.fit(frame, arm, fold, seeds if arm == "network" else None)
        seconds = time.process_time() - began
        initial = law.initial_estimates(result)
        for target, estimate in law.estimates(result).items():
            low, high = estimate.ci
            rows.append(
                {
                    "arm": arm,
                    "target": target,
                    "draw": draw,
                    "estimate": float(estimate.psi),
                    "std_error": float(estimate.std_error),
                    "covered": int(low <= truths[target] <= high),
                    "initial_estimate": initial[target],
                    "cpu_seconds": seconds,
                }
            )
    return rows


def run(group: str, start: int, draws: int, out: Path) -> None:
    """Fit draws ``start`` to ``start + draws - 1`` of ``group`` here, writing as it goes."""
    _initialize()
    rows: list[dict[str, Any]] = []
    for count, draw in enumerate(range(start, start + draws), 1):
        rows.extend(record(group, draw))
        if count % 5 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)


def _ratio(estimates: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """Mean SE over SD per column of ``(draws, targets)`` arrays."""
    return errors.mean(axis=0) / estimates.std(axis=0, ddof=1)


def noise(rows: pd.DataFrame) -> pd.DataFrame:
    """Per arm, the bootstrap covariance of the six SE ratios over the pilot draws."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out = []
    targets = list(law.TARGETS)
    for arm, group in rows.groupby("arm", sort=True):
        wide_est = group.pivot(index="draw", columns="target", values="estimate")[targets]
        wide_se = group.pivot(index="draw", columns="target", values="std_error")[targets]
        estimates, errors = wide_est.to_numpy(), wide_se.to_numpy()
        draws = len(estimates)
        boot = np.empty((BOOTSTRAP, len(targets)))
        for b in range(BOOTSTRAP):
            pick = rng.integers(0, draws, draws)
            boot[b] = _ratio(estimates[pick], errors[pick])
        covariance = np.cov(boot, rowvar=False)
        for i, left in enumerate(targets):
            out.append(
                {"arm": arm, "target": left, **dict(zip(targets, covariance[i], strict=True))}
            )
    return pd.DataFrame(out)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per arm and target."""
    truths = law.truths()
    out = []
    for (arm, target), group in rows.groupby(["arm", "target"], sort=True):
        draws = len(group)
        sd = float(group["estimate"].std(ddof=1))
        mean_se = float(group["std_error"].mean())
        ratio = mean_se / sd
        # The delta-method SE of mean(SE) / SD, with the SE's own spread and the kurtosis.
        se_cv = float(group["std_error"].std(ddof=1)) / mean_se
        centred = group["estimate"] - group["estimate"].mean()
        kurtosis = float(np.mean(centred**4) / np.mean(centred**2) ** 2)
        ratio_se = ratio * float(np.sqrt((se_cv**2 + (kurtosis - 1.0) / 4.0) / draws))
        bias = float(group["estimate"].mean()) - truths[str(target)]
        out.append(
            {
                "arm": arm,
                "target": target,
                "draws": draws,
                "bias": bias,
                "sd": sd,
                "bias_over_sd": bias / sd,
                "mean_se": mean_se,
                "se_ratio": ratio,
                "se_ratio_se": ratio_se,
                "coverage": float(group["covered"].mean()),
                "initial_bias": float(group["initial_estimate"].mean()) - truths[str(target)],
                "cpu_seconds": float(group["cpu_seconds"].mean()),
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    go = sub.add_parser("run")
    go.add_argument("--group", choices=sorted(DRAWS), required=True)
    go.add_argument("--start", type=int, default=0)
    go.add_argument("--draws", type=int, required=True)
    go.add_argument("--out", type=Path, required=True)
    done = sub.add_parser("summarize")
    done.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        run(args.group, args.start, args.draws, args.out)
    else:
        rows = pd.concat([pd.read_csv(f) for f in args.files], ignore_index=True)
        summarize(rows).to_csv(SUMMARY, index=False, float_format="%.6g")
        noise(rows).to_csv(NOISE, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
