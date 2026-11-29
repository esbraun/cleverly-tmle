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

**The diagnosis.** Every one of the 400 ``network`` draws was refitted, on the same seeds, by
``diagnose``, which reproduces the pilot's estimate and SE bitwise and adds the
influence-curve diagnosis of :func:`ic_diagnostics`: the curve rebuilt from the fit's own
out-of-fold nuisances, and the same curve with exactly one nuisance (the hazards, the
treatment or the censoring) replaced by the law's truth. Its per-draw rows are committed,
compact, as :data:`DIAGNOSIS` (:data:`DIAGNOSIS_COLUMNS`), and :func:`diagnosis` summarizes
them; the design test reads both. The other per-draw rows of the pilot are not committed.

Run ``python -m tests.studies.torch_hazard_network_pilot run --group GROUP --start S --draws D
--out FILE`` per block, in this process on one thread, and ``python -m
tests.studies.torch_hazard_network_pilot summarize FILE...`` to write the summary. ``python -m
tests.studies.torch_hazard_network_pilot diagnose --start S --draws D --out FILE`` refits
``network`` draws with the diagnosis, and ``python -m tests.studies.torch_hazard_network_pilot
compact FILE...`` writes :data:`DIAGNOSIS` from its blocks.
"""

from __future__ import annotations

import argparse
import math
import os
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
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
DIAGNOSIS = Path(__file__).with_name("torch_hazard_network_pilot_diagnosis.csv.gz")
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


# --------------------------------------------------------------------------------- the diagnosis

#: The influence-curve SEs of :func:`ic_diagnostics`: which nuisance is the fit's estimate
#: (``n``) and which the law's truth (``0``), in the order hazards, treatment, censoring.
IC_VARIANTS = {
    "se_ic": "nnn",
    "se_ic_truth": "000",
    "se_ic_h_truth": "0nn",
    "se_ic_g_truth": "n0n",
    "se_ic_c_truth": "nn0",
}

#: The level code of each regimen of the fits, which indexes the level axis of the hazards.
LEVELS = dict(law.REGIMENS)


@dataclass(frozen=True)
class Nuisances:
    """The three nuisances of a hazard fit at each treatment level ``a`` of :data:`LEVELS`.

    ``hazards[a]`` is ``(n, T, 2)``, the cause-specific hazards ``lambda_l(k | a, W)``;
    ``treatment[a]`` is ``(n,)``, ``g(a | W)``; ``kept[a]`` is ``(n, T)``, the probability
    ``P(C_k = 1 | a, W)`` of staying uncensored at node ``k``.
    """

    hazards: Mapping[int, np.ndarray]
    treatment: Mapping[int, np.ndarray]
    kept: Mapping[int, np.ndarray]


def fitted_nuisances(result: Any) -> Nuisances:
    """A fit's own out-of-fold nuisances: its initial hazards and its mechanism's predictions."""
    mechanism = result.mechanism
    initial = np.asarray(result.initial_hazards.hazards, dtype=float)
    return Nuisances(
        hazards={a: initial[:, :, a, :] for a in LEVELS.values()},
        treatment={a: np.asarray(mechanism.treatment[0][r], float) for r, a in LEVELS.items()},
        kept={
            a: np.column_stack([np.asarray(m[r], float) for m in mechanism.censoring])
            for r, a in LEVELS.items()
        },
    )


def true_nuisances(frame: pd.DataFrame) -> Nuisances:
    """The law's own nuisances on the units of ``frame``."""
    w = frame[list(law.COVARIATES)].to_numpy(dtype=float)
    n = len(w)
    treated = law.propensity(w)
    hazards, treatment, kept = {}, {}, {}
    for a in LEVELS.values():
        arm = np.full(n, float(a))
        hazards[a] = np.stack([np.column_stack(law.hazards(k, arm, w)) for k in law.NODES], 1)
        treatment[a] = treated if a == 1 else 1.0 - treated
        kept[a] = np.tile((1.0 - law.censoring(arm, w))[:, None], (1, law.N_TIMES))
    return Nuisances(hazards, treatment, kept)


def _observed(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    """``(n, T)`` indicators, zero where the unit has left the study (``NaN``)."""
    return np.nan_to_num(np.column_stack([frame[c].to_numpy(dtype=float) for c in columns]))


def cumulative_weight(
    treatment: np.ndarray, kept: np.ndarray, bounds: tuple[float, float]
) -> np.ndarray:
    """``(n, T)`` ``g(a | W) prod_{s <= k} P(C_s = 1 | a, W)``, truncated at the fit's ``g_bounds``."""
    return np.clip(treatment[:, None] * np.cumprod(kept, axis=1), *bounds)


def incidence_curve(
    frame: pd.DataFrame,
    level: int,
    horizon: int,
    hazards: np.ndarray,
    weight: np.ndarray,
) -> tuple[np.ndarray, float]:
    """The efficient influence curve of ``F_1(horizon | level)`` and the plug-in, per unit.

    ``sum_{k <= horizon} 1{A = a} R_k / w_k (Z_k - Q_k) + F_1(horizon | a, W) - mean``, with
    ``R_k = C_k`` (event-free before ``k`` and uncensored at ``k``), ``w_k`` the cumulative
    weight of :func:`cumulative_weight`, ``Q_k`` the cause-1 incidence by the horizon given at
    risk at ``k`` from ``hazards``, and ``Z_k = dN_1k + (1 - dN_1k - dN_2k) Q_{k+1}``, as in
    :func:`tests.studies._torch_hazard_network_law.martingale_variance`.
    """
    n = len(frame)
    a = frame["A"].to_numpy(dtype=float)
    at_risk = _observed(frame, law.CENSORING_COLUMNS)
    first = _observed(frame, law.EVENT_COLUMNS["cause1"])
    second = _observed(frame, law.EVENT_COLUMNS["cause2"])
    later = np.zeros((n, horizon + 1))
    for k in range(horizon, 0, -1):
        one, two = hazards[:, k - 1, 0], hazards[:, k - 1, 1]
        later[:, k - 1] = one + (1.0 - one - two) * later[:, k]
    plug_in = later[:, 0]
    out = plug_in - plug_in.mean()
    followed = (a == level).astype(float)
    for k in range(1, horizon + 1):
        z = first[:, k - 1] + (1.0 - first[:, k - 1] - second[:, k - 1]) * later[:, k]
        out = out + followed * at_risk[:, k - 1] / weight[:, k - 1] * (z - later[:, k - 1])
    return out, float(plug_in.mean())


def target_curve(
    frame: pd.DataFrame,
    target: str,
    nuisances: tuple[Nuisances, Nuisances, Nuisances],
    bounds: tuple[float, float],
) -> np.ndarray:
    """One target's curve with its hazards, treatment and censoring from ``nuisances``."""
    hazards, treatment, kept = nuisances
    _, horizon, kind = law.TARGETS[target]

    def at(level: int) -> np.ndarray:
        weight = cumulative_weight(treatment.treatment[level], kept.kept[level], bounds)
        return incidence_curve(frame, level, horizon, hazards.hazards[level], weight)[0]

    return at(1) - at(0) if kind == "rd" else at(int(kind))


def clever_error(frame: pd.DataFrame, result: Any, fitted: Nuisances) -> float:
    """The largest relative gap between a fit's stored clever covariates and their rebuild.

    The fit stores, per regimen, cause and horizon, ``1{A = a} / w_k`` on each scored node's
    units at risk; the rebuild is :func:`cumulative_weight` at the fit's own ``g`` and
    censoring.
    """
    a = frame["A"].to_numpy(dtype=float)
    bounds = result.config.g_bounds
    worst = 0.0
    for key, fit in result.fits.items():
        level = LEVELS[key.split(",", 1)[0]]
        weight = cumulative_weight(fitted.treatment[level], fitted.kept[level], bounds)
        for node in fit.scored_nodes:
            mask = node.at_risk
            mine = ((a == level) / weight[:, node.time - 1])[mask]
            gap = np.abs(np.asarray(node.clever, float)[mask] - mine) / np.maximum(mine, 1e-12)
            worst = max(worst, float(gap.max(initial=0.0)))
    return worst


def ic_diagnostics(
    frame: pd.DataFrame, result: Any, fitted: Nuisances | None = None
) -> dict[str, dict[str, float]]:
    """Each target's influence-curve SE rebuilt from the fit's nuisances, and with one swapped.

    The curve of :func:`incidence_curve` is evaluated at the fit's out-of-fold initial
    hazards, its ``g`` and its censoring (``fitted``, by default :func:`fitted_nuisances`),
    truncated at its ``g_bounds``, and with nuisances replaced by the law's truth as
    :data:`IC_VARIANTS` lists. Each value is the curve's SD over ``sqrt(n)``. ``se_ic``
    reproduces the reported SE up to the targeting step (the reported curve is at the
    targeted hazards), and ``ic_corr`` is the correlation of the two curves, so a gap between
    the reported SE and the empirical SD that a swap closes is carried by that nuisance's
    error. Each target's row also holds the rebuilt one-step estimate, the root-mean-square
    error of each nuisance against the truth at the target's levels, the mean inverse weight
    at ``t = 4`` at the estimates and at the truth, and :func:`clever_error`.
    """
    fitted = fitted_nuisances(result) if fitted is None else fitted
    truth = true_nuisances(frame)
    bounds = result.config.g_bounds
    n = len(frame)
    clever = clever_error(frame, result, fitted)
    choice = {"n": fitted, "0": truth}
    out: dict[str, dict[str, float]] = {}
    for target, (name, _, kind) in law.TARGETS.items():
        row: dict[str, float] = {}
        for variant, code in IC_VARIANTS.items():
            picked = (choice[code[0]], choice[code[1]], choice[code[2]])
            curve = target_curve(frame, target, picked, bounds)
            row[variant] = float(np.std(curve, ddof=1) / math.sqrt(n))
            if variant == "se_ic":
                reported = np.asarray(result[name].influence_curve, dtype=float)
                row["ic_corr"] = float(np.corrcoef(curve, reported)[0, 1])
        levels = (1, 0) if kind == "rd" else (int(kind),)

        def rmse(field: str, levels: tuple[int, ...] = levels) -> float:
            errors = [
                np.ravel(getattr(fitted, field)[a] - getattr(truth, field)[a]) for a in levels
            ]
            return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))

        def weight(nuisance: Nuisances, levels: tuple[int, ...] = levels) -> float:
            return float(
                np.mean(
                    [
                        np.mean(
                            1.0
                            / cumulative_weight(nuisance.treatment[a], nuisance.kept[a], bounds)[
                                :, -1
                            ]
                        )
                        for a in levels
                    ]
                )
            )

        row["h_rmse"] = rmse("hazards")
        row["g_rmse"] = rmse("treatment")
        row["c_rmse"] = rmse("kept")
        row["weight"] = weight(fitted)
        row["weight_truth"] = weight(truth)
        row["clever_error"] = clever
        out[target] = row
    return out


def diagnose(start: int, draws: int, out: Path) -> None:
    """Refit ``network`` draws ``start`` to ``start + draws - 1`` with :func:`ic_diagnostics`."""
    _initialize()
    rows: list[dict[str, Any]] = []
    for count, draw in enumerate(range(start, start + draws), 1):
        sample, fold, seeds = pilot_seeds("learners", draw)
        frame = law.draw(law.N, sample)
        result = law.fit(frame, "network", fold, seeds)
        diagnosed = ic_diagnostics(frame, result)
        for target, (name, _, _) in law.TARGETS.items():
            estimate = result[name]
            rows.append(
                {
                    "target": target,
                    "draw": draw,
                    "estimate": float(estimate.psi),
                    "std_error": float(estimate.std_error),
                    **diagnosed[target],
                }
            )
        if count % 5 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)


#: The per-draw columns committed in :data:`DIAGNOSIS`.
DIAGNOSIS_COLUMNS = (
    "target",
    "draw",
    "estimate",
    "std_error",
    *IC_VARIANTS,
    "ic_corr",
    "h_rmse",
    "g_rmse",
    "c_rmse",
    "weight",
    "weight_truth",
    "clever_error",
)


def diagnosis(rows: pd.DataFrame) -> pd.DataFrame:
    """Per target, the diagnosis of :func:`ic_diagnostics` as ratios to the empirical SD.

    ``se_ratio`` is the mean reported SE over the SD of the diagnosed draws' estimates and
    each ``<variant>_ratio`` the mean of that curve's SE over the same SD, so a swap that
    brings its ratio to ``se_ic_truth_ratio`` names the nuisance that carries the excess.
    ``rebuild_gap`` is the mean per-draw ``se_ic / std_error - 1`` and ``rebuild_gap_median``
    its median; ``ic_corr_min`` the least curve correlation and ``clever_error_max`` the
    largest :func:`clever_error`. The error and weight columns are means.
    """
    out = []
    for target in law.TARGETS:
        group = rows.loc[rows["target"] == target]
        sd = float(group["estimate"].std(ddof=1))
        gap = group["se_ic"] / group["std_error"] - 1.0
        row: dict[str, Any] = {
            "target": target,
            "diagnosed": len(group),
            "se_ratio": float(group["std_error"].mean()) / sd,
        }
        for variant in IC_VARIANTS:
            row[f"{variant}_ratio"] = float(group[variant].mean()) / sd
        row["rebuild_gap"] = float(gap.mean())
        row["rebuild_gap_median"] = float(gap.median())
        row["ic_corr_min"] = float(group["ic_corr"].min())
        row["clever_error_max"] = float(group["clever_error"].max())
        for column in ("h_rmse", "g_rmse", "c_rmse", "weight", "weight_truth"):
            row[column] = float(group[column].mean())
        out.append(row)
    return pd.DataFrame(out)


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
    check = sub.add_parser("diagnose")
    check.add_argument("--start", type=int, default=0)
    check.add_argument("--draws", type=int, required=True)
    check.add_argument("--out", type=Path, required=True)
    compact = sub.add_parser("compact")
    compact.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        run(args.group, args.start, args.draws, args.out)
    elif args.command == "diagnose":
        diagnose(args.start, args.draws, args.out)
    elif args.command == "compact":
        rows = pd.concat([pd.read_csv(f) for f in args.files], ignore_index=True)
        rows.sort_values(["target", "draw"]).loc[:, list(DIAGNOSIS_COLUMNS)].to_csv(
            DIAGNOSIS,
            index=False,
            float_format="%.8g",
            compression={"method": "gzip", "mtime": 0},
        )
    else:
        rows = pd.concat([pd.read_csv(f) for f in args.files], ignore_index=True)
        summarize(rows).to_csv(SUMMARY, index=False, float_format="%.6g")
        noise(rows).to_csv(NOISE, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
