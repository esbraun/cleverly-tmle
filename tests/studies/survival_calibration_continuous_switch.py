r"""The switch sizes of ``survival-calibration-continuous``'s wrong laws, by large-sample noncentrality.

Plan rev 5, section 5: each of ``NPH``, ``NPHc``, ``CW`` and ``CWc`` is sized for an
approximate exact-law power of at least 0.90 at ``n = 2000``, ``lambda >= 20`` at 9 degrees of
freedom. For one switch size, a *pair* is a limit fit, main-terms Cox hazards of every cause
and of the censoring on :data:`LIMIT_N` rows, read on :data:`TEST_N` fresh rows: the censored
PIT of the run the law breaks (the survival run for ``NPH``, the censoring run for ``CW``),
through :func:`~cleverly.survival._pit.pit_reading` with the limit curves cut at the law's
``t80``. The limit fits read the window the engine's fits read: follow-up past ``t80`` ends
there with no event, and the censoring fit stops short of it. The Wald statistic on the test rows, scaled by ``N / TEST_N``, is the noncentrality
``lambda = n d' Sigma^+ d`` at ``n = N``. A size reads the median ``lambda`` of
:data:`PAIRS` pairs, each on its own pinned seed (one pair spreads about +-4 at ``lambda`` near
20). The search starts at the stated size and raises it by :data:`STEP` until the median reaches
:data:`TARGET`, capped at the largest size whose limit fits all converge; a law whose cap leaves
the median below the target is reported as needing a redesign.

**Convergence.** A limit fit converges when its score is stationary:
``CoxHazard.converged_``, or, failing that, a largest absolute Breslow score per event on the
standardized covariates below :data:`SCORE_TOLERANCE` with no monotone likelihood. The second
clause is needed because above about 10,000 rows the library's Newton loop can stop with the
likelihood's halving test reading rounding (an absolute ``1e-12`` against a log likelihood of
order ``1e5``) and report ``converged_ = False`` at the maximum; the artifact records both
flags. A monotone likelihood always rejects the size.

Run ``python -m tests.studies.survival_calibration_continuous_switch --jobs 4``; it writes
:data:`~tests.studies.survival_calibration_continuous.SWITCH_ARTIFACT`, which the design test
reads and partly recomputes.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import warnings
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Final

import numpy as np

from cleverly.survival import _pit
from cleverly.survival.cox import CoxHazard
from tests.studies import _survival_calibration_laws as laws
from tests.studies import survival_calibration_continuous as study

LIMIT_N: Final[int] = 30_000
TEST_N: Final[int] = 60_000
PAIRS: Final[int] = 4
TARGET: Final[float] = 20.0
STEP: Final[float] = 0.1
#: The most steps above the stated size the search takes before it stops as capped.
MAX_STEPS: Final[int] = 15
SCORE_TOLERANCE: Final[float] = 1e-7
STREAM: Final[str] = "x131-switch"
#: The run each law breaks, whose noncentrality sizes it.
BROKEN_RUN: Final[Mapping[str, str]] = {
    "NPH": "survival",
    "NPHc": "survival",
    "CW": "censoring",
    "CWc": "censoring",
}
COLUMNS: Final[tuple[str, ...]] = (laws.TREATMENT, *laws.COVARIATES)


def pair_seeds(law: str, pair: int) -> tuple[int, int]:
    """The limit-fit and test-sample draw seeds of one pair: fixed across switch sizes."""
    return (
        study.sample_seed(STREAM, f"{law}/limit", pair),
        study.sample_seed(STREAM, f"{law}/test", pair),
    )


def score_per_event(model: CoxHazard, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """The largest absolute Breslow score per event on standardized covariates, at the fit."""
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    order = np.argsort(-time, kind="stable")
    Z, time, event = Z[order], time[order], event[order]
    eta = Z @ (np.asarray(model.coef_) * X.std(axis=0))
    risk = np.exp(eta - eta.max())
    s0 = np.cumsum(risk)
    s1 = np.cumsum(risk[:, None] * Z, axis=0)
    hit = event > 0
    # Continuous times: no ties, so each risk set is the prefix up to its row.
    score = (Z[hit] - s1[hit] / s0[hit, None]).sum(axis=0)
    return float(np.max(np.abs(score)) / max(1, int(hit.sum())))


def _fit(X: np.ndarray, time: np.ndarray, event: np.ndarray) -> tuple[CoxHazard, dict[str, Any]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxHazard("main").fit(X, time, event)
    score = score_per_event(model, X, time, event)
    monotone = bool(getattr(model, "monotone_likelihood_", False))
    converged = bool(model.converged_) or (score < SCORE_TOLERANCE and not monotone)
    return model, {
        "converged_flag": bool(model.converged_),
        "monotone": monotone,
        "score_per_event": score,
        "converged": converged and not monotone,
    }


def _cumulative(model: CoxHazard, X: np.ndarray, grid: np.ndarray, at: np.ndarray) -> np.ndarray:
    scale, base = model.hazard_factors(X, grid)
    index = np.searchsorted(grid, at, side="right") - 1
    return np.where(index >= 0, scale * base[np.maximum(index, 0)], 0.0)


def pair_lambda(law: str, size: float, pair: int) -> dict[str, Any]:
    """The noncentrality of both runs at ``n = N`` for one pair at one switch size."""
    spec = dataclasses.replace(laws.LAWS[law], size=size)
    cut = laws.t80(spec)
    limit_seed, test_seed = pair_seeds(law, pair)
    limit = laws.draw(spec, LIMIT_N, limit_seed)
    X = limit.loc[:, list(COLUMNS)].to_numpy(dtype=float)
    time = limit["time"].to_numpy(dtype=float)
    status = limit["event"].to_numpy(dtype=int)
    grid = np.unique(time[time <= cut])
    causes = (1, 2) if spec.competing else (1,)
    # The engine's window: follow-up past the cut ends there with no event, and a censoring at
    # the cut is no event of the censoring fit.
    stop = np.minimum(time, cut)
    inside = time <= cut
    fits = {f"cause{j}": _fit(X, stop, ((status == j) & inside).astype(float)) for j in causes}
    fits["censoring"] = _fit(X, stop, ((status == 0) & (time < cut)).astype(float))
    test = laws.draw(spec, TEST_N, test_seed)
    Xt = test.loc[:, list(COLUMNS)].to_numpy(dtype=float)
    tt = test["time"].to_numpy(dtype=float)
    st = test["event"].to_numpy(dtype=int)
    at = np.minimum(tt, cut)
    event_hazard = sum(_cumulative(fits[f"cause{j}"][0], Xt, grid, at) for j in causes)
    curves = {
        "survival": np.exp(-event_hazard),
        "censoring": np.exp(-_cumulative(fits["censoring"][0], Xt, grid, at)),
    }
    out: dict[str, Any] = {
        "law": law,
        "size": round(size, 10),
        "pair": pair,
        "cut": cut,
        "converged": all(info["converged"] for _, info in fits.values()),
        "fits": {name: info for name, (_, info) in fits.items()},
    }
    for run in study.RUNS:
        curve = curves[run]
        reading = _pit.pit_reading(curve, curve, tt, st, cut, run, study.BINS, last=cut)
        statistic = float("nan") if reading.statistic is None else reading.statistic
        out[run] = {
            "lambda": statistic * study.N / TEST_N,
            "df": reading.df,
            "groups": len(reading.groups),
        }
    return out


def _sizes(law: str) -> list[float]:
    stated = laws.STATED_SWITCH[law]
    return [round(stated + STEP * k, 10) for k in range(MAX_STEPS + 1)]


def search(law: str, jobs: int) -> dict[str, Any]:
    """The search of one law: each size's pairs until the median reaches :data:`TARGET`."""
    run = BROKEN_RUN[law]
    steps = []
    chosen: float | None = None
    capped = False
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for size in _sizes(law):
            pairs = list(pool.map(pair_lambda, [law] * PAIRS, [size] * PAIRS, range(PAIRS)))
            converged = all(p["converged"] for p in pairs)
            median = float(np.median([p[run]["lambda"] for p in pairs]))
            steps.append(
                {"size": size, "median_lambda": median, "converged": converged, "pairs": pairs}
            )
            print(
                f"{law} size={size:.1f} median lambda={median:.1f} converged={converged}",
                flush=True,
            )
            if not converged:
                capped = True
                break
            if median >= TARGET:
                chosen = size
                break
    return {"law": law, "run": run, "chosen": chosen, "capped": capped, "steps": steps}


def main(jobs: int) -> dict[str, Any]:
    result = {
        "method": {
            "limit_n": LIMIT_N,
            "test_n": TEST_N,
            "pairs": PAIRS,
            "target": TARGET,
            "step": STEP,
            "n": study.N,
            "bins": study.BINS,
            "merge_events": study.MERGE_EVENTS,
            "score_tolerance": SCORE_TOLERANCE,
            "stream": STREAM,
        },
        "laws": {law: search(law, jobs) for law in BROKEN_RUN},
    }
    study.SWITCH_ARTIFACT.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    main(parser.parse_args().jobs)
