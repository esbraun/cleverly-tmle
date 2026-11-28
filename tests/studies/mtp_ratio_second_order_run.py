"""The arms of the ``mtp-ratio-second-order`` study (Fix-18, law H), one LTMLE fit per draw.

usage (from the cleverly-tmle root, ``OMP_NUM_THREADS=1`` and the other BLAS variables at 1)::

    python -m tests.studies.mtp_ratio_second_order_run run ARM PHASE N LANE LANES R OUT.jsonl
    python -m tests.studies.mtp_ratio_second_order_run check ARM [ARM ...]

``run`` fits replicates ``LANE, LANE + LANES, ...`` below ``R`` of one arm and appends one JSON
line per replicate to ``OUT``, skipping replicates already there, so a stopped lane resumes by
rerunning the same command.  ``check`` fits replicate 0 of the pilot at n = 2,000 per arm and
prints its line with the CPU time.

Arms (``mtp-ratio-second-order`` in ``rows/Fix-18/default-change-plan.md``, "Law H"):

====  =========================================  ==========================================
arm   outcome regressions                        treatment learner (classifier ratio route)
====  =========================================  ==========================================
H1    correct (CorrectOutcomeH, OraclePseudoH)   the pre-change default, an explicit list
H2    correct                                    the package default (``None``)
H3    correct                                    OracleLogOddsH
H4    QuasiBinomialGLM, LinearRegression          the package default (``None``)
H5    QuasiBinomialGLM, LinearRegression          OracleLogOddsH
====  =========================================  ==========================================

Every arm fits the three plans of law H at once with the registered folds, bounds and walk of
the Fix-18 stages (five outer folds, two learner folds, ``g_bounds = (0.001, 1)``,
``simultaneous=False``, ``random_state=0``, ``max_iter = 100``, ``tol = 1e-10``).  The draw of
replicate ``r`` at size ``n`` in a phase is the same frame for every arm, so the readings pair
arms by draw.  Seeds come from ``SeedSequence([ROOT, phase, n, r])``, a stream disjoint by
construction from the registered studies' integer seeds and from Fix-18's earlier root.  The
pilot and the full run are separate phases, so no full-run draw is seen before the freeze.

Per draw and contrast (``up`` and ``scale`` against ``natural``) the line holds the estimate,
SE, the fitted influence curve's variance, ``P_n D0`` and the row variance of the exact contrast
EIF on the frame; per moving plan, the node-2 fitted ratio against the exact one: its maximum,
effective sample size, mean squared error and the mean fitted-to-true ratio in five dose bands;
and the spread of the fitted node-1 ratio, whose truth is one.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from cleverly.learners import SuperLearner, default_library
from cleverly.longitudinal import LTMLE
from tests.studies import mtp_ratio_second_order_law as law
from tests.studies.fractional_glm import QuasiBinomialGLM

#: The study's seed root.
ROOT = 2026112823
PHASES = {"pilot": 1, "full": 2}
ARMS = ("H1", "H2", "H3", "H4", "H5")
SIZES = (2_000, 8_000)

OUTER_FOLDS = 5
LEARNER_FOLDS = 2
G_BOUNDS = (0.001, 1.0)
MAX_ITER = 100
TOL = 1e-10

#: The pre-change default classification library, by member name.  H1 refuses to run if
#: ``default_library`` has changed, since H1 must stay the old default.
PRE_CHANGE_LIBRARY = ("hist_gradient_boosting", "random_forest", "lasso")
#: The node-2 dose bands of the ratio record, the last one the held region of both plans.
BANDS = ((0.0, 2.0), (2.0, 3.5), (3.5, 4.4), (4.4, 5.0), (5.0, 5.5), (5.5, 6.01))


def seed(phase: str, n: int, rep: int) -> int:
    return int(np.random.SeedSequence([ROOT, PHASES[phase], n, rep]).generate_state(1)[0])


def frame_for(phase: str, n: int, rep: int) -> pd.DataFrame:
    return law.sample(n, seed(phase, n, rep))


def pre_change_default() -> SuperLearner:
    """The pre-change default classifier as an explicit list, which the route never augments."""
    library = default_library("classification")
    names = tuple(name for name, _ in library)
    if names != PRE_CHANGE_LIBRARY:
        raise RuntimeError(f"default_library changed to {names}; H1 needs {PRE_CHANGE_LIBRARY}")
    return SuperLearner(
        library=library,
        task="classification",
        n_folds=LEARNER_FOLDS,
        clip=(0.0, 1.0),
        n_jobs=1,
    )


def _require_new_default() -> None:
    try:
        from cleverly.learners.library import ratio_library  # noqa: F401
    except ImportError as error:  # pragma: no cover - only before the new default lands
        raise RuntimeError("H2 and H4 need the new default (claude/fix18-default)") from error


def estimator(arm: str) -> LTMLE:
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}")
    if arm in {"H1", "H2", "H3"}:
        outcome: Any = law.CorrectOutcomeH()
        pseudo: Any = law.OraclePseudoH()
    else:
        outcome, pseudo = QuasiBinomialGLM(), LinearRegression()
    if arm == "H1":
        treatment: Any = pre_change_default()
        ratio: Any = "classifier"
    elif arm in {"H3", "H5"}:
        treatment, ratio = law.OracleLogOddsH(), "classifier"
    else:
        _require_new_default()
        treatment, ratio = None, None
    return LTMLE(
        law.regimens(),
        reference="natural",
        outcome_learner=outcome,
        pseudo_learner=pseudo,
        treatment_learner=treatment,
        n_folds=OUTER_FOLDS,
        learner_folds=LEARNER_FOLDS,
        g_bounds=G_BOUNDS,
        ratio=ratio,
        simultaneous=False,
        random_state=0,
        max_iter=MAX_ITER,
        tol=TOL,
    )


def fit(arm: str, frame: pd.DataFrame) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = estimator(arm).fit(frame, **law.COLUMNS)
    route = result.config.ratio_route
    if route is None or route.route != "classifier":
        raise RuntimeError(f"{arm}: the ratio route resolved to {route!r}, not the classifier")
    return result


def _clever(result: Any, label: str) -> tuple[np.ndarray, np.ndarray]:
    """The fitted node-1 ratio and node-2 cumulative ratio of a plan."""
    steps = sorted(result.fits[label].steps, key=lambda s: s.time)
    return (np.asarray(steps[0].clever, dtype=float), np.asarray(steps[-1].clever, dtype=float))


def record(arm: str, phase: str, rep: int, frame: pd.DataFrame, result: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "arm": arm,
        "phase": phase,
        "replicate": rep,
        "n": len(frame),
        "contrasts": {},
    }
    w1, w2, w3, a1, _, a2, _ = law._columns(frame)
    for label in law.MOVING:
        name = f"ate_regimen[{label} vs natural]"
        est = result[name]
        curve = np.asarray(result.influence_curves[name], dtype=float)
        d0 = law.contrast_eif(label, frame)
        node1, node2 = _clever(result, label)
        true = law.node_ratio(label, a2, w1, w2, w3, a1)
        bands = []
        for lo, hi in BANDS:
            inside = (a2 >= lo) & (a2 < hi)
            count = int(inside.sum())
            bands.append(
                [
                    lo,
                    hi,
                    count,
                    float(true[inside].mean()) if count else None,
                    float(node2[inside].mean()) if count else None,
                ]
            )
        out["contrasts"][label] = {
            "estimate": float(est.psi),
            "se": float(est.std_error),
            "truth": law.contrast_truth(label),
            "curve_var": float(curve.var(ddof=1)),
            "pn_d0": float(d0.mean()),
            "var_d0": float(d0.var(ddof=1)),
            "ratio_max": float(node2.max()),
            "ratio_ess": float(node2.sum() ** 2 / np.sum(node2**2)),
            "true_ratio_max": float(true.max()),
            "ratio_mse": float(np.mean((node2 - true) ** 2)),
            "node1_sd": float(node1.std()),
            "bands": bands,
        }
    return out


def check(arms: tuple[str, ...]) -> None:
    frame = frame_for("pilot", SIZES[0], 0)
    for arm in arms or ARMS:
        start, wall = time.process_time(), time.time()
        result = fit(arm, frame)
        row = record(arm, "pilot", 0, frame, result)
        row["cpu_seconds"] = time.process_time() - start
        row["seconds"] = time.time() - wall
        print(json.dumps(row), flush=True)


def run(arm: str, phase: str, n: int, lane: int, lanes: int, total: int, path: str) -> None:
    if phase not in PHASES or n not in SIZES:
        raise SystemExit(f"unknown phase {phase!r} or size {n}")
    done: set[int] = set()
    if os.path.exists(path):
        with open(path) as handle:
            done = {json.loads(line)["replicate"] for line in handle if line.strip()}
    with open(path, "a") as handle:
        for rep in range(lane, total, lanes):
            if rep in done:
                continue
            frame = frame_for(phase, n, rep)
            wall = time.time()
            result = fit(arm, frame)
            row = record(arm, phase, rep, frame, result)
            row["seconds"] = time.time() - wall
            handle.write(json.dumps(row) + "\n")
            handle.flush()


def main(argv: list[str]) -> None:
    if argv[:1] == ["check"]:
        check(tuple(argv[1:]))
    elif argv[:1] == ["run"] and len(argv) == 8:
        arm, phase, n, lane, lanes, total, path = argv[1:]
        run(arm, phase, int(n), int(lane), int(lanes), int(total), path)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
