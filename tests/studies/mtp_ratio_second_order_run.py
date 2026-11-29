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
the spread of the fitted node-1 ratio, whose truth is one; and every node-2 ratio ensemble's
members, weights and cross-validated risks (``node2_ensembles``).  A fit refuses to record when
H2 or H4 lacks the dose candidates or H1 holds them.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
import warnings
from collections.abc import Iterator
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
#: ``repilot`` is the pilot re-run on the grouped harness (``ratio-fix-plan.md`` S3): fresh
#: frames, since the ``pilot`` phase's were read under the harness that hid the unit groups.
PHASES = {"pilot": 1, "full": 2, "repilot": 3}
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


def _commit() -> str:
    """The cleverly-tmle commit this driver runs at, recorded in every line."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - outside a checkout
        return "unknown"


def _candidate_c() -> list[float] | None:
    """The new default's dose-candidate penalty levels, recorded in every line."""
    try:
        from cleverly.learners.library import DOSE_SECOND_ORDER_C
    except ImportError:  # pragma: no cover - before the new default, or after a rename
        return None
    return [float(c) for c in DOSE_SECOND_ORDER_C]


COMMIT = _commit()
CANDIDATE_C = _candidate_c()

#: The prefix of the new default's dose candidates' member names.
CANDIDATE_PREFIX = "dose_second_order"
#: A node-2 stacked design is ``[A2, W1, W2, W3, L2, A1]`` plus any step columns; node 1's is
#: ``[A1, W1, W2, W3]`` (no plan moves node 1, so it has no step columns).
NODE2_WIDTH = 6


@contextlib.contextmanager
def ensemble_log() -> Iterator[list[dict[str, Any]]]:
    """Record every classification Super Learner fit: its design width, members, weights and
    cross-validated risks.  The route fits each node's ratio classifier in this process
    (``n_jobs=1``), so the log holds every ensemble the ratio route fitted."""
    log: list[dict[str, Any]] = []
    original = SuperLearner.fit

    # The signature names ``groups``, as SuperLearner.fit does: the route hands unit codes only
    # to a fit that names them (``accepts_groups``), so a ``*args, **kwargs`` wrapper would
    # silently fit the ensemble on inner folds that split a unit's stacked copies.
    def logged(
        self: SuperLearner, X: Any, y: Any, sample_weight: Any = None, *, groups: Any = None
    ) -> Any:
        fitted = original(self, X, y, sample_weight, groups=groups)
        if len(np.unique(np.asarray(y))) == 2:
            failed = [str(v) for v in self.diagnostics_.failed]
            log.append(
                {
                    "width": int(np.asarray(X).shape[1]),
                    "grouped": groups is not None,
                    # Each unit's observed and policy copies share one code, so a code covers
                    # at least two rows; ``np.arange(2n)`` would give every row its own.  Codes
                    # that pair the wrong rows (``np.arange(2n) // 2``) are not caught here.
                    "rows_per_code": (
                        None
                        if groups is None
                        else int(np.unique(np.asarray(groups), return_counts=True)[1].min())
                    ),
                    "attempted": [str(v) for v in self.learner_names_] + failed,
                    "failed": failed,
                    "names": [str(v) for v in self.learner_names_],
                    "weights": [float(v) for v in np.asarray(self.coef_, dtype=float)],
                    "cv_risk": [float(v) for v in np.asarray(self.cv_risk_, dtype=float)],
                }
            )
        return fitted

    SuperLearner.fit = logged  # type: ignore[method-assign]
    try:
        yield log
    finally:
        SuperLearner.fit = original  # type: ignore[method-assign]


def check_ensembles(arm: str, log: list[dict[str, Any]]) -> None:
    """Refuse a fit whose node-2 ensembles were fitted without unit groups or with codes that do
    not pair a unit's stacked copies, an H2 or H4 fit whose
    node-2 ensembles lack the dose candidates, and an H1 fit whose node-2 ensembles hold them.  Reads the library the route resolved, including any
    member whose fit raised (``failed``), so one failed candidate fit does not stop a lane on
    every resume."""
    node2 = [e for e in log if e["width"] >= NODE2_WIDTH]
    with_candidates = [any(n.startswith(CANDIDATE_PREFIX) for n in e["attempted"]) for e in node2]
    if arm in {"H1", "H2", "H4"} and not node2:
        raise RuntimeError(f"{arm}: no node-2 ratio ensemble was fitted")
    if not all(e.get("grouped", False) for e in node2):
        raise RuntimeError(f"{arm}: a node-2 ratio ensemble was fitted without unit groups")
    if not all((e.get("rows_per_code") or 0) >= 2 for e in node2):
        raise RuntimeError(f"{arm}: a node-2 ratio ensemble's unit codes do not pair its copies")
    if arm in {"H2", "H4"} and not all(with_candidates):
        raise RuntimeError(f"{arm}: a node-2 ratio ensemble lacks the dose candidates")
    if arm == "H1" and any(with_candidates):
        raise RuntimeError("H1: a node-2 ratio ensemble holds the dose candidates")


def fit(arm: str, frame: pd.DataFrame) -> tuple[Any, list[dict[str, Any]]]:
    """One fit of an arm, and the ratio ensembles it fitted (:func:`ensemble_log`).

    Refuses a fit whose route is not the classifier, an H2 or H4 fit whose node-2 ensembles lack
    the dose candidates, and an H1 fit whose node-2 ensembles hold them.
    """
    with warnings.catch_warnings(), ensemble_log() as log:
        warnings.simplefilter("ignore")
        result = estimator(arm).fit(frame, **law.COLUMNS)
    route = result.config.ratio_route
    if route is None or route.route != "classifier":
        raise RuntimeError(f"{arm}: the ratio route resolved to {route!r}, not the classifier")
    check_ensembles(arm, log)
    return result, log


def _clever(result: Any, label: str) -> tuple[np.ndarray, np.ndarray]:
    """The fitted node-1 ratio and node-2 cumulative ratio of a plan."""
    steps = sorted(result.fits[label].steps, key=lambda s: s.time)
    return (np.asarray(steps[0].clever, dtype=float), np.asarray(steps[-1].clever, dtype=float))


def record(
    arm: str, phase: str, rep: int, frame: pd.DataFrame, fitted: tuple[Any, list[dict[str, Any]]]
) -> dict[str, Any]:
    result, ensembles = fitted
    out: dict[str, Any] = {
        "arm": arm,
        "phase": phase,
        "commit": COMMIT,
        "candidate_c": CANDIDATE_C,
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
    out["node2_ensembles"] = [e for e in ensembles if e["width"] >= NODE2_WIDTH]
    return out


def check(arms: tuple[str, ...]) -> None:
    frame = frame_for("pilot", SIZES[0], 0)
    for arm in arms or ARMS:
        start, wall = time.process_time(), time.time()
        row = record(arm, "pilot", 0, frame, fit(arm, frame))
        row["cpu_seconds"] = time.process_time() - start
        row["seconds"] = time.time() - wall
        print(json.dumps(row), flush=True)


def run(arm: str, phase: str, n: int, lane: int, lanes: int, total: int, path: str) -> None:
    if phase not in PHASES or n not in SIZES:
        raise SystemExit(f"unknown phase {phase!r} or size {n}")
    done: set[int] = set()
    if os.path.exists(path):
        with open(path) as handle:
            lines = handle.read().split("\n")
        if lines and lines[-1].strip():
            # A lane killed mid-write leaves a partial last line: drop it, refit that replicate.
            try:
                json.loads(lines[-1])
            except json.JSONDecodeError:
                lines = lines[:-1]
                with open(path, "w") as handle:
                    handle.write("".join(line + "\n" for line in lines if line.strip()))
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            if (row["arm"], row["phase"], row["n"]) != (arm, phase, n):
                raise SystemExit(
                    f"{path} holds a line of {row['arm']}, {row['phase']}, n = {row['n']}"
                )
            done.add(row["replicate"])
    with open(path, "a") as handle:
        for rep in range(lane, total, lanes):
            if rep in done:
                continue
            frame = frame_for(phase, n, rep)
            wall = time.time()
            row = record(arm, phase, rep, frame, fit(arm, frame))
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
