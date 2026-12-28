"""Generate the point-treatment memory guard's ``MARGIN`` and ``FACTOR`` from its calibration.

The guard (``cleverly.estimators._memory``) predicts a point fit's peak as ``MARGIN`` times the
largest phase of :func:`cleverly.estimators._memory.predict`.  Two files hold the evidence:

================  ==============================================================================
file              what it holds
================  ==============================================================================
``records.json``  the X136 A4 harness cells (route ``point_tmle``, binary treatment and
                  outcome, ten folds, ``p = 100`` columns encoded to 356): each cell's counts
                  and its peak above the prepared data, the largest ``fit*`` stage peak less
                  the baseline.  ``n_jobs=1`` cells read the resident set, ``n_jobs > 1``
                  cells the proportional set over the process tree.  Extracted from the plans
                  repository's ``rows/X136/A4-calibration/*.json`` by ``--extract DIR``.
``traced.json``   the ``tracemalloc`` peak of each bound-test cell (:data:`CELLS`) on this
                  machine, rewritten by ``--trace``; ``tests/unit/test_point_memory_guard.py``
                  traces the same cells again and checks their bounds.
================  ==============================================================================

:func:`constants` reads ``MARGIN`` and ``FACTOR`` off both files: ``MARGIN`` is the longitudinal
guard's 1.35 (the largest cold resident set over a traced peak), or the least multiple of 0.05
that lifts every checked reading to its prediction where that is more; ``FACTOR`` is the
largest margined prediction over a checked reading other than the records of
:data:`LOWER_ONLY`, rounded up to a quarter.  The default
learner library's cell (``learner`` not ``L0``) is reported, not checked: the guard does not
count a learner's own memory.

``python -m tests.diagnostics.x136_point_memory.generate`` prints the literals and every
reading's ratio to its prediction.
"""

from __future__ import annotations

import argparse
import json
import math
import tracemalloc
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).parent

#: The longitudinal guard's margin, the floor of :data:`MARGIN`.
FLOOR = 1.35

#: The records that bound the prediction from below only: they must lie at or under their
#: prediction, and they do not set :data:`FACTOR`.  The classifier at 30,000 x 5 and x 20
#: (X142 part 3) reads 7 and 9 MiB of resident set, mostly the allocator reusing pages the
#: data build freed, too little to bound the prediction from above.  The traced classifier
#: cell at 20,000 x 5, which ``tracemalloc`` reads exactly, covers those shapes.  Named, so a
#: new small record sets the factor unless it is added here with a reason.
LOWER_ONLY = ("C-c30-p5", "C-c30-p20")


class L0(ClassifierMixin, BaseEstimator):  # numpydoc ignore=PR01
    """Logistic regression on the first five columns: the harness's L0 learner, which holds
    no copy of the design it is handed."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> L0:
        X = np.asarray(X)
        self.model_ = LogisticRegression().fit(
            np.ascontiguousarray(X[:, :5]), y, sample_weight=sample_weight
        )
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(np.ascontiguousarray(np.asarray(X)[:, :5]))

    def predict(self, X: Any) -> np.ndarray:
        return self.model_.predict(np.ascontiguousarray(np.asarray(X)[:, :5]))


def frame(n: int, p: int, *, arms: int = 2, seed: int = 0) -> pd.DataFrame:
    """A point-treatment frame: ``p`` normal covariates, a binary outcome, and the role
    columns every cell may declare; ``arms=0`` draws a continuous dose (``D`` missingness, ``Z`` intermediate, ``S`` strata,
    ``G`` clusters, ``DA`` the treatment's recording)."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, p))
    a: np.ndarray[Any, Any]
    if arms == 0:  # a continuous dose
        a = w[:, 0] + rng.normal(size=n)
    elif arms == 2:
        a = rng.binomial(1, expit(0.3 * w[:, 0]))
    else:
        a = rng.integers(0, arms, size=n)
    y = rng.binomial(1, expit(-0.3 + 0.4 * a + 0.3 * w[:, 1])).astype(float)
    out = pd.DataFrame(w, columns=[f"W{k}" for k in range(p)])
    out["A"], out["Y"] = a, y
    out["D"] = rng.binomial(1, 0.9, size=n)
    out["Z"] = rng.binomial(1, 0.5, size=n)
    out["S"] = rng.integers(0, 3, size=n).astype(str)
    out["G"] = rng.integers(0, 40, size=n)
    out["DA"] = rng.binomial(1, 0.9, size=n)
    return out


#: The wide cells' setting: the band's buffer (about 32 MiB at 10,000 rows) is as large as a
#: 400-column design, so the wide cells build none and the design terms set their prediction.
NO_BAND = {"simultaneous": False}

#: The bound-test cells: the data roles, the frame's arms and the estimator's settings.
CELLS: dict[str, tuple[dict[str, Any], int, dict[str, Any]]] = {
    "binary": ({}, 2, NO_BAND),
    "three_arms": ({}, 3, NO_BAND),
    "in_sample": ({}, 2, {"cross_fit": False, **NO_BAND}),
    "delta": ({"delta": "D"}, 2, NO_BAND),
    "intermediate": ({"intermediate": "Z"}, 2, NO_BAND),
    "repeats": ({}, 2, {"repeats": 2, **NO_BAND}),
    "strata": ({"strata": ["S"]}, 2, NO_BAND),
    "clusters": ({"id": "G"}, 2, NO_BAND),
    "bootstrap": ({}, 2, {"n_bootstrap": 2, **NO_BAND}),
    "regimes": ({}, 2, {"interventions": "static", **NO_BAND}),
    "effect_modification": ({}, 2, {"effect_modification": "linear", **NO_BAND}),
    "missing_treatment": ({"treatment_delta": "DA"}, 2, {"cross_fit": False, **NO_BAND}),
    "band": ({}, 2, {}),
    # A continuous dose under two shifts (X142 part 3): the density's hazard table, and the
    # classifier ratio's stacked design, set the peak.
    "density": ({}, 0, {"policies": "shifts", "density_bins": 10, "n_folds": 3, **NO_BAND}),
    "classifier": ({}, 0, {"policies": "shifts", "ratio": "classifier", "n_folds": 3, **NO_BAND}),
}

#: The continuous cells' shapes: wide, where the table or stack holds the covariates, and
#: narrow, where the record and step vectors and the knot reading count.
CONTINUOUS = ("density", "classifier")

#: The traced cells: every design cell at 10,000 x 400, where the design terms set the peak, and
#: the band cell at 10,000 x 10, where the band and the vectors set it.  The bound is a ratio,
#: so the size only has to keep the design terms dominant.
SHAPES: tuple[tuple[str, int, int], ...] = (
    *((name, 10_000, 400) for name in CELLS if name != "band" and name not in CONTINUOUS),
    ("band", 10_000, 10),
    *((name, 20_000, p) for name in CONTINUOUS for p in (100, 5)),
)


def cell_data(name: str, n: int, p: int) -> Any:
    """The prepared data of a cell.

    Parameters
    ----------
    name : str
        A :data:`CELLS` key.
    n, p : int
        Rows and covariates.

    Returns
    -------
    CausalData
        The data.
    """
    from cleverly.data import CausalData

    roles, arms, _ = CELLS[name]
    data = frame(n, p, arms=arms)
    if "delta" in roles:
        data.loc[data["D"] == 0, "Y"] = np.nan
    covariates = [f"W{k}" for k in range(p)] + (["S"] if "strata" in roles else [])
    if arms == 0:
        roles = {**roles, "treatment_kind": "continuous"}
    return CausalData.from_frame(data, outcome="Y", treatment="A", covariates=covariates, **roles)


def cell_estimator(name: str, **overrides: Any) -> Any:
    """The cell's estimator with the L0 learner for every nuisance.

    Parameters
    ----------
    name : str
        A :data:`CELLS` key.
    **overrides : Any
        Further settings.

    Returns
    -------
    TMLE
        The unfitted estimator.
    """
    from cleverly.estimators import TMLE

    settings = {**CELLS[name][2], **overrides}
    if settings.get("interventions") == "static":
        from cleverly.interventions import Static

        settings["interventions"] = [Static(0, name="never"), Static(1, name="always")]
    if settings.get("policies") == "shifts":
        from cleverly.interventions import Shift

        settings["policies"] = [Shift(1.0, cap=0.0), Shift(0.0, cap=None)]
    if settings.get("effect_modification") == "linear":
        from cleverly.bases import Linear
        from cleverly.effect_modification import EffectModification, Modifiers

        settings["effect_modification"] = EffectModification(
            Linear(["W1"]), Modifiers(["W1"]), "difference"
        )
    return TMLE(
        outcome_learner=L0(),
        treatment_learner=L0(),
        missingness_learner=L0(),
        intermediate_learner=L0(),
        random_state=0,
        **settings,
    )


def traced(fit: Callable[[], Any]) -> int:
    """The ``tracemalloc`` peak of ``fit()`` above the memory traced when it starts.

    Parameters
    ----------
    fit : callable
        The call.

    Returns
    -------
    int
        Bytes.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tracemalloc.start()
        try:
            start = tracemalloc.get_traced_memory()[0]
            fit()
            peak = tracemalloc.get_traced_memory()[1] - start
        finally:
            tracemalloc.stop()
    return int(peak)


def trace_cell(name: str, n: int, p: int) -> tuple[int, dict[str, Any]]:
    """A cell's traced peak and the counts its fit's check predicted from.

    Parameters
    ----------
    name : str
        A :data:`CELLS` key.
    n, p : int
        Rows and covariates.

    Returns
    -------
    tuple of int and dict
        The peak in bytes and the :class:`~cleverly.estimators._memory.PointCounts` fields.
    """
    import dataclasses

    from cleverly.estimators import _memory

    data = cell_data(name, n, p)
    estimator = cell_estimator(name)
    seen: list[Any] = []
    original = _memory.predict

    def recording(counts: Any) -> Any:
        seen.append(counts)
        return original(counts)

    _memory.predict = recording
    try:
        peak = traced(lambda: estimator.fit(data))
    finally:
        _memory.predict = original
    assert len(seen) == 1, seen
    return peak, dataclasses.asdict(seen[0])


def raw(counts: dict[str, Any]) -> float:
    """The largest phase of ``counts``' prediction, before the margin.

    Parameters
    ----------
    counts : dict
        :class:`~cleverly.estimators._memory.PointCounts` fields.

    Returns
    -------
    float
        Bytes.
    """
    from cleverly.estimators._memory import PointCounts, _Projection, predict

    # trace_cell's asdict unpacks the nested record of a conditional contrast.
    if counts.get("projection") is not None:
        counts = {**counts, "projection": _Projection(**counts["projection"])}
    p = predict(PointCounts(**counts))
    return max(
        p.nuisance, p.mechanism, p.projection, p.validation, p.band, p.bootstrap, p.jackknife
    )


def readings() -> list[tuple[str, float, int, bool]]:
    """Every reading: its name, its raw prediction, its peak, and whether it is checked.

    Returns
    -------
    list of tuple
        ``(name, raw bytes, peak bytes, checked)``.
    """
    out = []
    for record in json.loads((HERE / "records.json").read_text()):
        out.append(
            (record["cell"], raw(record["counts"]), record["above"], record["learner"] == "L0")
        )
    for record in json.loads((HERE / "traced.json").read_text()):
        name = f"{record['cell']}-{record['n']}x{record['p']}"
        out.append((name, raw(record["counts"]), record["peak"], True))
    return out


def _up(value: float, step: float) -> float:
    return round(math.ceil(value / step - 1e-9) * step, 2)


def constants() -> tuple[float, float]:
    """``MARGIN`` and ``FACTOR`` read off the checked readings.

    Returns
    -------
    tuple of float
        ``(MARGIN, FACTOR)``.
    """
    checked = [(r, peak) for _, r, peak, ok in readings() if ok]
    margin = max(FLOOR, _up(max(peak / r for r, peak in checked), 0.05))
    factor = _up(
        max(margin * r / peak for name, r, peak, ok in readings() if ok and sets_factor(name)),
        0.25,
    )
    return margin, factor


def sets_factor(name: str) -> bool:
    """Whether a checked reading sets :data:`FACTOR`: every one but :data:`LOWER_ONLY`'s.

    Parameters
    ----------
    name : str
        The reading's name, as :func:`readings` gives it.

    Returns
    -------
    bool
        ``True`` when the reading bounds the prediction from above too.
    """
    return name not in LOWER_ONLY


def extract(directory: Path) -> list[dict[str, Any]]:
    """The compact records of the harness cells in ``directory``.

    Parameters
    ----------
    directory : Path
        The plans repository's ``rows/X136/A4-calibration``.

    Returns
    -------
    list of dict
        One record per harness JSON file, in name order.
    """
    import ast

    out = []
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text())
        spec = (
            record["spec"] if isinstance(record["spec"], dict) else ast.literal_eval(record["spec"])
        )
        truth = record["truth"]
        law = (ast.literal_eval(truth) if isinstance(truth, str) else truth)["law"]
        fit = max(v for k, v in record["stage_peaks"].items() if k.startswith("fit"))
        delta = bool(law.get("missing_outcome"))
        jobs = int(spec["n_jobs"])
        n = int(law["n"])
        base = {
            "cell": path.stem,
            "measure": record["memory_measure"],
            "learner": spec["learner"],
            "above": int(fit - record["baseline_memory"]),
            "design_bytes": int(record["design_bytes"]),
            "shm": int(record.get("shm_peak_growth") or 0),
        }
        measured = record.get("measured") or {}
        if measured.get("counts"):
            # The X142 part 3 cells (``point_mtp_route.py``) record the counts the fit's own
            # check predicted from.
            out.append({**base, "counts": measured["counts"]})
            continue
        out.append(
            {
                **base,
                "counts": {
                    "n": n,
                    "width": int(record["design_bytes"]) // (8 * n),
                    "folds": 10,
                    # The study's ATE route: the observed and two counterfactual outcome
                    # keys and two arm probabilities, and with delta= the missingness and
                    # its two arms; one reported estimate, so no band.
                    "keys": 8 if delta else 5,
                    "estimates": 1,
                    "repeats": 1,
                    "held": delta,
                    "jobs": jobs,
                    "processes": True,
                    "clustered": False,
                    "bootstrap": int(spec.get("route_options", {}).get("n_bootstrap", 0)),
                    "jackknife": 0,
                    "refits": 0,
                    "band": False,
                    "n_multiplier": 10_000,
                    "msm": 0,
                    "msm_copies": 0,
                },
            }
        )
    return out


def main() -> None:
    """Print the literals and every reading; ``--extract`` and ``--trace`` rewrite the inputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=Path, help="rewrite records.json from harness JSONs")
    parser.add_argument("--trace", action="store_true", help="rewrite traced.json")
    args = parser.parse_args()
    if args.extract is not None:
        (HERE / "records.json").write_text(json.dumps(extract(args.extract), indent=1) + "\n")
    if args.trace:
        rows = []
        for name, n, p in SHAPES:
            peak, counts = trace_cell(name, n, p)
            rows.append({"cell": name, "n": n, "p": p, "peak": peak, "counts": counts})
        (HERE / "traced.json").write_text(json.dumps(rows, indent=1) + "\n")
    margin, factor = constants()
    print(f"MARGIN = {margin}\nFACTOR = {factor}")
    for name, r, peak, ok in readings():
        print(
            f"{name:28s} peak {peak / 2**20:9.1f} MiB  raw {r / 2**20:9.1f} MiB  "
            f"margined/peak {margin * r / peak:5.2f}{'' if ok else '  (reported)'}"
        )


if __name__ == "__main__":
    main()
