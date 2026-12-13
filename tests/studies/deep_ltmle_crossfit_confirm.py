"""X94 S-c diagnosis: does J's conservative interval come from the network's treatment heads?

The 1,600 committed pilot draws (:mod:`tests.studies.deep_ltmle_crossfit_pilot`) put J's SE
ratio at 1.08 to 1.16, with the excess in a right tail of draws whose network treatment heads
fit worse (plans ``rows/X94/sc-diagnosis.md``).  This confirming run fits, on the pilot's own
draws and fit seeds, two arms that share one set of fold networks:

=====  ======================================================================================
arm    fit
=====  ======================================================================================
J      the pilot's J, refitted: it must reproduce the committed J rows, which witnesses that
       the draws, seeds and networks are the pilot's
JG     J's networks for the sequential means, with the treatment and censoring factors fitted
       by a smooth parametric learner instead of read from the network heads
       (:func:`smooth_g`: degree-2 polynomial features, logistic regression)
=====  ======================================================================================

If JG's SE ratio is near 1 where J's is not, the network heads are the cause.  If JG is
conservative too, the cause is the influence-curve variance itself under the network's
sequential means.  The script writes parts like the pilot's (40 draws each) under
:data:`CONFIRM_HOME` and prints the comparison; it never touches the pilot's parts.

``python -m tests.studies.deep_ltmle_crossfit_confirm --draws 120 --jobs N``
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from cleverly.longitudinal import LTMLE
from cleverly.utils.parallel import map_parallel
from tests.studies import deep_ltmle_crossfit as study
from tests.studies import deep_ltmle_crossfit_pilot as pilot

CONFIRM_HOME = pilot.STUDY.artifacts / "confirm"
ARMS = ("J", "JG")
CHUNK = pilot.CHUNK


def smooth_g() -> Any:
    """The confirming arm's treatment and censoring learner: degree-2 polynomial features
    and a lightly penalized logistic regression, which holds the law's ``W_1^2``, ``W_3^2``,
    ``A_{t-1}`` and (to second order) ``tanh L_t`` terms."""
    return make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        LogisticRegression(C=10.0, max_iter=2_000),
    )


def _fit_jg(frame: pd.DataFrame, seed: int) -> Any:
    from cleverly.learners.torch import TDTransformer

    data = frame.drop(columns=[*study.TRUE_G, *study.WRONG_G, *study.RETENTION])
    estimator = LTMLE(
        study.REGIMENS,
        reference=study.REFERENCE,
        horizons=study.HORIZONS,
        n_folds=study.N_FOLDS,
        joint_learner=TDTransformer(),
        treatment_learner=smooth_g(),
        censoring_learner=smooth_g(),
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data, **study.COLUMNS)


def draw_rows(replicate: int, n: int = study.PRIMARY_N) -> list[dict]:
    """One draw's J and JG rows at every target."""
    frame = study.sample(n, pilot.pilot_seed(replicate))
    seed = pilot.pilot_fit_seed(replicate)
    fits: dict[str, Any] = {}
    seconds: dict[str, float] = {}
    with study.shared_networks() as cache:
        for label in ARMS:
            started = time.perf_counter()
            try:
                if label == "J":
                    fits[label] = study.fit_arm("J", frame, seed)
                else:
                    fits[label] = _fit_jg(frame, seed)
            except Exception as error:  # a failed fit is a row, not a stop
                fits[label] = f"{type(error).__name__}: {error}"
            seconds[label] = time.perf_counter() - started
    if len(cache) > 1:
        raise RuntimeError(f"J and JG trained {len(cache)} network sets, not one")
    rows = []
    for target, estimand in study.TARGETS.items():
        truth = study.TRUTH[estimand]
        for arm, result in fits.items():
            failed = isinstance(result, str)
            if failed:
                psi = se = low = high = np.nan
            else:
                estimate = result[estimand]
                # The plug-in reads: equal to .std_error and .ci on an inferential estimate, and
                # still defined where a fit withholds its interval (X164-F5 at a small pilot n).
                psi, se = float(estimate.psi), float(estimate.plugin_std_error)
                low, high = (float(value) for value in estimate.plugin_interval)
            rows.append(
                {
                    "replicate": replicate,
                    "n": n,
                    "arm": arm,
                    "target": target,
                    "truth": truth,
                    "estimate": psi,
                    "std_error": se,
                    "ci_lower": low,
                    "ci_upper": high,
                    "covered": np.nan if failed else int(low <= truth <= high),
                    "error": result if failed else "",
                    "seconds": seconds[arm],
                }
            )
    return rows


def run_parts(draws: int, *, start: int, root: Path, n_jobs: int, n: int) -> pd.DataFrame:
    """Draws ``start .. start + draws - 1``, resumable by part."""
    pilot._check_span(start, draws)
    frames = []
    for first in range(start, start + draws, CHUNK):
        path = Path(root) / f"n{n}" / f"part-r{first:06d}.csv.gz"
        if path.exists():
            frames.append(pd.read_csv(path, float_precision="round_trip"))
            continue
        outcomes = map_parallel(
            functools.partial(draw_rows, n=n), list(range(first, first + CHUNK)), n_jobs=n_jobs
        )
        part = pd.DataFrame([row for rows in outcomes for row in rows])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        part.to_csv(temporary, index=False, compression="gzip", float_format="%.17g")
        os.replace(temporary, path)
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def compare(rows: pd.DataFrame, n: int = study.PRIMARY_N) -> dict[str, Any]:
    """J and JG side by side on the same draws, and J against the committed pilot rows."""
    gap: float | None = None
    try:
        committed = pilot.load_rows(pilot.PILOT_HOME, n)
    except FileNotFoundError:  # a smoke at another n has no pilot rows to match
        committed = None
    if committed is not None:
        committed = committed[committed["arm"] == "J"].set_index(["replicate", "target"])
        mine = rows[rows["arm"] == "J"].set_index(["replicate", "target"])
        shared = mine.index.intersection(committed.index)
        difference = mine.loc[shared, "estimate"] - committed.loc[shared, "estimate"]
        gap = float(np.nanmax(np.abs(difference.to_numpy())))
    table = []
    for target in study.TARGETS:
        entry: dict[str, Any] = {"target": target}
        for arm in ARMS:
            cell = rows[(rows["arm"] == arm) & (rows["target"] == target)]
            ok = cell[cell["error"].fillna("") == ""]
            entry[arm] = {
                "draws": len(ok),
                "failed": int(len(cell) - len(ok)),
                "se_ratio": float(ok["std_error"].mean() / ok["estimate"].std(ddof=1)),
                "median_se_ratio": float(ok["std_error"].median() / ok["estimate"].std(ddof=1)),
                "coverage": float(ok["covered"].mean()),
                "bias": float((ok["estimate"] - ok["truth"]).mean()),
            }
        table.append(entry)
    return {
        "j_reproduces_pilot_max_abs_gap": gap,
        "draws": int(rows["replicate"].nunique()),
        "targets": table,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    parser.add_argument("--draws", type=int, default=120)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--parts", type=Path, default=CONFIRM_HOME)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--n", type=int, default=study.PRIMARY_N)
    parser.add_argument("--report", type=Path, default=None)
    known = parser.parse_args(argv)
    pilot._guard(known.parts, known.n)
    clock = time.perf_counter()
    rows = run_parts(known.draws, start=known.start, root=known.parts, n_jobs=known.jobs, n=known.n)
    report = compare(rows, known.n)
    report["seconds"] = round(time.perf_counter() - clock, 1)
    report["argv"] = list(sys.argv if argv is None else argv)
    text = json.dumps(report, indent=2)
    if known.report is not None:
        known.report.write_text(text + os.linesep)
    print(text)


if __name__ == "__main__":
    main()
