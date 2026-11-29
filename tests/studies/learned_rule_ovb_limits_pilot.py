r"""The sizing pilot of ``learned-rule-ovb-limits`` (plan ``rows/X11/plan-n2.md`` rev 5, 5.3).

A pilot, not a result: it reads every row's SE ratio, standardized bias and coverage, and the
spread constant of its SE ratio, before the declaration, at the declared n and fit (ladder step
1). Each cell is fitted on draws from the named stream
``stream_seed(STUDY, "se_ratio_pilot", scenario, r)``, with fold seeds from
``"se_ratio_pilot_fold"``. Both are disjoint from the run's ``property_sample`` and primary
streams (``test_learned_rule_ovb_limits_design``). The first block is replicates 0 to 399; an
extension block (ladder step 3) is the next 400 replicate indices, so its seeds are fresh.

For every row it records the draws, the SE ratio (mean SE over the SD of the error against the
per-draw target), the spread constant :math:`c` of the SE ratio (:func:`spread_constant`) with
a bootstrap upper 90% bound (:func:`spread_upper`), the standardized bias, the two-sided
coverage of the row's shipped interval, the clamp rate and the one-sided coverage of the
reported limit; on the optimal value's upper side the mean regret
:math:`(\theta_s - \theta_n)` in error SDs, which its target carries; and for each necessity
pair the positive's standardized bias and the paired displacement in positive-arm SDs. A row
whose bound refuses its limits on a draw is recorded as refused and read by no statistic but
its refusal rate, as the run reads it; each row also publishes the quantiles of its smallest
fold t-ratio. ``test_learned_rule_ovb_limits_design`` reads the
committed summary, :data:`PILOT_CSV`, and skips those checks while it is missing.

Run it as::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 python -m tests.studies.learned_rule_ovb_limits_pilot \
        --raw <scratch dir> --jobs <cores> [--scenarios S1 ...] [--start 0] [--replicates 400]
    python -m tests.studies.learned_rule_ovb_limits_pilot --raw <scratch dir> --summarize

Each scenario's records go to ``<scratch dir>/<scenario>-<start>.json``; ``--summarize`` reads
every record there and writes the CSV (``--csv`` names another path, for a smoke).
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import _learned_rule_ovb_limits_law as law
from tests.studies import learned_rule_ovb_limits as study
from tests.studies.evidence.seeds import stream_seed

#: The pilot's sample and fold streams.
STREAM = "se_ratio_pilot"
FOLD_STREAM = "se_ratio_pilot_fold"

#: The draws of one pilot block per cell (ladder step 1).
PILOT_DRAWS = 400

#: The committed summary.
PILOT_CSV = Path(__file__).with_name("learned_rule_ovb_limits_pilot.csv")

COLUMNS = (
    "scenario",
    "row",
    "kind",
    "draws",
    "se_ratio",
    "spread_constant",
    "spread_constant_upper",
    "standardized_bias",
    "coverage",
    "one_sided_coverage",
    "clamp_rate",
    "regret",
    "displacement",
    "refusal_rate",
    "min_fold_t_q05",
    "min_fold_t_median",
)

#: The bootstrap resamples and the one-sided level of :func:`spread_upper`.
SPREAD_RESAMPLES = 2_000
SPREAD_LEVEL = 0.90


def sample_seed(scenario: str, replicate: int) -> int:
    """The pilot sample seed of ``scenario``'s replicate ``replicate``."""
    return stream_seed(study.STUDY, STREAM, scenario, replicate)


def fold_seed(scenario: str, replicate: int) -> int:
    """The pilot fold seed of ``scenario``'s replicate ``replicate``."""
    return stream_seed(study.STUDY, FOLD_STREAM, scenario, replicate)


def _one(key: tuple[str, int]) -> list[dict[str, Any]]:
    scenario, replicate = key
    frame = law.draw(scenario, law.N, sample_seed(scenario, replicate))
    measured = law.measured(scenario, frame, fold_seed(scenario, replicate))
    study.check_support(scenario, measured)
    calibration = law.strength_of(*law.CALIBRATION_STRENGTH)
    necessity = law.strength_of(*law.NECESSITY_STRENGTH)
    paired_here = {
        control
        for table in (law.CONTROLS, law.REPORTING_CONTROLS)
        for control, (owner, _, _) in table.items()
        if owner == scenario
    }
    out: list[dict[str, Any]] = []
    for parameter in law.PARAMETERS[scenario]:
        reading = measured.readings[parameter.label]
        truth = reading.truth
        for end in law.ENDS:
            row = f"{parameter.label}_{end}"
            if reading.refusal is not None:
                out.append(
                    {
                        "scenario": scenario,
                        "replicate": replicate,
                        "row": row,
                        "kind": "calibration",
                        "refused": reading.refusal,
                        "min_fold_t": reading.min_fold_t,
                    }
                )
                continue
            positive = reading.calibration[end]
            target = truth.target(end, calibration)
            low, high = positive.interval
            regret = 0.0
            if end == "upper" and truth.optimal_value is not None:
                regret = float(truth.optimal_value - truth.value)
            out.append(
                {
                    "scenario": scenario,
                    "replicate": replicate,
                    "row": row,
                    "kind": "calibration",
                    "error": positive.center - target,
                    "std_error": positive.std_error,
                    "covered": int(low <= target <= high),
                    "limit_covers": int(side_covers(end, positive.limit, target)),
                    "clamped": int(positive.clamped),
                    "regret": regret,
                    "refused": "",
                    "min_fold_t": reading.min_fold_t,
                }
            )
            for (control, end_of), center in reading.controls.items():
                if end_of != end or control not in paired_here:
                    continue
                paired = reading.necessity[end]
                target = truth.target(end, necessity)
                out.append(
                    {
                        "scenario": scenario,
                        "replicate": replicate,
                        "row": f"{row}_{control}",
                        "kind": "necessity",
                        "error": paired.center - target,
                        "control_error": center - target,
                        "std_error": paired.std_error,
                        "clamped": int(paired.clamped),
                    }
                )
    return out


def side_covers(end: str, limit: float, truth: float) -> bool:
    """Whether the one-sided limit of ``end`` covers ``truth``."""
    return limit <= truth if end == "lower" else limit >= truth


def spread_constant(std_error: np.ndarray, error: np.ndarray) -> float:
    r"""The constant :math:`c` of the SE ratio's relative SD :math:`c/\sqrt R`, by the delta method.

    With :math:`m` the mean SE and :math:`v` the error variance, the ratio is
    :math:`m/\sqrt v`, and
    :math:`R\,\mathrm{Var}\log(m/\sqrt v) \approx \mathrm{Var}(s)/m^2 + \mathrm{Var}(e^2)/(4v^2)
    - \mathrm{Cov}(s, e^2)/(m v)` with :math:`e` centred. A constant SE and a normal error give
    :math:`c = 1/\sqrt 2`.
    """
    s = np.asarray(std_error, dtype=float)
    e = np.asarray(error, dtype=float)
    e = e - e.mean()
    squared = e**2
    m, v = float(s.mean()), float(squared.mean())
    covariance = float(np.cov(s, squared)[0, 1])
    value = float(np.var(s, ddof=1)) / m**2 + float(np.var(squared, ddof=1)) / (4.0 * v**2)
    return float(np.sqrt(value - covariance / (m * v)))


def spread_upper(
    std_error: np.ndarray, error: np.ndarray, *, resamples: int = SPREAD_RESAMPLES
) -> float:
    """A bootstrap upper :data:`SPREAD_LEVEL` bound of :func:`spread_constant` (review m1).

    The delta-method constant from 400 draws has a relative SD near 6% at normal kurtosis and
    more in heavy tails, and the family pass is steep in it, so the sizing reads this bound.
    """
    s = np.asarray(std_error, dtype=float)
    e = np.asarray(error, dtype=float)
    rng = np.random.default_rng(stream_seed(study.STUDY, "pilot_spread_bootstrap"))
    draws = rng.integers(0, s.size, size=(resamples, s.size))
    values = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for index in draws:
            try:
                values.append(spread_constant(s[index], e[index]))
            except ZeroDivisionError:  # a resample of one repeated draw, at smoke sizes only
                values.append(np.nan)
    return float(np.nanquantile(values, SPREAD_LEVEL))


def summarize(records: pd.DataFrame) -> pd.DataFrame:
    """One summary row per scenario row and necessity pair.

    ``draws`` counts the reported draws a row's statistics read; a calibration row's
    ``refusal_rate`` is the share of all its draws whose limit refused.
    """
    rows = []
    records = records.assign(refused=records["refused"].fillna("").astype(str))
    for (scenario, row, kind), every in records.groupby(["scenario", "row", "kind"], sort=True):
        group = every.loc[every["refused"] == ""]
        ratio = every["min_fold_t"].astype(float)
        error = group["error"].to_numpy(dtype=float)
        se = group["std_error"].to_numpy(dtype=float)
        spread = float(np.std(error, ddof=1))
        summary: dict[str, Any] = {
            "scenario": scenario,
            "row": row,
            "kind": kind,
            "draws": len(group),
            "se_ratio": float(se.mean()) / spread,
            "spread_constant": spread_constant(se, error),
            "spread_constant_upper": spread_upper(se, error),
            "standardized_bias": float(error.mean()) / spread,
            "clamp_rate": float(group["clamped"].astype(float).mean()),
            "min_fold_t_q05": float(ratio.quantile(0.05)) if ratio.notna().any() else np.nan,
            "min_fold_t_median": float(ratio.median()) if ratio.notna().any() else np.nan,
        }
        if kind == "calibration":
            summary["refusal_rate"] = float((every["refused"] != "").mean())
            summary["coverage"] = float(group["covered"].astype(float).mean())
            summary["one_sided_coverage"] = float(group["limit_covers"].astype(float).mean())
            summary["regret"] = float(group["regret"].astype(float).mean()) / spread
        else:
            control = group["control_error"].to_numpy(dtype=float)
            summary["displacement"] = abs(float(control.mean() - error.mean())) / spread
        rows.append(summary)
    return pd.DataFrame(rows, columns=list(COLUMNS))


def main() -> None:
    """Run pilot blocks into ``--raw``, or summarize them into :data:`PILOT_CSV`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--scenarios", nargs="*", default=list(law.SCENARIOS))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--replicates", type=int, default=PILOT_DRAWS)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--csv", type=Path, default=PILOT_CSV)
    arguments = parser.parse_args()
    if arguments.summarize:
        records = [
            record
            for path in sorted(arguments.raw.glob("*.json"))
            for record in json.loads(path.read_text(encoding="utf-8"))
        ]
        summarize(pd.DataFrame(records)).to_csv(arguments.csv, index=False, float_format="%.6g")
        print(f"wrote {arguments.csv}")
        return
    arguments.raw.mkdir(parents=True, exist_ok=True)
    for scenario in arguments.scenarios:
        target = arguments.raw / f"{scenario}-{arguments.start}.json"
        if target.exists():
            print(f"{target} exists; skipped")
            continue
        keys = [
            (scenario, r) for r in range(arguments.start, arguments.start + arguments.replicates)
        ]
        with Pool(arguments.jobs) as pool:
            records = [row for rows in pool.map(_one, keys, chunksize=4) for row in rows]
        target.write_text(json.dumps(records), encoding="utf-8")
        print(f"wrote {target}: {len(keys)} draws", flush=True)


if __name__ == "__main__":
    main()
