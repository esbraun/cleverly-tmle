"""Why ``hazard_fitted__ey0_t1__auto`` of ``outcome-floor-targeting`` is red.

The interval of the untreated risk at the first visit is too short: an SE ratio of .949 and a coverage of
.9275 in 6,400 declared samples. Three readings separate the floor, the fit, the targeting and the events.

``oracle``
    The mean of the efficient influence curve at the true hazard and the true propensity, with the
    standard deviation of the curve as its standard error. Nothing is fitted and nothing is clipped, so a
    short interval here is a property of the law and the size. It also counts the first-visit events
    of an arm, raw and effective (the squared sum of their weights over the sum of squares).
``paired``
    The same oracle on the 6,400 declared samples, beside the published fits and beside the untargeted
    one-step estimate at the two fitted models. The paired gaps say how much of the loss of coverage each
    part explains. It also counts the samples below ten events, raw and under the inverse-probability
    weights, beside the share that the library flags for few events. That flag reads the observation
    weights alone, and it also fires below ten effective residuals.
``targeting``
    The published fit beside the one-step estimate on fresh samples of 20,000 and 80,000 rows: how far
    the targeting step moves the standard error, and how often the fit warns of a sparse influence curve
    for this risk. What
    targeting adds must shrink with the rows if it is a finite-sample term. An error that both variances
    share cancels here, and ``oracle`` and ``fits`` read it.
``fits``
    The declared fit, on fresh seeds, at 20,000 rows under three floors on the same samples, and at 80,000 rows. The
    pair at 1e-9 clips nothing, so a difference from it is the work of the floor.

``python -m tests.diagnostics.x337_outcome_floor.red_cell --output DIR --part PART`` writes
``red-cell-oracle.csv`` in about two minutes on four cores, ``red-cell-paired.csv`` and
``red-cell-events.csv`` in about ten, ``red-cell-targeting.csv`` in about fifteen, or ``red-cell-fits.csv`` and
``red-cell-floors.csv`` in about an hour. The committed copies stand beside this module.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cleverly.exceptions import SparseInfluenceWarning
from tests.studies import outcome_floor_targeting as study
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.manifest import read_rows
from tests.studies.evidence.properties import ratio_intervals
from tests.studies.outcome_floor_targeting_law import (
    GLM,
    FirstVisitLogistic,
    Survival,
    _covariate,
    expit,
)

ORACLE_SEED: Final[int] = 777
FITS_SEED: Final[int] = 888
TARGETING_SEED: Final[int] = 999
#: Rows and samples of each oracle reading.
ORACLE: Final[tuple[tuple[int, int], ...]] = ((20_000, 20_000), (80_000, 8_000), (320_000, 3_000))
#: Rows, samples and floors of each reading of the declared fit.
FITS: Final[tuple[tuple[int, int, tuple[str, ...]], ...]] = (
    (20_000, 300, (study.AUTO, study.TINY, study.FIXED)),
    (80_000, 1_600, (study.AUTO,)),
)
#: Rows and samples of each reading of the targeting step.
TARGETING: Final[tuple[tuple[int, int], ...]] = ((20_000, 1_000), (80_000, 400))
Z: Final[float] = 1.959963984540054
CELL: Final[study.Cell] = study.CELLS["hazard_fitted"]


def oracle_sample(n: int, index: int) -> list[dict[str, Any]]:
    """Both first-visit risks of one sample at the true nuisances."""
    law = CELL.law
    assert isinstance(law, Survival)
    rng = np.random.default_rng([ORACLE_SEED, n, index])
    w = _covariate(n, rng)
    share = expit(w)
    a = rng.random(n) < share
    y = rng.random(n) < law.hazard(1, a, w)
    rows = []
    for arm, name in ((1, "ey1_t1"), (0, "ey0_t1")):
        risk = law.hazard(1, arm, w)
        weight = (a == arm) / (share if arm else 1.0 - share)
        curve = weight * (y - risk) + risk
        weights = weight[y & (a == arm)]
        rows.append(
            {
                "target": name,
                "n": n,
                "floor": "none",
                "estimate": curve.mean(),
                "std_error": curve.std() / n**0.5,
                "events": len(weights),
                "effective": weights.sum() ** 2 / max(float((weights**2).sum()), 1e-300),
            }
        )
    return rows


def fitted_sample(n: int, index: int, floors: tuple[str, ...]) -> list[dict[str, Any]]:
    """Every risk of one sample under each floor."""
    warnings.filterwarnings("ignore")
    frame = CELL.law.draw(n, np.random.default_rng([FITS_SEED, n, index]))
    events = {f"ey{arm}": int(((frame["a"] == arm) & (frame["y1"] == 1)).sum()) for arm in (0, 1)}
    return [
        {
            "target": target,
            "n": n,
            "floor": floor,
            "index": index,
            "estimate": row["estimate"],
            "std_error": row["std_error"],
            "events": events.get(target[:3], np.nan),
        }
        for (target, floor), row in study.fit_sample(CELL, frame, floors).items()
    ]


def paired_sample(index: int) -> dict[str, float]:
    """The untreated first-visit risk of one declared sample, untargeted, with its event counts."""
    frame = CELL.law.draw(CELL.n, study.sample_rng(CELL.name, index))
    return {"replicate": index, **untargeted(frame)}


def targeting_sample(n: int, index: int) -> dict[str, float]:
    """The published reading of the same risk on one fresh sample, beside the untargeted ones."""
    law = CELL.law
    assert isinstance(law, Survival)
    frame = law.draw(n, np.random.default_rng([TARGETING_SEED, n, index]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimate, error, *_ = law._fit(frame, study.AUTO).estimates["ey0_t1"]
    warned = any(
        issubclass(w.category, SparseInfluenceWarning)
        and "risk_regimen[control @ t=1]" in str(w.message)
        for w in caught
    )
    fitted = {"n": n, "estimate": estimate, "std_error": error, "warned": warned}
    return {**fitted, **untargeted(frame)}


def targeting_table(rows: pd.DataFrame) -> pd.DataFrame:
    """The standard error of the published fit over the one-step's, by size, and the paired coverage."""
    out = []
    for n, own in rows.groupby("n"):
        ratio = own["std_error"] / own["std_error_one_step"]
        published, one_step = (
            covers("ey0_t1", own[f"estimate{end}"].to_numpy(), own[f"std_error{end}"].to_numpy())
            for end in ("", "_one_step")
        )
        gap = one_step.astype(float) - published
        moved = (own["estimate"] - own["estimate_one_step"]) / own["std_error_one_step"]
        out.append(
            {
                "n": n,
                "samples": len(own),
                "std_error_ratio": ratio.mean(),
                "std_error_ratio_std_error": ratio.std(ddof=1) / len(own) ** 0.5,
                "mean_estimate_change": moved.mean(),
                "sd_estimate_change": moved.std(ddof=1),
                "coverage_gap": gap.mean(),
                "coverage_gap_std_error": gap.std(ddof=1) / len(own) ** 0.5,
                "share_warned": own["warned"].mean(),
            }
        )
    return pd.DataFrame(out)


def untargeted(frame: pd.DataFrame) -> dict[str, float]:
    """The oracle and the one-step estimate of the untreated first-visit risk, with event counts."""
    warnings.filterwarnings("ignore")
    law = CELL.law
    assert isinstance(law, Survival)
    w, a = frame["w"].to_numpy(float), frame["a"].to_numpy(float)
    y = frame["y1"].to_numpy(float)
    row: dict[str, float] = {}

    def reading(name: str, share: np.ndarray, risk: np.ndarray) -> np.ndarray:
        weight = (a == 0) / (1.0 - share)
        curve = weight * (y - risk) + risk
        row[f"estimate_{name}"] = curve.mean()
        row[f"std_error_{name}"] = curve.std() / len(w) ** 0.5
        return weight[(a == 0) & (y == 1)]

    weights = reading("oracle", expit(w), law.hazard(1, 0, w))
    row["events"] = len(weights)
    row["effective"] = weights.sum() ** 2 / (weights**2).sum()
    share = GLM("binomial").fit(w[:, None], a).predict_proba(w[:, None])[:, 1]
    visits, outcomes, alive = [], [], np.ones(len(w), dtype=bool)
    for visit in range(1, law.visits + 1):
        now = frame[f"y{visit}"].to_numpy(float)
        visits.append(np.column_stack([w, a, np.full(len(w), float(visit))])[alive])
        outcomes.append(now[alive])
        alive = alive & (now == 0)
    model = FirstVisitLogistic().fit(np.vstack(visits), np.concatenate(outcomes))
    first = np.column_stack([w, np.zeros(len(w)), np.ones(len(w))])
    reading("one_step", share, model.predict_proba(first)[:, 1])
    return row


def paired_tables(drawn: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The three readings of the red cell on the declared samples, and the samples by event count."""
    target = "ey0_t1"
    rows = read_rows(study.STUDY.artifact("property-replicates.parquet"))
    own = rows.loc[rows["cell"] == study.property_cell(CELL.name, target)]
    held = drawn.merge(own, on="replicate", validate="one_to_one")
    assert len(held) == len(own)
    published = held["covered"].to_numpy(float)
    out = []
    for name in ("oracle", "one_step", "published"):
        end = "" if name == "published" else f"_{name}"
        shown = held[[f"estimate{end}", f"std_error{end}"]].set_axis(
            ["estimate", "std_error"], axis=1
        )
        hits = covers(target, shown["estimate"].to_numpy(), shown["std_error"].to_numpy())
        ratio = ratio_intervals(shown, replicates=2_000, confidence_level=0.99, seed=ORACLE_SEED)
        limits = clopper_pearson(int(hits.sum()), len(hits), confidence_level=0.99)
        gap = hits - published
        out.append(
            {
                "reading": name,
                "samples": len(hits),
                "se_ratio": shown["std_error"].mean() / shown["estimate"].std(ddof=1),
                "se_ratio_low": ratio["se_ratio"].low,
                "se_ratio_high": ratio["se_ratio"].high,
                "coverage": hits.mean(),
                "coverage_low": limits.low,
                "coverage_high": limits.high,
                "coverage_gap": gap.mean(),
                "coverage_gap_std_error": gap.std(ddof=1) / len(gap) ** 0.5,
            }
        )
    events = [
        {
            "count": name,
            "mean": held[name].mean(),
            "share_below_ten": (held[name] < 10).mean(),
            "share_labelled": held["few_events"].mean(),
        }
        for name in ("events", "effective")
    ]
    return pd.DataFrame(out), pd.DataFrame(events)


def covers(target: str, estimate: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Whether the 95% interval of each row holds the truth: on the logit scale for a risk."""
    truth = CELL.truths[target]
    if target.startswith("ate"):
        return np.asarray(np.abs(estimate - truth) <= Z * error)
    gap = np.abs(np.log(estimate / (1 - estimate)) - np.log(truth / (1 - truth)))
    return np.asarray(gap <= Z * error / (estimate * (1 - estimate)))


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    """The calibration of each target, size and floor, with 99% intervals."""
    out = []
    for (n, floor, target), own in rows.groupby(["n", "floor", "target"], sort=False):
        estimate, error = own["estimate"].to_numpy(float), own["std_error"].to_numpy(float)
        ratio = ratio_intervals(own, replicates=2_000, confidence_level=0.99, seed=ORACLE_SEED)
        covered = int(covers(target, estimate, error).sum())
        limits = clopper_pearson(covered, len(own), confidence_level=0.99)
        row = {
            "target": target,
            "n": n,
            "floor": floor,
            "samples": len(own),
            "se_ratio": error.mean() / estimate.std(ddof=1),
            "se_ratio_low": ratio["se_ratio"].low,
            "se_ratio_high": ratio["se_ratio"].high,
            "coverage": covered / len(own),
            "coverage_low": limits.low,
            "coverage_high": limits.high,
        }
        row |= {name: own[name].mean() for name in ("events", "effective") if name in own}
        out.append(row)
    return pd.DataFrame(out)


def floor_effect(rows: pd.DataFrame) -> pd.DataFrame:
    """The largest difference of a floor from ``auto`` on the same samples, in standard errors."""
    sizes = rows.loc[rows.groupby("n")["floor"].transform("nunique") > 1]
    wide = sizes.pivot_table(
        index=["target", "index"], columns="floor", values=["estimate", "std_error"]
    )
    own = wide["std_error"][study.AUTO]
    out = []
    for floor in (study.TINY, study.FIXED):
        gap = (wide["estimate"][floor] - wide["estimate"][study.AUTO]).abs() / own
        change = (wide["std_error"][floor] / own - 1).abs()
        for target in dict.fromkeys(sizes["target"]):
            out.append(
                {
                    "target": target,
                    "floor": floor,
                    "samples": len(gap[target]),
                    "largest_estimate_change": gap[target].max(),
                    "largest_std_error_change": change[target].max(),
                }
            )
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose the red cell of outcome-floor-targeting."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--part", choices=("oracle", "paired", "targeting", "fits"), required=True)
    known = parser.parse_args()
    known.output.mkdir(parents=True, exist_ok=True)
    if known.part == "paired":
        drawn = Parallel(known.jobs)(delayed(paired_sample)(i) for i in range(CELL.kept))
        readings, events = paired_tables(pd.DataFrame(drawn))
        readings.to_csv(known.output / "red-cell-paired.csv", index=False)
        events.to_csv(known.output / "red-cell-events.csv", index=False)
        return
    if known.part == "targeting":
        sizes = [(n, i) for n, count in TARGETING for i in range(count)]
        drawn = Parallel(known.jobs)(delayed(targeting_sample)(*size) for size in sizes)
        table = targeting_table(pd.DataFrame(drawn))
        table.to_csv(known.output / "red-cell-targeting.csv", index=False)
        return
    tasks: list[Any]
    if known.part == "oracle":
        tasks = [delayed(oracle_sample)(n, i) for n, count in ORACLE for i in range(count)]
    else:
        tasks = [delayed(fitted_sample)(n, i, f) for n, count, f in FITS for i in range(count)]
    drawn = Parallel(known.jobs)(tasks)
    rows = pd.DataFrame([row for sample in drawn for row in sample])
    summary(rows).to_csv(known.output / f"red-cell-{known.part}.csv", index=False)
    if known.part == "fits":
        floor_effect(rows).to_csv(known.output / "red-cell-floors.csv", index=False)


if __name__ == "__main__":
    main()
