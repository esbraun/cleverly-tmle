"""Pair the declared difference projection with BASE on the X313 property draws.

Use separate directories for each build. A lost fit needs manual review. A cell
that fails the screen needs more pairs before deciding whether to rerun the study.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_point_estimands as study
from tests.studies import few_cluster_point_estimands_properties as properties

CONTROL = f"__{properties.CONTROL_ARM}"
CLAUSE_ONE = 0.80
OPTION = "projection_difference"
FIT = "drtmle_known"
POSITIVE = f"__{floor.REFERENCE_ARM}"
DRAWS = 8000
MARGINS = study.STUDY.margins


def history():
    frame = pd.read_csv(Path(__file__).parents[1] / "x313_later_code/reading.csv")
    return frame.loc[
        frame.cell.str.startswith(f"{FIT}-{OPTION}-") & frame.clusters.isin([20, 30, 39])
    ]


def tasks():
    return sorted(
        {(row.cell.rsplit("__", 2)[1], int(row.clusters)) for row in history().itertuples()}
    )


def refit(folder: Path, law: str, clusters: int, draws: int):
    """Run a single key on this checkout and retain the two coefficients and their controls."""
    if (law, clusters) not in tasks():
        raise ValueError("unknown key")
    folder.mkdir(exist_ok=True, parents=True)
    every = study.CONFIGURATIONS
    started = time.process_time()
    try:
        study.CONFIGURATIONS = {FIT: every[FIT]}
        rows = study.key_rows(
            (law, OPTION, clusters),
            stream="property",
            replicates=draws,
            checkpoint=folder / f"{law}-{clusters}" if draws % study.ROW_CHUNK == 0 else None,
        )
    finally:
        study.CONFIGURATIONS = every
    if rows.attrs["lost"]:
        raise SystemExit(f"lost fits require review: {rows.attrs['lost']}")
    rows.attrs = {}
    rows = rows.loc[rows.cell.str.endswith((POSITIVE, CONTROL))]
    if len(rows) != 4 * draws:
        raise ValueError("missing draws")
    rows.to_parquet(folder / f"{law}-{clusters}-{draws}.parquet")
    print(law, clusters, draws, "CPU seconds", time.process_time() - started)


def _covers(rows: pd.DataFrame) -> pd.Series:
    half = stats.t.ppf(0.975, rows["reference_df"]) * rows["std_error"]
    return (rows["estimate"] - rows["truth"]).abs() <= half


def changes(before, after, *, bias, width, seed):
    """Use the same bootstrap indices for both fits, their SEs and their spreads."""
    old = before.estimate.to_numpy()
    new = after.estimate.to_numpy()
    common = (before.withheld.to_numpy() == 0) & (after.withheld.to_numpy() == 0)
    old_se = np.where(common, before.std_error, np.nan)
    new_se = np.where(common, after.std_error, np.nan)

    def values(idx):
        spread = old[idx].std(axis=-1, ddof=1)
        q = new[idx].std(axis=-1, ddof=1) / spread
        m = (new[idx] - old[idx]).mean(axis=-1) / spread
        end = np.abs(bias + m) / q + 2.576 / np.sqrt(DRAWS)
        ratio = width * np.nanmean(new_se[idx], axis=-1) / np.nanmean(old_se[idx], axis=-1) / q
        return end, ratio

    b, r = values(np.arange(len(old)))
    rng = np.random.default_rng(seed)
    draws = MARGINS.bootstrap_replicates
    samples = np.concatenate(
        [
            np.stack(values(rng.integers(len(old), size=(min(100, draws - i), len(old)))), axis=1)
            for i in range(0, draws, 100)
        ]
    )
    upper = np.quantile(samples, 1 - (1 - MARGINS.confidence_level) / 2, axis=0)
    return {
        "bias_end": b,
        "width": r,
        "bias_upper": upper[0],
        "width_upper": upper[1],
        "bias_pass": max(b, upper[0]) < MARGINS.standardized_bias and np.isfinite(upper[0]),
        "width_pass": max(r, upper[1]) <= floor.CLAUSE_TWO_CEILING and np.isfinite(upper[1]),
    }


def read(folder):
    saved = pd.read_csv(study.STUDY.artifacts / "properties.csv").set_index("cell")
    out = []
    summaries = {}
    for row in history().itertuples():
        key = row.cell
        law = key.rsplit("__", 2)[1]
        count = row.clusters
        minimum = 400 if count == 20 else 200
        files = list((folder / "head").glob(f"{law}-{count}-*.parquet"))
        path = max(files, key=lambda p: int(p.stem.split("-")[-1]))
        draws = int(path.stem.split("-")[-1])

        def block(file, cell=key, number=draws, minimum=minimum):
            data = pd.read_parquet(file, filters=[("cell", "==", cell + POSITIVE)]).sort_values(
                "replicate"
            )
            if number < minimum or not np.array_equal(data.replicate, np.arange(number)):
                raise ValueError("incomplete pairing")
            return data.reset_index(drop=True)

        old = block(folder / "base" / path.name)
        new = block(path)
        pd.testing.assert_frame_equal(old[["truth", "n"]], new[["truth", "n"]])
        prior = saved.loc[key + POSITIVE]
        loss = max(0, row.hits_lost - row.hits_gained) / row.paired
        later = row.x343_hits_lost / max(row.x343_draws, 1)
        own = floor.clopper_pearson(
            round(row.coverage * row.draws), row.draws, confidence_level=MARGINS.confidence_level
        ).low
        prior_lower = max(prior.all_draw_ci_lower - loss, own) - later
        hit = _covers(new) & (new.withheld == 0)
        was = _covers(old) & (old.withheld == 0)
        delta = hit.mean() - was.mean()
        lower = max(
            prior_lower + min(0, delta),
            floor.clopper_pearson(
                int(hit.sum()), draws, confidence_level=MARGINS.confidence_level
            ).low,
        )
        result = changes(
            old,
            new,
            bias=prior.standardized_bias,
            width=min(row.scaled_se_ratio_upper, row.own_se_ratio_upper),
            seed=study.RESAMPLING_SEED,
        )
        if path not in summaries:
            cells = pd.read_parquet(path).assign(requested_replicates=draws)
            summaries[path] = properties.summarize_properties(cells).set_index("cell")
        control = summaries[path].loc[key + CONTROL, "paired_se_ratio_ci_upper"]
        result["control"] = control
        result["control_pass"] = (
            not row.control_gated or row.control_ratio_upper >= CLAUSE_ONE or control < CLAUSE_ONE
        )
        stands = (
            lower >= floor.G1_FLOOR
            and result["bias_pass"]
            and result["width_pass"]
            and result["control_pass"]
        )
        out.append(dict(cell=key, draws=draws, lower=lower, delta=delta, stands=stands, **result))
    return pd.DataFrame(out)


def planted():
    """Moving every point away from zero by a quarter SD must fail the bias screen."""
    x = np.random.default_rng(study.SEED).normal(size=400)
    old = pd.DataFrame({"estimate": x, "withheld": 0, "std_error": 1.0})
    for b in [-0.02, 0.02]:
        for shift in [0.0, np.copysign(0.25, b)]:
            after = old.assign(estimate=x + shift * x.std(ddof=1))
            result = changes(old, after, bias=b, width=1.0, seed=study.RESAMPLING_SEED)
            print(b, shift, result)
            assert result["bias_pass"] == (shift == 0) and result["width_pass"]


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "tasks":
        for law, count in tasks():
            print(law, count, 400 if count == 20 else 200)
    elif cmd == "refit":
        refit(Path(args[0]), args[1], int(args[2]), int(args[3]))
    elif cmd == "planted":
        planted()
    elif cmd == "read":
        table = read(Path(args[0]))
        table.to_csv(Path(args[0]) / "reading.csv", index=False, lineterminator="\n")
        print(table.loc[~table.stands])
        raise SystemExit(not table.stands.all())
    else:
        raise ValueError(cmd)
