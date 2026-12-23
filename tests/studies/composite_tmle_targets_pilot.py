"""The pre-read of ``composite-tmle-targets`` (X239 plan section 5), and its summary.

Before the declaration every fitted cell is read at the declared n and learners: each setting on
:data:`CALIBRATION_DRAWS` pilot draws a law, and each guarded configuration with a wrong nuisance
on :data:`CORRECTED_DRAWS`.  The draws come from :data:`PILOT_SEED`, a root no study draws from,
and each draw goes through the property phase's own fit
(:func:`tests.studies.composite_tmle_targets_properties.fit_payload`).

The committed summary :data:`SUMMARY` holds one row per fitted cell: the draws, the bias over the
SD of the estimates, the SE ratio, the coverage, the kurtosis of the estimates (which sets the
Monte Carlo error of the SE ratio), and, where the group also reads the plug-in, the median
distance the targeting step moved the estimate, in reported standard errors.  The design test
reads the summary (``tests/unit/test_composite_tmle_targets_design.py``).

Run ``python -m tests.studies.composite_tmle_targets_pilot --jobs J``.  The per-draw rows are not
committed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tests.studies import composite_tmle_targets_properties as properties
from tests.studies.evidence.replication import fit_properties

CALIBRATION_DRAWS = 2_400
CORRECTED_DRAWS = 800
#: The pilot's own seed root.
PILOT_SEED = 20267853
SUMMARY = Path(__file__).with_name("composite_tmle_targets_pilot.csv")


def payloads() -> list[tuple[properties.Payload]]:
    """Every pilot key, one stream a group."""
    out: list[tuple[properties.Payload]] = []
    for stream, (family, scenario, _, configuration) in enumerate(properties.specs()):
        draws = CALIBRATION_DRAWS if family == properties.CALIBRATION else CORRECTED_DRAWS
        for draw in range(draws):
            sequence = np.random.SeedSequence(entropy=PILOT_SEED, spawn_key=(stream, draw))
            seed = int(sequence.generate_state(1)[0])
            out.append(((family, scenario, draw, properties.N, draws, seed, configuration),))
    return out


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """One summary row per fitted cell."""
    suffix = f"__{properties.UNTARGETED}"
    plug_ins = {
        str(cell).removesuffix(suffix): group.set_index("replicate")["estimate"]
        for cell, group in rows.loc[rows["cell"].str.endswith(suffix)].groupby("cell")
    }
    out = []
    for (family, cell), group in rows.groupby(["property", "cell"], sort=True):
        errors = (group["estimate"] - group["truth"]).to_numpy(dtype=float)
        sd = float(np.std(errors, ddof=1)) if np.ptp(errors) > 0.0 else 0.0
        centred = errors - errors.mean()
        plug_in = plug_ins.get(str(cell).rsplit("__", 1)[0])
        moved = np.nan
        if plug_in is not None and not str(cell).endswith(suffix):
            paired = group.set_index("replicate")
            moved = float(((paired["estimate"] - plug_in).abs() / paired["std_error"]).median())
        out.append(
            {
                "property": family,
                "cell": cell,
                "role": group["role"].iloc[0],
                "n": int(group["n"].iloc[0]),
                "draws": len(group),
                "truth": float(group["truth"].iloc[0]),
                "bias": float(errors.mean()),
                "sd": sd,
                "bias_over_sd": float(errors.mean()) / sd if sd else np.nan,
                "se_ratio": float(group["std_error"].mean()) / sd if sd else np.nan,
                "coverage": float(group["covered"].mean()),
                "kurtosis": float(np.mean(centred**4) / np.mean(centred**2) ** 2) if sd else np.nan,
                "median_move": moved,
            }
        )
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, required=True)
    arguments = parser.parse_args(argv)
    outcomes = fit_properties(
        payloads(),
        properties.fit_payload,
        cells_of=properties.cells_of,
        cell_of=properties.group_of,
        replicate_of=lambda key: int(key[0][2]),
        n_jobs=arguments.jobs,
        draw=properties.draw_payload,
        derived=properties.DERIVED_CELLS,
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    summarize(rows).to_csv(SUMMARY, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
