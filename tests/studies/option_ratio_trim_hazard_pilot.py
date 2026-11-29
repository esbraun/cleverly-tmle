"""The pre-read of ``option-ratio-trim-hazard`` (X80 plan section 5), and its summary.

Before the run every cell is read on :data:`DRAWS` pilot draws of law ``LH`` at the declared n
and learners.  Each draw is fitted by every setting of
:data:`tests.studies._option_trim_hazard_law.SETTINGS` exactly as the property phase fits it,
and each fit reports all three regimens.  The draws come from :data:`PILOT_SEED`, a stream no
study draws from.

The committed summary :data:`SUMMARY` holds one row per setting and regimen: the draws and their
first and last index, the mean estimate, its bias against the exact truth, the SD of the
estimates, the standardized bias, the mean plug-in SE (the diagnostic a trimmed fit keeps), the
SE ratio, the coverage of the plug-in interval and the mean trimmed share of the regimen's
node-1 entries.  The design test reads the summary
(``tests/unit/test_option_ratio_trim_hazard_design.py``).

The pilot ran after the design review and before the declared run.  To repeat it, run
``python -m tests.studies.option_ratio_trim_hazard_pilot run --start S --draws D --out FILE``
once per block of draws, and ``python -m tests.studies.option_ratio_trim_hazard_pilot summarize
FILE...`` to write the summary.  The per-draw rows are not committed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import _option_trim_hazard_law as law
from tests.studies import option_ratio_trim_hazard_properties as properties

#: The pilot draws.  The bias rule reads the pilot biases and control offsets with the cautious
#: correlation of one between the cells of a family, so at 200 draws its pooled reading raises R
#: above the planning 1,200 even at zero; at 1,000 draws it gives 1,200 at 0.05 SD (the design
#: test shows both).
DRAWS = 1_000
N = properties.N
#: The pilot's own seed stream.
PILOT_SEED = 20268043
SUMMARY = Path(__file__).with_name("option_ratio_trim_hazard_pilot.csv")


def pilot_seed(draw: int) -> int:
    """The seed of one pilot draw."""
    sequence = np.random.SeedSequence(entropy=PILOT_SEED, spawn_key=(draw,))
    return int(sequence.generate_state(1)[0])


def records(draw: int) -> list[dict[str, Any]]:
    """Every pilot row of one draw: one per setting and regimen."""
    frame = law.sample(N, pilot_seed(draw))
    out = []
    for name, setting in law.SETTINGS.items():
        result = law.fit(frame, setting)
        for regimen in law.MASS:
            estimate = result.estimates[law.estimand(regimen)]
            low, high = estimate.plugin_interval
            truth = law.truth(regimen)
            trim = result.fits[f"{regimen} @ t={law.T}"].ratio_trim
            out.append(
                {
                    "setting": name,
                    "regimen": regimen,
                    "n": N,
                    "draw": draw,
                    "truth": truth,
                    "estimate": float(estimate.psi),
                    "std_error": float(estimate.plugin_std_error),
                    "covered": int(low <= truth <= high),
                    "trimmed_share": np.nan if trim is None else properties.node_share(trim, 1),
                }
            )
    return out


def run(start: int, draws: int, out: Path) -> None:
    """Fit draws ``start`` to ``start + draws - 1`` and write their rows."""
    rows = [row for draw in range(start, start + draws) for row in records(draw)]
    pd.DataFrame(rows).to_parquet(out, index=False)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """One summary row per setting and regimen."""
    out = []
    for (setting, regimen), group in rows.groupby(["setting", "regimen"], sort=True):
        sd = float(group["estimate"].std(ddof=1))
        bias = float(group["estimate"].mean() - group["truth"].iloc[0])
        out.append(
            {
                "setting": setting,
                "regimen": regimen,
                "n": int(group["n"].iloc[0]),
                "draws": len(group),
                "first_draw": int(group["draw"].min()),
                "last_draw": int(group["draw"].max()),
                "truth": float(group["truth"].iloc[0]),
                "mean_estimate": float(group["estimate"].mean()),
                "bias": bias,
                "sd": sd,
                "bias_over_sd": bias / sd,
                "mean_se": float(group["std_error"].mean()),
                "se_ratio": float(group["std_error"].mean()) / sd,
                "coverage": float(group["covered"].mean()),
                "trimmed_share": float(group["trimmed_share"].mean()),
            }
        )
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--start", type=int, required=True)
    runner.add_argument("--draws", type=int, required=True)
    runner.add_argument("--out", type=Path, required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("files", type=Path, nargs="+")
    arguments = parser.parse_args(argv)
    if arguments.command == "run":
        run(arguments.start, arguments.draws, arguments.out)
        return
    rows = pd.concat([pd.read_parquet(path) for path in arguments.files], ignore_index=True)
    rows = rows.drop_duplicates(["setting", "regimen", "draw"])
    summarize(rows).to_csv(SUMMARY, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
