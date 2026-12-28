"""Refit fresh draws of three studies with the variance calibration on and off.

``python -m tests.diagnostics.x315_calibrated_variance.run`` rewrites ``reading.csv``: per
setting and target, the ratio of the standard error with the calibration to the one without it,
over :data:`DRAWS` draws. It changes no study and no verdict. The case-control, two-phase and
clustered-unequal evidence pages and the standing record for ``X315-calibrated-variance`` in
``docs/roadmap.md`` cite it.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cleverly.estimators import TMLE
from tests.studies import _case_control_known_prevalence_law as law
from tests.studies import _two_phase_tmle_law as two_phase
from tests.studies import clustered_unequal_laws, clustered_unequal_properties
from tests.studies.evidence.schema import reported_inference

HERE = Path(__file__).parent
DRAWS = 40
CLUSTERED = "cluster_covariate"
CASE_COHORT = "case_cohort"


def _estimates(setting: str, draw: int) -> dict[str, Any]:
    if setting == CLUSTERED:
        frame = clustered_unequal_laws.draw_cluster_covariate(
            clustered_unequal_properties.COVARIATE_CLUSTERS, np.random.default_rng(1000 + draw)
        )
        estimate, _ = clustered_unequal_properties._covariate_fit(frame)
        return {clustered_unequal_properties.COVARIATE_TARGET: estimate}
    if setting == CASE_COHORT:
        cohort = two_phase.draw(setting, 4000, 70000 + draw)
        result, _ = two_phase.fit("augmented_parametric", setting, cohort, draw)
        return {"ate": result.estimates["ate"]}
    fit = law.fit("case_control", setting, law.draw(setting, law.N1, 90000 + draw), draw)
    return {target: fit.estimates[target] for target in law.TARGETS}


def one(key: tuple[str, int]) -> list[dict[str, Any]]:
    """The standard-error ratios of one draw."""
    setting, draw = key
    errors = {}
    shipped = TMLE._calibrates_variance
    try:
        for calibrated in (True, False):
            TMLE._calibrates_variance = calibrated
            errors[calibrated] = {
                target: reported_inference(estimate)[0]
                for target, estimate in _estimates(setting, draw).items()
            }
    finally:
        TMLE._calibrates_variance = shipped
    return [
        {"setting": setting, "target": t, "ratio": errors[True][t] / errors[False][t]}
        for t in errors[True]
    ]


def main() -> None:
    keys = [(s, d) for s in (*law.DESIGNS, CLUSTERED, CASE_COHORT) for d in range(DRAWS)]
    with ProcessPoolExecutor(4) as pool:
        rows = pd.DataFrame([row for part in pool.map(one, keys) for row in part])
    ratios = rows.groupby(["setting", "target"], sort=False)["ratio"]
    table = ratios.agg(draws="size", mean="mean", min="min", max="max").reset_index()
    table.round(4).to_csv(HERE / "reading.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
