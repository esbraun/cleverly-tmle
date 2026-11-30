r"""Evidence for ``riesz_tmle`` under weak overlap, with thresholds fixed before the run.

R1 plan 5.5 (rev 9), freeze 1. **Declared, not yet run or registered**: the declared run is
``tests/canonical/riesz_weak_overlap/regenerate.py``. R = 3,200, sized from the committed pilot
(:mod:`tests.studies.riesz_weak_overlap_pilot`), which also fixes the study statistics' reported
thresholds (:func:`thresholds_from_pilot`).

**Law WO** (:mod:`tests.studies._riesz_laws`): law PL with the overlap scale ``s`` in 1, 1.8 and
2.6 (moderate, weak, severe; the true ``g`` reaches 0.109, 0.022 and 0.0042, ``expit(-2.1 s)``;
the plan's "about 0.03 and 0.01" were loose), n = 2,000.
Estimand: the ATE. **Arms**: analytic (correct GLMs, the shipped default ``g`` bounds) and
direct dense (correct outcome GLM); both fit each draw.

**Diagnostic (gated).** Per draw and arm, the library's shipped flag: ``Tails.extreme`` on any
stage (``riesz/diagnostics.py``; Kish share of ``w |omega|`` below ``TAIL_ESS_SHARE`` or one
row's leverage above ``TAIL_LEVERAGE``), the flag a user reads in
``nuisance_models().representer_frame()`` (design review B2).

**Study statistics (reported).** Per draw and arm, the worst member's three statistics of the observed
representer on its cell (:func:`~tests.studies.riesz_study_tools.overlap_statistics`): the
largest ``|alpha|`` over its median, the share of ``|alpha| > 20`` and the Kish
effective-sample share of ``omega`` (``alpha`` on one stage). It fires when any statistic is
past its threshold. **Threshold rule, declared before the pilot**
(:func:`thresholds_from_pilot`): each threshold sits midway between the moderate rung's
:data:`MODERATE_QUANTILE` quantile and the severe rung's :data:`SEVERE_QUANTILE` quantile,
pooled over both arms, in the statistic's extreme direction, on the log scale for the ratio
and on the natural scale for the two shares.

**Gates.** Diagnostic response: the shipped flag's firing rate's exact 99% lower bound at least 0.80 at
severe, and its upper bound at most 0.10 at moderate, both arms; the coverage floor (exact 99%
lower bound at least 0.90) at moderate, both arms. Weak and severe rungs report bias, coverage
and SE ratio (``reporting`` cells; a red is narrated only after the full 3,200 draws).

**Reading, declared before any run.** guide/studies.md "Red cells", verbatim:

    A red calibration row is a finite-sample red only when the 99% interval of its SE ratio
    contains 1, the upper end of its coverage interval is at or above 0.95 (over-coverage
    alone is no defect), and the diagnosis finds no defect. It then goes to `reporting` with
    an owner in the roadmap's Red-cell owners table. An unfixed defect never ends as an owner
    row. Declare this reading before the run.

    Any other red row is a defect suspect: an SE-ratio interval wholly above 1.07, one wholly
    below 1 (the anti-conservative side keeps the full band test), or a conservative interval
    whose coverage is below the floor.

The study gates no calibration row, so every red here (a coverage floor, a response gate or
the oracle condition) is a defect suspect under the second paragraph. No conservative reading
is declared (repeat review N-d).
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _riesz_laws as laws
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SLUG: Final = "riesz-weak-overlap"
SEED: Final = 20261475
RESAMPLING_SEED: Final = 20261476

N: Final = 2_000
RUNGS: Final[tuple[str, ...]] = tuple(laws.OVERLAP_SCALES)
ARMS: Final[dict[str, tools.Arm]] = {
    "analytic": tools.Arm("analytic", "pl_correct", "analytic", "pl_correct"),
    "direct": tools.Arm("direct", "pl_correct", "direct"),
}
ESTIMAND: Final = "ate"

#: The response gates (plan 5.5).
SEVERE_FIRING_FLOOR: Final = 0.80
MODERATE_FIRING_CEILING: Final = 0.10
#: The threshold rule's quantiles, declared before the pilot.
MODERATE_QUANTILE: Final = 0.995
SEVERE_QUANTILE: Final = 0.005
#: The pilot draws per rung the threshold rule reads.
THRESHOLD_DRAWS: Final = 200
#: The extreme-representer thresholds: :func:`thresholds_from_pilot` on the committed pilot
#: (``riesz_weak_overlap_pilot_draws.csv``, 200 draws per rung and arm), which the design test
#: recomputes.
THRESHOLDS: Final[Mapping[str, float] | None] = {
    "max_over_median": 12.078675885226833,
    "share_above_20": 0.0008431703205,
    "kish_share": 0.6154975194852499,
}

PROPERTY_REPLICATES: Final = 3_200
PRIMARY_REPLICATES: Final = 1_200
PRIMARY_N: Final = N
SCENARIO: Final = f"wo_moderate_n{N}"
SCENARIOS: Final[dict[str, tuple[str, ...]]] = {SCENARIO: (ESTIMAND,)}
FAILURE_BOUND: Final = 0.01
RED_CELL_OWNER: Final = "R1-riesz-weak-overlap-finite-sample"

TRUTHS: Final = {rung: laws.arm_truths(laws.overlap_law(rung)) for rung in RUNGS}


def cell(arm: str, rung: str) -> str:
    """``<arm>_<rung>``."""
    return f"{arm}_{rung}"


PROPERTY_CELLS: Final[dict[str, tuple[str, ...]]] = {
    "coverage_floor": tuple(cell(arm, "moderate") for arm in ARMS),
    "reported": tuple(cell(arm, rung) for arm in ARMS for rung in ("weak", "severe")),
}
#: The diagnostic-response summary cells (computed from the rows' statistics).
RESPONSE_CELLS: Final[tuple[str, ...]] = tuple(
    cell(arm, rung) for arm in ARMS for rung in ("moderate", "severe")
)

STUDY: Final = StudyRecord(
    name="Riesz TMLE under weak overlap",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "riesz_weak_overlap",
    document="docs/technical-reference/method-evidence/riesz-weak-overlap.md",
    anchor="riesz-tmle-under-weak-overlap",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-riesz-weak-overlap",
    reference=None,
    failure_bound={"cleverly-riesz-weak-overlap": FAILURE_BOUND},
    modules=(
        "tests/studies/riesz_weak_overlap.py",
        "tests/studies/riesz_weak_overlap_properties.py",
        "tests/studies/riesz_weak_overlap_pilot.py",
        "tests/studies/riesz_study_tools.py",
        "tests/studies/riesz_sizing.py",
        "tests/studies/mtp_study_tools.py",
        "tests/studies/_riesz_laws.py",
        "tests/studies/_riesz_flex.py",
        "src/cleverly/riesz/engine.py",
        "src/cleverly/riesz/direct.py",
        "src/cleverly/riesz/dictionary.py",
        "src/cleverly/riesz/min_distance.py",
        "src/cleverly/riesz/targeting.py",
        "src/cleverly/riesz/representers.py",
        "src/cleverly/riesz/result.py",
        "src/cleverly/estimators/tmle.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.riesz_weak_overlap",
    properties_module="tests.studies.riesz_weak_overlap_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="gated",
)

CONFIGURATION: Final[dict[str, Any]] = {
    "law": "WO (law PL with overlap scale s), n = 2000",
    "scales": dict(laws.OVERLAP_SCALES),
    "estimator": "RieszTMLE (method='riesz_tmle'), n_folds=10, random_state=<fit seed>",
    "arms": {name: {"representer": arm.representer} for name, arm in ARMS.items()},
    "threshold_rule": {
        "moderate_quantile": MODERATE_QUANTILE,
        "severe_quantile": SEVERE_QUANTILE,
    },
    "truths": {rung: TRUTHS[rung][ESTIMAND] for rung in RUNGS},
}


def fit(arm: str, frame: pd.DataFrame, seed: int) -> Any:
    """Fit ``arm`` on a WO draw (the ATE only)."""
    return tools.fit_arm(ARMS[arm], frame, seed, estimands=("ey1", "ey0", "ate"))


def thresholds_from_pilot(table: pd.DataFrame) -> dict[str, float]:
    """The declared rule applied to the pilot's per-draw statistics (both arms pooled).

    ``table`` has one row per draw and arm with ``rung``, ``replicate`` and the three
    statistics. Only the first :data:`THRESHOLD_DRAWS` draws of each rung are read: the moderate
    extension sizes the coverage floor and leaves the thresholds as fixed (plan rev 7, 5.5).
    """
    table = table.loc[table["replicate"] < THRESHOLD_DRAWS]
    moderate = table.loc[table["rung"] == "moderate"]
    severe = table.loc[table["rung"] == "severe"]
    out = {}
    for statistic, high_is_extreme, log in (
        ("max_over_median", True, True),
        ("share_above_20", True, False),
        ("kish_share", False, False),
    ):
        upper = MODERATE_QUANTILE if high_is_extreme else 1.0 - MODERATE_QUANTILE
        lower = SEVERE_QUANTILE if high_is_extreme else 1.0 - SEVERE_QUANTILE
        a = float(np.quantile(moderate[statistic], upper))
        b = float(np.quantile(severe[statistic], lower))
        out[statistic] = float(np.exp(0.5 * (np.log(a) + np.log(b)))) if log else 0.5 * (a + b)
    return out


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample (moderate) from an explicit seed, and its truth."""
    if scenario != SCENARIO:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    return laws.overlap_law("moderate").draw(n, seed), {ESTIMAND: TRUTHS["moderate"][ESTIMAND]}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    seed = stream_seed(record, "fit_seed", "primary", scenario, replicate)
    estimate = fit("analytic", frame, seed).estimates[ESTIMAND]
    reading = tools.inference_row(estimate, TRUTHS["moderate"][ESTIMAND], False)
    low, high = estimate.plugin_interval
    return [
        {
            "implementation": record.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": n,
            "estimand": ESTIMAND,
            "truth": reading["truth"],
            "estimate": reading["estimate"],
            "inference_estimate": reading["estimate"],
            "std_error": reading["std_error"],
            "ci_lower": float(low),
            "ci_upper": float(high),
            "inference_scale": "identity",
            "covered": reading["covered"],
            "initial_estimate": float("nan"),
        }
    ]


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, size = key
    return laws.overlap_law("moderate").draw(size, replicate_seed(record, scenario, replicate))


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication (the analytic arm at moderate overlap)."""
    outcomes = replication.fit_primary(
        [(scenario, r, n) for scenario in record.scenarios for r in range(replicates)],
        partial(_primary, record),
        draw=partial(_sample, record),
        rows_at=None,
        n_jobs=n_jobs,
        implementation=record.implementation,
        seed_of=lambda key: replicate_seed(record, key[0], key[1]),
    )
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])
