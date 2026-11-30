r"""Evidence for the direct representer's consistency and coverage beside ``FLEX``.

R1 plan 5.3 (rev 9), freeze 1. **Declared, not yet run or registered**: the declared run is
``tests/canonical/riesz_direct/regenerate.py``. R = 4,800, sized from the pilots of
:mod:`tests.studies.riesz_direct_pilot`. No draw of the declared seeds has been seen.

**Laws** (:mod:`tests.studies._riesz_laws`): DL-point (a kinked outcome term outside
``FLEX``'s span at every finite knot count), DL-mar (DL-point with the outcome missing at
random), DL-mtp (a bounded density ratio, policies P-smooth and P-cap in one fit) and DL-na
(law NA). The outcome learner is ``FLEX`` throughout (:mod:`tests.studies._riesz_flex`), R1's
adaptive arm: a study instrument whose population limit is computed exactly, so the
outcome-limit check bounds the outcome side of the product remainder. No arm certifies
``FLEX`` or any learner. Ladder n = 1,000, 2,000 and 4,000.

**Cells** (one regression phase per law and draw in the plan; the driver refits ``FLEX`` per
arm, which costs at most 0.22 s and leaves every representer unchanged):

=========================  =================  ===============================  ===========================
law                        cell               representer                      gate
=========================  =================  ===============================  ===========================
DL-point, DL-mar, DL-na    D-sieve            default                          calibration at n = 4,000 (``ate``); bias at every rung; root-n spread slope; representer error and its slope reported
DL-na                      D-sieve            default                          representer level at n = 4,000, each arm: 99% upper bound of the mean relative error below 0.20
DL-mtp P-smooth            D-sieve            default                          calibration at n = 4,000; bias at every rung; representer error and slope reported
DL-mtp P-cap               D-sieve            default                          reporting: outside the approximation-rate condition
DL-na                      R-additive         rev-1 additive (fixed)           must fail the representer level; bias, SE ratio and coverage of the would-be interval reported
DL-point                   C-fixed            fixed main terms                 reporting, against its expected reading
DL-point                   D-appendix         default, ``tuning="appendix"``   reporting
DL-point (n = 4,000)       C-invalid          default, plug-in-only SE         must fail calibration
=========================  =================  ===============================  ===========================

C-invalid draws from its own stream; every other cell of a law shares the law's draw.

DL-mtp P-smooth picks ``c1`` at the grid's lower edge in every fit (accepted at rev 7, design
review N4); the ``c1_edges`` rows report each cell's edge shares.

**Reading, declared before any run.** guide/studies.md "Red cells", verbatim:

    A red calibration row is a finite-sample red only when the 99% interval of its SE ratio
    contains 1, the upper end of its coverage interval is at or above 0.95 (over-coverage
    alone is no defect), and the diagnosis finds no defect. It then goes to `reporting` with
    an owner in the roadmap's Red-cell owners table. An unfixed defect never ends as an owner
    row. Declare this reading before the run.

    Any other red row is a defect suspect: an SE-ratio interval wholly above 1.07, one wholly
    below 1 (the anti-conservative side keeps the full band test), or a conservative interval
    whose coverage is below the floor.

The SE ratio this reading names is the control-variate ratio the calibration verdict reads
(plan rev 8, 5.1). No conservative reading is declared. A control that passes is a defect in
the study.

For the owner (design review S3): D-sieve's control-variate ratio reads about 0.97 at
n = 4,000 (pilot 0.966-0.983), so its 99% interval at R = 4,800 (about [0.959, 0.981]) does not
contain 1, and any red direct calibration row is a defect suspect by this rule, although rev 7
diagnosed the shortfall as second order. The diagnosis that closes such a red is the paired
analytic twin (A-both on the same draws, whose ratio sits at 1) and the shrinkage probe
(``proto/rev7/shrink.py``: the shortfall falls with n as the representer's finite-sample
shrinkage predicts).

**Comparator**: none exists for a direct minimum-distance
representer in a TMLE; the instruments of plan 4.3 replace it.
"""

from __future__ import annotations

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

SLUG: Final = "riesz-direct"
SEED: Final = 20261473
RESAMPLING_SEED: Final = 20261474

LADDER: Final[tuple[int, ...]] = (1_000, 2_000, 4_000)
CALIBRATION_N: Final = 4_000
LEVEL_THRESHOLD: Final = 0.20

#: The arm laws by key; DL-mtp is the dose law.
ARM_LAWS: Final[dict[str, laws.ArmLaw]] = {
    "dl_point": laws.DL_POINT,
    "dl_mar": laws.DL_MAR,
    "dl_na": laws.NA,
}
LAWS: Final[tuple[str, ...]] = ("dl_point", "dl_mar", "dl_mtp", "dl_na")

SIEVE: Final = tools.Arm("D-sieve", "flex", "direct")
ARMS: Final[dict[str, tools.Arm]] = {
    "D-sieve": SIEVE,
    "R-additive": tools.Arm("R-additive", "flex", "direct", dictionary="additive"),
    "C-fixed": tools.Arm("C-fixed", "flex", "direct", dictionary="main"),
    "D-appendix": tools.Arm("D-appendix", "flex", "direct", tuning="appendix"),
}
#: The arms each law's draw fits.
LAW_ARMS: Final[dict[str, tuple[str, ...]]] = {
    "dl_point": ("D-sieve", "C-fixed", "D-appendix"),
    "dl_mar": ("D-sieve",),
    "dl_mtp": ("D-sieve",),
    "dl_na": ("D-sieve", "R-additive"),
}
#: The gated estimand of each law (P-smooth on DL-mtp).
GATED: Final[dict[str, str]] = {
    "dl_point": "ate",
    "dl_mar": "ate",
    "dl_mtp": "smooth",
    "dl_na": "ate",
}

#: C-fixed's expected reading on kinked DL-point with the declared ``FLEX`` at its limit
#: (plan 5.3, ``kink.py`` part 3): the limit ATE bias in SD units and the SE ratio of the
#: reported SE when the omitted term is added, per rung. The design test recomputes both.
C_FIXED_EXPECTED: Final[dict[int, tuple[float, float]]] = {
    1_000: (-0.0008, 1.030),
    2_000: (0.0031, 1.033),
    4_000: (0.0018, 1.033),
}
#: R-additive's expected reading on DL-na (plan 5.3, ``flexvar3.py``): limit ATE bias
#: 0.0015-0.0017 SD and SE ratio 1.053 at every rung.
R_ADDITIVE_EXPECTED: Final[dict[str, tuple[float, float]]] = {
    "bias_sd": (0.0015, 0.0017),
    "se_ratio": (1.053, 1.053),
}

#: Replications of every property cell (design review S1, repeat review N-a): the study's
#: chance of no designed false red (the joint bias-and-rate family, 0.971, times the
#: calibration family on the control-variate leg, 0.984; averaged over 8 simulation seeds)
#: first reaches 0.95 here, at about 0.955; at 4,400 it reads 0.945.
PROPERTY_REPLICATES: Final = 4_800
PRIMARY_REPLICATES: Final = 1_200
PRIMARY_N: Final = CALIBRATION_N
SCENARIO: Final = f"dl_point_n{PRIMARY_N}"
SCENARIOS: Final[dict[str, tuple[str, ...]]] = {SCENARIO: ("ate",)}
FAILURE_BOUND: Final = 0.01
RED_CELL_OWNER: Final = "R1-riesz-direct-finite-sample"


def cell(law: str, arm: str, estimand: str, n: int, kind: str | None = None) -> str:
    """``<law>__<arm>_<estimand>_n<n>``, with a calibration kind suffix."""
    base = f"{law}__{arm}_{estimand}_n{n}"
    return base if kind is None else f"{base}__{kind}"


PROPERTY_CELLS: Final[dict[str, tuple[str, ...]]] = {
    "interval_calibration": (
        *(cell(law, "D-sieve", GATED[law], CALIBRATION_N, "declared") for law in LAWS),
        cell("dl_point", "C-invalid", "ate", CALIBRATION_N, "plugin_only_control"),
    ),
    # Bias at every rung, and the spread slope of the shared rate rows, on the three arm laws.
    "root_n_and_efficiency": tuple(
        cell(law, "D-sieve", "ate", n) for law in ("dl_point", "dl_mar", "dl_na") for n in LADDER
    ),
    "ladder_bias": tuple(cell("dl_mtp", "D-sieve", "smooth", n) for n in LADDER),
    "reported": (
        *(cell("dl_mtp", "D-sieve", "cap", n) for n in LADDER),
        *(cell("dl_point", arm, "ate", n) for arm in ("C-fixed", "D-appendix") for n in LADDER),
        *(cell("dl_na", "R-additive", "ate", n) for n in LADDER),
    ),
}
#: The representer-level gate's summary cells (computed from the harness columns).
LEVEL_CELLS: Final[tuple[str, ...]] = tuple(
    f"dl_na__{arm}_arm{a}_n{CALIBRATION_N}" for arm in ("D-sieve", "R-additive") for a in (1, 0)
)

ARM_TRUTHS: Final = {law: laws.arm_truths(value) for law, value in ARM_LAWS.items()}
DOSE_TRUTHS: Final = laws.dose_truths()


def truth(law: str, estimand: str) -> float:
    """The exact value of ``estimand`` on ``law``."""
    return DOSE_TRUTHS[estimand] if law == "dl_mtp" else ARM_TRUTHS[law][estimand]


def variance(law: str, estimand: str) -> float:
    """The efficient variance of ``estimand`` on ``law``."""
    return DOSE_TRUTHS[f"var_{estimand}"] if law == "dl_mtp" else ARM_TRUTHS[law][f"var_{estimand}"]


EFFICIENCY_BOUNDS: Final[dict[str, float]] = {"ate": float(variance("dl_point", "ate") ** 0.5)}

STUDY: Final = StudyRecord(
    name="Riesz TMLE direct representer beside a sieve outcome fit",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "riesz_direct",
    document="docs/technical-reference/method-evidence/riesz-direct.md",
    anchor="riesz-tmle-direct-representer-beside-a-sieve-outcome-fit",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-riesz-direct",
    reference=None,
    failure_bound={"cleverly-riesz-direct": FAILURE_BOUND},
    modules=(
        "tests/studies/riesz_direct.py",
        "tests/studies/riesz_direct_properties.py",
        "tests/studies/riesz_direct_pilot.py",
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
        "src/cleverly/interventions/policy.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.riesz_direct",
    properties_module="tests.studies.riesz_direct_properties",
    property_cells=PROPERTY_CELLS,
    efficiency_bounds=EFFICIENCY_BOUNDS,
    calibration_efficiency_ratio=False,
    bias_row_families=frozenset({"ladder_bias"}),
    publication_policy="gated",
)

CONFIGURATION: Final[dict[str, Any]] = {
    "laws": "DL-point, DL-mar, DL-mtp, DL-na (tests/studies/_riesz_laws.py)",
    "estimator": "RieszTMLE (method='riesz_tmle'), n_folds=10, random_state=<fit seed>",
    "outcome_learner": (
        "FLEX (tests/studies/_riesz_flex.py): tensor cubic B-splines of the ECDF-transformed "
        "continuous columns, k(m) = max(0, floor(m^(1/5)) - 3) interior knots on the outer "
        "training size m, crossed with the arm and the W3 cells, summed loss + (1e-3/2)||b||^2"
    ),
    "arms": {
        name: {"dictionary": arm.dictionary, "tuning": arm.tuning} for name, arm in ARMS.items()
    },
    "ladder": list(LADDER),
    "dose_q_bounds": list(laws.DOSE_Q_BOUNDS),
    "truths": {law: {GATED[law]: truth(law, GATED[law])} for law in LAWS},
}


def draw(law: str, n: int, seed: int) -> pd.DataFrame:
    """One sample of ``law``."""
    return laws.draw_dose(n, seed) if law == "dl_mtp" else ARM_LAWS[law].draw(n, seed)


def fit(law: str, arm: str, frame: pd.DataFrame, seed: int) -> Any:
    """Fit ``arm`` on a draw of ``law``."""
    if law == "dl_mtp":
        return tools.fit_dose(ARMS[arm], frame, seed)
    return tools.fit_arm(
        ARMS[arm], frame, seed, estimands=("ey1", "ey0", "ate"), mar=ARM_LAWS[law].mar
    )


def read(law: str, result: Any) -> tools.DirectReading:
    """The representer errors, ``c1`` and outcome-limit statistics of a direct fit."""
    m = tools.training_size(int(result.data.n))
    if law == "dl_mtp":
        return tools.read_dose(result, limits=tools.cached_dose_limits(m))
    return tools.read_arm(result, ARM_LAWS[law], limits=tools.cached_arm_limits(ARM_LAWS[law], m))


def phi(law: str, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """The exact efficient influence curve of each of ``law``'s estimands at a draw's rows."""
    if law == "dl_mtp":
        return tools.dose_phi(frame, DOSE_TRUTHS)
    return tools.arm_phi(ARM_LAWS[law], frame, ARM_TRUTHS[law])


def oracle(law: str, frame: pd.DataFrame) -> dict[str, float]:
    """``L = psi_0 + P_n phi_0`` of each of ``law``'s estimands at a draw."""
    return {e: truth(law, e) + float(np.mean(values)) for e, values in phi(law, frame).items()}


def estimate_of(law: str, result: Any, estimand: str) -> Any:
    """The fitted estimate of ``estimand``."""
    key = tools.POLICY_KEYS[estimand] if law == "dl_mtp" else estimand
    return result.estimates[key]


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample (DL-point) from an explicit seed, and its truth."""
    if scenario != SCENARIO:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    return draw("dl_point", n, seed), {"ate": truth("dl_point", "ate")}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    seed = stream_seed(record, "fit_seed", "primary", scenario, replicate)
    result = fit("dl_point", "D-sieve", frame, seed)
    estimate = result.estimates["ate"]
    reading = tools.inference_row(estimate, truth("dl_point", "ate"), False)
    low, high = estimate.plugin_interval
    return [
        {
            "implementation": record.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": n,
            "estimand": "ate",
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
    return draw("dl_point", size, replicate_seed(record, scenario, replicate))


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication (DL-point D-sieve at n = 4,000)."""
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
