r"""Draft evidence for ``riesz_tmle`` on point means and the ATE under both union-model halves.

R1 plan 5.2 (rev 6), freeze 1. **An undeclared draft**: the record below is not in the
register; R = 3,200, re-sized from the committed pilots of
:mod:`tests.studies.riesz_point_pilot` (:data:`PROPERTY_REPLICATES`), fixed before the
declaration commit. No draw of the declared seeds has been seen.

**Law NA** (:mod:`tests.studies._riesz_laws`): the treated-arm representer ``1 / g`` is not
additive, so the rev-1 additive dictionary misses it by 0.264 at every knot count while the
default cosine tensor misses it by 0.051 at ``J = 4``. Estimands ``ey1``, ``ey0``, ``ate``,
``rr`` and ``or``. Ladder n = 500, 1,000, 2,000 and 4,000.

**Arms** (:data:`ARMS`). The arms of one rung share each draw, and D-both and D-Qwrong learn the
same representer (it reads no outcome regression, and the fits are deterministic given the draw
and the fit seed). Each arm fits it again, which costs CPU only (design review N3):

==============  ==========  =============================================  =====================
arm             outcome     representer                                    gate
==============  ==========  =============================================  =====================
A-both          correct     analytic, correct GLM ``g``                    calibration (n = 2,000; ``ate``, ``rr``); bias, n >= 1,000
A-Qwrong        main terms  analytic, correct ``g``                        bias and coverage floor, n >= 1,000
A-gwrong        correct     analytic, main-terms ``g``                     bias, n >= 1,000
D-both          correct     direct, default                                calibration (n = 2,000; ``ate``, ``rr``); bias, n >= 1,000
D-Qwrong        main terms  direct, default                                paired separation below C-additive
D-alphawrong    correct     direct, fixed main-terms dictionary            bias, n >= 1,000
C-additive      main terms  direct, rev-1 additive dictionary (fixed)      detection check
C-bothwrong-A   main terms  analytic, main-terms ``g``                     must fail bias at n = 4,000
C-bothwrong-D   main terms  direct, fixed main-terms dictionary            must fail bias at n = 4,000
C-invalid       correct     analytic (A-both) with the plug-in-only SE     must fail calibration
==============  ==========  =============================================  =====================

The union-half-2 cells (A-gwrong, D-alphawrong) pass on the correct parametric ``Q`` alone: a
broken representer or targeting would also pass them, so they show only that a wrong
representer does not damage a correct ``Q`` (design review N1). The controls draw from their
own named streams. The fixed-dictionary arms withhold the
interval; their rows read the would-be interval of the stored curve.

**Paired separation** (plan 5.2). At n = 1,000, 2,000 and 4,000, for ``ey1``, ``ey0`` and
``ate``: D-Qwrong's 99% upper bound of ``|raw bias|`` must fall below
``tau_e = 0.5 min(LB_e, L_e)``, where ``LB_e`` is C-additive's 99% lower bound of ``|raw
bias|`` on the same draws and ``L_e`` its exact limit (:data:`ADDITIVE_LIMITS`); C-additive's
lower bound must exceed ``L_e / 2`` (the detection check).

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

**Comparator.** RieszCML 892c9b0 on A-both at n = 2,000, the primary scenario, pending until
the local R run (``pending_reference``). Kind "matching implementation" for point estimates;
the SE is excluded.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Final

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import _riesz_laws as laws
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SLUG: Final = "riesz-point"
SEED: Final = 20261471
RESAMPLING_SEED: Final = 20261472

LAW: Final = laws.NA
ESTIMANDS: Final[tuple[str, ...]] = ("ey1", "ey0", "ate", "rr", "or")
#: The estimands of the paired separation, the detection check and the controls.
SEPARATION_ESTIMANDS: Final[tuple[str, ...]] = ("ey1", "ey0", "ate")
LADDER: Final[tuple[int, ...]] = (500, 1_000, 2_000, 4_000)
GATED_RUNGS: Final[tuple[int, ...]] = (1_000, 2_000, 4_000)
CALIBRATION_N: Final = 2_000
CONTROL_N: Final = 4_000
CALIBRATION_ESTIMANDS: Final[tuple[str, ...]] = ("ate", "rr")

ARMS: Final[dict[str, tools.Arm]] = {
    arm.name: arm
    for arm in (
        tools.Arm("A-both", "na_correct", "analytic", "na_correct"),
        tools.Arm("A-Qwrong", "main", "analytic", "na_correct"),
        tools.Arm("A-gwrong", "na_correct", "analytic", "main"),
        tools.Arm("D-both", "na_correct", "direct"),
        tools.Arm("D-Qwrong", "main", "direct"),
        tools.Arm("D-alphawrong", "na_correct", "direct", dictionary="main"),
        tools.Arm("C-additive", "main", "direct", dictionary="additive"),
        tools.Arm("C-bothwrong-A", "main", "analytic", "main"),
        tools.Arm("C-bothwrong-D", "main", "direct", dictionary="main"),
    )
}
#: The arms each ladder draw fits, by rung: C-additive from n = 1,000.
LADDER_ARMS: Final[tuple[str, ...]] = (
    "A-both",
    "A-Qwrong",
    "A-gwrong",
    "D-both",
    "D-Qwrong",
    "D-alphawrong",
)
CONTROL_ARMS: Final[tuple[str, ...]] = ("C-bothwrong-A", "C-bothwrong-D")


def ladder_arms(n: int) -> tuple[str, ...]:
    """The arms a ladder draw at ``n`` fits."""
    return LADDER_ARMS + (("C-additive",) if n in GATED_RUNGS else ())


#: C-additive's exact limit raw bias ``|L_e|`` (plan 5.2), recomputed by the design test.
ADDITIVE_LIMITS: Final[dict[str, float]] = {"ey1": 0.0106, "ey0": 0.0285, "ate": 0.0391}
#: The controls' exact limit standardized bias at n = 4,000 (plan 5.2), recomputed by the
#: design test, which requires at least :data:`CONTROL_POWER_FLOOR` on each.
CONTROL_BIAS: Final[dict[str, dict[str, float]]] = {
    "C-bothwrong-A": {"ate": 2.37, "ey1": 0.94, "ey0": 2.31},
    "C-bothwrong-D": {"ate": 2.33, "ey1": 0.92, "ey0": 2.26},
}
CONTROL_POWER_FLOOR: Final = 0.6
#: C-invalid's plug-in-only SE over the efficient SD of the ATE (plan 5.2).
PLUGIN_ONLY_RATIO: Final = 0.059

#: Replications of every property cell (plan rev 8, 5.2; re-sized from the extended pilot).
#: Rev 8 declared 12,000 from the first 1,200 draws at n = 1,000, where the paired gate's
#: (``ey1``, n = 1,000) cell bound (D-Qwrong +0.0037). The 2,400-draw pilot reads +0.0028
#: (the extension's own 1,200 draws +0.0020), and the paired gate then reaches 0.95 at
#: R = 2,000 (0.995 at 3,200); the calibration family (control-variate leg) reaches it at 2,000
#: too. R is held at 3,200, the size every other R1 cell's margins were argued at (5.1: the
#: bias interval's half-width 0.046 SD), because the union-bias arms without a pilot (A-gwrong,
#: D-alphawrong) are sized by that argument, not by a pilot. ``test_riesz_point_design``
#: recomputes the sized R and requires it to be at most this.
PROPERTY_REPLICATES: Final = 3_200
#: The ceiling the budget and contingency allow (plan rev 8, 5.2, M3): past it the declaration
#: waits for a diagnosis of the n = 1,000 ``ey1`` remainder.
REPLICATE_CEILING: Final = 15_200
#: The primary: A-both at n = 2,000, the comparator's scenario. The study's floor of 1,000 as
#: a multiple of 400.
PRIMARY_REPLICATES: Final = 1_200
PRIMARY_N: Final = CALIBRATION_N
SCENARIO: Final = f"na_n{PRIMARY_N}"
SCENARIOS: Final[dict[str, tuple[str, ...]]] = {SCENARIO: ESTIMANDS}

FAILURE_BOUND: Final = 0.01
RED_CELL_OWNER: Final = "R1-riesz-point-finite-sample"


def cell(arm: str, estimand: str, n: int, kind: str | None = None) -> str:
    """A property cell's name: ``<arm>_<estimand>_n<n>``, with a calibration kind suffix."""
    base = f"{arm}_{estimand}_n{n}"
    return base if kind is None else f"{base}__{kind}"


PROPERTY_CELLS: Final[dict[str, tuple[str, ...]]] = {
    "interval_calibration": (
        *(
            cell(arm, e, CALIBRATION_N, "declared")
            for arm in ("A-both", "D-both")
            for e in CALIBRATION_ESTIMANDS
        ),
        cell("C-invalid", "ate", CALIBRATION_N, "plugin_only_control"),
    ),
    "union_bias": (
        *(
            cell(arm, e, n)
            for arm in ("A-both", "A-Qwrong", "A-gwrong", "D-both", "D-alphawrong")
            for e in ESTIMANDS
            for n in GATED_RUNGS
        ),
        *(cell(arm, e, CONTROL_N) for arm in CONTROL_ARMS for e in SEPARATION_ESTIMANDS),
    ),
    "coverage_floor": tuple(cell("A-Qwrong", e, n) for e in ESTIMANDS for n in GATED_RUNGS),
    "paired_separation": tuple(
        cell(arm, e, n)
        for arm in ("D-Qwrong", "C-additive")
        for e in SEPARATION_ESTIMANDS
        for n in GATED_RUNGS
    ),
    "reported": tuple(cell(arm, e, LADDER[0]) for arm in LADDER_ARMS for e in ESTIMANDS),
}

TRUTHS: Final = laws.arm_truths(LAW)
#: The efficient-influence-curve SD of each estimand on its inference scale at the record's n.
EFFICIENCY_BOUNDS: Final[dict[str, float]] = {
    e: float(TRUTHS[f"var_{e}"] ** 0.5) for e in ESTIMANDS
}

STUDY: Final = StudyRecord(
    name="Riesz TMLE point means under both union-model halves",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "riesz_point",
    document="docs/technical-reference/method-evidence/riesz-point.md",
    anchor="riesz-tmle-point-means-under-both-union-model-halves",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-riesz-point",
    reference=None,
    pending_reference="RieszCML 892c9b0",
    comparison="matching implementation",
    pending_reason=(
        "The RieszCML covariate-fluctuation comparator on A-both runs in the local R queue "
        "after every merge-gating Python item (R1 plan 5.6)."
    ),
    failure_bound={"cleverly-riesz-point": FAILURE_BOUND},
    modules=(
        "tests/studies/riesz_point.py",
        "tests/studies/riesz_point_properties.py",
        "tests/studies/riesz_point_pilot.py",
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
    runner_module="tests.studies.riesz_point",
    properties_module="tests.studies.riesz_point_properties",
    property_cells=PROPERTY_CELLS,
    efficiency_bounds=EFFICIENCY_BOUNDS,
    bias_row_families=frozenset({"union_bias"}),
    publication_policy="gated",
)

CONFIGURATION: Final[dict[str, Any]] = {
    "law": "NA (tests/studies/_riesz_laws.py), W1, W2 ~ U(-1, 1), W3 ~ Bern(0.5)",
    "estimator": "RieszTMLE (method='riesz_tmle'), n_folds=10, random_state=<fit seed>",
    "arms": {
        name: {
            "outcome": arm.outcome,
            "representer": arm.representer,
            "treatment": arm.treatment,
            "dictionary": arm.dictionary,
            "tuning": arm.tuning,
        }
        for name, arm in ARMS.items()
    },
    "glms": "unpenalized logistic regression by Newton on the named feature maps",
    "ladder": list(LADDER),
    "truths": {e: TRUTHS[e] for e in ESTIMANDS},
    "efficiency_bounds": dict(EFFICIENCY_BOUNDS),
    "fit_seed": "stream_seed(record, 'fit_seed', group, n, replicate)",
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, and every estimand's truth."""
    if scenario != SCENARIO:
        raise KeyError(f"{SLUG} has no scenario {scenario!r}")
    return LAW.draw(n, seed), {e: TRUTHS[e] for e in ESTIMANDS}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary(
    record: StudyRecord, key: tuple[str, int, int], frame: pd.DataFrame
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    seed = stream_seed(record, "fit_seed", "primary", scenario, replicate)
    result = tools.fit_arm(ARMS["A-both"], frame, seed)
    rows = []
    for estimand in ESTIMANDS:
        reading = tools.inference_row(
            result.estimates[estimand], TRUTHS[estimand], laws.ARM_ESTIMANDS[estimand] == "log"
        )
        estimate = result.estimates[estimand]
        std_error = reading["std_error"]
        low, high = estimate.plugin_interval
        rows.append(
            {
                "implementation": record.implementation,
                "scenario": scenario,
                "replicate": replicate,
                "n": n,
                "estimand": estimand,
                "truth": TRUTHS[estimand],
                "estimate": float(estimate.psi),
                "inference_estimate": reading["estimate"],
                "std_error": std_error,
                "ci_lower": float(low),
                "ci_upper": float(high),
                "inference_scale": laws.ARM_ESTIMANDS[estimand],
                "covered": reading["covered"],
                "initial_estimate": float("nan"),
            }
        )
    return rows


def _sample(record: StudyRecord, key: tuple[str, int, int]) -> pd.DataFrame:
    scenario, replicate, size = key
    return LAW.draw(size, replicate_seed(record, scenario, replicate))


def draw_and_fit(
    *, replicates: int, n: int, n_jobs: int = STUDY_JOBS, record: StudyRecord = STUDY
) -> replication.PhaseResult:
    """Draw and fit every primary replication of ``record`` (A-both at n = 2,000)."""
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
