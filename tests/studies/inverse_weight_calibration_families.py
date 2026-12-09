r"""Evidence for the inverse-weight calibration of the remaining families (X132 Part C).

The subject (``inverse-weight-calibration-families``, X132 plan C section 5.1, plans repository)
is the members of ``inverse_weight_calibration(result)`` on the families Part C adds, and the
confounding rows of a continuous-time survival fit's ``covariate_balance``:

- **mediation** (:mod:`cleverly.validation._weight_mediation`): A's treatment members, the
  mediated-treatment member ``h`` (weighted by ``h(a*)/g(a*)``), the mediated-intermediate
  members ``r`` (weighted by ``q``) and the ``h``-``g`` compatibility member on its chi-square
  sandwich reference (P0-C's decision), static and incremental;
- **continuous-time survival** (:mod:`cleverly.validation._weight_survival`): the propensity
  members and the cumulative member of the censoring steps, on the exact skip redraw;
- **continuous-time longitudinal** (:mod:`cleverly.validation._weight_cl`): the visit treatment
  members and each regime's cumulative member;
- **adaptive TMLE** (:mod:`cleverly.validation._weight_calibration`): the pooled propensity and
  the missingness member, the controls-only design and the ``cv`` form;
- **EP**: the members routed to the curve's nuisance fit;
- **bands**: the confounding rows of a continuous-time survival fit's balance (Part A's exact
  redraw); the joint and censoring rows are descriptive after P0-C and carry no band.

The study validates the readings, not any learner: the oracle groups declare a law's true
mechanisms, the learned groups fit a correctly specified learner, and the detection groups a
deliberately misspecified one.

**Fit groups** (:data:`GROUPS`). A cell reads one group; each group draws from its own named
stream (:data:`STREAMS`); P0-C drew from ``x132-p0c`` and the probes behind the declaration from
:data:`PROBE_STREAM`, which no declared group reads.

==========  ===========  =======================================  ================================
group       law          fit                                      cells
==========  ===========  =======================================  ================================
O-S         S (2,000)    static mediation, every mechanism the    S-S (family-wise, each member)
                         law's truth (``oracle-M``)
F-S         S            the registered GLMs (``P-ok-M``)         F-S, M-S (the swapped-arm seam)
D-S-h       S            ``h`` without ``M1``                     D-S-h (the ``h`` member)
D-S-r       S            ``r`` without ``M1, M2``                 D-S-r (the ``r`` members)
D-S-c       S            ``g`` without ``W1``                     D-S-c (compatibility), D-S-g
O-SI        S            incremental (odds x0.5, x2), oracle      S-SI
F-SI        S            incremental, the registered learners     F-SI
O-CS        ``ties``     the survival reading at the true         S-CS, M-CS-tie (event rows back
            (2,000)      propensity and censoring retention       in the risk set, rebuilt)
F-CS        ``ties``     cross-fitted Cox hazards, main-terms     F-CS
                         Cox censoring, GLM propensity
D-CS        ``ties``     the censoring model without ``A``        D-CS (cumulative)
B-CS        ``ties``     ``covariate_balance`` at the truth       B-CS (confounding rows)
B-F-CS      ``ties``     ``covariate_balance`` on F-CS's fit      B-F-CS
B-D-CS      ``ties``     the propensity without ``X3``            B-D-CS (confounding detection)
F-CL        CT-day       the study's default learners             F-CL
            (1,000)
D-CL-a      CT-day       the treatment model without ``L``        D-CL-a (visit members)
D-CL-c      CT-day       the censoring model without ``A``        D-CL-c (cumulative)
F-AT        a5 (2,000)   adaptive TMLE ``cv`` form, splines       F-AT
F-AT-pooled a5           the ``pooled`` form                      F-AT-pooled
F-AT-c      a4           controls only (``propensity[1]``         F-AT-c
                         omitted)
D-AT-g      a5           the treatment learner without ``W1``     D-AT-g (propensity)
D-AT-m      a5           the missingness learner without ``W1``   D-AT-m (missingness)
F-EP        L0 (2,000)   an EP curve, its routed nuisance fit     F-EP
==========  ===========  =======================================  ================================

The continuous-time longitudinal family has no oracle group: its engine takes no declared
mechanisms, and its references were decided on learned fits (P0-C's ``cl-ref``). Its size cell
is the correct cross-fitted fit's false alarm rate (F-CL), as Part A's F1.

**Gates** (plan 5.3, Part A's form): one-sided 99% Clopper-Pearson bounds through
``cleverly.utils.quantiles.beta_quantile``. A size cell is a ceiling at :data:`SIZE_CEILING` on
the rate of fits with any finding at the fit's own Bonferroni level, or of one member's
rejection at :data:`LEVEL`; a learned fit's false alarm cell a ceiling at :data:`RULE_CEILING`; a
detection cell a floor at :data:`DETECTION_FLOOR`. A reading the fit cannot make counts on the
unfavourable side of its gate.

**Sizing** (:data:`PILOT`): Part B's rule, each gated cell's pass probability averaged over the
Jeffreys posterior of its pilot count (a member exact on the oracle score over that posterior
conditioned on a rate at most 0.05), the product over every gated cell at least
:data:`FAMILY_PASS`, counts in multiples of :data:`SIZING_STEP`, gated groups at 1,000 or more.

**Probe.** ``python -m tests.studies.inverse_weight_calibration_families probe --group G --count
K --jobs J`` fits ``K`` keys of a group on :data:`PROBE_STREAM` and prints each column's rate:
the counts behind :data:`PILOT` that P0-C did not measure.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import sys
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Final
from unittest import mock

import numpy as np
import pandas as pd

from tests.studies import _inverse_weight_families_laws as laws
from tests.studies import inverse_weight_calibration_families_pilot as pilot

#: The family-wise error rate of a calibration family, and the level of one member's reading.
LEVEL: Final[float] = 0.05
SIZE_CEILING: Final[float] = 0.075
RULE_CEILING: Final[float] = 0.05
DETECTION_FLOOR: Final[float] = 0.80
SEED: Final[int] = 2026120901
PROBE_STREAM: Final[str] = "x132c-probe"

ORACLE: Final = "oracle"
FIT: Final = "fit"
BALANCE: Final = "balance"

MEDIATION: Final = "mediation"
INCREMENTAL: Final = "incremental"
SURVIVAL: Final = "survival"
LONGITUDINAL: Final = "longitudinal"
ATMLE: Final = "atmle"
EP: Final = "ep"


@dataclass(frozen=True)
class Group:
    """One group of fits that one or more cells read.

    Parameters
    ----------
    name : str
        The group id, which also labels its seeds.
    family : str
        The fitted family: :data:`MEDIATION`, :data:`INCREMENTAL`, :data:`SURVIVAL`,
        :data:`LONGITUDINAL`, :data:`ATMLE` or :data:`EP`.
    kind : str
        :data:`ORACLE`, :data:`FIT` (a learned fit's members) or :data:`BALANCE`.
    law : str
        The law it draws.
    replicates : int
        Its declared fits.
    learner : str
        ``"oracle"``, ``"ok"`` (correctly specified) or the misspecification's name.
    n : int
        The sample size.
    seams : bool
        Whether each fit also reads the seam controls.
    """

    name: str
    family: str
    kind: str
    law: str
    replicates: int
    learner: str = "ok"
    n: int = 2_000
    seams: bool = False

    @property
    def oracle(self) -> bool:
        return self.learner == "oracle"


GROUPS: Final[Mapping[str, Group]] = {
    group.name: group
    for group in (
        Group("O-S", MEDIATION, ORACLE, "S", 2_000, learner="oracle"),
        Group("F-S", MEDIATION, FIT, "S", 1_000, seams=True),
        Group("D-S-h", MEDIATION, FIT, "S", 1_000, learner="h-drop"),
        Group("D-S-r", MEDIATION, FIT, "S", 1_000, learner="r-drop"),
        Group("D-S-c", MEDIATION, FIT, "S", 1_000, learner="g-drop"),
        Group("O-SI", INCREMENTAL, ORACLE, "S", 2_000, learner="oracle"),
        Group("F-SI", INCREMENTAL, FIT, "S", 1_000),
        Group("O-CS", SURVIVAL, ORACLE, "ties", 2_000, learner="oracle", seams=True),
        Group("F-CS", SURVIVAL, FIT, "ties", 1_000),
        Group("D-CS", SURVIVAL, FIT, "ties", 1_000, learner="censoring-drop"),
        Group("B-CS", SURVIVAL, BALANCE, "ties", 2_000, learner="oracle"),
        Group("B-F-CS", SURVIVAL, BALANCE, "ties", 1_000),
        Group("B-D-CS", SURVIVAL, BALANCE, "ties", 1_000, learner="propensity-drop"),
        Group("F-CL", LONGITUDINAL, FIT, "ct_day", 1_000, n=1_000),
        Group("D-CL-a", LONGITUDINAL, FIT, "ct_day", 1_000, learner="treatment-drop", n=1_000),
        Group("D-CL-c", LONGITUDINAL, FIT, "ct_day", 1_000, learner="censoring-drop", n=1_000),
        Group("F-AT", ATMLE, FIT, "a5", 1_000),
        Group("F-AT-pooled", ATMLE, FIT, "a5", 1_000, learner="pooled-form"),
        Group("F-AT-c", ATMLE, FIT, "a4", 1_000),
        Group("D-AT-g", ATMLE, FIT, "a5", 1_000, learner="treatment-drop"),
        Group("D-AT-m", ATMLE, FIT, "a5", 1_000, learner="missingness-drop"),
        Group("F-EP", EP, FIT, "L0", 1_000),
    )
}


def slug(name: str) -> str:
    """A member's record-column stem: ``"mediated_intermediate[0, 1]"`` is
    ``"mediated_intermediate_0_1"``."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ---- seeds --------------------------------------------------------------------------------------


def sample_seed(stream: str, group: str, index: int) -> int:
    """The 64-bit draw seed of replicate ``index`` of ``group``."""
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(pilot._digest("sample", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def fit_seed(stream: str, group: str, index: int) -> int:
    """The fit's ``random_state`` (its folds and its redraws): a separate 32-bit stream."""
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(pilot._digest("fit", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


# ---- fits ---------------------------------------------------------------------------------------


def _mediation_fit(group: Group, frame: pd.DataFrame, seed: int) -> Any:
    from cleverly.estimators.mediation import MediationTMLE
    from tests.studies import _learner_assessment_families_laws as families
    from tests.studies import _mediation_incremental_law as incremental
    from tests.studies import _mediation_static_law as static

    law = static.LAWS["S"]
    if group.family == INCREMENTAL:
        options = incremental.learners(law, "truth")
        extra: dict[str, Any] = {
            "functional": "incremental",
            "interventions": incremental.interventions(),
        }
    else:
        options = static.learners(law, "truth")
        extra = {"functional": "interventional"}
    if group.oracle:
        for role in ("g", "q", "h", "r"):
            options[static.ROLE_KEYWORDS[role]] = static.Oracle("S", role)
    elif group.learner == "h-drop":
        options["mediated_treatment_learner"] = static.Glm(drop=(0,))
    elif group.learner == "r-drop":
        # ``r`` reads (A, M1, M2, W): M1 and M2 left out.
        options["mediated_intermediate_learner"] = static.Glm(drop=(1, 2))
    elif group.learner == "g-drop":
        options["treatment_learner"] = static.Glm(drop=(0,))
    static._PSEUDO_CACHE.clear()
    estimator = MediationTMLE(
        cross_fit=True,
        n_folds=static.N_FOLDS,
        g_bounds=families.mediation_bound(len(frame)),
        random_state=seed,
        **extra,
        **options,
    )
    return estimator.fit(static.mediation_data(law, frame))


def survival_estimator(group: Group, seed: int) -> Any:
    """The cross-fitted survival fit of a learned group on the families' survival laws."""
    from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard
    from tests.studies import continuous_survival_law as cs_law
    from tests.studies._learner_assessment_families_laws import glm_logistic
    from tests.studies.continuous_time_longitudinal_law import CoxWithout, OmitColumn

    censoring: Any = CoxHazard("main")
    treatment: Any = glm_logistic()
    if group.learner == "censoring-drop":
        censoring = CoxWithout("main", 0)  # the hazard design's column 0 is A
    elif group.learner == "propensity-drop":
        treatment = OmitColumn(glm_logistic(), 2)  # the baseline's X3
    return ContinuousSurvivalTMLE(
        list(laws.HORIZONS),
        causes=cs_law.CAUSES,
        cross_fit=True,
        n_folds=5,
        hazard_library=[CoxHazard("main")],
        censoring_library=[censoring],
        treatment_learner=treatment,
        random_state=seed,
    )


def _survival_fit(group: Group, drawn: dict[str, Any], seed: int) -> Any:
    if group.oracle:
        return laws.oracle_survival(drawn, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return survival_estimator(group, seed).fit(
            laws.frame(drawn),
            time="time",
            event="event",
            treatment="A",
            baseline=list(laws.BASELINE),
        )


def _longitudinal_fit(group: Group, frame: pd.DataFrame, seed: int) -> Any:
    from tests.studies import continuous_time_longitudinal as study
    from tests.studies import continuous_time_longitudinal_law as ct

    estimator = study.engine(tuple(ct.REGIMES))
    if group.learner == "treatment-drop":
        estimator.treatment_learner = ct.wrong_mechanism()["treatment_learner"]
    elif group.learner == "censoring-drop":
        estimator.censoring_library = (ct.CoxWithout("main", 0),)  # column 0 is A(s_k)
    estimator.random_state = int(seed)
    return study.fit_with(frame, estimator)


def _atmle_fit(group: Group, frame: pd.DataFrame, seed: int) -> Any:
    from tests.studies import _atmle_laws as al

    law = al.LAWS[group.law]
    learners = al.spline_learners(law)
    if group.learner == "treatment-drop":
        learners["treatment"] = al.SplineClassifier(n_w=law.d, products=False, use=(1, 2))
    elif group.learner == "missingness-drop":
        learners["missingness"] = al.InteractedLogistic(n_w=law.d, use=(1,))
    form = "pooled" if group.learner == "pooled-form" else "cv"
    return al.fit_trial(frame, law, form=form, seed=seed, learners=learners)


def _ep_fit(frame: pd.DataFrame, seed: int) -> Any:
    from sklearn.linear_model import LogisticRegression

    from cleverly import CausalStudy, ConditionalContrast, PointTreatment
    from cleverly.bases import Cosine, Modifiers, Sieve
    from cleverly.methods import EPMethod
    from tests.studies import _inverse_weight_laws as point

    study = CausalStudy(
        frame.loc[:, ["Y", "A", "W1", "W2"]],
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2")),
    )
    method = EPMethod(sieve=Sieve(Cosine(["W1"], size=3), size=2)).with_overrides(
        outcome_learner=point.KnownOutcome(),
        treatment_learner=LogisticRegression(C=np.inf, max_iter=2000),
        random_state=seed,
    )
    contrast = ConditionalContrast(Modifiers(["W1"], domains={"W1": (-2.0, 2.0)}, outside="clip"))
    return study.identify(contrast).estimate(method)


def draw(group: Group, index: int, stream: str) -> Any:
    """One data set of ``group``."""
    seed = sample_seed(stream, group.name, index)
    if group.family in (MEDIATION, INCREMENTAL):
        from tests.studies import _mediation_static_law as static

        return static.LAWS["S"].draw(group.n, seed % (2**32))
    if group.family == SURVIVAL:
        return laws.survival_draw(group.law, group.n, seed)
    if group.family == LONGITUDINAL:
        from tests.studies import continuous_time_longitudinal_law as ct

        return ct.SAMPLERS[group.law](group.n, seed % (2**32))
    if group.family == ATMLE:
        from tests.studies import _atmle_laws as al

        return al.draw(al.LAWS[group.law], group.n, seed % (2**32))
    from tests.studies import _inverse_weight_laws as point

    return point.draw(group.law, group.n, seed % (2**32), 0.0)


def fit(group: Group, drawn: Any, seed: int) -> Any:
    """The fit of one key."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if group.family in (MEDIATION, INCREMENTAL):
            return _mediation_fit(group, drawn, seed)
        if group.family == SURVIVAL:
            return _survival_fit(group, drawn, seed)
        if group.family == LONGITUDINAL:
            return _longitudinal_fit(group, drawn, seed)
        if group.family == ATMLE:
            return _atmle_fit(group, drawn, seed)
        return _ep_fit(drawn, seed)


# ---- readings -----------------------------------------------------------------------------------


def _flag(value: bool | None) -> float:
    return math.nan if value is None else float(bool(value))


def _finding(test: Any, alpha: float) -> bool | None:
    """A member's finding at ``alpha``; ``None`` when it was not tested."""
    p = float(test.p_value)
    if not test.tested or not math.isfinite(p):
        return None
    return p < alpha


def _any(tests: Sequence[Any], alpha: float) -> float:
    """1 if any of ``tests`` finds at ``alpha``; ``nan`` if none was tested and none found."""
    found = [_finding(t, alpha) for t in tests]
    if any(f is True for f in found):
        return 1.0
    return 0.0 if any(f is False for f in found) else math.nan


#: The member prefixes a learned fit's reading summarizes, by record column.
PREFIXES: Final[Mapping[str, tuple[str, ...]]] = {
    "treatment": ("treatment[", "propensity["),
    "mediated_treatment": ("mediated_treatment[",),
    "mediated_intermediate": ("mediated_intermediate[",),
    "compatibility": ("compatibility[",),
    "cumulative": ("cumulative[",),
    "missingness": ("missingness",),
}


def _reading(result: Any, group: Group, seed: int) -> Any:
    """The shipped reading of one fit; an oracle survival stand-in reads the survival members
    directly with no slope (its family is the four members, as P0-C's ``cs-ties``)."""
    if group.family == SURVIVAL and group.oracle:
        from cleverly.validation import _weight_survival as ws

        return ws.cs_weight_reading(result, slopes=0, seed=seed)
    from cleverly.validation import inverse_weight_calibration

    return inverse_weight_calibration(result, random_state=seed)


def read_members(result: Any, group: Group, seed: int) -> dict[str, float]:
    """The members of one fit at the fit's own family level: any finding, each prefix's finding,
    and (oracle groups) each member's rejection at :data:`LEVEL`."""
    reading = _reading(result, group, seed)
    tests = list(reading.tests)
    family = int(reading.family_size)
    alpha = LEVEL / max(family, 1)
    record: dict[str, float] = {"family": float(family), "any": _any(tests, alpha)}
    for column, prefixes in PREFIXES.items():
        chosen = [t for t in tests if t.name.startswith(prefixes)]
        record[column] = _any(chosen, alpha) if chosen else math.nan
    if group.oracle:
        for test in tests:
            record[f"p05__{slug(test.name)}"] = _flag(_finding(test, LEVEL))
    return record


@contextlib.contextmanager
def tie_mutation() -> Iterator[None]:
    """M-CS-tie: an event row's censoring steps run through its own time (label 1 there), the
    risk set the tie rule leaves it out of; the steps are rebuilt, the reference redraws them."""
    from cleverly.survival import _censoring_steps as cs

    def through(T: Any, D: Any, grid: Any, stop: float) -> Any:
        T = np.asarray(T, dtype=float)
        inside = int(np.searchsorted(grid, stop, side="left"))
        return np.minimum(np.searchsorted(grid, T, side="right") - 1, inside - 1)

    with mock.patch.object(cs, "_last_index", through):
        yield


@contextlib.contextmanager
def swapped(target: str) -> Iterator[None]:
    """M-S: the observed moment of ``target`` divides arm 1's indicator by ``1 - s`` (the other
    arm's score); the reference is the shipped one (Part B's M-swap)."""
    from cleverly.validation import _weight_calibration as iw

    real = iw._observed_moment

    def mutated(name: str, d: Any, s: Any, w: Any, code: Any) -> Any:
        if name != target:
            return real(name, d, s, w, code)
        count = int(np.max(code)) + 1
        return np.bincount(code, weights=w * (d / (1.0 - s) - 1.0), minlength=count)

    with mock.patch.object(iw, "_observed_moment", mutated):
        yield


#: The member M-S mutates.
SWAP_TARGET: Final[str] = "treatment[1]"


def read_seams(result: Any, group: Group, drawn: Any, seed: int) -> dict[str, float]:
    """The seam control of one fit, in the fit's own family: M-S's swapped member, or
    M-CS-tie's cumulative members on the rebuilt steps."""
    from cleverly.validation import inverse_weight_calibration

    if group.family == SURVIVAL:
        with tie_mutation():
            mutated = laws.oracle_survival(drawn, seed)
        reading = _reading(mutated, group, seed)
        alpha = LEVEL / max(int(reading.family_size), 1)
        cumulative = [t for t in reading.tests if t.name.startswith("cumulative[")]
        return {"seam": _any(cumulative, alpha)}
    with swapped(SWAP_TARGET):
        reading = inverse_weight_calibration(result, random_state=seed)
    alpha = LEVEL / max(int(reading.family_size), 1)
    tests = {t.name: t for t in reading.tests}
    return {"seam": _flag(_finding(tests[SWAP_TARGET], alpha))}


def read_balance(result: Any, group: Group, seed: int) -> dict[str, float]:
    """``covariate_balance`` on one fit: any banded finding, any confounding finding and the
    family (the joint and censoring rows ship descriptive and are not banded). The oracle
    stand-in reads the continuous-time balance directly, as P0-C's band groups."""
    from cleverly.sensitivity import balance_time as bt
    from cleverly.sensitivity import covariate_balance

    if group.oracle:
        table: Any = bt._continuous(result, 0.1, random_state=seed)
    else:
        table = covariate_balance(result, random_state=seed)
    banded = [row for row in table.rows if math.isfinite(row.smd_null_low)]
    confounding = [row for row in banded if row.diagnostic == "confounding"]
    return {
        "family": float(table.family_size),
        "any": float(any(row.finding for row in banded)) if banded else math.nan,
        "confounding": float(any(row.finding for row in confounding)) if confounding else math.nan,
    }


def key_record(group: Group, index: int, stream: str) -> dict[str, Any]:
    """The per-fit record of one key: draw, fit, read."""
    drawn = draw(group, index, stream)
    seed = fit_seed(stream, group.name, index)
    record: dict[str, Any] = {
        "group": group.name,
        "replicate": index,
        "stream": stream,
        "sample_seed": sample_seed(stream, group.name, index),
        "fit_seed": seed,
    }
    start = time.perf_counter()
    result = fit(group, drawn, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if group.kind == BALANCE:
            record.update(read_balance(result, group, seed))
        else:
            record.update(read_members(result, group, seed))
            if group.seams:
                record.update(read_seams(result, group, drawn, seed))
    record["seconds"] = time.perf_counter() - start
    return record


# ---- the probe ----------------------------------------------------------------------------------


def _probe_key(args: tuple[str, int]) -> dict[str, Any]:
    name, index = args
    return key_record(GROUPS[name], index, PROBE_STREAM)


def probe(group: str, count: int, jobs: int, first: int = 0) -> pd.DataFrame:
    """``count`` keys of ``group`` on :data:`PROBE_STREAM`."""
    keys = [(group, index) for index in range(first, first + count)]
    if jobs <= 1:
        return pd.DataFrame([_probe_key(k) for k in keys])
    with ProcessPoolExecutor(jobs) as pool:
        return pd.DataFrame(list(pool.map(_probe_key, keys, chunksize=1)))


def summarize_probe(records: pd.DataFrame) -> dict[str, Any]:
    """Each numeric column's readable count and hits."""
    out: dict[str, Any] = {"keys": len(records)}
    for column in records.columns:
        if column in ("group", "stream", "replicate", "sample_seed", "fit_seed"):
            continue
        values = pd.to_numeric(records[column], errors="coerce").to_numpy(dtype=float)
        readable = np.isfinite(values)
        if column in ("family", "seconds"):
            out[column] = {
                "median": float(np.median(values[readable])) if readable.any() else None,
                "max": float(np.max(values[readable])) if readable.any() else None,
            }
            continue
        out[column] = [int(np.sum(values[readable] == 1.0)), int(readable.sum())]
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inverse_weight_calibration_families")
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("probe")
    go.add_argument("--group", required=True, choices=sorted(GROUPS))
    go.add_argument("--count", type=int, required=True)
    go.add_argument("--first", type=int, default=0)
    go.add_argument("--jobs", type=int, default=1)
    go.add_argument("--output", default=None)
    arguments = parser.parse_args(argv)
    records = probe(arguments.group, arguments.count, arguments.jobs, arguments.first)
    if arguments.output:
        records.to_csv(arguments.output, index=False)
    json.dump(summarize_probe(records), sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
