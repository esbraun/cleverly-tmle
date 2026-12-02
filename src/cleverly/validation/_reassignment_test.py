"""The ``reassignment`` refutation of :func:`~cleverly.validation.refute` (X130 plan A3).

The test freezes a :class:`~cleverly.validation.ReassignmentLaw` on the fit, refits the
pipeline on ``R`` reassignment draws, and reads the bias, the standard-error ratio and the
coverage against the exact truth with the withheld variance ``U_n`` and the coverage jitter
``J_n`` of plan section 2.3. Its verdict is one-sided (plan 2.4): ``passed`` is ``False`` when
a reading that carries a verdict lies wholly outside its band, and ``None`` otherwise. It is
never ``True``.

Which readings carry a verdict is :data:`SHIPPED_VERDICTS`: the separating pilot of plan
section 6 passed every gate for both outcome types, S6 included, so bias, coverage and the
standard-error ratio carry one for a continuous and for a binary outcome. The pilot's law has
an exact truth, so the verdict rule stands on an exact reference (rung ``L2``); the measured
false-fail and detection rates belong to the later registered study (plan section 8).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from scipy import stats

from .._refusal import Refusal
from ..exceptions import CapabilityError
from ._readings import DEFAULT_BAND_REPLICATES, BandReading, EquivalenceBands, band_readings
from ._reassignment import (
    SCOPE_SENTENCE,
    FrozenReassignment,
    ReassignmentLaw,
    read_nuisance,
    reassignment_target,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ._refute_checkpoint import CheckpointSession
    from .refute import RefutationTest

__all__ = [
    "BLIND_NOTE",
    "FAIL_ONLY_SENTENCE",
    "REASSIGNMENT",
    "SHIPPED_VERDICTS",
    "ideal_false_fail_rate",
    "law_seed",
    "reassignment_parts",
    "reassignment_test",
]

REASSIGNMENT: Final = "reassignment"

#: The readings whose confident fail is a verdict, by outcome family: the pilot gates of plan
#: section 6 that passed (``results-combined``: both types, S6 included). A family missing
#: here, or a reading missing from its set, prints with no verdict, and a test with no
#: verdict-carrying reading is descriptive rather than fail-only.
SHIPPED_VERDICTS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "gaussian": frozenset({"bias", "se_ratio", "coverage"}),
        "binomial": frozenset({"bias", "se_ratio", "coverage"}),
    }
)

#: The fewest successful draws at which a reading carries a verdict, the pilot's ``R``. A
#: request below it prints its readings at ``L1``. A test may patch it to reach the verdict
#: path cheaply.
VERDICT_DRAWS: int = DEFAULT_BAND_REPLICATES

#: The bands the pilot calibrated. Other bands print their readings with no verdict, since a
#: narrower band would raise the false-fail rate the pilot measured.
PILOT_BANDS: Final = EquivalenceBands()

#: The note of the bias and coverage readings when the fit's own propensity learner is tied
#: with the chosen one (plan 2.4).
BLIND_NOTE: Final = (
    "the generated propensity is one your propensity model already fits (yours_tied), so the "
    "bias reading cannot see your outcome model; read the outcome-only line, and do not read "
    "the absence of a fail as reassurance."
)

#: What a fail-only test with no confident fail says, wherever it is rendered (plan 2.4).
FAIL_ONLY_SENTENCE: Final = (
    "No reading is confidently outside its band. This check never reports a pass."
)

#: The tag of the law's own seed beside the draws' child seeds.
_LAW_STREAM: Final = 1
#: The tag of the coverage jitter's normal draws.
_JITTER_STREAM: Final = 2

_LABELS: Final = {"bias": "standardized bias", "se_ratio": "se_ratio", "coverage": "coverage"}


def law_seed(root_seed: int, tag: int, stream: int = _LAW_STREAM) -> int:
    """The seed of the law's folds and learners, or of the jitter, from the call's seed.

    Parameters
    ----------
    root_seed : int
        The call's seed.
    tag : int
        The test's child-seed tag (``_CHILD_SEED_TAGS["reassignment"]``).
    stream : int
        ``1`` for the law, ``2`` for the coverage jitter.

    Returns
    -------
    int
        A seed below ``2**31 - 1``, apart from the draws' seeds.
    """
    sequence = np.random.SeedSequence([int(root_seed), int(tag), 1_000 + int(stream)])
    return int(sequence.generate_state(1)[0] % (2**31 - 1))


def reassignment_parts(n_replicates: int, law: Any, bands: Any) -> dict[str, Any]:
    """The parts of a ``reassignment`` request a checkpoint records.

    Parameters
    ----------
    n_replicates : int
        The draws.
    law : ReassignmentLaw or None
        The law; ``None`` is the default law.
    bands : EquivalenceBands
        The bands.

    Returns
    -------
    dict
        The parts.
    """
    return {
        "draws": n_replicates,
        "law": ReassignmentLaw() if law is None else law,
        "bands": bands,
    }


def ideal_false_fail_rate(
    carrying: frozenset[str] | set[str],
    draws: int,
    withheld_share: float,
    bands: EquivalenceBands,
    critical: float = 1.959963984540054,
) -> float:
    """The chance that an ideal pipeline shows a confident fail, from the bands alone (plan 2.4).

    The ideal pipeline has ``g_hat = e``, no bias and a calibrated standard error, so its
    remainder vanishes and ``J_n = U_n``. Its draws are ``psi_n + s eps_r`` with standard
    errors ``sqrt(s^2 + U_n)``: the bias reading's estimate is normal with variance ``s^2/R``
    against a half-width of ``1.96 sqrt(s^2/R + U_n)``; the log standard-error ratio is
    normal about zero with variance ``1/(2R)``; and each draw is covered with probability
    0.95. The readings are taken as independent.

    Parameters
    ----------
    carrying : set of str
        The readings that carry a verdict.
    draws : int
        ``R``.
    withheld_share : float
        ``U_n / s^2``.
    bands : EquivalenceBands
        The bands.
    critical : float
        The normal critical value.

    Returns
    -------
    float
        ``1 - prod(1 - p_k)`` over the verdict-carrying readings.
    """
    r = int(draws)
    u = max(0.0, float(withheld_share))
    rates: list[float] = []
    if "bias" in carrying:
        edge = (bands.bias + critical * np.sqrt(1.0 / r + u)) * np.sqrt(r)
        rates.append(float(2.0 * stats.norm.sf(edge)))
    if "se_ratio" in carrying:
        s_log = np.sqrt(1.0 / (2.0 * r))
        low, high = np.log(bands.se_ratio[0]), np.log(bands.se_ratio[1])
        rates.append(
            float(stats.norm.sf(high / s_log + critical) + stats.norm.cdf(low / s_log - critical))
        )
    if "coverage" in carrying:
        hits = np.arange(r + 1)
        cp_low = np.where(hits == 0, 0.0, stats.beta.ppf(0.025, hits, r - hits + 1))
        cp_high = np.where(hits == r, 1.0, stats.beta.ppf(0.975, hits + 1, r - hits))
        outside = (cp_high < bands.coverage[0]) | (cp_low > bands.coverage[1])
        rates.append(float(np.sum(stats.binom.pmf(hits, r, 0.95)[outside])))
    return float(1.0 - np.prod([1.0 - rate for rate in rates]))


def _place(reading: BandReading) -> str:
    if reading.inside:
        return "inside"
    low, high = reading.band
    return "outside" if reading.upper < low or reading.lower > high else "not shown inside"


def _fail_text(reading: BandReading) -> str:
    """What kind of confident fail a reading wholly outside its band is (plan 2.4)."""
    above = reading.lower > reading.band[1]
    if reading.name == "bias":
        side = "above" if above else "below"
        return f"the bias lies {side} its band"
    if reading.name == "se_ratio":
        return (
            "the standard error is long (the ratio lies above its band)"
            if above
            else "the standard error is short (the ratio lies below its band)"
        )
    return "the coverage is high" if above else "the coverage is low"


def _plug_in(frozen: FrozenReassignment, target: Any, q: np.ndarray) -> float:
    """The untargeted plug-in of ``target`` from one refit's initial outcome fits."""
    predicted = {frozen.arm_codes[0]: q[0], frozen.arm_codes[1]: q[1]}
    weights = frozen._weights(target)
    value = float(target.truth(predicted, weights))
    return float(np.log(value)) if target.ratio else value


def reassignment_test(
    result: Any,
    *,
    estimand: str,
    original: float,
    law: ReassignmentLaw | None,
    bands: EquivalenceBands,
    n_replicates: int,
    root_seed: int,
    session: CheckpointSession | None = None,
) -> RefutationTest:
    """Run the ``reassignment`` refutation on ``result``.

    Parameters
    ----------
    result : TMLEResult
        The fit, already admitted by
        :func:`~cleverly.validation._reassignment.reassignment_refusal`.
    estimand : str
        The alias read off each refit.
    original : float
        The fit's estimate.
    law : ReassignmentLaw or None
        The law; ``None`` is ``ReassignmentLaw()``.
    bands : EquivalenceBands
        The bands.
    n_replicates : int
        The draws ``R``.
    root_seed : int
        The call's seed.
    session : CheckpointSession or None
        The call's checkpoint.

    Returns
    -------
    RefutationTest
        One fail-only test: ``passed`` is ``False`` or ``None``.
    """
    from .._inference_status import supplies_inference
    from .refute import (
        _CHILD_SEED_TAGS,
        _MINIMUM_BAND_DRAWS,
        RefutationTest,
        _generated_child_seeds,
        _run_empirical_refits,
    )
    from .simulation import ReplicationFailure

    chosen = ReassignmentLaw() if law is None else law
    data = result.data
    tag = _CHILD_SEED_TAGS[REASSIGNMENT]
    if session is not None:
        session.test(REASSIGNMENT, reassignment_parts(n_replicates, chosen, bands))
    target = reassignment_target(result, estimand)
    if isinstance(target, Refusal):  # pragma: no cover - reassignment_refusal admitted it
        raise CapabilityError.from_refusal(target)
    frozen = chosen.fit(result, seed=law_seed(root_seed, tag))
    codes = tuple(float(code) for code in frozen.arm_codes)
    seeds = _generated_child_seeds(root_seed, REASSIGNMENT, n_replicates)

    def replacement(_replicate: int, seed: int) -> Any:
        return frozen.draw(seed)

    def collect(refitted: Any) -> np.ndarray:
        return read_nuisance(refitted, codes, frozen.g_bounds)

    records, failures = _run_empirical_refits(
        result,
        estimand=estimand,
        draws=tuple(enumerate(seeds)),
        replacement=replacement,
        expected_family=str(data.family),
        session=session,
        test=REASSIGNMENT,
        collect=collect,
    )
    ratio = bool(target.ratio)
    if ratio:
        # A ratio reads on the log scale, where its standard error is reported. A refit with
        # a nonpositive ratio has no log and joins the retained failures.
        failures = failures + tuple(
            ReplicationFailure(
                replicate=item.replicate,
                seed=item.seed,
                error_type="ValueError",
                message="refitted ratio is not positive, so it has no log-scale reading",
            )
            for item in records
            if not item.estimate > 0.0
        )
        records = tuple(item for item in records if item.estimate > 0.0)

    # The nuisance fits are averaged here and dropped from the records, which the report keeps.
    nuisance = [item.nuisance for item in records]
    records = tuple(replace(item, nuisance=None) for item in records)
    values = tuple(float(item.estimate) for item in records)
    errors = tuple(float(item.std_error) for item in records)
    scaled = np.log(values) if ratio else np.asarray(values, dtype=float)
    declared = frozen.truth(target)
    family = str(data.family)
    status = result[estimand].inference
    interval = supplies_inference(status)
    selection = frozen.selection

    extras: list[tuple[str, float]] = []
    sentences: list[str] = []
    readings: tuple[BandReading, ...] = ()
    passed: bool | None = None
    fail_only = False
    rung = "L0"
    withheld = ""
    detail_parts: list[str] = []
    usable = len(values) >= _MINIMUM_BAND_DRAWS and float(np.std(scaled, ddof=1)) > 0.0
    if not usable:
        detail_parts.append(
            f"only {len(values)} usable draw(s), or draws that do not vary; the equivalence "
            "intervals are undefined"
        )
        sentences.append(
            f"{len(values):,} usable draws, or draws that do not vary, leave the readings "
            "undefined."
        )
    else:
        stacked = np.stack([np.asarray(item, dtype=float) for item in nuisance])
        g_bar = stacked[:, 0, :].mean(axis=0)
        q_bar = stacked[:, 1:, :].mean(axis=0).T
        terms = frozen.remainder(target, q_bar, g_bar)
        sd = float(np.std(scaled, ddof=1))
        u = terms.withheld_variance
        shown = band_readings(
            scaled.tolist(),
            list(errors),
            terms.truth,
            bands,
            withheld_variance=u,
            jitter_variance=terms.jitter_variance,
            jitter_seed=law_seed(root_seed, tag, _JITTER_STREAM),
        )
        shipped = SHIPPED_VERDICTS.get(family, frozenset())
        needed = max(int(bands.minimum_draws), int(VERDICT_DRAWS))
        calibrated = len(values) >= needed
        pilot_bands = (bands.bias, bands.se_ratio, bands.coverage) == (
            PILOT_BANDS.bias,
            PILOT_BANDS.se_ratio,
            PILOT_BANDS.coverage,
        )
        marked: list[BandReading] = []
        for reading in shown:
            why = ""
            if reading.name not in shipped:
                why = "the pilot for this outcome type did not ship this reading's verdict" + (
                    "; the X129 full-refit bootstrap reads the standard error"
                    if reading.name == "se_ratio"
                    else ""
                )
            elif reading.name != "bias" and not interval:
                why = f"the fit reports no interval ({status})"
            elif failures:
                why = f"{len(failures):,} refits failed, and a verdict needs every draw"
            elif not pilot_bands:
                why = "the bands differ from the ones the pilot calibrated"
            elif not calibrated:
                why = f"{len(values):,} draws are below the calibrated minimum of {needed:,}"
            note = why
            if not why and selection.yours_tied and reading.name in ("bias", "coverage"):
                note = BLIND_NOTE
            marked.append(replace(reading, carries_verdict=not why, note=note))
        readings = tuple(marked)
        carrying = frozenset(item.name for item in readings if item.carries_verdict)
        fails = [item for item in readings if item.carries_verdict and _place(item) == "outside"]
        if carrying:
            fail_only = True
            rung = "L2"
            passed = False if fails else None
            for item in fails:
                sentences.append(
                    f"{_fail_text(item)[0].upper()}{_fail_text(item)[1:]}: a confident fail."
                )
            if not fails:
                sentences.append(FAIL_ONLY_SENTENCE)
            rate = ideal_false_fail_rate(carrying, len(values), u / sd**2, bands)
            extras.append(("ideal false-fail rate", rate))
            sentences.append(
                f"A pipeline whose propensity model recovers the generated one, with no bias "
                f"and a calibrated standard error, shows a confident fail here with "
                f"probability about {rate:.2g}, from the bands alone."
            )
        else:
            reasons = sorted({item.note for item in readings if item.note})
            if failures:
                withheld = f"{len(failures):,} of its refits failed"
            elif not calibrated and family in SHIPPED_VERDICTS:
                rung = "L1"
                withheld = (
                    f"its {len(values):,} repeats are fewer than the {needed:,} its pilot used"
                )
            sentences.append(
                "No reading carries a verdict here ("
                + "; ".join(reasons)
                + "), so the readings are descriptions."
            )
        if selection.yours_tied:
            sentences.append(BLIND_NOTE[0].upper() + BLIND_NOTE[1:])
        detail_parts.append(
            "; ".join(
                f"{_LABELS[item.name]} {item.estimate:.4g} [{item.lower:.4g}, "
                f"{item.upper:.4g}] {_place(item)} [{item.band[0]:g}, {item.band[1]:g}]"
                + ("" if item.carries_verdict else " (no verdict)")
                for item in readings
            )
            + (" on the log scale" if ratio else "")
        )
        # The descriptive lines (plan 2.4): outcome-only bias, propensity recovery, the
        # withheld variance and its split.
        plug = np.array([_plug_in(frozen, target, item[1:]) for item in stacked], dtype=float)
        shift = float(plug.mean() - terms.truth)
        spread = float(plug.std(ddof=1)) if plug.size > 1 else 0.0
        half = 1.959963984540054 * float(np.sqrt(spread**2 / plug.size + u))
        extras.extend(
            [
                ("outcome-only bias (SD)", shift / sd),
                ("outcome-only bias, lower (SD)", (shift - half) / sd),
                ("outcome-only bias, upper (SD)", (shift + half) / sd),
            ]
        )
        gaps = stacked[:, 0, :] - frozen.propensity[None, :]
        mse = np.mean(gaps**2, axis=1)
        extras.append(("propensity RMSE", float(np.mean(np.sqrt(mse)))))
        spread_e = float(np.var(frozen.propensity))
        if spread_e > 0.0:
            extras.append(("propensity recovered share", float(1.0 - np.mean(mse) / spread_e)))
        extras.extend(
            [
                ("withheld variance / draw variance", u / sd**2),
                ("effect part of it", terms.effect_spread / sd**2),
                ("remainder part of it", terms.remainder_spread / sd**2),
            ]
        )
        sentences.append(
            f"The withheld variance is {u / sd**2:.3g} of the draws' variance; it is "
            "conservative, so the bias interval is wide rather than narrow."
        )
    # The selection table and the reference effect.
    for name, loss, paired in zip(
        selection.names, selection.log_loss, selection.paired_se, strict=True
    ):
        extras.append((f"log loss, {name}", float(loss)))
        if name != selection.chosen:
            extras.append((f"paired SE, {name}", float(paired)))
    extras.append(("yours tied", 1.0 if selection.yours_tied else 0.0))
    extras.append(("propensity at the clip, share", float(selection.clipped_share)))
    if isinstance(frozen.reference_effect, tuple):
        p0, p1 = frozen.reference_effect
        extras.extend([("reference mean, arm 0", float(p0)), ("reference mean, arm 1", float(p1))])
    else:
        extras.append(("reference effect", float(frozen.reference_effect)))
    extras.append(("failed refits", float(len(failures))))
    law_sentence = (
        f"Generated law: your {data.n:,} rows with a treatment drawn from the {selection.chosen} "
        f"propensity model and {'a null' if frozen.null else 'the reference'} effect "
        f"({frozen.reference_note}); {len(values):,} draws, truth {declared:.5g}."
    )
    sentences.append(law_sentence)
    sentences.append(SCOPE_SENTENCE)
    if failures:
        detail_parts.append(f"{len(failures):,} refit(s) failed")
    evidence = (
        "a confident fail or nothing, never a pass, read against the exact truth of the "
        "reassignment law"
        if fail_only
        else ""
    )
    return RefutationTest(
        name=REASSIGNMENT,
        estimand=estimand,
        original=original,
        values=values,
        expectation=f"readings inside their bands around {declared:.5g}",
        passed=passed,
        detail="; ".join(detail_parts),
        standard_errors=errors,
        declaration=chosen,
        records=records,
        failures=failures,
        family=family,
        declared_effect=float(declared),
        requested_draws=n_replicates,
        rung=rung,  # type: ignore[arg-type]
        scope_sentence=" ".join(dict.fromkeys(sentences)),
        readings=readings,
        extras=tuple(extras),
        conditions=(SCOPE_SENTENCE,),
        evidence=evidence,
        withheld=withheld,
        fail_only=fail_only,
    )
