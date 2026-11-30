"""The ``learned_plasmode`` refutation: the fit's pipeline on draws of a learned law (X130).

For each generator of a :class:`~cleverly.validation.LearnedLaw` the test freezes the law on the
fit, refits the stored pipeline on ``R`` draws of the fit's ``n``, computes the law's truth to
the precision the draws need (``V_T <= kappa s^2 / R``), and reads the three equivalence bands of
the generated tests: bias, standard-error ratio and coverage. The test passes when every
remaining reading of every generator passes. Beside the verdict it prints the probability that
an ideal pipeline passes the same readings, the realism tests of each generator and of a weak
baseline generator, and the per-arm ratio of generated to real ``Var(Y | A)``.

The readings never certify a learner: they describe the user's pipeline on laws built from the
data, which are not the law that produced it (X130 plan 2.1, "What it cannot show").
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from .._refusal import Refusal, RefusalReason
from ..exceptions import CapabilityError
from ._learned_law import (
    IDEAL_RATE_DRAWS,
    TRUTH_KAPPA,
    FrozenLearnedLaw,
    Generator,
    LawTruth,
    LearnedLaw,
    RealismTest,
    ideal_pass_rate,
    learned_law_refusal,
    row_order_refusal,
    smoothed_target_refusal,
)
from ._readings import BandReading, band_readings

if TYPE_CHECKING:
    from ._interpretation import FitConfiguration
    from ._refute_checkpoint import CheckpointSession
    from .refute import RefutationTest

__all__ = [
    "LEARNED_PLASMODE",
    "learned_plasmode_refusal",
    "learned_plasmode_test",
]

#: The test's name.
LEARNED_PLASMODE: Final = "learned_plasmode"

#: The seed tag of the test's draws, beside the tags of :data:`refute._CHILD_SEED_TAGS`.
_SEED_TAG: Final = 6

#: At the truth's ceiling, the coverage reading keeps its verdict while ``V_T <= this s^2``.
_COVERAGE_CEILING_SHARE: Final = 0.01

#: The scope sentence: what the readings cannot show.
SCOPE_SENTENCE: Final = (
    "The readings describe your pipeline on laws learned from your data, not on the law that "
    "produced it. The truth is the generated law's truth, not the real effect, and no "
    "unmeasured confounding is generated. A reading whose interval lies wholly outside its "
    "band is strong evidence of a problem on a law like your data; a reading not shown "
    "inside its band is common even for a valid pipeline. A misspecified pipeline can read "
    "much less biased here than on the real law, and a standard error that is too small can "
    "read less short, so neither a pass nor the size of a reading bounds the pipeline's error."
)

#: What the two-sample tests cannot see.
REALISM_SENTENCE: Final = (
    "A classifier two-sample test on n rows detects gross departures, such as a wrong noise "
    "law, wrong support or heavy smoothing. A departure in E[Y | A, W] large enough to move "
    "the estimate by a fraction of its standard error is far below what it can detect. The "
    "two-sample tests never change the verdict."
)


def learned_plasmode_refusal(
    result: Any, estimand: str, law: LearnedLaw | None, draws: int, bands: Any
) -> Refusal | None:
    """The record that refuses a ``learned_plasmode`` request, or ``None`` when it runs.

    Parameters
    ----------
    result : TMLEResult
        The fit.
    estimand : str
        The alias the test reads.
    law : LearnedLaw or None
        The requested law; ``None`` is the default law.
    draws : int
        The draws per generator.
    bands : EquivalenceBands
        The requested bands.

    Returns
    -------
    Refusal or None
        The record.
    """
    from ._readings import EquivalenceBands
    from .refute import _MINIMUM_BAND_DRAWS, _validate_generated_eligibility

    chosen = LearnedLaw() if law is None else law
    if not isinstance(chosen, LearnedLaw):
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"learned_law must be a LearnedLaw; got {type(chosen).__name__}",
        )
    error = learned_law_refusal(result, chosen)
    if error is not None:
        return error.refusal
    if type(bands) is not EquivalenceBands:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            "generated-outcome refutations require the exact registered EquivalenceBands "
            "declaration",
        )
    if draws < _MINIMUM_BAND_DRAWS:
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"learned_plasmode was asked for {draws} draw(s) per generator; its equivalence "
            f"intervals need at least {_MINIMUM_BAND_DRAWS}. Raise n_replicates to at least "
            f"{_MINIMUM_BAND_DRAWS} ({bands.minimum_draws} is the calibrated minimum)",
        )
    smoothed = callable(chosen.covariates) or chosen.covariates != "empirical"
    try:
        moved = row_order_refusal(result, estimand)
    except CapabilityError as caught:
        return caught.refusal
    if moved is not None:
        return moved.refusal
    try:
        target = _validate_generated_eligibility(
            result, estimand, None, LEARNED_PLASMODE, build=smoothed
        )
    except CapabilityError as caught:
        return caught.refusal
    if smoothed:
        refused = smoothed_target_refusal(target, estimand)
        if refused is not None:
            return refused.refusal
    return None


def _seeds(root_seed: int, generator: int, count: int) -> tuple[int, tuple[int, ...]]:
    """The law's fit seed and the draws' seeds of one generator."""
    sequence = np.random.SeedSequence([root_seed, _SEED_TAG, generator])
    law_seed, *children = sequence.spawn(count + 1)
    return (
        int(law_seed.generate_state(1)[0] % (2**31 - 1)),
        tuple(int(child.generate_state(1)[0]) for child in children),
    )


def learned_parts(n_replicates: int, law: LearnedLaw | None, bands: Any) -> dict[str, Any]:
    """The parts of a ``learned_plasmode`` request a checkpoint records.

    Parameters
    ----------
    n_replicates : int
        Draws per generator.
    law : LearnedLaw or None
        The law; ``None`` is the default law.
    bands : EquivalenceBands
        The bands.

    Returns
    -------
    dict
        The parts.
    """
    return {"draws": n_replicates, "law": LearnedLaw() if law is None else law, "bands": bands}


def learned_draws(
    root_seed: int, law: LearnedLaw | None, n_replicates: int
) -> tuple[tuple[int, int], ...]:
    """Every ``(replicate, seed)`` of a ``learned_plasmode`` request, generator by generator.

    Parameters
    ----------
    root_seed : int
        The call's seed.
    law : LearnedLaw or None
        The law; ``None`` is the default law.
    n_replicates : int
        Draws per generator.

    Returns
    -------
    tuple of tuple of int
        Generator ``g``'s draws hold replicates ``g R`` to ``g R + R - 1``.
    """
    chosen = LearnedLaw() if law is None else law
    return tuple(
        (index * n_replicates + r, seed)
        for index in range(len(chosen.generators))
        for r, seed in enumerate(_seeds(root_seed, index, n_replicates)[1])
    )


def _realism_line(tests: tuple[RealismTest, ...]) -> str:
    return ", ".join(
        f"{test.on} accuracy {test.accuracy:.3f} (p {test.p_value:.3g})" for test in tests
    )


def learned_plasmode_test(
    result: Any,
    *,
    estimand: str,
    original: float,
    law: LearnedLaw | None,
    bands: Any,
    n_replicates: int,
    root_seed: int,
    fit: FitConfiguration | None,
    session: CheckpointSession | None = None,
) -> RefutationTest:
    """Run the learned plasmode on ``result``.

    Parameters
    ----------
    result : TMLEResult
        The fit, already admitted by :func:`learned_plasmode_refusal`.
    estimand : str
        The alias read off each refit.
    original : float
        The fit's estimate.
    law : LearnedLaw or None
        The law; ``None`` is the default law.
    bands : EquivalenceBands
        The bands.
    n_replicates : int
        Draws per generator.
    root_seed : int
        The call's seed.
    fit : FitConfiguration or None
        The fit's configuration, which the verdict rows read.
    session : CheckpointSession or None
        The call's checkpoint.

    Returns
    -------
    RefutationTest
        One test whose readings carry their generator's name as ``label``.
    """
    from .._inference_status import supplies_inference
    from .refute import (
        _READING_LABELS,
        RefutationTest,
        _band_place,
        _band_sentence,
        _resolve,
        _run_empirical_refits,
    )
    from .simulation import ReplicationFailure

    chosen = LearnedLaw() if law is None else law
    data = result.data
    if session is not None:
        session.test(LEARNED_PLASMODE, learned_parts(n_replicates, chosen, bands))
    status = result[estimand].inference
    interval = supplies_inference(status)
    calibrated = n_replicates >= bands.minimum_draws
    by_rule = {"bias": "bias_band", "se_ratio": "se_ratio_band", "coverage": "coverage_band"}

    all_records: list[Any] = []
    all_failures: list[Any] = []
    readings: list[BandReading] = []
    details: list[str] = []
    sentences: list[str] = []
    extras: list[tuple[str, float]] = []
    kept_sets: list[set[str]] = []
    stopped: list[bool] = []
    licensed_inside: list[bool] = []
    licensed_plain = ""
    evidence = ""
    undefined = False
    truths: dict[str, LawTruth] = {}

    for index, generator in enumerate(chosen.generators):
        law_seed, seeds = _seeds(root_seed, index, n_replicates)
        frozen = chosen.fit(result, generator, seed=law_seed)
        if index == 0:
            # One chunk of the truth before any refit checks that the target can be valued on
            # drawn points.
            try:
                frozen.truth(estimand, variance_target=math.inf, seed=law_seed + 1)
            except CapabilityError:
                raise
            except Exception as error:
                raise CapabilityError(
                    f"learned_plasmode cannot value {estimand!r} on points drawn from the "
                    f"learned law ({type(error).__name__}: {error}). A target defined row by row "
                    "on the fitted data, such as an intervention that closes over the fit's own "
                    "arrays, has no value at a new point",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative="Write the intervention as a function of the covariate frame.",
                ) from error
        offset = index * n_replicates

        def replacement(_replicate: int, seed: int, frozen: FrozenLearnedLaw = frozen) -> Any:
            return frozen.draw(data.n, seed)

        records, failures = _run_empirical_refits(
            result,
            estimand=estimand,
            draws=tuple((offset + r, seed) for r, seed in enumerate(seeds)),
            replacement=replacement,
            expected_family=str(data.family),
            session=session,
            test=LEARNED_PLASMODE,
        )
        ratio = bool(frozen.target(estimand).ratio)
        if ratio:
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
        all_records.extend(records)
        all_failures.extend(failures)
        values = np.array([item.estimate for item in records], dtype=float)
        errors = np.array([item.std_error for item in records], dtype=float)
        scaled = np.log(values) if ratio else values
        name = generator.name
        if failures:
            details.append(f"{name}: {len(failures)} refit(s) failed")
            undefined = True
            continue
        if scaled.size < 3 or float(np.std(scaled, ddof=1)) <= 0.0:
            details.append(f"{name}: {scaled.size} usable draw(s), or draws that do not vary")
            undefined = True
            continue
        sd = float(np.std(scaled, ddof=1))
        truth = frozen.truth(
            estimand,
            variance_target=TRUTH_KAPPA * sd**2 / scaled.size,
            seed=law_seed + 1,
        )
        truths[name] = truth
        reference = truth.reading_value
        shown = band_readings(
            scaled.tolist(),
            errors.tolist(),
            reference,
            bands,
            truth_variance=truth.variance,
            truth_in_coverage=False,
        )
        kept = {"bias", "se_ratio", "coverage"} if interval else {"bias"}
        if truth.ceiling:
            kept.discard("bias")
            if truth.variance > _COVERAGE_CEILING_SHARE * sd**2:
                kept.discard("coverage")
            sentences.append(
                f"The {name} truth reached its ceiling of {truth.points:,} points with a "
                f"variance of {truth.variance / sd**2:.3g} of the draws' variance, so it is "
                "not precise enough for a bias verdict."
                + (
                    ""
                    if "coverage" in kept or not interval
                    else " It is not precise enough for a coverage verdict either."
                )
            )
        licensed_names: set[str] = set()
        stopped.append(truth.variance > 0.0)
        for reading in shown:
            labelled = BandReading(
                reading.name,
                reading.estimate,
                reading.lower,
                reading.upper,
                reading.band,
                reading.inside,
                label=name,
            )
            readings.append(labelled)
            if reading.name not in kept:
                continue
            resolution = _resolve(LEARNED_PLASMODE, by_rule[reading.name], fit, scaled.size)
            evidence = resolution.plain or evidence
            if resolution.licensed:
                licensed_plain = licensed_plain or resolution.plain
            if resolution.licensed and calibrated:
                licensed_names.add(reading.name)
                licensed_inside.append(reading.inside)
                sentences.append(f"{name}: " + _band_sentence(resolution.sentence, reading))
        # The pass rate reads only the readings the verdict used.
        kept_sets.append(licensed_names)
        details.append(
            f"{name}: "
            + "; ".join(
                f"{_READING_LABELS[item.name]} {item.estimate:.4g} [{item.lower:.4g}, "
                f"{item.upper:.4g}] {_band_place(item)} "
                f"[{item.band[0]:g}, {item.band[1]:g}]"
                + ("" if item.name in kept else " (no verdict)")
                for item in shown
            )
            + f"; truth {truth.value:.5g}"
            + (" on the log scale" if ratio else "")
        )
        # The realism readings: this generator, then the weak baseline beside it.
        realism = frozen.realism(seed=law_seed + 2)
        weak = chosen.fit(result, Generator.weak(), seed=law_seed).realism(seed=law_seed + 2)
        sentences.append(
            f"Realism of {name}: {_realism_line(realism)}; weak baseline: {_realism_line(weak)}."
        )
        for code, value in frozen.variance_ratio.items():
            extras.append((f"{name} Var(Y|A={code:g}) generated/real", float(value)))
        for key in ("h", "h_over_scott", "sibling_share", "jitter_share"):
            if key in frozen.smoothing:
                extras.append((f"{name} {key}", float(frozen.smoothing[key])))
        sentences.extend(frozen.notes)

    passed: bool | None = None
    rung = "L0"
    withheld = ""
    if undefined:
        sentences.append("A generator's readings are undefined, so the test gives no verdict.")
        withheld = "a generator's readings are undefined (failed refits, or draws that do not vary)"
    elif licensed_inside and calibrated:
        passed = all(licensed_inside)
        rung = "L2"
        rate = ideal_pass_rate(kept_sets, stopped)
        extras.append(("ideal pass rate", rate))
        at = (
            ""
            if n_replicates == IDEAL_RATE_DRAWS
            else f" (computed at {IDEAL_RATE_DRAWS} draws per generator; this test ran "
            f"{n_replicates}, where the rate is not computed)"
        )
        sentences.append(
            f"A valid pipeline passes these readings with probability about {rate:.2f}{at}, "
            "from the bands alone, so a failure is evidence and not proof of a problem."
        )
    elif not calibrated:
        rung = "L1"
        sentences.append(
            f"{n_replicates} draws per generator are below the calibrated minimum of "
            f"{bands.minimum_draws}, so the readings state no verdict."
        )
        if licensed_plain:
            withheld = (
                f"its {n_replicates:,} repeats per generator are fewer than the "
                f"{bands.minimum_draws:,} its study used"
            )
    if not interval:
        sentences.append(
            "The fit reports no interval, so the standard-error ratio and coverage carry no "
            f"verdict ({status})."
        )
    sentences.append(REALISM_SENTENCE)
    sentences.append(SCOPE_SENTENCE)
    values_all = tuple(float(item.estimate) for item in all_records)
    truth_text = ", ".join(f"{key} {value.value:.5g}" for key, value in truths.items())
    return RefutationTest(
        name=LEARNED_PLASMODE,
        estimand=estimand,
        original=original,
        values=values_all,
        expectation=f"readings inside their bands around each generator's truth: {truth_text}",
        passed=passed,
        detail=" | ".join(details),
        standard_errors=tuple(float(item.std_error) for item in all_records),
        declaration=chosen,
        records=tuple(all_records),
        failures=tuple(all_failures),
        family=str(data.family),
        requested_draws=n_replicates * len(chosen.generators),
        rung=rung,  # type: ignore[arg-type]
        scope_sentence=" ".join(dict.fromkeys(sentences)),
        readings=tuple(readings),
        extras=tuple(extras),
        conditions=(REALISM_SENTENCE, SCOPE_SENTENCE),
        evidence=licensed_plain if passed is not None else evidence,
        withheld=withheld,
    )
