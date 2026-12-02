r"""The learner checks of :meth:`~cleverly.assessment.DiagnosticsFacade.learners` (roadmap X130).

A user picks the nuisance learners and owns their validation. These checks are the tools for
it. Each one reports what it measured, the number, what it would show if the learners were
inadequate, and what it cannot show. None of them says that a learner is adequate.

- **Outcome and propensity calibration** reads the tested calibration slopes of
  :meth:`~cleverly.assessment.DiagnosticsFacade.nuisance_models`. No refit.
- **Overfit gap** refits once with the other evaluation (in sample for a cross-fitted fit,
  cross-fitted for an in-sample one) and reports the estimate gap and each nuisance's risk
  ratio.
- **Training-size drift** refits with every nuisance learner trained on a share ``f`` of its
  training rows, ``f = 1/2`` and ``1/4``, on the original folds and seeds, and reports
  :math:`\Delta(f) = E[\hat\psi(f) \mid \text{data}] - \hat\psi(1)`. To first order this is the
  change of the vanishing part of the second-order remainder when the nuisances lose a share
  ``1 - f`` of their training data. It is blind to a learner that converges to the wrong
  function.
- **Learner swaps** refit with alternative learner sets at three seeds each, and the fit's own
  learners at the same seeds as the fold-noise baseline.

The opt-in checks, the subsample ladder and the reassignment plasmode, run through
:func:`~cleverly.validation.refute`. The reassignment check reports a confident fail or
nothing: its ``flagged`` is ``True`` after a confident fail and ``None`` otherwise, never
``False``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from .._summary import Cell, Detail, Summary, SummaryTable, check_detail, note, vocabulary
from ..exceptions import CapabilityError
from ..learners._training_share import _TrainingShare
from ..utils.frames import frame_from_dict
from ..utils.random import resolve_assessment_seed
from .simulation import ReplicationFailure

__all__ = [
    "DRIFT_MAX_DRAWS",
    "DRIFT_START_DRAWS",
    "DRIFT_TARGET_WIDTH",
    "DRIFT_TAU",
    "LearnerAssessment",
    "LearnerCheck",
    "learner_assessment",
]

#: The training shares of the drift.
DRIFT_SHARES: Final = (0.5, 0.25)

#: The share draws per share before the stopping rule reads the width.
DRIFT_START_DRAWS: Final = 5

#: The largest number of share draws per share.
DRIFT_MAX_DRAWS: Final = 40

#: The half-width of the ``Delta(1/2)`` interval, in units of the fit's SE, at which the
#: drift stops adding share draws.
DRIFT_TARGET_WIDTH: Final = 0.05

#: The reference threshold ``tau``, in units of the fit's SE, that the drift reading names: a
#: ``Delta(1/2)`` interval wholly beyond it says the vanishing part of the remainder is at least
#: ``tau``. It sets no flag: the X130 study could not show that a flag at ``tau`` finds a slow
#: pipeline at a declared rate, so drift ships as a reading (Eric, 2026-11-30).
DRIFT_TAU: Final = 0.1

#: Seeds per learner set of the swaps, the fit's own set included as the baseline.
SWAP_SEEDS: Final = 3

#: The checks ``learners()`` runs when ``checks=None``.
DEFAULT_CHECKS: Final = ("calibration", "overfit_gap", "drift", "swaps")

#: Every check ``learners()`` knows, in report order. A new check joins at the end, so the
#: per-check seeds drawn from the root seed keep their values for the checks before it.
ALL_CHECKS: Final = (*DEFAULT_CHECKS, "subsample", "reassignment")

#: The blind-spot sentence every drift reading prints.
DRIFT_BLIND_SPOT: Final = (
    "Drift does not see a learner that converges to the wrong function; the swaps are the "
    "check for that."
)

CheckStatus = Literal["ran", "planned", "refused", "failed"]


@dataclass(frozen=True)
class LearnerCheck:
    """One check of a :class:`LearnerAssessment`.

    Parameters
    ----------
    name : str
        The check: ``"calibration"``, ``"overfit_gap"``, ``"drift"``, ``"swaps"``,
        ``"subsample"`` or ``"reassignment"``.
    status : {"ran", "planned", "refused", "failed"}
        Whether it ran, was only planned (``plan_only=True`` or an opt-in check not asked
        for), was refused on this fit, or failed in every refit.
    measured : str
        What the check measured.
    reading : str
        The numbers, in words.
    would_show : str
        What the check would show if the learners were inadequate.
    cannot_show : str
        What it cannot show.
    refits : int
        The refits it made, or plans when it did not run.
    values : dict of str to float
        Its numbers, by name, for :meth:`LearnerAssessment.to_frame`.
    flagged : bool or None
        Whether the check met its stated flag rule; ``None`` for a descriptive check. The
        fail-only ``reassignment`` check is ``True`` after a confident fail and ``None``
        otherwise, never ``False``, which would read as a learner that passed.
    detail : tuple of str
        More lines for ``summary(detail="full")``.
    """

    name: str
    status: CheckStatus
    measured: str
    reading: str
    would_show: str
    cannot_show: str
    refits: int = 0
    values: Mapping[str, float] = field(default_factory=dict)
    flagged: bool | None = None
    detail: tuple[str, ...] = ()


@dataclass(frozen=True)
class LearnerAssessment:
    """What the learner checks found on one fit.

    It never says that a learner is adequate. Each check reports what it measured and what it
    cannot show.

    Parameters
    ----------
    estimand : str
        The reported alias the checks read.
    estimate : float
        The fit's estimate of it.
    std_error : float
        The fit's standard error of it, on its inference scale.
    checks : tuple of LearnerCheck
        The checks, in report order.
    planned_refits : int
        The refits the request makes, or would make under ``plan_only=True``.
    plan_only : bool
        Whether the request only planned.
    log_scale : bool
        Whether the standard error and every reading in SE units are on the log scale, as
        for a ratio.
    random_state : int or None
        The root seed the checks drew from: the one passed, else the fit's own, else one
        drawn and recorded here. Passing it again repeats the readings.
    backend : str or None
        The dataframe library :meth:`to_frame` returns by default: the fit's.
    """

    estimand: str
    estimate: float
    std_error: float
    checks: tuple[LearnerCheck, ...]
    planned_refits: int
    plan_only: bool = False
    log_scale: bool = False
    random_state: int | None = None
    backend: str | None = None

    def __getitem__(self, name: str) -> LearnerCheck:
        """The check of this name.

        Parameters
        ----------
        name : str
            A check name.

        Returns
        -------
        LearnerCheck
            The check.

        Raises
        ------
        KeyError
            When the assessment holds no such check.
        """
        for check in self.checks:
            if check.name == name:
                return check
        raise KeyError(name)

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per check, with its status, flag, refits and numbers.

        Parameters
        ----------
        backend : str or None
            The dataframe library, or ``None`` for the fit's.

        Returns
        -------
        DataFrame
            The checks; a number one check does not report is missing in its row.
        """
        rows = []
        for check in self.checks:
            row: dict[str, Any] = {
                "check": check.name,
                "status": check.status,
                "flagged": check.flagged,
                "refits": check.refits,
                "reading": check.reading,
            }
            row.update(check.values)
            rows.append(row)
        names = list(dict.fromkeys(name for row in rows for name in row))
        return frame_from_dict(
            {name: [row.get(name) for row in rows] for name in names},
            backend=backend or self.backend,
        )

    def summary(self, detail: Detail = "short") -> Summary:
        """A plain-language reading per check.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"full"`` adds each check's detail lines.

        Returns
        -------
        Summary
            The report.
        """
        from .._summary import SummarySection

        detail = check_detail(detail)
        rows = tuple(
            (
                Cell(check.name, vocabulary.LEARNER_CHECK_NAMES.get(check.name, check.name)),
                Cell(check.status, check.status),
                Cell(
                    check.flagged,
                    "" if check.flagged is None else ("yes" if check.flagged else "no"),
                ),
                Cell(check.refits, str(check.refits)),
            )
            for check in self.checks
        )
        table = SummaryTable(
            ("check", "status", "flagged", "refits"), rows, title=vocabulary.LEARNER_TABLE_TITLE
        )
        notes = [
            note(
                f"learner_{check.name}",
                " ".join(
                    part
                    for part in (
                        check.measured,
                        check.reading,
                        check.would_show,
                        check.cannot_show,
                    )
                    if part
                ),
            )
            for check in self.checks
        ]
        notes.append(note("learner_scope", vocabulary.LEARNER_SCOPE))
        sections = (
            tuple(
                SummarySection(vocabulary.LEARNER_CHECK_NAMES.get(c.name, c.name), c.detail)
                for c in self.checks
                if c.detail
            )
            if detail == "full"
            else ()
        )
        return Summary.build(
            title=vocabulary.LEARNER_TITLE,
            header=(
                ("Estimand", self.estimand),
                ("Estimate", f"{self.estimate:.4g}"),
                (
                    "Standard error" + (" (log scale)" if self.log_scale else ""),
                    f"{self.std_error:.4g}",
                ),
                ("Refits", f"{self.planned_refits}" + (" planned" if self.plan_only else "")),
            ),
            tables=(table,),
            notes=notes,
            sections=sections,
        )

    def plot(self, **kwargs: Any) -> Any:
        """Draw the drift ladder, when drift ran.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`matplotlib.pyplot.subplots`.

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        """
        import matplotlib.pyplot as plt

        drift = next((c for c in self.checks if c.name == "drift" and c.status == "ran"), None)
        fig, ax = plt.subplots(**kwargs)
        if drift is None:
            ax.text(0.5, 0.5, "drift did not run", ha="center")
            ax.set_axis_off()
            return fig
        shares = [1.0, *DRIFT_SHARES]
        deltas = [0.0] + [drift.values[f"delta_{s:g}"] for s in DRIFT_SHARES]
        widths = [0.0] + [drift.values[f"halfwidth_{s:g}"] for s in DRIFT_SHARES]
        ax.errorbar(shares, deltas, yerr=widths, fmt="o-", capsize=4)
        ax.axhline(0.0, color="grey", linewidth=0.8)
        for sign in (1.0, -1.0):
            ax.axhline(sign * DRIFT_TAU, color="grey", linestyle=":", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("training share f")
        ax.set_ylabel("Delta(f) / SE")
        ax.set_title("Training-size drift")
        return fig

    def __repr__(self) -> str:
        from .._summary import short_repr

        count = len(self.checks)
        return short_repr(
            "LearnerAssessment",
            [
                ("", self.estimand),
                ("", f"{count} check{'s' * (count != 1)}"),
                ("", "planned" if self.plan_only else "ran"),
            ],
        )

    def _repr_html_(self) -> str:
        return self.summary().as_html()


# ------------------------------------------------------------------ refit machinery

_Task = Literal["regression", "classification"]

_ROLE_TASKS: Final[tuple[tuple[str, _Task | None], ...]] = (
    ("outcome_learner", None),
    ("treatment_learner", "classification"),
    ("missingness_learner", "classification"),
    ("intermediate_learner", "classification"),
)

#: DR-TMLE's secondary regressions, which rerun on all rows under the drift.
_SECONDARY_ROLES: Final[tuple[tuple[str, _Task, str], ...]] = (
    ("reduced_outcome_learner", "regression", "outcome_learner"),
    ("reduced_treatment_learner", "classification", "treatment_learner"),
    ("reduced_mechanism_residual_learner", "regression", "outcome_learner"),
)


def _base_estimator(result: Any) -> Any:
    from .refute import _bandless

    return _bandless(result)


def _shared_estimator(result: Any, share: float, seed: int) -> Any:
    """A copy of the fit's estimator whose role learners train on ``share`` of their rows."""
    from ..learners.super_learner import resolve_learner

    estimator = copy.copy(_base_estimator(result))
    outcome_task: _Task = "classification" if result.data.family == "binomial" else "regression"
    folds = int(getattr(estimator, "learner_folds", 5))
    original = {attr: getattr(estimator, attr, None) for attr, _ in _ROLE_TASKS}
    for attr, secondary_task, fallback_attr in _SECONDARY_ROLES:
        if hasattr(estimator, attr) and getattr(estimator, attr) is None:
            # A secondary regression falls back to a role learner; it keeps the unwrapped one.
            setattr(
                estimator,
                attr,
                resolve_learner(original[fallback_attr], task=secondary_task, n_folds=folds),
            )
    for attr, task in _ROLE_TASKS:
        if not hasattr(estimator, attr):
            continue
        spec = getattr(estimator, attr)
        if spec is None and attr in ("missingness_learner", "intermediate_learner"):
            # It falls back to the treatment learner, which is wrapped below.
            continue
        role_task = outcome_task if task is None else task
        resolved = resolve_learner(spec, task=role_task, n_folds=folds)
        setattr(
            estimator,
            attr,
            _TrainingShare(
                resolved, share=share, seed=seed, classification=role_task == "classification"
            ),
        )
    candidates = getattr(estimator, "treatment_candidates", None)
    if candidates:
        # A CTMLE's declared propensity candidates train on the share too. A precomputed
        # PropensityArrays pair is data, not a learner, and stays as declared.
        from ..estimators.ctmle import PropensityArrays

        estimator.treatment_candidates = tuple(
            entry
            if isinstance(entry, PropensityArrays) or not hasattr(entry, "fit")
            else _TrainingShare(
                resolve_learner(entry, task="classification", n_folds=folds),
                share=share,
                seed=seed,
                classification=True,
            )
            for entry in candidates
        )
    return estimator


def _precomputed_refusal(result: Any) -> str | None:
    """Why no check that refits can run on this fit, or ``None``.

    A CTMLE treatment candidate given as precomputed propensities was fitted outside the
    estimator, so the estimator refuses every refit, even on the fit's own rows.
    """
    candidates = getattr(getattr(result, "estimator", None), "treatment_candidates", None) or ()
    if any(not hasattr(entry, "fit") for entry in candidates):
        return (
            "a treatment candidate is a precomputed propensity, which the estimator cannot "
            "refit; pass learners as treatment_candidates to run the checks that refit"
        )
    return None


def _ctmle_share_sentence(estimator: Any) -> str:
    """What a CTMLE share refit shrinks, by strategy."""
    strategy = getattr(estimator, "strategy", None)
    built = {
        "lasso": "the lasso path's L1-penalized logistic candidates are fitted in house",
        "ordered": "the logistic preorder's one-covariate models are fitted in house",
    }
    if strategy == "ordered" and getattr(estimator, "preorder", None) != "logistic":
        built.pop("ordered")
    candidates = getattr(estimator, "treatment_candidates", None) or ()
    if strategy == "derivative" and not candidates:
        built["derivative"] = (
            "the derivative strategy's mechanism and partner L1 logistic fits are fitted in house"
        )
    arrays = any(not hasattr(entry, "fit") for entry in candidates)
    sentence = (
        "CTMLE: the share applies to the initial outcome fit, the treatment learner and each "
        "declared treatment candidate"
    )
    unshrunk = [built[strategy]] if strategy in built else []
    if arrays:
        unshrunk.append("a precomputed candidate (PropensityArrays or an array) is data")
    if unshrunk:
        sentence += "; not shrunk, so the drift does not read them: " + "; ".join(unshrunk)
    return (
        sentence + ". The collaborative selection reruns on all rows, so the drift includes the "
        "selection's response to worse models."
    )


def _fit_seed(result: Any) -> int | None:
    """The fit's own ``random_state``, which a refit must reuse to repeat the fit's draws.

    The frozen folds and learner seeds do not cover every draw: a ``DRTMLE`` fit seeds its
    secondary regressions from the estimator's ``random_state``. ``None`` when the fit was not
    seeded, so no refit repeats it.
    """
    value = getattr(getattr(result, "estimator", None), "random_state", None)
    if value is None or isinstance(value, np.random.Generator):
        return None
    return int(value)


def _frozen_options(result: Any) -> dict[str, Any]:
    repeats = getattr(result, "repeats", None) or ()
    if not repeats:
        return {}
    return {
        "frozen_folds": [repeat.folds for repeat in repeats],
        "frozen_seeds": [repeat.seed for repeat in repeats],
    }


def _refit(
    result: Any, estimator: Any, *, seed: int, options: Mapping[str, Any], replicate: int
) -> Any:
    """Refit on the fit's own data; the result, or a :class:`ReplicationFailure`."""
    from .refute import _intermediate_option

    try:
        refitted = estimator.refit(
            result.data, **_intermediate_option(result), random_state=seed, **options
        )
    except Exception as error:  # an estimator failure belongs in the report
        return ReplicationFailure(
            replicate=replicate, seed=seed, error_type=type(error).__name__, message=str(error)
        )
    return refitted


def implied_rate(ratio: float) -> tuple[float | None, str]:
    """The remainder rate ``b`` that ``Delta(1/4)/Delta(1/2)`` implies, and its sentence.

    Under ``V(m) ~ m^-b`` the ratio is ``2^b + 1``, so a vanishing remainder (``b > 0``) needs
    a ratio above 2; at or below 2 no rate is implied.
    """
    if ratio > 2.0:
        rate = math.log2(ratio - 1.0)
        return rate, (
            f"Both drifts differ from zero; Delta(1/4)/Delta(1/2) = {ratio:.2f} implies a "
            f"remainder rate b of about {rate:.2f} (V(m) ~ m^-b)."
        )
    return None, (
        f"Both drifts differ from zero; Delta(1/4)/Delta(1/2) = {ratio:.2f} is at most 2, "
        "which no vanishing power-law remainder gives, so no rate is implied."
    )


def _point(estimate: Any) -> float:
    """The estimate on its inference scale, where ``plugin_std_error`` lives (log for a ratio)."""
    return float(estimate.inference_value)


def _value(refitted: Any, estimand: str) -> tuple[float, float] | None:
    """The refit's estimate and SE, both on the inference scale."""
    estimate = refitted[estimand]
    psi, se = _point(estimate), float(estimate.plugin_std_error)
    if not (np.isfinite(psi) and np.isfinite(se)):
        return None
    return psi, se


def _predictions(refitted: Any) -> dict[str, np.ndarray]:
    """The first draw's out-of-fold predictions, per nuisance."""
    nuisance = refitted.nuisance
    found: dict[str, np.ndarray] = {}
    outcome = getattr(nuisance, "outcome", None)
    observed = getattr(outcome, "observed", None)
    if observed is not None:
        found["outcome"] = np.asarray(observed, dtype=float)
    if getattr(nuisance, "fits_treatment", False):
        arms = tuple(getattr(nuisance, "arms", ()))
        # Two arms carry one probability and its complement, which move by the same amount.
        for arm in arms[-1:] if len(arms) == 2 else arms:
            found[f"propensity[{arm:g}]"] = np.asarray(nuisance.propensity.arm(arm), dtype=float)
    if getattr(nuisance, "missingness", None) is not None:
        found["missingness"] = np.asarray(nuisance.missingness, dtype=float).reshape(-1)
    return found


# ------------------------------------------------------------------ the checks


def _calibration_check(result: Any) -> LearnerCheck:
    from .nuisance import _calibration_parts, _critical_value, nuisance_diagnostics

    report = nuisance_diagnostics(result)
    tested = report._calibration_tested
    values: dict[str, float] = {}
    lines: list[str] = []
    found = False
    for model in tested:
        slope = float(model.metrics["calibration_slope"])
        se = float(model.metrics["calibration_slope_se"])
        half = _critical_value(len(tested)) * se
        values[f"{model.name}_slope"] = slope
        values[f"{model.name}_slope_se"] = se
        parts = _calibration_parts(model, len(tested))
        # The shared rule gates at 0 for the propensity's low-AUC note; here an interval
        # wholly below 0, predictions that move against what they predict, is a finding too.
        reversed_ = slope + half < 0.0
        found = found or parts is not None or reversed_
        lines.append(
            f"{model.name}: slope {slope:.3f} (interval {slope - half:.3f} to {slope + half:.3f})"
            + (
                " - a finding"
                if parts is not None
                else " - a finding: the predictions move against what they predict"
                if reversed_
                else ""
            )
        )
    if not tested:
        reading = (
            "No model was tested: the predictions are in sample, or no model carries a slope."
            if report.evaluation == "in_sample"
            else "No model carries a tested slope."
        )
    else:
        reading = f"{len(tested)} tested model(s), Bonferroni family: " + "; ".join(lines) + "."
    return LearnerCheck(
        name="calibration",
        status="ran",
        measured=(
            "The calibration slope of each out-of-fold model: a recalibration of the "
            "label or outcome on the prediction with one intercept per fold."
        ),
        reading=reading,
        would_show=(
            "A slope whose interval excludes 1 and lies above 0 says the predictions are more "
            "extreme or more moderate than the outcomes they predict; one wholly below 0 says "
            "they move against them. An interval that reaches 0 shows no detectable signal and "
            "is no finding."
        ),
        cannot_show=(
            "A slope of 1 is necessary, not sufficient: a learner can be calibrated and still "
            "be the wrong function of the covariates, or too slow for the estimator's rate."
        ),
        values=values,
        flagged=found if tested else None,
    )


def _risk(report: Any) -> dict[str, float]:
    risks: dict[str, float] = {}
    for model in report.models:
        metric = "mse" if model.kind == "conditional mean" else "log_loss"
        value = model.metrics.get(metric)
        if value is not None and np.isfinite(value):
            risks[model.name] = float(value)
    return risks


def _overfit_gap_check(result: Any, estimand: str, seed: int, plan_only: bool) -> LearnerCheck:
    from ..learners.crossfit import resolve_n_folds
    from .nuisance import nuisance_diagnostics

    estimator = copy.copy(_base_estimator(result))
    in_sample = bool(result.nuisance.folds.is_single)
    if in_sample:
        estimator.cross_fit = True
        if getattr(estimator, "n_folds", None) is None:
            estimator.n_folds = resolve_n_folds(5, result.data.n)
        other = "cross-fitted"
    else:
        estimator.cross_fit = False
        if hasattr(estimator, "cv_evaluation"):
            estimator.cv_evaluation = False
        if getattr(estimator, "targeting_scheme", "pooled") == "fold":
            estimator.targeting_scheme = "pooled"
        if getattr(estimator, "repeats", 1) != 1:
            # Repeats combine independent splits, and an in-sample fit has none: the gap reads
            # one in-sample fit against the fit's repeat aggregate.
            estimator.repeats = 1
        other = "in-sample"
    repeats = getattr(result, "repeats", None) or ()
    options = {"frozen_seeds": [repeats[0].seed]} if repeats and repeats[0].seed is not None else {}
    fit_seed = _fit_seed(result)
    # A cross-fitted refit the estimator refuses on this data (a continuous outcome without
    # a declared q_bounds) is a refusal known before any refit, not a failure.
    scale_refusal = getattr(estimator, "_outcome_scale_refusal", None)
    refusal = (
        scale_refusal(result.data)
        if scale_refusal is not None and getattr(estimator, "cross_fit", False)
        else None
    )
    if plan_only and refusal is None:
        return LearnerCheck(
            name="overfit_gap",
            status="planned",
            measured=f"One {other} refit with the same learners.",
            reading="Plans 1 refit.",
            would_show="",
            cannot_show="",
            refits=1,
        )
    refitted = (
        None
        if refusal is not None
        else _refit(
            result,
            estimator,
            seed=seed if fit_seed is None else fit_seed,
            options=options,
            replicate=0,
        )
    )
    measured = (
        f"One {other} refit with the same learners: the estimate gap (in sample minus "
        "cross-fitted) in units of the fit's SE, and each model's in-sample to out-of-fold "
        "risk ratio."
    )
    would_show = (
        "A large gap says the in-sample version of this pipeline depends on how the learners "
        "fit their own training rows, the empirical-process (Donsker) failure that an "
        "in-sample fit needs to rule out."
    )
    cannot_show = (
        "No verdict: a small gap does not show that the cross-fitted estimate is unbiased."
    )
    if refusal is not None:
        return LearnerCheck(
            name="overfit_gap",
            status="refused",
            measured=measured,
            reading=f"Refused before any refit: {refusal.message()}",
            would_show=would_show,
            cannot_show=cannot_show,
        )
    assert refitted is not None
    if isinstance(refitted, ReplicationFailure):
        return LearnerCheck(
            name="overfit_gap",
            status="failed",
            measured=measured,
            reading=f"The {other} refit failed: {refitted.error_type}: {refitted.message}",
            would_show=would_show,
            cannot_show=cannot_show,
            refits=1,
        )
    original = result[estimand]
    other_value = float(refitted[estimand].psi)
    se = float(original.plugin_std_error)
    psi_in, psi_cf = (
        (float(original.psi), other_value) if in_sample else (other_value, float(original.psi))
    )
    # The gap in SE units reads both estimates on the SE's own scale (log for a ratio).
    point_other = _point(refitted[estimand])
    point_in, point_cf = (
        (_point(original), point_other) if in_sample else (point_other, _point(original))
    )
    gap = (point_in - point_cf) / se
    first, second = nuisance_diagnostics(result), nuisance_diagnostics(refitted)
    risk_first, risk_second = _risk(first), _risk(second)
    risk_in, risk_cf = (risk_first, risk_second) if in_sample else (risk_second, risk_first)
    values = {"gap_se": gap, "estimate_in_sample": psi_in, "estimate_cross_fitted": psi_cf}
    ratios = []
    for name in risk_cf:
        if name in risk_in and risk_cf[name] > 0:
            ratio = risk_in[name] / risk_cf[name]
            values[f"{name}_risk_ratio"] = ratio
            ratios.append(f"{name} {ratio:.3f}")
    reading = (
        f"Estimate gap {gap:+.2f} SE (in sample {psi_in:.4g}, cross-fitted {psi_cf:.4g}). "
        + ("In-sample to out-of-fold risk ratio: " + ", ".join(ratios) + "." if ratios else "")
    )
    return LearnerCheck(
        name="overfit_gap",
        status="ran",
        measured=measured,
        reading=reading,
        would_show=would_show,
        cannot_show=cannot_show,
        refits=1,
        values=values,
    )


def _interval(draws: Sequence[float], reference: float) -> tuple[float, float, float]:
    """Mean change, its 95% t half-width, and the draws' SD."""
    values = np.asarray(draws, dtype=float)
    r = values.size
    sd = float(np.std(values, ddof=1)) if r > 1 else float("inf")
    half = float(student_t.ppf(0.975, r - 1) * sd / math.sqrt(r)) if r > 1 else float("inf")
    return float(values.mean() - reference), half, sd


def drift_tau_power(delta: float, halfwidth: float, draws: int, tau: float = DRIFT_TAU) -> float:
    """The chance the ``Delta(1/2)`` interval clears ``tau`` at a true drift of ``delta`` SE.

    Parameters
    ----------
    delta : float
        The true drift at ``f = 1/2``, in SE.
    halfwidth : float
        The interval half-width reached, in SE.
    draws : int
        The share draws it rests on.
    tau : float
        The reference threshold, in SE.

    Returns
    -------
    float
        ``P(|Delta_hat| - hw > tau)``, with ``Delta_hat`` normal at SD ``hw / t_{0.975, r-1}``.
    """
    sd = halfwidth / float(student_t.ppf(0.975, max(draws - 1, 1)))
    if sd <= 0:
        return float(abs(delta) > tau + halfwidth)
    return float(
        norm.sf((tau + halfwidth - abs(delta)) / sd)
        + norm.cdf((-tau - halfwidth - abs(delta)) / sd)
    )


def _drift_check(result: Any, estimand: str, seed: int, plan_only: bool) -> LearnerCheck:
    measured = (
        "Training-size drift: the mean change of the estimate when every learner "
        "trains on a random share f of its training rows (f = 1/2 and 1/4), on the fit's own "
        "folds and seeds, in units of the fit's SE."
    )
    would_show = (
        "A drift at f = 1/2 whose interval lies beyond 0.1 SE suggests that the vanishing part "
        "of the remainder is at least 0.1 SE at this n for any power-law rate up to n^-1, so "
        "that the models may be consistent but slow for this n. It gives no verdict: it reads "
        "this data set's drift, whose sign can differ from the trend across data sets, and a "
        "short SE moves the interval beyond 0.1 SE more readily."
    )
    if plan_only:
        unseeded = _fit_seed(result) is None
        return LearnerCheck(
            name="drift",
            status="planned",
            measured=measured,
            reading=(
                f"Plans {2 * DRIFT_START_DRAWS} to {2 * DRIFT_MAX_DRAWS} refits, stopping when "
                f"the Delta(1/2) interval is {DRIFT_TARGET_WIDTH} SE wide or less"
                + (
                    ", plus 1 reference refit, since the fit set no random_state."
                    if unseeded
                    else "."
                )
            ),
            would_show=would_show,
            cannot_show=DRIFT_BLIND_SPOT,
            # An unseeded fit adds one full-share reference refit.
            refits=2 * DRIFT_MAX_DRAWS + unseeded,
        )
    original = result[estimand]
    psi1, se = _point(original), float(original.plugin_std_error)
    options = _frozen_options(result)
    rng = np.random.default_rng(seed)
    # Every share refit repeats the fit's own draws, so only the share draw varies. An unseeded
    # fit cannot be repeated: a share-1 refit at one fixed seed becomes the reference instead.
    fit_seed = _fit_seed(result)
    refit_seed = int(rng.integers(0, 2**31 - 1)) if fit_seed is None else fit_seed
    reference_refits = 0
    if fit_seed is None:
        baseline = _refit(
            result, _base_estimator(result), seed=refit_seed, options=options, replicate=0
        )
        reference_refits = 1
        value = None if isinstance(baseline, ReplicationFailure) else _value(baseline, estimand)
        if value is None:
            return LearnerCheck(
                name="drift",
                status="failed",
                measured=measured,
                reading="The reference refit of the unseeded fit failed.",
                would_show=would_show,
                cannot_show=DRIFT_BLIND_SPOT,
                refits=1,
            )
        psi1 = value[0]
    base_predictions = _predictions(result)
    draws: dict[float, list[float]] = {share: [] for share in DRIFT_SHARES}
    movement: dict[float, dict[str, list[float]]] = {share: {} for share in DRIFT_SHARES}
    failures: list[ReplicationFailure] = []
    refits = 0

    def run(share: float, count: int) -> None:
        nonlocal refits
        for _ in range(count):
            share_seed = int(rng.integers(0, 2**31 - 1))
            estimator = _shared_estimator(result, share, share_seed)
            refitted = _refit(result, estimator, seed=refit_seed, options=options, replicate=refits)
            refits += 1
            if isinstance(refitted, ReplicationFailure):
                failures.append(refitted)
                continue
            value = _value(refitted, estimand)
            if value is None:
                failures.append(
                    ReplicationFailure(
                        replicate=refits - 1,
                        seed=share_seed,
                        error_type="ValueError",
                        message="refitted estimate or standard error is non-finite",
                    )
                )
                continue
            draws[share].append(value[0] / se)
            for name, predicted in _predictions(refitted).items():
                base = base_predictions.get(name)
                if base is not None and base.shape == predicted.shape:
                    movement[share].setdefault(name, []).append(
                        float(np.sqrt(np.mean((predicted - base) ** 2)))
                    )

    for share in DRIFT_SHARES:
        run(share, DRIFT_START_DRAWS)
    while True:
        half_draws = draws[0.5]
        if len(half_draws) >= 2:
            _, half, _ = _interval(half_draws, psi1 / se)
            if half <= DRIFT_TARGET_WIDTH:
                break
        if (
            all(len(draws[share]) + 0 >= DRIFT_MAX_DRAWS for share in DRIFT_SHARES)
            or refits >= 2 * DRIFT_MAX_DRAWS
        ):
            break
        for share in DRIFT_SHARES:
            run(share, min(DRIFT_START_DRAWS, DRIFT_MAX_DRAWS - len(draws[share])))
    if any(len(draws[share]) < 2 for share in DRIFT_SHARES):
        return LearnerCheck(
            name="drift",
            status="failed",
            measured=measured,
            reading=(
                f"Too few share refits succeeded ({len(failures)} of {refits} failed"
                + (f"; first: {failures[0].error_type}: {failures[0].message}" if failures else "")
                + ")."
            ),
            would_show=would_show,
            cannot_show=DRIFT_BLIND_SPOT,
            refits=refits + reference_refits,
        )
    values: dict[str, float] = {}
    for share in DRIFT_SHARES:
        delta, half, sd = _interval(draws[share], psi1 / se)
        values[f"delta_{share:g}"] = delta
        values[f"halfwidth_{share:g}"] = half
        values[f"draws_{share:g}"] = float(len(draws[share]))
        values[f"draw_sd_{share:g}"] = sd
    delta_half, hw = values["delta_0.5"], values["halfwidth_0.5"]
    delta_quarter, hw_quarter = values["delta_0.25"], values["halfwidth_0.25"]
    values["extrapolated_remainder_b_half"] = delta_half / (math.sqrt(2.0) - 1.0)
    reading = (
        f"Delta(1/2) = {delta_half:+.3f} SE (95% half-width {hw:.3f}, "
        f"{len(draws[0.5])} draws), Delta(1/4) = {delta_quarter:+.3f} SE (half-width "
        f"{hw_quarter:.3f}, {len(draws[0.25])} draws). "
        f"At a rate n^-1/2 the remainder at this n would be about "
        f"{values['extrapolated_remainder_b_half']:+.2f} SE; this extrapolation overstates it "
        "for a faster rate and understates it for a slower one. "
        "The interval is conditional on the data and folds: it reads this data set's drift, "
        "whose sign can differ from the trend across data sets."
    )
    detail: list[str] = []
    if hw > DRIFT_TARGET_WIDTH:
        detail.append(
            f"The stopping width {DRIFT_TARGET_WIDTH} SE was not reached at "
            f"{len(draws[0.5])} draws (half-width {hw:.3f} SE)."
        )
    power = {target: drift_tau_power(target, hw, len(draws[0.5])) for target in (0.15, 0.20, 0.25)}
    detail.append(
        f"Chance the Delta(1/2) interval clears {DRIFT_TAU} SE at the width reached: "
        + ", ".join(f"{p:.2f} at Delta(1/2) = {t:.2f} SE" for t, p in power.items())
        + "."
    )
    # A drift differs from zero when its interval excludes 0; a zero-width interval (the share
    # draws did not vary) excludes it whenever the drift is nonzero.
    if abs(delta_half) > hw and abs(delta_quarter) > hw_quarter:
        rate, sentence = implied_rate(delta_quarter / delta_half)
        if rate is not None:
            values["implied_rate_b"] = rate
        detail.append(sentence)
    for share in DRIFT_SHARES:
        moved = ", ".join(
            f"{name} {np.mean(values_):.3g}" for name, values_ in movement[share].items()
        )
        if moved:
            detail.append(f"RMS change of out-of-fold predictions at f = {share:g}: {moved}.")
    method = str(getattr(result, "fitted_method", "tmle"))
    if method == "collaborative_tmle":
        detail.append(_ctmle_share_sentence(result.estimator))
    elif method == "drtmle":
        detail.append(
            "DRTMLE: the share applies to the outcome and treatment learners; the secondary "
            "regressions rerun on all rows as part of the targeting."
        )
    if result.nuisance.folds.is_single:
        detail.append(
            "In sample: the training rows are the evaluation rows, so the drift mixes the "
            "remainder with the change of the in-sample empirical-process term. Read the "
            "overfit gap."
        )
    if failures:
        detail.append(f"{len(failures)} of {refits} share refits failed.")
    if reference_refits:
        detail.append(
            "The fit was not seeded, so no refit repeats it: the reference is one full-share "
            "refit at the seed every share refit uses."
        )
    return LearnerCheck(
        name="drift",
        status="ran",
        measured=measured,
        reading=reading,
        would_show=would_show,
        cannot_show=DRIFT_BLIND_SPOT,
        refits=refits + reference_refits,
        values=values,
        detail=tuple(detail),
    )


def _same_learner(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if type(left) is not type(right):
        return False
    try:
        return bool(left.get_params(deep=False) == right.get_params(deep=False))
    except Exception:  # pragma: no cover - a learner without comparable parameters
        return False


def _default_alternatives(estimator: Any) -> dict[str, Any]:
    from ..learners import GLM

    roles = [getattr(estimator, attr, None) for attr in ("outcome_learner", "treatment_learner")]
    found: dict[str, Any] = {}
    if not all(role is None for role in roles):
        found["default library"] = None
    if not all(_same_learner(role, GLM()) for role in roles):
        found["GLM"] = GLM()
    return found


def _swapped_estimator(result: Any, learner: Any) -> Any:
    estimator = copy.copy(_base_estimator(result))
    choices = learner if isinstance(learner, Mapping) else None
    for attr in ("outcome_learner", "treatment_learner"):
        if not hasattr(estimator, attr):
            continue
        if choices is None:
            setattr(estimator, attr, learner)
        elif attr.removesuffix("_learner") in choices or attr in choices:
            setattr(estimator, attr, choices.get(attr, choices.get(attr.removesuffix("_learner"))))
    return estimator


def _swaps_check(
    result: Any, estimand: str, seed: int, alternatives: Mapping[str, Any] | None, plan_only: bool
) -> LearnerCheck:
    chosen = dict(_default_alternatives(result.estimator) if alternatives is None else alternatives)
    refits_planned = SWAP_SEEDS * (len(chosen) + 1)
    measured = (
        f"Learner swaps: each alternative learner set refit at {SWAP_SEEDS} seeds, and the fit's "
        f"own learners at the same {SWAP_SEEDS} seeds as the fold-noise baseline."
    )
    would_show = (
        "A shift of the estimate well beyond the baseline's seed spread says the answer depends "
        "on the learner choice, the one single-data check that can point at an inconsistent "
        "learner."
    )
    cannot_show = "It does not say which learner is right."
    if plan_only or not chosen:
        return LearnerCheck(
            name="swaps",
            status="planned" if plan_only else "ran",
            measured=measured,
            reading=(
                f"Plans {refits_planned} refits ({', '.join(chosen)})."
                if plan_only
                else "No alternative differs from the fit's own learners."
            ),
            would_show=would_show,
            cannot_show=cannot_show,
            refits=refits_planned if plan_only else 0,
        )
    original = result[estimand]
    se = float(original.plugin_std_error)
    seeds = [int(s) for s in np.random.default_rng(seed).integers(0, 2**31 - 1, size=SWAP_SEEDS)]
    sets = {"baseline": _base_estimator(result)}
    sets.update({name: _swapped_estimator(result, learner) for name, learner in chosen.items()})
    estimates: dict[str, list[tuple[float, float]]] = {name: [] for name in sets}
    failures: dict[str, list[str]] = {name: [] for name in sets}
    refits = 0
    for name, estimator in sets.items():
        for replicate, child in enumerate(seeds):
            refitted = _refit(result, estimator, seed=child, options={}, replicate=replicate)
            refits += 1
            if isinstance(refitted, ReplicationFailure):
                failures[name].append(f"{refitted.error_type}: {refitted.message}")
                continue
            value = _value(refitted, estimand)
            if value is not None:
                estimates[name].append(value)
    base = estimates["baseline"]
    values: dict[str, float] = {}
    lines: list[str] = []
    if base:
        base_mean = float(np.mean([psi for psi, _ in base]))
        base_spread = (
            float(np.std([psi for psi, _ in base], ddof=1)) / se if len(base) > 1 else float("nan")
        )
        values["baseline_spread_se"] = base_spread
        lines.append(f"Baseline seed spread {base_spread:.3f} SE.")
        for name in chosen:
            got = estimates[name]
            if not got:
                lines.append(
                    f"{name}: every refit failed ({failures[name][0] if failures[name] else ''})."
                )
                continue
            shift = (float(np.mean([psi for psi, _ in got])) - base_mean) / se
            ratio = float(np.mean([s for _, s in got])) / se
            values[f"{name}_shift_se"] = shift
            values[f"{name}_se_ratio"] = ratio
            lines.append(f"{name}: shift {shift:+.3f} SE, SE ratio {ratio:.3f}.")
    else:
        lines.append("Every baseline refit failed.")
    return LearnerCheck(
        name="swaps",
        status="ran" if base else "failed",
        measured=measured,
        reading=" ".join(lines),
        would_show=would_show,
        cannot_show=cannot_show,
        refits=refits,
        values=values,
    )


def _opt_in_reading(test: Any) -> str:
    """The refutation test's numbers and its verdict, as the check's reading."""
    if getattr(test, "fail_only", False):
        from ._reassignment_test import FAIL_ONLY_SENTENCE

        verdict = (
            "A reading is confidently outside its band: a confident fail"
            if test.passed is False
            else FAIL_ONLY_SENTENCE.rstrip(".")
        )
    elif test.passed is None and test.name == "reassignment":
        # A fail-only check whose verdict is withheld: it never had a pass to give.
        from .._summary.vocabulary import EVIDENCE_WORDS

        reason = test.withheld or "no calibration covers this kind of fit"
        verdict = "This check " + EVIDENCE_WORDS["fail_only_withheld"].format(reason=reason)
    elif test.passed is None:
        verdict = "No verdict"
        if test.withheld:
            verdict += f": {test.withheld}"
        elif test.rung == "L0":
            verdict += ": no registered study licenses a verdict for this draw count"
    else:
        verdict = "Inside every licensed band" if test.passed else "Outside a licensed band"
    parts = [f"{verdict}.", f"{test.detail}."]
    if test.name == "subset":
        # The ladder's rho at each rung, with its 95% interval and p-value, from the extras.
        extras = dict(test.extras)
        rungs = [
            key
            for key in extras
            if key.startswith("rho at") and "," not in key and key + ", 95% lower" in extras
        ]
        for position, key in enumerate(rungs):
            label = key
            if position:
                # The regime label follows the ladder's own scope sentence, which names a rung
                # nearer b/n -> 0 only when it holds at most a tenth of the units.
                label += (
                    " (small step, nearer b/n -> 0)"
                    if "nearer the b/n -> 0" in test.scope_sentence
                    else " (small step)"
                )
            pvalue = extras.get(key + ", p-value")
            parts.append(
                f"{label}: {extras[key]:.3f} (95% interval {extras[key + ', 95% lower']:.3f} to "
                f"{extras[key + ', 95% upper']:.3f}"
                + (f", p = {pvalue:.3g}" if pvalue is not None else "")
                + ")."
            )
        if len(rungs) == 1:
            parts.append(
                "These data hold too few units for a small step, so the ladder gives no "
                "reading nearer b/n -> 0."
            )
    parts.append(test.scope_sentence)
    return " ".join(part for part in parts if part.strip(". "))


def _subsample_planned(refits: int, reading: str) -> LearnerCheck:
    return LearnerCheck(
        name="subsample",
        status="planned",
        measured=(
            "The subsample ladder: the scatter of refits on random subsamples against the "
            "reported SE, at fraction 0.7 and, when the data hold enough units, at a small "
            "fraction b/n."
        ),
        reading=reading,
        would_show=(
            "A scatter ratio whose interval excludes 1 is a reason to look further at the "
            "reported SE; rho varies across data sets enough that a valid pipeline is often "
            "rejected."
        ),
        cannot_show="It reads the variance, not the bias.",
        refits=refits,
    )


def _reassignment_planned(refits: int, reading: str) -> LearnerCheck:
    return LearnerCheck(
        name="reassignment",
        status="planned",
        measured=(
            "The reassignment plasmode: your pipeline refit on your own rows with a new "
            "treatment drawn from a propensity model fitted to yours and the other arm's "
            "outcome filled in from a reference effect, with the bias, SE ratio and coverage "
            "read against the exact truth."
        ),
        reading=reading,
        would_show=(
            "A reading wholly outside its band is a confident fail: strong evidence of a "
            "problem of this pipeline on a law like your data."
        ),
        cannot_show=(
            "It never reports a pass: a reading inside or near its band says nothing about "
            "whether your learners are adequate."
        ),
        refits=refits,
    )


def learner_assessment(
    result: Any,
    checks: Sequence[str] | str | None = None,
    *,
    estimand: str | None = None,
    alternatives: Mapping[str, Any] | None = None,
    n_replicates: int | None = None,
    reassignment: Any = None,
    random_state: int | None = None,
    plan_only: bool = False,
) -> LearnerAssessment:
    """Run the learner checks; see :meth:`~cleverly.assessment.DiagnosticsFacade.learners`.

    Parameters
    ----------
    result : TMLEResult
        A point fit.
    checks : sequence of str, str or None
        The checks, ``"all"``, or ``None`` for the cheap and moderate ones.
    estimand : str or None
        The reported alias the checks read. ``None`` reads the first.
    alternatives : mapping or None
        Name to learner (or role to learner mapping) for the swaps. ``None`` swaps to the
        library default and to ``GLM`` where they differ from the fit's.
    n_replicates : int or None
        The draws of the reassignment check. ``None`` is 400.
    reassignment : ReassignmentLaw or None
        The law of the reassignment check. ``None`` is ``ReassignmentLaw()``.
    random_state : int or None
        Root seed of the checks' draws. ``None`` uses the fit's own seed, or draws one for an
        unseeded fit; the assessment records it either way.
    plan_only : bool
        Return the planned refits without fitting.

    Returns
    -------
    LearnerAssessment
        The checks.
    """
    from ._learner_refusals import learner_tools_refusal

    refusal = learner_tools_refusal(result, "diagnostics.learners()")
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    if checks is None:
        requested: tuple[str, ...] = DEFAULT_CHECKS
    elif isinstance(checks, str):
        requested = ALL_CHECKS if checks == "all" else (checks,)
    else:
        requested = tuple(checks)
    unknown = [name for name in requested if name not in ALL_CHECKS]
    if unknown:
        raise ValueError(f"unknown learner check(s) {unknown}; choose from {list(ALL_CHECKS)}")
    aliases = list(result.estimates)
    if estimand is None:
        estimand = aliases[0]
    elif estimand not in result.estimates:
        raise KeyError(f"the fit reports no estimand {estimand!r}; it reports {aliases}")
    # An explicit seed wins, ``None`` inherits the fit's own, and an unseeded fit draws one
    # that the assessment records, as ``refute`` does.
    seed = resolve_assessment_seed(result, random_state)
    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, size=len(ALL_CHECKS))
    seed_of = {name: int(value) for name, value in zip(ALL_CHECKS, seeds, strict=True)}
    found: list[LearnerCheck] = []
    precomputed = _precomputed_refusal(result)
    for name in ALL_CHECKS:
        if name not in requested:
            continue
        if name == "calibration":
            found.append(_calibration_check(result))
        elif precomputed is not None:
            found.append(
                LearnerCheck(
                    name=name,
                    status="refused",
                    measured="Refits of the fit.",
                    reading=f"Refused before any refit: {precomputed}",
                    would_show="",
                    cannot_show="",
                )
            )
        elif name == "overfit_gap":
            found.append(_overfit_gap_check(result, estimand, seed_of[name], plan_only))
        elif name == "drift":
            found.append(_drift_check(result, estimand, seed_of[name], plan_only))
        elif name == "swaps":
            found.append(_swaps_check(result, estimand, seed_of[name], alternatives, plan_only))
        elif name == "subsample":
            found.append(
                _subsample_check(result, estimand=estimand, seed=seed_of[name], plan_only=plan_only)
            )
        else:
            found.append(
                _reassignment_check(
                    result,
                    estimand=estimand,
                    seed=seed_of[name],
                    plan_only=plan_only,
                    n_replicates=n_replicates,
                    law=reassignment,
                )
            )
    original = result[estimand]
    return LearnerAssessment(
        estimand=estimand,
        estimate=float(original.psi),
        std_error=float(original.plugin_std_error),
        checks=tuple(found),
        planned_refits=sum(check.refits for check in found),
        plan_only=plan_only,
        log_scale=getattr(original, "scale", "difference") == "ratio",
        random_state=seed,
        backend=getattr(getattr(result, "data", None), "backend", None),
    )


def _subsample_request(result: Any, estimand: str) -> dict[str, Any]:
    """The :func:`~cleverly.validation.refute` keywords of the subsample ladder."""
    from ._subsample_ladder import LADDER_DRAWS, ladder_fractions

    data = result.data
    units = int(data.n) if data.cluster is None else len(set(data.cluster))
    return {
        "estimand": estimand,
        "tests": ("subset",),
        "subset_fraction": ladder_fractions(units),
        "n_replicates": LADDER_DRAWS,
    }


def _subsample_check(result: Any, *, estimand: str, seed: int, plan_only: bool) -> LearnerCheck:
    """The subsample ladder, through :func:`~cleverly.validation.refute`."""
    from ._planned_refits import planned_refits
    from .refute import refute, refute_refusal

    request = _subsample_request(result, estimand)
    refusal = refute_refusal(result, **request)
    if refusal is not None:
        base = _subsample_planned(0, "")
        return LearnerCheck(
            name="subsample",
            status="refused",
            measured=base.measured,
            reading=f"Refused before any refit: {refusal.message()}",
            would_show=base.would_show,
            cannot_show=base.cannot_show,
        )
    planned = int(planned_refits(result, **request).total_refits)
    if plan_only:
        return _subsample_planned(
            planned, f"Plans {planned} refits (fractions {request['subset_fraction']})."
        )
    report = refute(result, random_state=seed, **request)
    test = report.tests[0]
    base = _subsample_planned(planned, "")
    return LearnerCheck(
        name="subsample",
        status="ran",
        measured=base.measured,
        reading=_opt_in_reading(test),
        would_show=base.would_show,
        cannot_show=base.cannot_show,
        refits=planned,
        flagged=None if getattr(test, "passed", None) is None else not bool(test.passed),
    )


def _reassignment_check(
    result: Any,
    *,
    estimand: str,
    seed: int,
    plan_only: bool,
    n_replicates: int | None,
    law: Any,
) -> LearnerCheck:
    """The reassignment plasmode, through :func:`~cleverly.validation.refute`."""
    from ._planned_refits import planned_refits
    from .refute import DEFAULT_OUTCOME_REPLICATES, refute, refute_refusal

    request: dict[str, Any] = {
        "estimand": estimand,
        "tests": ("reassignment",),
        "reassignment": law,
        "n_replicates": DEFAULT_OUTCOME_REPLICATES if n_replicates is None else int(n_replicates),
    }
    base = _reassignment_planned(0, "")
    refusal = refute_refusal(result, **request)
    if refusal is not None:
        return LearnerCheck(
            name="reassignment",
            status="refused",
            measured=base.measured,
            reading=f"Refused before any refit: {refusal.message()}",
            would_show=base.would_show,
            cannot_show=base.cannot_show,
        )
    plan = planned_refits(result, **request)
    planned = int(plan.total_refits)
    preparation = int(plan.tests[0].preparation)
    plans = (
        f"Plans {planned} refits and {preparation} learner fits to build the law "
        "(the propensity selection and the reference effect)."
    )
    if plan_only:
        return _reassignment_planned(planned, plans)
    report = refute(result, random_state=seed, **request)
    test = report.tests[0]
    values: dict[str, float] = {}
    for item in test.readings:
        values[f"reassignment_{item.name}"] = float(item.estimate)
        values[f"reassignment_{item.name}_lower"] = float(item.lower)
        values[f"reassignment_{item.name}_upper"] = float(item.upper)
    return LearnerCheck(
        name="reassignment",
        status="ran",
        measured=base.measured,
        reading=f"{plans.replace('Plans', 'Ran', 1)} {_opt_in_reading(test)}",
        would_show=base.would_show,
        cannot_show=base.cannot_show,
        refits=planned,
        values=values,
        # Fail-only: a confident fail flags, and nothing else does; never False.
        flagged=True if test.passed is False else None,
        detail=tuple(f"{label}: {value:.4g}" for label, value in test.extras),
    )
