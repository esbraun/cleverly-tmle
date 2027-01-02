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
- **Density coverage tests** (a continuous dose, X130 Part B) read the out-of-fold dose density:
  the global and local coverage tests of Zhao et al. (2021) on the probability integral
  transform, regressed on the full adjustment set. No refit.
- **Ratio balance** (a policy on a continuous dose, X130 Part B) reads each policy component's
  out-of-fold density ratio against the identity ``E[r h(A, W)] = E[h(d(A, W), W)]`` over
  bounded functions. No refit.
- **History test** (a longitudinal fit, X130 Part C) regresses each binary or categorical node
  mechanism's out-of-fold residual on a fixed basis of the node's history, against labels
  redrawn from the fitted mechanism. No refit.

On a longitudinal fit every check reads the pipeline per node; the longitudinal pieces live in
:mod:`cleverly.validation._learner_longitudinal`.

The pure statistics of the two dose checks live in :mod:`cleverly.validation._density_checks`.
The opt-in checks, the subsample ladder and the reassignment plasmode, run through
:func:`~cleverly.validation.refute`. Every check reports a confident fail or nothing: its
``flagged`` is ``True`` after a fail and ``None`` otherwise, never ``False``.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any, Final, Literal

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from .._cost_check import _user_stacklevel
from .._summary import Cell, Detail, Summary, SummaryTable, check_detail, note, vocabulary
from .._warnings import FitWarning, collected, muted, recording
from .._warnings import warn as _warn
from ..exceptions import CapabilityError
from ..learners._training_share import _TrainingShare, padding_record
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

#: The checks ``learners()`` runs when ``checks=None``, on every fit.
DEFAULT_CHECKS: Final = ("calibration", "overfit_gap", "drift", "swaps")

#: The dose checks ``checks=None`` adds on a fit of a continuous dose where each applies:
#: ``"density"`` where the fit stores a dose density, ``"ratio_balance"`` where it declares a
#: policy. Neither refits.
DOSE_CHECKS: Final = ("density", "ratio_balance")

#: The check ``checks=None`` adds on a longitudinal fit with an estimated binary or categorical
#: node mechanism. It does not refit.
HISTORY_CHECK: Final = "history"

#: Every check ``learners()`` knows, in report order. ``checks="all"`` runs the default checks,
#: the dose and history checks that apply, ``"subsample"`` and ``"reassignment"``.
ALL_CHECKS: Final = (*DEFAULT_CHECKS, *DOSE_CHECKS, HISTORY_CHECK, "subsample", "reassignment")

#: The order the root seed is split in. A check that joins draws after the ones before it, so
#: they keep their seeds: the dose checks after Part A's, then the history test, then the
#: reassignment check.
_SEED_ORDER: Final = (*DEFAULT_CHECKS, "subsample", *DOSE_CHECKS, HISTORY_CHECK, "reassignment")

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
        ``"density"``, ``"ratio_balance"``, ``"history"``, ``"subsample"`` or
        ``"reassignment"``.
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
        ``True`` when the check met its stated flag rule, and ``None`` otherwise or for a
        descriptive check. It is never ``False``, which would read as a learner that passed:
        every check reports a confident fail or nothing.
    detail : tuple of str
        More lines for ``summary(detail="full")``.
    refit_warnings : tuple of FitWarning
        The package warnings the check's refits raised, one record per distinct message with
        its count. The refits do not show them one by one: the call shows one warning per
        distinct issue at the end.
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
    refit_warnings: tuple[FitWarning, ...] = ()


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
    route : str or None
        On a conditional effect curve, the first line of the reading: which fit the checks read
        in its place (X130 Part D plan, sec. 1.2.4). ``None`` on any other fit.
    cost : str or None
        What the whole request's refits of the default learner library cost, priced before the
        first check ran; ``None`` when no refit uses the library.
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
    route: str | None = None
    cost: str | None = None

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
                    "yes" if check.flagged else "",
                ),
                Cell(check.refits, str(check.refits)),
            )
            for check in self.checks
        )
        table = SummaryTable(
            ("check", "status", "flagged", "refits"), rows, title=vocabulary.LEARNER_TABLE_TITLE
        )
        notes = [note("learner_route", self.route)] if self.route else []
        if self.cost:
            notes.append(note("learner_cost", self.cost))
        notes += [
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
        """Draw the drift ladder, the PIT histogram of each density, and the history p-values.

        The density check records a PIT histogram for every dose or node density it read,
        tested or not (an in-sample, weighted or few-cluster fit draws it with no test); each
        gets a panel after the drift ladder. When the history test ran, a last panel draws each
        node model's Bonferroni-adjusted p-value against 0.05.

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
        histograms = _pit_histograms(self)
        history = _history_pvalues(self)
        panels = (drift is not None) + len(histograms) + bool(history)
        if panels <= 1 and not histograms:
            fig, ax = plt.subplots(**kwargs)
            axes = [ax]
        else:
            fig, grid = plt.subplots(1, panels, squeeze=False, **kwargs)
            axes = list(grid[0])
        if history:
            ax = axes.pop()
            names = list(history)
            ax.barh(range(len(names)), [history[name] for name in names])
            ax.set_yticks(range(len(names)), names)
            ax.axvline(0.05, color="grey", linestyle=":", linewidth=0.8)
            ax.set_xlim(0.0, 1.0)
            ax.set_xlabel("adjusted p-value")
            ax.set_title("History test")
        if drift is None and not histograms:
            if history:
                return fig
            axes[0].text(0.5, 0.5, "drift did not run", ha="center")
            axes[0].set_axis_off()
            return fig
        if drift is not None:
            ax = axes.pop(0)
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
        for ax, (name, shares_) in zip(axes, histograms.items(), strict=True):
            edges = np.linspace(0.0, 1.0, len(shares_) + 1)
            ax.bar(edges[:-1], shares_, width=np.diff(edges), align="edge", edgecolor="white")
            ax.axhline(1.0 / len(shares_), color="grey", linestyle=":", linewidth=0.8)
            ax.set_xlabel("PIT value")
            ax.set_ylabel("share of rows")
            ax.set_title(f"PIT of {name}")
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


def _history_pvalues(assessment: LearnerAssessment) -> dict[str, float]:
    """The adjusted p-value of each node model the history test read, by name."""
    history = next(
        (c for c in assessment.checks if c.name == HISTORY_CHECK and c.status == "ran"), None
    )
    if history is None:
        return {}
    return {
        key.removeprefix("history_adjusted[")[:-1]: float(value)
        for key, value in history.values.items()
        if key.startswith("history_adjusted[")
    }


def _pit_histograms(assessment: LearnerAssessment) -> dict[str, list[float]]:
    """The PIT histogram shares the density check recorded, by density name."""
    density = next((c for c in assessment.checks if c.name == "density"), None)
    if density is None:
        return {}
    found: dict[str, dict[int, float]] = {}
    for key, value in density.values.items():
        if key.startswith("pit_bin_") and key.endswith("]"):
            index, name = key.removeprefix("pit_bin_").split("[", 1)
            found.setdefault(name[:-1], {})[int(index)] = float(value)
    return {name: [bins[k] for k in sorted(bins)] for name, bins in found.items()}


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
    from . import _learner_families as families
    from .refute import _bandless

    if families.is_continuous_survival(result):
        return families.cs_estimator(result)
    if families.is_blip(result):
        estimator = copy.copy(result.estimator)
        estimator.simultaneous = False
        return estimator
    if families.is_augmented_trial(result):
        return families.ATMLERefitter(result)
    estimator = _bandless(result)
    if getattr(estimator, "replicate_variance", None) == "refit":
        # Every refit reads only its point estimate against the fit's linearized design SE,
        # which the linearized route computes without the replicate refits (plan 1.2.7).
        estimator = copy.copy(estimator)
        estimator.replicate_variance = "linearized"
    return estimator


def _point_only_estimator(result: Any) -> Any:
    """The estimator of a refit read for its point, whose standard error no reading takes."""
    from ..interventions.learned import without_fold_covariance

    return without_fold_covariance(_base_estimator(result))


def _shared_estimator(result: Any, share: float, seed: int) -> Any:
    """A copy of the fit's estimator whose role learners train on ``share`` of their rows."""
    from ..learners.super_learner import resolve_learner
    from . import _learner_families as families
    from . import _learner_longitudinal as longitudinal

    if longitudinal.is_longitudinal(result):
        shared = longitudinal.shared_estimator(result, share, seed)
        panel_design = families.design_thinning(result.data)
        if panel_design is not None:
            # A replicate panel: each panel unit maps to its PSU (plan 1.2.7).
            _design_share(shared, panel_design, share, seed, 5)
        return shared

    if families.is_mediation(result):
        return families.mediation_shared_estimator(result, share, seed)
    if families.is_continuous_survival(result):
        return families.cs_shared_estimator(result, share, seed)
    if families.is_blip(result):
        return families.blip_shared_estimator(result, share, seed)
    if families.is_augmented_trial(result):
        return families.atmle_shared_estimator(result, share, seed)

    estimator = copy.copy(_point_only_estimator(result))
    outcome_task: _Task = "classification" if result.data.family == "binomial" else "regression"
    folds = int(getattr(estimator, "learner_folds", 5))
    original = {attr: getattr(estimator, attr, None) for attr, _ in _ROLE_TASKS}
    for (attr, secondary_task, fallback_attr), family in zip(
        _SECONDARY_ROLES, ("qr", "gr1", "gr2"), strict=True
    ):
        if hasattr(estimator, "reduced_families") and family not in estimator.reduced_families(
            result.data
        ):
            continue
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
    from . import _learner_families as families

    design = families.design_thinning(result.data)
    if design is not None:
        _design_share(estimator, design, share, seed, folds)
    return estimator


#: The two-phase design roles a share wraps beside the fit's roles (plan 1.2.7).
_DESIGN_ROLES: Final[tuple[tuple[str, _Task], ...]] = (
    ("sampling_learner", "classification"),
    ("phase_one_learner", "regression"),
)


def _design_share(estimator: Any, design: Any, share: float, seed: int, folds: int) -> None:
    """Make every share of ``estimator`` keep whole design units within the design strata.

    Each role fit of a design passes its rows as ``units``; the share maps them to the design
    unit (``unit_groups``) and keeps ``floor(share n_s)`` units of each stratum (plan 1.2.7).
    A two-phase fit's sampling and phase-one learners are wrapped too, and a replicate fit's
    refits read the linearized design SE (plan 3.3).
    """
    from ..learners.super_learner import resolve_learner

    if design.kind == "two_phase":
        for attr, task in _DESIGN_ROLES:
            if not hasattr(estimator, attr):
                continue
            setattr(
                estimator,
                attr,
                _TrainingShare(
                    resolve_learner(getattr(estimator, attr), task=task, n_folds=folds),
                    share=share,
                    seed=seed,
                    classification=task == "classification",
                ),
            )
    for wrapped in vars(estimator).values():
        if isinstance(wrapped, _TrainingShare):
            wrapped.unit_groups = design.groups
            wrapped.unit_strata = design.strata
    candidates = getattr(estimator, "treatment_candidates", None) or ()
    for entry in candidates:
        if isinstance(entry, _TrainingShare):
            entry.unit_groups = design.groups
            entry.unit_strata = design.strata
    if getattr(estimator, "replicate_variance", None) == "refit":
        estimator.replicate_variance = "linearized"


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
    from ..learners.crossfit import _FitSplits
    from . import _learner_families as families

    if families.is_mediation(result):
        # One split, reused, so a refit on the fit's rows repeats the fit.
        return {"frozen_folds": result.nuisance.folds}
    if families.is_continuous_survival(result):
        return families.cs_frozen_options(result)
    if families.is_blip(result):
        return families.blip_frozen_options(result)
    if families.is_augmented_trial(result):
        return {}
    repeats = getattr(result, "_repeats", None) or ()
    if not repeats:
        return {}
    return {
        "frozen_folds": _FitSplits(repeat.folds for repeat in repeats),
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


def _unit_se(result: Any, estimand: str) -> float:
    """The SE every refit reading is measured in: the fit's linearized design SE (plan 2.7).

    Every refit runs the linearized route, so on a ``replicate_variance="refit"`` fit, whose
    reported variance is the refitted replicate variance, the unit is the linearized replicate
    variance of the fit's own curve, the variance a share-1 refit reproduces. Any other fit's
    ``plugin_std_error`` is that SE already.
    """
    estimate = result[estimand]
    record = getattr(estimate, "replicate", None)
    if record is not None and record.route == "refit":
        from ..inference.replicate import with_linearized

        return float(with_linearized(estimate, record.design).plugin_std_error)
    return float(estimate.plugin_std_error)


def _value(refitted: Any, estimand: str) -> tuple[float, float] | None:
    """The refit's estimate and SE, both on the inference scale."""
    estimate = refitted[estimand]
    psi, se = _point(estimate), float(estimate.plugin_std_error)
    if not (np.isfinite(psi) and np.isfinite(se)):
        return None
    return psi, se


def _predictions(refitted: Any) -> dict[str, np.ndarray]:
    """The first draw's out-of-fold predictions, per nuisance."""
    from . import _learner_longitudinal as longitudinal

    if longitudinal.is_longitudinal(refitted):
        return longitudinal.predictions(refitted)
    from . import _learner_families as families

    if families.is_mediation(refitted):
        return families.mediation_predictions(refitted)
    if families.is_continuous_survival(refitted):
        return families.cs_predictions(refitted)
    if families.is_augmented_trial(refitted):
        return families.atmle_predictions(refitted)
    if families.is_blip(refitted):
        return {
            f"node {node.time}: {name}": values
            for node, fit in zip(refitted.config.nodes, refitted._node_fits, strict=True)
            for name, values in longitudinal.predictions(fit).items()
        }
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
    if getattr(nuisance, "treatment_observation", None) is not None:
        found["treatment_observation"] = np.asarray(
            nuisance.treatment_observation, dtype=float
        ).reshape(-1)
    if getattr(nuisance, "intermediate", None) is not None:
        found["intermediate"] = np.asarray(nuisance.intermediate, dtype=float).reshape(-1)
    data = getattr(refitted, "data", None)
    if data is not None and not bool(getattr(data, "has_arms", True)):
        found.update(_dose_predictions(data, nuisance))
    return found


def _log_positive(values: Any) -> np.ndarray:
    """``log`` of positive values, ``NaN`` elsewhere (a zero ratio off a component's rows)."""
    array = np.asarray(values, dtype=float).reshape(-1)
    out = np.full(array.shape, np.nan)
    positive = array > 0
    out[positive] = np.log(array[positive])
    return out


def component_label(policies: Any, component: int) -> str:
    """The report label of one policy component: the policy's name, with its branch if any."""
    names = tuple(policies.names)
    if policies.n_components == len(names):
        return str(names[component])
    mixing = getattr(policies, "mixing", None)
    if mixing is not None:
        owner = int(np.argmax(np.asarray(mixing)[:, component] > 0))
        return f"{names[owner]} [component {component}]"
    return f"component {component}"


def _dose_predictions(data: Any, nuisance: Any) -> dict[str, np.ndarray]:
    """The log density at the observed dose and each component's log ratio, on a dose fit.

    Read on the log scale, so the largest ratios do not dominate the RMS change; a zero ratio
    (the rows off a fold-average component) reads ``NaN`` and is skipped.
    """
    found: dict[str, np.ndarray] = {}
    density = getattr(nuisance, "density", None)
    if density is not None and data.treatment_kind == "continuous":
        found["log density"] = _log_positive(density.density_at(data.treatment))
    policies = getattr(nuisance, "policies", None)
    if policies is None:
        return found
    joint = getattr(policies, "joint", None)
    components = getattr(data, "treatment_components", None)
    if joint is not None and components is not None:
        for k, name in enumerate(data.component_names):
            factor = joint.densities.get(name)
            if factor is not None:
                found[f"log density[{name}]"] = _log_positive(
                    factor.density_at(np.asarray(components, dtype=float)[:, k])
                )
    ratio = np.asarray(policies.ratio, dtype=float)
    for c in range(ratio.shape[1]):
        found[f"log ratio[{component_label(policies, c)}]"] = _log_positive(ratio[:, c])
    return found


# ------------------------------------------------------------------ the checks


def _reference_words(member: Any) -> str:
    """How a member's p-value was computed, as the check's line prints it."""
    if member.reference is None:
        return ""
    return vocabulary.WEIGHT_BY[member.reference].format(draws=f"{member.draws or 0:,}")


def _is_family_fit(result: Any) -> bool:
    """A mediation, continuous-time or augmented-trial fit, whose report is its family's own."""
    from . import _learner_families as families

    return bool(
        families.is_mediation(result)
        or families.is_continuous_survival(result)
        or families.is_continuous_longitudinal(result)
        or families.is_augmented_trial(result)
    )


def _nuisance_report(result: Any) -> Any:
    """The fit's nuisance report: the point fit's slopes and risks, or a family fit's own.

    A point fit's report skips the inverse-weight reading (it builds the members' eligibility,
    so the family size stays right, and runs no statistic, draw or seed resolution); the
    calibration check reads the members from the cached facade answer instead.
    """
    from . import _learner_families as families
    from .nuisance import _nuisance_diagnostics

    if families.is_mediation(result):
        from ..estimators._mediation_assessment import mediation_nuisance_report

        return mediation_nuisance_report(result)
    if families.is_continuous_survival(result):
        return families.cs_propensity_report(result)
    if families.is_continuous_longitudinal(result):
        return families.cl_propensity_report(result)
    if families.is_augmented_trial(result):
        return families.atmle_nuisance_report(result)
    return _nuisance_diagnostics(result, weight_reading=False)


def _family_tested(result: Any) -> tuple[Any, tuple[Any, ...], list[str]]:
    """A family fit's report, its tested slopes and the lines naming the slopes it omits.

    The mediation family adds the tested slopes of its static pseudo-regressions (X130
    plan 2.3).
    """
    from . import _learner_families as families

    report = _nuisance_report(result)
    tested = tuple(report._calibration_tested)
    lines: list[str] = []
    if families.is_mediation(result):
        pseudo, lines = families.mediation_pseudo_reports(result)
        tested = (*tested, *(model for model in pseudo if _has_slope(model)))
    elif families.is_continuous_survival(result):
        lines = [families.CS_HAZARD_OMISSION, families.CS_REMAINDER]
    elif families.is_continuous_longitudinal(result):
        lines = [families.CL_INTENSITY_OMISSION]
    return report, tested, list(lines)


def _family_has_members(result: Any) -> bool:
    """A family fit whose inverse-weight members are read (X132 Part C)."""
    from . import _learner_families as families

    return bool(
        families.is_augmented_trial(result)
        or families.is_mediation(result)
        or families.is_continuous_survival(result)
        or families.is_continuous_longitudinal(result)
    )


def _has_slope(model: Any) -> bool:
    slope = model.metrics.get("calibration_slope")
    se = model.metrics.get("calibration_slope_se")
    return slope is not None and se is not None and bool(np.isfinite(slope) and np.isfinite(se))


def _calibration_check(result: Any, estimand: str | None = None) -> LearnerCheck:
    from . import _learner_families as families
    from . import _learner_longitudinal as longitudinal
    from .nuisance import _calibration_parts, _critical_value

    names: list[str]
    members: tuple[Any, ...] = ()
    pseudo_lines: list[str] = []
    if longitudinal.is_longitudinal(result):
        # The members are read from the cached facade answer (X132 Part B), as a point fit's
        # are, so this check and nuisance_models() print the same redraw p-values; they join
        # the tested slopes in one family.
        cached = result.diagnostics.nuisance_models()
        tested_list, names = longitudinal.calibration_reports(result, cached)
        tested = tuple(tested_list)
        evaluation = "in_sample" if longitudinal.in_sample(result) else "out_of_fold"
        reading_ = cached.weight_calibration
        members = () if reading_ is None else reading_.tests
        family = len(tested) if reading_ is None else reading_.family_size
    elif families.is_blip(result):
        from ._weight_longitudinal import blip_weight_reading

        tested_list, names, pseudo_lines = families.blip_calibration_reports(result)
        tested = tuple(tested_list)
        evaluation = (
            "in_sample"
            if all(longitudinal.in_sample(fit) for fit in result._node_fits.slim)
            else "out_of_fold"
        )
        # The node fits' members and the pre-node retention's join the slopes in one family
        # (X132 Part B), so the retention is tested here, as members.
        reading_ = blip_weight_reading(result)
        members = reading_.tests
        family = reading_.family_size
        pseudo_lines = [
            families.BLIP_RETENTION_MEMBERS if line == families.BLIP_RETENTION_OMISSION else line
            for line in pseudo_lines
        ]
    else:
        # A point fit reads the cached facade answer, so this check, run_all and
        # validate_result share one reading and print the same redraw p-values, on an
        # unseeded fit too. A family fit's members are read by family_weight_reading,
        # cached on the fit in the same way.
        family_fit = _is_family_fit(result)
        if family_fit:
            report, tested, pseudo_lines = _family_tested(result)
        else:
            report = result.diagnostics.nuisance_models()
            tested = report._calibration_tested
        names = [model.name for model in tested]
        evaluation = report.evaluation
        if family_fit and _family_has_members(result):
            # The family's members join its slopes (X132 Part C), read from the cached
            # answer, so this check and inverse_weight_calibration share their p-values.
            from ._weight_families import family_weight_reading

            reading_ = family_weight_reading(result)
            members = reading_.tests
            family = reading_.family_size
        elif family_fit:
            family = len(tested)
        else:
            family = report._family_size
            reading_ = report.weight_calibration
            members = () if reading_ is None else reading_.tests
    values: dict[str, float] = {"family_size": float(family)}
    lines: list[str] = []
    found = False
    for model, display in zip(tested, names, strict=True):
        slope = float(model.metrics["calibration_slope"])
        se = float(model.metrics["calibration_slope_se"])
        half = _critical_value(family) * se
        values[f"{display}_slope"] = slope
        values[f"{display}_slope_se"] = se
        parts = _calibration_parts(model, family)
        # The shared rule gates at 0 for the propensity's low-AUC note; here an interval
        # wholly below 0, predictions that move against what they predict, is a finding too.
        reversed_ = slope + half < 0.0
        found = found or parts is not None or reversed_
        lines.append(
            f"{display}: slope {slope:.3f} (interval {slope - half:.3f} to {slope + half:.3f})"
            + (
                " - a finding"
                if parts is not None
                else " - a finding: the predictions move against what they predict"
                if reversed_
                else ""
            )
        )
    for member in members:
        if not member.tested:
            continue
        values[f"{member.name}_iw_wald"] = member.statistic
        values[f"{member.name}_iw_df"] = float(member.df)
        values[f"{member.name}_iw_p"] = member.p_value
        values[f"{member.name}_iw_draws"] = (
            float("nan") if member.draws is None else float(member.draws)
        )
        found = found or member.finding
        lines.append(
            f"{member.name} inverse weights: "
            + (
                f"Wald {member.statistic:.1f} on {member.df} groups, "
                f"p {member.p_value:.2g}{_reference_words(member)}"
                if member.omission is None
                else f"no statistic ({member.omission})"
            )
            + (" - a finding" if member.finding else "")
        )
    if not family:
        reading = (
            "No model was tested: the predictions are in sample, or no model carries a slope."
            if evaluation == "in_sample"
            else "No model carries a tested slope."
        )
    else:
        reading = f"{family} tested model(s), Bonferroni family: " + "; ".join(lines) + "."
    detail: tuple[str, ...] = ()
    if pseudo_lines:
        reading += " " + " ".join(pseudo_lines)
    if longitudinal.is_longitudinal(result):
        alias = estimand if estimand is not None else longitudinal.default_estimand(result)
        reading += " " + " ".join(longitudinal.calibration_lines(result, alias))
        detail = tuple(longitudinal.stagewise_lines(result))
    return LearnerCheck(
        name="calibration",
        status="ran",
        measured=(
            "The calibration slope of each out-of-fold model, a recalibration of the label or "
            "outcome on the prediction with one intercept per fold, and the inverse-weight "
            "calibration of each score the estimator divides by, a Wald test of the binned "
            "moments of the level's indicator over the score, referred to redraws of the "
            "indicator from the score (the chi-square reference on a clustered fit or above "
            "the redraw cap), all in one Bonferroni family."
        ),
        reading=reading,
        would_show=(
            "A slope whose interval excludes 1 and lies above 0 says the predictions are more "
            "extreme or more moderate than the outcomes they predict; one wholly below 0 says "
            "they move against them. An interval that reaches 0 shows no detectable signal and "
            "is no finding. An inverse-weight finding says one over the score is not "
            "calibrated within groups of the score, weighted where the weights are largest."
        ),
        cannot_show=(
            "A slope of 1 and calibrated inverse weights are necessary, not sufficient: a "
            "learner can be calibrated and still be the wrong function of the covariates, or "
            "too slow for the estimator's rate."
        ),
        values=values,
        flagged=True if family and found else None,
        detail=detail,
    )


def _risk(report: Any) -> dict[str, float]:
    risks: dict[str, float] = {}
    for model in report.models:
        metric = "mse" if model.kind == "conditional mean" else "log_loss"
        value = model.metrics.get(metric)
        if value is not None and np.isfinite(value):
            risks[model.name] = float(value)
    return risks


def _fit_risks(result: Any) -> dict[str, float]:
    """Each nuisance model's loss; a blip projection's by node."""
    from . import _learner_families as families

    if families.is_blip(result):
        from . import _learner_longitudinal as longitudinal

        return {
            f"node {node.time}: {name}": value
            for node, fit in zip(result.config.nodes, result._node_fits, strict=True)
            for name, value in longitudinal.risks(fit).items()
        }
    return _risk(_nuisance_report(result))


_GAP_WOULD_SHOW: Final = (
    "A large gap says the in-sample version of this pipeline depends on how the learners "
    "fit their own training rows, the empirical-process (Donsker) failure that an "
    "in-sample fit needs to rule out."
)
_GAP_CANNOT_SHOW: Final = (
    "No verdict: a small gap does not show that the cross-fitted estimate is unbiased."
)


def _longitudinal_gap_check(result: Any, estimand: str, seed: int, plan_only: bool) -> LearnerCheck:
    """The overfit gap on a longitudinal fit: one refit at the other fold count, its per-node
    risk ratios, and R-C6 for a refit the estimator refuses before any learner."""
    from . import _learner_longitudinal as longitudinal

    estimator, other = longitudinal.gap_estimator(result)
    measured = (
        f"One {other} refit with the same learners: the estimate gap (in sample minus "
        "cross-fitted) in units of the fit's SE, and each node model's in-sample to "
        "out-of-fold risk ratio."
    )
    refusal = longitudinal.preflight(estimator, result.data)
    if refusal is not None:
        return LearnerCheck(
            name="overfit_gap",
            status="refused",
            measured=measured,
            reading=f"Refused before any refit: {refusal}",
            would_show=_GAP_WOULD_SHOW,
            cannot_show=_GAP_CANNOT_SHOW,
        )
    if plan_only:
        return LearnerCheck(
            name="overfit_gap",
            status="planned",
            measured=f"One {other} refit with the same learners.",
            reading=f"Plans 1 refit ({other}, n_folds={estimator.n_folds}).",
            would_show="",
            cannot_show="",
            refits=1,
            values={"refit_folds": float(estimator.n_folds)},
        )
    repeats = getattr(result, "_repeats", None) or ()
    options = {"frozen_seeds": [repeats[0].seed]} if repeats and repeats[0].seed is not None else {}
    fit_seed = _fit_seed(result)
    refitted = _refit(
        result, estimator, seed=seed if fit_seed is None else fit_seed, options=options, replicate=0
    )
    if isinstance(refitted, ReplicationFailure):
        return LearnerCheck(
            name="overfit_gap",
            status="failed",
            measured=measured,
            reading=f"The {other} refit failed: {refitted.error_type}: {refitted.message}",
            would_show=_GAP_WOULD_SHOW,
            cannot_show=_GAP_CANNOT_SHOW,
            refits=1,
        )
    original = result[estimand]
    se = _unit_se(result, estimand)
    in_sample = longitudinal.in_sample(result)
    other_value = float(refitted[estimand].psi)
    psi_in, psi_cf = (
        (float(original.psi), other_value) if in_sample else (other_value, float(original.psi))
    )
    point_other = _point(refitted[estimand])
    point_in, point_cf = (
        (_point(original), point_other) if in_sample else (point_other, _point(original))
    )
    gap = (point_in - point_cf) / se
    risk_first, risk_second = longitudinal.risks(result), longitudinal.risks(refitted)
    risk_in, risk_cf = (risk_first, risk_second) if in_sample else (risk_second, risk_first)
    values = {"gap_se": gap, "estimate_in_sample": psi_in, "estimate_cross_fitted": psi_cf}
    ratios: list[tuple[float, str]] = []
    for name in risk_cf:
        if name in risk_in and risk_cf[name] > 0:
            ratio = risk_in[name] / risk_cf[name]
            values[f"{name}_risk_ratio"] = ratio
            ratios.append((ratio, name))
    ratios.sort(key=lambda item: abs(math.log(item[0])) if item[0] > 0 else math.inf, reverse=True)
    reading = f"Estimate gap {gap:+.2f} SE (in sample {psi_in:.4g}, cross-fitted {psi_cf:.4g})."
    if ratios:
        reading += (
            " The five risk ratios farthest from 1 (in sample to out of fold): "
            + ", ".join(f"{name} {ratio:.3f}" for ratio, name in ratios[:5])
            + "."
        )
    return LearnerCheck(
        name="overfit_gap",
        status="ran",
        measured=measured,
        reading=reading,
        would_show=_GAP_WOULD_SHOW,
        cannot_show=_GAP_CANNOT_SHOW,
        refits=1,
        values=values,
        detail=tuple(f"{name}: risk ratio {ratio:.4f}" for ratio, name in ratios),
    )


def _point_gap_estimator(result: Any) -> tuple[Any, str, dict[str, Any]]:
    """The overfit gap's refit on a point fit: the estimator in the other fitting mode, the
    mode's name, and the refit options (the fit's first repeat seed)."""
    from ..learners.crossfit import resolve_n_folds
    from . import _learner_families as families

    estimator = copy.copy(_point_only_estimator(result))
    in_sample = _is_in_sample(result)
    if families.is_blip(result):
        # A blip projection's split is its n_folds alone: one fold is in sample.
        estimator.n_folds = (
            resolve_n_folds(5, result.data.n, cluster=result.data.cluster) if (in_sample) else 1
        )
        other = "cross-fitted" if in_sample else "in-sample"
    elif families.is_augmented_trial(result):
        estimator.single = not in_sample
        other = "cross-fitted" if in_sample else "in-sample"
    elif in_sample:
        estimator.cross_fit = True
        estimator._exempt_fold_floor = True  # the gap reads held-out losses, and no interval
        if getattr(estimator, "n_folds", None) is None:
            # A cluster is atomic, so the refit's folds are capped at the cluster count.
            estimator.n_folds = resolve_n_folds(5, result.data.n, cluster=result.data.cluster)
        other = "cross-fitted"
    else:
        estimator.cross_fit = False
        # A fit on given splits keeps them, and one fit in sample has none.
        estimator._frozen_folds = estimator._frozen_seeds = None
        if getattr(estimator, "split_plan", None) is not None:
            estimator.split_plan = None
        if hasattr(estimator, "cv_evaluation"):
            estimator.cv_evaluation = False
        if getattr(estimator, "targeting_scheme", "pooled") == "fold":
            estimator.targeting_scheme = "pooled"
        if getattr(estimator, "repeats", 1) != 1:
            # Repeats combine independent splits, and an in-sample fit has none: the gap reads
            # one in-sample fit against the fit's repeat aggregate.
            estimator.repeats = 1
        other = "in-sample"
    repeats = getattr(result, "_repeats", None) or ()
    options = {"frozen_seeds": [repeats[0].seed]} if repeats and repeats[0].seed is not None else {}
    return estimator, other, options


def _overfit_gap_check(result: Any, estimand: str, seed: int, plan_only: bool) -> LearnerCheck:
    from . import _learner_longitudinal as longitudinal

    if longitudinal.is_longitudinal(result):
        return _longitudinal_gap_check(result, estimand, seed, plan_only)
    from . import _learner_families as families

    if families.is_augmented_trial(result) and result.fit.form == "cv":
        return LearnerCheck(
            name="overfit_gap",
            status="refused",
            measured="One in-sample refit with the same learners.",
            reading=families.ATMLE_CV_GAP,
            would_show="",
            cannot_show="",
        )
    if families.is_continuous_survival(result):
        text = families.cs_gap_refusal(result)
        if text is not None:
            return LearnerCheck(
                name="overfit_gap",
                status="refused",
                measured="One in-sample refit with the same learners.",
                reading=text,
                would_show="",
                cannot_show="",
            )
    estimator, other, options = _point_gap_estimator(result)
    in_sample = _is_in_sample(result)
    fit_seed = _fit_seed(result)
    # A cross-fitted refit the estimator refuses on this data (a continuous outcome without
    # a declared q_bounds) is a refusal known before any refit, not a failure.
    scale_refusal = getattr(estimator, "_outcome_scale_refusal", None)
    refusal = (
        scale_refusal(result.data)
        if scale_refusal is not None and getattr(estimator, "cross_fit", False)
        else None
    )
    refusal_text = None if refusal is None else f"Refused before any refit: {refusal.message()}"
    if refusal is None:
        # Any other refusal the estimator meets before its first learner on the other mode
        # (the X53 refusal of a cross-fitted dose fit with missing outcomes, an in-sample-only
        # missing treatment): the chain refit() and replayability read.
        configuration = getattr(estimator, "_refit_configuration_refusal", None)
        refusal = None if configuration is None else configuration(result.data)
        if refusal is not None:
            refusal_text = (
                f"Refused before any refit: the {other} refit is refused by the estimator: "
                f"{refusal.message()}"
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
            reading=str(refusal_text),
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
    se = _unit_se(result, estimand)
    psi_in, psi_cf = (
        (float(original.psi), other_value) if in_sample else (other_value, float(original.psi))
    )
    # The gap in SE units reads both estimates on the SE's own scale (log for a ratio).
    point_other = _point(refitted[estimand])
    point_in, point_cf = (
        (_point(original), point_other) if in_sample else (point_other, _point(original))
    )
    gap = (point_in - point_cf) / se
    risk_first, risk_second = _fit_risks(result), _fit_risks(refitted)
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
    from . import _learner_families as families

    design = families.design_thinning(result.data)
    # A share at which some design stratum keeps no unit runs no refit (plan 1.2.7).
    omitted = {} if design is None else families.design_preflight(design, DRIFT_SHARES)
    shares = tuple(share for share in DRIFT_SHARES if share not in omitted)
    omission = (
        "; ".join(omitted.values())
        + (
            "; drift reads share "
            + ", ".join(str(Fraction(x).limit_denominator(64)) for x in shares)
            + " only."
            if shares
            else "."
        )
        if omitted
        else ""
    )
    if not shares:
        return LearnerCheck(
            name="drift",
            status="refused",
            measured=measured,
            reading=f"Refused before any refit: {omission}",
            would_show=would_show,
            cannot_show=DRIFT_BLIND_SPOT,
        )
    if plan_only:
        unseeded = _fit_seed(result) is None
        return LearnerCheck(
            name="drift",
            status="planned",
            measured=measured,
            reading=(
                f"Plans {len(shares) * DRIFT_START_DRAWS} to {len(shares) * DRIFT_MAX_DRAWS} "
                f"refits, stopping when the Delta({shares[0]:g}) interval is "
                f"{DRIFT_TARGET_WIDTH} SE wide or less"
                + (
                    ", plus 1 reference refit, since the fit set no random_state."
                    if unseeded
                    else "."
                )
                + (f" {omission}" if omission else "")
            ),
            would_show=would_show,
            cannot_show=DRIFT_BLIND_SPOT,
            # An unseeded fit adds one full-share reference refit.
            refits=len(shares) * DRIFT_MAX_DRAWS + unseeded,
        )
    original = result[estimand]
    psi1, se = _point(original), _unit_se(result, estimand)
    options = _frozen_options(result)
    rng = np.random.default_rng(seed)
    # Every share refit repeats the fit's own draws, so only the share draw varies. An unseeded
    # fit cannot be repeated: a share-1 refit at one fixed seed becomes the reference instead.
    fit_seed = _fit_seed(result)
    refit_seed = int(rng.integers(0, 2**31 - 1)) if fit_seed is None else fit_seed
    reference_refits = 0
    if fit_seed is None:
        baseline = _refit(
            result, _point_only_estimator(result), seed=refit_seed, options=options, replicate=0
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
    thinned: list[bool] = []
    refits = 0

    def run(share: float, count: int) -> None:
        nonlocal refits
        for _ in range(count):
            share_seed = int(rng.integers(0, 2**31 - 1))
            estimator = _shared_estimator(result, share, share_seed)
            with padding_record() as record:
                refitted = _refit(
                    result, estimator, seed=refit_seed, options=options, replicate=refits
                )
            thinned.extend(record)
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
                    both = np.isfinite(predicted) & np.isfinite(base)
                    if both.any():
                        movement[share].setdefault(name, []).append(
                            float(np.sqrt(np.mean((predicted[both] - base[both]) ** 2)))
                        )

    for share in shares:
        run(share, DRIFT_START_DRAWS)
    while True:
        half_draws = draws[shares[0]]
        if len(half_draws) >= 2:
            _, half, _ = _interval(half_draws, psi1 / se)
            if half <= DRIFT_TARGET_WIDTH:
                break
        if (
            all(len(draws[share]) + 0 >= DRIFT_MAX_DRAWS for share in shares)
            or refits >= len(shares) * DRIFT_MAX_DRAWS
        ):
            break
        for share in shares:
            run(share, min(DRIFT_START_DRAWS, DRIFT_MAX_DRAWS - len(draws[share])))
    if any(len(draws[share]) < 2 for share in shares):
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
    for share in shares:
        delta, half, sd = _interval(draws[share], psi1 / se)
        values[f"delta_{share:g}"] = delta
        values[f"halfwidth_{share:g}"] = half
        values[f"draws_{share:g}"] = float(len(draws[share]))
        values[f"draw_sd_{share:g}"] = sd
    if "delta_0.5" not in values:
        # Only a smaller share ran; the preflight omitted 1/2, which floor rounding never does
        # while it keeps 1/4, so this branch is unreachable and kept as hardening.
        return LearnerCheck(
            name="drift",
            status="refused",
            measured=measured,
            reading=f"Refused before any refit: {omission}",
            would_show=would_show,
            cannot_show=DRIFT_BLIND_SPOT,
            refits=refits,
        )
    delta_half, hw = values["delta_0.5"], values["halfwidth_0.5"]
    quarter = "delta_0.25" in values
    delta_quarter = values.get("delta_0.25", float("nan"))
    hw_quarter = values.get("halfwidth_0.25", float("nan"))
    values["extrapolated_remainder_b_half"] = delta_half / (math.sqrt(2.0) - 1.0)
    reading = (
        f"Delta(1/2) = {delta_half:+.3f} SE (95% half-width {hw:.3f}, "
        f"{len(draws[0.5])} draws)"
        + (
            f", Delta(1/4) = {delta_quarter:+.3f} SE (half-width "
            f"{hw_quarter:.3f}, {len(draws[0.25])} draws). "
            if quarter
            else f". {omission} "
        )
        + f"At a rate n^-1/2 the remainder at this n would be about "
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
    if quarter and abs(delta_half) > hw and abs(delta_quarter) > hw_quarter:
        rate, sentence = implied_rate(delta_quarter / delta_half)
        if rate is not None:
            values["implied_rate_b"] = rate
        detail.append(sentence)
    for share in shares:
        moved = ", ".join(
            f"{name} {np.mean(values_):.3g}" for name, values_ in movement[share].items()
        )
        if moved:
            detail.append(f"RMS change of out-of-fold predictions at f = {share:g}: {moved}.")
    method = str(getattr(result, "fitted_method", "tmle"))
    if method == "collaborative_tmle":
        detail.append(_ctmle_share_sentence(result.estimator))
    elif method == "drtmle" and result.solved_corrections:
        detail.append(
            "DRTMLE: the share applies to the outcome and treatment learners; the secondary "
            "regressions rerun on all rows as part of the targeting."
        )
    from . import _learner_families as families
    from . import _learner_longitudinal as longitudinal

    if families.is_continuous_survival(result):
        detail.append(families.CS_DRIFT_SELECTION_LINE)
    if longitudinal.is_longitudinal(result):
        detail.extend(longitudinal.drift_lines(result, thinned))
        values["padded_share_fits"] = float(sum(thinned))
        values["unit_thinned_share_fits"] = float(len(thinned))
        thinned = []
    if _is_in_sample(result):
        detail.append(
            "In sample: the training rows are the evaluation rows, so the drift mixes the "
            "remainder with the change of the in-sample empirical-process term. Read the "
            "overfit gap."
        )
    if failures:
        detail.append(f"{len(failures)} of {refits} share refits failed.")
    if design is not None:
        detail.extend(design.lines)
        detail.extend(
            f"The realized share: {families.realized_share_line(design, share)}."
            for share in shares
        )
        thinned = []
    if thinned and families.is_augmented_trial(result):
        detail.append(
            families.ATMLE_SHARE_LINE
            + (
                f" {sum(thinned)} of {len(thinned)} share fits were padded to keep a class."
                if any(thinned)
                else ""
            )
        )
        values["padded_share_fits"] = float(sum(thinned))
        values["unit_thinned_share_fits"] = float(len(thinned))
        thinned = []
    if thinned:
        detail.append(
            "The dose mechanism's fits drew whole units (whole clusters on a clustered fit), "
            "each kept with probability f, so every fit of one refit keeps or drops a unit "
            "alike"
            + (
                f"; {sum(thinned)} of {len(thinned)} share fits were padded to keep a class."
                if any(thinned)
                else "."
            )
        )
        values["padded_share_fits"] = float(sum(thinned))
        values["unit_thinned_share_fits"] = float(len(thinned))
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


def _is_in_sample(result: Any) -> bool:
    """Whether the fit's nuisances were fitted in sample."""
    from . import _learner_longitudinal as longitudinal

    if longitudinal.is_longitudinal(result):
        return longitudinal.in_sample(result)
    from . import _learner_families as families

    if families.is_continuous_survival(result):
        return not bool(result.record.cross_fitted)
    if families.is_blip(result):
        return bool(result.folds.is_single)
    if families.is_augmented_trial(result):
        return bool(result.fit.folds.is_single)
    return bool(result.nuisance.folds.is_single)


def _same_learner(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if type(left) is not type(right):
        return False
    try:
        return bool(left.get_params(deep=False) == right.get_params(deep=False))
    except Exception:  # pragma: no cover - a learner without comparable parameters
        return False


def swap_seeds(seed: int) -> list[int]:
    """The swaps' refit seeds, drawn from the check's seed."""
    return [int(s) for s in np.random.default_rng(seed).integers(0, 2**31 - 1, size=SWAP_SEEDS)]


def _default_alternatives(estimator: Any, route: str | None = None) -> dict[str, Any]:
    """The default swap sets: the default library and the parametric GLM, each where it differs.

    On the classifier policy-ratio route the unpenalized GLM cannot classify the stacked design
    wherever the exact ratio is zero (the policy's step columns separate the observed and the
    policy rows), so the parametric set takes a penalized logistic treatment classifier there,
    as the route's own guidance advises.
    """
    from sklearn.linear_model import LogisticRegression

    from ..learners import GLM

    roles = [getattr(estimator, attr, None) for attr in ("outcome_learner", "treatment_learner")]
    found: dict[str, Any] = {}
    if not all(role is None for role in roles):
        found["default library"] = None
    if route == "classifier":
        parametric: Any = {"outcome": GLM(), "treatment": LogisticRegression(max_iter=1000)}
        if not (
            _same_learner(roles[0], parametric["outcome"])
            and _same_learner(roles[1], parametric["treatment"])
        ):
            found["GLM"] = parametric
    elif not all(_same_learner(role, GLM()) for role in roles):
        found["GLM"] = GLM()
    return found


def _swapped_estimator(result: Any, learner: Any) -> Any:
    from . import _learner_families as families

    estimator = copy.copy(_base_estimator(result))
    choices = learner if isinstance(learner, Mapping) else None
    roles = (
        tuple(attr for attr, _ in families.MEDIATION_ROLES)
        if families.is_mediation(result)
        else tuple(attr for attr, _ in families.ATMLE_ROLES)
        if families.is_augmented_trial(result) and choices is not None
        else ("outcome_learner", "treatment_learner")
    )
    for attr in roles:
        if not hasattr(estimator, attr):
            continue
        if choices is None:
            setattr(estimator, attr, learner)
        elif attr.removesuffix("_learner") in choices or attr in choices:
            setattr(estimator, attr, choices.get(attr, choices.get(attr.removesuffix("_learner"))))
    return estimator


#: The declarations only one policy-ratio route reads, by the route that ignores them.
_UNREAD_ON_ROUTE: Final = {"classifier": "bin_design", "density": "policy_steps"}


def _treatment_alternative(learner: Any) -> Any:
    """The treatment learner an alternative sets, or ``None`` when it leaves the fit's."""
    if isinstance(learner, Mapping):
        return learner.get("treatment_learner", learner.get("treatment"))
    return learner


def _route_refusal(estimator: Any, data: Any) -> Any:
    """The estimator's refusal of its policy-ratio route on ``data``, or ``None``.

    On a route the user requested, the route is resolved again with the swapped learner, so a
    setting only the other route reads is refused as the estimator refuses it; a resolved route
    is returned as recorded and refuses nothing.
    """
    from ..exceptions import CleverlyError

    route = getattr(estimator, "ratio_route", None)
    if route is None or not getattr(estimator, "policies", None):
        return None
    try:
        route(data)
    except CleverlyError as error:
        return error.refusal
    return None


def _is_table_free(learner: Any) -> bool:
    from ..learners.pooled_hazard import is_table_free

    return is_table_free(learner)


def _route_sentences(result: Any, chosen: Mapping[str, Any]) -> list[str]:
    """The route the swaps refit on, and each alternative declaration that route ignores.

    A swap reads "this learner in the fit's pipeline", so it refits on the fit's resolved
    policy-ratio route (X130 Part B plan, sec. 2.1); a declaration only the other route reads
    is named rather than silently ignored.
    """
    route = getattr(getattr(result, "config", None), "ratio_route", None)
    if route is None:
        return []
    lines = [f"The swaps refit on the fit's policy-ratio route, {route.describe()}."]
    unread = _UNREAD_ON_ROUTE.get(str(route.route))
    for name, learner in chosen.items():
        treatment = _treatment_alternative(learner)
        if route.route == "classifier" and _is_table_free(treatment):
            lines.append(
                f"{name} is a table-free hazard learner, PooledHazardLogistic, which the "
                "classifier route fits as a plain logistic regression."
            )
            continue
        if unread is not None and getattr(treatment, unread, None) is not None:
            lines.append(
                f"{name} declares {unread}={getattr(treatment, unread)!r}, which the "
                f"{route.route} route does not read."
            )
    return lines


@dataclass(frozen=True)
class _SwapSets:
    """The swaps' learner sets, built before any refit: priced by the plan, refitted by the run.

    Parameters
    ----------
    chosen : dict of str to Any
        The alternatives by name, as the user or the default set gives them.
    sets : dict of str to Any
        The estimator of each set, ``"baseline"`` first.
    serves : dict of str to list of str
        On a longitudinal fit, the roles each alternative serves.
    refused : dict of str to str
        The sets the estimator refuses before their first learner, with its text.
    """

    chosen: dict[str, Any]
    sets: dict[str, Any]
    serves: dict[str, list[str]]
    refused: dict[str, str]


def _swap_sets(result: Any, alternatives: Mapping[str, Any] | None) -> _SwapSets:
    """The swaps' learner sets and the refusals known before any refit."""
    from . import _learner_families as families
    from . import _learner_longitudinal as longitudinal

    is_survival = families.is_continuous_survival(result)
    # The estimator the refits start from: an augmented trial fit holds none of its own, and
    # its refitter carries the role learners (reading ``result.estimator`` there crashed).
    base = _base_estimator(result)
    if alternatives is not None:
        chosen = dict(alternatives)
    elif is_survival:
        chosen = families.cs_default_alternatives()
    elif families.is_mediation(result):
        chosen = families.mediation_default_alternatives(base)
    else:
        route = getattr(getattr(result, "config", None), "ratio_route", None)
        chosen = _default_alternatives(base, None if route is None else str(route.route))
    sets: dict[str, Any] = {"baseline": base}
    refused: dict[str, str] = {}
    serves: dict[str, list[str]] = {}
    if not chosen:
        return _SwapSets(chosen, sets, serves, refused)
    if longitudinal.is_longitudinal(result):
        for name, learner in chosen.items():
            sets[name], serves[name] = longitudinal.swapped_estimator(result, learner)
            # A swap the estimator refuses before its first learner (an explicit pseudo
            # learner on a hazard fit without covariates after baseline) is reported with the
            # estimator's text, not refitted.
            text = longitudinal.preflight(sets[name], result.data)
            if text is not None:
                refused[name] = text
    elif is_survival:
        for name, learner in chosen.items():
            sets[name], text = families.cs_swapped_estimator(result, learner)
            if text is not None:
                refused[name] = text
    else:
        sets.update({name: _swapped_estimator(result, learner) for name, learner in chosen.items()})
    for name in chosen:
        if name in refused:
            continue
        # An alternative the estimator refuses before its first learner (a bin_design learner
        # on a requested classifier route) is reported with the estimator's text, not refitted.
        check = getattr(sets[name], "_refit_configuration_refusal", None)
        found = None if check is None else check(result.data)
        if found is None:
            found = _route_refusal(sets[name], result.data)
        if found is not None:
            refused[name] = found.message()
    return _SwapSets(chosen, sets, serves, refused)


def _swaps_check(
    result: Any, estimand: str, seed: int, alternatives: Mapping[str, Any] | None, plan_only: bool
) -> LearnerCheck:
    from . import _learner_families as families

    built = _swap_sets(result, alternatives)
    chosen, sets, serves, refused = built.chosen, built.sets, built.serves, built.refused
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
    if families.is_continuous_survival(result):
        cannot_show += f" {families.CS_NO_FLEXIBLE_HAZARD}"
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
    se = _unit_se(result, estimand)
    seeds = swap_seeds(seed)
    estimates: dict[str, list[tuple[float, float]]] = {name: [] for name in sets}
    failures: dict[str, list[str]] = {name: [] for name in sets}
    refits = 0
    for name, estimator in sets.items():
        if name in refused:
            continue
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
            if name in refused:
                lines.append(f"{name}: refused by the estimator: {refused[name]}")
                continue
            if not got:
                lines.append(
                    f"{name}: every refit failed ({failures[name][0] if failures[name] else ''})."
                )
                continue
            shift = (float(np.mean([psi for psi, _ in got])) - base_mean) / se
            ratio = float(np.mean([s for _, s in got])) / se
            values[f"{name}_shift_se"] = shift
            values[f"{name}_se_ratio"] = ratio
            lines.append(
                f"{name}: shift {shift:+.3f} SE, SE ratio {ratio:.3f}"
                + (f" ({'; '.join(serves[name])})" if serves.get(name) else "")
                + "."
            )
    else:
        lines.append("Every baseline refit failed.")
    lines.extend(_route_sentences(result, chosen))
    if families.is_continuous_survival(result) and alternatives is None:
        lines.append(families.CS_NO_FLEXIBLE_HAZARD)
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


# ------------------------------------------------------------------ the dose checks

#: What the coverage tests cannot show (X130 Part B plan, sec. 2.2.2).
COVERAGE_CANNOT_SHOW: Final = (
    "A density can pass and still be wrong in a direction this regression cannot see (an "
    "interaction), and the test's null is exact calibration of the fitted density, which a "
    "learned density never meets: at a large n almost any learned density is rejected, and at "
    "a small n a poor one may pass. A rejection says the fitted density is miscalibrated given "
    "the covariates by more than this n can hide; whether that moves the estimate is what "
    "drift and the swaps read."
)

#: What the balance check cannot show (plan sec. 2.3).
BALANCE_CANNOT_SHOW: Final = (
    "Balance on finitely many functions is necessary only: a ratio can balance every function "
    "here and still be wrong. A failure says which function the ratio does not balance; "
    "whether that moves the estimate is what drift and the swaps read."
)

#: R-B3: an in-sample density.
COVERAGE_IN_SAMPLE: Final = (
    "Refused: the density was fitted in sample, on the rows it would be tested on, so its PIT "
    "values are not uniform even when the density is right ([10] sec. 3.1 takes each forecast "
    "as issued before its observation). The PIT histogram is drawn with no test; cross-fit the "
    "fit to test it."
)

#: R-B4: a classifier-route fit stores no density.
COVERAGE_CLASSIFIER: Final = (
    "Refused: the fit estimated each policy's density ratio by classification "
    "(ratio='classifier') and fitted no dose density, so there is no conditional distribution "
    "to transform. The ratio balance check reads the ratio."
)

#: R-B5: a fit with no policy.
BALANCE_NO_POLICY: Final = (
    "Refused: the fit declares no modified treatment policy, so it has no density ratio to "
    "balance. The coverage tests read the fitted density."
)

#: R-B6: too few clusters, with ``{clusters}`` filled in.
COVERAGE_FEW_CLUSTERS: Final = (
    "Refused: on a clustered fit the coverage test reads one row per cluster, so that its Monte "
    "Carlo null holds, and {clusters} clusters are fewer than the 100 it needs. The PIT "
    "histogram of every row is drawn with no test."
)

#: R-B7: a weighted fit (an implementation gap, roadmap X130).
COVERAGE_WEIGHTED: Final = (
    "Refused: a weighted fit's density describes the weighted law, and the coverage test's null "
    "treats each row as one draw from the law the density describes; no derivation here covers "
    "observation weights. The PIT histogram is drawn with the weights."
)

#: R-B8: a density check requested by name on an arm-coded fit.
DOSE_CHECK_ARMS: Final = (
    "Refused: the treatment is arm-coded, so its mechanism is a probability per arm, which the "
    "calibration check reads; the density checks read a fitted dose density or ratio."
)

#: R-B10: a vector dose factor with declared atoms.
COVERAGE_VECTOR_ATOMS: Final = (
    "Refused: this dose component has declared atoms, and the fit keeps only the continuous "
    "part of its factor (fitted on the rows off the atoms), so the probability of each atom "
    "given the other components and covariates, which the transform needs, is not stored. The "
    "other factors are tested."
)

#: The tail-index warning, with ``{index}`` filled in (plan sec. 2.3).
BALANCE_TAIL_WARNING: Final = (
    "The ratio's estimated tail index is {index}, near or below 2, where its second moment "
    "would be infinite. The balance test's normal reference is then unreliable, so a flag and "
    "the absence of one both carry less weight here, and the fit's interval may be unreliable "
    "too."
)
#: The warning on the density route, where the ratio is read from a fitted binned density
#: (review B3, S5): the dose study's supplement measured it on most fits of a valid pipeline.
BALANCE_TAIL_WARNING_DENSITY: Final = (
    "The ratio's estimated tail index is {index}, near or below 2, where its second moment "
    "would be infinite. On the density route the estimated ratio's tail follows the fitted "
    "bins and can be heavier than the true ratio's: a registered study measured this warning "
    "on most fits of a valid density-route pipeline whose interval covered at its nominal "
    "rate, so it is not a reading on the fit's interval. The balance test's normal reference "
    "is still less reliable, so a flag and the absence of one both carry less weight here."
)


def _indicator_flags(matrix: np.ndarray) -> list[bool]:
    """Which columns are 0/1 indicators (binary covariates and one-hot categorical columns)."""
    # One vectorized pass; the same flags as testing each column's unique values for {0, 1}.
    return [bool(flag) for flag in np.all((matrix == 0.0) | (matrix == 1.0), axis=0)]


def _one_hot(
    codes: np.ndarray, name: str, levels: Sequence[Any]
) -> tuple[list[str], list[np.ndarray]]:
    """Indicators of each observed level but the first."""
    present = np.unique(codes[np.isfinite(codes)])
    names, columns = [], []
    for code in present[1:]:
        label = levels[int(code)] if int(code) < len(levels) else code
        names.append(f"{name}={label}")
        columns.append((codes == code).astype(float))
    return names, columns


@dataclass(frozen=True)
class _DoseDensity:
    """One dose density the coverage tests read, with its full conditioning set."""

    name: str
    density: Any
    dose: np.ndarray
    x: np.ndarray
    x_names: tuple[str, ...]
    refusal: str | None = None


def _regressors(data: Any, position: int | None) -> tuple[np.ndarray, tuple[str, ...]]:
    """The full conditioning set of a dose factor: every adjustment covariate, and on a vector
    the categorical components and the earlier doses the chain rule conditions it on."""
    covariates = np.asarray(data.covariates, dtype=float)
    names = list(data.covariate_names)
    columns = [covariates[:, j] for j in range(covariates.shape[1])]
    if position is not None:
        components = np.asarray(data.treatment_components, dtype=float)
        for k, levels in enumerate(data.component_levels):
            if levels:
                more_names, more = _one_hot(components[:, k], data.component_names[k], levels)
                names += more_names
                columns += more
        for k in range(position):
            if not data.component_levels[k]:
                names.append(data.component_names[k])
                columns.append(components[:, k])
    matrix = np.column_stack(columns) if columns else np.zeros((data.n, 0))
    return matrix, tuple(names)


def _dose_densities(result: Any) -> list[_DoseDensity]:
    """The dose densities a fit stores: the scalar density, or each dose factor of a vector."""
    data, nuisance = result.data, result.nuisance
    if data.treatment_kind == "continuous":
        density = getattr(nuisance, "density", None)
        if density is None:
            return []
        x, names = _regressors(data, None)
        return [_DoseDensity(data.treatment_name, density, np.asarray(data.treatment), x, names)]
    policies = getattr(nuisance, "policies", None)
    joint = None if policies is None else getattr(policies, "joint", None)
    if joint is None:
        return []
    atoms = data.component_atoms
    components = np.asarray(data.treatment_components, dtype=float)
    found = []
    for position, name in enumerate(data.component_names):
        if data.component_levels[position]:
            continue
        x, names = _regressors(data, position)
        found.append(
            _DoseDensity(
                name,
                joint.densities.get(name),
                components[:, position],
                x,
                names,
                COVERAGE_VECTOR_ATOMS if atoms.get(name) else None,
            )
        )
    return found


def _pit_of(entry: _DoseDensity, rng: np.random.Generator) -> np.ndarray:
    from ..learners.density import MixedDensity
    from ._density_checks import mixed_pit, pit

    if isinstance(entry.density, MixedDensity):
        return mixed_pit(entry.density, entry.dose, rng.random(entry.dose.size))
    return pit(entry.density, entry.dose)


def _histogram_values(name: str, u: np.ndarray, weights: np.ndarray | None) -> dict[str, float]:
    from ._density_checks import PIT_BINS

    counts, _ = np.histogram(u, bins=PIT_BINS, range=(0.0, 1.0), weights=weights)
    total = float(counts.sum()) or 1.0
    return {f"pit_bin_{k}[{name}]": float(c) / total for k, c in enumerate(counts)}


def _density_check(
    result: Any,
    seed: int,
    plan_only: bool,
    *,
    points: Any = None,
    basis: Any = None,
) -> LearnerCheck:
    """The global and local coverage tests of every stored dose density (plan sec. 2.2)."""
    from ._density_checks import (
        COVERAGE_LEVEL,
        COVERAGE_MIN_CLUSTERS,
        coverage_test,
        one_row_per_cluster,
    )

    measured = (
        "Coverage tests of the out-of-fold dose density (Zhao et al. 2021, Alg. 1 and 3): the "
        "probability integral transform u = F(A | x) at each row, and a regression of "
        "1{u < alpha} on a fixed spline basis of every adjustment covariate (and, on a vector, "
        "the treatment components the factor conditions on), at alpha = 0.1, ..., 0.9, against "
        "a null of uniforms independent of the covariates (199 draws)."
    )
    would_show = (
        "A global p-value at or below 0.05 says the fitted density's coverage differs from the "
        "nominal one along the covariates, including a density fitted on fewer covariates than "
        "the treatment depends on, which a uniform PIT histogram cannot show. The local tests "
        "say where to look."
    )

    def refused(reading: str, values: Mapping[str, float] | None = None) -> LearnerCheck:
        return LearnerCheck(
            name="density",
            status="refused",
            measured=measured,
            reading=reading,
            would_show=would_show,
            cannot_show=COVERAGE_CANNOT_SHOW,
            values=dict(values or {}),
        )

    data = result.data
    if bool(getattr(data, "has_arms", True)):
        return refused(DOSE_CHECK_ARMS)
    entries = _dose_densities(result)
    if not entries:
        return refused(COVERAGE_CLASSIFIER)
    rng = np.random.default_rng(seed)
    if plan_only:
        return LearnerCheck(
            name="density",
            status="planned",
            measured=measured,
            reading=f"Plans the coverage tests of {len(entries)} dose density(ies); no refit.",
            would_show=would_show,
            cannot_show=COVERAGE_CANNOT_SHOW,
        )
    testable = [entry for entry in entries if entry.refusal is None and entry.density is not None]
    weighted = bool(getattr(data, "is_weighted", False))
    # One PIT per density, so the histogram and the tests read the same randomized values.
    pits = {entry.name: _pit_of(entry, rng) for entry in testable}
    picture: dict[str, float] = {}
    for name, u in pits.items():
        picture.update(_histogram_values(name, u, np.asarray(data.weights) if weighted else None))
    if weighted:
        return refused(COVERAGE_WEIGHTED, picture)
    if result.nuisance.folds.is_single:
        return refused(COVERAGE_IN_SAMPLE, picture)
    cluster = getattr(data, "cluster", None)
    if cluster is not None:
        clusters = len(np.unique(np.asarray(cluster)))
        if clusters < COVERAGE_MIN_CLUSTERS:
            return refused(COVERAGE_FEW_CLUSTERS.format(clusters=clusters), picture)
    values: dict[str, float] = dict(picture)
    lines: list[str] = []
    detail: list[str] = []
    pvalues: list[float] = []
    for entry in entries:
        if entry.refusal is not None or entry.density is None:
            lines.append(f"{entry.name}: {entry.refusal or 'no stored density.'}")
            continue
        u = pits[entry.name]
        x = entry.x
        rows = None if cluster is None else one_row_per_cluster(cluster, rng)
        if rows is not None:
            u, x = u[rows], x[rows]
        flags = _indicator_flags(x)
        at = None
        if points is not None:
            at = _points_frame(points, entry.x_names)
        test = coverage_test(u, x, flags, rng, points=at, basis=basis)
        pvalues.append(test.pvalue)
        values[f"coverage_statistic[{entry.name}]"] = test.statistic
        values[f"coverage_pvalue[{entry.name}]"] = test.pvalue
        local = "; ".join(
            f"point {j + 1}: T = {t_value:.4g}, adjusted p = {p_value:.3g}"
            for j, (t_value, p_value) in enumerate(test.local)
        )
        for j, (_, p_value) in enumerate(test.local):
            values[f"local_pvalue_{j + 1}[{entry.name}]"] = p_value
        lines.append(
            f"{entry.name}: S = {test.statistic:.4g}, p = {test.pvalue:.3g} on {test.rows} "
            f"rows{' (one per cluster)' if rows is not None else ''}"
        )
        detail.append(
            f"{entry.name}: regressors {', '.join(entry.x_names) or '(none)'}; basis "
            f"{test.basis} ({test.columns} columns). Local tests, Bonferroni over the points, "
            f"where to look and never a flag: {local}. PIT histogram (10 bins): "
            f"{', '.join(str(c) for c in test.histogram)}."
        )
    tested = len(pvalues)
    threshold = COVERAGE_LEVEL / max(tested, 1)
    flagged = bool(tested and min(pvalues) <= threshold)
    reading = (
        ("Bonferroni over the tested factors. " if tested > 1 else "")
        + "; ".join(lines)
        + ". The coverage tests keep their own 5% family, apart from the balance check's."
    )
    if getattr(data, "treatment_covariate_names", None) is not None:
        reading += (
            " The fit declares treatment_covariates, so its interval needs the treatment's law "
            "given the covariates to depend on them only through the declared columns; the test "
            "regresses on every adjustment covariate, so a rejection can also mean that the "
            "declared restriction fails."
        )
    repeats = getattr(result, "_repeats", None) or ()
    if len(repeats) > 1:
        detail.append("A repeated fit is read on its first draw.")
    return LearnerCheck(
        name="density",
        status="ran" if tested else "refused",
        measured=measured,
        reading=reading,
        would_show=would_show,
        cannot_show=COVERAGE_CANNOT_SHOW,
        values=values,
        flagged=True if tested and flagged else None,
        detail=tuple(detail),
    )


def _points_frame(points: Any, names: Sequence[str]) -> np.ndarray:
    """``density_points=`` as rows of the regressor set: a frame with its columns, or an array."""
    from ..utils.frames import as_frame, column_array, is_dataframe

    if not is_dataframe(points):
        matrix = np.asarray(points, dtype=float)
        matrix = matrix.reshape(1, -1) if matrix.ndim == 1 else matrix
        if matrix.shape[1] != len(names):
            raise ValueError(
                f"density_points has {matrix.shape[1]} columns; the regressor set has "
                f"{len(names)}: {list(names)}"
            )
        return matrix
    frame = as_frame(points)
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(f"density_points lacks the regressor column(s) {missing}")
    return np.column_stack([column_array(frame, name) for name in names])


def _balance_inputs(
    result: Any, functions: Mapping[str, Any] | None
) -> list[tuple[str, np.ndarray, Any, np.ndarray | None]]:
    """``(component, ratio, columns, rows)`` for each policy component of a dose fit."""
    from ._density_checks import BalanceColumns, balance_columns

    data = result.data
    policies = result.nuisance.policies
    ratio = np.asarray(policies.ratio, dtype=float)
    shifted = np.asarray(policies.shifted, dtype=float)
    rows = getattr(policies, "component_rows", None)
    covariates = np.asarray(data.covariates, dtype=float)
    flags = _indicator_flags(covariates)
    out = []
    for c in range(ratio.shape[1]):
        label = component_label(policies, c)
        if data.treatment_components is None:
            observed_dose = np.asarray(data.treatment, dtype=float)
            assigned_dose = shifted[:, c]
            doses = {data.treatment_name: (observed_dose, assigned_dose)}
            categorical: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {}
            observed_matrix, assigned_matrix = observed_dose, assigned_dose
        else:
            observed_matrix = np.asarray(data.treatment_components, dtype=float)
            assigned_matrix = shifted[:, c, :]
            doses, categorical = {}, {}
            for k, name in enumerate(data.component_names):
                levels = data.component_levels[k]
                if not levels:
                    doses[name] = (observed_matrix[:, k], assigned_matrix[:, k])
                    continue
                present = np.unique(observed_matrix[:, k])
                for code in present[1:]:
                    label_k = levels[int(code)] if int(code) < len(levels) else code
                    categorical[f"{name}={label_k}"] = (
                        (observed_matrix[:, k] == code).astype(float),
                        (assigned_matrix[:, k] == code).astype(float),
                        True,
                    )
        columns = balance_columns(doses, covariates, data.covariate_names, flags, categorical)
        if functions:
            extra_names, left, right = list(columns.names), [columns.left], [columns.right]
            for name, function in functions.items():
                at_left = np.asarray(
                    function(observed_matrix, covariates, data.treatment_components), dtype=float
                ).reshape(-1)
                at_right = np.asarray(
                    function(
                        assigned_matrix,
                        covariates,
                        None if data.treatment_components is None else assigned_matrix,
                    ),
                    dtype=float,
                ).reshape(-1)
                if at_left.size != data.n or at_right.size != data.n:
                    raise ValueError(f"balance function {name!r} must return one value per row")
                if not (np.isfinite(at_left).all() and np.isfinite(at_right).all()):
                    raise ValueError(f"balance function {name!r} returned a non-finite value")
                extra_names.append(str(name))
                left.append(at_left[:, None])
                right.append(at_right[:, None])
            columns = BalanceColumns(tuple(extra_names), np.hstack(left), np.hstack(right))
        out.append((label, ratio[:, c], columns, None if rows is None else np.asarray(rows)[:, c]))
    return out


def _balance_check(
    result: Any, plan_only: bool, *, functions: Mapping[str, Any] | None = None
) -> LearnerCheck:
    """The balance identity of each policy component's out-of-fold ratio (plan sec. 2.3)."""
    from ._density_checks import BALANCE_LEVEL, BALANCE_TAIL_INDEX, balance_test

    measured = (
        "Ratio balance: for each policy component d and bounded function h, the mean of "
        "r(A, W) h(A, W) - h(d(A, W), W) over the rows the component reads, which is zero for "
        "the true ratio. The functions are 1, tanh of the standardized dose and its square, "
        "each bounded covariate transform X_j (and, on a vector, the other treatment "
        "components, read at the policy's value on the right side), and their products with "
        "the dose's tanh; a sandwich SE over rows or clusters, and a Bonferroni critical value "
        "on Student's t."
    )
    would_show = (
        "A moment beyond the critical value says the estimated ratio does not reweight the "
        "observed treatment to the policy's along that function, such as a ratio fitted on "
        "fewer covariates than the treatment depends on."
    )

    def refused(reading: str) -> LearnerCheck:
        return LearnerCheck(
            name="ratio_balance",
            status="refused",
            measured=measured,
            reading=reading,
            would_show=would_show,
            cannot_show=BALANCE_CANNOT_SHOW,
        )

    data = result.data
    if bool(getattr(data, "has_arms", True)):
        return refused(DOSE_CHECK_ARMS)
    if getattr(result.nuisance, "policies", None) is None:
        return refused(BALANCE_NO_POLICY)
    if plan_only:
        return LearnerCheck(
            name="ratio_balance",
            status="planned",
            measured=measured,
            reading="Plans the balance moments of every policy component; no refit.",
            would_show=would_show,
            cannot_show=BALANCE_CANNOT_SHOW,
        )
    components = _balance_inputs(result, functions)
    weighted = bool(getattr(data, "is_weighted", False))
    test = balance_test(
        components,
        weights=np.asarray(data.weights, dtype=float) if weighted else None,
        cluster=getattr(data, "cluster", None),
        level=BALANCE_LEVEL,
    )
    z = test.z
    worst = int(np.argmax(np.abs(z))) if z.size else 0
    values: dict[str, float] = {
        "max_abs_z": float(np.abs(z).max(initial=0.0)),
        "critical": test.critical,
        "moments": float(z.size),
        "units": float(test.units),
    }
    lines = [
        f"{z.size} moments over {len(components)} component(s) and {test.units} "
        f"{'clusters' if getattr(data, 'cluster', None) is not None else 'rows'}; largest "
        f"|z| = {values['max_abs_z']:.2f} ({test.names[worst] if z.size else 'none'}) against "
        f"the Bonferroni-t critical value {test.critical:.2f}."
    ]
    beyond = [
        f"{name} (z = {value:+.2f})"
        for name, value in zip(test.names, z, strict=True)
        if abs(value) > test.critical
    ]
    if beyond:
        lines.append("Beyond it: " + "; ".join(beyond) + ".")
    warnings_: list[str] = []
    route = getattr(getattr(getattr(result, "config", None), "ratio_route", None), "route", None)
    tail_warning = BALANCE_TAIL_WARNING_DENSITY if str(route) == "density" else BALANCE_TAIL_WARNING
    for name, index in test.tail_index.items():
        if index is None:
            lines.append(
                f"{name}: the tail index was not computed (too few positive ratios, or a tie "
                "at the threshold order statistic)."
            )
            continue
        values[f"tail_index[{name}]"] = index
        if index < BALANCE_TAIL_INDEX:
            warnings_.append(f"{name}: " + tail_warning.format(index=f"{index:.2f}"))
    lines.extend(warnings_)
    lines.append("The balance check keeps its own 5% family, apart from the coverage tests'.")
    if data.treatment_components is not None and getattr(result.nuisance.policies, "joint", None):
        lines.append(
            "The check balances the unbounded estimated ratio; the estimate bounds the "
            "categorical factor by g_bounds."
        )
    cannot_show = BALANCE_CANNOT_SHOW
    if getattr(data, "treatment_covariate_names", None) is not None:
        cannot_show += (
            " The fit declares treatment_covariates, so a failure on an omitted covariate can "
            "mean that the declared restriction fails."
        )
    detail = tuple(
        f"{name}: mean {mean:+.4g}, SE {se:.4g}, z {value:+.2f}"
        for name, mean, se, value in zip(test.names, test.means, test.std_errors, z, strict=True)
    )
    return LearnerCheck(
        name="ratio_balance",
        status="ran",
        measured=measured,
        reading=" ".join(lines),
        would_show=would_show,
        cannot_show=cannot_show,
        values=values,
        flagged=True if test.flagged else None,
        detail=detail,
    )


#: What the history test measures (X130 Part C plan, sec. 2.4).
_HISTORY_MEASURED: Final = (
    "History test of each binary or categorical node mechanism: the out-of-fold residual of "
    "each non-reference level, projected on a fixed spline basis of the node's history window "
    "(S = (1/n) sum (P_B e)^2), against labels redrawn from the fitted mechanism held fixed, a "
    "plug-in redraw null with no refit, exact only for a true mechanism fixed apart from the "
    "labels. M + 1 = max(200, ceil(20 k / 0.05)) redraws for k node models, stopped once 20 "
    "redraws strictly exceed S."
)
_HISTORY_WOULD_SHOW: Final = (
    "An adjusted p-value at or below 0.05 says the node's mechanism is miscalibrated given the "
    "history window by more than this n can hide, against a plug-in redraw reference, including "
    "a propensity fitted on fewer history columns than the treatment depends on, which the "
    "calibration slope cannot see."
)
#: What the history test measures on a point fit (X130 Part D plan, sec. 1.2.9 and 2.2).
_POINT_HISTORY_MEASURED: Final = (
    "History test of each estimated binary or categorical mechanism (propensity, missingness, "
    "intermediate): the out-of-fold residual of each non-reference level, before any bound, "
    "projected on a fixed spline basis of the mechanism's declared covariates (the propensity's "
    "treatment covariates; (A, W) for missingness and the intermediate), against labels redrawn "
    "from the fitted mechanism held fixed, a plug-in redraw null with no refit, exact only for a "
    "true mechanism fixed apart from the labels. M + 1 = max(200, ceil(20 k / 0.05)) redraws for "
    "k mechanisms, stopped once 20 redraws strictly exceed S."
)
#: What the history test measures on an ATMLE fit (X130 Part D plan, sec. 1.2.5).
_ATMLE_HISTORY_MEASURED: Final = (
    "History test of each binary ATMLE mechanism: the out-of-fold residual of g(1 | W) on W, "
    "pi(W) = P(S = 1 | W) on W, Pi(W, A) on (W, A) (Pi(W, 0) on the control rows with W when "
    "the external data are controls only) and, with missing outcomes, P(Delta = 1 | S, W, A) on "
    "(S, W, A), before any bound, projected on a fixed spline basis of its window, against "
    "labels redrawn from the fitted mechanism held fixed. M + 1 = max(200, ceil(20 k / 0.05)) "
    "redraws for k mechanisms, stopped once 20 redraws strictly exceed S."
)
#: What the history test measures on a mediation fit (X130 Part D plan, sec. 1.2.1 and 2.2).
_MEDIATION_HISTORY_MEASURED: Final = (
    "History test of each binary or categorical mediation mechanism: the out-of-fold residual "
    "of g(a | W), h(a | M, W) and, with a confounder Z, q(1 | a, W) and r(1 | a, M, W), before "
    "any bound, projected on a fixed spline basis of its window (W, (M, W), (A, W) and "
    "(A, M, W)), against labels redrawn from the fitted mechanism held fixed, a plug-in redraw "
    "null with no refit, exact only for a true mechanism fixed apart from the labels. "
    "M + 1 = max(200, ceil(20 k / 0.05)) redraws for k mechanisms, stopped once 20 redraws "
    "strictly exceed S."
)
#: What the history test measures on a continuous-survival fit (X130 Part D plan, 1.2.2).
_CS_HISTORY_MEASURED: Final = (
    "History test of the treatment mechanism pi(1 | L): its out-of-fold residual, as fitted "
    "(the engine never bounds pi alone), projected on a fixed spline basis of the baseline "
    "covariates, against arms redrawn from the fitted mechanism held fixed, a plug-in redraw "
    "null with no refit, a family of one (M + 1 = 400), stopped once 20 redraws strictly "
    "exceed S."
)
_POINT_HISTORY_WOULD_SHOW: Final = (
    "An adjusted p-value at or below 0.05 says the mechanism is miscalibrated given its declared "
    "covariates by more than this n can hide, against a plug-in redraw reference, including a "
    "propensity fitted on fewer covariates than the treatment depends on, which the calibration "
    "slope cannot see."
)
#: What the history test cannot show on a point fit: Part C's text with "node" replaced by
#: "mechanism" (plan sec. 2.2).
_POINT_HISTORY_CANNOT_SHOW: Final = (
    "A mechanism can go unflagged and still be wrong in a direction this basis cannot see, "
    "such as an interaction of covariates. A cross-fitted parametric mechanism reads "
    "conservatively here and cannot be flagged in the directions its own model spans. A "
    "learned mechanism never meets the null exactly: at a large n almost any learned mechanism "
    "is flagged, and at a small n a poor one may go unflagged. A flag says the mechanism is "
    "miscalibrated given its covariates by more than this n can hide. Whether that moves the "
    "estimate depends on the outcome regression as well; drift and the swaps read the "
    "estimate's response."
)
_DENSITY_MEASURED_NODES: Final = (
    "Coverage tests of each continuous node's out-of-fold density (Zhao et al. 2021, Alg. 3) on "
    "its rows at risk: the probability integral transform regressed on a fixed spline basis of "
    "the node's history window (and, at a mixed node, the components the chain rule conditions "
    "on), against uniforms redrawn independently, M by the family rule of the history test."
)
_DENSITY_WOULD_SHOW: Final = (
    "A p-value at or below the family threshold says the node's fitted density is "
    "miscalibrated along its history, including a density fitted on fewer history columns "
    "than the dose depends on."
)
_BALANCE_MEASURED_NODES: Final = (
    "Ratio balance per continuous policy node: for each bounded function h of the dose and the "
    "node's history window, the mean over the rows at risk of r_t h(A_t, H_t) - "
    "h(d_t(A_t, H_t), H_t), which is zero for the true ratio; a sandwich SE over units or "
    "clusters, and a Bonferroni critical value on Student's t over every moment of every node."
)
_BALANCE_WOULD_SHOW: Final = (
    "A moment beyond the critical value says the node's estimated ratio does not reweight the "
    "observed dose to the policy's along that function, such as a ratio fitted on fewer history "
    "columns than the dose depends on."
)


def _dose_checks_apply(result: Any) -> tuple[str, ...]:
    """The dose checks ``checks=None`` adds: each where the fit stores what it reads."""
    data = getattr(result, "data", None)
    if data is None or bool(getattr(data, "has_arms", True)):
        return ()
    found = []
    if _dose_densities(result):
        found.append("density")
    if getattr(result.nuisance, "policies", None) is not None:
        found.append("ratio_balance")
    return tuple(found)


#: What a ladder rung's interval says when it lies wholly above or wholly below 1.
_RHO_ABOVE: Final = (
    "Above 1, the refits scatter more than the reported SE predicts: the direction of a "
    "standard error that is too short, when the estimate's variance shrinks as 1/m."
)
_RHO_BELOW: Final = (
    "Below 1, the refits scatter less than the reported SE predicts: the SE may be longer than "
    "needed, or the estimate's variance may not shrink as 1/m. This is not the direction of a "
    "short standard error."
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
            lower, upper = extras[key + ", 95% lower"], extras[key + ", 95% upper"]
            parts.append(
                f"{label}: {extras[key]:.3f} (95% interval {lower:.3f} to {upper:.3f}"
                + (f", p = {pvalue:.3g}" if pvalue is not None else "")
                + ")."
            )
            if lower > 1:
                parts.append(_RHO_ABOVE)
            elif upper < 1:
                parts.append(_RHO_BELOW)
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
    density_points: Any = None,
    coverage_basis: Any = None,
    balance_functions: Mapping[str, Any] | None = None,
    history_basis: Any = None,
) -> LearnerAssessment:
    """Run the learner checks; see :meth:`~cleverly.assessment.DiagnosticsFacade.learners`.

    Parameters
    ----------
    result : TMLEResult or LongitudinalResult
        A point or longitudinal fit.
    checks : sequence of str, str or None
        The checks, ``"all"``, or ``None`` for the cheap and moderate ones (on a continuous
        dose or node, with the dose checks that apply; on a longitudinal fit with an estimated
        binary or categorical node mechanism, and on a cross-fitted, unweighted arm-coded point
        fit with an estimated propensity, missingness or intermediate mechanism, with
        ``"history"``). ``"all"`` is ``None``'s
        checks and ``"subsample"``.
    estimand : str or None
        The reported alias the checks read. ``None`` reads the first; on an IPSI fit, the first
        whose tilt is not all at ``delta = 1``.
    alternatives : mapping or None
        Name to learner (or role to learner mapping) for the swaps. ``None`` swaps to the
        library default and to ``GLM`` where they differ from the fit's (on a continuous-time
        survival fit, to main-terms Cox hazards and a GLM propensity).
    n_replicates : int or None
        The draws of the reassignment check. ``None`` is 400.
    reassignment : ReassignmentLaw or None
        The law of the reassignment check. ``None`` is ``ReassignmentLaw()``.
    random_state : int or None
        Root seed of the checks' draws. ``None`` uses the fit's own seed, or draws one for an
        unseeded fit; the assessment records it either way.
    plan_only : bool
        Return the planned refits without fitting, each refitting check with the default
        library's fits it would make (and their time where priced).
    density_points : DataFrame, array_like or None
        The local coverage tests' evaluation points, as rows of the regressor set. Needs the
        ``"density"`` check.
    coverage_basis : callable or None
        A basis ``x -> B(x)`` of the coverage regressions in place of the default splines. It
        must depend on ``x`` alone and be fixed before the PIT values are seen, or the null is
        no longer exact. Needs the ``"density"`` check.
    balance_functions : mapping of str to callable or None
        Bounded functions ``(dose, covariates, components) -> (n,)`` added to the default
        balance functions (on a longitudinal fit ``(dose, history, node) -> (n_t,)`` on the
        node's rows at risk). Needs the ``"ratio_balance"`` check.
    history_basis : {"full"}, callable or None
        The history test's regressors. ``None`` reads the window the data declare (the full
        history, or the ``markov_order`` window); ``"full"`` reads the full history even under
        ``markov_order``; a callable ``H -> B(H)``, fixed before the residuals are seen, replaces
        the default basis of the window. Needs the ``"history"`` check.

    Returns
    -------
    LearnerAssessment
        The checks. Each one's ``refit_warnings`` holds what its refits raised, and the call
        shows one warning per distinct issue after the last check.

    Raises
    ------
    Warning
        When a filter turns one of those warnings into an error. The call has finished by then,
        and the exception holds the report as its ``assessment`` attribute.
    """
    from . import _learner_families as families
    from . import _learner_longitudinal as longitudinal
    from ._learner_refusals import learner_tools_refusal

    refusal = learner_tools_refusal(result, "diagnostics.learners()")
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    routed = families.curve_route(result)
    if routed is not None:
        # A conditional effect curve: the checks read the fit whose nuisances it read.
        fit, line = routed

        def routed_report(report: LearnerAssessment) -> LearnerAssessment:
            return replace(report, route=line.format(name=report.estimand))

        try:
            report = learner_assessment(
                fit,
                checks,
                estimand=families.curve_estimand(fit) if estimand is None else estimand,
                alternatives=alternatives,
                random_state=random_state,
                plan_only=plan_only,
                density_points=density_points,
                coverage_basis=coverage_basis,
                balance_functions=balance_functions,
                history_basis=history_basis,
            )
        except Warning as error:
            finished = getattr(error, "assessment", None)
            if finished is not None:
                error.assessment = routed_report(finished)  # type: ignore[attr-defined]
            raise
        return routed_report(report)
    is_longitudinal = longitudinal.is_longitudinal(result)
    is_mediation = families.is_mediation(result)
    is_survival = families.is_continuous_survival(result)
    is_cl = families.is_continuous_longitudinal(result)
    is_blip = families.is_blip(result)
    is_atmle = families.is_augmented_trial(result)
    applies = (
        ((HISTORY_CHECK,) if not result.fit.folds.is_single else ())
        if is_atmle
        else ((HISTORY_CHECK,) if result.record.cross_fitted else ())
        if is_cl
        else ((HISTORY_CHECK,) if families.blip_history_applies(result) else ())
        if is_blip
        else (
            *longitudinal.dose_checks_apply(result),
            *((HISTORY_CHECK,) if longitudinal.history_applies(result) else ()),
        )
        if is_longitudinal
        else ((HISTORY_CHECK,) if families.mediation_history_applies(result) else ())
        if is_mediation
        else ((HISTORY_CHECK,) if result.record.cross_fitted else ())
        if is_survival
        else (
            *_dose_checks_apply(result),
            *((HISTORY_CHECK,) if families.point_history_applies(result) else ()),
        )
    )
    if checks is None:
        requested: tuple[str, ...] = (*DEFAULT_CHECKS, *applies)
    elif isinstance(checks, str):
        # "all" adds the expensive checks; a dose check that does not apply stays out, and is
        # refused with its reason only when it is requested by name.
        everything = (*DEFAULT_CHECKS, *applies, "subsample", "reassignment")
        requested = everything if checks == "all" else (checks,)
    else:
        requested = tuple(checks)
    unknown = [name for name in requested if name not in ALL_CHECKS]
    if unknown:
        raise ValueError(f"unknown learner check(s) {unknown}; choose from {list(ALL_CHECKS)}")
    for keyword, value, check in (
        ("density_points", density_points, "density"),
        ("coverage_basis", coverage_basis, "density"),
        ("balance_functions", balance_functions, "ratio_balance"),
        ("history_basis", history_basis, HISTORY_CHECK),
    ):
        if value is not None and check not in requested:
            raise ValueError(f"{keyword} applies to the {check!r} check, which was not requested")
    aliases = list(result.estimates)
    if not aliases:
        # Every check reads the learners through their effect on an estimate, so a result
        # that holds none has nothing for them to read. A one-policy contrast, which once
        # returned such a result, is now refused when it is built.
        raise ValueError(
            "the fit reports no estimate, so the learner checks have no estimate to read; "
            "assess a fit that reports at least one estimate"
        )
    if history_basis is not None and not (history_basis == "full" or callable(history_basis)):
        raise ValueError(f"history_basis must be 'full', a callable or None; got {history_basis!r}")
    if history_basis == "full" and not (is_longitudinal or is_blip):
        raise ValueError(
            "history_basis='full' reads a longitudinal node's full history; a point fit's "
            "mechanisms read their declared covariates, so pass a callable or None"
        )
    if estimand is None:
        estimand = (
            longitudinal.default_estimand(result)
            if is_longitudinal
            else families.mediation_default_estimand(result)
            if is_mediation
            else families.cs_default_estimand(result)
            if is_survival
            else aliases[0]
        )
    elif estimand not in result.estimates:
        raise KeyError(f"the fit reports no estimand {estimand!r}; it reports {aliases}")
    # An explicit seed wins, ``None`` inherits the fit's own, and an unseeded fit draws one
    # that the assessment records, as ``refute`` does.
    seed = resolve_assessment_seed(result, random_state)
    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, size=len(_SEED_ORDER))
    seed_of = {name: int(value) for name, value in zip(_SEED_ORDER, seeds, strict=True)}
    found: list[LearnerCheck] = []
    precomputed = _precomputed_refusal(result)
    from . import _learner_cost

    prices = _learner_cost.price_checks(
        result,
        [
            name
            for name in _learner_cost.REFITTING_CHECKS
            if name in requested
            and not _refit_refused_up_front(
                result, name, estimand, precomputed, is_longitudinal, is_mediation, is_cl, is_atmle
            )
        ],
        estimand=estimand,
        seeds=seed_of,
        alternatives=alternatives,
        n_replicates=n_replicates,
        reassignment=reassignment,
    )
    if not plan_only:
        _learner_cost.warn_if_long(result, prices)

    def run(name: str) -> LearnerCheck:
        status = (
            longitudinal.refit_refusal(result, name, estimand)
            if is_longitudinal and name in ("overfit_gap", "drift", "swaps", "subsample")
            else None
        )
        if name == "calibration":
            return _calibration_check(result, estimand)
        elif is_cl and name == HISTORY_CHECK:
            return families.cl_history_check(
                result,
                seed_of[name],
                plan_only,
                basis=history_basis,
                would_show=_HISTORY_WOULD_SHOW,
                cannot_show=_POINT_HISTORY_CANNOT_SHOW,
            )
        elif is_atmle and name == HISTORY_CHECK:
            return families.atmle_history_check(
                result,
                seed_of[name],
                plan_only,
                basis=history_basis,
                measured=_ATMLE_HISTORY_MEASURED,
                would_show=_POINT_HISTORY_WOULD_SHOW,
                cannot_show=_POINT_HISTORY_CANNOT_SHOW,
            )
        elif (
            is_atmle
            and name in ("overfit_gap", "drift", "swaps", "subsample")
            and not families.atmle_has_working_models(result)
        ):
            # R-D7: no working models to hold, so no frozen refit.
            return LearnerCheck(
                name=name,
                status="refused",
                measured="Refits of the fit.",
                reading=families.NO_STORED_ESTIMATOR,
                would_show="",
                cannot_show="",
            )
        elif is_blip and name == HISTORY_CHECK:
            return families.blip_history_check(
                result,
                seed_of[name],
                plan_only,
                basis=history_basis,
                measured=_HISTORY_MEASURED,
                would_show=_HISTORY_WOULD_SHOW,
                cannot_show=longitudinal.HISTORY_CANNOT_SHOW,
            )
        elif (
            is_mediation
            and name in ("overfit_gap", "drift", "swaps", "subsample")
            and getattr(result, "estimator", None) is None
        ):
            # R-D3: a mediation artifact written before its estimator was stored.
            return LearnerCheck(
                name=name,
                status="refused",
                measured="Refits of the fit.",
                reading=families.NO_STORED_ESTIMATOR,
                would_show="",
                cannot_show="",
            )
        elif is_cl and name in ("overfit_gap", "drift", "swaps", "subsample"):
            # R-D2: every refit check needs the node-pass replay X105 (d) plans.
            return LearnerCheck(
                name=name,
                status="refused",
                measured="Refits of the fit.",
                reading=families.CL_REFIT_REFUSAL,
                would_show="",
                cannot_show="",
            )
        elif name == HISTORY_CHECK and is_mediation:
            return families.mediation_history_check(
                result,
                seed_of[name],
                plan_only,
                basis=history_basis,
                measured=_MEDIATION_HISTORY_MEASURED,
                would_show=_POINT_HISTORY_WOULD_SHOW,
                cannot_show=_POINT_HISTORY_CANNOT_SHOW,
            )
        elif name == HISTORY_CHECK and is_survival:
            return families.cs_history_check(
                result,
                seed_of[name],
                plan_only,
                basis=history_basis,
                measured=_CS_HISTORY_MEASURED,
                would_show=_POINT_HISTORY_WOULD_SHOW,
                cannot_show=_POINT_HISTORY_CANNOT_SHOW,
            )
        elif name == "subsample" and is_survival:
            return families.cs_ladder_check(
                result, estimand, seed_of[name], plan_only, planned=_subsample_planned
            )
        elif name == "subsample" and families.design_thinning(result.data) is not None:
            return families.design_ladder_check(
                result, estimand, seed_of[name], plan_only, planned=_subsample_planned
            )
        elif name == "subsample" and (is_mediation or is_blip or is_atmle):
            return families.mediation_ladder_check(
                result, estimand, seed_of[name], plan_only, planned=_subsample_planned
            )
        elif name == HISTORY_CHECK and not is_longitudinal:
            return families.point_history_check(
                result,
                seed_of[name],
                plan_only,
                basis=history_basis,
                measured=_POINT_HISTORY_MEASURED,
                would_show=_POINT_HISTORY_WOULD_SHOW,
                cannot_show=_POINT_HISTORY_CANNOT_SHOW,
            )
        elif name == HISTORY_CHECK:
            return longitudinal.history_check(
                result,
                estimand,
                seed_of[name],
                plan_only,
                basis=history_basis,
                measured=_HISTORY_MEASURED,
                would_show=_HISTORY_WOULD_SHOW,
            )
        elif name == "density" and is_longitudinal:
            return longitudinal.density_check(
                result,
                seed_of[name],
                plan_only,
                basis=coverage_basis,
                measured=_DENSITY_MEASURED_NODES,
                would_show=_DENSITY_WOULD_SHOW,
            )
        elif name == "ratio_balance" and is_longitudinal:
            return longitudinal.balance_check(
                result,
                plan_only,
                functions=balance_functions,
                measured=_BALANCE_MEASURED_NODES,
                would_show=_BALANCE_WOULD_SHOW,
            )
        elif name in DOSE_CHECKS and (is_mediation or is_survival or is_cl or is_blip or is_atmle):
            return LearnerCheck(
                name=name,
                status="refused",
                measured="",
                reading="Refused: this fit has no continuous dose.",
                would_show="",
                # A refused single-fit check names what it cannot show, as Part C's do.
                cannot_show=COVERAGE_CANNOT_SHOW if name == "density" else BALANCE_CANNOT_SHOW,
            )
        elif name == "density":
            return _density_check(
                result, seed_of[name], plan_only, points=density_points, basis=coverage_basis
            )
        elif name == "ratio_balance":
            return _balance_check(result, plan_only, functions=balance_functions)
        elif status is not None:
            return LearnerCheck(
                name=name,
                status="refused",
                measured="Refits of the fit.",
                reading=status,
                would_show="",
                cannot_show="",
            )
        elif precomputed is not None:
            return LearnerCheck(
                name=name,
                status="refused",
                measured="Refits of the fit.",
                reading=f"Refused before any refit: {precomputed}",
                would_show="",
                cannot_show="",
            )
        elif name == "overfit_gap":
            return _overfit_gap_check(result, estimand, seed_of[name], plan_only)
        elif name == "drift":
            return _drift_check(result, estimand, seed_of[name], plan_only)
        elif name == "swaps":
            return _swaps_check(result, estimand, seed_of[name], alternatives, plan_only)
        elif name == "subsample":
            return _subsample_check(
                result, estimand=estimand, seed=seed_of[name], plan_only=plan_only
            )
        else:
            return _reassignment_check(
                result,
                estimand=estimand,
                seed=seed_of[name],
                plan_only=plan_only,
                n_replicates=n_replicates,
                law=reassignment,
            )

    caught: list[tuple[str, tuple[FitWarning, ...]]] = []
    try:
        for name in ALL_CHECKS:
            if name not in requested:
                continue
            with collected() as records, recording(), muted():
                try:
                    ran = run(name)
                finally:
                    caught.append((name, tuple(records)))
            found.append(replace(ran, refit_warnings=caught[-1][1]))
    except BaseException:
        # No report will hold what was caught, so it is shown now. The check's own exception is
        # the one that leaves, also when a filter turns these warnings into errors.
        _show_check_warnings(caught, held=False)
        raise
    if is_atmle:
        # Every ATMLE refit holds the fit's working models (plan 1.2.5).
        found = [
            replace(check, reading=f"{check.reading} {families.ATMLE_FROZEN_LINE}")
            if check.name in ("overfit_gap", "drift", "swaps", "subsample")
            and check.status in ("ran", "planned", "failed")
            else check
            for check in found
        ]
    remainder = families.family_remainder(result)
    if remainder is not None:
        # Every reading of a family names its remainder (plan sec. 2.1), unless the check
        # states its own; a refused check read nothing, so it carries none.
        stated = families.check_remainders()
        found = [
            replace(check, reading=f"{check.reading} {remainder}")
            if check.status != "refused" and not any(text in check.reading for text in stated)
            else check
            for check in found
        ]
    own = _learner_cost.own_fits(result) if prices else None
    found = [_with_price(check, prices.get(check.name), result, plan_only, own) for check in found]
    cost, _ = _learner_cost.statement(result, _learner_cost.call_record(prices), own=own)
    cost = cost.replace("Its refits", "The checks' refits", 1)
    original = result[estimand]
    report = LearnerAssessment(
        estimand=estimand,
        estimate=float(original.psi),
        std_error=float(original.plugin_std_error),
        checks=tuple(found),
        planned_refits=sum(check.refits for check in found),
        plan_only=plan_only,
        log_scale=getattr(original, "scale", "difference") == "ratio",
        random_state=seed,
        backend=getattr(getattr(result, "data", None), "backend", None),
        cost=cost or None,
    )
    raised = _show_check_warnings(caught, held=True)
    if raised is not None:
        raised.assessment = report  # type: ignore[attr-defined]
        raise raised
    return report


#: A number of a warning message, or a span whose numbers name something. The spans come first,
#: so a number inside one is not matched on its own: a quoted name, a name with brackets such as
#: ``risk_regimen[a1 @ t=2]``, a noun that numbers one of several things, and a target time.
_NUMBER: Final = r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?"
_NAMING_OR_NUMBER: Final = re.compile(
    r"(?P<name>(?<!\w)'[^'\n]*'(?!\w)"
    r"|\"[^\"\n]*\"|`[^`\n]*`"
    r"|\w+\[[^\]\n]*\]"
    r"|\b(?:horizon|node|stage|fold|arm|component|bin|time)s?\s*[=:]?\s*" + _NUMBER + r"(?!\w|\.\d)"
    r"|@\s*t\s*=\s*" + _NUMBER + r")"
    r"|(?<![\w.])" + _NUMBER + r"(?:x\b|(?!\w|\.\d))",
    re.IGNORECASE,
)

#: Masked numbers in a list, whose length is itself a measured number.
_MASKED_LIST: Final = re.compile(r"#(?:,? (?:and )?#)+")


def _issue(record: FitWarning) -> tuple[str, str]:
    """What one warning is about: its category, and its message without measured numbers.

    Refits of one problem raise messages that differ in the numbers they measured. A number
    that names a policy, an arm or a horizon is kept, so two of those stay two issues. A list
    of masked numbers counts as one, so its length makes no new issue.
    """
    masked = _NAMING_OR_NUMBER.sub(lambda found: found["name"] or "#", record.message)
    return record.category, _MASKED_LIST.sub("#", masked)


def _show_check_warnings(
    caught: Sequence[tuple[str, tuple[FitWarning, ...]]], *, held: bool
) -> Warning | None:
    """Show one warning for each distinct issue that the checks' refits raised.

    Parameters
    ----------
    caught : sequence of tuple
        Each check's name with its records, in run order.
    held : bool
        Whether a report holds the records, which the warning then points to.

    Returns
    -------
    Warning or None
        The first warning that the caller's filters turned into an error, after every issue
        was tried.
    """
    issues: dict[tuple[str, str], list[tuple[str, FitWarning]]] = {}
    for name, records in caught:
        for record in records:
            issues.setdefault(_issue(record), []).append((name, record))
    raised: Warning | None = None
    for (category, _), entries in issues.items():
        names = list(dict.fromkeys(name for name, _ in entries))
        first = entries[0][1]
        distinct = len({record.message for _, record in entries})
        text = (
            f"the refits of the {' and '.join(names)} check{'s' if len(names) > 1 else ''} "
            f"raised {category} {sum(record.count for _, record in entries)} time(s)"
            + (f", in {distinct} messages that differ in their numbers" if distinct > 1 else "")
            + f"; the first: {first.message.rstrip('. ')}."
        )
        if held:
            text += " Every record is in the check's refit_warnings."
        try:
            _warn(text, first.kind or UserWarning, stacklevel=_user_stacklevel())
        except Warning as error:
            raised = raised or error
    return raised


def _refit_refused_up_front(
    result: Any,
    name: str,
    estimand: str,
    precomputed: Any,
    is_longitudinal: bool,
    is_mediation: bool,
    is_cl: bool,
    is_atmle: bool,
) -> bool:
    """Whether the call refuses a refitting check before pricing it, as its loop does."""
    from . import _learner_families as families
    from . import _learner_longitudinal as longitudinal

    if name == "reassignment":
        return precomputed is not None
    if is_longitudinal and longitudinal.refit_refusal(result, name, estimand) is not None:
        return True
    if is_atmle and not families.atmle_has_working_models(result):
        return True
    if is_mediation and getattr(result, "estimator", None) is None:
        return True
    return bool(is_cl or precomputed is not None)


def _with_price(
    check: LearnerCheck, price: Any, result: Any, plan_only: bool, own: int | None
) -> LearnerCheck:
    """The check with its priced refits: numbers always, the sentence on a plan."""
    from . import _learner_cost

    if price is None or check.status not in ("planned", "ran", "failed"):
        return check
    text, values = _learner_cost.statement(result, price.record, upper=price.upper, own=own)
    text = " ".join(part for part in (text, *price.not_priced) if part)
    reading = f"{check.reading} {text}" if plan_only and text else check.reading
    return replace(check, reading=reading, values={**check.values, **values})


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
    from . import _learner_longitudinal as longitudinal

    reading = _opt_in_reading(test)
    if longitudinal.is_longitudinal(result):
        line = longitudinal.ladder_line(result, estimand)
        if line is not None:
            reading += " " + line
        if longitudinal.variant(result) == "SurvivalCTMLE":
            reading += (
                " The collaborative fit reports no standard error, so the ladder reads its "
                "plug-in spread and makes no separation claim."
            )
    return LearnerCheck(
        name="subsample",
        status="ran",
        measured=base.measured,
        reading=reading,
        would_show=base.would_show,
        cannot_show=base.cannot_show,
        refits=planned,
        flagged=True if getattr(test, "passed", None) is False else None,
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
