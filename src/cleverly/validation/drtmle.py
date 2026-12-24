r"""Is the curve a doubly-robust fit reports the one it solved for?

A :class:`~cleverly.DRTMLE` fit records three solved scores and then reports an influence
curve built from the arrays those solves left behind.  :mod:`cleverly.validation.score`
checks both ends of that -- the scores the targeting step recorded, and the mean of the
curve the estimate is built from.  What nothing checked until this module is that they are
the same statement about the same state, and they were not:

.. code-block:: text

    equation (9), as solved     Pn[ H_g (A - g*) ]        g* RAW,       from solve_mechanism
    D*_g, as reported           Qr/g-bar* (1_a - g-bar*)  g* TRUNCATED, from reduced_corrections

Both read one array.  Only one truncated it in the *residual*, and the covariate's
denominator was truncated in both -- so the two expressions were identical on every row the
bound left alone and differed on every row it clipped.  A single clipped row of 600 was
enough to leave the reported curve uncentred at ``2e-04`` while all three fluctuation rows
reported their scores solved to ``1e-11``. This module makes that mismatch impossible to hide: it
recomputes each correction's empirical mean **from the exact returned state**, compares it
with the score the solver recorded, and reports the discrepancy as :math:`\Delta_g` and
:math:`\Delta_Q` alongside the clipping bias :math:`B_{clip}` that explained it.

With a treatment policy, the score and correction read the same working treatment
probabilities. Automatic tilts are free. Numeric tilts carry the constrained endpoints.
The reduced regression keeps its own fitted bounds through a held retarget.

Two failures, and they are not the same failure
-----------------------------------------------

*An identity residual* -- :math:`\Delta_g` or :math:`\Delta_Q` above roundoff -- is a
**software defect**.  The fit solved one expression and reported another, and no amount of
further iteration would fix it because the loop is not posing the equation the curve needs.

*A correction score* -- :math:`P_n[w D^*_g]` or :math:`P_n[w D^*_Q]` above the inferential
tolerance -- is a **fit that did not solve its equations**, which is the ordinary thing
:mod:`cleverly.validation.score` is about, reported per arm and per equation so that a
reader can see which one.

Both are reported through :class:`~cleverly.validation.score.ScoreCheck`, which is what
``summary()`` prints from, and each keeps its own wording there.

*And a row that is neither.*  A fit guarding one nuisance solves one of the two extra
equations, so its curve subtracts one correction -- and the other term is still reported
here, marked :attr:`~CorrectionRow.solved` ``False``, as the diagnostic saying what is
**not** in this curve.  Such a row is not a failure and cannot be one: nothing subtracts
it. This row also guards partial fits against subtracting a correction they did not solve for.
The instrument's first run against a ``guard=("g",)`` fit reported :math:`2.8\times10^{-3}`
at arm 1 with **no** row clipped and no equation (9) anywhere in the fit -- and at the time
the curve subtracted that term anyway.  It no longer does; the row that found it stays.

Five conditions on how the identity is checked, each ruling out a way of passing for the
wrong reason, and all five are in the code below rather than in this docstring's good
intentions:

* **per arm**, never only on the ATE -- arm-specific errors cancel in a difference, and the
  ATE curve is the rowwise difference of the arm curves;
* **before** the contrast is constructed;
* with the **row weights** included, since every score here is weighted;
* on **one outcome scale**.  :math:`Q_r` and the fluctuation's residual live on the
  ``[0, 1]`` scaled outcome; the reported curve carries
  :attr:`~cleverly.utils.bounds.OutcomeScaler.range`.  Everything here is reported on the
  **outcome's own scale**, so that a correction score and ``se / sqrt(n)`` are comparable
  numbers rather than two quantities a factor of ``range`` apart -- which is the same trap
  in a second place;
* with separate checks for changes on correction readout and for bound contact.
  A probability exactly at a limit can pass through unchanged.

What the truncation diagnostics describe
----------------------------------------

:attr:`CorrectionCheck.contract` summarizes recorded activity. It does not establish
coverage, empirical support or equality with an unconstrained fit. The treatment
entry, accepted production updates and exit are distinct stages. An interior exit
can follow earlier clipping. Automatic treatment tilts have no treatment limits.
Reference contacts in their audits are hypothetical. The signed reduced regression
margin still uses the fitted reduction's bounds.

The observation mechanism on a missing-outcome fit has separate entry and exit
diagnostics. Its reduced margin combines the treatment and observation regressions.
:data:`MARGIN_ACTIVE` flags proximity at readout. :attr:`CorrectionCheck.passed`
depends on the score and identity checks alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._continuous_survival_family import refuse_continuous_survival
from .._summary import Detail, Summary, check_detail
from .._trial_family import refuse_augmented_trial
from ..estimators._strata import stratum_probabilities
from ..estimators.composite import complement_form, composite_clipping_mask, targeting_inputs
from ..estimators.tmle import correction_parts, reported_mechanism
from ..utils.frames import emit_frame
from ..utils.records import sentinel_equality

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..estimators.base import TMLEResult
    from ..estimators.reduced import ReducedSet
    from ..estimators.targeting import ReductionFluctuation

__all__ = [
    "IDENTITY_TOLERANCE",
    "MARGIN_ACTIVE",
    "CorrectionCheck",
    "CorrectionRow",
    "correction_check",
]

#: How far a state identity may miss before it is called a defect, on the outcome's scale.
#: A number rather than a judgement, and the gap either side of it is what makes it one:
#: the residual is at most ``3.3e-19`` on ``make_nonlinear_bounded`` at ``n = 400``, seeds 0
#: to 4, where the identity holds.  The defect this check was written for (commit
#: ``c8bd43e4``) left ``1.3e-04`` on a ``nonlinear_dgp`` draw at ``n = 400``, before that law's
#: propensity was bounded to ``[0.05, 0.95]``, and its smallest observed real failure was
#: ``7e-08``.  The current targeting no longer produces the defect, so those two values are
#: not re-measurable.  So this sits seven orders above the arithmetic and four
#: below the defect, and it is deliberately *not* expressed relative to the score: the
#: quantity is a difference of two evaluations of one expression, and its right value is
#: zero rather than something small compared with anything.
IDENTITY_TOLERANCE = 1e-12

#: How near a bound a mechanism has to come before :attr:`CorrectionCheck.contract` calls the
#: truncation *active*, as a fraction of the interval between the bounds.  A threshold on the
#: **label** and not on the columns it reads, deliberately: :attr:`CorrectionRow.margin` and
#: :attr:`CorrectionRow.gr1_margin` stay thresholdless so a test can pick its own, and this is
#: the one place a number is needed, because a scope label has to come out of a comparison.
#:
#: The gap either side of it is what makes it a number rather than a judgement.  On the draw
#: the centring mismatch was found on the exit margin is ``1.2e-06`` and on its sibling it
#: is ``0.14``; over a 96-fit dispatch ``weak-overlap``'s median
#: margin is **exactly** ``0.0e+00`` at two of three sizes while the three ordinary processes
#: sit at ``0.11`` to ``0.20``.  So this sits two orders above the active regime and three below
#: the inactive one.
MARGIN_ACTIVE = 1e-4


@sentinel_equality
@dataclass(frozen=True)
class CorrectionRow:
    """One arm, one equation, one draw: what was solved against what is reported.

    Attributes
    ----------
    equation:
        ``"D*_g"`` -- equation (9), the mechanism tilt -- or ``"D*_Q"``, equation (10).
    stored:
        The score the targeting step recorded for this arm's column of that equation, or
        ``nan`` when this fit solved no such equation.  The record is *faithful*: it is a
        genuine evaluation of the expression the solver posed, which is why the identity
        below is a statement about two expressions rather than about two states.
    reported:
        :math:`P_n[w D^*]` for the same arm, recomputed from the returned state through the
        very expression the reported curve subtracts -- or, where :attr:`solved` is
        ``False``, would subtract if the fit had solved for it.  Built by
        :func:`~cleverly.inference.influence.reduced_correction_parts`, which forms both
        terms whatever the guard is precisely so this row exists.
    clip_bias:
        :math:`B_{clip}(a) = P_n[w\\,Q_r/g^b\\,(g - g^b)]` for the ``"D*_g"`` row, ``nan``
        for the other. Before bounded targeting it reproduced **minus** :attr:`residual` to
        floating point, which made it a check on the centring diagnosis rather than merely a new
        column; the sign is the orientation
        :attr:`~cleverly.inference.influence.CorrectionParts.clip_bias` defines it in,
        and the two differed because one residual read :math:`1_a - g` and the other
        :math:`1_a - g^b`. Policy fits use their working probabilities directly, giving
        zero bias on readout even when previous updates clipped.
    clipped:
        Rows changed by truncation when constructing the final corrections. A working
        endpoint enters directly, even when it lies exactly at a limit.
    margin:
        Minimum distance to a treatment limit at exit divided by the interval width.
        Zero indicates contact. Positive infinity denotes a free tilt.
    initial_clipped:
        Initial treatment projections counted in row-arm pairs. A binary projection
        counts both arms. On policy fits only production rows of positive mass count.
    gr1_margin:
        Signed minimum distance of raw gr1 to its fitted limits divided by the
        interval width. Zero denotes contact and negative values mark excursions.

        **On a missing-outcome fit this column carries something else**, because
        :math:`g_{r,1}` does not exist in that construction: it is the smaller of
        :math:`\\gamma_a`'s margin against ``g_bounds`` and :math:`\\gamma_\\Delta`'s
        against ``[nuisance_bound, 1]``.  The column is reused rather than renamed because
        it plays the same role -- the truncation with no assumption behind it -- and
        :attr:`CorrectionCheck.truncations_active` names it for what it is on each path.
    observation_clipped:
        How many ``(row, arm)`` cells of the **initial observation** mechanism
        :math:`\\hat\\pi(a, W)` lie outside ``[nuisance_bound, 1]``.  The counterpart of
        :attr:`initial_clipped` for the second mechanism a missing-outcome fit divides by,
        and ``0`` on a fit that has no such mechanism.

        It exists because the two are truncated **separately** and neither implies the
        other: a randomized trial's treatment mechanism is flat by design and cannot clip,
        while :math:`\\hat\\pi` is a fitted probability that can sit at its floor on a
        large share of rows.  Reading only :attr:`initial_clipped` there reports
        :attr:`CorrectionCheck.contract` as ``"theorem"`` on a fit whose observation
        mechanism is pinned, which is the one direction a scope label must not err in.
    observation_margin:
        The closest the targeted observation mechanism :math:`\\pi^*` comes to either end of
        ``[nuisance_bound, 1]``, as a fraction of that interval -- :attr:`margin`'s
        counterpart, two-sided for the same reason.  ``nan`` on a fit with no observation
        mechanism, which is a sentinel and not a zero: there is nothing to be close to.

    solved:
        Whether this fit solved the equation the correction comes from. The flag is also the
        question of whether the term is in the reported curve, because
        :meth:`~cleverly.inference.influence.CorrectionParts.total` selects on the same
        guard.  ``False`` on a single-guard fit's other equation, and such a row is
        informational: :meth:`CorrectionCheck.correction_failures` does not read it, since
        a term nothing subtracts cannot make an interval wrong however large it is.

    :attr:`clip_bias` and :attr:`margin` are ``nan`` on the rows that do not carry them,
    which is a sentinel and not an unknown -- so two such rows are the same row, and
    :func:`~cleverly.utils.records.sentinel_equality` is what says so.  The generated
    ``__eq__`` said it only by accident and stopped saying it on Python 3.13; that module
    has the five-line reproduction.
    """

    draw: int
    arm: float
    label: str
    equation: str
    stored: float
    reported: float
    clipped: int
    solved: bool
    clip_bias: float = float("nan")
    margin: float = float("nan")
    initial_clipped: int = 0
    gr1_margin: float = float("nan")
    observation_clipped: int = 0
    observation_margin: float = float("nan")
    #: The basis term of a projection's row, or ``None`` on an arm-mean fit: a DR-TMLE
    #: projection solves equations (9) and (10) once per arm and term (P1 PR 3).
    term: str | None = None
    #: Exact numeric-limit contact on positive-weight production rows.
    entry_contact: bool = False
    #: None when there is no production update audit for a constrained treatment.
    update_contact: bool | None = None
    #: Whether a production update actually changed a probability by clipping.
    update_clipped: bool = False

    @property
    def residual(self) -> float:
        """:math:`\\Delta` -- the stored score minus the reported term's mean.

        ``nan`` when there is no stored score to compare against, which is not a pass: it
        is the absence of a check, and :attr:`solved` is what says so.
        """
        return self.stored - self.reported

    @property
    def name(self) -> str:
        """How this row is named wherever it is reported, arms by the caller's own label."""
        return f"mean ({self.equation})[{self.label}]"


@dataclass(frozen=True)
class CorrectionCheck:
    """Every arm's correction, against the score that was solved and against the tolerance.

    Empty -- and :attr:`passed` -- for any fit that reports no corrections, which is every
    fit but :class:`~cleverly.DRTMLE` with a non-empty guard.

    A guarded fit gets ``2 * arms`` rows whatever its guard is, of which ``len(guard)`` per
    arm are *judged*: the rest are the terms this fit's curve does not subtract, reported
    because they are the only thing that says what the guard left on the table.  Three
    things coincide on every row, and it is worth stating as one fact rather than three:
    the equation was solved, :attr:`CorrectionRow.stored` is finite, and the term is in the
    curve.

    Parameters
    ----------
    rows : tuple of CorrectionRow
        One row per arm, draw and correction.
    tolerance : float
        Multiplier of ``std_error / sqrt(n)`` that a correction's mean may reach.
    identity_tolerance : float
        Bar for an identity residual before it is put on the reported scale.
    n : int
        Rows of the fit.
    std_error : float
        Standard error the correction bar uses.
    scale : float, default 1.0
        The outcome scale the rows are reported on; dividing by it gives the ``[0, 1]``
        quantities the equations were solved in.
    backend : str or None, default None
        Dataframe backend of the fit's data, which :meth:`to_frame` returns.
    cross_fitted : bool
        Whether any draw cross-fitted its nuisances.
    """

    rows: tuple[CorrectionRow, ...]
    tolerance: float
    identity_tolerance: float
    n: int
    std_error: float
    #: The outcome scale the rows are reported on, so a reader can get back to the
    #: ``[0, 1]`` quantities the equations were solved in.
    scale: float = 1.0
    #: Name of the dataframe backend the fit's data arrived in, so that
    #: :meth:`to_frame` honours "results come back in the backend you passed in"
    #: without a caller having to thread the container back in by hand.
    backend: str | None = None
    #: Required declaration of whether any draw cross-fitted its nuisances.
    cross_fitted: bool = field(kw_only=True)

    @property
    def threshold(self) -> float:
        """The inferential bar a correction's mean is held to, ``tolerance * se / sqrt(n)``."""
        return float(self.tolerance * self.std_error / np.sqrt(self.n))

    @property
    def identity_threshold(self) -> float:
        """The bar an identity residual is held to, on the reported scale."""
        return float(self.identity_tolerance * max(1.0, self.scale))

    def identity_failures(self) -> tuple[CorrectionRow, ...]:
        """Rows where the solver's expression and the curve's are not the same one.

        Returns
        -------
        tuple of CorrectionRow
            Rows whose identity residual exceeds :attr:`identity_threshold`.
        """
        return tuple(
            row
            for row in self.rows
            if np.isfinite(row.residual) and abs(row.residual) > self.identity_threshold
        )

    def correction_failures(self) -> tuple[CorrectionRow, ...]:
        """Rows whose correction is not negligible at the state the fit returned.

        Only the rows the curve actually subtracts.  A term a fit did not solve for is not
        in its curve and cannot make its interval wrong however large it is, so an
        unsolved row is reported and judged against nothing -- see
        :attr:`CorrectionRow.solved`.  Dropping the ``row.solved`` here fails a correct
        single-guard fit, a mutation the partial-guard tests were watched
        against.

        Returns
        -------
        tuple of CorrectionRow
            Solved rows whose reported correction exceeds :attr:`threshold`.
        """
        return tuple(row for row in self.rows if row.solved and abs(row.reported) > self.threshold)

    @property
    def passed(self) -> bool:
        """Whether no row fails its identity bar and no solved row fails the correction bar.

        True on an empty check: a fit that reports no corrections has nothing to fail.
        """
        return not self.identity_failures() and not self.correction_failures()

    def __bool__(self) -> bool:
        return self.passed

    @property
    def clipped(self) -> int:
        """Largest per-draw count of rows changed on final correction readout."""
        return max((row.clipped for row in self.rows), default=0)

    @property
    def margin(self) -> float:
        """The closest any draw's targeted mechanism comes to its bounds, as a fraction."""
        return min((row.margin for row in self.rows), default=float("nan"))

    @property
    def initial_clip_share(self) -> float:
        """The worst draw's share of ``(row, arm)`` pairs clipped at the *initial* mechanism.

        A share rather than the count :attr:`CorrectionRow.initial_clipped` carries, so that
        two sizes are comparable; the worst draw rather than the mean of them, because
        :attr:`contract` is a statement about the fit and one bound-active draw makes the
        whole report one.
        """
        arms = len({row.arm for row in self.rows})
        pairs = self.n * arms
        if not self.rows or pairs == 0:  # pragma: no cover - a guarded fit has both
            return float("nan")
        return max(row.initial_clipped for row in self.rows) / pairs

    @property
    def gr1_margin(self) -> float:
        """The closest any draw's :math:`g_{r,1}` comes to its bounds, as a fraction.

        Signed, so at or below zero says the truncation is active -- see
        :attr:`CorrectionRow.gr1_margin`.
        """
        return min((row.gr1_margin for row in self.rows), default=float("nan"))

    @property
    def has_observation_mechanism(self) -> bool:
        """Whether this fit targets an observation mechanism separately from ``g``.

        True exactly on a missing-outcome fit, which is the only construction here that
        divides by two mechanisms and truncates them at two different bounds.
        """
        return any(np.isfinite(row.observation_margin) for row in self.rows)

    @property
    def observation_clip_share(self) -> float:
        """The worst draw's share of cells clipped at the *initial* observation mechanism.

        ``nan`` -- not ``0.0`` -- on a fit with no such mechanism, because a zero would
        read as "nothing clipped" where the truth is "nothing to clip", and
        :attr:`truncations_active` must not name a truncation that does not exist.
        """
        arms = len({row.arm for row in self.rows})
        pairs = self.n * arms
        if not self.rows or pairs == 0 or not self.has_observation_mechanism:
            return float("nan")
        return max(row.observation_clipped for row in self.rows) / pairs

    @property
    def observation_margin(self) -> float:
        """The closest any draw's :math:`\\pi^*` comes to ``[nuisance_bound, 1]``."""
        return min((row.observation_margin for row in self.rows), default=float("nan"))

    @property
    def _truncation_count(self) -> int:
        """Number of diagnostic stages or margins available on the route."""
        if not self.rows:
            return 0
        if self.has_observation_mechanism:
            return 5
        if self.margin == float("inf"):
            return 1
        return 4 if any(row.update_contact is not None for row in self.rows) else 3

    @property
    def truncations_active(self) -> tuple[str, ...]:
        """Recorded projections, contacts and margins within :data:`MARGIN_ACTIVE`.

        A free treatment fit checks the reduced regression alone. Numeric policy
        fits also check treatment entry, audited production updates and exit.
        Missing-outcome fits check both mechanisms at entry and exit and the
        combined reduced margin. A missing update audit gives no path information.
        """
        active = []
        if self.initial_clip_share > 0.0 or any(row.entry_contact for row in self.rows):
            active.append("g-hat at the initial fit")
        if np.isfinite(self.observation_clip_share) and self.observation_clip_share > 0.0:
            active.append("pi-hat at the initial fit")
        if any(row.update_contact or row.update_clipped for row in self.rows):
            active.append("g* during targeting")
        if np.isfinite(self.margin) and self.margin <= MARGIN_ACTIVE:
            active.append("g* at the exit")
        if np.isfinite(self.observation_margin) and self.observation_margin <= MARGIN_ACTIVE:
            active.append("pi* at the exit")
        if np.isfinite(self.gr1_margin) and self.gr1_margin <= MARGIN_ACTIVE:
            # `g_r1` does not exist in the missing-outcome construction; the column carries
            # the gamma reductions there, so the label says which object it is about.
            active.append("gamma_a / gamma_m" if self.has_observation_mechanism else "g_r1")
        return tuple(active)

    @property
    def contract(self) -> str:
        """Compatibility label for descriptive truncation diagnostics.

        ``"bound-active"`` means a diagnostic flagged activity. The historical name
        ``"theorem"`` means only that none did. Neither label establishes coverage,
        empirical support or equality of solver trajectories. A fit without
        corrections returns ``"none"``. These labels do not affect :attr:`passed`.
        """
        if not self.rows:
            return "none"
        return "bound-active" if self.truncations_active else "theorem"

    def to_frame(self, data: Any = None) -> Any:
        """Return one row per arm, draw and correction, in the fit's dataframe backend.

        Parameters
        ----------
        data : Any, default None
            A frame whose backend the result follows; ``None`` uses the fit's own backend.

        Returns
        -------
        DataFrame
            The rows' fields, with ``solved`` marking the rows :attr:`passed` judges.
        """
        payload = {
            "draw": [row.draw for row in self.rows],
            "arm": [row.label for row in self.rows],
            "equation": [row.equation for row in self.rows],
            "stored": [row.stored for row in self.rows],
            "reported": [row.reported for row in self.rows],
            "residual": [row.residual for row in self.rows],
            "clip_bias": [row.clip_bias for row in self.rows],
            "clipped": [row.clipped for row in self.rows],
            "margin": [row.margin for row in self.rows],
            "entry_contact": [row.entry_contact for row in self.rows],
            "update_contact": [row.update_contact for row in self.rows],
            "update_clipped": [row.update_clipped for row in self.rows],
            "initial_clipped": [row.initial_clipped for row in self.rows],
            "gr1_margin": [row.gr1_margin for row in self.rows],
            "observation_clipped": [row.observation_clipped for row in self.rows],
            "observation_margin": [row.observation_margin for row in self.rows],
            # Which rows `reported` is being judged on. Without it a partial-guard frame
            # carries a large number in a column of small ones and says nothing about why.
            "solved": [row.solved for row in self.rows],
        }
        return emit_frame(payload, data, backend=self.backend)

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the check.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints the header, one row per arm and correction, the reading and
            the notes. ``"full"`` adds how close each split's models come to their caps.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._score_summary import correction_summary

        return correction_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._score_summary import correction_repr

        return correction_repr(self)


def correction_check(
    result: TMLEResult,
    *,
    tolerance: float,
    identity_tolerance: float = IDENTITY_TOLERANCE,
    std_error: float | None = None,
) -> CorrectionCheck:
    """Recompute every arm's corrections from the state each draw returned.

    Free: array arithmetic on what the fit already carries, refitting nothing. Every draw,
    never draw zero alone -- a repeated fit combines marginal reports but a defect in any
    draw still matters, and the draw that clips is not usually the first.

    The treatment, the observation indicator and the mechanism come through
    :func:`~cleverly.estimators.composite.targeting_inputs`, so a composite-indicator fit is
    checked at the composite indicator and the composite mechanism it was targeted with.

    Parameters
    ----------
    result : TMLEResult
        A fitted point-treatment result.
    tolerance : float
        Multiplier of ``se / sqrt(n)`` that a correction's mean may reach and still pass.
    identity_tolerance : float, default 1e-12
        Bar for an identity residual, on the reported scale for outcomes whose span is at most
        one and scaled by the span otherwise.
    std_error : float or None, default None
        Standard error the bar uses; ``None`` reads the fit's own reference standard error.

    Returns
    -------
    CorrectionCheck
        One row per arm and correction; empty for a fit that reports no corrections.
    """
    refuse_augmented_trial(result, "correction_check", "report")
    refuse_continuous_survival(result, "correction_check")
    data = result.data
    weights = np.asarray(data.weights, dtype=float).reshape(-1)
    reference = _reference_se(result) if std_error is None else float(std_error)

    rows: list[CorrectionRow] = []
    for draw, repeat in enumerate(result.repeats):
        data, nuisance = targeting_inputs(result, repeat.nuisance)
        scaler = nuisance.scaler
        scaled = scaler.scale(data.outcome)
        # The report is on the outcome's own scale, which is the scale the estimate and its
        # standard error are on. Every quantity below is a linear functional of the scaled
        # residual, so one factor converts all of them -- and leaving it out would compare
        # a correction against a threshold `range` times too tight (or too loose), which is
        # lesson 8's pattern in the place it is easiest to miss.
        scale = float(scaler.range)
        for fluctuation in repeat.fluctuations.values():
            reduction = fluctuation.reduction
            if reduction is None:
                continue
            parts = correction_parts(data, nuisance, fluctuation, fluctuation.targeted, scaled)
            if parts is None:  # pragma: no cover - reduction implies parts
                continue
            clipped = int(np.count_nonzero(parts.clipped))
            mechanism = fluctuation.mechanism
            final = reported_mechanism(nuisance, fluctuation, reduction.reduced.arms)
            if parts.d_a is not None and parts.d_m is not None and parts.d_y is not None:
                margin = _margin(final, reduction.bounds)
                observation = reduction.observation
                missingness = nuisance.missingness
                if (
                    mechanism is None
                    or observation is None
                    or missingness is None
                    or reduction.missingness_bound is None
                ):
                    raise ValueError(
                        "a missing-outcome correction needs a targeted treatment mechanism, "
                        "a targeted observation mechanism, the initial observation "
                        "mechanism, and the bound both of the latter were formed at"
                    )
                missingness_bound = float(reduction.missingness_bound)
                observation_bounds = (missingness_bound, 1.0)
                initial_clipped = int(
                    np.count_nonzero(nuisance.propensity.truncate(reduction.bounds).clipped)
                )
                # The second mechanism this fit divides by, at the second bound.  It is
                # counted separately from `initial_clipped` and not folded into it because
                # the two are truncated separately and neither implies the other: on a
                # randomized trial `g-hat` is flat by design and cannot clip, so a fit
                # reading only the propensity reports `contract == "theorem"` however much
                # of `pi-hat` is pinned at its floor.
                initial_pi = np.asarray(missingness, dtype=float)
                observation_clipped = int(
                    np.count_nonzero((initial_pi < missingness_bound) | (initial_pi > 1.0))
                )
                observation_margin = _margin(observation.propensity, observation_bounds)
                gamma_margin = min(
                    _margin(reduction.reduced.gamma_a, reduction.bounds),
                    _margin(reduction.reduced.gamma_m, observation_bounds),
                )
                stored = {
                    "D*_A": _marginal_scores(
                        mechanism.score,
                        data,
                        len(reduction.reduced.arms),
                        arm_major=len(reduction.reduced.arms) > 2,
                    ),
                    "D*_M": _marginal_scores(
                        observation.score,
                        data,
                        len(reduction.reduced.arms),
                        arm_major=True,
                    ),
                    "D*_Y": _marginal_scores(
                        reduction.score,
                        data,
                        len(reduction.reduced.arms),
                        arm_major=False,
                    ),
                }
                reported = {"D*_A": parts.d_a, "D*_M": parts.d_m, "D*_Y": parts.d_y}
                for column, arm in enumerate(reduction.reduced.arms):
                    for equation in ("D*_A", "D*_M", "D*_Y"):
                        values = stored[equation]
                        rows.append(
                            CorrectionRow(
                                draw=draw,
                                arm=float(arm),
                                label=str(data.arm_label(arm)),
                                equation=equation,
                                stored=scale * float(values[column]),
                                reported=scale * float(np.mean(weights * reported[equation][arm])),
                                clipped=clipped,
                                margin=margin,
                                initial_clipped=initial_clipped,
                                gr1_margin=gamma_margin,
                                observation_clipped=observation_clipped,
                                observation_margin=observation_margin,
                                solved=True,
                            )
                        )
                continue
            margin, initial_clipped, gr1_margin = _complete_margins(
                nuisance, reduction, final, weights
            )
            entry_contact, update_contact, update_clipped = _production_contacts(reduction)
            if reduction.reduced.n_terms is not None:
                rows.extend(
                    _term_rows(
                        draw,
                        data,
                        nuisance,
                        reduction,
                        mechanism,
                        parts,
                        weights=weights,
                        scale=scale,
                        clipped=clipped,
                        margin=margin,
                        initial_clipped=initial_clipped,
                        gr1_margin=gr1_margin,
                        entry_contact=entry_contact,
                        update_contact=update_contact,
                        update_clipped=update_clipped,
                    )
                )
                continue
            if result.extra.get("missing_data") == "composite":
                initial_clipped = int(
                    np.count_nonzero(
                        composite_clipping_mask(
                            repeat.nuisance, result.config.g_bounds, result.config.missingness_bound
                        )
                    )
                )
            stored_g = (
                _marginal_scores(
                    mechanism.score,
                    data,
                    len(reduction.reduced.arms),
                    arm_major=not complement_form(nuisance.propensity),
                )
                if mechanism is not None
                else np.zeros(0)
            )
            stored_q = _marginal_scores(
                reduction.score, data, len(reduction.reduced.arms), arm_major=False
            )
            for column, arm in enumerate(reduction.reduced.arms):
                # `reduced_mechanism_covariate` and `reduced_outcome_submodel` both build
                # their columns in `reduced.arms` order, so the stored score's column and
                # this arm's correction are the same equation -- read by position rather
                # than by a name neither array carries.
                rows.append(
                    CorrectionRow(
                        draw=draw,
                        arm=float(arm),
                        label=str(data.arm_label(arm)),
                        equation="D*_g",
                        stored=(
                            scale * float(stored_g[column])
                            if stored_g.size > column
                            else float("nan")
                        ),
                        reported=scale * float(np.mean(weights * parts.d_g[arm])),
                        clip_bias=scale * float(np.mean(weights * parts.clip_bias[arm])),
                        clipped=clipped,
                        margin=margin,
                        initial_clipped=initial_clipped,
                        gr1_margin=gr1_margin,
                        entry_contact=entry_contact,
                        update_contact=update_contact,
                        update_clipped=update_clipped,
                        # `parts.guard` rather than `reduction.guard`: the selection has to
                        # come from the object the curve selected with, for the same reason
                        # the means come from the arrays the curve carries.
                        solved="Q" in parts.guard,
                    )
                )
                rows.append(
                    CorrectionRow(
                        draw=draw,
                        arm=float(arm),
                        label=str(data.arm_label(arm)),
                        equation="D*_Q",
                        stored=(
                            scale * float(stored_q[column])
                            if stored_q.size > column
                            else float("nan")
                        ),
                        reported=scale * float(np.mean(weights * parts.d_q[arm])),
                        clipped=clipped,
                        margin=margin,
                        initial_clipped=initial_clipped,
                        gr1_margin=gr1_margin,
                        entry_contact=entry_contact,
                        update_contact=update_contact,
                        update_clipped=update_clipped,
                        solved="g" in parts.guard,
                    )
                )
    return CorrectionCheck(
        rows=tuple(rows),
        tolerance=tolerance,
        identity_tolerance=identity_tolerance,
        n=int(data.n),
        std_error=reference,
        scale=float(result.nuisance.scaler.range),
        backend=result.data.backend,
        cross_fitted=any(repeat.nuisance.folds.n_folds > 1 for repeat in result.repeats),
    )


def _production_contacts(reduction: ReductionFluctuation) -> tuple[bool, bool | None, bool]:
    """Read numeric contacts on accepted production states, excluding reference groups."""
    policy = reduction.treatment_policy
    if policy is None or policy.treatment_bounds is None:
        return False, None, False
    entry = any(
        a.lower_contacts or a.upper_contacts
        for a in reduction.entry_audit
        if a.population == "production"
    )
    blocks = [
        block
        for step in reduction.treatment_audit
        if step.get("population") == "production"
        for block in cast("tuple[dict[str, object], ...]", step.get("blocks", ()))
        if block.get("positive_rows")
    ]
    clipped = any(block.get("clipped") for block in blocks)
    contact = clipped or any(b.get("lower_contacts") or b.get("upper_contacts") for b in blocks)
    available = all("lower_contacts" in b and "upper_contacts" in b for b in blocks)
    return entry, contact if contact or (blocks and available) else None, clipped


def _complete_margins(
    nuisance: Any, reduction: ReductionFluctuation, final: np.ndarray, weights: np.ndarray
) -> tuple[float, int, float]:
    """Treatment exit margin, entry projections and fitted gr1 margin on production."""
    active = reduction.treatment_policy
    reduced = cast("ReducedSet", reduction.reduced)
    if active is None:
        return (
            _margin(final, reduction.bounds),
            int(np.count_nonzero(nuisance.propensity.truncate(reduction.bounds).clipped)),
            _margin(reduced.gr1, reduction.bounds),
        )
    fitted = reduced.treatment_policy
    if fitted is None:
        raise ValueError("a treatment policy requires the fitted reduction's gr1 bounds")
    required = weights > 0
    # Infinity is neutral across draws. Hypothetical reference contacts live on
    # the treatment audit and cannot activate the treatment truncation label.
    margin = (
        float("inf")
        if active.treatment_bounds is None
        else _margin(final[required], active.treatment_bounds)
    )
    projected = sum(a.projected for a in reduction.entry_audit if a.population == "production")
    return margin, projected, _margin(reduced.gr1[required], fitted.reduced_bounds)


def _term_rows(
    draw: int,
    data: Any,
    nuisance: Any,
    reduction: Any,
    mechanism: Any,
    parts: Any,
    *,
    weights: np.ndarray,
    scale: float,
    clipped: int,
    margin: float,
    initial_clipped: int,
    gr1_margin: float,
    entry_contact: bool,
    update_contact: bool | None,
    update_clipped: bool,
) -> list[CorrectionRow]:
    """One row per arm, basis term and equation of a DR-TMLE projection (P1 PR 3).

    Each solved equation is its own identity, so each pairs the stored score of its column
    with the weighted mean of its term's correction. Equation (10) and the two-arm mechanism
    tilt store their columns term-major (``j K + k``); the armwise tilt above two arms stores
    each arm's ``p`` columns together (``k p + j``). Strata are refused for a projection.
    """
    arms = reduction.reduced.arms
    k, p = len(arms), int(reduction.reduced.n_terms)
    terms = tuple(nuisance.effect_modification.terms)
    complement = complement_form(nuisance.propensity)
    stored_g = np.zeros(0) if mechanism is None else np.asarray(mechanism.score, dtype=float)
    stored_q = np.asarray(reduction.score, dtype=float)
    rows: list[CorrectionRow] = []
    for column, arm in enumerate(arms):
        for j, term in enumerate(terms):
            g_index = j * k + column if complement else column * p + j
            q_index = j * k + column
            for equation, stored, index, values, solved, extra in (
                ("D*_g", stored_g, g_index, parts.d_g[arm][:, j], "Q" in parts.guard, True),
                ("D*_Q", stored_q, q_index, parts.d_q[arm][:, j], "g" in parts.guard, False),
            ):
                rows.append(
                    CorrectionRow(
                        draw=draw,
                        arm=float(arm),
                        label=f"{data.arm_label(arm)} [{term}]",
                        equation=equation,
                        stored=(
                            scale * float(stored[index]) if stored.size > index else float("nan")
                        ),
                        reported=scale * float(np.mean(weights * values)),
                        clip_bias=(
                            scale * float(np.mean(weights * parts.clip_bias[arm][:, j]))
                            if extra
                            else float("nan")
                        ),
                        clipped=clipped,
                        margin=margin,
                        initial_clipped=initial_clipped,
                        gr1_margin=gr1_margin,
                        entry_contact=entry_contact,
                        update_contact=update_contact,
                        update_clipped=update_clipped,
                        solved=solved,
                        term=term,
                    )
                )
    return rows


def _marginal_scores(scores: Any, data: Any, arms: int, *, arm_major: bool) -> np.ndarray:
    """Undo the stratum score normalization before comparing with marginal corrections.

    Each block stores ``P_n[I_s H residual / p_s]``. The marginal mean is the
    sum of those blocks times ``p_s``, under the fit's weights. Armwise mechanism
    solvers store all strata of one arm together; outcome solvers store all arms
    of one stratum together. Unstratified scores retain their original values.
    """
    values = np.asarray(scores, dtype=float)
    if not data.has_strata or not values.size:
        return values
    probabilities = np.asarray(stratum_probabilities(data), dtype=float)
    by_arm = (
        values.reshape(arms, data.n_strata) if arm_major else values.reshape(data.n_strata, arms).T
    )
    return np.asarray(by_arm @ probabilities, dtype=float)


def _margin(mechanism: Any, bounds: tuple[float, float]) -> float:
    """How close ``mechanism`` comes to either bound, as a fraction of the interval.

    Small means the constrained root is pressed against the feasible set's boundary, which
    is what "the truncation binds" looks like once the solve is constrained: no row is
    outside the bounds -- that is the point of the constraint -- so a count of rows outside
    them says nothing, and this says what the count used to.  Zero when a row sits exactly on
    a bound, which the bounded solve permits and the unconstrained one never produced.
    """
    lower, upper = float(bounds[0]), float(bounds[1])
    values = np.asarray(mechanism, dtype=float).reshape(-1)
    if values.size == 0 or not upper > lower:  # pragma: no cover - a fit always has both
        return float("nan")
    return float(np.min(np.minimum(values - lower, upper - values)) / (upper - lower))


def _reference_se(result: TMLEResult) -> float:
    """The largest reported standard error, which is what the score tolerance is built on."""
    # The plug-in accessor, because this number is a tolerance scale and not a claim.
    # A selector-path collaborative fit refuses ``std_error``.
    return max(
        (
            float(estimate.plugin_std_error)
            for estimate in result.estimates.values()
            if np.isfinite(estimate.plugin_std_error)
        ),
        default=1.0,
    )
