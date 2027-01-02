r"""What observation weights mean here, and what the reported variance is a variance of.

Weighting a causal estimator is not a single operation with a single meaning.  "Survey
weight", "inverse-probability-of-sampling weight", "frequency weight" and "calibrated
weight" describe different statistical experiments, and an implementation that multiplies
influence-curve values by a weight vector is correct for some of them and wrong for
others.  This module states which experiment this library assumes, what parameter it
therefore estimates, and where the assumption is known not to hold.

The estimand
------------

Let :math:`O = (W, A, \Delta, Y)` be the observed data and let :math:`w = w(O) \ge 0` be
the supplied weight, with :math:`0 < E_P[w] < \infty`.  Define the **tilted law**

.. math::

    dP_w = \frac{w\,dP}{E_P[w]} .

The parameter this library reports under weighting is the same causal functional it
reports without weighting, evaluated at that law:

.. math::

    \Psi_w(P) \;:=\; \Psi(P_w).

This is a statement about the whole procedure, not only about the final average.  Every
nuisance is fitted by weighted loss, so :math:`\hat g` and :math:`\hat{\bar Q}` estimate
:math:`P_w`-conditionals; the targeting step solves
:math:`\sum_i w_i H_i (Y_i - \bar Q_i) = 0`, which is the score under the weighted
empirical measure :math:`P_{n,w}`; and the plug-in is a :math:`w`-weighted average.  The
estimator is therefore *exactly* TMLE run on :math:`P_{n,w}` -- a single coherent object,
not an unweighted fit with weights applied at the end.

Two consequences follow immediately, and both are worth being explicit about:

* :math:`\Psi(P_w)` has a causal interpretation only if the identification assumptions
  (consistency, no interference, no unmeasured confounding, positivity) hold **under**
  :math:`P_w`.
  Weighting does not create identification; it moves the population in which
  identification is being claimed.
* A learner that ignores ``sample_weight`` is fitting the wrong conditional -- not merely
  a less efficient one.  Such learners warn at fit time
  (:func:`cleverly.learners._fitting`); heed the warning.

The influence curve
-------------------

Contaminate :math:`P` towards a point mass, :math:`P_t = (1-t)P + t\delta_o`, and push it
through the tilt.  Writing :math:`\bar w = E_P[w]`,

.. math::

    \left.\frac{d}{dt} P_{t,w}\right|_{t=0}
      = \frac{w(o)}{\bar w}\,\bigl(\delta_o - P_w\bigr),

so the contamination path in :math:`P` maps to the contamination path in :math:`P_w`
*scaled by* :math:`w(o)/\bar w`.  By the chain rule the efficient influence function of
:math:`\Psi_w` in the nonparametric model is

.. math::

    D^*_{\Psi_w}(o) \;=\; \frac{w(o)}{\bar w}\; D^*_{P_w}(o),

where :math:`D^*_{P_w}` is the ordinary efficient influence function of :math:`\Psi`
evaluated at the tilted law.  That is precisely what the library computes: the usual
influence curve, built from the weighted nuisance fits and centred at the weighted
estimate, multiplied row-wise by the normalised weight.  It is verified numerically, to
double precision and against a longhand statement of :math:`\Psi(P_w)`, in
``tests/unit/test_weighted_estimand.py`` -- including for weights that depend on the
outcome, where the tilt changes :math:`\bar Q` itself.

So the variance the library reports,
:math:`\widehat{\operatorname{Var}}(\hat\psi) = \operatorname{Var}_n(\tilde w D^*)/n`,
is the variance of an efficient estimator of :math:`\Psi(P_w)` **in the model where the
rows are i.i.d. draws of** :math:`(O_i, w_i)` **and** :math:`w_i` **is observed rather
than estimated.**  Everything below is a consequence of, or an exception to, that
sentence.

Over time
---------

Nothing above is about one time point, and :class:`~cleverly.longitudinal.LTMLE` reads
``weights=`` on exactly these terms.  With :math:`O = (W, L_1, A_1, C_1, \ldots, Y)` and
:math:`w = w(O)` a function of the observed row, the estimand is the same regimen
parameter at :math:`P_w`; every node's mechanism, every node's censoring factor and every
regression in the backward recursion is fitted by weighted loss; each node's fluctuation
solves :math:`\sum_i w_i h_t(i)\,(Z_t(i) - \bar Q^*_t(i)) = 0`; the plug-in is a weighted
average; and the reported curve is :math:`\tilde w_i D^*(O_i)` for the sequential
:math:`D^*`.  Verified against a longhand :math:`\Psi(P_w)` in
``tests/unit/test_weighted_estimand_longitudinal.py``, including for a weight that reads
the treatment, the censoring indicator, the time-varying confounder and the outcome --
where the tilt moves every one of those nuisances rather than only the covariate marginal.

**A weight is not a factor in the clever covariate**, and this is worth stating because
the refusal that preceded the implementation said it was.  :math:`h_t` divides by the
:math:`2T` treatment and censoring probabilities and by nothing else; the weight tilts the
population the parameter is defined in, and it enters the estimating equation as a
multiplier of each row's score, not as a denominator.  Putting :math:`w` inside
:math:`h_t` would divide the equation by the very tilt it is supposed to apply.

LTMLE's ``g_bounds="auto"`` bounds the cumulative product at
``min(0.01, 5 / (sqrt(n) log n))``, with ``n`` the Kish effective sample size of the
weights, so uneven weights resolve a bound no lower than the unit count would.  A
cumulative probability can naturally fall below 0.01 as follow-up grows even when each
factor is moderate, so the fit reports the raw-versus-bounded share at every node.

Under doubly-robust inference
-----------------------------

:class:`~cleverly.DRTMLE` reads ``weights=`` on the same terms, for **fixed analysis
weights**, and there is one thing more to check than there is anywhere else.  Its extra
score equations are stated in terms of *reduced-dimension regressions* of each nuisance's
residual on the other, and those have to be conditional expectations under :math:`P_w`
rather than :math:`P_0` -- which weighted loss gives -- **and** they have to condition on
and divide by the :math:`P_w`-mechanism rather than :math:`g_0`, which holds because they
are built from the weighted mechanism fit.  Neither is automatic from "every equation
carries :math:`w`", which is why it is checked: ``tests/unit/test_remainder_drtmle.py``
takes the whole second-order expansion at two tilted laws, and keeps the wrong transport as
a test rather than as a caveat.

An **estimated** weight is where that stops.  The argument above for the ordinary
estimator is that the interval conditions on the weights, which ``weights_estimated=``
declares.  That argument is about :math:`D^*`, and nothing read here derives the reduced
regressions of a random tilt.  So a ``DRTMLE`` fit with a non-empty ``guard`` and
``weights_estimated=True`` takes the ``"estimated_weight_plugin"`` status.  The status is
shown: ``ci``, ``pvalue`` and ``std_error`` return the plug-in values with the weights held
fixed, and the estimate carries the ``experimental`` label.  ``guard=()`` fits the ordinary
TMLE and keeps its interval.  An ``AdaptiveIPTW`` fit with a known treatment mechanism and
weights declared estimated takes the same status, because its curve rests on the reduced
regression of the weighted law.  X50 in ``docs/roadmap.md`` holds the fixed-weight DR-TMLE
curve that would reopen it.

Normalisation
-------------

Supplied weights are rescaled to mean one, :math:`\tilde w_i = n w_i / \sum_j w_j`.  This
is a convention with two deliberate effects.

* **Scale invariance.**  :math:`w \mapsto c\,w` changes nothing -- not the estimate, not
  the standard error, not a single fold.  Weights only ever matter relatively.
* **The ratio is already linearised.**  The estimator is a Hájek ratio
  :math:`\sum_i w_i f_i / \sum_i w_i`, and the influence curve carries its centring term
  :math:`\tilde w_i (f_i - \hat\psi)` rather than :math:`\tilde w_i f_i`.  That *is* the
  delta-method correction for the random denominator, so no further adjustment is needed
  and none should be added.  A Horvitz--Thompson form (dividing by a known population
  total instead of by :math:`\sum_i w_i`) is a different estimator with a different, and
  usually larger, variance; it is not what this library computes.

Rows with :math:`w_i = 0` are kept, contribute nothing to the estimate, and still count
towards :math:`n`.  Under the i.i.d.-weights model that is correct: drawing a zero weight
is an outcome of the experiment, and it is informative about the tilt.

Which sample size
-----------------

The *variance* needs no help from the effective sample size: normalisation scales the
surviving influence-curve values up by exactly the factor the larger :math:`n` divides
out, so zero-weighting a stratum and deleting it give the same standard error, and the
reported variance is right whatever the design effect.

Everything the estimator *tunes* from the sample size is a different matter, and
``g_bounds="auto"`` is the one that bites.  The rule
:math:`5 / (\sqrt{n}\log n)` is a bias-variance compromise -- truncate hard enough to
control the variance of :math:`1/g`, loosely enough that the truncation bias vanishes --
and both sides of it are governed by the information in the sample, not by the row count.
So it is resolved at Kish's effective sample size
:math:`n_{\text{eff}} = (\sum w)^2/\sum w^2`, which equals :math:`n` exactly when the
weights are constant and is smaller by the design effect otherwise.  At a design effect
of four the row count would set a bound nearly three times too loose.  This is a
deliberate divergence from R's ``tmle``, it applies only to weighted fits, and the fit
summary names it where it takes effect.  An explicit ``g_bounds=`` is never second-guessed.

A design effect above :data:`CONCENTRATED_DESIGN_EFFECT` warns at construction, because
past that point the number governing the truncation, the asymptotics and the width of the
interval is one the user has not been shown.  Below
:data:`MIN_EFFECTIVE_SAMPLE_SIZE` (three effective rows) the weights are refused: the
estimate is one or two units' outcome, and the normalised variance above is read from rows
that carry almost none of the weight, so it reports a standard error near zero rather than
any standard error at all.

Which weighting problem is which
--------------------------------

*Known sampling probabilities*, :math:`w = 1/\pi(O)`, with selection depending only on
observed data.  **Supported.**  :math:`P_w` is the population law, so :math:`\Psi(P_w)`
is the population parameter -- the case the whole construction is for.

*Design weights from a complex survey* (strata, PSUs, finite-population corrections).
**Point estimate supported**, variance only partly: it ignores everything about the
design except what ``id=`` captures.  See "complex survey designs" below.

*Outcome-dependent sampling with known sampling fractions* (case-control).
**Supported**, and the tilt identity holds even though :math:`w` depends on :math:`Y` --
but only if the fractions are genuinely known.  They are not estimable from the sample.
As ``weights=`` the point estimate is right, and the i.i.d.-row variance treats the case
count as random.  ``PointTreatment(case_control=CaseControl(prevalence=...))`` builds the
weights from the design and centres the variance within each outcome stratum, or reads the
matched sets as the units (:mod:`cleverly.estimators.two_phase`).

*Estimated selection or non-response weights*.  **Variance conditions on**
:math:`\hat w`, and is conservative under the conditions given below.

*Calibration, raking, post-stratification, trimming*.  As above, but with no general
guarantee on the direction of the error.  Bootstrap the weight derivation instead.

*Frequency (count) weights*.  **Rejected**: each row stands for :math:`w_i` units, so the
sample size is :math:`\sum_i w_i` rather than :math:`n`.

*Replicate weights* (BRR, Fay, jackknife, bootstrap columns).  **Supported as a variance**,
through ``replicates=`` (:class:`~cleverly.data.replicates.ReplicateDesign`): the full-sample
``weights=`` column defines :math:`\Psi(P_w)` as above, and the replicate columns replace only
its variance.  See *Complex survey designs* below.

Estimated weights
^^^^^^^^^^^^^^^^^

Pass ``weights_estimated=True`` when the weights came out of a fitted model.  It changes
no number -- it cannot, since the package never sees the model -- but it makes the
reports say what the standard errors condition on, which is the point of the exercise.

The reason the numbers do not change is that there is a genuine choice of target here.
Treat the weights as part of the data and :math:`\Psi(P_{\hat w})` is exactly what is
being estimated, with the reported variance correct for it.  Treat the *full population*
as the target and the two-phase efficient influence function acquires a second term,

.. math::

    D_{\text{2-phase}}(o) = \frac{S}{\pi(V)} D^*_F(o)
        - \left(\frac{S}{\pi(V)} - 1\right) E\bigl[D^*_F \mid V\bigr],

whose role is to credit the information in the estimated :math:`\hat\pi`.  Dropping it,
as the fixed-weight variance does, leaves a valid but *inefficient* estimator when
:math:`\pi` is known, and a **conservative** variance when :math:`\pi` was fitted by
maximum likelihood in a model containing the truth -- the classical result that
estimating known weights improves efficiency.  For calibration, raking or trimmed weights
neither statement is guaranteed, because the weights are not a likelihood-based fit of a
selection mechanism.  There the honest options are a bootstrap that re-derives the
weights inside each replicate (which this library's bootstrap does *not* do: it resamples
rows and renormalises the weights it was given), or a design-based package.

When the weights are one over the chance that a cohort unit was measured, declare the cohort
instead: ``phase_two=``, ``phase_one=`` and, when it is known, ``sampling_probability=`` on the
design.  The point TMLE then fits the augmented two-phase TMLE, whose influence curve is
:math:`D_{\text{2-phase}}` above with the selection indicator :math:`C` for :math:`S`, and
fits :math:`\pi` itself when it is not declared (:mod:`cleverly.estimators.two_phase`).

Four things called "weights", and which of them differ
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The names in circulation suggest four distinct modes.  They are not four:

**Fixed analytic weights**, **sampling (design, inverse-probability, calibrated) weights**
and **estimated weights** all define the *same* estimand -- :math:`\Psi(P_w)` on the tilted
law :math:`dP_w = w\,dP/E[w]` -- and are estimated by the same arithmetic.  Where they
differ is only in what the interval conditions on.  For the first two the weight is a known
function of the row, so nothing extra is random and the variance above is complete.  For the
third the weight came out of a fitted model, and the interval is *conditional on that fit*:
the section immediately above says why dropping the :math:`\hat\pi` term is conservative
under a likelihood-based selection model and not guaranteed otherwise.  There is no
separate code path and there should not be one; ``weights_type=`` therefore does not
distinguish them, and ``weights_estimated=`` records the distinction that does exist.

**Frequency (count) weights** are the odd one out, and they are refused -- they change what
:math:`n` means rather than which population is targeted.  See below.

**Replicate weights** (BRR, Fay, jackknife, bootstrap) are not a fifth estimand either.
They are a set of perturbed weight vectors that the agency built to carry its design, so
they do not change the tilt: the full-sample weight defines :math:`\Psi(P_w)`, and the
replicates enter only the variance (``replicates=``).

Complex survey designs
^^^^^^^^^^^^^^^^^^^^^^

The variance above is the with-replacement linearisation variance.  Relative to a
full design-based treatment:

* **Stratification** is ignored, which makes the interval *conservative*.
* **Clustering** must be declared with ``id=`` (the PSU).  If it is not, the interval is
  **anti-conservative** -- this is the one omission that fails in the dangerous
  direction, and it is not detectable from the weights.
* **Finite-population corrections** are not applied, which is conservative.
* **Replicate weights** carry the stratification and clustering the variance above
  ignores.  Declare them with ``replicates=`` beside the full-sample ``weights=``.  The
  estimand is unchanged.  Two routes give its variance
  (:mod:`cleverly.inference.replicate`).  The default ``replicate_variance="linearized"``
  applies each replicate's multipliers :math:`m_{ri}=w_{ri}/w_i` to the influence curve,
  :math:`t_r=n^{-1}\sum_i m_{ri}\,\mathrm{IC}_i`, and reports
  :math:`\text{scale}\sum_r \text{rscale}_r (t_r-c)^2` with the design's constants.
  ``replicate_variance="refit"`` refits the in-sample ``TMLE`` once per replicate column.
  Both read a t reference on the design's degrees of freedom.  The study
  ``replicate-weight-tmle`` supports the point ``TMLE`` arm means and ATE at or above the
  design-df floor: the linearized route in sample (BRR, Fay, JKn, bootstrap) and cross-fitted
  (BRR, Fay, JKn, JK1, bootstrap), and the refit route in sample (BRR, Fay, JKn), with the
  outcome regression fitted per arm and fixed weights (support rows ``T59``).  Every other
  composition reads experimental, including ``weights_estimated=True``: its replicates must
  repeat the whole weighting, which the package cannot check.  Supplying one replicate
  column as ``weights`` estimates that replicate's tilt, which is not a parameter anyone
  wants.  Successive-difference replication, ``JK2`` without its constants and a
  finite-population correction are refused, with the reason.

Frequency weights
^^^^^^^^^^^^^^^^^

These are rejected rather than approximated.  Under counts the experiment has
:math:`N = \sum_i w_i` independent units, so the variance divides by :math:`N`; passing
them as probability weights divides by the number of rows instead and overstates the
standard error by roughly :math:`\sqrt{\bar w}`.  Getting it right would require every
fold, cluster sum and bootstrap draw in the library to count units rather than rows, so
the supported answer is to expand the rows -- ``frame.loc[frame.index.repeat(counts)]``
-- and let :math:`n` mean what the rest of the library assumes it means.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, TypedDict, cast, overload

import numpy as np

from .._summary import Detail, Summary, check_detail
from .._typing import BoolArray, FloatArray
from .._warnings import warn as _warn
from ..exceptions import DataError, WeightingWarning
from .validate import check_weights


@overload
def positive_rows(weights: FloatArray, rows: BoolArray) -> BoolArray: ...


@overload
def positive_rows(weights: FloatArray, rows: None = None) -> BoolArray | None: ...


def positive_rows(weights: FloatArray, rows: BoolArray | None = None) -> BoolArray | None:
    """Restrict a decision to positive analysis weights without changing row alignment.

    The weights have already been validated. Preserve the original selection (including
    None for all rows) when every row contributes.
    """
    if not np.any(weights == 0.0):
        return rows
    positive = weights > 0.0
    return positive if rows is None else rows & positive


__all__ = [
    "CONCENTRATED_DESIGN_EFFECT",
    "MIN_EFFECTIVE_SAMPLE_SIZE",
    "REPORTED_DRAW",
    "SCORE_LOAD_EMPTY_MASK",
    "SCORE_LOAD_MASK_TOO_LARGE",
    "SCORE_LOAD_MISSING",
    "SCORE_LOAD_NOT_FINITE",
    "SCORE_LOAD_NO_EQUATION",
    "SCORE_LOAD_SHAPE_MISMATCH",
    "SCORE_LOAD_VERDICT_RATIO_FORMAT",
    "ScoreLoadRow",
    "ScoreLoadStyle",
    "WeightKind",
    "WeightReport",
    "WeightSpec",
    "describe_weights",
    "format_score_load",
    "refuse_if_degenerate",
    "resolve_weight_kind",
    "score_load_row",
    "validate_score_loads",
    "warn_if_concentrated",
    "warn_if_counts",
    "weighted_load_ratio",
]

#: Design effect at which the weighting is called out rather than merely reported.
#: Four means the effective sample size is a quarter of the rows -- past that, every
#: sample-size-dependent choice the estimator makes, and the asymptotics behind the
#: interval, are working from a number much smaller than ``n``, and the user should know
#: it without having to ask for a report.
CONCENTRATED_DESIGN_EFFECT = 4.0

#: How the supplied weights are to be read.  ``"probability"`` covers design, sampling,
#: inverse-probability and calibrated weights -- everything whose meaning is a *tilt* of
#: the population.  ``"frequency"`` means counts of identical units and is rejected; it
#: exists as a value so that the rejection is a clear error rather than a silent
#: misinterpretation.
WeightKind = Literal["probability", "frequency"]

_KIND_ALIASES = {
    "probability": "probability",
    "sampling": "probability",
    "survey": "probability",
    "design": "probability",
    "pweight": "probability",
    "frequency": "frequency",
    "count": "frequency",
    "fweight": "frequency",
}

_FREQUENCY_MESSAGE = (
    "frequency (count) weights are not supported. They mean the sample contains "
    "sum(weights) independent units rather than {n} rows, so the variance would have to "
    "divide by that total and every fold, cluster sum and bootstrap draw would have to "
    "count units rather than rows. Passing counts as probability weights gives the same "
    "point estimate with a standard error inflated by roughly sqrt(mean(counts)). "
    "Expand the rows instead (pandas: frame.loc[frame.index.repeat(counts)]; polars: "
    "frame.select(pl.all().repeat_by(counts).explode())) or aggregate to a rate "
    "outcome. See cleverly.data.weighting for the full statement."
)


@dataclass(frozen=True)
class WeightSpec:
    """How to read the weight column, recorded alongside the data.

    Carries no numbers, only the interpretation: the numbers change under
    :meth:`~cleverly.data.CausalData.subset` and the interpretation does not.

    Attributes
    ----------
    kind:
        ``"probability"`` -- the only supported reading.  See the module docstring.
    estimated:
        ``True`` when the weights came from a fitted model (a propensity of selection, a
        non-response adjustment, a calibration).  Purely declarative: it changes no
        number, and makes the reports state that the standard errors condition on the
        estimated weights rather than pretending they were known.
    name:
        Column the weights came from, for the reports.
    scale:
        Mean of the weights as supplied, so the normalisation is recoverable.  The stored
        weights are ``supplied / scale``.
    """

    kind: WeightKind = "probability"
    estimated: bool = False
    name: str | None = None
    scale: float = 1.0

    def rescaled(self, scale: float) -> WeightSpec:
        """A copy recording a new normalisation constant, as :meth:`subset` needs."""
        return WeightSpec(kind=self.kind, estimated=self.estimated, name=self.name, scale=scale)


def resolve_weight_kind(kind: str | None, n: int) -> WeightKind:
    """Normalise a ``weights_type`` argument, rejecting the unsupported readings.

    Accepts the common synonyms (``"sampling"``, ``"survey"``, ``"design"``, Stata's
    ``"pweight"``) so that the argument can be written the way the caller thinks about
    their design.
    """
    if kind is None:
        return "probability"
    key = str(kind).strip().lower()
    resolved = _KIND_ALIASES.get(key)
    if resolved is None:
        raise DataError(
            f"unknown weights_type {kind!r}; expected 'probability' (design, sampling, "
            "inverse-probability or calibrated weights) or 'frequency' (counts)"
        )
    if resolved == "frequency":
        raise DataError(_FREQUENCY_MESSAGE.format(n=n))
    return "probability"


def _prepare_weights(
    weights: np.ndarray | None,
    n: int,
    *,
    weights_type: str | None,
    weights_estimated: bool,
    weights_name: str | None,
) -> tuple[FloatArray, WeightSpec]:
    """Validate a container's weights and retain their declared meaning and original scale."""
    label = weights_name or "weights"
    kind = resolve_weight_kind(weights_type, n)
    obs_weights = check_weights(weights, n, label)
    if weights is None:
        spec = WeightSpec(kind=kind, estimated=weights_estimated)
    else:
        # The emitter is one frame below this one, so it asks for one level more.
        from .._cost_check import _user_stacklevel

        user = _user_stacklevel() + 1
        warn_if_counts(np.asarray(weights, dtype=float), label, stacklevel=user)
        refuse_if_degenerate(obs_weights, label)
        warn_if_concentrated(obs_weights, label, stacklevel=user)
        spec = WeightSpec(
            kind=kind,
            estimated=weights_estimated,
            name=label,
            scale=float(np.mean(np.asarray(weights, dtype=float))),
        )
    return obs_weights, spec


def warn_if_counts(weights: FloatArray, name: str, *, stacklevel: int = 3) -> None:
    """Warn when weights supplied as probabilities look like counts.

    A frequency-weight vector passed without ``weights_type`` produces a valid estimate
    of the right parameter with a standard error that is too large by roughly
    ``sqrt(mean(counts))``.  That is a silent inefficiency rather than a crash, so it is
    worth naming when the evidence is strong: all values whole numbers, at least one, and
    averaging clearly above one.

    Parameters
    ----------
    weights : FloatArray
        Weights as supplied, before normalisation. The check reads their absolute scale.
    name : str
        What the caller calls this column, so the warning names it.
    stacklevel : int, optional
        Frames to skip when the warning is located. The default blames the caller's
        caller, which is where a diagnostic helper's user stands.
        A container's constructor passes the level of the line that called into the package.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size == 0 or np.unique(w).size < 2:
        return
    if not np.all(np.abs(w - np.rint(w)) < 1e-9):
        return
    if float(w.min()) < 1.0 or float(w.mean()) < 1.5:
        return
    _warn(
        f"{name} are whole numbers averaging {w.mean():.3g}, which looks like counts of "
        "identical units. They are being read as probability weights, which estimates the "
        "right parameter but with a standard error too large by roughly "
        f"sqrt({w.mean():.3g}) = {np.sqrt(w.mean()):.3g}. If they are counts, expand the "
        "rows instead; if they are sampling weights, ignore this. See "
        "cleverly.data.weighting.",
        WeightingWarning,
        stacklevel=stacklevel,
    )


def effective_sample_size(weights: FloatArray, *, on_degenerate: float | None = None) -> float:
    """Kish's effective sample size, ``(sum w)^2 / sum w^2``.

    The size of the unweighted sample carrying the same information.  It is the sample
    size the estimator's asymptotics are really working from, which is why it -- and not
    the row count -- is what ``g_bounds="auto"`` is evaluated at.

    ``on_degenerate`` says what to answer when the weights are empty or sum to zero, and
    the two kinds of caller want different things.  For a *fit* that state has no
    estimand at all, so the default is to raise.  For a *diagnostic* -- the per-arm and
    per-shift overlap reports, which are handed whatever subset of rows their arm or
    their mask selected -- an empty selection is a describable state and not an error, so
    those pass ``0.0`` and report it.

    This formula was written out six further times before it was one function, with three
    different answers in the degenerate case; the argument is here so the difference stays
    a stated choice rather than whichever copy a caller happened to reach for.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    total = float(w.sum())
    if total <= 0:
        if on_degenerate is None:
            raise DataError("weights sum to zero, so there is no effective sample size")
        return on_degenerate
    return float(total**2 / float(np.square(w).sum()))


#: The Kish effective sample size below which a weighted fit is refused.  Below three
#: effective units ``g_bounds="auto"`` has no value, and the influence-curve variance is read
#: from units that carry almost none of the weight, so the interval is not an interval.
MIN_EFFECTIVE_SAMPLE_SIZE = 3.0


def refuse_if_degenerate(weights: FloatArray, name: str) -> None:
    """Refuse weights whose Kish effective sample size is below three.

    One weight of ``1e6`` among a few thousand units gives a Kish size of about one: the
    targeted estimate moves to that unit's outcome, its own influence term is near zero, and
    the variance is read from the units of negligible weight, which reports a standard
    error near zero.

    Parameters
    ----------
    weights : FloatArray
        The weights, at any scale.
    name : str
        What the caller calls this column, so the error names it.

    Raises
    ------
    DataError
        When the effective sample size is below :data:`MIN_EFFECTIVE_SAMPLE_SIZE`.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size == 0 or float(w.sum()) <= 0:
        return
    ess = effective_sample_size(w)
    if ess >= MIN_EFFECTIVE_SAMPLE_SIZE:
        return
    raise DataError(
        f"the weights ({name}) leave an effective sample size of {ess:.2f} of {w.size} rows: "
        f"the largest weight is {float(w.max() / w.sum()):.1%} of the total. The estimate "
        "would be one or two units' outcome, and its variance would be read from units that "
        "carry almost no weight, so no standard error or interval is defined.",
        alternative=(
            "Check the weights for a unit or scaling error; trim or calibrate them so that "
            "the effective sample size (data.weight_report()) is at least a few dozen."
        ),
    )


def warn_if_concentrated(weights: FloatArray, name: str, *, stacklevel: int = 3) -> None:
    """Warn when the weights leave the fit resting on a small part of the sample.

    Reported unconditionally by :meth:`WeightReport.summary`; warned about here because
    the consequences are not confined to the report.  Below a quarter of the rows the
    effective sample size is small enough that it changes what the estimator *does* --
    ``g_bounds="auto"`` truncates harder, and the central limit theorem behind the
    interval has that many terms to work with, not ``n``.

    Parameters
    ----------
    weights : FloatArray
        Weights to read the design effect from. Scale-free, so either the supplied or
        the normalised vector gives the same answer.
    name : str
        What the caller calls this column, so the warning names it.
    stacklevel : int, optional
        Frames to skip when the warning is located. The default blames the caller's
        caller, which is where a diagnostic helper's user stands.
        A container's constructor passes the level of the line that called into the package.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size == 0 or float(w.sum()) <= 0:
        return
    ess = effective_sample_size(w)
    design_effect = w.size / ess
    if design_effect <= CONCENTRATED_DESIGN_EFFECT:
        return
    _warn(
        f"{name} are concentrated: the effective sample size is {ess:.0f} of {w.size} rows "
        f"(design effect {design_effect:.1f}). The estimate rests on that much of the "
        "sample, sample-size-dependent settings such as g_bounds='auto' are resolved from "
        "it, and the asymptotics behind the interval have that many terms. Inspect "
        "data.weight_report() before trusting the interval.",
        WeightingWarning,
        stacklevel=stacklevel,
    )


@dataclass(frozen=True)
class WeightReport:
    """How much the weighting costs, and what the estimand statement is.

    The headline number is Kish's effective sample size
    :math:`n_{\\text{eff}} = (\\sum w)^2 / \\sum w^2`, the size of the *unweighted* sample
    carrying the same information.  A weighted analysis of 5000 rows with
    :math:`n_{\\text{eff}} = 400` has 400 rows' worth of precision, and the design effect
    :math:`n / n_{\\text{eff}}` is the factor by which the variance is inflated.

    This is the observation-weight counterpart of the effective sample sizes in
    :mod:`cleverly.sensitivity.positivity`, which report the cost of the *clever
    covariate*.  The two multiply: a fit can be comfortable on each separately and thin
    on both together, which is why the positivity report folds the observation weights in
    rather than reporting the clever covariate alone.
    """

    kind: WeightKind
    estimated: bool
    name: str | None
    n: int
    effective_n: float
    design_effect: float
    scale: float
    coefficient_of_variation: float
    ratio: tuple[float, float]
    top_1pct: float
    top_5pct: float
    n_zero: int

    @property
    def is_weighted(self) -> bool:
        """``False`` for a constant weight vector, where nothing above applies."""
        return self.design_effect > 1.0 + 1e-9

    def to_dict(self) -> dict[str, Any]:
        """The report as a flat mapping, for logging or a dataframe row."""
        return {
            "kind": self.kind,
            "estimated": self.estimated,
            "name": self.name,
            "n": self.n,
            "effective_n": self.effective_n,
            "design_effect": self.design_effect,
            "scale": self.scale,
            "cv": self.coefficient_of_variation,
            "min_ratio": self.ratio[0],
            "max_ratio": self.ratio[1],
            "top_1pct": self.top_1pct,
            "top_5pct": self.top_5pct,
            "n_zero": self.n_zero,
        }

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the report.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints the weights' size and spread, the reading and the notes.
            ``"full"`` adds the estimand the weights define and what the standard error
            reads.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._weight_summary import weight_summary

        return weight_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._weight_summary import weight_repr

        return weight_repr(self)


def describe_weights(
    weights: FloatArray,
    spec: WeightSpec,
) -> WeightReport:
    """Summarise a normalised weight vector against its :class:`WeightSpec`."""
    w = np.asarray(weights, dtype=float).reshape(-1)
    n = int(w.size)
    if n == 0:
        raise DataError("cannot describe an empty weight vector")
    total = float(w.sum())
    ess = effective_sample_size(w) if total > 0 else float("nan")
    mean = total / n
    return WeightReport(
        kind=spec.kind,
        estimated=spec.estimated,
        name=spec.name,
        n=n,
        effective_n=ess,
        design_effect=float(n / ess) if ess > 0 else float("inf"),
        scale=float(spec.scale),
        coefficient_of_variation=float(np.std(w) / mean) if mean > 0 else float("nan"),
        ratio=(float(w.min() / mean), float(w.max() / mean)) if mean > 0 else (float("nan"),) * 2,
        top_1pct=top_weight_share(w, 0.01),
        top_5pct=top_weight_share(w, 0.05),
        n_zero=int(np.count_nonzero(w == 0.0)),
    )


def top_weight_share(weights: FloatArray, fraction: float) -> float:
    """Share of the total weight held by the largest ``fraction`` of rows.

    Flattens first, for the same reason :func:`effective_sample_size` does: the answer is
    a share of one total, so a two-dimensional argument has to be pooled rather than
    sorted along its last axis while the count is taken from its full size.  A total that
    is zero or negative has no share to report and answers ``nan``.

    Parameters
    ----------
    weights : ndarray
        Weights, of any shape.
    fraction : float
        The upper tail to measure, as a fraction of the rows.

    Returns
    -------
    float
        The share of ``weights.sum()`` held by its largest ``ceil(fraction * size)``
        entries, and ``nan`` when the total is not positive.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    total = float(w.sum())
    if total <= 0:
        return float("nan")
    count = max(1, int(np.ceil(fraction * w.size)))
    return float(np.sort(w)[-count:].sum() / total)


# --------------------------------------------------------------------------------------
# Fitted score-load concentration
#
# The same ten numbers describe one fitted score equation wherever it is reported: the
# per-group table in `cleverly.sensitivity.positivity`, and the per-regime, per-shift and
# per-tilt rows in `cleverly.interventions`.  They were written out twice, and the two
# copies had already drifted apart in four ways -- two reason strings for the same shape
# condition, two for the empty-mask state, a zero guard on `total_ratio` in one copy only,
# and a refusal missing from the other entirely.  They live here because this module
# already owns the formulas they are built from and imports nothing that either caller
# imports: `cleverly.interventions.support` reaches `cleverly.sensitivity.positivity`
# through the estimators package, so the shared code cannot live in one of the two report
# modules that share it.
# --------------------------------------------------------------------------------------

#: The cross-fitting draw every retained score-load row describes.  A repeated fit stores
#: one fluctuation artifact per draw and the reports keep the first, because concentration
#: is a property of one fitted score equation and a combination of draws would describe an
#: equation no reported estimate was solved from.
REPORTED_DRAW = 1

#: An artifact is present and the fit recorded no score equation to bind its columns to.
#: Tested *after* :data:`SCORE_LOAD_MISSING`, because the caller who supplies neither an
#: artifact nor equation names is in the absent-artifact state and has always read that
#: reason.
SCORE_LOAD_NO_EQUATION = "no fitted score equation was recorded for this target"

#: The fluctuation exists but kept no exact absolute score weights.  A direct caller of
#: :func:`~cleverly.interventions.check_support` and its two siblings gets it, because all
#: three default to no artifact.
SCORE_LOAD_MISSING = "the fitted artifact has no exact absolute score weights"

#: The artifact is not an ``(m, k)`` block with one column per recorded equation.
SCORE_LOAD_SHAPE_MISMATCH = (
    "the fitted absolute score weights do not match the recorded score equations"
)

#: The artifact holds a negative, infinite or ``nan`` load, so no share of it is defined.
SCORE_LOAD_NOT_FINITE = "the fitted absolute score weights are not finite and nonnegative"

#: The score mask selected no rows.  Reported apart from :data:`SCORE_LOAD_MASK_TOO_LARGE`
#: because the two say opposite things about the artifact: one is a fit that targeted
#: nothing, the other is a malformed block.
SCORE_LOAD_EMPTY_MASK = "the fitted score mask contains no rows"

#: The score mask has more rows than the data it was fitted on, which no real fit
#: produces.  Refusing it is what keeps ``total_ratio`` from being published above one.
SCORE_LOAD_MASK_TOO_LARGE = "the fitted score mask size is outside the fitted data"

#: How the overlap check (:meth:`~cleverly.sensitivity.PositivityReport.summary`) states a
#: score-load Kish ratio in its equation note.  A whole percent, because that note names which
#: target group is the most concentrated one rather than sizing the ratio it quotes.
SCORE_LOAD_VERDICT_RATIO_FORMAT = ".0%"

#: Which rendering of a score-load row a reader wants.  ``"cell"`` is a fixed-width table
#: cell and is deliberately the terse one; ``"inline"`` is a clause inside a one-line
#: report summary; ``"detail"`` is the assessment row, the only one that also states the
#: ratios.
ScoreLoadStyle = Literal["cell", "inline", "detail"]

#: The ratio precision each style states, for the one style that states a ratio.  The
#: precision belongs to the surface and not to the row: the ``"detail"`` assessment line
#: states a tenth of a percent, because the most concentrated column a fit can produce has a
#: targeted ratio near ``0.002``, which reads ``0.2%`` here and ``0%`` at the whole percent
#: :data:`SCORE_LOAD_VERDICT_RATIO_FORMAT` uses.  Two surfaces share this formatter and the
#: row it renders.  They do not share a precision.
_STYLE_RATIO_FORMAT: Final[Mapping[ScoreLoadStyle, str]] = {"detail": ".1%"}


class ScoreLoadRow(TypedDict):
    """One fitted score equation's absolute-load concentration.

    ``effective`` is the Kish-equivalent row count of ``abs(w_i * H_ij)`` for one column
    of the fitted artifact.  It describes how concentrated that column is.  It is not
    estimator effective sample size, information, influence or precision, because the
    residual is not in it.  ``targeted_ratio`` divides it by the rows the score mask
    selected and ``total_ratio`` by the rows the fit had.  The two differ exactly when the
    mask is a subset: a missing outcome, or an arm-restricted target.
    """

    equation: str
    n_total: float
    n_targeted: float
    effective: float
    targeted_ratio: float
    total_ratio: float
    top_1pct: float
    top_5pct: float
    max_load: float
    zero_load: float


def validate_score_loads(
    artifact: FloatArray | None,
    n_equations: int,
    n_total: int,
) -> tuple[FloatArray | None, str | None]:
    """Accept a fitted score artifact, or say in one phrase why it cannot be described.

    The guard set is the stricter of the two this replaced.  A block with more rows than
    the fit had is refused rather than described, which the generic target-group path did
    not do: it published a ``total_ratio`` above one instead.

    Parameters
    ----------
    artifact : ndarray or None
        Fitted ``abs(w_i * H_ij)`` columns, one per recorded score equation.
    n_equations : int
        How many equations the fit recorded, which is how many columns are expected.
    n_total : int
        Rows in the fitted data, which the score mask cannot exceed.

    Returns
    -------
    tuple of (ndarray or None, str or None)
        The validated ``(m, n_equations)`` block and ``None``, or ``None`` and the
        machine-readable reason it was refused.
    """
    # Order matters, and this is the order the reports have always reported in.  Every
    # public entry point defaults `equations` to `()`, so a caller who passes no artifact
    # usually passes no equation names either, and the state that caller is in is the
    # absent artifact.  `SCORE_LOAD_NO_EQUATION` is for the other state: an artifact is
    # present and the fit recorded no equation to bind its columns to.
    if artifact is None:
        return None, SCORE_LOAD_MISSING
    if n_equations <= 0:
        return None, SCORE_LOAD_NO_EQUATION
    loads = np.asarray(artifact, dtype=float)
    if loads.ndim != 2 or loads.shape[1] != n_equations:
        return None, SCORE_LOAD_SHAPE_MISMATCH
    if np.any(~np.isfinite(loads)) or np.any(loads < 0.0):
        return None, SCORE_LOAD_NOT_FINITE
    if loads.shape[0] == 0:
        return None, SCORE_LOAD_EMPTY_MASK
    if loads.shape[0] > n_total:
        return None, SCORE_LOAD_MASK_TOO_LARGE
    return loads, None


def score_load_row(load: FloatArray, equation: str, n_total: int) -> ScoreLoadRow:
    """Describe one validated score column's absolute-load concentration.

    The mask size is read from the column rather than passed beside it, so the denominator
    a row reports is by construction the vector the row was computed from.

    Parameters
    ----------
    load : ndarray
        One column of a block :func:`validate_score_loads` accepted.
    equation : str
        The fitted score equation this column solved.
    n_total : int
        Rows in the fitted data, for ``total_ratio``.

    Returns
    -------
    ScoreLoadRow
        The ten concentration values for this column.

    Raises
    ------
    DataError
        If the column is empty, which :func:`validate_score_loads` refuses first.
    """
    column = np.asarray(load, dtype=float).reshape(-1)
    if column.size == 0:
        raise DataError("an empty score column has no load to describe")
    effective = effective_sample_size(column, on_degenerate=0.0)
    return {
        "equation": equation,
        "n_total": float(n_total),
        "n_targeted": float(column.size),
        "effective": effective,
        "targeted_ratio": effective / float(column.size),
        # Guarded for a caller that reaches here without `validate_score_loads`, which
        # refuses an `n_total` below the mask size and so rules a zero out.
        "total_ratio": effective / float(n_total) if n_total else 0.0,
        "top_1pct": top_weight_share(column, 0.01),
        "top_5pct": top_weight_share(column, 0.05),
        "max_load": float(np.max(column)),
        "zero_load": float(np.count_nonzero(column == 0.0)),
    }


def weighted_load_ratio(row: ScoreLoadRow | Mapping[str, Any]) -> float:
    """Kish's effective count of a score column over its rows with a nonzero load.

    ``targeted_ratio`` divides by every row of the score mask, which includes rows whose load
    is zero by construction, such as the other arm's rows in an arm-indexed equation, so it
    ranks a column by its arm's size as much as by how unevenly its rows are weighted.  This
    ratio divides by ``n_targeted - zero_load`` instead.

    Parameters
    ----------
    row : ScoreLoadRow or mapping
        A row from :func:`score_load_row`, or a report row that carries its keys.

    Returns
    -------
    float
        ``effective / (n_targeted - zero_load)``, or ``0.0`` when no row carries a load, so
        that an all-zero equation ranks as the most concentrated.
    """
    weighted = float(row["n_targeted"]) - float(row["zero_load"])
    return float(row["effective"]) / weighted if weighted > 0 else 0.0


def format_score_load(
    row: ScoreLoadRow | None,
    *,
    style: ScoreLoadStyle,
    draw: tuple[int, int] | None = None,
) -> str:
    """Render one score-load row, or the note that the report has none.

    Every reader of a score-load row comes through here, so the draw a row describes is
    printed from the row rather than from a literal each caller repeats.  Four callers
    wrote ``draw 01`` by hand, which left ``reported_repeat`` both unread and unfalsifiable
    and left one report contradicting its own draw count.

    Parameters
    ----------
    row : ScoreLoadRow or None
        The row to render. ``None`` renders the style's "unavailable" text.
    style : str
        One of :data:`ScoreLoadStyle`.
    draw : tuple of int or None
        ``(reported draw, total draws)``. ``None`` reads both from the row, which then has
        to carry ``reported_repeat`` and ``n_repeats``.

    Returns
    -------
    str
        The rendered row.

    Raises
    ------
    DataError
        If ``draw`` is omitted and the row records no draw count. A generic target-group
        row is that case: its draw count belongs to the report and not to the column.
    """
    if row is None:
        return "unavailable" if style == "cell" else "score load unavailable"
    if draw is None:
        carried = cast("Mapping[str, Any]", row)
        if "n_repeats" not in carried:
            raise DataError(
                "a score-load row that records no draw count needs an explicit draw; "
                "read it from the report that holds the row"
            )
        draw = (int(carried["reported_repeat"]), int(carried["n_repeats"]))
    reported, total = draw
    size = f"{row['effective']:.1f}/{row['n_targeted']:.0f}"
    if style == "cell":
        return f"{size} (draw {reported:02d}/{total:02d})"
    if style == "inline":
        return f"score load={size} Kish-equivalent mask rows (draw {reported:02d} of {total:02d})"
    ratio = _STYLE_RATIO_FORMAT[style]
    return (
        f"{size} Kish-equivalent mask rows "
        f"({row['targeted_ratio']:{ratio}}; "
        f"{row['total_ratio']:{ratio}} all; "
        f"draw {reported:02d} of {total:02d})"
    )
