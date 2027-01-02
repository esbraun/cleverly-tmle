r"""Marginal structural models: a *working model* the counterfactual means are projected onto.

Every estimand so far reports one number per arm, per regime or per shift.  A study with
five dose levels and two effect modifiers therefore reports ten means, which is a table
rather than an answer.  A **marginal structural model** summarises them: a low-dimensional
model :math:`m(a, V; \beta)` for :math:`E[Y(a) \mid V]`, with :math:`V` a subset of the
baseline covariates, and the parameter is the coefficient vector :math:`\beta`.

**The model does not have to be correct.**  :math:`\beta` is defined as a *projection*,
not as the truth of an assumed regression.  With :math:`\eta = \beta^\top\varphi(a, V)`,
:math:`m = \operatorname{link}^{-1}(\eta)` and :math:`B` the link's cumulant
(:math:`B' = m`),

.. math::

    \beta_0 = \arg\min_\beta\;
        E\Big[\textstyle\sum_a h(a, V)\,
              \big\{B\big(\eta(a, V; \beta)\big) - E[Y(a) \mid V]\,\eta(a, V; \beta)\big\}
        \Big]

with :math:`h(a, V)` a **known** weight function.  Under the identity link
:math:`B(\eta) = \eta^2/2` and this is the :math:`h`-weighted least-squares projection

.. math::

    \beta_0 = \arg\min_\beta\;
        E\Big[\textstyle\sum_a h(a, V)\,
              \big(E[Y(a) \mid V] - \beta^\top\varphi(a, V)\big)^2 \Big].

Under ``link="logit"`` it is the quasi-binomial loss,
:math:`B(\eta) = \log(1 + e^\eta)`, and under ``link="log"`` the quasi-Poisson loss,
:math:`B(\eta) = e^\eta`: the working-model loss of a GLM whose canonical link is the
declared one, which is the loss R ``ltmle`` fits its working model with
(``family = quasibinomial()``).  The estimand exists whatever the true dose-response looks
like: it is "the best :math:`m`-shaped summary of the counterfactual means" under that
loss.  That is the formulation of Neugebauer and van der Laan (2007), and it is the reason
this ships as an estimand rather than as a modelling assumption.  Where the working model
happens to be right, :math:`\beta_0` is the truth under every link; where it is wrong,
:math:`\beta_0` is still a well-defined functional with a valid confidence interval, and
the interval is *not* secretly an interval for a misspecified regression's coefficient.

**Why the loss follows the link.**  :math:`B'' = dm/d\eta > 0`, so the loss is convex in
:math:`\beta` for any real :math:`\bar Q`, and strictly convex with a full-rank design: a
stationary point is the minimiser, and there is at most one.  Least squares on the scale of
:math:`m` has no such property under a logit or log link.  Its objective can have several
local minima, and no solver can certify which one is global, so a converged root would not
be the declared argmin.

The minimiser solves the estimating equation

.. math::

    U(\beta) = E\Big[\textstyle\sum_a h(a, V)\,\varphi(a, V)\,
               \big(\bar Q(a, W) - m(a, V; \beta)\big)\Big] = 0 ,

whose derivative :math:`-M = -E[\sum_a h\,(dm/d\eta)\,\varphi\varphi^\top]` does not
involve :math:`\bar Q`.  The equation is linear in :math:`\bar Q` with the known weight
:math:`h\varphi`, under every link, which is what makes the clever covariate
:math:`h\varphi/g` free of :math:`\beta` and the whole fit a single fluctuation.  For the
identity link the projection is the closed form
:math:`\beta_0 = M^{-1} E[\sum_a h\,\varphi\,\bar Q(a, W)]`, with
:math:`M = E[\sum_a h\,\varphi\varphi^\top]`.  See
:func:`~cleverly.fluctuation.submodel.msm_submodel` for the covariate,
:func:`solve_projection` for the solve, and
:func:`~cleverly.inference.influence.msm_coefficients` for the influence curve.

**A link changes what a coefficient means**: an identity-link MSM is a linear-risk model,
while ``link="log"`` makes a coefficient a log risk ratio and ``link="logit"`` a log odds
ratio, which is how the applied literature reports a binary outcome.  :class:`Link` states
a link and :func:`register_link` adds one.

**Why this is a fourth parameter axis.**  The counterfactuals are still the arms -- the
fluctuation updates :math:`\bar Q(a, W)` at every one of them, exactly as the ``mean``
fluctuation does.  What changes is what the *parameters* are indexed by: coefficients of a
working model rather than arms.  There are :math:`p` score equations, one per term, not
:math:`K` one per arm, so it is a separate group as well as a separate axis --
:attr:`cleverly.Target.parameter_axis` says why the axes partition rather than accumulate.

**What is deliberately refused**, because of the derivation and not for want of effort --
see :func:`refuse_unsupported` and :func:`refuse_msm_functions`:

- **weights derived from the estimated mechanism** (the "stabilised" MSM).  Then
  :math:`h` is a functional of :math:`P` and the efficient influence function carries a
  further term for the pathwise derivative through :math:`\hat g` -- the same argument
  that makes an incremental intervention need a second fluctuation and an axis of its
  own (:mod:`cleverly.interventions.incremental`).  A stabilised working model would
  need the same treatment, and until someone derives it the weights must stay known.

  A callable can close over any estimate, and no code can inspect a closure, so the
  status of a weight is a declaration: ``weights=`` needs ``weights_kind="known"``.  An
  undeclared callable, an array, and ``weights_kind="estimated"`` are refused with
  :class:`~cleverly.exceptions.CapabilityError`, when the model is declared and again
  when a fit starts, since a copied or modified model can carry what this version
  refuses.  A weight computed from the sample and declared ``"known"`` is not caught:
  the declaration is the user's statement, and
  ``tests/unit/test_msm_projection_weights.py`` measures the standard error it then
  understates.
- **a design computed from the sample**, such as a covariate centred at its sample mean.
  For a population-law target that centres at :math:`E_P[W]`, :math:`\varphi` is a
  functional of :math:`P`, and its influence function can need a pathwise-derivative
  term through that statistic.  A realized learned-design target needs separate
  inference conditions that this API does not establish.  The status of the design is
  a declaration too: a written ``design=`` needs ``design_kind="known"``,
  and an undeclared design and ``design_kind="estimated"`` are refused with
  :class:`~cleverly.exceptions.CapabilityError`.  :meth:`MSM.linear` needs no
  declaration: its design is known by its exact type, which a user design does not have.
  A design computed from the sample and declared ``"known"`` is not
  caught, and ``tests/unit/test_msm_design_declaration.py`` measures the standard error
  it then misstates.

References
----------
Neugebauer, R. and van der Laan, M. J. (2007). Nonparametric causal effects based on
marginal structural models. *Journal of Statistical Planning and Inference* 137, 419-434.

van der Laan, M. J. and Rose, S. (2011). *Targeted Learning*, chapter 12.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

import numpy as np
import scipy.linalg
from scipy.special import expit

from ._declarations import FunctionDeclaration, FunctionKind
from ._support import Support
from ._typing import FloatArray, IntArray
from .data.causal_data import CausalData
from .exceptions import (
    CapabilityError,
    DataError,
    MethodConfigurationError,
    Refusal,
    RefusalReason,
    _UnidentifiedProjectionError,
)
from .interventions.base import _as_array, _covariate_frame, lazy_frame

__all__ = [
    "LINKS",
    "MSM",
    "Link",
    "MSMLink",
    "MSMRule",
    "MSMSet",
    "MSMWeightsKind",
    "ProjectionFit",
    "WorkingModelMeans",
    "check_density_breaks",
    "check_projection_rank",
    "continuous_msm_memory",
    "continuous_msm_term",
    "link_for",
    "msm_rule",
    "quadrature_shift",
    "refuse_msm_functions",
    "refuse_unsupported",
    "register_link",
    "solve_projection",
    "working_model_means",
]

#: The links a working model may declare.  Each defines its projection by its own
#: cumulant loss (:class:`Link`); ``"identity"`` is least squares.
MSMLink = Literal["identity", "log", "logit"]

#: What a working model declares about its projection weight ``h(a, V)``.  ``"known"`` is a
#: fixed function of the arm and the covariates, chosen without reading the data;
#: ``"estimated"`` is one computed from the sample, which is refused.  A three-state
#: ``Literal`` rather than a bool, because an undeclared callable has to refuse and a bool
#: default would silently declare it.  Unrelated to
#: :data:`cleverly.data.weighting.WeightKind`, which describes *observation* weights.  The
#: same three states declare every known function (:mod:`cleverly._declarations`).
MSMWeightsKind = FunctionKind

#: How badly conditioned the weighted Gram matrix may be before the design is refused.
#: Inclusive lower bound on the reciprocal condition number of either the declared
#: Gram matrix or its unit-diagonal form.
_MIN_RCOND = 1e-10

#: Gauss-Legendre nodes on each piece of a continuous MSM's quadrature.  The package's binned
#: density is log-linear between a bin edge and a bin centre, which are breaks, so ``1/g`` is
#: smooth on every piece; four nodes integrate an exponential-linear piece to a relative error
#: of about 1e-9 at a log-density change of 1 across the piece and 4e-7 at 2.3.  The dose
#: curve uses eight because it holds no per-node arm arrays; the MSM does, so ``K`` sets its
#: memory.  The doubling check (:data:`QUADRATURE_SHIFT_LIMIT`) guards the rest.
DEFAULT_NODES_PER_PIECE: Final[int] = 4

#: The largest coefficient change, in standard errors, between a continuous MSM's rule and the
#: rule with twice the nodes before the fit warns and its intervals lose ``supported``.  The
#: same line as the dose-response curve's
#: (:data:`cleverly.estimators.dose_response.QUADRATURE_TOLERANCE`).
QUADRATURE_SHIFT_LIMIT: Final[float] = 0.05


class _DataBoundArmFunction(ABC):
    """Internal arm callable whose cached values require a specific data contract."""

    @abstractmethod
    def check_data(self, data: CausalData) -> None:
        """Validate the full data before an MSM enumerates its treatment arms."""


def check_projection_rank(
    gram: FloatArray,
    terms: Sequence[str],
    *,
    axis: str = "arms",
    error: type[DataError] = DataError,
) -> None:
    """Refuse a working model's design whose projection is not one vector.

    Check the Gram matrix as declared first. If its reciprocal condition number
    falls below ``1e-10``, try the same inclusive bound after dividing each column
    of the design by its length. A zero length or a nonfinite matrix fails.
    The coefficients and their curves remain in the declared units.

    ``axis`` names the arms, doses, regimens or histories over which the terms vary.
    ``error`` is the class raised.  The point-treatment fits pass the one that a bootstrap
    counts as a replicate whose rows do not identify the terms.
    """
    _check_rank(gram, terms, axis, error, estimated=False)


def _raw_rank(gram: FloatArray) -> bool:
    if not np.all(np.isfinite(gram)):
        return False
    try:
        rcond = float(1.0 / np.linalg.cond(gram))
    except np.linalg.LinAlgError:
        return False
    return bool(np.isfinite(rcond) and rcond >= _MIN_RCOND)


def _projection_lengths(gram: FloatArray) -> FloatArray | None:
    """Lengths for the fallback only. A solve chooses from its own weighted Gram."""
    if not gram.size or _raw_rank(gram):
        return None
    diagonal = np.diag(gram)
    if not np.all(np.isfinite(gram)) or not np.all(diagonal > 0):
        return None
    return np.sqrt(diagonal)


def _check_rank(
    gram: FloatArray, terms: Sequence[str], axis: str, error: type[DataError], *, estimated: bool
) -> None:
    if not gram.size or _raw_rank(gram):
        return
    diagonal = np.diag(gram)
    if np.all(np.isfinite(gram)) and np.all(diagonal > 0):
        d = np.sqrt(diagonal)
        normalized = gram / np.outer(d, d)
        if _raw_rank(normalized):
            if not estimated:
                return
            try:
                np.linalg.cholesky(normalized)
            except np.linalg.LinAlgError:
                pass
            else:
                return
    raise error(
        f"the working model's terms {list(terms)} are collinear across the {axis}, "
        "so the projection they define is not a single coefficient vector. Drop a term, "
        "check that a modifier is not constant and that an interaction is not a copy of "
        "its main effect, or subtract a typical value from a covariate whose values lie far from 0."
    )


def _refine_projection(
    gram: FloatArray, beta: FloatArray, residual: Callable[[FloatArray], FloatArray]
) -> None:
    """Correct the declared coefficients in place from two fresh row scores."""
    d = _projection_lengths(gram)
    if d is not None:
        normalized = gram / np.outer(d, d)
        for _ in range(2):
            beta += np.linalg.solve(normalized, residual(beta) / d) / d


# ---------------------------------------------------------------------- the links


@dataclass(frozen=True)
class Link:
    r"""How a working model's linear predictor becomes a counterfactual mean.

    :math:`m(a, V; \beta) = \operatorname{inverse}(\beta^\top \varphi(a, V))`.  The
    projection minimises the link's cumulant loss
    :math:`\sum_a h\,\{B(\eta) - \bar Q\,\eta\}`, whose gradient in :math:`\eta` is
    :math:`h\,(m - \bar Q)` and whose curvature is :math:`h\,dm/d\eta`.  A strictly
    increasing ``inverse`` makes the loss convex in :math:`\beta`, so its stationary point
    is its minimiser (:func:`solve_projection`).

    Parameters
    ----------
    name : str
        The name a working model declares.
    inverse : callable
        :math:`m(\eta)`, strictly increasing.
    slope : callable
        :math:`dm/d\eta`, as a function of :math:`m`.  For every link here it is a
        polynomial in :math:`m` (:math:`m(1-m)` for the logit, :math:`m` for the log), and
        the mean has already been computed wherever the slope is wanted.  It weights the
        matrix :math:`M = P_n \sum_a h\,(dm/d\eta)\,\varphi\varphi^\top` the influence
        curve is premultiplied by the inverse of.
    cumulant : callable
        :math:`B(\eta)`, an antiderivative of ``inverse`` in :math:`\eta`.  It defines the
        projection's loss.  :func:`register_link` checks numerically that its derivative is
        ``inverse``, so that a wrong cumulant is refused rather than silently defining
        another target.
    support : {"unit", "nonnegative"} or None
        What the outcome must satisfy for the model to name a quantity: ``"unit"`` for the
        logit, ``"nonnegative"`` for the log, ``None`` for the identity.  Checked in
        :meth:`MSMSet.evaluate`, where the model meets the data.
    """

    name: str
    inverse: Callable[[FloatArray], FloatArray]
    slope: Callable[[FloatArray], FloatArray]
    cumulant: Callable[[FloatArray], FloatArray]
    support: Literal["unit", "nonnegative"] | None = None

    @property
    def is_identity(self) -> bool:
        """Whether the projection is the closed-form least-squares solve."""
        return self.name == "identity"


#: The known links, keyed by name.  A registry rather than a branch, on the same terms as
#: :data:`~cleverly.fluctuation.submodel.SUBMODEL_BUILDERS`: a fourth link is a
#: registration and an oracle branch, not an edit to the projection.
LINKS: dict[str, Link] = {}

#: Where :func:`register_link` checks a link's derivatives, on the linear-predictor scale.
_CHECK_ETA = np.linspace(-4.0, 4.0, 33)


def _check_link(link: Link) -> None:
    """Refuse a link whose cumulant, slope or monotonicity disagrees with its inverse.

    The projection's target is defined by the cumulant, and its Newton matrix by the slope,
    so either one wrong would define or solve a different estimand without any error.
    Central differences on :data:`_CHECK_ETA` catch a wrong function, not a last-digit
    discrepancy.
    """
    step = 1e-5
    eta = _CHECK_ETA
    m = np.asarray(link.inverse(eta), dtype=float)
    if not np.all(np.isfinite(m)) or np.any(np.diff(m) <= 0.0):
        raise ValueError(f"link {link.name!r} needs a finite, strictly increasing inverse")
    derivative = (
        np.asarray(link.cumulant(eta + step), dtype=float)
        - np.asarray(link.cumulant(eta - step), dtype=float)
    ) / (2.0 * step)
    slope = (
        np.asarray(link.inverse(eta + step), dtype=float)
        - np.asarray(link.inverse(eta - step), dtype=float)
    ) / (2.0 * step)
    scale = 1.0 + np.abs(m)
    if not np.allclose(derivative / scale, m / scale, rtol=0.0, atol=1e-6):
        raise ValueError(
            f"link {link.name!r} has a cumulant whose derivative is not its inverse, so "
            "the projection it defines would not be this link's quasi-likelihood"
        )
    if not np.allclose(
        np.asarray(link.slope(m), dtype=float) / scale, slope / scale, rtol=0.0, atol=1e-6
    ):
        raise ValueError(f"link {link.name!r} has a slope that is not d inverse / d eta")


def register_link(link: Link) -> Link:
    """Declare a link a working model may use.

    Parameters
    ----------
    link : Link
        The link.  Its name must be new, its inverse strictly increasing, and its cumulant
        and slope the antiderivative and derivative of the inverse.

    Returns
    -------
    Link
        ``link``, registered.

    Raises
    ------
    ValueError
        When the name is taken or a derivative check fails.
    """
    if link.name in LINKS:
        raise ValueError(f"a link named {link.name!r} is already registered")
    _check_link(link)
    LINKS[link.name] = link
    return link


def link_for(name: str) -> Link:
    """The declared link, or a refusal naming the ones that exist."""
    try:
        return LINKS[name]
    except KeyError:
        refuse_unsupported("link", str(name))
        raise  # pragma: no cover - refuse_unsupported always raises


register_link(
    Link(
        "identity",
        inverse=lambda eta: eta,
        slope=np.ones_like,
        cumulant=lambda eta: 0.5 * np.square(eta),
    )
)
register_link(
    Link(
        "log",
        inverse=np.exp,
        # m' = m, which is the whole of why a log-link coefficient is a log ratio: a unit
        # of eta multiplies the mean rather than adding to it.
        slope=lambda m: m,
        cumulant=np.exp,
        support="nonnegative",
    )
)
register_link(
    Link(
        "logit",
        inverse=expit,
        slope=lambda m: m * (1.0 - m),
        cumulant=lambda eta: np.logaddexp(0.0, eta),
        support="unit",
    )
)


# ------------------------------------------------------------------- the refusals


def refuse_unsupported(kind: str, detail: str = "") -> None:
    """Raise for a working model this package will not fake.

    Kept beside the constructors a user would reach for, and worded to say what the
    estimator would *need*: "not implemented" invites the reader to assume the gap is
    effort rather than a missing derivation.  An unknown link is a malformed value, so it
    raises ``MethodConfigurationError``, a ``ValueError``, as each other unknown-name check does.
    """
    if kind == "link":
        raise MethodConfigurationError(
            f"link={detail!r} is not a link this package knows; the registered ones are "
            f"{sorted(LINKS)}. A link is declared by its mean function and two "
            "derivatives of it. See cleverly.msm.Link and register_link. A new link needs a "
            "branch in tests/discrete_law.py before it can be trusted, since the "
            "projection it defines is solved by Newton rather than in closed form."
        )
    if kind == "estimated_weights":
        raise CapabilityError.from_refusal(_ESTIMATED_WEIGHTS)
    raise ValueError(f"unknown refusal {kind!r}")


#: Why an estimated projection weight is refused.  Written once, and read by both
#: ``_WEIGHTS_DECLARATION``, which :func:`refuse_msm_functions` runs at every site that
#: checks a model, and :func:`refuse_unsupported`.  No source path calls
#: ``refuse_unsupported("estimated_weights")``.  It is the public named refusal, and it shares
#: this text so that the two cannot drift apart.
_ESTIMATED_WEIGHTS = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "an estimated MSM projection weight (a 'stabilised' MSM) is refused. h(a, V) is then "
    "a functional of P, so the efficient influence function carries a further term for "
    "the pathwise derivative through the estimated mechanism or arm shares, and the "
    "influence curve reported here does not have it. The reported standard error can "
    "be too small, as an exact-law witness shows; its direction is not universal. "
    "docs/technical-reference/msm-projections.md (Variations) records the "
    "refusal and its reason.",
    alternative=(
        "Pass weights= as a known function of the arm and the covariates with "
        "weights_kind='known', or leave weights=None for uniform weights."
    ),
    roadmap="X64",
)

_UNDECLARED_WEIGHTS = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "MSM weights= needs a declaration of what the callable is. A weight computed from the "
    "sample, such as arm shares or a fitted mechanism, is estimated: h is then a functional "
    "of P, the reported influence curve omits its pathwise derivative, so its standard "
    "error can be wrong (docs/technical-reference/msm-projections.md, Variations). "
    "weights_kind='estimated' is refused for that reason.",
    alternative=(
        "Pass weights_kind='known' when h(a, V) is a fixed function of the arm and the "
        "covariates, chosen without reading the data."
    ),
)

#: The projection-weight declaration: the field ``weights_kind``, and the texts of its
#: refusals.  :mod:`cleverly._declarations` holds the three-state check, which other
#: declarations of a known function share.
_WEIGHTS_DECLARATION = FunctionDeclaration(
    "weights_kind",
    meaning=(
        "It declares whether the projection weight h(a, V) is a fixed function or one "
        "computed from the sample, and it is unrelated to the observation-weight setting "
        "weights_type="
    ),
    undeclared=_UNDECLARED_WEIGHTS,
    estimated=_ESTIMATED_WEIGHTS,
)

_ESTIMATED_DESIGN = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "an estimated MSM design is refused. A design computed from the sample, such as a "
    "covariate centred at its sample mean, can define a population-law target where phi "
    "is a functional of P. Its influence function can need a further term for the "
    "pathwise derivative through that statistic, which the reported influence curve lacks. "
    "The standard error can be wrong in either direction; an exact-law witness "
    "shows one that is too small. A realized learned-design target instead needs inference "
    "conditions that this API does not establish. docs/technical-reference/msm-projections.md "
    "(Variations) records the refusal and its reason.",
    alternative=(
        "Choose any centre independently of the analysis sample, then pass "
        "design_kind='known'. MSM.linear needs no declaration."
    ),
    roadmap="X64",
)

_UNDECLARED_DESIGN = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "MSM design= needs a declaration of what the callable is. A design computed from the "
    "sample, such as a covariate centred at its sample mean, is estimated. For a "
    "population-law target, phi is then a functional of P and the reported influence curve "
    "can omit its pathwise derivative, so its standard error can be wrong "
    "(docs/technical-reference/msm-projections.md, Variations). A realized "
    "learned-design target needs separate inference conditions that this API does not "
    "establish. design_kind='estimated' is refused for these reasons.",
    alternative=(
        "Pass design_kind='known' when phi is a fixed function of the arm (or the regimen "
        "and horizon) and the covariates, chosen without reading the data. MSM.linear needs "
        "no declaration: the design it builds is known by construction."
    ),
)

#: The working-design declaration: the field ``design_kind``, and the texts of its
#: refusals.  It shares the three-state check of :mod:`cleverly._declarations` with the
#: projection-weight declaration above.
_DESIGN_DECLARATION = FunctionDeclaration(
    "design_kind",
    meaning=(
        "It declares whether the working design phi is a fixed function or one computed "
        "from the sample."
    ),
    undeclared=_UNDECLARED_DESIGN,
    estimated=_ESTIMATED_DESIGN,
)


def refuse_continuous_msm_mechanisms(data: CausalData, *, subject: str, missingness: str) -> None:
    """Raise when a continuous-dose MSM fit carries a second mechanism its covariate lacks.

    The fluctuation that this package fits for a continuous-dose MSM
    (``build_submodel`` in :mod:`cleverly.estimators.targeting`) is the weighted one: the
    covariate :math:`h\\varphi(a)`, which moves the outcome regression at each grid dose,
    and regression weights :math:`1/g(A \\mid W)` at the observed dose.  A missing outcome
    needs the response mechanism at the observed dose too, in those weights and in the
    influence curve, and an intermediate variable needs the intermediate mechanism there.
    No targeting step or evidence for either is written, so the fit refuses at every
    ``cross_fit`` setting (X10 in ``docs/roadmap.md`` tracks the construction).  The rule
    keys on ``data.has_missing_outcome``, not on the declaration, as the missing-outcome
    check of ``CausalStudy.identify`` does: a declared indicator with every outcome observed
    keeps its fit.

    ``TMLE`` runs this before any learner, and ``CausalStudy.identify`` runs it on
    :class:`~cleverly.study.MSMProjection`.  ``build_submodel`` in
    :mod:`cleverly.estimators.targeting` keeps a backstop for its internal callers.

    Parameters
    ----------
    data : CausalData
        The data of the fit.  The check returns at once for a discrete treatment.
    subject : str
        What the message names as refused, such as ``"An MSM (msm=)"``.
    missingness : str
        How the caller declares missing outcomes, such as ``"delta="``.

    Raises
    ------
    CapabilityError
        If the treatment is continuous and ``data`` has a missing outcome or an
        intermediate variable.
    """
    if not data.is_continuous_treatment:
        return
    declared: list[str] = []
    mechanisms: list[str] = []
    if data.has_missing_outcome:
        declared.append(f"missing outcomes ({missingness})")
        mechanisms.append(
            f"the response mechanism P({data.delta_name or 'Delta'} = 1 | {data.treatment_name}, W)"
        )
    if data.has_intermediate:
        declared.append("an intermediate variable (intermediate=)")
        mechanisms.append(
            f"the intermediate mechanism P({data.intermediate_name or 'Z'} = z | "
            f"{data.treatment_name}, W)"
        )
    if not declared:
        return
    raise CapabilityError(
        f"{subject} on a continuous dose does not yet support {' and '.join(declared)}, "
        "in sample or cross-fitted. The fluctuation that this package fits is weighted by "
        "the inverse treatment density at the observed dose. Its weights and its influence "
        f"curve would also need {' and '.join(mechanisms)} at the observed dose. No "
        "targeting step or evidence for this composition is written here.",
        reason=RefusalReason.IMPLEMENTATION_GAP,
        alternative="Discretize the dose and fit the arm MSM with delta=.",
        roadmap="X10",
    )


def refuse_msm_functions(model: MSM) -> None:
    """Raise unless ``model`` declares a design and a weight this package can report on.

    A callable can close over any estimate, and nothing can inspect a closure, so the
    status of the design :math:`\\varphi(a, V)` is the declaration ``design_kind``, and
    the status of the weight ``h(a, V)`` is the declaration ``weights_kind``.  The checks
    run in order:

    1. A ``design`` that is not callable is a :class:`DataError`.
    2. A ``design_kind`` outside ``"known"``, ``"estimated"`` and ``None`` is a
       :class:`DataError`.  ``design_kind=None`` is a :class:`CapabilityError`, and so is
       ``design_kind="estimated"``, whose message names the pathwise-derivative term a
       population-law target can need.  A model whose ``design_kind`` is ``None`` and whose
       design has the exact type that :meth:`MSM.linear` builds reads as ``"known"``.
       That shorthand leaves the field ``None``, so its design is known by its type alone.
    3. A ``weights_kind`` outside ``"known"``, ``"estimated"`` and ``None`` is a
       :class:`DataError`.  A value that is not a ``str``, such as an array or
       ``pandas.NA``, is outside them.
    4. ``weights_kind="estimated"`` with no ``weights`` is a :class:`DataError`, because
       the declaration describes a callable the model does not have.  ``None`` or
       ``"known"`` with no ``weights`` passes: uniform weights are known.
    5. ``weights`` that is not callable is a :class:`CapabilityError`.  An array is one
       evaluation of ``h``, and nothing shows that it was not estimated.
    6. A callable with ``weights_kind=None`` is a :class:`CapabilityError`.
    7. ``weights_kind="estimated"`` is a :class:`CapabilityError` that names the
       missing pathwise-derivative term.

    :class:`MSM` runs this when it is declared, and ``TMLE`` and ``LTMLE`` run it again
    before any learner: a model changed with ``object.__setattr__`` can carry a
    declaration this version refuses. ``TMLE`` also runs it at the start of every
    retarget, which each sensitivity sweep calls, so a result with such a model refuses
    every recomputation.
    :meth:`MSMSet.evaluate` and :func:`cleverly.longitudinal.msm.evaluate_regimen_msm`
    run it before they call the design or the weight, so a direct call and the
    simulated-confounding replay refuse before any user function runs.  A longitudinal
    result keeps evaluated arrays and a marker that the source declarations passed, and
    a projection without that marker refuses truncation replay.

    Parameters
    ----------
    model : MSM
        The working model of a fit, or of a replay.

    Raises
    ------
    DataError
        If ``design`` is not callable, if a declaration is not one of the three states,
        or if ``weights_kind="estimated"`` declares a weight the model does not have.
    CapabilityError
        If ``design_kind`` is ``"estimated"``, or ``None`` on a design that
        :meth:`MSM.linear` did not build, if
        ``weights`` is not callable, or if a callable ``weights`` has ``weights_kind``
        ``None`` or ``"estimated"``.
    """
    # Typed ``object`` on purpose: this checks what a modified model holds at run time,
    # which its annotations do not guarantee.
    design: object = model.design
    if not callable(design):
        raise DataError(
            "MSM design= must be a callable that returns the (n, p) design: "
            "(arm_label, covariate_frame) -> (n, p) for a point treatment, and "
            "(regimen_label, horizon, baseline_frame) -> (n, p) for a longitudinal regimen "
            f"MSM; got {type(design).__name__}."
        )
    _DESIGN_DECLARATION.refuse(_design_kind(model))
    weights: object = model.weights
    kind: object = model.weights_kind
    # The check runs first, so the comparison below sees only None or a str.
    _WEIGHTS_DECLARATION.check(kind)
    if weights is None and kind == "estimated":
        raise DataError(
            "weights_kind='estimated' declares a weights= callable, and this model has none"
        )
    if weights is not None and not callable(weights):
        raise CapabilityError(
            "MSM weights= must be a callable that returns one weight per row: "
            "(arm_label, covariate_frame) -> (n,) for a point treatment, and "
            "(regimen_label, horizon, baseline_frame) -> (n,) for a longitudinal regimen "
            f"MSM; got {type(weights).__name__}. An array is one evaluation of h(a, V), "
            "and nothing here can show that it was not estimated from the sample, so it is "
            f"refused as an estimated weight would be. {_ESTIMATED_WEIGHTS.condition}",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative=_ESTIMATED_WEIGHTS.alternative,
        )
    if weights is not None:
        _WEIGHTS_DECLARATION.refuse(kind)


# ------------------------------------------------------------------ the declaration


@dataclass(frozen=True)
class _LinearDesign:
    """Pickle-compatible callable backing :meth:`MSM.linear`."""

    modifiers: tuple[str, ...]
    interaction: bool

    def __call__(self, level: Any, frame: Any) -> FloatArray:
        dose = _numeric_dose(level, _frame_len(frame))
        columns = [np.ones(_frame_len(frame)), dose]
        modifier_values = [_column(frame, name) for name in self.modifiers]
        columns.extend(modifier_values)
        if self.interaction:
            columns.extend(dose * values for values in modifier_values)
        return np.column_stack(columns)


def _design_kind(model: MSM) -> FunctionKind | None:
    """The design declaration of ``model``, with the rule that reads the shorthand's design.

    :meth:`MSM.linear` leaves ``design_kind`` ``None``.  When the field is ``None`` and the
    design has the exact type :class:`_LinearDesign`, :meth:`MSM.linear` built it, and that
    design is known by construction, so this reads ``"known"``.  The rule is the only way
    the shorthand's design reads as known, so a design swapped in with
    :func:`dataclasses.replace` has no declaration unless the user writes one.
    The rule tests the exact type: a user can set ``from_linear=True`` on any design, and a
    subclass passes ``isinstance``, so neither shows a known design.  Only
    :func:`refuse_msm_functions` and the simulated-confounding replay call this.
    """
    if model.design_kind is None and type(model.design) is _LinearDesign:
        return "known"
    return model.design_kind


@dataclass(frozen=True)
class MSM:
    r"""A working model, declared as a design function and the names of its terms.

    ``design`` is handed one treatment *level* -- the user's own label, not an internal
    code -- and a dataframe of the covariates in the backend the data arrived in, and
    returns the ``(n, p)`` design :math:`\varphi(a, V)` for that arm.  It is called once
    per arm.  A written design declares that it is a fixed function with
    ``design_kind="known"``.

    .. code-block:: python

        MSM(
            design=lambda a, w: np.column_stack([np.ones(len(w)), np.full(len(w), a)]),
            terms=("(intercept)", "a"),
            design_kind="known",
        )

    Reading the covariate frame rather than the whole dataset is the same restriction
    :class:`cleverly.interventions.Rule` works under and for the same reason: a working
    model whose design read ``Y`` would not be a model for a counterfactual mean, and one
    that read the observed ``A`` would be summarising the arms nobody was assigned to
    differently from the ones they were.  The columns are the *encoded* covariates, so a
    categorical column appears as the indicators the data layer expanded it into;
    ``data.covariate_names`` is the list to write a design against.

    A coefficient whose term varies on few rows gets a wider interval, read from a Student t on
    the number of rows or clusters that decide it, and none when fewer than 3 do.

    Parameters
    ----------
    design : callable
        ``(arm_label, covariate_frame) -> (n, p)`` for a point treatment, and
        ``(regimen_label, horizon, baseline_frame) -> (n, p)`` for a longitudinal regimen
        MSM.  It must be a **known** function, and ``design_kind`` declares that it is.  For
        a point treatment on pandas, the covariate frame is a view of the covariates: on
        pandas 3 a write to it copies first, and below pandas 3 a write to existing values
        raises.
    terms : tuple of str
        One name per design column, used verbatim in the reported parameter names:
        ``msm[a:W1]``.
    weights : callable or None
        ``h(a, V)``, as ``(arm_label, covariate_frame) -> (n,)``.  ``None`` means uniform,
        which weights every arm and every unit equally.  It must be a **known** function,
        and ``weights_kind`` declares that it is.  It reads the same covariate frame as
        ``design``.
    link : {"identity", "log", "logit"}
        ``"identity"``, ``"log"`` or ``"logit"``.  The link also chooses the projection's
        loss: least squares for the identity, the quasi-Poisson loss for the log and the
        quasi-binomial loss for the logit, each convex in :math:`\beta` (:class:`Link`).
        Every link's fit is a single fluctuation.  What the coefficients *mean* changes
        with it -- under ``"log"`` a coefficient is a log risk ratio and
        under ``"logit"`` a log odds ratio, which is what
        :meth:`~cleverly.estimators.base.TMLEResult.coefficients` exponentiates.
    from_linear : bool
        Set by :meth:`linear` and by nothing else.  That shorthand reads the label it is
        handed as a *dose*, which a treatment arm can be and a regimen cannot, so a
        working model over regimens refuses it (:mod:`cleverly.longitudinal.msm`).
        ``_numeric_level`` already refuses a string label, but a regimen legitimately
        called ``"0"`` would be read as a dose of zero and reported without complaint --
        a flag on the declaration is what makes that structural rather than lucky.  It
        declares nothing about the design: the design declaration is ``design_kind``.
    doses : tuple of float
        On a continuous treatment, the projection's dose range and required break points:
        at least two strictly increasing doses.  The estimand integrates the projection
        loss against Lebesgue measure on ``[doses[0], doses[-1]]``; the doses do not weight
        the integral.  Put every kink or jump of ``h`` or of ``design`` among them, so that
        the quadrature has a break there.  The fitted dose density must be positive at every
        node of both quadrature rules wherever ``h > 0``, which is stronger than positivity
        at the declared doses.  Empty on the finite-arm path.
    nodes_per_piece : int
        Gauss-Legendre nodes on each piece of a continuous projection's quadrature
        (:class:`MSMRule`), default :data:`DEFAULT_NODES_PER_PIECE`.  A setting of the
        computation, not of the estimand: the fit also projects on a rule with twice the
        nodes and warns when the two projections differ by more
        than :data:`QUADRATURE_SHIFT_LIMIT` standard errors.  The fit holds two ``(n, K)``
        arrays at the ``K`` nodes of both rules, so a larger value costs memory:
        the fit refuses, before any learner, a prediction
        (:func:`continuous_msm_memory`) above ``max_memory_bytes`` or the memory available.
        The result keeps those arrays, so a saved result grows with ``K`` too.
    weights_kind : {"known", "estimated"} or None
        The declaration that ``weights`` is a known function.  A callable ``weights``
        needs ``"known"``: a fixed function of the arm and the covariates, chosen without
        reading the data.  ``None`` with a callable, and ``"estimated"``, are refused by
        :func:`refuse_msm_functions`, because a weight computed from the sample makes
        ``h`` a functional of :math:`P` and the reported influence curve omits its
        pathwise derivative.  It is unrelated to
        :data:`cleverly.data.weighting.WeightKind`, which describes observation weights.
        It follows ``nodes_per_piece``, so ``link`` stays the fourth positional argument.
    design_kind : {"known", "estimated"} or None
        The declaration that ``design`` is a known function: a fixed function of the arm
        (or the regimen and horizon) and the covariates, chosen without reading the data.
        ``None`` and ``"estimated"`` are refused by :func:`refuse_msm_functions`.  A
        population-law target using a sample-computed design, such as a covariate centred
        at its sample mean, can need a pathwise derivative through that statistic, which
        the reported curve lacks.  ``None`` reads as ``"known"`` only when the design
        has the exact type that :meth:`linear` builds.  That design is known by
        construction, so :meth:`linear` leaves this field ``None``, and a design swapped
        into its model with :func:`dataclasses.replace` needs its own declaration.
    """

    design: Callable[..., Any]
    terms: tuple[str, ...]
    weights: Callable[..., Any] | None = None
    link: MSMLink = "identity"
    from_linear: bool = False
    doses: tuple[float, ...] = ()
    nodes_per_piece: int = DEFAULT_NODES_PER_PIECE
    weights_kind: MSMWeightsKind | None = None
    design_kind: FunctionKind | None = None

    def __post_init__(self) -> None:
        link_for(str(self.link))
        terms = tuple(str(term) for term in self.terms)
        if not terms:
            raise DataError("a working model needs at least one term")
        if len(set(terms)) != len(terms):
            raise DataError(f"working-model terms must be distinct; got {list(terms)}")
        refuse_msm_functions(self)
        object.__setattr__(self, "terms", terms)
        doses = tuple(float(value) for value in self.doses)
        if doses and (
            len(doses) < 2 or not np.all(np.isfinite(doses)) or np.any(np.diff(doses) <= 0.0)
        ):
            raise DataError(
                "a continuous MSM needs at least two finite, strictly increasing doses: the "
                "first and last are the projection's dose range"
            )
        object.__setattr__(self, "doses", doses)
        if (
            isinstance(self.nodes_per_piece, bool)
            or int(self.nodes_per_piece) != self.nodes_per_piece
            or self.nodes_per_piece < 2
        ):
            raise DataError("nodes_per_piece must be an integer of at least 2")
        object.__setattr__(self, "nodes_per_piece", int(self.nodes_per_piece))

    # ---------------------------------------------------------------- shorthand

    @classmethod
    def linear(
        cls,
        *,
        modifiers: Sequence[str] = (),
        interaction: bool = True,
        weights: Callable[[Any, Any], Any] | None = None,
        weights_kind: MSMWeightsKind | None = None,
        link: MSMLink = "identity",
        doses: Sequence[float] = (),
        nodes_per_piece: int = DEFAULT_NODES_PER_PIECE,
    ) -> MSM:
        r"""The usual dose-response model, without writing the design out by hand.

        ``MSM.linear(modifiers=("W1",))`` is
        :math:`m(a, V) = \beta_0 + \beta_1 a + \beta_2 W_1 + \beta_3 a W_1`, and
        ``interaction=False`` drops the last term.  With no modifiers it is a plain
        dose-response line, whose slope is the average change in counterfactual mean per
        unit of treatment under the :math:`h`-weighted projection.  ``link=`` puts that
        linear predictor inside a link, so ``link="log"`` makes :math:`\beta_1` a log risk
        ratio per unit of treatment rather than a risk difference.

        The arm enters as a *number*, so this requires numeric treatment levels: it reads
        the arms as a dose to be extrapolated between.  A string-labelled treatment is
        refused rather than coded silently, because ``{"low", "medium", "high"}`` sorts
        alphabetically and the resulting slope would be per-step in an order nobody chose.
        Pass ``design=`` with ``design_kind='known'`` and code the arms yourself where that
        is what you want.

        The design this builds is a fixed function of the arm and the named covariates, so
        it needs no declaration, and the model leaves ``design_kind`` ``None``.
        :func:`refuse_msm_functions` reads the exact type of this design as known.  A
        design swapped in with :func:`dataclasses.replace` has another type, so it needs
        ``design_kind="known"`` of its own.  ``weights=`` and
        ``weights_kind=`` are forwarded unchanged, so a callable weight needs
        ``weights_kind="known"`` here as it does on :class:`MSM`.

        Parameters
        ----------
        modifiers : sequence of str
            The encoded covariates that enter the model as main effects.
        interaction : bool
            Whether each modifier also enters as a product with the dose, named
            ``a:<modifier>``.
        weights : callable or None
            The projection weight ``h(a, V)``, forwarded to :class:`MSM`.  ``None`` means
            uniform.
        weights_kind : {"known", "estimated"} or None
            The declaration of ``weights``, forwarded to :class:`MSM`.
        link : {"identity", "log", "logit"}
            The link, forwarded to :class:`MSM`.
        doses : sequence of float
            On a continuous treatment, the dose range and break points of the projection
            (at least two increasing doses; see :class:`MSM`).  The fitted dose density
            must be positive at every node of both quadrature rules.  Empty on the
            finite-arm path.
        nodes_per_piece : int
            Gauss-Legendre nodes on each piece of the continuous projection's quadrature,
            forwarded to :class:`MSM`.  A setting of the computation, not of the estimand;
            the memory the fit needs, which the fit checks before any learner, and the size
            of the saved result grow with it.

        Returns
        -------
        MSM
            A working model whose design is linear in the dose and the modifiers, with
            ``from_linear=True`` and ``design_kind=None``.
        """
        names = tuple(str(m) for m in modifiers)
        terms = ("(intercept)", "a", *names)
        if interaction:
            terms = (*terms, *(f"a:{name}" for name in names))

        return cls(
            design=_LinearDesign(names, interaction),
            terms=terms,
            weights=weights,
            weights_kind=weights_kind,
            link=link,
            from_linear=True,
            doses=tuple(float(value) for value in doses),
            nodes_per_piece=nodes_per_piece,
        )


def _frame_len(frame: Any) -> int:
    """Row count of whatever backend's frame a design was handed."""
    try:
        return len(frame)
    except TypeError:  # pragma: no cover - every supported backend defines __len__
        return int(frame.shape[0])


def _column(frame: Any, name: str) -> FloatArray:
    """One covariate column as a float array, in whichever backend the frame is."""
    try:
        values = frame[name]
    except (KeyError, IndexError) as error:
        raise DataError(
            f"the working model names a modifier {name!r} that is not one of the encoded "
            "covariates. Note that a categorical covariate appears under the indicator "
            "names the data layer expanded it into; data.covariate_names is the list to "
            "write against."
        ) from error
    return np.asarray(_as_array(values), dtype=float).reshape(-1)


def _numeric_level(level: Any) -> float:
    """A treatment level read as a dose, or a refusal naming the alternative."""
    try:
        return float(level)
    except (TypeError, ValueError):
        raise DataError(
            f"MSM.linear reads the treatment level {level!r} as a number, and it is not "
            "one. A working model linear in the arm treats it as a dose to interpolate "
            "between, which a label has no ordering for, and the sort order a coding "
            "would fall back on is not one anybody chose. Pass design= with "
            "design_kind='known' and code the arms explicitly."
        ) from None


def reads_numeric_levels(model: MSM) -> bool:
    """Whether ``model`` has the design of :meth:`MSM.linear`, which reads levels as numbers.

    The test is the exact type, as in :func:`_design_kind`: ``from_linear=True`` can sit on
    any design, and a design the user wrote may code tuple levels itself.

    Parameters
    ----------
    model : MSM
        The working model.

    Returns
    -------
    bool
        ``True`` for the design of :meth:`MSM.linear`.
    """
    return type(model.design) is _LinearDesign


def tuple_level_refusal(treatment: str) -> Refusal:
    """The refusal of :meth:`MSM.linear` on a treatment whose levels are tuples.

    An all-categorical vector treatment is one categorical treatment over the observed
    tuples of its columns.  :meth:`MSM.linear` reads a level as a number, and a tuple is not
    one, so the refusal names the treatment and the fits that do read tuple levels.

    Parameters
    ----------
    treatment : str
        How the condition names the treatment, such as ``"treatment 'A+coupon'"``.

    Returns
    -------
    Refusal
        The ``invalid_declaration`` refusal, with the alternatives.
    """
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"MSM.linear reads each treatment level as a number, and {treatment} is a "
        "combination of categorical columns whose levels are tuples. A working model linear "
        "in the treatment has no numeric dose to read on such a treatment.",
        alternative=(
            "Write MSM(design=..., terms=..., design_kind='known') with a design that codes "
            "each tuple level, or ask for CounterfactualMean or ATE, which report one "
            "estimate per combination."
        ),
    )


def _numeric_dose(level: Any, n: int) -> FloatArray:
    """A scalar dose broadcast to rows, or one observed dose per row."""
    if isinstance(level, tuple):
        raise CapabilityError.from_refusal(
            tuple_level_refusal(f"the treatment with the level {level!r}")
        )
    try:
        values = np.asarray(level, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        _numeric_level(level)  # raises the established message
        raise  # pragma: no cover
    if values.size == 1:
        return np.full(n, float(values[0]))
    if values.size != n or not np.all(np.isfinite(values)):
        raise DataError(f"a dose must be finite and have length 1 or {n}; got {values.size}")
    return values


# ------------------------------------------------------------------- the evaluation


@dataclass(frozen=True)
class MSMRule:
    r"""The quadrature of a continuous-dose projection: a coarse rule and its doubling.

    The projection integrates against Lebesgue measure on ``[doses[0], doses[-1]]``.  Both
    rules are composite Gauss-Legendre rules on the same partition, broken at the declared
    doses and at the binned density's edges and bin centres
    (:func:`cleverly.dose_response.density_breaks`), so that :math:`1/g` is smooth on every
    piece; the doubled rule has twice the nodes on each piece, and the coefficient change
    between the two is the fit's ``quadrature_shift``.

    Parameters
    ----------
    nodes : ndarray
        ``(K,)`` the coarse rule's doses.
    mass : ndarray
        ``(K,)`` their quadrature masses.
    fine_nodes : ndarray
        ``(K_fine,)`` the doubled rule's doses.
    fine_mass : ndarray
        ``(K_fine,)`` their quadrature masses.
    breaks : tuple of float
        The partition's points: both ends and every break strictly inside, sorted.
    """

    nodes: FloatArray
    mass: FloatArray
    fine_nodes: FloatArray
    fine_mass: FloatArray
    breaks: tuple[float, ...] = ()

    @classmethod
    def build(
        cls,
        lower: float,
        upper: float,
        breaks: Sequence[float] | FloatArray,
        nodes_per_piece: int,
    ) -> MSMRule:
        """Both rules on ``[lower, upper]`` with the given break points.

        Parameters
        ----------
        lower : float
            The dose range's lower end.
        upper : float
            The dose range's upper end.
        breaks : sequence of float
            The break points: the declared doses and the density's edges and centres.
        nodes_per_piece : int
            The coarse rule's nodes on each piece; the doubled rule has twice as many.

        Returns
        -------
        MSMRule
            The two rules.
        """
        from .dose_response import composite_rule

        nodes, mass = composite_rule(lower, upper, breaks, nodes_per_piece)
        fine_nodes, fine_mass = composite_rule(lower, upper, breaks, 2 * nodes_per_piece)
        inside = np.asarray(list(breaks), dtype=float)
        inside = inside[(inside > lower) & (inside < upper)]
        points = np.unique(np.concatenate([[float(lower), float(upper)], inside]))
        return cls(nodes, mass, fine_nodes, fine_mass, tuple(float(x) for x in points))


def msm_rule(msm: MSM, data: CausalData, density_bins: int | None = None) -> MSMRule:
    """The quadrature of a continuous-dose projection on ``data``.

    The breaks are the declared doses and the binned density's edges and bin centres, read
    from the observed doses as the density reads them
    (:func:`~cleverly.learners.density.bin_edges` with the fit's bin count), so the rule is
    known before any learner runs.  The fit checks after the density fit that the density
    used these edges.

    Parameters
    ----------
    msm : MSM
        The declared working model, with ``doses``.
    data : CausalData
        The study data, whose observed doses set the bin edges.
    density_bins : int or None
        The fit's ``density_bins``; ``None`` is
        :func:`~cleverly.learners.density.default_density_bins`.

    Returns
    -------
    MSMRule
        The coarse rule and its doubling.
    """
    from .dose_response import density_breaks
    from .learners.density import bin_edges, default_density_bins

    doses = np.asarray(data.treatment, dtype=float)
    if data.two_phase is not None or np.any(data.weights == 0):
        # Match the pooled rows that supply the fitted density's grid.
        doses = doses[np.asarray(data.weights > 0.0)]
    n_bins = default_density_bins(doses.size) if density_bins is None else int(density_bins)
    edges = bin_edges(doses, n_bins, name=data.treatment_name)
    breaks = np.concatenate([np.asarray(msm.doses, dtype=float), density_breaks(edges)])
    return MSMRule.build(msm.doses[0], msm.doses[-1], breaks, msm.nodes_per_piece)


def msm_layout(msm: MSM) -> tuple[bool, bool]:
    """Whether a continuous working model's design and its weights vary by row.

    A static rule read from the declaration, before any data (X142 9z Part B): the design
    is the same on every row when it is :meth:`MSM.linear`'s with no modifiers (its type is
    exactly ``_LinearDesign``), and the weights are when there is no ``weights=`` function.
    The two are decided apart, because a weight function can read ``V`` beside a
    row-constant design.  :meth:`MSMSet.evaluate` stores a row-constant array as its
    ``(K, p)`` or ``(K,)`` block, and :func:`continuous_msm_term` counts by the same rule,
    so the memory guard and the stored arrays cannot disagree.

    Parameters
    ----------
    msm : MSM
        The declared working model.

    Returns
    -------
    tuple of bool
        ``(design_by_row, weights_by_row)``.
    """
    design = msm.design
    constant_design = type(design) is _LinearDesign and not design.modifiers
    return (not constant_design, msm.weights is not None)


def _count(rows: IntArray | slice, n: int) -> int:
    """How many rows ``rows`` selects out of ``n``."""
    if isinstance(rows, slice):
        return len(range(*rows.indices(n)))
    return int(np.asarray(rows).size)


def projection_tile_rows(n_nodes: int, n_terms: int) -> int:
    """Rows per tile of a continuous working model's projection passes.

    The projection's contractions hold the design tile, its product with the weights and
    their einsum operands at once: the X142 9z pilot traced about ``2.6 p + 11`` arrays of a
    row and node at ``p`` = 6 and 8, so the tile is sized for ``3 p`` beside
    :data:`~cleverly.fluctuation.node_arms.TILE_ARRAYS`.
    """
    from .fluctuation.node_arms import tile_rows

    return tile_rows(n_nodes, 3 * n_terms)


@dataclass(frozen=True)
class MSMSet:
    r"""A working model evaluated on the data: the design and weights at every arm.

    Arrays only, no callables -- the same rule
    :class:`cleverly.interventions.RegimeSet` and
    :class:`cleverly.interventions.PolicySet` follow, and for the same two reasons.
    Everything reached through :meth:`cleverly.TMLE.retarget` -- a truncation curve, the
    score check, a sensitivity sweep -- must target the *declared* model without the
    user's design function having to be callable again, and a loaded result carries no
    callables at all.

    Attributes
    ----------
    terms:
        One name per coefficient, in column order.
    design:
        ``(n, K, p)``: ``design[i, j, :]`` is :math:`\varphi(\text{arms}[j], V_i)`.  On a
        continuous dose whose design is the same on every row (:func:`msm_layout`), the
        ``(K, p)`` block alone.
    weights:
        ``(n, K)``: ``weights[i, j]`` is :math:`h(\text{arms}[j], V_i)`.  On a continuous dose
        with no weight function, the ``(K,)`` row alone; so are :attr:`clever_weights` and
        :attr:`fine_weights`.  :meth:`design_tile` and :meth:`weights_tile` read either
        layout a row tile at a time.
    arms:
        The arm codes the second axis is keyed by, ascending -- the treatment arms the
        projection sums over, which stay arms even though the parameters do not.
    link:
        The declared link, by name.  A *string* rather than a :class:`Link`, so that this
        object stays arrays-and-scalars: it is what a saved fit writes and what
        :meth:`cleverly.TMLE.retarget` reads, and a callable in either place would make a
        loaded result a different thing from a fresh one.
    linear:
        Whether the design is the one :meth:`MSM.linear` builds, by
        :func:`reads_numeric_levels`.  Only there is the term named ``a`` the treatment, so
        only there do ``a`` and its ``a:*`` interactions have a null of zero.
    """

    terms: tuple[str, ...]
    design: FloatArray
    weights: FloatArray
    arms: tuple[float, ...]
    link: MSMLink = "identity"
    #: ``h(a,V)`` without quadrature mass, used in the continuous clever covariate.
    clever_weights: FloatArray | None = None
    observed_design: FloatArray | None = None
    observed_weights: FloatArray | None = None
    dose_values: tuple[float, ...] = ()
    #: On a continuous dose, how many leading arms are the coarse rule's nodes.  The rest are
    #: the doubled rule's nodes: arms with weight zero in :attr:`weights`, so that they are
    #: fluctuated along the coarse fit's path without entering its projection, and with their
    #: own quadrature weights in :attr:`fine_weights`.  ``None`` means every arm is coarse.
    n_coarse: int | None = None
    #: ``(n, K_fine)`` ``h(a, V)`` times the doubled rule's mass at its nodes, or ``None``.
    fine_weights: FloatArray | None = None
    #: On a continuous dose, the quadrature's partition points (:attr:`MSMRule.breaks`), so
    #: the fit can check that every edge of the density it fitted is one of them.
    quadrature_breaks: tuple[float, ...] | None = None
    linear: bool = False
    #: The rows the model was evaluated on.  Set when the design or the weights are stored
    #: as a row-constant block, whose shape does not carry ``n``.
    n_rows: int | None = None

    def __post_init__(self) -> None:
        link_for(str(self.link))
        design = np.asarray(self.design, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        compact = design.ndim == 2 or weights.ndim == 1
        if compact and (self.n_rows is None or not self.dose_values):
            raise DataError(
                "a row-constant design or weight block is stored only on a continuous dose, "
                "with the rows it stands for"
            )
        n = int(self.n_rows) if self.n_rows is not None else int(design.shape[0])
        if design.ndim == 2:
            if design.shape[0] != len(self.arms):
                raise DataError(
                    f"the working model's design block must have shape ({len(self.arms)}, p) "
                    f"(arms, terms), got {design.shape}"
                )
        elif design.ndim != 3 or design.shape[1] != len(self.arms) or design.shape[0] != n:
            raise DataError(
                f"the working model's design must have shape (n, {len(self.arms)}, p) ("
                f"rows, arms, terms), got {design.shape}"
            )
        if design.shape[-1] != len(self.terms):
            raise DataError(
                f"the design has {design.shape[-1]} column(s) but {len(self.terms)} term "
                f"name(s) {list(self.terms)}"
            )
        row_shape = (len(self.arms),) if weights.ndim == 1 else (n, len(self.arms))
        if weights.shape != row_shape:
            raise DataError(
                f"the working model's weights must have shape {row_shape}; got {weights.shape}"
            )
        _check_values(design, weights)
        object.__setattr__(self, "design", design)
        object.__setattr__(self, "weights", weights)
        clever = (
            weights if self.clever_weights is None else np.asarray(self.clever_weights, dtype=float)
        )
        if clever.shape != weights.shape or np.any(~np.isfinite(clever)) or np.any(clever < 0.0):
            raise DataError("continuous-MSM clever weights must match the projection-weight shape")
        object.__setattr__(self, "clever_weights", clever)
        object.__setattr__(self, "n_rows", n if compact else None)
        doses = tuple(float(value) for value in self.dose_values)
        if doses:
            if len(doses) != len(self.arms):
                raise DataError("continuous-MSM doses must have one value per integration code")
            observed_design = np.asarray(self.observed_design, dtype=float)
            observed_weights = np.asarray(self.observed_weights, dtype=float).reshape(-1)
            if observed_design.shape != (n, len(self.terms)):
                raise DataError("continuous-MSM observed design has the wrong shape")
            if observed_weights.shape != (n,):
                raise DataError("continuous-MSM observed weights have the wrong shape")
            object.__setattr__(self, "observed_design", observed_design)
            object.__setattr__(self, "observed_weights", observed_weights)
        object.__setattr__(self, "dose_values", doses)
        coarse = len(self.arms) if self.n_coarse is None else int(self.n_coarse)
        if not 0 < coarse <= len(self.arms):
            raise DataError("the coarse rule must hold between one and every arm")
        if self.fine_weights is not None:
            fine = np.asarray(self.fine_weights, dtype=float)
            fine_shape = (
                (len(self.arms) - coarse,)
                if weights.ndim == 1
                else (
                    n,
                    len(self.arms) - coarse,
                )
            )
            if fine.shape != fine_shape:
                raise DataError("continuous-MSM fine weights must cover the fine nodes")
            if np.any(weights[..., coarse:] != 0.0):
                raise DataError("the fine nodes must carry no weight in the coarse projection")
            object.__setattr__(self, "fine_weights", fine)
        elif coarse != len(self.arms):
            raise DataError("fine nodes need their fine weights")
        object.__setattr__(self, "n_coarse", None if coarse == len(self.arms) else coarse)
        self._check_rank()

    def _check_rank(self) -> None:
        """Refuse a design whose projection is not one vector."""
        check_projection_rank(
            self.gram,
            self.terms,
            axis="doses" if self.continuous else "arms",
            error=_UnidentifiedProjectionError,
        )

    # ------------------------------------------------------------------ build

    @classmethod
    def precheck(cls, msm: MSM, data: CausalData, *, density_bins: int | None = None) -> MSMRule:
        """Every refusal :meth:`evaluate` makes on a continuous dose, without its arrays.

        A by-row layout (:func:`msm_layout`) holds ``(n, K)`` arrays or more once evaluated,
        so the fit evaluates it after the treatment mechanism has returned (X142 9z D1),
        and :meth:`~cleverly.TMLE.planned_fits` never does.  This runs first, before any
        learner: the declaration's refusals and the dose range, the rule, the design and
        the weights at the observed dose and at every coarse node, one node at a time (their
        shape, a non-finite design, a non-finite or negative weight), and the rank of the
        projection from those nodes' Gram matrix.  A user function that fails only at a fine
        (doubled-rule) node is still met by :meth:`evaluate`, after the mechanism fit.

        Parameters
        ----------
        msm : MSM
            The declared working model, over a continuous dose.
        data : CausalData
            Validated study data.
        density_bins : int or None
            The fit's ``density_bins``, as :meth:`evaluate` takes it.

        Returns
        -------
        MSMRule
            The rule, for :meth:`evaluate`'s ``rule``.

        Raises
        ------
        CapabilityError
            If :func:`refuse_msm_functions` refuses a declaration of ``msm``.
        DataError
            As :meth:`evaluate` raises it before its arrays, and for a rank-deficient design.
        """
        _check_declaration(msm, data)
        frame = lazy_frame(lambda: _covariate_frame(data))
        rule = msm_rule(msm, data, density_bins)
        _arm_design(msm, data.treatment, frame, data.n)
        _arm_weights(msm, data.treatment, frame, data.n)
        p = len(msm.terms)
        gram = np.zeros((p, p))
        for node, mass in zip(rule.nodes, rule.mass, strict=True):
            design = _arm_design(msm, float(node), frame, data.n)
            weights = _arm_weights(msm, float(node), frame, data.n)
            _check_values(design, weights)
            gram = gram + np.einsum("ip,iq,i->pq", design, design, weights * mass, optimize=True)
        check_projection_rank(
            gram / max(data.n, 1), msm.terms, axis="doses", error=_UnidentifiedProjectionError
        )
        return rule

    @classmethod
    def evaluate(
        cls,
        msm: MSM,
        data: CausalData,
        *,
        density_bins: int | None = None,
        rule: MSMRule | None = None,
    ) -> MSMSet:
        """Evaluate ``msm``'s design and weights at every arm of ``data``.

        On a continuous dose the arms are the nodes of the projection's quadrature
        (:func:`msm_rule`): the coarse rule's nodes first, weighted by ``h`` times their
        mass, then the doubled rule's nodes with weight zero and their own masses in
        :attr:`fine_weights`.

        Called once, where the nuisances are fitted, so that a fit and everything
        retargeted from it agree on what the working model is by construction rather than
        by re-running the user's function and hoping it is deterministic.

        It runs :func:`refuse_msm_functions` before it calls the design or the weight.  A
        model changed with ``object.__setattr__`` can reach this method directly with a
        declaration this version refuses.

        Parameters
        ----------
        msm : MSM
            The declared working model.
        data : CausalData
            Validated study data, which supplies the covariates and the arms.
        density_bins : int or None
            The fit's ``density_bins``, which sets the bin edges the rule breaks at on a
            continuous dose; ``None`` is the density's default.
        rule : MSMRule or None
            The rule to use instead, on a continuous dose.

        Returns
        -------
        MSMSet
            The design and the weights at every arm, as arrays.

        Raises
        ------
        CapabilityError
            If :func:`refuse_msm_functions` refuses a declaration of ``msm``.
        DataError
            If a declaration is not one of the three states, or if the design or the
            weights do not fit the data.
        """
        _check_declaration(msm, data)
        # Each design and weights call reads its own shallow frame (lazy_frame).
        frame = lazy_frame(lambda: _covariate_frame(data))
        if data.is_continuous_treatment:
            if rule is None:
                rule = msm_rule(msm, data, density_bins)
            nodes = np.concatenate([rule.nodes, rule.fine_nodes])
            design_by_row, weights_by_row = msm_layout(msm)
            # A row-constant design or weight keeps its first row: every row holds the same.
            if design_by_row:
                # Filled node by node: stacking a list held the design twice (X142 9z B5).
                first = _arm_design(msm, nodes[0], frame, data.n)
                design = np.empty((data.n, nodes.size, first.shape[1]), dtype=first.dtype)
                design[:, 0, :] = first
                del first
                for k in range(1, nodes.size):
                    design[:, k, :] = _arm_design(msm, nodes[k], frame, data.n)
            else:
                design = np.stack([_arm_design(msm, dose, frame, data.n)[0] for dose in nodes])
            clever: FloatArray  # (n, K) by row, or (K,) row-constant
            if weights_by_row:
                clever = np.empty((data.n, nodes.size))
                for k, dose in enumerate(nodes):
                    clever[:, k] = _arm_weights(msm, dose, frame, data.n)
            else:
                clever = np.ones(nodes.size)
            coarse = rule.nodes.size
            mass = np.concatenate([rule.mass, np.zeros(rule.fine_nodes.size)])
            lower, upper = msm.doses[0], msm.doses[-1]
            observed_weights = _arm_weights(msm, data.treatment, frame, data.n)
            # Not in place: a weight function may return a read-only array (a pandas column).
            observed_weights = observed_weights * (
                (data.treatment >= lower) & (data.treatment <= upper)
            )
            return cls(
                msm.terms,
                design,
                clever * mass,
                tuple(float(code) for code in range(nodes.size)),
                msm.link,
                clever_weights=clever,
                observed_design=_arm_design(msm, data.treatment, frame, data.n),
                observed_weights=observed_weights,
                dose_values=tuple(float(dose) for dose in nodes),
                n_coarse=coarse,
                fine_weights=(
                    clever[..., coarse:] * rule.fine_mass if rule.fine_nodes.size else None
                ),
                quadrature_breaks=rule.breaks,
                linear=reads_numeric_levels(msm),
                n_rows=data.n,
            )
        designs: list[FloatArray] = []
        weights: list[FloatArray] = []
        for code in data.arm_codes:
            label = data.arm_label(code)
            designs.append(_arm_design(msm, label, frame, data.n))
            weights.append(_arm_weights(msm, label, frame, data.n))
        return cls(
            msm.terms,
            np.stack(designs, axis=1),
            np.column_stack(weights),
            tuple(float(code) for code in data.arm_codes),
            msm.link,
            linear=reads_numeric_levels(msm),
        )

    # ------------------------------------------------------------------ access

    @property
    def n(self) -> int:
        return int(self.n_rows) if self.n_rows is not None else int(self.design.shape[0])

    @property
    def n_arms(self) -> int:
        return len(self.arms)

    @property
    def design_by_row(self) -> bool:
        """Whether :attr:`design` holds one ``(K, p)`` slab per row."""
        return np.ndim(self.design) == 3

    @property
    def weights_by_row(self) -> bool:
        """Whether :attr:`weights` holds one ``(K,)`` row per row."""
        return np.ndim(self.weights) == 2

    def design_tile(self, rows: IntArray | slice, arms: slice = slice(None)) -> FloatArray:
        """``(m, K, p)`` design of ``rows`` at ``arms`` (a broadcast view when row-constant)."""
        if self.design_by_row:
            return np.asarray(self.design[rows][:, arms, :], dtype=float)
        block = np.asarray(self.design, dtype=float)[arms]
        return np.broadcast_to(block, (_count(rows, self.n), *block.shape))

    def weights_tile(
        self, rows: IntArray | slice, arms: slice = slice(None), *, kind: str = "projection"
    ) -> FloatArray:
        """``(m, K)`` weights of ``rows`` at ``arms``: ``projection``, ``clever`` or ``fine``."""
        source = {
            "projection": self.weights,
            "clever": self.clever_weights,
            "fine": self.fine_weights,
        }[kind]
        values = np.asarray(source, dtype=float)
        if values.ndim == 2:
            return np.asarray(values[rows][:, arms], dtype=float)
        block = values[arms]
        return np.broadcast_to(block, (_count(rows, self.n), *block.shape))

    @property
    def n_terms(self) -> int:
        return len(self.terms)

    @property
    def continuous(self) -> bool:
        return bool(self.dose_values)

    @property
    def codes(self) -> tuple[float, ...]:
        """Coefficient codes, ``(0.0, ..., p-1.0)`` -- what the parameters are keyed by.

        The arms are keyed separately, by :attr:`arms`.  Both are float codes with labels
        carried alongside, which is the convention every axis in this package follows; the
        difference is only which of the two a *parameter* belongs to.
        """
        return tuple(float(j) for j in range(self.n_terms))

    @property
    def labels(self) -> dict[float, str]:
        """Coefficient code to term name, which is what ``parameter_name`` is given."""
        return {float(j): term for j, term in enumerate(self.terms)}

    @property
    def gram(self) -> FloatArray:
        r"""``M``, the ``(p, p)`` weighted Gram matrix :math:`P_n \sum_a h\,\varphi\varphi^\top`.

        Free of every nuisance estimate: :math:`h` and :math:`\varphi` are known
        functions, so :math:`M` depends on the data only through the empirical
        distribution of :math:`V`.  That is what keeps the influence curve to the two
        terms in :func:`~cleverly.inference.influence.msm_coefficients` rather than
        carrying a third for the estimation of :math:`M`.

        Here for :meth:`_check_rank` only: the *observation*-weighted form the estimate
        uses is built inside :func:`solve_projection`, and this deliberately does not try
        to be it.  Two implementations of one projection would be two things to keep in
        step, and it is the estimate's that is checked against an oracle.

        Under a non-identity link this is **not** the matrix the estimate inverts -- that
        one carries :math:`dm/d\eta` and depends on :math:`\beta` -- but it is still
        exactly the right thing for the rank check,
        which is a statement about the *design* being one vector's worth of directions and
        not about where the projection lands.
        """
        if not self.design_by_row and not self.weights_by_row:
            # Every row holds the same block: the mean over rows is the block's sum.
            design = np.asarray(self.design, dtype=float)[: self.coarse]
            weights = np.asarray(self.weights, dtype=float)[: self.coarse]
            return np.asarray(
                np.einsum("jp,jq,j->pq", design, design, weights, optimize=True), dtype=float
            )
        total = np.zeros((self.n_terms, self.n_terms))
        step = projection_tile_rows(self.coarse, self.n_terms)
        for start in range(0, self.n, step):
            rows = slice(start, min(start + step, self.n))
            design = self.design_tile(rows, slice(0, self.coarse))
            weights = self.weights_tile(rows, slice(0, self.coarse))
            total = total + np.einsum("ijp,ijq,ij->pq", design, design, weights, optimize=True)
        return total / max(self.n, 1)

    @property
    def weighted_design(self) -> FloatArray:
        r"""``(n, K, p)`` array of :math:`h(a, V)\,\varphi(a, V)`.

        The only thing the clever covariate needs of a working model, under every link --
        it divides this by the mechanism and nothing else -- so it is what
        :func:`~cleverly.fluctuation.submodel.msm_submodel` is handed.  Passing the
        product rather than this object keeps every submodel builder taking plain arrays,
        which is what lets the registry dispatch on the group name alone.
        """
        return np.asarray(self.design * self.weights[:, :, None], dtype=float)

    @property
    def coarse(self) -> int:
        """The number of leading arms the projection sums over: every arm, or the coarse rule's."""
        return len(self.arms) if self.n_coarse is None else int(self.n_coarse)

    @property
    def coarse_design(self) -> FloatArray:
        """``(n, K_coarse, p)``: the design at the arms the projection sums over.

        A read-only broadcast view when the design is row-constant.
        """
        return self.design_tile(slice(None), slice(0, self.coarse))

    @property
    def coarse_weights(self) -> FloatArray:
        """``(n, K_coarse)``: the projection weights (``h`` times the quadrature mass).

        A read-only broadcast view when the weights are row-constant.
        """
        return self.weights_tile(slice(None), slice(0, self.coarse))

    @property
    def coarse_arms(self) -> tuple[float, ...]:
        """The arm codes the projection sums over."""
        return self.arms[: self.coarse]

    def received(self, treatment: FloatArray) -> tuple[FloatArray, FloatArray]:
        """The design and the projection weight at the treatment each row received.

        Parameters
        ----------
        treatment : ndarray
            The ``(n,)`` treatment codes, read on a discrete treatment.  A continuous dose has
            its own row (:attr:`observed_design`) and not that of a quadrature node.

        Returns
        -------
        tuple of ndarray
            ``(n, p)`` and ``(n,)``, 0 on a row whose arm the model does not read.
        """
        if self.observed_design is not None:
            assert self.observed_weights is not None
            return np.asarray(self.observed_design), np.asarray(self.observed_weights)
        codes = np.asarray(treatment, dtype=float).reshape(-1)
        design = np.zeros((codes.size, len(self.terms)))
        weights = np.zeros(codes.size)
        for column, arm in enumerate(self.coarse_arms):
            rows = np.flatnonzero(codes == arm)
            design[rows] = self.coarse_design[rows, column]
            weights[rows] = self.coarse_weights[rows, column]
        return design, weights

    @property
    def fine_arms(self) -> tuple[float, ...]:
        """The doubled rule's arm codes, empty off a continuous dose."""
        return self.arms[self.coarse :]

    @property
    def fine_design(self) -> FloatArray:
        """``(n, K_fine, p)``: the design at the doubled rule's nodes (a view when row-constant)."""
        return self.design_tile(slice(None), slice(self.coarse, None))

    def fitted(self, beta: FloatArray) -> FloatArray:
        r"""``(n, K)`` working-model means :math:`m(a, V; \beta)`, arm by arm."""
        eta = np.einsum("ijp,p->ij", self.design_tile(slice(None)), np.asarray(beta, dtype=float))
        return np.asarray(link_for(str(self.link)).inverse(eta), dtype=float)

    def observed_clever_design(self) -> FloatArray:
        """``(n, p)`` clever-design numerator :math:`h\\varphi` at the observed dose."""
        if not self.continuous:
            raise DataError("observed_clever_design needs a continuous MSM")
        assert self.observed_design is not None and self.observed_weights is not None
        observed = np.asarray(self.observed_design) * np.asarray(self.observed_weights)[:, None]
        return np.asarray(observed, dtype=float)

    def grid_clever_design(self, rows: IntArray | slice) -> FloatArray:
        """``(m, K, p)`` clever-design numerator :math:`h\\varphi` of ``rows`` at every node."""
        if not self.continuous:
            raise DataError("grid_clever_design needs a continuous MSM")
        clever = self.weights_tile(rows, kind="clever")
        return np.asarray(self.design_tile(rows) * clever[:, :, None], dtype=float)

    def arm_column(self, code: float) -> FloatArray:
        """One arm's ``(n, p)`` design."""
        j = self.arms.index(float(code))
        return np.ascontiguousarray(self.design_tile(slice(None), slice(j, j + 1))[:, 0, :])

    def subset(self, index: Any) -> MSMSet:
        """The same working model on a row subset -- a bootstrap resample, a fold.

        Sliced rather than re-evaluated, exactly as
        :meth:`cleverly.interventions.RegimeSet.subset` is: the design is a function of
        :math:`V` alone, so the two agree, and slicing is what keeps a loaded result --
        which carries the evaluated arrays but not the callables that made them -- usable
        everywhere a freshly fitted one is.

        Note that ``M`` is *not* sliced but recomputed, since it is an empirical mean over
        the rows that remain.
        """
        idx = np.asarray(index)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        by_row = self.weights_by_row
        return replace(
            self,
            design=self.design[idx] if self.design_by_row else self.design,
            weights=self.weights[idx] if by_row else self.weights,
            clever_weights=np.asarray(self.clever_weights)[idx] if by_row else self.clever_weights,
            fine_weights=None
            if self.fine_weights is None
            else (self.fine_weights[idx] if by_row else self.fine_weights),
            n_rows=None if self.n_rows is None else int(idx.size),
            observed_design=(
                None if self.observed_design is None else np.asarray(self.observed_design)[idx]
            ),
            observed_weights=(
                None if self.observed_weights is None else np.asarray(self.observed_weights)[idx]
            ),
        )


def check_density_breaks(msm: MSMSet, edges: FloatArray) -> None:
    """Check that every density edge inside the dose range is a break of the rule.

    The rule is drawn from the declaration and the bin edges the density will read
    (:func:`msm_rule`), first by :meth:`MSMSet.precheck` before any learner, so that :math:`1/g`
    is smooth on each piece. A density whose edges differ would put a kink inside a piece, and
    the rule would no longer converge at its order; this is an internal invariant, not a user
    error.

    Parameters
    ----------
    msm : MSMSet
        A continuous working model evaluated with its rule.
    edges : ndarray
        The fitted density's bin edges.

    Raises
    ------
    RuntimeError
        If an edge inside the range is not a break.
    """
    if not msm.continuous or msm.quadrature_breaks is None:
        return
    breaks = np.asarray(msm.quadrature_breaks, dtype=float)
    lower, upper = breaks[0], breaks[-1]
    inside = np.asarray(edges, dtype=float)
    inside = inside[(inside > lower) & (inside < upper)]
    missing = inside[~np.isin(inside, breaks)]
    if missing.size:
        raise RuntimeError(
            f"the continuous MSM's quadrature does not break at the density edge(s) "
            f"{missing.tolist()}; the rule and the density were built from different bins"
        )


def projection_tiles(
    msm: MSMSet,
    read: Callable[[IntArray], FloatArray],
    weights: FloatArray,
    rows: IntArray,
    arms: slice,
    kind: str = "projection",
) -> Callable[[], Iterator[ProjectionTile]]:
    """The row tiles of a continuous working model's projection on ``rows``.

    Parameters
    ----------
    msm : MSMSet
        The evaluated working model.
    read : callable
        ``read(rows)`` returns the ``(len(rows), K)`` predictions to project at every arm,
        on the outcome's own scale.
    weights : ndarray
        ``(len(rows),)`` observation weights of ``rows``.
    rows : ndarray
        The rows to project on.
    arms : slice
        The arms the projection sums over.
    kind : str
        The weights: ``projection`` (the coarse rule's) or ``fine`` (the doubled rule's).

    Returns
    -------
    callable
        Starts a new pass over the tiles each time it is called
        (:func:`solve_projection_tiles`).
    """
    index = np.asarray(rows, dtype=np.int64)
    w = np.asarray(weights, dtype=float).reshape(-1)
    step = projection_tile_rows(msm.n_arms, msm.n_terms)
    fine = kind == "fine"

    def tiles() -> Iterator[ProjectionTile]:
        for start in range(0, index.size, step):
            chunk = index[start : start + step]
            yield (
                msm.design_tile(chunk, arms),
                msm.weights_tile(chunk, slice(None) if fine else arms, kind=kind),
                np.asarray(read(chunk), dtype=float)[:, arms],
                w[start : start + step],
            )

    return tiles


def quadrature_shift(
    msm: MSMSet,
    predictions: FloatArray | Callable[[IntArray], FloatArray],
    weights: FloatArray,
    rows: Sequence[IntArray],
) -> tuple[FloatArray, FloatArray]:
    """The coarse and doubled rules' projections of one set of targeted predictions.

    Parameters
    ----------
    msm : MSMSet
        A continuous working model with a doubled rule (:attr:`MSMSet.fine_weights`).
    predictions : ndarray or callable
        ``(n, K)`` targeted predictions on the outcome scale at every arm, coarse nodes
        first; or ``read(rows)``, which returns those of ``rows``, so that the projections
        are solved a row tile at a time.
    weights : ndarray
        ``(n,)`` observation weights.
    rows : sequence of ndarray
        The row sets to project on: every row for the marginal coefficients, and each
        stratum's rows.

    Returns
    -------
    coarse : ndarray
        ``(len(rows), p)`` the coarse rule's coefficients on each row set.
    fine : ndarray
        ``(len(rows), p)`` the doubled rule's.

    Raises
    ------
    DataError
        If ``msm`` has no doubled rule.
    """
    if msm.fine_weights is None:
        raise DataError("quadrature_shift needs a continuous working model with a doubled rule")
    coarse_out: list[FloatArray] = []
    fine_out: list[FloatArray] = []
    k = msm.coarse
    if callable(predictions):
        for index in rows:
            w = np.asarray(weights, dtype=float)[index]
            w = w / w.mean()
            mass = float(w.sum())
            for out, arms, kind in (
                (coarse_out, slice(0, k), "projection"),
                (fine_out, slice(k, None), "fine"),
            ):
                tiles = projection_tiles(msm, predictions, w, index, arms, kind)
                out.append(solve_projection_tiles(tiles, mass, msm.n_terms, str(msm.link)).beta)
        return np.vstack(coarse_out), np.vstack(fine_out)
    for index in rows:
        w = np.asarray(weights, dtype=float)[index]
        w = w / w.mean()
        coarse_out.append(
            solve_projection(
                msm.design_tile(index, slice(0, k)),
                msm.weights_tile(index, slice(0, k)),
                predictions[index, :k],
                w,
                str(msm.link),
            ).beta
        )
        fine_out.append(
            solve_projection(
                msm.design_tile(index, slice(k, None)),
                msm.weights_tile(index, kind="fine"),
                predictions[index, k:],
                w,
                str(msm.link),
            ).beta
        )
    return np.vstack(coarse_out), np.vstack(fine_out)


def continuous_msm_memory(
    n: int,
    n_arms: int,
    n_terms: int,
    n_strata: int = 1,
    *,
    design_by_row: bool,
    weights_by_row: bool,
    stratum_rows: int = 0,
    fold_rows: int = 0,
) -> int:
    """Predicted peak bytes a continuous MSM fit adds for its quadrature arms.

    The fit holds two ``(n, K)`` arrays over the ``K`` arms of both rules: the initial node
    predictions, per fold, and their targeted copy, formed once after the solve (X142 9z
    Part B).  A design that varies by row adds its ``(n, K, p)`` array and weights that vary
    by row their projection, clever and fine weights (:func:`msm_layout`); a row-constant
    one is stored as its ``(K, p)`` or ``(K,)`` block.  Everything else (the clever and
    scoring covariates, the density at the nodes, their stratified blocks, the fold-wise
    pieces, the projection's and the influence curve's products) is formed a row tile at a
    time, and a tile is sized so that its working set stays within
    :data:`~cleverly.fluctuation.node_arms.TILE_BYTES`: one tile's worth is added, or the
    whole grid's when it is smaller.  Under strata, each stratum's estimates read the working
    model on its rows (:meth:`MSMSet.subset`), which copies the by-row arrays of one stratum
    at a time, and fold-wise targeting (``targeting_scheme="fold"``) does the same for one
    fold at a time.  The leverage correction of the coefficients
    (:mod:`cleverly.inference._projection_leverage`) decomposes the residual covariance of the
    reported rule's nodes, a third of the ``K`` arms: the matrix, its copy, its vectors and
    twice its size of workspace.  The traced pilot of X142 9z measured these counts
    (``rows/X142/9z-measurements``).

    Parameters
    ----------
    n : int
        Rows.
    n_arms : int
        Quadrature arms of both rules, ``K``.
    n_terms : int
        Working-model terms, ``p``.
    n_strata : int
        Baseline strata, ``S`` (1 without strata): a stratified covariate tile is ``S p``
        wide.
    design_by_row : bool
        Whether the design varies by row.
    weights_by_row : bool
        Whether the weights vary by row.
    stratum_rows : int
        The largest stratum's rows (0 without strata).
    fold_rows : int
        The largest fold's rows under fold-wise targeting (0 otherwise).

    Returns
    -------
    int
        Bytes.
    """
    from .fluctuation.node_arms import TILE_ARRAYS, TILE_BYTES

    cell = 8 * int(n) * int(n_arms)
    by_row = int(n_terms) * bool(design_by_row) + 3 * bool(weights_by_row)
    width = int(n_terms) * max(int(n_strata), 1)
    tile = min(TILE_BYTES, cell * (width + TILE_ARRAYS))
    # A subset's validation (MSMSet.__post_init__) also holds a one-byte finiteness mask of
    # its by-row arrays beside them, so each subset value counts 9 bytes.
    subsets = 9 * (int(stratum_rows) + int(fold_rows)) * int(n_arms) * by_row
    covariance = 5 * 8 * (int(n_arms) // 3) ** 2
    return int(cell * (2 + by_row) + subsets + tile + covariance)


def continuous_msm_term(
    msm: MSM, data: CausalData, density_bins: int | None, *, fold_rows: int = 0
) -> int:
    """One copy of a continuous MSM's quadrature arrays on ``data``, in bytes.

    :func:`continuous_msm_memory` at the arms of both rules of :func:`msm_rule`, in the
    layout :func:`msm_layout` reads from the declaration.  The point-treatment memory guard
    (:mod:`cleverly.estimators._memory`) adds it to the fit's nuisance phase once per copy
    held at once: the fit keeps every cross-fitting draw's working model, predictions and
    targeted copies until it reports, and each bootstrap replicate that runs at once refits
    one draw beside them.  The folds of a draw predict disjoint rows, so running them in
    parallel adds nothing; fold-wise targeting stitches its folds' pending values without a
    copy, and reads the working model on one fold's rows at a time (``fold_rows``).

    Parameters
    ----------
    msm : MSM
        The declared working model, with ``doses``.
    data : CausalData
        The data of the fit.
    density_bins : int or None
        The fit's ``density_bins``.
    fold_rows : int
        The largest fold's rows when the fit targets fold by fold, else 0.

    Returns
    -------
    int
        Bytes.
    """
    rule = msm_rule(msm, data, density_bins)
    arms = int(rule.nodes.size + rule.fine_nodes.size)
    strata, largest = 1, 0
    if data.has_strata:
        assert data.strata is not None
        strata = int(data.n_strata)
        largest = int(np.bincount(np.asarray(data.strata, dtype=np.int64)).max())
    design_by_row, weights_by_row = msm_layout(msm)
    return continuous_msm_memory(
        data.n,
        arms,
        len(msm.terms),
        strata,
        design_by_row=design_by_row,
        weights_by_row=weights_by_row,
        stratum_rows=largest,
        fold_rows=fold_rows,
    )


# ------------------------------------------------------------------- the projection


#: A Newton step shorter than this has stopped buying anything; the line search gives up
#: and the caller is told the projection did not converge rather than being handed the
#: iterate it happened to stop on without comment.
_MIN_STEP = 1e-8

#: The Armijo constant of the line search: a step is taken once the loss falls by at least
#: this fraction of what the local quadratic model promised.
_ARMIJO = 1e-4

#: The relative change in the projection loss that is read as rounding.
_LOSS_ROUNDING = 1e-10

#: The smallest curvature of the loss, relative to the design's own Gram matrix, at which a
#: converged linked projection counts as a finite minimiser.  Below it the slope
#: ``dm/deta`` has collapsed along some direction of the design: the coefficients ran off
#: towards an infimum at infinity until the score fell under the tolerance.
_MIN_CURVATURE = 1e-9


@dataclass(frozen=True)
class ProjectionFit:
    r"""The solved coefficients, and how the solve went.

    Parameters
    ----------
    beta : numpy.ndarray
        ``(p,)`` coefficients of the working model.
    jacobian : numpy.ndarray
        ``(p, p)`` matrix :math:`M = -\partial U/\partial\beta` at ``beta``.  This is what
        the influence curve is premultiplied by the inverse of, and under the identity
        link it is the weighted Gram matrix.
    converged : bool
        Whether the estimating equation was solved.  Reported rather than raised, on the
        terms every other solve here reports: a sensitivity sweep that pushes a fit into
        bad territory must still return a number and say it is bad.
    n_iter : int
        The number of Newton steps taken.
    score : float
        The relative size of the estimating equation at ``beta``.
    """

    beta: FloatArray
    jacobian: FloatArray
    converged: bool = True
    n_iter: int = 0
    score: float = 0.0


def solve_projection(
    design: FloatArray,
    model_weights: FloatArray,
    predictions: FloatArray,
    weights: FloatArray,
    link: str = "identity",
    *,
    max_iter: int = 100,
    tol: float = 1e-12,
) -> ProjectionFit:
    r"""Project ``predictions`` onto the working model: the one solver, for every link.

    :math:`\hat\beta` minimises the link's cumulant loss

    .. math::

        L(\beta) = P_n\Big[\textstyle\sum_a h(a, V)\,
                   \big\{B(\eta) - \bar Q(a, W)\,\eta\big\}\Big],
        \qquad \eta = \beta^\top\varphi(a, V),

    which is least squares under the identity link, the quasi-binomial loss under the
    logit and the quasi-Poisson loss under the log (:class:`Link`).  Its stationary point
    solves

    .. math::

        U(\beta) = P_n\Big[\textstyle\sum_a h(a, V)\,\varphi(a, V)\,
                   \big(\bar Q(a, W) - m(a, V; \beta)\big)\Big] = 0 ,

    and the matrix returned beside it is

    .. math::

        M = -\frac{\partial U}{\partial\beta}
          = P_n\Big[\textstyle\sum_a h\,\tfrac{dm}{d\eta}\,\varphi\varphi^\top\Big].

    :math:`M` is positive definite for a full-rank design and nonnegative weights, so
    :math:`L` is strictly convex: the stationary point is the minimiser, and there is at
    most one.  :math:`M` does not involve :math:`\bar Q`, so no curvature term enters the
    influence curve.  ``tests/unit/test_msm_quasi_likelihood.py`` carries the
    mutation control: on a law where the least-squares objective on the mean scale has a
    non-global stationary point, the returned coefficients minimise :math:`L` and differ
    from that stationary point.

    With the identity link :math:`U` is linear in :math:`\beta` and the fit reports
    zero Newton steps. If the weighted Gram fails the raw rank check, two corrections
    solve for the remaining row scores in unit-length coordinates. Each projection
    uses its own weights, including each quadrature rule. For other links the final
    curvature check scales both matrices together in that case. The fit uses
    Newton's method from zero for those links, with a
    backtracking (Armijo) line search on :math:`L`.  On a convex objective that converges to
    the minimiser when one is finite.  When none is -- a logit projection of predictions
    that sit at 0 or 1 along some direction of the design, say -- the coefficients diverge
    and the score can still fall under ``tol`` as the fitted means approach the boundary.
    So a solve also reports ``converged=False`` when the smallest generalised eigenvalue of
    :math:`M` against the design's Gram matrix is below :data:`_MIN_CURVATURE`: the slope
    :math:`dm/d\eta` has collapsed along some direction.  The caller warns or refuses.
    Under the log link :math:`dm/d\eta = m`, so this check and the relative score are in the
    outcome's units: means of order 1e-9 can flag a sound projection, and means of order 1e6
    or more can stop the solve short.

    Parameters
    ----------
    design : numpy.ndarray
        ``(n, K, p)`` array :math:`\varphi(a, V)`.
    model_weights : numpy.ndarray
        ``(n, K)`` array :math:`h(a, V)`, the *working model's* weights.
    predictions : numpy.ndarray
        ``(n, K)`` counterfactual means to project, on the scale the coefficients are to
        be reported in -- the outcome's own, for the reason
        :func:`~cleverly.inference.influence.msm_coefficients` gives.
    weights : numpy.ndarray
        ``(n,)`` *observation* weights, which tilt the population the projection is taken
        over rather than trading the arms off within it.
    link : str
        The registered link, by name.
    max_iter : int
        The most Newton steps to take.
    tol : float
        The relative score at which the solve stops.

    Returns
    -------
    ProjectionFit
        The coefficients, the matrix :math:`M` at them, and how the solve went.
    """
    phi = np.asarray(design, dtype=float)
    h = np.asarray(model_weights, dtype=float)
    q = np.asarray(predictions, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    return solve_projection_tiles(
        lambda: iter(((phi, h, q, w),)),
        float(w.sum()),
        int(phi.shape[2]),
        link,
        max_iter=max_iter,
        tol=tol,
    )


#: ``(design, model weights, predictions, observation weights)`` of one row tile:
#: ``(m, K, p)``, ``(m, K)``, ``(m, K)`` and ``(m,)``.  The design and the weights may be
#: broadcast views of a row-constant block (:func:`msm_layout`).
ProjectionTile = tuple[FloatArray, FloatArray, FloatArray, FloatArray]


def solve_projection_tiles(
    tiles: Callable[[], Iterator[ProjectionTile]],
    mass: float,
    n_terms: int,
    link: str = "identity",
    *,
    max_iter: int = 100,
    tol: float = 1e-12,
) -> ProjectionFit:
    """:func:`solve_projection` over row tiles, each sum accumulated a tile at a time.

    ``tiles()`` starts a new pass over every row; the solve takes one pass per state it
    evaluates.  With one tile holding every row each sum is the whole-array contraction,
    value for value; with several, the sums are added tile by tile, so their last digits
    can move (X142 9z Part B).

    Parameters
    ----------
    tiles : callable
        Returns an iterator of :data:`ProjectionTile` covering every row once.
    mass : float
        The sum of the observation weights over every row.
    n_terms : int
        ``p``.
    link : str
        The registered link, by name.
    max_iter : int
        The most Newton steps to take.
    tol : float
        The relative score at which the solve stops.

    Returns
    -------
    ProjectionFit
        As :func:`solve_projection` returns it.
    """
    spec = link_for(str(link))
    p = int(n_terms)

    if spec.is_identity:
        # These two einsums are deliberately **not** `optimize=True`, unlike every other
        # one in this module.  Reassociating a contraction changes the summation order and
        # so the last bits of an identity-link fit, whose numbers registered studies pin.
        # The whole projection is around 1% of a fit, so the ceiling on the win is a
        # fraction of that. Recompute any residual corrections from the rows through
        # ``_projection_state``, which also evaluates the final score.
        gram = np.zeros((p, p))
        moment = np.zeros(p)
        for phi, h, q, w in tiles():
            weighted_design = phi * h[:, :, None]
            gram = gram + np.einsum("ijp,ijq,ij,i->pq", phi, phi, h, w)
            moment = moment + np.einsum("ijp,ij,i->p", weighted_design, q, w)
        gram = gram / mass
        moment = moment / mass
        beta = np.asarray(np.linalg.solve(gram, moment), dtype=float)
        _refine_projection(gram, beta, lambda b: _projection_state(tiles, mass, spec, b, p)[0])
        _, _, relative, _ = _projection_state(tiles, mass, spec, beta, p)
        return ProjectionFit(beta, gram, converged=True, n_iter=0, score=relative)

    beta = np.zeros(p)
    u, jacobian, relative, loss = _projection_state(tiles, mass, spec, beta, p)
    n_iter = 0
    while n_iter < max_iter and relative > tol:
        step = _newton_step(jacobian, u)
        # The decrease the local quadratic model promises; nonnegative because M is
        # positive semidefinite.  A step that does not deliver a fraction of it is halved.
        promised = float(u @ step)
        # Near the minimiser the decrease falls below the rounding of the loss, which sums
        # terms far larger than their total (the log link's e^eta against Q eta, say), so a
        # step that leaves the loss within that rounding and shrinks the score is taken too.
        rounding = _LOSS_ROUNDING * max(1.0, abs(loss))
        length = 1.0
        accepted = False
        while True:
            candidate = beta + length * step
            trial = _projection_state(tiles, mass, spec, candidate, p)
            if np.isfinite(trial[3]) and (
                trial[3] <= loss - _ARMIJO * length * promised
                or (trial[3] <= loss + rounding and trial[2] < relative)
            ):
                accepted = True
                break
            if length <= _MIN_STEP:
                break
            length *= 0.5
        if not accepted:
            break  # the line search could not improve on where it stands
        beta = candidate
        u, jacobian, relative, loss = trial
        n_iter += 1
    gram = np.zeros((p, p))
    for phi, h, _, w in tiles():
        gram = gram + np.einsum("ijp,ijq,ij,i->pq", phi, phi, h, w, optimize=True)
    gram = gram / mass
    d = _projection_lengths(gram)
    metric = jacobian
    if d is not None:
        divisor = np.outer(d, d)
        metric = jacobian / divisor
        gram = gram / divisor
    curvature = float(np.min(scipy.linalg.eigh(metric, gram, eigvals_only=True)))
    finite = bool(np.isfinite(curvature) and curvature >= _MIN_CURVATURE)
    return ProjectionFit(
        beta,
        jacobian,
        converged=bool(relative <= tol and finite),
        n_iter=n_iter,
        score=float(relative),
    )


def _projection_state(
    tiles: Callable[[], Iterator[ProjectionTile]],
    mass: float,
    link: Link,
    beta: FloatArray,
    n_terms: int,
) -> tuple[FloatArray, FloatArray, float, float]:
    """``(U, M, relative score, loss)`` at one ``beta``, summed over the row tiles.

    The score is divided by the largest magnitude it could have had at a unit residual --
    the same dimensionless form :func:`cleverly.fluctuation._score.relative_score` puts
    the fluctuation's score in, so that one tolerance means the same thing on problems
    whose designs differ by orders of magnitude.

    ``optimize=True`` on the contractions, because ``np.einsum`` defaults to ``False`` and
    that means numpy's own nested-loop kernel for three or more operands rather than a
    pairwise contraction through BLAS.  The four-operand Jacobian term pays that difference
    once per Newton step *and* once per line-search trial.
    """
    p = int(n_terms)
    loss_sum = 0.0
    u = np.zeros(p)
    jacobian = np.zeros((p, p))
    scale = np.zeros(p)
    for phi, h, q, w in tiles():
        eta = np.einsum("ijp,p->ij", phi, beta)
        with np.errstate(over="ignore", invalid="ignore"):
            m = np.asarray(link.inverse(eta), dtype=float)
            slope = np.asarray(link.slope(m), dtype=float)
            loss_terms = h * (np.asarray(link.cumulant(eta), dtype=float) - q * eta)
        loss_sum = loss_sum + np.einsum("ij,i->", loss_terms, w)
        u = u + np.einsum("ijp,ij,i->p", phi, h * (q - m), w, optimize=True)
        jacobian = jacobian + np.einsum("ijp,ijq,ij,i->pq", phi, phi, h * slope, w, optimize=True)
        scale = scale + np.einsum("ijp,ij,i->p", np.abs(phi), h, w, optimize=True)
    loss = float(loss_sum / mass)
    u = u / mass
    jacobian = jacobian / mass
    scale = scale / mass
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(scale > 0.0, np.abs(u) / scale, 0.0)
    return u, jacobian, float(np.max(relative)) if relative.size else 0.0, loss


def _newton_step(jacobian: FloatArray, u: FloatArray) -> FloatArray:
    """``M^-1 U``, falling back to least squares where ``M`` is singular.

    A singular Jacobian is not the same failure as a collinear design, which
    :meth:`MSMSet._check_rank` has already refused: it means the link's slope has
    collapsed on this iterate -- every fitted value pinned at 0 or 1 under a logit, say --
    so the minimum-norm step is the one that gets out of it, and the line search decides
    whether it helped.
    """
    try:
        return np.asarray(np.linalg.solve(jacobian, u), dtype=float)
    except np.linalg.LinAlgError:
        return np.asarray(np.linalg.lstsq(jacobian, u, rcond=None)[0], dtype=float)


def _arm_design(msm: MSM, label: Any, frame: Callable[[], Any], n: int) -> FloatArray:
    from .learners._keeping import inside_learner

    # A working model's own fits are part of its declaration: they keep nothing.
    with inside_learner():
        returned = msm.design(label, frame())
    values = np.asarray(_as_array(returned), dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.shape != (n, len(msm.terms)):
        raise DataError(
            f"the working model's design returned shape {values.shape} for arm {label!r}; "
            f"expected ({n}, {len(msm.terms)}): one row per unit and one column per term "
            f"{list(msm.terms)}"
        )
    return values


def _arm_weights(msm: MSM, label: Any, frame: Callable[[], Any], n: int) -> FloatArray:
    if msm.weights is None:
        return np.ones(n)
    from .learners._keeping import inside_learner

    with inside_learner():
        returned = msm.weights(label, frame())
    values = np.asarray(_as_array(returned), dtype=float).reshape(-1)
    if values.shape != (n,):
        raise DataError(
            f"the working model's weights returned shape {values.shape} for arm {label!r}; "
            f"expected ({n},): one weight per unit"
        )
    return values


def _check_values(design: FloatArray, weights: FloatArray) -> None:
    """Refuse a non-finite design, or a weight that is not finite and non-negative."""
    if not np.all(np.isfinite(design)):
        raise DataError("the working model's design contains a non-finite value")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise DataError(
            "the working model's weights must be finite and non-negative; h(a, V) is "
            "a weight in a projection, not a signed contrast"
        )


def _check_declaration(msm: MSM, data: CausalData) -> None:
    """The refusals :meth:`MSMSet.evaluate` and :meth:`MSMSet.precheck` both make first."""
    refuse_msm_functions(msm)
    for function in (msm.design, msm.weights):
        if isinstance(function, _DataBoundArmFunction):
            function.check_data(data)
    _check_support(link_for(str(msm.link)), data)
    if data.is_continuous_treatment and not msm.doses:
        raise DataError(
            "a continuous-treatment MSM needs a declared dose range; pass doses= to MSM.linear(...)"
        )


def _check_support(link: Link, data: CausalData) -> None:
    """Refuse a link whose mean function cannot reach the outcome being modelled.

    Checked against the *observed outcome* rather than against the predictions, and that
    is the stronger check rather than a convenient one: the logistic fluctuation keeps
    every targeted prediction inside the outcome's own range, so an outcome in ``[0, 1]``
    guarantees a :math:`\\bar Q^*` a logit model can match and a non-negative one
    guarantees a :math:`\\bar Q^*` a log model can.  The projection would still *run*
    otherwise -- it would just be a fit of a curve that cannot reach its target, reported
    under a name that says it did.
    """
    if link.support is None:
        return
    observed = np.asarray(data.outcome, dtype=float)[np.asarray(data.observed, dtype=bool)]
    if observed.size == 0:  # pragma: no cover - an all-missing outcome fails much earlier
        return
    low, high = float(np.min(observed)), float(np.max(observed))
    if link.support == "nonnegative" and low < 0.0:
        raise DataError(
            f"link={link.name!r} models the counterfactual mean as exp(beta' phi), which "
            f"is positive, and {data.outcome_name} takes the value {low:g}. A log-link "
            "working model needs a non-negative outcome: a risk, a count or a rate. Use "
            "link='identity' for an outcome that can be negative."
        )
    if link.support == "unit" and (low < 0.0 or high > 1.0):
        raise DataError(
            f"link='logit' models the counterfactual mean as a probability, and "
            f"{data.outcome_name} ranges over [{low:g}, {high:g}]. A logit working model "
            "needs an outcome in [0, 1]: a binary outcome or a proportion. Note that "
            "q_bounds rescales the outcome for the *fit* but not for the projection, "
            "which is solved on the outcome's own scale so that its coefficients are "
            "reported in the units they were declared in."
        )


# ------------------------------------------------------------- the working model's fitted means


@dataclass(frozen=True)
class WorkingModelMeans:
    r"""The working model's fitted counterfactual mean at each declared level.

    Parameters
    ----------
    levels : tuple
        The treatment levels, in the user's own labels, in arm order.
    terms : tuple of str
        The working-model terms.
    link : str
        The link the mean passes through: ``"identity"``, ``"log"`` or ``"logit"``.
    estimate : ndarray
        :math:`m(a) = g^{-1}(\varphi(a)^\top\hat\beta)` at each level.
    lower : ndarray or None
        The lower limit of the pointwise interval of :math:`m(a)`, built on the link scale
        from :math:`\varphi(a)^\top\hat\beta \pm z\sqrt{\varphi(a)^\top\hat\Sigma\varphi(a)}`
        and mapped through the inverse link. Under a declared stopping rule the half-width
        adds :math:`\lvert\varphi(a)^\top s\rvert`, with :math:`s` the coefficients' scores.
        ``nan`` at a level that too few rows or clusters decide, and ``None`` when no level has
        an interval.
    upper : ndarray or None
        The upper limit of that interval, missing where ``lower`` is.
    link_std_error : ndarray
        :math:`\sqrt{\varphi(a)^\top\hat\Sigma\varphi(a)}`, the standard error of the linear
        predictor.
    alpha : float
        The interval holds at ``1 - alpha``.
    reference_df : tuple of (float or None)
        Degrees of freedom of the t reference at each level, from the fit's count of clusters
        and from the rows or clusters that decide that level. ``None`` where neither applies.
    inference : tuple of str
        The inference status at each level.
    support : tuple of Support
        The support record at each level.
    predictors : tuple
        Link-scale estimates with each level’s findings.
    """

    levels: tuple[Any, ...]
    terms: tuple[str, ...]
    link: str
    estimate: FloatArray
    lower: FloatArray | None
    upper: FloatArray | None
    link_std_error: FloatArray
    alpha: float
    reference_df: tuple[float | None, ...]
    inference: tuple[str, ...]
    support: tuple[Support, ...]
    predictors: tuple[Any, ...]

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per level: the fitted mean and its pointwise interval.

        Parameters
        ----------
        backend : str or None, default=None
            The dataframe library to return; ``None`` uses the default one.

        Returns
        -------
        dataframe
            The columns ``level``, ``estimate``, ``ci_lower`` and ``ci_upper``; the interval
            columns hold NaN at a level without an interval.
        """
        from .utils.frames import frame_from_dict

        nan = np.full(len(self.levels), np.nan)
        return frame_from_dict(
            {
                "level": list(self.levels),
                "estimate": self.estimate,
                "ci_lower": nan if self.lower is None else self.lower,
                "ci_upper": nan if self.upper is None else self.upper,
            },
            backend=backend,
        )


def working_model_means(result: Any, *, alpha: float | None = None) -> WorkingModelMeans:
    r"""The working model's fitted mean at each level, with a pointwise interval.

    A point-treatment marginal structural model fit reports the coefficients
    :math:`\hat\beta` of the working model :math:`m(a) = g^{-1}(\varphi(a)^\top\beta)`. This
    accessor reads the fitted model back at each declared treatment level, so a plot can set
    the model against the per-level counterfactual means. The interval is built on the link
    scale: the linear predictor :math:`\varphi(a)^\top\hat\beta` has variance
    :math:`\varphi(a)^\top\hat\Sigma\varphi(a)`, with :math:`\hat\Sigma` the covariance of the
    coefficients from their influence curves (summed within clusters on a clustered fit,
    with the t reference of a few-cluster fit), and both limits are mapped through the
    inverse link. A level that few rows or clusters decide reads a t on their number, whatever
    the coefficients read. On an unclustered fit of a continuous outcome, whose coefficients
    read the skew-widened t, the linear predictor reads it too, from its own influence curve
    :math:`\varphi(a)^\top \mathrm{IC}`. Nothing is refitted.

    Parameters
    ----------
    result : TMLEResult
        A point-treatment fit of :class:`~cleverly.MSMProjection` on a treatment with a
        finite set of levels.
    alpha : float or None, default=None
        Two-sided level of the interval; the coefficients' own level when omitted.

    Returns
    -------
    WorkingModelMeans
        The fitted means and their intervals at each level.

    Raises
    ------
    CapabilityError
        When the fit has no working model, the treatment is continuous, the design
        depends on covariates (a model with modifier terms has one curve per modifier value,
        which the fit does not store).

    See Also
    --------
    cleverly.estimators.TMLEResult.coefficients : The coefficients this reads back as means.
    cleverly.plotting.curve : Draws these means beside the per-level means.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly import CausalStudy, MSMProjection, PointTreatment
    >>> from cleverly.msm import MSM, working_model_means
    >>> rng = np.random.default_rng(0)
    >>> a = rng.integers(0, 3, 300).astype(float)
    >>> frame = pd.DataFrame({"A": a, "W": rng.normal(size=300)})
    >>> frame["Y"] = 0.5 * a + 0.3 * frame["W"] + rng.normal(size=300)
    >>> study = CausalStudy(
    ...     frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
    ... )
    >>> fit = study.identify(MSMProjection(MSM.linear())).estimate(
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     cross_fit=False,
    ...     random_state=0,
    ... )
    >>> fitted = working_model_means(fit)
    >>> fitted.levels, fitted.estimate.shape
    ((0.0, 1.0, 2.0), (3,))
    """
    from .targets import parameter_name

    msm = getattr(getattr(result, "nuisance", None), "msm", None)
    if msm is None:
        raise CapabilityError(
            "this fit has no working model, so there is no fitted model mean to read back.",
            reason=RefusalReason.API_REDIRECTION,
            alternative="Declare MSMProjection(model=...) so the fit reports a working model.",
        )
    if msm.continuous:
        raise CapabilityError(
            "this fit projects onto a working model of a continuous treatment, whose fitted "
            "mean is a curve over the dose and not a value at each declared level.",
            reason=RefusalReason.DIFFERENT_ESTIMAND,
            alternative="Read the coefficients with result.coefficients().",
        )
    design = np.asarray(msm.design, dtype=float)
    if design.shape[0] > 1 and not np.all(
        np.ptp(design, axis=0) <= 1e-12 * np.max(np.abs(design), axis=0)
    ):
        raise CapabilityError(
            "the working model's design depends on covariates (it has modifier terms), so it "
            "has one fitted mean per level and per modifier value; the fit does not store the "
            "modifier values to read it at.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative=(
                "Declare a working model in the treatment level alone, or read the "
                "coefficients with result.coefficients()."
            ),
        )
    names = [parameter_name("msm", arm=term) for term in msm.terms]
    link = link_for(str(msm.link))
    level = float(result.estimates[names[0]].alpha) if alpha is None else float(alpha)
    # Each level's linear predictor is a contrast of the coefficients: it has its own deciding
    # rows, and on a fit with several draws the median rule on the link scale (Chernozhukov et
    # al. 2018, equation 3.13).
    predictors = [
        replace(
            result.contrast(
                lambda beta, row=row: float(row @ np.asarray(beta, dtype=float)),
                names,
                gradient=lambda beta, row=row: row,
            ),
            alpha=level,
        )
        for row in design[0]
    ]
    limits = np.array(
        [item.ci if item.supplies_inference else (np.nan, np.nan) for item in predictors]
    )
    shown = any(item.supplies_inference for item in predictors)
    return WorkingModelMeans(
        levels=tuple(result.data.arm_label(code) for code in msm.arms),
        terms=tuple(msm.terms),
        link=str(msm.link),
        estimate=np.asarray(link.inverse(np.array([item.psi for item in predictors])), dtype=float),
        lower=np.asarray(link.inverse(limits[:, 0]), dtype=float) if shown else None,
        upper=np.asarray(link.inverse(limits[:, 1]), dtype=float) if shown else None,
        link_std_error=np.array([item.plugin_std_error for item in predictors]),
        alpha=level,
        reference_df=tuple(item.stamped_df for item in predictors),
        inference=tuple(str(item.inference) for item in predictors),
        support=tuple(item.support for item in predictors),
        predictors=tuple(predictors),
    )
