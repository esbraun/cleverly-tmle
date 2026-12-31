r"""Data-tuned caps of a point-treatment modified treatment policy (X40 part (e)).

A :class:`~cleverly.interventions.Shift` or :class:`~cleverly.interventions.Scale` whose cap
is a tuner (:mod:`cleverly.interventions.tuning`) has no map until a fit reads the treatment
law.  :func:`resolve_point_policies` fits each tuner before any learner and returns the
policies :class:`~cleverly.interventions.PolicySet` evaluates, with the construction of the
longitudinal fits (``tests/unit/test_point_tuned_caps.py`` and the technical reference, "Modified
treatment policies"):

.. list-table::
   :header-rows: 1

   * - ``target``
     - the map the fit evaluates
     - the curve
   * - ``"population"``
     - the map at :math:`\theta_n`, the tuner fitted on every row.  On the classifier route
       with ``n_folds > 1``, fold ``k``'s classifier stacks the map at :math:`\theta^{(-k)}`,
       the tuner fitted on its training rows; the density route reads its fold density
       under the map at :math:`\theta_n`.
     - the curve at :math:`\theta_n` plus :math:`\partial\Phi_n' \mathrm{IF}` (the chain rule)
   * - ``"fold_average"``
     - one component per outer fold ``k``, the map at :math:`\theta^{(-k)}`, read on fold
       ``k``'s held-out rows only, with its own fluctuation coefficient
     - :math:`n w_i (D_i - \hat\psi_k) / (V W_k)` on fold ``k``'s rows (Hubbard,
       Kherad-Pajouh and van der Laan 2016, Theorem 1)

A point treatment has one node, so every row is at risk and :math:`W_{1:0} = 1` in the
derivative :math:`\partial\Phi/\partial\theta = E[g(e \mid W) |e'| \{\bar Q(c, W) - \bar Q(e,
W)\} \partial c/\partial\theta]`.  The kernel estimate reads the cross-fitted initial outcome
regression at the boundary :math:`c(W)` and at the last moved dose :math:`e(W)`.  Only its
consistency enters the curve, and the targeted update moves the regression by
:math:`O_P(n^{-1/2})`.

At a vector treatment a :class:`~cleverly.interventions.JointPolicy` may tune the cap of a
dose component, as at a mixed node of ``LTMLE``.  The tuner reads what the component's map
reads, and each branch that applies the map adds its own term, weighted by the branch
probability and read at the vector the branch assigns with the component set
(``tests/unit/test_point_tuned_components.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._planned_fits import sample_weight_attempts
from .._typing import BoolArray, FloatArray
from ..exceptions import CapabilityError, DataError, RefusalReason
from ..interventions.base import _covariate_frame
from ..interventions.fitted import FITTED_ONE_FOLD, FittedPolicy, fit_policy
from ..interventions.policy import (
    ForbiddenRead,
    JointComponent,
    JointPolicy,
    component_source,
    declares_fitted,
    describe_policy,
    joint_assignments,
    lazy_frame,
    resolve_tuned_policy,
    tuned_cap_parts,
    tuned_maps,
    with_resolved_component,
)
from ..interventions.tuning import (
    FOLD_AVERAGE_ONE_FOLD,
    DoseQuantile,
    FittedTuner,
    StratumTuners,
    SupportBoundary,
    TuningRecord,
    atom_cap_derivative,
    atom_moves,
    cap_derivative,
    fit_tuner,
    refuse_outcome_tuners,
    tuner_fit_inputs,
    tuner_influence,
    tuning_record,
    warn_tuning_edges,
)
from ..learners._keeping import held_out, in_sample, kept_as, not_kept
from ..targets.base import _check_parameter_names

if TYPE_CHECKING:
    from ..data import CausalData
    from ..interventions import PolicySet
    from ..learners.crossfit import Folds

__all__ = [
    "FOLD_AVERAGE_SUFFIX",
    "PointTunedPolicies",
    "PointTuning",
    "declares_data_dependent",
    "declares_tuned",
    "in_sample_policies",
    "plan_fitted_policies",
    "refuse_tuned_compositions",
    "resolve_point_policies",
]

#: What a fold-average policy appends to its name in every reported parameter.
FOLD_AVERAGE_SUFFIX = ", fold average"


def declares_tuned(policies: Sequence[object]) -> bool:
    """Whether any declared policy has a data-tuned cap.

    Parameters
    ----------
    policies : sequence of object
        The declared policies.

    Returns
    -------
    bool
        ``True`` when some policy is a tuned :class:`~cleverly.interventions.Shift` or
        :class:`~cleverly.interventions.Scale`, or a
        :class:`~cleverly.interventions.JointPolicy` with a tuned component.
    """
    return any(tuned_maps(policy) for policy in policies)


def declares_data_dependent(policies: Sequence[object]) -> bool:
    """Whether any declared policy depends on the sample: a tuned cap or a fitted policy.

    Parameters
    ----------
    policies : sequence of object
        The declared policies.

    Returns
    -------
    bool
        ``True`` when :func:`declares_tuned` holds or some policy is a
        :class:`~cleverly.interventions.FittedPolicy` (X75 part (e)).
    """
    return declares_tuned(policies) or declares_fitted(policies)


def _composition(
    what: str,
    why: str,
    *,
    code: RefusalReason,
    alternative: str,
    roadmap: str | None = None,
    subject: str = "a point-treatment policy with a data-tuned cap",
) -> CapabilityError:
    condition = f"{subject} is not combined with {what}."
    return CapabilityError(
        f"{condition} {why}".strip(), reason=code, alternative=alternative, roadmap=roadmap
    )


def refuse_tuned_compositions(estimator: Any, data: CausalData) -> None:
    """Refuse every composition the point tuned-cap construction does not cover.

    Parameters
    ----------
    estimator : TMLE
        The point-treatment estimator.
    data : CausalData
        The validated data.

    Raises
    ------
    CapabilityError
        R-e3 for a tuner that reads the outcome.  For ``cv_evaluation=True``,
        ``targeting_scheme="fold"``, a tuned cap at a treatment that is not one continuous
        dose or a vector with the tuned component continuous, two targets in one joint
        policy, and, on the fold-average target, the bootstrap and repeated splits.  Baseline
        strata, a missing outcome and an intermediate compose (X75 parts (b) to (d)).  A
        :class:`~cleverly.interventions.FittedPolicy` meets every refusal of the fold-average
        target (R75-5), with "a fitted policy" in the text.
    """
    has_tuned = declares_tuned(estimator.policies)
    subject = (
        "a point-treatment policy with a data-tuned cap"
        if has_tuned
        else "a point-treatment fitted policy"
    )

    refuse_outcome_tuners(
        [
            (str(tuned.name), cast(DoseQuantile | SupportBoundary, tuned.cap))
            for policy in estimator.policies
            for _, tuned, _ in tuned_maps(policy)
        ],
        (str(data.outcome_name),),
    )
    for policy in estimator.policies:
        _policy_target(policy)
    if estimator.cv_evaluation:
        raise _composition(
            "cv_evaluation=True",
            "The fold-evaluated estimate averages fold estimates of one map, and a "
            + ("tuned map" if has_tuned else "fitted policy")
            + " differs by fold.",
            subject=subject,
            code=RefusalReason.API_REDIRECTION,
            alternative=(
                "Use cv_evaluation=False; target='fold_average' already targets each fold's "
                "map on that fold's held-out rows."
            ),
        )
    if estimator.targeting_scheme == "fold":
        raise _composition(
            "targeting_scheme='fold'",
            "",
            subject=subject,
            code=RefusalReason.API_REDIRECTION,
            alternative=(
                "Use the pooled scheme; target='fold_average' fits one fluctuation per fold."
            ),
        )
    if not has_tuned:
        pass
    elif data.treatment_kind == "vector":
        _refuse_vector_tunings(estimator.policies, data)
    elif not data.is_continuous_treatment or data.is_vector_treatment:
        raise _composition(
            "a treatment that is not one continuous dose",
            "A tuned cap reads a quantile of the dose law, which has a density only at a "
            "continuous dose.",
            code=RefusalReason.INVALID_DECLARATION,
            alternative="Declare a numeric cap.",
        )
    fold_average = any(_policy_target(policy) == "fold_average" for policy in estimator.policies)
    if fold_average and estimator.n_bootstrap:
        raise _composition(
            "the bootstrap on the fold-average target",
            "The fold-average parameter depends on the split, so a resample redefines it.",
            subject=subject,
            code=RefusalReason.INFERENCE_GAP,
            alternative=(
                "Set n_bootstrap=0, or declare target='population' with a finite-dimensional tuner."
                if has_tuned
                else "Set n_bootstrap=0: a fitted policy has the fold-average target only."
            ),
        )
    if fold_average and estimator.repeats > 1:
        raise _composition(
            "repeated splits on the fold-average target",
            "Each split defines its own fold-average parameter, so a median over splits "
            "estimates none of them.",
            subject=subject,
            code=RefusalReason.DIFFERENT_ESTIMAND,
            alternative="Set repeats=1.",
        )


def _refuse_vector_tunings(policies: Sequence[object], data: CausalData) -> None:
    """Refuse a tuned cap at a vector that is not on a continuous component."""
    components = _components(data)
    names = [component.name for component in components]
    for policy in policies:
        for component, _, _ in tuned_maps(policy):
            if component is None:
                raise _composition(
                    "a treatment that is not one continuous dose",
                    "A tuned cap reads a quantile of the dose law.",
                    code=RefusalReason.API_REDIRECTION,
                    alternative=(
                        "At a vector treatment it applies to a continuous component of a "
                        "JointPolicy."
                    ),
                )
            if component not in names or not components[names.index(component)].continuous:
                raise CapabilityError(
                    f"policy {getattr(policy, 'name', policy)!r} tunes the cap of "
                    f"{component!r}, but the continuous components of the treatment are "
                    f"{[c.name for c in components if c.continuous]}. A tuned cap reads a "
                    "quantile of a dose's law, so it applies to a continuous component",
                    reason=RefusalReason.INVALID_DECLARATION,
                )


def _policy_target(policy: object) -> str | None:
    """The target of a policy's tuned maps, ``None`` without one.

    A :class:`~cleverly.interventions.FittedPolicy` has the fold-average target.
    """
    if isinstance(policy, FittedPolicy):
        return "fold_average"
    targets = {str(tuned.target) for _, tuned, _ in tuned_maps(policy)}
    if len(targets) > 1:
        raise CapabilityError(
            f"policy {getattr(policy, 'name', policy)!r} declares the targets "
            f"{sorted(targets)} on its tuned maps. One policy is one parameter, so its tuned "
            "maps declare one target",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    return next(iter(targets)) if targets else None


@dataclass(frozen=True)
class PointTuning:
    """One population-target tuned policy: its tuner fitted on every row, and its curve parts.

    Parameters
    ----------
    index : int
        The policy's position among the declared policies.
    policy : Shift or Scale
        The declared tuned map.
    fitted : FittedTuner
        The tuner fitted on every row: :math:`\\theta_n`.
    influence : ndarray
        ``(n, p)`` the tuner's influence function.
    boundary : ndarray
        ``(n,)`` :math:`c(W)` at :math:`\\theta_n`.
    edge : ndarray
        ``(n,)`` :math:`e(W)`, the last dose the cap lets move.
    gradient : ndarray
        ``(n, p)`` :math:`\\partial c / \\partial\\theta`.
    slope : float
        :math:`|e'|`.
    key : str
        The stem of the probe keys.
    column : int or None
        At a vector treatment, the column of the tuned component; ``None`` at a dose.
    slots : tuple of tuple
        ``(probability, assigned)`` of each branch of the policy that applies the map, with
        ``assigned`` the ``(n, d)`` vector the branch assigns at :math:`\theta_n`, or
        ``None`` at a dose.  The curve carries one derivative term per slot, weighted by the
        branch probability.
    atoms : tuple of float
        The declared atoms of the tuned dose, which leave the continuous kernel.
    moves : tuple of tuple of float
        ``(a_k, b_k)``: each atom the map moves onto the declared atom :math:`b_k`
        (:func:`~cleverly.interventions.tuning.atom_moves`), with its own derivative term.
    at_risk : ndarray or None
        ``(n,)`` the rows of the baseline stratum whose tuner this is, which its kernel
        average reads; ``None`` reads every row.
    """

    index: int
    policy: Any
    fitted: FittedTuner
    influence: FloatArray
    boundary: FloatArray
    edge: FloatArray
    gradient: FloatArray
    slope: float
    key: str
    column: int | None = None
    slots: tuple[tuple[float, FloatArray | None], ...] = ((1.0, None),)
    atoms: tuple[float, ...] = ()
    moves: tuple[tuple[float, float], ...] = ()
    at_risk: BoolArray | None = None

    def atom_keys(self, slot: int, move: int) -> tuple[str, str]:
        """The probe keys of a slot's moved atom: at its image and at the atom.

        Parameters
        ----------
        slot : int
            The position in :attr:`slots`.
        move : int
            The position in :attr:`moves`.

        Returns
        -------
        tuple of str
            The keys of the image :math:`b_k` and of the atom :math:`a_k`.
        """
        stem = self.key if self.column is None else f"{self.key}:{slot}"
        return f"{stem}:atom{move}:image", f"{stem}:atom{move}:atom"

    def _at_value(self, slot: int, value: float) -> FloatArray:
        n = self.boundary.shape[0]
        _, assigned = self.slots[slot]
        if assigned is None:
            return np.full(n, float(value))
        vector = np.array(assigned, dtype=float, copy=True)
        assert self.column is not None
        vector[:, self.column] = float(value)
        return vector

    def keys(self, slot: int = 0) -> tuple[str, str]:
        """The probe keys of a slot's boundary and last moved dose.

        Parameters
        ----------
        slot : int
            The position in :attr:`slots`.

        Returns
        -------
        tuple of str
            The keys of the boundary and of the last moved dose.
        """
        stem = self.key if self.column is None else f"{self.key}:{slot}"
        return f"{stem}:boundary", f"{stem}:edge"

    def probe_values(self, slot: int) -> tuple[FloatArray, FloatArray]:
        """The treatment a slot's probes set: the boundary and the last moved dose.

        At a vector treatment it is the vector the branch assigns, with the tuned component
        set.

        Parameters
        ----------
        slot : int
            The position in :attr:`slots`.

        Returns
        -------
        tuple of ndarray
            ``(n,)`` doses, or ``(n, d)`` vectors.
        """
        _, assigned = self.slots[slot]
        if assigned is None:
            return self.boundary, self.edge
        out = []
        for value in (self.boundary, self.edge):
            vector = np.array(assigned, dtype=float, copy=True)
            assert self.column is not None
            vector[:, self.column] = value
            out.append(vector)
        return out[0], out[1]


@dataclass(frozen=True)
class PointTunedPolicies:
    """The declared policies of a point fit, with every tuned cap resolved.

    Parameters
    ----------
    declared : tuple of object
        The declared policies.
    expanded : tuple of object
        The policies :class:`~cleverly.interventions.PolicySet` evaluates: a declared
        policy as given, a population-target policy at :math:`\\theta_n`, and one policy per
        outer fold for a fold-average target.
    groups : tuple of tuple of int
        Per declared policy, its positions in ``expanded``.
    labels : tuple of str
        Per declared policy, its reported name.
    rows : ndarray
        ``(n, len(expanded))`` the rows each expanded policy reads.
    by_fold : tuple of tuple of object or None
        Per outer fold, the expanded policies that fold's classifier stacks, or ``None``
        when no population-target policy is cross-fitted.
    tunings : tuple of PointTuning
        The tuned maps of the population-target policies.
    records : tuple of TuningRecord
        The diagnostic record of every tuned map: the map at :math:`\\theta_n` of a
        population target, and each fold's map of a fold-average target.
    """

    declared: tuple[object, ...]
    expanded: tuple[object, ...]
    groups: tuple[tuple[int, ...], ...]
    labels: tuple[str, ...]
    rows: BoolArray
    by_fold: tuple[tuple[object, ...], ...] | None
    tunings: tuple[PointTuning, ...]
    records: tuple[TuningRecord, ...] = ()

    @property
    def probe_doses(self) -> dict[str, FloatArray]:
        """The doses the outcome regression is predicted at for the derivative terms."""
        out: dict[str, FloatArray] = {}
        for tuning in self.tunings:
            for slot in range(len(tuning.slots)):
                high, low = tuning.keys(slot)
                out[high], out[low] = tuning.probe_values(slot)
                for move, (atom, image) in enumerate(tuning.moves):
                    at_image, at_atom = tuning.atom_keys(slot, move)
                    out[at_image] = tuning._at_value(slot, image)
                    out[at_atom] = tuning._at_value(slot, atom)
        return out

    def finish(
        self,
        evaluated: PolicySet,
        probes: Mapping[str, FloatArray],
        data: CausalData,
        reference: str | None,
    ) -> PolicySet:
        """The policy set of the declared policies, from the evaluated expanded one.

        Parameters
        ----------
        evaluated : PolicySet
            The expanded policies, evaluated on the data and the fitted mechanism.
        probes : mapping of str to ndarray
            The outcome regression at :attr:`probe_doses`, on the scaled outcome scale.
        data : CausalData
            The validated data.
        reference : str or None
            The declared name of the reference policy, or ``None`` for the first.

        Returns
        -------
        PolicySet
            One policy per declared policy, with the fold restriction and the chain-rule
            terms.
        """
        weights = evaluated.weights
        owner = np.argmax(weights > 0.0, axis=0)
        rows = self.rows[:, owner]
        mixing = np.vstack([weights[list(group)].mean(axis=0) for group in self.groups])
        ratio = np.asarray(evaluated.ratio, dtype=float) * rows
        ratio_at = np.asarray(evaluated.ratio_at, dtype=float) * rows[:, None, :]
        terms = np.zeros((data.n, len(self.declared)))
        w = np.asarray(data.weights, dtype=float)
        everyone = np.ones(data.n, dtype=bool)
        for tuning in self.tunings:
            cell = everyone if tuning.at_risk is None else tuning.at_risk
            dose = (
                np.asarray(data.treatment, dtype=float).reshape(-1)
                if tuning.column is None
                else np.asarray(data.treatment_components, dtype=float)[:, tuning.column]
            )
            # A policy's value is linear in its slots' terms: each branch that applies the
            # map adds its own Leibniz term, weighted by the branch probability.
            derivative = np.zeros(tuning.gradient.shape[1])
            for slot, (probability, _) in enumerate(tuning.slots):
                high, low = tuning.keys(slot)
                derivative = derivative + probability * cap_derivative(
                    weights=w,
                    prefix=np.ones(data.n),
                    dose=dose,
                    edge=tuning.edge,
                    high=np.asarray(probes[high], dtype=float),
                    low=np.asarray(probes[low], dtype=float),
                    gradient=tuning.gradient,
                    slope=tuning.slope,
                    at_risk=cell,
                    rule=tuning.fitted.tuner.bandwidth,
                    atoms=tuning.atoms,
                )
                for move, (atom, image) in enumerate(tuning.moves):
                    at_image, at_atom = tuning.atom_keys(slot, move)
                    derivative = derivative + probability * atom_cap_derivative(
                        weights=w,
                        prefix=np.ones(data.n),
                        dose=dose,
                        boundary=tuning.boundary,
                        atom=atom,
                        image=image,
                        moved=np.asarray(probes[at_image], dtype=float),
                        held=np.asarray(probes[at_atom], dtype=float),
                        gradient=tuning.gradient,
                        at_risk=cell,
                        rule=tuning.fitted.tuner.bandwidth,
                    )
            terms[:, tuning.index] += w * (tuning.influence @ derivative)
        names = tuple(str(getattr(policy, "name", "")) for policy in self.declared)
        code = 0.0
        if reference is not None:
            if reference not in names:
                raise DataError(f"reference={reference!r} is not one of the policies {list(names)}")
            code = float(names.index(reference))
        identity = mixing.shape[0] == mixing.shape[1] and np.array_equal(
            mixing, np.eye(mixing.shape[0])
        )
        return replace(
            evaluated,
            names=self.labels,
            descriptions=tuple(describe_policy(policy) for policy in self.declared),
            ratio=ratio,
            ratio_at=ratio_at,
            reference=code,
            mixing=None if identity else mixing,
            component_rows=None if bool(rows.all()) else np.asarray(rows, dtype=bool),
            curve_terms=terms if self.tunings else None,
            tuning=self.records,
            fold_policies=self.fold_policies,
        )

    @property
    def fold_policies(self) -> tuple[Any, ...]:
        """Per declared policy, the maps it resolved to (:attr:`PolicySet.fold_policies`)."""
        out: list[Any] = []
        for policy, group in zip(self.declared, self.groups, strict=True):
            if _policy_target(policy) == "fold_average":
                out.append(tuple(self.expanded[position] for position in group))
            elif tuned_maps(policy):
                out.append(self.expanded[group[0]])
            else:
                out.append(None)
        return tuple(out)


def _frame(data: CausalData) -> Any:
    return lazy_frame(lambda: _covariate_frame(data))


def _atoms(data: CausalData, source: _Source) -> tuple[float, ...]:
    """The declared atoms of the dose a tuned map moves: the treatment's, or its component's."""
    if source.column is None:
        return tuple(float(atom) for atom in data.dose_atoms)
    name = data.component_names[source.column]
    return tuple(float(atom) for atom in data.component_atoms.get(name, ()))


def _named(policy: object, name: str) -> object:
    return replace(cast(Any, policy), name=name)


def _components(data: CausalData) -> tuple[JointComponent, ...]:
    return tuple(
        JointComponent(name, levels)
        for name, levels in zip(data.component_names, data.component_levels, strict=True)
    )


def _frame_with(data: CausalData) -> Any:
    def frame_with(extra: Mapping[str, Any]) -> Any:
        payload = {name: data.covariates[:, j] for j, name in enumerate(data.covariate_names)}
        payload.update(extra)
        return data.frame_like(payload)

    return frame_with


@dataclass(frozen=True)
class _Source:
    """What a tuned map reads: the natural dose, the frame of its map, and its column."""

    dose: FloatArray
    frame: Any
    column: int | None


def _source(policy: object, component: str | None, data: CausalData) -> _Source:
    """The natural values of a tuned dose, and the frame its tuner reads.

    At a dose the tuner reads the covariates.  At a vector treatment it reads what the
    component's map reads: the natural categorical components and the doses before it in
    the policy's order (:func:`~cleverly.interventions.policy.component_source`).
    """
    if component is None:
        return _Source(np.asarray(data.treatment, dtype=float).reshape(-1), _frame(data), None)
    assert isinstance(policy, JointPolicy)
    components = _components(data)
    names = [item.name for item in components]
    natural = np.asarray(data.treatment_components, dtype=float)
    where = f"treatment {data.treatment_name!r}"
    frame = component_source(policy, component, components, natural, _frame_with(data), where)
    column = names.index(component)
    return _Source(natural[:, column], frame, column)


def unpreviewed_point_checks(*, fitted: bool = False, tuned: bool = True) -> tuple[str, ...]:
    """The checks a point preview of a learner-backed tuned cap or a fitted policy leaves
    to the fit.

    :meth:`cleverly.estimators.TMLE._planned_fits` lists them in
    :attr:`~cleverly.PlannedFits.unpreviewed`.  The fit runs each one after the tuner's
    first fit and before the first nuisance learner: the tuner fits (:func:`_fitted` and
    :func:`~cleverly.interventions.tuning.fit_tuner`, whose weight refusal needs a fit), and
    every refusal of the policies built from the tuned values, which the preview does not
    build.  The list is the one the profiler witness of
    ``tests/unit/test_planned_fits_parity.py`` finds.  A
    :class:`~cleverly.interventions.FittedPolicy` adds the per-fold call of its ``fit``
    (:func:`~cleverly.interventions.fitted.fit_policy`, with R75-6), which the preview never
    makes.  The declaration and support checks of each returned policy are the ones the
    preview runs on the fixed policies declared beside it.

    Parameters
    ----------
    fitted : bool
        Whether a fitted policy is declared.
    tuned : bool
        Whether a learner-backed tuned cap is declared.

    Returns
    -------
    tuple of str
        The qualified names.
    """
    from .._declarations import FunctionDeclaration
    from .._planned_fits import qualified_names
    from ..interventions.policy import (
        ModifiedPolicy,
        Piece,
        _check_monotone,
        _check_partition,
        _check_pieces,
        _per_row,
        _refuse_undeclared_atoms,
        check_continuous_policy,
    )

    if not tuned:
        return qualified_names(fit_policy)
    extra = (fit_policy,) if fitted else ()
    return qualified_names(
        *extra,
        _fitted,
        fit_tuner,
        Piece.__post_init__,
        ModifiedPolicy.__post_init__,
        _check_pieces,
        FunctionDeclaration.check,
        check_continuous_policy,
        _refuse_undeclared_atoms,
        _check_partition,
        _check_monotone,
        _per_row,
    )


def _kept(
    fit: Callable[[], FittedTuner],
    name: str,
    component: str | None,
    cell: str | None,
    fold: int | None,
    folds: Folds,
) -> FittedTuner:
    """Run a tuner fit under its kept-learner key: on every row, or without ``fold``."""
    with kept_as(regimen=name, component=component, stratum=cell):
        if fold is None:
            with in_sample():
                return fit()
        with held_out(fold, folds):
            return fit()


def _fitted(
    policy: object,
    source: _Source,
    tuner: DoseQuantile | SupportBoundary,
    data: CausalData,
    rows: BoolArray | None = None,
) -> FittedTuner:
    """Fit a tuner on ``rows`` (every row by default), and refuse one that reads what its
    map may not read."""
    try:
        fitted = fit_tuner(
            tuner,
            source.dose,
            source.frame,
            np.ones(data.n, dtype=bool) if rows is None else rows,
            data.weights,
        )
        check = getattr(source.frame, "check", None)
        if check is not None:
            check()
    except ForbiddenRead as error:
        raise DataError(
            f"the tuned cap of policy {getattr(policy, 'name', policy)!r} reads {error}, "
            "which the tuned component's map may not read. The tuner reads what the map "
            "reads: the natural categorical components and the doses before the component in "
            "the policy's order. Declare an order that puts the read dose first, or drop the "
            "feature"
        ) from error
    return fitted


#: The label suffix of a policy whose tuned cap is fitted within each baseline stratum: its
#: marginal row is the mixture of the stratum-cap parameters (X75 plan 2.2), not the
#: unstratified fit's parameter.
STRATUM_SUFFIX = ", stratum caps"


def _cells(data: CausalData) -> tuple[tuple[str | None, BoolArray], ...]:
    """The rows each tuner reads: every row, or each baseline stratum's rows."""
    if not data.has_strata:
        return ((None, np.ones(data.n, dtype=bool)),)
    codes = np.asarray(data.strata)
    return tuple((data.stratum_label(code), codes == code) for code in range(data.n_strata))


def _joined(fits: Sequence[FittedTuner], data: CausalData) -> FittedTuner | StratumTuners:
    """One cell's tuner as it is, or the stratum tuners as one map."""
    if not data.has_strata:
        (fit,) = fits
        return fit
    # A stratum column dropped as a duplicate is read through the column it copies.
    columns = data.columns_carrying(data.strata_names)
    position = [data.covariate_names.index(name) for name in columns]
    codes = np.asarray(data.strata)
    keys = tuple(
        tuple(float(v) for v in data.covariates[int(np.flatnonzero(codes == code)[0]), position])
        for code in range(data.n_strata)
    )
    return StratumTuners(fits[0].tuner, tuple(fits), columns, keys)


def _at(policy: object, maps: Sequence[Any], fits: Sequence[FittedTuner | StratumTuners]) -> object:
    """The policy with every tuned map resolved at its fitted tuner."""
    out = policy
    for (component, tuned, _), fitted in zip(maps, fits, strict=True):
        out = with_resolved_component(out, component, tuned, resolve_tuned_policy(tuned, fitted))
    return out


def in_sample_policies(policies: Sequence[object], data: CausalData) -> tuple[object, ...]:
    """Every tuned cap resolved at the tuner fitted on every row, for the pre-fit checks.

    Parameters
    ----------
    policies : sequence of object
        The declared policies.
    data : CausalData
        The validated data, with one continuous dose or a vector treatment.

    Returns
    -------
    tuple of object
        The policies, each tuned one at :math:`\\theta_n`.
    """
    out: list[object] = []
    cells = _cells(data)
    for policy in policies:
        maps = tuned_maps(policy)
        # A preflight check: the fit's own tuners are fitted again in each draw.
        with not_kept("tuned cap preflight"):
            fits = [
                _joined(
                    [
                        _fitted(
                            policy,
                            _source(policy, component, data),
                            cast(DoseQuantile | SupportBoundary, tuned.cap),
                            data,
                            rows,
                        )
                        for _, rows in cells
                    ],
                    data,
                )
                for component, tuned, _ in maps
            ]
        out.append(_at(policy, maps, fits))
    return tuple(out)


def _assigned(policy: object, data: CausalData) -> tuple[FloatArray, ...]:
    """The ``(n, d)`` vector each branch of a joint policy assigns."""
    assert isinstance(policy, JointPolicy)
    evaluated = joint_assignments(
        policy,
        _components(data),
        np.asarray(data.treatment_components, dtype=float),
        _frame_with(data),
        np.ones(data.n, dtype=bool),
        where=f"treatment {data.treatment_name!r}",
        supports=data.component_supports,
        atoms=data.component_atoms,
    )
    return tuple(np.asarray(values, dtype=float) for _, values in evaluated)


def _policy_label(policy: object, stratified: bool) -> str:
    """The reported name after fitting caps within strata and averaging folds."""
    label = str(getattr(policy, "name", ""))
    if stratified and not isinstance(policy, FittedPolicy) and tuned_maps(policy):
        label += STRATUM_SUFFIX
    if _policy_target(policy) == "fold_average":
        label += FOLD_AVERAGE_SUFFIX
    return label


def _check_policy_names(declared: Sequence[object], data: CausalData, count: int) -> None:
    """Check reported policies separately from the components evaluated on each fold."""
    _check_parameter_names(
        (_policy_label(policy, data.has_strata), f"policy {i} ({getattr(policy, 'name', '')!r})")
        for i, policy in enumerate(declared, 1)
    )

    def components() -> Iterator[tuple[str, str]]:
        for policy in declared:
            name = str(getattr(policy, "name", ""))
            if _policy_target(policy) == "fold_average":
                for k in range(1, count + 1):
                    yield f"{name} [fold {k}]", f"policy {name!r} fold {k}"
            else:
                yield name, f"policy {name!r}"

    _check_parameter_names(components())


def check_point_tunings(policies: Sequence[object], data: CausalData, folds: Folds) -> None:
    """Refuse, before any tuner is fitted, a tuner that reads the outcome and R-e4.

    :func:`resolve_point_policies` and the planned-fit preview call it.

    Parameters
    ----------
    policies : sequence of object
        The declared policies, at least one tuned.
    data : CausalData
        The validated data.
    folds : Folds
        The outer split of the nuisance fits.

    Raises
    ------
    CapabilityError
        R-e3 for a tuner that reads the outcome, and R-e4 for the fold-average target on
        one fold.
    DataError
        A validation fold, or its part in a baseline stratum, has zero total weight after
        scaling to the sample size.
    """
    declared = tuple(policies)
    refuse_outcome_tuners(
        [
            (tuned.name, cast(DoseQuantile | SupportBoundary, tuned.cap))
            for policy in declared
            for _, tuned, _ in tuned_maps(policy)
        ],
        (str(data.outcome_name),),
    )
    targets = {_policy_target(policy) for policy in declared}
    _check_policy_names(declared, data, folds.n_folds)
    if "fold_average" not in targets:
        return
    if folds.is_single:
        one_fold = FOLD_AVERAGE_ONE_FOLD if declares_tuned(declared) else FITTED_ONE_FOLD
        raise CapabilityError(one_fold, reason=RefusalReason.INVALID_DECLARATION)
    folds._check_validation_mass(data.weights)
    if data.has_strata:
        # Each stratum reports the average of its own fold means.
        for stratum, rows in _cells(data):
            folds._check_validation_mass(data.weights, rows, str(stratum))


def expanded_branches(policies: Sequence[object], folds: Folds) -> int:
    """The policy branches of :attr:`PointTunedPolicies.expanded`, without fitting a tuner.

    A fold-average policy expands into one policy per outer fold; every other policy is
    one.  Each expanded policy has its declared policy's branches.

    Parameters
    ----------
    policies : sequence of object
        The declared policies, at a dose.
    folds : Folds
        The outer split.

    Returns
    -------
    int
        The branch count the classifier route fits one classifier for.
    """
    from ..interventions.policy import Scale, Shift, policy_branches

    total = 0
    for policy in policies:
        if isinstance(policy, FittedPolicy):
            # Each fold's returned policy has its own branches, which only its fit gives:
            # one per fold is the fewest (X75 part (e)).
            total += folds.n_folds
            continue
        # A tuned shift or scale is one deterministic branch; its branches refuse until fitted.
        tuned_one = isinstance(policy, (Shift, Scale)) and bool(tuned_maps(policy))
        per = 1 if tuned_one else len(policy_branches(policy))
        fold_average = bool(tuned_maps(policy)) and _policy_target(policy) == "fold_average"
        total += per * (folds.n_folds if fold_average else 1)
    return total


def resolve_point_policies(
    policies: Sequence[object], data: CausalData, folds: Folds
) -> PointTunedPolicies | None:
    """Fit every tuned cap before any learner, and expand the policies a fit evaluates.

    A :class:`~cleverly.interventions.JointPolicy` at a vector treatment may tune the cap
    of any dose component, in any branch of its randomizer.  Each tuned map is one tuner,
    fitted on the frame its map reads, and it carries one derivative term per branch that
    applies it.

    Parameters
    ----------
    policies : sequence of object
        The declared policies.
    data : CausalData
        The validated data, with one continuous dose or a vector treatment.
    folds : Folds
        The outer split of the nuisance fits.

    Returns
    -------
    PointTunedPolicies or None
        ``None`` when no policy has a tuned cap.

    Raises
    ------
    CapabilityError
        R-e3 for a tuner that reads the outcome, and R-e4 for the fold-average target on
        one fold.
    """
    declared = tuple(policies)
    if not declares_data_dependent(declared):
        return None
    check_point_tunings(declared, data, folds)
    n = data.n
    everyone = np.ones(n, dtype=bool)
    owner = np.asarray(folds.assignment)
    trains: list[BoolArray] = []
    if not folds.is_single:
        for train, _ in folds:
            rows = np.zeros(n, dtype=bool)
            rows[train] = True
            trains.append(rows)
    expanded: list[object] = []
    groups: list[tuple[int, ...]] = []
    labels = [_policy_label(policy, data.has_strata) for policy in declared]
    masks: list[BoolArray] = []
    by_fold: list[list[object]] = [[] for _ in trains]
    tunings: list[PointTuning] = []
    records: list[TuningRecord] = []
    cells = _cells(data)
    for index, policy in enumerate(declared):
        name = str(getattr(policy, "name", ""))
        if isinstance(policy, FittedPolicy):
            # X75 part (e): fold k's policy is fitted on fold k's training rows and read on
            # its held-out rows, as a fold-average tuned map is.
            start = len(expanded)
            for k, train in enumerate(trains):
                component = fit_policy(policy, data.to_frame(train), k + 1)
                expanded.append(component)
                masks.append(owner == k)
                for fold in by_fold:
                    fold.append(component)
            groups.append(tuple(range(start, len(expanded))))
            continue
        maps = tuned_maps(policy)
        if not maps:
            groups.append((len(expanded),))
            expanded.append(policy)
            masks.append(everyone)
            for fold in by_fold:
                fold.append(policy)
            continue
        tuners = [cast(DoseQuantile | SupportBoundary, tuned.cap) for _, tuned, _ in maps]
        sources = [_source(policy, component, data) for component, _, _ in maps]
        # Per map, the tuner of each cell: every row, or each baseline stratum's rows
        # (X75 part (b)), and the same on each fold's training rows.
        cell_fits = [
            tuple(
                _kept(
                    partial(_fitted, policy, source, tuner, data, rows),
                    name,
                    component,
                    cell,
                    None,
                    folds,
                )
                for cell, rows in cells
            )
            for (component, _, _), source, tuner in zip(maps, sources, tuners, strict=True)
        ]
        fold_cells = [
            [
                tuple(
                    _kept(
                        partial(
                            fit_tuner, tuner, source.dose, source.frame, rows & train, data.weights
                        ),
                        name,
                        component,
                        cell,
                        k,
                        folds,
                    )
                    for cell, rows in cells
                )
                for k, train in enumerate(trains)
            ]
            for (component, _, _), source, tuner in zip(maps, sources, tuners, strict=True)
        ]
        fitted = [_joined(own, data) for own in cell_fits]
        fits = [tuple(_joined(own, data) for own in folds_of) for folds_of in fold_cells]
        at_fold = [_at(policy, maps, [own[k] for own in fits]) for k in range(len(trains))]
        label = labels[index]
        if _policy_target(policy) == "fold_average":
            for (part, tuned, _), source, folds_of in zip(maps, sources, fold_cells, strict=True):
                atoms = _atoms(data, source)
                records.extend(
                    tuning_record(
                        fit,
                        source.dose,
                        source.frame,
                        rows & train,
                        data.weights,
                        atoms,
                        atom_moves(tuned, atoms),
                        policy=label,
                        component=part,
                        fold=k + 1,
                        stratum=stratum,
                    )
                    for k, (own, train) in enumerate(zip(folds_of, trains, strict=True))
                    for fit, (stratum, rows) in zip(own, cells, strict=True)
                )
            start = len(expanded)
            for k, resolved in enumerate(at_fold):
                component = _named(resolved, f"{name} [fold {k + 1}]")
                expanded.append(component)
                masks.append(owner == k)
                for fold in by_fold:
                    fold.append(component)
            groups.append(tuple(range(start, len(expanded))))
            continue
        main = _at(policy, maps, fitted)
        groups.append((len(expanded),))
        expanded.append(main)
        masks.append(everyone)
        for fold, resolved in zip(by_fold, at_fold, strict=True):
            fold.append(resolved)
        assigned = _assigned(main, data) if isinstance(policy, JointPolicy) else None
        for position, ((component, tuned, slots), source, own) in enumerate(
            zip(maps, sources, cell_fits, strict=True)
        ):
            atoms = _atoms(data, source)
            moves = atom_moves(tuned, atoms)
            stem = f"tuned{index}" if assigned is None else f"tuned{index}:{position}"
            for code, (fit, (stratum, rows)) in enumerate(zip(own, cells, strict=True)):
                records.append(
                    tuning_record(
                        fit,
                        source.dose,
                        source.frame,
                        rows,
                        data.weights,
                        atoms,
                        moves,
                        policy=label,
                        component=component,
                        stratum=stratum,
                    )
                )
                boundary, edge, gradient, slope = tuned_cap_parts(tuned, fit, source.frame(), n)
                # A stratum's tuner and kernel average read its rows: the shipped
                # influence divides by the stratum's share and the kernel average by n, so
                # their product is the stratum-scale term I(S = s) dPhi_s' IF_s, which the
                # stratum embedding divides by the share once (X75 plan 2.2).
                tunings.append(
                    PointTuning(
                        index=index,
                        policy=tuned,
                        fitted=fit,
                        influence=tuner_influence(
                            fit, source.dose, source.frame, rows, data.weights, atoms
                        ),
                        boundary=boundary,
                        edge=edge,
                        gradient=gradient,
                        slope=slope,
                        key=stem if stratum is None else f"{stem}:s{code}",
                        column=source.column,
                        slots=tuple(
                            (probability, None if assigned is None else assigned[branch])
                            for branch, probability in slots
                        ),
                        atoms=atoms,
                        moves=moves,
                        at_risk=None if stratum is None else rows,
                    )
                )
    warn_tuning_edges(records)
    population_folds = bool(trains) and bool(tunings)
    return PointTunedPolicies(
        declared=declared,
        expanded=tuple(expanded),
        groups=tuple(groups),
        labels=tuple(labels),
        rows=np.column_stack(masks),
        by_fold=tuple(tuple(fold) for fold in by_fold) if population_folds else None,
        tunings=tuple(tunings),
        records=tuple(records),
    )


def learner_backed_tuners(policies: Sequence[object]) -> bool:
    """Whether a tuned cap's boundary is a scikit-learn learner, the one tuner that fits.

    A :class:`~cleverly.interventions.DoseQuantile` is a weighted quantile and a boundary
    on :class:`~cleverly.interventions.LinearQuantileRegression` an in-house linear
    program, so neither fits a learner.

    Parameters
    ----------
    policies : sequence of object
        The declared policies.

    Returns
    -------
    bool
        ``True`` when some tuned map's boundary is fitted by a learner.
    """
    return any(
        isinstance(tuned.cap, SupportBoundary) and not tuned.cap.finite_dimensional
        for policy in policies
        for _, tuned, _ in tuned_maps(policy)
    )


def plan_fitted_policies(policy: FittedPolicy, folds: Folds) -> Any:
    """The calls of a fitted policy's ``fit``, one per outer fold, counted without a call.

    Parameters
    ----------
    policy : FittedPolicy
        The declared fitted policy.
    folds : Folds
        The outer split.

    Returns
    -------
    Count
        ``V`` fits, one per outer fold.
    """
    from .._planned_fits import Count

    del policy
    return Count(fits=0 if folds.is_single else folds.n_folds)


def plan_tuner_fits(
    policies: Sequence[object],
    data: CausalData,
    *,
    folds: Folds | None = None,
    in_sample: bool = True,
    nominal_folds: int | None = None,
) -> Any:
    """The learner fits of every learner-backed tuner, counted without fitting.

    :func:`in_sample_policies` fits each tuner on every row; :func:`resolve_point_policies`
    fits it on every row and again on each outer training fold, and under ``strata=`` on
    each stratum's rows of those.  Each fit goes through the
    shared validation step of :func:`~cleverly.interventions.tuning.fit_tuner`, so the
    preview raises its refusals.  A boundary learner that takes no weights is fitted twice,
    the first attempt raising (:func:`~cleverly._planned_fits.sample_weight_attempts`).

    Parameters
    ----------
    policies : sequence of object
        The declared policies, at a dose.
    data : CausalData
        The prepared data.
    folds : Folds or None
        The outer split of :func:`resolve_point_policies`, or ``None`` for the in-sample fit
        alone.
    in_sample : bool
        Count the fit on every row.
    nominal_folds : int or None
        Count this many fold fits at nominal counts in place of ``folds``.

    Returns
    -------
    Count
        The fits and candidate fits.
    """
    from .._planned_fits import Count, count_nominal

    count = Count()
    n = data.n
    # Under strata= each stratum fits its own tuner (X75 part (b)).
    cells = _cells(data)
    for policy in policies:
        for component, tuned, _ in tuned_maps(policy):
            cap = tuned.cap
            if not (isinstance(cap, SupportBoundary) and not cap.finite_dimensional):
                continue
            source = _source(policy, component, data)
            for _, cell in cells:
                if in_sample:
                    count.add(_tuner_fit(cap, source, cell, data))
                if nominal_folds is not None:
                    attempts = sample_weight_attempts(cap.learner, data.weights)
                    count.add(
                        count_nominal(
                            cap.learner, source.dose[cell], nominal_folds, task="regression"
                        ),
                        attempts,
                    )
                elif folds is not None and not folds.is_single:
                    for train, _ in folds:
                        rows = np.zeros(n, dtype=bool)
                        rows[train] = True
                        count.add(_tuner_fit(cap, source, rows & cell, data))
    return count


def _tuner_fit(cap: SupportBoundary, source: _Source, rows: BoolArray, data: CausalData) -> Any:
    """One :func:`~cleverly.interventions.tuning.fit_tuner` call of a learner-backed boundary."""
    from .._planned_fits import count_learner, needs_target

    keep, _ = tuner_fit_inputs(cap, source.frame, rows, data.n)
    dose = source.dose[keep] if needs_target(cap.learner) else None
    return count_learner(
        cap.learner,
        dose,
        seed_fixed=getattr(cap.learner, "random_state", None) is not None,
        attempts=sample_weight_attempts(cap.learner, data.weights),
    )
