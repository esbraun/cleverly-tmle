"""Qualitative stress surfaces for a simulated unobserved common cause.

The surface perturbs treatment and outcome through one shared latent vector, then
refits the complete estimator at each declared strength pair. It describes movement
of the fitted estimate on the scale ``movement_scale`` names. It does not provide a
bound, corrected estimate, test, or sensitivity-adjusted interval.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import product
from numbers import Real
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler

from .._continuous_survival_family import CONTINUOUS_SURVIVAL_FAMILY
from .._summary import short_repr
from .._trial_family import refuse_augmented_trial
from ..data.causal_data import arm_share
from ..data.known_mechanism import divides_by_declaration
from ..estimators._treatment_failure import TargetingFailureRecord, TargetingSafetyError
from ..learners._sklearn_logistic import logistic_regression
from ..utils.frames import emit_frame
from ..utils.random import resolve_assessment_seed
from ..validation.simulation import ReplicationFailure
from ._simulated_confounding_request import _validate_request, _ValidatedRequest

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._summary import Detail, Summary
    from ..data import WeightReport
    from ..estimators.base import TMLEResult

__all__ = [
    "ConfounderStrengthGrid",
    "ObservedConfounderCalibration",
    "SimulatedConfoundingCell",
    "SimulatedConfoundingResult",
    "simulated_confounding",
]


@dataclass(frozen=True)
class ConfounderStrengthGrid:
    """Declare treatment and outcome perturbation strengths.

    Parameters
    ----------
    treatment : tuple of float, or mapping of str to tuple of float
        Treatment perturbation strengths. Continuous-treatment values are signed linear
        coefficients. Binary-treatment values are checked as flip probabilities from zero
        through 0.5 when the surface runs.  A vector treatment takes a mapping from each
        component column to its strengths, read by that component's law, and the surface
        evaluates every combination.  The mapping is stored as ``(column, strengths)``
        pairs in the declared order.
    outcome : tuple of float
        Outcome perturbation strengths. Gaussian strengths are signed. Binomial
        strengths are checked as flip probabilities when the surface runs.
    intermediate : tuple of float
        Flip probabilities of the binary intermediate of a controlled direct effect, from
        zero through 0.5.  The default ``(0.0,)`` leaves the intermediate unchanged.  A fit
        without an intermediate takes only the default.

    Attributes
    ----------
    components : tuple of str
    treatment_points : tuple

    See Also
    --------
    simulated_confounding : Evaluate the declared strength pairs.
    """

    treatment: tuple[float, ...] | tuple[tuple[str, tuple[float, ...]], ...]
    outcome: tuple[float, ...]
    intermediate: tuple[float, ...] = (0.0,)

    def __post_init__(self) -> None:
        declared = self.treatment
        if isinstance(declared, Mapping):
            if not declared:
                raise ValueError("a treatment strength mapping must name at least one component")
            axes: list[tuple[str, tuple[float, ...]]] = []
            for column, values in declared.items():
                if not isinstance(column, str):
                    raise TypeError("a treatment strength mapping is keyed by component column")
                strengths = _numeric_strengths(values, f"treatment component {column!r}")
                if 0.0 not in strengths:
                    raise ValueError(f"treatment component {column!r} strengths must contain zero")
                axes.append((column, strengths))
            treatment: Any = tuple(axes)
        else:
            treatment = _numeric_strengths(declared, "treatment")
            if 0.0 not in treatment:
                raise ValueError("treatment and outcome strengths must each contain zero")
        outcome = _numeric_strengths(self.outcome, "outcome")
        if 0.0 not in outcome:
            raise ValueError("treatment and outcome strengths must each contain zero")
        intermediate = _numeric_strengths(self.intermediate, "intermediate")
        if 0.0 not in intermediate:
            raise ValueError("intermediate strengths must contain zero")
        if any(value < 0.0 or value > 0.5 for value in intermediate):
            raise ValueError("intermediate strengths are flip probabilities between 0 and 0.5")
        object.__setattr__(self, "treatment", treatment)
        object.__setattr__(self, "outcome", outcome)
        object.__setattr__(self, "intermediate", intermediate)

    @property
    def components(self) -> tuple[str, ...]:
        """The component columns of a per-component grid, or ``()`` for one axis."""
        return tuple(axis[0] for axis in self.treatment if isinstance(axis, tuple))

    @property
    def treatment_points(self) -> tuple[float | tuple[float, ...], ...]:
        """Every treatment strength the surface evaluates, in grid order.

        One float per value of a one-axis grid.  A per-component grid gives one tuple per
        combination, in the order of :attr:`components`.
        """
        if not self.components:
            return tuple(float(value) for value in self.treatment)  # type: ignore[arg-type]
        axes = [axis[1] for axis in self.treatment if isinstance(axis, tuple)]
        return tuple(tuple(point) for point in product(*axes))


@dataclass(frozen=True, repr=False)
class ObservedConfounderCalibration:
    """Record one model-dependent observed-covariate calibration.

    Parameters
    ----------
    covariate : str
        Numeric adjustment covariate used for the comparison.
    role : {"treatment", "outcome"}
        Perturbed variable whose source-style scale is reported.
    family : {"binomial", "gaussian", "hazard"}
        Variable family that determines the calibration rule.  ``"hazard"`` marks an outcome
        row of a continuous-time survival surface: a log-hazard ratio per standard deviation
        in the replay's Cox model of one cause.
    strength : float
        Prediction-change fraction, signed standardized marginal coefficient, or signed
        log-hazard ratio per standard deviation.
    method : str
        Finite-sample rule used to calculate ``strength``.
    component : str or None
        The component of a vector treatment that a treatment row calibrates, the cause an
        outcome row of a competing-risk continuous-time surface calibrates, or ``None``.
    """

    covariate: str
    role: Literal["treatment", "outcome"]
    family: Literal["binomial", "gaussian", "hazard"]
    strength: float
    method: str
    component: str | None = None

    def __repr__(self) -> str:
        facts = [("", self.covariate), ("role", self.role), ("strength", f"{self.strength:.3g}")]
        if self.component is not None:
            facts.append(("component", self.component))
        return short_repr("ObservedConfounderCalibration", facts)


@dataclass(frozen=True, repr=False)
class SimulatedConfoundingCell:
    """Store one strength pair's estimate or structured failure.

    Parameters
    ----------
    treatment_strength : float or tuple of float
        Declared binary flip probability or continuous linear coefficient.  A vector
        treatment has one per component, in the grid's component order.
    outcome_strength : float
        Declared outcome perturbation strength.
    estimate : float or None
        Refitted estimate. ``None`` when the cell failed.
    displacement : float or None
        Refitted minus original value on the surface's movement scale. ``None`` when
        the cell failed.
    induced_treatment_association : float, tuple or None
        Pearson correlation between the shared latent vector and the treatment of this
        cell, one per component of a vector treatment. It is measured within the selected
        baseline population under the fixed row weights.
        Both treatment arms contribute even for ATT or ATC. The anchor cell reports the
        original treatment, which gives the null level of the same data. Every other cell
        reports the perturbed treatment. The value is ``None`` when that treatment has
        zero standard deviation, and when a cell failed before the surface built it.
    failure : ReplicationFailure or None
        Structured refit or replacement failure retained for this cell.
    target_population_fraction : float or None
        Weighted fraction of the selected baseline population in the conditioning arm.
        ATT and ATC recompute this fraction after treatment replacement. Other targets
        report one. ``None`` means the perturbation failed before the fraction was computed.
    intermediate_strength : float or None
        Declared flip probability of the intermediate on a controlled-direct-effect fit,
        else ``None``.
    induced_intermediate_association : float or None
        Pearson correlation between the shared latent vector and this cell's intermediate,
        on a controlled-direct-effect fit, else ``None``.
    induced_outcome_association : float or None
        Pearson correlation between the shared latent vector and this cell's recorded
        outcome, on a fit whose estimator declares ``q_bounds``, else ``None``.  The bounded
        laws read the outcome strength on their own scale, so this is the quantity to
        compare across fits.
    censoring_redrawn_share : float or None
        On a survival or competing-risk panel with censoring, the weighted share of this
        cell's replayed person-nodes whose observed censoring was redrawn from the fitted
        censoring model because the treatment changed.  On a continuous-time survival fit
        with censoring, the share of all units whose treatment changed, whose censoring time
        was drawn at the new treatment.  ``None`` elsewhere.
    extended_share : float or None
        On a survival or competing-risk panel, the weighted share of replayed person-nodes
        past the unit's observed follow-up, drawn from the fitted models.  On a
        continuous-time survival fit, the share of all units whose replayed time exceeds
        their observed time.  ``None`` elsewhere.
    new_event_share : float or None
        On a survival or competing-risk panel, the weighted share of replayed events at a
        node where the unit had no observed event.  On a continuous-time survival fit, the
        share of replayed events whose time or cause differs from the unit's observed event,
        including units that had none.  ``None`` elsewhere, and when the cell has no event.
    targeting_failure : TargetingFailureRecord or None
        Rejected targeting transaction, including its repeat index and seed.
    """

    treatment_strength: float | tuple[float, ...]
    outcome_strength: float
    estimate: float | None
    displacement: float | None
    induced_treatment_association: float | tuple[float | None, ...] | None = None
    failure: ReplicationFailure | None = None
    target_population_fraction: float | None = None
    intermediate_strength: float | None = None
    induced_intermediate_association: float | None = None
    induced_outcome_association: float | None = None
    censoring_redrawn_share: float | None = None
    extended_share: float | None = None
    new_event_share: float | None = None
    targeting_failure: TargetingFailureRecord | None = None

    def __repr__(self) -> str:
        strength = self.treatment_strength
        treatment = (
            ", ".join(f"{float(item):g}" for item in strength)
            if isinstance(strength, tuple)
            else f"{float(strength):g}"
        )
        facts: list[tuple[str, Any]] = [
            ("treatment", treatment),
            ("outcome", f"{float(self.outcome_strength):g}"),
        ]
        if self.failure is not None:
            facts.append(("", f"failed ({self.failure.error_type})"))
        elif self.displacement is not None:
            facts.append(("movement", f"{float(self.displacement):+.4g}"))
        return short_repr("SimulatedConfoundingCell", facts)


@dataclass(frozen=True, repr=False)
class SimulatedConfoundingResult:
    r"""Store a qualitative simulated-confounding stress surface.

    Parameters
    ----------
    estimand : str
        Binary-treatment ATE, ATT, ATC, counterfactual-mean, risk-ratio, odds-ratio, or
        population-attributable-contrast alias, named modified-policy mean alias, or named
        modified-policy contrast alias.
    original_estimate : float
        Point estimate from the unperturbed fitted result.
    movement_scale : {"estimate_difference", "log_ratio"}
        Scale used for the signed displacement. Ratio estimates use their stored log
        value. Other estimates use their reported value.
    scale : {"difference", "ratio", "level", "fraction"}
        The scale of the estimate, as the fit reports it.  It names the estimate's
        no-effect value: zero for a difference or a fraction, one for a ratio, and none for
        a level (a counterfactual mean).
    grid : ConfounderStrengthGrid
        Explicit strength pairs evaluated by the surface.
    cells : tuple of SimulatedConfoundingCell
        Successful estimates and retained failures in grid order.
    calibrations : tuple of ObservedConfounderCalibration
        Optional source-style comparisons against numeric observed covariates.
    root_seed : int
        Seed resolved for the complete operation.
    latent_seed : int
        Tagged child seed used to draw the shared latent vector.
    refit_seed : int
        Seed reused by every estimator refit. It equals ``root_seed``. A refit reuses the
        repeat seed sequence of the original fit only when this seed equals the seed of
        that fit. ``random_state=None`` resolves to the seed of the fit when the fit
        declared one. An unseeded fit, or an explicit ``random_state`` other than the seed
        of the fit, gives the refits a different sequence, so movement near the anchor can
        carry a fold artifact. Perturbing a stratification variable can also change the
        realised folds.
    n_repeats : int
        Number of complete cross-fitting draws in the original and refitted estimates.
    repeat_aggregation : {"coordinatewise_median"}
        Estimator-owned rule that names how the estimator aggregates the complete
        cross-fitting draws when there is more than one draw. The estimator applies no
        aggregation to a single draw.
    treatment_family : str
        Treatment family covered by the perturbation law.
    outcome_family : str
        Original outcome family: ``"gaussian"`` or ``"binomial"``, or ``"survival"`` or
        ``"competing_risks"`` for a time to event, on a panel or in continuous time.
    treatment_law : str
        Human-readable treatment perturbation rule.
    outcome_law : str
        Human-readable outcome perturbation rule.
    weight_report : WeightReport
        Provenance for the fixed empirical row-mass vector used by every cell.
    backend : str or None
        Dataframe backend used by frame methods.
    stratum : tuple or None
        Selected baseline stratum values. ``None`` selects the full baseline population.
    strata_names : tuple of str
        Names of the columns defining the selected baseline stratum.
    population : {"baseline", "perturbed_treatment_group"}
        Whether the target averages over its baseline population or its cell's observed
        treatment group. ATT and ATC use the latter.
    conditioning_arm : Any or None
        Original treatment label defining the ATT or ATC population.
    treatment_components : tuple of str
        The component columns of a vector treatment, in the grid's order, or the moved
        treatment nodes of a longitudinal fit, or ``()``.  Each cell's
        ``treatment_strength`` and ``induced_treatment_association`` then hold one value
        per component or node in this order.
    component_kinds : tuple of str
        For each entry of ``treatment_components``, ``"binary"`` when its strength is the
        share of units flipped, or ``"dose"`` when it is the dose shift per standard
        deviation of the simulated cause; ``()`` on a single treatment.
    arm_pair : tuple or None
        The two arm labels ``(a, b)`` that the pairwise swap of a multi-arm treatment
        exchanges, or ``None`` on every other treatment.  Each cell's
        ``induced_treatment_association`` then reads the indicator of arm ``a`` on the rows
        in arm ``a`` or ``b``.
    latent_level : {"row", "cluster", "mixed"}
        The declared level of the latent cause.  ``"cluster"`` draws one value per
        cluster.  ``"mixed"`` draws ``sqrt(rho) U_cluster + sqrt(1 - rho) e_row``, which
        keeps each row's latent standard normal.
    latent_rho : float or None
        The intra-cluster correlation of a ``"mixed"`` latent, else ``None``.
    n_clusters : int or None
        The cluster count of a clustered fit, else ``None``.
    weights_estimated : bool
        Whether the fit declared its observation weights estimated.  Every cell holds them
        fixed at their supplied values, so each cell targets the fit's weighted population.
    missing_observations : {"none", "outcome", "treatment", "outcome and treatment"}
        Which variables the fit leaves unobserved on some rows.  Each cell perturbs the
        recorded values only, and keeps every observation indicator.
    observation_reads : tuple of str or None
        The covariates that the caller declared the observation mechanisms read.  A cell
        that moves the treatment of a fit with missing observations needs it, and is valid
        only under that declaration.
    intermediate_name : str or None
        The intermediate column of a controlled-direct-effect fit, else ``None``.  Every
        cell holds the treatment and flips the intermediate in the latent tail, so the
        latent confounds the intermediate and the outcome.
    intermediate_value : float or None
        The 0/1 code of the intermediate level the controlled direct effect fixes, else
        ``None``.
    intermediate_label : str or None
        The fixed level as a value of the intermediate column, for display, else ``None``.
        It differs from ``intermediate_value`` on a column not coded 0/1.
    bounded_outcome_law : {"logit", "normal_score"} or None
        The outcome law on a Gaussian fit whose estimator declares ``q_bounds``, else
        ``None``.  Every outcome either law moves lands inside the bounds.
    outcome_bounds : tuple of float or None
        The declared ``q_bounds``, else ``None``.
    bounded_share : float or None
        The weighted share of recorded outcomes at a bound under the logit law.  Those rows
        never move.  ``None`` under every other law.
    known_mechanism_carried : bool
        Whether the fitted data declared a known treatment mechanism.  The flip of
        strength :math:`s` is drawn from a latent normal independent of :math:`W`, so the
        flipped treatment's mechanism is known too:
        :math:`g_s(a \mid W) = (1 - s)\, g_0(a \mid W) + s\, g_0(1 - a \mid W)`.  Every
        cell that moves the treatment declares :math:`g_s`, and its refit divides by it.
        On a longitudinal fit the declaration covers the first node only.
    tilt_estimated : bool
        Whether the carried declaration is read in the sample beside weights
        (``mechanism_law="sample"``), so each refit re-estimates the weight tilt of the
        flipped declaration with the treatment learner instead of dividing by it.
    held_decision : bool
        Whether a longitudinal fit holds its baseline decision at every node.  Each cell
        then moves the first node, and the identity nodes repeat it.
    refit_folds : {"original", "redrawn", "none"} or None
        On a longitudinal fit, whether every refit reuses the original draws' split and
        learner seeds, redraws them under an explicit seed other than the fit's own, or
        the fit has no split.  On a continuous-time survival fit, ``"original"`` when every
        refit reuses the fit's whole fold plan (outer and inner selection labels and the
        generator state), in sample too, and ``"redrawn"`` under another seed.  Redrawn folds
        put fold noise into the movement of every cell near the anchor.  ``None`` on a
        point-treatment fit.
    replay_models : tuple of str
        On a survival or competing-risk fit, one line per fitted model of the follow-up
        replay: what it fits, its settings, and whether it converged.  ``()`` elsewhere.
    coupling_seed : int or None
        On a survival or competing-risk fit, the tagged child seed of the uniforms that
        couple each replayed indicator or time to the observed one.  ``None`` elsewhere.
    outcome_cause : str or None
        On a competing-risk fit, the cause whose hazard the latent shifts, or ``None`` when
        it shifts the all-cause event (a panel) or every cause-specific hazard (a
        continuous-time fit).
    rule_replay : {"frozen", "relearned"} or None
        On a learned-rule fit, ``"frozen"``: every cell holds each row's realized fold rule
        fixed, for every alias of the fit.  On a fit of the value of the optimal rule,
        ``"relearned"``: every cell relearns the rule, for every alias of the fit.  Both
        keep the known comparators at their stored densities.  ``None`` on every other fit.

    Attributes
    ----------
    target_measure : {"unweighted", "fixed_empirical_tilt"}
    association_population : {"selected_baseline_stratum", "full_fitted_population"}
    calibration_population : {"full_fitted_population", "recorded_rows_of_each_target"}
    refit_population : {"full_fitted_population"}

    See Also
    --------
    simulated_confounding : Build this result from a fitted estimator.
    """

    estimand: str
    original_estimate: float
    movement_scale: Literal["estimate_difference", "log_ratio"]
    scale: str
    grid: ConfounderStrengthGrid
    cells: tuple[SimulatedConfoundingCell, ...]
    calibrations: tuple[ObservedConfounderCalibration, ...]
    root_seed: int
    latent_seed: int
    refit_seed: int
    n_repeats: int
    repeat_aggregation: Literal["coordinatewise_median"]
    treatment_family: str
    outcome_family: str
    treatment_law: str
    outcome_law: str
    weight_report: WeightReport
    backend: str | None = None
    stratum: tuple[Any, ...] | None = None
    strata_names: tuple[str, ...] = ()
    population: Literal["baseline", "perturbed_treatment_group"] = "baseline"
    conditioning_arm: Any = None
    known_mechanism_carried: bool = False
    tilt_estimated: bool = False
    treatment_components: tuple[str, ...] = ()
    component_kinds: tuple[str, ...] = ()
    arm_pair: tuple[Any, Any] | None = None
    latent_level: Literal["row", "cluster", "mixed"] = "row"
    latent_rho: float | None = None
    n_clusters: int | None = None
    weights_estimated: bool = False
    missing_observations: Literal["none", "outcome", "treatment", "outcome and treatment"] = "none"
    observation_reads: tuple[str, ...] | None = None
    intermediate_name: str | None = None
    intermediate_value: float | None = None
    intermediate_label: str | None = None
    bounded_outcome_law: Literal["logit", "normal_score"] | None = None
    outcome_bounds: tuple[float, float] | None = None
    bounded_share: float | None = None
    held_decision: bool = False
    refit_folds: Literal["original", "redrawn", "none"] | None = None
    replay_models: tuple[str, ...] = ()
    coupling_seed: int | None = None
    outcome_cause: str | None = None
    rule_replay: Literal["frozen", "relearned"] | None = None

    @property
    def target_measure(self) -> Literal["unweighted", "fixed_empirical_tilt"]:
        """Name the empirical measure on which every cell is evaluated."""
        return "fixed_empirical_tilt" if self.weight_report.name is not None else "unweighted"

    @property
    def association_population(
        self,
    ) -> Literal["selected_baseline_stratum", "full_fitted_population"]:
        """Name the baseline rows used for the induced treatment association."""
        return "full_fitted_population" if self.stratum is None else "selected_baseline_stratum"

    @property
    def calibration_population(
        self,
    ) -> Literal["full_fitted_population", "recorded_rows_of_each_target"]:
        """Name the original rows used for observed-covariate calibration.

        A fit with missing observations calibrates each target on the rows that record it.
        """
        if self.missing_observations != "none":
            return "recorded_rows_of_each_target"
        return "full_fitted_population"

    @property
    def refit_population(self) -> Literal["full_fitted_population"]:
        """Name the rows perturbed together before every complete estimator refit."""
        return "full_fitted_population"

    def population_lines(self) -> tuple[str, ...]:
        """Return the population provenance of this surface, one field to a line.

        The single field list and label vocabulary that :meth:`summary` prints and that
        the post-fit assessment row joins with ``"; "``. Written twice the two reports
        drift, and a reader cannot tell which population a movement belongs to.

        Returns
        -------
        tuple of str
            One ``label: value`` line for each population field, in a fixed order.
        """
        return (
            f"target population: {self.population}",
            f"conditioning arm: {self.conditioning_arm!r}",
            f"baseline stratum: {self.stratum!r}",
            f"strata columns: {self.strata_names!r}",
            f"association population: {self.association_population}",
            f"calibration population: {self.calibration_population}",
            f"refit population: {self.refit_population}",
            *self._population_conditions(),
        )

    def _rule_level(self) -> str:
        """The clause a learned-rule reading adds at a level of an intermediate (X11 (j4))."""
        if self.intermediate_name is None or self.intermediate_value is None:
            return ""
        return (
            f"; every rule holds the intermediate at {self.intermediate_name} = "
            f"{self.intermediate_text}"
        )

    @property
    def intermediate_text(self) -> str:
        """The held intermediate level as display text: the column value, else the code."""
        if self.intermediate_label is not None:
            return self.intermediate_label
        return f"{self.intermediate_value:g}"

    def _population_conditions(self) -> tuple[str, ...]:
        """The lines of :meth:`population_lines` that only some surfaces print."""
        return (
            (
                (
                    "incremental reading: every cell refits the treatment mechanism, and the odds "
                    "tilt reads that refitted mechanism, so a cell moves the intervention with "
                    "the confounding",
                )
                if self.estimand.startswith(("ey_ipsi[", "ate_ipsi["))
                else ()
            )
            + (
                (
                    "learned-rule reading: every cell refits on the fit's folds with each row's "
                    "realized fold rule held fixed, so a cell reads confounding of the value of "
                    "these fixed rules, not of the learned-rule procedure" + self._rule_level(),
                )
                if self.rule_replay == "frozen"
                else ()
            )
            + (
                (
                    "optimal-rule reading: every cell relearns the rule on the fit's folds and "
                    "seed, so a cell reads confounding of the value of the optimal rule, and "
                    "the rule moves with the confounding" + self._rule_level(),
                )
                if self.rule_replay == "relearned"
                else ()
            )
            + (
                (
                    "treatment mechanism: known on the data; each cell that flips the treatment "
                    "declares the flipped mechanism (1 - s) g0 + s (1 - g0)"
                    if self.arm_pair is None
                    else "treatment mechanism: known on the data; each cell that swaps the arms "
                    "declares (1 - s) g_a + s g_b for arm a, (1 - s) g_b + s g_a for arm b, "
                    "and the other arms unchanged",
                )
                if self.known_mechanism_carried
                else ()
            )
            + (
                (
                    'treatment mechanism: declared in the sample (mechanism_law="sample"); '
                    "each refit re-estimates the weight tilt of the declared mechanism",
                )
                if self.tilt_estimated
                else ()
            )
            + (
                (
                    f"latent level: {self.latent_level}"
                    + (f" (rho {self.latent_rho:.4g})" if self.latent_rho is not None else "")
                    + f" over {self.n_clusters} clusters",
                )
                if self.n_clusters is not None
                else ()
            )
            + (
                (
                    "observation weights: declared estimated; every cell holds them fixed at "
                    "the supplied values, so each cell targets the fit's weighted population",
                )
                if self.weights_estimated
                else ()
            )
            + (
                (
                    f"missing observations: {self.missing_observations}; every cell perturbs "
                    "the recorded values only and keeps each observation indicator",
                )
                if self.missing_observations != "none"
                else ()
            )
            + (
                (
                    f"bounded outcome law: {self.bounded_outcome_law} on "
                    f"[{self.outcome_bounds[0]:g}, {self.outcome_bounds[1]:g}]; the outcome "
                    "strength is a coefficient on that law's scale, not outcome SD units, so "
                    "compare cells across fits by their outcome association",
                )
                if self.bounded_outcome_law is not None and self.outcome_bounds is not None
                else ()
            )
            + (
                (f"outcome rows at a bound, never moved: {self.bounded_share:.4f}",)
                if self.bounded_share is not None
                else ()
            )
            + (
                (
                    f"intermediate: {self.intermediate_name} held at "
                    f"{self.intermediate_text} by the target; every cell holds the treatment "
                    "and flips the intermediate in the latent tail",
                )
                if self.intermediate_name is not None and self.intermediate_value is not None
                else ()
            )
            + (
                (
                    "the treatment-axis cells assume the observation mechanisms read only "
                    + ", ".join(self.observation_reads),
                )
                if self.observation_reads is not None
                else ()
            )
            + (
                (
                    "latent: one value per unit, shared by every treatment node and the "
                    "outcome; the binary nodes flip the nested row sets U >= Phi^-1(1 - s_t), "
                    "and each node's association includes the path through the earlier "
                    "perturbed nodes",
                )
                + (
                    ("held decision: each cell moves node 1, and the identity nodes repeat it",)
                    if self.held_decision
                    else ()
                )
                + (
                    (
                        "refit folds: redrawn under a seed other than the fit's own, so the "
                        "movement of each cell includes fold noise; the anchor is the original "
                        "fit",
                    )
                    if self.refit_folds == "redrawn"
                    else ()
                )
                if self.treatment_family == "longitudinal"
                else ()
            )
            + (
                (
                    "replay: event and censoring times redrawn from the replay's Cox fits; "
                    "refit folds "
                    + (
                        "frozen to the fit's whole fold plan"
                        if self.refit_folds == "original"
                        else "redrawn under a seed other than the fit's own, so the movement "
                        "of each cell includes fold noise; the anchor is the original fit"
                    ),
                )
                if self.treatment_family != "longitudinal" and self.replay_models
                else ()
            )
        )

    @property
    def complete(self) -> bool:
        """Return whether every declared cell produced an estimate."""
        return all(cell.failure is None for cell in self.cells)

    @property
    def failures(self) -> tuple[ReplicationFailure, ...]:
        """Return structured failures in grid order."""
        return tuple(cell.failure for cell in self.cells if cell.failure is not None)

    @property
    def successful_cells(self) -> tuple[SimulatedConfoundingCell, ...]:
        """Return cells that produced estimates in grid order."""
        return tuple(cell for cell in self.cells if cell.failure is None)

    def to_frame(self) -> Any:
        """Return one backend-native row per declared strength pair.

        Returns
        -------
        dataframe
            Estimates, the movement scale of the displacement, displacements, induced
            treatment associations, and retained failure details. Two population columns
            join a movement to the rows it belongs to. ``association_population`` repeats
            :attr:`association_population` on every row, which names the baseline rows the
            association was measured on. ``target_population_fraction`` carries
            :attr:`SimulatedConfoundingCell.target_population_fraction`, which is the
            conditioning-arm share that cell targets. A failed cell keeps its fraction,
            because the surface records it before the refit.
        """
        payload: dict[str, list[Any]] = {}
        if self.treatment_components:
            # A vector treatment: one strength and one association column per component.
            for index, column in enumerate(self.treatment_components):
                payload[f"treatment_strength[{column}]"] = [
                    _component(cell.treatment_strength, index) for cell in self.cells
                ]
        else:
            payload["treatment_strength"] = [cell.treatment_strength for cell in self.cells]
        if self.intermediate_name is not None:
            payload["intermediate_strength"] = [cell.intermediate_strength for cell in self.cells]
        payload.update(
            {
                "outcome_strength": [cell.outcome_strength for cell in self.cells],
                "movement_scale": [self.movement_scale for _ in self.cells],
                "estimate": [cell.estimate for cell in self.cells],
                "displacement": [cell.displacement for cell in self.cells],
            }
        )
        if self.treatment_components:
            for index, column in enumerate(self.treatment_components):
                payload[f"induced_treatment_association[{column}]"] = [
                    _component(cell.induced_treatment_association, index) for cell in self.cells
                ]
        else:
            payload["induced_treatment_association"] = [
                cell.induced_treatment_association for cell in self.cells
            ]
        if self.intermediate_name is not None:
            payload["induced_intermediate_association"] = [
                cell.induced_intermediate_association for cell in self.cells
            ]
        payload.update(
            {
                "association_population": [self.association_population for _ in self.cells],
                "target_population_fraction": [
                    cell.target_population_fraction for cell in self.cells
                ],
            }
        )
        if self.replay_models:
            payload.update(
                {
                    "censoring_redrawn_share": [
                        cell.censoring_redrawn_share for cell in self.cells
                    ],
                    "extended_share": [cell.extended_share for cell in self.cells],
                    "new_event_share": [cell.new_event_share for cell in self.cells],
                }
            )
        payload.update(
            {
                "error_type": [
                    None if cell.failure is None else cell.failure.error_type for cell in self.cells
                ],
                "message": [
                    None if cell.failure is None else cell.failure.message for cell in self.cells
                ],
            }
        )
        return emit_frame(payload, backend=self.backend)

    def plot(self, **kwargs: Any) -> Any:
        """Plot the refitted estimate over the declared strengths of the simulated cause.

        Parameters
        ----------
        **kwargs
            Passed to :func:`cleverly.plotting.confounding`: ``at=``, ``null=``,
            ``ax=`` and the formatting keywords ``title=``, ``subtitle=``, ``xlabel=``,
            ``ylabel=``, ``legend=`` and ``figsize=``.

        Returns
        -------
        Figure
            A heat map of the estimate over two strength axes in their own units, with the
            null crossing outlined; extra axes become small multiples.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly import ATE, CausalStudy, PointTreatment
        >>> from cleverly.datasets import make_linear_ate
        >>> from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding
        >>> frame, _ = make_linear_ate(n=200, seed=0)
        >>> design = PointTreatment(
        ...     outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
        ... )
        >>> result = CausalStudy(frame, design=design).identify(ATE()).estimate(
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     cross_fit=False,
        ...     random_state=0,
        ... )
        >>> grid = ConfounderStrengthGrid(treatment=(0.0, 0.1, 0.2), outcome=(0.0, 0.5, 1.0))
        >>> surface = simulated_confounding(result, "ate", grid=grid, random_state=0)
        >>> fig = surface.plot()
        >>> fig.axes[0].get_title(loc="left").replace("\\n", " ")
        'Estimate under a simulated common cause'
        >>> plt.close(fig)
        """
        from ..plotting import confounding

        return confounding(self, **kwargs)

    def calibration_frame(self) -> Any:
        """Return model-dependent observed-covariate comparisons.

        Returns
        -------
        dataframe
            One row per covariate and perturbed-variable role.
        """
        payload = {
            "covariate": [row.covariate for row in self.calibrations],
            "role": [row.role for row in self.calibrations],
            **(
                {"component": [row.component for row in self.calibrations]}
                if self.treatment_components
                else {}
            ),
            "family": [row.family for row in self.calibrations],
            "strength": [row.strength for row in self.calibrations],
            "method": [row.method for row in self.calibrations],
            "calibration_population": [self.calibration_population for _ in self.calibrations],
        }
        return emit_frame(payload, backend=self.backend)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """Return the printed summary.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"full"`` adds the population and refit settings.

        Returns
        -------
        Summary
            A ``str`` that prints the question, the numbers and how to read them, and
            keeps its header, tables and notes as data.
        """
        from ._summaries import surface_summary

        return surface_summary(self, detail)

    def __repr__(self) -> str:
        from ._summaries import surface_repr

        return surface_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def _calibration_lines(self) -> tuple[str, ...]:
        """Name the calibration rows without a finite strength, and the sign conventions."""
        total = len(self.calibrations)
        separated = sum(1 for row in self.calibrations if row.method == SEPARATION_METHOD)
        stalled = sum(1 for row in self.calibrations if row.method == NONCONVERGENCE_METHOD)
        lines = []
        if separated:
            lines.append(
                f"calibration: {separated} of {total} strengths are nan, because the "
                "unpenalized logistic fit separates the classes and has no finite solution"
            )
        if stalled:
            lines.append(
                f"calibration: {stalled} of {total} strengths are nan, because the "
                "unpenalized logistic fit did not converge"
            )
        if any(row.method == _BLOCK_GAUSSIAN_METHOD for row in self.calibrations):
            lines.append(
                "calibration: a categorical block strength is unsigned and a numeric "
                "Gaussian strength is signed, so compare their sizes, not their signs"
            )
        return tuple(lines)

    def _reading_guard(self) -> tuple[str, ...]:
        """Return the lines that say which cells carry a confounding path.

        A rebuilt ATT or ATC population is the summary's own note, so it is not here.
        """
        if self.treatment_family == "longitudinal":
            return (
                "Each node's association reports what its perturbation achieved on these "
                "data: a flip for a binary node, the linear shift for a dose. A later node's "
                "association includes the path through the earlier perturbed nodes.",
                "A cell whose outcome strength is zero has no confounding path, whatever its "
                "associations. A cell whose treatment strengths are all zero has none either, "
                "and its movement reports the outcome perturbation alone.",
            )
        if self.treatment_family == "vector":
            return (
                "Each component's association reports what its perturbation achieved on "
                "these data: a flip for a binary component, the linear shift for a dose. "
                "A cell whose outcome strength is zero has no confounding path, whatever "
                "its associations.",
                "A cell whose treatment strengths are all zero also has no confounding path. "
                "Its movement reports the outcome perturbation alone.",
            )
        if self.treatment_family == "categorical":
            return (
                "The association reads the indicator of arm {!r} on the rows in arms {!r} "
                "and {!r}.".format(self.arm_pair[0], *self.arm_pair)
                if self.arm_pair is not None
                else "",
                "An association near zero says the swap moved the estimate by "
                "misclassification between the two arms and not by confounding.",
            )
        if self.treatment_family == "binary":
            if self.population == "perturbed_treatment_group":
                return (
                    "An association near zero says the treatment axis opened no confounding path.",
                )
            return (
                "An association near zero says the treatment axis moved the estimate by "
                "misclassification and not by confounding.",
            )
        outcome_axis = (
            "Its movement reports the outcome level shift alone. A policy mean keeps that "
            "level shift, and a contrast removes most of it. A small residual stays, "
            "because each cell refits the outcome regression."
            if self.outcome_family == "gaussian"
            else "Its movement reports the outcome perturbation alone. The tail "
            "perturbation attenuates the fitted outcome regression. A policy mean and a "
            "contrast both move with that attenuation."
        )
        return (
            "The association reports what the continuous linear perturbation achieved on "
            "these data. A cell whose outcome strength is zero has no confounding path, "
            "whatever its association, and reports dose perturbation alone.",
            f"A cell whose treatment strength is zero also has no confounding path. {outcome_axis}",
        )


def _outcome_law_text(bounded_outcome_law: str | None, family: str) -> str:
    """The human-readable outcome law of a surface."""
    if bounded_outcome_law == "logit":
        return (
            "Bounded outcome: logit((Y - lo) / (hi - lo)) subtracts signed strength times the "
            "shared latent value; recorded rows at a bound never move."
        )
    if bounded_outcome_law == "normal_score":
        return (
            "Bounded outcome: the normal score of each recorded outcome subtracts signed "
            "strength times the shared latent value, and the empirical quantile of the "
            "recorded outcomes maps it back and is clipped to the bounds, so the law depends "
            "on the sample."
        )
    if family == "gaussian":
        return "Gaussian outcome subtracts signed strength times the shared latent value."
    return "Binomial outcome is flipped in the declared upper latent-normal tail."


def _component(value: Any, index: int) -> Any:
    """One component's entry of a per-component cell value, or ``None`` when absent."""
    return None if value is None else value[index]


def _pair_labels(data: Any, request: _ValidatedRequest) -> Any:
    """The labels of the swapped pair, ``a`` first.

    A one-column multi-arm treatment gives ``(a, b)``.  A vector treatment gives one
    ``(component, (a, b))`` entry per component that swaps a pair, in component order.
    """
    if request.component_pairs:
        return tuple(
            (
                name,
                (
                    data.component_levels[data.component_names.index(name)][int(first)],
                    data.component_levels[data.component_names.index(name)][int(second)],
                ),
            )
            for name, (first, second) in request.component_pairs
        )
    assert request.arm_codes is not None
    first, second = request.arm_codes
    return (data.arm_label(first), data.arm_label(second))


def _missing_observations(
    data: Any,
) -> Literal["none", "outcome", "treatment", "outcome and treatment"]:
    """Name the variables the fit leaves unobserved on some rows."""
    outcome, treatment = data.has_missing_outcome, data.has_missing_treatment
    if outcome and treatment:
        return "outcome and treatment"
    return "outcome" if outcome else "treatment" if treatment else "none"


def _bounded_share(data: Any, request: _ValidatedRequest) -> float | None:
    """The weighted share of recorded outcomes at a bound, under the logit law."""
    if request.bounded_outcome_law != "logit" or request.outcome_bounds is None:
        return None
    low, high = request.outcome_bounds
    observed = data.observed
    at_bound = (data.outcome[observed] <= low) | (data.outcome[observed] >= high)
    return float(np.average(at_bound, weights=data.weights[observed]))


def _is_anchor(strength: float | tuple[float, ...], outcome: float) -> bool:
    """Whether a grid point moves nothing: every treatment strength and the outcome are zero."""
    treatment = strength if isinstance(strength, tuple) else (strength,)
    return outcome == 0.0 and all(value == 0.0 for value in treatment)


def _numeric_strengths(values: Any, role: str) -> tuple[float, ...]:
    try:
        raw = tuple(values)
    except TypeError as error:
        raise TypeError(f"{role} strengths must be a non-empty sequence") from error
    if not raw:
        raise ValueError(f"{role} strengths must not be empty")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) for value in raw):
        raise TypeError(f"{role} strengths must contain only numeric values")
    strengths = tuple(float(value) for value in raw)
    if not all(np.isfinite(strengths)):
        raise ValueError(f"{role} strengths must be finite")
    if len(set(strengths)) != len(strengths):
        raise ValueError(f"{role} strengths must not contain duplicates")
    return strengths


_LATENT_SEED_TAG = 3


def _target_population_fraction(
    request: _ValidatedRequest,
    treatment: np.ndarray[Any, Any],
    weights: np.ndarray[Any, Any],
) -> float:
    """Measure a cell's treatment-group mass within its fixed baseline population."""
    if request.conditioning_code is None:
        return 1.0
    return arm_share(treatment, weights, request.conditioning_code, mask=request.baseline_mask)


def _cell_diagnostics(
    request: _ValidatedRequest,
    latent: np.ndarray[Any, Any],
    treatment: np.ndarray[Any, Any],
    weights: np.ndarray[Any, Any],
) -> tuple[float | None, float]:
    """Measure the two per-cell diagnostics of one treatment vector together.

    The anchor cell and every perturbed cell report the same pair, on the same fixed
    baseline population, and differ only in the treatment vector they are given.

    Parameters
    ----------
    request : _ValidatedRequest
        Validated request holding the fixed baseline population and conditioning arm.
    latent : ndarray
        Shared latent vector drawn for the complete surface.
    treatment : ndarray
        Original or perturbed treatment of one cell.
    weights : ndarray
        Normalized fixed row masses. An unweighted fit supplies a vector of ones.

    Returns
    -------
    tuple of (float or None, float)
        The induced treatment association and the target population fraction.
    """
    return (
        _baseline_treatment_association(request, latent, treatment, weights),
        _target_population_fraction(request, treatment, weights),
    )


def _baseline_treatment_association(
    request: _ValidatedRequest,
    latent: np.ndarray[Any, Any],
    treatment: np.ndarray[Any, Any],
    weights: np.ndarray[Any, Any],
) -> float | None:
    """Report the realised correlation between the latent vector and one treatment.

    The same fixed baseline population is used at the anchor and at every perturbed
    cell. For a binary tail flip, the association depends on the treated fraction. A
    balanced design reaches zero association, where the treatment axis moves the
    estimate by misclassification alone. For a continuous linear perturbation, this is
    the achieved association between ``U`` and ``A'``.

    Parameters
    ----------
    request : _ValidatedRequest
        Validated request holding the fixed baseline population.
    latent : ndarray
        Shared latent vector drawn for the complete surface.
    treatment : ndarray
        Original or perturbed treatment of one cell.
    weights : ndarray
        Normalized fixed row masses. An unweighted fit supplies a vector of ones.

    Returns
    -------
    float or None
        Pearson correlation, or ``None`` when the treatment has zero standard deviation.
    """
    mask = request.baseline_mask & np.isfinite(treatment)
    if request.arm_codes is not None:
        # The swap acts on the rows of the two declared arms, and the association reads
        # the indicator of arm ``a`` among them.
        first, second = request.arm_codes
        mask = mask & ((treatment == first) | (treatment == second))
        return _weighted_correlation(
            latent[mask], (treatment[mask] == first).astype(float), weights[mask]
        )
    return _weighted_correlation(latent[mask], treatment[mask], weights[mask])


def _latent_child_seed(root_seed: int) -> int:
    """Derive the latent-draw seed from a tagged child of the root seed.

    The tag keeps this stream apart from every other child stream built on the same
    root. A plain ``SeedSequence(root_seed).spawn(...)`` reproduces the bootstrap
    replicate seeds in :mod:`cleverly.inference.bootstrap`, and the tagged form in
    :func:`cleverly.validation.refute._generated_child_seeds` uses tags one to four, whose
    spawned children never equal this unspawned draw.  The survival replay's coupling
    uniforms use their own tag (``COUPLING_SEED_TAG``).

    Parameters
    ----------
    root_seed : int
        Seed resolved for the complete operation.

    Returns
    -------
    int
        Seed for the shared latent vector.
    """
    sequence = np.random.SeedSequence([root_seed, _LATENT_SEED_TAG])
    return int(sequence.generate_state(1)[0])


def _draw_latent(
    n: int,
    latent_seed: int,
    cluster: np.ndarray[Any, Any] | None,
    level: Literal["row", "cluster", "mixed"],
    rho: float | None,
) -> np.ndarray[Any, Any]:
    """Draw the shared latent vector at its declared level.

    ``"row"`` draws ``n`` standard normals, the stream every unclustered surface has used.
    ``"cluster"`` draws one standard normal per cluster code and gives it to every row of
    the cluster.  ``"mixed"`` draws the cluster values first and the row values second from
    the same generator, and returns ``sqrt(rho) U_c + sqrt(1 - rho) e``, so each row's
    latent stays standard normal and a flip strength stays a flip probability.

    Parameters
    ----------
    n : int
        The row count.
    latent_seed : int
        The tagged child seed of the latent draw.
    cluster : ndarray or None
        The contiguous cluster code of each row, or ``None`` on an unclustered fit.
    level : {"row", "cluster", "mixed"}
        The declared level.
    rho : float or None
        The intra-cluster correlation of a ``"mixed"`` latent.

    Returns
    -------
    ndarray
        One latent value per row.
    """
    generator = np.random.default_rng(latent_seed)
    if level == "row":
        return generator.normal(size=n)
    assert cluster is not None
    codes = np.asarray(cluster, dtype=int)
    shared = generator.normal(size=int(codes.max()) + 1)[codes]
    if level == "cluster":
        return shared
    assert rho is not None
    return np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * generator.normal(size=n)


def _swap_arms(
    values: np.ndarray[Any, Any], mask: np.ndarray[Any, Any], arms: tuple[float, float]
) -> np.ndarray[Any, Any]:
    """Exchange arms ``a`` and ``b`` on the masked rows, and keep every other arm.

    The pairwise swap of a multi-arm treatment: the binary tail flip applied to the two arms
    of the declared pair.  The mask does not read the arm, so the law is the same whichever
    of the two is named first.
    """
    first, second = arms
    swapped = values.copy()
    swapped[mask & (values == first)] = second
    swapped[mask & (values == second)] = first
    return swapped


def swapped_mechanism(
    values: np.ndarray[Any, Any], strength: float, arms: tuple[int, int]
) -> np.ndarray[Any, Any]:
    r"""The known mechanism of a multi-arm treatment after the pairwise swap.

    The swap mask is independent of :math:`W` and :math:`A` with probability :math:`s`, so
    :math:`g_s(a \mid W) = (1 - s)\, g_0(a \mid W) + s\, g_0(b \mid W)`, the same with
    :math:`a` and :math:`b` exchanged, and every other arm keeps :math:`g_0`.

    Parameters
    ----------
    values : ndarray
        The declared ``(n, K)`` mechanism, one column per arm in code order.
    strength : float
        The swap probability :math:`s`.
    arms : tuple of int
        The column indices of the two swapped arms.

    Returns
    -------
    ndarray
        The ``(n, K)`` mechanism of the swapped treatment.
    """
    declared = np.asarray(values, dtype=float)
    first, second = arms
    out = declared.copy()
    out[:, first] = (1.0 - strength) * declared[:, first] + strength * declared[:, second]
    out[:, second] = (1.0 - strength) * declared[:, second] + strength * declared[:, first]
    return out


def _flip_mask(latent: np.ndarray[Any, Any], strength: float) -> np.ndarray[Any, Any]:
    if strength == 0.0:
        return np.zeros(latent.shape, dtype=bool)
    threshold = -NormalDist().inv_cdf(strength)
    return latent >= threshold


def _flip_binary(values: np.ndarray[Any, Any], mask: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    return np.where(mask, 1.0 - values, values)


def _linear_treatment(
    values: np.ndarray[Any, Any], latent: np.ndarray[Any, Any], strength: float
) -> np.ndarray[Any, Any]:
    """Apply the source-backed continuous treatment perturbation ``A' = A + k_A U``."""
    return values + strength * latent


def _fit_repeat_seeds(result: Any, root_seed: int) -> list[int] | None:
    """The fit's repeat seeds, when the replay runs under the fit's own seed.

    An unseeded fit records the seeds its repeats drew, so its replay reuses them.  An
    explicit seed other than the fit's own redraws them, and so does a fit that recorded none.
    """
    seeds = [repeat.seed for repeat in result.repeats]
    if not seeds or any(seed is None for seed in seeds):
        return None
    own = result.estimator.random_state
    if own is not None and int(own) != root_seed:
        return None
    return [int(seed) for seed in seeds]


def flipped_mechanism(values: np.ndarray[Any, Any], strength: float) -> np.ndarray[Any, Any]:
    r"""The known mechanism of a binary treatment flipped with probability ``strength``.

    The flip mask is :math:`1\{U \ge -\Phi^{-1}(s)\}` for a standard normal :math:`U` drawn
    independently of :math:`W` and :math:`A`, so :math:`P(\text{flip} \mid W, A) = s` and
    :math:`g_s(a \mid W) = (1 - s)\, g_0(a \mid W) + s\, g_0(1 - a \mid W)`.

    Parameters
    ----------
    values : ndarray
        The declared ``(n, 2)`` mechanism, one column per arm in code order.
    strength : float
        The flip probability :math:`s`.

    Returns
    -------
    ndarray
        The ``(n, 2)`` mechanism of the flipped treatment.
    """
    declared = np.asarray(values, dtype=float)
    return (1.0 - strength) * declared + strength * declared[:, ::-1]


def _perturb_treatment(
    values: np.ndarray[Any, Any],
    latent: np.ndarray[Any, Any],
    strength: float,
    family: Literal["binary", "categorical", "continuous"],
    arms: tuple[float, float] | None = None,
) -> np.ndarray[Any, Any]:
    if family == "continuous":
        return _linear_treatment(values, latent, strength)
    if family == "categorical":
        assert arms is not None
        return _swap_arms(values, _flip_mask(latent, strength), arms)
    return _flip_binary(values, _flip_mask(latent, strength))


def _perturb_components(
    data: Any,
    latent: np.ndarray[Any, Any],
    strengths: Mapping[str, float],
    pairs: Mapping[str, tuple[float, float]] | None = None,
) -> np.ndarray[Any, Any]:
    """Perturb each component of a vector treatment through the one shared latent vector.

    A binary component is flipped in the upper latent tail, a categorical component with
    more than two levels swaps its declared pair of levels in that tail, and a dose takes
    ``D' = D + k_D U``, the laws of a one-column treatment.  Every component reads the same
    ``U``, so one simulated common cause reaches every component and the outcome.

    Parameters
    ----------
    data : CausalData
        The fitted data, with a vector treatment.
    latent : ndarray
        The shared latent vector.
    strengths : mapping of str to float
        Each component column's strength.
    pairs : mapping of str to tuple of float, or None
        The level codes ``(a, b)`` that each categorical component with more than two
        levels swaps.

    Returns
    -------
    ndarray
        The ``(n, d)`` perturbed component values, in the data's component order.
    """
    pairs = pairs or {}
    values = np.asarray(data.treatment_components, dtype=float).copy()
    for index, (name, levels) in enumerate(
        zip(data.component_names, data.component_levels, strict=True)
    ):
        family: Literal["binary", "categorical", "continuous"] = (
            "continuous" if not levels else "categorical" if name in pairs else "binary"
        )
        values[:, index] = _perturb_treatment(
            values[:, index], latent, strengths[name], family, pairs.get(name)
        )
    return values


def _component_associations(
    request: _ValidatedRequest,
    latent: np.ndarray[Any, Any],
    data: Any,
    values: np.ndarray[Any, Any],
    columns: tuple[str, ...],
) -> tuple[float | None, ...]:
    """The induced association of each component, in ``columns`` order.

    A component that swaps a declared pair reads the indicator of its arm ``a`` on the
    rows at level ``a`` or ``b``, as a one-column multi-arm treatment does.
    """
    pairs = dict(request.component_pairs)
    weights = data.weights
    out: list[float | None] = []
    for name in columns:
        column = values[:, data.component_names.index(name)]
        mask = request.baseline_mask & np.isfinite(column)
        if name in pairs:
            first, second = pairs[name]
            mask = mask & ((column == first) | (column == second))
            column = (column == first).astype(float)
        out.append(_weighted_correlation(latent[mask], column[mask], weights[mask]))
    return tuple(out)


def _weights_are_constant(weights: np.ndarray[Any, Any]) -> bool:
    """Return whether weighted calculations must preserve the old arithmetic path."""
    return bool(np.allclose(weights, 1.0))


def _weighted_std(values: np.ndarray[Any, Any], weights: np.ndarray[Any, Any]) -> float:
    """Return a population standard deviation under the normalized empirical weights."""
    if _weights_are_constant(weights):
        return float(np.std(values))
    mean = float(np.average(values, weights=weights))
    return float(np.sqrt(np.average(np.square(values - mean), weights=weights)))


def _is_constant_under_weights(values: np.ndarray[Any, Any], weights: np.ndarray[Any, Any]) -> bool:
    """Report whether a covariate takes one value on every row the weights keep.

    A zero weight is legal, and a row that carries no mass calibrates nothing. The
    comparison of distinct values on the positive-weight support is exact, where
    :func:`_weighted_std` leaves a floating-point residual in place of zero.

    Parameters
    ----------
    values : ndarray
        One numeric adjustment column of the analysis data.
    weights : ndarray
        Normalized fixed row masses.

    Returns
    -------
    bool
        ``True`` when the positive-weight rows carry at most one distinct value.
    """
    supported = values[weights > 0.0]
    return bool(supported.size == 0 or np.unique(supported).size <= 1)


def _weighted_correlation(
    left: np.ndarray[Any, Any],
    right: np.ndarray[Any, Any],
    weights: np.ndarray[Any, Any],
) -> float | None:
    """Return correlation under the empirical weight tilt, or ``None`` if undefined."""
    if _weights_are_constant(weights):
        if float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
            return None
        return float(np.corrcoef(left, right)[0, 1])
    left_mean = float(np.average(left, weights=weights))
    right_mean = float(np.average(right, weights=weights))
    left_centered = left - left_mean
    right_centered = right - right_mean
    left_variance = float(np.average(np.square(left_centered), weights=weights))
    right_variance = float(np.average(np.square(right_centered), weights=weights))
    if left_variance == 0.0 or right_variance == 0.0:
        return None
    covariance = float(np.average(left_centered * right_centered, weights=weights))
    correlation = covariance / np.sqrt(left_variance * right_variance)
    return float(np.clip(correlation, -1.0, 1.0))


def _gaussian_outcome(
    values: np.ndarray[Any, Any], latent: np.ndarray[Any, Any], strength: float
) -> np.ndarray[Any, Any]:
    return values - strength * latent


def _logit_outcome(
    values: np.ndarray[Any, Any],
    observed: np.ndarray[Any, Any],
    latent: np.ndarray[Any, Any],
    strength: float,
    bounds: tuple[float, float],
) -> np.ndarray[Any, Any]:
    """Shift a bounded outcome on the logit scale of its declared support.

    ``t = (Y - lo) / (hi - lo)`` and ``t' = expit(logit(t) - k U)``, so ``Y'`` stays inside
    ``[lo, hi]`` and equals ``Y`` at ``k = 0``.  A recorded row at a bound has an infinite
    logit and never moves, and so does a recorded row beyond a bound, which the fit clips.
    """
    if strength == 0.0:
        return values.astype(float).copy()  # exact identity, free of round-trip error
    low, high = bounds
    scaled = (values - low) / (high - low)
    interior = observed & (scaled > 0.0) & (scaled < 1.0)
    out = values.astype(float).copy()
    moved = expit(logit(scaled[interior]) - strength * latent[interior])
    out[interior] = low + (high - low) * moved
    return out


def _normal_score_outcome(
    values: np.ndarray[Any, Any],
    observed: np.ndarray[Any, Any],
    latent: np.ndarray[Any, Any],
    strength: float,
    bounds: tuple[float, float],
) -> np.ndarray[Any, Any]:
    """Shift a bounded outcome on its normal-score scale.

    ``z = Phi^{-1}(rank / (m + 1))`` over the ``m`` recorded outcomes, with average ranks,
    and ``z' = z - k U``.  ``Y' = Q(Phi(z'))``, where ``Q`` interpolates the sorted recorded
    outcomes at the Weibull plotting positions ``i / (m + 1)`` and holds its end values
    outside them.  ``Y'`` is then clipped to the declared bounds, because a recorded outcome
    can lie beyond them where the fit clips it.  The law equals ``Y`` at ``k = 0`` and
    depends on the empirical quantile of the sample.
    """
    from scipy.stats import norm, rankdata

    if strength == 0.0:
        return values.astype(float).copy()  # exact identity, free of round-trip error
    recorded = values[observed].astype(float)
    m = recorded.size
    scores = norm.ppf(rankdata(recorded) / (m + 1.0))
    positions = np.arange(1, m + 1) / (m + 1.0)
    moved = np.interp(norm.cdf(scores - strength * latent[observed]), positions, np.sort(recorded))
    out = values.astype(float).copy()
    out[observed] = np.clip(moved, bounds[0], bounds[1])
    return out


#: The method text of a calibration whose unpenalized logistic fit has no finite solution.
SEPARATION_METHOD = "no finite unpenalized logistic fit (separation); strength not defined"

#: The method text of a binary calibration whose unpenalized fit did not converge.
NONCONVERGENCE_METHOD = "unpenalized logistic fit did not converge; strength not defined"

#: The smallest linear-programme objective, per margin row, that counts as a separating
#: direction.  A non-separated law has optimum zero, and the solver's feasibility tolerance
#: can leave noise of that order in each margin, so the threshold scales with the rows.
_SEPARATION_TOLERANCE = 1e-6

#: The most negative margin a pair outside the restricted programme may show at its solution
#: and still count as satisfied: HiGHS's default primal feasibility tolerance, so the accepted
#: point is as feasible as the solver's own answer on the whole programme.
_MARGIN_FEASIBILITY = 1e-7

#: The fewest margin pairs the restricted separation programme starts with and adds per round.
_SEPARATION_BATCH = 1000

#: Rows per block when a fitted model predicts on a design with one covariate block removed.
_PREDICTION_ROWS = 65_536


def _margin_matrix(
    design: np.ndarray[Any, Any],
    codes: np.ndarray[Any, Any],
    rows: np.ndarray[Any, Any],
    others: np.ndarray[Any, Any],
    n_classes: int,
) -> Any:
    """The sparse margin rows of the pairs ``(rows[j], others[j])`` of the Konis programme.

    The coefficient block of the row's own class gets ``+x_i`` and the block of the other
    class gets ``-x_i``, with ``x_i`` the row with a leading intercept.
    """
    from scipy import sparse

    width = design.shape[1] + 1
    x = np.column_stack((np.ones(rows.size), design[rows]))
    data = np.concatenate((x, -x), axis=1).ravel()
    offsets = np.arange(width)
    columns = np.concatenate(
        (codes[rows, None] * width + offsets, others[:, None] * width + offsets), axis=1
    ).ravel()
    pointer = np.arange(0, 2 * width * rows.size + 1, 2 * width)
    matrix = sparse.csr_array((data, columns, pointer), shape=(rows.size, n_classes * width))
    matrix.sort_indices()
    return matrix


def _classes_separate(design: np.ndarray[Any, Any], target: np.ndarray[Any, Any]) -> bool:
    """Whether some linear rule separates the classes completely or quasi-completely.

    The maximum-likelihood logistic or multinomial fit exists exactly when no such rule
    exists (Albert and Anderson 1984).  The check is the linear programme of Konis (2007),
    written for ``K`` classes: find class coefficients ``b_k``, with an intercept, such that
    ``(b_{y_i} - b_k) . x_i >= 0`` for every row ``i`` and every other class ``k``, and
    maximize the sum of those margins inside the box ``|b| <= 1``.  A positive optimum
    is a direction along which the likelihood rises without bound.

    The programme has one constraint per pair ``(i, k)``, ``n (K - 1)`` in all, so it is
    solved by constraint generation rather than handed to the solver whole.  The objective,
    the sum of every margin row, is ``K S_j - T`` in block ``j``, with ``S_j`` the sum of
    class ``j``'s rows and ``T`` the sum of all rows.  A restricted programme over a subset
    of pairs is a relaxation, so its optimum bounds the whole programme's from above; when
    its solution satisfies every other pair's margin, that solution is feasible for the
    whole programme and therefore optimal for it.  Otherwise the most violated pairs join
    the subset and the programme is solved again.  The subset only grows, so the loop ends,
    and the optimum it returns is the whole programme's: the verdict does not depend on the
    subset.  A restricted optimum already at or below the threshold proves the verdict
    ``False`` without further rounds.  Memory is the subset's sparse rows and ``O(n K)``
    margins, not ``n (K - 1)`` dense rows of width ``K (p + 1)``; in the worst case the subset
    grows to every pair over ``n (K - 1) / batch`` rounds, with the dense programme's nonzeros.

    Parameters
    ----------
    design : ndarray
        The ``(n, p)`` design of the rows that carry weight.
    target : ndarray
        The class of each row.

    Returns
    -------
    bool
        ``True`` when a separating direction exists.

    Raises
    ------
    ValueError
        When ``target`` holds fewer than two classes.
    """
    from scipy import sparse
    from scipy.optimize import linprog

    classes, codes = np.unique(target, return_inverse=True)
    n_classes = classes.size
    if n_classes < 2:
        raise ValueError("the separation check needs at least two classes")
    n, width = design.shape[0], design.shape[1] + 1
    indicator = sparse.csr_array((np.ones(n), (codes, np.arange(n))), shape=(n_classes, n))
    sums = np.column_stack((np.bincount(codes, minlength=n_classes), indicator @ design))
    objective = (n_classes * sums - sums.sum(axis=0)).ravel()
    # Pair j is row j // (K - 1) against the j % (K - 1)-th class other than its own.
    pairs = n * (n_classes - 1)
    pair_rows = np.repeat(np.arange(n), n_classes - 1)
    rank = np.tile(np.arange(n_classes - 1), n)
    pair_others = rank + (rank >= codes[pair_rows])
    batch = max(_SEPARATION_BATCH, 2 * n_classes * width)
    active = np.zeros(pairs, dtype=bool)
    active[np.unique(np.linspace(0, pairs - 1, min(pairs, batch)).astype(np.intp))] = True
    while True:
        chosen = np.flatnonzero(active)
        margins = _margin_matrix(design, codes, pair_rows[chosen], pair_others[chosen], n_classes)
        solved = linprog(
            -objective,
            A_ub=-margins,
            b_ub=np.zeros(chosen.size),
            bounds=(-1.0, 1.0),
            method="highs",
        )
        if solved.status != 0:
            return False
        if -solved.fun <= _SEPARATION_TOLERANCE * pairs:
            # The restricted optimum bounds the whole programme's from above, so the whole
            # programme's optimum is below the threshold too.
            return False
        coefficients = solved.x.reshape(n_classes, width)
        scores = design @ coefficients[:, 1:].T + coefficients[:, 0]
        own = scores[np.arange(n), codes]
        slack = own[pair_rows] - scores[pair_rows, pair_others]
        slack[active] = np.inf
        violated = np.flatnonzero(slack < -_MARGIN_FEASIBILITY)
        if violated.size == 0:
            return bool(-solved.fun > _SEPARATION_TOLERANCE * pairs)
        if violated.size > batch:
            violated = violated[np.argpartition(slack[violated], batch)[:batch]]
        active[violated] = True


@dataclass(frozen=True)
class _BinaryModel:
    """The covariate-independent part of a binary calibration of one target.

    Parameters
    ----------
    model : LogisticRegression or None
        The unpenalized fit, or ``None`` when the strength is not defined.
    baseline : ndarray or None
        The fit's predicted class of each row.
    method : str
        The method text of every row calibrated against this target.
    constant : bool
        Whether the row masses are all equal.
    """

    model: Any
    baseline: np.ndarray[Any, Any] | None
    method: str
    constant: bool


def _binary_model(
    design: np.ndarray[Any, Any],
    target: np.ndarray[Any, Any],
    weights: np.ndarray[Any, Any],
) -> _BinaryModel:
    """Test separation, fit and predict once for one target, for every covariate block.

    Nothing here reads the benchmarked covariate, so the callers build it once per target
    and pass it to :func:`_block_strength` for each covariate.  See
    :func:`_binary_calibration` for the rule.
    """
    constant = _weights_are_constant(weights)
    carried = weights > 0.0
    if bool(np.all(carried)):
        separated = _classes_separate(design, target)
    else:
        separated = _classes_separate(design[carried], target[carried])
    if separated:
        return _BinaryModel(None, None, SEPARATION_METHOD, constant)
    model = logistic_regression(C=np.inf, max_iter=1000)
    if constant:
        model.fit(design, target)
    else:
        model.fit(design, target, sample_weight=weights)
    if int(np.max(model.n_iter_)) >= model.max_iter:
        return _BinaryModel(None, None, NONCONVERGENCE_METHOD, constant)
    method = (
        "unpenalized logistic class-prediction change fraction"
        if np.unique(target).size <= 2
        else "unpenalized multinomial class-prediction change fraction"
    )
    return _BinaryModel(model, model.predict(design), method, constant)


def _block_strength(
    fitted: _BinaryModel,
    design: np.ndarray[Any, Any],
    block: list[int],
    weights: np.ndarray[Any, Any],
) -> tuple[float, str]:
    """The weighted share of rows whose predicted class changes when ``block`` is zeroed.

    The removed design is built and predicted in row blocks, so no full copy is held.
    """
    if fitted.model is None or fitted.baseline is None:
        return float("nan"), fitted.method
    changed = np.empty(design.shape[0], dtype=bool)
    for start in range(0, design.shape[0], _PREDICTION_ROWS):
        stop = min(start + _PREDICTION_ROWS, design.shape[0])
        removed = design[start:stop].copy()
        removed[:, block] = 0.0
        changed[start:stop] = fitted.model.predict(removed) != fitted.baseline[start:stop]
    if fitted.constant:
        return float(np.mean(changed)), fitted.method
    return float(np.average(changed, weights=weights)), fitted.method


def _binary_calibration(
    design: np.ndarray[Any, Any],
    target: np.ndarray[Any, Any],
    block: list[int],
    weights: np.ndarray[Any, Any],
) -> tuple[float, str]:
    """Measure the class-prediction change of removing one covariate block.

    The fit is an unpenalized logistic regression (multinomial on more than two classes)
    of ``target`` on the standardized design.  The strength is the weighted share of rows
    whose predicted class changes when every column of ``block`` is set to its weighted
    mean, which is zero after standardizing.  An unpenalized fit is invariant to the
    parametrization of a categorical covariate, so its block strength does not depend on
    the dropped reference level (hard-stop review F10).  An L2 penalty is not invariant.

    Complete or quasi-complete separation leaves no maximum-likelihood fit, and the
    optimizer can stop at its tolerance with large finite coefficients.  The function
    therefore tests separation directly with :func:`_classes_separate` and reports ``nan``
    with :data:`SEPARATION_METHOD`.  A fit that stops at its iteration limit without
    separation reports ``nan`` with :data:`NONCONVERGENCE_METHOD`.

    Callers that calibrate several covariates against one target build
    :func:`_binary_model` once and call :func:`_block_strength` per covariate, which gives
    the same values.

    Parameters
    ----------
    design : ndarray
        The standardized adjustment design.
    target : ndarray
        The treatment codes or the binary outcome.
    block : list of int
        The design columns of the benchmarked covariate.
    weights : ndarray
        Normalized fixed row masses.

    Returns
    -------
    tuple of (float, str)
        The strength and the method text.
    """
    return _block_strength(_binary_model(design, target, weights), design, block, weights)


def _continuous_calibration(
    covariate: np.ndarray[Any, Any],
    target: np.ndarray[Any, Any],
    weights: np.ndarray[Any, Any],
) -> float:
    correlation = _weighted_correlation(covariate, target, weights)
    if correlation is None:
        return float("nan")
    return correlation * _weighted_std(target, weights)


#: The method text of the Gaussian calibration of one numeric covariate.
_NUMERIC_GAUSSIAN_METHOD = "signed standardized marginal coefficient"
#: The method text of the Gaussian calibration of one categorical covariate's block.
_BLOCK_GAUSSIAN_METHOD = "block multiple correlation times target SD (unsigned)"


def _block_continuous_calibration(
    columns: np.ndarray[Any, Any],
    target: np.ndarray[Any, Any],
    weights: np.ndarray[Any, Any],
) -> float:
    """``R * sd(target)`` for a block, with ``R`` the multiple correlation of the block.

    ``R`` is the square root of the weighted coefficient of determination of an
    unpenalized least-squares fit of ``target`` on the block with an intercept.  A block
    has no sign, so the strength is unsigned.  For a block of one column ``R`` is the
    absolute correlation, so the strength is the absolute numeric strength.
    """
    w = weights / np.sum(weights)
    design = np.column_stack((np.ones(target.size), columns))
    root = np.sqrt(w)
    coefficients, *_ = np.linalg.lstsq(design * root[:, None], target * root, rcond=None)
    fitted = design @ coefficients
    mean = float(np.sum(w * target))
    total = float(np.sum(w * np.square(target - mean)))
    if total == 0.0:
        return float("nan")
    explained = float(np.sum(w * np.square(fitted - mean)))
    return float(np.sqrt(min(max(explained / total, 0.0), 1.0))) * _weighted_std(target, weights)


def _block_columns(data: Any, name: str) -> list[int]:
    """The design columns of one benchmark covariate: itself, or a categorical's indicators."""
    encoding = next((item for item in data.encodings if item.column == name), None)
    if encoding is None:
        return [data.covariate_names.index(name)]
    return [
        data.covariate_names.index(column)
        for column in encoding.generated
        if column in data.covariate_names
    ]


@dataclass(frozen=True)
class _CalibrationTarget:
    """One perturbed variable of the calibration table, prepared once for every covariate.

    Parameters
    ----------
    target : ndarray
        The variable on the rows that record it.
    recorded : ndarray
        Which rows of the fit record it.
    design : ndarray
        The standardized design on those rows.
    weights : ndarray
        The fixed row masses on those rows.
    binary : bool
        Whether the variable is calibrated on the class-prediction scale.
    role : {"treatment", "outcome"}
        The perturbed variable.
    component : str or None
        The treatment component of a vector treatment.
    fitted : _BinaryModel or None
        The covariate-independent binary calibration, when ``binary``.
    """

    target: np.ndarray[Any, Any]
    recorded: np.ndarray[Any, Any]
    design: np.ndarray[Any, Any]
    weights: np.ndarray[Any, Any]
    binary: bool
    role: Literal["treatment", "outcome"]
    component: str | None
    fitted: _BinaryModel | None


def _calibration_target(
    data: Any,
    design: np.ndarray[Any, Any],
    target: np.ndarray[Any, Any],
    binary: bool,
    role: Literal["treatment", "outcome"],
    masked: dict[bytes, np.ndarray[Any, Any]],
    component: str | None = None,
) -> _CalibrationTarget:
    """Prepare one perturbed variable: its recorded rows, and its binary fit when binary.

    A missing outcome or a missing treatment leaves placeholder values on its unrecorded
    rows, so the rows that record ``target`` are the only ones read.  ``masked`` holds one
    design copy per recorded-row mask, which the components of a vector treatment share.
    """
    recorded = np.asarray(data.observed if role == "outcome" else data.treatment_recorded)
    every = bool(np.all(recorded))
    if every or not binary:
        # Only the binary calibration reads the design; a Gaussian row reads its columns.
        rows_design = design
    else:
        key = recorded.tobytes()
        if key not in masked:
            masked[key] = design[recorded]
        rows_design = masked[key]
    rows_target = target if every else target[recorded]
    weights = data.weights if every else data.weights[recorded]
    fitted = _binary_model(rows_design, rows_target, weights) if binary else None
    return _CalibrationTarget(
        rows_target, recorded, rows_design, weights, binary, role, component, fitted
    )


def _calibration_row(
    data: Any, prepared: _CalibrationTarget, name: str, block: list[int]
) -> ObservedConfounderCalibration:
    """One calibration row of one covariate against one prepared perturbed variable."""
    if prepared.binary and prepared.fitted is not None:
        strength, method = _block_strength(
            prepared.fitted, prepared.design, block, prepared.weights
        )
        family: Literal["binomial", "gaussian"] = "binomial"
    else:
        categorical = any(encoding.column == name for encoding in data.encodings)
        columns = data.covariates[:, block]
        if not bool(np.all(prepared.recorded)):
            columns = columns[prepared.recorded]
        if categorical:
            strength = _block_continuous_calibration(columns, prepared.target, prepared.weights)
            method = _BLOCK_GAUSSIAN_METHOD
        else:
            strength = _continuous_calibration(columns[:, 0], prepared.target, prepared.weights)
            method = _NUMERIC_GAUSSIAN_METHOD
        family = "gaussian"
    return ObservedConfounderCalibration(
        covariate=name,
        role=prepared.role,
        family=family,
        strength=strength,
        method=method,
        component=prepared.component,
    )


def _calibrate(result: Any, names: tuple[str, ...]) -> tuple[ObservedConfounderCalibration, ...]:
    if not names:
        return ()
    data = result.data
    if _weights_are_constant(data.weights):
        design = StandardScaler().fit_transform(data.covariates)
    else:
        scaler = StandardScaler().fit(data.covariates, sample_weight=data.weights)
        design = scaler.transform(data.covariates)
    # The separation test, the fit and the baseline prediction of a binary target do not
    # read the benchmarked covariate, so each target is prepared once for every name.
    treatments: list[_CalibrationTarget] = []
    masked: dict[bytes, np.ndarray[Any, Any]] = {}
    if data.treatment_kind == "vector":
        # One treatment row per component, by that component's law.
        for position, (column, levels) in enumerate(
            zip(data.component_names, data.component_levels, strict=True)
        ):
            treatments.append(
                _calibration_target(
                    data,
                    design,
                    data.treatment_components[:, position],
                    bool(levels),
                    "treatment",
                    masked,
                    component=column,
                )
            )
    else:
        treatments.append(
            _calibration_target(
                data,
                design,
                data.treatment,
                not data.is_continuous_treatment,
                "treatment",
                masked,
            )
        )
    outcome = _calibration_target(
        data, design, data.outcome, data.family == "binomial", "outcome", masked
    )
    rows: list[ObservedConfounderCalibration] = []
    for name in names:
        block = _block_columns(data, name)
        rows.extend(_calibration_row(data, prepared, name, block) for prepared in treatments)
        rows.append(_calibration_row(data, outcome, name, block))
    return tuple(rows)


def simulated_confounding(
    result: TMLEResult,
    estimand: str = "ate",
    *,
    grid: ConfounderStrengthGrid,
    benchmark_covariates: tuple[str, ...] = (),
    random_state: int | None = None,
    arm_pair: tuple[Any, Any] | None = None,
    latent_level: Literal["row", "cluster", "mixed"] | None = None,
    latent_rho: float | None = None,
    observation_reads: tuple[str, ...] | None = None,
    bounded_outcome_law: Literal["logit", "normal_score"] | None = None,
    outcome_cause: str | None = None,
) -> SimulatedConfoundingResult:
    """Refit a selected parameter across a simulated common-cause strength grid.

    Parameters
    ----------
    result : TMLEResult
        Replayable backdoor-identified binary-treatment ATE, ATT, ATC, counterfactual
        mean, risk ratio, odds ratio, population attributable contrast, or continuous
        modified-policy fit. Ordinary binary TMLE and ``AdaptiveIPTW`` also support fixed
        regime means and regime contrasts, and ordinary binary TMLE supports incremental
        means and contrasts. Ordinary TMLE also supports
        binary and continuous MSM coefficients under any registered link.
        Baseline strata require estimator support for their targeting. A
        ``ContinuousSurvivalResult`` that holds its estimator and data is replayed in
        continuous time.
    estimand : str
        Parameter alias to report. The free function needs an explicit ``ey1``, ``ey0``,
        or ``ey[...]`` alias for a binary counterfactual mean. Binary ratio fits use
        ``rr`` or ``or``. Population attributable contrasts use ``par`` or ``paf``.
        A continuous fit requires an explicit ``ey_policy[...]`` alias
        of a nonzero-delta policy, an ``ate_policy[...]`` alias, or an ``msm[...]`` coefficient.
        Fixed regimes use ``ey_regime[...]`` or ``ate_regime[...]``.
        An MSM uses ``msm[term]``. Incremental targets use ``ey_ipsi[...]`` or
        ``ate_ipsi[...]``; a multiplier-one mean is refused.
        A conditional target requires its complete reported stratum alias.
        A continuous-time survival fit takes any alias it reports, such as
        ``ate_regimen[1 vs 0, 1 @ t=1]``.
    grid : ConfounderStrengthGrid
        Explicit treatment and outcome perturbation strengths.
    benchmark_covariates : tuple of str
        Numeric observed covariates for optional calibration on the full original population.
    random_state : int or None
        Root seed. ``None`` uses the fitted estimator's seed or draws a recorded seed.
    arm_pair : tuple or None
        The two arm labels ``(a, b)`` that the pairwise swap of a multi-arm treatment
        exchanges.  A two-arm contrast such as ``ate[a vs b]`` declares its pair, so the
        argument is needed only for another parameter of a multi-arm fit, such as an arm
        mean.  ``a`` names the arm whose indicator the induced association reads.
    latent_level : {"row", "cluster", "mixed"} or None
        The level of the latent cause.  A clustered fit must declare it.  ``None`` on an
        unclustered fit means ``"row"``.
    latent_rho : float or None
        The intra-cluster correlation of a ``"mixed"`` latent, strictly between 0 and 1.
    observation_reads : tuple of str or None
        The adjustment covariates that every observation mechanism reads, on a fit with a
        missing outcome or a missing treatment.  Outcome-axis cells need no declaration,
        because the latent is independent of the data.  A cell that moves the treatment
        keeps missing at random only when no mechanism reads the treatment, so such a cell
        needs the declaration.  The surface cannot verify it, and the report states it.
    bounded_outcome_law : {"logit", "normal_score"} or None
        The outcome law on a Gaussian fit whose estimator declares ``q_bounds``.  ``None``
        selects ``"logit"`` there.  ``"logit"`` shifts the logit of the outcome scaled to
        the bounds, and a recorded row at a bound never moves.  ``"normal_score"`` shifts
        the normal score of each recorded outcome and maps it back through the empirical
        quantile, so it depends on the sample, and clips the result to the bounds.  Every
        outcome either law moves lands inside the bounds.
        Any other fit takes ``None`` only.
    outcome_cause : str or None
        On a competing-risk longitudinal or continuous-time survival fit, the cause whose
        hazard the latent shifts, holding every other cause-specific hazard fixed.
        ``None`` shifts the all-cause event of a panel, or every cause-specific
        log-hazard of a continuous-time fit, and keeps the cause shares.  Any other fit
        takes ``None`` only.

    Returns
    -------
    SimulatedConfoundingResult
        Estimate movements on the scale ``movement_scale`` names, the induced treatment
        association of each cell, fixed-weight provenance, and retained cell failures.
        The result has no verdict or sensitivity-adjusted inference.

    See Also
    --------
    ConfounderStrengthGrid : The explicit strength declaration.
    cleverly.sensitivity.omitted_variable_bounds : A non-refit bias-bound analysis.

    Notes
    -----
    Every non-anchor cell refits under the resolved root seed, and the zero-strength anchor
    is the original fit itself. The root seed does not promise identical realised folds, for
    two reasons. First, a refit reuses the repeat seed sequence of the original fit only when
    the root seed equals the seed of that fit. ``random_state=None`` resolves to the seed of
    the fit when the fit declared one. An unseeded fit, or an explicit ``random_state`` other
    than the seed of the fit, gives every non-anchor cell a different sequence, so movement
    near the anchor can carry a fold artifact. Second, treatment-stratified or
    outcome-stratified splitting can change assignments after the surface perturbs that
    variable.

    An ordinary-TMLE fit can declare fixed probability weights. Binary complete-outcome
    collaborative-TMLE and DR-TMLE fits can also declare them. Every replacement and refit
    keeps the normalized weight on its original row. The induced association conditions
    this empirical law on the selected baseline stratum. Numeric calibration uses the full
    original population, or the recorded rows of each target when observations are
    missing. A learned-rule fit keeps the fit's folds, its repeat seeds and each row's realized
    rule in every cell. A fit of the value of the optimal rule keeps the fit's folds and repeat
    seeds and relearns the rule in every cell, with one relearning refit per stored split. Both
    replays cover every alias of the fit, the known regimes beside the rule (frozen at their
    stored densities), the contrasts, each baseline stratum and a level of an intermediate,
    where each cell holds the treatment and every rule at the level; they refuse the
    natural-course value, which is E[Y]. A longitudinal fit and a risk-ratio tilt are refused
    before calibration, a draw, or a refit, and so are the grid stops of ``observation_reads``
    and the intermediate axis.
    Execution and the assessment capability share the same ordered reasons.

    A continuous-time survival fit flips its binary treatment in the latent tail and shifts
    each cause-specific log-hazard by the outcome strength times the latent. Event and
    censoring times are redrawn from the replay's own Cox fits, read as grouped
    proportional-hazards laws, through latent levels drawn given the observed outcome, so a
    zero strength returns the data; the event hazards are read at the observed treatment
    and censoring is redrawn at the perturbed treatment where it changed. Each refit reuses
    the fit's fold plan when the root seed is the fit's own (``refit_folds="original"``).

    All strata share the same full-row latent draw and complete estimator refit. Baseline
    stratum membership stays fixed. ATT and ATC instead recompute their observed-treatment
    membership from each cell's replaced treatment, within the selected baseline population.
    Their movement therefore includes composition changes. Their induced association still
    includes both treatment arms, because treatment is constant within one treatment group.
    Each cell records that group's weighted fraction of its baseline population.

    PAR cells recompute the observed outcome mean minus the reference counterfactual mean.
    PAF cells recompute one minus the reference mean divided by the observed outcome risk.
    Both use estimate differences for movement. PAF keeps negative fractions without a
    log transform or clipping. A zero observed risk leaves a retained failed PAF cell.
    PAR and PAF support ordinary TMLE only. The identified effect's method catalog
    evidences no collaborative score and no reduced-dimension correction for these
    observed-law contrasts, so it offers neither C-TMLE nor DR-TMLE for them.

    A binary fit replays under an estimator whose class declares
    ``simulated_confounding_replay = True``: ``TMLE``, ``CTMLE``, ``DRTMLE`` and
    ``AdaptiveIPTW``.
    Binary ordinary TMLE and ``AdaptiveIPTW`` support a fixed regime of any class whose
    density is declared known, such as Static, Rule, and Stochastic. ``AdaptiveIPTW`` fits no
    MSM, so its MSM request is redirected to TMLE. The operation validates declared policy
    arrays against every stored cross-fitting draw and freezes those arrays on the original
    baseline rows.
    MSMs support every link registered in ``cleverly.msm.LINKS`` for binary and
    continuous treatments. Grid designs and raw projection weights stay fixed. Continuous MSMs
    reevaluate the declared deterministic functions at each perturbed observed dose;
    the estimator rebuilds observed weights and the integration-support mask.
    Coefficient movement is a difference on the stored coefficient scale, including
    log and logit coefficients. The operation does not exponentiate that difference.

    Incremental means and contrasts keep their odds multipliers, names, and reference.
    Complete refits rebuild intervention densities from the refitted treatment mechanism
    and retain its targeting contribution. Movement includes this intervention change.
    A multiplier-one mean is the natural course and is refused before a draw; contrasts
    against that reference remain supported. A multi-arm incremental target swaps the
    declared ``arm_pair``. All these extensions use exact ordinary TMLE only, and each
    accepts a baseline stratum.

    Each cell reports ``induced_treatment_association``. It is the correlation between the
    shared latent vector and the treatment of that cell. For binary treatment, the flip is
    non-differential misclassification. Its induced association depends on the treated
    fraction. A balanced design reports an association near zero. For continuous
    treatment, the operation applies ``A' = A + k_A U`` and reports the correlation that
    linear perturbation achieves on the analysis data. That association grows with the
    treatment strength by construction, so it is not on its own evidence of confounding.
    A confounding path also needs the latent vector in the outcome, which happens only at
    a nonzero outcome strength. A cell whose outcome strength is zero therefore has no
    confounding path, whatever its association, and its movement reports dose perturbation
    alone.

    The zero treatment-strength column carries no confounding path either, because the
    latent vector never reaches the treatment there. For a Gaussian outcome that column
    reports the level shift ``Y' = Y - k_Y U`` alone. The level shift largely cancels in
    an ``ate_policy`` contrast. A policy mean keeps it, so read the zero treatment-strength
    column of an ``ey_policy`` surface as an artifact of the outcome law.

    A zero-delta shift is the natural course, its policy mean is ``E[Y]``, and it has no
    counterfactual treatment dependence. ``simulated_confounding`` refuses that mean before
    it draws the latent vector. It still accepts an ``ate_policy`` contrast that uses the
    natural course as its reference. The same refusal applies to ``NaturalCourseMean``.
    PAR and PAF retain counterfactual treatment dependence through their reference intervention.
    """
    refuse_augmented_trial(result, "simulated_confounding", "bound")
    if type(grid) is not ConfounderStrengthGrid:
        raise TypeError("grid must be an exact ConfounderStrengthGrid declaration")
    if getattr(result, "assessment_family", None) == CONTINUOUS_SURVIVAL_FAMILY:
        from ._simulated_confounding_continuous import (
            continuous_surface,
            validate_continuous_request,
        )

        continuous = validate_continuous_request(
            result,
            estimand,
            grid,
            benchmark_covariates,
            arm_pair=arm_pair,
            latent_level=latent_level,
            latent_rho=latent_rho,
            observation_reads=observation_reads,
            bounded_outcome_law=bounded_outcome_law,
            outcome_cause=outcome_cause,
        )
        return continuous_surface(result, estimand, grid, continuous, random_state)
    if getattr(result, "assessment_family", None) == "longitudinal":
        from ._simulated_confounding_longitudinal import (
            longitudinal_surface,
            validate_longitudinal_request,
        )

        longitudinal = validate_longitudinal_request(
            result,
            estimand,
            grid,
            benchmark_covariates,
            arm_pair=arm_pair,
            latent_level=latent_level,
            latent_rho=latent_rho,
            observation_reads=observation_reads,
            bounded_outcome_law=bounded_outcome_law,
            outcome_cause=outcome_cause,
        )
        return longitudinal_surface(result, estimand, grid, longitudinal, random_state)
    if outcome_cause is not None:
        raise ValueError(
            "outcome_cause names a cause of a competing-risk longitudinal fit, and this is a "
            "point-treatment fit"
        )
    request = _validate_request(
        result,
        estimand,
        grid,
        benchmark_covariates,
        arm_pair=arm_pair,
        latent_level=latent_level,
        latent_rho=latent_rho,
        observation_reads=observation_reads,
        bounded_outcome_law=bounded_outcome_law,
    )
    calibrations = _calibrate(result, request.calibration_names)
    root_seed = resolve_assessment_seed(result, random_state)
    # Every non-anchor cell refits under the root seed, not a spawned child. Same convention
    # as ``cleverly.validation.refute`` and ``cleverly.sensitivity.omitted_variable``. This
    # does not freeze the realised folds. ``TMLE.refit`` reuses the estimator's own repeat
    # seed sequence only when the seed it receives equals ``estimator.random_state``, so an
    # unseeded fit or an explicit ``random_state`` other than the seed of the fit displaces
    # every non-anchor cell by pure fold noise. A perturbed treatment or outcome that supplies
    # a stratification variable moves the folds as well. The latent draw keeps its own tagged
    # child seed, so it stays independent of the splits.
    refit_seed = root_seed
    # Every learned-rule replay, frozen or relearning (X11 (o), (f3)), keeps the fit's folds
    # and also its own repeat seeds, so a stochastic learner draws the original learner seeds
    # and a cell moves only through its perturbed table (and, on a relearning replay, the
    # rules that table teaches).  An explicit random_state other than the fit's own seed
    # redraws them, as on a longitudinal fit.
    frozen_seeds = (
        _fit_repeat_seeds(result, root_seed) if request.frozen_folds is not None else None
    )
    latent_seed = _latent_child_seed(root_seed)
    latent = _draw_latent(
        result.data.n,
        latent_seed,
        result.data.cluster,
        request.latent_level,
        request.latent_rho,
    )
    original_parameter = result[estimand]
    original = float(original_parameter.psi)
    original_inference = original_parameter.inference_value
    cells: list[SimulatedConfoundingCell] = []

    data = result.data
    columns = grid.components

    def diagnostics(values: np.ndarray[Any, Any]) -> tuple[Any, float]:
        """The cell's association and population fraction, per component on a vector."""
        if columns:
            return _component_associations(request, latent, data, values, columns), 1.0
        return _cell_diagnostics(request, latent, values, data.weights)

    observed = np.asarray(data.treatment_components if columns else data.treatment, dtype=float)
    carries_intermediate = data.intermediate is not None

    def intermediate_fields(values: np.ndarray[Any, Any] | None, strength: float) -> Any:
        """The intermediate strength and association of a controlled-direct-effect cell."""
        if not carries_intermediate or values is None:
            return {"intermediate_strength": strength if carries_intermediate else None}
        keep = request.baseline_mask & np.isfinite(values)
        return {
            "intermediate_strength": strength,
            "induced_intermediate_association": _weighted_correlation(
                latent[keep], values[keep], data.weights[keep]
            ),
        }

    def outcome_fields(values: np.ndarray[Any, Any] | None) -> Any:
        """The induced outcome association of a cell on a bounded-outcome fit."""
        if request.bounded_outcome_law is None or values is None:
            return {}
        keep = request.baseline_mask & data.observed
        return {
            "induced_outcome_association": _weighted_correlation(
                latent[keep], values[keep], data.weights[keep]
            )
        }

    for cell_index, (treatment_strength, intermediate_strength, outcome_strength) in enumerate(
        product(grid.treatment_points, grid.intermediate, grid.outcome)
    ):
        if _is_anchor(treatment_strength, outcome_strength) and intermediate_strength == 0.0:
            anchor_association, anchor_fraction = diagnostics(observed)
            cells.append(
                SimulatedConfoundingCell(
                    treatment_strength=treatment_strength,
                    outcome_strength=outcome_strength,
                    estimate=original,
                    displacement=0.0,
                    induced_treatment_association=anchor_association,
                    target_population_fraction=anchor_fraction,
                    **intermediate_fields(data.intermediate, 0.0),
                    **outcome_fields(data.outcome),
                )
            )
            continue
        # A cell reports the association of the treatment the surface built for it, even
        # when the cell later fails.  An arm-loss cell reaches the zero-variance guard and
        # reports ``None``, because a constant treatment has no correlation.
        association: Any = None
        population_fraction: float | None = None
        intermediate: np.ndarray[Any, Any] | None = None
        outcome: np.ndarray[Any, Any] | None = None
        try:
            if isinstance(treatment_strength, tuple):
                treatment = _perturb_components(
                    data,
                    latent,
                    dict(zip(columns, treatment_strength, strict=True)),
                    dict(request.component_pairs),
                )
            else:
                treatment = _perturb_treatment(
                    data.treatment,
                    latent,
                    treatment_strength,
                    request.treatment_family,  # type: ignore[arg-type]
                    request.arm_codes,
                )
            association, population_fraction = diagnostics(treatment)
            replacement = result.data.with_treatment(treatment)
            if (
                result.data.known_treatment is not None
                and replacement.known_treatment is None
                and not isinstance(treatment_strength, tuple)
            ):
                # A zero-strength axis keeps the treatment, and with it the declaration.
                # The latent value is independent of the weights given (A, W), so the
                # flip of the tilted mechanism is the tilt of the flipped one, and the
                # declaration keeps its reading.
                declared = result.data.known_treatment.values
                replacement = replacement.with_known_mechanism(
                    flipped_mechanism(declared, treatment_strength)
                    if request.arm_codes is None
                    else swapped_mechanism(
                        declared,
                        treatment_strength,
                        (int(request.arm_codes[0]), int(request.arm_codes[1])),
                    ),
                    mechanism_law=result.data.known_treatment.law,
                )
            if request.bounded_outcome_law == "logit":
                assert request.outcome_bounds is not None
                outcome = _logit_outcome(
                    data.outcome, data.observed, latent, outcome_strength, request.outcome_bounds
                )
            elif request.bounded_outcome_law == "normal_score":
                assert request.outcome_bounds is not None
                outcome = _normal_score_outcome(
                    data.outcome, data.observed, latent, outcome_strength, request.outcome_bounds
                )
            elif result.data.family == "gaussian":
                outcome = _gaussian_outcome(result.data.outcome, latent, outcome_strength)
            else:
                outcome = _flip_binary(result.data.outcome, _flip_mask(latent, outcome_strength))
            # The law acts on recorded outcomes; an unrecorded row keeps its placeholder.
            outcome = np.where(result.data.observed, outcome, result.data.outcome)
            replacement = replacement.with_outcome(
                outcome,
                family=result.data.family,
                name="simulated-confounding outcome",
            )
            if data.intermediate is not None:
                # The DoWhy tail flip at the intermediate node, with the treatment held.
                intermediate = _flip_binary(
                    data.intermediate, _flip_mask(latent, intermediate_strength)
                )
                replacement = replace(replacement, intermediate=intermediate)
            refitted = request.estimator.refit(
                replacement,
                intermediate_value=result.intermediate_value,
                random_state=refit_seed,
                **(
                    {}
                    if request.frozen_folds is None
                    else {"frozen_folds": list(request.frozen_folds)}
                ),
                **({} if frozen_seeds is None else {"frozen_seeds": frozen_seeds}),
            )
            # ``inference.influence.median_estimates`` drops a name that is absent from any
            # draw, so ``refitted[estimand]`` would raise "was not requested" for an estimand
            # this cell did request.  Retain the true reason instead.
            if result.n_repeats > 1 and estimand not in refitted.estimates:
                raise ValueError(
                    f"{estimand!r} is missing from at least one of the {result.n_repeats} "
                    "cross-fitting draws of this cell, so the median report omits it"
                )
            refitted_parameter = refitted[estimand]
            estimate = float(refitted_parameter.psi)
            cells.append(
                SimulatedConfoundingCell(
                    treatment_strength=treatment_strength,
                    outcome_strength=outcome_strength,
                    estimate=estimate,
                    displacement=refitted_parameter.inference_value - original_inference,
                    induced_treatment_association=association,
                    target_population_fraction=population_fraction,
                    **intermediate_fields(intermediate, intermediate_strength),
                    **outcome_fields(outcome),
                )
            )
        except Exception as error:
            cells.append(
                SimulatedConfoundingCell(
                    treatment_strength=treatment_strength,
                    outcome_strength=outcome_strength,
                    estimate=None,
                    displacement=None,
                    induced_treatment_association=association,
                    target_population_fraction=population_fraction,
                    **intermediate_fields(intermediate, intermediate_strength),
                    **outcome_fields(outcome),
                    targeting_failure=(
                        error.record if isinstance(error, TargetingSafetyError) else None
                    ),
                    failure=ReplicationFailure(
                        replicate=cell_index,
                        seed=root_seed,
                        error_type=type(error).__name__,
                        message=str(error),
                    ),
                )
            )

    return SimulatedConfoundingResult(
        estimand=estimand,
        original_estimate=original,
        movement_scale=request.movement_scale,
        scale=str(original_parameter.scale),
        grid=grid,
        cells=tuple(cells),
        calibrations=calibrations,
        root_seed=root_seed,
        latent_seed=latent_seed,
        refit_seed=refit_seed,
        n_repeats=result.n_repeats,
        repeat_aggregation="coordinatewise_median",
        treatment_family=request.treatment_family,
        outcome_family=result.data.family,
        treatment_law=(
            "Treatment is flipped in the declared upper latent-normal tail."
            if request.treatment_family == "binary"
            else "Arms {!r} and {!r} are exchanged in the declared upper latent-normal tail; "
            "every other arm keeps its rows.".format(*_pair_labels(result.data, request))
            if request.treatment_family == "categorical"
            else "Each binary component is flipped in the declared upper latent-normal tail, "
            "and each dose adds signed strength times the shared latent value. Every "
            "component reads the same latent value."
            if request.treatment_family == "vector"
            else "Continuous treatment adds signed strength times the shared latent value."
        ),
        outcome_law=_outcome_law_text(request.bounded_outcome_law, result.data.family),
        weight_report=result.data.weight_report(),
        known_mechanism_carried=result.data.known_treatment is not None,
        tilt_estimated=(
            result.data.known_treatment is not None and not divides_by_declaration(result.data)
        ),
        treatment_components=columns,
        component_kinds=tuple(
            "binary" if data.component_levels[data.component_names.index(name)] else "dose"
            for name in columns
        ),
        arm_pair=(
            None
            if request.arm_codes is None and not request.component_pairs
            else _pair_labels(result.data, request)
        ),
        latent_level=request.latent_level,
        latent_rho=request.latent_rho,
        n_clusters=(
            None if result.data.cluster is None else int(np.unique(result.data.cluster).size)
        ),
        weights_estimated=result.data.declares_estimated_weights,
        missing_observations=_missing_observations(result.data),
        observation_reads=request.observation_reads,
        intermediate_name=result.data.intermediate_name if carries_intermediate else None,
        intermediate_value=result.intermediate_value,
        intermediate_label=(
            result.data.intermediate_label(result.intermediate_value)
            if carries_intermediate and result.intermediate_value is not None
            else None
        ),
        bounded_outcome_law=request.bounded_outcome_law,
        outcome_bounds=request.outcome_bounds,
        bounded_share=_bounded_share(data, request),
        backend=result.data.backend,
        stratum=request.stratum,
        strata_names=() if request.stratum is None else result.data.strata_names,
        population="baseline" if request.conditioning_code is None else "perturbed_treatment_group",
        conditioning_arm=(
            None
            if request.conditioning_code is None
            else result.data.arm_label(request.conditioning_code)
        ),
        rule_replay=request.rule_replay,
    )
