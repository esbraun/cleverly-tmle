"""The builders of the support rows, and what two families or more share."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

from .._support import (
    KEY_AXES,
    Descriptor,
    Kind,
    MeasuredTarget,
    SupportKey,
    SupportRow,
    Target,
    TargetInterval,
    TargetStatistic,
)

BINARY: Final[tuple[str, ...]] = ("binomial",)


CONTINUOUS: Final[tuple[str, ...]] = ("gaussian", "unbounded")


BOUNDED: Final[tuple[str, ...]] = ("gaussian", "bounded")


_WALD: Final[frozenset[Kind]] = frozenset({"point", "wald"})


_WALD_T: Final[frozenset[Kind]] = frozenset({"point", "wald_t"})


_POINT: Final[frozenset[Kind]] = frozenset({"point"})


def default_options(engine: str) -> dict[str, Any]:
    """The options a support row of ``engine`` carries in its key unless it overrides them.

    For ``"tmle"`` and ``"collaborative_tmle"`` these are the options of a default fit.  For
    ``"drtmle"`` they differ from a default fit in one option.  The key names
    ``reduced_crossfit="pooled"``, which :func:`cleverly._support.point_key` records for
    every fit that runs the in-sample or unguarded path, and which the stacked rows ``D01``
    to ``D03`` measured against R ``drtmle``.  A default cross-fitted ``DRTMLE`` fit runs
    ``"foldwise"``, and only a row that overrides ``reduced_crossfit`` covers it.

    A row that uses the logistic outcome bound omits ``submodel_alpha`` for the measured
    value 0.9995. Other measured bounds must be explicit. Paths that never use the
    bound omit it at every setting.

    Parameters
    ----------
    engine : str
        ``"tmle"``, ``"drtmle"``, ``"collaborative_tmle"`` or ``"adaptive_iptw"``.

    Returns
    -------
    dict of str to Any
        The option names and values of :func:`cleverly._support.point_key`.
    """
    options: dict[str, Any] = {
        "fluctuation": "logistic",
        "targeting": "iterative",
        "target_weights": False,
        "stopping": "relative",
        "step_bound": "none",
        "iterate": "last",
        "outcome_by_arm": False,
        "conditional_form": "arm_mean",
        "patience": False,
        "treatment_adjustment": False,
    }
    if engine == "drtmle":
        options |= {
            "guard": ("Q", "g"),
            "reduction": "univariate",
            "reduced_crossfit": "pooled",
            "update_order": "drtmle",
            "randomized": False,
            "evaluation": False,
        }
    if engine == "adaptive_iptw":
        options |= {
            "form": "targeted",
            "mechanism_learner": "estimated",
            "reduced_learner": "selecting",
        }
    return options


def _arm_measured(
    levels: Sequence[int] = (),
    differences: Sequence[tuple[int, int]] = (),
    ratios: Sequence[tuple[int, int]] = (),
) -> tuple[MeasuredTarget, ...]:
    """The measured targets of a point row, by arm code.

    A code is the arm's position in the sorted labels of the treatment. ``ratios`` declares the
    risk ratio and the odds ratio of each pair. The order of a pair carries no information,
    because a reversed comparison is the same evidence.
    """
    pairs: tuple[tuple[TargetStatistic, Sequence[tuple[int, int]]], ...] = (
        ("difference", differences),
        ("risk_ratio", ratios),
        ("odds_ratio", ratios),
    )
    return (
        *(MeasuredTarget("level", (str(code),), None) for code in levels),
        *(
            MeasuredTarget(statistic, (str(first), str(second)), None)
            for statistic, members in pairs
            for first, second in members
        ),
    )


def point_row(
    row_id: str,
    evidence: Sequence[str],
    *,
    families: Iterable[str],
    outcome: tuple[str, ...] = BINARY,
    missing: tuple[str, ...] = ("complete",),
    treatment: tuple[str, ...] = ("binary",),
    weighting: str = "none",
    splitting: tuple[str, ...] = ("in_sample",),
    dependence: str = "iid",
    qualifiers: Iterable[str] = (),
    options: Mapping[str, Any] | None = None,
    engine: tuple[str, ...] = ("tmle",),
    kinds: frozenset[Kind] = _WALD,
    cells: Sequence[str] = (),
    limits: Sequence[str] = (),
    derivative_target: Literal["binary", "multi_arm"] | None = None,
    tilt_ratio: float | None = None,
    targets: tuple[MeasuredTarget, ...] | None = None,
) -> SupportRow:
    """One support row of a point-treatment estimator, with the defaults of an ordinary fit.

    Parameters
    ----------
    row_id : str
        The row id.
    evidence : sequence of str
        The registered study slugs.
    families : iterable of str
        The target families the row covers, as ``P1`` to ``P14``.
    outcome : tuple of str, default BINARY
        The outcome axis of :class:`~cleverly._support.SupportKey`.
    missing : tuple of str, default ("complete",)
        The missing-data axis.
    treatment : tuple of str, default ("binary",)
        The treatment axis.
    weighting : str, default "none"
        The weighting axis.
    splitting : tuple of str, default ("in_sample",)
        The splitting axis.
    dependence : str, default "iid"
        The dependence axis.
    qualifiers : iterable of str, default ()
        ``strata``, ``known_mechanism`` and ``tilted_mechanism``.
    options : mapping of str to Any or None, default None
        Overrides of :func:`default_options`.
    engine : tuple of str, default ("tmle",)
        The engine axis.
    kinds : frozenset of str, default Wald
        A Wald row covering ``P1`` and ``P2`` also lists ``derived``. This is a necessary
        condition. The result must match a measured target and interval procedure too.
    cells : sequence of str, default ()
        The licensing study cells.
    limits : sequence of str, default ()
        The stated limits of the row.
    derivative_target : str or None, default None
        The derivative study design when the families describe a mixed report.
    tilt_ratio : float or None, default None
        The largest odds-tilt factor ratio the row's study measured, on a row of incremental
        tilts (X157-F3), and ``None`` on every other row.
    targets : tuple of MeasuredTarget or None, default None
        The arm functionals the row's studies scored (:func:`_arm_measured`), or ``None`` when
        the row does not declare them.

    Returns
    -------
    SupportRow
        The row.
    """
    merged = default_options(engine[0]) | dict(options or {})
    if tilt_ratio is not None:
        merged["tilt_ratio"] = float(tilt_ratio)
    key = SupportKey(
        kind="point",
        engine=engine,
        family=frozenset(families),
        outcome=outcome,
        missing=missing,
        treatment=treatment,
        weighting=weighting,
        splitting=splitting,
        dependence=dependence,
        qualifiers=frozenset(qualifiers),
        options=tuple(sorted(merged.items())),
    )
    if derivative_target is None and {"P1", "P2"} <= key.family and kinds & {"wald", "wald_t"}:
        kinds = kinds | {"derived"}
    return SupportRow(
        row_id,
        key,
        kinds,
        tuple(evidence),
        tuple(cells),
        None,
        tuple(limits),
        targets=targets,
        derivative_target=derivative_target,
    )


def rows_over(
    base: SupportRow, axis: str, values: Mapping[str, Any], *, evidence: Sequence[str] | None = None
) -> tuple[SupportRow, ...]:
    """Expand one row over the values of one axis.

    Each value becomes its own row, so a case has to exist for each one.

    Parameters
    ----------
    base : SupportRow
        The row to expand.
    axis : str
        An axis of :class:`~cleverly._support.SupportKey`, other than ``family``.
    values : mapping of str to Any
        The row-id suffix and the axis value of each expanded row.
    evidence : sequence of str or None, default None
        Evidence of the expanded rows. ``None`` keeps the base evidence.

    Returns
    -------
    tuple of SupportRow
        One row per value, with the id ``<base id>.<suffix>``.

    Raises
    ------
    ValueError
        When ``axis`` is not an axis of the key, or is ``family``.
    """
    if axis not in KEY_AXES or axis == "family":
        raise ValueError(f"cannot expand a row over {axis!r}")
    return tuple(
        replace(
            base,
            id=f"{base.id}.{suffix}",
            key=replace(base.key, **{axis: value}),
            evidence=base.evidence if evidence is None else tuple(evidence),
        )
        for suffix, value in values.items()
    )


def merge_rows(row_id: str, *rows: SupportRow) -> SupportRow:
    """Merge rows whose keys differ only in family into one row.

    Two rows that cover the same fit would both match it, so rows of one configuration are
    one row. The merged row covers the union of the families, and names every study and cell.

    Parameters
    ----------
    row_id : str
        The id of the merged row.
    *rows : SupportRow
        The rows to merge. They agree on every axis except the family.

    Returns
    -------
    SupportRow
        The merged row.

    Raises
    ------
    ValueError
        When the rows differ on an axis other than the family.
    """
    first = rows[0]
    for other in rows[1:]:
        if replace(other.key, family=first.key.family) != first.key:
            raise ValueError(f"rows {first.id} and {other.id} differ on more than the family")

    def joined(field: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item for row in rows for item in getattr(row, field)))

    families = frozenset().union(*(row.key.family for row in rows))
    kinds = frozenset().union(*(row.kinds for row in rows))
    # A kind that only some rows list covers the families of those rows alone.
    kind_families = []
    for kind in sorted(kinds):
        covered: frozenset[str] = frozenset().union(
            *(
                dict(row.kind_families).get(kind, row.key.family)
                for row in rows
                if kind in row.kinds
            )
        )
        if covered != families:
            kind_families.append((kind, covered))
    return SupportRow(
        row_id,
        replace(first.key, family=families),
        kinds,
        joined("evidence"),
        joined("cells"),
        None,
        joined("limits"),
        kind_families=tuple(kind_families),
    )


def _merged(
    rows: Sequence[SupportRow], groups: Mapping[str, Sequence[str]]
) -> tuple[SupportRow, ...]:
    """Replace each group of rows by its merge, at the place of the group's first row."""
    by_id = {row.id: row for row in rows}
    grouped = {member for members in groups.values() for member in members}
    merged = {
        members[0]: merge_rows(new_id, *(by_id[m] for m in members))
        for new_id, members in groups.items()
    }
    return tuple(merged.get(row.id, row) for row in rows if row.id not in grouped - merged.keys())


def _ctmle(strategy: str, design: str = "None") -> tuple[str, ...]:
    return ("collaborative_tmle", strategy, design)


@dataclass(frozen=True)
class RatioCell:
    """One study of pointwise log ratios of arm means.

    Parameters
    ----------
    study : str
        Study slug.
    cell : str
        Row cell identifying the measured design.
    engine : str
        Estimator family. The row key also checks the full engine and its options.
    stacked : bool
        Whether the study stacked out-of-fold estimates.
    arms : int
        Number of treatment levels.
    reference : int
        Code of the reference arm in the fitted order.
    repeats : int
        Number of splits combined on the log scale.
    folds : int or None
        Required fold count where the procedure specifies it.
    kinds : tuple of str
        Ratios whose intervals were scored.
    procedure : str
        Study name for the scored interval.
    """

    study: str
    cell: str
    engine: str = "tmle"
    stacked: bool = False
    arms: int = 2
    reference: int = 0
    repeats: int = 1
    folds: int | None = None
    kinds: tuple[str, ...] = ("rr", "or")
    procedure: str = "plugin"


def declares_point_ratio(row: SupportRow, kind: str, top: float, bottom: float) -> bool:
    """Whether a point row that declares its targets lists this ratio of two arm codes."""
    pair = Target(
        "risk_ratio" if kind == "rr" else "odds_ratio", (str(int(top)), str(int(bottom))), None
    )
    return any(item.covers(pair, "wald") for item in row.targets or ())


def _band(study: str, setting: str) -> str:
    return f"{study}:simultaneous_coverage/{setting}__simultaneous_band"


def _t_band(study: str, setting: str) -> str:
    return f"{study}:simultaneous_coverage/{setting}__t_band"


#: The study whose cells license the ``wald_policy`` kind (``variance="policy_weighted"``).
POLICY_STUDY: Final[str] = "mtp-policy-variance"


def _policy(cell: str) -> str:
    return f"{POLICY_STUDY}:{cell}"


#: The condition every ``wald_policy`` licence states (Fix-5 plan, section 3.3). The key cannot
#: tell an exact ratio from a learned one, so the note carries the condition.
_POLICY_CONDITION = (
    "validated with an exact or known ratio; with a learned ratio the outcome model must be "
    "consistent"
)


# The point rows of the X76 option studies, one function per part, each registered from its
# committed run: a declared stopping rule (T52), outcome_by_arm=True (T53), patience= on the
# greedy path (C12) and treatment_adjustment= (T54).
#: The limit every ``T52`` and ``G55`` row states first: what the interval is under a rule.
_RULE_INTERVAL_LIMIT = (
    "Under a declared stopping rule the interval adds the remaining score to its half-width, "
    "psi +/- (z se + |r_n|). The plain interval of the same fit has no level guarantee: where "
    "the rule binds hard it covers 0.837 and the widened one 0.977 (study "
    "option-stopping-point, cells residual_necessity, every threshold times 8). The bootstrap "
    "is refused under a rule, and a step bound or iterate='best' under a rule is not covered."
)


def _rule_newton_limit(largest: str) -> str:
    """The limit of a row whose cells read the Newton walk (plan 3.2, design review S2).

    ``largest`` is the largest absolute residual of the row's cell over its draws, in SE units.
    """
    return (
        f"On the Newton walk the rule leaves a residual of at most {largest} SE, and no draw "
        "reaches 0.01 SE (cells residual_witness), so these cells measure an estimator "
        "indistinguishable from the default: their coverage and SE ratio equal the relative "
        "fit's on the same draws."
    )


_RULE_LABELS = {"scaled_var": "sv", "sample_size": "ss"}


_LONG_WALD: Final[frozenset[Kind]] = frozenset({"point", "wald"})


_LONG_BAND: Final[frozenset[Kind]] = frozenset({"point", "wald", "band"})


_LONG_T: Final[frozenset[Kind]] = frozenset({"point", "wald_t"})


_LONG_DERIVED: Final[frozenset[Kind]] = frozenset({"point", "wald", "derived"})


@dataclass(frozen=True)
class _RestrictedCalibration:
    """A measured restricted mean on a unit grid, with arms in study order."""

    evidence: str
    cell: str
    grid: tuple[int, ...]
    arms: tuple[int, ...]
    horizon: int = 5


_TWO: Final[tuple[str, ...]] = ("2", "2")


_OUTCOME_KINDS: Final[frozenset[str]] = frozenset(
    {"end_of_study", "survival", "competing", "repeated"}
)


def _x33_options(
    *,
    node_bounds: bool = False,
    hazard_pooling: str = "node",
    ratio_trim: bool = False,
    markov_order: bool = False,
    dose_atoms: bool = False,
    tuned_cap: bool = False,
    tuned_atoms: bool = False,
    fitted_policy: bool = False,
    stopping: str = "relative",
    step_bound: str = "none",
    iterate: str = "last",
    later_covariates: bool = False,
) -> tuple[tuple[str, Any], ...]:
    """The fitting options of a longitudinal key that change the fit's arithmetic.

    The defaults are those of a fit that declares none of them, in the order
    :func:`cleverly._support.longitudinal_key` records them. Only the ``mtp-tuning`` rows
    (``G41``) declare a cap tuned on the data, and only the ``hazard-time-varying`` and
    ``hazard-time-varying-multinode`` rows (``G63``) a hazard fit with covariates after
    baseline.
    """
    return (
        ("node_bounds", node_bounds),
        ("hazard_pooling", hazard_pooling),
        ("ratio_trim", ratio_trim),
        ("markov_order", markov_order),
        ("dose_atoms", dose_atoms),
        ("tuned_cap", tuned_cap),
        ("tuned_atoms", tuned_atoms),
        ("fitted_policy", fitted_policy),
        ("stopping", stopping),
        ("step_bound", step_bound),
        ("iterate", iterate),
        ("later_covariates", later_covariates),
    )


def long_row(
    row_id: str,
    evidence: Sequence[str],
    *,
    outcome_kind: str = "end_of_study",
    regimens: Iterable[str] = ("static",),
    msm: bool = False,
    held: bool = False,
    outcome: tuple[str, ...] = BINARY,
    missing: tuple[str, ...] = ("censoring",),
    treatment: tuple[str, ...] = _TWO,
    weighting: str = "none",
    splitting: tuple[str, ...] = ("in_sample",),
    dependence: str = "iid",
    qualifiers: Iterable[str] = (),
    engine: str | tuple[str, ...] = "tmle",
    normalization: str | None = None,
    survival_model: str = "iterated_mean",
    targeting: str = "iterative",
    isotonic: bool = False,
    ratio: str = "density",
    node_bounds: bool = False,
    hazard_pooling: str = "node",
    tuned_cap: bool = False,
    tuned_atoms: bool = False,
    fitted_policy: bool = False,
    ratio_trim: bool = False,
    markov_order: bool = False,
    dose_atoms: bool = False,
    stopping: str = "relative",
    step_bound: str = "none",
    iterate: str = "last",
    later_covariates: bool = False,
    density_learner_family: str | None = None,
    density_learner: str | None = None,
    density_bins: int | None = None,
    kinds: frozenset[Kind] = _LONG_WALD,
    cells: Sequence[str] = (),
    limits: Sequence[str] = (),
    stacked_score_learners: Mapping[str, type] | None = None,
    kind_families: Mapping[Kind, Iterable[str]] | None = None,
    replicate: tuple[str, str] | None = None,
    tilt_ratio: float | None = None,
    rr_delta: tuple[float, float] | None = None,
) -> SupportRow:
    """One support row of a longitudinal estimator, with the defaults of a censored two-node fit.

    Parameters
    ----------
    row_id : str
        The row id.
    evidence : sequence of str
        The registered study slugs.
    outcome_kind : str, default "end_of_study"
        ``end_of_study``, ``survival``, ``competing`` or ``repeated``.
    regimens : iterable of str, default ("static",)
        The regimen kinds of :data:`cleverly._support.REGIMEN_KINDS` the row covers.
    msm : bool, default False
        Whether the row reports working-model coefficients.
    held : bool, default False
        Whether one baseline treatment is held over every node.
    outcome : tuple of str, default BINARY
        The outcome axis of :class:`~cleverly._support.SupportKey`.
    missing : tuple of str, default ("censoring",)
        The missing-data axis.
    treatment : tuple of str, default two nodes
        The treatment axis. A node count is its length.
    weighting : str, default "none"
        The weighting axis.
    splitting : tuple of str, default ("in_sample",)
        The splitting axis.
    dependence : str, default "iid"
        The dependence axis.
    qualifiers : iterable of str, default ()
        The known treatment and censoring factors by role and 1-based node,
        ``known_treatment@t`` and ``known_censoring@t``, and ``tilted_mechanism`` for a declared
        node read in the weighted sample. ``estimated_censoring@t`` names a node whose censoring
        a drift-corrected survival fit estimates beside declared ones; no row holds it.
    engine : str or tuple of str, default "tmle"
        ``tmle``, ``sdr``, ``ipsi``, ``gcomp`` or ``ipw``, or the whole engine tuple of a
        class that records one, such as ``("collaborative_tmle", "greedy")``.
    normalization : str or None, default None
        The inverse-probability normalization of an ``ipw`` row.
    survival_model : {"iterated_mean", "hazard"}, default "iterated_mean"
        How a survival curve is targeted.
    targeting : str, default "iterative"
        The hazard targeting algorithm of a ``hazard`` row.
    isotonic : bool, default False
        Whether the row projects the curve onto a monotone one.
    ratio : {"density", "classifier"}, default "density"
        The policy density ratio of a modified treatment policy row.
    node_bounds : bool, default False
        Whether the row's fits declare ``node_bounds=``.
    hazard_pooling : {"node", "pooled"}, default "node"
        How the row's fits pool the censoring and hazard regressions over the nodes.
    tuned_cap : bool, default False
        Whether the row's fits declare a policy cap tuned on the data.
    tuned_atoms : bool, default False
        Whether a tuned cap moves a dose with declared atoms.
    fitted_policy : bool, default False
        Whether a regimen has a :class:`~cleverly.interventions.FittedPolicy` node.
    ratio_trim : bool, default False
        Whether the row's fits declare ``ratio_trim=``.
    markov_order : bool, default False
        Whether the row's data declare a Markov order.
    dose_atoms : bool, default False
        Whether the row's data declare a dose atom at any node.
    stopping : {"relative", "scaled_var", "sample_size"}, default "relative"
        The stopping rule of the row's fits.
    step_bound : {"none", "search", "fixed"}, default "none"
        The step bound of the row's fits under a declared stopping rule: none, a bound with a
        line search, or the whole bound. It reads ``"none"`` under ``"relative"``.
    iterate : {"last", "best"}, default "last"
        The iterate the row's fits report under a declared stopping rule. It reads ``"last"``
        under ``"relative"``.
    later_covariates : bool, default False
        Whether the row's fits are hazard fits (``survival_model="hazard"``) with a covariate
        block at a node after the first, which run the backward pass of X70 parts (b1) and (b2).
    density_learner_family : {"known", "donsker", "adaptive"} or None, default None
        The class of the dose density learner the row's study fitted
        (:func:`cleverly._support.density_learner_family`). An in-sample ``tmle`` or ``sdr``
        row of the density route at a continuous or mixed node must declare it, since the fit
        key holds it there (:func:`cleverly._support.longitudinal_key`); every other row leaves
        it ``None``.
    density_learner : {"known", "learned"} or None, default None
        Whether the row's study gave the dose density or learned it
        (:func:`cleverly._support.density_learner_kind`). A cross-fitted ``tmle`` or ``sdr``
        row of the density route at a continuous or mixed node must declare it, with
        ``density_bins``; every other row leaves it ``None``.
    density_bins : int or None, default None
        The core bin count of that density, read with ``density_learner``.
    kinds : frozenset of str, default Wald
        What the row licenses.
    cells : sequence of str, default ()
        The licensing study cells.
    limits : sequence of str, default ()
        The stated limits of the row.
    stacked_score_learners : mapping of str to type or None, default None
        The exact learner class per nuisance role of an estimator whose variance stacks that
        learner's score (the parametric g-formula). No other row names a learner (X129).
    kind_families : mapping of str to iterable of str or None, default None
        The target families that a listed kind covers. A kind with no entry covers every family
        of the row.
    replicate : tuple of str or None, default None
        The replicate type and route (``replicate_type``, ``replicate_variance``) of a row of a
        replicate-weight design (X2), which the fit key records as options.
    tilt_ratio : float or None, default None
        The largest odds-tilt factor ratio the row's study measured, on a row of tilt
        regimens (X157-F3).
    rr_delta : tuple of float or None, default None
        The ``RiskRatioTilt`` delta range the row's study measured (X157-F10).

    Returns
    -------
    SupportRow
        The row.
    """
    engines = (engine,) if isinstance(engine, str) else tuple(engine)
    density_route = (
        ratio == "density"
        and engines in (("tmle",), ("sdr",))
        and any(kind in ("continuous", "mixed") for kind in treatment)
    )
    if (density_route and splitting == ("in_sample",)) != (density_learner_family is not None):
        raise ValueError(
            f"row {row_id}: an in-sample density-route row at a continuous or mixed node "
            "declares density_learner_family, and no other row does"
        )
    if (density_route and splitting[0] == "cross_fitted") != (density_learner is not None):
        raise ValueError(
            f"row {row_id}: a cross-fitted density-route row at a continuous or mixed node "
            "declares density_learner, and no other row does"
        )
    if density_learner is None and density_bins is not None:
        raise ValueError(f"row {row_id}: density_bins is read only with density_learner")
    key = SupportKey(
        kind="longitudinal",
        engine=engines,
        family=frozenset(
            (
                outcome_kind,
                "msm" if msm else "regimens",
                *regimens,
            )
        ),
        outcome=outcome,
        missing=missing,
        treatment=("held", *treatment) if held else treatment,
        weighting=weighting,
        splitting=splitting,
        dependence=dependence,
        qualifiers=frozenset(qualifiers),
        options=(
            ("normalization", normalization),
            ("ratio", ratio),
            *(
                (("density_learner_family", density_learner_family),)
                if density_learner_family is not None
                else ()
            ),
            *(
                (("density_learner", density_learner), ("density_bins", density_bins))
                if density_learner is not None
                else ()
            ),
            ("survival_model", survival_model),
            ("targeting", targeting),
            ("isotonic", isotonic),
            *_x33_options(
                node_bounds=node_bounds,
                hazard_pooling=hazard_pooling,
                ratio_trim=ratio_trim,
                markov_order=markov_order,
                dose_atoms=dose_atoms,
                tuned_cap=tuned_cap,
                tuned_atoms=tuned_atoms,
                fitted_policy=fitted_policy,
                stopping=stopping,
                step_bound=step_bound,
                iterate=iterate,
                later_covariates=later_covariates,
            ),
            *(
                (("replicate_type", replicate[0]), ("replicate_variance", replicate[1]))
                if replicate is not None
                else ()
            ),
            *((("tilt_ratio", float(tilt_ratio)),) if tilt_ratio is not None else ()),
            *((("rr_delta", tuple(float(d) for d in rr_delta)),) if rr_delta is not None else ()),
        ),
    )
    return SupportRow(
        row_id,
        key,
        kinds,
        tuple(evidence),
        tuple(cells),
        stacked_score_learners,
        tuple(limits),
        kind_families=tuple(
            (kind, frozenset(covered)) for kind, covered in (kind_families or {}).items()
        ),
    )


def _levels(
    *regimens: Descriptor,
    visits: tuple[int, int],
    causes: tuple[int, ...] = (0,),
    interval: TargetInterval = "wald",
) -> tuple[MeasuredTarget, ...]:
    """The level of each regimen, scored over ``visits``."""
    return tuple(
        MeasuredTarget("level", (regimen,), visits, causes, interval) for regimen in regimens
    )


def _differences(
    *regimens: Descriptor,
    reference: Descriptor,
    visits: tuple[int, int],
    causes: tuple[int, ...] = (0,),
    interval: TargetInterval = "wald",
) -> tuple[MeasuredTarget, ...]:
    """The difference of each regimen from ``reference``, scored over ``visits``."""
    return tuple(
        MeasuredTarget("difference", (regimen, reference), visits, causes, interval)
        for regimen in regimens
    )


def _curves(
    *regimens: Descriptor,
    reference: Descriptor,
    visits: tuple[int, int],
    causes: tuple[int, ...] = (0,),
) -> tuple[MeasuredTarget, ...]:
    """The level of every regimen and the difference of each from ``reference``."""
    return (
        *_levels(reference, *regimens, visits=visits, causes=causes),
        *_differences(*regimens, reference=reference, visits=visits, causes=causes),
    )


def _band_over(
    *regimens: Descriptor, reference: Descriptor, visit: int
) -> tuple[frozenset[Target], ...]:
    """The set of targets of a band over every level and every difference from ``reference``."""
    return (
        frozenset(
            (
                *(Target("level", (regimen,), visit) for regimen in (reference, *regimens)),
                *(Target("difference", (regimen, reference), visit) for regimen in regimens),
            )
        ),
    )


def _policy_weighted(nodes: int) -> tuple[MeasuredTarget, ...]:
    """The targets the ``variance="policy_weighted"`` cells of :data:`POLICY_CELLS` scored."""
    visits = (nodes, nodes)
    return (
        *_levels("mtp", visits=visits, interval="policy"),
        *_differences("mtp", reference="natural", visits=visits, interval="policy"),
    )


_ANOTHER_RULE: Final = "Another rule takes the same label, on the theory alone."


_ANOTHER_MTP: Final = "Another modified treatment policy takes the same label, on the theory alone."


_TREAT_THEN_L2: Final = (
    "The rule studied treats at the first decision, then continues if L2 is positive. "
    f"{_ANOTHER_RULE}"
)


_TREAT_AFTER_OUTCOME: Final = (
    "The rule studied treats at the first visit, then treats after a positive outcome. "
    f"{_ANOTHER_RULE}"
)


_THREE_ARM_POLICY: Final = (
    "The known policy studied draws among three arms at each decision. At the second its "
    "probabilities depend on the covariates and the earlier arm."
)


_CAPPED_SHIFT: Final = (
    "The policies studied shift the dose by 0.5 under a cap at both decisions, keep the first dose "
    "and scale the second by 1.25 under a cap, or shift the first dose and then the second by an "
    "amount that depends on the first."
)


_BRANCHED: Final = (
    "Others scale both doses by 0.9, apply one smooth curved map to both, or use declared pieces "
    "that bind at the support or send two doses to one."
)


_TO_ATOM: Final = (
    "The policy studied keeps the first dose and sends an interval of the second dose to its "
    f"declared atom. {_ANOTHER_MTP}"
)
