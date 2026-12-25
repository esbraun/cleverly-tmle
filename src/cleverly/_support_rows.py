"""The support rows of the point-treatment estimators.

Each row names one configuration that a registered study covers, the kinds of inference the
study licenses there, and the study cells that license it. The rows are explicit tuples: a
row covers a set of values on one axis only where :func:`rows_over` expands it into one row
per value, and each expanded row has a case in ``tests/studies/support_cases.py``.

The row ids follow ``docs/roadmap.md`` and the support inventory: ``T`` for ordinary TMLE,
``D`` for DR-TMLE, ``C`` for C-TMLE and ``AI`` for the adaptive-propensity IPTW. A suffix names
the expanded value. The longitudinal rows (``G``) are a later addition.

A leaf module: it imports :mod:`cleverly._support` only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Final, Literal

from ._design_width import StudiedDesign
from ._reruns_pending import pending_limits
from ._studied_widths import CONCENTRATED_LIMIT, LONGITUDINAL_DESIGNS, width_limits
from ._support import (
    CLUSTER_COUNT,
    CLUSTER_SIZE,
    DEFAULT_BAND_OPTION,
    KEY_AXES,
    T_BAND_OPTION,
    BandOption,
    Descriptor,
    Kind,
    MeasuredTarget,
    SupportKey,
    SupportRow,
    Target,
    TargetInterval,
    TargetStatistic,
    _analytic_riesz_twin,
)
from .learners.glm import GLM
from .riesz._refusals import DIRECT_POLICY_CONDITION, DIRECT_SUPPORT_CONDITION, RIESZ_LABEL_TEXT

__all__ = [
    "ADAPTIVE_LEARNER_NOTES",
    "BAND_CELLS",
    "BAND_OPTION_DRAWS",
    "CLUSTER_COUNTS",
    "CLUSTER_LIMITS",
    "DEFAULT_BAND_DRAWS",
    "EXEMPT_STUDIES",
    "FAMILY_THEORY",
    "LONGITUDINAL_ROWS",
    "MEASURED_LIMITS",
    "OPTION_ALLOWLIST",
    "POINT_ROWS",
    "POLICY_CELLS",
    "POLICY_NOTES",
    "POLICY_STUDY",
    "PROJECTION_BAND_CELLS",
    "PROJECTION_BAND_DRAWS",
    "PROJECTION_BAND_OPTION",
    "SHORTFALLS",
    "STUDIED_G_BOUNDS",
    "STUDIED_PLANS",
    "STUDIED_POLICY_MAPS",
    "STUDIED_SHIFT_PAIRS",
    "STUDIED_TUNERS",
    "TAIL_NOTES",
    "T_BAND_CELLS",
    "T_BAND_STUDY",
    "UNMAPPED_BAND_CELLS",
    "TheoryAnchor",
    "default_options",
    "long_row",
    "measured_shifts",
    "merge_rows",
    "point_row",
    "rows_over",
    "shift_description",
]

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


#: The limit of the composite TMLE rows (study ``composite-tmle-targets``).
_COMPOSITE_TARGETS_LIMIT: Final[str] = (
    "The study covers one binary-outcome law with a three-level covariate for this number of arms, "
    "at n = 3,000, with exact tables, saturated regressions or a constant outcome regression. It "
    "measured no flexible learner (composite-tmle-targets)."
)

#: Every pair of three arm codes.
_ARM_PAIRS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (2, 0), (1, 2))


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


_ALL_ARM = ("P1", "P2", "P3", "P4")


def _ctmle(strategy: str, design: str = "None") -> tuple[str, ...]:
    return ("collaborative_tmle", strategy, design)


def _guard(*names: str) -> dict[str, Any]:
    return {"guard": tuple(names)}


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


# Only pointwise interval coverage counts. A row can also cite studies of other targets,
# bands or refits, none of which should appear on the post-fit ratio.
POINT_RATIOS: Final[dict[str, RatioCell]] = {
    "T01.binary": RatioCell("canonical-tmle", "binary"),
    "T02.binary": RatioCell("canonical-cvtmle", "binary", stacked=True),
    "T05.binary": RatioCell("repeated-crossfit-tmle", "binary", stacked=True, repeats=3, folds=5),
    "T06": RatioCell("weighted-tmle", "binary_biased_sample"),
    "T08": RatioCell("canonical-multi-arm-tmle", "multi_arm_binary", arms=3),
    # normal_reference scored the actual plugin interval (which can use t). Neither
    # the fixed J-2 diagnostic nor the iid control measures the cluster procedure.
    "T12": RatioCell(
        "clustered-in-sample-tmle", "few_cluster_reference", procedure="normal_reference"
    ),
    "T26.binary": RatioCell(
        "stacked-mar-arm-indexed-cvtmle", "binary_mar_two_arm_stacked", stacked=True
    ),
    "T26.three_arm": RatioCell(
        "stacked-mar-arm-indexed-cvtmle", "binary_mar_three_arm_stacked", stacked=True, arms=3
    ),
    "T30": RatioCell("cde-tmle", "binary_cde_z0_mar"),
    "T31": RatioCell("known-treatment-mechanism", "binary_q_correct"),
    "D02": RatioCell(
        "canonical-multi-arm-drtmle", "multi_arm_binary_drtmle", "drtmle", stacked=True, arms=3
    ),
    "D12": RatioCell(
        "multi-arm-drtmle-foldwise", "multi_arm_binary_drtmle", "drtmle", stacked=True, arms=3
    ),
    "D09": RatioCell("multi-arm-mar-drtmle", "three_arm_mar_randomized", "drtmle", arms=3),
    "D10.outcome": RatioCell("composite-missing-drtmle", "binary_observational_mar", "drtmle"),
    "D10.outcome_treatment": RatioCell(
        "composite-missing-drtmle", "binary_mar_outcome_and_treatment", "drtmle"
    ),
    "D10.three_arm": RatioCell(
        "composite-missing-drtmle", "three_arm_mar_outcome_and_treatment", "drtmle", arms=3
    ),
    "D10.tmle_outcome_treatment": RatioCell(
        "composite-tmle-targets", "binary_mar_outcome_and_treatment"
    ),
    "D10.tmle_three_arm": RatioCell(
        "composite-tmle-targets", "three_arm_mar_outcome_and_treatment", arms=3
    ),
    "C11.binary": RatioCell("ctmle-oat-per-arm-parametric", "binary_active", "collaborative_tmle"),
    "C11.stacked": RatioCell(
        "ctmle-oat-per-arm-parametric-crossfit",
        "crossfit_1500__log_rr__corrected",
        "collaborative_tmle",
        stacked=True,
        folds=5,
    ),
    "C11.k_arms": RatioCell(
        "ctmle-oat-per-arm-parametric-extensions",
        "three_arm__log_rr_0_vs_1__corrected",
        "collaborative_tmle",
        arms=3,
        reference=1,
    ),
    "C11.weighted": RatioCell(
        "ctmle-oat-per-arm-parametric-extensions",
        "weighted__log_rr__corrected",
        "collaborative_tmle",
    ),
    **{
        f"AI.known_arms.{form}{suffix}": RatioCell(
            study,
            f"interval_calibration/rr__{prefix}known_arms{tag}__correctly_specified",
            "adaptive_iptw",
            stacked=True,
            repeats=count,
        )
        for form, prefix in (("targeted", ""), ("one_step", "one_step_"))
        for suffix, study, tag, count in (
            ("", "adaptive-iptw", "", 1),
            (".repeated", "adaptive-iptw-repeats", "_repeated", 5),
        )
    },
    "T-case-control.design-i": RatioCell(
        "case-control-known-prevalence", "case_control_design_i_j1_rr", kinds=("rr",)
    ),
    "T-case-control.design-ii": RatioCell(
        "case-control-known-prevalence", "case_control_design_ii_j2_rr", kinds=("rr",)
    ),
    "RZ01": RatioCell(
        "riesz-point",
        "riesz-point:interval_calibration/D-both_rr_n2000__declared",
        "riesz_tmle",
        stacked=True,
        kinds=("rr",),
    ),
}


def declares_point_ratio(row: SupportRow, kind: str, top: float, bottom: float) -> bool:
    """Whether a point row that declares its targets lists this ratio of two arm codes."""
    pair = Target(
        "risk_ratio" if kind == "rr" else "odds_ratio", (str(int(top)), str(int(bottom))), None
    )
    return any(item.covers(pair, "wald") for item in row.targets or ())


def point_ratio_study(
    row: SupportRow,
    key: SupportKey,
    *,
    kind: str,
    top: float,
    bottom: float,
    reference: float,
    stacked: bool,
    folds: int,
    repeats: int,
    alpha: float,
    intermediate: float | None = None,
) -> str | None:
    """Match a fitted arm pair to a study of its two-sided log Wald interval."""
    # Classification keeps the analytic fit's own key but gives it the shipped
    # TMLE twin's row. Use precisely the same normalization for the interval.
    key = _analytic_riesz_twin(key) or key
    cell = POINT_RATIOS.get(row.id)
    if cell is None or cell.study not in row.evidence:
        return None
    # A design can have separate scored cells for the two ratios or reference arms.
    # Look up the actual numerator, even for the reciprocal report.
    citation = cell.cell
    if row.id == "T30":
        if intermediate not in (0, 1):
            return None
        citation = citation.replace("z0", f"z{int(intermediate)}")
    if row.id == "C11.k_arms":
        arm = bottom if top == reference else top
        if reference == 0:
            # The same in-sample score stack was measured against code 0 in the primary.
            cell = replace(cell, reference=0)
            citation = "three_arm_active"
        elif arm == 2:
            citation = citation.replace("_0_vs_1", "_2_vs_1")
    if row.id == "D10.three_arm" and 0 not in (top, bottom):
        # The first study compared each arm with code 0. The second scored the other pair.
        cell = replace(cell, study="composite-tmle-targets")
        citation = "guarded__three_arm"
    if row.targets is not None:
        # The row declares each pair its studies scored, whichever arm the fit calls the
        # reference, so the declaration decides in place of the cell's reference arm.
        if not declares_point_ratio(row, kind, top, bottom):
            return None
        cell = replace(cell, reference=int(reference))
    if kind == "or":
        citation = citation.replace("log_rr", "log_or").replace("/rr__", "/or__")
    if (
        citation not in row.cells
        or "derived" not in row.kinds
        or any(k == "derived" for k, _ in row.shortfalls)
        or not key.is_covered_by(row.key)
        or key.kind != "point"
        or key.outcome != BINARY
        or key.engine[0] != cell.engine
        or key.treatment != (("binary",) if cell.arms == 2 else ("arms3",))
        or kind not in cell.kinds
        or top == bottom
        or top not in range(cell.arms)
        or bottom not in range(cell.arms)
        or reference not in (top, bottom)
        or reference != cell.reference
        or stacked != cell.stacked
        or repeats != cell.repeats
        or (cell.folds is not None and folds != cell.folds)
        or not abs(alpha - 0.05) <= 1e-15
        or cell.procedure != ("normal_reference" if row.id == "T12" else "plugin")
    ):
        return None
    return cell.study


def _t_rows() -> tuple[SupportRow, ...]:
    """Ordinary TMLE (``T`` rows)."""
    boot: frozenset[Kind] = frozenset({"point", "wald", "bootstrap", "derived"})
    rows: list[SupportRow] = []
    rows += rows_over(
        point_row("T01", ["canonical-tmle"], families=_ALL_ARM, cells=["binary", "continuous"]),
        "outcome",
        {"binary": BINARY, "continuous": CONTINUOUS},
    )
    rows[1] = replace(
        rows[1],
        limits=(
            *rows[1].limits,
            "The canonical continuous study used a bounded Beta outcome "
            "without declared bounds. It gives no assurance about unseen extremes.",
        ),
    )
    # The full-refit bootstrap cell is the binary ATE of the in-sample ordinary fit.
    rows[0] = replace(
        rows[0],
        kinds=boot,
        evidence=("canonical-tmle", "full-refit-bootstrap-and-derived-contrasts"),
        cells=("binary", "boot_ate_point_tmle"),
        # The bootstrap cell fits the ATE, which is the P1 family. A risk ratio, an odds ratio,
        # an ATT or ATC and a PAR or PAF fit read the bootstrap as experimental.
        kind_families=(("bootstrap", frozenset({"P1"})),),
    )
    rows += rows_over(
        point_row(
            "T02",
            ["canonical-cvtmle"],
            families=_ALL_ARM,
            splitting=("stacked",),
            cells=["binary", "continuous"],
        ),
        "outcome",
        {"binary": BINARY, "continuous": BOUNDED},
    )
    # The default-band study fits ``TMLE()`` with its default splitting on the binary law, and
    # reads the band that fit publishes.
    rows[-2] = replace(
        rows[-2],
        evidence=(*rows[-2].evidence, "default-simultaneous-bands"),
        kinds=rows[-2].kinds | {"band"},
        cells=(*rows[-2].cells, "default_fit"),
        band_requirement=(frozenset({"ate", "att", "atc", "ey1", "ey0", "rr", "or"}), 0.05),
    )
    rows += rows_over(
        point_row(
            "T03",
            ["fold-evaluated-cvtmle"],
            families=("P1", "P3"),
            splitting=("fold_evaluated",),
            cells=["binary", "continuous"],
        ),
        "outcome",
        {"binary": BINARY, "continuous": BOUNDED},
    )
    # The fold-targeted study reads the fold-evaluated ATE on the binary law as its other leg:
    # its ``binary`` scenario, which the citation names in both studies.
    rows[-2] = replace(
        rows[-2],
        evidence=("fold-evaluated-cvtmle", "fold-targeted-cvtmle"),
        cells=("binary",),
    )
    rows.append(
        point_row(
            "T04",
            ["fold-targeted-cvtmle"],
            families=("P1",),
            splitting=("fold_targeted_evaluated",),
            cells=["binary"],
            limits=[
                "The study compares the fit with zEpid on one binary-outcome law with complete "
                "data, and its property cells draw bounded outcomes.",
                "Every cross-fitted cell has two equal folds. The label does not check the number "
                "of folds, and more folds leave fewer rows for the update of each fold.",
            ],
            targets=_arm_measured(differences=((1, 0),)),
        )
    )
    rows += rows_over(
        point_row(
            "T05",
            ["repeated-crossfit-tmle"],
            families=_ALL_ARM,
            splitting=("stacked", "repeated"),
            cells=["binary", "continuous"],
        ),
        "outcome",
        {"binary": BINARY, "continuous": BOUNDED},
    )
    rows.append(
        point_row(
            "T06",
            ["weighted-tmle"],
            families=("P1", "P2"),
            weighting="fixed",
            cells=["binary_biased_sample"],
        )
    )
    rows.append(
        point_row(
            "T07",
            ["learned-weighted-tmle"],
            families=("P1",),
            outcome=CONTINUOUS,
            weighting="fixed",
            options={"fluctuation": "linear"},
            cells=["continuous_selected_weighted_nuisances"],
        )
    )
    rows.append(
        point_row(
            "T08",
            ["canonical-multi-arm-tmle"],
            families=("P1", "P2"),
            treatment=("arms3",),
            cells=["multi_arm_binary"],
        )
    )
    rows.append(
        point_row(
            "T09",
            ["clustered-tmle"],
            families=("P1",),
            splitting=("stacked",),
            dependence="clustered",
            cells=["clustered_binary"],
        )
    )
    rows += rows_over(
        point_row(
            "T10",
            ["clustered-unequal-cvtmle"],
            families=("P1",),
            splitting=("stacked",),
            dependence="clustered",
            cells=["unequal_noninformative", "unequal_informative"],
        ),
        "weighting",
        {"unweighted": "none", "cluster_average": "fixed"},
    )
    rows += rows_over(
        point_row(
            "T10",
            ["clustered-unequal-cvtmle"],
            families=("P1",),
            splitting=("fold_evaluated",),
            dependence="clustered",
            # A clustered fold-evaluated estimate takes t with J - V degrees of freedom at
            # every cluster count.
            kinds=_WALD_T,
            cells=["cluster_robust_fold_evaluated_cluster_covariate"],
            limits=[
                "Equal cluster sizes only: cv_evaluation=True refuses clusters whose size (or "
                "total weight, or treated count for att) differs.",
            ],
        ),
        "weighting",
        {"fold_evaluated": "none"},
    )
    rows += rows_over(
        point_row(
            "T11",
            ["clustered-few-cluster-tmle"],
            families=("P1",),
            dependence="t",
            kinds=_WALD_T,
            cells=["few_cluster_reference"],
            limits=[
                "The fold-evaluated cells use equal cluster sizes only, because "
                "cv_evaluation=True refuses clusters whose size (or total weight, or treated "
                "count for att) differs.",
                "The in-sample cells draw clusters of 2 to 18 rows.",
                "An in-sample outcome model holds at most 1 column per 50 clusters when treatment "
                "shares differ between clusters, or 3 columns on 40 or more clusters "
                "(in-sample-design-width, whole_40: the ATE, clusters of 20 rows). When the "
                "shares do not differ, it holds at most .20 columns per cluster, gated at 100 "
                "clusters only, or 3 columns on 10 or more clusters.",
            ],
        ),
        "splitting",
        {
            "in_sample": ("in_sample",),
            "stacked": ("stacked",),
            "fold_evaluated": ("fold_evaluated",),
        },
    )
    # X182-F8: the in-sample clustered fit at 40 or more clusters reads the normal reference
    # (``dependence="clustered"``), the case past ``T11.in_sample``'s t(J - 2) reference.
    rows.append(
        point_row(
            "T12",
            ["clustered-in-sample-tmle"],
            families=("P1", "P2"),
            splitting=("in_sample",),
            dependence="clustered",
            cells=["few_cluster_reference"],
            limits=[
                "Measured at 40, 60 and 100 clusters on equal clusters of 10, informative unequal "
                "sizes (2 to 18) and the same law cluster-randomized; binary outcome, unweighted, "
                "an estimated parametric (Donsker-class) propensity, measured with "
                '`GLM(family="binomial")`.',
                "Equal clusters of 10, 40 and 60 clusters: normal-reference coverage from 0.934 "
                "(ey1, 40 clusters), SE ratio from 0.989 (ey1, 40 clusters); the calibration "
                "band is gated at 100 clusters only.",
                "Informative unequal sizes, 40 and 60 clusters: normal-reference coverage from "
                "0.932 (ey0, 40 clusters), SE ratio from 0.973 (ey0, 40 clusters); the "
                "calibration band is gated at 100 clusters only.",
                "Cluster-randomized, 40 and 60 clusters: normal-reference coverage from 0.924 "
                "(ey0, 40 clusters), SE ratio from 0.955 (ey0, 40 clusters); the calibration "
                "band is gated at 100 clusters only.",
                "No observed cluster-level covariate: the only cluster-level input of the laws is "
                "a hidden latent.",
                "Cluster sizes at most 18 with mild imbalance (uniform on 2 to 18, or 10 each); a "
                "dominant cluster or heavy-tailed sizes are not measured.",
                "Binary outcome, no weights, an estimated parametric (Donsker-class) propensity, "
                'measured with `GLM(family="binomial")`; a declared mechanism is not measured.',
                "Cluster-randomized assignment measured only at treatment probability 1/2 with "
                "sizes 2 to 18; stratified or matched cluster-randomized designs are not "
                "measured.",
                "An outcome model holds at most 1 column per 50 clusters when treatment shares "
                "differ between clusters, or 3 columns on 40 or more clusters "
                "(in-sample-design-width, whole_80: the ATE on 80 clusters of 20 rows). When the "
                "shares do not differ, it holds at most .20 columns per cluster, gated at 100 "
                "clusters only.",
            ],
        )
    )
    rows.append(
        point_row(
            "T13",
            ["canonical-stratified-tmle"],
            families=("P1", "P3", "P4"),
            qualifiers=["strata"],
            kinds=_WALD | {"band"},
            cells=["stratified_binary"],
            limits=[
                "The default band over the 24 parameters covers 0.9350 jointly (99% interval "
                "0.9209 to 0.9473) at n = 2,000 (canonical-stratified-tmle, strata), inside "
                "[0.92, 0.98] but below 0.95; on the same configuration over 5,600 draws it "
                "covers 0.9470 at n = 2,000 and 0.9491 at n = 8,000 (band-t-reference, "
                "normal-reference controls). band_reference='t' covers 0.9555 and 0.9516.",
            ],
        )
    )
    rows.append(
        point_row(
            "T14",
            ["canonical-stratified-tmle"],
            families=("P1",),
            splitting=("stacked",),
            qualifiers=["strata"],
            kinds=_WALD | {"band"},
            cells=["stratified_binary"],
        )
    )
    rows.append(
        point_row(
            "T15",
            ["canonical-stratified-incremental-msm"],
            families=("P9",),
            tilt_ratio=2.0,
            qualifiers=["strata"],
            cells=["stratified_incremental"],
        )
    )
    rows += rows_over(
        point_row(
            "T16",
            ["canonical-stratified-incremental-msm"],
            families=("P10",),
            qualifiers=["strata"],
            cells=["interval_calibration/logit"],
            # Roadmap: X8.
            limits=["The logit slope at the smallest stratum is red."],
        ),
        "treatment",
        {"logit_binary": ("binary",)},
    )
    # X158-F2: the interval-calibration family measures the dose MSM interval at n = 8,000 and
    # 2,000 with a shrunken-SE and a noise control per cell, and the wrong-outcome cells measure
    # the bias under a misspecified outcome model. Every n = 8,000 cell and control passes on
    # both links, so each row licenses the Wald interval "calibrated at n = 8,000" (declared
    # licensing rule: cleverly-beta-plans rows/X158/fixes/F2/study.md).
    dose_learners = (
        "The calibration cells fit the dose density with the interval-normal hazard; the "
        "outcome-correct robustness cells use the pooled logistic() hazard with 6 bins."
    )
    rows.append(
        point_row(
            "T16.dose_logit",
            ["canonical-stratified-incremental-msm"],
            families=("P10",),
            treatment=("continuous",),
            qualifiers=["strata"],
            cells=[
                "interval_calibration/dose_logit_n8000",
                "double_robustness/continuous_logit",
                "double_robustness/dose_logit",
            ],
            limits=[
                "The interval is calibrated at n = 8,000: SE ratio 0.989 to 1.025, coverage "
                "0.946 to 0.955 over the 8 MSM coefficients. At n = 2,000 (a reading, not "
                "gated) the SE ratio is 0.968 to 1.025 and the coverage 0.942 to 0.958, and "
                "every coefficient reads calibrated. The key holds no sample size, so a "
                "smaller fit also reads supported.",
                dose_learners,
                "With the treatment model right and the outcome model wrong (n = 2,000) the "
                "bias claim covers the MSM slopes: standardized bias -0.006 to 0.044, coverage "
                "0.949 to 0.957. The intercepts are readings, with standardized bias -0.054 to "
                "0.092. The v1 slope has no gated control, because the wrong outcome model is "
                "nearly right in that stratum.",
            ],
        )
    )
    rows.append(
        point_row(
            "T16.dose_identity",
            ["canonical-stratified-incremental-msm"],
            families=("P10",),
            outcome=CONTINUOUS,
            treatment=("continuous",),
            qualifiers=["strata"],
            cells=[
                "interval_calibration/dose_identity_n8000",
                "double_robustness/continuous_identity",
                "double_robustness/dose_identity",
            ],
            limits=[
                "The interval is calibrated at n = 8,000: SE ratio 0.985 to 1.025, coverage "
                "0.948 to 0.958 over the 8 MSM coefficients. At n = 2,000 (a reading, not "
                "gated) the SE ratio is 0.971 to 1.025 and the coverage 0.942 to 0.960, and "
                "every coefficient reads calibrated. The key holds no sample size, so a "
                "smaller fit also reads supported.",
                dose_learners,
                "With the treatment model right and the outcome model wrong (n = 2,000) the "
                "bias claim covers the MSM slopes: standardized bias -0.019 to -0.006, coverage "
                "0.961 to 0.994, so the interval is conservative there. The intercepts are "
                "readings, with standardized bias -0.019 to 0.009.",
            ],
        )
    )
    rows.append(
        point_row(
            "T16.natural_course",
            ["canonical-stratified-incremental-msm"],
            families=("P4",),
            missing=("outcome",),
            splitting=("stacked",),
            qualifiers=["strata"],
            cells=["interval_calibration/natural"],
        )
    )
    rows.append(
        point_row(
            "T17",
            ["canonical-stratified-msm-identity"],
            families=("P10",),
            outcome=CONTINUOUS,
            qualifiers=["strata"],
            cells=["stratified_msm_identity"],
            # Roadmap: X8.
            limits=["One paired cell at the smallest stratum is red."],
        )
    )
    rows.append(
        point_row(
            "T18",
            ["point-msm"],
            families=("P10",),
            outcome=CONTINUOUS,
            cells=["bounded_continuous_projection"],
        )
    )
    rows.append(
        point_row("T19", ["deterministic-regimes"], families=("P5",), cells=["binary_dynamic_rule"])
    )
    rows.append(
        point_row(
            "T20", ["stochastic-regimes"], families=("P6",), cells=["binary_known_stochastic"]
        )
    )
    rows.append(
        point_row(
            "T21",
            ["shift-policies"],
            families=("P7",),
            outcome=CONTINUOUS,
            treatment=("continuous",),
            options={"ratio": "density", "density_learner_family": "known"},
            cells=["continuous_modified_policy"],
        )
    )
    rows.append(
        point_row(
            "T22",
            ["policy-point-mtp"],
            families=("P7",),
            treatment=("continuous",),
            options={"ratio": "density", "density_learner_family": "known"},
            cells=["policy_point"],
            limits=["One calibration cell is red."],
        )
    )
    rows.append(
        point_row(
            "T-point-shift-learned-density",
            ["point-shift-learned-density"],
            families=("P7",),
            outcome=("gaussian", "bounded"),
            treatment=("continuous",),
            splitting=("stacked",),
            options={
                "ratio": "density",
                "density_learner": "learned",
                "density_bins": 40,
            },
            cells=[
                "crossfit_learned_capped",
                "crossfit_learned_uncapped",
                "crossfit_learned_one",
            ],
            limits=[
                "Measured at n = 3,000 on one law (shift_dgp, a normal dose with a quadratic "
                "outcome) for additive shifts of +0.5 (capped and uncapped) and +1.0, with a "
                "degree-2 least-squares outcome model that is correct for the law, a "
                "regularized HistGradientBoostingClassifier density (max_depth 2, learning "
                "rate 0.05, 200 iterations, l2 1.0) on 40 core bins, three folds and an "
                "outcome range declared from the law. The row covers any learned density on "
                "40 bins: the analyst judges the density learner, the outcome learner, the law "
                "and the sample size. On the same law with a booster outcome model, a "
                "default-settings booster density on 40 bins, cross-fitted, reported a mean SE "
                "3.91 times its empirical SD over 60 seeds (reviews/notebook-review/probes/iv-n3"
                "/summary_ic.log), so its intervals were far too wide. An in-sample learned "
                "density is not covered."
            ],
        )
    )
    # X75 S2 (point-mtp-tuning): a dose-quantile cap tuned on the data at a point treatment,
    # one setting at a time, each on the density route with the law's exact density.
    tuned_point = "interval_calibration/{}__correctly_specified".format
    tuned_options = {"ratio": "density", "density_learner_family": "known", "tuned_cap": True}
    tuned_limit = (
        "Measured at n = 2,000 on one point law with a Beta outcome, the oracle density and a "
        "DoseQuantile cap on the population target. Other tuners, a learned density and two "
        "settings together are not covered."
    )
    tuned_keys: dict[str, Any]
    for row_id, cells, tuned_keys in (
        ("T-point-mtp-tuning", ["population_quantile_tau2"], {}),
        (
            "T-point-mtp-tuning.strata",
            [
                "population_quantile_stratum0_tau2",
                "population_quantile_stratum1_tau2",
                "population_quantile_stratum2_tau2",
                "population_quantile_strata_marginal_tau2",
            ],
            {"qualifiers": ("strata",)},
        ),
        (
            "T-point-mtp-tuning.missing",
            ["population_quantile_missing_tau2"],
            {"missing": ("outcome",)},
        ),
        (
            "T-point-mtp-tuning.intermediate",
            ["population_quantile_level0_tau2", "population_quantile_level1_tau2"],
            {"missing": ("intermediate",)},
        ),
        (
            "T-point-mtp-tuning.atoms",
            ["population_quantile_atoms_tau2"],
            {"options": tuned_options | {"tuned_atoms": True}},
        ),
    ):
        rows.append(
            point_row(
                row_id,
                ["point-mtp-tuning"],
                families=("P7",),
                outcome=("gaussian", "bounded"),
                treatment=("continuous",),
                **({"options": tuned_options} | tuned_keys),
                cells=[tuned_point(label) for label in cells],
                limits=[tuned_limit],
            )
        )
    rows.append(
        point_row(
            "T-point-mtp-tuning.fitted",
            ["point-mtp-tuning"],
            families=("P7",),
            outcome=("gaussian", "bounded"),
            treatment=("continuous",),
            splitting=("stacked",),
            options={
                "ratio": "density",
                "density_learner": "known",
                "density_bins": 320,
                "fitted_policy": True,
            },
            cells=[tuned_point("fold_average_fitted_tau2")],
            limits=[
                "Measured at n = 2,000 on one point law with a Beta outcome, the oracle density "
                "on 320 bins and five cross-fitted folds, for a FittedPolicy that chooses one "
                "capped shift on each fold. Other fitted rules are not covered."
            ],
        )
    )
    rows.append(
        point_row(
            "T23",
            ["incremental-interventions"],
            families=("P9",),
            tilt_ratio=2.0,
            cells=["binary_incremental_odds"],
        )
    )
    rows.append(
        point_row(
            "T24",
            ["learned-rule-cvtmle"],
            families=("P11",),
            splitting=("fold_evaluated",),
            cells=["non_exceptional", "misspecified_limit"],
            # Roadmap: F27.
            limits=["The exceptional and weak-blip laws are red."],
        )
    )
    # X11 (h), (k) and (l): the learned-rule value with fold targeting, known weights and
    # clusters. Unequal cluster sizes key the qualifier ``unequal_clusters``, which only the
    # stacked row T42.clustered declares, and a weighted clustered fit has no row either.
    equal_sizes = (
        "The study draws equal cluster sizes only. A fit with unequal sizes is experimental, "
        "because sizes that depend on the outcome put a ratio bias in the fold-evaluated point. "
        "The stacked report (cv_evaluation=False) at unequal sizes has its own row, T42.clustered."
    )
    rows.append(
        point_row(
            "T37.fold_targeted",
            ["learned-rule-compositions"],
            families=("P11",),
            splitting=("fold_targeted_evaluated",),
            cells=["fold_targeted"],
            # Roadmap: X11.
            limits=[
                "The study measures coverage with a logistic outcome learner at one law. An "
                "outcome learner that omits W1 is measured for bias only."
            ],
        )
    )
    rows.append(
        point_row(
            "T37.weighted",
            ["learned-rule-compositions"],
            families=("P11",),
            weighting="fixed",
            splitting=("fold_evaluated",),
            cells=["weighted"],
            # Roadmap: X11.
            limits=[
                "The study measures a known observation weight only. A fit with weights declared "
                "estimated keys weighting='estimated', which no row covers, and reads "
                "experimental.",
                "A weighted fit with clusters is experimental.",
            ],
        )
    )
    rows.append(
        point_row(
            "T37.clustered",
            ["learned-rule-compositions"],
            families=("P11",),
            splitting=("fold_evaluated",),
            dependence="clustered",
            # J - V degrees of freedom at every cluster count: t_190 at 200 clusters in 10 folds.
            kinds=_WALD_T,
            cells=["clustered"],
            # Roadmap: X11.
            limits=[equal_sizes],
        )
    )
    rows.append(
        point_row(
            "T37.few_cluster",
            ["learned-rule-compositions"],
            families=("P11",),
            splitting=("fold_evaluated",),
            dependence="t",
            kinds=_WALD_T,
            cells=["clustered_few__declared"],
            # Roadmap: X11.
            limits=[
                "The study measures 30 clusters of 34 rows in 10 folds, with 20 degrees of "
                "freedom.",
                "One law at one count sets no floor: below 40 clusters the learned-rule value "
                "reads unmeasured_estimand_plugin, so a fit at 30 clusters reads experimental "
                "until the X54 learned-rule cells set its floor.",
                equal_sizes,
            ],
        )
    )
    # X11 (e): the stacked report of the learned-rule value keys ``stacked``. The rows T42 of
    # the ``learned-rule-stacked`` study cover it on rows, with a known weight and with clusters.
    # X11 (a): the in-sample fit of one rule learned on every row keys ``in_sample`` and the
    # learner families (``outcome_learner_family``, ``treatment_learner_family`` and, for a rule
    # learner, ``rule_learner_family``). The row T43 of the ``learned-rule-in-sample`` study
    # covers the plug-in rule with a parametric outcome and a parametric treatment learner.
    # X11 (c): known regimes beside a learned rule (``interventions=``) key the qualifier
    # ``known_regimes``. The rows T44 of the ``learned-rule-contrast`` study cover such a fit on
    # rows under each report, and every other composition with known regimes matches no row.
    # X11 (d): the plug-in rule over K > 2 arms keys ``treatment=("arms{K}",)``. No row covers
    # it: the row T45 of the ``learned-rule-arms`` study was withdrawn when its conservative
    # coverage cell failed under the shipped logit interval (EXEMPT_STUDIES).
    # X11 (f): the value of the optimal rule (``ey_optimal_rule``) keys family ``P12`` in place
    # of ``P11``. The row T46 of the ``learned-rule-optimal-value`` study covers the
    # fold-evaluated report on rows with a known treatment mechanism (``known_mechanism``), and
    # every other composition of the optimal value, an estimated g among them, matches no row.
    # X11 (j): the plug-in rule with the intermediate held at each level (``intermediate=``) keys
    # ``missing=("intermediate",)``. The row T47 of the ``learned-rule-intermediate`` study covers
    # the fold-evaluated report on rows at each level, and the row T48 covers a known regime
    # through the same fold-evaluated controlled-direct-effect path. Every other composition with
    # an intermediate matches no row.
    # X11 (i): the learned-rule value as the mean over R splits. The key reads ``repeated``
    # beside ``fold_evaluated``, so fold targeting, weights and clusters, which key other
    # splitting, weighting and dependence axes, match no row.
    rows.append(
        point_row(
            "T38.split_mean",
            ["learned-rule-split-mean"],
            families=("P11",),
            splitting=("fold_evaluated", "repeated"),
            cells=["non_exceptional", "misspecified_limit"],
            # Roadmap: X11.
            limits=[
                "The study measures unweighted rows with pooled targeting and no id, at ten "
                "folds and repeats=5. A fit with weights, fold targeting or clusters at "
                "repeats above 1 matches no row and is experimental, and clusters refuse.",
                "The key holds neither the fold count nor the repeat count, so a fit at "
                "another repeat count reads supported on the linearity argument, which covers "
                "any fixed repeat count, and no cell measures it.",
                "The band cannot separate the declared variance from the mean of the split "
                "variances, which was 1.2% to 1.6% higher in the pilot. The formula and the "
                "per-split truth rest on the unit witnesses.",
                "The exceptional and weak-blip laws are not measured.",
            ],
        )
    )
    # X11 (g): the learned-rule value when a blip or a weighted-classification rule learner
    # sets each fold's rule. The qualifier ``rule_learner_<loss>`` keys the loss, so the plug-in
    # row T24 never covers these fits and each loss has its own row. The splitting axis reads
    # ``fold_evaluated`` without ``repeated``, and weights, clusters and fold targeting key
    # other axes, so a fit that composes a rule learner with any of them matches no row.
    # SE ratio and coverage of each loss at n = 4,000 (``interval_calibration``), 2,000 (primary)
    # and 1,000 (``small_sample_diagnostic``), from the committed results of the study.
    measured = {
        "blip": (
            "1.0080 and 0.9501 at n = 4,000, 0.9644 and 0.9375 at n = 2,000, and 0.9615 and "
            "0.9410 at n = 1,000"
        ),
        "weighted_classification": (
            "0.9886 and 0.9456 at n = 4,000, 0.9525 and 0.9380 at n = 2,000, and 0.9557 and "
            "0.9325 at n = 1,000"
        ),
    }
    for loss, reading in measured.items():
        rows.append(
            point_row(
                f"T39.{loss}",
                ["learned-rule-learners"],
                families=("P11",),
                splitting=("fold_evaluated",),
                qualifiers=[f"rule_learner_{loss}"],
                cells=[loss],
                # Roadmap: X11.
                limits=[
                    "The study measures unweighted rows with pooled targeting, repeats=1 and no "
                    "id. A rule-learner fit with weights, fold targeting, clusters or repeats "
                    "above 1 matches no row and is experimental.",
                    "The interval is calibrated at n = 4,000. At n = 1,000 and 2,000 the "
                    "standard error is about 3.5% to 5% small and the coverage about 0.93 to "
                    f"0.94. The SE ratio and the coverage are {reading}. The key holds no sample "
                    "size, so a smaller fit also reads supported.",
                    "The deficit is the covariance between folds, because each fold's rule is "
                    "fitted on the other folds' validation rows. It is a second-order remainder "
                    "of relative order about 1/n, larger for a pseudo-outcome rule learner than "
                    "for the plug-in rule, and it grows with the learner's variability.",
                    "The study measures a linear regression or a logistic regression on a "
                    "quadratic basis of two covariates, at one law. A more flexible rule learner "
                    "rests on the theory alone and may need a larger n for the same calibration.",
                    "The fold-locality control shows that the instrument resolves a rule learned "
                    "on the validation rows. The subtler leak, outer nuisances reused for the "
                    "pseudo-outcome, rests on the unit witnesses W-g3 and W-g4.",
                    "The value gain over the plug-in rule is descriptive and carries no test.",
                ],
            )
        )
    # X28 (X11 PR E1): fold-evaluated CV-TMLE with baseline strata. The qualifier ``strata``
    # and the splitting ``fold_evaluated`` key the fit, so the unstratified T03 never covers it.
    # The study fits the arm means and the ATE (P1). A regime mean with strata keys P5 and
    # matches no row, and ``repeats`` above 1 keys ``repeated``. The rows run over the outcome
    # kind and the weighting, as T03 does, because each outcome has a weighted cell.
    strata_limits = [
        "The study measures the arm means and the ATE on rows with pooled targeting, complete "
        "data, no id and repeats=1. The regime means and their contrasts, which the "
        "construction also reports, are not measured and match no row.",
        "Measured at n = 1,000 with 5 folds and three strata whose smallest share is 0.2, so "
        "about 200 rows and about 17 treated rows per stratum-fold. The key holds neither the "
        "fold count nor the stratum shares. With 10 folds at n = 500 the fit refuses about 14% "
        "of samples for an empty stratum-fold arm, and that refusal is an error, never a silent "
        "estimate. More folds or smaller strata leave fewer rows per fold plug-in and were not "
        "measured.",
        "Every learner of the study is a correctly specified parametric model. A flexible "
        "learner rests on the theory alone.",
        "The intervals are pointwise (simultaneous=False). The simultaneous band is not "
        "measured, so the row lists no band.",
        "With repeats above 1 the marginal estimate is the median of the draws' share "
        "mixtures, and such a fit matches no row.",
        "The unnormalised-curve control shows that the instrument resolves a gross "
        "normalisation error. The fold-local stratum share, against the whole-sample share, "
        "rests on the unit witnesses of tests/unit/test_fold_evaluated_strata_exact.py.",
        "The targeting control's learner sees neither W1 nor the stratum. It shows that "
        "targeting repairs a stratum-blind initial fit, not a subtle misspecification within a "
        "stratum.",
    ]
    outcome_limits = {
        "binary": [
            "On the binary outcome the smallest stratum-arm holds about 38 rows of the rarer "
            "outcome value at n = 1,000 (5th percentile about 30). With fewer, the Wald interval "
            "misses on the side of the rarer value: with about 6 such rows on average, ey[1] in "
            "the smallest stratum covered 0.909 and the stacked stratified fit 0.9155 on the same "
            "draws (sparse_event_diagnostic, no verdict).",
            "The share term of the marginal curve carries too little of the variance on a "
            "binary outcome to be resolved there. It is tested on the bounded outcome, and its "
            "formula does not read the outcome type.",
        ],
        "continuous": [
            "The bounded outcome is a beta law on (0, 1) with q_bounds=(0, 1). The share term "
            "of the marginal curve carries 27% of the marginal ATE variance there, and a fit "
            "without it fails its band.",
        ],
    }
    for weighted in (False, True):
        for kind, outcome in (("binary", BINARY), ("continuous", BOUNDED)):
            scenario = ("binary_" if kind == "binary" else "") + (
                "weighted" if weighted else "unweighted"
            )
            weight_limits = (
                [
                    "The study measures the known weight 1 + 1.5 W2, which varies inside every "
                    "stratum."
                ]
                if weighted
                else []
            )
            rows.append(
                point_row(
                    f"T40.{kind}_weighted" if weighted else f"T40.{kind}",
                    ["fold-evaluated-strata"],
                    families=("P1",),
                    outcome=outcome,
                    weighting="fixed" if weighted else "none",
                    splitting=("fold_evaluated",),
                    qualifiers=["strata"],
                    cells=[scenario],
                    # Roadmap: X28.
                    limits=[*strata_limits, *outcome_limits[kind], *weight_limits],
                )
            )
    # X11 (m) (X11 PR E2): the learned-rule value inside baseline strata, E1's construction
    # with the fold rule as the regime. The qualifier ``strata`` keys it, so T24 never covers
    # it. A rule learner keys ``rule_learner_<loss>`` beside ``strata``, fold targeting and
    # clusters key other axes and ``repeats`` above 1 keys ``repeated``, so each of those
    # compositions matches no row. The rows run over the outcome kind and the weighting,
    # because each outcome has a weighted cell. The numbers are the committed results of the
    # study (``tests/canonical/learned_rule_strata``).
    learned_strata_limits = [
        "The study measures the plug-in rule learner (LearnedRule()) on rows or with a known "
        "weight, with pooled targeting, complete data, no id and repeats=1. A rule-learner "
        "loss, fold targeting, clusters or repeats above 1 with strata matches no row.",
        "The target is data-adaptive: the boundary stratum's value varies with the learned "
        "rules, and a stratum the rules treat alike has a fixed target. Intervals are "
        "pointwise (simultaneous=False); the band and repeats > 1 are not measured. The rule "
        "boundary was never placed in the smallest stratum.",
        "Every outcome learner of the study is a correctly specified parametric model on "
        "(A, W1, W2, S). A flexible learner rests on the theory alone.",
        "The unnormalised-curve control and, on the bounded outcome, the share-dropped "
        "control show that the instrument resolves a gross normalisation error and a missing "
        "share term. The fold-local stratum share rests on the unit witnesses.",
        "The targeting control's learner sees neither W1 nor the stratum, and each of its "
        "truths is the harness refit with that learner. It shows that targeting repairs a "
        "stratum-blind initial fit at a learned rule, not a subtle misspecification within a "
        "stratum.",
    ]
    learned_outcome_limits = {
        "binary": [
            "Measured at n = 1,000 with 5 folds and three strata whose smallest share is 0.2, "
            "on laws whose blip has a nonzero slope at the rule boundary: 1.5 on a bounded "
            "outcome and 3.0 on the logit scale on a binary outcome. The boundary fell in a "
            "stratum of share 0.35 (bounded) or 0.45 (binary), and the five fold rules "
            "disagreed on about 8% and 14% of that stratum's rows. With a weaker margin the "
            "fold rules disagree on more of the sample, the target moves with them, and the "
            "interval under-covers because the variance of learning the rule is not yet "
            "negligible. At the binary blip 0.1 - 0.3 W1 the study's diagnostic cell reads "
            "coverage 0.915 to 0.939 in every stratum and marginally, with the fold rules "
            "disagreeing on 44% of the boundary stratum. At -0.6 + 1.5 W1 the boundary "
            "stratum reads an SE ratio of 0.968 while the other strata are calibrated. The "
            "unstratified learned-rule fit under-covers alike on the same draws, so this is "
            "the finite-sample weak-margin limit of the learned-rule value (roadmap F27, the "
            "weak_blip row of the learned-rule boundary study), not of the stratified "
            "construction.",
            "The share term of the marginal curve carries too little of the variance on the "
            "binary outcome to be resolved there. It is tested on the bounded outcome.",
        ],
        "continuous": [
            "Measured at n = 1,000 with 5 folds and three strata whose smallest share is 0.2, "
            "on a beta law on (0, 1) with q_bounds=(0, 1) whose blip has slope 1.5 at the rule "
            "boundary. The boundary fell in a stratum of share 0.35, and the five fold rules "
            "disagreed on about 8% of that stratum's rows. With a weaker margin the fold rules "
            "disagree on more of the sample and the interval under-covers, as the "
            "unstratified learned-rule fit does (roadmap F27, the weak_blip row of the "
            "learned-rule boundary study).",
        ],
    }
    for weighted in (False, True):
        for kind, outcome in (("binary", BINARY), ("continuous", BOUNDED)):
            scenario = ("binary_steep" if kind == "binary" else "") + (
                ("_weighted" if kind == "binary" else "weighted")
                if weighted
                else ("" if kind == "binary" else "unweighted")
            )
            weight_limits = (
                [
                    "The study measures the known weight 1 + 1.5 W2, which varies inside every "
                    "stratum."
                ]
                if weighted
                else []
            )
            rows.append(
                point_row(
                    f"T41.{kind}_weighted" if weighted else f"T41.{kind}",
                    ["learned-rule-strata"],
                    families=("P11",),
                    outcome=outcome,
                    weighting="fixed" if weighted else "none",
                    splitting=("fold_evaluated",),
                    qualifiers=["strata"],
                    cells=[scenario],
                    # Roadmap: X11, F27.
                    limits=[
                        *learned_strata_limits,
                        *learned_outcome_limits[kind],
                        *weight_limits,
                    ],
                )
            )
    # X11 (e) (X11 PR F1): the stacked report of the learned-rule value, ``cv_evaluation=False``
    # with pooled targeting, keyed ``stacked``. Fold targeting keys ``fold_targeted``, strata
    # key ``strata``, a rule learner keys ``rule_learner_<loss>`` and ``repeats`` above 1 keys
    # ``repeated``, so each of those compositions matches no row, and neither does a weighted
    # clustered fit or one under the t reference. The study's cluster cell passed every clause
    # of its pre-declared ``UNEQUAL_CLUSTERS_RULE`` (``tests/studies/learned_rule_stacked.py``),
    # so ``T42.clustered`` declares ``unequal_clusters`` with the measured scope in its limits,
    # and ``point_key`` still adds the qualifier, which keeps every fold-evaluated row off such
    # a fit. The numbers are the committed results (``tests/canonical/learned_rule_stacked``).
    stacked_limits = [
        "The study measures the pointwise stacked interval of the plug-in rule (LearnedRule()) "
        "at nominal n = 2,000 with 10 folds, repeats=1, pooled targeting, complete data and "
        "the RM30 logistic learners, in three settings: equal folds on rows, a known weight, "
        "and 200 clusters. Strata, fold targeting, a rule-learner loss, repeats above 1 and "
        "weights with clusters under the stacked report match no row. The key holds neither "
        "the fold count, the sample size nor the learner, so another n, V or learner reads "
        "supported and was not measured.",
        "The target is data-adaptive: sum_v (W_v/W) Psi_{d_v}(P0), each fold weighted by its "
        "share of the rows (of the weight mass under weights=). At unequal folds it is not the "
        "fold-evaluated target. The calibration verdicts cannot tell the two targets apart in "
        "these cells. The weighting rests on the unit witnesses and the harness's fold-weight "
        "check.",
        "The stacked variance is not guaranteed to be at least the fold-evaluated second "
        "moment, because the cross term of the variance identity can be negative. Over the "
        "primary replications the mean cross term is -0.09% to -0.16% and the between-fold "
        "term +0.02% to +0.03% of that second moment, which moves the SE by under 0.1%, far "
        "below the study's resolution, so no calibration reading is attributed to them. Both "
        "terms scale as V/n and are unmeasured at a smaller n or a larger V.",
        "The omitted-variable bound of a stacked fit weights each fold rule by its fold's "
        "share of the weight mass; this study does not measure it.",
        "No comparator: R polle's Algorithm 4 is the construction's source, not a pinned "
        "comparator.",
    ]
    unequal_clusters_limits = [
        "The cluster cell passed the study's pre-declared unequal_clusters rule, so this row "
        "declares unequal cluster sizes. It claims only the measured scope: about 200 clusters "
        "of size 5 to 15 in 10 folds, the size rising with the cluster's outcome effect "
        "(size-curve correlation 0.891, curve ICC 0.077), with no weights. Fits with 40 to 199 "
        "clusters share the key. The law's oracle puts the stacked ratio bias at about -0.03 SD "
        "at 40 clusters, but the interval was not measured there. A fit under the t reference "
        "(fewer than 40 clusters) matches no row.",
        "The fold-evaluated report keeps unequal_clusters by theory, not by a failed verdict: "
        "its ratio bias grows as V/sqrt(J) in SDs. On the same draws its error minus the "
        "stacked report's error is -0.00213 (MC SE 0.000015), about -0.11 stacked SDs, and the "
        "oracle puts its bias at about -0.29 SD at 40 clusters. At 200 clusters its interval "
        "would pass the same bands.",
    ]
    for suffix, weighting, dependence, qualifiers, cell, extra in (
        ("rows", "none", "iid", (), "rows", []),
        (
            "weighted",
            "fixed",
            "iid",
            (),
            "weighted",
            [
                "The study measures the known weight w = 1 + 1.5 * 1{W1 > 0} at the "
                "misspecified_limit law. Its calibration SE ratio below 1 (0.986) matches the "
                "fold-evaluated compositions cell of the same law (0.969) and is a property of "
                "that law. A fit with weights declared estimated reads experimental."
            ],
        ),
        (
            "clustered",
            "none",
            "clustered",
            ("unequal_clusters",),
            "clustered",
            unequal_clusters_limits,
        ),
        (
            "clustered_equal_sizes",
            "none",
            "clustered",
            (),
            "clustered",
            [
                "The cluster cell draws unequal sizes that rise with the outcome effect. Equal "
                "sizes are the case in which neither report carries a ratio bias, and the same "
                "variance rule applies, but no cell draws them under the stacked report. A "
                "weighted clustered fit or a fit under the t reference matches no row.",
            ],
        ),
    ):
        rows.append(
            point_row(
                f"T42.{suffix}",
                ["learned-rule-stacked"],
                families=("P11",),
                weighting=weighting,
                splitting=("stacked",),
                dependence=dependence,
                qualifiers=qualifiers,
                cells=[cell],
                # Roadmap: X11.
                limits=[*stacked_limits, *extra],
            )
        )
    # X11 (a) (X11 PR F2): the in-sample fit of one plug-in rule learned on every row,
    # ``cross_fit=False``, keyed ``in_sample`` with the learner families. The row declares both
    # families ``parametric`` and nothing else, because the study's declared support condition
    # held: both primary tests, every ``interval_calibration`` verdict and the
    # ``targeting_necessity`` verdicts passed. An adaptive learner keys ``adaptive``, known
    # treatment probabilities key ``known`` and ``known_mechanism``, and a rule learner keys
    # ``rule_learner_family`` and ``rule_learner_<loss>``, so each of those fits matches no row.
    # The numbers are the committed results (``tests/canonical/learned_rule_in_sample``).
    rows.append(
        point_row(
            "T43",
            ["learned-rule-in-sample"],
            families=("P11",),
            splitting=("in_sample",),
            options={
                "outcome_learner_family": "donsker",
                "treatment_learner_family": "donsker",
            },
            cells=["non_exceptional", "misspecified_limit"],
            # Roadmap: X11.
            limits=[
                "The study measures the pointwise in-sample interval of the plug-in rule "
                "(LearnedRule(), cross_fit=False) at n = 2,000 on two RM30 laws: one whose "
                "interaction logistic outcome model is correct (non_exceptional) and one whose "
                "model cannot represent the blip (misspecified_limit), both marked parametric, "
                "with a correct logistic treatment model. Binary outcome and treatment, iid "
                "rows, no weights. Rule learners, known treatment probabilities, weights, "
                "clusters, strata, continuous outcomes and more than two arms match no row. "
                "A fit with fewer than 2,000 rows, or an outcome model of more than 6 columns, "
                "reads experimental. Within that size the key holds neither n nor the learner "
                "beyond its family, so a larger n or another parametric learner reads supported "
                "and was not measured.",
                "The target is Psi_{d_n}(P0), the value of the one rule learned on every row. "
                "At this size the calibration verdicts cannot tell it from the fold-average "
                "target of the cross-fitted fit: the SD of the gap between the two targets is "
                "0.008 (non_exceptional) and 0.015 (misspecified_limit) error SDs. The unit "
                "witnesses establish which rule the truth reads, and that known treatment "
                "probabilities enter the clever covariate; no verdict here sees either.",
                "The in-sample point is optimistic: the primary standardized bias is +0.16 "
                "(non_exceptional) and +0.21 (misspecified_limit) error SDs. A passed bias leg "
                "means within 0.25 SD at n = 2,000, not unbiased. The bias was measured at "
                "n = 2,000 only. Theory makes it vanish beside the SE as n grows once the rule "
                "settles (C3a), and smaller samples lean further.",
                "The interval needs the learned rule to settle (C3a). For a fixed-form outcome "
                "model whose limit benefit is near zero, the rule changes between samples and "
                "the point leans further: with RM30's drop_w1 learner the rule flipped in "
                "19.4% of draws, and the targeted bias was +0.13 SD on settled draws, +1.07 SD "
                "on flipped ones and +0.31 SD overall, with coverage 0.938. The row covers such "
                "fits, and no check in the package detects them.",
                "The necessity learner WithoutW1MainLogistic replaced the plan's drop_w1 "
                "learner before the run, because the drop_w1 rule does not settle at this n "
                "(C3a): from the law it flips in about 17.5% of samples. Cross-fitted, the same "
                "drop_w1 learner on the same law reads -0.009 SD (learned-rule-cvtmle).",
                "Adaptive in-sample outcome learners are outside the row: they key adaptive "
                "and warn (InSampleLearnerWarning), and the interpolating control's SE ratio "
                "of 0.391, with coverage 0, shows why.",
                "One declared misspecified_limit calibration draw of 7,200 raised two lbfgs "
                "convergence warnings, in the fit and in its truth refit, and was kept. No "
                "primary fit warned.",
                "No comparator: no maintained package fits the in-sample learned-rule TMLE.",
            ],
        )
    )
    # X11 (c) (X11 PR G): the learned rule beside known regimes (``interventions=``), with each
    # known value and each contrast ``ate_learned_rule``, keyed ``known_regimes``. One row for
    # each report, because the study's declared support condition held for both: the five
    # primary tests, every ``interval_calibration``, ``conservative_coverage`` and
    # ``contrast_covariance`` verdict of that report's labels, and the ``targeting_necessity``
    # verdicts passed. A row labels every estimate of a fit, so each covers the three P11 names.
    # Weights, clusters, strata, fold targeting, a rule learner, repeats above 1, the in-sample
    # fit and known treatment probabilities key other axes or qualifiers, so each of those
    # compositions matches no row. The numbers are the committed results
    # (``tests/canonical/learned_rule_contrast``).
    contrast_limits = [
        "The study measures the pointwise intervals of the plug-in rule (LearnedRule()) beside "
        "Static(1) and Static(0) at n = 2,000 with 10 equal folds, repeats=1, pooled "
        "targeting, the RM30 interaction logistic outcome model and a correct logistic "
        "treatment model fitted by maximum likelihood, on two RM30 laws. Binary outcome and "
        "treatment, iid rows, no weights. The key holds neither n, the fold count nor the "
        "learner, so another n, V or learner reads supported and was not measured.",
        "The key also covers compositions no cell measured: reference= naming the learned "
        "rule (sign-flipped contrasts), known dynamic Rule regimes and more than two known "
        "regimes. Each rests on the unit witnesses W-c1 and W-c2 and the linearity argument, as "
        "T38.split_mean does for its repeat count. A Stochastic regime, a subclass of Static "
        "or Rule and a user-written known density key known_stochastic_regimes, and a "
        "NaturalCourse() keys natural_course, so none of them matches these rows; the rows T58 "
        "of the learned-rule-contrast-comparators study cover them.",
        "On the misspecified_limit law (conservative_coverage) the cells claim coverage of each "
        "parameter at or above 0.92 when the outcome model cannot represent the treated arm, "
        "not SE calibration, and the study does not show that these intervals are "
        "conservative. The reported curves omit the treatment model's projection term. "
        "Corollary 2 (eq. 11) of van der Laan and Luedtke (2015) makes that variance "
        "conservative for a maximum-likelihood g in a correct model, and the paper extends "
        "this to the cross-validated TMLE by analogy only; the contrasts' version is the "
        "research session's own derivation, not a statement in the paper. On this law the "
        "omitted term is negligible (predicted SE ratio at most 1.0005), so the study tests "
        "neither conservativeness nor the analogy.",
        "The known_0 cells read an outcome arm the model represents correctly (the two laws "
        "share Qbar0(0, W)), so they are not misspecified-outcome evidence.",
        "The misspecified-outcome coverage was measured only with a correct parametric g "
        "fitted by maximum likelihood. A known g (treatment_probabilities=, which keys "
        "known_mechanism and matches no row) and a super-learner g were not measured.",
        "The necessity pair reads the contrast against Static(0) only. Against Static(1) the "
        "drop_w1 learner's limit rule is Static(1), so that contrast is degenerate: it was "
        "exactly zero in 62% of the 4,000 pilot draws.",
        "Pointwise intervals: the simultaneous band of a contrast fit refuses. No comparator: "
        "no maintained package fits a cross-validated TMLE of a learned rule beside known "
        "regimes.",
        "The harness counts solver warnings: one necessity draw of 1,200 raised two and was "
        "kept, and no primary, calibration or coverage draw warned. No rule reads the counts.",
    ]
    # The realized SE ratio and coverage of each positive, in the order value, Static(1),
    # Static(0), the contrast against Static(1), the contrast against Static(0).
    contrast_measured = {
        "fold_evaluated": (
            "The non_exceptional calibration positives read SE ratios of 0.975, 0.999, 1.004, "
            "0.996 and 0.993 with coverage 0.946, 0.950, 0.956, 0.948 and 0.953 (5,600 draws). "
            "The misspecified_limit positives read SE ratios of 0.997, 1.004, 1.003, 0.996 and "
            "0.991 with coverage 0.950, 0.951, 0.951, 0.947 and 0.942 (3,200 draws). The lowest "
            "primary cell, the contrast against Static(0), read SE ratio 0.970 and coverage "
            "0.937 at 1,200 draws, inside the primary rules; its calibration cell reads 0.993 "
            "and 0.953."
        ),
        "stacked": (
            "The non_exceptional calibration positives read SE ratios of 0.975, 0.999, 1.004, "
            "0.996 and 0.993 with coverage 0.946, 0.950, 0.956, 0.948 and 0.953 (5,600 draws). "
            "The misspecified_limit positives read SE ratios of 0.997, 1.004, 1.003, 0.995 and "
            "0.991 with coverage 0.950, 0.951, 0.951, 0.947 and 0.942 (3,200 draws). The "
            "stacked point equals the fold-evaluated one at equal folds without weights, as in "
            "every draw here, so the primary and necessity verdicts read it too. Without weights "
            "or clusters the folds of a covered fit differ by a few rows, and only the variance "
            "rule differs."
        ),
    }
    for report in ("fold_evaluated", "stacked"):
        rows.append(
            point_row(
                f"T44.{report}",
                ["learned-rule-contrast"],
                families=("P11",),
                splitting=(report,),
                qualifiers=["known_regimes"],
                cells=["non_exceptional", "misspecified_limit"],
                # Roadmap: X11.
                limits=[contrast_measured[report], *contrast_limits],
            )
        )
    # X123 (d): the learned rule beside known stochastic regimes (``known_stochastic_regimes``)
    # and the natural course (``natural_course``), each beside ``known_regimes``. Three rows per
    # report, as ``SUPPORT_ROWS`` of ``tests/studies/learned_rule_contrast_comparators.py``
    # declared them before the run, because each declared condition held: the primary tests of
    # the row's tags, every ``interval_calibration`` verdict of its tags under that report, every
    # ``conservative_coverage`` and ``contrast_covariance`` verdict of its contrasts under that
    # report, and, for the combined and stochastic rows, the ``targeting_necessity`` verdicts. A
    # row labels every estimate of a fit. The numbers are the committed results
    # (``tests/canonical/learned_rule_contrast_comparators``).
    comparator_limits = [
        "The study measures the pointwise intervals of the plug-in rule (LearnedRule()) at "
        "n = 2,000 with 10 equal folds, repeats=1, pooled targeting, the RM30 interaction "
        "logistic outcome model and a correct logistic treatment model fitted by maximum "
        "likelihood, on two RM30 laws, in two fits per draw: beside Static(0), coin (treat "
        "with probability 0.5), offer (treat with probability 0.5 where W1 > 0) and "
        "NaturalCourse(), and beside NaturalCourse() alone. Binary outcome and treatment, iid "
        "rows, no weights. The key holds neither n, the fold count, the learner nor the "
        "density, so another n, V, learner or known density reads supported and was not "
        "measured.",
        "The primary tests (1,600 draws, all eleven parameters) read coverage 0.939 to 0.955, "
        "SE ratios 0.974 to 1.035 and standardized biases -0.018 to +0.029. The necessity pair "
        "reads the contrast against offer: the targeted fit with the drop_w1 learner reads "
        "standardized bias -0.020 and its untargeted plug-in +3.58.",
        "On the misspecified_limit law (conservative_coverage, 4,000 draws) the cells claim "
        "coverage of each contrast at or above 0.92 when the outcome model cannot represent the "
        "treated arm, not SE calibration or conservativeness. The contrasts read coverage "
        "0.943 to 0.949 and SE ratios 0.979 to 1.007 under either report.",
        "The covariance is needed: read at correlation one the contrasts cover 0.047 to 0.529, "
        "and read as independent their SE ratios are 1.34 to 2.25.",
        "One misspecified_limit draw of 4,000 raised five lbfgs convergence warnings and six "
        "necessity draws of 1,200 one or two; each was kept, and removing them moves no verdict. "
        "No primary or calibration draw warned. Pointwise intervals only. No comparator: no "
        "maintained package fits a cross-validated TMLE of a learned rule beside these "
        "comparators.",
    ]
    comparator_measured = {
        "stochastic": (
            "The non_exceptional calibration positives (10,000 draws) of coin, offer and the "
            "contrasts against Static(0), coin and offer read SE ratios of 1.010, 1.012, 0.994, "
            "0.987 and 0.977 with coverage 0.953, 0.955, 0.947 to 0.948. The contrast against "
            "offer reads 0.977 with 99% interval 0.959 to 0.996 under either report, inside the "
            "band, so its SE is about 2% small at n = 2,000. The misspecified-law cells measure "
            "coverage only; the shared-g projection term is predicted negligible on that law."
        ),
        "natural_course": (
            "The non_exceptional calibration positives (10,000 draws) of the natural-course mean "
            "and the contrast against it read SE ratios of 1.008 to 1.010 and 0.986 to 0.989 "
            "with coverage 0.952 and 0.947, from either fit and report. With a misspecified "
            "outcome model and a maximum-likelihood g there is no conservativeness result: the "
            "reported variance misses Var(P) - 2 Cov(D_N, P), of either sign, predicted about "
            "0.998 as an SE ratio on misspecified_limit, where the contrasts read 0.980 to 0.983 "
            "and coverage 0.946 to 0.947. A natural course beside a static or rule regime shares "
            "this key without being fitted; its learned column moves through the joint "
            "fluctuation by about 0.05 SE, and the row rests that composition on the stacking "
            "argument."
        ),
    }
    comparator_rows = {
        "combined": (
            ("known_regimes", "known_stochastic_regimes", "natural_course"),
            [comparator_measured["stochastic"], comparator_measured["natural_course"]],
        ),
        "stochastic": (
            ("known_regimes", "known_stochastic_regimes"),
            [comparator_measured["stochastic"]],
        ),
        "natural_course": (
            ("known_regimes", "natural_course"),
            [comparator_measured["natural_course"]],
        ),
    }
    for comparator_row, (comparator_qualifiers, comparator_texts) in comparator_rows.items():
        for report in ("fold_evaluated", "stacked"):
            rows.append(
                point_row(
                    f"T58.{comparator_row}.{report}",
                    ["learned-rule-contrast-comparators"],
                    families=("P11",),
                    splitting=(report,),
                    qualifiers=comparator_qualifiers,
                    cells=["non_exceptional", "misspecified_limit"],
                    # Roadmap: X123.
                    limits=[*comparator_texts, *comparator_limits],
                )
            )
    # X11 (f) (X11 PR I): the value of the optimal rule, the fixed parameter Psi_d0, read from the
    # fold-evaluated CV-TMLE of the learned-rule value, keyed family ``P12``. One row, for the
    # fold-evaluated report on rows with the known treatment mechanism, because the study's
    # declared support condition held: the primary bias leg, coverage floor and SE sanity, every
    # ``interval_calibration`` verdict and the ``optimal_target_control`` verdict passed. An
    # estimated g drops ``known_mechanism``, and repeats above 1, clusters, fold targeting, a
    # rule learner, the stacked report and more than two arms key other axes or qualifiers, so
    # each of those compositions matches no row. The numbers are the committed results
    # (``tests/canonical/learned_rule_optimal_value``).
    rows.append(
        point_row(
            "T46",
            ["learned-rule-optimal-value"],
            families=("P12",),
            splitting=("fold_evaluated",),
            qualifiers=("known_mechanism",),
            cells=["non_exceptional", "wrong_limit"],
            # Roadmap: X11.
            limits=[
                "The study measures the pointwise interval of the value of the optimal rule "
                "(OptimalRuleValue(), estimands=['ey_optimal_rule']) at n = 2,000 on one law: a "
                "binary treatment and outcome, ten equal folds, pooled targeting, the plug-in "
                "rule, repeats=1, iid rows, no weights, strata or known regimes. The treatment "
                "mechanism is known (treatment_probabilities=). The outcome model is a "
                "correctly specified parametric logistic model, so its limit rule is the "
                "optimal rule, and the blip 0.1 + W1 has no tie set and a bounded density at 0 "
                "(margin exponent 1, verified analytically). The key sees neither the learner, "
                "the law nor n, so a misspecified or flexible learner, a law with ties, a "
                "steeper margin or another n reads supported and was not measured.",
                "The interval covers the optimal value only up to the regret, the gap between "
                "the optimal value and the value of the fold rules, which is O_P(1/n) under "
                "these conditions. The calibration cell's mean regret is 0.00138, 0.09 "
                "estimate SDs: against the optimal value it reads standardized bias -0.088, SE "
                "ratio 0.997 and coverage 0.949 (13,200 draws), and against the realized rule "
                "value +0.004, 1.006 and 0.952. The primary bias interval, -0.0026 to -0.0007 "
                "(1,600 draws), excludes zero because of the regret, and the regret's spread "
                "lowers the SE ratio against the optimal value by about 0.9%. One n is "
                "measured, so the rate is not shown.",
                "The target control runs at n = 2,500, not 2,000. With a learner whose limit "
                "rule treats nobody while the optimal rule treats 29.3%, the interval covers the "
                "value of the learner's limit rule and misses the optimal value: coverage 0.09 "
                "of the optimal value, 0.958 of the realized rule value, mean regret 0.0450.",
                "An estimated g is a reading, not a claim, and has no row: at 1,200 draws its "
                "bias interval is -0.0026 to -0.0004, its SE ratio 0.975 and its coverage 0.948 "
                "(99% interval 0.930 to 0.963). Such a fit drops known_mechanism and reads "
                "experimental.",
                "On a law whose blip is zero on 60% of the population no claim is made. The "
                "interval under-covers there, coverage 0.912 with SE ratio 0.888 against the "
                "optimal value and 0.919 with 0.893 against the realized rule value, because "
                "the fold rules do not settle on the tie set (disagreement 0 to 0.735, mean "
                "0.280), not because of the regret (mean 0.00086).",
                "A rule learner, clusters, repeats above 1, fold targeting, the stacked report, "
                "more than two arms and an estimated g stay experimental. Weights, strata, known "
                "regimes beside the optimal value, the in-sample fit and an intermediate held "
                "at a level, each with the known mechanism, have the rows T57. No comparator: "
                "no maintained package fits a cross-validated TMLE of the value of the optimal "
                "rule. No draw raised a solver warning.",
            ],
        )
    )
    # X11 (j) (X11 PR J): the plug-in rule at A with a binary intermediate held at each level
    # (``intermediate=``), keyed ``missing=("intermediate",)``, and a known regime through the
    # same fold-evaluated controlled-direct-effect path. Two rows, for the fold-evaluated report
    # on rows, because the study's declared support conditions held: for T47 the primary bias
    # leg, coverage floor and SE sanity at both levels, every learned ``interval_calibration``
    # verdict and the ``targeting_necessity`` verdicts; for T48 every known-rule
    # ``interval_calibration`` verdict. Weights, clusters, strata, fold targeting, repeats above
    # 1, the stacked and in-sample reports, more than two arms, a known g and a rule learner key
    # other axes or qualifiers or refuse, so each of those compositions matches no row. The
    # numbers are the committed results (``tests/canonical/learned_rule_intermediate``).
    intermediate_limits = [
        "The study measures one law at n = 2,000: a binary treatment, outcome and intermediate, "
        "ten equal folds, pooled targeting, repeats=1, iid rows, and no weights, clusters, "
        "strata, fold targeting, stacked report or contrasts. The outcome, treatment and "
        "intermediate models are correctly specified parametric logistic models, fitted in "
        "every cell. The key holds neither the learner, the law nor n, so a flexible learner, "
        "another law or another n reads supported and rests on the theory alone.",
        "Positivity: the smallest g0 q0 on the support is 0.045, and along the learned rules it "
        "is 0.11 (z = 0) and 0.19 (z = 1). A law with q0(z | a, W) nearer 0 is not measured.",
        "A rule learner with intermediate= refuses (X11 (j2)), and so do a non-binary "
        "intermediate (X63), strata under cv_evaluation=True (X28) and the placebo of a level "
        "in refute. Weights, clusters, fold targeting, "
        "repeats, the stacked and in-sample reports, three or more arms and a known g stay "
        "experimental. No comparator: no maintained package fits a learned rule with an "
        "intermediate held fixed. No draw failed or raised a solver warning.",
    ]
    rows.append(
        point_row(
            "T47",
            ["learned-rule-intermediate"],
            families=("P11",),
            missing=("intermediate",),
            splitting=("fold_evaluated",),
            cells=["cde_z0", "cde_z1", "learned_z0", "learned_z1", "drop_w1_z0", "drop_w1_z1"],
            # Roadmap: X11.
            limits=[
                "The study measures the pointwise interval of the plug-in rule (LearnedRule()) "
                "fitted with intermediate=, one result per level of the intermediate. Each "
                "level's interval targets the value of that level's own fold rules, V^-1 sum_v "
                "E0 Qbar0(d^z_nv(W), z, W). That is neither the value of the optimal rule at "
                "that level nor the jointly optimal pair of treatment and intermediate. The "
                "optimal rules at the two levels differ on 30% of the population.",
                intermediate_limits[0],
                "The calibration positive reads SE ratio 0.998 (99% interval 0.985 to 1.010) "
                "and coverage 0.949 at z = 0, and 0.983 (0.971 to 0.996) and 0.946 at z = 1 "
                "(20,000 draws). The primary cells read coverage 0.946 and 0.931 and SE ratio "
                "1.002 and 0.977 (1,200 draws). Plug-in learned rules read slightly below 1 at "
                "n = 2,000, the between-fold covariance that T39 describes.",
                "Coverage is an average over samples. In samples whose learned rule sent few "
                "rows to one arm, the interval covered less, because the same sample that "
                "favors a one-sided rule overstates its value. At z = 1, 80 of 4,000 draws "
                "were such samples and covered 0.86 (section 'Draws whose rule sends few rows to "
                "one arm' of learned-rule-ovb-limits).",
                "The control without the factor 1{Z = z} / q of the clever covariate reads SE "
                "ratio 0.591 and 0.731, so the instrument resolves a variance missing that "
                "factor. With an outcome model that omits W1, a confounder of A, Z and Y, the "
                "untargeted plug-in is biased by +0.099 and -0.024 and targeting removes it; its "
                "limit rules treat everyone at z = 0 and nobody at z = 1, so the pair tests a "
                "gross misspecification, not a subtle one.",
                intermediate_limits[1],
                intermediate_limits[2],
            ],
        )
    )
    rows.append(
        point_row(
            "T48",
            ["learned-rule-intermediate"],
            families=("P5",),
            missing=("intermediate",),
            splitting=("fold_evaluated",),
            cells=["known_z0", "known_z1"],
            # Roadmap: X11.
            limits=[
                "The study measures one known rule, 1{W1 > 0}, and only its value, through the "
                "fold-evaluated controlled-direct-effect path at each level of the "
                "intermediate. The key also covers static regimes, contrasts between known "
                "regimes and any deterministic rule with a binary intermediate on that path, "
                "and none of those is measured. This is the measured path the learned fit "
                "reduces to bit for bit at a constant rule (W-j1). T30 (in sample, missing "
                "outcome) is a different configuration.",
                intermediate_limits[0],
                "The calibration positive reads SE ratio 1.007 (99% interval 0.990 to 1.025) "
                "and coverage 0.952 at z = 0, and 0.997 (0.980 to 1.015) and 0.949 at z = 1 "
                "(10,000 draws). The control without the factor 1{Z = z} / q reads SE ratio "
                "0.607 and 0.770.",
                "Positivity along the known rule: the smallest g0 q0 is 0.11 (z = 0) and 0.21 "
                "(z = 1).",
                intermediate_limits[2],
            ],
        )
    )
    # X11 (f3) (X11 PR 2): the value of the optimal rule under the five compositions PR 2 admits,
    # each with the known treatment mechanism: fixed weights (with the weighted population's own
    # mechanism supplied), strata, known regimes beside it (``ate_optimal_rule``), the in-sample
    # fit with the learner families of condition C5a, and an intermediate held at each level. One
    # P12 row per composition, as ``SUPPORT_ROWS`` of
    # ``tests/studies/learned_rule_optimal_compositions.py`` declared them before the run, because
    # each declared condition held: the primary bias leg, coverage floor and SE sanity of every
    # parameter of the setting, every ``interval_calibration`` verdict of its labels, and for the
    # weighted row both ``weighted_target_control`` verdicts. An estimated g drops
    # ``known_mechanism``, and the stacked report, fold targeting, repeats above 1, clusters, a
    # rule learner, estimated weights and more than two arms key other axes or qualifiers, so each
    # of those compositions matches no row. The numbers are the committed results
    # (``tests/canonical/learned_rule_optimal_compositions``).
    compositions_limits = [
        "The study measures n = 2,000 on one law per setting (RM30's non_exceptional law, and "
        "the learned-rule-intermediate law for the intermediate): a binary treatment and "
        "outcome, ten equal folds, pooled targeting, the plug-in rule, repeats=1 and iid rows, "
        "with a correctly specified parametric logistic outcome model, so its limit rule is the "
        "optimal rule of the setting. The key holds neither the learner, the law nor n, so a "
        "misspecified or flexible learner, a law with ties, a steeper margin or another n reads "
        "supported and was not measured. T57.in_sample alone narrows this: fewer than 2,000 rows, "
        "more than 6 outcome-model columns or an adaptive learner reads experimental.",
        "The interval covers the optimal value only up to the regret, the gap between the "
        "optimal value and the value of the fold rules. Its mean is 0.0012 to 0.0028 across "
        "the labels, and the calibration standardized bias against the fixed truth runs from "
        "-0.153 to +0.096.",
        "An estimated g drops known_mechanism and reads experimental, and so do estimated "
        "weights, the stacked report, fold targeting, repeats above 1, clusters, a rule "
        "learner and more than two arms. No comparator: no maintained package fits a "
        "cross-validated TMLE of the value of the optimal rule under these compositions. No "
        "fit failed, and no draw raised a solver warning.",
    ]
    compositions_rows: dict[str, dict[str, Any]] = {
        "weighted": {
            "weighting": "fixed",
            "qualifiers": ("known_mechanism",),
            "cells": [
                "weighted",
                "weighted__declared",
                "weighted__target_gap_control",
                "weighted__unweighted_rule_control",
            ],
            "limits": [
                "It covers fixed observation weights with the weighted population's own "
                "treatment mechanism supplied as treatment_probabilities=; the cell measures the "
                "weight 1 + A Y with g_w = g0 E[w | A, W] / E[w | W]. Supplying the design "
                "mechanism g0 beside weights that depend on the treatment or the outcome is the "
                "Fix-16 defect, which the key cannot see and no cell measures.",
                "The target is the optimal value of the weighted population, 0.690108 under "
                "1 + A Y, whose optimal rule treats a further 0.347 of the population. The "
                "calibration positive reads SE ratio 0.972 (99% interval 0.955 to 0.990) and "
                "coverage 0.940 (10,000 draws), so the SE is about 3% small at n = 2,000. Read "
                "against the unweighted optimal value the interval covers 0.000, and against "
                "the weighted value of the unweighted optimal rule 0.503 (1,200 draws).",
            ],
        },
        "strata": {
            "qualifiers": ("known_mechanism", "strata"),
            "cells": [
                "strata",
                "strata_all__declared",
                "strata_s0__declared",
                "strata_s1__declared",
            ],
            "limits": [
                "Each stratum of one binary baseline column targets its own optimal value, and "
                "the marginal estimate the optimal value. The calibration positives read SE "
                "ratios 0.989, 0.996 and 0.993 and coverage 0.946, 0.948 and 0.948 (marginal, "
                "W2 = 0, W2 = 1; 10,000 draws). The control without the stratum share reads SE "
                "ratio 0.50, so the instrument resolves a gross normalisation error only; the "
                "fold-local share rests on the unit witnesses.",
            ],
        },
        "known_regimes": {
            "qualifiers": ("known_mechanism", "known_regimes"),
            "cells": ["known_regimes", "contrast_1__declared", "contrast_0__declared"],
            "limits": [
                "It covers the contrasts ate_optimal_rule[...] of the optimal value against "
                "Static(1) and Static(0). The calibration positives read SE ratio 0.977 (99% "
                "interval 0.960 to 0.995) and 0.988 (0.970 to 1.006), coverage 0.937 and 0.941 "
                "(10,000 draws), so the SE of the contrast against Static(1) is about 2% small "
                "at n = 2,000. Other known regimes, and reference= naming the learned rule, "
                "read supported and were not measured.",
            ],
        },
        "in_sample": {
            "splitting": ("in_sample",),
            "qualifiers": ("known_mechanism",),
            "options": {
                "outcome_learner_family": "donsker",
                "treatment_learner_family": "known",
            },
            "cells": ["in_sample", "in_sample__declared"],
            "limits": [
                "It covers the in-sample fit (cross_fit=False) of the one rule learned on every "
                "row with a parametric outcome learner and the known mechanism, under condition "
                "C5a. The calibration positive reads SE ratio 1.000 (99% interval 0.982 to "
                "1.018), coverage 0.950 and standardized bias +0.096 against the optimal value "
                "(10,000 draws). Against the value of the rule it learned the standardized bias "
                "is +0.179: the in-sample lean, which the regret partly offsets.",
            ],
        },
        "intermediate": {
            "missing": ("intermediate",),
            "qualifiers": ("known_mechanism",),
            "cells": ["intermediate", "intermediate_z0__declared", "intermediate_z1__declared"],
            "limits": [
                "Each level z of a binary intermediate targets the optimal value with Z held at "
                "z, not the value of the total-effect rule. The calibration positives read SE "
                "ratio 0.984 and 1.002 and coverage 0.942 and 0.946 (z = 0, z = 1; 10,000 "
                "draws). The cell cannot tell a fit that ignores Z: the total-effect optimum is "
                "0.44 and 0.46 SEs from the two level truths. That rests on the bit-for-bit "
                "identity with the learned-rule fit, which learned-rule-intermediate measures, "
                "and on the unit witnesses.",
            ],
        },
    }
    for setting, declared in compositions_rows.items():
        own = declared.pop("limits")
        rows.append(
            point_row(
                f"T57.{setting}",
                ["learned-rule-optimal-compositions"],
                families=("P12",),
                splitting=declared.pop("splitting", ("fold_evaluated",)),
                # Roadmap: X11.
                limits=[*own, *compositions_limits],
                **declared,
            )
        )
    # P1 (c): the learned-rule value when the EP curve sets each fold's rule
    # (``LearnedRule(loss="ep", modifiers=...)``), keyed ``rule_learner_ep``. The plan named these
    # rows T49; the conditional-projection rows took T49 and T50 first. Two rows, for the
    # fold-evaluated report on rows, because every declared verdict of ``learned-rule-ep``
    # passed: the primary bias leg, coverage floor and SE sanity at both laws, every
    # ``interval_calibration`` positive at n = 16,000, the shrunken-SE and noise controls, and the
    # fold-locality control. The sizing reading admitted the rows (``T49_ADMITTED`` of
    # ``tests/studies/learned_rule_ep_properties.py``), and every row carries its ``T49_LIMITS``
    # sentence. The support key holds neither the sieve nor the final learner. The registered
    # ``learned-rule-ep-declared`` study measured a declared fixed-size sieve and a declared
    # final learner (P1 PR 1 part (v)): every gated cell passed, so both rows cite it, and any
    # declared sieve or final learner reads supported (plan 8.5). Its optimal-value cell with
    # the learner states no verdict, so ``ep_rule_condition`` of
    # ``cleverly.interventions.learned`` labels that one fit experimental. Weights, clusters,
    # fold targeting, repeats above 1, known regimes, a continuous outcome and an estimated g
    # for the optimal value key other axes or qualifiers, and three or more arms, an
    # intermediate and strata refuse. The numbers are the committed results
    # (``tests/canonical/learned_rule_ep`` and ``tests/canonical/learned_rule_ep_declared``).
    ep_limits = [
        "The study measures LearnedRule(loss='ep', modifiers=Modifiers(['W1', 'W2'], ...)) with "
        "sieve=None, the default sieve of six cosines of W1 plus the indicator of W2 with its "
        "size chosen by cross-validation over the inner folds, and the least-squares final "
        "stage, on unweighted rows with ten folds, pooled targeting, repeats=1 and no id, at "
        "two RM30 laws with the main-terms logistic outcome learner and a correct logistic "
        "treatment learner. The key holds neither the modifiers, the law, the learners nor n, "
        "so another modifier set, law, learner or n reads supported and rests on the theory "
        "alone.",
        "A declared sieve or final learner is measured with a fixed-size B-spline sieve and with "
        "a shallow gradient-boosting final learner (max_depth=2), each at n = 16,000 at both "
        "laws (learned-rule-ep-declared). The interval needs the fold rules to converge to a "
        "fixed rule (C3), which is a condition on the user's learner that the package cannot "
        "check; a more variable learner may need a larger n.",
        "Calibrated at n = 16,000 at these laws; at n = 4,000 the sizing pilot read an SE ratio "
        "of 0.970 and coverage 0.9365, about 6.5% excess error variance from learning the "
        "rule. The size moved from 4,000 to 16,000 after that pilot and before any declared "
        "draw.",
        "The exceptional law, where the effect is zero everywhere, under-covers: at n = 2,000 "
        "the coverage is 0.901 (99% interval 0.885 to 0.916) and the SE ratio 0.833. The fold "
        "curves have no fixed sign there, so condition C3 fails, and no check in the package "
        "detects such a law. The row makes no claim there.",
        "The fold-locality control, each fold's EP curve fitted on its own validation rows, "
        "covers 0.008 with a bias of 4.6 error SDs, so the instrument resolves a gross leak. "
        "The subtle leaks, the outer nuisances at the training rows and a size step that sees "
        "its inner fold, rest on the unit witnesses W-c2 and W-c3. No comparator: no maintained "
        "package fits a cross-validated TMLE of the value of an EP rule.",
    ]
    rows.append(
        point_row(
            "T51",
            ["learned-rule-ep", "learned-rule-ep-declared"],
            families=("P11",),
            splitting=("fold_evaluated",),
            qualifiers=["rule_learner_ep"],
            cells=[
                "non_exceptional",
                "misspecified_limit",
                "non_exceptional__declared",
                "misspecified_limit__declared",
                "S_nonexc_2k",
                "S_misspec_2k",
                "L_nonexc_2k",
                "L_misspec_2k",
                "nonexc__S",
                "misspec__S",
                "nonexc__L",
                "misspec__L",
            ],
            # Roadmap: P1.
            limits=[
                "The target is the fold average of the value of the rules the fit learned, not "
                "the value of the optimal rule. Only the T51.optimal cell sees whether the EP "
                "rule is a good rule: a learner that treats nobody still covers its own value.",
                *ep_limits[:3],
                "At n = 16,000 the SE ratio is 0.999 (99% interval 0.978 to 1.020) at "
                "non_exceptional and 1.008 (0.988 to 1.030) at misspecified_limit, with "
                "coverage 0.951 and 0.954 (7,200 draws each). At n = 2,000 it is 0.994 and "
                "0.983 with coverage 0.951 and 0.944, and at n = 1,000 it is 0.987 and 0.911 "
                "with coverage 0.948 and 0.918 (2,000 draws each), so at n = 1,000 at the "
                "misspecified law the SE is about 9% small. The key holds no sample size, so a "
                "smaller fit also reads supported.",
                "With the declared sieve (S) and the declared learner (L), at n = 16,000 the SE "
                "ratio is 0.996 and 0.992 for S and 0.998 and 0.996 for L at non_exceptional and "
                "misspecified_limit, with coverage 0.948 to 0.950 (12,000 draws each). At "
                "n = 2,000 the SE ratios are 0.929 and 0.952 for S and 1.010 and 0.954 for L, "
                "with coverage 0.9305 to 0.954 (2,000 draws each), so at that size the SE is up "
                "to about 7% small.",
                *ep_limits[3:],
                "The value gain over the plug-in rule is descriptive and carries no test.",
            ],
        )
    )
    rows.append(
        point_row(
            "T51.optimal",
            ["learned-rule-ep", "learned-rule-ep-declared"],
            families=("P12",),
            splitting=("fold_evaluated",),
            qualifiers=["known_mechanism", "rule_learner_ep"],
            cells=["optimal_known_g__declared", "optimal__S"],
            # Roadmap: P1.
            limits=[
                "The study measures the value of the optimal rule (estimands=['ey_optimal_rule']) "
                "with the EP rule given both adjustment columns and the treatment mechanism "
                "known (treatment_probabilities=), at the non_exceptional law only, at "
                "n = 16,000. An estimated g drops known_mechanism and reads experimental.",
                ep_limits[0],
                ep_limits[2],
                "A declared sieve is measured with a fixed-size B-spline sieve "
                "(learned-rule-ep-declared): SE ratio 0.997 (99% interval 0.981 to 1.014) and "
                "coverage 0.947 (12,000 draws), with a bias of -0.00046 that is the regret of the "
                "rules learned at n = 16,000. A declared final learner reads experimental for the "
                "optimal value: no limit is claimed for it, and its cell states no verdict.",
                "The interval covers the optimal value only up to the regret of the EP limit "
                "rule, the sign of the projection of the effect on the largest default member, "
                "which differs from the optimal rule on 0.98% of the population and gives up "
                "2.4e-5 of value, 0.005 SE at n = 16,000. The cell reads SE ratio 0.985 (99% "
                "interval 0.965 to 1.007), coverage 0.947 and standardized bias -0.070 (7,200 "
                "draws); the bias interval, -0.00053 to -0.00021, excludes zero and lies inside "
                "the margin. On a law where the sign of the effect is not that of a function in "
                "the sieve, the regret does not vanish and the interval covers the value of the "
                "limit rule instead.",
                *ep_limits[3:],
            ],
        )
    )
    rows.append(
        point_row(
            "T25",
            ["mar-tmle"],
            families=("P1",),
            missing=("outcome",),
            cells=["binary_mar_observational"],
        )
    )
    for suffix, outcome, treatment, families, cell in (
        ("binary", BINARY, ("binary",), ("P1", "P2"), "binary_mar_two_arm_stacked"),
        ("continuous", BOUNDED, ("binary",), ("P1",), "continuous_mar_two_arm_stacked"),
        ("three_arm", BINARY, ("arms3",), ("P1", "P2"), "binary_mar_three_arm_stacked"),
        ("three_arm_continuous", BOUNDED, ("arms3",), ("P1",), "continuous_mar_three_arm_stacked"),
    ):
        rows.append(
            point_row(
                f"T26.{suffix}",
                ["stacked-mar-arm-indexed-cvtmle"],
                families=families,
                outcome=outcome,
                missing=("outcome",),
                treatment=treatment,
                splitting=("stacked",),
                kinds=frozenset({"point", "wald", "band"}),
                cells=[cell],
            )
        )
    rows += rows_over(
        point_row(
            "T27",
            ["mar-natural-course-tmle"],
            families=("P4",),
            missing=("outcome",),
            cells=["binary_mar_natural_course", "continuous_mar_natural_course"],
        ),
        "outcome",
        {"binary": BINARY, "continuous": BOUNDED},
    )
    rows.append(
        point_row(
            "T28",
            ["stacked-mar-natural-course-cvtmle"],
            families=("P4",),
            missing=("outcome",),
            splitting=("stacked",),
            cells=["binary_mar_natural_course_flexible"],
        )
    )
    attributable = ("P1", "P4")
    # The band kind follows BAND_CELLS: the study has no band cell of the continuous or the
    # stacked three-arm configuration (mar_attributable_properties.BAND_SCENARIOS).
    for suffix, kwargs, cell, banded in (
        ("binary", {}, "binary_mar_attributable", True),
        ("continuous", {"outcome": BOUNDED}, "continuous_mar_attributable", False),
        ("three_arm", {"treatment": ("arms3",)}, "three_arm_mar_attributable", True),
        ("binary_stacked", {"splitting": ("stacked",)}, "binary_mar_attributable_cvtmle", True),
        (
            "three_arm_stacked",
            {"treatment": ("arms3",), "splitting": ("stacked",)},
            "three_arm_mar_attributable_cvtmle",
            False,
        ),
        ("weighted", {"weighting": "fixed"}, "binary_mar_attributable_weighted", True),
        (
            "clustered",
            {
                "dependence": "clustered",
                "limits": ["Measured at 100 equal clusters of 20 rows."],
            },
            "binary_mar_attributable_clustered",
            True,
        ),
    ):
        rows.append(
            point_row(
                f"T29.{suffix}",
                ["mar-attributable-tmle"],
                families=attributable,
                missing=("outcome",),
                kinds=frozenset({"point", "wald", "band"}) if banded else _WALD,
                cells=[cell],
                **kwargs,
            )
        )
    rows.append(
        point_row(
            "T30",
            # default_bands:cde_z0 refits cde-tmle's z = 0 fit with its default band
            # (default_band_properties.SOURCES), so it measures this configuration's band.
            ["cde-tmle", "default-simultaneous-bands"],
            families=("P1", "P2"),
            missing=("outcome", "intermediate"),
            cells=["binary_cde_z0_mar", "binary_cde_z1_mar"],
        )
    )
    rows.append(
        point_row(
            "T31",
            ["known-treatment-mechanism"],
            families=("P1", "P2", "P3"),
            qualifiers=["known_mechanism"],
            kinds=frozenset({"point", "wald", "bootstrap"}),
            cells=["binary_q_correct", "binary_q_wrong", "ate__known_g__q_wrong__percentile"],
        )
    )
    rows.append(
        point_row(
            "T31.incremental",
            ["known-treatment-mechanism"],
            families=("P9",),
            tilt_ratio=2.0,
            qualifiers=["known_mechanism"],
            cells=["ey_ipsi__known_g__incremental"],
        )
    )
    rows.append(
        point_row(
            "T32",
            ["known-treatment-mechanism"],
            families=("P1",),
            splitting=("stacked",),
            qualifiers=["known_mechanism"],
            cells=["ate__known_g__q_wrong__cv"],
        )
    )
    # X31: joint policies at a vector treatment. A vector with a dose keys as ``vector``; an
    # all-categorical vector is a categorical treatment over its observed tuples (four here).
    for suffix, cells in (
        ("density", ["point_vector_mixed", "point_vector_density__correctly_specified"]),
        ("classifier", ["point_vector_classifier__correctly_specified"]),
    ):
        rows.append(
            point_row(
                f"T33.{suffix}",
                ["vector-mtp"],
                families=("P7",),
                treatment=("vector",),
                options={"ratio": suffix}
                | ({"density_learner_family": "known"} if suffix == "density" else {}),
                cells=cells,
            )
        )
    rows.append(
        point_row(
            "T34",
            ["vector-mtp"],
            families=("P7",),
            treatment=("arms4",),
            options={"ratio": "density"},
            cells=["point_vector_categorical"],
        )
    )
    return _merged(
        rows,
        {
            "T10.unweighted": ["T09", "T10.unweighted"],
            "T25": ["T25", "T27.binary", "T29.binary"],
            "T26.binary": ["T26.binary", "T28", "T29.binary_stacked"],
            "T26.three_arm": ["T26.three_arm", "T29.three_arm_stacked"],
            "T27.continuous": ["T27.continuous", "T29.continuous"],
        },
    )


#: The limit line of a stacked DR-TMLE row whose evidence ran the pooled reduced regressions.
LEAK = (
    "Pooled reduced regressions: R drtmle cvFolds parity. The drtmle-foldwise study "
    "measured the fold leak on shared draws at n = 1,000: ATE bias 0.400 SD pooled against "
    "0.156 SD foldwise, a paired displacement of 0.266 SD. Row D11 covers the binary "
    "unstratified foldwise default."
)


def _d_rows() -> tuple[SupportRow, ...]:
    """DR-TMLE (``D`` rows)."""
    dr = ("drtmle",)
    rows: list[SupportRow] = [
        point_row(
            "D01",
            ["canonical-drtmle"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            cells=["both_correct", "outcome_correct", "treatment_correct"],
            # Roadmap: RM18.
            limits=[
                "The one-inconsistent-nuisance cells are red.",
                LEAK,
                "The red one-inconsistent-nuisance cells fit the pooled reduced regressions. "
                "The foldwise default passes on their own draws at n = 1,500 "
                "(drtmle-foldwise-n1500), and in drtmle-foldwise for treatment_correct at "
                "n = 1,000 and for both regimes at n = 3,000; row D11 covers it.",
            ],
        ),
        point_row(
            "D02",
            ["canonical-multi-arm-drtmle"],
            families=("P1", "P2"),
            engine=dr,
            treatment=("arms3",),
            splitting=("stacked",),
            cells=["multi_arm_binary_drtmle"],
            # Roadmap: RM18.
            limits=[
                "The boundary and one-sided-bias cells are red.",
                LEAK,
                "The red treatment_correct cell fits the pooled reduced regressions. The "
                "foldwise default passes on its draws at n = 2,000 (drtmle-foldwise) and on the "
                "primary law and the outcome_correct cell (multi-arm-drtmle-foldwise); row D12 "
                "covers it.",
            ],
        ),
        point_row(
            "D03",
            ["canonical-stratified-drtmle"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            qualifiers=["strata"],
            cells=["stratified_both_correct"],
            # Roadmap: X8.
            limits=[
                "Two truth cells and the small-stratum cell are red.",
                LEAK,
                "The red treatment_correct cells fit the pooled reduced regressions. Under the "
                "foldwise default the marginal ATE bias reads 0.40, 0.27 and 0.20 SD at n = "
                "2,000, 4,000 and 8,000 and contracts faster than n^-1/2, consistent with second "
                "order (log-bias slope -1.07, 99% interval -1.22 to -0.93; "
                "stratified-drtmle-foldwise); row D13 covers it.",
            ],
        ),
        point_row(
            "D04",
            ["clustered-unequal-cvtmle"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            dependence="clustered",
            options={"reduced_crossfit": "foldwise"},
            cells=["unequal_informative"],
        ),
        point_row(
            "D05",
            ["clustered-few-cluster-tmle"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            dependence="t",
            kinds=_WALD_T,
            options={"reduced_crossfit": "foldwise"},
            cells=["few_cluster_reference"],
        ),
    ]
    for suffix, guard, treatment, scenario in (
        ("none", (), ("binary",), "guard_none"),
        ("q", ("Q",), ("binary",), "guard_q"),
        ("g", ("g",), ("binary",), "guard_g"),
        ("qg", ("Q", "g"), ("binary",), "guard_qg"),
        ("none_three_arm", (), ("arms3",), "three_arm_guard_none"),
    ):
        rows.append(
            point_row(
                f"D06.{suffix}",
                ["known-treatment-mechanism-drtmle"],
                families=("P1",),
                engine=dr,
                treatment=treatment,
                qualifiers=["known_mechanism"],
                options=_guard(*guard),
                cells=[scenario],
            )
        )
    rows += [
        point_row(
            "D07.estimated_g",
            ["drtmle-one-wrong"],
            families=("P1",),
            engine=dr,
            cells=["q_wrong_g_glm"],
        ),
        point_row(
            "D07.known_g",
            ["drtmle-one-wrong"],
            families=("P1",),
            engine=dr,
            qualifiers=["known_mechanism"],
            cells=["q_wrong_g_known"],
        ),
        point_row(
            "D07.estimated_g_stacked",
            ["drtmle-one-wrong"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            options={"reduced_crossfit": "foldwise"},
            cells=["q_wrong_g_glm_cf"],
        ),
        point_row(
            "D08",
            ["mar-drtmle", "drtmle-one-wrong"],
            families=("P1",),
            engine=dr,
            missing=("outcome",),
            qualifiers=["known_mechanism"],
            options={"randomized": True},
            cells=["binary_mar_randomized", "mar_q_wrong_pi_slow"],
        ),
        point_row(
            "D09",
            ["multi-arm-mar-drtmle"],
            families=("P1", "P2"),
            engine=dr,
            missing=("outcome",),
            treatment=("arms3",),
            qualifiers=["known_mechanism"],
            options={"randomized": True},
            kinds=frozenset({"point", "wald", "band"}),
            cells=["three_arm_mar_randomized"],
            limits=["The F4 calibration-draw cell is red."],
        ),
        point_row(
            "D10.outcome",
            ["composite-missing-drtmle"],
            families=("P1", "P2"),
            engine=dr,
            missing=("outcome",),
            cells=["binary_observational_mar"],
            targets=_arm_measured((0, 1), ((1, 0),), ((1, 0),)),
        ),
        point_row(
            "D10.outcome_treatment",
            ["composite-missing-drtmle"],
            families=("P1", "P2"),
            engine=dr,
            missing=("outcome", "treatment"),
            cells=["binary_mar_outcome_and_treatment"],
            targets=_arm_measured((0, 1), ((1, 0),), ((1, 0),)),
        ),
        point_row(
            "D10.three_arm",
            ["composite-missing-drtmle", "composite-tmle-targets"],
            families=("P1", "P2"),
            engine=dr,
            missing=("outcome", "treatment"),
            treatment=("arms3",),
            cells=["three_arm_mar_outcome_and_treatment", "guarded__three_arm"],
            limits=[
                "The high-arm truth row is red (composite-high-arm).",
                "With a wrong treatment mechanism, most of the study's fits that compare arm codes "
                "1 and 2 had an arm below the sparse-arm floor. That check shows robustness and "
                "is not evidence for the label (composite-tmle-targets).",
            ],
            # The laws' reference arm is "high", code 0, beside "low" and "mid". The second study
            # scored "low" against "mid".
            targets=_arm_measured((0, 1, 2), _ARM_PAIRS, _ARM_PAIRS),
        ),
        point_row(
            "D10.tmle_outcome_treatment",
            ["composite-missing-drtmle", "composite-tmle-targets"],
            families=("P1", "P2"),
            missing=("outcome", "treatment"),
            cells=["binary_mar_outcome_and_treatment"],
            limits=[_COMPOSITE_TARGETS_LIMIT],
            targets=_arm_measured((0, 1), ((1, 0),), ((1, 0),)),
        ),
        point_row(
            "D10.tmle_three_arm",
            ["composite-missing-drtmle", "composite-tmle-targets"],
            families=("P1", "P2"),
            missing=("outcome", "treatment"),
            treatment=("arms3",),
            cells=["three_arm_mar_outcome_and_treatment"],
            limits=[_COMPOSITE_TARGETS_LIMIT],
            targets=_arm_measured((0, 1, 2), _ARM_PAIRS, _ARM_PAIRS),
        ),
        # X83: the default cross-fitted fit, foldwise reduced regressions on the
        # canonical-drtmle law. Its key is the key of D07.estimated_g_stacked, so the two merge.
        # Fix-6 adds the default at n = 1,500 on the RM18 cells' draws.
        point_row(
            "D11",
            ["drtmle-foldwise", "drtmle-foldwise-n1500"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            options={"reduced_crossfit": "foldwise"},
            cells=["both_correct", "outcome_correct", "treatment_correct"],
        ),
        # Fix-6: the default cross-fitted three-arm fit, foldwise reduced regressions on the
        # canonical-multi-arm-drtmle law, and the X83 multi-arm treatment_correct cell.
        point_row(
            "D12",
            ["multi-arm-drtmle-foldwise", "drtmle-foldwise"],
            families=("P1", "P2"),
            engine=dr,
            treatment=("arms3",),
            splitting=("stacked",),
            options={"reduced_crossfit": "foldwise"},
            cells=[
                "multi_arm_binary_drtmle",
                "double_robustness/outcome_correct",
                "double_robustness/multi_arm_drtmle__treatment_correct",
            ],
            limits=[
                "The foldwise outcome_correct cell runs at n = 1,000 only "
                "(multi-arm-drtmle-foldwise); no foldwise multi-arm outcome_correct cell runs at "
                "n = 2,000, the size of the primary rows and of the treatment_correct cell "
                "(drtmle-foldwise)."
            ],
        ),
        # Fix-6: the default cross-fitted stratified fit, foldwise reduced regressions on the
        # canonical-stratified-drtmle law, and the X83 stratified outcome_correct cells.
        point_row(
            "D13",
            ["stratified-drtmle-foldwise", "drtmle-foldwise"],
            families=("P1",),
            engine=dr,
            splitting=("stacked",),
            qualifiers=["strata"],
            options={"reduced_crossfit": "foldwise"},
            cells=[
                "stratified_both_correct",
                "stratified_contraction",
                "double_robustness/marginal_ate__stratified",
                "double_robustness/v0_ate__stratified",
                "double_robustness/v1_ate__stratified",
                "double_robustness/v2_ate__stratified",
            ],
            limits=[
                "The smallest-stratum treated mean ey[1][V=2] (about 400 rows) covers 0.93975 "
                "(99% interval 0.9294 to 0.9490) under the shipped logit interval, but its "
                "standard error is low: SE ratio 0.9106 (99% interval 0.8862 to 0.9373), and "
                "the normal-reference logit interval on the same estimates covers 0.92775 "
                "(stratified-drtmle-foldwise).",
                "The treatment_correct bias is a finite-sample limit: the marginal ATE reads "
                "0.40, 0.27 and 0.20 SD at n = 2,000, 4,000 and 8,000, and the marginal and v1 "
                "biases contract faster than n^-1/2, consistent with second order "
                "(stratified-drtmle-foldwise; X8-drtmle-one-sided-bias).",
            ],
        ),
    ]
    return _merged(
        rows,
        {
            "D06.qg": ["D06.qg", "D07.known_g"],
            "D11": ["D11", "D07.estimated_g_stacked"],
        },
    )


#: The limit of ``G31.isotonic``: what the binding projection was measured to do (study
#: ``isotonic-binding``, Fix-8 plan 3.8).
ISOTONIC_BINDING_LIMIT: Final[str] = (
    "On the isotonic-binding law (two nodes, a continuous baseline covariate, a strictly "
    "increasing risk) the projection moved the never regimen's horizon-1 level on 0.354 of "
    "draws, by at least 0.1 SE on 0.193 and by at most 0.564 SE, and the interval at the "
    "projected level read coverage 0.942 (SE ratio 0.98). The projected and unprojected "
    "intervals disagreed on 0.0064 of draws, so the projection changed coverage by at most that "
    "(difference +0.0008, 99% interval -0.0027 to +0.0040). On the larger-move law (treatment "
    "slope 2.0) the moves reached 0.994 SE and the coverage difference read -0.0033 (99% "
    "interval -0.0081 to +0.0021), but there the unprojected interval itself under-covers "
    "(coverage 0.938, SE ratio 0.95). The moves arise because the two horizons' node-1 "
    "regressions use different learner classes; a flat truth and other learner pairings are "
    "untested."
)


#: The limit of ``C01.greedy`` and ``C12.greedy``: the greedy point estimate on a law where
#: both selected nuisances are wrong (study ``option-patience``, Fix-8 plan 2.3).
GREEDY_LATE_CONFOUNDER_LIMIT: Final[str] = (
    "On a law where the outcome regression omits a confounder and the selected treatment model "
    "is misspecified given the selected set, the greedy point estimate keeps a bias (study "
    "option-patience, greedy whole path on LC3: 0.42 SD at n = 2,000)."
)


def _c_rows() -> tuple[SupportRow, ...]:
    """C-TMLE (``C`` rows). Every path withholds the interval, so each row licenses the point."""
    rows: list[SupportRow] = []
    for strategy in ("greedy", "ordered", "discrete"):
        rows.append(
            point_row(
                f"C01.{strategy}",
                ["canonical-ctmle-selector"],
                families=("P1",),
                engine=_ctmle(strategy),
                kinds=_POINT,
                cells=[f"binary_{strategy}"],
                # Roadmap: F18.
                limits=[
                    "The selector plug-in interval is withheld.",
                    *([GREEDY_LATE_CONFOUNDER_LIMIT] if strategy == "greedy" else []),
                ],
            )
        )
        rows.append(
            point_row(
                f"C02.{strategy}",
                ["canonical-multi-arm-ctmle-selector"],
                families=("P1", "P2"),
                engine=_ctmle(strategy),
                treatment=("arms3",),
                kinds=_POINT,
                cells=[f"multi_arm_selector_{strategy}"],
                # Roadmap: F18.
                limits=["The selector plug-in interval is withheld."],
            )
        )
    shared = _ctmle("oat", "shared")
    per_arm = _ctmle("oat", "per_arm")
    rows += [
        point_row(
            "C03",
            ["canonical-ctmle-oat"],
            families=("P1", "P2"),
            engine=shared,
            kinds=_POINT,
            cells=["binary"],
        ),
        point_row(
            "C03.stacked",
            ["canonical-ctmle-oat"],
            families=("P1",),
            engine=shared,
            outcome=BOUNDED,
            splitting=("stacked",),
            kinds=_POINT,
            cells=["crossfit_overfitting"],
        ),
        point_row(
            "C04",
            ["canonical-multi-arm-ctmle-oat"],
            families=("P1", "P2"),
            engine=shared,
            treatment=("arms3",),
            kinds=_POINT,
            cells=["multi_arm_binary_oat"],
            # Roadmap: F19.
            limits=["The generated-design interval is withheld."],
        ),
        point_row(
            "C05.binary",
            ["ctmle-oat-per-arm"],
            families=("P1", "P2", "P4"),
            engine=per_arm,
            kinds=_POINT,
            cells=["binary_active"],
        ),
        point_row(
            "C05.three_arm",
            ["ctmle-oat-per-arm"],
            families=("P1", "P2"),
            engine=per_arm,
            treatment=("arms3",),
            kinds=_POINT,
            cells=["three_arm_active"],
        ),
        point_row(
            "C05.binary_stacked",
            ["ctmle-oat-per-arm"],
            families=("P1",),
            engine=per_arm,
            splitting=("stacked",),
            kinds=_POINT,
            cells=["interval_calibration"],
        ),
        point_row(
            "C05.three_arm_stacked",
            ["ctmle-oat-per-arm"],
            families=("P1",),
            engine=per_arm,
            treatment=("arms3",),
            splitting=("stacked",),
            kinds=_POINT,
            cells=["simultaneous_coverage"],
        ),
        point_row(
            "C05.weighted_stacked",
            ["ctmle-oat-per-arm"],
            families=("P1",),
            engine=per_arm,
            weighting="fixed",
            splitting=("stacked",),
            kinds=_POINT,
            cells=["binary_weighted__correctly_specified"],
        ),
        point_row(
            "C05.repeated",
            ["ctmle-oat-per-arm"],
            families=("P1",),
            engine=per_arm,
            splitting=("stacked", "repeated"),
            kinds=_POINT,
            cells=["binary_repeats__correctly_specified"],
        ),
        point_row(
            "C06.strata",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1",),
            engine=per_arm,
            qualifiers=["strata"],
            kinds=_POINT,
            cells=["strata"],
        ),
        point_row(
            "C06.missing_outcome",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1", "P2", "P4"),
            engine=per_arm,
            missing=("outcome",),
            kinds=_POINT,
            cells=["missing_outcome", "robustness_contract/ey_obs__natural_course_insample"],
        ),
        point_row(
            "C06.missing_outcome_stacked",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1", "P2", "P4"),
            engine=per_arm,
            missing=("outcome",),
            splitting=("stacked",),
            kinds=_POINT,
            cells=["robustness_contract/ate__missing_outcome_crossfit"],
        ),
        point_row(
            "C06.strata_missing_stacked",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1", "P4"),
            engine=per_arm,
            missing=("outcome",),
            splitting=("stacked",),
            qualifiers=["strata"],
            kinds=_POINT,
            cells=["robustness_contract/ate__strata_missing"],
        ),
        point_row(
            "C06.weighted_strata_missing_stacked",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1",),
            engine=per_arm,
            missing=("outcome",),
            weighting="fixed",
            splitting=("stacked",),
            qualifiers=["strata"],
            kinds=_POINT,
            cells=["robustness_contract/ate__weighted_strata_missing"],
        ),
        point_row(
            "C06.three_arm_missing",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1", "P2"),
            engine=per_arm,
            missing=("outcome",),
            treatment=("arms3",),
            kinds=_POINT,
            cells=["three_arm_missing"],
        ),
        point_row(
            "C06.missing_treatment",
            ["ctmle-oat-per-arm-strata-missing"],
            families=("P1", "P2"),
            engine=per_arm,
            missing=("outcome", "treatment"),
            kinds=_POINT,
            cells=["missing_treatment"],
        ),
    ]
    derivative = _ctmle("derivative")
    study = "ctmle-derivative"
    rows += [
        # The R ctmle type-3 comparison covers this row's fit: binary, two-arm, complete-outcome,
        # in-sample ATE.  Its two GLM scenarios are equivalent to R.
        point_row(
            "C10.in_sample",
            [study],
            derivative_target="binary",
            limits=("Only the binary ATE and its corrected 95% pointwise interval were checked.",),
            families=("P1",),
            engine=derivative,
            options={"submodel_alpha": 0.995},
            cells=["in_sample", "binary_declared_pair", "binary_pipeline"],
        ),
        point_row(
            "C10.stacked",
            [study],
            derivative_target="binary",
            limits=("Only the binary ATE and its corrected 95% pointwise interval were checked.",),
            families=("P1",),
            engine=derivative,
            options={"submodel_alpha": 0.995},
            splitting=("stacked",),
            cells=["cross_fitted"],
        ),
        point_row(
            "C10.multi_arm",
            [study],
            derivative_target="multi_arm",
            limits=(
                "Only the difference between the second and first encoded arms "
                "(1 vs 0 in the study) and its corrected 95% pointwise interval were checked.",
            ),
            families=("P1", "P2"),
            engine=derivative,
            options={"submodel_alpha": 0.995},
            treatment=("arms3",),
            cells=["multi_arm"],
        ),
        point_row(
            "C10.missing_outcome",
            [study],
            derivative_target="binary",
            limits=("Only the binary ATE and its corrected 95% pointwise interval were checked.",),
            families=("P1",),
            engine=derivative,
            options={"submodel_alpha": 0.995},
            missing=("outcome",),
            cells=["missing_outcome"],
        ),
        point_row(
            "C10.clustered",
            [study],
            derivative_target="binary",
            limits=("Only the binary ATE and its corrected 95% pointwise interval were checked.",),
            families=("P1",),
            engine=derivative,
            options={"submodel_alpha": 0.995},
            splitting=("stacked",),
            dependence="clustered",
            cells=["cluster_robust"],
        ),
    ]
    stack = (*_ctmle("oat", "per_arm"), "parametric_stack")
    parametric = "ctmle-oat-per-arm-parametric"
    extensions = "ctmle-oat-per-arm-parametric-extensions"
    # The binary in-sample row also carries the population targets and the band of X58 part (b):
    # the study ctmle-oat-per-arm-parametric-extensions gates ey_obs, par and paf, and the band over
    # the arm means, the ATE and those targets, on the same law.
    rows += [
        replace(
            point_row(
                "C11.binary",
                [parametric, extensions],
                families=("P1", "P2", "P4"),
                engine=stack,
                kinds=_WALD | {"band"},
                cells=[
                    "binary_active",
                    "binary_active__ate__corrected",
                    "binary_population__par__corrected",
                    "binary_population__paf__corrected",
                    "binary_population__ey_obs__corrected",
                    "binary_population__simultaneous_band",
                ],
                limits=[
                    "The band covers the arm means, the ATE and the population targets (cell "
                    "binary_population). A band over rr or or (family P2) is experimental.",
                    "The study measures the band over ey0, ey1, ate, ey_obs, par and paf. A band "
                    "over another set of these families rests on the same multiplier argument "
                    "(plan 13.2).",
                    "The curve of ey_obs is the shipped empirical curve. The cell "
                    "binary_population__ey_obs__corrected measures its interval.",
                ],
            ),
            kind_families=(("band", frozenset({"P1", "P4"})),),
        ),
        point_row(
            "C11.bounded",
            [parametric],
            families=("P1",),
            engine=stack,
            outcome=BOUNDED,
            cells=["bounded_outcome__ate__corrected"],
        ),
    ]
    # The cross-fitted stack (X58 part (c)). The study fits a binary outcome at n_folds=5, at
    # one draw and at repeats=3. The key holds neither the fold count nor the repeat count, so
    # the CTMLE preflight adds a group-A condition for another count, and that fit is
    # experimental although it matches a row here.
    crossfit = "ctmle-oat-per-arm-parametric-crossfit"
    measured = (
        "The study ctmle-oat-per-arm-parametric-crossfit measures n_folds=5 only. A fit at "
        "another fold count inside the cap of 20 folds is experimental."
    )
    rows += [
        point_row(
            "C11.stacked",
            [crossfit],
            families=("P1", "P2"),
            engine=stack,
            splitting=("stacked",),
            cells=[
                *(
                    f"crossfit_1500__{estimand}__corrected"
                    for estimand in ("ey0", "ey1", "ate", "log_rr", "log_or")
                ),
                *(
                    f"{group}__{estimand}__corrected"
                    for group in ("crossfit_500", "crossfit_8000", "crossfit_pseudo_true")
                    for estimand in ("ey0", "ey1", "ate")
                ),
                "binary_active__estimated",
                "sharp_null",
            ],
            limits=[
                measured,
                "The interval needs at least 30 rows in each held-out fold.",
                "Under a wrong outcome model the interval covers the limit psi*, not the arm "
                "mean (cells crossfit_pseudo_true).",
            ],
        ),
        point_row(
            "C11.repeated",
            [crossfit],
            families=("P1",),
            engine=stack,
            splitting=("stacked", "repeated"),
            cells=[f"repeats__{estimand}__corrected" for estimand in ("ey0", "ey1", "ate")],
            limits=[
                measured,
                "The study measures repeats=3 only. A fit at another repeat count is experimental.",
                "The repeats cells cannot see the split-adjustment term of the median rule, about "
                "0.2% of the variance. A unit identity test pins that term.",
            ],
        ),
    ]
    # The K-arm, weighted and population-target stack (X58 part (b) and (d), X58b2). The study
    # fits three arms, a known observation weight, and ey_obs, par and paf, in sample and
    # cross-fitted at n_folds=5. The key holds neither the arm count beyond the axis nor the fold
    # count, so the CTMLE preflight adds the group-A condition for another fold count, and a
    # fit at four arms or with estimated weights matches no row.
    folds = (
        "The study ctmle-oat-per-arm-parametric-extensions measures n_folds=5 only. A fit at "
        "another fold count inside the cap of 20 folds is experimental."
    )
    three_arms = (
        "The study measures three arms only. A fit at four arms matches no row and is experimental."
    )
    known_weight = (
        "The study measures a known observation weight only. A fit with estimated weights is "
        "experimental."
    )
    rows += [
        replace(
            point_row(
                "C11.k_arms",
                [extensions],
                families=("P1", "P2", "P4"),
                engine=stack,
                treatment=("arms3",),
                kinds=_WALD | {"band"},
                cells=[
                    "three_arm_active",
                    *(
                        f"three_arm__{estimand}__corrected"
                        for estimand in (
                            "ey_0",
                            "ey_1",
                            "ey_2",
                            "ate_0_vs_1",
                            "ate_2_vs_1",
                            "log_rr_0_vs_1",
                            "log_rr_2_vs_1",
                            "log_or_0_vs_1",
                            "log_or_2_vs_1",
                            "par_1",
                            "paf_1",
                            "ey_obs",
                        )
                    ),
                    "three_arm__simultaneous_band",
                    *(
                        f"three_arm_shared__{estimand}__corrected"
                        for estimand in ("ey_0", "ey_1", "ey_2", "ate_0_vs_1", "ate_2_vs_1")
                    ),
                    "three_arm_null__ate_0_vs_1",
                    "three_arm_null__ate_2_vs_1",
                ],
                limits=[
                    three_arms,
                    "The band covers the three arm means and the two contrasts against the "
                    "reference arm (cell three_arm). A band over rr or or (family P2) or over a "
                    "population target (family P4) is experimental.",
                    "The study measures the band over ey[0], ey[1], ey[2] and the two ate "
                    "contrasts against the reference arm. A band over another set of arm means and "
                    "ate contrasts rests on the same multiplier argument (plan 13.2).",
                    "The study fits the reference arm 1 in sample. The arm curves of the law "
                    "three_arm_active are nearly uncorrelated, and the law three_arm_shared "
                    "(correlation 0.25 to 0.26) measures the cross-arm covariance.",
                ],
            ),
            kind_families=(("band", frozenset({"P1"})),),
        ),
        point_row(
            "C11.weighted",
            [extensions],
            families=("P1", "P2", "P4"),
            engine=stack,
            weighting="fixed",
            cells=[
                f"weighted__{estimand}__corrected"
                for estimand in ("ey0", "ey1", "ate", "log_rr", "log_or", "par", "paf", "ey_obs")
            ],
            limits=[
                known_weight,
                "The curve of ey_obs is the shipped weighted empirical curve. The cell "
                "weighted__ey_obs__corrected measures its interval.",
            ],
        ),
        point_row(
            "C11.weighted_stacked",
            [extensions],
            families=("P1",),
            engine=stack,
            weighting="fixed",
            splitting=("stacked",),
            cells=[
                f"weighted_crossfit__{estimand}__corrected" for estimand in ("ey0", "ey1", "ate")
            ],
            limits=[
                folds,
                known_weight,
                "The study measures one cross-fitting draw. A fit with repeats and weights "
                "matches no row and is experimental.",
            ],
        ),
        point_row(
            "C11.stacked_k_arms",
            [extensions],
            families=("P1",),
            engine=stack,
            treatment=("arms3",),
            splitting=("stacked",),
            kinds=_WALD | {"band"},
            cells=[
                *(
                    f"three_arm_crossfit__{estimand}__corrected"
                    for estimand in ("ey_0", "ey_1", "ey_2", "ate_1_vs_0", "ate_2_vs_0")
                ),
                "three_arm_crossfit__simultaneous_band",
                "three_arm_active__estimated__ate_1_vs_0",
                "three_arm_active__estimated__ate_2_vs_0",
            ],
            limits=[
                folds,
                three_arms,
                "The study measures one cross-fitting draw and the reference arm 0. A fit with "
                "repeats at three arms matches no row and is experimental.",
                "The study measures the band over ey[0], ey[1], ey[2] and the two ate contrasts "
                "against the reference arm. A band over another set of arm means and ate "
                "contrasts rests on the same multiplier argument (plan 13.2).",
            ],
        ),
        point_row(
            "C11.stacked_k_arms_weighted",
            [extensions],
            families=("P1",),
            engine=stack,
            treatment=("arms3",),
            weighting="fixed",
            splitting=("stacked",),
            cells=[
                f"composition__{estimand}__corrected"
                for estimand in ("ey_0", "ey_1", "ey_2", "ate_0_vs_1", "ate_2_vs_1")
            ],
            limits=[folds, three_arms, known_weight],
        ),
    ]
    rows += [
        point_row(
            f"C09.{strategy}",
            ["canonical-ctmle-sequences"],
            families=("P1",),
            engine=_ctmle(strategy),
            kinds=_POINT,
            cells=[f"binary_{strategy}"],
            limits=["The C-TMLE plug-in interval is withheld."],
        )
        for strategy in ("lasso", "learners")
    ]
    return tuple(rows)


#: The red cells that lie inside the configuration of one row, as ``(row id, kind) -> sentence``.
#: A fit that reads the kind from the row is experimental, and the sentence gives the measured
#: number (``tests/studies/evidence/support_dispositions.py`` holds the decision of each cell).
SHORTFALLS: Final[Mapping[tuple[str, str], str]] = {
    ("T16.logit_binary", "wald"): (
        "Row T16.logit_binary is red for the logit slope at the smallest stratum: coverage "
        # Roadmap: X8.
        "0.9289 to 0.9560 and SE ratio 0.7818 to 0.9387."
    ),
    # X40: the owner chose this label for the four red price_down cells of the five-node price
    # study (2026-10-16). To flip it to a stated limit, move each sentence to MEASURED_LIMITS
    # under the same row id, and change the four dispositions of ``mtp-pricing`` in
    # ``tests/studies/evidence/support_dispositions.py`` (see ``_X40_PRICE_DOWN`` there).
    ("G39.ltmle.tau5", "wald"): (
        "Row G39.ltmle.tau5 is red for the price_down contrast at five nodes and n = 5,000: "
        "coverage 0.9200 and SE ratio 0.9310 (mtp-pricing-calibration). "
        "variance='policy_weighted' is supported on this row (mtp-policy-variance)."
    ),
    ("G39.sdr.tau5", "wald"): (
        "Row G39.sdr.tau5 is red for the price_down contrast at five nodes and n = 5,000: "
        "coverage 0.9230 and SE ratio 0.9339 (mtp-pricing-calibration). "
        "variance='policy_weighted' is supported on this row (mtp-policy-variance)."
    ),
    # band-finite-sample: default_bands:categorical_ltmle measures this configuration's default
    # band; stochastic-categorical-ltmle's primary band cell, which BAND_CELLS maps here, passes.
    # A band shortfall binds the default band only: the t band has cells of its own
    # (T_BAND_CELLS), so it does not read the sentence.
    ("G08.in_sample", "band"): (
        "Row G08.in_sample is red for the default band of its configuration: joint coverage "
        "0.9191 to 0.9458 (default-simultaneous-bands, categorical_ltmle; band-finite-sample). "
        "A plain band with band_reference='t' is supported on this row (band-t-reference)."
    ),
    # band-finite-sample: default_bands:cde_z0 measures this configuration's default band. T30
    # licenses the t band alone (T_BAND_CELLS).
    ("T30", "band"): (
        "Row T30 is red for the default band of its configuration at z = 0: joint coverage "
        "0.9119 to 0.9397 (default-simultaneous-bands, cde_z0; band-finite-sample). A plain band "
        "with band_reference='t' is supported on this row (band-t-reference)."
    ),
}


#: The measured numbers of the red cells that leave a row supported with a stated limit, by row id
#: (``tests/studies/evidence/support_dispositions.py`` holds the decision of each cell). The
#: row note prints each sentence after the limits of the row itself.
MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = {
    # The X151 rerun at release 0.2.12 (2026-12-22).
    "T08": (
        "X315-calibrated-variance: the interval of the medium against high contrasts and of "
        "the low against high risk ratio is conservative with the variance read at the calibrated "
        "propensity: coverage 0.9662 to 0.9712, SE ratio 1.1190 to 1.1261, with 99% upper ends to "
        "1.2031, past the 1.2 bound",
    ),
    "C11.binary": (
        "X313-held-factor: the arm-0 mean's interval on the U-shaped law with the cubic basis"
        " is conservative where the leverage factor is held at 3: coverage 0.9607, SE ratio "
        "1.0715 (99% interval 1.0572 to 1.0862), past the 1.07 bound",
    ),
    "T-two-phase-tmle.case-cohort.declared": (
        "X315-calibrated-variance: the case-cohort ATE's interval on the declared route "
        "is conservative with the variance read at the calibrated propensity: coverage "
        "0.9700, SE ratio 1.0391, with a 99% upper end of 1.0722, past the 1.07 bound",
    ),
    "T-two-phase-tmle.case-cohort.fitted": (
        "X315-calibrated-variance: the case-cohort ATE's interval on the fitted routes is"
        " conservative with the variance read at the calibrated propensity: coverage "
        "0.9700 to 0.9725, SE ratio 1.0380 to 1.0394, with 99% upper ends to 1.0715, past"
        " the 1.07 bound",
    ),
    "T-case-control.design-i": (
        "X315-calibrated-variance: design I's interval is conservative for the mean under no "
        "treatment and the risk ratio, with the variance read at the calibrated propensity: "
        "coverage 0.9569 to 0.9614, SE ratio 1.0436 to 1.0647, with 99% upper ends to 1.0975, "
        "past the 1.07 bound",
    ),
    # X238 (2026-12-22): clustered-site-composition, a kind of cluster that is rare.
    "T11.in_sample": (
        "X238-rare-clusters: where a tenth of the clusters respond to treatment, the interval "
        "of the ATE and ey1 covers 0.9133 and 0.9032 at 26 equal clusters, 0.8853 and 0.8662 at "
        "26 clusters of 30 to 140 rows, and 0.9121 and 0.9005 at 52 such clusters; not measured "
        "at 13 clusters",
    ),
    "T11.stacked": (
        "X238-rare-clusters: where a tenth of the clusters respond to treatment, the interval "
        "of the ATE and ey1 at 26 clusters covers 0.9105 and 0.9033 at equal sizes, and 0.8947 "
        "and 0.8758 at 30 to 140 rows a cluster; not measured at 13 clusters",
    ),
    "T12": (
        "X238-rare-clusters: where a tenth of the clusters respond to treatment, the interval "
        "of the ATE and ey1 covers 0.9349 and 0.9234 at 52 equal clusters, and 0.9394 and 0.9347 "
        "at 104",
    ),
    "T15": (
        "F3-constant-arm-replicate: coverage 0.9222 to 0.9506, SE ratio 0.9316 to 1.0113, "
        "failures 1 of 2000 (worst case fails)",
    ),
    "C02.greedy": ("RM18-boundary: bias 0.0010, coverage 0.8965 to 0.9627, SE ratio 0.9892",),
    "C10.in_sample": (
        "ctmle-derivative-coverage-draws: bias -0.0030 to 0.0013, coverage 0.9263, SE ratio 0.9318",
    ),
    "D01": (
        "RM18-boundary: coverage 0.8864 to 0.9385, bias 0.0115",
        "RM18-one-sided-bias: bias 0.0026 to 0.0075, margin 0.0067, SE ratio 0.9888",
        "RM18-one-sided-bias: bias 0.0068 to 0.0121, margin 0.0072, SE ratio 0.9671",
    ),
    "D02": (
        "RM18-boundary: coverage 0.8988 to 0.9542, bias 0.000900",
        "RM18-one-sided-bias: bias 0.0015 to 0.0072, margin 0.0068, SE ratio 0.9998",
        "RM18-boundary: coverage 0.9300 to 0.9597, SE ratio 0.9258 to 1.0123",
        "RM18-boundary: bias -0.000902, coverage 0.8965 to 0.9627, SE ratio 0.9888",
    ),
    "D03": (
        "X8-drtmle-small-stratum: the paired calibration leg at stratum V=2 reads a calibration "
        "excess bound of 0.0618 against 0.0500 at resolution 0.0725, underpowered; the estimate "
        "difference is -0.0011 to 0.0015 within 0.0083 and the coverage difference bound 0",
        "X8-drtmle-small-stratum: bias 0.0023 to 0.0112, coverage 0.9000, SE ratio 0.9388",
        "X8-drtmle-one-sided-bias: bias 0.0136 to 0.0185, margin 0.0067, SE ratio 0.9902",
        "X8-drtmle-one-sided-bias: bias 0.0094 to 0.0162, margin 0.0093, SE ratio 0.9505",
        "X8-drtmle-one-sided-bias: bias 0.0123 to 0.0214, margin 0.0124, SE ratio 0.9364",
        "X8-drtmle-one-sided-bias: bias 0.0179 to 0.0286, margin 0.0147, SE ratio 1.0627",
        (
            "X8-drtmle-small-stratum: coverage 0.9069 to 0.9380, SE ratio 0.9294 to 1.0112, "
            "empirical efficiency ratio 1.0348 to 1.1237, reported efficiency ratio 1.0296 to"
            " 1.0653"
        ),
    ),
    "D09": (
        (
            "F4-calibration-draws: coverage 0.9287 to 0.9537, SE ratio 0.9294 to 1.0000, "
            "empirical efficiency ratio 0.9994 to 1.0751, reported efficiency ratio 0.9980 to"
            " 1.0008"
        ),
    ),
    "D10.outcome": (
        "composite-high-arm: bias -0.0054 to 0.0013, coverage 0.9225, SE ratio 0.9342",
    ),
    "G03": (
        (
            "RM18-ordinary-weighted: coverage 0.9241 to 0.9499, SE ratio 0.9263 to 0.9985, "
            "empirical efficiency ratio 0.9855 to 1.0615, reported efficiency ratio 0.9783 to"
            " 0.9899"
        ),
    ),
    "G04": (
        (
            "RM18-fixed-weights: coverage 0.9278 to 0.9529, SE ratio 0.9430 to 1.0203, "
            "empirical efficiency ratio 1.0195 to 1.1006, reported efficiency ratio 1.0333 to"
            " 1.0442"
        ),
    ),
    "G10.categorical": (
        (
            "mtp-longitudinal-limits: coverage 0.9283 to 0.9555, SE ratio 0.9432 to 1.0214, "
            "empirical efficiency ratio 1.0746 to 1.1643, reported efficiency ratio 1.0948 to"
            " 1.1006"
        ),
    ),
    "G14.survival": (
        (
            "X13-finite-sample: coverage 0.9421 to 0.9689, SE ratio 0.9807 to 1.0762, "
            "empirical efficiency ratio 0.9300 to 1.0204, reported efficiency ratio 1.0000 to"
            " 1.0015"
        ),
    ),
    "G17.survival": (
        (
            "X13-finite-sample: coverage 0.9421 to 0.9689, SE ratio 0.9650 to 1.0560, "
            "empirical efficiency ratio 1.0101 to 1.1085, reported efficiency ratio 1.0592 to"
            " 1.0764"
        ),
    ),
    "G23.in_sample": (
        (
            "X39-below-tail-size: the Wald interval is validated only at n of at least twice the "
            "exact-law tail size of the quantity. At n = 2,000, below the tail size 2,326 of "
            "ate_regimen[always vs never], coverage is 0.913; bias 0.000011 to 0.0112, SE ratio "
            "0.9459"
        ),
    ),
    "G29.g1": ("X45-finite-sample: coverage 0.9305 to 0.9552, SE ratio 0.9259 to 1.0000",),
    "G68": (
        "X94-stack-conservative-se: coverage 0.9548 to 0.9712, SE ratio 1.0277 to 1.0903",
        "X94-stack-conservative-se: coverage 0.9520 to 0.9689, SE ratio 1.0234 to 1.0858",
        "X94-stack-learner-remainder: bias 0.0044 to 0.0066, margin 0.0063",
        "X94-stack-learner-remainder: bias 0.0026 to 0.0058, coverage 0.9530, SE ratio 1.0182",
        "X94-stack-learner-remainder: bias 0.0036 to 0.0079, coverage 0.9350, SE ratio 0.9760",
        "X94-stack-learner-remainder: bias 0.0015 to 0.0041, coverage 0.9440, SE ratio 1.0271",
    ),
    "G40.tau2": (
        "mtp-pricing-learned-density: coverage 0.9445 to 0.9683, SE ratio 0.9878 to 1.0786",
    ),
    "G40.tau3": (
        "mtp-pricing-learned-density: coverage 0.9383 to 0.9635, SE ratio 1.0000 to 1.0867",
    ),
    "G34.competing": (
        (
            "X19-competing-calibration: coverage 0.9491 to 0.9681, SE ratio 1.0124 to 1.0830, "
            "empirical efficiency ratio 0.9239 to 0.9884, reported efficiency ratio 1.0005 to"
            " 1.0007"
        ),
    ),
    "T17": (
        (
            "X8-identity-small-stratum: difference -0.000049 to 0.000037 within 0.000694, "
            "RMSE ratio bound 1.0047 vs 1.1000, coverage difference bound -0.0220 vs -0.0250,"
            " calibration excess bound 0.0523 vs 0.0500, resolution 0.0476"
        ),
        (
            "X8-identity-small-stratum: coverage 0.9233 to 0.9515, SE ratio 0.9264 to 1.0042,"
            " empirical efficiency ratio 0.9925 to 1.0766, reported efficiency ratio 0.9937 "
            "to 1.0005"
        ),
    ),
    "T22": (
        (
            "mtp-point-calibration: coverage 0.9485 to 0.9713, SE ratio 1.0017 to 1.0886, "
            "empirical efficiency ratio 0.9202 to 1.0000, reported efficiency ratio 1.0003 to"
            " 1.0033"
        ),
    ),
}


#: The multiplier draws a registered band cell measured unless its study pins fewer: the default
#: ``n_multiplier`` since band-finite-sample (``tests/unit/test_band_defaults.py`` ties the two).
DEFAULT_BAND_DRAWS: Final[int] = 10_000

#: The rows whose band cells measured fewer than :data:`DEFAULT_BAND_DRAWS` draws, by row id.  A
#: band with :data:`~cleverly._support.DEFAULT_BAND_OPTION` and fewer draws than its row's count
#: is experimental.
#:
#: Every row in :data:`BAND_CELLS` lists :data:`~cleverly._support.DEFAULT_BAND_OPTION`, the
#: configuration band-finite-sample Wave 2 regenerated every band cell with (Mammen, logit), and
#: every cell :data:`BAND_CELLS` maps to such a row passes on the regenerated rows (the Wave 2
#: decision record).  A red cell that measures a row's default band without licensing it still
#: binds the row as a band shortfall (:data:`SHORTFALLS`), which a listed ``t`` band does not
#: read: ``G08.in_sample`` and ``T30`` carry the ``categorical_ltmle`` and ``cde_z0`` readings
#: of default-simultaneous-bands. ``T30`` licenses the ``t`` band alone
#: (:data:`T_BAND_CELLS`).  Any other multiplier or scale reads experimental with
#: :data:`~cleverly._support.UNMEASURED_BAND_OPTION`.
BAND_OPTION_DRAWS: Final[Mapping[str, int]] = {
    # multi-arm-mar-drtmle keeps N_MULTIPLIER = 1_000 (canonical_multi_arm_mar_drtmle.py, a
    # fixed design), so its arms band cell measured the Mammen logit band at 1,000 draws.
    "D09": 1_000,
}


def _band(study: str, setting: str) -> str:
    return f"{study}:simultaneous_coverage/{setting}__simultaneous_band"


def _t_band(study: str, setting: str) -> str:
    return f"{study}:simultaneous_coverage/{setting}__t_band"


#: The study whose cells license :data:`~cleverly._support.T_BAND_OPTION`.
T_BAND_STUDY: Final[str] = "band-t-reference"

#: The ``band-t-reference`` cells that license :data:`~cleverly._support.T_BAND_OPTION` on each
#: row, written by :func:`_t_band` (Fix-2 plan, section 1.1 item 4). Every cell passed its joint
#: rule, and so did its gated pointwise control; the paired gain over the normal-reference
#: control is reported and gates nothing. Each licence covers the whole row key, as a
#: :data:`BAND_CELLS` licence does. A row named here licenses ``band``, cites
#: ``band-t-reference`` and lists the ``t`` triple; a row with no :data:`BAND_CELLS` entry lists
#: the ``t`` triple alone, so its default band reads experimental. The held-out
#: ``strata_n1000`` cell of ``band-t-reference-held-out`` licenses no row.
T_BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # default_band_properties.SOURCES["categorical_ltmle"]: canonical-categorical-ltmle's
    # in-sample fit, at n = 2,000 and n = 8,000.
    "G08.in_sample": (
        _t_band("band_t_reference", "categorical_ltmle"),
        _t_band("band_t_reference", "categorical_ltmle_n8000"),
    ),
    # SOURCES["categorical_ltmle_crossfit"]: the cross-fitted categorical LTMLE fit.
    "G08.cross_fitted": (_t_band("band_t_reference", "categorical_ltmle_crossfit"),),
    # band_t_reference_properties._six_regimens: longitudinal-sdr's cross-fitted band fit.
    "G23.cross_fitted": (_t_band("band_t_reference", "six_regimens"),),
    # SOURCES["ordinary_binary"]: ordinary in-sample TMLE over the binary estimands.
    "T01.binary": (_t_band("band_t_reference", "ordinary_binary"),),
    # band_t_reference_properties._strata: canonical-stratified-tmle's in-sample fit.
    "T13": (
        _t_band("band_t_reference", "strata"),
        _t_band("band_t_reference", "strata_n8000"),
    ),
    # _strata(crossfit=True): the cross-fitted stratified fit.
    "T14": (_t_band("band_t_reference", "crossfit_strata"),),
    # SOURCES["point_msm"]: the in-sample point-treatment MSM fit.
    "T18": (_t_band("band_t_reference", "point_msm"),),
    # SOURCES["cde_z0"]: cde-tmle's z = 0 fit with missing outcomes, at n = 2,000 and 8,000.
    "T30": (
        _t_band("band_t_reference", "cde_z0"),
        _t_band("band_t_reference", "cde_z0_n8000"),
    ),
}


#: The study whose cells license the ``wald_policy`` kind (``variance="policy_weighted"``).
POLICY_STUDY: Final[str] = "mtp-policy-variance"


def _policy(cell: str) -> str:
    return f"{POLICY_STUDY}:{cell}"


#: The ``mtp-policy-variance`` option cells that license ``wald_policy`` on each row (Fix-5 plan,
#: section 7.3). Every cell passed its bias, its coverage floor and its SE-ratio clause, and its
#: controls failed as declared. A row named here licenses ``wald_policy`` and cites the study;
#: every other row leaves an option fit experimental. ``G39.*.tau3`` is not named: its
#: configuration was held out for the variance-learner screen, so no gated cell measures it.
POLICY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    **{
        f"G39.{engine}.tau{tau}": tuple(
            _policy(f"policy_variance/pricing_{engine}_tau{tau}__{quantity}__option")
            for quantity in ("ey", "ate")
        )
        for engine in ("ltmle", "sdr")
        for tau in (2, 5)
    },
    "G10.continuous": (
        _policy("policy_calibration/p4_ltmle__option"),
        _policy("policy_variance/boundaries_ltmle_p4__ey__option"),
        _policy("policy_variance/boundaries_ltmle_p4__ate__option"),
    ),
    "G24.mtp.in_sample": (
        _policy("policy_calibration/p4_sdr__option"),
        _policy("policy_variance/boundaries_sdr_p4__ey__option"),
        _policy("policy_variance/boundaries_sdr_p4__ate__option"),
    ),
}

#: The condition every ``wald_policy`` licence states (Fix-5 plan, section 3.3). The key cannot
#: tell an exact ratio from a learned one, so the note carries the condition.
_POLICY_CONDITION = (
    "validated with an exact or known ratio; with a learned ratio the outcome model must be "
    "consistent"
)

#: The notes of the ``variance="policy_weighted"`` readings on each row, from the committed
#: ``mtp-policy-variance`` rows: the licence's reading and condition where :data:`POLICY_CELLS`
#: names the row, and the screen reading where it does not.
POLICY_NOTES: Final[Mapping[str, tuple[str, ...]]] = {
    "G39.ltmle.tau5": (
        "variance='policy_weighted' (mtp-policy-variance): conservative, SE ratio 1.113 to "
        "1.117 (99% intervals 1.086 to 1.144), coverage 0.980 to 0.981; "
        f"{_POLICY_CONDITION}. With a learned classifier ratio it reads coverage 0.970 to "
        "0.972 and SE ratio 1.063 to 1.071 (reported, not gated)",
    ),
    "G39.sdr.tau5": (
        "variance='policy_weighted' (mtp-policy-variance): conservative, SE ratio 1.143 to "
        "1.145 (99% intervals 1.117 to 1.173), coverage 0.983; "
        f"{_POLICY_CONDITION}. With a learned classifier ratio it reads coverage 0.977 to "
        "0.981 and SE ratio 1.092 to 1.098 (reported, not gated)",
    ),
    "G39.ltmle.tau2": (
        "variance='policy_weighted' (mtp-policy-variance): calibrated, SE ratio 1.001 to "
        f"1.019, coverage 0.952 to 0.954; {_POLICY_CONDITION}",
    ),
    "G39.sdr.tau2": (
        "variance='policy_weighted' (mtp-policy-variance): calibrated, SE ratio 0.992 to "
        f"0.995, coverage 0.945 to 0.952; {_POLICY_CONDITION}",
    ),
    "G39.ltmle.tau3": (
        "variance='policy_weighted' is experimental on this row: no gated cell measures three "
        "nodes. The held-out learner screen read SE ratio 1.079 to 1.085 and coverage 0.965 to "
        "0.968 on 400 draws, which is not a gate",
    ),
    "G39.sdr.tau3": (
        "variance='policy_weighted' is experimental on this row: no gated cell measures three "
        "nodes. The held-out learner screen read SE ratio 1.081 to 1.087 and coverage 0.965 to "
        "0.973 on 400 draws, which is not a gate",
    ),
    "G10.continuous": (
        "variance='policy_weighted' (mtp-policy-variance): conservative under plan p4, SE ratio "
        "1.056 to 1.085, coverage 0.966 to 0.971, with the correct or the primary outcome "
        f"learners and the oracle hazard; {_POLICY_CONDITION}",
    ),
    "G24.mtp.in_sample": (
        "variance='policy_weighted' (mtp-policy-variance): conservative under plan p4, SE ratio "
        "1.046 to 1.062, coverage 0.966 to 0.969, with a UnitRangePseudo or LinearRegression "
        f"first node; {_POLICY_CONDITION}. With the default SuperLearner pseudo learner the "
        "option covers 0.971 (reported)",
    ),
}

#: Notes of the default Wald interval from the ``mtp-policy-variance`` tail-size twins (Fix-5
#: plan, section 7.3). Each names a quantity whose committed cell sits below twice its tail size
#: and the twin that reads the interval at the gated n. Each twin passed, so no row gains a
#: shortfall. A note stands first in its row's limits, as ``_lh_note`` does.
TAIL_NOTES: Final[Mapping[str, tuple[str, ...]]] = {
    "G39.ltmle.tau3": (
        "X39-below-tail-size: the price_down rows are gated at n = 5,600, twice their tail size; "
        "the 5,600-row twin reads coverage 0.952 to 0.955 and SE ratio 1.023 to 1.029",
    ),
    "G39.sdr.tau3": (
        "X39-below-tail-size: the price_down rows are gated at n = 5,600, twice their tail size; "
        "the 5,600-row twin reads coverage 0.945 to 0.947 and SE ratio 0.983 to 1.003",
    ),
    "G39.ltmle.tau5": (
        "X39-below-tail-size: the price_up rows are gated at n = 5,000 by a margin of at least "
        "72 rows. "
        "The up_oracle_tau5 calibration cell is read by its 4,000-row twin: coverage 0.944, SE "
        "ratio 0.984 (0.962 to 1.006). The up_learned_classifier_tau5 cell is a lower bound on "
        "its tail size; its reporting twin reads coverage 0.941, SE ratio 0.978",
    ),
    "G10.continuous_atoms": (
        "X39-below-tail-size: ate_regimen[p5 vs natural] and the p5 calibration cell are below "
        "the tail-size rule at the committed n (n_kappa 3,120); the 6,400-row twins read "
        "coverage 0.947, SE ratio 1.009 (truth twin) and 1.002 (0.972 to 1.032)",
    ),
    "G24.mtp.in_sample_atoms": (
        "X39-below-tail-size: ate_regimen[p5 vs natural] and the p5_sdr calibration cell are "
        "below the tail-size rule at the committed n (n_kappa 3,120); the 6,400-row twins read "
        "coverage 0.950 and 0.947, SE ratio 0.991 (truth twin) and 0.993 (0.966 to 1.023)",
    ),
    "G24.mtp.in_sample": (
        "X40: the p4_sdr cell at n = 4,000 reads coverage 0.937 and SE ratio 0.919 (0.891 to "
        "0.950), below its tail size; its 104,400-row twin reads SE ratio 0.990 (0.963 to 1.020) "
        "and coverage 0.946. The p4 rows at n = 5,000 read an RMS ratio interval that "
        "contains 1, so the committed shortfall reads as chance. With the default SuperLearner "
        "pseudo learner the interval covers 0.948 (0.930 to 0.963), SE ratio 0.946 (0.903 to "
        "0.994)",
    ),
}


#: The measured readings of ``few-cluster-adaptive-learners`` (X54 part (h)), stated on the
#: ``t``-tier rows its gated cells reach as information only. Below 40 clusters a fit with an
#: adaptive learner reads experimental (:func:`cleverly._support.adaptive_nuisance_shortfall`):
#: the study licenses no row (:data:`EXEMPT_STUDIES`), because no row certifies a learner (X129).
ADAPTIVE_LEARNER_NOTES: Final[Mapping[str, tuple[str, ...]]] = {
    "T11.stacked": (
        "For information, few-cluster-adaptive-learners measured stacked TMLE with the default "
        "learner library at 10, 20 and 40 clusters on two laws: coverage 0.937 to 0.953, SE "
        "ratio 1.009 to 1.034, and every gated cell passed. Below 40 clusters the label does "
        "not cover an adaptive learner.",
    ),
    "G07": (
        "For information, few-cluster-adaptive-learners measured cross-fitted LTMLE with the "
        "default learner library at 20 clusters: coverage 0.941, SE ratio 0.972, and "
        "every gated cell passed. Below 40 clusters the label does not cover an adaptive "
        "learner.",
    ),
}


#: The kinds of policy map each row's studies fitted, where the row covers fewer than every kind
#: (:func:`cleverly._support.policy_map_kind`). A row not here is unrestricted. Each listed row's
#: studies fitted additive shifts only: shift-policies (T21, capped and uncapped),
#: point-shift-learned-density, point-mtp-tuning (a ``Shift`` with a tuned cap, and on ``.fitted``
#: a ``FittedPolicy`` returning shifts), two-phase-tmle (an uncapped ``Shift(DELTA)``),
#: mtp-tuning and mtp-tuning-extensions (G41: shifts with tuned caps, and a ``FittedPolicy``
#: returning shifts on ``.ltmle_cross_fitted_fitted``), hazard-mtp (G61's continuous rows, beside
#: an identity ``ModifiedPolicy``) and parametric-gformula (G29.g4: ``Shift(0.0)`` and
#: ``Shift(0.5)``, which the simulation dispatches through ``policy_branches``). A shift's density
#: ratio carries a Jacobian of one, so no cell of these rows measured the Jacobian term a scale
#: map adds, or the branch code of a piecewise or declared policy (X156-F8). A ``Shift`` with any
#: cap and the natural course read as shifts. Two rows also check STUDIED_SHIFT_PAIRS.
#: ``tests/unit/test_policy_map_label.py`` checks the record against the rows.
STUDIED_POLICY_MAPS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        **dict.fromkeys(
            (
                "T21",
                "T-point-shift-learned-density",
                "T-point-mtp-tuning",
                "T-point-mtp-tuning.strata",
                "T-point-mtp-tuning.missing",
                "T-point-mtp-tuning.intermediate",
                "T-point-mtp-tuning.atoms",
                "T-two-phase-tmle.shift.declared",
                "T-two-phase-tmle.shift.fitted",
                "G41.ltmle",
                "G41.sdr",
                "G41.ltmle_cross_fitted",
                "G41.ltmle_cross_fitted_classifier",
                "G41.ltmle_atoms",
                "G41.ltmle_cross_fitted_atoms",
                "G41.ltmle_cross_fitted_stopping",
                "G41.ltmle_repeated_classifier",
                "G61.density",
                "G61.classifier",
                "G61.cross_fitted",
                "G29.g4",
            ),
            frozenset({"shift"}),
        ),
        **dict.fromkeys(
            ("T-point-mtp-tuning.fitted", "G41.ltmle_cross_fitted_fitted"),
            frozenset({"shift", "fitted"}),
        ),
    }
)

#: Intact core counts for primary reporting and the single property contrast.
T21_PRIMARY_BINS: Final = 320
T21_PROPERTY_BINS: Final = 20
T21_PROPERTY_SHIFT: Final = (0.5, 3.0)

#: The ``(target, tuner)`` pairs each tuned-cap row's cells fitted (mtp-tuning and
#: mtp-tuning-extensions). At the population target the curve holds the tuner's own influence
#: function, which a dose quantile and a quantile regression do not share, so a cell of one is no
#: evidence for the other. A row not here is unrestricted.
STUDIED_TUNERS: Final[Mapping[str, frozenset[tuple[str, str]]]] = MappingProxyType(
    {
        "G41.ltmle": frozenset({("population", "quantile"), ("population", "regression")}),
        "G41.sdr": frozenset({("population", "quantile")}),
        "G41.ltmle_cross_fitted": frozenset(
            {
                ("population", "quantile"),
                ("fold_average", "quantile"),
                ("fold_average", "regression"),
            }
        ),
        "G41.ltmle_cross_fitted_classifier": frozenset({("population", "quantile")}),
        "G41.ltmle_atoms": frozenset({("population", "quantile"), ("population", "regression")}),
        "G41.ltmle_cross_fitted_atoms": frozenset({("fold_average", "quantile")}),
        "G41.ltmle_cross_fitted_stopping": frozenset({("fold_average", "quantile")}),
        "G41.ltmle_repeated_classifier": frozenset({("population", "quantile")}),
    }
)

#: The fixed (delta, cap) pairs with interval evidence, beyond the natural course.
#: These rows restrict both the kind of map and the policies and comparisons within it.
STUDIED_SHIFT_PAIRS: Final[Mapping[str, tuple[tuple[float, float | None], ...]]] = MappingProxyType(
    {
        "T21": ((0.25, None), T21_PROPERTY_SHIFT),
        "T-point-shift-learned-density": ((0.5, None), (1.0, None), (0.5, 5.0)),
    }
)


def shift_description(delta: float, cap: object) -> str:
    """Describe an additive shift without rounding a near miss to a measured value.

    Parameters
    ----------
    delta : float
        Signed dose increment.
    cap : object
        The declared boundary, or ``None`` for an uncapped shift.

    Returns
    -------
    str
        The increment and cap used in the limits and policy-map condition.
    """
    amount = f"{delta:+}".removesuffix(".0")
    boundary = "uncapped" if cap is None else f"with cap {str(cap).removesuffix('.0')}"
    return f"{amount} {boundary}"


def measured_shifts(row_id: str) -> str:
    """Name the fixed shifts and reference measured on a density row.

    Parameters
    ----------
    row_id : str
        A row in :data:`STUDIED_SHIFT_PAIRS`.

    Returns
    -------
    str
        The sentence listing the measured pairs and their common reference.
    """
    shifts = [shift_description(*pair) for pair in STUDIED_SHIFT_PAIRS[row_id]]
    listed = f"{', '.join(shifts[:-1])} and {shifts[-1]}"
    return f"{row_id} measured {listed}, each against the natural course."


_SHIFT_PAIR_LIMITS: Final[Mapping[str, str]] = {
    row_id: (
        f"{measured_shifts(row_id)} Each mean must describe the natural course or a listed "
        "shift. Each difference must compare a listed shift with the natural course in either "
        "order. Otherwise every estimate in the fit reads experimental. "
        f"{evidence}"
    )
    for row_id, evidence in {
        "T21": (
            "With known density in sample at n = 2,000, primary evidence requires 320 core bins. "
            "Python and R lmtp passed the checks for all three means and both differences "
            "over 800 draws. At 20 core bins only the +0.5 shift with cap 3 versus natural "
            "course has Python property evidence over 4,000 draws with both nuisances "
            "correct. Both grids require intact core bins before tail refinement."
        ),
        "T-point-shift-learned-density": (
            "The row requires stacked cross-fitting on 40 core bins. The study used three "
            "folds, but the row allows other fold counts. All four means and three differences "
            "passed the 1,200-draw primary checks. The 19,600-draw calibration and controls "
            "checked only differences."
        ),
    }.items()
}


#: The limit each row of :data:`STUDIED_POLICY_MAPS` states, by the kinds its studies fitted.
_POLICY_MAP_LIMITS: Final[Mapping[frozenset[str], str]] = {
    frozenset({"shift"}): (
        "Its studies fitted additive shifts only, so a Shift with any cap or the natural course "
        "keeps the label, and a fit with a Scale, Piecewise or declared ModifiedPolicy reads "
        "experimental."
    ),
    frozenset({"shift", "fitted"}): (
        "Its studies fitted additive shifts only, and a FittedPolicy whose fitting step returned "
        "shifts, so a Shift with any cap, the natural course or such a fitted policy keeps the "
        "label, and a fit with a Scale, Piecewise or declared ModifiedPolicy, or a FittedPolicy "
        "that returns one, reads experimental."
    ),
}


#: The cluster imbalance each clustered row's licensing cells drew, ``(by_rows, by_weight)``:
#: the largest cluster over the mean cluster, by rows with positive weight and by weight mass
#: (:func:`cleverly._support.cluster_imbalance`), the realised maximum over every registered
#: replicate rounded up to two decimals (:func:`cleverly._support.measured_imbalance`). A row
#: covers a clustered fit only up to it (X182-F13); keyed by exact row id, and
#: ``tests/unit/test_cluster_limits.py`` recomputes each entry from the cells' draws. Every
#: row on the ``clustered`` or ``t`` tier has an entry.
CLUSTER_LIMITS: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    {
        "T10.unweighted": (2.05, 2.05),
        "T10.cluster_average": (2.0, 1.0),
        "T10.fold_evaluated": (1.0, 1.0),
        "T11.in_sample": (3.34, 3.34),
        "T11.stacked": (3.34, 3.34),
        "T11.fold_evaluated": (1.0, 1.0),
        "D05": (3.34, 3.34),
        "G06": (2.56, 2.56),
        "T12": (2.61, 2.61),
        "T37.clustered": (1.0, 1.0),
        "T37.few_cluster": (1.0, 1.0),
        "T42.clustered": (1.64, 1.64),
        "T42.clustered_equal_sizes": (1.64, 1.64),
        "T29.clustered": (1.0, 1.0),
        "D04": (2.04, 2.04),
        "C10.clustered": (1.0, 1.0),
        "AI.known_clustered": (2.08, 2.08),
        "AI.points_clustered": (2.06, 2.06),
        "T49.clustered": (1.0, 1.0),
        "T-case-control.design-ii": (1.0, 6.66),
        "G05.cross_fitted": (1.0, 1.0),
        "G05.in_sample": (1.0, 1.0),
        "G07": (2.76, 2.76),
        "G16": (1.0, 1.0),
        "G31.clustered": (1.0, 1.0),
        "G31.clustered_per_horizon": (1.0, 1.0),
        "G26.clusters_200": (1.0, 1.0),
        "G26.clusters_20": (1.0, 1.0),
        "G34.clustered": (1.0, 1.0),
        "G42.clustered": (1.0, 1.0),
        "G44.law_c": (1.0, 1.0),
    }
)


#: The fewest clusters each clustered row's licensing cells drew: the smallest
#: :func:`cleverly.inference.cluster.fewest_clusters` over every registered replicate of every
#: licensing cell. A row covers a clustered fit only when the fit has at least that many
#: positive-mass clusters, over the fit and each baseline stratum (X182-F14); the library-wide
#: floors of the ``clustered`` and ``t`` tiers still apply beneath it. Keyed like
#: :data:`CLUSTER_LIMITS`, and ``tests/unit/test_cluster_limits.py`` recomputes each entry from
#: the cells' draws.
CLUSTER_COUNTS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "T10.unweighted": 200,
        "T10.cluster_average": 200,
        "T10.fold_evaluated": 40,
        "T11.in_sample": 10,
        "T11.stacked": 10,
        "T11.fold_evaluated": 10,
        "D05": 10,
        "G06": 20,
        "T12": 40,
        "T37.clustered": 200,
        "T37.few_cluster": 30,
        "T42.clustered": 200,
        "T42.clustered_equal_sizes": 200,
        "T29.clustered": 100,
        "D04": 200,
        "C10.clustered": 100,
        "AI.known_clustered": 200,
        "AI.points_clustered": 200,
        "T49.clustered": 800,
        "T-case-control.design-ii": 2000,
        "G05.cross_fitted": 100,
        "G05.in_sample": 60,
        "G07": 20,
        "G16": 25,
        "G31.clustered": 25,
        "G31.clustered_per_horizon": 25,
        "G26.clusters_200": 200,
        "G26.clusters_20": 20,
        "G34.clustered": 800,
        "G42.clustered": 200,
        "G44.law_c": 800,
    }
)


def _cluster_limit_text(limit: tuple[float, float], count: int) -> str:
    """The limit sentence of a clustered row: the imbalance and fewest clusters its cells drew."""
    by_rows, by_weight = limit
    fewest = (
        f" Its cells drew no fewer than {count} clusters, so a clustered fit with fewer reads "
        "experimental."
    )
    if by_rows == 1.0 and by_weight == 1.0:
        return (
            "Measured on equal, equally weighted clusters only: a clustered fit reads this row "
            "only while its largest cluster is at most 1.00 times the mean cluster size, by rows "
            "and by weight (two decimals), so a fit with unequal clusters reads experimental."
            + fewest
        )
    return (
        f"Measured clusters up to {by_rows:.2f} times the mean cluster size ({by_weight:.2f} "
        "by weight): a clustered fit with a larger cluster relative to the mean reads "
        "experimental." + fewest
    )


def _reads_events_in_sample(row: SupportRow) -> bool:
    """Whether the row's intervals read the training residuals of a model of a binary outcome."""
    key = row.key
    return (
        "in_sample" in key.splitting
        and not {"ipw", "adaptive_iptw"} & {*key.engine}
        and "binomial" in key.outcome
    )


def _with_shortfalls(rows: Iterable[SupportRow]) -> tuple[SupportRow, ...]:
    """Attach the shortfall, limit, ``t`` band and band-draw tables to their rows.

    The tables are :data:`SHORTFALLS`, :data:`MEASURED_LIMITS`, :data:`T_BAND_CELLS`,
    :data:`BAND_OPTION_DRAWS`, :data:`POLICY_CELLS`, :data:`POLICY_NOTES`,
    :data:`TAIL_NOTES`, :data:`ADAPTIVE_LEARNER_NOTES`, the policy-map limit of each row of
    :data:`STUDIED_POLICY_MAPS` and the cluster imbalance of each row of
    :data:`CLUSTER_LIMITS` and fewest clusters of :data:`CLUSTER_COUNTS`, which also join the
    row's key as the options ``cluster_size`` and ``cluster_count``. A
    ``t`` band cell measured the band at :data:`DEFAULT_BAND_DRAWS` draws. An in-sample row of a
    binary outcome takes :data:`~cleverly._studied_widths.CONCENTRATED_LIMIT`.
    """
    out = []
    for row in rows:
        pairs = tuple(
            (kind, text) for (row_id, kind), text in SHORTFALLS.items() if row_id == row.id
        )
        limits = tuple(
            dict.fromkeys(
                (
                    *TAIL_NOTES.get(row.id, ()),
                    *row.limits,
                    *MEASURED_LIMITS.get(row.id, ()),
                    *POLICY_NOTES.get(row.id, ()),
                    *ADAPTIVE_LEARNER_NOTES.get(row.id, ()),
                    *((CONCENTRATED_LIMIT,) if _reads_events_in_sample(row) else ()),
                    *(
                        (
                            _SHIFT_PAIR_LIMITS.get(
                                row.id, _POLICY_MAP_LIMITS[STUDIED_POLICY_MAPS[row.id]]
                            ),
                        )
                        if row.id in STUDIED_POLICY_MAPS
                        else ()
                    ),
                    *(
                        (_cluster_limit_text(CLUSTER_LIMITS[row.id], CLUSTER_COUNTS[row.id]),)
                        if row.id in CLUSTER_LIMITS
                        else ()
                    ),
                )
            )
        )
        if row.id in CLUSTER_LIMITS:
            keyed = {
                **dict(row.key.options),
                CLUSTER_SIZE: CLUSTER_LIMITS[row.id],
                CLUSTER_COUNT: CLUSTER_COUNTS[row.id],
            }
            row = replace(row, key=replace(row.key, options=tuple(sorted(keyed.items()))))
        if POLICY_CELLS.get(row.id):
            row = replace(
                row,
                kinds=row.kinds | {"wald_policy"},
                evidence=tuple(dict.fromkeys((*row.evidence, POLICY_STUDY))),
                cells=tuple(dict.fromkeys((*row.cells, *POLICY_CELLS[row.id]))),
            )
        if T_BAND_CELLS.get(row.id):
            options = (*row.band_options, T_BAND_OPTION) if "band" in row.kinds else ()
            row = replace(
                row,
                kinds=row.kinds | {"band"},
                evidence=tuple(dict.fromkeys((*row.evidence, T_BAND_STUDY))),
                band_options=options or (T_BAND_OPTION,),
            )
        measured = {
            DEFAULT_BAND_OPTION: BAND_OPTION_DRAWS.get(row.id, DEFAULT_BAND_DRAWS),
            T_BAND_OPTION: DEFAULT_BAND_DRAWS,
            PROJECTION_BAND_OPTION: PROJECTION_BAND_DRAWS,
        }
        draws = (
            tuple((option, measured[option]) for option in row.band_options)
            if "band" in row.kinds
            else ()
        )
        limits = (*limits, *pending_limits(row.evidence))
        out.append(replace(row, shortfalls=pairs, limits=limits, band_option_draws=draws))
    return tuple(out)


def _categorical_point_rows() -> tuple[SupportRow, ...]:
    """The point rows of the study ``categorical-incremental`` (X43): ``T35``.

    A categorical tilt fit on one of these configurations carries the evidence of the study.
    Any other categorical tilt fit stays labelled ``experimental``.
    """
    slug = ["categorical-incremental"]
    point: dict[str, Any] = {
        "families": ("P9",),
        # T_a and T_b of tests/discrete_law_categorical_incremental.py (X157-F3).
        "tilt_ratio": 4.0,
        "outcome": ("gaussian", "bounded"),
        "treatment": ("arms3",),
    }
    return (
        point_row("T35.in_sample", slug, **point, cells=["point_in_sample"]),
        point_row(
            "T35.cross_fitted",
            slug,
            **point,
            splitting=("stacked",),
            cells=[
                "point_crossfit",
                "point_contrast_t_a",
                "point_contrast_t_b",
                "point_contrast_t_a__full_eif",
                "point_contrast_t_a__sharp_null",
                "point_contrast_t_a__alternative",
            ],
        ),
        point_row(
            "T35.known",
            slug,
            **point,
            splitting=("stacked",),
            qualifiers=("known_mechanism",),
            cells=["point_known_t_a"],
        ),
        point_row(
            "T35.strata",
            slug,
            **point,
            splitting=("stacked",),
            qualifiers=("strata",),
            cells=["point_stratified_t_a_v1"],
        ),
    )


# ----------------------------------------------------------- adaptive-propensity IPTW (X21)

_AI_SLUG: Final[tuple[str, ...]] = ("adaptive-iptw",)
_AI_RM_CF_SLUG: Final[tuple[str, ...]] = ("adaptive-iptw-regime-missing-crossfit",)
_AI_REPEATS_SLUG: Final[tuple[str, ...]] = ("adaptive-iptw-repeats",)
_AI_STACKED: Final[tuple[str, ...]] = ("stacked",)
_AI_REPEATED: Final[tuple[str, ...]] = ("stacked", "repeated")

_AI_COMPARATOR: Final[str] = (
    "The study's drtmle comparator runs are pending, so the evidence is Python property "
    "evidence only."
)
_AI_NO_COMPARATOR: Final[str] = (
    "No comparator: drtmle 1.1.2 has no regime key, so the evidence is Python property "
    "evidence only."
)
_AI_NO_REPEAT_COMPARATOR: Final[str] = (
    "No comparator: drtmle 1.1.2 has no repeat aggregate, so the evidence is Python property "
    "evidence only."
)
_AI_REPEATS: Final[str] = (
    "The report is the median of the draws with the within-plus-between variance, measured at "
    "repeats=5. The key holds neither the fold count nor the repeat count, so a fit at another "
    "repeat count matches the row on the argument for any fixed count, and no cell measures "
    "it. A repeated fit with weights, clusters, strata or missing data matches no row and is "
    "experimental."
)
_AI_LEARNERS: Final[str] = (
    "The row covers a fixed-basis reduced regression, whose score the interval stacks, and "
    "any estimated mechanism learner: the key reads only whether the mechanism is known. The "
    "study fitted parametric mechanism learners on laws where they are correct. The "
    "estimator's remainder is linear in the mechanism's error, so the point estimate is only "
    "as accurate as the mechanism fit, which the analyst checks: with a cross-fitted "
    "gradient-boosting mechanism on law P the study measured standardized biases of -0.73, "
    "0.81 and 1.17 (cells bias/*__flexible). An estimated-mechanism row licenses the point "
    "estimate only, which keeps the row with any mechanism learner."
)
_AI_PLUGIN: Final[str] = (
    "Under an estimated mechanism the row licenses the point estimate only. The plug-in "
    "standard error and interval of the fit are a diagnostic."
)
_AI_EPSILON_PATH: Final[str] = (
    "Under cross-fitting, the interval argument needs the epsilon-path condition of S5 in "
    "docs/technical-reference/adaptive-iptw.md. That condition stays open."
)


def _ai_cells(family: str, cell: str, labels: Sequence[str]) -> list[str]:
    """The cells ``<label>__<cell>`` of one property family of ``adaptive-iptw``."""
    return [f"{family}/{label}__{cell}" for label in labels]


def _ai_calibration(cell: str, labels: Sequence[str]) -> list[str]:
    return _ai_cells("interval_calibration", f"{cell}__correctly_specified", labels)


def _ai_bias(cell: str, labels: Sequence[str]) -> list[str]:
    return _ai_cells("bias", cell, labels)


def _ai_necessity(*labels: str) -> list[str]:
    return [f"targeting_necessity/{label}__targeted" for label in labels]


def _adaptive_iptw_rows() -> tuple[SupportRow, ...]:
    """The rows of the study ``adaptive-iptw`` (X21), one per configuration of its cells.

    A known mechanism, declared for the whole fit, licenses the Wald interval where the
    calibration cells pass. An estimated mechanism licenses the point only, because the
    estimator withholds the interval there. The key reads whether the mechanism is known or
    estimated, and whether the reduced regression has a fixed basis
    (:func:`cleverly._support.learner_family`), because its score is stacked. No row names a
    mechanism learner (X129): each estimated row's limits state the learner its cells fitted.
    """
    engine = ("adaptive_iptw",)
    arms = ("ey0", "ey1", "ate")
    regimes = ("ey_d", "ey_s", "ey_never", "ate_d", "ate_s")
    ratios = ("rr", "or")
    known_options = {"mechanism_learner": "known", "reduced_learner": "fixed_basis"}
    known: dict[str, Any] = {"engine": engine, "splitting": _AI_STACKED, "options": known_options}
    one_step: dict[str, Any] = known | {"options": known_options | {"form": "one_step"}}
    known_limits = [_AI_COMPARATOR, _AI_LEARNERS, _AI_EPSILON_PATH]
    points: dict[str, Any] = {
        "engine": engine,
        "kinds": _POINT,
        "options": {"mechanism_learner": "estimated", "reduced_learner": "fixed_basis"},
        "limits": [_AI_COMPARATOR, _AI_LEARNERS, _AI_PLUGIN],
    }
    cross: dict[str, Any] = points | {
        "splitting": _AI_STACKED,
        "limits": [*points["limits"], _AI_EPSILON_PATH],
    }
    regime_cross: dict[str, Any] = cross | {
        "limits": [_AI_NO_COMPARATOR, *cross["limits"][1:]],
    }
    # ``adaptive-iptw-repeats`` (X81 (a)): the same configurations over five cross-fitting
    # draws. A repeated fit refuses the band, so the known rows carry point and Wald only.
    repeated_limits = [_AI_NO_REPEAT_COMPARATOR, _AI_LEARNERS, _AI_EPSILON_PATH, _AI_REPEATS]
    known_repeated: dict[str, Any] = known | {
        "splitting": _AI_REPEATED,
        "kinds": frozenset({"point", "wald"}),
        "qualifiers": ("known_mechanism",),
        "limits": repeated_limits,
    }
    one_step_repeated: dict[str, Any] = known_repeated | {"options": one_step["options"]}
    cross_repeated: dict[str, Any] = cross | {
        "splitting": _AI_REPEATED,
        "limits": [
            _AI_NO_REPEAT_COMPARATOR,
            _AI_LEARNERS,
            _AI_PLUGIN,
            _AI_EPSILON_PATH,
            _AI_REPEATS,
        ],
    }

    rows = [
        point_row(
            "AI.known_arms.targeted",
            _AI_SLUG,
            **known,
            families=("P1", "P2"),
            qualifiers=("known_mechanism",),
            kinds=frozenset({"point", "wald", "band"}),
            cells=[
                *_ai_calibration("known_arms", (*arms, *ratios)),
                "simultaneous_coverage/known_band__simultaneous_band",
            ],
            limits=known_limits,
        ),
        point_row(
            "AI.known_arms.one_step",
            _AI_SLUG,
            **one_step,
            families=("P1", "P2"),
            qualifiers=("known_mechanism",),
            cells=_ai_calibration("one_step_known_arms", (*arms, *ratios)),
            limits=[*known_limits, "The one-step form has no simultaneous-band cell."],
        ),
        point_row(
            "AI.known_regimes.targeted",
            _AI_SLUG,
            **known,
            families=("P5", "P6"),
            qualifiers=("known_mechanism",),
            cells=_ai_calibration("known_regimes", regimes),
            limits=known_limits,
        ),
        point_row(
            "AI.known_regimes.one_step",
            _AI_SLUG,
            **one_step,
            families=("P5", "P6"),
            qualifiers=("known_mechanism",),
            cells=_ai_calibration("one_step_known_regimes", regimes),
            limits=known_limits,
        ),
        point_row(
            "AI.known_weighted",
            _AI_SLUG,
            **known,
            families=("P1",),
            weighting="fixed",
            qualifiers=("known_mechanism",),
            cells=_ai_calibration("known_weighted", arms),
            limits=known_limits,
        ),
        point_row(
            "AI.known_clustered",
            _AI_SLUG,
            **known,
            families=("P1",),
            dependence="clustered",
            qualifiers=("known_mechanism",),
            cells=_ai_calibration("known_clustered", arms),
            limits=known_limits,
        ),
        point_row(
            "AI.known_stratified",
            _AI_SLUG,
            **known,
            families=("P1",),
            qualifiers=("known_mechanism", "strata"),
            cells=_ai_calibration("known_stratified", ("ate_v0", "ate_v1", "ate_v2")),
            limits=known_limits,
        ),
        point_row(
            "AI.points.cross_fit",
            _AI_SLUG,
            **cross,
            families=("P1",),
            cells=[
                *_ai_bias("correct", arms),
                *_ai_bias("rate", arms),
                *_ai_bias("level_set_breaking_h1", ("ey1",)),
                *_ai_bias("parametric_q_ne_qr", ("ey1",)),
                *(f"root_n_points/n_{n}" for n in (500, 1500, 4500)),
                *_ai_necessity("p_ey0", "p_ey1", "p_ate"),
            ],
        ),
        point_row(
            "AI.points.in_sample",
            _AI_SLUG,
            **points,
            families=("P1",),
            cells=_ai_bias("insample_correct", arms),
        ),
        point_row(
            "AI.points_three_arm",
            _AI_SLUG,
            **cross,
            families=("P1",),
            treatment=("arms3",),
            cells=[
                *_ai_bias("three_arm", ("ey_low", "ey_medium", "ey_high", "ate_low", "ate_medium")),
                *_ai_bias(
                    "rate_reduced", ("ey_low", "ey_medium", "ey_high", "ate_low", "ate_medium")
                ),
            ],
        ),
        merge_rows(
            "AI.points_missing_outcome.cross_fit",
            point_row(
                "AI.points_composite",
                _AI_SLUG,
                **cross,
                families=("P1",),
                missing=("outcome",),
                cells=_ai_bias("composite_l1", arms),
            ),
            point_row(
                "AI.points_natural_course",
                _AI_SLUG,
                **cross,
                families=("P1", "P4"),
                missing=("outcome",),
                cells=[
                    *_ai_bias("natural_course", ("ey0", "ey_obs", "par", "paf")),
                    *_ai_necessity("cn_ey_obs"),
                ],
            ),
        ),
        point_row(
            "AI.points_missing_outcome.in_sample",
            _AI_SLUG,
            **points,
            families=("P1",),
            missing=("outcome",),
            cells=_ai_bias("insample_composite_l1", arms),
        ),
        point_row(
            "AI.points_composite_three_arm.cross_fit",
            _AI_SLUG,
            **cross,
            families=("P1",),
            treatment=("arms3",),
            missing=("outcome",),
            cells=_ai_bias("composite_l3", ("ey_low", "ey_mid", "ey_high", "ate_low", "ate_mid")),
        ),
        point_row(
            "AI.points_composite_three_arm.in_sample",
            _AI_SLUG,
            **points,
            families=("P1",),
            treatment=("arms3",),
            missing=("outcome",),
            cells=_ai_bias(
                "insample_composite_l3", ("ey_low", "ey_mid", "ey_high", "ate_low", "ate_mid")
            ),
        ),
        point_row(
            "AI.points_weighted",
            _AI_SLUG,
            **cross,
            families=("P1",),
            weighting="fixed",
            cells=_ai_bias("weighted", arms),
        ),
        point_row(
            "AI.points_clustered",
            _AI_SLUG,
            **cross,
            families=("P1",),
            dependence="clustered",
            cells=_ai_bias("clustered", arms),
        ),
        point_row(
            "AI.points_stratified",
            _AI_SLUG,
            **cross,
            families=("P1",),
            qualifiers=("strata",),
            cells=_ai_bias("stratified", ("ate_v0", "ate_v1", "ate_v2")),
        ),
        point_row(
            "AI.points_regime",
            _AI_SLUG,
            **cross,
            families=("P5", "P6"),
            cells=[*_ai_bias("regime", regimes), *_ai_necessity("pd_d", "pd_s")],
        ),
        point_row(
            "AI.points_regime_missing.in_sample",
            _AI_SLUG,
            **points,
            families=("P5", "P6"),
            missing=("outcome",),
            cells=[
                *_ai_bias("insample_regime_missing", ("ey_d", "ey_s", "ate_s_vs_d")),
                *_ai_necessity("rm_d"),
            ],
        ),
        point_row(
            "AI.points_regime_missing.cross_fit",
            _AI_RM_CF_SLUG,
            **regime_cross,
            families=("P5", "P6"),
            missing=("outcome",),
            cells=[
                *_ai_bias("regime_missing_crossfit", ("ey_d", "ey_s", "ate_s_vs_d")),
                *_ai_necessity("rm_cf_d"),
            ],
        ),
        point_row(
            "AI.points_regime_missing_treatment.cross_fit",
            _AI_RM_CF_SLUG,
            **regime_cross,
            families=("P5",),
            missing=("outcome", "treatment"),
            cells=_ai_bias("regime_missing_treatment_crossfit", ("ey_d",)),
        ),
        point_row(
            "AI.points_missing_treatment.cross_fit",
            _AI_SLUG,
            **cross,
            families=("P1",),
            missing=("outcome", "treatment"),
            cells=_ai_bias("missing_treatment_crossfit", arms),
        ),
        point_row(
            "AI.points_missing_treatment.in_sample",
            _AI_SLUG,
            **points,
            families=("P1", "P5"),
            missing=("outcome", "treatment"),
            cells=[
                *_ai_bias("insample_missing_treatment", arms),
                *_ai_bias("insample_regime_missing_treatment", ("ey_d",)),
            ],
        ),
        point_row(
            "AI.known_arms.targeted.repeated",
            _AI_REPEATS_SLUG,
            **known_repeated,
            families=("P1", "P2"),
            cells=_ai_calibration("known_arms_repeated", (*arms, *ratios)),
        ),
        point_row(
            "AI.known_arms.one_step.repeated",
            _AI_REPEATS_SLUG,
            **one_step_repeated,
            families=("P1", "P2"),
            cells=_ai_calibration("one_step_known_arms_repeated", (*arms, *ratios)),
        ),
        point_row(
            "AI.known_regimes.targeted.repeated",
            _AI_REPEATS_SLUG,
            **known_repeated,
            families=("P5", "P6"),
            cells=_ai_calibration("known_regimes_repeated", regimes),
        ),
        point_row(
            "AI.known_regimes.one_step.repeated",
            _AI_REPEATS_SLUG,
            **one_step_repeated,
            families=("P5", "P6"),
            cells=_ai_calibration("one_step_known_regimes_repeated", regimes),
        ),
        point_row(
            "AI.points.cross_fit.repeated",
            _AI_REPEATS_SLUG,
            **cross_repeated,
            families=("P1",),
            cells=_ai_bias("correct_repeated", arms),
        ),
    ]
    return tuple(rows)


#: The point-treatment rows: ordinary TMLE (``T``), DR-TMLE (``D``), C-TMLE (``C``), the
#: categorical tilt (``T35``) and the adaptive-propensity IPTW (``AI``).
def _projection_rows() -> tuple[SupportRow, ...]:
    """The projection rows of ``conditional-projection`` (P1 part (a)): ``T49`` and ``T50``.

    A ``ConditionalContrast`` with a fixed basis keys family ``P13`` (the CATE projection) or
    ``P14`` (the log-CRR projection) on the effect-modification axis.  The rows were added
    because every declared verdict passed: the primary tests (bias leg, coverage floor, SE
    sanity), every ``interval_calibration`` positive and both row-level SE controls, every
    ``bias`` positive and control, and the heterogeneity test's ``type_i_error`` and ``power``
    cells.  Each row is the key of one calibration group of the study, so a composition no
    group measured, such as weights with clusters, matches no row.  The numbers are the
    committed results (``tests/canonical/conditional_projection``).
    """
    common = [
        "The study measures the pointwise Wald intervals of the coefficients of the projection "
        "on Linear(['W1', 'W3']), with continuous modifiers on [-1, 1], binary outcomes, "
        "default targeting, stacked cross-fitting and one outcome regression per arm "
        "(outcome_by_arm=True; the pooled outcome regression has rows of its own, study "
        "projection-evidence). "
        "The basis, the modifiers, the law and n are not in the key, so another basis "
        "(Indicators, Cosine, BSpline, Additive, Tensor), another law or another n reads "
        "supported and rests on the theory alone.",
        "The interval covers the coefficients of the least-squares projection of the CATE on "
        "the basis over the sample's modifier distribution, not the CATE where it lies outside "
        "the span of the basis.",
        "Every calibration group fits consistent learners: a spline GLM per arm for the outcome "
        "and logistic GLMs for the treatment and observation mechanisms, and the ensemble for "
        "the weighted group. The bias ladder (both nuisances off by 5 n^(-1/3)) and two laws "
        "with a declared wrong outcome regression measure bias, not coverage; a misspecified "
        "treatment model is not measured.",
        "The held-out curve checks of curve.diagnostics are not measured and stay "
        "experimental. The simultaneous band of effect_curve(grid=) is measured on T49, T50, "
        "T49.clustered and T49.repeats and reads experimental on every other row. The plug-in "
        "learner (method='ep'), model=None and missing treatment values with cross-fitting "
        "refuse. "
        "Missing treatment values in sample, strata=, repeats and the in-sample bootstrap "
        "have their own rows (study projection-compositions); the cross-fitted bootstrap "
        "reads experimental. DR-TMLE and the per-arm C-TMLE have rows of their own (study "
        "projection-methods). No comparator: no maintained package fits a projection TMLE of "
        "the CATE on a declared basis.",
        "The projection of a controlled direct effect (ControlledDirectEffect with a "
        "ConditionalContrast contrast) carries the intermediate on the missing-data axis. "
        "Rows T49.intermediate and T50.intermediate (study projection-evidence) cover it "
        "stacked and cross-fitted with one outcome regression per arm and complete outcomes; "
        "every other composition reads experimental, among them a declared treatment law, "
        "randomized=True and fold-wise targeting (targeting_scheme='fold'), each exact on a "
        "discrete law. Beside an intermediate, the plug-in learner, strata=, the held-out "
        "curve checks, the score assessment and the targeting curve refuse, and so do missing "
        "outcomes with cross-fitting and missing treatment values (F33).",
    ]
    cells = {
        "": ["obs_1k", "obs_4k", "slow_1k", "slow_4k", "slow_16k", "noweight_dr_4k"],
        # The null_2k and power_4k groups feed only the heterogeneity test cells.
        "known": [
            "trial_2k",
            "type_i_error/heterogeneity__sharp_null",
            "power/heterogeneity__slope_0.10",
            "thin_projection_calibration/rows_binary__V__corrected",
        ],
        "arms3": ["multi_4k"],
        "weighted": ["weighted_sl_2k"],
        "clustered": ["clustered_4k"],
        "missing": ["obs_missing_4k", "missing_dr_4k"],
    }
    variants: dict[str, dict[str, Any]] = {
        "": {},
        "known": {"qualifiers": ("known_mechanism",), "kinds": _WALD | {"wald_t"}},
        "arms3": {"treatment": ("arms3",)},
        "weighted": {"weighting": "fixed"},
        "clustered": {"dependence": "clustered"},
        "missing": {"missing": ("outcome",)},
    }
    variant_limits = {
        "": [],
        "known": [
            "The trial groups declare P(A = 1) = 0.5 through treatment_probabilities=.",
            "A coefficient that fewer than 40 rows decide reads a Student t. The study "
            "projection-thin-cells measures one on a feature that is 1 on 30 of 2,000 rows, with "
            "P(A = 1) = 0.4, where a median of 26 rows decide it. Its interval covered 0.951, and "
            "0.961 where 24 or more rows decide it, over the fits that return an interval. Those "
            "counts ran from 24 to about 28, so counts of 30 to 40 rest on the theory. Below 24 it "
            "covered 0.79 and reads experimental. A contrast or a curve point that reads this t "
            "rests on the same cell, and curve points were measured on a continuous outcome only. "
            "The other rows of T49 and T50 have no such measurement, so there an "
            "estimate that reads this t reads experimental.",
        ],
        "arms3": ["The study measures three arms and the contrast of arm 2 with arm 0."],
        "weighted": [
            "The study measures one weight, 0.25 + 1.75 expit(6 W3), which moves the intercept "
            "by about half an SD, with the ensemble learner and five outer folds."
        ],
        "clustered": [
            "The study measures 800 equal clusters of 5 rows with W1 and the treatment at "
            "cluster level; the row-level SE reads ratios of 0.78 against it."
        ],
        "missing": [
            "The study measures outcomes missing at random with an observation probability in "
            "[0.60, 0.93]."
        ],
    }
    rows = []
    for family, row_id, scale_cells in (
        ("P13", "T49", None),
        ("P14", "T50", {"": ["crr_1k", "crr_4k"], "missing": ["obs_missing_crr_4k"]}),
    ):
        for suffix, settings in variants.items():
            measured = cells[suffix] if scale_cells is None else scale_cells.get(suffix)
            if not measured:
                continue
            rows.append(
                point_row(
                    row_id if not suffix else f"{row_id}.{suffix}",
                    [
                        "conditional-projection",
                        *(["projection-thin-cells"] if suffix == "known" else []),
                    ],
                    families=(family,),
                    splitting=("stacked",),
                    options={"outcome_by_arm": True},
                    cells=measured,
                    # Roadmap: P1.
                    limits=[*common, *variant_limits[suffix]],
                    **settings,
                )
            )
    return tuple(rows)


def _projection_composition_rows() -> tuple[SupportRow, ...]:
    """The composition rows of ``projection-compositions`` (P1 part (a)): ``T49`` and ``T50``.

    Each row is the key of one calibration group of the study: the in-sample fit with its Wald
    and full-refit bootstrap intervals, a missing treatment fitted in sample through the
    composite indicator (with and without missing outcomes), baseline strata, and
    ``repeats=3``.  The rows were added because every declared verdict passed, with no failed
    fit: every ``interval_calibration`` positive and both SE controls, every ``bias`` positive
    and control, and the heterogeneity test's ``type_i_error`` and ``power`` cells under
    ``repeats=3``.  The cross-fitted bootstrap (``boot_stacked_2k``) published its readings
    without a verdict, so the stacked rows license the Wald interval only and a cross-fitted
    bootstrap reads experimental.  The numbers are the committed results
    (``tests/canonical/projection_compositions``).
    """
    common = [
        "The study measures the pointwise intervals of the coefficients of the projection on "
        "Linear(['W1', 'W3']), or Linear(['W1']) on the missing-treatment and strata laws, "
        "with continuous modifiers on [-1, 1], binary outcomes, default targeting and one "
        "outcome regression per arm (outcome_by_arm=True). The basis, the modifiers, the law "
        "and n are not in the key, so another basis, law or n reads supported and rests on "
        "the theory alone.",
        "The interval covers the coefficients of the least-squares projection of the CATE on "
        "the basis over the sample's modifier distribution, not the CATE where it lies outside "
        "the span of the basis.",
        "Every calibration group fits learners consistent for its law. The in-sample composite "
        "and the in-sample log ratio read SE ratios up to 2.4% below 1 at n = 2,000 and 4,000 "
        "(lowest 0.9765, upper end 0.9895, on the composite intercept with missing outcomes); "
        "a diagnosis on fresh draws found the shortfall closes with n, to 0.993 at n = 16,000, "
        "and that the shipped composite ATE shares it. Smaller n reads a larger shortfall.",
        "The cross-fitted bootstrap reads experimental: on boot_stacked_2k it covers 0.927 to "
        "0.952 with SE ratios of 0.965 to 1.014, published without a verdict. The plug-in "
        "learner (method='ep') refuses a missing treatment and strata=. No comparator: no "
        "maintained package fits a projection TMLE of the CATE with these compositions.",
    ]
    boot: frozenset[Kind] = frozenset({"point", "wald", "bootstrap"})
    variants: dict[str, dict[str, Any]] = {
        "in_sample": {"splitting": ("in_sample",), "kinds": boot},
        "in_sample.missing_treatment": {"splitting": ("in_sample",), "missing": ("treatment",)},
        "in_sample.missing_both": {
            "splitting": ("in_sample",),
            "missing": ("outcome", "treatment"),
        },
        "strata": {"splitting": ("stacked",), "qualifiers": ("strata",)},
        "repeats": {"splitting": ("stacked", "repeated")},
    }
    variant_limits = {
        "in_sample": [
            "The study measures the in-sample Wald interval and the full-refit percentile "
            "bootstrap with 200 replicates; a bootstrap interval shrunk by 0.70 about its median "
            "reads SE ratios near 0.70 (cell insample_2k, shrunken_se_control)."
        ],
        "in_sample.missing_treatment": [
            "The study measures a treatment recorded at random given the treatment and "
            "covariates, P = expit(1 + 2 W3 - 0.5 A), fitted in sample through the composite "
            "indicator. With cross-fitting a missing treatment refuses. A wrong outcome "
            "regression was measured for bias only."
        ],
        "in_sample.missing_both": [
            "The study measures a missing treatment and a missing outcome together, in sample, "
            "through the composite indicator."
        ],
        "strata": [
            "The study measures one binary stratum with probability 0.4, with the stratum "
            "coefficients reported beside the marginal ones."
        ],
        "repeats": [
            "The study measures repeats=3 with the median rule at GLM nuisances, where the split "
            "displacement is under 1% of the SE, and an SE divided by sqrt(3) reads ratios near "
            "0.58 (cell rep3_obs_4k, independent_splits_control). The heterogeneity test under "
            "repeats=3 was measured on a known-mechanism law (cells rep3_null_2k, rep3_power_4k)."
        ],
    }
    cells = {
        "P13": {
            "in_sample": ["insample_2k"],
            "in_sample.missing_treatment": ["mtreat_4k"],
            "in_sample.missing_both": ["mtreat_both_4k"],
            "strata": ["strata_4k"],
            "repeats": ["rep3_obs_4k"],
        },
        "P14": {
            "in_sample": ["insample_crr_2k"],
            "in_sample.missing_treatment": ["mtreat_crr_4k"],
            "strata": ["strata_crr_4k"],
            "repeats": ["rep3_crr_4k"],
        },
    }
    rows = []
    for family, row_id in (("P13", "T49"), ("P14", "T50")):
        for suffix, settings in variants.items():
            measured = cells[family].get(suffix)
            if not measured:
                continue
            rows.append(
                point_row(
                    f"{row_id}.{suffix}",
                    ["projection-compositions"],
                    families=(family,),
                    options={"outcome_by_arm": True},
                    cells=measured,
                    # Roadmap: P1.
                    limits=[*common, *variant_limits[suffix]],
                    **settings,
                )
            )
    return tuple(rows)


def _projection_evidence_rows() -> tuple[SupportRow, ...]:
    """The rows of ``projection-evidence`` (P1 PR 2): the CDE and pooled ``T49`` and ``T50`` keys.

    ``T49.intermediate`` and ``T50.intermediate`` are the key of the controlled-direct-effect
    projection, ``ControlledDirectEffect(intermediate=z, contrast=ConditionalContrast(...))``,
    fitted stacked and cross-fitted with one outcome regression per arm and complete outcomes:
    the intermediate sits on the missing-data axis.  ``T49.pooled`` and ``T50.pooled`` are the
    stacked projection with one pooled outcome regression (``outcome_by_arm=False``, the
    default).  The rows were added because every declared verdict passed, with no failed fit:
    every ``interval_calibration`` positive and the shrunken-SE control, the CDE ``bias``
    positives under a declared wrong outcome regression and their five controls, and both
    primary tests.  The rows license the Wald interval only: the bands of ``cde_4k`` and
    ``pooled_4k`` were published under the diagnostic role.  The numbers are the committed
    results (``tests/canonical/projection_evidence``).
    """
    cde_limits = [
        "The study measures the pointwise Wald intervals of the coefficients of the projection "
        "of the controlled direct effect E[Y(t, z) - Y(r, z) | V] on Linear(['W1']), at z = 0 "
        "and z = 1 of a binary intermediate, with a continuous modifier on [-1, 1], binary "
        "outcomes, default targeting, stacked cross-fitting with five folds and one outcome "
        "regression per arm. The basis, the modifiers, the law and n are not in the key, so "
        "another basis, law or n reads supported and rests on the theory alone.",
        "The interval covers the coefficients of the least-squares projection of the "
        "controlled direct effect with Z held at z on the basis over the sample's modifier "
        "distribution, not the effect where it lies outside the span of the basis.",
        "The calibration groups fit a spline GLM per arm with the raw intermediate and "
        "logistic treatment and intermediate models. A declared wrong outcome regression with "
        "the true mechanisms was measured for bias only (cells cde_dr_4k_*); a misspecified "
        "intermediate or treatment model is not measured.",
        "Every other composition with an intermediate reads experimental: in sample, a pooled "
        "outcome regression, weights, clusters, repeats, the bootstrap, a declared treatment "
        "law, randomized=True and fold-wise targeting (targeting_scheme='fold'), each exact on "
        "a discrete law. The plug-in learner, strata=, the held-out curve checks, the score "
        "assessment and the targeting curve refuse, and so do missing outcomes with "
        "cross-fitting and missing treatment values (F33). The simultaneous band reads "
        "experimental. No comparator: no maintained package fits a projection TMLE of a "
        "controlled direct effect.",
    ]
    pooled_limits = [
        "The study measures the pointwise Wald intervals of the coefficients of the projection "
        "on Linear(['W1', 'W3']) with one pooled outcome regression, a spline GLM in W with A "
        "and A x spline(W), with continuous modifiers on [-1, 1], binary outcomes, default "
        "targeting and stacked cross-fitting. The basis, the modifiers, the law, the pooled "
        "learner and n are not in the key, so another basis, law, learner or n reads supported "
        "and rests on the theory alone.",
        "The interval covers the coefficients of the least-squares projection of the CATE on "
        "the basis over the sample's modifier distribution, not the CATE where it lies outside "
        "the span of the basis.",
        "The pooled regression with weights, clusters, missing outcomes, three arms, strata=, "
        "repeats, in sample or with the bootstrap matches no row and reads experimental, and "
        "so does its simultaneous band. No comparator: no maintained package fits a projection "
        "TMLE of the CATE on a declared basis.",
    ]
    rows = []
    for family, row_id, scale in (("P13", "T49", ""), ("P14", "T50", "_crr")):
        rows.append(
            point_row(
                f"{row_id}.intermediate",
                ["projection-evidence"],
                families=(family,),
                missing=("intermediate",),
                splitting=("stacked",),
                options={"outcome_by_arm": True},
                cells=[f"cde{scale}_4k", *(["cde_dr_4k"] if not scale else [])],
                # Roadmap: P1.
                limits=cde_limits,
            )
        )
        rows.append(
            point_row(
                f"{row_id}.pooled",
                ["projection-evidence"],
                families=(family,),
                splitting=("stacked",),
                cells=[f"pooled{scale}_4k"],
                # Roadmap: P1.
                limits=pooled_limits,
            )
        )
    return tuple(rows)


def _projection_method_rows() -> tuple[SupportRow, ...]:
    """The rows of ``projection-methods`` (P1 PR 3): the DR-TMLE and per-arm C-TMLE ``T49`` keys.

    ``T49.drtmle.known`` is the in-sample DR-TMLE projection with ``guard=("Q", "g")`` and a
    declared mechanism, whose interval the fit reports; ``T49.drtmle`` is the same fit with an
    estimated mechanism, whose interval the fit withholds (``reduced_regression_plugin``), so it
    licenses the point only; ``T49.ctmle_oat`` is the in-sample per-arm outcome-adaptive C-TMLE
    projection, points only (``generated_design_plugin``).  The rows were added because every
    declared verdict of the second declared run passed, with no failed fit: both
    ``interval_calibration`` positives and the shrunken-SE control of ``dr_known_4k``, every
    ``bias`` positive and the wrong-outcome witness, the one-wrong cells of ``dr_glm_4k`` and
    the slow ladder, and the primary test.  The ``dr_glm_4k`` and ``dr_slow`` cells measure the
    withheld plug-in interval and the bias under a slow mechanism, so they license no row.  The
    numbers are the committed results (``tests/canonical/projection_methods``).
    """
    basis = (
        "The basis, the law and n are not in the key, so another basis, law or n reads "
        "supported and rests on the theory alone."
    )
    known_limits = [
        "The study measures the pointwise Wald intervals of the coefficients of the projection "
        "on Linear(['W1']) fitted by DRTMLE with guard=('Q', 'g'), the univariate reduction and "
        "cubic reduced regressions, in sample, on a binary treatment whose probabilities are "
        "declared (treatment_probabilities=), with complete binary outcomes and a wrong outcome "
        "regression (a logistic GLM on the treatment and W1 that omits W2). The interval also "
        "needs the reduced regressions to be consistent; cubic polynomials in the scalar index "
        f"(the treatment probability or the outcome prediction) were used. {basis}",
        "With the mechanism declared, the conditioning term of Benkeser et al. (2017) vanishes, "
        "so the interval holds with a wrong outcome regression. With an estimated mechanism the "
        "fit withholds its interval (reduced_regression_plugin), and row T49.drtmle covers the "
        "point only. The study measured the withheld plug-in interval at a correct logistic "
        "mechanism (cell dr_glm_4k: SE ratio 1.13 on the intercept, valid on the slope) and a "
        "bias that grows with n under a mechanism error that breaks the level sets of the true "
        "mechanism (ladder dr_slow at 4,000, 16,000 and 64,000 rows).",
        "Every other DRTMLE composition of a projection reads experimental: another guard, "
        "cross-fitting, repeats, the bootstrap, weights, clusters and a pair of a multi-arm "
        "treatment. The log ratio, the bivariate reduction, strata=, missing outcomes or "
        "treatments, an intermediate, targeting='one_step' and evaluation= refuse. No "
        "comparator: R drtmle fits no projection.",
    ]
    estimated_limits = [
        "The study measures the bias of the point estimate of the projection on "
        "Linear(['W1']) fitted by DRTMLE with guard=('Q', 'g'), the univariate reduction and "
        "cubic reduced regressions, in sample, with correctly specified logistic outcome and "
        f"treatment models. {basis}",
        "The interval is withheld (reduced_regression_plugin), so the row covers the point "
        "only. Under a wrong outcome regression the point is consistent only when the "
        "mechanism is; under a slow mechanism the study measured a bias that grows with n "
        "(ladder dr_slow).",
        known_limits[2],
    ]
    ctmle_limits = [
        "The study measures the bias of the point estimate of the projection on "
        "Linear(['W1']) fitted by the per-arm outcome-adaptive C-TMLE (strategy='oat', "
        "oat_design='per_arm') in sample, with a correctly specified logistic outcome "
        f"regression and a logistic per-arm design. {basis}",
        "The interval is withheld (generated_design_plugin): condition (v) of Benkeser, Cai and "
        "van der Laan (2020) fails for an estimated outcome regression, and the projection's "
        "covariate reads phi(V), so the fluctuated regression is not a function of the outcome "
        "prediction alone. A correct treatment model alone does not make the point consistent.",
        "The log ratio and every other composition read experimental; strata=, missing "
        "outcomes and missing treatments refuse. No comparator: no maintained package fits a "
        "C-TMLE projection.",
    ]
    return (
        point_row(
            "T49.drtmle.known",
            ["projection-methods"],
            families=("P13",),
            engine=("drtmle",),
            qualifiers=("known_mechanism",),
            cells=["dr_known_4k"],
            # Roadmap: P1.
            limits=known_limits,
        ),
        point_row(
            "T49.drtmle",
            ["projection-methods"],
            families=("P13",),
            engine=("drtmle",),
            kinds=_POINT,
            cells=["dr_both_4k"],
            # Roadmap: P1.
            limits=estimated_limits,
        ),
        point_row(
            "T49.ctmle_oat",
            ["projection-methods"],
            families=("P13",),
            engine=_ctmle("oat", "per_arm"),
            kinds=_POINT,
            cells=["ctmle_points_4k"],
            # Roadmap: P1.
            limits=ctmle_limits,
        ),
    )


#: The band of a projection curve that ``projection-evidence`` measured: the shipped Rademacher
#: multipliers on the identity scale with the normal reference (P1 PR 2, plan 3.3).
PROJECTION_BAND_OPTION: Final[BandOption] = ("rademacher", "identity", "normal")

#: The multiplier draws each ``projection-evidence`` band cell measured.
PROJECTION_BAND_DRAWS: Final[int] = 1_000

#: The ``projection-evidence`` band cells that license :data:`PROJECTION_BAND_OPTION` on each
#: row, written by :func:`_band`.  Each gated band group fits the projection under the row's key
#: (``tests/studies/projection_evidence.py``, ``band_*`` groups), and every cell passed its joint
#: rule beside a gated pointwise control that failed it.
PROJECTION_BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    "T49": (_band("projection_evidence", "band_obs_4k"),),
    "T50": (_band("projection_evidence", "band_crr_4k"),),
    "T49.clustered": (_band("projection_evidence", "band_clustered_4k"),),
    "T49.repeats": (_band("projection_evidence", "band_rep3_4k"),),
}


def _with_projection_band(rows: Iterable[SupportRow]) -> tuple[SupportRow, ...]:
    """Give each row of :data:`PROJECTION_BAND_CELLS` the projection band and its evidence."""
    out = []
    for row in rows:
        cells = PROJECTION_BAND_CELLS.get(row.id)
        if cells:
            settings = [
                cell.rsplit("/", 1)[1].removesuffix("__simultaneous_band") for cell in cells
            ]
            row = replace(
                row,
                kinds=row.kinds | {"band"},
                evidence=tuple(dict.fromkeys((*row.evidence, "projection-evidence"))),
                cells=tuple(dict.fromkeys((*row.cells, *settings))),
                band_options=(PROJECTION_BAND_OPTION,),
                limits=(
                    *row.limits,
                    "The simultaneous band of effect_curve(grid=) was measured with Rademacher "
                    "multipliers, 1,000 draws, the identity scale and the normal reference, over "
                    "a nine-point grid of (W1, W3) (study projection-evidence, cell "
                    f"{settings[0]}__simultaneous_band); another multiplier, scale, reference or "
                    "fewer draws reads experimental.",
                ),
            )
        out.append(row)
    return tuple(out)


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


#: The share of draws whose residual reaches 0.01 SE on each one-step cell of
#: ``option-stopping-point`` (cells ``residual_witness``).
_POINT_WITNESS_SHARE = {
    ("binary", "scaled_var"): "0.854",
    ("binary", "sample_size"): "0.303",
    ("continuous", "scaled_var"): "0.999",
    ("continuous", "sample_size"): "0.751",
}

_RULE_LABELS = {"scaled_var": "sv", "sample_size": "ss"}


def _x76_stopping_point_rows() -> tuple[SupportRow, ...]:
    """A declared stopping rule on ordinary TMLE (``T52``, study ``option-stopping-point``).

    One row per rule, walk and outcome over the in-sample ``T01`` key, with the rule in the
    options and the default step bound and iterate, so a bound or ``iterate="best"`` under a
    rule matches no row.
    """
    rows = []
    for rule, label in _RULE_LABELS.items():
        for targeting, walk in (("iterative", "newton"), ("one_step", "one_step")):
            for outcome, axis in (("binary", BINARY), ("continuous", CONTINUOUS)):
                if targeting == "iterative":
                    walk_limit = _rule_newton_limit("1e-10" if outcome == "binary" else "0.0014")
                else:
                    share = _POINT_WITNESS_SHARE[(outcome, rule)]
                    walk_limit = (
                        f"On the one-step walk the rule binds: the residual reaches 0.01 SE "
                        f"on a share {share} of draws (cell "
                        f"residual_witness/{outcome}_{label}_one_step__witness)."
                    )
                rows.append(
                    point_row(
                        f"T52.{rule}.{walk}.{outcome}",
                        ["option-stopping-point"],
                        families=("P1",),
                        outcome=axis,
                        options={"stopping": rule, "targeting": targeting},
                        cells=[f"interval_calibration/{outcome}_{label}_{walk}__widened"],
                        limits=[
                            _RULE_INTERVAL_LIMIT,
                            walk_limit,
                            "Measured in sample at n = 2,000 on the canonical-tmle binary and "
                            "continuous laws, for the ATE and the arm means.",
                        ],
                    )
                )
    return tuple(rows)


#: The limit of every ``T53`` row (study ``option-outcome-by-arm``).
_BY_ARM_LIMIT = (
    "The study option-outcome-by-arm measures the interval of a fit with one main-terms "
    "regression per arm. No study cell would read differently if outcome_by_arm=True were "
    "ignored, because under the study's correct treatment mechanism the pooled fit is also "
    "unbiased (cells pooled_outcome). The evidence that each arm's regression reads only its "
    "own arm is the exact-law witness in tests/unit/test_option_outcome_by_arm_witness.py."
)


def _x76_by_arm_rows() -> tuple[SupportRow, ...]:
    """``outcome_by_arm=True`` on ordinary TMLE (``T53``, study ``option-outcome-by-arm``)."""
    rows = []
    for mode, family, outcome in (
        ("in_sample", "binary", BINARY),
        ("in_sample", "continuous", CONTINUOUS),
        ("stacked", "binary", BINARY),
        ("stacked", "bounded", BOUNDED),
    ):
        cells = [f"interval_calibration/{mode}_{family}__correctly_specified"]
        if mode == "in_sample" and family == "binary":
            cells.extend(["double_robustness/treatment_correct", "ey1", "ey0"])
            scope = (
                "In sample, the study checks ATE calibration and both arm means in the primary run."
            )
        elif mode == "in_sample":
            scope = (
                "In sample, the study checks ATE calibration only. No outcome bounds were declared."
            )
        else:
            scope = "With stacked predictions, the study checks ATE calibration only."
        row = point_row(
            f"T53.{mode}.{family}",
            ["option-outcome-by-arm"],
            families=("P1",),
            outcome=outcome,
            splitting=(mode,),
            options={"outcome_by_arm": True},
            cells=cells,
            limits=[scope, _BY_ARM_LIMIT],
            targets=_arm_measured(differences=((1, 0),)) if mode == "stacked" else None,
        )
        rows.append(row)
    return tuple(rows)


def _x76_patience_rows() -> tuple[SupportRow, ...]:
    """``patience=`` on the greedy C-TMLE path (``C12``, study ``option-patience``).

    The key of ``C01.greedy`` with ``patience`` declared. A pre-ordered path with ``patience``
    keeps its permanent condition (``_option_support.patience_conditions``) and matches no row.
    """
    return (
        point_row(
            "C12.greedy",
            ["option-patience"],
            families=("P1",),
            engine=_ctmle("greedy"),
            kinds=_POINT,
            options={"patience": True},
            cells=["patience_bias/lc1_greedy", "greedy_late_confounder/lc3_greedy"],
            # Roadmap: F18.
            limits=[
                "The selector plug-in interval is withheld.",
                "Measured at patience 1 on LC1 and patience 2 on LC3. The counter stopped the "
                "greedy path early on 85% of LC1 draws, with the point estimate unbiased (cells "
                "patience_witness and patience_bias), and on LC3 the patient estimate equals the "
                "whole path's on 98% of draws (cell greedy_late_confounder).",
                GREEDY_LATE_CONFOUNDER_LIMIT,
            ],
        ),
    )


#: The limit of both ``T54`` rows (study ``option-treatment-adjustment``).
_ADJUSTMENT_LIMIT = (
    "The interval holds under the declared restriction that treatment depends on the "
    "adjustment covariates only through the subset. A regression of the treatment on the "
    "left-out covariates can check it, for the dependence that regression represents. When "
    "treatment also depends on a left-out covariate, the estimate keeps the term the "
    "restriction hides: with an outcome regression that converges slower than root-n its "
    "standardized bias grows with n, to 1.88 SD at n = 16,000 (study "
    "option-treatment-adjustment, cell instrument_slow_outcome), and with a correct "
    "parametric outcome regression the interval under-covers (cell instrument_parametric: "
    "SE ratio 0.91, coverage 0.925). Measured on a binary outcome with logistic regressions."
)


def _x76_adjustment_rows() -> tuple[SupportRow, ...]:
    """``treatment_adjustment=`` on ordinary TMLE (``T54``, ``option-treatment-adjustment``)."""
    slug = ["option-treatment-adjustment"]
    declared = {"treatment_adjustment": True}
    families = ("P1",)
    return (
        point_row(
            "T54.in_sample",
            slug,
            families=families,
            options=declared,
            cells=[
                "interval_calibration/in_sample__correctly_specified",
                "double_robustness/treatment_correct",
                "ey1",
                "ey0",
            ],
            limits=[
                "In sample, the study checks ATE calibration. The primary run reports "
                "coverage for both arm means.",
                _ADJUSTMENT_LIMIT,
            ],
        ),
        point_row(
            "T54.stacked",
            slug,
            families=families,
            splitting=("stacked",),
            options=declared,
            cells=["interval_calibration/stacked__correctly_specified"],
            limits=[
                "With stacked predictions, the study checks ATE calibration only.",
                _ADJUSTMENT_LIMIT,
            ],
            targets=_arm_measured(differences=((1, 0),)),
        ),
    )


def _known_sample_weights_point_rows() -> tuple[SupportRow, ...]:
    """A declared mechanism read in the weighted sample on point TMLE (Fix-16): ``T56``.

    ``mechanism_law="sample"`` estimates the tilted mechanism from the declaration and a
    weighted classification, so the fit keys with the ``tilted_mechanism`` qualifier and no
    ``known_mechanism``: the row covers that route only, never an ordinary weighted fit.
    The row was added because every declared verdict of
    ``known-mechanism-sample-weights`` passed: 3 of 3 primary tests and the 26 gated property
    cells, with no failed fit (``tests/canonical/known_sample_weights``).
    """
    return (
        point_row(
            "T56",
            ["known-mechanism-sample-weights"],
            families=("P1",),
            weighting="fixed",
            splitting=("stacked",),
            qualifiers=["tilted_mechanism"],
            cells=[
                "interval_calibration/sw_n1000__correctly_specified",
                "interval_calibration/sw_n4000__correctly_specified",
                "interval_calibration/sw_n16000__correctly_specified",
                "sample_misspecified/sw_n4000",
                "tilt_misspecified/sw_n4000",
            ],
            limits=[
                "One binary law with a declared randomization by W2 and a weight that reads the "
                "arm and W1, five-fold cross-fitting, a correct logistic outcome regression and "
                "a correct main-terms tilt classifier. The calibration cells read SE ratio 0.993 "
                "to 1.000 and coverage 0.946 to 0.951 over 4,000 draws at n = 1,000, 4,000 and "
                "16,000. With the outcome regression or the tilt classifier wrong the estimate "
                "stays unbiased, but the interval needs both right (SE ratio 1.026 and 0.931). "
                "A flexible learner, a weight that reads the outcome, more than two arms, "
                "missing data and clusters rest on the exact-law tests alone. No comparator.",
            ],
        ),
    )


#: The (L) and (R) cells of ``replicate-weight-tmle`` (X2 S1) by splitting and type, as the
#: property family ``replicate_variance`` names them. The bootstrap at 15 strata (A15, B15)
#: passed too, but its design df is below :data:`REPLICATE_DF_FLOOR`, so the fit reads
#: ``replicate_below_floor`` and no row covers it.
_REPLICATE_CELLS: Final[Mapping[tuple[str, str, str], tuple[str, ...]]] = {
    ("linearized", "in_sample", "BRR"): ("A15", "A31", "A63"),
    ("linearized", "in_sample", "Fay"): ("A15", "A31", "A63"),
    ("linearized", "in_sample", "JKn"): ("A15", "A31", "A63"),
    ("linearized", "in_sample", "bootstrap"): ("A31", "A63"),
    ("linearized", "stacked", "BRR"): ("B15", "B31", "B63"),
    ("linearized", "stacked", "Fay"): ("B15", "B31", "B63"),
    ("linearized", "stacked", "JKn"): ("B15", "B31", "B63", "S3"),
    ("linearized", "stacked", "bootstrap"): ("B31", "B63", "S3", "U"),
    ("linearized", "stacked", "JK1"): ("U",),
    ("refit", "in_sample", "BRR"): ("A15", "A31", "A63", "A31m"),
    ("refit", "in_sample", "Fay"): ("A15", "A31", "A63", "A31m"),
    ("refit", "in_sample", "JKn"): ("A15", "A31", "A63", "A31m"),
}

#: The limit of every ``T59`` row.
_REPLICATE_LIMIT = (
    "One two-stage survey law (a continuous outcome, a binary treatment, PSUs of 20 rows, "
    "two PSUs per stratum at 15, 31 and 63 strata, three per stratum at 10, and one "
    "unstratified layout of 31 PSUs), the arm means and the ATE, with the outcome regression "
    "fitted per arm. Every gated cell passed: the SE ratio's 99% interval lies inside "
    "[0.93, 1.07] and the all-draw coverage's lower end above 0.90 at t on the design df, "
    "over 5,600 to 12,000 draws a cell. The in-sample cells used correctly specified GLMs, "
    "and the refit cells also an outcome regression that omits a confounder (A31m). Design "
    "df below REPLICATE_DF_FLOOR (15), including the bootstrap at 15 strata, reads "
    "replicate_below_floor and stays experimental. Binary outcomes, missing data, other "
    "estimands and a cross-fitted refit rest on the exact-law tests alone. Every row has fixed "
    "weights; a fit with weights_estimated=True reads experimental. No comparator: the R "
    "survey 4.5 comparison of the variance arithmetic is pending."
)

#: The extra limit of the in-sample ``T59`` JKn rows: their cells have two PSUs per stratum.
_REPLICATE_JKN_IN_SAMPLE_LIMIT = (
    "In sample, JKn was measured only at two PSUs per stratum (A15, A31, A63, A31m), where it "
    "rescales the half-sample arithmetic; JKn with three or more PSUs per stratum was measured "
    "cross-fitted only (S3)."
)

# No ``T59`` row covers estimated weights (``weights_estimated=True``), which read
# experimental through the nearest row's differing ``weighting`` axis. The study measured one
# estimated weighting, post-stratification with every BRR replicate recalibrated (cell P), and
# its control without recalibration read a paired SE ratio of 1.61. The support key records
# only the flag, not which weighting made the weights or whether each replicate repeated it.
# Rao (1994), Section 3, recomputes post-stratification and GREG calibration weights in every
# replicate, and Judkins (1990), p. 224, asks that every stage of weighting be repeated in each
# replicate. Neither gives a result for raking or for nonresponse-model weights, so a row keyed
# on the flag would claim more than the sources and the study support.


def _replicate_point_rows() -> tuple[SupportRow, ...]:
    """Replicate-weight variances of point TMLE (X2 S1): ``T59``.

    The rows key the configuration only: the splitting (``in_sample`` or ``stacked``), the
    route (``replicate_variance``), the replicate type and the weighting. No row names a
    learner class (X129). An in-sample (L) fit whose nuisances are not Donsker, and an (R) fit
    whose nuisances are not all parametric, meet the package's own conditions and read
    experimental there. The rows were added because every declared verdict of
    ``replicate-weight-tmle`` passed: 3 of 3 primary tests and the 56 property rows of family
    ``replicate_variance``, with no failed fit (``tests/canonical/replicate_weight_tmle``).
    """
    rows: list[SupportRow] = []
    for (route, splitting, kind), cells in _REPLICATE_CELLS.items():
        rows.append(
            point_row(
                f"T59.{route}_{splitting}_{kind.lower()}",
                ["replicate-weight-tmle"],
                families=("P1",),
                outcome=CONTINUOUS if splitting == "in_sample" else BOUNDED,
                weighting="fixed",
                splitting=(splitting,),
                dependence="replicate",
                options={
                    "outcome_by_arm": True,
                    "replicate_type": kind,
                    "replicate_variance": route,
                },
                kinds=_WALD_T,
                cells=[f"replicate_variance/{cell}__{route}_{kind.lower()}" for cell in cells],
                limits=[_REPLICATE_LIMIT]
                + (
                    [_REPLICATE_JKN_IN_SAMPLE_LIMIT]
                    if (splitting, kind) == ("in_sample", "JKn")
                    else []
                ),
            )
        )
    return tuple(rows)


#: The limit of every ``T55`` row (study ``known-score-att``).
_KNOWN_SCORE_LIMIT = (
    "Measured with the treatment mechanism declared by column and equal to the law's. A "
    "declared mechanism that is wrong biases the estimate whatever the outcome regression "
    "(study known-score-att, cell s_att__declared_constant: bias -0.66, about 11 SD). "
    "Interval calibration and the efficiency gain over the arm-mean form were measured on a "
    "two-arm continuous outcome with a correct outcome regression; the binary and three-arm "
    "cells measured bias and coverage with a misspecified outcome regression only, where the "
    "gain is about 1% of the variance."
)


def _x35_known_score_rows() -> tuple[SupportRow, ...]:
    """``conditional_form="known_score"`` on TMLE (``T55``, ``known-score-att``)."""
    slug = ["known-score-att"]
    declared = {"conditional_form": "known_score"}
    common: dict[str, Any] = {
        "families": ("P3",),
        "qualifiers": ["known_mechanism"],
        "options": declared,
        "limits": [_KNOWN_SCORE_LIMIT],
    }
    return (
        point_row(
            "T55.in_sample",
            slug,
            outcome=CONTINUOUS,
            cells=[
                "interval_calibration/att_known_score_in_sample__correctly_specified",
                "interval_calibration/atc_known_score_in_sample__correctly_specified",
                "efficiency_gain/att__known_score",
                "efficiency_gain/atc__known_score",
                "known_score_accuracy/s_att__q_wrong",
                "known_score_accuracy/s_atc__q_wrong",
                "root_n_and_efficiency/n_500",
                "root_n_and_efficiency/n_2000",
                "root_n_and_efficiency/n_8000",
            ],
            **common,
        ),
        point_row(
            "T55.stacked",
            slug,
            outcome=BOUNDED,
            splitting=("stacked",),
            cells=[
                "interval_calibration/att_known_score_stacked__correctly_specified",
                "interval_calibration/atc_known_score_stacked__correctly_specified",
            ],
            **common,
        ),
        point_row(
            "T55.binary",
            slug,
            cells=["known_score_accuracy/b2_att__q_wrong", "known_score_accuracy/b2_atc__q_wrong"],
            **common,
        ),
        point_row(
            "T55.arms3",
            slug,
            treatment=("arms3",),
            cells=[
                "known_score_accuracy/b3_att_1__q_wrong",
                "known_score_accuracy/b3_att_2__q_wrong",
                "known_score_accuracy/b3_atc_1__q_wrong",
                "known_score_accuracy/b3_atc_2__q_wrong",
            ],
            **common,
        ),
    )


#: What each ``T-two-phase-tmle`` row states beyond its key: the family's law (study
#: ``two-phase-tmle``, X7 S1).
_TWO_PHASE_FAMILY_LIMITS: Final[Mapping[str, str]] = {
    "shift": (
        "Measured at a cohort of n = 4,000 on one law (Hejazi et al. 2021's covariates, normal "
        "dose and logistic outcome; cases oversampled, phase-two share 0.30, smallest sampling "
        "probability about 0.04) for the mean under an additive shift of +0.5, with a logistic "
        "outcome model correct for the law, the known dose density on 320 bins, and a "
        "phase-one regression that is a degree-2 least-squares pipeline "
        "(make_pipeline(PolynomialFeatures(2), LinearRegression())). A learned dose density is "
        "not covered."
    ),
    "case_cohort": (
        "Measured at a cohort of n = 4,000 on one case-cohort law (prevalence 0.15, every case "
        "sampled, controls sampled at a mean rate of 0.25 on a phase-one covariate, a "
        "confounder recorded on phase two only) for the ATE, with logistic outcome and "
        "treatment models correct for the law, and a phase-one regression that is a degree-2 "
        "least-squares pipeline (make_pipeline(PolynomialFeatures(2), LinearRegression()))."
    ),
}
#: What each ``T-two-phase-tmle`` row states of its sampling route.
_TWO_PHASE_ROUTE_LIMITS: Final[Mapping[str, str]] = {
    "declared": "The sampling probability is declared (sampling_probability=).",
    "fitted": (
        "The sampling probability is fitted. The study measured two sampling learners on the "
        "phase-one variables and the outcome: an unpenalized LogisticRegression, correct for "
        "the design, and a regularized HistGradientBoostingClassifier (max_depth 2, learning "
        "rate 0.05, 200 iterations, l2 1.0). The booster arm exercises the estimator with an "
        "adaptive learner and certifies no learner class or settings. The interval assumes a "
        "sampling fit that meets the rate condition, which the analyst checks for the learner "
        "chosen."
    ),
}
#: The augmented arms of ``two-phase-tmle`` that measured each sampling route.
_TWO_PHASE_ROUTE_ARMS: Final[Mapping[str, tuple[str, ...]]] = {
    "declared": ("declared",),
    "fitted": ("parametric", "booster"),
}


def _two_phase_rows() -> tuple[SupportRow, ...]:
    """The augmented two-phase TMLE (``T-two-phase-tmle``, study ``two-phase-tmle``, X7 S1).

    One row per family and sampling route, keyed on the two-phase weighting, a binary outcome,
    in-sample fitting and ``sampling`` (``"declared"`` or ``"fitted"``); on the shift family the
    density route with the known density, on the case-cohort family a binary treatment. No row
    names a learner class (X129). ``tests/unit/test_two_phase_tmle_design.py`` checks these rows
    against the study's declared ``support_rows``.
    """
    keys: dict[str, dict[str, Any]] = {
        "shift": {
            "families": ("P7",),
            "treatment": ("continuous",),
            "options": {"ratio": "density", "density_learner_family": "known"},
        },
        "case_cohort": {"families": ("P1",), "treatment": ("binary",)},
    }
    rows = []
    for family in ("shift", "case_cohort"):
        for route, arms in _TWO_PHASE_ROUTE_ARMS.items():
            key = keys[family]
            rows.append(
                point_row(
                    f"T-two-phase-tmle.{family.replace('_', '-')}.{route}",
                    ["two-phase-tmle"],
                    outcome=BINARY,
                    weighting="two_phase",
                    cells=[f"augmented_{arm}_{family}" for arm in arms],
                    limits=[_TWO_PHASE_FAMILY_LIMITS[family], _TWO_PHASE_ROUTE_LIMITS[route]],
                    **{**key, "options": {**key.get("options", {}), "sampling": route}},
                )
            )
    return tuple(rows)


#: The limit of both ``T-case-control`` rows (study ``case-control-known-prevalence``, X7 S2).
_CASE_CONTROL_LIMITS: Final[str] = (
    "Measured on one logistic population (prevalence 0.10, a binary treatment, two "
    "covariates, a three-level band of one of them as the matching variable) at 2,000 cases, "
    "for the arm means, the ATE and the risk ratio, with logistic outcome and treatment "
    "models on the covariates and the band's indicators, and a prevalence declared exactly "
    "(prevalence_se = 0). Design I at one and three controls per case, design II at two "
    "controls matched per case. An estimated prevalence (prevalence_se > 0) is not measured "
    "here."
)


def _case_control_rows() -> tuple[SupportRow, ...]:
    """The case-control TMLE at a known prevalence (``T-case-control``, X7 S2).

    Design I (independent rows) and design II (matched sets, clustered), each keyed on the
    case-control weighting with a binary outcome and treatment and on a prevalence declared
    exactly (``prevalence="declared"``): a fit with ``prevalence_se`` above 0 reads experimental.
    ``tests/unit/test_case_control_known_prevalence_design.py`` checks these rows against the
    study's declared ``support_rows``.
    """
    targets = ("ey1", "ey0", "ate", "rr")

    def row(kind: str, dependence: str, designs: tuple[str, ...]) -> SupportRow:
        base = point_row(
            f"T-case-control.design-{kind.lower()}",
            ["case-control-known-prevalence"],
            families=("P1", "P2"),
            outcome=BINARY,
            treatment=("binary",),
            weighting="case_control",
            dependence=dependence,
            options={"prevalence": "declared"},
            cells=[f"case_control_{design}_{t}" for design in designs for t in targets],
            limits=[_CASE_CONTROL_LIMITS],
        )
        return replace(base, wald_estimands=frozenset(targets))

    return (
        row("I", "iid", ("design_i_j1", "design_i_j3")),
        row("II", "clustered", ("design_ii_j2",)),
    )


# --------------------------------------------------------------------------- R1: riesz_tmle

#: The options of a ``riesz_tmle`` key with the direct representer on the default dictionary and
#: tuning under the default covariate submodel (R1 plan 6.4).
_DIRECT_RIESZ: Final[Mapping[str, Any]] = {
    "representer": "direct",
    "submodel": "covariate",
    "dictionary": "sieve",
    "tuning": "theorem",
}


def _riesz_direct_rows() -> tuple[SupportRow, ...]:
    """The direct representer's supported point rows (R1 plan 6.4): ``RZ01`` to ``RZ03``.

    Each covers an unweighted, unclustered, cross-fitted fit with one fold draw, the default
    covariate submodel, and the direct representer on the default dictionary and tuning. The
    condition text opens with the X129 label text: supported means the estimator and this
    configuration passed a registered study, the interval assumes nuisance fits that meet the
    rate and product condition, and no learner is certified. An analytic fit takes its shipped
    twin's row instead (:func:`cleverly._support.classify`). The regimen rows are
    :func:`_riesz_regimen_rows`.
    """
    common: dict[str, Any] = {
        "engine": ("riesz_tmle",),
        "splitting": ("stacked",),
        "options": _DIRECT_RIESZ,
    }
    return (
        point_row(
            "RZ01",
            ["riesz-point", "riesz-direct", "riesz-weak-overlap"],
            families=("P1", "P2"),
            cells=[
                "riesz-point:union_bias/D-both_ate_n2000",
                "riesz-point:interval_calibration/D-both_ate_n2000__declared",
                "riesz-point:interval_calibration/D-both_rr_n2000__declared",
                "riesz-point:paired_separation/D-Qwrong_ate_n2000",
                "riesz-direct:interval_calibration/dl_point__D-sieve_ate_n4000__declared",
                "riesz-direct:interval_calibration/dl_na__D-sieve_ate_n4000__declared",
                "riesz-direct:root_n_and_efficiency/dl_point__D-sieve_ate_n1000",
                "riesz-direct:root_n_rate/dl_point__reported_se",
                "riesz-direct:representer_level/dl_na__D-sieve_arm1_n4000",
                "riesz-weak-overlap:coverage_floor/direct_moderate",
                "riesz-weak-overlap:diagnostic_response/direct_severe",
            ],
            limits=[DIRECT_SUPPORT_CONDITION],
            **common,
        ),
        point_row(
            "RZ02",
            ["riesz-direct"],
            families=("P1",),
            missing=("outcome",),
            cells=[
                "interval_calibration/dl_mar__D-sieve_ate_n4000__declared",
                "root_n_and_efficiency/dl_mar__D-sieve_ate_n1000",
                "root_n_and_efficiency/dl_mar__D-sieve_ate_n2000",
                "root_n_and_efficiency/dl_mar__D-sieve_ate_n4000",
                "root_n_rate/dl_mar__reported_se",
            ],
            limits=[DIRECT_SUPPORT_CONDITION],
            **common,
        ),
        point_row(
            "RZ03",
            ["riesz-direct"],
            families=("P7",),
            outcome=BOUNDED,
            treatment=("continuous",),
            cells=[
                "interval_calibration/dl_mtp__D-sieve_smooth_n4000__declared",
                "ladder_bias/dl_mtp__D-sieve_smooth_n1000",
                "ladder_bias/dl_mtp__D-sieve_smooth_n2000",
                "ladder_bias/dl_mtp__D-sieve_smooth_n4000",
            ],
            limits=[DIRECT_SUPPORT_CONDITION, DIRECT_POLICY_CONDITION],
            engine=("riesz_tmle",),
            splitting=("stacked",),
            options={**_DIRECT_RIESZ, "policy_form": "single_covering_piece"},
        ),
    )


POINT_ROWS: Final[tuple[SupportRow, ...]] = _with_shortfalls(
    (
        *_t_rows(),
        *_d_rows(),
        *_c_rows(),
        *_categorical_point_rows(),
        *_adaptive_iptw_rows(),
        *_with_projection_band((*_projection_rows(), *_projection_composition_rows())),
        *_projection_evidence_rows(),
        *_projection_method_rows(),
        *_x76_stopping_point_rows(),
        *_x76_by_arm_rows(),
        *_x76_patience_rows(),
        *_x76_adjustment_rows(),
        *_known_sample_weights_point_rows(),
        *_x35_known_score_rows(),
        *_replicate_point_rows(),
        *_two_phase_rows(),
        *_case_control_rows(),
        *_riesz_direct_rows(),
    )
)


# --------------------------------------------------------------------------- longitudinal

_LONG_WALD: Final[frozenset[Kind]] = frozenset({"point", "wald"})
_LONG_BAND: Final[frozenset[Kind]] = frozenset({"point", "wald", "band"})
_LONG_T: Final[frozenset[Kind]] = frozenset({"point", "wald_t"})
_LONG_DERIVED: Final[frozenset[Kind]] = frozenset({"point", "wald", "derived"})
_LONG_BOOTSTRAP: Final[frozenset[Kind]] = frozenset(
    {"point", "wald", "band", "bootstrap", "derived"}
)
#: The bootstrap kinds of a row that no band cell measures (``BAND_CELLS``).
_LONG_BOOTSTRAP_UNBANDED: Final[frozenset[Kind]] = _LONG_BOOTSTRAP - {"band"}
#: The kinds of a row whose cells measured a restricted mean level and its difference.
_RESTRICTED_DIFFERENCE: Final[frozenset[Kind]] = frozenset({"restricted_mean_difference"})
_RESTRICTED: Final[frozenset[Kind]] = frozenset({"restricted_mean", "restricted_mean_difference"})


@dataclass(frozen=True)
class _RestrictedCalibration:
    """A measured restricted mean on a unit grid, with arms in study order."""

    evidence: str
    cell: str
    grid: tuple[int, ...]
    arms: tuple[int, ...]
    horizon: int = 5


_REFIT_EVIDENCE = "full-refit-bootstrap-and-derived-contrasts"
_FOUR_VISITS = (1, 2, 3, 4)

#: Indexed by fit row, interval and statistic. The four-decision study restricts one
#: visit beyond the last risk. The held-treatment study stops at the last visit.
RESTRICTED_CALIBRATIONS: Final[Mapping[tuple[str, str, str], _RestrictedCalibration]] = (
    MappingProxyType(
        {
            ("G14.survival", "wald", "difference"): _RestrictedCalibration(
                "point-treatment-survival", "rmst_5", (1, 2, 3, 4, 5), (1, 0)
            ),
            ("G11.nodes4", "wald", "level"): _RestrictedCalibration(
                _REFIT_EVIDENCE, "rmst_survival", _FOUR_VISITS, (1,)
            ),
            ("G11.nodes4", "wald", "difference"): _RestrictedCalibration(
                _REFIT_EVIDENCE, "rmst_contrast_survival", _FOUR_VISITS, (1, 0)
            ),
            ("G11.nodes4", "percentile", "level"): _RestrictedCalibration(
                _REFIT_EVIDENCE, "boot_rmst_survival", _FOUR_VISITS, (1,)
            ),
            ("G12.nodes4", "wald", "level"): _RestrictedCalibration(
                _REFIT_EVIDENCE, "rmst_crossfit", _FOUR_VISITS, (1,)
            ),
            ("G12.nodes4", "wald", "difference"): _RestrictedCalibration(
                _REFIT_EVIDENCE, "rmst_contrast_crossfit", _FOUR_VISITS, (1, 0)
            ),
        }
    )
)


_TWO: Final[tuple[str, ...]] = ("2", "2")
_OUTCOME_KINDS: Final[frozenset[str]] = frozenset(
    {"end_of_study", "survival", "competing", "repeated"}
)


#: The limit of ``G45.hazard_model``: on the study law its valid bounds seldom change the fit.
#: ``docs/technical-reference/method-evidence/survival-node-bounds.md`` reports the 10.1% share.
HAZARD_BOUNDS_RARELY_BIND: Final[str] = (
    "The bounds rarely bind (the estimate moved on 10% of draws), so the study reports the "
    "binding witness of this fit and does not gate it."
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


def _long_rows() -> tuple[SupportRow, ...]:
    """The longitudinal rows (``G``): ``LTMLE``, ``SDR`` and the sequential baselines."""
    xf = ("cross_fitted",)
    boot = _REFIT_EVIDENCE
    rows: list[SupportRow] = [
        long_row(
            "G01",
            ["canonical-ltmle", boot],
            kinds=_LONG_BOOTSTRAP,
            cells=["interval_calibration", "simultaneous_coverage", "boot_ey_end_of_study"],
        ),
        long_row(
            "G02",
            ["canonical-ltmle-crossfit", boot],
            splitting=xf,
            kinds=_LONG_DERIVED,
            cells=["interval_calibration"],
            # Roadmap: X20.
            limits=["The full-refit bootstrap reads an SE ratio of 1.17 to 1.33 here."],
        ),
        long_row(
            "G03",
            ["weighted-ltmle"],
            weighting="fixed",
            kinds=_LONG_WALD,
            cells=["interval_calibration"],
        ),
        long_row(
            "G04",
            ["weighted-ltmle-crossfit"],
            weighting="fixed",
            splitting=xf,
            kinds=_LONG_WALD,
            cells=["interval_calibration"],
        ),
        long_row(
            "G05.cross_fitted",
            ["clustered-cross-fitted-ltmle"],
            splitting=xf,
            dependence="clustered",
            kinds=_LONG_BAND,
            cells=["clustered_inference", "simultaneous_coverage"],
        ),
        long_row(
            "G05.in_sample",
            [boot],
            dependence="clustered",
            kinds=_POINT,
            cells=["boot_ey_clustered"],
            # Roadmap: X20.
            limits=["Only the full-refit bootstrap measures this configuration."],
        ),
        long_row(
            "G06",
            ["clustered-few-cluster-tmle"],
            missing=("complete",),
            treatment=("2",),
            dependence="t",
            kinds=_LONG_T,
            cells=["few_cluster_reference/ltmle_in_sample"],
        ),
        long_row(
            "G07",
            ["few-cluster-cross-fitted-ltmle"],
            splitting=xf,
            dependence="t",
            kinds=_LONG_T,
            cells=["few_cluster_reference/ltmle_crossfit"],
        ),
    ]
    # Static and known stochastic categorical regimens share one key, so they are one row.
    for suffix, splitting in (("in_sample", ("in_sample",)), ("cross_fitted", xf)):
        categorical = long_row(
            f"G08.{suffix}",
            ["canonical-categorical-ltmle" + ("-crossfit" if suffix == "cross_fitted" else "")],
            missing=("complete",),
            treatment=("3", "3"),
            splitting=splitting,
            cells=["interval_calibration"],
        )
        policy = long_row(
            f"G09.{suffix}",
            ["stochastic-categorical-ltmle"],
            regimens=("static", "stochastic"),
            missing=("complete",),
            treatment=("3", "3"),
            splitting=splitting,
            kinds=_LONG_BAND if suffix == "in_sample" else _LONG_WALD,
            cells=["interval_calibration"],
        )
        merged = merge_rows(categorical.id, categorical, policy)
        if suffix == "in_sample":
            # default_bands:categorical_ltmle refits canonical-categorical-ltmle's in-sample fit
            # with its default band (default_band_properties.SOURCES), so it measures this
            # configuration's band, and it is red: SHORTFALLS states the reading.
            merged = replace(merged, evidence=(*merged.evidence, "default-simultaneous-bands"))
        rows.append(merged)
    # X40: the two-node continuous fit on the density route also stands for the declared supports
    # and branches of ``mtp-boundaries``, which the key does not read, so they share this row. It
    # reads a declared atom (X75) and the density learner: both studies give the method the exact
    # dose density, so the learned density of ``mtp-pricing`` at two nodes is ``G40.tau2``.
    for suffix, treatment, splitting, studies in (
        (
            "continuous",
            ("continuous", "continuous"),
            ("in_sample",),
            ["longitudinal-mtp", "mtp-boundaries"],
        ),
        ("continuous_cross_fitted", ("continuous", "continuous"), xf, ["longitudinal-mtp"]),
        ("categorical", ("6", "6"), ("in_sample",), ["longitudinal-mtp"]),
        ("rr_tilt", _TWO, ("in_sample",), ["longitudinal-mtp"]),
    ):
        rows.append(
            long_row(
                f"G10.{suffix}",
                studies,
                regimens=("mtp",),
                missing=("complete",),
                treatment=treatment,
                splitting=splitting,
                # Only the in-sample continuous fit of longitudinal_mtp_properties._band_rows
                # measures the band (BAND_CELLS).
                kinds=_LONG_BAND if suffix == "continuous" else _LONG_WALD,
                cells=["interval_calibration"],
                # Each study's dose density is the exact law's (OracleDoseHazard, OracleHazard).
                density_learner_family="known" if suffix == "continuous" else None,
                density_learner="known" if suffix == "continuous_cross_fitted" else None,
                density_bins=320 if suffix == "continuous_cross_fitted" else None,
                # The study fits RiskRatioTilt(0.25) alone; delta in [0.25, 1] gives a policy
                # ratio no larger than it does, and delta > 1 is unmeasured (X157-F10).
                rr_delta=(0.25, 1.0) if suffix == "rr_tilt" else None,
            )
        )
    # A declared dose atom at any node is a key axis of its own (X75): only the B_atom law of
    # ``mtp-boundaries`` measures one, in sample, by its atom_ltmle scenario and p5 cell.
    rows.append(
        long_row(
            "G10.continuous_atoms",
            ["mtp-boundaries"],
            regimens=("mtp",),
            missing=("complete",),
            treatment=("continuous", "continuous"),
            dose_atoms=True,
            cells=["interval_calibration"],
            density_learner_family="known",
        )
    )
    rows += [
        long_row(
            "G11",
            ["canonical-ltmle-survival"],
            outcome_kind="survival",
            kinds=_LONG_BAND,
            cells=["interval_calibration", "simultaneous_coverage"],
        ),
        long_row(
            "G11.nodes4",
            [boot],
            outcome_kind="survival",
            treatment=("2",) * 4,
            kinds=_LONG_BOOTSTRAP_UNBANDED | _RESTRICTED,
            cells=[
                "boot_risk2_survival",
                "boot_risk4_survival",
                "boot_rmst_survival",
                "rmst_survival",
                "rmst_contrast_survival",
            ],
        ),
        long_row(
            "G12",
            ["canonical-ltmle-survival-crossfit"],
            outcome_kind="survival",
            splitting=xf,
            kinds=_LONG_WALD,
            cells=["interval_calibration"],
        ),
        long_row(
            "G12.nodes4",
            [boot],
            outcome_kind="survival",
            treatment=("2",) * 4,
            splitting=xf,
            kinds=_LONG_DERIVED | _RESTRICTED,
            cells=["rmst_crossfit", "rmst_contrast_crossfit"],
        ),
        long_row(
            "G13.in_sample",
            ["canonical-ltmle-competing"],
            outcome_kind="competing",
            kinds=_LONG_BAND,
            cells=["interval_calibration"],
        ),
        long_row(
            "G13.cross_fitted",
            ["canonical-ltmle-competing-crossfit"],
            outcome_kind="competing",
            splitting=xf,
            cells=["interval_calibration"],
        ),
    ]
    survival = "point-treatment-survival"
    rows += [
        long_row(
            "G14.survival",
            [survival],
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            # ``rmst_5`` is the RMST difference at visit 5, so the row licenses the restricted
            # mean difference and not a level.
            kinds=_LONG_BAND | _RESTRICTED_DIFFERENCE,
            cells=["survival_t5", "rmst_5"],
        ),
        long_row(
            "G14.competing",
            [survival],
            outcome_kind="competing",
            held=True,
            treatment=("2",) * 4,
            kinds=_LONG_WALD,
            cells=["competing_t4"],
        ),
        long_row(
            "G14.three_arm",
            [survival],
            outcome_kind="survival",
            held=True,
            treatment=("3",) * 3,
            kinds=_LONG_WALD,
            cells=["three_arm_t3"],
        ),
        long_row(
            "G14.continuous_time",
            [survival],
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 4,
            kinds=_LONG_WALD,
            cells=["continuous_t4"],
        ),
        long_row(
            "G14.end_of_study",
            [survival],
            held=True,
            kinds=_LONG_WALD,
            cells=["end_of_study"],
        ),
        long_row(
            "G15",
            [survival],
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            weighting="fixed",
            cells=["weighted_t5"],
            # Roadmap: X13.
            limits=["The fixed-weight cell reads a finite-sample shortfall."],
        ),
        long_row(
            "G16",
            [survival],
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            dependence="t",
            kinds=_LONG_T,
            cells=["clustered_t5"],
        ),
        long_row(
            "G17.survival",
            ["point-treatment-survival-crossfit"],
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            splitting=xf,
            kinds=_LONG_BAND,
            cells=["survival_t5"],
        ),
        long_row(
            "G17.three_arm",
            ["point-treatment-survival-crossfit"],
            outcome_kind="survival",
            held=True,
            treatment=("3",) * 3,
            splitting=xf,
            kinds=_LONG_WALD,
            cells=["three_arm_t3"],
            # Roadmap: X13.
            limits=["The three-arm cell reads a finite-sample shortfall."],
        ),
        long_row(
            "G18.stochastic",
            ["point-treatment-survival-policies"],
            outcome_kind="survival",
            regimens=("stochastic", "mtp"),
            held=True,
            treatment=("2",) * 5,
            cells=["policy_t5"],
        ),
        long_row(
            "G18.policy",
            ["point-treatment-survival-policies"],
            outcome_kind="survival",
            regimens=("mtp",),
            held=True,
            treatment=("6",) * 5,
            cells=["mtp_t5"],
        ),
    ]
    # Per-horizon and one-step hazard targeting of a held baseline treatment.
    hazard = "point-survival-hazard"
    curve = "point-survival-curve"
    curve_xf = "point-survival-curve-crossfit"
    held5 = ("2",) * 5
    held4 = ("2",) * 4
    rows += [
        long_row(
            "G30.survival",
            [hazard, curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            survival_model="hazard",
            kinds=_LONG_BAND,
            cells=["survival_t5"],
        ),
        long_row(
            "G30.competing",
            [hazard],
            outcome_kind="competing",
            held=True,
            treatment=held4,
            survival_model="hazard",
            kinds=_LONG_WALD,
            cells=["competing_t4"],
        ),
        long_row(
            "G31.survival",
            [curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_BAND,
            cells=["survival_t5"],
        ),
        long_row(
            "G31.competing",
            [curve],
            outcome_kind="competing",
            held=True,
            treatment=held4,
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_WALD,
            cells=["competing_t4"],
        ),
        long_row(
            "G31.three_arm",
            [curve],
            outcome_kind="survival",
            regimens=("static", "stochastic"),
            held=True,
            treatment=("3",) * 3,
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_WALD,
            cells=["rule_t3", "policy_t3"],
        ),
        long_row(
            "G31.weighted",
            [curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            weighting="fixed",
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_WALD,
            cells=["weighted_t5"],
        ),
        long_row(
            "G31.weighted_per_horizon",
            [curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            weighting="fixed",
            survival_model="hazard",
            kinds=_LONG_WALD,
            cells=["weighted_t5_per_horizon"],
        ),
        long_row(
            "G31.clustered",
            [curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            dependence="t",
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_T,
            cells=["clustered_t5"],
        ),
        long_row(
            "G31.clustered_per_horizon",
            [curve],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            dependence="t",
            survival_model="hazard",
            kinds=_LONG_T,
            cells=["clustered_t5_per_horizon"],
        ),
        long_row(
            "G31.isotonic",
            [curve, "isotonic-binding"],
            outcome_kind="survival",
            treatment=("2", "2"),
            isotonic=True,
            kinds=_LONG_WALD,
            cells=[
                "isotonic_t2",
                "interval_calibration/projected_t1__correctly_specified",
                "binding_witness/never_t1",
                "material_move/never_t1",
            ],
            limits=[ISOTONIC_BINDING_LIMIT],
        ),
        long_row(
            "G32.survival",
            [curve_xf],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            splitting=xf,
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_BAND,
            cells=["survival_t5"],
        ),
        long_row(
            "G32.survival_per_horizon",
            [curve_xf],
            outcome_kind="survival",
            held=True,
            treatment=held5,
            splitting=xf,
            survival_model="hazard",
            kinds=_LONG_WALD,
            cells=["survival_t5_per_horizon"],
        ),
        long_row(
            "G32.competing",
            [curve_xf],
            outcome_kind="competing",
            held=True,
            treatment=held4,
            splitting=xf,
            survival_model="hazard",
            targeting="one_step",
            kinds=_LONG_WALD,
            cells=["competing_t4"],
        ),
    ]
    rows += [
        long_row(
            "G19",
            ["longitudinal-msm"],
            msm=True,
            cells=["interval_calibration"],
        ),
        long_row(
            "G20",
            ["cross-fitted-longitudinal-msm"],
            msm=True,
            splitting=xf,
            kinds=_LONG_BAND,
            cells=["interval_calibration"],
        ),
        long_row(
            "G21",
            ["known-node-mechanisms"],
            qualifiers=(
                "known_treatment@1",
                "known_treatment@2",
                "known_censoring@1",
                "known_censoring@2",
            ),
            cells=["smart_q_correct"],
        ),
        # The band is the default simultaneous band of the in-sample calibration fits, which
        # estimate the mechanisms, over all fifteen reported parameters (cell all_reported).
        long_row(
            "G27",
            ["longitudinal-repeated-outcome"],
            outcome_kind="repeated",
            treatment=("2",) * 3,
            kinds=_LONG_BAND,
            cells=["interval_calibration", "all_reported"],
        ),
    ]
    # The repeated-outcome ``IPSI`` study (X32b): three odds tilts at three nodes.  The band is
    # the default simultaneous band of the in-sample fits over all fifteen reported parameters.
    # A booster fit and the small-sample cells are diagnostic there, so they license nothing.
    ipsi_study = ["longitudinal-repeated-ipsi"]
    ipsi_limits = [
        "The gated cells draw n = 8,000. At n = 2,000 the continuous arm reads an SE ratio down "
        "to 0.92, below the calibration band, and the study reports that cell without a verdict.",
        "The estimator is singly robust: a wrong treatment or censoring mechanism leaves a bias.",
    ]

    def ipsi_row(
        row_id: str,
        *,
        kinds: frozenset[Kind] = _LONG_WALD,
        splitting: tuple[str, ...] = ("in_sample",),
        outcome: tuple[str, ...] = BINARY,
        cells: Sequence[str] = ("interval_calibration",),
    ) -> SupportRow:
        return long_row(
            row_id,
            ipsi_study,
            outcome_kind="repeated",
            regimens=("tilt",),
            treatment=("2",) * 3,
            engine="ipsi",
            kinds=kinds,
            splitting=splitting,
            outcome=outcome,
            cells=cells,
            limits=ipsi_limits,
            tilt_ratio=2.0,
        )

    rows += [
        ipsi_row("G37.in_sample", kinds=_LONG_BAND, cells=["interval_calibration", "all_reported"]),
        ipsi_row("G37.cross_fitted", splitting=xf),
        ipsi_row("G37.bounded", outcome=BOUNDED),
    ]
    sdr = ["longitudinal-sdr"]
    rows += [
        # The band cell six_regimens is cross-fitted (longitudinal_sdr_properties._sdr), so
        # only G23.cross_fitted licenses the band (BAND_CELLS).
        long_row("G23.in_sample", sdr, engine="sdr", cells=["static"]),
        long_row(
            "G23.cross_fitted", sdr, engine="sdr", splitting=xf, kinds=_LONG_BAND, cells=["static"]
        ),
        long_row(
            "G24.survival.in_sample",
            sdr,
            outcome_kind="survival",
            engine="sdr",
            cells=["survival"],
        ),
        long_row(
            "G24.survival.cross_fitted",
            sdr,
            outcome_kind="survival",
            engine="sdr",
            splitting=xf,
            cells=["survival"],
        ),
        long_row(
            "G24.competing",
            sdr,
            outcome_kind="competing",
            engine="sdr",
            splitting=xf,
            cells=["competing"],
        ),
        long_row(
            "G24.mtp.in_sample",
            [*sdr, "mtp-boundaries"],
            regimens=("mtp",),
            engine="sdr",
            missing=("complete",),
            treatment=("continuous", "continuous"),
            cells=["mtp"],
            density_learner_family="known",
        ),
        # The atom_sdr scenario and p5_sdr cell of ``mtp-boundaries`` (X75: a declared atom is
        # a key axis).
        long_row(
            "G24.mtp.in_sample_atoms",
            ["mtp-boundaries"],
            regimens=("mtp",),
            engine="sdr",
            missing=("complete",),
            treatment=("continuous", "continuous"),
            dose_atoms=True,
            cells=["atom_sdr", "interval_calibration/p5_sdr"],
            density_learner_family="known",
        ),
        long_row(
            "G24.mtp.cross_fitted",
            sdr,
            regimens=("mtp",),
            engine="sdr",
            missing=("complete",),
            treatment=("continuous", "continuous"),
            splitting=xf,
            cells=["mtp"],
            # The study's exact dose density, on 320 bins out of fold.
            density_learner="known",
            density_bins=320,
        ),
        long_row(
            "G24.policy.in_sample",
            sdr,
            regimens=("static", "stochastic"),
            engine="sdr",
            missing=("complete",),
            treatment=("3", "3"),
            cells=["policy"],
        ),
        long_row(
            "G24.policy.cross_fitted",
            sdr,
            regimens=("static", "stochastic"),
            engine="sdr",
            missing=("complete",),
            treatment=("3", "3"),
            splitting=xf,
            cells=["policy"],
        ),
        long_row("G24.msm", sdr, msm=True, engine="sdr", splitting=xf, cells=["msm"]),
        long_row(
            "G25", sdr, engine="sdr", weighting="fixed", splitting=xf, cells=["selection_weighted"]
        ),
        long_row(
            "G26.clusters_200",
            sdr,
            engine="sdr",
            splitting=xf,
            dependence="clustered",
            cells=["clusters_200"],
        ),
        long_row(
            "G26.clusters_20",
            sdr,
            engine="sdr",
            splitting=xf,
            dependence="t",
            kinds=_LONG_T,
            cells=["clusters_20"],
        ),
    ]
    # ``IPSI``: the incremental tilt of every node, without dropout (X19 S1) and with it (S2).
    s1 = ["longitudinal-incremental"]
    s2 = ["longitudinal-incremental-dropout"]
    ipsi: dict[str, Any] = {
        "engine": "ipsi",
        "regimens": ("tilt",),
        "outcome": ("gaussian", "bounded"),
        "treatment": ("2", "2", "2"),
        # The nine_tilts band cell of G33.cross_fitted measured a superset grid on
        # geomspace(0.25, 4); its pointwise reading is an expected-fail control, so no row
        # reads ratios above 2 (X157-F3).
        "tilt_ratio": 2.0,
    }
    ipsi_survival = {**ipsi, "outcome": BINARY}
    rows += [
        long_row(
            "G33.cross_fitted",
            s1,
            **ipsi,
            missing=("complete",),
            splitting=xf,
            kinds=_LONG_BAND,
            cells=["contrast_x2", "mean_x2", "per_node", "tilt_then_static", "nine_tilts"],
        ),
        long_row(
            "G33.in_sample",
            s1,
            **ipsi,
            missing=("complete",),
            cells=["contrast_x2_in_sample"],
        ),
        long_row(
            "G33.known",
            s1,
            **ipsi,
            missing=("complete",),
            splitting=xf,
            qualifiers=("known_treatment@1", "known_treatment@2", "known_treatment@3"),
            cells=["known_x2"],
        ),
        long_row(
            "G33.two_nodes",
            s1,
            **{**ipsi, "treatment": ("2", "2")},
            missing=("complete",),
            splitting=xf,
            cells=["no_positivity"],
        ),
        long_row(
            "G34.in_sample", s2, **ipsi, cells=["dropout_folds_1", "dropout_contrast_x2_in_sample"]
        ),
        long_row(
            "G34.cross_fitted",
            s2,
            **ipsi,
            splitting=xf,
            cells=["dropout_folds_5", "dropout_contrast_x2"],
        ),
        long_row(
            "G34.survival.in_sample",
            s2,
            **ipsi_survival,
            outcome_kind="survival",
            cells=["survival_folds_1", "survival_contrast_x2_h3_in_sample"],
        ),
        long_row(
            "G34.survival.cross_fitted",
            s2,
            **ipsi_survival,
            outcome_kind="survival",
            splitting=xf,
            kinds=_LONG_BAND,
            cells=["survival_folds_5", "survival_contrast_x2_h3", "survival_grid"],
        ),
        long_row(
            "G34.competing",
            s2,
            **ipsi_survival,
            outcome_kind="competing",
            splitting=xf,
            cells=["competing_contrast_x2_h3"],
        ),
        long_row("G34.msm", s2, **ipsi, msm=True, splitting=xf, cells=["msm_log_delta"]),
        long_row(
            "G34.weighted",
            s2,
            **ipsi,
            weighting="fixed",
            splitting=xf,
            cells=["weighted_contrast_x0_5"],
        ),
        long_row(
            "G34.clustered",
            s2,
            **ipsi,
            dependence="clustered",
            splitting=xf,
            cells=["mean_x2__cluster_robust"],
        ),
    ]
    # ``SDR`` on a repeated outcome (X32b): the study fits three nodes with the three plans.
    # The key carries no learner class, so the cell-means, quasi-binomial and booster arms of
    # the study share the row of their splitting and outcome scale.
    sdr_repeated = ["longitudinal-repeated-sdr"]
    sdr_repeated_limit = (
        "The paired lmtp comparison uses the known mechanisms and the cell-means regressions "
        "of the study."
    )
    rows += [
        long_row(
            "G38.in_sample",
            sdr_repeated,
            outcome_kind="repeated",
            engine="sdr",
            treatment=("2",) * 3,
            kinds=_LONG_BAND,
            cells=["interval_calibration", "simultaneous_coverage"],
            limits=[
                "Calibrated at n = 32,000 with cell-means regressions and quasi-binomial "
                "mechanisms. " + sdr_repeated_limit
            ],
        ),
        long_row(
            "G38.cross_fitted",
            sdr_repeated,
            outcome_kind="repeated",
            engine="sdr",
            treatment=("2",) * 3,
            splitting=xf,
            cells=["interval_calibration"],
            limits=[
                "Calibrated at five folds and n = 8,000, with cell-means regressions and with "
                "a shallow regularized booster, at horizon 3. " + sdr_repeated_limit
            ],
        ),
        long_row(
            "G38.continuous",
            sdr_repeated,
            outcome_kind="repeated",
            engine="sdr",
            outcome=BOUNDED,
            treatment=("2",) * 3,
            cells=["interval_calibration"],
            limits=[
                "Calibrated at n = 32,000, at horizon 3, with q_bounds=(0, 1). "
                + sdr_repeated_limit
            ],
        ),
    ]
    baselines = ["sequential-baselines"]
    for law, regimens, treatment, outcome in (
        ("d2", ("static", "stochastic"), ("2", "3"), BINARY),
        ("g", ("static",), ("2", "2", "2"), BOUNDED),
    ):
        rows.append(
            long_row(
                f"G28.{law}.gcomp",
                baselines,
                regimens=regimens,
                treatment=treatment,
                outcome=outcome,
                engine="gcomp",
                cells=[f"{law}_ice"],
            )
        )
        ipw = long_row(
            f"G28.{law}.ipw",
            baselines,
            regimens=regimens,
            treatment=treatment,
            outcome=outcome,
            engine="ipw",
        )
        rows += rows_over(
            ipw,
            "options",
            {
                "hajek": _long_options("hajek"),
                "horvitz_thompson": _long_options("horvitz_thompson"),
            },
        )
        rows[-2] = replace(rows[-2], cells=(f"{law}_hajek",))
        rows[-1] = replace(rows[-1], cells=(f"{law}_ht",))
    rows += _gformula_rows()
    rows += _structural_rows()
    # X31: a mixed node of one categorical and one or two dose components. G35 has two such
    # nodes; G36 has one node whose second dose reads the first (an ordered map).
    for row_id, treatment, ratio, cells in (
        (
            "G35.density",
            ("mixed", "mixed"),
            "density",
            ["longitudinal_vector_mixed", "longitudinal_vector_density__correctly_specified"],
        ),
        (
            "G35.classifier",
            ("mixed", "mixed"),
            "classifier",
            ["longitudinal_vector_classifier__correctly_specified"],
        ),
        (
            "G36.density",
            ("mixed",),
            "density",
            ["longitudinal_vector_ordered_density__correctly_specified"],
        ),
        (
            "G36.classifier",
            ("mixed",),
            "classifier",
            [
                "longitudinal_vector_ordered_classifier",
                "longitudinal_vector_ordered_classifier__correctly_specified",
            ],
        ),
    ):
        rows.append(
            long_row(
                row_id,
                ["vector-mtp"],
                regimens=("mtp",),
                missing=("complete",),
                treatment=treatment,
                ratio=ratio,
                cells=cells,
                # The density route fits the oracle density of each component.
                density_learner_family="known" if ratio == "density" else None,
            )
        )
    rows += _continuous_dose_rows()
    # Repeated cross-fitting (X46): the cells of laws D, S, C, M at n = 8,000 and law I at
    # n = 80,000, each with three draws of five folds.  ``repeated`` in the splitting axis keeps
    # every single-draw row from covering a repeated fit.
    xfr = ("cross_fitted", "repeated")
    rep = ["longitudinal-repeated-crossfit"]
    rep_cells = ["interval_calibration", "simultaneous_coverage"]
    rows += [
        long_row("G44.law_d.tmle", rep, splitting=xfr, kinds=_LONG_BAND, cells=rep_cells),
        long_row(
            "G44.law_d.sdr", rep, engine="sdr", splitting=xfr, kinds=_LONG_BAND, cells=rep_cells
        ),
        long_row(
            "G44.law_s",
            rep,
            outcome_kind="survival",
            treatment=("2",) * 3,
            splitting=xfr,
            kinds=_LONG_BAND,
            cells=rep_cells,
        ),
        long_row(
            "G44.law_c",
            rep,
            outcome=("gaussian", "bounded"),
            treatment=("2",) * 3,
            splitting=xfr,
            dependence="clustered",
            kinds=_LONG_BAND,
            cells=rep_cells,
        ),
        long_row("G44.law_m", rep, msm=True, splitting=xfr, kinds=_LONG_BAND, cells=rep_cells),
        long_row(
            "G44.law_i",
            rep,
            regimens=("tilt",),
            tilt_ratio=2.0,
            engine="ipsi",
            outcome=("gaussian", "bounded"),
            missing=("complete",),
            treatment=("2",) * 3,
            splitting=xfr,
            kinds=_LONG_BAND,
            cells=["ipsi_primary", *rep_cells],
            limits=("law I is measured at n = 80,000, where its second-order bias is small",),
        ),
    ]
    # Node bounds on a held survival fit (`survival-node-bounds`): every node bounded, the
    # censoring model pooled over the nodes, and node 1's retention declared known (the
    # qualifier ``known_censoring@1``), in sample with GLM learners on one five-visit law at
    # n = 2,000.
    bounds = ["survival-node-bounds"]
    bounds_limit = (
        "The study's survtmle comparator runs are pending, so the evidence is Python property "
        "evidence only."
    )
    rows += [
        long_row(
            "G45.mean_model",
            bounds,
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            qualifiers=("known_censoring@1",),
            node_bounds=True,
            hazard_pooling="pooled",
            cells=["interval_calibration", "binding_witness", "bound_necessity"],
            limits=[
                "Calibrated in sample at n = 2,000 with valid bounds at 1.1 times the largest "
                "at-risk iterated mean, quasibinomial node regressions and logistic mechanisms. "
                + bounds_limit
            ],
        ),
        long_row(
            "G45.hazard_model",
            bounds,
            outcome_kind="survival",
            held=True,
            treatment=("2",) * 5,
            qualifiers=("known_censoring@1",),
            survival_model="hazard",
            node_bounds=True,
            hazard_pooling="pooled",
            cells=["interval_calibration"],
            limits=[
                "Calibrated in sample at n = 2,000 with valid bounds at 1.1 times the largest "
                "true hazard and one pooled logistic hazard. " + bounds_limit,
                HAZARD_BOUNDS_RARELY_BIND,
            ],
        ),
    ]
    return tuple(rows)


#: What the censored continuous-policy rows were validated under (``mtp-pricing-censored``).
_CENSORED_POLICY_LIMITS: Final[tuple[str, ...]] = (
    "validated with a correctly specified main-terms logistic censoring model; a misspecified "
    "censoring model biases the weights and is not measured",
    "validated with per-node retention of at least 0.58 and cumulative retention above 0.20 at "
    "three nodes, about 14% censored by the last node",
    "validated on one plan only, a 12% multiplicative increase in the treatment that binds at "
    "the upper end of the declared support",
    "censoring must be at random given the history and the current treatment; the data cannot "
    "check it",
)


def _continuous_dose_rows() -> list[SupportRow]:
    """The rows of the continuous-policy studies (X40): ``G39`` to ``G41``.

    The key reads the node count, the engine, the splitting, the outcome scale, the ratio
    route and whether a cap is tuned on the data. It does not read a declared support or a
    branch, and it reads a declared atom (X75). The two-node density rows of
    ``mtp-boundaries`` therefore stand on ``G10.continuous`` and ``G24.mtp.in_sample``, and
    its atom scenarios on ``G10.continuous_atoms`` and ``G24.mtp.in_sample_atoms``. These
    rows hold the keys that no earlier row covers.

    ``G39`` is the classifier ratio route on a price with a declared support
    (``mtp-pricing``), by engine and horizon, and ``G39.<engine>.tau3_cross_fitted_censored``
    adds censoring at each node (``mtp-pricing-censored``). ``G40`` is the learned density at
    two, three and five nodes. ``G41`` is a cap tuned on the data over a bounded outcome
    (``mtp-tuning``).
    """
    xf = ("cross_fitted",)
    pricing, tuning = ["mtp-pricing"], ["mtp-tuning"]
    rows: list[SupportRow] = []
    for suffix, engine, nodes, splitting, outcome, cells in (
        (
            "ltmle.tau2",
            "tmle",
            2,
            ("in_sample",),
            BINARY,
            [
                "pricing_ltmle_tau2",
                "interval_calibration/up_oracle_tau2__correctly_specified",
                "interval_calibration/up_learned_classifier_tau2__correctly_specified",
            ],
        ),
        ("sdr.tau2", "sdr", 2, ("in_sample",), BINARY, ["pricing_sdr_tau2"]),
        (
            "ltmle.tau3",
            "tmle",
            3,
            ("in_sample",),
            BINARY,
            [
                "pricing_ltmle_tau3",
                "interval_calibration/up_oracle_tau3__correctly_specified",
                "interval_calibration/up_learned_classifier_tau3__correctly_specified",
                "double_robustness/up_tau3__outcome_wrong_learned_classifier",
                "ratio_necessity/up_tau3__learned_classifier",
            ],
        ),
        ("sdr.tau3", "sdr", 3, ("in_sample",), BINARY, ["pricing_sdr_tau3"]),
        (
            "ltmle.tau3_cross_fitted",
            "tmle",
            3,
            xf,
            BINARY,
            ["interval_calibration/crossfit_ltmle_learned_classifier_tau3__correctly_specified"],
        ),
        (
            "sdr.tau3_cross_fitted",
            "sdr",
            3,
            xf,
            BINARY,
            ["interval_calibration/crossfit_sdr_learned_classifier_tau3__correctly_specified"],
        ),
        (
            "ltmle.tau3_revenue",
            "tmle",
            3,
            ("in_sample",),
            BOUNDED,
            ["interval_calibration/revenue_learned_classifier_tau3__correctly_specified"],
        ),
        (
            "ltmle.tau5",
            "tmle",
            5,
            ("in_sample",),
            BINARY,
            [
                "pricing_ltmle_tau5",
                "interval_calibration/up_oracle_tau5__correctly_specified",
                "interval_calibration/up_learned_classifier_tau5__correctly_specified",
                "ratio_necessity/up_tau5__learned_classifier",
            ],
        ),
        ("sdr.tau5", "sdr", 5, ("in_sample",), BINARY, ["pricing_sdr_tau5"]),
    ):
        rows.append(
            long_row(
                f"G39.{suffix}",
                pricing,
                regimens=("mtp",),
                engine=engine,
                missing=("complete",),
                treatment=("continuous",) * nodes,
                splitting=splitting,
                outcome=outcome,
                ratio="classifier",
                cells=cells,
            )
        )
    # X77: censoring at a continuous policy node, the cross-fitted classifier route at three
    # nodes. The key differs from ``G39.<engine>.tau3_cross_fitted`` only in ``missing``.
    for engine, short in (("tmle", "ltmle"), ("sdr", "sdr")):
        rows.append(
            long_row(
                f"G39.{short}.tau3_cross_fitted_censored",
                ["mtp-pricing-censored"],
                regimens=("mtp",),
                engine=engine,
                missing=("censoring",),
                treatment=("continuous",) * 3,
                splitting=xf,
                ratio="classifier",
                cells=[
                    f"interval_calibration/censored_crossfit_{short}_tau3__correctly_specified",
                    f"censoring_necessity/up_{short}_tau3__learned_censoring",
                ],
                limits=_CENSORED_POLICY_LIMITS,
            )
        )
    # The learned density (SplineHazard) at two, three and five nodes.
    for nodes in (2, 3, 5):
        rows.append(
            long_row(
                f"G40.tau{nodes}",
                pricing,
                regimens=("mtp",),
                missing=("complete",),
                treatment=("continuous",) * nodes,
                cells=[f"interval_calibration/up_learned_density_tau{nodes}__correctly_specified"],
                # SplineHazard: a correctly specified density on a fixed basis.
                density_learner_family="donsker",
            )
        )
    tuned = "interval_calibration/{}__correctly_specified".format
    for suffix, engine, splitting, ratio, cells in (
        (
            "ltmle",
            "tmle",
            ("in_sample",),
            "density",
            [
                "population_quantile_ltmle",
                tuned("population_dose_quantile_tau2"),
                tuned("population_quantile_regression_tau2"),
            ],
        ),
        ("sdr", "sdr", ("in_sample",), "density", ["population_quantile_sdr"]),
        (
            "ltmle_cross_fitted",
            "tmle",
            xf,
            "density",
            [
                tuned("population_dose_quantile_crossfit_tau2"),
                tuned("fold_average_dose_quantile_tau2"),
                tuned("fold_average_quantile_regression_tau2"),
            ],
        ),
        (
            "ltmle_cross_fitted_classifier",
            "tmle",
            xf,
            "classifier",
            [tuned("population_dose_quantile_crossfit_classifier_tau2")],
        ),
    ):
        rows.append(
            long_row(
                f"G41.{suffix}",
                tuning,
                regimens=("mtp",),
                engine=engine,
                missing=("complete",),
                treatment=("continuous", "continuous"),
                splitting=splitting,
                outcome=BOUNDED,
                ratio=ratio,
                tuned_cap=True,
                cells=cells,
                # The study's exact dose density (OracleHazardQ), on oracle_bins(2000) = 320 bins.
                density_learner_family=(
                    "known" if splitting == ("in_sample",) and ratio == "density" else None
                ),
                density_learner="known" if splitting == xf and ratio == "density" else None,
                density_bins=320 if splitting == xf and ratio == "density" else None,
            )
        )
    # X75 S1 (mtp-tuning-extensions): a tuned cap at a dose with declared atoms, a fitted
    # policy, a declared stopping rule and repeated splits, each on its own row.
    extensions = ["mtp-tuning-extensions"]
    atoms: dict[str, object] = {"dose_atoms": True, "tuned_cap": True, "tuned_atoms": True}
    for ext_suffix, ext_engine, ext_splitting, ext_ratio, ext_options, ext_labels in (
        (
            "ltmle_atoms",
            "tmle",
            ("in_sample",),
            "density",
            atoms,
            [
                "population_quantile_atoms",
                "population_quantile_in_jump",
                "population_regression_atoms",
            ],
        ),
        ("ltmle_cross_fitted_atoms", "tmle", xf, "density", atoms, ["fold_average_quantile_atoms"]),
        (
            "ltmle_cross_fitted_fitted",
            "tmle",
            xf,
            "density",
            {"fitted_policy": True},
            ["fold_average_fitted"],
        ),
        (
            "ltmle_cross_fitted_stopping",
            "tmle",
            xf,
            "density",
            {"tuned_cap": True, "stopping": "sample_size", "step_bound": "search"},
            ["fold_average_stopping"],
        ),
        (
            "ltmle_repeated_classifier",
            "tmle",
            ("cross_fitted", "repeated"),
            "classifier",
            {"tuned_cap": True},
            ["population_quantile_repeats"],
        ),
    ):
        rows.append(
            long_row(
                f"G41.{ext_suffix}",
                extensions,
                regimens=("mtp",),
                engine=ext_engine,
                missing=("complete",),
                treatment=("continuous", "continuous"),
                splitting=ext_splitting,
                outcome=BOUNDED,
                ratio=ext_ratio,
                cells=[tuned(label) for label in ext_labels],
                # The study's exact dose density (OracleAtomHazard, OracleHazardQ), on 320 bins.
                density_learner_family=(
                    "known" if ext_splitting == ("in_sample",) and ext_ratio == "density" else None
                ),
                density_learner="known" if ext_splitting == xf and ext_ratio == "density" else None,
                density_bins=320 if ext_splitting == xf and ext_ratio == "density" else None,
                **ext_options,
            )
        )
    return rows


def _gformula_cells(
    law: str, labels: Sequence[str], *, contrast: str | None = "contrast"
) -> list[str]:
    """The gated positive cells of ``parametric-gformula`` that license one law.

    The controls (shrunken standard error, added noise) and the Monte Carlo accounting cells at
    one simulated history carry no row. The three-size and root-n cells read ``contrast``, and a
    law with no such cell passes ``None``.
    """
    cells = [f"interval_calibration/nice_{law}_{label}__correctly_specified" for label in labels]
    if contrast is not None:
        cells += [f"root_n_and_efficiency/nice_{law}_{contrast}__n_{n}" for n in (2000, 4000, 8000)]
        cells += [
            f"root_n_rate/nice_{law}_{contrast}__{leg}" for leg in ("empirical_sd", "reported_se")
        ]
    return cells


def _gformula_rows() -> list[SupportRow]:
    """The rows of the parametric g-formula (``G29``): one per key the study fits.

    Every fit of the study is an in-sample main-terms ``GLM`` fit with no clusters and no
    weights. ``G2`` and ``G5`` share one key, because both fit a Gaussian outcome with complete
    data and two arms at three nodes.

    A known rule is its own regimen kind on this engine (:func:`~cleverly._support.regimen_kinds`),
    so a row lists it only when its cells include a rule: ``G1`` and ``G4`` (``rule``,
    ``rule_dose``), and ``G2``/``G5``, whose rule cells read a threshold of a continuous covariate
    and a categorical covariate.  ``G3`` measures no rule, so a rule fit on that law stays
    experimental.
    """
    study = ["parametric-gformula"]
    glm = {"outcome": GLM, "treatment": GLM, "censoring": GLM}
    three = ("2", "2", "2")
    return [
        long_row(
            "G29.g1",
            study,
            # odds_x2 cells: Incremental(2.0) (X157-F3).
            tilt_ratio=2.0,
            regimens=("static", "rule", "tilt"),
            engine="parametric_gformula",
            treatment=three,
            stacked_score_learners=glm,
            cells=_gformula_cells("g1", ("contrast", "odds_x2", "rule", "treat_all", "treat_none")),
        ),
        long_row(
            "G29.g2_g5",
            study,
            # odds_x2 cells: Incremental(2.0) (X157-F3).
            tilt_ratio=2.0,
            regimens=("static", "rule", "stochastic", "tilt"),
            outcome=CONTINUOUS,
            missing=("complete",),
            engine="parametric_gformula",
            treatment=three,
            stacked_score_learners=glm,
            cells=[
                *_gformula_cells("g2", ("contrast", "policy_b", "rule", "treat_all", "treat_none")),
                *_gformula_cells(
                    "g5", ("contrast", "odds_x2", "rule", "treat_all", "treat_none"), contrast=None
                ),
                *(
                    f"ice_necessity/pair_g2_{plan}__nice"
                    for plan in ("contrast", "treat_all", "treat_none")
                ),
            ],
        ),
        long_row(
            "G29.g3",
            study,
            outcome_kind="competing",
            engine="parametric_gformula",
            treatment=("2",) * 4,
            stacked_score_learners=glm,
            cells=_gformula_cells(
                "g3",
                ("contrast_h4", "death_h4", "relapse_h2", "relapse_h4"),
                contrast="contrast_h4",
            ),
        ),
        long_row(
            "G29.g4",
            study,
            regimens=("static", "rule", "mtp"),
            outcome=CONTINUOUS,
            missing=("complete",),
            engine="parametric_gformula",
            treatment=("continuous",) * 3,
            stacked_score_learners=glm,
            cells=_gformula_cells("g4", ("contrast", "dose", "rule_dose", "shift")),
        ),
    ]


#: The calibration labels of ``structural-nested-mean`` that license each key, by setup.
_STRUCTURAL_LABELS: Final[Mapping[str, tuple[str, ...]]] = {
    "s2": ("ate_r11", "blip_a1_l1", "blip_a2_l1", "ey0", "ey_r10", "ey_r11"),
    "h": (
        "ate_r10",
        "ate_r11",
        "blip_a1_l1",
        "blip_a1_l1_w",
        "blip_a2_l1",
        "blip_a2_l1_a1",
        "blip_a2_l1_w",
        "ey0",
        "ey_r11",
    ),
    "p": ("ate_r11", "blip_a1_l1", "blip_a2_l1", "blip_a2_l1_a1", "ey0", "ey_r01"),
    "m": ("ate_r11", "blip_a1_l1", "blip_a2_l1", "ey0"),
    "s3": ("ate_r101", "ate_r111", "blip_a1_l1", "blip_a2_l1", "blip_a3_l1", "ey0"),
    "k": (
        "ate_r12",
        "ate_r21",
        "blip_a1_l1",
        "blip_a1_l2",
        "blip_a2_l1",
        "blip_a2_l2",
        "ey0",
        "ey_r12",
    ),
    "c": ("ate_dose_high", "ate_dose_mid", "blip_a1", "blip_a2", "ey0", "ey_dose_mid"),
    "l": ("blip_a1_l1", "blip_a2_l1", "blip_a2_l1_s2", "ey0"),
    "s2w": ("ate_r11", "blip_a1_l1", "ey0", "ey_r11"),
    "s2c": ("ate_r11", "blip_a1_l1", "ey0", "ey_r11"),
}

#: The size-ladder labels of ``structural-nested-mean`` and their three sizes, by setup.
_STRUCTURAL_LADDERS: Final[Mapping[str, tuple[tuple[str, ...], tuple[int, ...]]]] = {
    "s2": (("ate_r11",), (500, 2000, 8000)),
    "h": (("ate_r11",), (500, 2000, 8000)),
    "k": (("ate_r12",), (1000, 4000, 16000)),
    "c": (("ate_dose_high",), (500, 2000, 8000)),
}


def _structural_cells(*setups: str) -> list[str]:
    """The gated positive cells of ``structural-nested-mean`` that license the given setups.

    The calibration controls, the negative controls ``LU`` and ``VB``, the weak-positivity
    report ``SP`` and the model-check cells carry no row: none of them licenses an estimate.
    """
    cells: list[str] = []
    for setup in setups:
        cells += [
            f"interval_calibration/{setup}_{label}__correctly_specified"
            for label in _STRUCTURAL_LABELS[setup]
        ]
        labels, sizes = _STRUCTURAL_LADDERS.get(setup, ((), ()))
        for label in labels:
            cells += [f"root_n_and_efficiency/{setup}_{label}__n_{n}" for n in sizes]
            cells += [
                f"root_n_rate/{setup}_{label}__{leg}" for leg in ("empirical_sd", "reported_se")
            ]
    return cells


#: The study of the repeated two-fold structural fits (X165-F10b).
_STRUCTURAL_REPEATED: Final[str] = "structural-nested-mean-repeated"
#: The setups of ``structural-nested-mean-repeated`` whose labels carry a size ladder.
_STRUCTURAL_REPEATED_LADDERS: Final[frozenset[str]] = frozenset({"s2", "h", "l"})
#: The suffix of a label of the repeated study's five-fold single-split arm.
_FIVE_FOLD: Final[str] = "_k5"


def _structural_repeated_cells(*setups: str) -> list[str]:
    """The gated cells of ``structural-nested-mean-repeated`` that license repeated fits.

    Each label's 2 x 11 calibration cell and its ``indep`` witness (a collapsed split variance,
    which must read below the band), and, for a setup with a ladder, every rung and the two
    rate rows of each label. The derived controls and the descriptive ``draw0`` and ``nospread``
    readings license nothing.
    """
    cells: list[str] = []
    for setup in setups:
        for label in _STRUCTURAL_LABELS[setup]:
            name = f"{setup}_{label}"
            cells += [
                f"interval_calibration/{name}__correctly_specified",
                f"split_variance_witness/{name}__indep",
            ]
            if setup in _STRUCTURAL_REPEATED_LADDERS:
                cells += [f"root_n_and_efficiency/{name}__n_{n}" for n in (500, 2000, 8000)]
                cells += [f"root_n_rate/{name}__{leg}" for leg in ("empirical_sd", "reported_se")]
    return cells


def _structural_five_fold_cells(*setups: str) -> list[str]:
    """The five-fold single-split cells of the repeated study, cited by the single-split rows.

    The shipped rows cover one split of five folds or more; their own study fits ten. The
    repeated study's five-fold arm refits every calibration label on the same draws at five
    folds (decision E5 of X165-F10b), so the floor rests on a cited cell.
    """
    return [
        f"{_STRUCTURAL_REPEATED}:interval_calibration/{setup}_{label}{_FIVE_FOLD}"
        "__correctly_specified"
        for setup in setups
        for label in _STRUCTURAL_LABELS[setup]
    ]


#: The gated thin cells of ``snmm-clustered-thin`` with equal clusters, which the key of
#: ``G42.clustered`` matches.
_STRUCTURAL_THIN_CELLS: Final[tuple[str, ...]] = tuple(
    f"clustered_thin_calibration/{cell}__{estimate}__deciding"
    for cell, estimates in (
        ("spread0", ("first", "modifier")),
        ("spread1", ("modifier", "contrast", "level_a")),
        ("packed", ("first", "modifier")),
    )
    for estimate in estimates
)


def _structural_rows() -> list[SupportRow]:
    """The rows of the structural nested mean model (``G42``): one per key the study fits.

    Every fit of ``structural-nested-mean`` is cross-fitted, with a Gaussian outcome and no
    declared bounds, complete data and the Rademacher multiplier. The keys follow the support
    records of the declared run. ``S2``, ``H``, ``P`` and ``M`` share one key. The study fits
    no simultaneous band and no derived contrast, so each row licenses the point and the Wald
    interval only. ``G42.clustered`` also licenses the Student t of an estimate that few clusters
    decide, on the gated thin cells of ``snmm-clustered-thin`` whose clusters are equal. The row
    holds 200 clusters or more, where the count of all clusters never gives a t.

    No row names a learner (X129): the study fits ``GLM`` nuisances on laws where they are
    correct, and its law ``N`` measures one early-stopped booster, which passed. The interval
    rests on the nuisance rate condition, which the analyst checks; an earlier draft of the
    study found that a booster of fixed size keeps a bias that does not vanish at n = 512,000,
    which the limits state.
    """
    study = ("structural-nested-mean",)
    with_five_fold = ("structural-nested-mean", _STRUCTURAL_REPEATED)
    model = (
        "The intervals are valid under the linear structural nested mean model with the "
        "declared blip features. The study laws satisfy that model. A G42 match covers "
        "the blips and reference mean, which is also the mean under the all-zero plan. Other "
        "regimen means and differences each need their own study check. Check treatment "
        "overlap in your sample and validate your learners separately. Even a fit "
        "without a positivity warning can lack overlap.",
    )
    limits = (
        *model,
        "Measured with GLM outcome and treatment learners on laws where they are correct, and "
        "with one early-stopped booster on law N. The interval needs nuisance fits that meet "
        "the rate condition, which the analyst checks. A booster of fixed size kept a bias at "
        "n = 512,000 in an earlier draft of the study.",
        "Every cell of the study laws holds many rows. A fit whose least informed cell holds "
        "fewer than 10 rows' worth of information raises a PositivityWarning that names the "
        "estimates resting on it. On independent, equally weighted rows with a Gaussian outcome "
        "and GLM learners, such estimates covered 0.947 to 0.957 on nine two-node laws "
        "(snmm-near-floor), given a fit that returned.",
        "The study reports 21 passing paired comparisons with EconML DynamicDML on laws S2, "
        "S3, K, C and M only. The Markov comparisons are descriptive.",
    )
    single = (
        "Single-split fits use five or more folds. In the few-fold study, single two-fold "
        "splits under-covered on thin cells.",
    )
    five_fold = (
        "Study estimates were measured with one split of ten folds and of five folds at "
        "n = 2,000, on the same draws (structural-nested-mean-repeated).",
    )

    def repeated(ladder: str) -> tuple[str, ...]:
        """The limits of a repeated row whose size ladder covers the laws ``ladder`` names."""
        return (
            *model,
            "Measured at two folds with 11 splits on i.i.d. unweighted data with GLM nuisances "
            "on laws where they are correct (structural-nested-mean-repeated): each study estimate "
            f"at n = 2,000, and every estimate of {ladder} at 500, 2,000 and 8,000. Other n, "
            "n above 8,000 included, and odd split counts above 11 are a stated transfer by "
            "theory.",
            *repeated_shared,
        )

    repeated_shared = (
        "An even number of splits, splits supplied as frozen folds, and repeated fits of three "
        "folds or more were not measured and read experimental.",
        "On these laws a single two-fold split also calibrates: the study's cells cannot tell "
        "11 splits from one two-fold split. The need for 11 splits rests on the few-fold "
        "decision study (snmm_few_folds), where one two-fold split under-covered on thin cells "
        "and two folds with 11 splits did not, and on theory. That study is a decision study, "
        "so no row cites it.",
        "The interval needs nuisance fits that meet the rate condition, which the analyst "
        "checks. Each nuisance is trained on half the sample, so the condition is harder to "
        "meet than at ten folds. Two folds with 11 splits were measured with an adaptive "
        "learner only on the few-fold study's thin cells.",
        "No comparator: EconML DynamicDML takes a fold list but no repeat option.",
        "Fits below 500 units are not covered: the two-fold defect is larger there (few-fold "
        "study scope).",
    )

    def row(
        row_id: str,
        cells: list[str],
        *,
        treatment: tuple[str, ...] = _TWO,
        weighting: str = "none",
        dependence: str = "iid",
        targets: tuple[MeasuredTarget, ...] | None,
        covariate_features: bool = False,
        extra: tuple[str, ...] = (),
        evidence: tuple[str, ...] = study,
        is_repeated: bool = False,
        ladder: str = "laws S2 and H",
        kinds: frozenset[Kind] = _LONG_WALD,
    ) -> SupportRow:
        options: tuple[tuple[str, Any], ...] = (("covariate_features", covariate_features),)
        if is_repeated:
            options += (
                ("split_source", "drawn"),
                ("outer_folds", 2),
                ("repeats", 11),
                ("units", 500),
            )
        key = SupportKey(
            kind="longitudinal",
            engine=("snmm",),
            family=frozenset(
                ("end_of_study", "blips", *(("regimens", "static") if targets else ()))
            ),
            outcome=CONTINUOUS,
            missing=("complete",),
            treatment=treatment,
            weighting=weighting,
            splitting=("cross_fitted", "repeated") if is_repeated else ("cross_fitted",),
            dependence=dependence,
            qualifiers=frozenset(),
            options=options,
        )
        return SupportRow(
            row_id,
            key,
            kinds,
            evidence,
            tuple(cells),
            None,
            (*(repeated(ladder) if is_repeated else (*limits, *single)), *extra),
            targets=targets,
        )

    # The level of the all-zero plan is ``ey_reference`` on every fit, because each coding of
    # level or dose zero is the zero vector. The checks of ``ey_reference`` therefore score it.
    two = (2, 2)
    always = (*_levels("1", "0", visits=two), *_differences("1", reference="0", visits=two))
    binary = (
        *always,
        *_levels(("1", "0"), ("0", "1"), visits=two),
        *_differences(("1", "0"), reference="0", visits=two),
    )
    mid = ("dose=0.5", "dose=0.25")
    high = ("dose=1.0", "dose=-0.5")
    covariate_feature = (
        "A feature that reads a time-varying covariate reports the blips and the "
        "reference mean only. A static level or contrast is refused.",
    )
    return [
        row(
            "G42.two_nodes",
            [
                *_structural_cells("s2", "h", "p", "m"),
                *_structural_five_fold_cells("s2", "h", "p", "m"),
            ],
            targets=binary,
            extra=five_fold,
            evidence=with_five_fold,
        ),
        row(
            "G42.three_nodes",
            _structural_cells("s3"),
            treatment=("2", "2", "2"),
            targets=(
                *_levels("0", visits=(3, 3)),
                *_differences("1", ("1", "0", "1"), reference="0", visits=(3, 3)),
            ),
        ),
        row(
            "G42.categorical",
            _structural_cells("k"),
            treatment=("3", "3"),
            targets=(
                *_levels(("1", "2"), "0", visits=two),
                *_differences(("1", "2"), ("2", "1"), reference="0", visits=two),
            ),
        ),
        row(
            "G42.dose",
            _structural_cells("c"),
            treatment=("continuous", "continuous"),
            targets=(
                *_levels(mid, "dose=0.0", visits=two),
                *_differences(mid, high, reference="dose=0.0", visits=two),
            ),
        ),
        row(
            "G42.covariate_feature",
            [*_structural_cells("l"), *_structural_five_fold_cells("l")],
            targets=None,
            covariate_features=True,
            extra=(*covariate_feature, *five_fold),
            evidence=with_five_fold,
        ),
        row(
            "G42.weighted",
            _structural_cells("s2w"),
            targets=always,
            weighting="fixed",
            extra=(
                "With lognormal weights, two estimates that rest on about six rows covered 0.940 "
                "and 0.941 (snmm-near-floor, reported), slightly below 0.95.",
            ),
        ),
        row(
            "G42.clustered",
            [*_structural_cells("s2c"), *_STRUCTURAL_THIN_CELLS],
            targets=always,
            dependence="clustered",
            extra=(
                "An estimate that fewer than 40 clusters decide reads a Student t. In three laws "
                "with 200 or 250 clusters, such estimates covered 0.951 to 0.955 "
                "(snmm-clustered-thin), given a fit that returned. A median of about four to six "
                "clusters decided them. At most 0.08% of those fits had fewer than 3.8 deciding "
                "clusters, and the least count was 3.3. An estimate with a count from 3 to 3.8 "
                "shows an interval that was not measured on its own. At about 21 deciding clusters "
                "coverage was 0.950 to 0.952, reported and not gated. Treatment assigned by "
                "cluster was not measured. The gated checks of the reference mean read the normal "
                "interval. Its Student t rests on the cells of the other estimates.",
                "The same study reports coverage of 0.933 and 0.935 with centred exponential "
                "noise. Where one cluster held about half of the rows that decide an estimate, the "
                "root-mean-square standard error was about 9% below the SD of the estimate, with "
                "coverage of 0.95.",
            ),
            evidence=("structural-nested-mean", "snmm-clustered-thin"),
            kinds=_LONG_WALD | _LONG_T,
        ),
        row(
            "G42.repeated",
            _structural_repeated_cells("s2", "h", "p", "m"),
            evidence=(_STRUCTURAL_REPEATED,),
            targets=binary,
            is_repeated=True,
        ),
        row(
            "G42.repeated_covariate_feature",
            _structural_repeated_cells("l"),
            targets=None,
            covariate_features=True,
            extra=covariate_feature,
            evidence=(_STRUCTURAL_REPEATED,),
            is_repeated=True,
            ladder="law L",
        ),
    ]


def _blip_cells(scene: str) -> list[str]:
    """The gated cells of ``blip-projection`` that license the key of one scene.

    Each scene's calibration rows and its joint Wald row. The bias and robustness controls,
    the curve control, the structural comparison and the in-sample cell P-is license no key.
    """
    return [*_BLIP_CALIBRATION[scene], f"simultaneous_coverage/{scene}__joint_wald"]


#: The calibration cells of each gated scene of ``blip-projection``, as its
#: ``properties.csv`` names them (``tests/studies/blip_projection.py``, ``READERS``).
_BLIP_CALIBRATION: Final[Mapping[str, tuple[str, ...]]] = {
    "p_cf": tuple(
        f"interval_calibration/{label}__p_cf"
        for label in ("a1_1_intercept", "a1_1_w", "a2_1_a1", "a2_1_intercept", "a2_1_l2")
    ),
    "k_cf": tuple(
        f"interval_calibration/{label}__k_cf"
        for label in (
            "a1_1_intercept",
            "a1_1_w",
            "a2_1_a1",
            "a2_1_intercept",
            "a2_1_l2",
            "a2_2_a1",
            "a2_2_intercept",
            "a2_2_l2",
        )
    ),
    "s_cf": tuple(
        f"interval_calibration/{label}__s_cf"
        for label in (
            "a1_1_intercept",
            "a1_1_w",
            "a2_1_a1",
            "a2_1_intercept",
            "a2_1_l2",
            "a3_1_intercept",
            "a3_1_l3",
        )
    ),
    "q_cf": tuple(
        f"interval_calibration/{label}__q_cf"
        for label in (
            "a1_1_intercept",
            "a1_1_w",
            "a2_1_a1",
            "a2_1_intercept",
            "a2_1_l2",
            "a3_1_intercept",
            "a3_1_l3",
        )
    ),
    "v_cf": tuple(
        f"interval_calibration/{label}__v_cf"
        for label in (
            "a1_1_intercept_t3",
            "a1_1_w_t3",
            "a2_1_a1_t3",
            "a2_1_intercept_t3",
            "a2_1_l2_t3",
        )
    ),
    "n_sl": tuple(
        f"interval_calibration/{label}__n_sl"
        for label in ("a1_1_intercept", "a1_1_w2", "a2_1_a1", "a2_1_intercept", "a2_1_l2")
    ),
}


def _blip_rows() -> tuple[SupportRow, ...]:
    """The rows of the blip projection (``G66``): one per key the gated cells of the study fit.

    Every gated fit of ``blip-projection`` is cross-fitted on a binary end-of-study or survival
    outcome, with the saturated ``CellMeans`` outcome learner and main-terms ``GLM`` mechanisms,
    except N-sl, which fits the study Super Learner on law N. The keys follow the fits the
    declared run made: P-cf, K-cf and S-cf (end of study, censoring at or after each node),
    Q-cf and N-sl (censoring before a declared node, so stage B), and V-cf (survival). The study
    fits no simultaneous band, so each row licenses the point and the Wald interval.

    No row names a learner (X129). N-sl measures one adaptive learner on law N, which passed.
    The in-sample fit P-is is a reporting cell, so the in-sample key has no row and reads
    experimental.
    """
    study = ("blip-projection",)
    common = (
        "Measured on binary outcomes over two or three binary nodes (one node of three levels "
        "in law K), with known projection weights 1 + 0.5 W and complete covariates. Other "
        "outcome types, competing risks, repeated outcomes, eliminate=, clusters and "
        "observation weights have exact-law evidence only.",
        "The fixed-learner cells fit the saturated cell-means outcome and the exact main-terms "
        "GLM mechanisms. The cross-fitted interval needs nuisance fits that meet the rate "
        "condition, which the analyst checks; N-sl measured one Super Learner with a CatBoost "
        "member on law N at n = 4,000, which passed.",
    )
    in_sample = (
        "The in-sample configuration reads experimental. The in-sample cell-means fit P-is "
        "under-reads its SE by 3.0-3.5% at n = 4,000 against the cross-fitted SE of the same "
        "draw, so it is a reporting cell. Its exit is an in-sample variance correction.",
    )
    pre_node = (
        "The interval evidence of the three-node law Q is at n = 16,000. At n = 4,000, with "
        "about 80% of units retained at node 1, the joint Wald coverage was 0.9325 and the SE "
        "ratios 0.964-1.032 on 2,000 draws, the node-2 intercept's empirical SD 7% above the "
        "exact efficient SD. The shortfall is a finite-sample term and closes with n.",
    )
    survival = (
        "The interval evidence is at n = 16,000. At n = 4,000, with about 1,700 units at risk "
        "at node 3 over 64 saturated history cells, the joint Wald coverage was 0.927 and the "
        "SE ratios 0.968-1.012 on 2,000 draws. The shortfall is a finite-sample variance term "
        "of small cells under large inverse weights, and it closes with n.",
    )

    def row(
        row_id: str,
        scenes: tuple[str, ...],
        *,
        outcome_kind: str = "end_of_study",
        treatment: tuple[str, ...] = ("2", "2", "2"),
        missing: tuple[str, ...] = ("censoring",),
        nodes: tuple[int, ...] = (1, 2),
        pre_node_censoring: bool = False,
        extra: tuple[str, ...] = (),
    ) -> SupportRow:
        key = SupportKey(
            kind="longitudinal",
            engine=("blip_tmle",),
            family=frozenset((outcome_kind, "blip_projection")),
            outcome=("binomial",),
            missing=missing,
            treatment=treatment,
            weighting="none",
            splitting=("cross_fitted",),
            dependence="iid",
            qualifiers=frozenset(),
            options=(
                ("nodes", nodes),
                ("covariate_features", True),
                ("pre_node_censoring", pre_node_censoring),
                ("markov_order", False),
            ),
        )
        cells = tuple(cell for scene in scenes for cell in _blip_cells(scene))
        return SupportRow(row_id, key, _LONG_WALD, study, cells, None, (*common, *extra))

    return (
        row("G66.end_of_study.two_nodes", ("p_cf",), extra=in_sample),
        row("G66.end_of_study.categorical", ("k_cf",), treatment=("2", "3", "2"), extra=in_sample),
        row(
            "G66.end_of_study.three_nodes",
            ("s_cf",),
            missing=("complete",),
            nodes=(1, 2, 3),
            extra=in_sample,
        ),
        row(
            "G66.pre_node_censoring.three_nodes",
            ("q_cf",),
            nodes=(1, 2, 3),
            pre_node_censoring=True,
            extra=pre_node,
        ),
        row(
            "G66.pre_node_censoring.two_nodes",
            ("n_sl",),
            treatment=("2", "2"),
            pre_node_censoring=True,
        ),
        row("G66.survival", ("v_cf",), outcome_kind="survival", extra=survival),
    )


def _long_options(normalization: str) -> tuple[tuple[str, Any], ...]:
    return (
        ("normalization", normalization),
        ("ratio", "density"),
        ("survival_model", "iterated_mean"),
        ("targeting", "iterative"),
        ("isotonic", False),
        *_x33_options(),
    )


def _categorical_long_rows() -> tuple[SupportRow, ...]:
    """The longitudinal rows of the study ``categorical-incremental`` (X43): ``G43``."""
    slug = ["categorical-incremental"]
    ipsi: dict[str, Any] = {
        "engine": "ipsi",
        "regimens": ("tilt",),
        "outcome": ("gaussian", "bounded"),
        "treatment": ("3", "3"),
        # T_a and T_b of tests/discrete_law_categorical_incremental.py (X157-F3).
        "tilt_ratio": 4.0,
        "splitting": ("cross_fitted",),
    }
    return (
        long_row(
            "G43.cross_fitted",
            slug,
            **ipsi,
            cells=["longitudinal_dropout_folds_5", "longitudinal_dropout_contrast_t_a"],
        ),
        long_row(
            "G43.complete",
            slug,
            **ipsi,
            missing=("complete",),
            cells=["longitudinal_folds_5", "longitudinal_contrast_t_a"],
        ),
    )


_LH_BCA: Final[frozenset[Kind]] = frozenset({"point", "wald", "bootstrap_bca"})
_LH_BAND: Final[frozenset[Kind]] = frozenset({"point", "wald", "bootstrap_bca", "band"})
_LH_BOOT_BAND: Final[frozenset[Kind]] = frozenset(
    {"point", "wald", "bootstrap_bca", "bootstrap_band"}
)
#: The scenario sizes at which the study gates the Wald and the BCa interval of each row that
#: reads the Wald note: ``tests/unit/test_long_horizon_support.py`` derives both from
#: ``tests/long_horizon_design.py``.
_LH_GATED_N: Final[Mapping[str, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    "binary_k3": ((4_000,), (4_000,)),
    "binary_k4": ((16_000,), (16_000,)),
    "binary_k5": ((76_000,), (76_000,)),
    "categorical_k3": ((28_000,), (28_000,)),
    "categorical_k4": ((128_000,), (108_000, 124_000, 128_000)),
    "categorical_k5": ((116_000,), (64_000, 72_000, 96_000, 116_000, 124_000)),
    "sdr_binary_k3": ((4_000,), (4_000,)),
    "sdr_binary_k4": ((16_000,), (16_000,)),
    "sdr_binary_k5": ((76_000,), (76_000,)),
    "sdr_categorical_k5": (
        (44_000, 116_000),
        (44_000, 64_000, 72_000, 76_000, 96_000, 116_000, 124_000),
    ),
}
#: The rows whose gated BCa quantities all use static or dynamic plans, so that the row licenses
#: the BCa interval for those plans only.
_LH_STATIC_BCA_ROWS: Final[frozenset[str]] = frozenset(
    {
        "binary_k3",
        "binary_k4",
        "categorical_k3",
        "categorical_k4",
        "sdr_binary_k3",
        "sdr_binary_k4",
    }
)
_LH_STATIC_BCA_FAMILIES: Final[frozenset[str]] = frozenset({"end_of_study", "regimens", "static"})


def _lh_sizes(sizes: Sequence[int]) -> str:
    """Scenario sizes as a list, such as ``n = 4,000 and 16,000``."""
    text = [f"{n:,}" for n in sizes]
    return text[0] if len(text) == 1 else f"{', '.join(text[:-1])} and {text[-1]}"


def _lh_note(wald: Sequence[int], bca: Sequence[int], *, static_bca: bool) -> str:
    """The stated limit of a long-horizon row that reads a Wald interval and a BCa interval."""
    note = (
        "The Wald interval is gated for a quantity only where n is at least twice its n_kappa. "
        f"The study gates it at n = {_lh_sizes(wald)}. "
        "Where the Wald interval is not gated, the BCa interval at B = 199 is gated instead, "
        f"at n = {_lh_sizes(bca)}, and the BCa row of a Wald-gated quantity reports. "
        "The row grain does not check n, so a fit at another n reads as this row. "
        "The label of an estimate is checked against the quantities and the intervals the study "
        "gated."
    )
    if static_bca:
        note += (
            " The study gates BCa on plans without a known stochastic node only, "
            "so the row licenses BCa for those plans."
        )
    return note


_LH_SWITCH_LIMIT: Final[str] = (
    "X39-below-tail-size: the Wald interval is validated only at n of at least twice the "
    "exact-law tail size of the quantity. At n = 72,000, below the tail size 134,244 of "
    "ey_regimen[switch], coverage is 0.9133; bias -0.0015 to 0.0038, SE ratio 0.9624"
)
# Roadmap: X20.
_LH_CROSSFIT_NOTE: Final[str] = (
    "The cross-fitted bootstrap interval is experimental: the full-refit bootstrap reads an SE "
    "ratio of 1.17 to 1.33 here, and six of the Wald rows lose their gate below twice "
    "n_kappa."
)
_LH_MSM_NOTE: Final[str] = (
    "Both coefficients are gated at n = 96,000, which is at least twice the n_kappa of the "
    "intercept (94,226) and of the duration (50,908). The MSM fit runs no bootstrap."
)
_LH_SDR_BAND_NOTE: Final[str] = "The SDR bootstrap band is experimental and gates no row."
_LH_NO_PRIMARY_NOTE: Final[str] = (
    "The study fits this setting in its property cells only, so no BCa row gates it and the "
    "Wald interval rests on the calibration cells."
)
_LH_LEARNED_NOTE: Final[str] = (
    "The cell is the control of a necessity family, which learns the mechanism of the third arm "
    "and is biased by design. No cell measured an estimate of this row, so each reads "
    "experimental."
)


def _long_horizon_rows() -> tuple[SupportRow, ...]:
    """The rows of the three long-horizon studies (X39): ``G46``.

    One row for each estimator, decision count, arm count, splitting and working model that a
    primary scenario covers. The row ids read ``G46.tmle.<name>`` and ``G46.sdr.<name>``.

    Every row licenses ``point``. It licenses ``wald`` when the study gates a Wald row of a
    member scenario, or an ``interval_calibration`` cell of the row's setting. It licenses
    ``bootstrap_bca`` when the study gates a BCa row of a member scenario. The study gates BCa
    only where the Wald row is not gated (n below twice n_kappa). The six rows whose gated BCa
    rows all use plans without a known stochastic node license BCa for those plans only
    (``kind_families``). The row grain checks neither n nor the quantity, so each row states
    its gated n and that limit in its first note. The cross-fitted rows and every SDR row
    license no bootstrap band: the cross-fitted bootstrap is experimental (X20), and the SDR
    bootstrap band is experimental. A row licenses ``band`` when the study gates the Wald-curve
    band of its setting (``binary_k5``) and ``bootstrap_band`` when it gates the studentized
    sup-t band at B = 199 (``categorical_k5``).
    """
    tmle2 = ("long-horizon-ltmle", "tmle", 2)
    tmle3 = ("long-horizon-categorical-ltmle", "tmle", 3)
    sdr2 = ("long-horizon-sdr", "sdr", 2)
    sdr3 = ("long-horizon-sdr", "sdr", 3)
    #: name, study, decisions, folds, msm, learned, kinds, stochastic, cells, limits
    declared: tuple[
        tuple[
            str,
            tuple[str, str, int],
            int,
            int,
            bool,
            bool,
            frozenset[Kind],
            bool,
            tuple[str, ...],
            tuple[str, ...],
        ],
        ...,
    ] = (
        ("binary_k3", tmle2, 3, 1, False, False, _LH_BCA, True, ("binary_k3",), ()),
        ("binary_k4", tmle2, 4, 1, False, False, _LH_BCA, True, ("binary_k4",), ()),
        ("binary_k5", tmle2, 5, 1, False, False, _LH_BAND, True, ("binary_k5",), ()),
        (
            "binary_k5_msm",
            tmle2,
            5,
            1,
            True,
            False,
            _LONG_WALD,
            False,
            ("binary_k5_msm",),
            (_LH_MSM_NOTE,),
        ),
        (
            "categorical_k3",
            tmle3,
            3,
            1,
            False,
            False,
            _LH_BCA,
            True,
            ("categorical_k3",),
            (),
        ),
        (
            "categorical_k4",
            tmle3,
            4,
            1,
            False,
            False,
            _LH_BCA,
            True,
            ("categorical_k4", "categorical_k4_high", "categorical_k4_static"),
            (),
        ),
        (
            "categorical_k5",
            tmle3,
            5,
            1,
            False,
            False,
            _LH_BOOT_BAND,
            True,
            (
                "categorical_k5",
                "categorical_k5_mix",
                "categorical_k5_static",
                "categorical_k5_switch",
                "categorical_k5_high",
            ),
            (),
        ),
        (
            "categorical_k5_crossfit",
            tmle3,
            5,
            5,
            False,
            False,
            _LONG_WALD,
            True,
            ("categorical_k5_crossfit",),
            (_LH_CROSSFIT_NOTE,),
        ),
        (
            "sdr_binary_k3",
            sdr2,
            3,
            1,
            False,
            False,
            _LH_BCA,
            True,
            ("sdr_binary_k3",),
            (),
        ),
        (
            "sdr_binary_k4",
            sdr2,
            4,
            1,
            False,
            False,
            _LH_BCA,
            True,
            ("sdr_binary_k4",),
            (),
        ),
        (
            "sdr_binary_k5",
            sdr2,
            5,
            1,
            False,
            False,
            _LH_BCA,
            True,
            ("sdr_binary_k5",),
            (),
        ),
        (
            "sdr_categorical_k5",
            sdr3,
            5,
            1,
            False,
            False,
            _LH_BCA,
            True,
            (
                "sdr_categorical_k5",
                "sdr_categorical_k5_mix",
                "sdr_categorical_k5_static",
                "sdr_categorical_k5_switch",
                "sdr_categorical_k5_high",
                "sdr_policy_k5",
                "sdr_policy_k5_mix",
                "sdr_policy_k5_taper",
            ),
            (_LH_SWITCH_LIMIT, _LH_SDR_BAND_NOTE),
        ),
        (
            "sdr_categorical_k5_crossfit",
            sdr3,
            5,
            5,
            False,
            False,
            _LONG_WALD,
            True,
            ("sdr_categorical_k5_crossfit",),
            (_LH_CROSSFIT_NOTE,),
        ),
        (
            "sdr_categorical_k3",
            sdr3,
            3,
            1,
            False,
            False,
            _LONG_WALD,
            True,
            ("interval_calibration/categorical_respond_vs_ref__k3__known_mechanism",),
            (_LH_NO_PRIMARY_NOTE,),
        ),
        (
            "sdr_categorical_k4",
            sdr3,
            4,
            1,
            False,
            False,
            _LONG_WALD,
            True,
            (
                "interval_calibration/categorical_respond_vs_ref__k4__known_mechanism",
                "root_n_and_efficiency/respond_vs_ref__k4__n_4000",
            ),
            (_LH_NO_PRIMARY_NOTE,),
        ),
        (
            "categorical_k5_learned",
            tmle3,
            5,
            1,
            False,
            True,
            frozenset({"point"}),
            True,
            ("categorical_probability_necessity/third_arm__k5__binary_complement",),
            (_LH_LEARNED_NOTE,),
        ),
        (
            "sdr_categorical_k5_learned",
            sdr3,
            5,
            1,
            False,
            True,
            frozenset({"point"}),
            True,
            ("categorical_probability_necessity/third_arm__k5__binary_complement",),
            (_LH_LEARNED_NOTE,),
        ),
    )
    rows: list[SupportRow] = []
    for name, (
        slug,
        engine,
        arms,
    ), nodes, folds, msm, learned, kinds, stochastic, cells, limits in declared:
        roles = ("censoring",) if learned else ("treatment", "censoring")
        if name in _LH_GATED_N:
            wald, bca = _LH_GATED_N[name]
            limits = (_lh_note(wald, bca, static_bca=name in _LH_STATIC_BCA_ROWS), *limits)
        rows.append(
            long_row(
                f"G46.{engine}.{name}",
                [slug],
                regimens=("static", "stochastic") if stochastic else ("static",),
                msm=msm,
                treatment=tuple(str(arms) for _ in range(nodes)),
                splitting=("cross_fitted",) if folds > 1 else ("in_sample",),
                qualifiers=[f"known_{role}@{k}" for role in roles for k in range(1, nodes + 1)],
                engine=engine,
                kinds=kinds,
                cells=cells,
                limits=limits,
                kind_families=(
                    {"bootstrap_bca": _LH_STATIC_BCA_FAMILIES}
                    if name in _LH_STATIC_BCA_ROWS
                    else None
                ),
            )
        )
    return tuple(rows)


#: The longitudinal rows: ``LTMLE`` (``G01`` to ``G21``, ``G27``), ``SDR`` (``G23`` to ``G26``),
#: the sequential baselines (``G28``), the parametric g-formula (``G29``), repeated-outcome
#: ``IPSI`` (``G37``), the continuous-dose price and tuned-cap rows (``G39`` to ``G41``), the
#: structural nested mean model (``G42``), the categorical tilt (``G43``) and the long-horizon
#: studies of ``LTMLE`` and ``SDR`` at three to five decisions (``G46``) and the learned regimens
#: at two and three nodes (``G47``, ``G47.three_node``), the eliminated competing event
#: (``G48``), separable effects (``G49``),
#: collaborative TMLE of a risk curve (``G50``), the drift-corrected survival TMLE (``G51``),
#: the working model over the hazard curve (``G60``), a modified treatment policy on the
#: hazard path (``G61``), hazards with a treatment at several nodes (``G62``) and hazards with
#: covariates after baseline, on a held design and beside a treatment at several nodes
#: (``G63``).
#:
def _learned_regimen_rows() -> tuple[SupportRow, ...]:
    """The learned regimens of ``learned-regimen-ltmle`` (X11 (b), X11 PR K): ``G47`` at two nodes,
    and of ``learned-regimen-ltmle-three-node`` (X11 (b2)(1)): ``G47.three_node`` at three.

    The row keys the regimen kind ``learned`` on the cross-fitted censored two-node fit with
    every option at its default. It was added because every declared verdict passed: the
    primary tests (bias leg, coverage floor, SE sanity), ``interval_calibration`` (the positive
    and both controls), ``conservative_coverage`` (the positive and its control),
    ``targeting_necessity`` (both labels) and ``fold_locality``. The numbers are the committed
    results (``tests/canonical/learned_regimen_ltmle``). ``G47.three_node`` was added on the same
    rule, every declared verdict of the three-node study passing, and its numbers are that
    study's committed results (``tests/canonical/learned_regimen_ltmle_three_node``). Its evidence
    also holds ``learned-regimen-ltmle-three-node-adaptive``, the same fit with every nuisance a
    data-adaptive sieve, added on the same rule (its primary tests and ``interval_calibration``,
    the positive and both controls, passing); its numbers are that study's committed results
    (``tests/canonical/learned_regimen_ltmle_three_node_adaptive``).
    """
    return (
        long_row(
            "G47",
            ["learned-regimen-ltmle"],
            regimens=("learned",),
            splitting=("cross_fitted",),
            cells=["two_node", "squared_w1"],
            # Roadmap: X11.
            limits=[
                "The interval targets the stacked value of the fit's own learned rule pairs, "
                "sum_v (n_v / n) Psi_{d_nv}(P_0), not the value of the optimal pair.",
                "The study measures one law at n = 2,000 with ten folds, two binary treatment "
                "nodes, censoring at each node and an end-of-study binary outcome. Neither n nor "
                "the fold count is in the key, so another n, another fold count or another law "
                "reads supported and rests on the theory alone.",
                "The treatment and censoring models are correct main-terms logistic models in "
                "every cell, and coverage rests on them: the curve omits the treatment "
                "mechanism's term and is conservative when they are correct. The node-2 learner "
                "is a correct model of each stratum in the Q-learning that learns the rules. "
                "The estimator's own outcome regressions pool the followers' strata with no "
                "treatment column, so the logistic and the cubic node-1 learner are "
                "approximations there. A misspecified treatment or censoring model is not "
                "measured.",
                "The primary cell reads coverage 0.954 and SE ratio 1.017 (1,200 draws). The "
                "calibration positive reads SE ratio 0.979 (99% interval 0.960 to 0.998) and "
                "coverage 0.939 (9,200 draws), and its controls read SE ratios 0.783 and 0.702.",
                "A misspecified node-1 learner on (W1^2, W2), with g correct, claims coverage "
                "only: coverage 0.940 over 2,400 draws, against a control at 0.865.",
                "Targeting removes the plug-in's bias for that misspecified node-1 learner (a "
                "limit bias, untargeted bias 0.060) and for the declared learners (a "
                "finite-sample bias at n = 2,000 whose limit is about 0, untargeted bias 0.016).",
                "A learner whose limit rule has no margin gives a non-regular target, and its "
                "interval under-covers; no cell measures that regime. The fold-locality control "
                "(rules learned on the rows that evaluate them) reads bias 0.090, so the "
                "instrument resolves in-sample rule learning.",
                "A continuous outcome with q_bounds=, declared node bounds, ratio_trim=, an "
                "uncensored panel and a known mechanism are keyed apart and read experimental; a "
                "stopping rule is keyed apart and reads experimental. More than two "
                "nodes are keyed apart (G47.three_node at three); repeats above 1, n_folds=1, "
                "weights and clusters refuse. "
                "No comparator: "
                "no maintained package fits a learned two-node regimen by cross-validated TMLE.",
            ],
        ),
        long_row(
            "G47.three_node",
            ["learned-regimen-ltmle-three-node", "learned-regimen-ltmle-three-node-adaptive"],
            regimens=("learned",),
            splitting=("cross_fitted",),
            treatment=("2", "2", "2"),
            cells=["three_node", "squared_w1_three_node", "adaptive_three_node"],
            # Roadmap: X11 (b2)(1).
            limits=[
                "The interval targets the stacked value of the fit's own learned rule "
                "sequences, sum_v (n_v / n) Psi_{d_nv}(P_0), not the value of the optimal "
                "sequence.",
                "The study measures one law at n = 3,200 with ten folds, three binary treatment "
                "nodes, censoring at each node and an end-of-study binary outcome. Neither n nor "
                "the fold count is in the key, so another n, another fold count or another "
                "three-node law reads supported and rests on the theory alone. Four or more "
                "nodes match no row and read experimental.",
                "In the parent study's cells the treatment and censoring models are correct "
                "main-terms logistic models, and coverage rests on them: the curve omits the "
                "treatment mechanism's term and is conservative when they are correct. A "
                "misspecified treatment or censoring model is not measured. The rules were "
                "learned with a cubic basis at nodes 1 and 2 and a logistic regression at node "
                "3; these are the learners the pass was measured with, not a claim about any "
                "other learner.",
                "The adaptive study fits every nuisance with a sieve whose basis grows with the "
                "fitting rows: a logistic sieve (splines in W1, binary main terms and pairwise "
                "products) for the node-3 regression and the treatment and censoring models, a "
                "ridge sieve (splines in W1 crossed with the binary products) at nodes 1 and 2. "
                "The logistic sieve's class contains the law's treatment and censoring "
                "mechanisms, so its error is near-parametric with a larger constant: the median "
                "log error of the cumulative treatment-and-censoring weight is 0.040, 0.089 and "
                "0.142 at nodes 1 to 3, against 0.024, 0.052 and 0.077 for the correct "
                "parametric models. The estimator's own outcome regressions are approximations "
                "there, since their targets jump where the fold rules switch. Its calibration "
                "positive reads SE ratio 0.966 (99% interval 0.947 to 0.986) and coverage 0.946 "
                "(8,400 draws); the reported interval holds the truth above it on 3.3% of draws "
                "and below it on 2.1%, and the identity-scale Wald interval would cover 0.940 "
                "(2.1% above, 3.9% below). Its primary cell reads coverage 0.953 and SE ratio "
                "1.026 (1,200 draws), and the calibration controls read SE ratios 0.773 and "
                "0.734. These are the learners the pass was measured with: the interval is not "
                "shown calibrated for adaptive learners in general, and a treatment or censoring "
                "learner that is not a likelihood sieve over a class holding the truth (a forest "
                "or a booster) was not measured.",
                "The primary cell reads coverage 0.943 and SE ratio 0.997 (1,200 draws). The "
                "calibration positive reads SE ratio 1.000 (99% interval 0.978 to 1.022) and "
                "coverage 0.954 (7,200 draws), and its controls read SE ratios 0.800 and 0.734.",
                "Every fit raises SparseInfluenceWarning (Kish size about 25 to 60 at n = "
                "3,200; influence-curve kurtosis about 90 and skewness about -8). The validated "
                "interval is the reported range-logit one; an identity-scale or one-sided use "
                "of the SE is not covered. The calibration positive misses below on 2.6% and "
                "above on 2.0% of draws; the identity-scale Wald interval would miss on 1.4% and "
                "4.0%. The SE x 0.80 controls read the symmetric Wald interval.",
                "A misspecified pseudo-outcome learner on (W1^2, W2) at nodes 1 and 2, with g "
                "correct, claims coverage only: coverage 0.943 over 4,800 draws, against a "
                "control at 0.871.",
                "Targeting removes the plug-in's bias for that misspecified learner (a limit "
                "bias, untargeted bias 0.114) and for the declared learners (a finite-sample "
                "bias at n = 3,200, untargeted bias 0.017).",
                "A learner whose limit rule has no margin gives a non-regular target, and its "
                "interval under-covers; no cell measures that regime. The fold-locality control "
                "(rules learned on the rows that evaluate them) reads bias 0.120, so the "
                "instrument resolves in-sample rule learning.",
                "The compositions keyed apart at two nodes are keyed apart here too and read "
                "experimental or refuse alike. No comparator: no maintained package fits a "
                "learned multi-node regimen by cross-validated TMLE.",
            ],
        ),
    )


def _eliminated_rows() -> tuple[SupportRow, ...]:
    """The eliminated competing event of ``eliminated-competing-events`` (X91 part A): ``G48``.

    A fit with ``eliminate=`` keys the missing axis ``("censoring", "eliminated")``. The rows
    were added because every declared verdict passed: 31 of 31 primary tests and all ten
    property cells (``double_robustness`` and ``interval_calibration`` with its controls), with
    no failed fit. The numbers are the committed results
    (``tests/canonical/eliminated_competing_events``).
    """
    slug = ["eliminated-competing-events"]
    shared = (
        "Every nuisance in the study is a saturated cell mean on a discrete law, n = 16,000, so "
        "a flexible learner, a continuous covariate and another n rest on the theory alone. "
        "One prevented cause and one remaining cause; no weights, clusters or comparator (R "
        "lmtp with a composite censoring column is the matching implementation, and its runs "
        "are pending)."
    )
    return (
        long_row(
            "G48.in_sample",
            slug,
            outcome_kind="survival",
            missing=("censoring", "eliminated"),
            cells=["ltmle_time_varying", "tv_rule_t2", "tv_never_t2", "ltmle_always_t2"],
            limits=[
                "Two binary treatment nodes with a time-varying covariate, two static plans "
                "and a dynamic one, horizons 1 and 2. The primary rows read coverage 0.945 to "
                "0.951 over 2,800 draws; the calibration cell reads SE ratio 0.990 and coverage "
                "0.947 over 4,800 draws.",
                shared,
            ],
        ),
        long_row(
            "G48.cross_fitted",
            slug,
            outcome_kind="survival",
            missing=("censoring", "eliminated"),
            splitting=("cross_fitted",),
            cells=["ltmle_time_varying_crossfit"],
            limits=[
                "Two outer folds, with the prevented-cause factor fitted by the censoring "
                "learner's clone. The same law and estimands as G48.in_sample, coverage 0.945 to "
                "0.956 over 2,800 draws. No property cell reads the cross-fitted fit; at "
                "n = 16,000 its spread sits up to 1.32 times the efficient one while its "
                "reported SE tracks it (SE ratio 0.949 to 1.033).",
                shared,
            ],
        ),
        long_row(
            "G48.hazard",
            slug,
            outcome_kind="survival",
            missing=("censoring", "eliminated"),
            held=True,
            treatment=("3",) * 3,
            survival_model="hazard",
            cells=["hazard_held_baseline", "hb_a1_t2", "hb_a2_t1", "hazard_a1_t3"],
            limits=[
                "A three-level baseline treatment held over three nodes, horizons 1 to 3. At "
                "t = 3 the influence curve rests on Kish sizes near 30 to 60 and the fit warns "
                "SparseInfluenceWarning. The primary rows read coverage 0.938 to 0.953 over 2,800 "
                "draws, and the calibration cell at t = 3 reads SE ratio 0.992 and "
                "coverage 0.945 over 4,800 draws.",
                shared,
            ],
        ),
    )


def _separable_rows() -> tuple[SupportRow, ...]:
    """Separable effects on hazard ``LTMLE`` of ``separable-effects`` (X91 part D): ``G49``.

    A fit with a ``Separable`` regimen keys the regimen kind ``separable``, beside its static
    arms, which the factor-wise engine also targets, and the position of the cause it counts
    first among the data's causes, so a fit that counts the other cause first matches no row.
    The rows were added because every
    declared verdict passed: 82 of 82 primary tests and all ten property cells
    (``double_robustness`` and ``interval_calibration`` with its controls), with no failed fit.
    The numbers are the committed results (``tests/canonical/separable_effects``).
    """
    slug = ["separable-effects"]
    shared = (
        "A binary baseline covariate, a three-level baseline treatment held over three nodes, "
        "censoring, and relapse and death listed in that order with death counted first; "
        "horizons 1 to 3. A fit that counts the first-listed cause first is not covered. "
        "Every nuisance is a saturated cell mean, n = 16,000, so a flexible learner, a "
        "continuous covariate and another n rest on the theory alone. Two causes, baseline "
        "covariates only; no weights, clusters or comparator (none was located)."
    )
    common: dict[str, Any] = {
        "outcome_kind": "competing",
        "regimens": ("separable", "static"),
        "held": True,
        "treatment": ("3",) * 3,
        "survival_model": "hazard",
        "targeting": "one_step",
        # The study lists relapse then death and counts death first.
        "qualifiers": ("separable_first_cause_2",),
    }
    return (
        long_row(
            "G49.in_sample",
            slug,
            cells=["in_sample", "sep10_relapse_t3", "in_sample_sde_relapse_t3"],
            limits=[
                "Two static and two separable arms, 41 risks and contrasts. The primary rows "
                "read coverage 0.945 to 0.954 over 8,400 draws; the separable direct effect's "
                "calibration cell reads SE ratio 0.998 and coverage 0.952 over 4,400 draws. The "
                "robustness cells measure the factor engine with the exact mechanism and one "
                "wrong hazard at a time.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G49.cross_fitted",
            slug,
            splitting=("cross_fitted",),
            cells=["cross_fitted", "cross_fitted_sep01_death_t3"],
            limits=[
                "Two outer folds. The primary rows read coverage 0.948 to 0.955 over 8,400 "
                "draws, and the calibration cell reads SE ratio 0.990 and coverage 0.945 over "
                "4,400 draws. In 2.0% of the fits the targeting stopped short of tol at a "
                "relative score near 1e-3 and warned; those fits are kept in every row.",
                shared,
            ],
            **common,
        ),
    )


def _survival_ctmle_rows() -> tuple[SupportRow, ...]:
    """Collaborative TMLE of a risk curve of ``survival-ctmle`` (X91 part B): ``G50``.

    ``SurvivalCTMLE`` records the engine ``("collaborative_tmle", "greedy")`` on the hazard
    ``LTMLE`` key, with a two-level baseline treatment held over the two nodes and pooled hazard
    and censoring regressions. Every estimate takes the ``working_mechanism_plugin`` status, so
    the rows license the point alone (F18). They were added because every declared verdict
    passed: 14 of 14 bias tests, the RMSE comparison against the full treatment model at OR 15,
    and no failed fit. The study publishes under ``reporting`` because it declares no property
    cell. The numbers are the committed results (``tests/canonical/survival_ctmle``).
    """
    slug = ["survival-ctmle"]
    shared = (
        "The laws of Stitelman and van der Laan (2010), Sections 12 to 14: five clipped "
        "correlated normal covariates, a binary baseline treatment, light censoring (about 4.7% "
        "per interval), two grid times and the risk at t = 2. The outcome model is a correct "
        "main-term GLM with hazard_pooling='pooled' in every cell, and the candidates are the "
        "paper's main-term logistic models. A misspecified outcome model is reported only: in "
        "scenario 2 the risk difference then reads a standardized bias of -0.98 at OR 10. "
        "Another law, learner or n rests on the paper alone. No comparator: no maintained "
        "package fits this construction."
    )
    common: dict[str, Any] = {
        "outcome_kind": "survival",
        "engine": ("collaborative_tmle", "greedy"),
        "held": True,
        "survival_model": "hazard",
        "hazard_pooling": "pooled",
        "kinds": _POINT,
    }
    return (
        long_row(
            "G50.in_sample",
            slug,
            cells=[
                "or1_qcorrect",
                "or10_qcorrect",
                "or15_qcorrect",
                "s2_or10_qcorrect",
                "s2_or15_qcorrect",
                "or15_qcorrect_n2000",
            ],
            limits=[
                "Points only: the plug-in interval is withheld (F18). Six in-sample cells at "
                "OR 1, 10 and 15, scenario 2 and n = 2,000; the standardized bias of the risk of "
                "arm 1 and of the risk difference stays within 0.075 over 1,600 draws each, and "
                "the RMSE of the risk of arm 1 at OR 15 is 0.54 times that of hazard LTMLE with "
                "the full treatment model.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G50.cross_fitted",
            slug,
            splitting=("cross_fitted",),
            cells=["or10_qcorrect_crossfit"],
            limits=[
                "Points only: the plug-in interval is withheld (F18). Two outer folds for the "
                "initial outcome fit at OR 10; the standardized bias reads 0.047 for the risk of "
                "arm 1 and -0.010 for the risk difference over 1,600 draws.",
                shared,
            ],
            **common,
        ),
    )


def _survival_dr_tmle_rows() -> tuple[SupportRow, ...]:
    """The drift-corrected survival TMLE of ``survival-dr-tmle`` (X91 part F): ``G51``.

    ``SurvivalDRTMLE`` records the engine ``("drtmle", "univariate")`` on the hazard ``LTMLE``
    key, with a two-level baseline treatment held over the five nodes.  The rows were added
    because every declared verdict passed: 18 of 18 primary tests and all six property cells
    (``double_robustness`` and ``interval_calibration`` with its controls), with no failed fit.
    The numbers are the committed results (``tests/canonical/survival_dr_tmle``).

    ``guard=()`` runs hazard ``LTMLE``.  It reads ``G51.declared`` when the treatment and every
    censoring factor are declared, where the correction subtracts nothing and the study scored
    both fits.  With any factor estimated it takes the hazard ``LTMLE`` key and leaves ``G51``.
    """
    slug = ["survival-dr-tmle"]
    shared = (
        "Law L-S: two normal covariates, a binary baseline treatment, censoring and five grid "
        "times, the risk at t = 5. Per-node logistic models, ten outer folds, n = 1,000 to "
        "16,000; another law, a flexible learner or an in-sample fit rests on the theory alone "
        "(an in-sample gradient-boosting mechanism read a standardized bias near -4). One event "
        "type, baseline covariates only; no weights, clusters or comparator (none was located)."
    )
    common: dict[str, Any] = {
        "outcome_kind": "survival",
        "engine": ("drtmle", "univariate"),
        "held": True,
        "treatment": ("2",) * 5,
        "survival_model": "hazard",
        "splitting": ("cross_fitted",),
    }
    return (
        long_row(
            "G51.estimated",
            slug,
            cells=["both_1k", "both_4k", "both_16k", "a1_t5", "both_rd"],
            limits=[
                "Every nuisance estimated. The primary rows read coverage 0.942 to 0.953 over "
                "6,000 draws per size, and the risk difference's calibration cell reads SE ratio "
                "0.995 and coverage 0.946 over 3,600 draws. The drift loop stops at max_iter in "
                "10.7% of the fits at n = 1,000 and 2.8% at 16,000, with a warning; those fits are "
                "kept in every row.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G51.declared",
            slug,
            qualifiers=(
                "known_treatment@1",
                "known_censoring@2",
                "known_censoring@3",
                "known_censoring@4",
                "known_censoring@5",
            ),
            cells=["known_1k", "known_4k", "known_16k"],
            limits=[
                "The treatment and retention probabilities declared on a randomized law, with "
                "the hazard model wrong. The arm rows read coverage 0.946 to 0.955 over 6,000 "
                "draws per size. With every factor declared the correction subtracts nothing and "
                "the fit solves the score equation of hazard LTMLE, so a fit with guard=() reads "
                "this row too.",
                shared,
            ],
            **common,
        ),
    )


def _hazard_msm_rows() -> tuple[SupportRow, ...]:
    """The working model over the hazard curve of ``hazard-msm`` (X70 part (d)): ``G60``.

    ``LTMLE(msm=..., survival_model="hazard", targeting="one_step")`` keys ``msm`` on the hazard
    ``LTMLE`` key, with a two-level baseline treatment held over the visits.  The rows were added
    because every declared verdict passed: 12 of 12 primary tests and 51 of 51 property cells
    with a verdict (calibration with its controls, the simultaneous band, robustness on both
    laws, targeting necessity, the root-n rate and power), with no failed fit.  The numbers are
    the committed results (``tests/canonical/hazard_msm``).
    """
    slug = ["hazard-msm"]
    shared = (
        "Finite laws with W1 binary and W2 on four levels, a logistic arm and visit dropout, "
        "and logistic pseudo-hazards with an a x W1 term; the logit working model "
        "(1, a, t, a W1) with uniform cell weights and V = W1, and one identity-link "
        "coefficient. Correctly specified low-dimensional logistic learners at n = 2,000, one "
        "fold; a wrong hazard learner or wrong mechanisms only in the robustness cells. A "
        "flexible learner, a weight that varies with V or the cell, cross-fitting, observation "
        "weights or clusters rest on the exact-law tests alone. No comparator: no maintained "
        "package targets these coefficient scores."
    )
    common: dict[str, Any] = {
        "held": True,
        "msm": True,
        "survival_model": "hazard",
        "targeting": "one_step",
    }
    return (
        long_row(
            "G60.survival",
            slug,
            outcome_kind="survival",
            treatment=("2",) * 5,
            kinds=_LONG_BAND,
            cells=["survival"],
            limits=[
                "One event type over five visits. The primary rows read coverage 0.948 to 0.954 "
                "over 2,400 draws, the calibration cells SE ratio 0.988 to 1.014 over 5,200, and "
                "the max-t band over the four coefficients joint coverage 0.946.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G60.competing",
            slug,
            outcome_kind="competing",
            treatment=("2",) * 4,
            cells=["competing"],
            limits=[
                "Relapse and death over four visits, each cause with its own projection. The "
                "primary rows read coverage 0.940 to 0.956 over 2,400 draws; no band is "
                "validated on this law.",
                shared,
            ],
            **common,
        ),
    )


def _hazard_mtp_rows() -> tuple[SupportRow, ...]:
    """A modified treatment policy on the hazard path of ``hazard-mtp`` (X70 part (c)): ``G61``.

    ``LTMLE`` with a modified treatment policy at the baseline decision, ``survival_model=
    "hazard"`` and ``targeting="one_step"`` keys ``mtp`` on the hazard ``LTMLE`` key, with the
    baseline treatment held over the visits (a vector treatment has one visit).  The rows were
    added because every declared verdict passed: 48 of 48 primary tests and 41 of 41 property
    cells with a verdict (calibration with its controls on every ratio route, the simultaneous
    band on two laws, robustness on every route, targeting necessity, the root-n rate and
    power), with no failed fit.  The numbers are the committed results
    (``tests/canonical/hazard_mtp``).
    """
    slug = ["hazard-mtp"]
    shared = (
        "Finite laws with W1 binary and W2 on four levels, a logistic visit hazard and "
        "dropout, one cause, and a deterministic policy that the natural course is compared "
        "against. Correctly specified low-dimensional learners at n = 2,000; a wrong hazard "
        "learner or wrong mechanisms only in the robustness cells. A flexible learner, a "
        "stochastic policy, held cells, observation weights or clusters rest on the exact-law "
        "tests alone. No comparator: no maintained package targets these hazards under a "
        "policy."
    )
    common: dict[str, Any] = {
        "outcome_kind": "survival",
        "regimens": ("mtp",),
        "survival_model": "hazard",
        "targeting": "one_step",
    }
    continuous = ("continuous",) * 5
    return (
        long_row(
            "G61.levels",
            slug,
            held=True,
            treatment=("6",) * 5,
            kinds=_LONG_BAND,
            cells=["levels"],
            limits=[
                "A dose on six levels over five visits, moved up one level. The primary rows "
                "read coverage 0.941 to 0.959 over 2,400 draws, the calibration cells SE ratio "
                "1.005 and 1.018 over 4,400, and the max-t band over both curves joint "
                "coverage 0.951.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G61.density",
            slug,
            held=True,
            treatment=continuous,
            kinds=_LONG_BAND,
            cells=["gaussian_density", "untruncated_density"],
            # GaussianDoseHazard: a correctly specified Gaussian location model.
            density_learner_family="donsker",
            limits=[
                "A Gaussian dose over five visits, truncated to [0, 5.5] and shifted by one with "
                "the cap at 5.5, its ratio from the binned density at oracle_bins(n) bins. The "
                "primary rows read coverage 0.944 to 0.956 over 2,400 draws, the calibration "
                "cells SE ratio 0.997 and 1.000 over 4,400, and the band joint coverage 0.950. "
                "On an untruncated dose with an uncapped shift the quantile tail bins are wider "
                "than the shift; the route splits them, and the influence curve's gap from the "
                "efficient one halves from n = 2,000 to n = 20,000 (0.12, then 0.03 efficiency "
                "SDs on the contrast). Its calibration cells read SE ratio 1.006 and 0.976 with "
                "coverage 0.950 and 0.944 over 4,400 draws.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G61.classifier",
            slug,
            held=True,
            treatment=continuous,
            ratio="classifier",
            cells=["gaussian_classifier"],
            limits=[
                "A Gaussian dose over five visits shifted by one, its ratio from a logistic "
                "classifier. The primary rows read coverage 0.940 to 0.955 over 2,400 draws and "
                "the calibration cells SE ratio 0.995 and 1.016 over 4,400; no band is "
                "validated on this route.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G61.cross_fitted",
            slug,
            held=True,
            treatment=continuous,
            ratio="classifier",
            splitting=("cross_fitted",),
            cells=["gaussian_crossfit"],
            limits=[
                "The classifier route on five outer folds. The calibration cells read SE ratio "
                "1.000 and 1.006 over 4,400 draws, and the wrong-hazard cell a standardized "
                "bias of -0.069 over 1,600; no band is validated on this route.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G61.vector",
            slug,
            treatment=("mixed",),
            ratio="classifier",
            cells=["vector"],
            limits=[
                "A binary arm beside a Gaussian dose at one visit, the dose shifted by one and "
                "the arm kept, its ratio from a logistic classifier. The primary rows read "
                "coverage 0.940 to 0.954 over 2,400 draws and the calibration cells SE ratio "
                "0.980 and 0.996 over 4,400; a vector held over several visits cannot be "
                "declared.",
                shared,
            ],
            **common,
        ),
    )


def _known_sample_weights_long_rows() -> tuple[SupportRow, ...]:
    """A declared node mechanism read in the weighted sample on LTMLE (Fix-16): ``G64``.

    A ``"sample"`` node is an estimated factor of its own construction, so the fit keys with
    the ``tilted_mechanism`` qualifier and no known factor: the row covers that route only.
    The row was added because every declared verdict of
    ``known-mechanism-sample-weights`` passed (``tests/canonical/known_sample_weights``).
    """
    return (
        long_row(
            "G64",
            ["known-mechanism-sample-weights"],
            outcome=("gaussian", "bounded"),
            missing=("complete",),
            weighting="fixed",
            splitting=("cross_fitted",),
            qualifiers=["tilted_mechanism"],
            cells=[
                "interval_calibration/lw_n4000__correctly_specified",
                "sample_misspecified/lw_n4000",
            ],
            limits=[
                "One two-node law with a continuous outcome inside declared bounds, both "
                "treatment nodes declared, a weight that reads L0 and the first treatment, "
                "five-fold cross-fitting and correct linear node regressions and main-terms "
                "tilt classifiers, at n = 4,000. The calibration cell reads SE ratio 0.993 and "
                "coverage 0.952 over 4,000 draws; with the first node regression wrong the "
                "estimate stays unbiased and the interval over-covers (SE ratio 1.214). The "
                "weight tilts the first node only, so a tilt at a later node, censoring, and "
                "a flexible learner rest on the exact-law tests alone. No comparator.",
            ],
        ),
    )


#: The limit of every ``G67`` row (study ``replicate-weight-ltmle``, X2 S2).
_REPLICATE_LONG_LIMIT = (
    "One two-stage survey law with two binary treatment nodes, a binary time-varying covariate "
    "and a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480, design "
    "df 31), no censoring, in sample, correctly specified logistic node regressions and "
    "mechanisms, the always-treat and never-treat means and their difference. Every gated cell "
    "passed over 5,600 draws: the SE ratio's 99% interval inside [0.93, 1.07], the all-draw "
    "coverage's lower end above 0.90 at t on the design df, and bias equivalence. The refit "
    "BRR arm withheld 95 of 5,600 draws (quasi-separation of a half-sample), inside its "
    "allowance of 106. At two PSUs per stratum linearized JKn equals linearized BRR exactly, "
    "so JKn with three or more PSUs per stratum, Fay, the bootstrap, JK1, cross-fitting, "
    "censoring, survival and repeated outcomes, more nodes, SDR and IPSI rest on the exact-law "
    "tests alone. The rows read design df from REPLICATE_DF_FLOOR (15) up, set by the point "
    "study; S2 measured df 31 only, and the LTMLE refit has no floor of its own. Every row has "
    "fixed weights. No comparator: the R comparison is pending."
)


def _replicate_long_rows() -> tuple[SupportRow, ...]:
    """Replicate-weight variances of LTMLE (X2 S2): ``G67``.

    The rows key the route (``replicate_variance``) and the replicate type, in sample, with
    fixed weights and no censoring. No row names a learner class (X129): an (R) fit whose
    nuisances are not all parametric meets the refit's own refusal, and an in-sample (L) fit
    whose nuisances are not Donsker reads experimental through its qualifiers. The rows were
    added because every declared verdict of ``replicate-weight-ltmle`` passed: 3 of 3 primary
    tests and the 7 property rows of family ``replicate_variance``
    (``tests/canonical/replicate_weight_ltmle``).
    """
    return tuple(
        long_row(
            f"G67.{route}_in_sample_{kind.lower()}",
            ["replicate-weight-ltmle"],
            missing=("complete",),
            weighting="fixed",
            dependence="replicate",
            replicate=(kind, route),
            kinds=_LONG_T,
            cells=[f"replicate_variance/L31__{route}_{kind.lower()}"],
            limits=[_REPLICATE_LONG_LIMIT],
        )
        for route in ("linearized", "refit")
        for kind in ("BRR", "JKn")
    )


def _hazard_multinode_rows() -> tuple[SupportRow, ...]:
    """Hazards with a treatment at several nodes of ``hazard-multinode`` (X70 part (a)): ``G62``.

    ``LTMLE`` with ``survival_model="hazard"`` on a design whose binary treatment is decided at
    every node, with baseline covariates only, enumerates the treatment paths of its regimens as
    slots.  The key reads the unheld treatment axis.  The regimen rows name
    ``targeting="iterative"``: the study's one-step walk over regimen curves is a reported,
    ungated family, so a one-step regimen fit matches no row.  The working model needs the
    one-step walk (H14).  The rows were added because every declared verdict passed: 51 of 51
    primary tests and 39 of 39 property cells with a verdict (calibration with its controls on
    three fit labels, the simultaneous band on two laws, robustness with an all-wrong control
    and a node-only hazard learner, targeting necessity, the root-n rate and power).  Four fits that
    held a prefix cell were recorded as lost replicates, inside the failure bound.  The numbers
    are the committed results (``tests/canonical/hazard_multinode``).
    """
    slug = ["hazard-multinode"]
    shared = (
        "Finite laws with W1 binary and W2 on four levels, a binary treatment at every node "
        "logistic in W and the previous arm, dropout and a logistic event hazard in W and the "
        "last two arms, one cause. Correctly specified low-dimensional logistic learners at "
        "n = 2,000, one fold, g_bounds = 1e-3; a wrong hazard learner, a node-only hazard "
        "learner or wrong mechanisms only in the robustness cells. Cross-fitting, competing "
        "causes, more than two treatment levels, observation weights, clusters, node_bounds, a "
        "flexible learner and the one-step walk over regimen curves rest on "
        "tests/unit/test_hazard_multinode.py. A fit that holds a prefix cell reports no "
        "interval. No comparator: no maintained package targets discrete-time hazards over "
        "treatment paths."
    )
    common: dict[str, Any] = {"outcome_kind": "survival", "survival_model": "hazard"}
    return (
        long_row(
            "G62.three_node",
            slug,
            regimens=("static", "stochastic"),
            treatment=("2",) * 3,
            targeting="iterative",
            kinds=_LONG_BAND,
            cells=["base_contrast", "base_rule", "base_policy", "base_stay"],
            limits=[
                "Three nodes, regimens always, never, a known rule of W, a known policy that "
                "reads the previous arm, and a draw at node 1 then kept. The primary rows read "
                "coverage 0.934 to 0.955 over 2,400 draws, the calibration cells SE ratio 0.993 "
                "to 1.004 over 5,198, and the max-t band over every risk and contrast joint "
                "coverage 0.941.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G62.four_node",
            slug,
            regimens=("static", "stochastic"),
            treatment=("2",) * 4,
            targeting="iterative",
            kinds=_LONG_BAND,
            cells=["four_contrast", "four_policy"],
            limits=[
                "Four nodes, regimens always, never and a known policy over 16 paths. The "
                "primary rows read coverage 0.940 to 0.961 over 2,400 draws, the calibration "
                "cells SE ratio 0.985 and 0.999 over 5,200, and the max-t band over every risk "
                "and contrast joint coverage 0.948.",
                shared,
            ],
            **common,
        ),
        long_row(
            "G62.msm",
            slug,
            msm=True,
            treatment=("2",) * 3,
            targeting="one_step",
            cells=["msm_dose", "msm_dose_W1"],
            limits=[
                "The logit working model (1, d, t, d W1) over the eight static paths of the "
                "three-node law, with d the cumulative dose through t and uniform cell weights. "
                "The primary rows read coverage 0.947 to 0.954 over 2,400 draws and the "
                "calibration cells SE ratio 0.985 and 0.997 over 5,200; no band is validated "
                "on this fit.",
                shared,
            ],
            **common,
        ),
    )


def _hazard_time_varying_rows() -> tuple[SupportRow, ...]:
    """Hazards with covariates after baseline of ``hazard-time-varying`` (X70 (b1)): ``G63``.

    ``LTMLE`` with ``survival_model="hazard"`` and ``targeting="one_step"`` on a held design with
    a ``time_varying=`` block at a node after the first runs the backward pass of
    :mod:`cleverly.longitudinal.hazard_backward`, which the key marks ``later_covariates``.  The
    rows were added because every declared verdict passed: 54 of 54 primary tests and 34 of 34
    property cells with a verdict (calibration with its controls on four fit labels, the
    simultaneous band on two laws, robustness with an all-wrong control, targeting necessity,
    the root-n rate and power), with no failed or held fit.  The numbers are the committed results
    (``tests/canonical/hazard_time_varying``).
    """
    slug = ["hazard-time-varying"]
    shared = (
        "Evidence covers one scalar binary covariate per node after baseline on Markov laws "
        "(each factor at node k reads L_k only); a continuous, multivariate or non-Markov L_k "
        "rests on tests/unit/test_hazard_time_varying.py.",
        "Evidence covers targeting='one_step' with correctly specified or misspecified logistic "
        "and cell-mean learners at n = 2,000, without observation weights, clusters or "
        "node_bounds. No comparator: no maintained package targets discrete-time hazards with "
        "covariates after baseline by a backward pass.",
    )
    common: dict[str, Any] = {
        "held": True,
        "survival_model": "hazard",
        "targeting": "one_step",
        "later_covariates": True,
    }
    return (
        long_row(
            "G63.held.in_sample",
            slug,
            outcome_kind="survival",
            treatment=("2",) * 5,
            kinds=_LONG_BAND,
            cells=["one_cause_contrast", "one_cause_risk"],
            limits=[
                "One cause over five visits with dropout. The primary rows read coverage 0.935 "
                "to 0.953 over 2,400 draws, the calibration cells SE ratio 0.988 and 1.007 over "
                "4,800, and the max-t band over the curve joint coverage 0.944.",
                *shared,
                "Regimens: static arms only; a rule or known policy on a held design rests on "
                "the unit tests.",
            ],
            **common,
        ),
        long_row(
            "G63.held.competing",
            slug,
            outcome_kind="competing",
            treatment=("2",) * 4,
            kinds=_LONG_BAND,
            cells=["competing_contrast", "competing_risk"],
            limits=[
                "Two causes over four visits with dropout. The primary rows read coverage 0.938 "
                "to 0.953 over 2,400 draws, the calibration cells SE ratio 0.989 and 1.002 over "
                "4,800, and the max-t band over both causes' curves joint coverage 0.944.",
                *shared,
                "Regimens: static arms only, two causes.",
            ],
            **common,
        ),
        long_row(
            "G63.held.mtp",
            slug,
            outcome_kind="survival",
            regimens=("mtp",),
            treatment=("3",) * 5,
            cells=["three_arm_contrast", "three_arm_risk"],
            limits=[
                "A three-level treatment over five visits moved up one level at node 1, against "
                "the natural course. The primary rows read coverage 0.936 to 0.958 over 2,400 "
                "draws and the calibration cells SE ratio 0.991 and 1.005 over 4,800; no band is "
                "validated on this fit.",
                *shared,
                "Regimens: one modified treatment policy at node 1 on a three-level treatment, "
                "against the natural course.",
            ],
            **common,
        ),
        long_row(
            "G63.held.cross_fitted",
            slug,
            outcome_kind="survival",
            treatment=("2",) * 5,
            splitting=("cross_fitted",),
            cells=["crossfit_contrast", "crossfit_risk"],
            limits=[
                "The one-cause law on five outer folds. The calibration cells read SE ratio "
                "1.017 and 1.019 over 4,800 draws; no band is validated on this fit.",
                *shared,
                "Regimens: static arms only. The cross-fitted stitch has the same limit as the "
                "in-sample one under parametric learners, so it rests on the unit tests.",
            ],
            **common,
        ),
    )


def _hazard_time_varying_multinode_rows() -> tuple[SupportRow, ...]:
    """Covariates after baseline beside a treatment at several nodes (X70 (b2)): ``G63``.

    ``LTMLE`` with ``survival_model="hazard"`` and ``targeting="one_step"`` on a design with a
    binary treatment at each node and a ``time_varying=`` block at a node after the first runs
    the backward pass of :mod:`cleverly.longitudinal.hazard_backward` with each node evaluated at
    the observed history, which the key marks ``later_covariates`` on the unheld treatment axis.
    The rows were added because every declared verdict passed: 21 of 21 primary tests and 46 of
    46 property rows with a verdict (calibration with its controls on two fit labels, the
    simultaneous band, robustness with an all-wrong control, targeting necessity, the root-n
    rate and power).  One cross-fitted calibration fit was a recorded lost replicate, inside
    the failure bound.  The numbers are the committed results
    (``tests/canonical/hazard_time_varying_multinode``).
    """
    slug = ["hazard-time-varying-multinode"]
    shared = (
        "Evidence covers one finite law: three nodes, W1 binary and W2 on four levels, one "
        "scalar binary covariate per node after the first on a Markov law, a binary treatment "
        "at every node logistic in W1, the previous arm and L_k, dropout and a logistic event "
        "hazard in W, L_k and the last two arms, one cause. A continuous, multivariate or "
        "non-Markov L_k, competing causes and more than two treatment levels rest on "
        "tests/unit/test_hazard_time_varying_multinode.py.",
        "Evidence covers targeting='one_step' with correctly specified or misspecified logistic "
        "and cell-mean learners at n = 2,000, without observation weights, clusters, "
        "node_bounds, declared factors or markov_order. Regimens: always, never, a known rule "
        "of W1 and L_k, and a known policy that reads L_k and the previous arm. No "
        "comparator: no maintained package targets discrete-time hazards with covariates "
        "after baseline by a backward pass.",
    )
    common: dict[str, Any] = {
        "outcome_kind": "survival",
        "regimens": ("static", "stochastic"),
        "treatment": ("2",) * 3,
        "survival_model": "hazard",
        "targeting": "one_step",
        "later_covariates": True,
    }
    return (
        long_row(
            "G63.multinode.in_sample",
            slug,
            kinds=_LONG_BAND,
            cells=[
                "multinode_contrast",
                "multinode_rule",
                "multinode_policy",
                "multinode_risk",
                "multinode_curve",
            ],
            limits=[
                "The primary rows read coverage 0.936 to 0.959 over 2,400 draws, the "
                "calibration cells SE ratio 0.976 to 0.994 over 15,600, and the max-t band "
                "over all 21 risks and contrasts joint coverage 0.942.",
                *shared,
            ],
            **common,
        ),
        long_row(
            "G63.multinode.cross_fitted",
            slug,
            splitting=("cross_fitted",),
            cells=["crossfit_contrast", "crossfit_policy"],
            limits=[
                "The same law on five outer folds. The calibration cells read SE ratio 0.988 "
                "and 0.984 over 15,600 draws, one of them lost to a walk that stopped short; no "
                "band is validated on this fit.",
                *shared,
            ],
            **common,
        ),
    )


# The longitudinal rows of the X76 option studies, one function per part, each registered from
# its committed run: a declared stopping rule (G55), ratio_trim= (G56) and a Markov order (G57).
def _x76_stopping_long_rows() -> tuple[SupportRow, ...]:
    """A declared stopping rule on ``LTMLE`` (``G55``, study ``option-stopping-ltmle``).

    ``G55.<rule>.end_of_study`` is the key of ``G01``, whose walk is the per-node Newton
    fluctuation, so a one-step end-of-study walk under a rule matches no row (design review
    S2). ``G55.<rule>.survival`` is the key of ``G31.survival``, the one-step hazard walk.
    """
    slug = ["option-stopping-ltmle"]
    witness = {"scaled_var": "0.816", "sample_size": "0.248"}
    rows = []
    for rule, label in _RULE_LABELS.items():
        rows.append(
            long_row(
                f"G55.{rule}.end_of_study",
                slug,
                stopping=rule,
                kinds=_LONG_DERIVED,
                cells=[f"interval_calibration/l3_{label}_newton__widened"],
                limits=[
                    _RULE_INTERVAL_LIMIT,
                    _rule_newton_limit("1.3e-7"),
                    "Measured in sample at n = 2,000 on the canonical-ltmle censored two-node "
                    "law, for the ATE of the always and never regimens.",
                ],
            )
        )
        rows.append(
            long_row(
                f"G55.{rule}.survival",
                slug,
                outcome_kind="survival",
                held=True,
                treatment=("2",) * 5,
                survival_model="hazard",
                targeting="one_step",
                stopping=rule,
                kinds=_LONG_WALD,
                cells=[f"interval_calibration/l4_{label}_one_step__widened"],
                limits=[
                    _RULE_INTERVAL_LIMIT,
                    f"On the one-step hazard walk the rule binds: the residual reaches 0.01 SE "
                    f"on a share {witness[rule]} of draws (cell "
                    f"residual_witness/l4_{label}_one_step__witness). Where it binds hard the "
                    "plain interval of the arm-1 risk covers 0.874 and the widened one 0.979 "
                    "(cells residual_necessity).",
                    "Measured at n = 2,000 on the point-survival-curve five-visit law, for the "
                    "risk difference at visit 5. The simultaneous band under a rule is not "
                    "measured.",
                ],
            )
        )
    return tuple(rows)


#: The limit of every ``G56`` row (study ``option-ratio-trim``).
_TRIM_LIMIT = (
    "The trimmed point estimate is consistent when every iterated outcome regression is. "
    "The trim removes the double robustness on the trimmed share: with an outcome regression "
    "that ignores W the trimmed fit is biased by 1.90 SD for LTMLE and 2.43 SD for SDR, where "
    "the untrimmed fit is not (study option-ratio-trim, cells trim_necessity). Measured with "
    "LinearRegression outcome and pseudo-outcome regressions on a law where they are correct; "
    "the row covers any outcome learner, and the analyst checks that every iterated outcome "
    "regression is consistent. No interval is given (F30): the plug-in standard "
    "error is a diagnostic, 0.55 to 0.58 of the spread of the trimmed estimate, with "
    "coverage 0.72 to 0.73."
)


def _x76_trim_rows() -> tuple[SupportRow, ...]:
    """``ratio_trim=`` on ``LTMLE`` and ``SDR``: the point estimate (``G56``)."""
    slug = ["option-ratio-trim"]
    rows = []
    for engine, label in (("tmle", "ltmle"), ("sdr", "sdr")):
        for splitting, cell in (("in_sample", "in_sample"), ("cross_fitted", "stacked")):
            rows.append(
                long_row(
                    f"G56.{label}.{splitting}",
                    slug,
                    engine=engine,
                    splitting=(splitting,),
                    ratio_trim=True,
                    kinds=frozenset({"point"}),
                    cells=[f"trim_point/{label}_{cell}"],
                    limits=[_TRIM_LIMIT],
                )
            )
    return tuple(rows)


#: The limit of every ``G65`` row (study ``option-ratio-trim-hazard``).
_TRIM_HAZARD_LIMITS = (
    "The trimmed point estimate is consistent when every node's hazard regression is. The trim "
    "removes the double robustness on the trimmed share: with hazards that ignore W the "
    "always-treat fit trimmed at 0.95 is biased by 3.1 SD, on its exact limit, where the "
    "untrimmed fit is not (study option-ratio-trim-hazard, cells hazard_trim_necessity). "
    "Measured only with node-wise logistic hazard regressions on a law where they are correct; "
    "with any other hazard learner the claim holds only as far as that learner is consistent. "
    "No interval is given (F30): the plug-in standard error is a diagnostic, 0.38 to 0.43 of the "
    "spread of the trimmed estimate, with coverage 0.53 to 0.59.",
    "Measured at n = 2,000 on a three-node single-cause law with one baseline treatment, for "
    "the risk at node 3 under always-treat and a known policy that treats with probability "
    "0.7. The trim binds at node 1 only on that law; the cap at a later node rests on the "
    "hand-construction unit tests of tests/unit/test_longitudinal_ratio_trim_hazard.py and "
    "their node-1-only mutation control. Rule regimens, competing risks, node_bounds=, pooled "
    "hazards, a modified treatment policy, covariates after baseline and msm= are not "
    "measured under a trim.",
)


def _x80_trim_hazard_rows() -> tuple[SupportRow, ...]:
    """``ratio_trim=`` on the hazard ``LTMLE``: the point estimate (``G65``)."""
    slug = ["option-ratio-trim-hazard"]
    rows = []
    for targeting in ("iterative", "one_step"):
        for splitting, cell in (("in_sample", "in_sample"), ("cross_fitted", "stacked")):
            rows.append(
                long_row(
                    f"G65.{targeting}.{splitting}",
                    slug,
                    outcome_kind="survival",
                    regimens=("static", "stochastic"),
                    held=True,
                    treatment=("2",) * 3,
                    splitting=(splitting,),
                    survival_model="hazard",
                    targeting=targeting,
                    ratio_trim=True,
                    kinds=frozenset({"point"}),
                    cells=[
                        f"hazard_trim_point/{targeting}_{cell}_always",
                        f"hazard_trim_point/{targeting}_{cell}_policy",
                    ],
                    limits=list(_TRIM_HAZARD_LIMITS),
                )
            )
    return tuple(rows)


#: What both ``riesz-regimen`` rows state of the law the study measured (R1 plan 5.4).
_RIESZ_REGIMEN_LAW: Final[str] = (
    "Measured on one censored two-node law with a binary outcome and treatment, one baseline "
    "and one binary time-varying covariate, at n = 1,000 to 4,000 with ten outer folds, for "
    "the static regimens (1, 1) and (0, 0), a known dynamic rule, and the contrast of the two "
    "static regimens: bias at every size, and calibration at n = 2,000 on (1, 1), the dynamic "
    "rule and the contrast."
)


def _riesz_regimen_rows() -> tuple[SupportRow, ...]:
    """The ``riesz_tmle`` regimen rows of ``riesz-regimen`` (R1 plan 6.4): ``RZ04``, ``RZ05``.

    Each covers the cross-fitted, unweighted, unclustered censored two-node fit with one draw,
    the default covariate submodel and the logistic fluctuation, as
    :func:`cleverly._support.longitudinal_key` keys it with the Riesz options: ``RZ04`` the
    analytic representer, ``RZ05`` the direct one on the default dictionary and tuning. The
    analytic fit under the weighted submodel is ``LTMLE``'s exact twin and keys the shipped
    ``tmle`` engine, so it takes the shipped row.
    """

    def row(row_id: str, arm: str, options: Mapping[str, str], limits: Sequence[str]) -> SupportRow:
        base = long_row(
            row_id,
            ["riesz-regimen"],
            engine="riesz_tmle",
            splitting=("cross_fitted",),
            kinds=_LONG_DERIVED,
            cells=[
                *(
                    f"interval_calibration/{arm}_{estimand}_n2000__declared"
                    for estimand in ("s11", "d", "contrast")
                ),
                *(
                    f"regimen_bias/{arm}_{estimand}_n{n}"
                    for estimand in ("s11", "s00", "d", "contrast")
                    for n in (1000, 2000, 4000)
                ),
            ],
            limits=limits,
        )
        riesz = (*options.items(), ("fluctuation", "logistic"))
        return replace(base, key=replace(base.key, options=(*base.key.options, *riesz)))

    return (
        row(
            "RZ04",
            "A-both",
            {"representer": "analytic", "submodel": "covariate", "dictionary": "none"},
            [RIESZ_LABEL_TEXT, _RIESZ_REGIMEN_LAW],
        ),
        row(
            "RZ05",
            "D-both",
            _DIRECT_RIESZ,
            [DIRECT_SUPPORT_CONDITION, _RIESZ_REGIMEN_LAW],
        ),
    )


def _x76_markov_rows() -> tuple[SupportRow, ...]:
    """A Markov-order window on ``LTMLE`` (``G57``, study ``option-markov-order``)."""
    return (
        long_row(
            "G57",
            ["option-markov-order"],
            treatment=("2", "2", "2", "2"),
            markov_order=True,
            kinds=_LONG_WALD,
            cells=[
                "interval_calibration/order1_ey__correctly_specified",
                "interval_calibration/order1_ate__correctly_specified",
                "interval_calibration/order2_ate__correctly_specified",
                "order_double_robustness/ey_never",
            ],
            limits=[
                "The interval holds under the declared restriction: at every node the outcome "
                "regression and the treatment and censoring mechanisms depend on the history "
                "only through W and the last k + 1 nodes. The data can test it, and the fit "
                "does not. When it fails for the outcome regression and the mechanisms, the "
                "estimate is biased (study option-markov-order, cell order_necessity: 1.32 SD "
                "at order 0). The interval is claimed valid, not efficient. Measured at orders "
                "1 and 2 on four binary treatment nodes with censoring, in sample, with linear "
                "outcome regressions and logistic mechanisms."
            ],
        ),
    )


def _deep_ltmle_stack_rows() -> tuple[SupportRow, ...]:
    """The stacked Deep LTMLE initial of ``deep-ltmle-stack`` (X94 part D): ``G68``.

    It covers ``LTMLE(joint_learner=..., joint_initial="stack")``, cross-fitted, on a censored
    five-node survival fit of static regimens, as :func:`cleverly._support.longitudinal_key`
    keys it with the options ``("joint_learner", "deep_ltmle")`` and
    ``("joint_initial", "stack")``. A joint fit with the network's initial alone keys no
    ``joint_initial`` option, matches no row and stays experimental.
    """
    targets = ("risk_always_t3", "risk_never_t3", "ate_t3", "risk_always_t5", "risk_never_t5")
    base = long_row(
        "G68",
        ["deep-ltmle-stack"],
        outcome_kind="survival",
        treatment=("2",) * 5,
        splitting=("cross_fitted",),
        kinds=_LONG_WALD,
        cells=[
            f"{family}/{target}__stacked_initial"
            for family in ("interval_calibration", "standardized_bias")
            for target in (*targets, "ate_t5")
        ],
        limits=[
            "Measured on one censored five-node survival law at n = 2,000 with five outer "
            "folds, the always-treat and never-treat regimens at horizons 3 and 5, the network "
            "TDTransformer.full_path_ensemble() and a degree-2 quasibinomial recursion on the "
            "baseline and the node's own covariate. The network and the recursion are the "
            "analyst's, and the study validates the stacked construction, not either learner.",
            "The interval is conservative at the always-treat risks: its standard error is "
            "about 5 to 6% above the spread of the estimates (99% interval up to 9%), from the "
            "estimated mechanism. The same fits with the true mechanism declared are "
            "calibrated.",
            "The estimate carries a learner-remainder bias of about 0.15 to 0.22 empirical SDs "
            "on the always-treat risk by node 5 and on both risk differences at n = 2,000, from "
            "the network the stack selected, and the interval does not account for it. The fit "
            "with the true mechanism declared is unbiased on the same draws.",
            "A joint fit with the network's initial alone (joint_initial='network') matches no "
            "row and reads experimental.",
        ],
    )
    joint = (("joint_learner", "deep_ltmle"), ("joint_initial", "stack"))
    return (replace(base, key=replace(base.key, options=(*base.key.options, *joint))),)


# ------------------------------------------------------------------ the measured targets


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


#: The separable arms of the separable-effects law, whose causes are relapse and death in that
#: order with death counted first: each acts on one cause as level 1 and on the other as level 0.
_SEPARABLE_RELAPSE: Final = "separable(1,0;first=1)"
_SEPARABLE_DEATH: Final = "separable(0,1;first=1)"

#: ``stay`` of the hazard-multinode law, which draws the first treatment and then keeps it. Its
#: descriptor changes with the visit, so each visit is declared by itself.
_STAY: Final[tuple[MeasuredTarget, ...]] = tuple(
    target
    for visit, stay in ((2, ("stochastic", "rule")), (3, ("stochastic", "rule", "rule")))
    for target in (
        MeasuredTarget("level", (stay,), (visit, visit)),
        MeasuredTarget("difference", (stay, "0"), (visit, visit)),
    )
)


def _measured_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets each longitudinal row's studies scored, by row id.

    A target is listed when a gated check scored it on a fit that reaches the row, and it
    passed or the row states its shortfall.
    ``tests/unit/test_measured_target_inventory.py`` reads the committed artifacts and fails on a
    target no check scored.
    """
    # A rule that treats everyone at the first decision is the always plan at visit 1.
    two_visits = (
        *_levels("0", "1", visits=(1, 2)),
        *_levels("rule", visits=(2, 2)),
        *_differences("1", reference="0", visits=(1, 2)),
        *_differences("rule", reference="0", visits=(2, 2)),
    )
    three_visits = (
        *_levels("0", "1", visits=(1, 3)),
        *_levels("rule", visits=(2, 3)),
        *_differences("1", reference="0", visits=(1, 3)),
        *_differences("rule", reference="0", visits=(2, 3)),
    )
    two_causes = tuple(replace(target, causes=(0, 1)) for target in two_visits)
    tilts = _curves("x0.5", "x2", reference="natural", visits=(1, 3))
    late = _curves("1", reference="0", visits=(5, 5))
    difference = _differences("1", reference="0", visits=(5, 5))
    second_cause = _differences("1", reference="0", visits=(4, 4), causes=(1,))
    clustered = _levels("0", visits=(5, 5))
    shifted = _curves("mtp", reference="natural", visits=(1, 5))
    separable = (
        *_levels("0", "1", _SEPARABLE_RELAPSE, _SEPARABLE_DEATH, visits=(1, 3), causes=(0, 1)),
        *_differences("1", _SEPARABLE_DEATH, reference="0", visits=(1, 3), causes=(0, 1)),
        # The arm keeps level 0 for death, so its first-visit death difference is exactly zero.
        *_differences(_SEPARABLE_RELAPSE, reference="0", visits=(1, 3)),
        *_differences(_SEPARABLE_RELAPSE, reference="0", visits=(2, 3), causes=(1,)),
    )
    points = tuple(
        replace(target, interval="point")
        for target in (
            *_levels("1", visits=(2, 2)),
            *_differences("1", reference="0", visits=(2, 2)),
        )
    )
    trimmed = _levels("1", "stochastic", visits=(3, 3), interval="point")
    held_five = _curves("1", reference="0", visits=(1, 5))
    held_competing = _curves("1", reference="0", visits=(2, 4), causes=(0, 1))
    return {
        "G11": two_visits,
        "G11.nodes4": (
            *_levels("1", visits=(2, 4), interval="percentile"),
            MeasuredTarget("risk_ratio", ("1", "0"), (4, 4)),
            MeasuredTarget("survival_ratio", ("1", "0"), (4, 4)),
        ),
        "G12": two_visits,
        "G12.nodes4": (),
        "G13.in_sample": two_causes,
        "G13.cross_fitted": two_causes,
        "G14.survival": held_five,
        "G14.competing": held_competing,
        "G14.three_arm": _differences("2", reference="0", visits=(3, 3)),
        "G14.continuous_time": _differences("1", reference="0", visits=(4, 4)),
        "G14.end_of_study": _differences("1", reference="0", visits=(2, 2)),
        "G15": difference,
        "G16": clustered,
        "G17.survival": held_five,
        "G17.three_arm": (
            *_levels("0", "2", visits=(1, 3)),
            *_differences("1", "2", reference="0", visits=(1, 3)),
        ),
        "G18.stochastic": _curves("stochastic", reference="natural", visits=(1, 5)),
        "G18.policy": shifted,
        "G24.survival.in_sample": two_visits,
        "G24.survival.cross_fitted": _differences("1", reference="0", visits=(2, 2)),
        "G24.competing": _differences("1", reference="0", visits=(2, 2), causes=(1,)),
        "G27": three_visits,
        "G29.g3": (
            *_levels("1", visits=(2, 4)),
            *_levels("1", visits=(4, 4), causes=(1,)),
            *_differences("1", reference="0", visits=(4, 4)),
        ),
        "G30.survival": held_five,
        "G30.competing": held_competing,
        "G31.survival": held_five,
        "G31.competing": second_cause,
        "G31.three_arm": _differences("rule", "stochastic", reference="0", visits=(3, 3)),
        "G31.weighted": difference,
        "G31.weighted_per_horizon": difference,
        "G31.clustered": clustered,
        "G31.clustered_per_horizon": clustered,
        "G31.isotonic": (*_levels("0", visits=(1, 1)), *_levels("1", visits=(2, 2))),
        "G32.survival": held_five,
        "G32.survival_per_horizon": difference,
        "G32.competing": second_cause,
        "G34.survival.in_sample": tilts,
        "G34.survival.cross_fitted": tilts,
        "G34.competing": _differences("x2", reference="natural", visits=(3, 3)),
        "G37.in_sample": tilts,
        "G37.cross_fitted": tilts,
        "G37.bounded": _curves("x0.5", "x2", reference="natural", visits=(3, 3)),
        "G38.in_sample": three_visits,
        "G38.cross_fitted": three_visits,
        "G38.continuous": _curves("1", "rule", reference="0", visits=(3, 3)),
        "G44.law_s": _curves("1", reference="0", visits=(1, 3)),
        "G45.mean_model": _curves("1", reference="0", visits=(3, 5)),
        "G45.hazard_model": _curves("1", reference="0", visits=(3, 5)),
        "G48.in_sample": two_visits,
        "G48.cross_fitted": two_visits,
        "G48.hazard": _curves("1", "2", reference="0", visits=(1, 3)),
        "G49.in_sample": separable,
        "G49.cross_fitted": separable,
        "G50.in_sample": points,
        "G50.cross_fitted": points,
        "G51.estimated": late,
        "G51.declared": late,
        "G55.scaled_var.survival": (*difference, *_levels("1", visits=(5, 5))),
        "G55.sample_size.survival": difference,
        "G61.levels": shifted,
        "G61.density": shifted,
        "G61.classifier": shifted,
        "G61.cross_fitted": (
            *_levels("mtp", visits=(5, 5)),
            *_differences("mtp", reference="natural", visits=(5, 5)),
        ),
        "G61.vector": _curves("mtp", reference="natural", visits=(1, 1)),
        "G62.three_node": (
            *_curves("1", "rule", "stochastic", reference="0", visits=(1, 3)),
            *_STAY,
        ),
        "G62.four_node": _curves("1", "stochastic", reference="0", visits=(1, 4)),
        "G63.held.in_sample": held_five,
        "G63.held.competing": _curves("1", reference="0", visits=(1, 4), causes=(0, 1)),
        "G63.held.mtp": shifted,
        "G63.held.cross_fitted": (*difference, *_levels("1", visits=(5, 5))),
        "G63.multinode.in_sample": _curves("1", "rule", "stochastic", reference="0", visits=(1, 3)),
        "G63.multinode.cross_fitted": _differences("1", "stochastic", reference="0", visits=(3, 3)),
        "G65.iterative.in_sample": trimmed,
        "G65.iterative.cross_fitted": trimmed,
        "G65.one_step.in_sample": trimmed,
        "G65.one_step.cross_fitted": trimmed,
        "G68": _curves("1", reference="0", visits=(3, 5)),
        **_end_of_study_targets(),
        **_long_horizon_targets(),
    }


def _end_of_study_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets of the rows of an outcome measured once, at the last visit of their fit."""
    first, two, three, four, five = ((visit, visit) for visit in range(1, 6))
    static = _curves("1", reference="0", visits=two)
    ruled = _curves("1", "rule", reference="0", visits=two)
    contrast = _differences("1", reference="0", visits=two)
    stepped, tapered = ("0", "2"), ("0", "stochastic")
    late: Descriptor = ("natural", "mtp")
    policies = _curves("mtp", late, reference="natural", visits=two)
    atoms = _curves(late, reference="natural", visits=two)
    baseline = (
        *_levels("0", ("1", "2"), "rule", ("1", "stochastic"), visits=two),
        *_differences(("1", "2"), reference="0", visits=two),
    )
    three_nodes = (
        *_levels("0", "1", "rule", visits=three),
        *_differences("1", reference="0", visits=three),
    )
    tilts = _curves("x0.5", "x2", reference="natural", visits=three)
    factors = _curves("x2,0.5", "x0.5,2", reference="natural", visits=two)
    tuned = _levels("tuned", visits=two)
    fold_average = _levels("tuned_fold_average", visits=two)
    shifted = _levels("mtp", visits=three)
    return {
        "G01": (
            *ruled,
            MeasuredTarget("risk_ratio", ("1", "0"), two),
            MeasuredTarget("odds_ratio", ("1", "0"), two),
            *_levels("1", visits=two, interval="percentile"),
            *_differences("1", reference="0", visits=two, interval="percentile"),
        ),
        **dict.fromkeys(
            ("G02", "G03", "G04", "G05.cross_fitted", "G07", "G23.in_sample", "G23.cross_fitted"),
            ruled,
        ),
        **dict.fromkeys(
            ("G44.law_d.tmle", "G44.law_d.sdr"),
            (*ruled, MeasuredTarget("risk_ratio", ("1", "0"), two)),
        ),
        "G05.in_sample": _levels("1", visits=two, interval="percentile"),
        "G06": _curves("1", reference="0", visits=first),
        **dict.fromkeys(("G21", "G67.linearized_in_sample_brr"), static),
        "G44.law_c": _curves("1", reference="0", visits=three),
        "G57": _curves("1", reference="0", visits=four),
        **dict.fromkeys(
            (
                "G25",
                "G26.clusters_200",
                "G26.clusters_20",
                "G55.scaled_var.end_of_study",
                "G55.sample_size.end_of_study",
                "G64",
                "G67.linearized_in_sample_jkn",
                "G67.refit_in_sample_brr",
                "G67.refit_in_sample_jkn",
            ),
            contrast,
        ),
        "G08.in_sample": _curves(
            "0", "2", "rule", stepped, "stochastic", tapered, reference="1", visits=two
        ),
        "G08.cross_fitted": (
            *_curves("0", "2", "rule", stepped, reference="1", visits=two),
            *_differences("stochastic", reference="1", visits=two),
        ),
        **dict.fromkeys(("G10.continuous", "G24.mtp.in_sample"), (*policies, *_policy_weighted(2))),
        **dict.fromkeys(("G10.continuous_cross_fitted", "G10.categorical"), policies),
        **dict.fromkeys(("G10.continuous_atoms", "G24.mtp.in_sample_atoms"), atoms),
        "G10.rr_tilt": _curves("rr0.25", reference="natural", visits=two),
        "G24.mtp.cross_fitted": _differences("mtp", reference="natural", visits=two),
        "G24.policy.in_sample": _curves("stochastic", tapered, reference="1", visits=two),
        "G24.policy.cross_fitted": _differences("stochastic", reference="1", visits=two),
        **dict.fromkeys(
            ("G28.d2.gcomp", "G28.d2.ipw.hajek", "G28.d2.ipw.horvitz_thompson"), baseline
        ),
        **dict.fromkeys(
            ("G28.g.gcomp", "G28.g.ipw.hajek", "G28.g.ipw.horvitz_thompson"), three_nodes
        ),
        "G29.g1": (*three_nodes, *_levels("x2", visits=three)),
        "G29.g2_g5": (*three_nodes, *_levels("stochastic", "x2", visits=three)),
        "G29.g4": (
            *_levels("mtp", "dose", "dose_rule", visits=three),
            *_differences("mtp", reference="natural", visits=three),
        ),
        "G33.cross_fitted": (
            *tilts,
            *_levels(("x2", "x0.5", "x1.5"), ("x2", "x2", "1"), visits=three),
        ),
        "G33.in_sample": _differences("x2", reference="natural", visits=three),
        "G33.known": _levels("x2", visits=three),
        "G33.two_nodes": _differences("x2", reference="natural", visits=two),
        "G34.in_sample": tilts,
        "G34.cross_fitted": tilts,
        "G34.weighted": _differences("x0.5", reference="natural", visits=three),
        "G34.clustered": _levels("x2", visits=three),
        "G44.law_i": tilts,
        "G35.density": _curves("mtp", reference="natural", visits=two),
        "G35.classifier": _differences("mtp", reference="natural", visits=two),
        "G36.classifier": _curves("mtp", reference="natural", visits=first),
        "G36.density": _differences("mtp", reference="natural", visits=first),
        **{
            f"G39.{engine}.tau{nodes}": (
                *_curves("mtp", reference="natural", visits=(nodes, nodes)),
                *(() if nodes == 3 else _policy_weighted(nodes)),
            )
            for engine in ("ltmle", "sdr")
            for nodes in (2, 3, 5)
        },
        **dict.fromkeys(
            (
                "G39.ltmle.tau3_cross_fitted",
                "G39.sdr.tau3_cross_fitted",
                "G39.ltmle.tau3_cross_fitted_censored",
                "G39.sdr.tau3_cross_fitted_censored",
                "G39.ltmle.tau3_revenue",
                "G40.tau3",
            ),
            shifted,
        ),
        "G40.tau2": _levels("mtp", visits=two),
        "G40.tau5": _levels("mtp", visits=five),
        **dict.fromkeys(
            (
                "G41.ltmle",
                "G41.sdr",
                "G41.ltmle_atoms",
                "G41.ltmle_cross_fitted_classifier",
                "G41.ltmle_repeated_classifier",
            ),
            tuned,
        ),
        "G41.ltmle_cross_fitted": (*tuned, *fold_average),
        "G41.ltmle_cross_fitted_atoms": fold_average,
        "G41.ltmle_cross_fitted_stopping": fold_average,
        "G41.ltmle_cross_fitted_fitted": _levels(("natural", "fitted_fold_average"), visits=two),
        "G43.cross_fitted": factors,
        "G43.complete": factors,
        "G47": _levels("learned", visits=two),
        "G47.three_node": _levels("learned", visits=three),
        **dict.fromkeys(
            (
                "G56.ltmle.in_sample",
                "G56.ltmle.cross_fitted",
                "G56.sdr.in_sample",
                "G56.sdr.cross_fitted",
            ),
            _levels("1", visits=two, interval="point"),
        ),
        "RZ04": (*_levels("0", "1", "rule", visits=two), *contrast),
        "RZ05": (
            *_levels("1", "rule", visits=two),
            *_levels("0", visits=two, interval="point"),
            *contrast,
        ),
    }


def _policy_weighted(nodes: int) -> tuple[MeasuredTarget, ...]:
    """The targets the ``variance="policy_weighted"`` cells of :data:`POLICY_CELLS` scored."""
    visits = (nodes, nodes)
    return (
        *_levels("mtp", visits=visits, interval="policy"),
        *_differences("mtp", reference="natural", visits=visits, interval="policy"),
    )


def _long_horizon_targets() -> dict[str, tuple[MeasuredTarget, ...]]:
    """The targets of ``G46``: the gated truth rows and calibration cells of the three studies.

    Most truth rows of these studies report and do not gate. A quantity whose Wald row has too
    few observations for its tail gates a BCa interval instead, so many targets hold one kind.
    """
    found: dict[str, tuple[MeasuredTarget, ...]] = {
        "G46.tmle.categorical_k5_learned": (),
        "G46.sdr.sdr_categorical_k5_learned": (),
    }
    for nodes in (3, 4, 5):
        at = (nodes, nodes)
        last = _leaves_at_the_end("stochastic", nodes)
        paired = _differences("stochastic", reference=last, visits=at)

        # Two arms. The Wald interval of the never level gates at three nodes only.
        switch = _leaves_at_the_end("1", nodes)
        binary = (
            *_levels("rule", switch, "stochastic", visits=at),
            *_levels("0", visits=at, interval="wald" if nodes == 3 else "bca"),
            *_levels("1", visits=at, interval="bca"),
            *_differences("1", "rule", switch, "stochastic", reference="0", visits=at),
            *paired,
        )
        if nodes == 5:
            binary += _differences("rule", "stochastic", reference="0", visits=at, interval="bca")
        found[f"G46.tmle.binary_k{nodes}"] = binary
        found[f"G46.sdr.sdr_binary_k{nodes}"] = binary

        # Three arms, calibration cells first.
        known = (
            *_levels("stochastic", visits=at),
            *_differences("2", "rule", "stochastic", reference="0", visits=at),
            *paired,
        )
        if nodes < 5:
            found[f"G46.sdr.sdr_categorical_k{nodes}"] = known
        switch = _leaves_at_the_end("2", nodes)
        by_wald: tuple[Descriptor, ...] = {
            3: ("0", "rule", switch, last),
            4: ("0", "rule", last),
            5: ("0",),
        }[nodes]
        by_bca: tuple[Descriptor, ...] = {
            3: ("2",),
            4: ("2", switch),
            5: ("2", "rule", "stochastic", switch, last),
        }[nodes]
        found[f"G46.tmle.categorical_k{nodes}"] = (
            *known,
            *_levels(*by_wald, visits=at),
            *_differences(last, reference="0", visits=at),
            *(_differences(switch, reference="0", visits=at) if nodes == 3 else ()),
            *_levels(*by_bca, visits=at, interval="bca"),
            *_differences(
                *(("2",) if nodes == 3 else ("2", switch)),
                reference="0",
                visits=at,
                interval="bca",
            ),
        )

    five = (5, 5)
    last = _leaves_at_the_end("stochastic", 5)
    found["G46.tmle.binary_k5"] += (
        *_levels(last, visits=five),
        *_differences(last, reference="0", visits=five, interval="bca"),
    )
    found["G46.tmle.categorical_k5"] += _differences(
        "stochastic", reference=last, visits=five, interval="bca"
    )
    taper: Descriptor = ("2", *("stochastic",) * 4)
    found["G46.sdr.sdr_categorical_k5"] = (
        *found["G46.tmle.categorical_k5"],
        *_levels(taper, visits=five, interval="bca"),
        *_differences(taper, reference="0", visits=five, interval="bca"),
        *_differences(taper, reference="stochastic", visits=five, interval="bca"),
    )
    crossfit = (
        *_levels("0", visits=five),
        *_differences("rule", "stochastic", last, reference="0", visits=five),
        *_differences("stochastic", reference=last, visits=five),
    )
    found["G46.tmle.categorical_k5_crossfit"] = crossfit
    found["G46.sdr.sdr_categorical_k5_crossfit"] = crossfit
    return found


def _leaves_at_the_end(node: str, nodes: int) -> tuple[str, ...]:
    """The plan of ``node`` at every decision but the last, which gives arm 0."""
    return (*(node,) * (nodes - 1), "0")


def _measured_bands() -> dict[str, tuple[frozenset[Target], ...]]:
    """The bands whose own gated cell passed over a member that no check scored alone.

    ``G23.cross_fitted`` has no check of the plan that treats once and then stops, and some
    members of the two long-horizon bands gate a BCa interval only.
    """
    return {
        "G23.cross_fitted": _band_over("1", ("1", "0"), "rule", reference="0", visit=2),
        **{
            f"G46.tmle.{arms}_k5": _band_over(
                *static,
                "rule",
                _leaves_at_the_end(static[-1], 5),
                "stochastic",
                _leaves_at_the_end("stochastic", 5),
                reference="0",
                visit=5,
            )
            for arms, static in (("binary", ("1",)), ("categorical", ("2",)))
        },
    }


_ANOTHER_RULE: Final = "Another rule takes the same label, on the theory alone."
_ANOTHER_POLICY: Final = "Another known policy takes the same label, on the theory alone."
_ANOTHER_MTP: Final = "Another modified treatment policy takes the same label, on the theory alone."
_TREAT_THEN_L2: Final = (
    "The rule studied treats at the first decision, then continues if L2 is positive. "
    f"{_ANOTHER_RULE}"
)
_TREAT_AFTER_OUTCOME: Final = (
    "The rule studied treats at the first visit, then treats after a positive outcome. "
    f"{_ANOTHER_RULE}"
)
_TREAT_IF_L2: Final = (
    f"The rule studied treats at the second decision only, if L2 is one. {_ANOTHER_RULE}"
)
_THREE_ARM_POLICY: Final = (
    "The known policy studied draws among three arms at each decision. At the second its "
    "probabilities depend on the covariates and the earlier arm."
)
_THREE_ARM_RULE: Final = (
    "The rule studied gives the standard arm, then the high arm if L2 is one and the low arm "
    "elsewhere."
)
_BASELINE_D2: Final = (
    "The rule studied treats at the first decision if L1 is one, then gives arm 2 if L2 is one "
    "and arm 0 elsewhere. The known policy studied gives arm 1, then draws among three arms with "
    "fixed probabilities. Another rule or known policy takes the same label, on the theory alone."
)
_BASELINE_G: Final = (
    "The rule studied gives, at every decision, the arm that one binary baseline covariate names. "
    f"{_ANOTHER_RULE}"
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
_PRICES: Final = (
    "The policies studied multiply a price by 1.12 or by 0.85 at every decision, inside its "
    f"declared range. {_ANOTHER_MTP}"
)
_PRICE_UP: Final = (
    "The policy studied multiplies a price by 1.12 at every decision, inside its declared range. "
    f"{_ANOTHER_MTP}"
)
_QUANTILE_CAP: Final = (
    "The tuned policy studied shifts the dose by one at both decisions, with each cap a quantile "
    "of the dose. Another quantile or shift takes the same label, on the theory alone. A cap tuned "
    "by a quantile regression reads experimental."
)
_REGRESSION_CAP: Final = (
    "The tuned policies studied shift the dose by one at both decisions, with each cap a quantile "
    "of the dose or a linear quantile regression of the dose on the history. Another quantile, "
    "regression or shift takes the same label, on the theory alone."
)
_HORIZON_RULE: Final = (
    "The rule studied treats at the first decision by a baseline covariate, then while the current "
    "covariate is one."
)
_HORIZON_PAIR: Final = (
    "The difference of two policies is supported only from a fit that names the second one as "
    "reference=, because this row does not license result.contrast()."
)
_HORIZON_BINARY: Final = (
    f"{_HORIZON_RULE} The known policy studied treats with probability 0.5 to 0.75, by the current "
    f"covariate. Another rule or known policy takes the same label, on the theory alone. "
    f"{_HORIZON_PAIR}"
)
_HORIZON_CATEGORICAL: Final = (
    f"{_HORIZON_RULE} The known policy studied draws among three arms, by the current covariate "
    "and the earlier arm. Another rule or known policy takes the same label, on the theory alone. "
    f"{_HORIZON_PAIR}"
)

#: The rule or policy studied, for a row whose targets name one by its class and whose other
#: limits do not say which one it was.
STUDIED_PLANS: Final[Mapping[str, str]] = {
    **dict.fromkeys(
        (
            "G01",
            "G02",
            "G03",
            "G04",
            "G05.cross_fitted",
            "G07",
            "G11",
            "G12",
            "G13.in_sample",
            "G13.cross_fitted",
            "G23.in_sample",
            "G23.cross_fitted",
            "G24.survival.in_sample",
            "G48.in_sample",
            "G48.cross_fitted",
        ),
        _TREAT_THEN_L2,
    ),
    **dict.fromkeys(
        ("G27", "G38.in_sample", "G38.cross_fitted", "G38.continuous"), _TREAT_AFTER_OUTCOME
    ),
    **dict.fromkeys(("G44.law_d.tmle", "G44.law_d.sdr"), _TREAT_IF_L2),
    **dict.fromkeys(
        ("G08.in_sample", "G08.cross_fitted"),
        f"{_THREE_ARM_RULE} {_THREE_ARM_POLICY} Another rule or known policy takes the same "
        "label, on the theory alone.",
    ),
    **dict.fromkeys(
        ("G24.policy.in_sample", "G24.policy.cross_fitted"),
        f"{_THREE_ARM_POLICY} {_ANOTHER_POLICY}",
    ),
    **dict.fromkeys(
        ("G10.continuous", "G24.mtp.in_sample"), f"{_CAPPED_SHIFT} {_BRANCHED} {_ANOTHER_MTP}"
    ),
    "G10.continuous_cross_fitted": f"{_CAPPED_SHIFT} {_ANOTHER_MTP}",
    "G10.categorical": (
        "The policies studied lower a six-level treatment by one level and keep its two lowest "
        "levels, at both decisions or, where L2 is one, at the second only. "
        f"{_ANOTHER_MTP}"
    ),
    **dict.fromkeys(("G10.continuous_atoms", "G24.mtp.in_sample_atoms"), _TO_ATOM),
    "G24.mtp.cross_fitted": (
        f"The policy studied shifts the dose by 0.5 under a cap at both decisions. {_ANOTHER_MTP}"
    ),
    **dict.fromkeys(
        ("G28.d2.gcomp", "G28.d2.ipw.hajek", "G28.d2.ipw.horvitz_thompson"), _BASELINE_D2
    ),
    **dict.fromkeys(("G28.g.gcomp", "G28.g.ipw.hajek", "G28.g.ipw.horvitz_thompson"), _BASELINE_G),
    "G29.g1": (
        "The rule studied gives, at every decision, the arm that the current binary covariate "
        f"names. {_ANOTHER_RULE}"
    ),
    "G29.g2_g5": (
        "The rules studied treat where the current covariate passes a threshold or takes one "
        "level. The known policy studied treats with probability 0.3 or 0.7, by the current "
        "binary covariate. Another rule or known policy takes the same label, on the theory alone."
    ),
    "G29.g4": (
        "The policy studied adds 0.5 to every dose, the fixed dose studied is 0.5 at every "
        "decision, and the dose rule studied is linear in the current covariate. Another shift, "
        "another fixed dose that stays the same at every decision or another dose rule takes the "
        "same label, on the theory alone."
    ),
    "G35.density": (
        "The policies studied shift the dose under a cap, or set the flag to one and scale the "
        f"dose. {_ANOTHER_MTP}"
    ),
    "G35.classifier": (
        f"The policy studied sets the flag to one and scales the dose. {_ANOTHER_MTP}"
    ),
    "G36.density": (
        "The policy studied sets the flag by the first dose, scales the first dose and shifts the "
        f"second. {_ANOTHER_MTP}"
    ),
    "G36.classifier": (
        "The policies studied scale the first dose and shift the second, and one of them also sets "
        f"the flag by the first dose. {_ANOTHER_MTP}"
    ),
    **{f"G39.{engine}.tau{nodes}": _PRICES for engine in ("ltmle", "sdr") for nodes in (2, 3, 5)},
    **dict.fromkeys(
        (
            "G39.ltmle.tau3_cross_fitted",
            "G39.sdr.tau3_cross_fitted",
            "G39.ltmle.tau3_revenue",
            "G40.tau2",
            "G40.tau3",
            "G40.tau5",
        ),
        _PRICE_UP,
    ),
    **dict.fromkeys(("G41.ltmle", "G41.ltmle_atoms", "G41.ltmle_cross_fitted"), _REGRESSION_CAP),
    **dict.fromkeys(
        (
            "G41.sdr",
            "G41.ltmle_cross_fitted_classifier",
            "G41.ltmle_cross_fitted_atoms",
            "G41.ltmle_cross_fitted_stopping",
            "G41.ltmle_repeated_classifier",
        ),
        _QUANTILE_CAP,
    ),
    "G41.ltmle_cross_fitted_fitted": (
        "The fitted policy studied keeps the first dose and shifts the second by an amount its "
        "fitting step chose. Another fitting step takes the same label, on the theory alone."
    ),
    **{
        f"G46.{name}": _HORIZON_BINARY
        for name in (
            *(f"tmle.binary_k{nodes}" for nodes in (3, 4, 5)),
            *(f"sdr.sdr_binary_k{nodes}" for nodes in (3, 4, 5)),
        )
    },
    **{
        f"G46.{name}": _HORIZON_CATEGORICAL
        for name in (
            *(f"tmle.categorical_k{nodes}" for nodes in (3, 4, 5)),
            *(f"sdr.sdr_categorical_k{nodes}" for nodes in (3, 4, 5)),
            "tmle.categorical_k5_crossfit",
            "sdr.sdr_categorical_k5_crossfit",
        )
    },
    "G18.stochastic": (
        "The policy studied is known and treats with probability 0.5 to 1, by two baseline "
        "covariates. Another known policy takes the same label, on the theory alone."
    ),
    "G18.policy": (
        "The policy studied lowers a six-level dose by one level and keeps the lowest level. "
        "Another modified treatment policy takes the same label, on the theory alone."
    ),
    "G31.three_arm": (
        "The rule studied gives arm 1 where a binary covariate is one and arm 0 elsewhere. The "
        "known policy studied draws among three arms with probabilities that depend on the same "
        "covariate. Another rule or known policy takes the same label, on the theory alone."
    ),
}


def _with_targets(rows: Iterable[SupportRow]) -> tuple[SupportRow, ...]:
    """Attach the measured targets, the studied plans and the studied widths to their rows."""
    measured = _measured_targets()
    bands = _measured_bands()
    return tuple(
        replace(
            row,
            targets=measured.get(row.id, row.targets),
            measured_bands=bands.get(row.id, ()),
            limits=(
                *row.limits,
                *((STUDIED_PLANS[row.id],) if row.id in STUDIED_PLANS else ()),
                *width_limits(row.id),
            ),
        )
        for row in rows
    )


#: A learned regimen (``LearnedRegimen``, X11 (b) and (b2)) keys the regimen kind ``learned``,
#: and its node count is the length of the treatment axis. The row ``G47`` of the
#: ``learned-regimen-ltmle`` study covers the cross-fitted censored two-node fit with every
#: option at its default, and ``G47.three_node`` of ``learned-regimen-ltmle-three-node`` the same
#: fit at three nodes; every other composition of that kind, four or more nodes included, matches
#: no row and reads experimental.
LONGITUDINAL_ROWS: Final[tuple[SupportRow, ...]] = _with_targets(
    _with_shortfalls(
        (
            *_long_rows(),
            *_categorical_long_rows(),
            *_long_horizon_rows(),
            *_learned_regimen_rows(),
            *_eliminated_rows(),
            *_separable_rows(),
            *_survival_ctmle_rows(),
            *_survival_dr_tmle_rows(),
            *_hazard_msm_rows(),
            *_hazard_mtp_rows(),
            *_known_sample_weights_long_rows(),
            *_replicate_long_rows(),
            *_hazard_multinode_rows(),
            *_hazard_time_varying_rows(),
            *_hazard_time_varying_multinode_rows(),
            *_x76_stopping_long_rows(),
            *_x76_trim_rows(),
            *_x80_trim_hazard_rows(),
            *_x76_markov_rows(),
            *_blip_rows(),
            *_riesz_regimen_rows(),
            *_deep_ltmle_stack_rows(),
        )
    )
)


# ------------------------------------------------------------------ exemptions and anchors

#: The registered studies that no row names, each with the reason. A study that measures no
#: estimate cannot license a configuration, so it is not the evidence of a row. A study of an
#: engine that no support key reads is the other case: its reason names what a row would need.
EXEMPT_STUDIES: Final[Mapping[str, str]] = {
    "in-sample-design-width": (
        "It measures how many columns an in-sample outcome regression may hold before the interval "
        "is too narrow. That ratio narrows the label of rows that other studies license, and the "
        "limits of T11.in_sample and T12 name its cells, so it licenses no estimate of its own."
    ),
    "in-sample-design-width-events": (
        "The label reads its limit of one column per 12.5 effective events, not its cells. Other "
        "studies license the settings it fits, so it licenses no estimate of its own."
    ),
    "in-sample-design-width-longitudinal": (
        "The label reads its limits on the columns of each regression of a longitudinal fit, not "
        "its cells. No row takes its cells as evidence, and a design that no row covers stays "
        "experimental."
    ),
    "blip-projection-ladder": (
        "It reports the size ladder of the learned blip-projection cell N-sl at n = 1,000 and "
        "2,000 under the reporting policy, beside N-sl at n = 4,000. It gates no verdict, so it "
        "licenses no estimate; G66 rests on blip-projection."
    ),
    "learner-assessment-dose": (
        "It validates the readings of a user's own learners on a continuous dose, the coverage "
        "test of the dose density, the ratio balance check, the subsample ladder and the "
        "training-size drift, and checks that each holds its level and detects what it claims. "
        "The readings give no verdict and no support row reads a learner (X129), so it licenses "
        "no row."
    ),
    "learner-assessment-families": (
        "It validates the readings of a user's own learners on a static mediation fit, a "
        "continuous-time survival fit and a point fit, the history test of each estimated "
        "mechanism, the subsample ladder and the training-size drift, and checks that each holds "
        "its level and detects what it claims. The readings give no verdict and no support row "
        "reads a learner (X129), so it licenses no row."
    ),
    "learner-assessment-longitudinal": (
        "It validates the readings of a user's own learners on longitudinal LTMLE, SDR and IPSI "
        "fits, the history test of each binary node mechanism, the sequential-regression slopes, "
        "the per-node coverage and balance checks, the subsample ladder and the training-size "
        "drift, and checks that each holds its level and detects what it claims. The readings "
        "give no verdict and no support row reads a learner (X129), so it licenses no row."
    ),
    "learner-assessment-reassignment": (
        "It validates the reassignment check of a user's own learners: the check holds its "
        "false-alarm rate on correct pipelines and detects the misspecified ones it claims, and "
        "its primary rows measure the reassignment estimate. The check reports fails only, never "
        "a pass, and no support row reads a learner (X129), so it licenses no row."
    ),
    "learner-assessment-point": (
        "It validates two readings of a user's own learners, the subsample ladder of refute and "
        "the training-size drift of diagnostics.learners(), and checks that each computes what "
        "it claims. The readings give no verdict and no support row reads a learner (X129), so "
        "it licenses no row."
    ),
    "few-cluster-adaptive-learners": (
        "It measures the clustered interval of stacked TMLE and cross-fitted LTMLE with the "
        "default learner library below 40 clusters, and every gated cell passes. No support "
        "row certifies a nuisance learner (X129), so below 40 clusters a fit with an adaptive "
        "learner reads experimental, and the study's readings are stated in the limits of "
        "T11.stacked and G07 as information. It licenses no row."
    ),
    "omitted-variable-bound-plugin-se": (
        "It measures the interval of the plug-in omitted-variable limits, for a treatment "
        "mechanism that is a LogisticRegression or is declared known, and never the Wald "
        "interval of the effect the limits adjust, so it licenses no estimate of an effect. "
        "Its validation-methods page states the limits it calibrates."
    ),
    "boundary-node-ltmle": (
        "It measures the boundary-node supplement of LTMLE under the reporting policy, with "
        "two primary SE-ratio legs red by design under the owner X54-supplement-width. No "
        "support row was declared before the run, so the study licenses none and moves no label."
    ),
    "few-cluster-fold-variance": (
        "It measures the centred fold cluster variance of cross-fitted TMLE to set "
        "MINIMUM_FOLD_TRAINING_CLUSTERS, below which an estimate takes few_cluster_plugin. Its "
        "three red rows are positive cells at 2 training clusters, below the floor. No support "
        "row was declared before the run, so the study licenses none and moves no label."
    ),
    "clustered-arm-reference": (
        "It measures the clustered arm interval of point TMLE where few clusters hold the "
        "weight of an arm, with the treatment assigned by cluster and by row, at 14 to 150 "
        "clusters. It licenses no row and moves no label: most of its designs, such as a "
        "treatment assigned by cluster, lie outside the rows of clustered-few-cluster-tmle and "
        "clustered-unequal-cvtmle and read experimental, and an ATT of a clustered fit matches "
        "no row. Its one red cell, held by X313-one-cluster-arm, is such an ATT."
    ),
    "clustered-site-composition": (
        "It measures the clustered interval of in-sample and stacked TMLE when a tenth, half or "
        "all of the clusters respond to treatment, at 26 to 104 clusters of 42 or of 30 to 140 "
        "rows. It licenses no row and moves no label: its readings where a tenth respond are "
        "stated limits of T11.in_sample, T11.stacked and T12."
    ),
    "few-cluster-floor-tmle": (
        "It measures the clustered interval of point TMLE, DR-TMLE and in-sample LTMLE below the "
        "old floors to set CLUSTER_INTERVAL_FLOORS for the measured contrast, which the t-tier "
        "rows read. Its red rows, held by X54-cluster-floor, are cells below a family's floor "
        "and comparisons with other intervals. No support row was declared before the run, so the "
        "study licenses none and moves no label."
    ),
    "few-cluster-floor-cross-fitted-ltmle": (
        "It measures the clustered interval of cross-fitted LTMLE below the old floor to set "
        "CLUSTER_INTERVAL_FLOORS for the measured contrast, which the t-tier rows read. Its "
        "one red row is at 4 clusters, below its floor. No support row was declared before "
        "the run, so the study licenses none and moves no label; the "
        "cluster jackknife it compares stays experimental."
    ),
    "few-cluster-floor-stacked": (
        "It re-measures the clustered interval of stacked cross-fitted TMLE at the package's "
        "truncation bounds to set CLUSTER_INTERVAL_FLOORS['tmle_stacked'] for the measured "
        "contrast, which the t-tier rows read, and admits the cluster jackknife from 10 "
        "clusters. Its red rows, held by X54-cluster-floor, are cells below the floor. No "
        "support row was declared before the run, so the study licenses none and moves no "
        "label; the cluster jackknife stays experimental."
    ),
    "few-cluster-arm-means": (
        "It measures the clustered intervals of the two arm means of point TMLE, DR-TMLE and "
        "in-sample LTMLE to set their entries in POINT_ESTIMAND_FLOORS and "
        "LONGITUDINAL_ESTIMAND_FLOORS, which the t-tier rows read for an arm "
        "mean. Its red rows, held by X54-estimand-floor, are cells below a family's arm-mean "
        "floor, IID controls on an ATE law that cannot show the cluster effect, and transfer "
        "checks below its floor. No support row was declared before the run, so the study "
        "licenses none and moves no label."
    ),
    "few-cluster-point-estimands": (
        "It measures the clustered interval of every other estimate of point TMLE and DR-TMLE "
        "(ratios, ATT and ATC, attributable effects, working-model and projection coefficients, "
        "regime, shift, tilt, incremental, learned-rule, three-arm and stratum estimates) to set "
        "their entries in POINT_ESTIMAND_FLOORS, and re-measures the ATE and arm-mean entries of "
        "CLUSTER_INTERVAL_FLOORS and POINT_ESTIMAND_FLOORS, which the t-tier rows read. Its red "
        "rows, held by X54-estimand-floor, are cells below their key's floor and IID controls on "
        "a law that cannot show the cluster effect. No support row was declared before the run, "
        "so the study licenses none and moves no label."
    ),
    "few-cluster-longitudinal-designs": (
        "It measures the clustered interval of every estimate of in-sample and cross-fitted LTMLE "
        "that is no working-model coefficient (static, rule, stochastic and shift means and "
        "contrasts), on 30 panel designs, to set their entries in LONGITUDINAL_ESTIMAND_FLOORS, "
        "which the t-tier rows read. Its red rows, held by X54-estimand-floor and "
        "X54-cluster-floor, are cells below their key's floor and IID controls on a law that "
        "cannot show the cluster effect. No support row was declared before the run, so the study "
        "licenses none. An estimate that a t-tier row covers reads that row's label from the "
        "larger of its own entry and the fewest clusters the row's studies measured."
    ),
    "few-cluster-longitudinal-msm": (
        "It measures the clustered interval of the working-model coefficients of in-sample and "
        "cross-fitted LTMLE on 30 panel designs and three links, to set their entries in "
        "LONGITUDINAL_ESTIMAND_FLOORS. Its red rows, held by X54-estimand-floor, are cells below "
        "their key's floor and IID controls on a law that cannot show the cluster effect. No "
        "support row was declared before the run, so the study licenses none."
    ),
    "few-cluster-arm-means-cross-fitted-ltmle": (
        "It measures the clustered intervals of the always-treat and never-treat means of "
        "cross-fitted LTMLE to set its arm_mean_always_never entry in "
        "LONGITUDINAL_ESTIMAND_FLOORS, which the "
        "t-tier rows read for those means. Its red rows, held by X54-estimand-floor, are cells "
        "below the arm-mean floor. No support row was declared before the run, so the study "
        "licenses none and moves no label."
    ),
    "band-t-reference-held-out": (
        "It holds out one t band cell, the strata law at n = 1,000, to test the rule out of "
        "sample. The cell licenses no row: band-t-reference licenses the t band, and this study "
        "is a reported check of it."
    ),
    "adaptive-tmle-trial": (
        "It measures the intervals of AdaptiveTMLEMethod on a trial pooled with external data. "
        "No support key reads a TrialWithExternalData fit, so no row can name the "
        "configurations the study covers. A row would not change the label: every estimate "
        "carries the shown status working_model_projection, which keeps an estimate "
        "experimental inside any row until F40 closes."
    ),
    "adaptive-tmle-selective": (
        "It measures the intervals of AdaptiveTMLEMethod under selective enrollment with Super "
        "Learner nuisances. That engine is no point-treatment row: every estimate carries the "
        "working_model_projection status, whose open condition F40 holds, and no support row "
        "was declared before the run, so the fit keeps the experimental label."
    ),
    "ep-cate": (
        "It measures the EP curve, which carries no interval and is no fit of a point row. "
        "cleverly.estimators.ep.EP_MEASURED, not a support row, records what the study licenses."
    ),
    "ep-crr": (
        "It measures the log-CRR EP curve, which carries no interval and is no fit of a point "
        "row. cleverly.estimators.ep.EP_MEASURED, not a support row, records what the study "
        "licenses."
    ),
    "ep-outcome-types": (
        "It measures the EP curve on a binary outcome and the EP coefficients of a declared "
        "model on a continuous outcome, which carry no interval and are no fit of a point row. "
        "cleverly.estimators.ep.EP_MEASURED, not a support row, records what the study "
        "licenses."
    ),
    "ep-assessment": (
        "It measures the held-out readings of an EP curve. A reading is no estimate and carries "
        "no status."
    ),
    "targeting-curves": (
        "It measures the targeting curves of a priority score, which are no Target and no fit "
        "of a point row. cleverly.targeting_curves.TARGETING_MEASURED, not a support row, "
        "records the configurations the study licenses."
    ),
    "score-assessment": (
        "It measures the score assessment of an external score, which is no Target and no fit "
        "of a point row. cleverly.effect_curves.SCORE_ASSESSMENT_MEASURED and "
        "SCORE_PAIRED_MEASURED, not a support row, record the configurations the study "
        "licenses."
    ),
    "mtp-density-tails": (
        "It measures the binned conditional-density route of modified treatment policies on "
        "six dose laws with thin, capped and bounded tails, and the default ratio routes of "
        "LTMLE and SDR. No support row was declared before the run, so the study licenses none "
        "and moves no label."
    ),
    "score-assessment-compositions": (
        "It measures the score assessment of an external score in five compositions, which is "
        "no Target and no fit of a point row. cleverly.effect_curves.SCORE_COMPOSITIONS_MEASURED, "
        "not a support row, records the compositions the study licenses."
    ),
    "learned-rule-arms": (
        "It registered the plug-in rule over three arms, whose row needed both "
        "conservative_coverage verdicts to pass. Under the shipped logit interval of a bounded "
        "mean the positive cell reads coverage 0.9375 with a lower bound of 0.9173 against its "
        "floor of 0.92 (properties.csv), so the row was withdrawn and a three-arm rule "
        "reads experimental."
    ),
    "small-sample-wald": (
        "It measures the small-sample Wald interval rule, computed from the public inference "
        "functions. The shipped default reads the rule's logit interval for an unclustered mean "
        "of a yes/no outcome; asymmetric-wald measures the intervals that replaced the rule's "
        "for a difference and a continuous outcome. An interval rule is no fit configuration, "
        "so no row names it."
    ),
    "snmm-near-floor": (
        "It measures intervals of the G42 fits where few rows decide an estimate. It licenses no "
        "setting of its own, and the limits of those rows carry its numbers."
    ),
    "asymmetric-wald": (
        "It measures the interval constructions the shipped default reads for a bounded "
        "difference (correlated MOVER) and an unclustered continuous-outcome target (the "
        "skew-widened t), across fits. An interval rule is no fit configuration, and each fit's "
        "support row keeps citing the studies of that fit, so no row names it."
    ),
    "dose-response": (
        "It measures the kernel-smoothed dose-response curve of DoseResponseTMLE, fitted "
        "directly or through CausalStudy, which is no Target and no fit of a point row. "
        "cleverly.estimators.dose_response."
        "DOSE_RESPONSE_MEASURED, not a support row, records the configurations the study "
        "licenses, and a pair below the Kish floor reads experimental (low_dose_support_plugin)."
    ),
    "dose-response-near-floor": (
        "It measures the interval of DoseResponseTMLE pairs just above the Kish floor, which is "
        "no Target and no fit of a point row. cleverly.estimators.dose_response."
        "DOSE_RESPONSE_NEAR_FLOOR_MEASURED, not a support row, records the configurations it "
        "measures, and the limits of those pairs carry its numbers."
    ),
    "missingness-tilt-inference": (
        "It measures the targeted missingness tilt's intervals off gamma = 0, a sensitivity "
        "reading of a fit and no fit of a point row. The missingness_tilt_interval instrument, "
        "not a support row, records the configurations the study licenses."
    ),
    "mediation-static": (
        "It measures the static interventional and natural mediation effects of MediationTMLE, "
        "fitted directly or through CausalStudy, which is no Target and no fit of a point row. "
        "cleverly.estimators.mediation.MEDIATION_MEASURED, not a support row, records the "
        "configurations the study licenses, and mediation_support reads it."
    ),
    "mediation-incremental": (
        "It measures the incremental (IPSI) mediation effects of MediationTMLE, fitted directly "
        "or through CausalStudy, which is no Target and no fit of a point row. "
        "cleverly.estimators.mediation.MEDIATION_MEASURED, not a support row, records the "
        "configurations the study licenses, and mediation_support reads it."
    ),
    "mediation-incremental-slow-g": (
        "It publishes the incremental mediation effects of MediationTMLE under a slowly learned "
        "treatment model under the reporting policy and licenses no configuration. The gated "
        "record mediation-incremental is the evidence of the incremental mediation support."
    ),
    "dose-response-npcausal": (
        "It compares the kernel-smoothed dose-response curve of DoseResponseTMLE with npcausal "
        "ctseff, which is no Target and no fit of a point row. Each pair's interval takes its "
        "status from the fit's own support report, not from a support row."
    ),
    "omitted-variable-bound-se": (
        "It measures the standard error of a sensitivity bound. The bound carries its own "
        "status and is no fit of a row."
    ),
    "ovb-limit-coverage": (
        "It measures the coverage of the omitted-variable bound limits of X82 part G. A limit "
        "is no estimate, and VERDICT_EVIDENCE, not a support row, records what the study "
        "licenses."
    ),
    "marginal-bound-limit-coverage": (
        "It measures the coverage of the marginal sensitivity bound limits of X82 part H. A "
        "limit is no estimate, and VERDICT_EVIDENCE, not a support row, records what the study "
        "licenses."
    ),
    "learned-rule-ovb-limits": (
        "It measures the coverage of the omitted-variable bound limits of a learned-rule fit "
        "and of the value of the optimal rule (X11 part (n2)). A limit is no estimate, and "
        "VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "ovb-limit-default-level": (
        "It measures the coverage of the omitted-variable bound limits at the level the package "
        "reports by default. A limit is no estimate, and VERDICT_EVIDENCE, not a support row, "
        "records what the study licenses."
    ),
    "ovb-limit-plain": (
        "It measures the coverage of the omitted-variable bound limits of a complete-data fit of "
        "two arms. A limit is no estimate, and VERDICT_EVIDENCE, not a support row, records what "
        "the study licenses."
    ),
    "evalue-limit-coverage": (
        "It measures the coverage of the risk-ratio intervals that two E-value limits map. "
        "VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "calibration-slope-warning": (
        "It measures the rate of a diagnostic warning. The warning is no estimate."
    ),
    "inverse-weight-calibration": (
        "It measures the size and power of the inverse-weight calibration test and of the "
        "covariate-balance null bands, diagnostic readings of a fitted score. A reading is no "
        "estimate."
    ),
    "inverse-weight-calibration-longitudinal": (
        "It measures the size and power of the longitudinal inverse-weight calibration members "
        "and of the over-time covariate-balance null bands, diagnostic readings of fitted "
        "factors. A reading is no estimate."
    ),
    "inverse-weight-calibration-families": (
        "It measures the size and power of the inverse-weight calibration families of a fit "
        "that divides by more than one score, diagnostic readings of fitted members. A reading "
        "is no estimate."
    ),
    "refuter-calibration-longitudinal": (
        "It measures the size and power of refutation verdict rules. A verdict is no estimate, "
        "and VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "refuter-calibration-point": (
        "It measures the size and power of refutation verdict rules. A verdict is no estimate, "
        "and VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "refuter-calibration-band": (
        "It measures the size and power of refutation verdict rules. A verdict is no estimate, "
        "and VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "refuter-calibration-continuous-survival": (
        "It measures the size and power of refutation verdict rules. A verdict is no estimate, "
        "and VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "survival-calibration-continuous": (
        "It measures the size and power of the censored PIT of a continuous-time survival "
        "fit's survival and censoring curves. A verdict on a nuisance curve is no estimate, and "
        "VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "survival-calibration-local": (
        "It measures the size and power of the local calibration test of a continuous-time "
        "survival fit's survival and censoring curves. A verdict on a nuisance curve is no "
        "estimate, and VERDICT_EVIDENCE, not a support row, records what the study licenses."
    ),
    "longitudinal-calibration": (
        "It measures the size and power of the path calibration readings of a longitudinal or "
        "continuous-time longitudinal fit's event, censoring and visit hazards. A verdict on a "
        "nuisance hazard is no estimate, and VERDICT_EVIDENCE, not a support row, records what "
        "the study licenses."
    ),
    "refuter-sampled": (
        "It measures the size and power of refutation verdict rules on a sample of the units. A "
        "verdict is no estimate, and a sampled call reads the existing VERDICT_EVIDENCE rows at "
        "its sampled baseline's configuration."
    ),
    "learned-rule-cvtmle-boundary": (
        "It reports truth rows at the exceptional and weak-blip laws, has no property cell, "
        # Roadmap: F27.
        "and licenses no configuration."
    ),
    "continuous-time-survival": (
        "It measures ContinuousSurvivalTMLE, which no support key reads: the continuous-time fit "
        "has no node structure to classify. cleverly.survival.result.continuous_survival_support, "
        "not a support row, records the configurations the study licenses."
    ),
    "continuous-survival-functionals": (
        "It measures ContinuousSurvivalTMLE with restricted_horizons=, which no support key "
        "reads: the continuous-time fit has no node structure to classify. "
        "cleverly.survival.result.continuous_survival_support, not a support row, records the "
        "configurations the study licenses."
    ),
    "continuous-survival-causes": (
        "It measures ContinuousSurvivalTMLE with one cause and with three, which no support key "
        "reads: the continuous-time fit has no node structure to classify. "
        "cleverly.survival.result.continuous_survival_support, not a support row, records the "
        "numbers of causes the study licenses (MEASURED_CAUSES)."
    ),
    "continuous-time-longitudinal": (
        "It measures ContinuousLongitudinalTMLE, which no support key reads: the continuous-time "
        "fit has no node structure to classify. "
        "cleverly.survival.longitudinal_result.continuous_longitudinal_support, not a support "
        "row, records the configurations the study licenses."
    ),
    "continuous-survival-bootstrap": (
        "It measures the full-refit bootstrap interval of an in-sample ContinuousSurvivalTMLE "
        "fit, which no support key reads: the continuous-time fit has no node structure to "
        "classify. cleverly.survival.result.continuous_bootstrap_support, not a support row, "
        "labels every bootstrap interval of the engine."
    ),
    "continuous-survival-bootstrap-cross-fitted": (
        "It reports the full-refit bootstrap interval of the default, cross-fitted "
        "ContinuousSurvivalTMLE fit with no verdict, which no support key reads: the "
        "continuous-time fit has no node structure to classify. "
        "cleverly.survival.result.continuous_bootstrap_support, not a support row, labels every "
        "bootstrap interval of the engine."
    ),
    "continuous-survival-early-interval": (
        "It measures a Student t reference for the risks and risk differences of "
        "ContinuousSurvivalTMLE, which no support key reads: the continuous-time fit has no node "
        "structure to classify, and the t did not ship (CURVE_T_RISKS is false)."
    ),
    "continuous-survival-variance": (
        "It measures the default switched variance of ContinuousSurvivalTMLE, which no support "
        "key reads: the continuous-time fit has no node structure to classify. "
        "cleverly.survival.result.continuous_survival_support, not a support row, applies the "
        "floors the study measured."
    ),
    "adaptive-iptw-pairing": (
        "It pairs the gate study's fits with R drtmle replicate by replicate, has no property "
        "cell, and licenses no configuration. The gate study adaptive-iptw is the evidence of "
        "the AI rows."
    ),
    "two-phase-tmle-small": (
        "It publishes the two-phase-tmle law, arms and primary reading at n = 1,000 under the "
        "reporting policy, has no property cell, and licenses no configuration. The gated "
        "record two-phase-tmle is the evidence of the T-two-phase-tmle rows."
    ),
    "case-control-known-prevalence-small": (
        "It publishes the case-control-known-prevalence law, designs and primary reading at 500 "
        "cases under the reporting policy, has no property cell, and licenses no configuration. "
        "The original case-control-known-prevalence study at 2,000 cases established the "
        "T-case-control rows. Its current reporting record retains both rows with the "
        "design I calibration limitation under X315-calibrated-variance."
    ),
    "variable-importance": (
        "It measures the step-down max-T adjustment of rank_exposures, a joint claim over "
        "separate candidate fits that no support key reads. "
        "cleverly.exposure_ranking.exposure_ranking_support, not a support row, records the "
        "configurations the study licenses."
    ),
    "cumulative-bound-rate": (
        "It measures LTMLE and SDR horizon intervals under the fixed and the rate-shrinking "
        'cumulative bound to set the default g_bounds="auto" and the withholding rule, past '
        "which an estimate takes truncated_cumulative_plugin and reports no interval. No support "
        "row was declared before the run, so the study licenses none and moves no label (X164-F5)."
    ),
}

#: The fixed treatment bound each row's studies ran, where it is narrower than the default
#: threshold ``(0.01, 0.99)`` (:func:`cleverly._support.truncation_reason`). An entry is the
#: narrowest bound any evidence cell of the row ran and passed at, since that cell measured the
#: row's interval at that bound: T02.binary, D12 and C12.greedy ran ``(0.025, 0.975)`` in one
#: cell and ``"auto"`` or the default in others. C11 has none: its ``bounds_active`` cell ran
#: ``(0.05, 0.95)`` by ``g_bounds_by_cell`` and is measured against the clipped parameter, not
#: the ATE. A row of a declared mechanism needs none, since ``g_bounds`` does not reach its
#: estimate. ``tests/unit/test_truncation_label.py`` checks each entry against the manifests.
STUDIED_G_BOUNDS: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    dict.fromkeys(
        (
            "T02.binary",
            "T02.continuous",
            "T03.binary",
            "T03.continuous",
            "T04",
            "T05.binary",
            "T05.continuous",
            "T08",
            "D02",
            "C01.greedy",
            "C01.ordered",
            "C01.discrete",
            "C03",
            "C03.stacked",
            "C04",
            "C09.lasso",
            "C09.learners",
            "C10.in_sample",
            "C10.stacked",
            "C10.multi_arm",
            "C10.missing_outcome",
            "C10.clustered",
            "C12.greedy",
            "D12",
        ),
        (0.025, 0.975),
    )
)

#: The most columns per effective unit of an in-sample outcome regression that a point label
#: extends to: rows, clusters whose treatment shares differ, and either in the smallest treatment
#: group (:mod:`cleverly._design_width`). It is a tolerance and not a theorem: the largest
#: two-decimal ratio at which ``2 Phi(1.96 (1 - d/m)) - 1`` loses at most half a percentage point
#: of coverage. It comes from that formula, not from where a study cell failed.
#: A regression of a binary outcome keeps it also on four times its effective events, or non-events
#: where those are fewer: one column for 12.5 of them.
DESIGN_WIDTH_LIMIT: Final[float] = 0.02

#: The most columns per cluster when treatment shares do not differ between clusters, beside
#: :data:`DESIGN_WIDTH_LIMIT` on the rows. It is the size that was measured, not a derived number.
CLUSTER_WIDTH_CAP: Final[float] = 0.20

#: The designs past those limits that a gated cell ran for a row: the most columns, the fewest
#: units and the unit (:data:`cleverly._design_width.WidthUnit`). Both bounds apply, because the
#: ratio alone would let 15 columns through on 200 clusters. A pair answers only the pooled ratio
#: of its own unit. The 3 columns on 10 clusters are the fewest clusters of
#: ``clustered-few-cluster-tmle``. The 3 on 40 are ``whole_40`` of ``in-sample-design-width``,
#: whose fits read ``T11.in_sample``. ``T12`` takes the same pair, because the width moves the
#: standard error and not the reference: ``whole_80`` of that study is the same design at the
#: fewest whole-treated clusters that read ``T12``, under its normal reference. Those of a
#: longitudinal row are in :mod:`cleverly._studied_widths`.
STUDIED_DESIGNS: Final[Mapping[str, tuple[StudiedDesign, ...]]] = MappingProxyType(
    {
        "T11.in_sample": (
            StudiedDesign(3, 40, "clusters"),
            StudiedDesign(3, 10, "equal_clusters"),
        ),
        "T12": (StudiedDesign(3, 40, "clusters"),),
        **LONGITUDINAL_DESIGNS,
    }
)

#: The most columns and the fewest rows of the studies of an in-sample learned rule (``T43`` and
#: ``T57.in_sample``). A rule learned and scored on the same rows is biased upward, which no ratio
#: describes, so the label goes no further than this design.
LEARNED_RULE_DESIGN: Final[tuple[int, int]] = (6, 2000)

#: The constructor options that stay out of a key, each with a file that states the option. An
#: option here changes how a nuisance is fitted or how a run is seeded and scheduled, and a
#: study covers the target at every value. A row names a learner class only where it sets
#: ``learners``. ``g_bounds`` is not here: a fixed bound narrower than the one a row's studies
#: ran, and than ``"auto"``, makes the fit experimental through the truncation condition.
#: ``n_folds`` stays out of every key, but a repeated structural key holds the realized fold
#: count of its splits as ``outer_folds`` (``structural_key``, X165-F10b): the few-fold defect
#: of a structural fit was measured, so its repeated rows cover the fold count they measured.
OPTION_ALLOWLIST: Final[Mapping[str, str]] = {
    "outcome_learner": "src/cleverly/estimators/tmle.py",
    "treatment_learner": "src/cleverly/estimators/tmle.py",
    "missingness_learner": "src/cleverly/estimators/tmle.py",
    "intermediate_learner": "src/cleverly/estimators/tmle.py",
    "reduced_outcome_learner": "src/cleverly/estimators/iptw.py",
    "pseudo_learner": "docs/technical-reference/longitudinal-tmle.md",
    "censoring_learner": "docs/technical-reference/longitudinal-tmle.md",
    "n_folds": "docs/technical-reference/cv-tmle.md",
    "learner_folds": "docs/technical-reference/longitudinal-tmle.md",
    "random_state": "src/cleverly/estimators/tmle.py",
    "n_jobs": "src/cleverly/estimators/tmle.py",
    "run_id": "src/cleverly/estimators/tmle.py",
}


@dataclass(frozen=True)
class TheoryAnchor:
    """Where the theory of one target family is checked.

    Parameters
    ----------
    row : str
        The first cell of the row of ``docs/technical-reference/evidence.md`` that covers the
        family. Empty when that page has no row for the family yet.
    instruments : tuple of str
        The exact-law and Gateaux files of the family, relative to the repository root.
    """

    row: str
    instruments: tuple[str, ...]


def _anchor(row: str, *instruments: str) -> TheoryAnchor:
    return TheoryAnchor(row, instruments)


#: The theory anchor of each family a key can hold. A family with no anchor has no exact-law or
#: theory row, and a fit that reports it is experimental.
FAMILY_THEORY: Final[Mapping[str, TheoryAnchor]] = {
    "P1": _anchor("`ate`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux.py"),
    "P2": _anchor("`rr`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux.py"),
    "P3": _anchor("`att`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux.py"),
    "P4": _anchor("`par`", "tests/discrete_law.py", "tests/discrete_law_mar.py"),
    "P5": _anchor(
        "`ey_regime`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux_regime.py"
    ),
    "P6": _anchor(
        "`ey_regime`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux_regime.py"
    ),
    "P7": _anchor(
        "`ey_policy`", "tests/discrete_law_shift.py", "tests/unit/test_influence_gateaux_shift.py"
    ),
    "P8": _anchor(
        "`ey_rr_tilt`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux_rr_tilt.py"
    ),
    "P9": _anchor(
        "`ey_ipsi`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux_ipsi.py"
    ),
    "P10": _anchor("`msm`", "tests/discrete_law.py", "tests/unit/test_influence_gateaux_msm.py"),
    "P11": _anchor("`ey_learned_rule`", "tests/discrete_law.py"),
    "P12": _anchor("`ey_optimal_rule`", "tests/unit/test_learned_rule_optimal.py"),
    # P1 part (a): the exact-law point and influence-curve checks of both projections.
    "P13": _anchor(
        "`cate_projection`", "tests/discrete_law.py", "tests/unit/test_effect_modification_exact.py"
    ),
    "P14": _anchor(
        "`log_crr_projection`",
        "tests/discrete_law.py",
        "tests/unit/test_effect_modification_exact.py",
    ),
    "blips": _anchor(
        "structural nested mean model (`StructuralNestedMean`)",
        "tests/discrete_law_structural.py",
        "tests/unit/test_structural_nested_mean.py",
    ),
    "blip_projection": _anchor(
        "blip projection (`BlipProjection`)",
        "tests/discrete_law_blip.py",
        "tests/unit/test_blip_projection_exact.py",
    ),
    "end_of_study": _anchor(
        "end-of-study, static and dynamic regimens",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_influence_gateaux_longitudinal.py",
    ),
    "survival": _anchor(
        "absorbing survival curve",
        "tests/discrete_law_survival.py",
        "tests/unit/test_influence_gateaux_survival.py",
    ),
    "competing": _anchor(
        "competing-risks cumulative incidence",
        "tests/discrete_law_competing.py",
        "tests/unit/test_influence_gateaux_competing.py",
    ),
    "repeated": _anchor(
        "repeated outcome means over horizons",
        "tests/discrete_law_repeated.py",
        "tests/unit/test_influence_gateaux_repeated.py",
    ),
    "regimens": _anchor(
        "end-of-study, static and dynamic regimens",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_influence_gateaux_longitudinal.py",
    ),
    "static": _anchor(
        "end-of-study, static and dynamic regimens",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_influence_gateaux_longitudinal.py",
    ),
    "msm": _anchor(
        "working model over regimen/horizon cells",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_influence_gateaux_longitudinal_msm.py",
    ),
    "stochastic": _anchor(
        "known stochastic categorical policies",
        "tests/discrete_law_longitudinal_policy.py",
        "tests/unit/test_influence_gateaux_longitudinal_policy.py",
    ),
    "mtp": _anchor(
        "",
        "tests/discrete_law_longitudinal_mtp.py",
        "tests/unit/test_influence_gateaux_longitudinal_mtp.py",
    ),
    "tilt": _anchor(
        "",
        "tests/discrete_law_longitudinal_ipsi.py",
        "tests/unit/test_influence_gateaux_ipsi.py",
    ),
    # A known rule evaluated on simulated covariates (the parametric g-formula only): its exact
    # laws are the g-formula's own (W1 to W10 read rules on the simulated history).
    "rule": _anchor(
        "parametric g-formula (`ParametricGFormula`)",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_parametric_gformula.py",
    ),
    "separable": _anchor(
        "separable effects on competing events",
        "tests/discrete_law_point_survival.py",
        "tests/unit/test_separable_effects_law.py",
    ),
    # X11 (b), (b2): with each fold's rules held fixed the learned fit is the known
    # ``DynamicRegimen`` fit bit for bit, so the dynamic-rule oracle covers it fold by fold at
    # two nodes; at three the K-node witnesses tie it to the known fit and a longhand.
    "learned": _anchor(
        "a learned regimen (`LearnedRegimen`) at two or more nodes, the stacked value "
        "$\\sum_v (n_v/n)\\Psi_{d_{nv}}$",
        "tests/discrete_law_longitudinal.py",
        "tests/unit/test_influence_gateaux_longitudinal.py",
        "tests/unit/test_longitudinal_learned_regimen.py",
        "tests/unit/test_longitudinal_learned_regimen_k.py",
    ),
}


# ------------------------------------------------------------------ band cells


#: The band cells that license each row's ``band`` kind, as ``"<study directory>:<cell>"``
#: (band-finite-sample plan, section 4.5). A cell maps to a row only where the fit that
#: produces the cell falls under the row's key, checked against the study's design module
#: named beside each entry. ``tests/unit/test_band_cell_mapping.py`` requires an entry for every
#: row that licenses ``band``, and a positive band cell of a cited study behind each entry.
BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    # default_bands._default_fit: the shipped TMLE() default, inherited through the study
    # default-simultaneous-bands.
    "T02.binary": (_band("default_bands", "default_fit"),),
    # mar_attributable_properties.BAND_SCENARIOS: each label refits its scenario with
    # canonical_mar_attributable.fit_cleverly, in sample unless the scenario is a CV-TMLE one.
    "T25": (_band("tmle_mar_attributable", "attributable_binary"),),
    # mar_arm_indexed_cvtmle_properties._fit_replication: the band reads the stacked
    # interval_calibration fit of law l1 to l4 (mar_arm_indexed_laws.LAWS).
    "T26.binary": (
        _band("tmle_mar_arm_indexed_cvtmle", "l1"),
        _band("tmle_mar_attributable", "attributable_binary_cvtmle"),
    ),
    "T26.continuous": (_band("tmle_mar_arm_indexed_cvtmle", "l2"),),
    "T26.three_arm": (_band("tmle_mar_arm_indexed_cvtmle", "l3"),),
    "T26.three_arm_continuous": (_band("tmle_mar_arm_indexed_cvtmle", "l4"),),
    "T29.three_arm": (_band("tmle_mar_attributable", "attributable_three_arm"),),
    "T29.weighted": (_band("tmle_mar_attributable", "attributable_weighted"),),
    "T29.clustered": (_band("tmle_mar_attributable", "attributable_clustered"),),
    # multi_arm_mar_drtmle_properties._fit_drawn: canonical_multi_arm_mar_drtmle.fit_cleverly,
    # randomized in-sample DRTMLE at three arms.
    "D09": (_band("drtmle_mar_multi_arm", "arms"),),
    # ctmle_oat_per_arm_parametric_extensions_properties._joint_rows: one band per fit group.
    "C11.binary": (_band("ctmle_oat_per_arm_parametric_extensions", "binary_population"),),
    "C11.k_arms": (_band("ctmle_oat_per_arm_parametric_extensions", "three_arm"),),
    "C11.stacked_k_arms": (_band("ctmle_oat_per_arm_parametric_extensions", "three_arm_crossfit"),),
    # adaptive_iptw_properties._band_row: the targeted form with known arms.
    "AI.known_arms.targeted": (_band("adaptive_iptw", "known_band"),),
    # ltmle_properties._fit_replication: the in-sample correctly specified fit.
    "G01": (_band("ltmle", "regimens"),),
    # clustered_crossfit_ltmle_properties._band_rows: cross-fitted LTMLE on clusters.
    "G05.cross_fitted": (_band("lmtp_clustered_ltmle", "clustered_regimens"),),
    # stochastic_categorical_ltmle_properties._band_rows: in-sample static and known stochastic
    # categorical regimens.
    "G08.in_sample": (_band("stochastic_categorical_ltmle", "primary"),),
    # longitudinal_mtp_properties._band_rows: in-sample two-node continuous MTP.
    "G10.continuous": (_band("longitudinal_mtp", "primary"),),
    # ltmle_survival_properties.fit and fit_curve: in-sample survival LTMLE.
    "G11": (
        _band("ltmle_survival", "all_reported"),
        _band("ltmle_survival", "curve_always"),
    ),
    # ltmle_competing_properties.fit, n_folds=1, with joint_cells=True for this study.
    "G13.in_sample": (
        _band("lmtp_ltmle_competing", "all_reported"),
        _band("lmtp_ltmle_competing", "curve_always"),
    ),
    # The point-survival studies band only the survival_t5 fit (``joint = label ==
    # "survival_t5"`` in each properties module).
    "G14.survival": (_band("point_survival", "all_reported"),),
    "G17.survival": (_band("point_survival_crossfit", "all_reported"),),
    "G30.survival": (_band("point_survival_hazard", "all_reported"),),
    "G31.survival": (
        _band("point_survival_curve", "all_reported"),
        _band("point_survival_curve", "curve_arm0"),
        _band("point_survival_curve", "curve_arm1"),
    ),
    "G32.survival": (
        _band("point_survival_curve_crossfit", "all_reported"),
        _band("point_survival_curve_crossfit", "curve_arm0"),
        _band("point_survival_curve_crossfit", "curve_arm1"),
    ),
    # crossfit_longitudinal_msm_properties._band_rows: the cross-fitted MSM projection.
    "G20": (_band("lmtp_ltmle_msm", "cross_fitted_msm"),),
    # ltmle_repeated_properties._fit_drawn: the in-sample estimated_mechanisms fit.
    "G27": (_band("ltmle_repeated", "all_reported"),),
    # ipsi_repeated_properties._fit_drawn: the in_sample configuration.
    "G37.in_sample": (_band("ipsi_repeated", "all_reported"),),
    # longitudinal_sdr_properties._band_rows: discrete_fit runs _sdr with n_folds=N_FOLDS, a
    # cross-fitted SDR fit, so G23.in_sample has no band cell.
    "G23.cross_fitted": (_band("longitudinal_sdr", "six_regimens"),),
    # longitudinal_incremental_properties._band_rows: cross-fitted IPSI.
    # The cell's grid is geomspace(0.25, 4): a superset of the row's tilt ratio of 2 (X157-F3).
    "G33.cross_fitted": (_band("npcausal_longitudinal_incremental", "nine_tilts"),),
    # longitudinal_incremental_dropout_properties._band_drawn: the band reads the five-fold
    # fit; the one-fold fit there gives a pointwise cell only.
    "G34.survival.cross_fitted": (_band("longitudinal_incremental_dropout", "survival_grid"),),
    # sdr_repeated_properties._fit_drawn: the in_sample configuration.
    "G38.in_sample": (_band("sdr_repeated", "all_reported"),),
    # longitudinal_repeated_crossfit_properties.BANDS: each band label's fit set and scenario.
    "G44.law_d.tmle": (_band("longitudinal_repeated_crossfit", "d_ltmle"),),
    "G44.law_d.sdr": (_band("longitudinal_repeated_crossfit", "d_sdr"),),
    "G44.law_s": (_band("longitudinal_repeated_crossfit", "s_ltmle"),),
    "G44.law_c": (_band("longitudinal_repeated_crossfit", "c_ltmle"),),
    "G44.law_m": (_band("longitudinal_repeated_crossfit", "m_ltmle"),),
    "G44.law_i": (_band("longitudinal_repeated_crossfit", "i_ipsi"),),
    # long_horizon_properties.fit_key: the joint arm of the K = 5 binary fit set.
    "G46.tmle.binary_k5": (_band("long_horizon_ltmle", "k5"),),
    # hazard_msm_properties: the joint fit of the four survival-law coefficients.
    "G60.survival": (_band("hazard_msm", "survival_logit_coefficients"),),
    # hazard_mtp_properties: each fit label's band over every risk and contrast of both curves.
    "G61.levels": (_band("hazard_mtp", "levels_curve"),),
    "G61.density": (_band("hazard_mtp", "gaussian_density_curve"),),
    # hazard_multinode_properties: each regimen fit label's band over every risk and contrast.
    "G62.three_node": (_band("hazard_multinode", "base_curve"),),
    "G62.four_node": (_band("hazard_multinode", "four_curve"),),
    # hazard_time_varying_properties: each fit label's band over every risk and contrast.
    "G63.held.in_sample": (_band("hazard_time_varying", "one_cause_curve"),),
    "G63.held.competing": (_band("hazard_time_varying", "competing_curve"),),
    # hazard_time_varying_multinode_properties: the band over every risk and contrast.
    "G63.multinode.in_sample": (_band("hazard_time_varying_multinode", "multinode_curve"),),
    # stratified_tmle_properties._calibration with crossfit=True: the default cross-fitted fit
    # with baseline strata, ("ey", "ate"), under the row's key (stacked, strata).
    "T14": (_band("tmle3_stratified", "crossfit_strata"),),
    # stratified_tmle_properties._calibration with crossfit=False: the default in-sample fit
    # with baseline strata over the 24 parameters, under the row's key (in-sample, strata).
    "T13": (_band("tmle3_stratified", "strata"),),
}

_DEFAULT_BANDS_REASON = (
    "It measures the shipped default band of the configuration of row {row}, which does not "
    "cite default-simultaneous-bands."
)

#: The positive band cells of the studies cited by a band row that license no row, with the
#: reason. Each default_bands cell measures another configuration's default band
#: (default_band_properties.SOURCES); the row named is the one that configuration classifies onto.
UNMAPPED_BAND_CELLS: Final[Mapping[str, str]] = {
    _band("default_bands", setting): _DEFAULT_BANDS_REASON.format(row=row)
    for setting, row in (
        ("ordinary_binary", "T01.binary"),
        ("fold_evaluated", "T03.binary"),
        ("weighted", "T06"),
        ("learned_weighted", "T07"),
        ("missing_outcome", "T25"),
        ("missing_outcome_drtmle", "D08"),
        ("drtmle", "D01"),
        ("multi_arm_drtmle", "D02"),
        ("cde_z1", "T30"),
        ("point_msm", "T18"),
        ("clustered", "T10.unweighted"),
        ("shift_grid", "T21"),
        ("incremental_grid", "T23"),
        ("stochastic_regimes", "T20"),
        ("deterministic_regimes", "T19"),
        ("ltmle_crossfit", "G02"),
        ("survival_crossfit", "G12"),
        ("competing_crossfit", "G13.cross_fitted"),
        ("weighted_ltmle", "G03"),
        ("weighted_ltmle_crossfit", "G04"),
        ("categorical_ltmle_crossfit", "G08.cross_fitted"),
        ("longitudinal_msm", "G19"),
    )
} | {
    # Rows that cite default-simultaneous-bands for a red reading of their own default band.
    _band("default_bands", "cde_z0"): (
        "It measures the default band of the configuration of row T30, which licenses the t band "
        "alone, and it is red; the row carries the reading as a band shortfall."
    ),
    _band("default_bands", "categorical_ltmle"): (
        "It measures the default band of the configuration of row G08.in_sample and it is red; "
        "the row carries the reading as a band shortfall."
    ),
    # band-t-reference-held-out: the held-out cell of the t reference (Fix-2 plan 5.2).
    _t_band("band_t_reference_held_out", "strata_n1000"): (
        "Held out and declared at risk: it tests the rule out of sample on the strata law at "
        "n = 1,000 and licenses no row."
    ),
}
