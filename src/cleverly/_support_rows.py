"""The support registry: the rows that every fit is classified against, joined from the families.

Each row names one configuration that a registered study covers, the kinds of inference the
study licenses there, and the study cells that license it. The rows are explicit tuples: a
row covers a set of values on one axis only where
:func:`~cleverly._support_families._build.rows_over` expands it into one row per value, and each
expanded row has a case in ``tests/studies/support_cases.py``.

The row ids follow ``docs/roadmap.md`` and the support inventory: ``T`` for ordinary TMLE,
``D`` for DR-TMLE, ``C`` for C-TMLE, ``AI`` for the adaptive-propensity IPTW, ``RZ`` for the
direct Riesz regressions and ``G`` for the longitudinal estimators. A suffix names the expanded
value.

**Where to edit.** A row lives in the module of its estimator family under
``cleverly/_support_families``, with its entries in the tables of :data:`FAMILY_TABLES`. This
module joins them, so a change to one family edits one file. A study that licenses no row goes in
``_exempt.py`` there. The order of the rows below is behaviour: a fit that matches no row names
the nearest one, and the first wins a tie.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from types import MappingProxyType, ModuleType
from typing import Any, Final

from ._design_width import StudiedDesign
from ._reruns_pending import pending_limits
from ._studied_widths import CONCENTRATED_LIMIT, LONGITUDINAL_DESIGNS, width_limits
from ._support import (
    CLUSTER_COUNT,
    CLUSTER_SIZE,
    DEFAULT_BAND_OPTION,
    T_BAND_OPTION,
    SupportKey,
    SupportRow,
    _analytic_riesz_twin,
)
from ._support_families import (
    _adaptive_iptw,
    _build,
    _ctmle,
    _drtmle,
    _exempt,
    _gformula,
    _hazard,
    _ipsi,
    _limits,
    _long_horizon,
    _ltmle,
    _mtp,
    _projection,
    _riesz,
    _sampling,
    _sdr,
    _structural,
    _survival,
    _theory,
    _tmle,
)
from ._support_families._build import (
    BINARY,
    POLICY_STUDY,
    RatioCell,
    _RestrictedCalibration,
    declares_point_ratio,
    default_options,
    long_row,
    merge_rows,
    point_row,
    rows_over,
)
from ._support_families._exempt import EXEMPT_STUDIES, UNMAPPED_BAND_CELLS
from ._support_families._limits import (
    CLUSTER_WIDTH_CAP,
    DESIGN_WIDTH_LIMIT,
    LEARNED_RULE_DESIGN,
    OPTION_ALLOWLIST,
)
from ._support_families._projection import (
    PROJECTION_BAND_DRAWS,
    PROJECTION_BAND_OPTION,
    _projection_composition_rows,
)
from ._support_families._theory import FAMILY_THEORY, TheoryAnchor
from ._support_families._tmle import (
    _SHIFT_PAIR_LIMITS,
    STUDIED_SHIFT_PAIRS,
    T21_PRIMARY_BINS,
    T21_PROPERTY_BINS,
    T21_PROPERTY_SHIFT,
    measured_shifts,
    shift_description,
)

__all__ = [
    "ADAPTIVE_LEARNER_NOTES",
    "BAND_CELLS",
    "BAND_OPTION_DRAWS",
    "CLUSTER_COUNTS",
    "CLUSTER_LIMITS",
    "CLUSTER_WIDTH_CAP",
    "DEFAULT_BAND_DRAWS",
    "DESIGN_WIDTH_LIMIT",
    "EXEMPT_STUDIES",
    "FAMILY_THEORY",
    "LEARNED_RULE_DESIGN",
    "LONGITUDINAL_ROWS",
    "MEASURED_LIMITS",
    "OPTION_ALLOWLIST",
    "POINT_RATIOS",
    "POINT_ROWS",
    "POLICY_CELLS",
    "POLICY_NOTES",
    "POLICY_STUDY",
    "PROJECTION_BAND_CELLS",
    "PROJECTION_BAND_DRAWS",
    "PROJECTION_BAND_OPTION",
    "RESTRICTED_CALIBRATIONS",
    "SHORTFALLS",
    "STUDIED_DESIGNS",
    "STUDIED_G_BOUNDS",
    "STUDIED_PLANS",
    "STUDIED_POLICY_MAPS",
    "STUDIED_SHIFT_PAIRS",
    "STUDIED_TUNERS",
    "T21_PRIMARY_BINS",
    "T21_PROPERTY_BINS",
    "T21_PROPERTY_SHIFT",
    "TAIL_NOTES",
    "T_BAND_CELLS",
    "T_BAND_STUDIES",
    "UNMAPPED_BAND_CELLS",
    "RatioCell",
    "TheoryAnchor",
    "declares_point_ratio",
    "default_options",
    "long_row",
    "measured_shifts",
    "merge_rows",
    "point_row",
    "rows_over",
    "shift_description",
]

#: The family modules, in the order their tables are joined.
_FAMILIES: Final[tuple[ModuleType, ...]] = (
    _tmle,
    _drtmle,
    _ctmle,
    _adaptive_iptw,
    _projection,
    _sampling,
    _riesz,
    _ltmle,
    _sdr,
    _mtp,
    _ipsi,
    _survival,
    _hazard,
    _gformula,
    _structural,
    _long_horizon,
)

#: The tables keyed by row id that a family module may define, each for its own rows only.
#: ``TARGETS`` holds what the studies of a longitudinal row scored, and ``MEASURED_BANDS`` the
#: bands whose own cell passed over a member that no check scored alone.
FAMILY_TABLES: Final[frozenset[str]] = frozenset(
    {
        "ADAPTIVE_LEARNER_NOTES",
        "BAND_CELLS",
        "BAND_OPTION_DRAWS",
        "CLUSTER_COUNTS",
        "CLUSTER_LIMITS",
        "MEASURED_BANDS",
        "MEASURED_LIMITS",
        "POINT_RATIOS",
        "POLICY_CELLS",
        "POLICY_NOTES",
        "PROJECTION_BAND_CELLS",
        "RESTRICTED_CALIBRATIONS",
        "SHORTFALLS",
        "STUDIED_DESIGNS",
        "STUDIED_G_BOUNDS",
        "STUDIED_PLANS",
        "STUDIED_POLICY_MAPS",
        "STUDIED_TUNERS",
        "TAIL_NOTES",
        "TARGETS",
        "T_BAND_CELLS",
    }
)

#: The family tables that only point rows read, and those that only longitudinal rows read. The
#: designs of a longitudinal row are in :mod:`cleverly._studied_widths`.
_POINT_TABLES: Final = frozenset({"POINT_RATIOS", "PROJECTION_BAND_CELLS", "STUDIED_DESIGNS"})
_LONGITUDINAL_TABLES: Final = frozenset(
    {"MEASURED_BANDS", "RESTRICTED_CALIBRATIONS", "STUDIED_PLANS", "TARGETS"}
)


def _joined(name: str) -> dict[Any, Any]:
    """The entries of one table over every family, refusing a key that two families define."""
    if name not in FAMILY_TABLES:
        raise RuntimeError(f"{name} is not a table of the support families")
    found: dict[Any, Any] = {}
    for module in _FAMILIES:
        table = getattr(module, name, {})
        if repeated := found.keys() & table.keys():
            raise RuntimeError(f"two support families define {name} for {sorted(repeated)}")
        found |= table
    return found


# Only pointwise interval coverage counts. A row can also cite studies of other targets,
# bands or refits, none of which should appear on the post-fit ratio.
POINT_RATIOS: Final[dict[str, RatioCell]] = _joined("POINT_RATIOS")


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


#: The red cells that lie inside the configuration of one row, as ``(row id, kind) -> sentence``.
#: A fit that reads the kind from the row is experimental, and the sentence gives the measured
#: number (``tests/studies/evidence/support_dispositions.py`` holds the decision of each cell).
SHORTFALLS: Final[Mapping[tuple[str, str], str]] = _joined("SHORTFALLS")

#: The measured numbers of the red cells that leave a row supported with a stated limit, by row id
#: (``tests/studies/evidence/support_dispositions.py`` holds the decision of each cell). The
#: row note prints each sentence after the limits of the row itself.
MEASURED_LIMITS: Final[Mapping[str, tuple[str, ...]]] = _joined("MEASURED_LIMITS")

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
BAND_OPTION_DRAWS: Final[Mapping[str, int]] = _joined("BAND_OPTION_DRAWS")

#: The studies whose cells license :data:`~cleverly._support.T_BAND_OPTION`, by the directory that
#: each cell of :data:`T_BAND_CELLS` starts with.
T_BAND_STUDIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "band_t_reference": "band-t-reference",
        "band_t_reference_stochastic": "band-t-reference-stochastic",
    }
)

#: The cells of :data:`T_BAND_STUDIES` that license :data:`~cleverly._support.T_BAND_OPTION` on
#: each row, written by ``_t_band`` (Fix-2 plan, section 1.1 item 4). Every cell passed its joint
#: rule, and so did its gated pointwise control; the paired gain over the normal-reference
#: control is reported and gates nothing. Each licence covers the families that the row's ``band``
#: kind covers, as a :data:`BAND_CELLS` licence does. A row named here licenses ``band``, cites the
#: study of each of its cells and lists the ``t`` triple; a row with no :data:`BAND_CELLS` entry
#: lists the ``t`` triple alone, so its default band reads experimental. The held-out
#: ``strata_n1000`` cell of ``band-t-reference-held-out`` licenses no row.
T_BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = _joined("T_BAND_CELLS")

#: The ``mtp-policy-variance`` option cells that license ``wald_policy`` on each row (Fix-5 plan,
#: section 7.3). Every cell passed its bias, its coverage floor and its SE-ratio clause, and its
#: controls failed as declared. A row named here licenses ``wald_policy`` and cites the study;
#: every other row leaves an option fit experimental. ``G39.*.tau3`` is not named: its
#: configuration was held out for the variance-learner screen, so no gated cell measures it.
POLICY_CELLS: Final[Mapping[str, tuple[str, ...]]] = _joined("POLICY_CELLS")

#: The notes of the ``variance="policy_weighted"`` readings on each row, from the committed
#: ``mtp-policy-variance`` rows: the licence's reading and condition where :data:`POLICY_CELLS`
#: names the row, and the screen reading where it does not.
POLICY_NOTES: Final[Mapping[str, tuple[str, ...]]] = _joined("POLICY_NOTES")

#: Notes of the default Wald interval from the ``mtp-policy-variance`` tail-size twins (Fix-5
#: plan, section 7.3). Each names a quantity whose committed cell sits below twice its tail size
#: and the twin that reads the interval at the gated n. Each twin passed, so no row gains a
#: shortfall. A note stands first in its row's limits, as ``_lh_note`` of ``G46`` does.
TAIL_NOTES: Final[Mapping[str, tuple[str, ...]]] = _joined("TAIL_NOTES")

#: The measured readings of ``few-cluster-adaptive-learners`` (X54 part (h)), stated on the
#: ``t``-tier rows its gated cells reach as information only. Below 40 clusters a fit with an
#: adaptive learner reads experimental (:func:`cleverly._support.adaptive_nuisance_shortfall`):
#: the study licenses no row (:data:`EXEMPT_STUDIES`), because no row certifies a learner (X129).
ADAPTIVE_LEARNER_NOTES: Final[Mapping[str, tuple[str, ...]]] = _joined("ADAPTIVE_LEARNER_NOTES")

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
    _joined("STUDIED_POLICY_MAPS")
)

#: The ``(target, tuner)`` pairs each tuned-cap row's cells fitted (mtp-tuning and
#: mtp-tuning-extensions). At the population target the curve holds the tuner's own influence
#: function, which a dose quantile and a quantile regression do not share, so a cell of one is no
#: evidence for the other. A row not here is unrestricted.
STUDIED_TUNERS: Final[Mapping[str, frozenset[tuple[str, str]]]] = MappingProxyType(
    _joined("STUDIED_TUNERS")
)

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
    _joined("CLUSTER_LIMITS")
)

#: The fewest clusters each clustered row's licensing cells drew: the smallest
#: :func:`cleverly.inference.cluster.fewest_clusters` over every registered replicate of every
#: licensing cell. A row covers a clustered fit only when the fit has at least that many
#: positive-mass clusters, over the fit and each baseline stratum (X182-F14); the library-wide
#: floors of the ``clustered`` and ``t`` tiers still apply beneath it. Keyed like
#: :data:`CLUSTER_LIMITS`, and ``tests/unit/test_cluster_limits.py`` recomputes each entry from
#: the cells' draws.
CLUSTER_COUNTS: Final[Mapping[str, int]] = MappingProxyType(_joined("CLUSTER_COUNTS"))

#: The ``projection-evidence`` band cells that license :data:`PROJECTION_BAND_OPTION` on each
#: row, written by ``_band``.  Each gated band group fits the projection under the row's key
#: (``tests/studies/projection_evidence.py``, ``band_*`` groups), and every cell passed its joint
#: rule beside a gated pointwise control that failed it.
PROJECTION_BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = _joined("PROJECTION_BAND_CELLS")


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
                evidence=tuple(
                    dict.fromkeys(
                        (*row.evidence, *(c.partition(":")[0] for c in POLICY_CELLS[row.id]))
                    )
                ),
                cells=tuple(dict.fromkeys((*row.cells, *POLICY_CELLS[row.id]))),
            )
        if T_BAND_CELLS.get(row.id):
            options = (*row.band_options, T_BAND_OPTION) if "band" in row.kinds else ()
            row = replace(
                row,
                kinds=row.kinds | {"band"},
                evidence=tuple(
                    dict.fromkeys(
                        (
                            *row.evidence,
                            *(
                                T_BAND_STUDIES[cell.partition(":")[0]]
                                for cell in T_BAND_CELLS[row.id]
                            ),
                        )
                    )
                ),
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


POINT_ROWS: Final[tuple[SupportRow, ...]] = _with_shortfalls(
    (
        *_tmle._t_rows(),
        *_drtmle._d_rows(),
        *_ctmle._c_rows(),
        *_tmle._categorical_point_rows(),
        *_adaptive_iptw._adaptive_iptw_rows(),
        *_projection._with_projection_band(
            (*_projection._projection_rows(), *_projection_composition_rows())
        ),
        *_projection._projection_evidence_rows(),
        *_projection._projection_method_rows(),
        *_tmle._x76_stopping_point_rows(),
        *_tmle._x76_by_arm_rows(),
        *_ctmle._x76_patience_rows(),
        *_tmle._x76_adjustment_rows(),
        *_sampling._known_sample_weights_point_rows(),
        *_tmle._x35_known_score_rows(),
        *_sampling._replicate_point_rows(),
        *_sampling._two_phase_rows(),
        *_sampling._case_control_rows(),
        *_riesz._riesz_direct_rows(),
    )
)


# --------------------------------------------------------------------------- longitudinal

#: Indexed by fit row, interval and statistic. The four-decision study restricts one
#: visit beyond the last risk. The held-treatment study stops at the last visit.
RESTRICTED_CALIBRATIONS: Final[Mapping[tuple[str, str, str], _RestrictedCalibration]] = (
    MappingProxyType(_joined("RESTRICTED_CALIBRATIONS"))
)

#: The rule or policy studied, for a row whose targets name one by its class and whose other
#: limits do not say which one it was.
STUDIED_PLANS: Final[Mapping[str, str]] = _joined("STUDIED_PLANS")


def _with_targets(rows: Iterable[SupportRow]) -> tuple[SupportRow, ...]:
    """Attach the measured targets, the studied plans and the studied widths to their rows."""
    measured = _joined("TARGETS")
    bands = _joined("MEASURED_BANDS")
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
            *_ltmle._g01_to_g08_rows(),
            *_mtp._g10_rows(),
            *_ltmle._g11_to_g13_rows(),
            *_survival._g14_to_g32_rows(),
            *_ltmle._g19_to_g27_rows(),
            *_ipsi._g37_rows(),
            *_sdr._g23_to_g26_rows(),
            *_ipsi._g33_to_g34_rows(),
            *_sdr._g38_rows(),
            *_gformula._g28_rows(),
            *_gformula._gformula_rows(),
            *_structural._structural_rows(),
            *_mtp._g35_to_g36_rows(),
            *_mtp._continuous_dose_rows(),
            *_ltmle._g44_rows(),
            *_survival._g45_rows(),
            *_ltmle._categorical_long_rows(),
            *_long_horizon._long_horizon_rows(),
            *_ltmle._learned_regimen_rows(),
            *_survival._eliminated_rows(),
            *_survival._separable_rows(),
            *_survival._survival_ctmle_rows(),
            *_survival._survival_dr_tmle_rows(),
            *_hazard._hazard_msm_rows(),
            *_hazard._hazard_mtp_rows(),
            *_ltmle._known_sample_weights_long_rows(),
            *_ltmle._replicate_long_rows(),
            *_hazard._hazard_multinode_rows(),
            *_hazard._hazard_time_varying_rows(),
            *_hazard._hazard_time_varying_multinode_rows(),
            *_ltmle._x76_stopping_long_rows(),
            *_ltmle._x76_trim_rows(),
            *_hazard._x80_trim_hazard_rows(),
            *_ltmle._x76_markov_rows(),
            *_structural._blip_rows(),
            *_riesz._riesz_regimen_rows(),
            *_ltmle._deep_ltmle_stack_rows(),
        )
    )
)


# ------------------------------------------------------------------ band cells and widths

#: The band cells that license each row's ``band`` kind, as ``"<study directory>:<cell>"``
#: (band-finite-sample plan, section 4.5). A cell maps to a row only where the fit that
#: produces the cell falls under the row's key, checked against the study's design module
#: named beside each entry. ``tests/unit/test_band_cell_mapping.py`` requires an entry for every
#: row that licenses ``band``, and a positive band cell of a cited study behind each entry.
BAND_CELLS: Final[Mapping[str, tuple[str, ...]]] = _joined("BAND_CELLS")

#: The fixed treatment bound each row's studies ran, where it is narrower than the default
#: threshold ``(0.01, 0.99)`` (:func:`cleverly._support.truncation_reason`). An entry is the
#: narrowest bound any evidence cell of the row ran and passed at, since that cell measured the
#: row's interval at that bound: T02.binary, D12 and C12.greedy ran ``(0.025, 0.975)`` in one
#: cell and ``"auto"`` or the default in others. C11 has none: its ``bounds_active`` cell ran
#: ``(0.05, 0.95)`` by ``g_bounds_by_cell`` and is measured against the clipped parameter, not
#: the ATE. A row of a declared mechanism needs none, since ``g_bounds`` does not reach its
#: estimate. ``tests/unit/test_truncation_label.py`` checks each entry against the manifests.
STUDIED_G_BOUNDS: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    _joined("STUDIED_G_BOUNDS")
)

#: The designs past :data:`DESIGN_WIDTH_LIMIT` and :data:`CLUSTER_WIDTH_CAP` that a gated cell ran
#: for a row: the most columns, the fewest units and the unit
#: (:data:`cleverly._design_width.WidthUnit`). Both bounds apply, because the ratio alone would let
#: 15 columns through on 200 clusters. A pair answers only the pooled ratio of its own unit. The 3
#: columns on 10 clusters are the fewest clusters of ``clustered-few-cluster-tmle``. The 3 on 40
#: are ``whole_40`` of ``in-sample-design-width``, whose fits read ``T11.in_sample``. The pair of
#: ``T12`` is ``j40`` of ``in-sample-design-width-clusters``, which ran 3 columns along the edge of
#: that row, from 40 clusters with nearly equal treatment shares to 110 clusters with 41 treated
#: whole. Those of a longitudinal row are in :mod:`cleverly._studied_widths`.
STUDIED_DESIGNS: Final[Mapping[str, tuple[StudiedDesign, ...]]] = MappingProxyType(
    {**_joined("STUDIED_DESIGNS"), **LONGITUDINAL_DESIGNS}
)


def _check_families(
    families: Iterable[ModuleType],
    shared: Iterable[ModuleType] = (_build, _exempt, _limits, _theory),
) -> None:
    """Refuse a family entry that the join would lose or that nothing would read.

    ``tests/unit/test_support_registry_layout.py`` checks the rest of the layout: that each
    entry names a row of its own family, and that every builder is listed above.

    Parameters
    ----------
    families : iterable of module
        The family modules.
    shared : iterable of module
        The modules beside them, which hold no entry of a row.

    Raises
    ------
    RuntimeError
        For a mapping whose name is not in :data:`FAMILY_TABLES`, such as a misspelt one, for a
        family table in a shared module, and for an entry of a row that is not registered or
        whose half of the registry does not read the table.
    """
    point, longitudinal = ({row.id for row in rows} for rows in (POINT_ROWS, LONGITUDINAL_ROWS))
    for module in shared:
        if found := FAMILY_TABLES & vars(module).keys():
            raise RuntimeError(f"{module.__name__} defines {sorted(found)}, which no table joins")
    for module in families:
        for name, table in vars(module).items():
            if not isinstance(table, Mapping) or name.startswith("__"):
                continue
            if name not in FAMILY_TABLES:
                private = name.startswith("_") and name.strip("_").upper() not in FAMILY_TABLES
                if private or table is STUDIED_SHIFT_PAIRS:
                    continue
                raise RuntimeError(f"{module.__name__} defines {name}, which no table joins")
            read = {
                **dict.fromkeys(_POINT_TABLES, point),
                **dict.fromkeys(_LONGITUDINAL_TABLES, longitudinal),
            }.get(name, point | longitudinal)
            unknown = {key if isinstance(key, str) else key[0] for key in table} - read
            if unknown:
                raise RuntimeError(f"{module.__name__}.{name} is not read for {sorted(unknown)}")


_check_families(_FAMILIES)
