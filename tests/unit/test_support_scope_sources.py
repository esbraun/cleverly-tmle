"""The scope each support row states, against what its studies fitted and scored.

A support row says which bands, families, ratios, tilts, policy maps and designs its studies
measured, in tables of ``cleverly._support_rows`` written by hand. Each check below builds the same
scope from the studies and compares the two for equality. So a scope that no study measured fails,
and so does a study result that the registry leaves out.

An expectation reads the registry only for the studies and cells that a row cites. It never reads
the scope under test, the limits of the row, or a label. It comes from one of three sources:

- a committed ``summary.csv`` or ``properties.csv``;
- a constant or a cell map of the study module;
- one fit of the cell, run by the study's own property loop (:func:`study_fits`). No artifact holds
  the key of a fit, so this is the only source for the row that a cell reads.

Other modules check what is left out here: the arms, reference and stacking of a ratio
(``test_point_ratio_evidence.py``), the multiplier, scale and draws of a band
(``test_band_cell_mapping.py``), the targets of a row (``test_measured_target_inventory.py``), and
the limit that a row states for a red cell (``test_support_dispositions.py``).
The ``derived`` kind of a longitudinal row is not compared: a longitudinal ratio is a target of its
own, which that inventory reads.

:data:`KNOWN` holds the differences that exist, each with its two values and its reason. A check
fails when a difference appears, changes or goes away. :data:`SAME_NUMBERS` holds the scopes that a
study covers although its fits held fewer families, because the larger fit reports the same numbers.
"""

from __future__ import annotations

import csv
import functools
import importlib
import re
import sys
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from cleverly import _design_width, _support, _support_rows
from cleverly._design_width import StudiedDesign
from cleverly._support import Classification, SupportRow, Target, registered_rows
from tests.studies import _design_width_law, support_cases
from tests.studies.evidence import replication, simultaneous
from tests.studies.evidence.registry import registered
from tests.studies.longitudinal_width_counts import BOOTSTRAP_BAND
from tests.unit._recorded_floor import without_fixed_number

pytestmark = pytest.mark.xdist_group("support_scope_sources")

ROWS: Mapping[str, SupportRow] = {row.id: row for row in registered_rows()}
STUDIES = {record.slug: record for record in registered()}
SLUGS = {record.artifacts.name: record.slug for record in registered()}
CITED = frozenset(slug for row in ROWS.values() for slug in row.evidence)

#: What a registry states and what its studies measured, by row or cell.
Differences = Mapping[str, tuple[Any, Any]]


# ------------------------------------------------------------------------------ the artifacts


@functools.cache
def artifact(slug: str, name: str) -> tuple[Mapping[str, str], ...]:
    """The rows of a committed table of a study, or none when it has no such table."""
    path = STUDIES[slug].artifacts / name
    if not path.is_file():
        return ()
    with path.open(newline="", encoding="utf-8") as handle:
        return tuple(csv.DictReader(handle))


def passing(slug: str, pattern: str) -> frozenset[str]:
    """The ``property/cell`` names of a study's passing positive cells that match ``pattern``."""
    names = {
        f"{row['property']}/{row['cell']}": row["passed"] == "True"
        for row in artifact(slug, "properties.csv")
        if row["role"] == "positive"
    }
    return frozenset(name for name, passed in names.items() if passed and re.search(pattern, name))


# ----------------------------------------------------------------------------- the studies' fits


@dataclass(frozen=True)
class Band:
    """One multiplier band that a study's fit built."""

    classification: Classification
    members: frozenset[Target | None]


@dataclass
class Seen:
    """What the fits of a cell handed the package's own readers."""

    fits: list[Classification] = field(default_factory=list)
    bands: list[Band] = field(default_factory=list)
    maps: list[tuple[str, frozenset[str]]] = field(default_factory=list)
    #: Each ratio of columns to clusters of an in-sample fit, with the clusters of its sample.
    widths: list[tuple[Any, int]] = field(default_factory=list)
    #: The rows of the estimates under each band, by the label the study gives the band.
    labels: dict[str, frozenset[str | None]] = field(default_factory=dict)

    def bands_of(self, cell: str) -> list[Band]:
        """The bands of a cell. Two fits of one key can each build one, told apart by their rows."""
        label = cell.split("/")[1].rsplit("__", 1)[0]
        rows = self.labels.get(label)
        if len(self.bands) == 1 or rows is None:
            return self.bands
        return [band for band in self.bands if row_of(band.classification) in rows]


def row_of(fit: Classification) -> str | None:
    """The id of the row a fit reads."""
    return None if fit.row is None else fit.row.id


class _Complete(BaseException):
    """Raised once every wanted cell has a fit, so the study runs no further."""


@contextmanager
def watching(slug: str = "") -> Iterator[Callable[[], Seen]]:
    """Record each classification and band of the fits inside; the call returns a fresh record.

    A fit of ``slug`` at that study's declared number is read at the default limit.
    """
    current = [Seen()]
    classify_key, band_support = _support.classify_key, _support.band_support
    point_maps, width_of, observe = (
        _support.point_policy_maps,
        _support.design_width,
        simultaneous._observe,
    )

    def classified(key: Any, *args: Any, **kwargs: Any) -> Classification:
        found = classify_key(without_fixed_number(slug, key), *args, **kwargs)
        current[0].fits.append(found)
        return found

    def banded(
        classification: Any, status: str, supports: Any, kind: Any = "band", *args: Any, **kw: Any
    ) -> Any:
        targets = tuple(kw.pop("targets", ()))
        if kind == "band" and classification is not None:
            current[0].bands.append(Band(classification, frozenset(targets)))
        kw["targets"] = targets
        return band_support(classification, status, supports, kind, *args, **kw)

    def mapped(classification: Classification, policies: Any, *args: Any, **kw: Any) -> Any:
        row = row_of(classification)
        if row is not None:
            kinds = frozenset(_support.policy_map_kind(policy) for policy in policies)
            current[0].maps.append((row, kinds))
        return point_maps(classification, policies, *args, **kw)

    def measured(estimator: Any, data: Any, *args: Any, **kw: Any) -> Any:
        width = width_of(estimator, data, *args, **kw)
        if width is not None and data.cluster is not None:
            columns, treatment = _design_width._input_columns(data, by_arm=False)
            design = _design_width.design_columns(
                estimator.outcome_learner, columns, treatment, indicators=bool(data.has_arms)
            )
            clusters = len(np.unique(data.cluster))
            current[0].widths.extend(
                (item, clusters)
                for item in _design_width._candidates(data, design, by_arm=False)
                if item.unit in ("clusters", "equal_clusters")
            )
        return width

    def observed(label: str, result: Any, estimates: Mapping[str, Any], *args: Any) -> None:
        records = [item.support for item in estimates.values()]
        rows = frozenset((record.row_record or record).row for record in records)
        current[0].labels[label.split("/")[-1]] = rows
        observe(label, result, estimates, *args)

    def restart() -> Seen:
        current[0] = Seen()
        return current[0]

    holders = [
        module
        for name, module in sorted(sys.modules.items())
        if name.startswith("cleverly") and getattr(module, "band_support", None) is band_support
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with ExitStack() as stack:
            for target, name, watcher in (
                (_support, "classify_key", classified),
                (_support, "point_policy_maps", mapped),
                (_support, "design_width", measured),
                (simultaneous, "_observe", observed),
                *((module, "band_support", banded) for module in holders),
            ):
                stack.enter_context(mock.patch.object(target, name, watcher))
            yield restart


def _loop(
    module: Any, wanted: frozenset[str], restart: Callable[[], Seen]
) -> tuple[dict[str, Seen], Exception | None]:
    """Run a study's property phase, with one fit of each group of cells that is wanted.

    A loop with no wanted cell returns no replicate.
    """
    found: dict[str, Seen] = {}

    def fit_replicates(
        keys: Sequence[Any],
        fit_one: Any,
        *,
        cell_of: Any,
        draw: Any = None,
        scenarios_of: Any = None,
        **_: Any,
    ) -> replication.Outcomes:
        groups: dict[frozenset[str], Any] = {}
        for key in keys:
            names = cell_of(key) if scenarios_of is None else scenarios_of(key)
            names = names.split(";") if isinstance(names, str) else map(str, names)
            groups.setdefault(frozenset(names), key)
        hits = {names & wanted: key for names, key in groups.items() if names & wanted}
        kept, values = [], []
        for names, key in hits.items():
            missing = names - found.keys()
            if not missing:
                continue
            seen = restart()
            values.append(fit_one(key, None if draw is None else draw(key)))
            kept.append(key)
            found.update(dict.fromkeys(missing, seen))
            if wanted <= found.keys():
                raise _Complete
        return replication.Outcomes(
            keys=kept,
            fitted=values,
            failed=[],
            failures=pd.DataFrame(columns=list(replication.FAILURE_FIELDS)),
            reused=0,
            substituted=False,
        )

    with mock.patch.object(replication, "fit_replicates", fit_replicates):
        try:
            module.generate_property_rows(n_jobs=1)
        except _Complete:
            pass
        except (ValueError, KeyError, IndexError, RuntimeError) as error:
            # A table of so few replicates can lack a cell. :func:`study_fits` needs every cell, and
            # shows this error when one is missing.
            return found, error
    return found, None


@functools.cache
def study_fits(slug: str, wanted: frozenset[str]) -> Mapping[str, Seen]:
    """One fit of each wanted ``property/cell`` of a study, by the study's own code."""
    module = importlib.import_module(str(STUDIES[slug].properties_module))
    with watching(slug) as restart:
        found, error = _loop(module, wanted, restart)
    if found.keys() != wanted:
        raise LookupError(f"{slug} fitted no {sorted(wanted - found.keys())}") from error
    return found


def cases(row: str) -> list[support_cases.RowCase]:
    """The cases of a row, each of which must run the study's own fit."""
    found = [case for case in (*support_cases.CASES, *support_cases.PLAN_CASES) if case.row == row]
    assert found, row
    for case in found:
        assert isinstance(built(case), support_cases.Observed), (row, case.cell)
    return found


@functools.cache
def built(case: support_cases.RowCase) -> Any:
    """What a case builds."""
    return case.build()


def differences(stated: Mapping[str, Any], measured: Mapping[str, Any]) -> Differences:
    """Each name whose two values differ. A side that has no value for it reads ``None``."""
    return {
        name: (stated.get(name), measured.get(name))
        for name in sorted(stated.keys() | measured.keys())
        if stated.get(name) != measured.get(name)
    }


# ------------------------------------------------------------------------------------- the bands

Cells = Mapping[str, tuple[str, ...]]


def _stated_cells(*tables: Cells) -> dict[str, frozenset[str]]:
    """The rows that each cell of the tables licenses."""
    found: dict[str, set[str]] = defaultdict(set)
    for table in tables:
        for row, names in table.items():
            for name in names:
                found[name].add(row)
    return {name: frozenset(rows) for name, rows in found.items()}


@functools.cache
def band_fits() -> Mapping[str, tuple[Band, ...]]:
    """The bands that the fit of each licensing band cell built, by ``directory:property/cell``."""
    wanted: dict[str, set[str]] = defaultdict(set)
    for name in _stated_cells(_support_rows.BAND_CELLS):
        directory, cell = name.split(":")
        wanted[directory].add(cell)
    found = {}
    for directory, names in wanted.items():
        for cell, seen in study_fits(SLUGS[directory], frozenset(names)).items():
            found[f"{directory}:{cell}"] = tuple(seen.bands_of(cell))
    return found


@functools.cache
def t_band_fits() -> Mapping[str, tuple[Band, ...]]:
    """The bands of the ``t`` band cells, each from the fit that its study declares."""
    from tests.studies import (
        band_t_reference,
        band_t_reference_properties,
        band_t_reference_stochastic,
    )

    found = {}
    for study in (band_t_reference, band_t_reference_stochastic):
        for cell in study.CELLS:
            frame, truth = band_t_reference_properties.shape(cell.source).draw(cell.n, 1)
            with watching() as restart:
                seen = restart()
                band_t_reference_properties.fit_cell(cell, frame, truth)
            directory = study.STUDY.artifacts.name
            name = f"{directory}:simultaneous_coverage/{cell.label}__t_band"
            found[name] = tuple(seen.bands)
    return found


def _band_rows(fits: Mapping[str, tuple[Band, ...]]) -> dict[str, frozenset[str | None]]:
    return {
        name: frozenset(row_of(band.classification) for band in bands)
        for name, bands in fits.items()
    }


def band_cells(table: Cells) -> Differences:
    """The rows each default band cell licenses, against the row that its own fit reads."""
    return differences(_stated_cells(table), _band_rows(band_fits()))


def t_band_cells(table: Cells) -> Differences:
    """:func:`band_cells` for the cells of the ``t`` reference."""
    return differences(_stated_cells(table), _band_rows(t_band_fits()))


def unlisted_bands(*tables: Cells) -> Differences:
    """The passing band cells, of any study a row cites, that no table names."""
    named = set(_stated_cells(*tables)) | set(_support_rows.UNMAPPED_BAND_CELLS)
    # The studentized bootstrap band is another kind, and one row licenses it.
    _, study, cell = BOOTSTRAP_BAND
    named.add(f"{STUDIES[study].artifacts.name}:{cell}")
    published = {
        f"{STUDIES[slug].artifacts.name}:{cell}"
        for slug in CITED
        for cell in passing(slug, r"^simultaneous_coverage/.*__(simultaneous_band|t_band)$")
    }
    return dict.fromkeys(sorted(published - named), (None, "passes"))


#: The longitudinal rows with a default band that declare no targets: their bands hold the
#: coefficients of a working model.
UNDECLARED = frozenset({"G20", "G44.law_m", "G60.survival"})


def measured_bands(rows: Mapping[str, SupportRow]) -> Differences:
    """The bands with a member that no cell scored alone, against ``measured_bands``.

    A member counts as scored between two scored visits of the same target, as a declared range of
    visits does. The rows that declare no targets are left out (:data:`UNDECLARED`), because no
    member of theirs is checked. So are point bands, whose families :func:`band_families` compares.
    The studentized band of ``G46.tmle.categorical_k5`` is another kind, which
    ``test_measured_targets.py`` checks.
    """
    from tests.unit import test_measured_target_inventory as inventory

    assert UNDECLARED.isdisjoint(inventory.DECLARED)

    found: dict[str, set[frozenset[Any]]] = defaultdict(set)
    for bands in band_fits().values():
        for band in bands:
            row = row_of(band.classification)
            if row is None or band.classification.key.kind == "point" or row in UNDECLARED:
                continue
            assert row in inventory.DECLARED, row
            visits: dict[Any, set[int]] = defaultdict(set)
            for target, interval, _, passed in inventory._scored(row):
                if passed and interval == "wald" and target.visit is not None:
                    visits[target.statistic, target.regimens, target.cause].add(target.visit)

            def alone(member: Any, visits: Mapping[Any, set[int]] = visits) -> bool:
                scored = visits.get((member.statistic, member.regimens, member.cause), set())
                return bool(scored) and min(scored) <= member.visit <= max(scored)

            assert None not in band.members, row
            if not all(alone(member) for member in band.members):
                found[row].add(band.members)
    stated = {
        name: set(row.measured_bands)
        for name, row in rows.items()
        if row.measured_bands and "bootstrap_band" not in row.kinds
    }
    return differences(stated, found)


# ---------------------------------------------------------------------------------- the families


def _stated_families(rows: Mapping[str, SupportRow], kind: str) -> dict[str, frozenset[str]]:
    """The families each row licenses for a kind: those of its pair, or every family of the row.

    A row with a ``band_requirement`` licenses the bands over exactly its names.
    """
    found = {}
    for name, row in rows.items():
        if kind not in row.kinds:
            continue
        found[name] = frozenset(dict(row.kind_families).get(kind, row.key.family))
        if kind == "band" and row.band_requirement is not None:
            found[name] &= {_support._ARM_FAMILIES[item] for item in row.band_requirement[0]}
    return found


def _families(fits: Iterable[Classification]) -> dict[str, frozenset[str]]:
    """The families that the fits of each row held, taken together."""
    found: dict[str, frozenset[str]] = {}
    for fit in fits:
        row = row_of(fit)
        if row is not None:
            found[row] = found.get(row, frozenset()) | fit.key.family
    return found


def band_families(rows: Mapping[str, SupportRow]) -> Differences:
    """The families of the ``band`` kind, against the fits that license each reference of a row.

    The default band and the ``t`` band have cells of their own, and each licence covers every
    family of the kind. The projection rows are left out, because each has one family.
    """
    stated: dict[str, Any] = {}
    measured: dict[str, Any] = {}
    scope = _stated_families(rows, "band")
    assert all(len(scope[row]) == 1 for row in _support_rows.PROJECTION_BAND_CELLS)
    for reference, fits in (("normal", band_fits()), ("t", t_band_fits())):
        found = _families(
            band.classification
            for name, bands in fits.items()
            if name not in _support_rows.UNMAPPED_BAND_CELLS
            for band in bands
        )
        measured |= {f"{row} {reference}": held for row, held in found.items()}
        stated |= {
            f"{row} {reference}": covered
            for row, covered in scope.items()
            if any(option[2] == reference for option in rows[row].band_options)
            and row not in _support_rows.PROJECTION_BAND_CELLS
        }
    return differences(stated, measured)


@functools.cache
def bootstrap_fits() -> Mapping[str, tuple[Classification, ...]]:
    """The fits of the passing percentile cells of each study that a row cites."""
    found: dict[str, tuple[Classification, ...]] = {}
    for slug in sorted(CITED):
        names = passing(slug, r"__percentile$|/boot_|__boot_")
        if names:
            for cell, seen in study_fits(slug, names).items():
                found[f"{slug}:{cell}"] = tuple(seen.fits)
    return found


def bootstrap_families(rows: Mapping[str, SupportRow]) -> Differences:
    """The families of the ``bootstrap`` kind, against the fits of the passing percentile cells."""
    measured = _families(fit for fits in bootstrap_fits().values() for fit in fits)
    return differences(_stated_families(rows, "bootstrap"), measured)


# ------------------------------------------------------------------------------------ the ratios


def _interval_rows(rows: Mapping[str, SupportRow]) -> dict[str, SupportRow]:
    """The point rows of a binary outcome that license an interval.

    A row that licenses the point estimate alone, such as ``C02.greedy``, has a scored ratio too,
    and its interval is withheld for every estimate. ``T01.continuous``, ``T02.continuous`` and
    ``T05.continuous`` hold the ``derived`` kind and share the cells of their binary twins, and no
    ratio of a continuous outcome is licensed.
    """
    return {
        name: row
        for name, row in rows.items()
        if row.key.kind == "point"
        and row.kinds & {"wald", "wald_t"}
        and row.key.outcome == _support_rows.BINARY
    }


def _scorers(slug: str, cell: str, fits: Iterable[Classification]) -> dict[str, frozenset[str]]:
    """The rows that a ratio cell scored, with the families of their fits.

    One key can fit several rows of a study, such as the targeted and the one-step estimator. Then
    the cell belongs to the rows that name it, by the risk ratio for both ratios.
    """
    rows = _interval_rows(ROWS)
    found = {
        row: held
        for row, held in _families(fits).items()
        if row in rows and slug in rows[row].evidence and "P2" in held
    }
    if len(found) > 1:
        named = re.sub(r"(^|[/_-])or_", r"\1rr_", cell)
        found = {row: held for row, held in found.items() if named in rows[row].cells}
        assert found, (slug, cell)
    return found


#: The point ratio cells whose fit reads no row: unequal clusters, which take the ``t`` reference
#: below the floor of ``T11.in_sample`` and hold a family that no row of that reference covers.
UNREAD_RATIOS = frozenset(
    "clustered-in-sample-tmle:few_cluster_reference/"
    f"tmle_in_sample-log_{ratio}__{cell}__normal_reference"
    for ratio in ("rr", "or")
    for cell in (
        "unequal_informative__j40",
        "unequal_crt__j40",
        "unequal_crt__j60",
        "unequal_crt__j100",
    )
)


@functools.cache
def ratio_fits() -> Mapping[tuple[str, str], frozenset[str]]:
    """The families of the fits that scored each ratio, by row and ``"rr"`` or ``"or"``.

    A primary scenario belongs to the rows that name it as a cell, and its ``summary.csv`` lists
    the estimands of the fit. A calibration cell belongs to the row that its own fit reads.
    """
    found: dict[tuple[str, str], frozenset[str]] = {}
    ratios = _interval_rows(ROWS)
    for name, row in ratios.items():
        for slug in row.evidence:
            for scenario in row.cells:
                stems = {
                    line["estimand"].split("[")[0]
                    for line in artifact(slug, "summary.csv")
                    if line["scenario"] == scenario
                    and line["implementation"].startswith("cleverly")
                }
                # Another estimator of the study, such as ``tmle_ate``, has no family here.
                held = frozenset(
                    _support._ARM_FAMILIES[stem] for stem in stems & _support._ARM_FAMILIES.keys()
                )
                for kind in stems & {"rr", "or"}:
                    found[name, kind] = found.get((name, kind), frozenset()) | held
    unread = set()
    for slug in sorted({slug for row in ratios.values() for slug in row.evidence}):
        # Coverage counts here and not the verdict: a row may state the limit of a red cell.
        names = frozenset(
            f"{line['property']}/{line['cell']}"
            for line in artifact(slug, "properties.csv")
            if line["role"] == "positive"
            and line["property"] in ("interval_calibration", "few_cluster_reference")
            and re.search(r"(^|[_-])(rr|or)_", line["cell"])
        )
        for cell, seen in (study_fits(slug, names) if names else {}).items():
            kind = str(re.search(r"(?:^|[/_-])(rr|or)_", cell).group(1))  # type: ignore[union-attr]
            scorers = _scorers(slug, cell, seen.fits)
            if not scorers and any(fit.key.kind == "point" for fit in seen.fits):
                unread.add(f"{slug}:{cell}")
            for row_id, held in scorers.items():
                found[row_id, kind] = found.get((row_id, kind), frozenset()) | held
    assert unread == UNREAD_RATIOS
    return found


def ratio_kinds(table: Mapping[str, _support_rows.RatioCell]) -> Differences:
    """The ratios of ``POINT_RATIOS``, against the ratios that the row's cells scored."""
    measured: dict[str, set[str]] = defaultdict(set)
    for row, kind in ratio_fits():
        measured[row].add(kind)
    return differences({row: set(cell.kinds) for row, cell in table.items()}, measured)


def derived_families(rows: Mapping[str, SupportRow]) -> Differences:
    """The families of the ``derived`` kind of a point row, against the fits that scored a ratio."""
    measured: dict[str, frozenset[str]] = {}
    for (row, _), held in ratio_fits().items():
        measured[row] = measured.get(row, frozenset()) | held
    return differences(_stated_families(_interval_rows(rows), "derived"), measured)


# -------------------------------------------------------------------- the other calibration cells


def policy_cells(table: Cells) -> Differences:
    """``POLICY_CELLS``, against the passing option cells and the rows that their fits read."""
    measured = {
        f"{slug}:{cell}": frozenset(row_of(fit) for fit in seen.fits)
        for slug, pattern in (
            (_support_rows.POLICY_STUDY, "__option$"),
            ("outcome-floor-targeting", r"/pricing_\d+__(ey|ate)__auto$"),
        )
        for cell, seen in study_fits(slug, passing(slug, pattern)).items()
    }
    return differences(_stated_cells(table), measured)


def restricted_means(table: Mapping[tuple[str, str, str], Any]) -> Differences:
    """``RESTRICTED_CALIBRATIONS``, against the passing restricted-mean cells of cited studies.

    ``test_restricted_mean_estimand.py`` compares the grid, the arms and the horizon.
    """
    stated: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for entry, cell in table.items():
        name = f"interval_calibration/{cell.cell}__correctly_specified"
        stated[f"{cell.evidence}:{name}"].add(entry)
    measured = {}
    for slug in sorted(CITED):
        names = passing(slug, r"^interval_calibration/(.*_)?rmst_")
        for name, seen in (study_fits(slug, names) if names else {}).items():
            interval = "percentile" if "/boot_" in name else "wald"
            # ``rmst_5`` is the difference between the arms of the point survival law.
            difference = "_contrast_" in name or "/rmst_5__" in name
            statistic = "difference" if difference else "level"
            measured[f"{slug}:{name}"] = {(row_of(fit), interval, statistic) for fit in seen.fits}
    return differences(stated, measured)


# ----------------------------------------------------------------------------------- the policies

#: The rows whose case in ``support_cases.py`` copies the settings of its study, with the passing
#: cells whose own fit is read instead.
COPIED: Mapping[str, tuple[str, str]] = {
    "T15": ("canonical-stratified-incremental-msm", r"^interval_calibration/v\d_"),
    "T21": ("shift-policies", r"^interval_calibration/"),
    "T23": ("incremental-interventions", r"^interval_calibration/"),
    "T31.incremental": ("known-treatment-mechanism", r"__known_g__incremental$"),
}


def _copied(row: str) -> list[Seen]:
    slug, pattern = COPIED[row]
    return list(study_fits(slug, passing(slug, pattern)).values())


@functools.cache
def _own_keys(row: str) -> tuple[Any, ...]:
    """The keys of the fits that a row's studies ran."""
    if row in COPIED:
        return tuple(fit.key for seen in _copied(row) for fit in seen.fits if row_of(fit) == row)
    return tuple(built(case).key for case in cases(row))


def _tilted(row: SupportRow) -> bool:
    options = dict(row.key.options)
    return (
        "P9" in row.key.family
        or "incremental" in row.key.family
        or any(options.get(name) is not None for name in ("tilt_ratio", "rr_delta"))
    )


def tilts(rows: Mapping[str, SupportRow]) -> Differences:
    """The range of the odds tilts and of the risk-ratio tilts, against the studies' policies."""
    stated, measured = {}, {}
    for name, row in rows.items():
        if not (_tilted(row) or _tilted(ROWS[name])):
            continue
        options = dict(row.key.options)
        fits = [dict(key.options) for key in _own_keys(name)]
        ratios = [item["tilt_ratio"] for item in fits if item.get("tilt_ratio") is not None]
        deltas = [item["rr_delta"] for item in fits if item.get("rr_delta") is not None]
        stated[name] = (options.get("tilt_ratio"), options.get("rr_delta"))
        measured[name] = (
            max(ratios) if ratios else None,
            (min(low for low, _ in deltas), max(high for _, high in deltas)) if deltas else None,
        )
    return differences(stated, measured)


def _point_maps(case: support_cases.RowCase) -> frozenset[str]:
    """The kinds of map that a point case declares."""

    def stop(estimator: Any, *args: Any, **kwargs: Any) -> None:
        raise support_cases._Stopped(tuple(estimator.policies))

    point = importlib.import_module("cleverly.estimators.tmle")
    with mock.patch.object(_support, "classify_point_fit", stop):
        policies = support_cases._run_until(case, point, "classify_point_fit", stop)
    return frozenset(_support.policy_map_kind(policy) for policy in policies)


def _plan_maps(case: support_cases.RowCase) -> frozenset[str]:
    """The kinds of map that a longitudinal case declares, and those that its folds return."""
    kinds: set[str] = set()

    def reason(maps: Iterable[tuple[str, str]], *args: Any, **kwargs: Any) -> None:
        kinds.update(kind for _, kind in maps)

    _, plans = support_cases.resolved_plans(case)
    row = ROWS[case.row]
    fit = Classification(row.key, {}, row, None, ())
    declared = [
        SimpleNamespace(regimen=plan.regimen, tuning=plan.tuning, fold_average=plan.fold_average)
        for plan in plans
    ]
    with mock.patch.object(_support, "policy_map_reason", reason):
        _support.longitudinal_policy_maps(fit, plans)
        _support.longitudinal_policy_maps(fit, declared)
    return frozenset(kinds)


@functools.cache
def _own_maps(row: str) -> frozenset[str]:
    if row in COPIED:
        found = [kinds for seen in _copied(row) for name, kinds in seen.maps if name == row]
    else:
        read = _point_maps if ROWS[row].key.kind == "point" else _plan_maps
        found = [read(case) for case in cases(row)]
    return frozenset().union(*found)


def policy_maps(table: Mapping[str, frozenset[str]]) -> Differences:
    """``STUDIED_POLICY_MAPS``, against the maps that the studies' own policies apply.

    Every row with a density ratio of a modified policy needs an entry, but for the ones that
    ``test_policy_map_label.py`` exempts, each with its reason.
    """
    from tests.unit import test_policy_map_label as labels

    rows = {row.id for row in labels._mtp_rows()} - labels.EXEMPT.keys()
    return differences(table, {row: _own_maps(row) for row in rows})


def sdr_tuner(table: Mapping[str, frozenset[tuple[str, str]]]) -> Differences:
    """The tuner of ``G41.sdr``, whose one cell is a primary scenario."""
    from cleverly.interventions.tuning import DoseQuantile

    found = set()
    for case in cases("G41.sdr"):
        assert case.cell in ROWS["G41.sdr"].cells
        for plan in support_cases.resolved_plans(case)[1]:
            for tuning in plan.tuning:
                quantile = isinstance(tuning.fitted.tuner, DoseQuantile)
                target = "fold_average" if plan.fold_average else "population"
                found.add((target, "quantile" if quantile else "regression"))
    row = "G41.sdr"
    return differences({row: table[row]} if row in table else {}, {row: found})


# ------------------------------------------------------------------- designs, grids and row fields


def _kept_edge_designs() -> tuple[str, ...]:
    """The designs of ``in-sample-design-width-clusters`` that its declared reading keeps.

    A design counts when all of its targets and its shrunken control pass, and so do those of every
    larger design. No design counts when the wide control is red.
    """
    from tests.studies import _design_width_clusters_law as law
    from tests.studies import canonical_in_sample_design_width_clusters as study
    from tests.studies import in_sample_design_width_clusters_properties as properties

    rows = artifact("in-sample-design-width-clusters", "properties.csv")
    summary = pd.DataFrame(rows).assign(passed=[row["passed"] == "True" for row in rows])
    fewest = study.studied_clusters(properties.design_verdicts(summary))
    if fewest is None:
        return ()
    return tuple(name for name, design in law.EDGE.items() if design.clusters >= fewest)


@functools.cache
def _clustered_designs() -> Mapping[str, frozenset[StudiedDesign]]:
    """The designs past a width limit that a passing clustered cell ran, without dominated ones.

    The units are the clusters that the study declares, and not the effective count of one draw.
    """
    names = "|".join(
        name
        for name, design in _design_width_law.DESIGNS.items()
        if design.law in ("whole", "by_row", "site")
    )
    ran: dict[str, set[StudiedDesign]] = defaultdict(set)
    # Every gated cell of a design of the study of clusters must pass, so one cell is not enough.
    edge = "|".join(_kept_edge_designs())
    for slug, pattern in (
        ("in-sample-design-width", rf"^interval_calibration/({names})__"),
        *(
            [("in-sample-design-width-clusters", rf"^interval_calibration/({edge})__")]
            if edge
            else []
        ),
        ("clustered-few-cluster-tmle", r"^few_cluster_reference/tmle_in_sample__"),
        ("clustered-in-sample-tmle", r"^few_cluster_reference/tmle_in_sample-ate__"),
    ):
        cells = passing(slug, pattern)
        assert cells, slug
        for seen in study_fits(slug, cells).values():
            (row,) = {row_of(fit) for fit in seen.fits}
            for width, clusters in seen.widths:
                if row is not None and width.columns > width.limit * clusters * (1 + 1e-9):
                    ran[row].add(StudiedDesign(width.columns, clusters, width.unit))
    return {
        row: frozenset(
            item
            for item in designs
            if not any(
                other != item
                and other.unit == item.unit
                and other.columns >= item.columns
                and other.units <= item.units
                for other in designs
            )
        )
        for row, designs in ran.items()
    }


def point_designs(table: Mapping[str, tuple[StudiedDesign, ...]]) -> Differences:
    """The point entries of ``STUDIED_DESIGNS``, against the clustered cells past a limit."""
    stated = {row: frozenset(item) for row, item in table.items() if ROWS[row].key.kind == "point"}
    return differences(stated, _clustered_designs())


def shift_grid(primary: int, core: int, shift: tuple[float, float]) -> Differences:
    """The ``T21`` constants, against the grids and the target of ``shift-policies``."""
    from tests.studies import canonical_shift_policies as study
    from tests.studies import shift_policy_properties as properties

    label = properties.TARGET.removeprefix("ate_policy[").split(" vs ")[0]
    (pair,) = {(delta, cap) for delta, cap, name in study.POLICIES if name == label}
    return differences(
        {"primary": primary, "property": core, "shift": shift},
        {"primary": study.PRIMARY_DENSITY_BINS, "property": study.DENSITY_BINS, "shift": pair},
    )


def derivative_targets(rows: Mapping[str, SupportRow]) -> Differences:
    """``derivative_target``, against the arms and estimands of the ``ctmle-derivative`` fits."""
    slug = "ctmle-derivative"
    measured = {}
    for seen in study_fits(slug, passing(slug, "^(interval_calibration|clustered_inf)")).values():
        for fit in seen.fits:
            row = row_of(fit)
            if row is not None and fit.key.engine[:2] == ("collaborative_tmle", "derivative"):
                assert fit.key.family == {"P1"}, row
                binary = fit.key.treatment == ("binary",)
                measured[row] = "binary" if binary else "multi_arm"
    stated = {
        name: row.derivative_target
        for name, row in rows.items()
        if row.derivative_target is not None
    }
    return differences(stated, measured)


def stacked_learners(rows: Mapping[str, SupportRow]) -> Differences:
    """``stacked_score_learners``, against the learners of each parametric g-formula fit."""
    measured = {}
    for name, row in ROWS.items():
        if row.key.engine == ("parametric_gformula",):
            found = [
                {role: cls for role, cls in built(case).learners.items() if cls is not None}
                for case in cases(name)
            ]
            assert all(item == found[0] for item in found), name
            measured[name] = found[0]
    stated = {
        name: dict(row.stacked_score_learners)
        for name, row in rows.items()
        if row.stacked_score_learners is not None
    }
    return differences(stated, measured)


# ------------------------------------------------------------------------------ the known differences

_STATIC = frozenset({"end_of_study", "regimens", "static"})

#: The differences between the registry and its studies, by check: the value the registry states, the
#: value its studies measured, and the reason. An entry is not a licence. The label stays as it is
#: here, and a change of it belongs to the row that owns the entry in the project's plans.
KNOWN: Mapping[str, Mapping[str, tuple[Any, Any, str]]] = {
    "band_cells": {
        "npcausal_longitudinal_incremental:simultaneous_coverage/nine_tilts__simultaneous_band": (
            frozenset({"G33.cross_fitted"}),
            frozenset({None}),
            "The band spans odds factors .25 to 4, a superset of the tilt ratio of 2 that the "
            "row states, so a band over the whole grid reads experimental (X157-F3).",
        ),
    },
    "unlisted_bands": {
        f"{study}:simultaneous_coverage/{cell}__simultaneous_band": (
            None,
            "passes",
            f"The registry is narrower: {rows} cites the study and does not license a band.",
        )
        for study, cell, rows in (
            ("multi_arm_tmle3", "arms", "T08"),
            ("drtmle_composite", "composite_observational", "D10.outcome"),
            ("drtmle_composite", "composite_binary", "D10.outcome_treatment"),
            ("drtmle_composite", "composite_three_arm", "D10.three_arm"),
            ("npcausal_stratified_incremental", "ipsi_strata", "T15"),
        )
    },
    "band_families": {
        "G33.cross_fitted normal": (
            frozenset({"end_of_study", "regimens", "tilt"}),
            None,
            "The band cell of the row reads no row (see band_cells).",
        ),
    },
    "bootstrap_families": {
        "G05.in_sample": (
            None,
            _STATIC,
            "The registry is narrower: the cell of the level passes and that of the difference, "
            "from the same fits, is red.",
        ),
    },
}

#: The rows that license a kind for a fit with more families than its study fitted, by check: the
#: extra families, and the test that the larger fit reports the same numbers. A study's label belongs
#: to a number, so it holds in every fit that reports that number bit for bit. A band never
#: qualifies, because its critical value reads every member.
SAME_NUMBERS: Mapping[str, Mapping[str, tuple[frozenset[str], str]]] = {
    "bootstrap_families": {
        "T31": (
            frozenset({"P2", "P3"}),
            "test_the_t31_percentile_interval_does_not_read_the_other_targets",
        ),
    },
    "derived_families": {
        "C11.binary": (
            frozenset({"P4"}),
            "test_the_c11_ratios_do_not_read_the_population_targets",
        ),
    },
}


def without_same_numbers(name: str, found: Differences) -> Differences:
    """The differences of a check that :data:`SAME_NUMBERS` does not explain.

    An entry that explains nothing, or that names other families than the difference holds, comes
    back as a difference of its own.
    """
    left = dict(found)
    for row, (extra, _) in SAME_NUMBERS.get(name, {}).items():
        stated, measured = left.get(row, (frozenset(), frozenset()))
        if measured and stated - measured == extra and measured < stated:
            del left[row]
        else:
            left[row] = (stated, measured)
    return left


# ----------------------------------------------------------------------------------- the checks


def _row(name: str, **changes: Any) -> dict[str, SupportRow]:
    """The rows with some fields of one row replaced."""
    return {**ROWS, name: replace(ROWS[name], **changes)}


def _options(name: str, **changes: Any) -> dict[str, SupportRow]:
    """The rows with some options in the key of one row replaced."""
    key = ROWS[name].key
    options = {**dict(key.options), **changes}
    return _row(name, key=replace(key, options=tuple(sorted(options.items()))))


def _without(table: Mapping[Any, Any], name: Any) -> dict[Any, Any]:
    return {key: value for key, value in table.items() if key != name}


def _unpaired(*names: str) -> dict[str, SupportRow]:
    return {**ROWS, **{name: replace(ROWS[name], kind_families=()) for name in names}}


_BAND = _support_rows.BAND_CELLS
_T_BAND = _support_rows.T_BAND_CELLS
_POLICY = _support_rows.POLICY_CELLS
_RATIOS = _support_rows.POINT_RATIOS
_MAPS = _support_rows.STUDIED_POLICY_MAPS
_TUNERS = _support_rows.STUDIED_TUNERS
_DESIGNS = _support_rows.STUDIED_DESIGNS
_RESTRICTED = _support_rows.RESTRICTED_CALIBRATIONS
_GRID = (
    _support_rows.T21_PRIMARY_BINS,
    _support_rows.T21_PROPERTY_BINS,
    _support_rows.T21_PROPERTY_SHIFT,
)
_TABLES = (_BAND, _T_BAND, _support_rows.PROJECTION_BAND_CELLS)
_G33 = ("G33.in_sample", "G33.known")
_SCORED = next(iter(ROWS["G23.cross_fitted"].measured_bands))

Check = Callable[..., Differences]

#: Each check with the registry's own tables.
CHECKS: Mapping[Check, tuple[Any, ...]] = {
    band_cells: (_BAND,),
    t_band_cells: (_T_BAND,),
    unlisted_bands: _TABLES,
    measured_bands: (ROWS,),
    band_families: (ROWS,),
    bootstrap_families: (ROWS,),
    ratio_kinds: (_RATIOS,),
    derived_families: (ROWS,),
    policy_cells: (_POLICY,),
    restricted_means: (_RESTRICTED,),
    tilts: (ROWS,),
    policy_maps: (_MAPS,),
    sdr_tuner: (_TUNERS,),
    point_designs: (_DESIGNS,),
    shift_grid: _GRID,
    derivative_targets: (ROWS,),
    stacked_learners: (ROWS,),
}

#: One registry per check and direction that states more, or less, than the studies measured. The
#: name of the entry that must differ follows the tables.
WIDER: Sequence[tuple[Check, tuple[Any, ...], str]] = (
    (
        band_cells,
        ({**_BAND, "T25": (*_BAND["T25"], *_BAND["T29.weighted"])},),
        _BAND["T29.weighted"][0],
    ),
    (t_band_cells, ({**_T_BAND, "T18": (*_T_BAND["T18"], *_T_BAND["T14"])},), _T_BAND["T14"][0]),
    (
        measured_bands,
        (_row("G01", measured_bands=(_SCORED,)),),
        "G01",
    ),
    *(
        (
            band_families,
            (_unpaired("T26.three_arm", "C11.binary", "C11.k_arms"),),
            f"{row} normal",
        )
        for row in ("T26.three_arm", "C11.binary", "C11.k_arms")
    ),
    (band_families, (_unpaired("G08.cross_fitted"),), "G08.cross_fitted t"),
    (bootstrap_families, (_unpaired("T01.binary"),), "T01.binary"),
    (
        ratio_kinds,
        ({**_RATIOS, "RZ01": replace(_RATIOS["RZ01"], kinds=("rr", "or"))},),
        "RZ01",
    ),
    (derived_families, (_unpaired("T26.binary"),), "T26.binary"),
    (
        policy_cells,
        ({**_POLICY, "G39.ltmle.tau3": _POLICY["G39.ltmle.tau2"]},),
        _POLICY["G39.ltmle.tau2"][0],
    ),
    (
        restricted_means,
        (
            {
                **_RESTRICTED,
                ("G17.survival", "wald", "difference"): _RESTRICTED[
                    "G14.survival", "wald", "difference"
                ],
            },
        ),
        "point-treatment-survival:interval_calibration/rmst_5__correctly_specified",
    ),
    (
        restricted_means,
        (
            {
                **_RESTRICTED,
                ("G11.nodes4", "percentile", "difference"): _RESTRICTED[
                    "G11.nodes4", "percentile", "level"
                ],
            },
        ),
        "full-refit-bootstrap-and-derived-contrasts:"
        "interval_calibration/boot_rmst_survival__correctly_specified",
    ),
    *((tilts, (_options(row, tilt_ratio=4.0),), row) for row in ("T23", *_G33)),
    (tilts, (_options("G10.rr_tilt", rr_delta=(0.25, 2.0)),), "G10.rr_tilt"),
    (policy_maps, ({**_MAPS, "T21": frozenset({"shift", "scale"})},), "T21"),
    (policy_maps, ({**_MAPS, "G61.density": frozenset({"shift", "scale"})},), "G61.density"),
    (policy_maps, (_without(_MAPS, "T-point-mtp-tuning"),), "T-point-mtp-tuning"),
    (
        sdr_tuner,
        ({**_TUNERS, "G41.sdr": _TUNERS["G41.sdr"] | {("population", "regression")}},),
        "G41.sdr",
    ),
    (sdr_tuner, (_without(_TUNERS, "G41.sdr"),), "G41.sdr"),
    (
        point_designs,
        ({**_DESIGNS, "T11.in_sample": (StudiedDesign(4, 40, "clusters"),)},),
        "T11.in_sample",
    ),
    (point_designs, ({**_DESIGNS, "T12": (StudiedDesign(3, 39, "clusters"),)},), "T12"),
    (point_designs, ({**_DESIGNS, "T01.binary": _DESIGNS["T12"]},), "T01.binary"),
    (shift_grid, (_GRID[0], _GRID[1], (0.5, None)), "shift"),
    (derivative_targets, (_row("C10.multi_arm", derivative_target=None),), "C10.multi_arm"),
    (stacked_learners, (_row("G29.g3", stacked_score_learners=None),), "G29.g3"),
)
NARROWER: Sequence[tuple[Check, tuple[Any, ...], str]] = (
    (band_cells, (_without(_BAND, "T25"),), _BAND["T25"][0]),
    (t_band_cells, (_without(_T_BAND, "T18"),), _T_BAND["T18"][0]),
    (unlisted_bands, (_without(_BAND, "G01"), *_TABLES[1:]), _BAND["G01"][0]),
    (unlisted_bands, (_BAND, _without(_T_BAND, "T18"), _TABLES[2]), _T_BAND["T18"][0]),
    (measured_bands, (_row("G23.cross_fitted", measured_bands=()),), "G23.cross_fitted"),
    (
        band_families,
        (_row("T14", kind_families=(("band", frozenset()),)),),
        "T14 normal",
    ),
    (
        band_families,
        (_row("G08.in_sample", kind_families=(("band", _STATIC),)),),
        "G08.in_sample t",
    ),
    (
        bootstrap_families,
        (_row("G01", kinds=ROWS["G01"].kinds - {"bootstrap"}),),
        "G01",
    ),
    (ratio_kinds, (_without(_RATIOS, "T08"),), "T08"),
    (ratio_kinds, (_without(_RATIOS, "C11.weighted"),), "C11.weighted"),
    (
        derived_families,
        (_row("T06", kind_families=(("derived", frozenset({"P1"})),)),),
        "T06",
    ),
    (
        policy_cells,
        ({**_POLICY, "G10.continuous": _POLICY["G10.continuous"][1:]},),
        _POLICY["G10.continuous"][0],
    ),
    (
        restricted_means,
        (_without(_RESTRICTED, ("G12.nodes4", "wald", "level")),),
        "full-refit-bootstrap-and-derived-contrasts:"
        "interval_calibration/rmst_crossfit__correctly_specified",
    ),
    *((tilts, (_options(row, tilt_ratio=1.5),), row) for row in ("T15", *_G33)),
    (
        policy_maps,
        ({**_MAPS, "T-point-mtp-tuning.fitted": frozenset({"shift"})},),
        "T-point-mtp-tuning.fitted",
    ),
    (sdr_tuner, ({**_TUNERS, "G41.sdr": frozenset()},), "G41.sdr"),
    (point_designs, (_without(_DESIGNS, "T11.in_sample"),), "T11.in_sample"),
    (point_designs, ({**_DESIGNS, "T12": (StudiedDesign(3, 50, "clusters"),)},), "T12"),
    (shift_grid, (_GRID[0], 21, _GRID[2]), "property"),
    (derivative_targets, (_row("C10.stacked", derivative_target="multi_arm"),), "C10.stacked"),
    (
        stacked_learners,
        (
            _row(
                "G29.g3",
                stacked_score_learners=_without(
                    ROWS["G29.g3"].stacked_score_learners or {}, "outcome"
                ),
            ),
        ),
        "G29.g3",
    ),
)


def _name(value: Any) -> str | None:
    return getattr(value, "__name__", None)


@pytest.mark.parametrize("check", CHECKS, ids=_name)
def test_the_registry_states_what_its_studies_measured(check: Check) -> None:
    known = {
        name: (stated, measured)
        for name, (stated, measured, _) in KNOWN.get(check.__name__, {}).items()
    }
    assert without_same_numbers(check.__name__, check(*CHECKS[check])) == known


def test_each_scope_of_the_same_numbers_names_its_test() -> None:
    from tests.unit import test_support_same_numbers as module

    assert "band_families" not in SAME_NUMBERS
    assert SAME_NUMBERS.keys() <= {check.__name__ for check in CHECKS}
    named = {
        test: (row, extra)
        for entries in SAME_NUMBERS.values()
        for row, (extra, test) in entries.items()
    }
    assert named == module.SHOWN


def test_an_entry_of_the_same_numbers_must_explain_its_difference() -> None:
    """An entry that the scope no longer needs, and a scope wider than its entry, both fail."""
    scope, extra = frozenset({"P1", "P2", "P4"}), frozenset({"P4"})
    name = "derived_families"
    assert without_same_numbers(name, {"C11.binary": (scope, scope - extra)}) == {}
    assert without_same_numbers(name, {}) != {}
    assert without_same_numbers(name, {"C11.binary": (scope | {"P3"}, scope - extra)}) != {}
    assert without_same_numbers(name, {"C11.binary": (scope, None)}) != {}


@pytest.mark.parametrize(
    ("check", "tables", "name"),
    [*WIDER, *NARROWER],
    ids=[
        f"{check.__name__}-{way}-{number}"
        for way, entries in (("wider", WIDER), ("narrower", NARROWER))
        for number, (check, _, _) in enumerate(entries)
    ],
)
def test_a_scope_on_one_side_only_is_found(
    check: Check, tables: tuple[Any, ...], name: str
) -> None:
    found = check(*tables)
    assert name in found
    assert found[name] != check(*CHECKS[check]).get(name)


def test_a_lost_kind_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """The measured rows come from the studies, and not from the rows that hold the kind."""
    lost = replace(ROWS["T08"], kinds=ROWS["T08"].kinds - {"derived"})
    monkeypatch.setattr(sys.modules[__name__], "ROWS", {**ROWS, "T08": lost})
    ratio_fits.cache_clear()
    try:
        stated, measured = derived_families(ROWS)["T08"]
    finally:
        ratio_fits.cache_clear()
    assert stated is None
    assert measured


@pytest.mark.parametrize(
    ("cell", "kept"),
    [
        ("j40__rr__correctly_specified", ("j50", "j68", "j80", "j110")),
        ("j40__ate__shrunken_se_control", ("j50", "j68", "j80", "j110")),
        ("j68__ey0__correctly_specified", ("j80", "j110")),
        ("j68_wide", ()),
    ],
)
def test_one_red_cell_removes_its_clustered_design(
    monkeypatch: pytest.MonkeyPatch, cell: str, kept: tuple[str, ...]
) -> None:
    """The audit reads the pair of ``T12`` as the study declared it, and not from one cell."""
    slug = "in-sample-design-width-clusters"
    rows = tuple(
        {**row, "passed": "False"} if row["cell"] == cell else row
        for row in artifact(slug, "properties.csv")
    )
    assert sum(row["passed"] == "False" for row in rows) == 1
    real = artifact
    monkeypatch.setattr(
        sys.modules[__name__],
        "artifact",
        lambda study, name: (
            rows if (study, name) == (slug, "properties.csv") else real(study, name)
        ),
    )
    assert _kept_edge_designs() == kept
    _clustered_designs.cache_clear()
    try:
        assert "T12" in point_designs(_DESIGNS)
    finally:
        _clustered_designs.cache_clear()


def test_every_check_has_a_mutation_in_each_direction() -> None:
    # A cell that no table names is the only thing that the check of unlisted bands can find.
    assert {check for check, _, _ in WIDER} == CHECKS.keys() - {unlisted_bands}
    assert {check for check, _, _ in NARROWER} == CHECKS.keys()
    assert KNOWN.keys() <= {check.__name__ for check in CHECKS}
