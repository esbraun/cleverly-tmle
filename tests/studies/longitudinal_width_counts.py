r"""The designs that registered in-sample longitudinal cells ran past the width limits.

:data:`~cleverly._support_rows.STUDIED_DESIGNS` answers a wide regression only for a design that a
passing cell of the row ran. This module derives those designs. It refits the first draws of each
cell at the cell's own size, keeps every ratio past a limit that each scored estimate reads, and
takes, for one row and one kind of interval, the most columns and the fewest units that together
hold :data:`KEPT` of the draws of every cell.

Run it in two steps, the first in as many shards as there are machines::

    python -m tests.studies.longitudinal_width_counts count OUT --draws 2000 --jobs 4
    python -m tests.studies.longitudinal_width_counts derive OUT

``count`` first fits :data:`PILOT_DRAWS` draws of every cell, and goes on only with the cells whose
mean log excess lies within :data:`MARGIN` standard deviations of a limit. ``derive`` writes
:data:`DESIGNS` and :data:`CELLS`, which ``tests/unit/test_design_width_studies.py`` reads.

The five-visit cells with a categorical treatment take hours to fit and read few followers, so
:func:`masked` counts the followers and the events of their last node from the data alone. A test
compares it with a fit.
"""

from __future__ import annotations

import argparse
import contextlib
import fileinput
import functools
import gzip
import importlib
import json
import math
import re
import warnings
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

from cleverly._support import registered_rows
from cleverly._support_rows import BAND_CELLS, DESIGN_WIDTH_LIMIT, RESTRICTED_CALIBRATIONS
from cleverly.longitudinal import estimator as engine
from cleverly.longitudinal import hazard, hazard_backward
from tests import end_of_study_targets as end
from tests.studies import long_horizon_properties
from tests.studies.evidence import replication
from tests.studies.evidence.registry import registered

#: The least share of a cell's draws that must keep every ratio inside a limit or a design.
KEPT = 0.995
DRAWS = 2_000
PILOT_DRAWS = 10
MARGIN = 5.0

HERE = Path(__file__).resolve().parent
DESIGNS = HERE / "longitudinal_width_designs.csv"
CELLS = HERE / "longitudinal_width_cells.csv"

#: One ratio: role, plan, cause, visit, horizon, columns, units, unit, limit and whether the columns
#: are a lower bound.
Ratio = Sequence[Any]
#: Like regressions past a limit: their role, unit, visit, horizon and columns. The plans of a fit
#: can hand their models different columns, and each count of columns ran on its own rows.
Group = tuple[str, str, int, int, int]
#: A studied design: a group and its units.
Design = tuple[str, str, int, int, int, float]
#: A row, a kind of estimate and the interval it shows.
Shown = tuple[str, str, str]


# ----------------------------------------------------------------------------- what was scored


@functools.cache
def in_sample_rows() -> frozenset[str]:
    """The longitudinal support rows of an in-sample fit. A weighted mean fits no regression."""
    return frozenset(
        row.id
        for row in registered_rows()
        if row.key.kind != "point"
        and "in_sample" in row.key.splitting
        and row.key.engine != ("ipw",)
    )


_KINDS = {
    "wald": "wald",
    "percentile": "bootstrap",
    "bca": "bootstrap_bca",
    "policy": "wald_policy",
    "point": "point",
}

#: The working-model rows, which declare no targets: the study and primary scenario of each, and
#: the calibration cells of a coefficient. The groups name the coefficient and any cause.
COEFFICIENTS = {
    "G19": ("longitudinal-msm", "censored_regimen_projection", r"(.*)"),
    "G46.tmle.binary_k5_msm": ("long-horizon-ltmle", "binary_k5_msm", r"msm_(duration)__k5"),
    "G60.survival": ("hazard-msm", "survival", r"survival_(?:logit|identity)_(.*)"),
    "G60.competing": ("hazard-msm", "competing", r"competing_logit_(.*)_(death|relapse)"),
    "G62.msm": ("hazard-multinode", "msm", r"msm_(.*)"),
}

#: The kinds of a row that no passing cell scores, so none of its fits can give a design.
UNCOUNTED = {
    ("G11.nodes4", "wald"): "its Wald targets are ratios, whose kind is derived",
    ("G15", "wald"): "its calibration cell is red",
    ("G40.tau2", "wald"): "its calibration cell is red",
    ("G40.tau3", "wald"): "its calibration cell is red",
    ("G55.sample_size.end_of_study", "derived"): "its cell scores a reported difference",
    ("G55.scaled_var.end_of_study", "derived"): "its cell scores a reported difference",
}
#: The passing cell of the one studentized bootstrap band: its row, its study and its cell.
BOOTSTRAP_BAND = (
    "G46.tmle.categorical_k5",
    "long-horizon-categorical-ltmle",
    "simultaneous_coverage/k5__simultaneous_band",
)


@functools.cache
def scored() -> dict[tuple[str, str], frozenset[tuple[str, str, str, str]]]:
    """The passed targets of each cell: its row, the kind, the interval and the estimate.

    They come from the inventory that ties every declared target of a row to a passing cell. A
    band stands for every member, and a restricted mean for the arms it sums.
    """
    from tests.unit import test_measured_target_inventory as inventory

    found: dict[tuple[str, str], set[tuple[str, str, str, str]]] = defaultdict(set)
    kinds = {row.id: row.kinds for row in registered_rows()}

    def add(row: str, slug: str, cell: str, name: str, interval: str) -> None:
        kind = _KINDS[interval]
        if kind == "wald" and "wald" not in kinds[row]:
            kind = "wald_t"
        if re.match(r"(survival_)?(rr|or)_regimen", name):
            kind = "derived"
        # A study can pass a cell of an interval that the row withholds for another reason.
        if kind in kinds[row]:
            found[slug, cell].add((row, kind, interval, name))

    for row in sorted(in_sample_rows()):
        for slug, scenario in inventory.PRIMARIES.get(row, ()):
            table = inventory._artifact(slug, "performance-tests.csv")
            table = table[
                (table.scenario == scenario) & table.implementation.str.startswith("cleverly")
            ]
            gates = end.LONG_HORIZON_GATES.get((slug, scenario))
            for name, passed in zip(table.estimand, table.passed, strict=True):
                if passed and (gates is None or name in gates):
                    stem = name.removesuffix("__bca")
                    shown = "point" if row in inventory.POINT_ROWS else "wald"
                    target = inventory._RIESZ_NAMES.get(stem, stem)
                    add(row, slug, f"primary/{scenario}", target, "bca" if stem != name else shown)
        for slug, cell, name, interval in inventory.CELLS.get(row, ()):
            table = inventory._artifact(slug, "properties.csv")
            family, label = cell.split("/")
            if table[(table.property == family) & (table.cell == label)].passed.item():
                add(row, slug, cell, name, interval)
        for slug in sorted({entry[0] for entry in inventory.REPEATED if entry[2] == row}):
            for cell, (_, passed) in inventory._calibration_cells(slug).items():
                for place, name in inventory._repeated(slug, cell):
                    if passed and place == row:
                        add(row, slug, cell, name, "wald")
    for row, (slug, scenario, pattern) in COEFFICIENTS.items():
        table = inventory._artifact(slug, "performance-tests.csv")
        table = table[
            (table.scenario == scenario) & table.implementation.str.startswith("cleverly")
        ]
        for name in table.estimand[table.passed]:
            add(row, slug, f"primary/{scenario}", name, "wald")
        table = inventory._artifact(slug, "properties.csv")
        table = table[(table.property == "interval_calibration") & table.passed]
        for label in table.cell:
            match = re.fullmatch(rf"{pattern}__(?:correctly_specified|known_mechanism)", label)
            if match:
                inside = ", ".join(match.groups()).replace("intercept", "(intercept)")
                inside = inside.replace("((intercept))", "(intercept)")
                add(row, slug, f"interval_calibration/{label}", f"msm_regimen[{inside}]", "wald")
    slugs = {record.artifacts.name: record.slug for record in registered()}
    bands = [(*BOOTSTRAP_BAND, "bootstrap_band")]
    for row in sorted(in_sample_rows() & set(BAND_CELLS)):
        for name in BAND_CELLS[row]:
            directory, cell = name.split(":")
            bands.append((row, slugs[directory], cell, "band"))
    for row, slug, cell, kind in bands:
        family, label = cell.split("/")
        table = inventory._artifact(slug, "properties.csv")
        if table[(table.property == family) & (table.cell == label)].passed.item():
            found[slug, cell].add((row, kind, "wald", "*"))
    for (row, shown_as, statistic), study in RESTRICTED_CALIBRATIONS.items():
        if row in in_sample_rows():
            kind = "restricted_mean" if statistic == "level" else "restricted_mean_difference"
            label = f"{study.cell}__correctly_specified"
            table = inventory._artifact(study.evidence, "properties.csv")
            table = table[(table.property == "interval_calibration") & (table.cell == label)]
            if not table.passed.item():
                continue
            cell = f"interval_calibration/{label}"
            found[study.evidence, cell].add((row, kind, shown_as, f"arms{study.arms}"))
    return {cell: frozenset(targets) for cell, targets in found.items()}


#: The plan names of arm 1 and of arm 0 in the studies of a restricted mean.
_ARMS = {"1": ("always", "arm1"), "0": ("never", "arm0")}
_RULE = "treat then continue if l2 positive"


def members(cell: str, name: str, reported: Iterable[str]) -> list[str]:
    """The reported estimates whose regressions the target ``name`` of a cell reads.

    Empty when another fit of the cell reports the target.
    """
    names = list(reported)
    if name == "*":
        curve = ("risk_regimen[always", "cif_regimen[always")
        return [item for item in names if "curve_always" not in cell or item.startswith(curve)]
    if name.startswith("arms"):
        arms = [plan for arm in re.findall(r"\d", name) for plan in _ARMS[arm]]
        return [
            item for item in names if item.startswith(tuple(f"risk_regimen[{a} @" for a in arms))
        ]
    if name.startswith("msm_regimen["):
        return [item for item in names if item == name]
    # A ratio reads the regressions of the difference of the same two plans.
    name = re.sub(r"^(survival_)?(rr|or)_regimen", "ate_regimen", name)
    aliases = [name, *(name.replace(_RULE, short) for short in ("treat_if_l2", "continue_if_l2"))]
    for alias in aliases:
        if alias in names:
            return [alias]
    # A long-horizon scenario reports the two levels of a contrast that it scores.
    levels = [f"ey_regimen[{plan}]" for plan in name.split("[", 1)[1][:-1].split(" vs ")]
    return [item for item in levels if item in names]


# ------------------------------------------------------------------------------------- the count


def _faster(walk: Any) -> Any:
    """A hazard walk with larger steps. The count reads the regressions and not the walk."""

    def run(*args: Any, **kwargs: Any) -> Any:
        kwargs["step_size"] *= 10
        kwargs["tol"] = max(kwargs["tol"], 1e-3)
        return walk(*args, **kwargs)

    return run


def _ratios(widths: Any) -> tuple[list[Ratio], dict[str, list[int]]]:
    """Every ratio of a fit, and the ratios that each reported estimate reads."""
    ratios: dict[tuple[Any, ...], int] = {}
    reads: dict[str, list[int]] = {}
    for name, fits in widths.contributors.items():
        read = set()
        for fit in fits:
            for item in widths.widths.read((fit.regimen.label,), (fit.cause,), fit.horizon):
                ratio = (
                    *(item.role, item.plan, item.cause, item.visit, fit.horizon),
                    *(item.ratio.columns, round(item.ratio.units, 3), item.ratio.unit),
                    *(item.ratio.limit, item.lower_bound),
                )
                read.add(ratios.setdefault(ratio, len(ratios)))
        reads[name] = sorted(read)
    return [list(ratio) for ratio in ratios], reads


class Counter:
    """Refits the scored cells of one study and writes the ratios of each fit as a JSON line."""

    def __init__(self, slug: str, out: Any, draws: range, near: frozenset[str] | None) -> None:
        self.slug, self.out, self.draws, self.near = slug, out, draws, near

    def run(self, *, properties_too: bool = True) -> None:
        """Both phases of the study, or its primary alone, with each loop answered by :meth:`fit`."""
        record = next(item for item in registered() if item.slug == self.slug)
        runner = importlib.import_module(record.runner_module)
        properties = importlib.import_module(record.properties_module)
        with (
            warnings.catch_warnings(),
            mock.patch.object(replication, "fit_replicates", self.fit),
            mock.patch.object(
                engine._SequentialEstimator,
                "_attach_bootstrap",
                lambda _, result, *args, **kwargs: result,
            ),
            # The width is of the full fit, so its refits are skipped too.
            mock.patch.object(
                engine._SequentialEstimator,
                "_replicate_refit",
                lambda _, data, estimates, *args, **kwargs: estimates,
            ),
            mock.patch.object(hazard, "walk_curve", _faster(hazard.walk_curve)),
            mock.patch.object(hazard_backward, "walk_curve", _faster(hazard_backward.walk_curve)),
        ):
            warnings.simplefilter("ignore")
            runner.draw_and_fit(replicates=self.draws.stop, n=record.n, n_jobs=1)
            if not properties_too:
                return
            # The tables are built from three draws a cell, and only the fits are wanted.
            with contextlib.suppress(ValueError, KeyError, IndexError):
                properties.generate_property_rows(n_jobs=1)

    def cells(self, label: str, key: Any, cell_of: Any, scenarios_of: Any) -> str:
        """The cells that one key fits, joined by ``;``."""
        if self.slug.startswith("long-horizon") and label != "primary":
            return ";".join(long_horizon_properties.cells_of(key))
        found = cell_of(key) if scenarios_of is None else scenarios_of(key)
        names = [found] if isinstance(found, str) else [str(name) for name in found]
        return ";".join(f"primary/{name}" if label == "primary" else name for name in names)

    def fit(
        self,
        keys: Sequence[Any],
        fit_one: Any,
        *,
        label: str,
        cell_of: Any,
        draw: Any = None,
        scenarios_of: Any = None,
        **_: Any,
    ) -> replication.Outcomes:
        """In place of :func:`~tests.studies.evidence.replication.fit_replicates`."""
        groups: dict[str, list[Any]] = defaultdict(list)
        for key in keys:
            groups[self.cells(label, key, cell_of, scenarios_of)].append(key)
        kept: list[Any] = []
        values: list[Any] = []

        def fitted(key: Any) -> list[Any]:
            seen: list[Any] = []

            def watched(*args: Any, **kwargs: Any) -> Any:
                seen.append(original(*args, **kwargs))
                return seen[-1]

            original = engine._FitWidths
            with mock.patch.object(engine, "_FitWidths", watched):
                try:
                    value = fit_one(key, None if draw is None else draw(key))
                except AssertionError as error:
                    # The refits are skipped, so a study that scores their band finds none.
                    if "no bootstrap band" not in str(error):
                        raise
                    return seen
            if len(kept) < 3:
                kept.append(key)
                values.append(value)
            return seen

        for cell, members_ in groups.items():
            wanted = {name for name in cell.split(";") if (self.slug, name) in scored()}
            if self.slug == G14_SOURCE[0]:
                wanted.discard(G14_SOURCE[1])
            if self.near is not None:
                wanted &= self.near
            if not wanted:
                continue
            for index in self.draws:
                if index >= len(members_):
                    break
                for widths in fitted(members_[index]):
                    if widths.row is not None:
                        ratios, reads = _ratios(widths)
                        self.write(cell, index, widths.row, widths.widths.unread, ratios, reads)
        if not kept:
            fitted(keys[0])
        return replication.Outcomes(
            keys=kept,
            fitted=values,
            failed=[],
            failures=pd.DataFrame(columns=list(replication.FAILURE_FIELDS)),
            reused=0,
            substituted=False,
        )

    def write(
        self,
        cell: str,
        index: int,
        row: str,
        unread: str | None,
        ratios: Sequence[Ratio],
        reads: Mapping[str, Sequence[int]],
    ) -> None:
        line = {"study": self.slug, "cell": cell, "draw": index, "row": row, "unread": unread}
        self.out.write(json.dumps({**line, "ratios": ratios, "reads": reads}) + "\n")


# ------------------------------------------------------------------- the counts without a fit

#: The module and the property tag of each study whose five-visit categorical cells
#: :func:`masked` counts.
MASKED = {
    "long-horizon-sdr": ("tests.studies.canonical_long_horizon_sdr", "S3"),
    "long-horizon-categorical-ltmle": (
        "tests.studies.canonical_long_horizon_categorical_ltmle",
        "S2",
    ),
}
_PLANS = {"low": (0,) * 5, "high": (2,) * 5, "switch": (2, 2, 2, 2, 0)}


def last_node(frame: pd.DataFrame, plan: Sequence[int]) -> tuple[float, float]:
    """The followers of a five-visit plan, and four times their events or non-events."""
    follows = np.ones(len(frame), bool)
    for visit, level in enumerate(plan, start=1):
        follows &= (frame[f"A{visit}"] == level) & (frame[f"C{visit}"] == 1)
    outcome = frame.loc[follows, "Y"].to_numpy(float)
    return float(follows.sum()), 4.0 * float(min(outcome.sum(), (1.0 - outcome).sum()))


def masked(slug: str, draws: range) -> Iterator[dict[str, Any]]:
    """The lines of :class:`Counter` for the last node of the five-visit categorical cells.

    A band reads the static plans and the switch, whose followers are the fewest.
    """
    module = importlib.import_module(MASKED[slug][0])
    tag = MASKED[slug][1]
    samples: list[tuple[str, Any]] = [
        (f"primary/{name}", lambda i, name=name, n=n: module.draw_scenario(name, n, i)[0])
        for name, n in module.SCENARIO_N.items()
        if re.search(r"categorical_k5_(high|static|switch)$", name)
    ]
    for cells in long_horizon_properties.fit_sets(tag):
        wanted = [
            name
            for name in cells.cells()
            if "static_contrast__k5__known" in name or name == BOOTSTRAP_BAND[2]
        ]
        if cells.K == 5 and cells.m == 3 and wanted:
            key = (tag, cells.name)
            samples.append(
                (
                    wanted[0],
                    lambda i, key=key, n=cells.n: long_horizon_properties.draw((*key, i, 0, n)),
                )
            )
    for cell, sample in samples:
        targets = {
            name: re.split(" vs ", name.split("[", 1)[1][:-1])
            for _, _, _, name in scored()[slug, cell]
            if name != "*"
        } or {f"ey_regimen[{plan}]": [plan] for plan in _PLANS}
        targets = {name: plans for name, plans in targets.items() if set(plans) <= set(_PLANS)}
        ((row, *_), *_) = scored()[slug, cell]
        for draw in draws:
            frame = sample(draw)
            ratios: list[Ratio] = []
            reads: dict[str, list[int]] = {}
            for name, plans in targets.items():
                reads[name] = []
                for plan in plans:
                    rows, events = last_node(frame, _PLANS[plan])
                    for units, unit in ((rows, "plan_rows"), (events, "events")):
                        reads[name].append(len(ratios))
                        where = ["outcome", plan, None, 5, 5]
                        ratios.append([*where, 5, units, unit, DESIGN_WIDTH_LIMIT, False])
            line = {"study": slug, "cell": cell, "draw": draw, "row": row, "unread": None}
            yield {**line, "ratios": ratios, "reads": reads}


# ----------------------------------------------------------------------------------- the designs


def past(ratios: Sequence[Ratio], read: Iterable[int]) -> dict[Group, float]:
    """The regressions past a limit in one draw, with the fewest units of each group."""
    found: dict[Group, float] = {}
    for index in read:
        role, _, _, visit, horizon, columns, units, unit, limit, lower = ratios[index]
        if units and columns <= limit * units * (1 + 1e-9):
            continue
        if lower:
            raise ValueError(f"a learner past the limit declares no width: {ratios[index]}")
        # A regression pooled over the visits is as late as its horizon.
        group = (role, unit, horizon if visit is None else visit, horizon, columns)
        found[group] = min(units, found.get(group, units))
    return found


def answered(draw: Mapping[Group, float], designs: Iterable[Design]) -> bool:
    """Whether a design answers every regression past a limit in one draw."""
    return all(
        any(
            group[:2] == design[:2]
            and group[2] >= design[2]
            and group[3] >= design[3]
            and group[4] <= design[4]
            and units >= design[5] * (1 - 1e-9)
            for design in designs
        )
        for group, units in draw.items()
    )


Draws = Sequence[Mapping[Group, float]]


def candidates(draws: Draws) -> list[Design]:
    """The designs of one cell: those of its draws, but for the most extreme .5% of them.

    A draw with less than one event per column counts among the .5%. When there are more of those,
    the cell gives no design.
    """
    usable = [
        draw
        for draw in draws
        if all(group[1] != "events" or units >= 4 * group[4] for group, units in draw.items())
    ]
    spare = int((1 - KEPT) * len(draws) + 1e-9) - (len(draws) - len(usable))
    if spare < 0:
        return []
    groups = sorted({group for draw in usable for group in draw})
    # A draw is as extreme as its lowest rank of units, over the regressions.
    rank = np.ones(len(usable))
    for group in groups:
        size = np.array([draw.get(group, np.inf) for draw in usable])
        order = np.argsort(np.argsort(size, kind="stable"), kind="stable")
        rank = np.minimum(rank, np.where(np.isfinite(size), (order + 1) / len(usable), 1.0))
    held = [usable[index] for index in np.argsort(rank, kind="stable")[spare:]]
    return [
        (*group, math.floor(min(draw[group] for draw in held if group in draw) * 100) / 100)
        for group in groups
        if any(group in draw for draw in held)
    ]


def kept(draws: Draws, designs: Iterable[Design]) -> float:
    """The share of draws whose every ratio is inside a limit or a design."""
    designs = tuple(designs)
    return sum(answered(draw, designs) for draw in draws) / len(draws)


def pruned(cells: Iterable[Draws]) -> list[Design]:
    """The designs of one row and kind: those of its cells, without any that no cell needs."""
    pending = [draws for draws in cells if kept(draws, ()) < KEPT]
    found = {draws_id: candidates(draws) for draws_id, draws in enumerate(pending)}
    live = [draws for draws_id, draws in enumerate(pending) if found[draws_id]]
    designs = sorted({design for items in found.values() for design in items})
    for design in sorted(designs, key=lambda item: (-item[2], -item[3], item[5])):
        rest = [item for item in designs if item != design]
        if all(kept(draws, rest) >= KEPT for draws in live):
            designs = rest
    return designs


#: Rows whose evidence is a cell that the fit of another row draws. The two linearized variances
#: read one fit. The p4 tail and twin cells of the variance study fit the classifier ratio, whose fits
#: read the ``G39`` rows, and the inventory scores them for the density rows.
ALSO_SHOWS = {
    "G67.linearized_in_sample_brr": "G67.linearized_in_sample_jkn",
    "G39.ltmle.tau2": "G10.continuous",
    "G39.sdr.tau2": "G24.mtp.in_sample",
}

Counted = dict[Shown, dict[tuple[str, str, str], list[dict[Group, float]]]]


# The original row-wide CSV is a historical control. The two scoped designs
# and per-ID decisions are in g14_designs_v1.csv and g14_cells_v1.csv.
G14_SOURCE = ("point-treatment-survival", "interval_calibration/three_arm_t3__correctly_specified")


def g14_views() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Paired census dd68127d, rows/X316/width-census, identical report and repeat stored once.

    The census ran while the advice named two folds, and the library now names five (X310), so
    its sentences are read with the present number. No label or count of the census changes.
    """
    with gzip.open(Path(__file__).with_name("g14_views.json.gz")) as stream:
        text = stream.read().decode()
    views, records = json.loads(text.replace("n_folds of two or more", "n_folds of five or more"))
    if [r["i"] for r in records] != list(range(1600)):
        raise ValueError("incomplete G14 census")
    return views, records


def collect(texts: Iterable[str]) -> Counted:
    """The ratios past a limit in each draw of each scored target, from the lines of a count."""
    found: dict[Any, dict[Any, dict[int, Any]]] = defaultdict(lambda: defaultdict(dict))
    asked: set[tuple[Shown, tuple[str, str, str]]] = set()
    for text in texts:
        line = json.loads(text)
        if line["unread"]:
            raise ValueError(f"a width was not read: {line['unread']}")
        for cell in line["cell"].split(";"):
            for row, kind, interval, name in scored().get((line["study"], cell), ()):
                if row not in (line["row"], ALSO_SHOWS.get(line["row"])):
                    continue
                reads = line["reads"]
                asked.add(((row, kind, interval), (line["study"], cell, name)))
                reported = members(cell, name, reads)
                if reported:
                    read = {index for member in reported for index in reads[member]}
                    if not read:
                        raise ValueError(f"{name} of {line['study']} {cell} reads no regression")
                    place = found[row, kind, interval][line["study"], cell, name]
                    beyond = past(line["ratios"], read)
                    # Several fits of one draw can report the target, and one of them is scored.
                    if place.setdefault(line["draw"], beyond) != beyond:
                        raise ValueError(f"two fits of {line['study']} {cell} differ on {name}")
    missing = sorted(item for item in asked if item[1] not in found[item[0]])
    if missing:
        raise LookupError(f"no fit reports these scored targets: {missing}")
    return {
        shown: {cell: [draws[i] for i in sorted(draws)] for cell, draws in cells.items()}
        for shown, cells in found.items()
    }


def _join_g14(found: Counted) -> None:
    """Join the historical control once, only when deriving the full tables."""
    shown = ("G14.three_arm", "wald", "wald")
    name = "ate_regimen[arm2 vs arm0 @ t=3]"
    if tuple(scored().get(G14_SOURCE, ())) != ((*shown, name),):
        raise ValueError("expected exactly one scored G14 source")
    if any(key[:2] == G14_SOURCE for cells in found.values() for key in cells):
        raise ValueError("duplicate historical G14 source")
    views, records = g14_views()
    (view,) = [
        v
        for v in views
        if v["target"]
        == {"statistic": "difference", "regimens": ["2", "0"], "visit": 3, "cause": 0}
        and (v["kind"], v["interval"]) == shown[1:]
    ]
    draws: list[dict[Group, float]] = []
    for record in records:
        ratios = [
            (
                r["role"],
                r["plan"],
                r["cause"],
                r["visit"],
                r["horizon"],
                c,
                round(r["units"], 3),
                r["unit"],
                r["limit"],
                r["lower_bound"],
            )
            for r, c in zip(record["catalog"], record["old"], strict=True)
        ]
        draws.append(past(ratios, view["reads"]))
    found.setdefault(shown, {})[(*G14_SOURCE, name)] = draws


def derive(texts: Iterable[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The designs of every row and kind, and what each counted cell keeps with them."""
    designs, cells = [], []
    found = collect(texts)
    _join_g14(found)
    for shown, counted in sorted(found.items()):
        own = pruned(counted.values())
        designs += [(*shown, *design) for design in own]
        for cell, draws in sorted(counted.items()):
            shares = (round(kept(draws, ()), 5), round(kept(draws, own), 5))
            cells.append((*shown, *cell, len(draws), *shares))
    shown_columns = ["row", "kind", "interval"]
    return (
        pd.DataFrame(
            designs,
            columns=[*shown_columns, "role", "unit", "visit", "horizon", "columns", "units"],
        ),
        pd.DataFrame(
            cells,
            columns=[*shown_columns, "study", "cell", "target", "draws", "inside", "kept"],
        ),
    )


# ----------------------------------------------------------------------------------- the command


def near_a_limit(path: Path) -> frozenset[str]:
    """The cells of a pilot count in which some target may pass a limit."""
    logs: dict[tuple[str, str], list[float]] = defaultdict(list)
    with path.open(encoding="utf-8") as lines:
        for text in lines:
            line = json.loads(text)
            for name, read in line["reads"].items():
                worst = (
                    max(
                        (line["ratios"][i][5] / line["ratios"][i][6] / line["ratios"][i][8])
                        if line["ratios"][i][6]
                        else math.inf
                        for i in read
                    )
                    if read
                    else 0.0
                )
                logs[line["cell"], name].append(math.log(max(worst, 1e-9)))
    return frozenset(
        cell
        for (cells, _), values in logs.items()
        for cell in cells.split(";")
        if max(values) > math.log(0.9) or np.mean(values) + MARGIN * np.std(values) > 0
    )


def count(task: tuple[str, Path, int, int, int]) -> str:
    """One shard of one study: a pilot count, and then the cells near a limit."""
    slug, out, draws, shard, shards = task
    pilot = out / f"{slug}.pilot.{shard}.jsonl"
    with pilot.open("w", encoding="utf-8") as handle:
        Counter(slug, handle, range(PILOT_DRAWS), None).run()
    near = near_a_limit(pilot)
    with (out / f"{slug}.{shard}.jsonl").open("w", encoding="utf-8") as handle:
        if near:
            Counter(slug, handle, range(shard, draws, shards), near).run()
        if slug in MASKED:
            for line in masked(slug, range(shard, draws, shards)):
                handle.write(json.dumps(line) + "\n")
    return slug


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["count", "derive"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--jobs", type=int, default=1)
    options = parser.parse_args()
    if options.step == "derive":
        with fileinput.input(sorted(options.out.glob("*.jsonl")), encoding="utf-8") as texts:
            designs, cells = derive(texts)
        designs.to_csv(DESIGNS, index=False, lineterminator="\n")
        cells.to_csv(CELLS, index=False, lineterminator="\n")
        return
    options.out.mkdir(parents=True, exist_ok=True)
    shards = options.jobs
    tasks = [
        (slug, options.out, options.draws, shard, shards)
        for slug in sorted({slug for slug, _ in scored()})
        for shard in range(shards)
    ]
    with ProcessPoolExecutor(options.jobs) as pool:
        for slug in pool.map(count, tasks):
            print(slug, flush=True)


if __name__ == "__main__":
    main()
