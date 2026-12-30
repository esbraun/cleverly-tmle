"""Generate the memory guard's literals and the reference's constants table from the calibration.

The memory guard of ``LTMLE``, ``SDR`` and ``IPSI`` (``cleverly.longitudinal._memory_guard``)
holds three tables that come from the X106 J2d calibration runs, copied here byte for byte from
the plans repository (``rows/X106/J2/evidence/2026-11-19-j2d/rev9/``):

=====================  =========================================================================
file                   what it holds
=====================  =========================================================================
``constants.json``     the per-family draw constants (bytes per unit per count, ``c0`` in bytes)
                       fitted by ``fit.py``; ``CONSTANTS``
``worker-share.json``  ``WORKER_BYTES``, ``HELPER_BYTES`` and the per-family ``(F, w, m, c)``
                       points of the worker term, written by ``coldterm.py`` with ``c = 0``;
                       ``WORKER_SHARE``.  ``ipsi`` and ``sdr`` were refitted by X157-F7
                       (``x157/fit/fitshare.py``, whose last output line they are)
``extbox.out``         the in-range predicate written by ``extbox.py``: each family's fitted
                       bounds and the box of each checked extension; ``FITTED`` and
                       ``EXTENSIONS``, then the floor check's verdict.  One correction is
                       applied: the time-to-event families' fitted cells were censored, which
                       ``extbox.py`` did not record
=====================  =========================================================================

The accuracy section of the reference quotes ranges from other calibration outputs, copied byte
for byte from the same plans directories into two subdirectories.  :func:`accuracy_readings`
reads every quoted number from them, and :func:`accuracy_phrases` gives the sentences that quote
them:

``rev9/`` (from ``rows/X106/J2/evidence/2026-11-19-j2d/rev9/``)
    ``packet10.out`` (resident set over traced peak), ``band_check.out`` and
    ``band_check-outside.out`` (the band term inside and outside the margin, before the part D
    refit), ``band-*.jsonl`` (band-on and band-off peaks), ``coldterm.out`` (parallel runs),
    ``fit11c-sum.out`` (the summed objective), ``bins.jsonl`` and ``dens.jsonl`` (the density
    routes' peaks) and ``witness11.jsonl`` (the fast-suite fixtures at 2,000 units).
``part_d/`` (from ``rows/X106/D/evidence/2026-11-25-j2d-recal/``)
    ``fit.out`` (every family's fitted and checked cells against the shipped constants),
    ``fit-no-ceiling.out`` (the refit without the 3.5 ceiling), ``band_check.out`` (the refitted
    families' band cells) and ``liblinear-readings.jsonl``.

``separable/`` (X137 part 3, from the part D grid rerun on the row-blocked separable walk)
    ``cells.jsonl``, ``fit.out`` and ``constants.json``: the ``hazard_separable`` constants,
    which replace that family's entry of ``constants.json`` (:func:`constants`), and the
    readings :func:`separable_phrases` quotes.

``part_h/`` (X142 part H, from the plans repository's ``rows/X142/remaining/H/``)
    ``cells.jsonl``, ``fit.out``, ``constants.json`` and ``readings.out``: the four binned and
    index continuous families refitted with the ``pB`` term on the part D cells rerun on current
    code and width cells to 100 design columns (:func:`part_h_constants`,
    :func:`part_h_phrases`); ``extbox.out`` above is that run's.

``x157/`` (X157-F7, from the plans repository's ``rows/X157/guard/``)
    ``fit/fitshare.py``, its output ``fit/fit.out`` and its inputs: run 2's
    ``records/records.jsonl`` and run 3's ``records-run3/current.jsonl`` (cold parallel ``IPSI``
    and ``SDR`` runs on current code, with the guard's prediction parts), ``records-run3/
    pre-x137.jsonl`` (the drift anchors on pre-X137 code) and ``fit/archived/`` (the J2d rev 9
    cold rows, with each row's draw recomputed by the current ``draw_bytes`` in ``draw.json``).
    The fit's last output line is the ``ipsi`` and ``sdr`` points of ``worker-share.json``
    (:func:`share_rows`).

``WORKER_BYTES`` and ``HELPER_BYTES`` live in ``cleverly.estimators._memory``, which the
point-treatment guard shares, and are not printed; the test checks them against
``worker-share.json``.

``python -m tests.diagnostics.x106_j2d_memory.generate`` prints the literals to paste into the
module and the Markdown tables of ``docs/technical-reference/longitudinal-tmle.md``.
``tests/unit/test_longitudinal_memory_guard.py`` checks that the module's literals and the
reference's table equal what this script reads.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).parent

#: The fields of the in-range predicate, in the order ``extbox.py`` writes them.
FIELDS = (
    "n",
    "T",
    "plans",
    "causes",
    "folds",
    "width",
    "bins",
    "paths",
    "horizons",
    "repeats",
    "bootstrap",
    "levels",
    "censored",
    "msm",
)

#: The families whose calibration cells were built from ``make_point_survival``, whose panels
#: are censored although the cases set no ``censor`` flag (:func:`predicate`).
POINT_SURVIVAL = ("hazard_one_node", "hazard_separable")

#: The count of each constant, as the reference's table names it.
TERM_COUNTS = {
    "c0": "fixed, MiB",
    "RSJ": "$R S J$",
    "RT": "$R T$",
    "RTJ": "$R T J$",
    "T": "$T$",
    "TJ": "$T J$",
    "RHJ": "$R H J$",
    "p": "$p$",
    "Rp": "$R p$",
    "Tp": "$T p$",
    "one": "$1$",
    "FRT": "$F R T$",
    "FT": "$F T$",
    "TB": "$T B$",
    "RTB": "$R T B$",
    "FTB": "$F T B$",
    "pB": "$p B$",
    "B_n": "$B / n$",
    "BB": "$B^2$",
    "TBB": "$T B^2$",
    "RS_msm": "$R S$ (working model)",
    "TU": "$T U$",
    "TUJ": "$T U J$",
    "Up": "$U p$",
}

#: The families of the reference's main constants table, in its order.
MAIN_FAMILIES = (
    "ltmle",
    "ltmle_continuous",
    "sdr",
    "sdr_continuous",
    "ipsi",
    "hazard_one_node",
    "hazard_backward",
    "hazard_paths",
    "hazard_separable",
)

#: The continuous families of the two density routes that build no indicator block (rev 11d),
#: which the reference's second constants table lists.
ROUTE_FAMILIES = (
    "ltmle_continuous_index",
    "sdr_continuous_index",
    "ltmle_continuous_classifier",
    "sdr_continuous_classifier",
    "ltmle_continuous_tablefree",
    "sdr_continuous_tablefree",
)

#: Every family, in the order the reference's range tables list them.
FAMILIES = (
    "ltmle",
    "ltmle_continuous",
    "ltmle_continuous_index",
    "ltmle_continuous_classifier",
    "ltmle_continuous_tablefree",
    "sdr",
    "sdr_continuous",
    "sdr_continuous_index",
    "sdr_continuous_classifier",
    "sdr_continuous_tablefree",
    "ipsi",
    "hazard_one_node",
    "hazard_backward",
    "hazard_paths",
    "hazard_separable",
)


def constants() -> dict[str, dict[str, float]]:
    """The per-family draw constants: ``constants.json``, with the retraced families of
    ``separable/constants.json`` (:data:`SEPARABLE_DIR`) and ``part_h/constants.json``
    (:data:`PART_H_DIR`) in place of theirs, and the table-free families of
    ``tablefree/constants.json`` (:data:`TABLEFREE_DIR`)."""
    table = dict(json.loads((HERE / "constants.json").read_text()))
    table.update(separable_constants())
    table.update(part_h_constants())
    table.update(tablefree_constants())
    return table


#: The separable records (X137 part 3), from the plans X106 part D grid (``grid.py`` and
#: ``fit.py`` of ``rows/X106/D/evidence/2026-11-25-j2d-recal/``) rerun on the row-blocked
#: separable walk: the same 98 fitted and 3 checked ``hazard_separable`` cells, ``cells.jsonl``
#: (one row per cell), ``fit.out`` and ``constants.json``.  The cells and their counts are the
#: part D ones, so the fitted bounds of ``extbox.out`` still hold.
SEPARABLE_DIR = HERE / "separable"

#: The families whose constants ``separable/`` or ``part_h/`` refits, whose rows of
#: ``part_d/fit.out`` read the constants before the refit and so leave :func:`accuracy_readings`.
RETRACED = (
    "hazard_separable",
    "ltmle_continuous",
    "sdr_continuous",
    "ltmle_continuous_index",
    "sdr_continuous_index",
)


def separable_constants() -> dict[str, dict[str, float]]:
    """The refitted ``hazard_separable`` constants (``separable/constants.json``)."""
    raw = json.loads((SEPARABLE_DIR / "constants.json").read_text())
    assert set(raw) == {"hazard_separable"}, sorted(raw)
    return dict(raw)


def separable_readings() -> dict[str, tuple[float, float]]:
    """The fitted and checked ranges of ``separable/fit.out``, and the per-size fitted ranges."""
    families, cells = _fit_summary(SEPARABLE_DIR / "fit.out")
    fitted = [float(row[key]) for row in families for key in ("low", "high")]
    checked = [float(cast(float, c["ratio"])) for c in cells]
    return {
        "fitted": (min(fitted), max(fitted)),
        "checked": (min(checked), max(checked)),
        "cells": (sum(int(row["cells"]) for row in families), len(checked)),
    }


def separable_phrases() -> tuple[str, ...]:
    """The sentences of the reference that quote :func:`separable_readings`."""
    r = separable_readings()
    fitted, checked = r["cells"]
    return (
        f"refitted on the same {fitted:.0f} fitted and {checked:.0f} checked cells traced again on the row-blocked walk",
        f"the prediction reads {_two(r['fitted'][0])} to {_two(r['fitted'][1])} times the traced peak on the fitted cells and {_two(r['checked'][0])} to {_two(r['checked'][1])} on the checked ones",
    )


#: The width records (X142 part H): the X106 part D grid of the four continuous families
#: (:data:`REFITTED`) rerun on current code, with width cells at 30, 60 and 100 design columns
#: and 20, 40 and 93 declared bins, T-pairing cells at four nodes, and off-shape width-100 cells
#: (one and ten folds, one and four regimens, eight nodes, 5,000 units), from plans
#: ``rows/X142/remaining/H/`` (``run/`` the grid, ``fold/`` the fit).  ``cells.jsonl`` is the
#: fit input (one row per cell, part D's family labels), ``fit.out`` and ``constants.json`` are
#: ``fit.py``'s output with the ``pB`` term, and ``readings.out`` reads the width cells and the
#: two sealed width cells against the part D constants and the refit.
PART_H_DIR = HERE / "part_h"


def part_h_constants() -> dict[str, dict[str, float]]:
    """The refitted constants of the four continuous families (``part_h/constants.json``)."""
    raw = json.loads((PART_H_DIR / "constants.json").read_text())
    assert set(raw) == set(REFITTED), sorted(raw)
    return dict(raw)


#: The ``cells.jsonl`` kinds of the width grid and the T pair, which ``readings.out`` reads.
PART_H_WIDTH = ("h_width", "h_tpair")

_READING = re.compile(
    r"^(?P<id>[\w-]+)\s+(?P<family>\w+)\s+(?P<n>\d+)\s+(?P<width>\d+)\s+(?P<bins>\d+)"
    r"\s+(?P<shipped>[\d.]+)\s+(?P<refit>[\d.]+)(?P<final>\s+FINAL)?$"
)


def _part_h_counts(row: dict[str, Any]) -> Any:
    """The guard's :class:`FitCounts` of a ``part_h`` record, at one worker as it ran."""
    from dataclasses import fields

    from cleverly.longitudinal import _memory_guard as guard

    names = {f.name for f in fields(guard.FitCounts)}
    raw = {key: value for key, value in row["counts"].items() if key in names}
    raw["horizons"] = tuple(raw["horizons"])
    raw["pooled"] = tuple(tuple(phase) for phase in raw.get("pooled") or ())
    return guard.FitCounts(**raw)


def part_h_readings() -> dict[str, Any]:
    """The part H readings the reference quotes.

    ``fitted``, ``checked`` and ``cells`` come from ``part_h/fit.out``.  The width cells' and the
    sealed finals' readings against the shipped constants are computed live from
    ``part_h/cells.jsonl`` and ``part_h/final.jsonl``; their readings against the part D constants,
    which the guard no longer carries, come from ``part_h/readings.out``.  ``trule`` is the range of
    per-bin ratios of ``part_h/trule.out`` (the T rule, fixed before the run: the ``TpB`` term only
    above 1.5).
    """
    from cleverly.longitudinal import _memory_guard as guard

    families, cells = _fit_summary(PART_H_DIR / "fit.out")
    fitted = [float(row[key]) for row in families for key in ("low", "high")]
    checked = [float(cast(float, c["ratio"])) for c in cells]
    width = [
        m.groupdict()
        for line in (PART_H_DIR / "readings.out").read_text().splitlines()
        if (m := _READING.match(line))
    ]
    shipped = {w["id"]: float(w["shipped"]) for w in width}

    def reading(row: dict[str, Any]) -> float:
        return guard.predicted_bytes(_part_h_counts(row)) / float(row["peak"])

    width_rows = [
        row for row in _jsonl(PART_H_DIR / "cells.jsonl") if row["family"] in PART_H_WIDTH
    ]
    final_rows = _jsonl(PART_H_DIR / "final.jsonl")
    assert {str(row["id"]) for row in width_rows + final_rows} == set(shipped)
    refit = [reading(row) for row in width_rows]
    fit_shipped = [shipped[str(row["id"])] for row in width_rows]
    trule = [
        float(m[1])
        for m in re.finditer(r"per-bin ratio ([\d.]+)", (PART_H_DIR / "trule.out").read_text())
    ]
    return {
        "fitted": (min(fitted), max(fitted)),
        "checked": (min(checked), max(checked)),
        "checked_cells": cells,
        "cells": (sum(int(row["cells"]) for row in families), len(checked)),
        "width_cells": len(width_rows),
        "width_shipped": (min(fit_shipped), max(fit_shipped)),
        "width_refit": (min(refit), max(refit)),
        "final": tuple((shipped[str(row["id"])], reading(row)) for row in final_rows),
        "trule": (len(trule), min(trule), max(trule)),
    }


def part_h_phrases() -> tuple[str, ...]:
    """The sentences of the reference that quote :func:`part_h_readings`."""
    r = part_h_readings()
    fitted, checked = r["cells"]
    (a_shipped, a_refit), (b_shipped, b_refit) = r["final"]
    return (
        f"refitted on {fitted} fitted and {checked} checked cells",
        f"the prediction reads {_two(r['fitted'][0])} to {_two(r['fitted'][1])} times the traced peak on the fitted cells and {_two(r['checked'][0])} to {_two(r['checked'][1])} on the checked ones",
        f"the {r['width_cells']} width cells read {_two(r['width_shipped'][0])} to {_two(r['width_shipped'][1])} against the part D constants and {_two(r['width_refit'][0])} to {_two(r['width_refit'][1])} against the refit",
        f"read {_two(a_shipped)} and {_two(b_shipped)} against the part D constants and {_two(a_refit)} and {_two(b_refit)} against the refit",
        f"at four nodes was {_two(r['trule'][1])} to {_two(r['trule'][2])} times the rise at two nodes",
    )


#: The table-free records (X142 part I-b), from the plans repository's
#: ``rows/X142/remaining/I/b/`` (grid ``out/`` on cleverly-tmle 872c295fa9, folded by ``fold/``):
#: ``cells.jsonl`` (865 records, traced and resident, each with the guard's counts),
#: ``fit.out`` and ``constants.json`` (``fold/ib_fit.py``), ``share.out`` (``fold/ib_share.py``,
#: X157-F7's program on the parallel records) and ``extbox.out`` (``fold/ib_box.py``: fitted
#: bounds to 100,000 units, one box per family above).
TABLEFREE_DIR = HERE / "tablefree"


def tablefree_constants() -> dict[str, dict[str, float]]:
    """The ``ltmle_continuous_tablefree`` and ``sdr_continuous_tablefree`` constants."""
    table = json.loads((TABLEFREE_DIR / "constants.json").read_text())
    assert set(table) == {"ltmle_continuous_tablefree", "sdr_continuous_tablefree"}
    return table


#: The X106 labels of the rerun records part D fitted; the others (``band``, ``bins_check``,
#: ``dens_check``) are checked (``fold/ib_fit.py``).
TABLEFREE_FITTED_X106 = ("mtp", "bins", "bins_low", "dens", "big", "f10")


def tablefree_cells() -> list[dict[str, Any]]:
    """``tablefree/cells.jsonl`` with each record's :class:`FitCounts` (``counts``, relabelled
    to its ``_tablefree`` family), the measured bytes (``value``) and its kind: ``fitted``,
    ``checked``, ``rss`` (one worker, resident), ``jobs`` (parallel, resident) or ``final``."""
    from dataclasses import fields

    from cleverly.longitudinal import _memory_guard as guard

    names = {f.name for f in fields(guard.FitCounts)}
    out = []
    for row in _jsonl(TABLEFREE_DIR / "cells.jsonl"):
        raw = {key: value for key, value in dict(row["counts"]).items() if key in names}
        raw["horizons"] = tuple(raw["horizons"])
        raw["pooled"] = tuple(tuple(phase) for phase in raw.get("pooled") or ())
        base = "ltmle_continuous" if raw["estimator"] == "LTMLE" else "sdr_continuous"
        raw["family"] = base + "_tablefree"
        case = dict(row["case"])
        plain = (
            case.get("repeats", 1) == 1
            and not case.get("boot")
            and not case.get("censor")
            and case.get("n_jobs", 1) == 1
        )
        if row["set"] == "final":
            kind = "final"
        elif row["mode"] == "rss":
            kind = "rss" if row["jobs"] == 1 else "jobs"
        elif plain and (
            row["origin"] in ("width", "scale")
            or (row.get("x106") in TABLEFREE_FITTED_X106 and not case.get("sim"))
        ):
            kind = "fitted"
        else:
            kind = "checked"
        value = float(row["peak"] if row["mode"] == "traced" else row["rise"])
        out.append(dict(row, counts=guard.FitCounts(**raw), kind=kind, value=value))
    return out


def tablefree_readings() -> dict[str, Any]:
    """The table-free families' readings against the installed constants, computed live.

    ``fitted``: ``MARGIN`` times the draw over the traced peak; ``checked``, ``final``: the
    one-worker prediction over the traced peak; ``rss``: the one-worker prediction over the
    resident rise; ``jobs``: the prediction over the resident rise at the record's workers.
    Each is ``(cells, lowest, highest)``; ``final`` is the two sealed readings by id.
    """
    from dataclasses import replace

    from cleverly.longitudinal import _memory_guard as guard

    cells = tablefree_cells()
    out: dict[str, Any] = {}
    for kind in ("fitted", "checked", "rss", "jobs"):
        ratios = []
        for c in cells:
            if c["kind"] != kind:
                continue
            counts = c["counts"] if kind == "jobs" else replace(c["counts"], jobs=1)
            if kind == "fitted":
                ratios.append(guard.MARGIN * guard.draw_bytes(counts) / c["value"])
            else:
                ratios.append(guard.predicted_bytes(counts) / c["value"])
        out[kind] = (len(ratios), min(ratios), max(ratios))
    out["final"] = {
        c["id"]: guard.predicted_bytes(replace(c["counts"], jobs=1)) / c["value"]
        for c in cells
        if c["kind"] == "final"
    }
    out["cells"] = len(cells)
    return out


def tablefree_fit() -> dict[str, dict[str, float]]:
    """Rerun ``fold/ib_fit.py``'s program on the fitted records: per family, minimise the sum of
    draw / peak subject to draw >= peak and ``MARGIN`` x draw <= 3.5 x peak, constants >= 0."""
    import numpy as np
    from scipy.optimize import linprog

    from cleverly.longitudinal import _memory_guard as guard

    names = ["c0", *guard.TERMS]
    out = {}
    for family in ("ltmle_continuous_tablefree", "sdr_continuous_tablefree"):
        cells = [
            c for c in tablefree_cells() if c["kind"] == "fitted" and c["counts"].family == family
        ]
        x = np.array(
            [
                [1.0] + [8.0 * c["counts"].n * term(c["counts"]) for term in guard.TERMS.values()]
                for c in cells
            ]
        )
        y = np.array([c["value"] for c in cells])
        used = x.any(axis=0)
        scale = x[:, used].max(axis=0)
        a = np.vstack([-(x[:, used] / scale), guard.MARGIN * x[:, used] / scale])
        b = np.concatenate([-y, 3.5 * y])
        res = linprog(
            ((x[:, used] / scale) / y[:, None]).sum(axis=0),
            A_ub=a,
            b_ub=b,
            bounds=[(0, None)] * int(used.sum()),
            method="highs",
        )
        assert res.success, res.message
        coef = np.zeros(len(names))
        coef[used] = res.x / scale
        out[family] = {name: float(v) for name, v in zip(names, coef, strict=True) if v > 0}
    return out


TABLEFREE_KINDS = {
    "fitted": "fitted cells",
    "checked": "checked cells",
    "rss": "one-worker resident cells",
    "jobs": "parallel resident cells",
}


def tablefree_phrases() -> tuple[str, ...]:
    """The sentences of the reference that quote :func:`tablefree_readings`."""
    r = tablefree_readings()
    final = r["final"]

    def span(key: str) -> str:
        count, low, high = r[key]
        return f"the {count} {TABLEFREE_KINDS[key]} read {_two(low)} to {_two(high)}"

    return (
        f"Of the {r['cells']} records",
        span("fitted"),
        span("checked"),
        span("rss"),
        span("jobs"),
        f"read {_two(final['c-sdr_mtp-tablefree-T6-R3-F5-B240-n30000'])} and "
        f"{_two(final['s-mtp-tablefree_index-T4-F3-w60-B40-n300000'])}",
    )


#: The pooled-phase records (X168-F6, refitted by X137 part 1 on stacks built by index), from
#: plans ``rows/X137/cal/grid_x137.py`` (X168-F6's grid with high-at-risk sets) and
#: ``rows/X137/cal/fit5.py``: ``cells.jsonl``
#: (one row per cell), ``fit.out`` and ``constants.json``.  The one ``hazard_separable`` cell
#: (a held-out check, whose peak falls in the walk) was traced again on the row-blocked
#: separable walk when ``separable/`` refitted that family (X137 part 3).
POOLED_DIR = HERE / "pooled"


def pooled_checked(case: dict[str, Any]) -> bool:
    """Whether a pooled cell is a held-out check cell rather than a fitted one."""
    return bool(case["n"] == 50000 or case["separable"] or case["eliminate"])


def pooled_cells() -> list[dict[str, Any]]:
    """Every pooled record of ``pooled/cells.jsonl``."""
    return [cast(dict[str, Any], row) for row in _jsonl(POOLED_DIR / "cells.jsonl")]


def pooled_constants() -> dict[str, dict[str, float]]:
    """The pooled constants per group (``default`` and ``sdr``): ``c0``, ``stack``, ``rows`` and
    ``design`` (``pooled/constants.json``)."""
    raw = json.loads((POOLED_DIR / "constants.json").read_text())
    return {
        group: {
            "c0": values["c0"],
            "stack": values["c_stack"],
            "rows": values["c_rows"],
            "design": values["c_design"],
        }
        for group, values in raw.items()
    }


def pooled_range() -> tuple[tuple[str, ...], dict[str, tuple[int, int]]]:
    """The pooled families and the bounds of each pooled field over the fitted cells."""
    fitted = [row["counts"] for row in pooled_cells() if not pooled_checked(row["case"])]
    names = {
        "n": "n",
        "T": "n_times",
        "width": "width",
        "folds": "folds",
        "plans": "plans",
        "causes": "causes",
    }
    bounds = {
        field: (min(int(c[key]) for c in fitted), max(int(c[key]) for c in fitted))
        for field, key in names.items()
    }
    return tuple(sorted({str(c["family"]) for c in fitted})), bounds


def pooled_table() -> str:
    """The reference's table of the pooled constants and the pooled range."""
    constants = pooled_constants()
    families, bounds = pooled_range()
    names = {
        "n": "units",
        "T": "nodes",
        "width": "design columns $p$",
        "folds": "folds",
        "plans": "plans",
        "causes": "causes",
    }
    rows = [
        "| quantity | `ltmle`, `hazard_one_node` | `sdr` |",
        "| --- | --- | --- |",
        f"| $c_0$, bytes | {_number(constants['default']['c0'])} | {_number(constants['sdr']['c0'])} |",
        f"| $c_{{\\text{{stack}}}}$ | {_number(constants['default']['stack'])} | {_number(constants['sdr']['stack'])} |",
        f"| $c_{{\\text{{rows}}}}$ | {_number(constants['default']['rows'])} | {_number(constants['sdr']['rows'])} |",
        f"| $c_{{\\text{{design}}}}$ | {_number(constants['default']['design'])} | {_number(constants['sdr']['design'])} |",
        "",
        "| range | value |",
        "| --- | --- |",
        f"| families | {', '.join(f'`{f}`' for f in families)} |",
    ]
    rows += [f"| {names[field]} | {_span(low, high)} |" for field, (low, high) in bounds.items()]
    return "\n".join(rows)


def pooled_counts(row: dict[str, Any]) -> Any:
    """A pooled record's guard counts, with the pooled phases the installed guard counts.

    The records ran before the pooled count existed, so the phases are rebuilt from the cell:
    censoring on, causes eliminated as the cell declares, and one separable plan (never
    stacked) on a separable cell.
    """
    from types import SimpleNamespace

    from cleverly.longitudinal import _memory_guard as guard

    raw = dict(row["counts"])
    raw["horizons"] = tuple(raw["horizons"])
    case = row["case"]
    raw["pooled"] = guard.pooled_phases(
        SimpleNamespace(
            hazard_pooling="pooled",
            survival_model="hazard" if case["est"] == "hz" else "iterated_mean",
        ),
        SimpleNamespace(
            n_times=raw["n_times"],
            censoring_names=("C",),
            known_mechanisms=None,
            eliminated=("death",) if case["eliminate"] else (),
        ),
        plans=raw["plans"] - (1 if case["separable"] else 0),
        levels=raw["levels"],
    )
    return guard.FitCounts(**raw)


def pooled_readings() -> dict[str, Any]:
    """The pooled section's quoted readings, from ``pooled/cells.jsonl`` and the installed guard.

    Each cell's ratio is the margined prediction over its traced peak, with the pooled phases
    the installed guard counts (``after``) and without them (``before``).
    """
    from dataclasses import replace

    from cleverly.longitudinal import _memory_guard as guard

    ratios: dict[str, list[float]] = {"fitted": [], "checked": [], "before": []}
    largest: tuple[float, float] = (0.0, 0.0)
    for row in pooled_cells():
        case = row["case"]
        counts = pooled_counts(row)
        peak = float(row["peak"])
        ratios["checked" if pooled_checked(case) else "fitted"].append(
            guard.predicted_bytes(counts) / peak
        )
        node = guard.predicted_bytes(replace(counts, pooled=()))
        ratios["before"].append(node / peak)
        if peak > largest[0]:
            largest = (peak, float(node))
    return {
        **{key: (min(values), max(values)) for key, values in ratios.items()},
        "largest": largest,
    }


def pooled_phrases() -> tuple[str, ...]:
    """The sentences of the reference's pooled section that quote :func:`pooled_readings`."""
    r = pooled_readings()
    return (
        f"Every fitted cell reads {_two(r['fitted'][0])} to {_two(r['fitted'][1])} times its traced peak",
        f"read {_two(r['checked'][0])} to {_two(r['checked'][1])}",
        f"Before this term a pooled fit read {_two(r['before'][0])} to {_two(r['before'][1])} of its peak",
        f"traced {r['largest'][0] / 1e9:.1f} GB against a {r['largest'][1] / 1e9:.1f} GB prediction",
    )


#: The drift-correction records (X168-F7), from plans ``rows/X168/fixes/F7/cal/grid.py`` and
#: ``fit.py``: ``cells.jsonl`` (one row per cell), ``fit.out`` and ``constants.json``.
DRIFT_DIR = HERE / "drift"


def drift_checked(case: dict[str, Any]) -> bool:
    """Whether a drift cell is a held-out check cell rather than a fitted one."""
    return bool(case["n"] == 50000 or case["F"] == 1 or case["pooled"] or not case["censoring"])


def drift_cells() -> list[dict[str, Any]]:
    """Every drift record of ``drift/cells.jsonl``."""
    return [cast(dict[str, Any], row) for row in _jsonl(DRIFT_DIR / "cells.jsonl")]


def drift_constants() -> dict[str, float]:
    """The drift constants (``drift/constants.json``): ``c0``, ``ret_w``, ``ret_T``,
    ``ret_wT``, ``tau`` and ``view``."""
    raw = json.loads((DRIFT_DIR / "constants.json").read_text())
    return {key: float(raw[key]) for key in ("c0", "ret_w", "ret_T", "ret_wT", "tau", "view")}


def drift_range() -> dict[str, tuple[int, int]]:
    """The bounds of each drift field over the fitted cells."""
    fitted = [row["counts"] for row in drift_cells() if not drift_checked(row["case"])]
    # The loop runs on the kept nuisances, whatever the folds; the family's box reads them.
    names = {"n": "n", "T": "n_times", "tau": "drift", "width": "width"}
    return {
        field: (min(int(c[key]) for c in fitted), max(int(c[key]) for c in fitted))
        for field, key in names.items()
    }


def drift_long_range() -> tuple[int, dict[str, tuple[int, int]]]:
    """The node count the drift grid reached at every design width, and the box beyond it.

    Up to the first count, the drift calibration measured its whole range of units and columns;
    above it, only the cells of the long-horizon arm, whose units and columns bound a drift fit
    with more nodes than that.
    """
    fitted = [row["counts"] for row in drift_cells() if not drift_checked(row["case"])]
    widest = max(int(c["width"]) for c in fitted)
    full = max(int(c["n_times"]) for c in fitted if int(c["width"]) == widest)
    longer = [c for c in fitted if int(c["n_times"]) > full]
    return full, {
        field: (min(int(c[field]) for c in longer), max(int(c[field]) for c in longer))
        for field in ("n", "width")
    }


def drift_table() -> str:
    """The reference's table of the drift constants and the drift range."""
    constants = drift_constants()
    labels = {
        "c0": "$c_0$, bytes",
        "ret_w": "$c_{w}$",
        "ret_T": "$c_{T}$",
        "ret_wT": "$c_{wT}$",
        "tau": "$c_{\\tau}$",
        "view": "$c_{\\text{view}}$",
    }
    names = {
        "n": "units",
        "T": "nodes",
        "tau": "largest horizon",
        "width": "design columns $p$",
    }
    rows = ["| constant | value |", "| --- | --- |"]
    rows += [f"| {labels[key]} | {_number(value)} |" for key, value in constants.items()]
    rows += ["", "| range | value |", "| --- | --- |"]
    rows += [
        f"| {names[field]} | {_span(low, high)} |" for field, (low, high) in drift_range().items()
    ]
    return "\n".join(rows)


def drift_counts(row: dict[str, Any]) -> Any:
    """A drift record's guard counts."""
    from cleverly.longitudinal import _memory_guard as guard

    raw = dict(row["counts"])
    raw["horizons"] = tuple(raw["horizons"])
    raw["pooled"] = tuple(tuple(phase) for phase in raw.get("pooled", ()))
    return guard.FitCounts(**raw)


def drift_readings() -> dict[str, Any]:
    """The drift section's quoted readings, from ``drift/cells.jsonl`` and the installed guard.

    Each cell's ratio is the margined prediction over its traced peak, with the drift term
    (``fitted``, ``checked``) and without it (``before``).
    """
    from dataclasses import replace

    from cleverly.longitudinal import _memory_guard as guard

    ratios: dict[str, list[float]] = {"fitted": [], "checked": [], "before": []}
    for row in drift_cells():
        counts = drift_counts(row)
        peak = float(row["peak"])
        ratios["checked" if drift_checked(row["case"]) else "fitted"].append(
            guard.predicted_bytes(counts) / peak
        )
        ratios["before"].append(guard.predicted_bytes(replace(counts, drift=0)) / peak)
    return {key: (min(values), max(values)) for key, values in ratios.items()}


def drift_phrases() -> tuple[str, ...]:
    """The sentences of the reference's drift section that quote :func:`drift_readings`."""
    r = drift_readings()
    return (
        f"Every fitted cell reads {_two(r['fitted'][0])} to {_two(r['fitted'][1])} times its traced peak",
        f"read {_two(r['checked'][0])} to {_two(r['checked'][1])}",
        f"Without the drift term the same cells read {_two(r['before'][0])} to {_two(r['before'][1])}",
    )


JOINT_DIR = HERE / "joint"
JOINT_KEYS = ("torch", "torch_worker", "activation", "residual")


def joint_cells() -> list[dict[str, Any]]:
    """Every joint-learner record of ``joint/cells.jsonl`` (X167-F1 change 10).

    Each record holds a calibration cell's guard counts, read by ``fit_counts`` on the cell's
    own call, and its readings: ``joint`` the joint phase's peak over the baseline, ``whole``
    the whole call's, and at ``j > 1`` workers ``per_worker`` one worker's share.  ``kind`` is
    ``traced`` (Python allocations), ``rss`` (one process's high-water mark) or ``pss`` (the
    process tree's proportional set size).
    """
    calibration = [cast(dict[str, Any], row) for row in _jsonl(JOINT_DIR / "cells.jsonl")]
    return calibration + [row for row in held_cells() if row["joined"]]


def held_cells() -> list[dict[str, Any]]:
    """Every held-out record of ``joint/held.jsonl`` (X167-F1 change 11, job H, plan A6).

    The records have :func:`joint_cells`' fields plus ``set`` (the job H machine),
    ``joined`` (a floor miss of H1-H4 that joined the fit under A6 rule 4, so
    :func:`joint_cells` holds it too), ``extends`` (a cell whose pass widens :func:`joint_range`
    under A6 rule 3) and ``missed`` (a replacement cell of H5/H6 that missed a floor after the
    refit: A6's second miss, so under plan A7 no cell extends and the range is the calibration
    box).  A joined cell never extends, and a missed cell neither joins nor extends.
    """
    rows = [cast(dict[str, Any], row) for row in _jsonl(JOINT_DIR / "held.jsonl")]
    assert not any(row["joined"] and row["extends"] for row in rows)
    assert not any(row["missed"] and (row["joined"] or row["extends"]) for row in rows)
    assert not (any(row["missed"] for row in rows) and any(row["extends"] for row in rows))
    return rows


def joint_counts(row: dict[str, Any]) -> Any:
    """A joint record's guard counts."""
    from cleverly.longitudinal import _memory_guard as guard

    raw = dict(row["counts"])
    raw["horizons"] = tuple(raw["horizons"])
    raw["pooled"] = tuple(tuple(phase) for phase in raw.get("pooled", ()))
    raw["joint"] = guard.JointCounts(**raw["joint"])
    return guard.FitCounts(**raw)


def _joint_floor(row: dict[str, Any]) -> float:
    """The bytes a cell's joint prediction must reach before :data:`MARGIN`."""
    from cleverly.longitudinal import _memory_guard as guard

    floor = 1.0 if row["kind"] == "traced" else guard.LEARNER_RESIDENT_FLOOR / guard.MARGIN
    return floor * float(row["joint"])


def joint_ceiling(row: dict[str, Any]) -> bool:
    """Whether a cell's reading bounds the prediction from above as well as below.

    A traced reading at ``j > 1`` workers sees the parent's Python allocations only, not the
    workers or PyTorch, so it is a floor and nothing more.
    """
    return bool(row["kind"] != "traced" or int(row["jobs"]) == 1)


def joint_fit() -> dict[str, float]:
    """The joint family's constants, fitted on ``joint/cells.jsonl``.

    Stage 1, on the one-process cells: ``torch``, ``activation`` and ``residual`` minimize the
    largest margined prediction over a resident (``rss``) reading, subject to at least
    :data:`MARGIN` times every traced peak and :data:`LEARNER_RESIDENT_FLOOR` times every
    resident one.  Stage 2, on the worker cells: ``torch_worker`` is the least that keeps each
    tree's reading, and each worker's share, under the same resident floor.  The constants
    round up: the intercepts to whole bytes, the slopes to four decimals.
    """
    import math

    import numpy as np
    from scipy.optimize import linprog

    from cleverly.longitudinal import _memory_guard as guard

    zero = dict.fromkeys(JOINT_KEYS, 0.0)

    def features(counts: Any) -> tuple[float, np.ndarray]:
        known = guard.joint_bytes(counts, zero)
        unit = [
            guard.joint_bytes(counts, {**zero, key: 1.0}) - known
            for key in ("torch", "activation", "residual")
        ]
        return known, np.array(unit)

    single = [r for r in joint_cells() if int(r["jobs"]) == 1]
    # Variables: torch, activation, residual, and the bound t on the resident ratios.
    rows, bounds = [], []
    for row in single:
        known, x = features(joint_counts(row))
        rows.append([*(-x), 0.0])
        bounds.append(known - _joint_floor(row))
        if row["kind"] == "rss":
            value = float(row["joint"])
            rows.append([*(x / value), -1.0])
            bounds.append(-known / value)
    result = linprog(
        [0.0, 0.0, 0.0, 1.0], A_ub=rows, b_ub=bounds, bounds=[(0, None)] * 4, method="highs"
    )
    assert result.success, result.message
    torch = float(math.ceil(result.x[0]))
    activation = math.ceil(result.x[1] * 1e4) / 1e4
    residual = math.ceil(result.x[2] * 1e4) / 1e4
    fitted = {"torch": torch, "torch_worker": 0.0, "activation": activation, "residual": residual}
    need = 0.0
    for row in joint_cells():
        jobs = int(row["jobs"])
        if jobs == 1:
            continue
        counts = joint_counts(row)
        short = _joint_floor(row) - guard.joint_bytes(counts, fitted)
        need = max(need, short / jobs)
        if row.get("per_worker") is not None:
            worker = guard._joint_parts(counts)[2]
            one = worker + activation * guard._joint_parts(counts)[3]
            one += residual * guard._joint_parts(counts)[4]
            floor = guard.LEARNER_RESIDENT_FLOOR / guard.MARGIN * float(row["per_worker"])
            need = max(need, floor - guard.WORKER_BYTES - one)
    fitted["torch_worker"] = float(math.ceil(need))
    return fitted


def joint_constants() -> dict[str, float]:
    """The joint constants (``joint/constants.json``)."""
    raw = json.loads((JOINT_DIR / "constants.json").read_text())
    return {key: float(raw[key]) for key in JOINT_KEYS}


JOINT_FIELDS = {
    "n": "n",
    "T": "n_times",
    "plans": "plans",
    "compact": "compact",
    "networks": "networks",
    "batch_size": "batch_size",
    "d_model": "d_model",
    "heads": "heads",
    "d_ff": "d_ff",
    "layers": "layers",
    "folds": "folds",
}


def joint_range() -> dict[str, tuple[int, int]]:
    """The bounds of each joint field over the calibration cells and the held-out cells that
    extend them (a joined cell does not: plan A6 rule 4)."""
    values: dict[str, list[int]] = {field: [] for field in JOINT_FIELDS}
    rows = [row for row in joint_cells() if not row.get("joined")]
    for row in rows + [row for row in held_cells() if row["extends"]]:
        counts = row["counts"]
        for field, key in JOINT_FIELDS.items():
            values[field].append(int(counts[key] if key in counts else counts["joint"][key]))
    return {field: (min(v), max(v)) for field, v in values.items()}


def joint_readings() -> dict[str, Any]:
    """The joint section's quoted readings, from ``joint/cells.jsonl`` and the installed guard.

    ``phase`` is each cell's margined joint prediction over its reading; ``whole`` the margined
    whole-call prediction over the whole call's reading; ``bare``, on the resident cells, the
    whole-call prediction before the margin without the joint learner's terms over the same
    reading.  The cells :func:`joint_ceiling` leaves out enter none of them.
    """
    from dataclasses import replace

    from cleverly.longitudinal import _memory_guard as guard

    ratios: dict[str, list[float]] = {"phase": [], "whole": [], "bare": []}
    for row in joint_cells():
        if not joint_ceiling(row):
            continue
        counts = joint_counts(row)
        ratios["phase"].append(guard.MARGIN * guard.joint_bytes(counts) / float(row["joint"]))
        whole = float(row["whole"])
        ratios["whole"].append(guard.predicted_bytes(counts) / whole)
        if row["kind"] != "traced":
            bare = guard.predicted_bytes(replace(counts, joint=None)) / guard.MARGIN
            ratios["bare"].append(bare / whole)
    return {key: (min(values), max(values)) for key, values in ratios.items()}


def joint_table() -> str:
    """The reference's table of the joint constants and the joint range."""
    labels = {
        "torch": "$c_{\\text{torch}}$, bytes",
        "torch_worker": "$c_{\\text{torch,worker}}$, bytes",
        "activation": "$c_{\\text{act}}$",
        "residual": "$c_{\\text{res}}$",
    }
    names = {
        "n": "units",
        "T": "nodes",
        "plans": "regimens",
        "compact": "stored values per row",
        "networks": "networks per fold",
        "batch_size": "batch size",
        "d_model": "model width",
        "heads": "attention heads",
        "d_ff": "feed-forward width",
        "layers": "layers",
        "folds": "outer folds",
    }
    rows = ["| constant | value |", "| --- | --- |"]
    rows += [f"| {labels[k]} | {_number(v)} |" for k, v in joint_constants().items()]
    rows += ["", "| range | value |", "| --- | --- |"]
    rows += [f"| {names[f]} | {_span(lo, hi)} |" for f, (lo, hi) in joint_range().items()]
    return "\n".join(rows)


def joint_phrases() -> tuple[str, ...]:
    """The sentences of the reference's joint section that quote :func:`joint_readings`."""
    r = joint_readings()
    return (
        f"the joint phase reads {_two(r['phase'][0])} to {_two(r['phase'][1])} times its peak",
        f"the whole call reads {_two(r['whole'][0])} to {_two(r['whole'][1])} times its peak",
        f"Without the joint terms the guard's estimate before the margin is {_two(r['bare'][0])} to {_two(r['bare'][1])} of the resident peak",
    )


def workers() -> tuple[int, int, dict[str, tuple[tuple[int, float, float, float], ...]]]:
    """``WORKER_BYTES``, ``HELPER_BYTES`` and the per-family ``(F, w, m, c)`` points, the
    table-free families' from the last line of ``tablefree/share.out``."""
    record = json.loads((HERE / "worker-share.json").read_text())
    points_of = dict(record["share"])
    points_of.update(json.loads((TABLEFREE_DIR / "share.out").read_text().splitlines()[-1]))
    share = {
        family: tuple((int(f), float(w), float(m), float(c)) for f, w, m, c in points)
        for family, points in sorted(points_of.items())
    }
    return int(record["worker_bytes"]), int(record["helper_bytes"]), share


def predicate() -> tuple[
    dict[str, dict[str, tuple[int, int]]],
    dict[str, tuple[tuple[tuple[str, ...], dict[str, int]], ...]],
]:
    """The fitted bounds and the checked-extension boxes of ``extbox.out``.

    Returns
    -------
    tuple of dict
        Per family, ``(low, high)`` of every field over the fitted cells; and per family, one
        ``(fields that leave the fitted bounds, the largest value of every field over the
        group's checked cells)`` pair per checked extension.  An excluded group has no box.
    """
    fitted: dict[str, dict[str, tuple[int, int]]] = {}
    boxes: dict[str, list[tuple[tuple[str, ...], dict[str, int]]]] = {}
    section = None
    lines = (HERE / "extbox.out").read_text().splitlines()
    lines += (TABLEFREE_DIR / "extbox.out").read_text().splitlines()
    for line in lines:
        if line.startswith("== fitted"):
            section = "fitted"
        elif line.startswith("== checked"):
            section = "checked"
        elif line.startswith("== floor check"):
            # The floor check's verdict (``none`` when no checked cell inside the range reads
            # below 1.32); ``extbox.py`` exits non-zero otherwise, so it adds no bound.
            section = "floor"
        elif not line.strip() or line.startswith("excluded") or section == "floor":
            continue
        elif section == "fitted":
            family, _, rest = line.partition(" ")
            bounds = ast.literal_eval(rest)
            fitted[family] = {field: (bounds[field][0], bounds[field][1]) for field in FIELDS}
        elif section == "checked":
            match = re.fullmatch(r"(\w+) (\(.*?\)) (\{.*\})", line)
            assert match is not None, line
            family = match.group(1)
            over = tuple(ast.literal_eval(match.group(2)))
            top = ast.literal_eval(match.group(3))
            boxes.setdefault(family, []).append(
                (over, {field: int(top[field]) for field in FIELDS})
            )
    # ``extbox.py`` read ``censored`` from each case's ``censor`` flag, which is off on the
    # time-to-event cells; their panels (``make_point_survival``) are censored, and the guard
    # reads ``censored`` from the panel, so every fitted cell of these families was censored.
    for family in POINT_SURVIVAL:
        low, high = fitted[family]["censored"]
        fitted[family]["censored"] = (low, max(high, 1))
    return fitted, {family: tuple(found) for family, found in boxes.items()}


def literal() -> str:
    """The Python source of the module's calibration literals."""
    _, _, share = workers()
    fitted, boxes = predicate()
    lines = [
        f"CONSTANTS: dict[str, dict[str, float]] = {constants()!r}",
        f"WORKER_SHARE: dict[str, tuple[tuple[int, float, float, float], ...]] = {share!r}",
        f"FITTED: dict[str, dict[str, tuple[int, int]]] = {fitted!r}",
        f"EXTENSIONS: dict[str, tuple[tuple[tuple[str, ...], dict[str, int]], ...]] = {boxes!r}",
        f"POOLED: dict[str, dict[str, float]] = {pooled_constants()!r}",
        f"POOLED_FAMILIES: tuple[str, ...] = {pooled_range()[0]!r}",
        f"POOLED_RANGE: dict[str, tuple[int, int]] = {pooled_range()[1]!r}",
        f"DRIFT: dict[str, float] = {drift_constants()!r}",
        f"DRIFT_RANGE: dict[str, tuple[int, int]] = {drift_range()!r}",
        f"DRIFT_FULL_NODES = {drift_long_range()[0]}",
        f"DRIFT_LONG_RANGE: dict[str, tuple[int, int]] = {drift_long_range()[1]!r}",
    ]
    return "\n".join(lines)


def _number(value: float) -> str:
    """Three significant figures, without an exponent."""
    if value >= 100:
        return f"{value:,.0f}"
    return f"{float(f'{value:.3g}'):g}"


#: The families whose worker share was measured at several fold counts, with a fixed term.
SHARE_FAMILIES = ("sdr", "ipsi")

#: The families whose worker-share rows the reference prints point by point: the X157-F7 refit's
#: and the table-free families' (X142 part I-b, ``tablefree/share.out``).
SHARE_ROW_FAMILIES = (*SHARE_FAMILIES, "ltmle_continuous_tablefree", "sdr_continuous_tablefree")


def share_rows() -> tuple[str, ...]:
    """The reference's worker-share rows of :data:`SHARE_ROW_FAMILIES`, ``c`` in MiB.

    The points are the last output lines of ``x157/fit/fit.out`` and ``tablefree/share.out``,
    which ``worker-share.json`` must carry (``tests/unit/test_longitudinal_memory_guard.py``
    checks both).
    """
    _, _, share = workers()
    return tuple(
        f"| `{family}` | "
        + ", ".join(f"({f}, {w:.3f}, {m:.3f}, {c / 2**20:.0f})" for f, w, m, c in share[family])
        + " |"
        for family in SHARE_ROW_FAMILIES
    )


def _fitshare() -> Any:
    """``x157/fit/fitshare.py``, loaded by path (``x157/`` is not a package)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "x157_fitshare", HERE / "x157" / "fit" / "fitshare.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("x157/fit/fitshare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def share_readings() -> dict[str, Any]:
    """The installed shares over the rows the X157-F7 refit covers, as prediction over footprint.

    The rows are ``fitshare.rows()`` on run 2 and run 3's current-code records: every parallel
    ``IPSI`` and ``SDR`` run, the archived rev 9 rows that ran before X137 and were not measured
    again, and the drift rows.  The prediction is ``fitshare.unmargined`` at the installed points
    with :data:`~cleverly.longitudinal._memory_guard.MARGIN`; the guard's tests check that the
    live ``predict()`` gives the same on every row.
    """
    fitshare = _fitshare()
    _, _, share = workers()
    records = [
        HERE / "x157" / "records" / "records.jsonl",
        HERE / "x157" / "records-run3" / "current.jsonl",
    ]
    rated = []
    for row in fitshare.rows(records):
        point = fitshare.share([list(p) for p in share[row["family"]]], row["folds"])
        ratio = fitshare.MARGIN * fitshare.unmargined(point, row) / row["G"]
        rated.append((round(ratio, 2), row))
    ratios = [ratio for ratio, _ in rated]
    low = min(ratios)
    audit = [ratio for ratio, row in rated if row["label"] == '"audit"']
    return {
        "rows": len(rated),
        "sources": {
            s: sum(row["source"] == s for _, row in rated) for s in ("run2", "J2d-rev9", "drift")
        },
        "range": (low, max(ratios)),
        "lowest": sorted(
            (row["family"], row["folds"], row["n"], row["source"]) for r, row in rated if r == low
        ),
        "audit": (min(audit), max(audit)),
        "highest": max(rated, key=lambda rated_row: rated_row[0])[1],
    }


def share_phrases() -> tuple[str, ...]:
    """The reference's phrases that quote :func:`share_readings`, with spaces collapsed."""
    r = share_readings()
    low, high = r["range"]
    sources = r["sources"]
    lowest = r["lowest"]
    floors = {(family, folds) for family, folds, _, _ in lowest}
    if floors != {(family, f) for family in SHARE_FAMILIES for f in (3, 5, 10, 20)}:
        raise AssertionError(f"the rows at the floor changed: {lowest}")
    archived = sum(source == "J2d-rev9" for *_, source in lowest)
    current = sorted({(family, n) for family, _, n, source in lowest if source == "run2"})
    if len(current) != 1:
        raise AssertionError(f"the current-code rows at the floor changed: {current}")
    ((family, n),) = current
    top = r["highest"]
    if (top["family"], top["folds"], top.get("check")) != ("ipsi", 10, True):
        raise AssertionError(f"the highest refit row changed: {top}")
    return (
        f"Over the {r['rows']} parallel `IPSI` and `SDR` rows the refit covers ({sources['run2']} on current code, {sources['J2d-rev9']} archived rev 9 rows and {sources['drift']} drift rows), the prediction reads {_two(low)} to {_two(high)} times the measured resident footprint",
        f"Every fitted fold count of both families (3, 5, 10 and 20) has a row at {_two(low)}, where the floor binds: {archived} archived rev 9 rows and {len(lowest) - archived} current-code `{family.upper()}` rows at {n:,} units",
        f"The highest, {_two(high)}, is the linearity check at {top['n']:,} units",
        f"the audit cell, `IPSI` at 10 folds and 100,000 units, reads {_two(r['audit'][0])} to {_two(r['audit'][1])}",
    )


def constants_table(families: tuple[str, ...] = MAIN_FAMILIES) -> str:
    """The reference's table of the draw constants: one row per count, one column per family.

    Parameters
    ----------
    families : tuple of str
        The columns: :data:`MAIN_FAMILIES` for the main table, :data:`ROUTE_FAMILIES` for the
        density routes' table.

    Returns
    -------
    str
        The Markdown table.
    """
    table = constants()
    used = [term for term in TERM_COUNTS if any(term in table[family] for family in families)]
    header = "| count | " + " | ".join(f"`{family}`" for family in families) + " |"
    rule = "| --- | " + " | ".join("---:" for _ in families) + " |"
    rows = [header, rule]
    for term in used:
        cells = []
        for family in families:
            value = table[family].get(term)
            if value is None:
                cells.append("")
            elif term == "c0":
                cells.append(_number(value / 2**20))
            else:
                cells.append(_number(value))
        rows.append(f"| {TERM_COUNTS[term]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


#: How the reference's range tables name each field.
FIELD_NAMES = {
    "n": "units",
    "T": "nodes",
    "plans": "regimens",
    "causes": "causes",
    "folds": "folds",
    "width": "design columns",
    "bins": "density bins",
    "paths": "treatment paths",
    "horizons": "horizons",
    "repeats": "repeats",
    "bootstrap": "bootstrap replicates",
    "levels": "treatment levels",
    "censored": "censored",
    "msm": "working model",
}

#: The fields the fitted-range table shows; the others are named in the text.
RANGE_COLUMNS = ("n", "T", "plans", "causes", "folds", "width", "bins", "paths", "horizons")


def _span(low: int, high: int) -> str:
    def shown(value: int) -> str:
        return f"{value:,}"

    return shown(low) if low == high else f"{shown(low)} to {shown(high)}"


def ranges_table() -> str:
    """The reference's table of each family's fitted bounds."""
    fitted, _ = predicate()
    header = "| family | " + " | ".join(FIELD_NAMES[field] for field in RANGE_COLUMNS) + " |"
    rows = [header, "| --- | " + " | ".join("---" for _ in RANGE_COLUMNS) + " |"]
    for family in FAMILIES:
        bounds = fitted[family]
        cells = [_span(*bounds[field]) for field in RANGE_COLUMNS]
        rows.append(f"| `{family}` | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def extensions_table() -> str:
    """The reference's table of the checked extensions: what each reaches, and with what."""
    fitted, boxes = predicate()
    rows = ["| family | reaches | only with |", "| --- | --- | --- |"]
    for family in FAMILIES:
        for over, top in boxes.get(family, ()):
            reaches = ", ".join(
                "censoring" if field == "censored" else f"{FIELD_NAMES[field]} {top[field]:,}"
                for field in over
            )
            within = [
                "no working model"
                if field == "msm"
                else f"{FIELD_NAMES[field]} at most {top[field]:,}"
                for field in FIELDS
                if field not in over and top[field] < fitted[family][field][1]
            ]
            rows.append(f"| `{family}` | {reaches} | {', '.join(within)} |")
    return "\n".join(rows)


# The accuracy section's readings.  Each one is computed from a calibration output copied byte for
# byte into ``rev9/`` or ``part_d/`` (see the module docstring), and :func:`accuracy_phrases`
# returns the reference's sentences that quote it.

#: The record kind of ``part_d/fit.out``'s checked cells that ran with the default learner
#: library, which the prediction does not count.
GAP = "gap"

#: The binned continuous families, whose data-adaptive treatment learner takes the allowance.
BINNED = ("ltmle_continuous", "sdr_continuous")

#: The four continuous families the part D refit changed.
REFITTED = (
    "ltmle_continuous",
    "sdr_continuous",
    "ltmle_continuous_index",
    "sdr_continuous_index",
)

_CELL = re.compile(
    r"^(?P<kind>\w+)\s+(?P<family>\w+)\s+(?P<n>\d+)\s+(?P<ratio>[\d.]+)\s+(?P<case>est=.*)$"
)
_FAMILY_ROW = re.compile(
    r"^(?P<family>\w+)\s+(?P<n>\d+)\s+(?P<cells>\d+)\s+(?P<low>[\d.]+)\s+[\d.]+\s+(?P<high>[\d.]+)$"
)


def _fit_summary(path: Path) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    """The per-family rows of fitted cells and the checked cells of a ``fit.py`` output."""
    families: list[dict[str, str]] = []
    cells: list[dict[str, object]] = []
    for line in path.read_text().splitlines():
        if match := _FAMILY_ROW.match(line):
            families.append(match.groupdict())
        elif match := _CELL.match(line):
            case = dict(item.split("=", 1) for item in match["case"].split())
            cells.append({**match.groupdict(), **case, "ratio": float(match["ratio"])})
    return families, cells


def _excluded_extension(cell: dict[str, object]) -> bool:
    """Path fits at eight regimens, which the extension table leaves out."""
    return cell["family"] == "hazard_paths" and cell["R"] == "8"


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _two(value: float) -> str:
    return f"{value:.2f}"


#: The default-library records of the allowance (X106 part D follow-up), copied byte for byte:
#: ``gap.jsonl`` (the eight traced cells of 11-25), ``gap-heldout.jsonl`` (six traced cells of
#: 11-27), ``gap-rss.jsonl`` (fifteen resident cells of 11-27) and ``allowance.jsonl`` (the 63
#: rows of the 11-28 base, check, second-pass and sealed final sets, plans
#: ``rows/X106/D/evidence/2026-11-28-allowance/out/``), and ``allowance-h.jsonl`` (X142 part H's
#: 24 width cells, plans ``rows/X142/remaining/H/fold/allow.py`` over ``run/out/``; one resident
#: cell's forked child is read at the parent's rise, its measured rise kept as
#: ``rise_measured``).  None records ``adaptive_density``.
ALLOWANCE_FILES = (
    "gap.jsonl",
    "gap-heldout.jsonl",
    "gap-rss.jsonl",
    "allowance.jsonl",
    "allowance-h.jsonl",
)


def _base_shape(counts: Any) -> bool:
    """The shape of the base set: two nodes, three folds, one worker, no repeat or replicate."""
    return (
        (counts.n_times, counts.folds, counts.jobs, counts.repeats, counts.bootstrap)
        == (
            2,
            3,
            1,
            1,
            0,
        )
        and counts.width == 5
        and counts.plans == 2
    )


def allowance_cells() -> list[dict[str, Any]]:
    """Every default-library cell of the allowance, the largest sample of each.

    Each cell is ``{"set", "kind", "counts", "value", "source"}``: ``set`` is ``base``, ``check``
    or ``final``, ``kind`` ``traced`` (``value`` the tracemalloc peak) or ``rss`` (the resident
    rise), and ``counts`` the guard's :class:`FitCounts` with ``adaptive_density`` set.  Repeated
    samples of one cell (same counts and kind) keep the largest value; the 11-28 rows name their
    set, and the earlier rows count as base when they have its shape, else as check.
    """
    return _learner_cells(HERE / "part_d", ALLOWANCE_FILES, "adaptive_density")


#: The ``GLM`` density records, traced and resident, measured with ``treatment_learner=GLM()`` on
#: the binned density route of the X106 D law: X166-F8's cells (``glm/allowance.jsonl``), X142 part
#: H's 32 width cells (``allowance-h.jsonl``) and X137's two sealed cells
#: (``allowance-x137.jsonl``).  X137 ran every cell again after ``GLM`` began to fit by row blocks
#: (plans ``rows/X137/memory/``); each row holds its ``commit``.
GLM_ALLOWANCE_FILES = ("allowance.jsonl", "allowance-h.jsonl", "allowance-x137.jsonl")

#: The ``GLM`` record files whose sealed final cells were read once against the constants they
#: were sealed for (X166-F8's four and X142 part H's two), and so enter X137's refit as check
#: cells.  X137's two sealed cells are the final set now.
GLM_SPENT_FILES = ("allowance.jsonl", "allowance-h.jsonl")


def glm_allowance_cells() -> list[dict[str, Any]]:
    """Every ``GLM`` density cell, in the form of :func:`allowance_cells`.

    ``counts`` carries ``glm_density``.  Every row names its set.
    """
    return _learner_cells(HERE / "glm", GLM_ALLOWANCE_FILES, "glm_density", GLM_SPENT_FILES)


def _learner_cells(
    directory: Path, files: tuple[str, ...], flag: str, spent: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    """The cells of one learner allowance's records, with ``flag`` set on their counts.

    A ``final`` row of a file in ``spent`` counts as ``check``: it was read once against the
    constants it was sealed for, and a later refit fits it."""
    from dataclasses import astuple, replace

    from cleverly.longitudinal._memory_guard import FitCounts

    cells: dict[tuple[Any, ...], dict[str, Any]] = {}
    for name in files:
        for row in _jsonl(directory / name):
            raw = cast(dict[str, Any], row["counts"])
            fields = dict(raw, horizons=tuple(raw["horizons"]))
            if "pooled" in fields:
                fields["pooled"] = tuple(tuple(pair) for pair in fields["pooled"])
            counts = replace(FitCounts(**fields), **{flag: True})
            kind = str(row.get("mode") or ("rss" if "rise" in row else "traced"))
            value = float(cast(int, row["rise"] if kind == "rss" else row["peak"]))
            label = str(row.get("set") or "")
            if label == "pass2":
                label = "base" if str(row["id"]).startswith("b") else "check"
            if not label:
                label = "base" if _base_shape(counts) else "check"
            if label == "final" and name in spent:
                label = "check"
            key = (kind, astuple(counts))
            if key not in cells or value > cells[key]["value"]:
                source = str(row.get("id") or name)
                cells[key] = {
                    "set": label,
                    "kind": kind,
                    "counts": counts,
                    "value": value,
                    "source": source,
                }
    return list(cells.values())


def allowance_processes(counts: Any) -> int:
    """The processes that fit at once: the parent and each worker that fits folds or replicates."""
    jobs, workers = max(1, counts.jobs), 0
    if jobs > 1 and counts.folds > 1:
        workers = min(jobs, counts.folds)
    if jobs > 1 and counts.bootstrap:
        workers = max(workers, min(jobs, counts.bootstrap))
    return 1 + workers


def allowance_fit() -> dict[str, tuple[float, float]]:
    """The linear program of the allowance, per estimator, on the base and check cells.

    Minimizes the summed margined prediction over each cell's value, subject to at least
    :data:`MARGIN` times every traced peak and :data:`LEARNER_RESIDENT_FLOOR` times every resident
    rise, over the fixed part and the slope of :func:`learner_bytes`.  The sealed final cells do
    not enter.  Returns ``{estimator: (fixed, slope)}``.
    """
    return _learner_fit(allowance_cells(), "adaptive_density")


def glm_allowance_fit() -> dict[str, tuple[float, float]]:
    """:func:`allowance_fit` for the ``GLM`` density cells (:func:`glm_allowance_cells`)."""
    return _learner_fit(glm_allowance_cells(), "glm_density")


def _learner_fit(cells: list[dict[str, Any]], flag: str) -> dict[str, tuple[float, float]]:
    """The linear program of one learner allowance, per estimator, on its base and check cells."""
    from dataclasses import replace

    import numpy as np
    from scipy.optimize import linprog

    from cleverly.longitudinal import _memory_guard as guard

    fitted: dict[str, tuple[float, float]] = {}
    cells = [c for c in cells if c["set"] != "final"]
    for estimator in ("LTMLE", "SDR"):
        rows, bounds, objective = [], [], np.zeros(2)
        for cell in cells:
            counts = cell["counts"]
            if counts.estimator != estimator:
                continue
            bare = guard.predicted_bytes(replace(counts, **{flag: False}))
            floor = guard.MARGIN if cell["kind"] == "traced" else guard.LEARNER_RESIDENT_FLOOR
            scale = guard.MARGIN * allowance_processes(counts)
            design = guard.training_rows(counts) * counts.bins * (counts.bins + counts.width + 1)
            size = guard.glm_block_bytes(counts) if counts.glm_density else design
            x = np.array([scale, scale * size])
            rows.append(-x)
            bounds.append(bare - floor * cell["value"])
            objective += x / cell["value"]
        result = linprog(objective, A_ub=rows, b_ub=bounds, bounds=[(0, None)] * 2)
        fitted[estimator] = (float(result.x[0]), float(result.x[1]))
    return fitted


def allowance_reading(cell: dict[str, Any]) -> float:
    """A cell's margined prediction, with the shipped constants, over its traced peak or rise."""
    from cleverly.longitudinal._memory_guard import predicted_bytes

    return predicted_bytes(cell["counts"]) / cell["value"]


def _allowance_readings() -> dict[str, tuple[int, float, float]]:
    """The allowance's readings by set and kind (count, lowest, highest), and without it."""
    from dataclasses import replace

    from cleverly.longitudinal._memory_guard import predicted_bytes

    out: dict[str, tuple[int, float, float]] = {}
    cells = allowance_cells()
    for label, sets in (("fitted", ("base", "check")), ("final", ("final",))):
        for kind in ("traced", "rss"):
            ratios = [allowance_reading(c) for c in cells if c["set"] in sets and c["kind"] == kind]
            out[f"{label}_{kind}"] = (len(ratios), min(ratios), max(ratios))
    bare = [
        predicted_bytes(replace(c["counts"], adaptive_density=False)) / c["value"]
        for c in cells
        if c["kind"] == "rss" and c["counts"].jobs == 1
    ]
    out["bare_rss"] = (len(bare), min(bare), max(bare))
    return out


def accuracy_readings() -> dict[str, object]:
    """The ranges the accuracy and range sections quote, read from the copied outputs.

    The checked cells in the calibrated range are every kind but :data:`GAP`, less the path fits
    at eight regimens.  That holds for the copied rows only, so ``in_range_cells`` is returned for
    the test to pin.
    """
    families, cells = _fit_summary(HERE / "part_d" / "fit.out")
    families = [row for row in families if row["family"] not in RETRACED]
    cells = [c for c in cells if c["family"] not in RETRACED]
    fitted = [float(row[key]) for row in families for key in ("low", "high")]
    # The four continuous families read against their part H refit (``part_h/fit.out``).
    part_h = part_h_readings()
    fitted += list(part_h["fitted"])
    cells += part_h["checked_cells"]
    in_range = [c for c in cells if c["kind"] != GAP and not _excluded_extension(c)]
    low = min(in_range, key=lambda c: c["ratio"])
    high = max(in_range, key=lambda c: c["ratio"])
    # The binned families' gap cells take the learner allowance, read from ``part_d/gap.jsonl``.
    gap = [c["ratio"] for c in cells if c["kind"] == GAP and c["family"] not in BINNED]
    allowance = _allowance_readings()
    probes = [c["ratio"] for c in cells if c["kind"] == "rev10"]
    paths = {c["ratio"] for c in cells if _excluded_extension(c)}

    rss = [
        float(m[1])
        for m in re.finditer(r"rss/traced ([\d.]+)", (HERE / "rev9" / "packet10.out").read_text())
    ]

    band = re.findall(
        r"^(\w+)\s+n\s+(\d+) T (\d+) R (\d+) sim ([01])\s+peak\s+([\d.]+) MiB\s+band\s+[\d.]+\s+ratio\s+([\d.]+)$",
        (HERE / "rev9" / "band_check.out").read_text(),
        flags=re.M,
    )
    band_on = [float(row[6]) for row in band if row[4] == "1"]
    band_off = [float(row[6]) for row in band if row[4] == "0"]
    over = sorted(
        (
            (row[0], int(row[1]), int(row[2]), float(row[5]), float(row[6]))
            for row in band
            if row[4] == "1" and float(row[6]) > 3.5
        ),
        key=lambda row: -row[4],
    )

    outside = re.search(
        r"band on: ([\d.]+)", (HERE / "rev9" / "band_check-outside.out").read_text()
    )
    part_d_band = (HERE / "part_d" / "band_check.out").read_text()
    part_d_off = re.search(r"band off: lowest ([\d.]+)", part_d_band)
    part_d_on = re.search(r"band on:\s+lowest [\d.]+ highest ([\d.]+)", part_d_band)

    parallel = [
        float(m[1])
        for m in re.finditer(
            r" j\d+\s+([\d.]+)$", (HERE / "rev9" / "coldterm.out").read_text(), flags=re.M
        )
    ]

    ceiling_families, _ = _fit_summary(HERE / "part_d" / "fit-no-ceiling.out")
    no_ceiling = {
        row["family"]: float(row["high"])
        for row in ceiling_families
        if row["family"].endswith("_index") and row["n"] == "20000"
    }

    summed = [
        (row["family"], int(row["n"]), float(row["high"]))
        for row in _fit_summary(HERE / "rev9" / "fit11c-sum.out")[0]
        if float(row["high"]) > 3.5
    ]

    liblinear = {
        (row["family"], row["B"], row["solver"]): float(row["ratio"])
        for row in _jsonl(HERE / "part_d" / "liblinear-readings.jsonl")
    }

    witness = [
        float(row["margined_ratio"])
        for row in _jsonl(HERE / "rev9" / "witness11.jsonl")
        if "continuous" not in str(row["family"])
    ]

    def traced(name: str, **where: object) -> list[float]:
        return [
            float(row["peak"]) / 2**20
            for row in _jsonl(HERE / "rev9" / name)
            if all(row.get(key) == value for key, value in where.items())
        ]

    route = {"n": 2000, "T": 2, "R": 4, "folds": 1}
    return {
        "fitted": (min(fitted), max(fitted)),
        "in_range_cells": in_range,
        "checked": (low, high),
        "paths": paths,
        "rss": max(rss),
        "band_cells": len(band),
        "band_on": (min(band_on), max(band_on)),
        "band_off": min(band_off),
        "band_over": over,
        "outside": float(outside[1]) if outside else None,
        "parallel": (len(parallel), min(parallel), max(parallel)),
        "gap": (len(gap), min(gap), max(gap)),
        "allowance": allowance,
        "part_d_band": (
            float(part_d_off[1]) if part_d_off else None,
            float(part_d_on[1]) if part_d_on else None,
        ),
        "no_ceiling": no_ceiling,
        "summed": summed,
        "liblinear": liblinear,
        "witness": (min(witness), max(witness)),
        "probes": (min(probes), max(probes)),
        "binned_route": traced("bins.jsonl", B=320, **route),
        "index_route": traced("dens.jsonl", B=320, density="index", **route),
        "classifier_route": traced("dens.jsonl", density="classifier", **route),
    }


def accuracy_phrases() -> tuple[str, ...]:
    """The reference's phrases that quote :func:`accuracy_readings`, with spaces collapsed."""
    r = accuracy_readings()
    low, high = r["checked"]
    (paths,) = r["paths"]
    count, parallel_low, parallel_high = r["parallel"]
    gaps, gap_low, gap_high = r["gap"]
    a = r["allowance"]
    words = {6: "six", 8: "eight"}
    over = r["band_over"]
    if len(over) != 3 or {row[0] for row in over} != {"hazard_separable"}:
        raise AssertionError(f"the band cells above 3.5 changed: {over}")
    lib = r["liblinear"]
    ((summed_family, summed_n, summed_high),) = r["summed"]
    return (
        f"Over every fitted cell the margined draw reads {_two(r['fitted'][0])} to {_two(r['fitted'][1])} times the traced peak",
        f"over every checked cell in the calibrated range {_two(low['ratio'])} (a censored `SDR` fit at {int(low['n']):,} units) to {_two(high['ratio'])} (a learned regimen,",
        f"Path fits at eight regimens read {_two(paths)} and are excluded.",
        f"The checked cells read at least {_two(low['ratio'])} times their traced peak.",
        f"any calibration run measured, {_two(r['rss'])} (`rev9/packet10.out`)",
        f"Over {r['band_cells']} cells run with the band on and off",
        f"the band-on cells read {_two(r['band_on'][0])} to {_two(r['band_on'][1])} and the band-off cells {_two(r['band_off'])} and up",
        f"{over[0][4]:.2f} and {over[1][4]:.2f} at {over[0][1]:,} units (outside that family's range) and {over[2][4]:.2f} at {over[2][1]:,}",
        f"traced about {round(max(r['binned_route']), -2):,.0f} MiB (`rev9/bins.jsonl`), {max(r['index_route']):.0f} MiB and {min(r['classifier_route']):.1f} to {max(r['classifier_route']):.1f} MiB (`rev9/dens.jsonl`)",
        f"band-on cells read down to {_two(r['outside'])} (`rev9/band_check-outside.out`)",
        f"Over the {count} parallel runs",
        f"the J2d rev 9 prediction read {_two(parallel_low)} to {_two(parallel_high)} times the measured resident footprint",
        f"the other families' {words.get(gaps, str(gaps))} small `gap` cells read {_two(gap_low)} to {_two(gap_high)} times the traced peak",
        f"Over the {a['fitted_traced'][0]} traced and {a['fitted_rss'][0]} resident default-library cells the constants were fitted to",
        f"the prediction reads {_two(a['fitted_traced'][1])} to {_two(a['fitted_traced'][2])} times the traced peak and {_two(a['fitted_rss'][1])} to {_two(a['fitted_rss'][2])} times the resident rise",
        f"at one worker, without the allowance, the resident readings are {_two(a['bare_rss'][1])} to {_two(a['bare_rss'][2])}",
        f"the {a['final_traced'][0]} traced and {a['final_rss'][0]} resident cells of the sealed final set read {_two(a['final_traced'][1])} to {_two(a['final_traced'][2])} and {_two(a['final_rss'][1])} to {_two(a['final_rss'][2])}",
        f"Without it the index families read up to {_two(r['no_ceiling']['ltmle_continuous_index'])} and {_two(r['no_ceiling']['sdr_continuous_index'])} at 20,000 units",
        f"Their band cells read {_two(r['part_d_band'][0])} to {_two(r['part_d_band'][1])} against the part D constants",
        f"read {summed_high:.2f} on a fitted `{summed_family}` cell at {summed_n:,} units",
        f"`LTMLE` read {lib[('ltmle_continuous', 60, 'liblinear')]:.2f}, {lib[('ltmle_continuous', 200, 'liblinear')]:.2f} and {lib[('ltmle_continuous', 320, 'liblinear')]:.2f} times the traced peak at 60, 200 and 320 bins with liblinear ({lib[('ltmle_continuous', 60, 'lbfgs')]:.2f}, {lib[('ltmle_continuous', 200, 'lbfgs')]:.2f} and {lib[('ltmle_continuous', 320, 'lbfgs')]:.2f} with the default solver), and `SDR` read {lib[('sdr_continuous', 60, 'liblinear')]:.2f}, {lib[('sdr_continuous', 200, 'liblinear')]:.2f} and {lib[('sdr_continuous', 320, 'liblinear')]:.2f}",
        f"the `rev10` rows of `part_d/fit.out`, which read {_two(r['probes'][0])} to {_two(r['probes'][1])}",
        f"fast-suite fixtures at 2,000 units read {_two(r['witness'][0])} to {_two(r['witness'][1])} (`rev9/witness11.jsonl`)",
    )


def main() -> None:
    """Print the literals and the table."""
    print(literal())
    print()
    print(constants_table())
    print()
    print(constants_table(ROUTE_FAMILIES))
    print()
    print(ranges_table())
    print()
    print(extensions_table())
    print()
    print(pooled_table())
    print()
    print(drift_table())
    print()
    print(joint_table())


if __name__ == "__main__":
    main()


__all__ = [
    "accuracy_phrases",
    "accuracy_readings",
    "allowance_cells",
    "allowance_fit",
    "allowance_processes",
    "allowance_reading",
    "constants",
    "constants_table",
    "extensions_table",
    "glm_allowance_cells",
    "glm_allowance_fit",
    "joint_ceiling",
    "joint_cells",
    "joint_constants",
    "joint_counts",
    "joint_fit",
    "joint_phrases",
    "joint_range",
    "joint_readings",
    "joint_table",
    "literal",
    "predicate",
    "ranges_table",
    "separable_constants",
    "separable_phrases",
    "separable_readings",
    "share_phrases",
    "share_readings",
    "share_rows",
    "workers",
]
