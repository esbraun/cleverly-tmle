r"""The pilot of ``deep-ltmle-stack`` (X94 part D, study S-d), and its timing smoke.

The pilot fits every arm of :data:`~tests.studies.deep_ltmle_stack.ARMS` on fresh draws at
n = 2,000 from the stream ``stream_seed(STUDY, "pilot", "sample", r)``, under S-d's own slug, so
no draw is S-c's or the exploration screen's.  It writes one row per draw, arm and target:
estimate, SE, interval, coverage, seconds, the fit's warnings by kind, ``q_error`` (the arm's own
stitched initial against ``law_q``), on a stacked arm the mean network ``weight``, and on a
network arm's configuration the heads' ``g_error`` and ``c_error``.

**Where it writes** (:data:`PILOT_HOME`), as S-c's pilot: ``pilot/n2000/part-r<first>.csv.gz``,
one part per :data:`CHUNK` draws, each refused on read unless it holds exactly its own draws, and
``provenance.json`` beside them recording every invocation.  A pilot at n = 2,000 runs under the
declared run's thread guard.

**Readings** (:func:`declare`), as S-c's pilot with S-d's arms:

* **Mutation gates.**  Each control (XS1, XS2, XS3) against JS, by target: the paired shift's
  99% lower bound and its power at ``R``; a target is shift-gated at power 0.99 in the pilot's
  sign.  XS2's expected direction is toward JI: the report gives, per target, whether the sign
  of ``XS2 - JS`` matches that of ``JI - JS``.  XS3 is gated only where its shift is powered;
  otherwise its target stays the unit test of the selection target
  (``tests/unit/test_joint_stack.py``).
* **Sizing.**  The twelve gated calibration rows (JS and KS at six targets) by S-c's rule:
  arm-pooled when the first 400 draws screen in, otherwise at target with the plug-in screen,
  extension to 1,600 draws, and ``diagnose`` where a row's 99% SE-ratio interval excludes 1.
  The declaration then states JS's measured SE ratio and bias and chooses, on that evidence,
  between the two-sided band and the guide's conservative reading (plan-d section 5, M12).

``python -m tests.studies.deep_ltmle_stack_pilot --draws 400 --jobs N`` runs the pilot;
``--start 400 --draws 1200`` extends it; ``--time K`` times ``K`` draws.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cleverly.utils.parallel import map_parallel
from tests.studies import deep_ltmle_crossfit as base
from tests.studies import deep_ltmle_crossfit_pilot as base_pilot
from tests.studies import deep_ltmle_stack as study
from tests.studies import mtp_study_tools as tools
from tests.studies.evidence.registry import ROOT
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
SHIFT_C = base_pilot.SHIFT_C
SHIFT_POWER = base_pilot.SHIFT_POWER
COVERAGE_SELECTION = base_pilot.COVERAGE_SELECTION
Z = base_pilot.Z
CHUNK = 40
PILOT_HOME = STUDY.artifacts / "pilot"
PROVENANCE = base_pilot.PROVENANCE
ROWS_PER_DRAW = len(study.ARMS) * len(study.TARGETS)
NUISANCE_COLUMNS = ("q_error", "weight", "g_error", "c_error")

# The generic pieces of S-c's pilot, used unchanged.
upper_coverage = base_pilot.upper_coverage
shift_power = base_pilot.shift_power
coverage_pass = base_pilot.coverage_pass
provenance = base_pilot.provenance
_record = base_pilot._record
_jsonable = base_pilot._jsonable


def pilot_seed(replicate: int) -> int:
    return stream_seed(STUDY, "pilot", "sample", replicate)


def pilot_fit_seed(replicate: int) -> int:
    return stream_seed(STUDY, "pilot", "fit", replicate) % (2**31 - 1)


def law_seed(replicate: int) -> int:
    return stream_seed(STUDY, "pilot", "law", replicate) % (2**31 - 1)


def timed_fits(
    frame: pd.DataFrame, seed: int
) -> tuple[dict[str, Any], dict[str, float], dict[str, dict[str, int]], dict[str, Any]]:
    """Every arm of one draw, each arm's wall seconds (the first arm of a configuration
    includes its networks), each arm's warnings, and the draw's network cache.

    A failed fit holds its error's text in place of a result and costs that arm's rows only.
    """
    fits: dict[str, Any] = {}
    seconds: dict[str, float] = {}
    counts: dict[str, dict[str, int]] = {}
    with base.shared_networks() as cache:
        for label in study.ARMS:
            started = time.perf_counter()
            held: dict[str, int] = dict.fromkeys(study.WARNING_COLUMNS, 0)
            try:
                fits[label] = study.fit_arm(label, frame, seed, counts=held)
            except Exception as error:  # a failed fit is a row, not a stop
                fits[label] = f"{type(error).__name__}: {error}"
            seconds[label] = time.perf_counter() - started
            counts[label] = held
    if len(cache) > len(study.NETWORK_ARMS):
        raise RuntimeError(f"one draw trained {len(cache)} network sets, not two")
    return fits, seconds, counts, dict(cache)


def draw_rows(replicate: int, n: int = study.PRIMARY_N) -> list[dict]:
    """One pilot draw's rows: each arm at each target."""
    frame = base.sample(n, pilot_seed(replicate))
    fits, seconds, counts, cache = timed_fits(frame, pilot_fit_seed(replicate))
    law, noise = study.law_reference(frame, law_seed(replicate))
    heads = study.network_errors(frame, cache)
    rows = []
    for arm, result in fits.items():
        failed = isinstance(result, str)
        q_error = {} if failed else study.initial_errors(result, law, noise)
        weight = {} if failed else study.stack_weights(result)
        configuration = study.ARMS[arm].network
        for target, estimand in study.TARGETS.items():
            truth = study.TRUTH[estimand]
            if failed:
                psi = se = low = high = np.nan
            else:
                estimate = result[estimand]
                psi, se = float(estimate.psi), float(estimate.std_error)
                low, high = (float(value) for value in estimate.ci)
            reads_heads = study.NETWORK_ARMS[configuration] == arm and configuration in heads
            rows.append(
                {
                    "replicate": replicate,
                    "n": n,
                    "arm": arm,
                    "target": target,
                    "truth": truth,
                    "estimate": psi,
                    "std_error": se,
                    "ci_lower": low,
                    "ci_upper": high,
                    "covered": np.nan if failed else int(low <= truth <= high),
                    "error": result if failed else "",
                    "seconds": seconds[arm],
                    **counts[arm],
                    "q_error": q_error.get(target, np.nan),
                    "weight": weight.get(target, np.nan),
                    "g_error": heads[configuration]["g_error"] if reads_heads else np.nan,
                    "c_error": heads[configuration]["c_error"] if reads_heads else np.nan,
                }
            )
    return rows


# ------------------------------------------------------------------------------------ parts


def part_path(root: Path, n: int, first: int) -> Path:
    return Path(root) / f"n{n}" / f"part-r{first:06d}.csv.gz"


def _read_part(path: Path, n: int, first: int) -> pd.DataFrame:
    """A part, refused unless it holds exactly its own draws, each in full, at ``n``."""
    part = pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=[""])
    wanted = set(range(first, first + CHUNK))
    held = part.groupby("replicate").size()
    if set(held.index) != wanted or (held != ROWS_PER_DRAW).any() or set(part["n"]) != {n}:
        raise RuntimeError(
            f"{path} does not hold exactly draws {first} to {first + CHUNK - 1} at n = {n}, "
            f"{ROWS_PER_DRAW} rows each"
        )
    return part


def _check_span(start: int, draws: int) -> None:
    if start % CHUNK or draws % CHUNK or draws <= 0 or start < 0:
        raise SystemExit(
            f"refused: --start {start} and --draws {draws} must be multiples of {CHUNK} "
            "(the part size), with at least one part"
        )


def run_parts(
    draws: int,
    *,
    start: int = 0,
    root: Path | None = PILOT_HOME,
    n_jobs: int = 1,
    n: int = study.PRIMARY_N,
) -> pd.DataFrame:
    """The rows of draws ``start .. start + draws - 1``, resumable from ``root``.

    A part on disk is read and checked; a missing one is fitted and written through a temporary
    file and an atomic rename.  ``root=None`` keeps nothing.
    """
    _check_span(start, draws)
    frames = []
    for first in range(start, start + draws, CHUNK):
        path = None if root is None else part_path(root, n, first)
        if path is not None and path.exists():
            frames.append(_read_part(path, n, first))
            continue
        outcomes = map_parallel(
            functools.partial(draw_rows, n=n), list(range(first, first + CHUNK)), n_jobs=n_jobs
        )
        part = pd.DataFrame([row for rows in outcomes for row in rows])
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.tmp")
            part.to_csv(temporary, index=False, compression="gzip", float_format="%.17g")
            os.replace(temporary, path)
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def load_rows(root: Path = PILOT_HOME, n: int = study.PRIMARY_N) -> pd.DataFrame:
    directory = Path(root) / f"n{n}"
    paths = sorted(directory.glob("part-r*.csv.gz"))
    if not paths:
        raise FileNotFoundError(f"no pilot parts at n = {n} under {root}")
    return pd.concat(
        [_read_part(path, n, int(path.name[6:12])) for path in paths], ignore_index=True
    )


def check_rows(rows: pd.DataFrame) -> int:
    """The draws the rows hold, refused unless they are ``0 .. P - 1`` at one ``n``, each once
    and in full."""
    if len(set(rows["n"])) != 1:
        raise RuntimeError(f"the pilot rows mix sample sizes {sorted(set(rows['n']))}")
    if rows.duplicated(["replicate", "arm", "target"]).any():
        raise RuntimeError("the pilot rows hold a replicate more than once")
    held = rows.groupby("replicate").size()
    draws = int(held.index.max()) + 1
    if set(held.index) != set(range(draws)) or (held != ROWS_PER_DRAW).any():
        raise RuntimeError(f"the pilot rows do not hold replicates 0 to {draws - 1} in full")
    return draws


def _guard(root: Path | None, n: int) -> None:
    from tests.canonical.declared_run import thread_refusals

    if n == study.PRIMARY_N:
        refused = thread_refusals()
        if refused:
            raise SystemExit("refused:\n  " + "\n  ".join(refused))
    elif root is not None and Path(root).resolve().is_relative_to(ROOT.resolve()):
        raise SystemExit(f"refused: a smoke at n = {n} writes its --parts outside the repository")


# --------------------------------------------------------------------------------- readings


def select_gates(rows: pd.DataFrame, replicates: int) -> pd.DataFrame:
    """Each control and target: the paired shift against JS, its power at ``replicates``, the
    coverage bound, whether shift and coverage are gated, and (XS2) whether the shift points
    toward JI."""
    wide = rows.pivot_table(index=["replicate", "target"], columns="arm", values="estimate")
    out = []
    for arm, host in study.CONTROL_BASE.items():
        for target in study.TARGETS:
            paired = (wide[arm] - wide[host]).xs(target, level="target").dropna()
            draws = int(paired.size)
            mean = float(paired.mean())
            sd = float(paired.std(ddof=1))
            bound = max(abs(mean) - Z * sd / np.sqrt(draws), 0.0)
            toward = (wide["JI"] - wide[host]).xs(target, level="target").dropna()
            arm_rows = rows[(rows["arm"] == arm) & (rows["target"] == target)]
            arm_rows = arm_rows[arm_rows["estimate"].notna()]
            covered = int(arm_rows["covered"].sum())
            coverage = covered / max(len(arm_rows), 1)
            upper = upper_coverage(covered, len(arm_rows))
            power = shift_power(bound, sd, replicates)
            powered = bool(power >= SHIFT_POWER)
            out.append(
                {
                    "arm": arm,
                    "base": host,
                    "target": target,
                    "draws": draws,
                    "shift_mean": mean,
                    "shift_sd": sd,
                    "shift_bound": bound,
                    "shift_power": power,
                    "shift_sign": int(np.sign(mean)),
                    "shift_gated": powered,
                    "toward_ji": bool(np.sign(mean) == np.sign(float(toward.mean()))),
                    "coverage": coverage,
                    "coverage_upper": upper,
                    "coverage_pass": coverage_pass(coverage, replicates),
                    "gated": bool(powered and upper < COVERAGE_SELECTION),
                }
            )
    return pd.DataFrame(out)


def se_ratios(rows: pd.DataFrame) -> pd.DataFrame:
    """Each arm and target's SE ratio, coverage, bias (also in SD units), nuisance readings,
    warnings and failed fits, over the fits that returned."""
    failures = rows["estimate"].isna().groupby([rows["arm"], rows["target"]]).sum()
    grouped = rows[rows["estimate"].notna()].groupby(["arm", "target"])
    extra = [name for name in (*study.WARNING_COLUMNS, *NUISANCE_COLUMNS) if name in rows]
    sd = grouped["estimate"].std(ddof=1)
    bias = grouped["estimate"].mean() - grouped["truth"].first()
    return pd.DataFrame(
        {
            "se_ratio": grouped["std_error"].mean() / sd,
            "coverage": grouped["covered"].mean(),
            "bias": bias,
            "standardized_bias": bias / sd,
            "draws": grouped.size(),
            "failed": failures,
            **{name: grouped[name].mean() for name in extra},
        }
    ).reset_index()


def at_target_replicates(rows: int = 2 * len(study.TARGETS)) -> int:
    return base_pilot.at_target_replicates(rows)


def _family(rows: pd.DataFrame, replicates: int, cells: Sequence[float]) -> tuple[float, Any]:
    chosen = select_gates(rows, replicates)
    chosen = chosen[chosen["gated"]]
    return float(np.prod(cells) * np.prod(chosen["coverage_pass"])), chosen


def sizing(rows: pd.DataFrame) -> dict[str, Any]:
    """``R`` for the twelve gated calibration rows and the gated X controls, by S-c's rule."""
    ratios = se_ratios(rows)
    gated = ratios[ratios["arm"].isin(study.GATED_ARMS)].reset_index(drop=True)
    draws = int(gated["draws"].min())
    values = gated["se_ratio"].to_numpy()
    pooled = tools.replicates_from_pilot(values, draws)
    first = se_ratios(rows[rows["replicate"] < study.PILOT_DRAWS])
    first = first[first["arm"].isin(study.GATED_ARMS)]
    chosen_by = tools.replicates_from_pilot(first["se_ratio"].to_numpy(), int(first["draws"].min()))
    pooled_ok = bool(all(chosen_by["screened"]) and not chosen_by["suspect"])
    sigma = tools.pilot_sigma(draws)
    out: dict[str, Any] = {
        "rule": "arm_pooled" if pooled_ok else "at_target",
        "draws": draws,
        "pooled": {key: value for key, value in pooled.items() if key != "screened"},
    }
    found = None
    if pooled_ok:
        for replicates in range(pooled["R"] or tools.R_MAX, tools.R_MAX + 1, tools.R_STEP):
            cell, calibration = tools.pass_probabilities(
                replicates,
                pooled["mean"],
                sigma**2 / len(values),
                pooled["tau"],
                len(values),
                tools.C_FIT,
            )
            cells = [float(cell)] * len(values)
            family, chosen = _family(rows, replicates, [float(calibration)])
            if family >= tools.FAMILY_TARGET and min(cells) >= tools.CELL_TARGET:
                found = (replicates, cells, float(calibration), family, chosen)
                break
    else:
        for replicates in range(at_target_replicates(len(values)), tools.R_MAX + 1, tools.R_STEP):
            cell = float(tools.cell_pass(np.array([1.0]), replicates, tools.C_FIT)[0])
            cells = [cell] * len(values)
            family, chosen = _family(rows, replicates, cells)
            if family >= tools.FAMILY_TARGET:
                found = (replicates, cells, float(np.prod(cells)), family, chosen)
                break
    if found is None:
        return {**out, "status": "diagnose", "R": None}
    replicates, cells, calibration, family, chosen = found
    plug_in = tools.cell_pass(values, replicates, tools.C_FIT)
    screen = [
        {
            "arm": row.arm,
            "target": row.target,
            "se_ratio": float(row.se_ratio),
            "plug_in_pass": float(plug_in[i]),
            "confirmed": bool(abs(row.se_ratio - 1.0) > Z * sigma),
        }
        for i, row in enumerate(gated.itertuples())
    ]
    failing = [entry for entry in screen if entry["plug_in_pass"] < tools.CELL_TARGET]
    if pooled_ok or not failing:
        status = "declare"
    elif draws < study.EXTENSION_DRAWS:
        status = "extend"
    else:
        status = "diagnose" if any(entry["confirmed"] for entry in failing) else "declare"
    return {
        **out,
        "status": status,
        "R": replicates,
        "calibration_pass": cells,
        "calibration_family": calibration,
        "x_gated": [(row.arm, row.target) for row in chosen.itertuples()],
        "x_coverage_pass": [float(value) for value in chosen["coverage_pass"]],
        "family_wise": family,
        "plug_in": screen,
        "plug_in_failing": [(entry["arm"], entry["target"]) for entry in failing],
    }


def declare(rows: pd.DataFrame) -> dict[str, Any]:
    """The declaration the pilot supports, or the step it needs first (S-c's statuses)."""
    draws = check_rows(rows)
    size = sizing(rows)
    replicates = size["R"] or tools.R_MAX
    gates = select_gates(rows, replicates)
    shift = gates[gates["shift_gated"] & gates["arm"].isin(("XS1", "XS2"))]
    if size["status"] != "extend" and shift.empty:
        raise RuntimeError("neither XS1 nor XS2 reaches the paired-shift floor on any target")
    report: dict[str, Any] = {
        "status": size["status"],
        "draws": draws,
        "sizing": size,
        "gates": gates.to_dict(orient="records"),
        "arms": se_ratios(rows).to_dict(orient="records"),
        "seconds": rows.groupby("arm")["seconds"].mean().to_dict(),
    }
    if size["status"] == "declare":
        report["declared_replicates"] = size["R"]
        report["shift_gated"] = {
            (row.arm, row.target): int(row.shift_sign)
            for row in gates[gates["shift_gated"]].itertuples()
        }
        report["x_gated"] = frozenset(
            (row.arm, row.target) for row in gates[gates["gated"]].itertuples()
        )
    elif size["status"] == "extend":
        report["next"] = {"start": draws, "draws": study.EXTENSION_DRAWS - draws}
    return report


# ------------------------------------------------------------------------------------ timing


def time_arms(draws: int, n: int = study.PRIMARY_N) -> dict[str, Any]:
    """Each arm's mean and maximum wall seconds over ``draws`` timing-stream draws."""
    seconds: dict[str, list[float]] = {label: [] for label in study.ARMS}
    for replicate in range(draws):
        frame = base.sample(n, stream_seed(STUDY, "timing", "sample", replicate))
        _, measured, _, _ = timed_fits(
            frame, stream_seed(STUDY, "timing", "fit", replicate) % (2**31 - 1)
        )
        for label, value in measured.items():
            seconds[label].append(value)
    return {
        label: {"mean": float(np.mean(values)), "max": float(np.max(values))}
        for label, values in seconds.items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    parser.add_argument("--draws", type=int, default=study.PILOT_DRAWS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--parts", type=Path, default=PILOT_HOME)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--n", type=int, default=study.PRIMARY_N)
    parser.add_argument("--time", type=int, default=None, help="time K draws and stop")
    parser.add_argument("--report", type=Path, default=None)
    known = parser.parse_args(argv)
    if known.time is not None:
        report: Any = time_arms(known.time, known.n)
    else:
        _check_span(known.start, known.draws)
        _guard(known.parts, known.n)
        entry = provenance(
            sys.argv if argv is None else argv, start=known.start, draws=known.draws, n=known.n
        )
        clock = time.perf_counter()
        run_parts(known.draws, start=known.start, root=known.parts, n_jobs=known.jobs, n=known.n)
        entry["seconds"] = round(time.perf_counter() - clock, 1)
        _record(known.parts, known.n, entry)
        report = declare(load_rows(known.parts, known.n))
    text = json.dumps(_jsonable(report), indent=2, default=str)
    if known.report is not None:
        known.report.write_text(text + os.linesep)
    print(text)


if __name__ == "__main__":
    main()
