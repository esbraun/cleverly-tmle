r"""The pilot of ``deep-ltmle-crossfit`` (X94 plan 5.1, "Size"), and its timing smoke.

The pilot fits every arm of :data:`~tests.studies.deep_ltmle_crossfit.ARMS` on fresh draws at
n = 2,000, from the stream ``stream_seed(STUDY, "pilot", "sample", r)``, which neither the
property phase nor the primary reads.  It writes one row per draw, arm and target (estimate,
SE, interval, coverage, seconds, the fit's warnings by kind, and on J's rows the fold networks'
nuisance error, :func:`~tests.studies.deep_ltmle_crossfit.nuisance_errors`) and :func:`declare`
reads them.

**Where it writes** (:data:`PILOT_HOME`).  ``pilot/n2000/part-r<first>.csv.gz``, one part per
:data:`CHUNK` draws named by its first replicate, so an extension or a second runner adds parts
and never rereads another call's draws; a part on disk must hold exactly its own replicates at
its own ``n`` or the read refuses it.  ``provenance.json`` beside the parts records every
invocation: the replicates it covered, the commit and whether the tree was clean, the library
versions, the machine, the thread variables, the arguments and the wall time.  A pilot at
n = 2,000 runs under the declared run's thread guard (every thread variable 1).  A smoke (any
other ``n``) writes to a ``--parts`` outside the repository.

**Readings** (:func:`declare`), on the rows of every replicate ``0 .. P - 1`` at one ``n``:

* **Mutation gates** (:func:`select_gates`).  For each control and target, the paired difference
  ``X - host`` over the draws (X1 and X2 against M, XK1 and XK2 against K).  The declared
  contrast is the lower 99% bound of ``|mean|``, floored at 0, and the declared SD is the
  pilot's paired SD; the power of the shift ``|mean| > c * MCSE`` at ``R`` is
  ``Phi(sqrt(R) * bound / sd - c)`` with :data:`SHIFT_C`.  A target is **shift-gated** when that
  power reaches :data:`SHIFT_POWER`, in the sign of the pilot's mean
  (:data:`~tests.studies.deep_ltmle_crossfit.SHIFT_GATED`), and its coverage is **gated** when
  it is shift-gated and the upper 99% Clopper-Pearson bound of the pilot's X coverage is below
  :data:`COVERAGE_SELECTION` (:data:`~tests.studies.deep_ltmle_crossfit.X_GATED`).  The
  declaration refuses when no control target is shift-gated.
* **Sizing** (:func:`sizing`, guide/studies.md "Sizing").  The twelve gated calibration rows
  (J and K at six targets).  The arm-pooled rule of
  :func:`tests.studies.mtp_study_tools.replicates_from_pilot` applies when, on the first
  :data:`~tests.studies.deep_ltmle_crossfit.PILOT_DRAWS` draws, no arm is screened out and the
  family is not a defect suspect; the rule is chosen there once, and an extension never switches
  it.  Otherwise each row is sized **at target**
  (:func:`at_target_replicates`: SE ratio 1, cell pass at least 0.90, family product over the
  calibration rows and the gated X coverage controls at least 0.95), and each row's plug-in
  pass probability at that ``R`` is screened: a row below 0.90 at fewer than
  :data:`~tests.studies.deep_ltmle_crossfit.EXTENSION_DRAWS` draws makes the status ``extend``
  (run draws ``P .. 1599`` into the same parts, then declare again); at 1,600 draws a row whose
  99% SE-ratio interval excludes 1 makes it ``diagnose``, and the declaration waits on the
  diagnosis.

``python -m tests.studies.deep_ltmle_crossfit_pilot --draws 400 --jobs N`` runs the pilot into
:data:`PILOT_HOME`; ``--start 400 --draws 1200`` extends it.  ``--time K`` fits ``K`` draws and
prints each arm's seconds instead.
"""

from __future__ import annotations

import argparse
import datetime
import functools
import json
import os
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from cleverly.utils.parallel import map_parallel
from cleverly.utils.quantiles import beta_quantile
from tests.studies import deep_ltmle_crossfit as study
from tests.studies import deep_ltmle_crossfit_properties as properties
from tests.studies import mtp_study_tools as tools
from tests.studies.evidence.registry import ROOT
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
#: The paired-shift gate's multiple of its Monte Carlo SE.
SHIFT_C = properties.SHIFT_C
#: The power a shift needs at the declared ``R`` before its target is gated.
SHIFT_POWER = 0.99
#: A target's X coverage is gated only where the pilot's upper 99% bound is below this.
COVERAGE_SELECTION = 0.75
#: The coverage control's band floor: the shared rule reads ``coverage.high < 0.92``.
COVERAGE_FLOOR = STUDY.margins.calibration_coverage[0]
Z = float(norm.ppf(0.995))
#: The draws of one part: a multiple of four jobs, and of every pilot length.
CHUNK = 40
#: The pilot's committed home.
PILOT_HOME = STUDY.artifacts / "pilot"
PROVENANCE = "provenance.json"
#: The rows one draw writes.
ROWS_PER_DRAW = len(study.ARMS) * len(study.TARGETS)
NUISANCE_COLUMNS = ("g_error", "c_error", "q_error")


def pilot_seed(replicate: int) -> int:
    return stream_seed(STUDY, "pilot", "sample", replicate)


def pilot_fit_seed(replicate: int) -> int:
    return stream_seed(STUDY, "pilot", "fit", replicate) % (2**31 - 1)


def timed_fits(
    frame: pd.DataFrame, seed: int, network: Any = None
) -> tuple[dict[str, Any], dict[str, float], dict[str, dict[str, int]], Any]:
    """Every arm of one draw, each arm's wall seconds (J's include the networks), each arm's
    warnings, and the fold networks' outputs (``None`` when no network trained).

    An arm whose fit raises holds its error's text in place of a result, so one failed fit
    costs that arm's rows of the draw and nothing else.
    """
    fits: dict[str, Any] = {}
    seconds: dict[str, float] = {}
    counts: dict[str, dict[str, int]] = {}
    with study.shared_networks() as cache:
        for label in study.ARMS:
            started = time.perf_counter()
            held: dict[str, int] = dict.fromkeys(study.WARNING_COLUMNS, 0)
            try:
                fits[label] = study.fit_arm(label, frame, seed, network=network, counts=held)
            except Exception as error:  # a failed fit is a row, not a stop
                fits[label] = f"{type(error).__name__}: {error}"
            seconds[label] = time.perf_counter() - started
            counts[label] = held
    if len(cache) > 1:
        raise RuntimeError(f"the arms of one draw trained {len(cache)} network sets, not one")
    return fits, seconds, counts, next(iter(cache.values()), None)


def draw_rows(replicate: int, n: int = study.PRIMARY_N, network: Any = None) -> list[dict]:
    """One pilot draw's rows: each arm at each target."""
    frame = study.sample(n, pilot_seed(replicate))
    fits, seconds, counts, fitted = timed_fits(frame, pilot_fit_seed(replicate), network)
    errors: dict[str, Any] = (
        {"g_error": np.nan, "c_error": np.nan, "q_error": dict.fromkeys(study.TARGETS, np.nan)}
        if fitted is None
        else study.nuisance_errors(frame, fitted, seed=pilot_seed(replicate) + 1)
    )
    rows = []
    for target, estimand in study.TARGETS.items():
        truth = study.TRUTH[estimand]
        for arm, result in fits.items():
            failed = isinstance(result, str)
            if failed:
                psi = se = low = high = np.nan
            else:
                estimate = result[estimand]
                # The plug-in reads: equal to .std_error and .ci on an inferential estimate, and
                # still defined where a fit withholds its interval (X164-F5 at a small pilot n).
                psi, se = float(estimate.psi), float(estimate.plugin_std_error)
                low, high = (float(value) for value in estimate.plugin_interval)
            joint = arm == "J" and not failed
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
                    "g_error": errors["g_error"] if joint else np.nan,
                    "c_error": errors["c_error"] if joint else np.nan,
                    "q_error": errors["q_error"][target] if joint else np.nan,
                }
            )
    return rows


# ------------------------------------------------------------------------------------ parts


def part_path(root: Path, n: int, first: int) -> Path:
    """The part that holds draws ``first .. first + CHUNK - 1`` at ``n``."""
    return Path(root) / f"n{n}" / f"part-r{first:06d}.csv.gz"


def _read_part(path: Path, n: int, first: int) -> pd.DataFrame:
    """A part, refused unless it holds exactly its own draws, each in full, at ``n``."""
    part = pd.read_csv(path, float_precision="round_trip")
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
    network: Any = None,
) -> pd.DataFrame:
    """The rows of draws ``start .. start + draws - 1``, resumable from ``root``.

    A part on disk is read (and checked); a missing one is fitted and written through a
    temporary file and an atomic rename.  ``root=None`` keeps nothing.
    """
    _check_span(start, draws)
    frames = []
    for first in range(start, start + draws, CHUNK):
        path = None if root is None else part_path(root, n, first)
        if path is not None and path.exists():
            frames.append(_read_part(path, n, first))
            continue
        outcomes = map_parallel(
            functools.partial(draw_rows, n=n, network=network),
            list(range(first, first + CHUNK)),
            n_jobs=n_jobs,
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
    """Every part under ``root`` at ``n``, each checked, in replicate order."""
    directory = Path(root) / f"n{n}"
    paths = sorted(directory.glob("part-r*.csv.gz"))
    if not paths:
        raise FileNotFoundError(f"no pilot parts at n = {n} under {root}")
    frames = [_read_part(path, n, int(path.name[6:12])) for path in paths]
    return pd.concat(frames, ignore_index=True)


def check_rows(rows: pd.DataFrame) -> int:
    """The draws the rows hold, refused unless they are ``0 .. P - 1`` at one ``n``, each once
    and in full."""
    sizes = sorted(set(rows["n"]))
    if len(sizes) != 1:
        raise RuntimeError(f"the pilot rows mix sample sizes {sizes}")
    doubled = rows.duplicated(["replicate", "arm", "target"])
    if doubled.any():
        twice = sorted(set(rows.loc[doubled, "replicate"]))
        raise RuntimeError(f"the pilot rows hold replicates {twice[:10]} more than once")
    held = rows.groupby("replicate").size()
    draws = int(held.index.max()) + 1
    missing = sorted(set(range(draws)) - set(held.index))
    if missing:
        raise RuntimeError(f"the pilot rows miss replicates {missing[:10]} of 0 to {draws - 1}")
    short = sorted(held.index[held != ROWS_PER_DRAW])
    if short:
        raise RuntimeError(f"the pilot rows hold replicates {short[:10]} in part")
    return draws


# ------------------------------------------------------------------------------- provenance


def machine() -> dict[str, Any]:
    """The CPU model and the BLAS kernel this process runs."""
    import numpy  # noqa: F401  (loads the BLAS that threadpoolctl reports)
    from threadpoolctl import threadpool_info

    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    blas = sorted(
        " ".join(
            str(part)
            for part in (info["internal_api"], info["version"], info.get("architecture"))
            if part
        )
        for info in threadpool_info()
        if info["user_api"] == "blas"
    )
    return {"cpu": cpu, "blas": blas}


def provenance(argv: Sequence[str], *, start: int, draws: int, n: int) -> dict[str, Any]:
    """One invocation's record: its draws, commit, tree, versions, machine and threads."""
    import torch

    from tests.canonical.regenerate import git_state, python_versions
    from tests.diagnostics.rm18_shared import THREAD_VARIABLES

    return {
        "first": start,
        "last": start + draws - 1,
        "n": n,
        "git": git_state(),
        "versions": {**python_versions(), "torch": torch.__version__},
        "machine": machine(),
        "threads": {name: os.environ.get(name, "unset") for name in THREAD_VARIABLES},
        "torch_threads": torch.get_num_threads(),
        "argv": list(argv),
        "started": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    }


def _record(root: Path, n: int, entry: dict[str, Any]) -> None:
    path = Path(root) / f"n{n}" / PROVENANCE
    runs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    runs.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(runs, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _guard(root: Path | None, n: int) -> None:
    """A pilot at the study's ``n`` runs under the thread guard; a smoke writes outside the
    repository."""
    from tests.canonical.declared_run import thread_refusals

    if n == study.PRIMARY_N:
        refused = thread_refusals()
        if refused:
            raise SystemExit("refused:\n  " + "\n  ".join(refused))
    elif root is not None and Path(root).resolve().is_relative_to(ROOT.resolve()):
        raise SystemExit(f"refused: a smoke at n = {n} writes its --parts outside the repository")


# --------------------------------------------------------------------------------- readings


def upper_coverage(covered: int, trials: int, level: float = 0.99) -> float:
    """The upper two-sided ``level`` Clopper-Pearson bound of a coverage."""
    if covered >= trials:
        return 1.0
    return float(beta_quantile(1.0 - (1.0 - level) / 2.0, covered + 1, trials - covered))


def shift_power(bound: float, sd: float, replicates: int, c: float = SHIFT_C) -> float:
    """The probability that ``|mean(X - host)| > c * sd / sqrt(R)`` at a true shift ``bound``."""
    if sd <= 0.0:
        return 1.0 if bound > 0.0 else 0.0
    return float(norm.cdf(np.sqrt(replicates) * bound / sd - c))


def coverage_pass(coverage: float, replicates: int, floor: float = COVERAGE_FLOOR) -> float:
    """The probability that a control's upper 99% coverage bound lies below ``floor`` at ``R``."""
    sd = np.sqrt(max(coverage * (1.0 - coverage), 1e-12) / replicates)
    return float(norm.cdf((floor - coverage) / sd - Z))


def select_gates(rows: pd.DataFrame, replicates: int) -> pd.DataFrame:
    """Each control and target: the paired shift against its host, its power at
    ``replicates``, the coverage bound, and whether the shift and the coverage are gated."""
    wide = rows.pivot_table(index=["replicate", "target"], columns="arm", values="estimate")
    out = []
    for arm, base in study.CONTROL_BASE.items():
        for target in study.TARGETS:
            paired = (wide[arm] - wide[base]).xs(target, level="target").dropna()
            draws = int(paired.size)
            mean = float(paired.mean())
            sd = float(paired.std(ddof=1))
            bound = max(abs(mean) - Z * sd / np.sqrt(draws), 0.0)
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
                    "base": base,
                    "target": target,
                    "draws": draws,
                    "shift_mean": mean,
                    "shift_sd": sd,
                    "shift_bound": bound,
                    "shift_power": power,
                    "shift_sign": int(np.sign(mean)),
                    "shift_gated": powered,
                    "coverage": coverage,
                    "coverage_upper": upper,
                    "coverage_pass": coverage_pass(coverage, replicates),
                    "gated": bool(powered and upper < COVERAGE_SELECTION),
                }
            )
    return pd.DataFrame(out)


def se_ratios(rows: pd.DataFrame) -> pd.DataFrame:
    """Each arm and target's pilot SE ratio, coverage, bias, nuisance error, warnings and
    failed fits, over the fits that returned."""
    failures = rows["estimate"].isna().groupby([rows["arm"], rows["target"]]).sum()
    grouped = rows[rows["estimate"].notna()].groupby(["arm", "target"])
    extra = [name for name in (*study.WARNING_COLUMNS, *NUISANCE_COLUMNS) if name in rows]
    return pd.DataFrame(
        {
            "se_ratio": grouped["std_error"].mean() / grouped["estimate"].std(ddof=1),
            "coverage": grouped["covered"].mean(),
            "bias": grouped["estimate"].mean() - grouped["truth"].first(),
            "draws": grouped.size(),
            "failed": failures,
            **{name: grouped[name].mean() for name in extra},
        }
    ).reset_index()


def at_target_replicates(rows: int = 2 * len(study.TARGETS)) -> int:
    """The smallest multiple of 400 at which a calibrated row passes with probability at least
    0.90 and ``rows`` of them together with at least 0.95."""
    for replicates in range(tools.R_STEP, tools.R_MAX + 1, tools.R_STEP):
        cell = float(tools.cell_pass(np.array([1.0]), replicates, tools.C_FIT)[0])
        if cell**rows >= tools.FAMILY_TARGET and cell >= tools.CELL_TARGET:
            return replicates
    raise RuntimeError(f"no R up to {tools.R_MAX} sizes {rows} rows at target")


def _family(
    rows: pd.DataFrame, replicates: int, cells: Sequence[float]
) -> tuple[float, pd.DataFrame]:
    chosen = select_gates(rows, replicates)
    chosen = chosen[chosen["gated"]]
    return float(np.prod(cells) * np.prod(chosen["coverage_pass"])), chosen


def sizing(rows: pd.DataFrame) -> dict[str, Any]:
    """``R`` for the twelve gated calibration rows and the gated X controls, by the declared
    rule, and the status the pilot reaches; see the module docstring."""
    ratios = se_ratios(rows)
    gated = ratios[ratios["arm"].isin(study.GATED_ARMS)].reset_index(drop=True)
    draws = int(gated["draws"].min())
    values = gated["se_ratio"].to_numpy()
    pooled = tools.replicates_from_pilot(values, draws)
    # The rule is chosen once, on the first PILOT_DRAWS draws; an extension resolves the
    # plug-in screen of the at-target rule and never switches the rule.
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
        start = at_target_replicates(len(values))
        for replicates in range(start, tools.R_MAX + 1, tools.R_STEP):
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
    """The declaration the pilot supports, or the step it needs first.

    ``status`` is ``declare`` (with ``declared_replicates``, ``shift_gated`` and ``x_gated``,
    the values of :data:`~tests.studies.deep_ltmle_crossfit.DECLARED_REPLICATES`,
    :data:`~tests.studies.deep_ltmle_crossfit.SHIFT_GATED` and
    :data:`~tests.studies.deep_ltmle_crossfit.X_GATED`), ``extend`` (with the next ``--start``
    and ``--draws``) or ``diagnose``.

    Raises when the rows are not one complete pilot (:func:`check_rows`), and when no control
    target is shift-gated at a declarable ``R``, as plan 5.1 requires.
    """
    draws = check_rows(rows)
    size = sizing(rows)
    replicates = size["R"] or tools.R_MAX
    gates = select_gates(rows, replicates)
    shift = gates[gates["shift_gated"]]
    if size["status"] != "extend" and shift.empty:
        raise RuntimeError("no control reaches the paired-shift floor on any target")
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
            (row.arm, row.target): int(row.shift_sign) for row in shift.itertuples()
        }
        report["x_gated"] = frozenset(
            (row.arm, row.target) for row in gates[gates["gated"]].itertuples()
        )
    elif size["status"] == "extend":
        report["next"] = {"start": draws, "draws": study.EXTENSION_DRAWS - draws}
    return report


# ------------------------------------------------------------------------------------ timing


def time_arms(draws: int, n: int = study.PRIMARY_N) -> dict[str, Any]:
    """Each arm's mean and maximum wall seconds over ``draws`` pilot-stream draws."""
    seconds: dict[str, list[float]] = {label: [] for label in study.ARMS}
    for replicate in range(draws):
        frame = study.sample(n, pilot_seed(10_000 + replicate))
        _, measured, _, _ = timed_fits(frame, pilot_fit_seed(10_000 + replicate))
        for label, value in measured.items():
            seconds[label].append(value)
    return {
        label: {"mean": float(np.mean(values)), "max": float(np.max(values))}
        for label, values in seconds.items()
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            ":".join(key) if isinstance(key, tuple) else str(key): _jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, frozenset | set):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    return value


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
