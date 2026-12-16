r"""The pilot of ``deep-ltmle-stack`` (X94 part D, study S-d), and its timing smoke.

The pilot fits every arm of :data:`~tests.studies.deep_ltmle_stack.ARMS` on fresh draws at
n = 2,000 from the stream ``stream_seed(STUDY, "pilot", "sample", r)``, under S-d's own slug, so
no draw is S-c's or the exploration screen's.  It writes one row per draw, arm and target:
estimate, SE, interval, coverage, seconds, the fit's warnings by kind, and the per-node nuisance
readings of :mod:`tests.studies.deep_ltmle_stack` (``q_n<t>``, ``w_n<t>``, the three held-out
risks, ``gcum_n<t>``, ``wratio_n<t>``; XS2's risks are negated with its mutation).  A reading
that raises is NaN for that draw, as a failed fit's rows are.

**Where it writes** (:data:`PILOT_HOME`), as S-c's pilot: ``pilot/n2000/part-r<first>.csv.gz``,
one part per :data:`CHUNK` draws (or per ``--chunk``, a divisor of it, where a machine restarts
often), each refused on read unless it holds a full run of draws from its first, and
``provenance.json`` beside them recording every invocation.  A pilot at n = 2,000 runs under the
declared run's thread guard.

**Readings** (:func:`declare`), as S-c's pilot with S-d's arms:

* **Mutation gates.**  Each control (XS1, XS2, XS3) against JS, by target: the paired shift's
  99% lower bound and its power at ``R``; a target is shift-gated at power 0.99 in the pilot's
  sign.  XS2 has no declared direction (the worse candidate differs by node); the report gives,
  per target, whether ``XS2 - JS`` has the sign of ``JI - JS`` and of ``JS0 - JS``.  XS3 is gated
  only where its shift is powered;
  otherwise its target stays the unit test of the selection target
  (``tests/unit/test_joint_stack.py``).
* **Sizing.**  The twelve gated calibration rows (JS and KS at six targets) by S-c's rule:
  arm-pooled when the first 400 draws screen in, otherwise at target with the plug-in screen,
  extension to 1,600 draws, and ``diagnose`` where a row's 99% SE-ratio interval excludes 1.
  The family also holds the twelve gated bias cells (``standardized_bias_verdict``, 99% interval
  inside +-0.25 SD) at their pilot plug-in; a failing bias cell extends, and at 1,600 draws is
  diagnosed when confirmed beyond 0.21 SD.
* **JS's two readings** (:func:`js_readings`).  The two-sided band, the guide's conservative
  reading and the gap between them, per target at ``R``, with the pre-stated trigger of the
  conservative reading and the ``R`` it would need.  The declaration chooses on that evidence
  (plan-d section 5, M12).
* **Selection and remainder** (:func:`q_readings`, :func:`remainder_readings`).  The paired
  ``JS / min(JI, JS0)`` and ``JS - JI`` Q-error readings, and ``JS - KS``.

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
from scipy.stats import norm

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
#: The standardized-bias margin of the gated rows (``Margins.standardized_bias``).
BIAS_MARGIN = STUDY.margins.standardized_bias
#: The paired Q-error reading's non-inferiority ratio (``Margins.rmse_noninferiority``).
Q_RATIO = STUDY.margins.rmse_noninferiority
#: A gated bias whose 99% interval lies beyond this many SD is confirmed off.
BIAS_CONFIRMED = 0.21
#: The bias cells may raise ``R`` to this many times the calibration family's ``R``, no further.
BIAS_R_FACTOR = 2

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


#: The per-node reading columns of a row: ``<name>_n<t>`` at nodes 1 to 5.
NODES = range(1, base.N_NODES + 1)


def _node_columns(prefix: str, values: Sequence[float] | None) -> dict[str, float]:
    return {f"{prefix}_n{t}": (np.nan if values is None else float(values[t - 1])) for t in NODES}


def draw_rows(replicate: int, n: int = study.PRIMARY_N) -> list[dict]:
    """One pilot draw's rows: each arm at each target, with the per-node readings."""
    frame = base.sample(n, pilot_seed(replicate))
    fits, seconds, counts, cache = timed_fits(frame, pilot_fit_seed(replicate))
    try:
        law, noise = study.law_reference(frame, law_seed(replicate))
        heads = study.network_errors(frame, cache)
    except Exception:  # a failed reading is NaN, not a stop
        law = noise = None
        heads = {}
    head_arms = {label: configuration for configuration, label in study.NETWORK_ARMS.items()}
    return arm_rows(replicate, n, fits, seconds, counts, law, noise, heads, head_arms)


def arm_rows(
    replicate: int,
    n: int,
    fits: dict[str, Any],
    seconds: dict[str, float],
    counts: dict[str, dict[str, int]],
    law: np.ndarray | None,
    noise: np.ndarray | None,
    heads: dict[str, dict[str, Any]],
    head_arms: dict[str, str],
) -> list[dict]:
    """The rows of one draw's fits: each arm at each target, with the per-node readings.

    ``head_arms`` maps an arm to the network configuration whose heads its rows carry
    (``g_error``, ``gcum_n<t>``, ``wratio_n<t>``); every other arm's are NaN.  A failed fit
    holds its error's text in ``fits``.
    """
    rows = []
    for arm, result in fits.items():
        failed = isinstance(result, str)
        try:
            q_error = {} if failed or law is None else study.initial_errors(result, law, noise)
        except Exception:
            q_error = {}
        try:
            stack = {} if failed else study.stack_readings(result)
        except Exception:
            stack = {}
        configuration = head_arms.get(arm)
        head = heads.get(configuration) if configuration is not None else None
        for target, estimand in study.TARGETS.items():
            truth = study.TRUTH[estimand]
            if failed:
                psi = se = low = high = np.nan
            else:
                estimate = result[estimand]
                # The plug-in reads: equal to .std_error and .ci on an inferential estimate, and
                # still defined where a fit withholds its interval (X164-F5 at a small pilot n).
                psi, se = float(estimate.psi), float(estimate.plugin_std_error)
                low, high = (float(value) for value in estimate.plugin_interval)
            q = q_error.get(target)
            readings = stack.get(target, {})
            row = {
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
                "q_error": np.nan if q is None else q[0],
                "weight": readings.get("weights", [np.nan])[0],
                "g_error": np.nan if head is None else head["g_error"],
                "c_error": np.nan if head is None else head["c_error"],
                **_node_columns("q", None if q is None else q[1:]),
                **_node_columns("gcum", None if head is None else head["g_cumulative"]),
                **_node_columns("wratio", None if head is None else head["weight_ratio"]),
            }
            for name, prefix in zip(study.STACK_READINGS, STACK_PREFIXES, strict=True):
                values = readings.get(name)
                row.update(_node_columns(prefix, None if values is None else values[1:]))
            rows.append(row)
    return rows


#: The column prefixes of :data:`~tests.studies.deep_ltmle_stack.STACK_READINGS`.
STACK_PREFIXES = ("w", "risk_network", "risk_recursion", "risk_stacked")


# ------------------------------------------------------------------------------------ parts


def part_path(root: Path, n: int, first: int) -> Path:
    return Path(root) / f"n{n}" / f"part-r{first:06d}.csv.gz"


def _read_part(path: Path, n: int, first: int) -> pd.DataFrame:
    """A part, refused unless it holds a run of draws from ``first``, each in full, at ``n``.

    A part holds :data:`CHUNK` draws unless its run used a smaller ``--chunk``; the draws are
    seeded each on its own (:func:`pilot_seed`, :func:`pilot_fit_seed`, :func:`law_seed`), so the
    part size does not change any row.
    """
    part = pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=[""])
    held = part.groupby("replicate").size()
    wanted = set(range(first, first + len(held)))
    if set(held.index) != wanted or (held != ROWS_PER_DRAW).any() or set(part["n"]) != {n}:
        raise RuntimeError(
            f"{path} does not hold a run of draws from {first} at n = {n}, "
            f"{ROWS_PER_DRAW} rows each"
        )
    return part


def _check_span(start: int, draws: int, chunk: int = CHUNK) -> None:
    if CHUNK % chunk or chunk <= 0:
        raise SystemExit(f"refused: --chunk {chunk} must divide {CHUNK}")
    if start % chunk or draws % chunk or draws <= 0 or start < 0:
        raise SystemExit(
            f"refused: --start {start} and --draws {draws} must be multiples of {chunk} "
            "(the part size), with at least one part"
        )


def _held_draws(root: Path, n: int) -> set[int]:
    """The draws the parts under ``root`` already hold."""
    held: set[int] = set()
    for path in sorted((Path(root) / f"n{n}").glob("part-r*.csv.gz")):
        held |= set(_read_part(path, n, int(path.name[6:12]))["replicate"])
    return held


def run_parts(
    draws: int,
    *,
    start: int = 0,
    root: Path | None = PILOT_HOME,
    n_jobs: int = 1,
    n: int = study.PRIMARY_N,
    chunk: int = CHUNK,
) -> None:
    """Fit draws ``start .. start + draws - 1`` in parts of ``chunk``, resumable from ``root``.

    A window of draws an existing part already holds (of any size dividing :data:`CHUNK`) is
    skipped; a missing one is fitted and written through a temporary file and an atomic rename.
    """
    _check_span(start, draws, chunk)
    held = set() if root is None else _held_draws(root, n)
    for first in range(start, start + draws, chunk):
        window = set(range(first, first + chunk))
        if window <= held:
            continue
        if window & held:
            raise RuntimeError(f"draws {first} to {first + chunk - 1} are held in part only")
        outcomes = map_parallel(functools.partial(draw_rows, n=n), sorted(window), n_jobs=n_jobs)
        if root is None:
            continue
        part = pd.DataFrame([row for rows in outcomes for row in rows])
        path = part_path(root, n, first)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        part.to_csv(temporary, index=False, compression="gzip", float_format="%.17g")
        os.replace(temporary, path)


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
    coverage bound, whether shift and coverage are gated, and whether the shift points the way
    JI or JS0 lies from JS (reported only: which candidate is the worse one varies by node, so
    XS2 has no declared direction)."""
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
            alone = (wide["JS0"] - wide[host]).xs(target, level="target").dropna()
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
                    "toward_js0": bool(np.sign(mean) == np.sign(float(alone.mean()))),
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


def bias_pass(bias: Any, replicates: int, margin: float = BIAS_MARGIN) -> np.ndarray:
    """The probability that a cell of true standardized bias ``bias`` passes
    ``standardized_bias_verdict`` at ``replicates``: its 99% interval inside ``+-margin`` SD.

    The standardized mean error over ``R`` draws has SD about ``1 / sqrt(R)``.
    """
    bias = np.asarray(bias, dtype=float)
    spread = 1.0 / np.sqrt(replicates)
    edge = margin - Z * spread
    if edge <= 0:
        return np.zeros_like(bias)
    return np.asarray(norm.cdf((edge - bias) / spread) - norm.cdf((-edge - bias) / spread))


def conservative_pass(rho: Any, replicates: int) -> np.ndarray:
    """The probability that a cell of true SE ratio ``rho`` reads *conservative* at
    ``replicates`` (guide/studies.md): the 99% interval of its SE ratio wholly above 1 with its
    lower end at or below 1.07.  The coverage clause is not modelled; the coverage of a
    conservative interval sits above nominal."""
    rho = np.asarray(rho, dtype=float)
    sigma = tools.C_FIT / np.sqrt(2.0 * replicates)
    return np.asarray(
        norm.cdf((rho - 1.0 - Z * sigma) / sigma)
        - norm.cdf((rho - 1.0 - tools.HALF - Z * sigma) / sigma)
    )


def both_pass(rho: Any, replicates: int) -> np.ndarray:
    """The probability that a cell of true SE ratio ``rho`` passes the two-sided band *and*
    reads conservative at ``replicates``.

    With ``s`` the ratio's SD, the band passes for an estimate in ``1 +- (0.07 - Z s)`` and the
    conservative reading for one in ``(1 + Z s, 1.07 + Z s]``; they overlap on
    ``(1 + Z s, 1.07 - Z s)`` when that is not empty.
    """
    rho = np.asarray(rho, dtype=float)
    sigma = tools.C_FIT / np.sqrt(2.0 * replicates)
    low, high = 1.0 + Z * sigma, 1.0 + tools.HALF - Z * sigma
    if high <= low:
        return np.zeros_like(rho)
    return np.asarray(norm.cdf((high - rho) / sigma) - norm.cdf((low - rho) / sigma))


def _gated_bias(rows: pd.DataFrame) -> np.ndarray:
    ratios = se_ratios(rows)
    return ratios[ratios["arm"].isin(study.GATED_ARMS)]["standardized_bias"].to_numpy()


def _family(
    rows: pd.DataFrame, replicates: int, cells: Sequence[float], *, bias: bool = True
) -> tuple[float, Any]:
    """The family product at ``replicates``: the calibration ``cells``, the gated X coverage
    controls, and with ``bias`` the twelve gated bias cells at their pilot plug-in."""
    chosen = select_gates(rows, replicates)
    chosen = chosen[chosen["gated"]]
    biases = bias_pass(_gated_bias(rows), replicates) if bias else np.ones(1)
    return float(np.prod(cells) * np.prod(biases) * np.prod(chosen["coverage_pass"])), chosen


def sizing(rows: pd.DataFrame) -> dict[str, Any]:
    """``R`` for the twelve gated calibration rows and the gated X controls, by S-c's rule."""
    ratios = se_ratios(rows)
    gated = ratios[ratios["arm"].isin(study.GATED_ARMS)].reset_index(drop=True)
    draws = int(gated["draws"].min())
    # The extension rule counts the draws run, not the fits that succeeded on every gated cell.
    run = int(rows["replicate"].max()) + 1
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

    def calibration_at(replicates: int) -> tuple[list[float], float, list[float]]:
        """Each calibration cell's pass chance at ``replicates``, their family factor, and the
        factors that enter the family product."""
        if pooled_ok:
            cell, family = tools.pass_probabilities(
                replicates,
                pooled["mean"],
                sigma**2 / len(values),
                pooled["tau"],
                len(values),
                tools.C_FIT,
            )
            return [float(cell)] * len(values), float(family), [float(family)]
        cell = float(tools.cell_pass(np.array([1.0]), replicates, tools.C_FIT)[0])
        return [cell] * len(values), cell ** len(values), [cell] * len(values)

    found = None
    first_r = (pooled["R"] or tools.R_MAX) if pooled_ok else at_target_replicates(len(values))
    for replicates in range(first_r, tools.R_MAX + 1, tools.R_STEP):
        cells, _, factors = calibration_at(replicates)
        family, _ = _family(rows, replicates, factors, bias=False)
        if family >= tools.FAMILY_TARGET and min(cells) >= tools.CELL_TARGET:
            found = replicates
            break
    # The bias cells are sized after the calibration family: R rises for them up to
    # BIAS_R_FACTOR times the calibration R, and no further (S-d re-review finding 1).
    bias = gated["standardized_bias"].to_numpy()
    bias_short = False
    if found is not None:
        sized = None
        for replicates in range(found, BIAS_R_FACTOR * found + 1, tools.R_STEP):
            cells, _, factors = calibration_at(replicates)
            family, _ = _family(rows, replicates, factors)
            if family >= tools.FAMILY_TARGET and min(cells) >= tools.CELL_TARGET:
                sized = replicates
                break
        bias_short = sized is None
        replicates = found if bias_short else sized
        cells, calibration, factors = calibration_at(replicates)
        family, chosen = _family(rows, replicates, factors)
        found = (replicates, cells, calibration, family, chosen)
    bias_plug_in = bias_pass(bias, found[0] if found else tools.R_MAX)
    bias_failing = [
        (row.arm, row.target)
        for row, value in zip(gated.itertuples(), bias_plug_in, strict=True)
        if value < tools.CELL_TARGET
    ]
    # A bias cell is confirmed off when its pilot bias, less the one-sided family-wise
    # half-width over the twelve cells, exceeds 0.21 SD: a pass is then unlikely at any R up to
    # the cap (the 99% interval's edge is 0.22 SD at twice the at-target R).
    z_family = float(norm.ppf(1.0 - 0.01 / len(bias)))
    bias_confirmed = bool(np.any(np.abs(bias) - z_family / np.sqrt(draws) > BIAS_CONFIRMED))
    out |= {
        "bias_plug_in": [float(value) for value in bias_plug_in],
        "bias_failing": bias_failing,
        "bias_short": bias_short,
        "bias_confirmed": bias_confirmed,
    }
    if found is None:
        status = "extend" if run < study.EXTENSION_DRAWS else "diagnose"
        return {**out, "status": status, "R": None}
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
    if (pooled_ok or not failing) and not bias_short:
        status = "declare"
    elif run < study.EXTENSION_DRAWS:
        status = "extend"
    else:
        confirmed = any(entry["confirmed"] for entry in failing) or bias_confirmed
        status = "diagnose" if confirmed else "declare"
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


def js_readings(rows: pd.DataFrame, replicates: int) -> dict[str, Any]:
    """JS's two readings at ``replicates`` (plan-d section 5, M12; review S-d finding 2).

    Per JS target: the pilot SE ratio, the plug-in chance of the two-sided band and of the
    conservative reading, and of neither (the gap between them; the two overlap, see
    :func:`both_pass`).  Also how often ``R`` reads a
    true 1.10 as conservative, whether the pre-stated trigger of the conservative reading holds
    (every JS ratio above 1, some JS two-sided plug-in below 0.90, no KS ratio confirmed off 1
    at the pilot's 99% level; the diagnosis that finds no defect is the declaration's), and the
    smallest ``R`` at which the family with JS read conservatively, KS at a ratio of 1, reaches
    0.95.  KS keeps the two-sided band.
    """
    ratios = se_ratios(rows).set_index(["arm", "target"])
    js = np.array([ratios.loc[("JS", target), "se_ratio"] for target in study.TARGETS])
    ks = np.array([ratios.loc[("KS", target), "se_ratio"] for target in study.TARGETS])

    def table(replicates: int) -> dict[str, Any]:
        two = tools.cell_pass(js, replicates, tools.C_FIT)
        conservative = conservative_pass(js, replicates)
        return {
            "two_sided": [float(v) for v in two],
            "conservative": [float(v) for v in conservative],
            "gap": [float(v) for v in 1.0 - two - conservative + both_pass(js, replicates)],
        }

    ks_two = tools.cell_pass(ks, replicates, tools.C_FIT)
    draws = int(ratios.loc[[("KS", target) for target in study.TARGETS], "draws"].min())
    ks_off = np.abs(ks - 1.0) > Z * tools.pilot_sigma(draws)
    at = table(replicates)
    trigger = bool(
        (js > 1.0).all() and min(at["two_sided"]) < tools.CELL_TARGET and not ks_off.any()
    )
    conservative_r = None
    for size in range(replicates, tools.R_MAX + 1, tools.R_STEP):
        # KS at a ratio of 1, as the at-target rule models a calibrated row.
        cells = [
            *tools.cell_pass(np.ones(len(ks)), size, tools.C_FIT),
            *conservative_pass(js, size),
        ]
        family, _ = _family(rows, size, cells)
        if family >= tools.FAMILY_TARGET and min(cells) >= tools.CELL_TARGET:
            conservative_r = size
            break
    return {
        "R": replicates,
        "targets": list(study.TARGETS),
        "se_ratio": [float(v) for v in js],
        **at,
        "true_1_10_reads_conservative": float(conservative_pass(np.array([1.10]), replicates)[0]),
        "ks_two_sided": [float(v) for v in ks_two],
        "ks_confirmed_off": [bool(v) for v in ks_off],
        "conservative_trigger": trigger,
        "conservative_R": conservative_r,
    }


def q_readings(rows: pd.DataFrame) -> list[dict[str, Any]]:
    """The paired per-draw Q-error reading (review S-d finding 3), per target.

    ``JS / min(JI, JS0)``, each draw's stacked initial against the better candidate: its mean
    and 99% upper bound, non-inferior when the bound is at most :data:`Q_RATIO`; and
    ``JS - JI``, better than the network alone when its 99% upper bound is below 0.  JSn's
    ratio to JI is reported beside them.
    """
    wide = rows.pivot_table(index=["replicate", "target"], columns="arm", values="q_error")
    out = []
    for target in study.TARGETS:
        cell = wide.xs(target, level="target").dropna(subset=["JS", "JI", "JS0"])
        ratio = cell["JS"] / np.minimum(cell["JI"], cell["JS0"])
        better = cell["JS"] - cell["JI"]
        count = len(cell)
        ratio_upper = float(ratio.mean() + Z * ratio.std(ddof=1) / np.sqrt(count))
        better_upper = float(better.mean() + Z * better.std(ddof=1) / np.sqrt(count))
        out.append(
            {
                "target": target,
                "draws": count,
                "ratio_to_best": float(ratio.mean()),
                "ratio_upper": ratio_upper,
                "non_inferior": bool(ratio_upper <= Q_RATIO),
                "minus_ji": float(better.mean()),
                "minus_ji_upper": better_upper,
                "better_than_ji": bool(better_upper < 0.0),
                "jsn_to_ji": float((cell["JSn"] / cell["JI"]).mean()) if "JSn" in cell else None,
            }
        )
    return out


def remainder_readings(rows: pd.DataFrame) -> list[dict[str, Any]]:
    """JS - KS by target: the same stacked initial with the estimated and the true mechanism,
    so its mean is JS's remainder.  A biased KS points at a construction defect; a clean KS
    with ``JS - KS`` near JS's bias points at a learner miss."""
    wide = rows.pivot_table(index=["replicate", "target"], columns="arm", values="estimate")
    ratios = se_ratios(rows).set_index(["arm", "target"])
    out = []
    for target in study.TARGETS:
        paired = (wide["JS"] - wide["KS"]).xs(target, level="target").dropna()
        out.append(
            {
                "target": target,
                "js_minus_ks": float(paired.mean()),
                "mcse": float(paired.std(ddof=1) / np.sqrt(len(paired))),
                "js_bias": float(ratios.loc[("JS", target), "bias"]),
                "ks_bias": float(ratios.loc[("KS", target), "bias"]),
            }
        )
    return out


def declare(rows: pd.DataFrame) -> dict[str, Any]:
    """The declaration the pilot supports, or the step it needs first (S-c's statuses)."""
    draws = check_rows(rows)
    size = sizing(rows)
    replicates = size["R"] or tools.R_MAX
    gates = select_gates(rows, replicates)
    shift = gates[gates["shift_gated"] & gates["arm"].isin(("XS1", "XS2"))]
    status = size["status"]
    shift_floor = size["status"] == "extend" or not shift.empty
    if not shift_floor:
        # Neither XS1 nor XS2 reaches the paired-shift floor on any target: a design failure.
        status = "diagnose"
    report: dict[str, Any] = {
        "status": status,
        "shift_floor": shift_floor,
        "draws": draws,
        "sizing": size,
        "gates": gates.to_dict(orient="records"),
        "arms": se_ratios(rows).to_dict(orient="records"),
        "seconds": rows.groupby("arm")["seconds"].mean().to_dict(),
        "js_readings": js_readings(rows, replicates),
        "q_readings": q_readings(rows),
        "remainder": remainder_readings(rows),
    }
    if status == "declare":
        report["declared_replicates"] = size["R"]
        report["shift_gated"] = {
            (row.arm, row.target): int(row.shift_sign)
            for row in gates[gates["shift_gated"]].itertuples()
        }
        report["x_gated"] = frozenset(
            (row.arm, row.target) for row in gates[gates["gated"]].itertuples()
        )
    elif status == "extend":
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
    parser.add_argument("--chunk", type=int, default=CHUNK, help=f"draws per part; divides {CHUNK}")
    parser.add_argument("--n", type=int, default=study.PRIMARY_N)
    parser.add_argument("--time", type=int, default=None, help="time K draws and stop")
    parser.add_argument("--report", type=Path, default=None)
    known = parser.parse_args(argv)
    if known.time is not None:
        report: Any = time_arms(known.time, known.n)
    else:
        _check_span(known.start, known.draws, known.chunk)
        _guard(known.parts, known.n)
        entry = provenance(
            sys.argv if argv is None else argv, start=known.start, draws=known.draws, n=known.n
        )
        clock = time.perf_counter()
        run_parts(
            known.draws,
            start=known.start,
            root=known.parts,
            n_jobs=known.jobs,
            n=known.n,
            chunk=known.chunk,
        )
        entry["seconds"] = round(time.perf_counter() - clock, 1)
        _record(known.parts, known.n, entry)
        report = declare(load_rows(known.parts, known.n))
    text = json.dumps(_jsonable(report), indent=2, default=str)
    if known.report is not None:
        known.report.write_text(text + os.linesep)
    print(text)


if __name__ == "__main__":
    main()
