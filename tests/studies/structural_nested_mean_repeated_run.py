r"""The driver of ``structural-nested-mean-repeated``: pilot, size, run, decide.

``python -m tests.studies.structural_nested_mean_repeated_run <stage> ...``

=================  =============================================================================
stage              what it does
=================  =============================================================================
``environment``    prints the commit, the tree state, the interpreter and the library versions
``pilot``          the two declared paired pilots (:data:`PILOTS`) into ``--output``, one chunk
                   file per :data:`CHUNK` draws; a rerun into the same ``--output`` fits only the
                   missing chunks
``size``           merges the pilot chunks, computes each label's paired shift and applies the
                   sizing rule (:func:`size`); writes ``readings.csv.gz``, ``shifts.csv`` and
                   ``sizing.json``, which are committed to
                   ``tests/canonical/structural_nested_mean_repeated/pilot/`` before the run
``run``            one shard (``--shard i/k``) of the declared run: the primary (last shard), the
                   calibration, five-fold and ladder fit sets, checkpointed per key in
                   ``--output/checkpoints``; a rerun into the same ``--output`` resumes
``decide``         merges complete shards (``--merge D1 ... Dk``) and runs the declared run from
                   their checkpoints: it fits nothing, reads every verdict, writes the record
                   and copies it into ``tests/canonical/structural_nested_mean_repeated/``
=================  =============================================================================

``run`` and ``decide`` are :class:`tests.canonical.sharded_run.ShardedRun` with this study's
primary of five scenarios; both refuse a declared run before ``sizing.json`` is committed.  Pass
``--replicates k`` to either for a smoke (no guard, a scratch ``--output``, every fit set capped
at ``k``).  ``pilot`` takes ``--draws k`` for a smoke the same way.

**The pilots** (declared before they ran, plan section 2.5).  Each draws fresh samples on this
study's own stream (``stream_seed(STUDY, "pilot_sample", pilot, setup, draw)``) and fits every arm
on each draw:

* ``n2000``: ``S2``, ``H``, ``P``, ``M`` and ``L`` at n = 2,000, 800 draws each; arms ``r11``
  (2 x 11), ``k10`` (the base study's ten folds) and ``k5`` (one five-fold split);
* ``n500``: ``S2``, ``H`` and ``L`` at n = 500, 1,000 draws each; arms ``r11`` and ``k10``;
* ``n8000``: ``S2`` and ``H`` at n = 8,000, 200 draws each; arm ``r11`` only.  It screens the
  8,000 rung for failures and bias, and times it; it has no reference arm, so it reads no shift.

**The sizing rule.**  For each arm ``a`` in (``r11``, ``k5``) and each of the 29 labels, the
predicted SE ratio is the committed ten-fold ratio at R = 8,000
(``tests/canonical/structural_nested_mean_study/properties.csv``) plus the paired shift, the
``a`` minus ``k10`` ratio on the same pilot draws.  Its uncertainty is the committed ratio's
standard error (its 99% interval over ``2 z``) and the shift's paired-bootstrap SE, combined.
The predicted standardized bias is the committed one plus the paired bias shift, likewise.  A
cell passes at R when its SE-ratio and coverage intervals lie inside the calibration band and
its bias interval inside 0.25 SD (the base design's legs, :func:`cell_pass`), averaged over the
predicted ratio's uncertainty.  The family is the 58 cells of both arms, pooled (the
arm-pooled rule of the plans guide): it passes when every cell does, the product of the cells'
chances.  R, one count for both arms, is the smallest multiple of :data:`GRAIN` at which the
pooled family passes with chance at least :data:`FAMILY_FLOOR`.

The rule is conservative, and not because of the product: at these failure rates the product
sits within 0.002 of the union bound.  It is conservative because it treats the committed
ratio's sampling error as uncertainty about the truth that the run then samples afresh, while
the run refits the committed draws, so its realized ratio is close to the ten-fold ratio of the
same replicates plus the shift.  An unpaired pilot ratio is never used: at 800 draws its SE of
about 0.025 would drive R to 12,000 or more against risks that do not exist (plan section 2.5).

**The ladder's chance.**  :func:`ladder_family_pass` is the chance that every ladder rung clears
the coverage floor at :data:`~tests.studies.structural_nested_mean_repeated_properties.LADDER_REPLICATES`:
the ``n500`` pilot coverage for the 500 rung and the predicted 2 x 11 calibration coverage for
the 2,000 and 8,000 rungs.  ``sizing.json`` records it as ``ladder_pass``, and
``designed_red_chance`` as one minus its product with the pooled calibration chance.  It is
declared, not gated: a rung's own risk is screened on the ``n500`` pilot.

**Review**, not R, answers a pilot that shows a defect (:func:`review_reasons`): a predicted
ratio outside :data:`RATIO_SCREEN`, a predicted bias beyond :data:`BIAS_SCREEN`, a pilot failure
share above the failure bound, an ``n500`` rung that fails the ladder screen, an ``n8000``
reading whose standardized bias passes the ladder screen's bias limit, or no R up to
:data:`MAX_REPLICATES`.  ``sizing.json`` then reads ``"rule": "review"`` and the run refuses.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import gzip
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

from cleverly.utils.quantiles import beta_quantile
from cleverly.validation._failures import recordable
from tests.canonical.declared_run import outside, thread_refusals
from tests.canonical.sharded_run import ShardedRun
from tests.diagnostics.rm18_shared import refusals
from tests.studies import structural_nested_mean_laws as laws
from tests.studies import structural_nested_mean_repeated as study
from tests.studies import structural_nested_mean_repeated_properties as properties
from tests.studies.evidence.registry import ROOT, Margins
from tests.studies.evidence.replication import checkpoint_file
from tests.studies.evidence.seeds import stream_seed

HERE = study.STUDY.artifacts
#: The committed base summary the sizing rule reads.
BASE_PROPERTIES = ROOT / "tests" / "canonical" / "structural_nested_mean_study" / "properties.csv"

# ------------------------------------------------------------------------------ the pilots


@dataclass(frozen=True)
class Pilot:
    """One declared paired pilot.

    Parameters
    ----------
    setups : tuple of str
        The setups drawn.
    n : int
        The sample size.
    draws : int
        The draws of each setup.
    arms : tuple of str
        The arms fitted on every draw (:data:`ARMS`).
    """

    setups: tuple[str, ...]
    n: int
    draws: int
    arms: tuple[str, ...]


#: ``arm -> (outer folds, repeats)``.
ARMS: dict[str, tuple[int, int]] = {
    "r11": (study.OUTER_FOLDS, study.REPEATS),
    "k10": (study.BASE_FOLDS, 1),
    "k5": (study.FIVE_FOLDS, 1),
}
PILOTS: dict[str, Pilot] = {
    "n2000": Pilot(study.SETUPS, study.CALIBRATION_N, 800, ("r11", "k10", "k5")),
    "n500": Pilot(study.LADDER_SETUPS, min(study.LADDER), 1_000, ("r11", "k10")),
    "n8000": Pilot(study.PAIRED_LADDER_SETUPS, max(study.LADDER), 200, ("r11",)),
}
#: Draws per chunk file.
CHUNK = 25
#: The arms the sizing rule sizes, by fit-set kind, and the reference arm of each shift.
SIZED_ARMS: dict[str, str] = {"repeated": "r11", "five_fold": "k5"}
REFERENCE_ARM = "k10"

#: The columns of one pilot reading.
READING_COLUMNS = (
    "pilot",
    "setup",
    "draw",
    "arm",
    "estimand",
    "status",
    "error",
    "truth",
    "estimate",
    "std_error",
    "ci_lower",
    "ci_upper",
    "covered",
    "splits",
    "fold_redraws",
    "learner_redraws",
    "seconds",
)


def pilot_seed(pilot: str, setup: str, draw: int) -> int:
    """The seed of one pilot draw: this study's own stream, apart from every fit set."""
    return stream_seed(study.STUDY, "pilot_sample", pilot, setup, draw)


def pilot_chunks(draws: int | None = None) -> list[tuple[str, str, int]]:
    """Every ``(pilot, setup, first draw)`` chunk; ``draws`` caps each setup for a smoke."""
    out = []
    for name, pilot in PILOTS.items():
        count = pilot.draws if draws is None else min(draws, pilot.draws)
        for setup in pilot.setups:
            out += [(name, setup, start) for start in range(0, count, CHUNK)]
    return out


def chunk_name(chunk: tuple[str, str, int]) -> str:
    pilot, setup, start = chunk
    return f"{pilot}_{setup.lower()}_{start:05d}.csv.gz"


def _arm_rows(
    pilot: str, setup: str, draw: int, arm: str, frame: pd.DataFrame
) -> list[dict[str, Any]]:
    folds, repeats = ARMS[arm]
    names = laws.setup(setup).estimands
    common = {"pilot": pilot, "setup": setup, "draw": draw, "arm": arm}
    clock = time.process_time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = study.fit(setup, frame, folds=folds, repeats=repeats)
        study.require_splits(result, names, folds=folds, repeats=repeats)
    except Exception as error:
        # The run's own rule (:func:`cleverly.validation._failures.recordable`), so the pilot and
        # the property phase classify a failure alike; any other error stops the pilot.
        if not recordable(error):
            raise
        return [
            {
                **common,
                "estimand": name,
                "status": "failed",
                "error": type(error).__name__,
                "seconds": time.process_time() - clock,
            }
            for name in names
        ]
    seconds = time.process_time() - clock
    rows = []
    for name in names:
        estimate = result[name]
        low, high = (float(value) for value in estimate.ci)
        truth = laws.truth(setup, name)
        rows.append(
            {
                **common,
                "estimand": name,
                "status": "ok",
                "error": "",
                "truth": truth,
                "estimate": float(estimate.psi),
                "std_error": float(estimate.std_error),
                "ci_lower": low,
                "ci_upper": high,
                "covered": int(low <= truth <= high),
                "splits": len(result.repeats),
                "fold_redraws": int(sum(part.fold_redraws for part in result.repeats)),
                "learner_redraws": int(sum(part.learner_redraws for part in result.repeats)),
                "seconds": seconds,
            }
        )
    return rows


def fit_chunk(chunk: tuple[str, str, int], count: int, directory: str) -> float:
    """Fit one chunk's draws on every arm and write its file; returns the CPU seconds."""
    pilot, setup, start = chunk
    spec = PILOTS[pilot]
    clock = time.process_time()
    rows: list[dict[str, Any]] = []
    for draw in range(start, min(start + CHUNK, count)):
        frame = laws.sample(setup, spec.n, pilot_seed(pilot, setup, draw))
        for arm in spec.arms:
            rows += _arm_rows(pilot, setup, draw, arm, frame)
    path = Path(directory) / chunk_name(chunk)
    temporary = path.with_name(f"{path.name}.partial")
    frame = pd.DataFrame(rows).reindex(columns=list(READING_COLUMNS))
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as handle:
        frame.to_csv(handle, index=False, lineterminator="\n")
    os.replace(temporary, path)
    return time.process_time() - clock


# ---------------------------------------------------------------------------- environment


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def environment() -> dict[str, Any]:
    """The commit, the tree and the stack a stage runs on."""
    import scipy
    import sklearn

    import cleverly

    return {
        "head": _git("rev-parse", "HEAD"),
        "tree_clean": _git("status", "--porcelain") == "",
        "code": {
            "src": _git("rev-parse", "HEAD:src"),
            "tests/studies": _git("rev-parse", "HEAD:tests/studies"),
        },
        "python": platform.python_version(),
        "libraries": {
            "cleverly": cleverly.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        "cleverly_file": cleverly.__file__,
        "lock": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _guard(declared: bool) -> None:
    if not declared:
        return
    refused = refusals(False) + thread_refusals()
    if refused:
        raise SystemExit("refused:\n  " + "\n  ".join(refused))


# ------------------------------------------------------------------------------ pilot stage


def pilot(output: Path, *, jobs: int, draws: int | None = None, fresh: bool = False) -> None:
    """Fit every missing pilot chunk into ``output``; ``draws`` caps each setup for a smoke."""
    declared = draws is None
    output = outside(output, "declared" if declared else "smoke")
    _guard(declared)
    env = environment()
    stamp = output / "run.json"
    chunks_dir = output / "chunks"
    if fresh and output.exists():
        for path in (stamp, output / "done.json"):
            path.unlink(missing_ok=True)
        if chunks_dir.exists():
            for path in chunks_dir.iterdir():
                path.unlink()
    runs: list[dict[str, Any]] = []
    if stamp.exists():
        written = json.loads(stamp.read_text(encoding="utf-8"))
        if written["head"] != env["head"] or written["draws"] != draws:
            raise SystemExit(
                f"refused: {output} holds a pilot at {written['head']} (draws "
                f"{written['draws']}); this one runs at {env['head']} (draws {draws}). Pass "
                "--fresh to discard it"
            )
        runs = list(written["runs"])
    chunks_dir.mkdir(parents=True, exist_ok=True)
    todo = [chunk for chunk in pilot_chunks(draws) if not (chunks_dir / chunk_name(chunk)).exists()]
    record = {
        "slug": study.STUDY.slug,
        "stage": "pilot",
        "declared": declared,
        "draws": draws,
        "head": env["head"],
        "environment": env,
        "chunks": len(pilot_chunks(draws)),
        "runs": runs,
    }
    _write_json(stamp, record)
    started = time.time()
    print(f"pilot: {len(todo)} of {record['chunks']} chunks to fit into {chunks_dir}", flush=True)
    seconds = 0.0
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(
                fit_chunk,
                chunk,
                PILOTS[chunk[0]].draws if draws is None else min(draws, PILOTS[chunk[0]].draws),
                str(chunks_dir),
            ): chunk
            for chunk in todo
        }
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            seconds += future.result()
            if done % 10 == 0 or done == len(todo):
                print(f"pilot: {done}/{len(todo)} chunks", flush=True)
    runs.append(
        {
            "started": started,
            "wall_seconds": round(time.time() - started, 1),
            "cpu_seconds": round(seconds, 1),
            "chunks": len(todo),
        }
    )
    record["runs"] = runs
    _write_json(stamp, record)
    missing = [c for c in pilot_chunks(draws) if not (chunks_dir / chunk_name(c)).exists()]
    if missing:
        raise SystemExit(f"pilot incomplete: {len(missing)} chunks missing")
    _write_json(
        output / "done.json",
        {
            **record,
            "checkpoint": checkpoint_record(chunks_dir),
            "cpu_hours": round(sum(run["cpu_seconds"] for run in runs) / 3600.0, 3),
        },
    )
    print(f"pilot done: {output / 'done.json'}", flush=True)


def checkpoint_record(chunks_dir: Path) -> dict[str, Any]:
    """The count and the combined sha256 of the chunk files, in name order."""
    digest = hashlib.sha256()
    names = sorted(path.name for path in chunks_dir.glob("*.csv.gz"))
    for name in names:
        digest.update(name.encode())
        digest.update(hashlib.sha256((chunks_dir / name).read_bytes()).digest())
    return {"chunks": len(names), "chunks_sha256": digest.hexdigest()}


def read_pilot(directory: Path) -> pd.DataFrame:
    """Every pilot reading of a complete pilot ``directory``, in key order."""
    frames = [pd.read_csv(path) for path in sorted((directory / "chunks").glob("*.csv.gz"))]
    rows = pd.concat(frames, ignore_index=True)
    return rows.sort_values(["pilot", "setup", "draw", "arm", "estimand"], ignore_index=True)


# ------------------------------------------------------------------------- the sizing rule

Z99 = float(norm.ppf(0.995))
Z95 = float(norm.ppf(0.975))
GRAIN = 400
FAMILY_FLOOR = 0.95
MAX_REPLICATES = 12_000
#: A predicted SE ratio outside this screen is a defect suspect, not a reason to raise R.
RATIO_SCREEN = (0.95, 1.05)
#: A predicted standardized bias beyond this is a defect suspect.
BIAS_SCREEN = 0.15
#: The paired bootstrap of the pilot shifts.
PILOT_BOOTSTRAP = 2_000


@dataclass(frozen=True)
class LadderScreen:
    """The screen of an ``n500`` rung (the base design's).  Its failure share is screened at
    :data:`study.FAILURE_BOUND` with every other pilot row."""

    ratio: tuple[float, float] = (0.80, 1.20)
    bias: float = 0.25
    coverage: float = 0.90


LADDER_SCREEN = LadderScreen()
#: The chance a rung at the declared replicates clears the coverage floor (the base design's).
LADDER_PASS_FLOOR = 0.90
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(41)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def ratio_leg(rho: Any, noise: float, replicates: int) -> Any:
    """The chance that the 99% SE-ratio interval lies inside the calibration band."""
    low, high = Margins().calibration_se_ratio
    spread = rho * np.sqrt(1.0 / (2.0 * (replicates - 1)) + noise**2 / replicates)
    inside = norm.cdf((high - Z99 * spread - rho) / spread) - norm.cdf(
        (low + Z99 * spread - rho) / spread
    )
    return np.maximum(inside, 0.0)


def coverage_leg(coverage: Any, replicates: int) -> Any:
    """The chance that the 99% coverage interval lies inside the calibration band."""
    low, high = Margins().calibration_coverage
    width = np.sqrt(coverage * (1.0 - coverage) / replicates)
    inside = norm.cdf((high - Z99 * width - coverage) / width) - norm.cdf(
        (low + Z99 * width - coverage) / width
    )
    return np.maximum(inside, 0.0)


def bias_leg(bias: float, variance: float, replicates: int) -> float:
    """The chance that the 99% standardized-bias interval lies inside the margin.

    The estimate is normal about the predicted bias with the study's ``1 / R`` plus the
    prediction's ``variance``.
    """
    half = Margins().standardized_bias - Z99 / math.sqrt(replicates)
    spread = math.sqrt(1.0 / replicates + variance)
    return float(norm.cdf((half - bias) / spread) - norm.cdf((-half - bias) / spread))


@dataclass(frozen=True)
class SizedCell:
    """One calibration cell's prediction under one arm.

    Parameters
    ----------
    label : str
        The repeated label (``s2_blip_a1_l1``).
    ratio : float
        The predicted SE ratio: the committed ten-fold ratio plus the paired shift.
    ratio_sd : float
        Its uncertainty: the committed ratio's SE and the shift's bootstrap SE combined.
    noise : float
        The relative SD of the arm's reported SE in the pilot.
    bias : float
        The predicted standardized bias.
    bias_variance : float
        Its variance: the committed bias's ``1 / R`` and the shift's bootstrap variance.
    """

    label: str
    ratio: float
    ratio_sd: float
    noise: float
    bias: float
    bias_variance: float


def cell_pass(cell: SizedCell, replicates: int) -> float:
    """The chance one cell passes at ``replicates``, over its ratio's uncertainty."""
    rho = cell.ratio + cell.ratio_sd * _NODES
    coverage = norm.cdf(Z95 * rho - cell.bias) - norm.cdf(-Z95 * rho - cell.bias)
    legs = ratio_leg(rho, cell.noise, replicates) * coverage_leg(coverage, replicates)
    return float(np.sum(_WEIGHTS * legs)) * bias_leg(cell.bias, cell.bias_variance, replicates)


def family_pass(cells: Sequence[SizedCell], replicates: int) -> float:
    """The chance every cell passes: the product of the cells' chances."""
    return float(np.prod([cell_pass(cell, replicates) for cell in cells]))


def sized_replicates(cells: Sequence[SizedCell]) -> int | None:
    """The smallest multiple of :data:`GRAIN` whose family pass chance reaches the floor."""
    for replicates in range(GRAIN, MAX_REPLICATES + 1, GRAIN):
        if family_pass(cells, replicates) >= FAMILY_FLOOR:
            return replicates
    return None


def _statistics(values: np.ndarray) -> np.ndarray:
    """SE ratio, standardized bias and coverage of each arm; ``values`` ``(..., draws, 8)``."""
    out = []
    for offset in (0, 4):
        truth, estimate, error, covered = (values[..., offset + k] for k in range(4))
        sd = np.std(estimate, axis=-1, ddof=1)
        out += [
            error.mean(axis=-1) / sd,
            (estimate - truth).mean(axis=-1) / sd,
            covered.mean(axis=-1),
        ]
    return np.stack(out, axis=-1)


def paired_shifts(readings: pd.DataFrame) -> pd.DataFrame:
    """Each pilot label's paired shift of every arm against ``k10``, with bootstrap SEs.

    One row per ``(pilot, label, arm)``: the arm's and the reference's SE ratio, bias and
    coverage on the draws where both fitted, the shifts, and the paired-bootstrap SE of the
    ratio and bias shifts.  Also the arm's failure share and the relative SD of its reported SE.
    """
    keys = ["pilot", "setup", "draw", "estimand"]
    columns = ["truth", "estimate", "std_error", "covered"]
    out = []
    for (pilot_name, setup, estimand), group in readings.groupby(
        ["pilot", "setup", "estimand"], sort=True
    ):
        arms = PILOTS[str(pilot_name)].arms
        paired = REFERENCE_ARM in arms
        reference = group.loc[(group["arm"] == REFERENCE_ARM) & (group["status"] == "ok")]
        for arm in arms:
            if arm == REFERENCE_ARM:
                continue
            fitted = group.loc[group["arm"] == arm]
            ok = fitted.loc[fitted["status"] == "ok"]
            # A pilot without the reference arm reads the arm against itself; its shifts are
            # then dropped below, and only the arm's own readings stay.
            joined = ok[[*keys, *columns]].merge(
                (reference if paired else ok)[[*keys, *columns]], on=keys, suffixes=("", "_ref")
            )
            values = joined[[*columns, *(f"{c}_ref" for c in columns)]].to_numpy(dtype=float)
            point = _statistics(values)
            rng = np.random.default_rng(
                stream_seed(
                    study.STUDY, "pilot_bootstrap", str(pilot_name), str(setup), str(estimand), arm
                )
            )
            index = rng.integers(0, len(joined), (PILOT_BOOTSTRAP, len(joined)))
            boot = _statistics(values[index])
            se = ok["std_error"].to_numpy(dtype=float)
            out.append(
                {
                    "pilot": pilot_name,
                    "label": study.label_of(str(setup), str(estimand)),
                    "setup": setup,
                    "estimand": estimand,
                    "arm": arm,
                    "draws": int(fitted["draw"].nunique()),
                    "paired": len(joined),
                    "failure_share": float((fitted["status"] != "ok").mean()),
                    "noise": float(np.std(se, ddof=1) / np.mean(se)),
                    "se_ratio": float(point[0]),
                    "bias": float(point[1]),
                    "coverage": float(point[2]),
                    "reference_se_ratio": float(point[3]),
                    "reference_bias": float(point[4]),
                    "reference_coverage": float(point[5]),
                    "ratio_shift": float(point[0] - point[3]),
                    "ratio_shift_se": float(np.std(boot[:, 0] - boot[:, 3], ddof=1)),
                    "bias_shift": float(point[1] - point[4]),
                    "bias_shift_se": float(np.std(boot[:, 1] - boot[:, 4], ddof=1)),
                    "learner_redraw_share": float((ok["learner_redraws"] > 0).mean()),
                    "seconds": float(fitted.drop_duplicates("draw")["seconds"].mean()),
                }
            )
            if not paired:
                for name in _SHIFT_COLUMNS:
                    out[-1][name] = float("nan")
    return pd.DataFrame(out)


#: The columns of a shift against the reference arm, empty in a pilot without one.
_SHIFT_COLUMNS = (
    "reference_se_ratio",
    "reference_bias",
    "reference_coverage",
    "ratio_shift",
    "ratio_shift_se",
    "bias_shift",
    "bias_shift_se",
)


def committed_cells(path: Path = BASE_PROPERTIES) -> pd.DataFrame:
    """The base study's committed calibration readings of the 29 labels, by label."""
    table = pd.read_csv(path)
    table = table.loc[table["cell"].str.endswith("__correctly_specified")].copy()
    table["label"] = table["cell"].str.removesuffix("__correctly_specified")
    table = table.loc[table["label"].isin(study.CALIBRATION_LABELS)].set_index("label")
    return table.loc[list(study.CALIBRATION_LABELS)]


def sized_cells(shifts: pd.DataFrame, arm: str, committed: pd.DataFrame) -> list[SizedCell]:
    """The 29 cells of one arm, from the committed readings and the ``n2000`` shifts."""
    selected = shifts.loc[(shifts["pilot"] == "n2000") & (shifts["arm"] == arm)].set_index("label")
    cells = []
    for label in study.CALIBRATION_LABELS:
        row, base = selected.loc[label], committed.loc[label]
        base_se = (float(base["se_ratio_ci_upper"]) - float(base["se_ratio_ci_lower"])) / (2 * Z99)
        cells.append(
            SizedCell(
                label=label,
                ratio=float(base["se_ratio"]) + float(row["ratio_shift"]),
                ratio_sd=math.hypot(base_se, float(row["ratio_shift_se"])),
                noise=float(row["noise"]),
                bias=float(base["standardized_bias"]) + float(row["bias_shift"]),
                bias_variance=1.0 / float(base["replicates"]) + float(row["bias_shift_se"]) ** 2,
            )
        )
    return cells


def ladder_pass(replicates: int, coverage: float) -> float:
    """The chance a rung clears the coverage floor: the exact 99% lower end at least 0.90."""
    hits = np.arange(0, replicates + 1)
    lower = np.where(
        hits > 0, beta_quantile(0.005, np.maximum(hits, 1), replicates - hits + 1), 0.0
    )
    passing = hits[lower >= LADDER_SCREEN.coverage]
    return float(binom.sf(int(passing.min()) - 1, replicates, coverage))


def review_reasons(shifts: pd.DataFrame, cells: dict[str, list[SizedCell]]) -> list[str]:
    """Why the pilot asks for a design decision instead of a count, if it does."""
    out = []
    for kind, arm_cells in cells.items():
        for cell in arm_cells:
            if not RATIO_SCREEN[0] <= cell.ratio <= RATIO_SCREEN[1]:
                out.append(f"{kind} {cell.label}: predicted SE ratio {cell.ratio:.4f}")
            if abs(cell.bias) > BIAS_SCREEN:
                out.append(f"{kind} {cell.label}: predicted standardized bias {cell.bias:.4f}")
    for row in shifts.itertuples():
        if row.failure_share > study.FAILURE_BOUND:
            out.append(f"{row.pilot} {row.label} {row.arm}: failure share {row.failure_share:.4f}")
    for row in shifts.loc[shifts["pilot"] == "n8000"].itertuples():
        if abs(row.bias) >= LADDER_SCREEN.bias:
            out.append(f"n8000 {row.label}: standardized bias {row.bias:.4f}")
    ladder = shifts.loc[(shifts["pilot"] == "n500") & (shifts["arm"] == "r11")]
    low, high = LADDER_SCREEN.ratio
    for row in ladder.itertuples():
        if not (low < row.se_ratio < high and abs(row.bias) < LADDER_SCREEN.bias):
            out.append(f"n500 {row.label}: SE ratio {row.se_ratio:.4f}, bias {row.bias:.4f}")
        chance = ladder_pass(properties.LADDER_REPLICATES, row.coverage)
        if row.coverage < LADDER_SCREEN.coverage or chance < LADDER_PASS_FLOOR:
            out.append(f"n500 {row.label}: coverage {row.coverage:.4f} (rung chance {chance:.3f})")
    return out


def run_seconds(shifts: pd.DataFrame, replicates: dict[str, int]) -> dict[str, float]:
    """The CPU-hours of each phase of the declared run, from the pilot's seconds per fit."""
    per_draw = shifts.drop_duplicates(["pilot", "setup", "arm"]).set_index(
        ["pilot", "setup", "arm"]
    )
    seconds = {
        "primary": sum(
            study.PRIMARY_REPLICATES * float(per_draw.loc[("n2000", s, "r11"), "seconds"])
            for s in study.SETUPS
        ),
        "calibration": sum(
            replicates["repeated"] * float(per_draw.loc[("n2000", s, "r11"), "seconds"])
            for s in study.SETUPS
        ),
        "five_fold": sum(
            replicates["five_fold"] * float(per_draw.loc[("n2000", s, "k5"), "seconds"])
            for s in study.SETUPS
        ),
    }
    ladder = 0.0
    for setup in study.LADDER_SETUPS:
        small = float(per_draw.loc[("n500", setup, "r11"), "seconds"])
        middle = float(per_draw.loc[("n2000", setup, "r11"), "seconds"])
        # The n8000 pilot times ``S2`` and ``H``; ``L`` takes four times its n = 2,000 fit, a
        # conservative bound on the measured 2.2 to 2.4.
        large = (
            float(per_draw.loc[("n8000", setup, "r11"), "seconds"])
            if ("n8000", setup, "r11") in per_draw.index
            else 4.0 * middle
        )
        ladder += properties.LADDER_REPLICATES * (small + middle + large)
    seconds["ladders"] = ladder
    return {name: round(value / 3600.0, 3) for name, value in seconds.items()}


def predicted_coverage(cell: SizedCell) -> float:
    """The coverage a cell's predicted ratio and bias give a normal interval, over the ratio's
    uncertainty."""
    rho = cell.ratio + cell.ratio_sd * _NODES
    coverage = norm.cdf(Z95 * rho - cell.bias) - norm.cdf(-Z95 * rho - cell.bias)
    return float(np.sum(_WEIGHTS * coverage))


def ladder_coverages(shifts: pd.DataFrame, cells: Sequence[SizedCell]) -> dict[str, float]:
    """``rung cell -> coverage`` of every ladder rung: the ``n500`` pilot's 2 x 11 coverage at
    500, and the predicted 2 x 11 calibration coverage at 2,000 and 8,000."""
    small = shifts.loc[(shifts["pilot"] == "n500") & (shifts["arm"] == "r11")]
    small = small.set_index("label")["coverage"]
    predicted = {cell.label: predicted_coverage(cell) for cell in cells}
    out = {}
    for label in study.LADDER_LABELS:
        for size_ in study.LADDER:
            value = small.get(label, np.nan) if size_ == min(study.LADDER) else predicted[label]
            out[f"{label}__n_{size_}"] = float(value)
    return out


def ladder_family_pass(coverages: dict[str, float], replicates: int) -> float:
    """The chance every ladder rung clears the coverage floor: the product of the rungs'."""
    return float(np.prod([ladder_pass(replicates, value) for value in coverages.values()]))


def size(readings: pd.DataFrame, committed: pd.DataFrame | None = None) -> dict[str, Any]:
    """The sizing rule's result: one count for both arms, or ``"review"`` with its reasons."""
    committed = committed_cells() if committed is None else committed
    shifts = paired_shifts(readings)
    cells = {kind: sized_cells(shifts, arm, committed) for kind, arm in SIZED_ARMS.items()}
    pooled = [cell for arm_cells in cells.values() for cell in arm_cells]
    count = sized_replicates(pooled)
    reasons = review_reasons(shifts, cells)
    if count is None:
        reasons.append(f"pooled: no count up to {MAX_REPLICATES}")
    R = count if count is not None else MAX_REPLICATES
    replicates = dict.fromkeys(cells, R)
    calibration = family_pass(pooled, R)
    coverages = ladder_coverages(shifts, cells["repeated"])
    ladder = ladder_family_pass(coverages, properties.LADDER_REPLICATES)
    return {
        "rule": "review" if reasons else "sized",
        "review": reasons,
        "replicates": replicates,
        "family_pass": {
            "pooled": round(calibration, 4),
            **{kind: round(family_pass(cells[kind], R), 4) for kind in cells},
        },
        "family_pass_one_grain_less": (
            {"pooled": round(family_pass(pooled, R - GRAIN), 4)} if R > GRAIN else {}
        ),
        "ladder_pass": round(ladder, 4),
        "ladder_coverages": {name: round(value, 4) for name, value in coverages.items()},
        "designed_red_chance": round(1.0 - calibration * ladder, 4),
        "cells": {
            kind: [dataclasses.asdict(cell) for cell in arm_cells]
            for kind, arm_cells in cells.items()
        },
        "cpu_hours": run_seconds(shifts, replicates),
    }


def size_stage(inputs: Sequence[Path], output: Path, *, declared: bool = True) -> None:
    """Merge the pilot, size the run and write the three committed files into ``output``."""
    _guard(declared)
    env = environment()
    records = []
    for directory in inputs:
        done = directory / "done.json"
        if not done.exists():
            raise SystemExit(f"refused: {directory} holds no done.json; the pilot is incomplete")
        record = json.loads(done.read_text(encoding="utf-8"))
        if record["checkpoint"] != checkpoint_record(directory / "chunks"):
            raise SystemExit(f"refused: the chunks in {directory} are not the ones done.json names")
        if declared and (record["head"] != env["head"] or not record["declared"]):
            raise SystemExit(f"refused: {directory} is not a declared pilot at {env['head']}")
        records.append(record)
    readings = pd.concat([read_pilot(path) for path in inputs], ignore_index=True)
    keys = ["pilot", "setup", "draw", "arm", "estimand"]
    if readings.duplicated(keys).any():
        raise SystemExit("refused: the pilot directories overlap")
    expected = {(chunk[0], chunk[1]) for chunk in pilot_chunks()}
    held = set(zip(readings["pilot"], readings["setup"], strict=True))
    if declared and held != expected:
        raise SystemExit(f"refused: the pilot holds {sorted(held)}, not {sorted(expected)}")
    readings = readings.sort_values(keys, ignore_index=True)
    result = size(readings)
    output.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    readings.to_csv(buffer, index=False, lineterminator="\n")
    with gzip.GzipFile(output / "readings.csv.gz", "wb", mtime=0) as handle:
        handle.write(buffer.getvalue().encode("utf-8"))
    paired_shifts(readings).to_csv(output / "shifts.csv", index=False, lineterminator="\n")
    _write_json(
        output / "sizing.json",
        {
            **result,
            "head": env["head"],
            "declared": declared,
            "pilot": [
                {"head": r["head"], "checkpoint": r["checkpoint"], "cpu_hours": r["cpu_hours"]}
                for r in records
            ],
        },
    )
    print(json.dumps({k: result[k] for k in ("rule", "replicates", "family_pass", "review")}))


# ------------------------------------------------------------------------ run and decide


class RepeatedRun(ShardedRun):
    """:class:`~tests.canonical.sharded_run.ShardedRun` with a primary of five scenarios."""

    def checkpoint_files(self, replicates: int, shard: tuple[int, int] | None) -> list[Path]:
        files = properties.checkpoint_paths(shard, self.budget(replicates))
        if shard is None or shard[0] == shard[1]:
            files += [
                checkpoint_file(study.IMPLEMENTATION, "primary", scenario, replicate)
                for scenario, replicate, _ in study.primary_keys(replicates, study.PRIMARY_N)
            ]
        return files

    def main(self, argv: Sequence[str]) -> None:
        if not any(argument.startswith("--replicates") for argument in argv):
            properties.require_sized()
        super().main(argv)


RUN = RepeatedRun(study, properties, HERE)


# ------------------------------------------------------------------------------------ CLI


def main(argv: Sequence[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        raise SystemExit("usage: environment | pilot | size | run | decide (see the docstring)")
    stage, rest = arguments[0], arguments[1:]
    if stage == "environment":
        print(json.dumps(environment(), indent=1, sort_keys=True))
    elif stage == "pilot":
        parser = argparse.ArgumentParser(prog="pilot")
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
        parser.add_argument("--draws", type=int, default=None)
        parser.add_argument("--fresh", action="store_true")
        known = parser.parse_args(rest)
        pilot(known.output, jobs=known.jobs, draws=known.draws, fresh=known.fresh)
    elif stage == "size":
        parser = argparse.ArgumentParser(prog="size")
        parser.add_argument("--inputs", type=Path, nargs="+", required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--smoke", action="store_true")
        known = parser.parse_args(rest)
        size_stage(known.inputs, known.output, declared=not known.smoke)
    elif stage == "run":
        if not any(argument.startswith("--shard") for argument in rest):
            raise SystemExit("refused: run takes --shard i/k")
        RUN.main(rest)
    elif stage == "decide":
        if not any(argument.startswith("--merge") for argument in rest):
            raise SystemExit("refused: decide takes --merge D1 ... Dk")
        RUN.main(rest)
    else:
        raise SystemExit(f"unknown stage {stage!r}")


if __name__ == "__main__":
    main()
