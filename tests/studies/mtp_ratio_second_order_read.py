"""The declared readings of the ``mtp-ratio-second-order`` study (Fix-18, law H).

usage (from the cleverly-tmle root)::

    python -m tests.studies.mtp_ratio_second_order_read pilot DIR COMMIT [PHASE]
    python -m tests.studies.mtp_ratio_second_order_read remedy PILOT_DIR REMEDY_DIR \
        H1H3_COMMIT COMMIT [PHASE]
    python -m tests.studies.mtp_ratio_second_order_read full DIR COMMIT \
        R123_2000 R123_8000 R45_2000 R45_8000

``PHASE`` is ``pilot`` (the default) or ``repilot``, the pilot re-run on the grouped harness.
``COMMIT`` is the cleverly-tmle commit (or a prefix of it) every line must have been written at.

``DIR`` holds the run's JSON lines, ``<arm>_n<N>*.jsonl`` (one file per lane or one per arm;
the reader pools them).  It refuses a line of another arm, size or phase, a replicate seen
twice, a line written at another commit, two paired arms fitted on different frames, and a
replicate set other than ``0..R-1``: 50 in the pilot, and in the full run the
declared R of the arm pair (H1, H2, H3 or H4, H5) at that size.  The readings are declared in
``rows/Fix-18/default-change-plan.md``, "Law H", and ``rows/Fix-18/lawh-study.md`` before any
full-run draw; this module is their only implementation, so the decision is read by code.

**Per arm, size and contrast** (``up`` and ``scale`` against ``natural``): with ``psi_hat`` the
estimate, ``D0`` the exact contrast EIF on the draw's frame, ``R = psi_hat - psi - P_n D0`` and
``V`` the variance of ``psi_hat`` over draws:

- ``var_R``: ``Var(R) / V``; ``net``: ``(Var(R) + 2 Cov(P_n D0, R)) / V``;
- ``curve``: the median over draws of the fitted curve's variance over ``var(D0)`` on the frame;
- ``se_ratio``: mean SE over ``sqrt(V)``, with its 99% bootstrap interval;
- ``coverage`` of the Wald 95% interval, with its 99% Clopper-Pearson interval;
- ``efficiency``: ``n V / var(D0)``, ``var(D0)`` the mean over draws of its row variance.

**Oracle stop** (Stage 4's check 0).  H3 and H5, at each size and contrast, need
``var_R <= 0.03`` and ``|mean R| / sqrt(V) <= 0.05``; their SE-ratio interval is reported.  If
any fails, nothing is read, and the oracle is diagnosed and reported to Eric before any rerun.

**Readings** of a candidate X against its oracle O (H2 against H3; H4 against H5) at the same
size, on both contrasts, paired by draw, with ``DELTA = 0.05``:

1. ``net(X) - net(O) <= DELTA`` at both sizes (a guard: it has no power against the old default,
   whose ``net`` sits below the oracle's; on H4 at 2,000 it is reported);
2. ``var_R(X, 2,000) / var_R(X, 8,000) >= 2`` with the 99% bootstrap lower bound above 1, or
   ``var_R(X, 8,000)`` within 0.005 of ``var_R(O, 8,000)`` (H2; reported on H4);
3. ``|curve(X) - curve(O)| <= 0.05`` and X's SE-ratio interval holds 1, at 8,000 (at 2,000 both
   are reported: the plan's rev 3 decision, set after the design review's H2 probes, disclosed
   there);
4. ``|efficiency(X) - efficiency(O)| <= 0.10`` at 8,000 (a guard, like 1);
5. (H2 only) against H1 and H3, paired: ``|net(H2) - net(H3)| - |net(H1) - net(H3)| <= 0.02``
   (H2 no farther from the oracle than the old default); the 99%
   bootstrap upper bound of ``|se_ratio(H2) - se_ratio(H3)| - |se_ratio(H1) - se_ratio(H3)|``
   at most 0.02; and ``coverage(H2) >= coverage(H1) - 0.02``; at both sizes;
6. reported only: ``var_R(X) - var_R(O)`` at 8,000 (Stage 4's check 1), coverage with its
   interval, ``ratio_max``, the ratio's effective sample size, and the median weight of the dose
   candidates in the node-2 ensembles of H1, H2 and H4.

Reading 3 at 8,000 and reading 2 are the gated readings that detect the old default's defect;
1 and 4 guard against a remedy that adds variance, and 5 holds the remedy no worse than the old
default.  Each bootstrap has its own seed offset.

**Decision.**  The default change goes ahead when every gated reading passes: on H2, 1 at both
sizes, 2, 3 and 4 at 8,000, and 5 at both sizes; on H4, 1, 3 and 4 at 8,000.  The rest are
reported.  A failure is written up and returned to Eric, not rerun.

**Pilot** (50 draws of H1 and H3 at each size).  Reading 3 gates at 8,000 only, so the law sees
the defect when the old default would fail reading 3's curve there with power at least 0.90:
for some contrast, ``|curve(H1) - curve(H3)|`` at 8,000 less its pilot bootstrap SD exceeds
:data:`CURVE_MARGIN` by :data:`DETECTOR_Z` full-run SDs (the pilot SD rescaled from 50 draws to
the R sized for H1-H3 at 8,000, or 1,600 if none is).  A law that does not is redesigned once
and re-piloted.  Reported: the 2,000 check of rev 5 (``scale`` curve gap at least 0.08), H1's
SE-ratio interval at 8,000, H1's remainder rate ratio, and H3's check 0.  The pilot then sizes
the full run (:func:`size`): each arm pair and size gets the smallest R of 400, 800, 1,200 and
1,600 at which each of its margin readings passes with probability at least 0.95 under a working
remedy (:func:`predict`), with the noise ratio measured at that size.
"""

from __future__ import annotations

import json
import sys
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta, norm

from tests.studies.mtp_ratio_second_order_run import NODE2_WIDTH as NODE2_PLAIN_WIDTH
from tests.studies.mtp_ratio_second_order_run import SIZES

CONTRASTS = ("up", "scale")
DELTA = 0.05
CURVE_MARGIN = 0.05
RATE_FLOOR = 2.0
RATE_ESCAPE = 0.005
EFFICIENCY_MARGIN = 0.10
COMPARATIVE_MARGIN = 0.02
STAGE4_MARGIN = 0.02
PILOT_GAP = 0.08
#: One-sided z of the 0.90 power the pilot's 8,000 detector asks of reading 3's curve on H1.
DETECTOR_Z = 1.2815515655446004
BOOTSTRAP = 2_000
BOOTSTRAP_SEED = 20261128
Z95 = 1.959963984540054
PILOT_R = 50
#: The candidate R of each arm pair and size, smallest first (:func:`predict`).
R_LADDER = (400, 800, 1_200, 1_600)
SIZING_TARGET = 0.95
#: The remedy pilot's 50-draw SD is raised so that it falls short of the full run's SD no more
#: than one time in five (design review round 6, S1).  On the matched law's X-minus-O pairs (4b
#: against 4g at 2,000, 4a against 4e at 8,000) each of the 8 disjoint 50-draw blocks' bootstrap
#: SD, times ``sqrt(50 / 400)``, was divided by the 400-draw SD; the factor is the larger of 1
#: over the 20th percentile of all 48 ratios (1.147) and 1 over that of the cell's 8
#: (``rows/Fix-18/lawh/matched_constants.py``, "remedy inflation").  Curve at 8,000 reads low
#: (block mean 0.81), so its factor is the largest.
REMEDY_INFLATION: dict[tuple[str, int], float] = {
    ("net", 2_000): 1.174,
    ("curve", 2_000): 1.147,
    ("efficiency", 2_000): 1.147,
    ("net", 8_000): 1.147,
    ("curve", 8_000): 1.319,
    ("efficiency", 8_000): 1.147,
}
#: H4-H5's own matched analogue (4c against 1b at 2,000) is noisier in net and efficiency: its
#: cell factors (1.410, 1.275) hold at both sizes where larger (round 6 verification, V1).
REMEDY_INFLATION_H45: dict[tuple[str, int], float] = {
    **REMEDY_INFLATION,
    ("net", 2_000): 1.410,
    ("net", 8_000): 1.410,
    ("efficiency", 2_000): 1.275,
    ("efficiency", 8_000): 1.275,
}
#: The remedy pilot stops the study when a gated reading's pilot value is past its margin by
#: more than this many pilot bootstrap SDs on both contrasts (design review round 6, S2).
STOP_SDS = 2.0
#: Monte Carlo draws of reading 5's folded statistic in :func:`predict`.
FIVE_DRAWS = 200_000
#: Stage 4's check 0, the oracle stop: an oracle arm outside it stops the reading.
ORACLE_VAR_R = 0.03
ORACLE_MEAN_R = 0.05

#: The matched (continuous) law's constants of the sizing rule, from Stage 2, 3 and 4's 400
#: paired draws of ``scale at 2`` through this module's statistics (plans repo,
#: ``rows/Fix-18/lawh/matched_constants.py``).  ``gap``: the targeted candidate minus its oracle
#: (4b - 4g at 2,000, 4a - 4e at 8,000; ``five``: reading 5's statistic with Stage 2/3 as H1;
#: ``net H4``: 4c - Stage 1b).  ``sd``: the paired bootstrap SD of that difference at R = 400.
#: ``pilot sd``: the bootstrap SD of H1 - O (Stage 2 - 4g, Stage 3 - 4e) on a 50-draw block,
#: averaged over the 8 disjoint blocks: the analogue of law H's pilot, whose own SD over this one
#: gives the noise ratio.
MATCHED: dict[str, float] = {
    "gap net 2000": -0.00669,
    "sd net 2000": 0.02420,
    "gap curve 2000": -0.01922,
    "sd curve 2000": 0.01210,
    "gap five 2000": -0.09312,
    "sd five 2000": 0.02944,
    "gap net 8000": -0.00845,
    "sd net 8000": 0.01334,
    "gap curve 8000": 0.00465,
    "sd curve 8000": 0.00774,
    "gap efficiency 8000": -0.00883,
    "sd efficiency 8000": 0.01377,
    "gap five 8000": -0.02231,
    "sd five 8000": 0.01966,
    "gap net H4": 0.03252,
    "sd net H4": 0.02239,
    "pilot sd net 2000": 0.09085,
    "pilot sd curve 2000": 0.03216,
    "pilot sd efficiency 2000": 0.07265,
    "pilot sd net 8000": 0.07795,
    "pilot sd curve 8000": 0.01384,
    "pilot sd efficiency 8000": 0.07276,
}


# ---------------------------------------------------------------------------- loading


def load(
    directory: Path, phase: str, arm: str, n: int, total: int, commit: str
) -> dict[int, dict[str, Any]]:
    """Every replicate of an arm at a size in a phase, keyed by replicate.

    Refuses a line of another arm, size or phase, a line written at another cleverly-tmle commit
    (a prefix of the full hash is enough), a replicate seen twice, and a replicate set other than
    ``range(total)``, so a lost lane cannot shrink R silently.
    """
    rows: dict[int, dict[str, Any]] = {}
    for path in sorted(directory.glob(f"{arm}_n{n}*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (row["arm"], row["n"], row["phase"]) != (arm, n, phase):
                raise SystemExit(f"{path}: a line of {row['arm']}, n = {row['n']}, {row['phase']}")
            if len(commit) < 7 or not str(row.get("commit", "")).startswith(commit):
                raise SystemExit(f"{path}: a line written at {row.get('commit')}, not {commit}")
            if row.get("commit") == "unknown":
                raise SystemExit(f"{path}: a line written outside a git checkout")
            if row["replicate"] in rows:
                raise SystemExit(f"{path}: replicate {row['replicate']} of {arm} seen twice")
            rows[row["replicate"]] = row
    if set(rows) != set(range(total)):
        missing = sorted(set(range(total)) - set(rows))[:5]
        extra = sorted(set(rows) - set(range(total)))[:5]
        raise SystemExit(
            f"{arm} at n = {n}: not replicates 0..{total - 1} (missing {missing}, extra {extra})"
        )
    return rows


def same_frames(x: dict[int, Any], o: dict[int, Any], tag: str) -> None:
    """Refuse two arms whose replicate ``r`` was not fitted on the same frame: on one frame
    ``P_n D0`` and ``var(D0)`` are the same numbers."""
    for rep in set(x) & set(o):
        for label in CONTRASTS:
            a, b = x[rep]["contrasts"][label], o[rep]["contrasts"][label]
            if abs(a["pn_d0"] - b["pn_d0"]) > 1e-12 or abs(a["var_d0"] - b["var_d0"]) > 1e-12:
                raise SystemExit(f"{tag}: replicate {rep} was fitted on different frames")


# ---------------------------------------------------------------------------- statistics


def _fields(rows: list[dict[str, Any]], label: str) -> dict[str, np.ndarray]:
    keys = ("estimate", "se", "truth", "curve_var", "pn_d0", "var_d0", "ratio_max", "ratio_ess")
    return {k: np.array([r["contrasts"][label][k] for r in rows], dtype=float) for k in keys}


def stats_of(g: dict[str, np.ndarray], n: int) -> dict[str, float]:
    """The per-arm statistics of the module docstring, from per-draw fields."""
    est, se, truth = g["estimate"], g["se"], g["truth"][0]
    big_v = float(est.var(ddof=1))
    if not big_v > 0.0:  # a bootstrap resample of a smoke's few draws can repeat one draw
        big_v = float("nan")
    remainder = est - truth - g["pn_d0"]
    var_r = float(remainder.var(ddof=1))
    cov = float(np.cov(g["pn_d0"], remainder)[0, 1])
    covered = np.abs(est - truth) <= Z95 * se
    return {
        "draws": float(len(est)),
        "var_R": var_r / big_v,
        "net": (var_r + 2.0 * cov) / big_v,
        "mean_R": float(remainder.mean()) / np.sqrt(big_v),
        "curve": float(np.median(g["curve_var"] / g["var_d0"])),
        "se_ratio": float(se.mean()) / np.sqrt(big_v),
        "coverage": float(covered.mean()),
        "efficiency": n * big_v / float(g["var_d0"].mean()),
        "ratio_max": float(g["ratio_max"].max()),
        "ratio_ess": float(np.median(g["ratio_ess"])),
    }


def clopper_pearson(k: int, m: int, level: float = 0.99) -> tuple[float, float]:
    tail = 0.5 * (1.0 - level)
    low = float(beta.ppf(tail, k, m - k + 1)) if k > 0 else 0.0
    high = float(beta.ppf(1.0 - tail, k + 1, m - k)) if k < m else 1.0
    return low, high


def bootstrap(
    columns: list[dict[str, np.ndarray]], statistic: Callable[..., float], seed_offset: int = 0
) -> np.ndarray:
    """The statistic on ``BOOTSTRAP`` resamples of the draws, every arm resampled together."""
    rng = np.random.default_rng(BOOTSTRAP_SEED + seed_offset)
    m = len(next(iter(columns[0].values())))
    out = np.empty(BOOTSTRAP)
    for b in range(BOOTSTRAP):
        index = rng.integers(0, m, m)
        out[b] = statistic(*({k: v[index] for k, v in g.items()} for g in columns))
    return out


def _se_ratio(g: dict[str, np.ndarray]) -> float:
    return float(g["se"].mean() / g["estimate"].std(ddof=1))


def _offset(tag: str) -> int:
    """A bootstrap seed offset of its own for every reading."""
    return zlib.crc32(tag.encode())


def se_interval(g: dict[str, np.ndarray], tag: str) -> tuple[float, float]:
    low, high = np.nanpercentile(bootstrap([g], _se_ratio, _offset(tag)), [0.5, 99.5])
    return float(low), float(high)


def oracle_stop(g: dict[str, np.ndarray], n: int, tag: str) -> dict[str, Any]:
    """Stage 4's check 0 on an oracle arm; outside it the reading stops and reads nothing, and the
    oracle is diagnosed and reported to Eric before anything is rerun."""
    s = stats_of(g, n)
    interval = se_interval(g, f"oracle {tag}")
    # The SE interval is reported, not gated: a 99% interval on H3 and H5, which correlate at
    # 0.999, would stop a correct oracle 3 to 6% of the time (design review round 2, S3).
    ok = s["var_R"] <= ORACLE_VAR_R and abs(s["mean_R"]) <= ORACLE_MEAN_R
    return {"ok": ok, "var_R": s["var_R"], "mean_R": s["mean_R"], "se_ratio_99": interval}


def _candidate_weight(rows: list[dict[str, Any]]) -> float | None:
    """The median, over draws and the moving plans' node-2 fits, of the dose candidates' weight.

    The natural plan's node-2 ensemble (width 6, no step columns) has nothing to learn and is
    left out.
    """
    weights = [
        sum(
            w
            for name, w in zip(fit["names"], fit["weights"], strict=True)
            if name.startswith("dose_second_order")
        )
        for row in rows
        for fit in row.get("node2_ensembles", [])
        if fit["width"] > NODE2_PLAIN_WIDTH  # the moving plans' designs carry step columns
    ]
    return float(np.median(weights)) if weights else None


# ---------------------------------------------------------------------------- the readings


def readings(directory: Path, counts: dict[tuple[str, int], int], commit: str) -> dict[str, Any]:
    """Every declared reading of the full run, and the decision.

    ``counts[(pair, n)]`` is the declared R of the pair ``"H123"`` (H1, H2, H3) or ``"H45"`` at
    size ``n``.
    """
    group = {"H1": "H123", "H2": "H123", "H3": "H123", "H4": "H45", "H5": "H45"}
    data = {
        (arm, n): load(directory, "full", arm, n, counts[(group[arm], n)], commit)
        for arm in group
        for n in SIZES
    }
    for n in SIZES:
        for arm, other in (("H1", "H3"), ("H2", "H3"), ("H4", "H5"), ("H5", "H3")):
            same_frames(data[(arm, n)], data[(other, n)], f"{arm}/{other} n={n}")
    out: dict[str, Any] = {"oracle stop": {}, "pass": {}, "values": {}}
    for arm in ("H3", "H5"):
        for n in SIZES:
            for label in CONTRASTS:
                rows = [data[(arm, n)][r] for r in sorted(data[(arm, n)])]
                check = oracle_stop(_fields(rows, label), n, f"{arm} {label} n={n}")
                out["oracle stop"][f"{arm} {label} n={n}"] = check
    if not all(c["ok"] for c in out["oracle stop"].values()):
        out["decision"] = None
        out["stopped"] = "an oracle arm failed check 0: diagnose; no reading is read"
        return out

    def record(key: str, value: Any, ok: bool | None) -> None:
        """A reading; ``ok`` is ``None`` for a reported value, which no decision reads."""
        out["values"][key] = value
        if ok is not None:
            out["pass"][key] = bool(ok)

    for arm in ("H1", "H2", "H4"):
        for n in SIZES:
            rows = list(data[(arm, n)].values())
            record(f"6 {arm} n={n} median dose-candidate weight", _candidate_weight(rows), None)
    for x_arm, o_arm in (("H2", "H3"), ("H4", "H5")):
        for label in CONTRASTS:
            var_r: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
            for n in SIZES:
                x, o = data[(x_arm, n)], data[(o_arm, n)]
                reps = sorted(x)
                gx = _fields([x[r] for r in reps], label)
                go = _fields([o[r] for r in reps], label)
                sx, so = stats_of(gx, n), stats_of(go, n)
                var_r[n] = (gx, go)
                tag = f"{x_arm}/{o_arm} {label} n={n}"
                record(f"{tag} stats", {"X": sx, "O": so}, None)
                # Reading 1 gates H2 at both sizes and H4 at 8,000; reading 3 gates at 8,000
                # only (plan rev 3, "Decision"), and is reported at 2,000.
                gated = x_arm == "H2" or n == SIZES[-1]
                at_large = n == SIZES[-1]
                note = "" if at_large else " (reported)"
                record(
                    f"1 {tag} net(X)-net(O)" + ("" if gated else " (reported)"),
                    sx["net"] - so["net"],
                    sx["net"] - so["net"] <= DELTA if gated else None,
                )
                curve_gap = abs(sx["curve"] - so["curve"])
                record(
                    f"3 {tag} |curve(X)-curve(O)|" + note,
                    curve_gap,
                    curve_gap <= CURVE_MARGIN if at_large else None,
                )
                interval = se_interval(gx, tag)
                record(
                    f"3 {tag} SE ratio 99%" + note,
                    interval,
                    interval[0] <= 1.0 <= interval[1] if at_large else None,
                )
                k = round(sx["coverage"] * sx["draws"])
                record(
                    f"6 {tag} coverage(X) 99%",
                    (sx["coverage"], clopper_pearson(k, int(sx["draws"]))),
                    None,
                )
                if n == SIZES[-1]:
                    gap = sx["efficiency"] - so["efficiency"]
                    record(
                        f"4 {tag} efficiency(X)-efficiency(O)", gap, abs(gap) <= EFFICIENCY_MARGIN
                    )
                    record(
                        f"6 {tag} var_R(X)-var_R(O) (Stage 4 check 1)",
                        sx["var_R"] - so["var_R"],
                        None,
                    )
            small, large = var_r[SIZES[0]][0], var_r[SIZES[-1]][0]
            ratio = stats_of(small, SIZES[0])["var_R"] / stats_of(large, SIZES[-1])["var_R"]
            tag = f"{x_arm} {label} rate"
            boot_small = bootstrap(
                [small], lambda g: stats_of(g, SIZES[0])["var_R"], _offset(tag + " small")
            )
            boot_large = bootstrap(
                [large], lambda g: stats_of(g, SIZES[-1])["var_R"], _offset(tag + " large")
            )
            lower = float(np.nanpercentile(boot_small / boot_large, 0.5))
            escape = (
                abs(
                    stats_of(large, SIZES[-1])["var_R"]
                    - stats_of(var_r[SIZES[-1]][1], SIZES[-1])["var_R"]
                )
                <= RATE_ESCAPE
            )
            if x_arm == "H2":
                record(
                    f"2 {tag}",
                    (ratio, lower, escape),
                    (ratio >= RATE_FLOOR and lower > 1.0) or escape,
                )
            else:
                record(f"2 {tag} (reported)", (ratio, lower, escape), None)
    for label in CONTRASTS:
        for n in SIZES:
            h1, h2, h3 = data[("H1", n)], data[("H2", n)], data[("H3", n)]
            reps = sorted(h2)
            g1, g2, g3 = (_fields([d[r] for r in reps], label) for d in (h1, h2, h3))
            s1, s2, s3 = stats_of(g1, n), stats_of(g2, n), stats_of(g3, n)
            tag = f"H2/H1 {label} n={n}"
            # The old default's net can sit below the oracle's (Cov(P_n D0, R) < 0), so H2 is held
            # no farther from the oracle than H1, the form of the SE-ratio part below (design
            # reviews B1 and round 2 S1); reading 1 guards an excess over the oracle.
            farther = abs(s2["net"] - s3["net"]) - abs(s1["net"] - s3["net"])
            record(
                f"5 {tag} |net(H2)-net(H3)|-|net(H1)-net(H3)|",
                farther,
                farther <= COMPARATIVE_MARGIN,
            )

            def closer(
                a: dict[str, np.ndarray], b: dict[str, np.ndarray], c: dict[str, np.ndarray]
            ) -> float:
                return abs(_se_ratio(b) - _se_ratio(c)) - abs(_se_ratio(a) - _se_ratio(c))

            upper = float(np.nanpercentile(bootstrap([g1, g2, g3], closer, _offset(tag)), 99.5))
            record(f"5 {tag} SE-ratio distance upper 99%", upper, upper <= COMPARATIVE_MARGIN)
            record(
                f"5 {tag} coverage(H2)-coverage(H1)",
                s2["coverage"] - s1["coverage"],
                s2["coverage"] >= s1["coverage"] - COMPARATIVE_MARGIN,
            )
    # Every gated reading recorded above is one the decision needs: on H2, 1 and 5 at both
    # sizes, 2, and 3 and 4 at 8,000; on H4, 1, 3 and 4 at 8,000.
    out["decision"] = all(out["pass"].values())
    return out


# ---------------------------------------------------------------------------- the pilot


def _two_sided(margin: float, gap: float, sd: float) -> float:
    return float(norm.cdf((margin - gap) / sd) - norm.cdf((-margin - gap) / sd))


def predict(
    ratios: dict[tuple[str, int], float],
    r: int,
    old_gap: dict[int, float] | None = None,
    remedy_sd: dict[tuple[str, int], float] | None = None,
    pair: str = "H123",
) -> dict[str, float]:
    """Predicted pass probability of each margin reading at ``r`` draws.

    A working remedy is X as the targeted candidate was on the matched law: its gaps and paired
    noise at R = 400 come from :data:`MATCHED`, the noise scaled by ``sqrt(400 / r)`` and by
    ``ratios[(statistic, n)]``, law H's pilot SD over the matched pilot analogue's at that size,
    floored at 1 so a pilot that happens to look quiet cannot shrink R.  ``up`` is predicted as
    ``scale``, the only contrast of the matched law.  Reading 2 is not sized: on the matched law
    its ratio was 3.8 against a floor of 2.  The SE-ratio intervals are fixed-level 99% tests
    whose false-fail rate does not move with R, so they are not sized either.

    Reading 5's statistic ``|u| - |v|``, with ``u = net(X) - net(O)`` and
    ``v = net(H1) - net(O)``, is folded, so it is simulated rather than read off a normal:
    ``u`` is normal at the matched gap with the matched X-minus-O noise, and ``v`` normal at a
    distance ``D`` with the pilot analogue's H1-minus-O noise rescaled from 50 draws to ``r``,
    the two independent.  ``D`` is ``old_gap[n]``, the pilot's one-SD lower bound on
    ``|net(H1) - net(H3)|`` (:func:`pilot`), or 0 without it.  The pass probability rises with
    ``D``, so a bound of 0 sizes as if the old default sat at the oracle's ``net``.

    With ``remedy_sd`` (:func:`remedy_pilot`), X's paired noise is measured, not stood in for by
    H1's: ``remedy_sd[(statistic, n)]`` is the 50-draw bootstrap SD of X minus O, and the noise
    at ``r`` is it times :data:`REMEDY_INFLATION` and ``sqrt(50 / r)``, floored at the matched
    law's.  ``v`` in reading 5 keeps H1's noise from ``ratios``.
    """
    scale = np.sqrt(400.0 / r)
    m = MATCHED

    def sd(key: str, stat: str, n: int) -> float:
        floor = m[f"sd {key}"] * scale
        if remedy_sd is not None:
            inflation = REMEDY_INFLATION_H45 if pair == "H45" else REMEDY_INFLATION
            measured = remedy_sd[(stat, n)] * inflation[(stat, n)] * np.sqrt(PILOT_R / r)
            return float(max(measured, floor))
        return floor * max(ratios[(stat, n)], 1.0)

    def above(margin: float, gap: str, key: str, stat: str, n: int) -> float:
        return float(norm.cdf((margin - m[gap]) / sd(key, stat, n)))

    def five(n: int) -> float:
        rng = np.random.default_rng(BOOTSTRAP_SEED + n)
        u = rng.normal(m[f"gap net {n}"], sd(f"net {n}", "net", n), FIVE_DRAWS)
        spread = m[f"pilot sd net {n}"] * max(ratios[("net", n)], 1.0) * np.sqrt(PILOT_R / r)
        z = rng.normal(0.0, 1.0, FIVE_DRAWS)
        d = 0.0 if old_gap is None else old_gap[n]
        return float(np.mean(np.abs(u) - np.abs(d + spread * z) <= COMPARATIVE_MARGIN))

    return {
        "1 H2 n=2000": above(DELTA, "gap net 2000", "net 2000", "net", 2_000),
        "1 H2 n=8000": above(DELTA, "gap net 8000", "net 8000", "net", 8_000),
        "3 curve n=2000": _two_sided(
            CURVE_MARGIN, m["gap curve 2000"], sd("curve 2000", "curve", 2_000)
        ),
        "3 curve n=8000": _two_sided(
            CURVE_MARGIN, m["gap curve 8000"], sd("curve 8000", "curve", 8_000)
        ),
        "4 efficiency n=8000": _two_sided(
            EFFICIENCY_MARGIN,
            m["gap efficiency 8000"],
            sd("efficiency 8000", "efficiency", 8_000),
        ),
        "5 net n=2000": five(2_000),
        "5 net n=8000": five(8_000),
        "1 H4 n=2000": above(DELTA, "gap net H4", "net H4", "net", 2_000),
        "1 H4 n=8000": above(DELTA, "gap net H4", "net 8000", "net", 8_000),
    }


#: The readings each arm pair and size is sized on.
SIZED_ON: dict[tuple[str, int], tuple[str, ...]] = {
    ("H123", 2_000): ("1 H2 n=2000", "5 net n=2000"),
    ("H123", 8_000): ("1 H2 n=8000", "3 curve n=8000", "4 efficiency n=8000", "5 net n=8000"),
    # Nothing of H4 is gated at 2,000, so it runs at the ladder's floor.
    ("H45", 2_000): (),
    ("H45", 8_000): ("1 H4 n=8000", "3 curve n=8000", "4 efficiency n=8000"),
}


def size(
    ratios: dict[tuple[str, int], float],
    old_gap: dict[int, float] | None = None,
    remedy_sd: dict[str, dict[tuple[str, int], float]] | None = None,
) -> dict[str, Any]:
    """The smallest R of :data:`R_LADDER` at which every sized reading of a pair and size passes
    with probability at least :data:`SIZING_TARGET`, or ``None`` when even the last does not.
    ``remedy_sd[pair]`` is that pair's measured X-minus-O noise (:func:`predict`)."""
    chosen: dict[str, Any] = {}
    for (pair, n), keys in SIZED_ON.items():
        pick = None
        for r in R_LADDER:
            p = predict(ratios, r, old_gap, None if remedy_sd is None else remedy_sd[pair], pair)
            if all(p[k] >= SIZING_TARGET for k in keys):
                pick = r
                break
        chosen[f"{pair} n={n}"] = pick
    return chosen


def pilot(directory: Path, commit: str, phase: str = "pilot") -> dict[str, Any]:
    """The pilot's reading: whether the law sees the defect, H3's check 0, and the sizing."""
    out: dict[str, Any] = {}
    ratios: dict[tuple[str, int], float] = {}
    old_gap: dict[int, float] = {}
    detector: dict[str, tuple[float, float]] = {}
    small: dict[int, dict[str, Any]] = {}
    for n in SIZES:
        h1 = load(directory, phase, "H1", n, PILOT_R, commit)
        h3 = load(directory, phase, "H3", n, PILOT_R, commit)
        reps = sorted(h1)
        same_frames(h1, h3, f"pilot n={n}")
        if n == SIZES[0]:
            small = h1
        for label in CONTRASTS:
            g1 = _fields([h1[r] for r in reps], label)
            g3 = _fields([h3[r] for r in reps], label)
            s1, s3 = stats_of(g1, n), stats_of(g3, n)
            tag = f"{label} n={n}"
            out[tag] = {
                "H1": s1,
                "H3": s3,
                "curve gap": s3["curve"] - s1["curve"],
                "H3 check 0 (reported)": oracle_stop(g3, n, f"pilot H3 {tag}"),
            }
            # A lower bound on |net(H1) - net(H3)|: the estimate less one bootstrap SD, at least
            # 0, the smaller of the two contrasts', so the pilot credits reading 5 with no more
            # slack than it shows.
            distance = bootstrap(
                [g1, g3],
                lambda a, b, n=n: stats_of(a, n)["net"] - stats_of(b, n)["net"],
                _offset(f"pilot old gap {label} {n}"),
            )
            bound = max(0.0, abs(s1["net"] - s3["net"]) - float(np.nanstd(distance, ddof=1)))
            old_gap[n] = min(old_gap.get(n, np.inf), bound)
            if n == SIZES[-1]:
                curve_diff = bootstrap(
                    [g1, g3],
                    lambda a, b, n=n: stats_of(a, n)["curve"] - stats_of(b, n)["curve"],
                    _offset(f"pilot detector {label}"),
                )
                detector[label] = (
                    abs(s1["curve"] - s3["curve"]),
                    float(np.nanstd(curve_diff, ddof=1)),
                )
                out[tag]["H1 SE ratio 99% (reported)"] = se_interval(g1, f"pilot H1 {tag}")
                rows_small = [small[r] for r in sorted(small)]
                out[tag]["H1 rate ratio (reported)"] = (
                    stats_of(_fields(rows_small, label), SIZES[0])["var_R"] / s1["var_R"]
                )
            if label == "scale":
                if n == SIZES[0]:
                    out["2000 scale curve gap >= 0.08 (rev 5 check, reported)"] = (
                        s3["curve"] - s1["curve"] >= PILOT_GAP
                    )
                for stat in ("net", "curve", "efficiency"):
                    boot = bootstrap(
                        [g1, g3],
                        lambda a, b, k=stat, n=n: stats_of(a, n)[k] - stats_of(b, n)[k],
                        _offset(f"pilot {stat} {n}"),
                    )
                    ratios[(stat, n)] = (
                        float(np.nanstd(boot, ddof=1)) / MATCHED[f"pilot sd {stat} {n}"]
                    )
    out["noise ratio"] = {f"{k} n={n}": v for (k, n), v in ratios.items()}
    out["old default's net distance, lower bound"] = old_gap
    out["prediction at 400"] = predict(ratios, 400, old_gap)
    out["R"] = size(ratios, old_gap)
    r_large = out["R"][f"H123 n={SIZES[-1]}"] or R_LADDER[-1]
    margins = {
        label: gap - sd - CURVE_MARGIN - DETECTOR_Z * sd * np.sqrt(PILOT_R / r_large)
        for label, (gap, sd) in detector.items()
    }
    out["8000 detector: lower gap less the margin and the power allowance"] = margins
    out["sees the defect"] = max(margins.values()) > 0.0
    return out


def _remedy_stop(
    pair: str, n: int, label: str, g: dict[str, dict[str, np.ndarray]]
) -> dict[str, tuple[float, float]]:
    """Each gated margin reading of ``pair`` at ``n`` on the remedy pilot, as (its excess over
    the margin, the excess's 50-draw bootstrap SD); ``g`` holds H1, X and O."""
    x, o = ("H2", "H3") if pair == "H123" else ("H4", "H5")

    def excess(stat: str) -> Callable[..., float]:
        def f(
            a: dict[str, np.ndarray], b: dict[str, np.ndarray], c: dict[str, np.ndarray]
        ) -> float:
            sa, sb, sc = stats_of(a, n), stats_of(b, n), stats_of(c, n)
            if stat == "1":
                return sb["net"] - sc["net"] - DELTA
            if stat == "3":
                return abs(sb["curve"] - sc["curve"]) - CURVE_MARGIN
            if stat == "4":
                return abs(sb["efficiency"] - sc["efficiency"]) - EFFICIENCY_MARGIN
            return abs(sb["net"] - sc["net"]) - abs(sa["net"] - sc["net"]) - COMPARATIVE_MARGIN

        return f

    keys = {k.split(" ")[0] for k in SIZED_ON[(pair, n)]}
    out: dict[str, tuple[float, float]] = {}
    for stat in sorted(keys):
        f = excess(stat)
        cols = [g["H1"], g[x], g[o]]
        boot = bootstrap(cols, f, _offset(f"remedy stop {pair} {stat} {label} {n}"))
        out[stat] = (f(*cols), float(np.nanstd(boot, ddof=1)))
    return out


def remedy_pilot(
    pilot_dir: Path, remedy_dir: Path, old_commit: str, commit: str, phase: str = "pilot"
) -> dict[str, Any]:
    """Size the full run on the remedy's own noise: 50 pilot draws of H2, H4 and H5 at each size
    (``remedy_dir``, lines at ``commit``) with the H1 and H3 pilot (``pilot_dir``, lines at
    ``old_commit``), on the same frames.

    The sizing is :func:`size` with ``remedy_sd``: for each pair (H2 against H3, H4 against H5),
    statistic and size, the larger over the two contrasts of the 50-draw bootstrap SD of X minus
    O.  The gaps stay the matched law's, and reading 5's ``v`` and ``D`` stay H1's from
    :func:`pilot`.  A pair and size whose ladder runs out gets 1,600, with its predicted pass
    probabilities reported.  The pilot's X-minus-O gaps are reported and no sizing reads them;
    their one use is the stop: a gated margin reading past its margin by more than
    :data:`STOP_SDS` pilot SDs on both contrasts stops the study, a recorded result (the remedy
    does not pass law H), with the law and the readings unchanged.
    """
    base = pilot(pilot_dir, old_commit, phase)
    ratios = {
        (k.split(" n=")[0], int(k.split(" n=")[1])): v for k, v in base["noise ratio"].items()
    }
    old_gap = {int(k): v for k, v in base["old default's net distance, lower bound"].items()}
    remedy_sd: dict[str, dict[tuple[str, int], float]] = {"H123": {}, "H45": {}}
    gaps: dict[str, Any] = {}
    stop: dict[str, Any] = {}
    for n in SIZES:
        h1 = load(pilot_dir, phase, "H1", n, PILOT_R, old_commit)
        h3 = load(pilot_dir, phase, "H3", n, PILOT_R, old_commit)
        arms = {"H1": h1, "H3": h3}
        for arm in ("H2", "H4", "H5"):
            arms[arm] = load(remedy_dir, phase, arm, n, PILOT_R, commit)
            same_frames(arms[arm], h3, f"remedy pilot {arm}/H3 n={n}")
        reps = sorted(h3)
        for x_arm, o_arm, pair in (("H2", "H3", "H123"), ("H4", "H5", "H45")):
            hits: dict[str, list[bool]] = {}
            for label in CONTRASTS:
                g = {a: _fields([d[r] for r in reps], label) for a, d in arms.items()}
                sx, so = stats_of(g[x_arm], n), stats_of(g[o_arm], n)
                gaps[f"{x_arm}/{o_arm} {label} n={n} (reported)"] = {
                    k: sx[k] - so[k] for k in ("net", "curve", "efficiency", "var_R")
                }
                for stat in ("net", "curve", "efficiency"):
                    boot = bootstrap(
                        [g[x_arm], g[o_arm]],
                        lambda a, b, k=stat, n=n: stats_of(a, n)[k] - stats_of(b, n)[k],
                        _offset(f"remedy {x_arm} {stat} {label} {n}"),
                    )
                    value = float(np.nanstd(boot, ddof=1))
                    key = (stat, n)
                    remedy_sd[pair][key] = max(remedy_sd[pair].get(key, 0.0), value)
                for reading, (value, sd) in _remedy_stop(pair, n, label, g).items():
                    stop[f"{reading} {pair} {label} n={n}"] = (value, sd)
                    hits.setdefault(reading, []).append(value > STOP_SDS * sd)
            for reading, flags in hits.items():
                if all(flags):
                    stop.setdefault("stopped by", []).append(f"{reading} {pair} n={n}")
    chosen = size(ratios, old_gap, remedy_sd)
    exhausted = {k: R_LADDER[-1] for k, v in chosen.items() if v is None}
    prediction = {}
    for (pair, n), keys in SIZED_ON.items():
        r = chosen[f"{pair} n={n}"] or R_LADDER[-1]
        p = predict(ratios, r, old_gap, remedy_sd[pair], pair)
        prediction[f"{pair} n={n} at R={r}"] = {k: p[k] for k in keys}
    return {
        "old pilot": {k: base[k] for k in ("sees the defect", "R")},
        "remedy noise, 50 draws": {
            pair: {f"{k} n={n}": v for (k, n), v in sds.items()} for pair, sds in remedy_sd.items()
        },
        "remedy gaps": gaps,
        "stop check (excess over margin, pilot SD)": stop,
        "stopped": "stopped by" in stop,
        "predicted pass at the chosen R": prediction,
        "ladder exhausted (run at 1,600, power reported)": exhausted,
        "R": {k: v or R_LADDER[-1] for k, v in chosen.items()},
    }


def main(argv: list[str]) -> None:
    if argv[:1] == ["pilot"] and len(argv) in (3, 4):
        result = pilot(Path(argv[1]), argv[2], *argv[3:])
    elif argv[:1] == ["remedy"] and len(argv) in (5, 6):
        result = remedy_pilot(Path(argv[1]), Path(argv[2]), argv[3], argv[4], *argv[5:])
    elif argv[:1] == ["full"] and len(argv) == 7:
        values = [int(v) for v in argv[3:]]
        keys = [("H123", 2_000), ("H123", 8_000), ("H45", 2_000), ("H45", 8_000)]
        result = readings(Path(argv[1]), dict(zip(keys, values, strict=True)), argv[2])
    else:
        raise SystemExit(__doc__)
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
