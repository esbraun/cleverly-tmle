"""The declared readings of the ``mtp-ratio-second-order`` study (Fix-18, law H).

usage (from the cleverly-tmle root)::

    python -m tests.studies.mtp_ratio_second_order_read pilot DIR
    python -m tests.studies.mtp_ratio_second_order_read full DIR

``DIR`` holds the run's JSON lines, ``<arm>_n<N>*.jsonl`` (one file per lane or one per arm;
the reader pools them and refuses a replicate seen twice).  The readings are declared in
``rows/Fix-18/default-change-plan.md``, "Law H", before any law H draw; the code below is their
only implementation, so the decision is read by code, not by eye.

**Per arm, size and contrast** (``up`` and ``scale`` against ``natural``): with ``psi_hat`` the
estimate, ``D0`` the exact contrast EIF on the draw's frame, ``R = psi_hat - psi - P_n D0`` and
``V`` the variance of ``psi_hat`` over draws:

- ``var_R``: ``Var(R) / V``; ``net``: ``(Var(R) + 2 Cov(P_n D0, R)) / V``;
- ``curve``: the median over draws of the fitted curve's variance over ``var(D0)`` on the frame;
- ``se_ratio``: mean SE over ``sqrt(V)``, with its 99% bootstrap interval;
- ``coverage`` of the Wald 95% interval, with its 99% Clopper-Pearson interval;
- ``efficiency``: ``n V / var(D0)``, ``var(D0)`` the mean over draws of its row variance.

**Readings** of a candidate X against its oracle O (H2 against H3; H4 against H5) at the same
size, on both contrasts, paired on the replicates both arms hold, with ``DELTA = 0.05``:

1. ``net(X) - net(O) <= DELTA`` at both sizes;
2. ``var_R(X, 2,000) / var_R(X, 8,000) >= 2`` with the 99% bootstrap lower bound above 1, or
   ``var_R(X, 8,000)`` within 0.005 of ``var_R(O, 8,000)``;
3. ``|curve(X) - curve(O)| <= 0.05`` and X's SE-ratio interval holds 1, at both sizes;
4. ``|efficiency(X) - efficiency(O)| <= 0.10`` at 8,000;
5. (H2 only) against H1, paired: ``net(H2) - net(H1) <= 0.02``; the 99% bootstrap upper bound
   of ``|se_ratio(H2) - se_ratio(H3)| - |se_ratio(H1) - se_ratio(H3)|`` at most 0.02; and
   ``coverage(H2) >= coverage(H1) - 0.02``; at both sizes;
6. reported only: ``var_R(X) <= var_R(O) + 0.02`` at 8,000 (Stage 4's check 1), coverage,
   ``ratio_max`` and the ratio's effective sample size.

**Decision.**  The default change goes ahead when readings 1 to 5 pass on H2 and 1, 3 and 4 on
H4.  A failure is written up and returned to Eric, not rerun.

**Pilot** (50 draws of H1 and H3 at 2,000).  The law sees the defect when H1's median ``curve``
on ``scale`` is at least 0.08 below H3's (``up`` is reported).  The pilot also prints the
predicted pass probability of each reading at the full run's ``R`` (:func:`predict`).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta, norm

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
BOOTSTRAP = 2_000
BOOTSTRAP_SEED = 20261128
FULL_R = 400
Z95 = 1.959963984540054

#: The candidate-minus-oracle ``net`` the matched (continuous) law gave in Stage 4, the gap the
#: prediction assumes: H2-like (4b against 4g at 2,000, 4a against 4e at 8,000) and H4-like (4c
#: against Stage 1b, at 2,000, used at both sizes).
MATCHED_NET_GAP = {
    ("H2", 2_000): -0.0067,
    ("H2", 8_000): -0.0085,
    ("H4", 2_000): 0.0325,
    ("H4", 8_000): 0.0325,
}


# ---------------------------------------------------------------------------- loading


def load(directory: Path, arm: str, n: int) -> dict[int, dict[str, Any]]:
    """Every replicate of an arm at a size, keyed by replicate."""
    rows: dict[int, dict[str, Any]] = {}
    for path in sorted(directory.glob(f"{arm}_n{n}*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["arm"] != arm or row["n"] != n:
                raise SystemExit(f"{path}: a line of {row['arm']} at n = {row['n']}")
            if row["replicate"] in rows:
                raise SystemExit(f"{path}: replicate {row['replicate']} of {arm} seen twice")
            rows[row["replicate"]] = row
    return rows


def paired(x: dict[int, Any], o: dict[int, Any]) -> list[int]:
    return sorted(set(x) & set(o))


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


# ---------------------------------------------------------------------------- the readings


def readings(directory: Path) -> dict[str, Any]:
    """Every declared reading of the full run, and the decision."""
    data = {
        (arm, n): load(directory, arm, n) for arm in ("H1", "H2", "H3", "H4", "H5") for n in SIZES
    }
    out: dict[str, Any] = {"pass": {}, "values": {}}

    def record(key: str, value: Any, ok: bool | None) -> None:
        """A reading; ``ok`` is ``None`` for a reported value, which no decision reads."""
        out["values"][key] = value
        if ok is not None:
            out["pass"][key] = bool(ok)

    for x_arm, o_arm in (("H2", "H3"), ("H4", "H5")):
        for label in CONTRASTS:
            var_r: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
            for n in SIZES:
                x, o = data[(x_arm, n)], data[(o_arm, n)]
                reps = paired(x, o)
                if not reps:
                    raise SystemExit(f"no paired draws of {x_arm} and {o_arm} at n = {n}")
                gx = _fields([x[r] for r in reps], label)
                go = _fields([o[r] for r in reps], label)
                sx, so = stats_of(gx, n), stats_of(go, n)
                var_r[n] = (gx, go)
                tag = f"{x_arm}/{o_arm} {label} n={n}"
                record(f"{tag} stats", {"X": sx, "O": so}, None)
                record(
                    f"1 {tag} net(X)-net(O)", sx["net"] - so["net"], sx["net"] - so["net"] <= DELTA
                )
                interval = tuple(np.nanpercentile(bootstrap([gx], _se_ratio, n), [0.5, 99.5]))
                record(
                    f"3 {tag} |curve(X)-curve(O)|",
                    abs(sx["curve"] - so["curve"]),
                    abs(sx["curve"] - so["curve"]) <= CURVE_MARGIN,
                )
                record(f"3 {tag} SE ratio 99%", interval, interval[0] <= 1.0 <= interval[1])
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
            boot_small = bootstrap([small], lambda g: stats_of(g, SIZES[0])["var_R"], 1)
            boot_large = bootstrap([large], lambda g: stats_of(g, SIZES[-1])["var_R"], 2)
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
                    f"2 {x_arm} {label} rate",
                    (ratio, lower, escape),
                    (ratio >= RATE_FLOOR and lower > 1.0) or escape,
                )
            else:
                record(f"2 {x_arm} {label} rate (reported)", (ratio, lower, escape), None)
    for label in CONTRASTS:
        for n in SIZES:
            h1, h2, h3 = data[("H1", n)], data[("H2", n)], data[("H3", n)]
            reps = sorted(set(h1) & set(h2) & set(h3))
            g1, g2, g3 = (_fields([d[r] for r in reps], label) for d in (h1, h2, h3))
            s1, s2 = stats_of(g1, n), stats_of(g2, n)
            tag = f"H2/H1 {label} n={n}"
            record(
                f"5 {tag} net(H2)-net(H1)",
                s2["net"] - s1["net"],
                s2["net"] - s1["net"] <= COMPARATIVE_MARGIN,
            )

            def closer(
                a: dict[str, np.ndarray], b: dict[str, np.ndarray], c: dict[str, np.ndarray]
            ) -> float:
                return abs(_se_ratio(b) - _se_ratio(c)) - abs(_se_ratio(a) - _se_ratio(c))

            upper = float(np.nanpercentile(bootstrap([g1, g2, g3], closer, 3 + n), 99.5))
            record(f"5 {tag} SE-ratio distance upper 99%", upper, upper <= COMPARATIVE_MARGIN)
            record(
                f"5 {tag} coverage(H2)-coverage(H1)",
                s2["coverage"] - s1["coverage"],
                s2["coverage"] >= s1["coverage"] - COMPARATIVE_MARGIN,
            )
    # Every gated reading recorded above is one the decision needs: 1 to 5 on H2, and 1, 3
    # and 4 on H4 (H4's rate is recorded as reported).
    out["decision"] = all(out["pass"].values())
    return out


# ---------------------------------------------------------------------------- the pilot


def predict(
    g1: dict[str, np.ndarray], g3: dict[str, np.ndarray], n: int, r: int = FULL_R
) -> dict[str, float]:
    """Predicted pass probability of each reading at ``r`` draws, from the pilot's pairs.

    The pilot has no H2 or H4 draw, so the prediction models a working remedy: X differs from
    its oracle by the matched law's Stage 4 gap (:data:`MATCHED_NET_GAP`) for ``net`` and by
    nothing for ``curve`` and efficiency, with the paired noise of H1 against H3, whose
    bootstrap SD over the pilot's pairs is rescaled from the pilot's size to ``r``.  An SE-ratio
    interval of a calibrated arm holds 1 with probability 0.99.  The family is the product.
    """
    m = len(g1["estimate"])
    shrink = np.sqrt(m / r)

    def sd(statistic: Callable[..., float], offset: int) -> float:
        return float(np.nanstd(bootstrap([g1, g3], statistic, offset), ddof=1)) * shrink

    net_sd = sd(lambda a, b: stats_of(a, n)["net"] - stats_of(b, n)["net"], 11)
    curve_sd = sd(lambda a, b: stats_of(a, n)["curve"] - stats_of(b, n)["curve"], 12)
    eff_sd = sd(lambda a, b: stats_of(a, n)["efficiency"] - stats_of(b, n)["efficiency"], 13)
    out: dict[str, float] = {"net_sd": net_sd, "curve_sd": curve_sd, "efficiency_sd": eff_sd}
    for arm in ("H2", "H4"):
        for size in SIZES:
            out[f"1 {arm} n={size}"] = float(
                norm.cdf((DELTA - MATCHED_NET_GAP[(arm, size)]) / net_sd)
            )
    two_sided = float(2.0 * norm.cdf(CURVE_MARGIN / curve_sd) - 1.0)
    out["3 curve, each"] = two_sided
    out["3 SE interval, each"] = 0.99
    out["4 efficiency, each"] = float(2.0 * norm.cdf(EFFICIENCY_MARGIN / eff_sd) - 1.0)
    family = 1.0
    for arm in ("H2", "H4"):
        for size in SIZES:
            family *= out[f"1 {arm} n={size}"] ** 2  # two contrasts
    family *= (two_sided * 0.99) ** 8  # two arms, two sizes, two contrasts
    family *= out["4 efficiency, each"] ** 4  # two arms, two contrasts, at 8,000
    out["family"] = family
    return out


def pilot(directory: Path) -> dict[str, Any]:
    n = SIZES[0]
    h1, h3 = load(directory, "H1", n), load(directory, "H3", n)
    reps = paired(h1, h3)
    if not reps:
        raise SystemExit("no paired pilot draws of H1 and H3")
    out: dict[str, Any] = {"draws": len(reps)}
    for label in CONTRASTS:
        g1 = _fields([h1[r] for r in reps], label)
        g3 = _fields([h3[r] for r in reps], label)
        s1, s3 = stats_of(g1, n), stats_of(g3, n)
        out[label] = {"H1": s1, "H3": s3, "curve gap": s3["curve"] - s1["curve"]}
        if label == "scale":
            out["sees the defect"] = s3["curve"] - s1["curve"] >= PILOT_GAP
            out["prediction"] = predict(g1, g3, n)
            out["raise R"] = out["prediction"]["family"] < 0.90
    return out


def main(argv: list[str]) -> None:
    if len(argv) != 2 or argv[0] not in {"pilot", "full"}:
        raise SystemExit(__doc__)
    directory = Path(argv[1])
    result = pilot(directory) if argv[0] == "pilot" else readings(directory)
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
