"""Design resampling. A draw index selects the entire fitted family, including controls."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binom, t

from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.seeds import stream_seed
from tests.studies.x334_fits import (
    CONDITIONAL,
    LENGTH,
    MULTI,
    RECORDS,
    Cell,
    c,
    cells,
    h,
    hp,
    m,
    mp,
)
from tests.studies.x334_gates import CONTROLS, conditional
from tests.studies.x334_nested import draws, nested, slope

SIMULATIONS = 2000


def indices(label: str, draws: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([33419401, *label.encode()]))
    return rng.integers(draws, size=(SIMULATIONS, n))


def paired_indices(label: str, anchor: pd.Series, eligible: pd.Series, n: int) -> np.ndarray:
    """Use the sampled fit wherever it has the reading, else draw from eligible fits.

    The first stream draw is uniform on the largest pool. Conditional on a
    shared seed it is uniform on the subset too. Fill the remaining positions
    from that subset on the continuation of the same stream.
    """
    lookup = pd.Index(eligible)
    positions = lookup.get_indexer(anchor)
    if (positions >= 0).sum() != len(eligible) or not anchor.is_unique:
        raise ValueError("Unmatched fit seeds")
    rng = np.random.default_rng(np.random.SeedSequence([33419401, *label.encode()]))
    ix = positions[rng.integers(len(anchor), size=(SIMULATIONS, n))]
    missing = ix < 0
    ix[missing] = rng.integers(len(eligible), size=missing.sum())
    return ix


def floor(k: Any, n: int | np.ndarray, p: float = 0.92) -> Any:
    # Exact inversion of the two-sided 99% Clopper-Pearson lower end.
    return binom.sf(k - 1, n, p) <= 0.005


def ceiling(k: Any, n: int | np.ndarray, p: float = 0.98) -> Any:
    return binom.cdf(k, n, p) <= 0.005


def sample(frame: pd.DataFrame, ix: np.ndarray, col: str, default: Any = 0) -> np.ndarray:
    return frame[col].fillna(default).to_numpy(float)[ix]


def part_witness(d: pd.DataFrame) -> np.ndarray:
    """Pilot data hold T but not the fitted nuisance arrays. Check the downstream identities."""
    multiple = d.cell.isin(MULTI) | d.cell.isin(
        ["multinode", "crossfit", *mp.RMS_SETS, *mp.NOMINAL_SETS]
    )
    wide = np.sqrt(d.se**2 + d["T"]) > 1.3 * (1 + 1e-9) * d.se
    flag = multiple & wide
    applied = np.where(~multiple | flag, d["T"], 0)
    return (
        d.lost.eq(1)
        | (
            np.isclose(applied, d.applied, rtol=1e-8, atol=0)
            & np.isclose(np.sqrt(d.se**2 + applied), d.reported, rtol=1e-8, atol=0)
            & d.flag.eq(flag)
            & (~flag | d.label.eq("experimental"))
        )
    ).to_numpy(bool)


def additional(d: pd.DataFrame, ix: np.ndarray, key: str) -> dict[str, np.ndarray]:
    n = ix.shape[1]
    valid = d.lost.eq(0)
    y = valid & (d.lo <= d.truth) & (d.truth <= d.hi)
    out: dict[str, np.ndarray] = {}
    if (
        key in CONTROLS
        or key in ("primary_rule", "primary_policy")
        or key.endswith("__ate__option")
    ):
        out["reported"] = floor(y.to_numpy()[ix].sum(1), n)
    if key in CONDITIONAL:
        kind = conditional(key)
        keep = valid & (d.flag.eq(False) if kind == "unflagged" else d.label.eq("supported"))
        size = keep.to_numpy()[ix].sum(1)
        hits = (keep & y).to_numpy()[ix].sum(1)
        out[kind] = (size >= 2000) & floor(hits, size)
    if key in LENGTH:
        x = (d.reported / d.se).where(valid).to_numpy()[ix]
        count = np.isfinite(x).sum(1)
        out["length"] = (count > 1) & (
            np.nanmean(x, 1) + t.isf(0.005, count - 1) * np.nanstd(x, 1, ddof=1) / np.sqrt(count)
            <= LENGTH[key]
        )
    if key == "none_hidden":
        out["flag_share"] = ceiling((valid & d.flag.eq(True)).to_numpy()[ix].sum(1), n, 0.45)
    if key in CONDITIONAL or key in MULTI or key in c.SIZES:
        first = ix[:, :200]
        out["parts_identity"] = part_witness(d)[first].all(1) & valid.to_numpy()[first].any(1)
    return out


def correlated(k: str, d: pd.DataFrame) -> dict[str, np.ndarray]:
    n = next(spec.count for spec in cells(c.STUDY.slug) if spec.label == k)
    ix = indices(k, len(d), n)
    out = additional(d, ix, k)
    missing = d.lost.ne(0)

    def hits(col: str, fill: bool = False) -> np.ndarray:
        return d[col].where(~missing, fill).fillna(fill).to_numpy(bool)[ix].sum(1)

    prefix = "none_" if k in MULTI else ""
    control = k in CONTROLS
    out["floor"] = floor(hits(prefix + "covered", control), n) ^ control
    if k in c.FLOOR_ONLY or control:
        if not control:
            out["none"] = ~floor(hits("none_covered", True), n)
        if k == "low_correlation":
            out["mover"] = ~floor(hits("mover_covered", True), n)
        if k == "two_stochastic":
            out["plain"] = ~floor(hits("plain_covered", True), n)
    else:
        out["ceiling"] = ceiling(hits(prefix + "covered"), n)
        for tail in ("below", "above"):
            out[tail] = ~floor(hits(prefix + tail, True), n, 0.040)
    if k in {"hidden_side", "two_ways"}:
        ratio = (d.length / d.none_length).where(~missing).to_numpy()[ix]
        out["length"] = np.nanmean(ratio, axis=1) <= (1.5 if k == "hidden_side" else 1.03)
    if k == "small_tilt":
        out["length"] = sample(d, ix, "mover_length").sum(1) > 1.5 * sample(d, ix, "length").sum(1)
    if k in {"rare_tilt", "rare_tilt_down"}:
        out["mover"] = floor(hits("mover_below" if k == "rare_tilt" else "mover_above"), n, 0.040)
    if k == "thin_tilt":
        for col, limit in (("wald_above", 0.015), ("reverse_above", 0.010)):
            delta = (
                (d[col].fillna(False).astype(int) - d.above.fillna(False).astype(int))
                .where(~missing, 0)
                .to_numpy()[ix]
            )
            seed = stream_seed(RECORDS[c.STUDY.slug], "paired", k, col)
            samples = np.concatenate(list(draws(np.ascontiguousarray(delta.T, dtype=float), seed)))
            out[col] = np.quantile(samples, 0.005, axis=0) > limit
    out["failure_bound"] = d.replicate.isna().to_numpy()[ix].sum(1) <= n * 0.01
    return out


def inputs(directory: Path, label: str, count: int) -> pd.DataFrame:
    d = pd.read_parquet(directory / (label + ".parquet")).sort_values("rep")
    if (
        set(d.rep) != set(range(count))
        or len(d[["rep", "seed"]].drop_duplicates()) != count
        or d.seed.nunique() != count
    ):
        raise ValueError(f"Incomplete pilot {label}")
    return d


def project(slug: str, directory: Path, output: Path) -> pd.DataFrame:
    directory = Path(directory)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    pieces = []

    values: dict[str, np.ndarray]
    digest_base = hashlib.sha256(Path(__file__).read_bytes())
    for pilot in sorted(directory.glob("*.parquet")):
        digest_base.update(pilot.name.encode())
        digest_base.update(pilot.read_bytes())
    for spec in cells(slug):
        k = spec.label
        digest = digest_base.copy()
        digest.update(repr(spec).encode())
        path = output / ("resampled-" + digest.hexdigest() + ".npz")
        if path.exists():
            with np.load(path) as archive:
                values = dict(archive)
        else:
            if slug == c.STUDY.slug:
                values = correlated(
                    k,
                    inputs(
                        directory,
                        spec.key,
                        {"primary": 11000, "rare_tilt": 11000, "thin_tilt": 10000}.get(k, 1000),
                    ),
                )
            elif slug == h.STUDY.slug:
                values = hazard(spec, directory, output)
            else:
                values = policy(spec, directory, output)
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, allow_pickle=False, **values)
            temp.replace(path)
        pieces.append(
            pd.DataFrame(
                {spec.key + "/" + key: v for key, v in values.items()}, index=range(SIMULATIONS)
            )
        )
        if values:
            print(
                spec.key,
                {key: float(v.mean()) for key, v in values.items() if not key.startswith("_")},
                flush=True,
            )
    combined = pd.concat(pieces, axis=1)
    if slug == h.STUDY.slug:
        add_rates(combined, directory)
    out = combined[[col for col in combined if "/_" not in col]].astype(bool)
    joint = out.all(axis=1).mean()
    results = out.mean().rename("probability").rename_axis("gate").reset_index()
    results.loc[len(results)] = ["joint", joint]
    results.to_csv(output / (slug + ".csv"), index=False, lineterminator="\n")
    print(slug, "joint", joint, flush=True)
    return results


def moments(d: pd.DataFrame, ix: np.ndarray) -> dict[str, np.ndarray]:
    err = (d.estimate - d.truth).to_numpy(float)[ix]
    a = np.nanmean(err, axis=1)
    n = np.isfinite(err).sum(axis=1)
    sd = np.nanstd(err, axis=1, ddof=1)
    u = np.nanmean(d.se.to_numpy(float)[ix], axis=1)
    bias = np.abs(a / sd)
    half = t.isf(0.005, n - 1) / np.sqrt(n)
    return {
        "mean": a,
        "sd": sd,
        "se": u,
        "ratio": u / sd,
        "equivalent": bias + half <= 0.25,
        "discriminated": bias - half > 0.25,
    }


def within(interval: Any, lo: Any, hi: Any) -> Any:
    return (interval[0] >= lo) & (interval[1] <= hi)


def insert(out: Any, cell: str, values: Any) -> None:
    out.update({cell + "/" + k: v for k, v in values.items()})


def primary(
    d: pd.DataFrame, ix: np.ndarray, record: StudyRecord, scenario: str, name: str, output: Path
) -> dict[str, np.ndarray]:
    seed = stream_seed(record, "performance", record.implementation, scenario, name)
    stats = moments(d, ix)
    return {
        "bias": stats["equivalent"],
        "coverage": floor(sample(d, ix, "base").sum(1), ix.shape[1], record.margins.coverage_floor),
        "se": within(nested(d, ix, seed, output)[0], *record.margins.se_ratio_sanity),
    }


def calibration(
    d: pd.DataFrame,
    ix: np.ndarray,
    label: str,
    noise_scale: float,
    record: StudyRecord,
    output: Path,
    efficiency: bool = False,
) -> dict[str, np.ndarray]:
    n = ix.shape[1]

    def read(kind: str, **kwargs: Any) -> np.ndarray:
        seed = stream_seed(record, "interval_calibration", label + "__" + kind)
        return nested(d, ix, seed, output, **kwargs)

    ratio, spread, reported = read("correctly_specified")
    count = sample(d, ix, "base").sum(1)
    out = {
        "se": within(ratio, 0.93, 1.07),
        "coverage": floor(count, n) & ceiling(count, n),
        "shrunken_se_control": read("shrunken_se_control", scale=0.70)[0, 1] < 0.93,
    }
    rng = np.random.default_rng(stream_seed(record, "efficiency_noise", label))
    perturbed = read("noise_control", noise=rng.normal(scale=noise_scale, size=n))
    if efficiency:
        for key, values in (("spread", spread), ("reported", reported)):
            out["efficiency_" + key] = within(values, 0.90 * noise_scale, 1.10 * noise_scale)
        out["noise_control"] = perturbed[1, 0] > 1.10 * noise_scale
    else:
        out["noise_control"] = perturbed[0, 1] < 0.93
    return out


def member(frame: pd.DataFrame, name: str, count: int) -> pd.DataFrame:
    d = frame[frame.name == name].set_index("rep").reindex(range(count))
    d["lost"] = d.lost.fillna(1)
    d["base"] = d.lost.eq(0) & (d.lower <= d.truth) & (d.truth <= d.upper)
    return d


def pool(directory: Path, key: str) -> pd.DataFrame:
    frame = pd.read_parquet(directory / (key + ".parquet"))
    if frame.empty or frame.duplicated(["seed", "name"]).any():
        raise ValueError(f"Invalid fit pool {key}")
    return frame


def rung_bounds(
    d: pd.DataFrame, ix: np.ndarray, stats: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """S1 keeps the survivor SD as margin. S4 allows separate SE and estimate fills."""
    errors = (d.estimate - d.truth).to_numpy(float)[ix]
    se = d.se.to_numpy(float)[ix]
    valid = np.isfinite(errors) & np.isfinite(se)
    n = ix.shape[1]
    bias = stats["equivalent"].copy()
    ratio = stats["ratio"]
    sane = (ratio >= 0.8) & (ratio <= 1.2)
    half = t.isf(0.005, n - 1) / np.sqrt(n)
    for j in np.flatnonzero(~valid.all(1)):
        x = errors[j, valid[j]]
        u = se[j, valid[j]]
        lost = n - len(x)
        if len(x) < 2 or lost > pf.allowed(0.01, n):
            bias[j] = sane[j] = False
            continue
        margin = 0.25 * x.std(ddof=1)
        upper = (u.sum() + lost * u.max()) / n / pf.filled(x, lost, x.mean()).std(ddof=1)
        sane[j] &= upper <= 1.2
        for split in range(lost + 1):
            fill = pf.vertex(x, lost, split)
            sd = fill.std(ddof=1)
            bias[j] &= abs(fill.mean()) + half * sd <= margin
            sane[j] &= (u.sum() + lost * u.min()) / n / sd >= 0.8
    return bias, sane


def hazard(spec: Cell, directory: Path, output: Path) -> dict[str, np.ndarray]:
    k, family, n = spec.label, spec.family, spec.count
    record = RECORDS[spec.study]
    out: dict[str, np.ndarray] = {}
    if family == hp.DIFFERENCE_FAMILY:
        return out
    shared = k in ("multinode", "both_correct", "n_2000")
    frame = pool(directory, "shared" if shared else spec.key)
    if family in ("primary", "interval_calibration"):
        flagged = inputs(directory, k, 1000)
        anchor = frame[frame.name == hp.ESTIMAND[k + "_contrast"]].sort_values("rep").seed
        flag_ix = paired_indices(spec.key, anchor, flagged.drop_duplicates("rep").seed, n)
        arms = (
            h.ESTIMANDS[k]
            if family == "primary"
            else [name for label, name in hp.COEFFICIENTS[k] if label in hp.CALIBRATION_LABELS]
        )
        out["failure_bound"] = np.ones(SIMULATIONS, dtype=bool)
        for name in arms:
            d = frame[frame.name == name].sort_values("rep")
            ix = paired_indices(spec.key, anchor, d.seed, n)
            out["failure_bound"] &= d.se.isna().to_numpy()[ix].sum(1) <= n * 0.01
            if family == "primary":
                insert(out, name, primary(d, ix, record, k, name, output))
                if name in {h.ARMS["rule"], h.ARMS["policy"]}:
                    insert(
                        out,
                        name,
                        additional(
                            member(flagged, name, 1000),
                            flag_ix,
                            "primary_rule" if name == h.ARMS["rule"] else "primary_policy",
                        ),
                    )
                continue
            label = next(label for label, arm in hp.COEFFICIENTS[k] if arm == name)
            insert(
                out,
                label,
                calibration(
                    d, ix, label, hp.EFFICIENCY_SD[label] / np.sqrt(spec.n), record, output, True
                ),
            )
            if label in CONDITIONAL:
                insert(out, label, additional(member(flagged, name, 1000), flag_ix, label))
            if label == hp.CONTRAST:
                out["power"] = floor(sample(d, ix, "rejected").sum(1), n, 0.80)
        if family == "interval_calibration" and k == "multinode":
            bands = pd.read_parquet(directory / "bands.parquet")
            bix = paired_indices(spec.key, anchor, bands.seed, n)
            ok = sample(bands, bix, "simultaneous_band").sum(1)
            out["band"] = floor(ok, n) & ceiling(ok, n)
            out["pointwise_control"] = ceiling(
                sample(bands, bix, "pointwise_joint_control").sum(1), n, 0.95
            )
            shown = (
                (
                    (flagged.reported_band_low <= flagged.truth)
                    & (flagged.truth <= flagged.reported_band_high)
                )
                .groupby(flagged.rep)
                .all()
                .to_numpy()
            )
            selected = flagged.groupby("rep").band_label.first().eq("supported").to_numpy()
            size = selected[flag_ix].sum(1)
            out["band__reported"] = floor(shown[flag_ix].sum(1), n)
            out["band__supported"] = (size >= 2000) & floor(
                (shown & selected)[flag_ix].sum(1), size
            )
        return out
    paired = {}
    out["failure_bound"] = np.ones(SIMULATIONS, dtype=bool)
    groups = (
        {
            f"{label}__{k}": frame[frame.name == hp.ESTIMAND[label]]
            for label in (h.LADDER_LABELS if k == "n_2000" else hp.CONFIGURATION_ARMS[k])
        }
        if shared
        else dict(list(frame.groupby("name")))
    )
    for name, block in groups.items():
        d = block.sort_values("rep")
        if shared:
            anchor = frame[frame.name == hp.ESTIMAND[hp.CONTRAST]].sort_values("rep").seed
            ix = paired_indices(spec.key, anchor, d.seed, n)
        else:
            ix = indices(spec.key, len(d), n)
        out["failure_bound"] &= d.estimate.isna().to_numpy()[ix].sum(1) <= n * 0.01
        prop = family if shared else block.property.iloc[0]
        positive = shared or block.role.iloc[0] == "positive"
        stats = moments(d, ix)
        if prop == "root_n_and_efficiency":
            count = sample(d, ix, "base").sum(1)
            if positive:
                out[name + "/bias"], out[name + "/se"] = rung_bounds(d, ix, stats)
                out[name + "/coverage"] = floor(count, n, 0.90)
            else:
                out[name + "/resolve"] = ceiling(count, n, 0.95) | floor(count, n, 0.90)
        else:
            out[name + "/bias"] = stats["equivalent" if positive else "discriminated"]
            if prop == "double_robustness":
                out[name + "/se"] = within((stats["ratio"], stats["ratio"]), 0.1, 10.0)
            if prop == "targeting_necessity":
                paired[positive] = stats
    if paired:
        out["displacement"] = (
            np.abs(paired[True]["mean"] - paired[False]["mean"]) / paired[True]["sd"]
            >= hp.TARGETING_DISPLACEMENT
        )
    return out


def add_rates(combined: Any, directory: Path) -> None:
    sizes = hp.RATE_SIZES
    record = RECORDS[h.STUDY.slug]
    for label in h.LADDER_LABELS:
        for statistic, suffix in (("spread", "empirical_sd"), ("reported", "reported_se")):
            samples = []
            for size in sizes:
                key = f"root_n_and_efficiency-n_{size}"
                frame = pool(directory, "shared" if size == 2000 else key)
                name = hp.ESTIMAND[label] if size == 2000 else f"{label}__n_{size}"
                d = frame[frame.name == name].sort_values("rep")
                ix = indices(key, len(d), hp.RATE_REPLICATES)
                data = d.estimate - d.truth if statistic == "spread" else d.se
                samples.append(data.to_numpy()[ix])
            seeds = np.random.SeedSequence(stream_seed(record, "root_n_rate", label, suffix)).spawn(
                len(sizes)
            )
            combined[label + "/rate_" + statistic] = within(
                slope(sizes, samples, seeds, statistic), -0.625, -0.375
            )


def option(
    d: pd.DataFrame, ix: np.ndarray, spec: Cell, name: str, output: Path
) -> dict[str, np.ndarray]:
    def ratio(cell: str, **kwargs: Any) -> np.ndarray:
        seed = stream_seed(RECORDS[spec.study], spec.family, cell)
        return nested(d, ix, seed, output, **kwargs)[0]

    stats = moments(d, ix)
    n = ix.shape[1]
    low, _high = ratio(name)

    def coverage(se: str, scale: float = 1.0) -> np.ndarray:
        return (abs(d.estimate - d.truth) <= mp.CRITICAL * d[se] * scale).to_numpy()[ix].sum(1)

    hits = coverage("se")
    out = {
        "bias": stats["equivalent"],
        "coverage": floor(hits, n, 0.9),
        "clause": (low >= 0.93) & (low <= 1.25),
        "coverage_floor_control": ceiling(
            coverage("se", mp.COVERAGE_FLOOR_FACTOR), n, mp.FLOOR_CONTROL_CEILING
        ),
    }
    if spec.label in mp.NOMINAL_SETS:
        out["nominal"] = ~ceiling(hits, n, 0.95)
        out["wald"] = ceiling(coverage("curve"), n, 0.95)
    if spec.label in mp.NOMINAL_SETS or spec.family == "policy_calibration":
        out["inflated_se_control"] = (
            ratio(
                name.removesuffix("__option") + "__inflated_se_control", scale=mp.INFLATED_SE_FACTOR
            )[0]
            > 1.25
        )
    if spec.family == "policy_calibration":
        out["shrunken_se_control"] = (
            ratio(spec.label + "__shrunken_se_control", scale=mp.SHRUNKEN_SE_FACTOR)[1] < 0.93
        )
        rng = np.random.default_rng(
            stream_seed(RECORDS[spec.study], "efficiency_noise", spec.family, spec.label)
        )
        noise = rng.normal(scale=mp.law_b.BOUNDS["p4"] / np.sqrt(spec.n), size=n)
        out["noise_control"] = ratio(spec.label + "__noise_control", noise=noise)[1] < 0.93
    return out


PILOT_COUNTS = {
    "pricing_sdr_tau5": 1000,
    "pricing_ltmle_tau5": 1000,
    "boundaries_ltmle_p4": 373,
    "boundaries_sdr_p4": 1000,
}


def policy(spec: Cell, directory: Path, output: Path) -> dict[str, np.ndarray]:
    k = spec.label
    out: dict[str, np.ndarray] = {}
    if (
        spec.family
        not in {"primary", "interval_calibration", "policy_variance", "policy_calibration"}
        or k in mp.REPORTING_SETS
    ):
        return out
    frame = pool(directory, spec.key)
    if k in PILOT_COUNTS:
        count = PILOT_COUNTS[k]
        flagged = inputs(directory, k, count)
        key = k + "__ate__option"
        arm = next(name for name in mp.config_of(spec.family, k).names if name.startswith("ate"))
        insert(
            out,
            key,
            additional(
                member(flagged, arm, count),
                paired_indices(
                    spec.key,
                    frame[frame.name == key].sort_values("rep").seed,
                    flagged.drop_duplicates("rep").seed,
                    spec.count,
                ),
                key,
            ),
        )
    out["failure_bound"] = np.ones(SIMULATIONS, dtype=bool)
    for name, block in frame.groupby("name"):
        d = block.sort_values("rep")
        ix = indices(spec.key, len(d), spec.count)
        out["failure_bound"] &= d.se.isna().to_numpy()[ix].sum(1) <= spec.count * 0.01
        if spec.family == "primary":
            values = primary(d, ix, RECORDS[spec.study], k, name.removeprefix(k + "__"), output)
            narrow = (
                abs(d.estimate - d.truth) <= m.CRITICAL * m.CONTROL_SE_FACTOR * d.se
            ) | d.se.isna()
            values["coverage_floor_control"] = ceiling(
                narrow.to_numpy()[ix].sum(1), spec.count, m.CONTROL_COVERAGE_CEILING
            )
        elif spec.family == "interval_calibration":
            values = calibration(
                d, ix, k, mp.TWIN_NOISE_SD[k] / np.sqrt(spec.n), RECORDS[spec.study], output
            )
        elif name.endswith("__option"):
            values = option(d, ix, spec, name, output)
        else:
            continue
        insert(out, name, values)
    return out
