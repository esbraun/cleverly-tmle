"""Percentile bootstrap of all outer samples on a common registered index stream."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies.evidence.property_failures import rung_options


def draws(
    values: np.ndarray, seed: int | np.random.SeedSequence, replicates: int = 10000
) -> Iterator[np.ndarray]:
    """One column per outer sample, one row per inner bootstrap draw.

    Multiplication by the multiplicities of the sampled indices gives the same
    sums as gathering the indexed values. Error centering avoids cancellation.
    """
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    for start in range(0, replicates, 256):
        k = min(256, replicates - start)
        idx = rng.integers(n, size=(k, n))
        idx += n * np.arange(k)[:, None]
        counts = np.bincount(idx.ravel(), minlength=n * k).reshape(k, n).astype(float)
        yield counts @ values / n


def intervals(
    error: np.ndarray,
    se: np.ndarray,
    ix: np.ndarray,
    seed: int | np.random.SeedSequence,
    *,
    noise: np.ndarray | None = None,
    replicates: int = 10000,
) -> np.ndarray:
    """Fixed-size samples from the pilot. Drop missing values within each outer sample."""
    valid = np.isfinite(error) & np.isfinite(se)
    sizes = valid[ix].sum(axis=1)
    bounds = np.full((3, 2, len(ix)), np.nan)
    for n in np.unique(sizes):
        if n < 2:
            continue
        mask = sizes == n
        selected = ix[mask]
        if n != ix.shape[1]:
            keep = valid[selected]
            selected = selected[keep].reshape(-1, n)
        else:
            keep = None
        size = len(selected)
        values = np.empty((n, 3 * size))
        x = values[:, :size]
        x[:] = error[selected.T]
        if noise is not None:
            if keep is None:
                x += noise[:, None]
            else:
                x += np.broadcast_to(noise, keep.shape)[keep].reshape(-1, n).T
        x -= x.mean(axis=0)
        np.square(x, out=values[:, size : 2 * size])
        values[:, 2 * size :] = se[selected.T]
        samples = np.empty((3, size, replicates))
        start = 0
        for block in draws(values, seed, replicates):
            stop = start + len(block)
            a, b, s = np.split(block, 3, axis=1)
            sd = np.sqrt(np.maximum(0, b - a * a) * n / (n - 1))
            samples[0, :, start:stop] = (s / sd).T
            samples[1, :, start:stop] = sd.T
            samples[2, :, start:stop] = s.T
            start = stop
        tail = (1 - 0.99) / 2
        limits = np.quantile(samples, [tail, 1 - tail], axis=2, overwrite_input=True)
        bounds[:, :, mask] = limits.transpose(1, 0, 2)
        del values, x, samples
    return bounds


def nested(
    d: pd.DataFrame,
    ix: np.ndarray,
    seed: int | np.random.SeedSequence,
    directory: Path,
    noise: np.ndarray | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    error = (d.estimate - d.truth).to_numpy(float)
    se = d.se.to_numpy(float) * scale
    fingerprint = hashlib.sha256(str(seed).encode())
    for v in (error, se, ix, noise):
        if v is not None:
            fingerprint.update(np.ascontiguousarray(v))
    path = Path(directory) / (fingerprint.hexdigest() + ".npy")
    if not path.exists():
        values = intervals(error, se, ix, seed, noise=noise)
        temp = path.with_suffix(".tmp.npy")
        np.save(temp, values)
        temp.replace(path)
    return np.load(path)


def slope(sizes: Any, samples: Any, seeds: Any, statistic: str) -> np.ndarray:
    """Each ladder member has its own inner stream. Sum the weighted logarithms."""
    x = np.log(sizes)
    weights = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    # Bound both the complete-case interval and every S6 completion.
    # Taking extrema draw by draw dominates every fixed choice of fills,
    # even when several rungs lose fits.
    lower = np.zeros((10000, len(samples[0])))
    upper = np.zeros_like(lower)
    for data, weight, seed in zip(samples, weights, seeds, strict=True):
        valid = np.isfinite(data)
        counts = valid.sum(axis=1)
        for count in np.unique(counts):
            mask = np.flatnonzero(counts == count)
            if count < 2 or data.shape[1] - count > 0.01 * data.shape[1]:
                lower[:, mask] = upper[:, mask] = np.nan
                continue
            kept = data[mask][valid[mask]].reshape(len(mask), count)
            missing = data.shape[1] - int(count)
            choices = [kept]
            if missing:
                options = [rung_options(row, missing, statistic, 0.0) for row in kept]
                choices.extend(
                    np.stack([v for _, v in group]) for group in zip(*options, strict=True)
                )
            lo = np.full((10000, len(mask)), np.inf)
            hi = -lo
            for choice in choices:
                v = np.ascontiguousarray(choice.T)
                if statistic == "spread":
                    e = v - v.mean(axis=0)
                    v = np.column_stack([e, e * e])
                start = 0
                for block in draws(v, seed):
                    if statistic == "spread":
                        a, b = np.split(block, 2, axis=1)
                        block = np.sqrt((b - a * a) * len(v) / (len(v) - 1))
                    term = weight * np.log(block)
                    rows = slice(start, start + len(block))
                    np.minimum(lo[rows], term, out=lo[rows])
                    np.maximum(hi[rows], term, out=hi[rows])
                    start += len(block)
            lower[:, mask] += lo
            upper[:, mask] += hi
    return np.stack([np.quantile(lower, 0.005, axis=0), np.quantile(upper, 0.995, axis=0)])
