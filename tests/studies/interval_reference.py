"""Part A from a fitted binary law alone. No interval-check code or output."""

from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.special import logit
from scipy.stats import binom, t

from cleverly.utils.quantiles import beta_quantile
from cleverly.validation._failures import recordable


def _candidate(fit, arm, p, risk):
    best = -1
    for threshold in np.unique(p):
        inside = p <= threshold
        recipients = inside & (fit.data.treatment == arm)
        k = int(recipients.sum())
        j = int(fit.data.outcome[recipients].sum())
        lower = beta_quantile(0.025, j, k - j + 1) if j else 0
        upper = beta_quantile(0.975, j + 1, k - j) if k > j else 1
        m = risk[inside]
        mass = p[inside].sum()
        now = np.average(m, weights=p[inside]) if mass else m.mean()
        low = m * (lower / now) if lower < now else m
        high = 1 - (1 - m) * ((1 - upper) / (1 - now)) if upper > now else m
        change = max((m - low).sum(), (high - m).sum())
        score = change / np.sqrt(1 + mass * min(now, 1 - now))
        if score > best:
            best = score
            result = (inside, low, high)
    return result


def populations(fit, name):
    # In A the discrete fits are in-sample, the ten-fold X is continuous.
    # Check the single-prediction assumption directly on all three fixtures.
    nu = fit.nuisances[0]
    g = (fit.data.known_treatment if fit.data.known_treatment is not None else nu.propensity).values
    m = np.column_stack([nu.outcome.arms[0], nu.outcome.arms[1]])
    x = fit.data.covariates
    if len(np.unique(x, axis=0)) != len(np.unique(np.column_stack((x, g, m)), axis=0)):
        raise ValueError("Part A requires constant predictions within each cell")
    arms = [1] if name == "ey1" else [1, 0]
    moves = {a: _candidate(fit, a, g[:, a], m[:, a]) for a in arms}
    positions = [np.flatnonzero(moves[a][0]).tolist() for a in arms]
    worlds = {}
    for label, step in (
        ("lowest", -1),
        ("halfway lower", -0.5),
        ("as fitted", 0),
        ("halfway higher", 0.5),
        ("highest", 1),
    ):
        risks = m.copy()
        for a, (mask, low, high) in moves.items():
            end = high if (step > 0) == bool(a) else low
            risks[mask, a] = (1 - abs(step)) * m[mask, a] + abs(step) * end
        if step and np.array_equal(risks, m):
            continue
        truth = risks[:, 1].mean()
        if name == "ate":
            truth -= risks[:, 0].mean()
        worlds[label] = risks, float(truth)
    return positions, g[:, 1], worlds


def exact(p, risks, truth):
    """Mix over recipients K and successes J given K. Both omitted tails total <1e-15."""
    n = len(p)
    chance = p.mean()
    success = np.average(risks[:, 1], weights=p)
    # All treated clever covariates equal 10. Check the logit interval
    # at every interior success count with appreciable mass.
    if binom.cdf(1399, n, chance) + binom.sf(2400, n, chance) > 1e-16:
        raise ValueError("Unexpected grid treatment probability")
    total = 0.0
    for k in range(1400, 2401):
        j = np.arange(1, k)
        h = j / k
        se = 10 * np.sqrt(k * (k + 1) / ((k - 1) * n * (n - 1) * h * (1 - h)))
        included = abs(logit(h) - logit(truth)) <= t.ppf(0.975, k - 1) * se
        total += binom.pmf(k, n, chance) * binom.pmf(j[included], k, success).sum()
    return float(total)


def simulate(fit, name, p, risks, truth, draws, rng):
    counts = Counter()
    for _ in range(draws):
        idx = rng.choice(len(p), len(p))
        a = rng.binomial(1, p[idx])
        y = rng.binomial(1, risks[idx, a])
        sample = fit.data.subset(idx)
        # Construct directly, preserving the subset's assigned probabilities.
        sample = replace(sample, treatment=a.astype(float), outcome=y.astype(float))
        try:
            estimate = fit.estimator.refit(sample, random_state=int(rng.integers(2**31)))[name]
        except Exception as error:
            if not recordable(error):
                raise
            counts["failed"] += 1
            continue
        if estimate.supplies_inference:
            counts["shown"] += 1
            counts["covered"] += int(estimate.ci[0] <= truth <= estimate.ci[1])
        else:
            counts["withheld"] += 1
    return {field: counts[field] for field in ("failed", "withheld", "shown", "covered")}
