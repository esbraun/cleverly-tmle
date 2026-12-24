"""Prospective precision, diagnostic tails and the one-way counterexamples."""

from math import exp, log, sqrt

from scipy.stats import beta, binom

from .certify_math import ALPHA, MINIMUM, check, conditional, counts, gate

SIZES = {21: 60000, 22: 96000}
STRESS = {21: 0.85, 22: 0.55}


def kl(x, p):
    return x * log(x / p) + (1 - x) * log((1 - x) / (1 - p))


def intervals(n, lost, gained):
    def cp(k, size=n, alpha=ALPHA):
        return [
            beta.ppf(alpha, k, size - k + 1) if k else 0.0,
            beta.isf(alpha, k + 1, size - k) if k < size else 1.0,
        ]

    a, b = cp(lost), cp(gained)
    d = lost + gained
    delta = (lost - gained) / n
    return {
        "m": n,
        "L": lost,
        "G": gained,
        "delta": delta,
        "se": sqrt((d / n - delta**2) / (n - 1)),
        "loss": a,
        "gain": b,
        "signed": [a[0] - b[1], a[1] - b[0]],
        "discordance": cp(d, alpha=0.005),
        "direction": cp(lost, d, 0.005) if d else None,
    }


def tails():
    # Specify integer events explicitly to preserve strict and inclusive inequalities.
    results = {}

    def add(name, x, p, k, limit, n=MINIMUM):
        bound = exp(-n * kl(x, p))
        exact = binom.sf(k - 1, n, p) if x > p else binom.cdf(k, n, p)
        check(exact <= bound < limit, name)
        results[name] = {
            "n": n,
            "x": x,
            "p": p,
            "event": (">=" if x > p else "<=") + str(k),
            "KL_bound": bound,
            "exact": exact,
        }
        return bound

    nominal = add("symmetric", 0.00285, 0.002, 143, 0.0003397)
    add("symmetric_endpoint", 0.00285, 0.0038, 142, 0.00147)
    add("one_way_low", 0.0039, 0.003, 196, 0.002068)
    add("low_endpoint", 0.0039, 0.005, 195, 0.00139)
    add("one_way_high", 0.0063, 0.0075, 314, 0.00601)
    add("high_endpoint", 0.0063, 0.00513, 315, 0.00194)
    add("discordance_size", 0.0052, 0.004, 260, 0.000262)
    add("discordance_miss", 0.0052, 0.0065, 259, 0.000890)
    add("too_few_discordances", 0.002, 0.004, 99, 4.3e-14)
    add("direction_size", 0.65, 0.5, 65, 0.01036, 100)
    add("direction_miss", 0.65, 0.8, 64, 0.00227, 100)
    joint = 1 - 4 * nominal
    for law, limit in ((21, 2.8e-28), (22, 3.9e-72)):
        n = SIZES[law]
        joint -= 2 * add(str(law), MINIMUM / n, STRESS[law], MINIMUM - 1, limit, n)
    check(joint > 0.99864 and 1 - ALPHA ** (1 / MINIMUM) < 0.00012, "uniform power")
    return {
        "diagnostics": results,
        "all_four_interval_power": joint,
        "planned": {
            str(d): {"expected_D": d * MINIMUM, "signed_se_bound": sqrt(d / MINIMUM)}
            for d in (0.004, 0.008)
        },
        "zero_stop_upper99": {law: 1 - 0.01 ** (1 / n) for law, n in SIZES.items()},
    }


def one_way(vectors):
    examples = {}
    for loss in (150, 375):
        row = intervals(MINIMUM, loss, 0)
        upper = row["loss"][1]
        if loss == 150:
            miss = binom.sf(18, 3750, upper)
            check(row["signed"][1] < 0.005 and upper > 0.00375 and miss > 0.12, "counterexample")
            row["conditional_miss_3750"] = miss
        forecasts = {}
        for name, sizes in vectors.items():
            forecasts[name] = {}
            for law in SIZES:
                r = sizes[law]
                w = counts(r, MINIMUM, SIZES[law], True)
                curve = conditional(r, 0.943, (upper, 0), False)
                forecasts[name][law] = {
                    "R": SIZES[law],
                    "r": r,
                    "count": sum(w[gate(r) :]),
                    "loss_only": w[gate(r) :]
                    @ binom.cdf(
                        [j // 200 for j in range(gate(r), r + 1)], range(gate(r), r + 1), upper
                    ),
                    "adverse": w @ curve,
                }
        row["forecasts"] = forecasts
        examples[loss] = row
    return examples
