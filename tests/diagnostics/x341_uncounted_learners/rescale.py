# ruff: noqa: E402 (the thread limits and the arguments are set before the numerical imports)
"""X341: does rescaling the fitted representer remove the shortfall of nu^2?

    PYTHONPATH=. python rescale.py LEARNER N DRAWS   (cell C5 of the study, five folds)
nu^2 = sup_a E[2 m(a) - a^2], so the best member of any fixed span is still a lower bound of it.
Per arm-1 part of the ATE and the ATC: the shipped estimate, the best multiple of the fitted
representer, and the best member of the span of it, 1 and the fitted odds. Mean relative error.
"""

import sys

import numpy as np

kind, n, draws = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv = ["tree_probe.py", "/dev/null", "C5", kind, str(n), "1", "1", "1"]
import tree_probe as t

out = []
for r in range(draws):
    frame = t.s.draw("C5", n, 10**6 * 342 + r)
    w, a = frame.iloc[:, :10].to_numpy(), frame["A"].to_numpy()
    g0 = t.s.propensity(t.s.indices(w, adaptive=False)[0])
    g = np.asarray(t.fit(kind, frame, r).repeats[0].nuisance.propensity.values)[:, 1]
    row = []
    # (weight of the target population, representer in arm 1)
    for weight, true_weight, f, f0 in (
        (np.ones(n), np.ones(n), 1 / g, 1 / g0),
        (1 - a, 1 - g0, (1 - g) / g, (1 - g0) / g0),
    ):
        truth = np.mean(true_weight * f0)
        shipped = np.mean(2 * weight * f - a * f**2)
        scaled = np.mean(weight * f) ** 2 / np.mean(a * f**2)
        span = np.column_stack([f, np.ones(n), g / (1 - g)])
        b, gram = (weight[:, None] * span).mean(0), (span * a[:, None]).T @ span / n
        row += [v / truth - 1 for v in (shipped, scaled, b @ np.linalg.solve(gram, b))]
    out.append(row)
m, e = np.mean(out, 0), np.std(out, 0) / np.sqrt(draws)
for i, name in enumerate(("ate arm 1", "atc arm 1")):
    print(
        kind,
        n,
        name,
        "shipped, multiple, span:",
        "  ".join(f"{m[3 * i + j]:+.3f} ({e[3 * i + j]:.3f})" for j in range(3)),
    )
