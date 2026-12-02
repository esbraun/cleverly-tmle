import sys; sys.path.insert(0, ".")
import time, collections
import numpy as np
from cleverly.estimators import atmle
calls = collections.Counter(); spent = collections.Counter()
def wrap(name):
    f = getattr(atmle, name)
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); spent[name] += time.perf_counter() - t; calls[name] += 1; return r
    setattr(atmle, name, g)
for n in ("_lasso", "_feature_sign", "_coordinate_descent"): wrap(n)
sweeps = collections.Counter()
orig_cd = atmle._coordinate_descent
import sys
sys.path.insert(0, ".")
from tests.unit import test_atmle_selection_equivalence as t
for kind in ("ordinary", "collinear"):
    calls.clear(); spent.clear()
    basis, multiplier, response, k, _ = t._problem(kind, 1)
    full = atmle._RLoss(basis, multiplier, response, k)
    grid = full.grid()
    t0 = time.perf_counter(); warm = full.path(grid); tw = time.perf_counter() - t0
    print(kind, "warm path", round(tw, 2), "s", dict(calls), {k: round(v, 2) for k, v in spent.items()}, flush=True)
    calls.clear(); spent.clear()
    slow = []
    t0 = time.perf_counter()
    for j in range(grid.size):
        s = time.perf_counter(); before = calls["_coordinate_descent"]
        full.path(grid[j:j+1])
        d = time.perf_counter() - s
        if d > 0.5: slow.append((j, round(d, 1), calls["_coordinate_descent"] - before))
    print(kind, "cold paths", round(time.perf_counter() - t0, 1), "s", dict(calls), {k: round(v, 1) for k, v in spent.items()}, "slow:", slow[:20], flush=True)
print("MAX_SWEEPS", atmle._MAX_SWEEPS, "z shape", full.z.shape)
