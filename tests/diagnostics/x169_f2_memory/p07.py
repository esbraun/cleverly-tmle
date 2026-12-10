"""X169 p07: whole SurvivalCTMLE fit tracemalloc peak above the start of fit, and the counts."""

import sys
import time
import tracemalloc
import warnings

from harness.data import discrete_survival

from cleverly.learners.glm import GLM
from cleverly.longitudinal import LongitudinalData
from cleverly.longitudinal import collaborative as C

n, p = int(sys.argv[1]), int(sys.argv[2])
horizons = [int(h) for h in sys.argv[3].split(",")]
arms = int(sys.argv[4])
folds = int(sys.argv[5]) if len(sys.argv) > 5 else 1
pooling = sys.argv[6] if len(sys.argv) > 6 else "node"
frame, truth = discrete_survival(n, p, categorical="codes", n_truth=2000)
d = truth.design
data = LongitudinalData.from_time_to_event(
    frame,
    time=d["time"],
    event=d["event"],
    treatment=d["treatment"],
    baseline=list(d["baseline"]),
    grid=tuple(range(1, int(frame["T"].max()) + 1)),
)
regs = {"a1": 1, "a0": 0} if arms == 2 else {"a1": 1}
est = C.SurvivalCTMLE(
    regs,
    reference="a0" if arms == 2 else None,
    horizons=horizons,
    outcome_learner=GLM(family="binomial"),
    n_folds=folds,
    hazard_pooling=pooling,
    random_state=0,
)
tracemalloc.start()
start = tracemalloc.get_traced_memory()[0]
tracemalloc.reset_peak()
t0 = time.perf_counter()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    est.fit(data)
wall = time.perf_counter() - t0
peak = tracemalloc.get_traced_memory()[1]
el, _ = C.eligible_censoring(data)
print(
    f"RESULT n={n} p={p} w={len(data.baseline_names)} T={data.n_times} H={len(horizons)} "
    f"arms={arms} folds={folds} pooling={pooling} stack_rows={int(el[:, 1:].sum())} "
    f"wall={wall:.0f}s above={(peak - start) / 1e6:.1f}MB units={(peak - start) / (16 * n * data.n_times):.2f}",
    flush=True,
)
