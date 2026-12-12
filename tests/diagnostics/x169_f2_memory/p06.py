"""X169 p06: whole SurvivalCTMLE fit peak RSS above the start of fit, and the counts."""

import resource
import sys
import time
import warnings

from harness.data import discrete_survival

from cleverly.learners.glm import GLM
from cleverly.longitudinal import LongitudinalData
from cleverly.longitudinal import collaborative as C


def rss():
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) * 1024


n, p = int(sys.argv[1]), int(sys.argv[2])
horizons = [int(h) for h in sys.argv[3].split(",")]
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
est = C.SurvivalCTMLE(
    {"a1": 1, "a0": 0},
    reference="a0",
    horizons=horizons,
    outcome_learner=GLM(family="binomial"),
    random_state=0,
)
start = rss()
t0 = time.perf_counter()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    est.fit(data)
wall = time.perf_counter() - t0
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
el, _ = C.eligible_censoring(data)
print(
    f"RESULT n={n} p={p} w={len(data.baseline_names)} T={data.n_times} H={len(horizons)} "
    f"stack_rows={int(el[:, 1:].sum())} wall={wall:.0f}s start={start / 1e6:.0f}MB above={(peak - start) / 1e6:.1f}MB "
    f"units={(peak - start) / (16 * n * data.n_times):.1f}",
    flush=True,
)
