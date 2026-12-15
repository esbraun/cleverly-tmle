"""X169 p08: whole SurvivalCTMLE fit peak RSS above start; args n p intervals horizons(all|a,b) w? [key=value ...]."""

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


n, p, T = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
horizons = None if sys.argv[4] == "all" else [int(h) for h in sys.argv[4].split(",")]
extra = {}
for kv in sys.argv[5:]:
    k, v = kv.split("=")
    extra[k] = {"True": True, "False": False}.get(v, int(v) if v.isdigit() else v)
frame, truth = discrete_survival(n, p, intervals=T, categorical="codes", n_truth=2000)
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
    **extra,
)
start = rss()
t0 = time.perf_counter()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    est.fit(data)
wall = time.perf_counter() - t0
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
el, _ = C.eligible_censoring(data)
H = data.n_times if horizons is None else len(horizons)
tag = " ".join(f"{k}={v}" for k, v in extra.items())
print(
    f"RESULT n={n} p={p} w={len(data.baseline_names)} T={data.n_times} H={H} arms=2 folds={extra.get('n_folds', 1)} "
    f"pooling={extra.get('hazard_pooling', 'node')} stack_rows={int(el[:, 1:].sum())} stack_all={int(el.sum())} "
    f"wall={wall:.0f}s start={start / 1e6:.0f}MB above={(peak - start) / 1e6:.1f}MB {tag}",
    flush=True,
)
