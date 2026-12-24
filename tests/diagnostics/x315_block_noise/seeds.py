"""Complete disjoint X315 entropy schedule, including reserved resampling keys."""

import numpy as np

PHASES = {"smoke": 1, "development": 2}
DRAWS = {1: 2, 2: 160}
LAWS = range(1, 6)
ROOT = 315202612


def keys(phase: int) -> list[tuple[int, int]]:
    return [(law, rep) for rep in range(DRAWS[phase]) for law in LAWS]


def seeds(phase: int, law: int, rep: int) -> dict[str, int]:
    roles = ["data", "fit", "resampling"]
    if law == 1:
        roles.append("transfer")
    return {
        role: int(np.random.SeedSequence([ROOT, phase, law, rep + 1, purpose]).generate_state(1)[0])
        for purpose, role in enumerate(roles, 1)
    }


def check_schedule() -> None:
    # Also exclude all data and learner seeds of x315_calibrated_variance.
    seen = {start + i for start in (0, 1000, 70000, 90000) for i in range(40)}
    for phase in DRAWS:
        for law, rep in keys(phase):
            for role, seed in seeds(phase, law, rep).items():
                if seed in seen:
                    raise ValueError(f"duplicate stream at {phase}/{law}/{rep}/{role}")
                seen.add(seed)
