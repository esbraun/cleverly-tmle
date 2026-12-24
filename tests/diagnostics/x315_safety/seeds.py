"""Fresh pilot entropy and preflight checks against the two source studies and X315."""

from typing import Any

import numpy as np

from tests.diagnostics.x315_block_noise import seeds as prior
from tests.diagnostics.x315_block_noise.records import require
from tests.studies import cluster_mass_concentration as cmc
from tests.studies import sparse_arm_support as sparse

ROOT = 315202612
PHASES = {"smoke": 1, "pilot": 3}
DRAWS = {1: 2, 3: 400}
LAWS = (11, 12, 13, 14, 15, 16, 17, 21, 22)
TARGETS = {
    **dict.fromkeys(range(11, 17), sparse.ID3),
    17: sparse.A3_ATT,
    21: sparse.A3E,
    22: ("att", "atc"),
}


def words(phase: int, law: int, i: int, purpose: int) -> list[int]:
    require(phase in DRAWS and law in LAWS and purpose in (1, 2, 3), "undeclared stream")
    require(0 <= i < (DRAWS[phase] if purpose < 3 else len(TARGETS[law])), "stream index")
    return [ROOT, phase, law, i + 1, purpose]


def seeds(phase: int, law: int, i: int) -> dict[str, Any]:
    fit = words(phase, law, i, 2)
    return {
        "data": words(phase, law, i, 1),
        "fit_words": fit,
        "fit": int(np.random.SeedSequence(fit).generate_state(1)[0]),
    }


def _state(seed: Any) -> str:
    return repr(np.random.default_rng(seed).bit_generator.state)


def check_schedule(phase: int) -> None:
    """Check actual states and reduced fit seeds. Smoke never opens pilot streams."""
    require(phase in DRAWS, "phase")
    states: set[str] = set()
    reduced: set[int] = set()
    keys: set[tuple[int, ...]] = set()

    def add(key: list[int], seed: Any) -> None:
        state = _state(seed)
        require(tuple(key) not in keys and state not in states, f"duplicate stream {key}")
        keys.add(tuple(key))
        states.add(state)

    for stage in [1] if phase == 1 else [1, 3]:
        for law in LAWS:
            for i in range(DRAWS[stage]):
                stream = seeds(stage, law, i)
                add(stream["data"], stream["data"])
                fit = stream["fit"]
                require(fit not in reduced, f"duplicate fit {stage}/{law}/{i}")
                reduced.add(fit)
                add(stream["fit_words"], fit)
            for j in range(len(TARGETS[law])):
                key = words(stage, law, j, 3)
                add(key, key)

    old = {start + i for start in (0, 1000, 70000, 90000) for i in range(40)}
    for stage in prior.DRAWS:
        for law, i in prior.keys(stage):
            old.update(prior.seeds(stage, law, i).values())
    require(not reduced & old and states.isdisjoint(map(_state, old)), "prior diagnostic collision")

    for module in (sparse, cmc):
        for cell in module.CELLS:
            for target in cell.estimands:
                require(
                    _state(module.boot_seed(cell.name, target)) not in states,
                    "study bootstrap collision",
                )
    for cell in sparse.CELLS:
        for i in range(cell.R):
            rng, fit = sparse.replicate_seeds(cell.pair or cell.name, i)
            require(
                fit not in reduced and repr(rng.bit_generator.state) not in states,
                f"sparse stream collision {cell.name}/{i}",
            )
    for cell in cmc.CELLS:
        for i in range(cell.R):
            data, law_seed, fit_seed = cmc.replicate_seeds(cell.name, i)
            distinct = _state(data) not in states and (
                _state(int(law_seed.generate_state(1)[0])) not in states
                if cell.kind == "ltmle"
                else int(fit_seed.generate_state(1)[0]) not in reduced
            )
            require(distinct, f"cluster stream collision {cell.name}/{i}")
