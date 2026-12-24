"""Fresh pilot entropy and preflight checks against the two source studies and X315."""

from functools import cache
from hashlib import sha256
from typing import Any

import numpy as np

from tests.diagnostics.x315_block_noise import seeds as prior
from tests.diagnostics.x315_block_noise.records import require
from tests.diagnostics.x315_block_noise.run import digest
from tests.studies import cluster_mass_concentration as cmc
from tests.studies import clustered_longitudinal_laws as longitudinal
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


def _reduce(entropy: list[int]) -> int:
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def _allocate(originals: list[list[int]], forbidden: set[int]) -> list[dict[str, Any]]:
    """First claimant keeps an available original. Retries cannot displace later keys."""
    candidates = [_reduce(key) for key in originals]
    protected = set(candidates)
    used = set()
    result = []
    for key, candidate in zip(originals, candidates, strict=True):
        attempt = 0
        fit = candidate
        rejected = []
        final = key
        while fit in forbidden or fit in used or (attempt and fit in protected):
            reason = "reserved" if fit in forbidden else "duplicate" if fit in used else "protected"
            rejected.append({"value": fit, "reason": reason})
            attempt += 1
            final = [*key, attempt]
            fit = _reduce(final)
        used.add(fit)
        result.append(
            {
                "original_fit_words": key,
                "original_fit": candidate,
                "fit_words": final,
                "fit_attempt": attempt,
                "fit": fit,
                "rejected": rejected,
            }
        )
    return result


def seeds(phase: int, law: int, i: int) -> dict[str, Any]:
    fit = words(phase, law, i, 2)
    if phase == 1:
        return {"data": words(phase, law, i, 1), "fit_words": fit, "fit": _reduce(fit)}
    return {"data": words(phase, law, i, 1), **_schedule(phase)[0][law, i]}


def _state(seed: Any) -> bytes:
    return _fingerprint(np.random.default_rng(seed))


def _fingerprint(rng) -> bytes:
    return sha256(repr(rng.bit_generator.state).encode()).digest()


def _external() -> tuple[dict[str, set[int]], set[bytes]]:
    """Scan the source streams once in the coordinator. Never run in a draw worker."""
    old = {start + i for start in (0, 1000, 70000, 90000) for i in range(40)}
    for stage in prior.DRAWS:
        for law, i in prior.keys(stage):
            old.update(prior.seeds(stage, law, i).values())
    reserved = {"diagnostics": old, "sparse": set(), "cluster": set(), "ltmle": set()}
    states = set(map(_state, old))
    for module in (sparse, cmc):
        for cell in module.CELLS:
            for target in cell.estimands:
                states.add(_state(module.boot_seed(cell.name, target)))
    for cell in sparse.CELLS:
        for i in range(cell.R):
            rng, fit = sparse.replicate_seeds(cell.pair or cell.name, i)
            reserved["sparse"].add(int(fit))
            states.add(_fingerprint(rng))
    for cell in cmc.CELLS:
        for i in range(cell.R):
            data, law_seed, fit_seed = cmc.replicate_seeds(cell.name, i)
            states.add(_state(data))
            if cell.kind == "ltmle":
                value = int(law_seed.generate_state(1)[0])
                reserved["ltmle"].add(value)
                states.add(_state(value))
                # CMC takes sizes from data, but derives both the cluster
                # latent and outcome generators from the reduced law seed.
                for index in (longitudinal.LATENT_STREAM, longitudinal.OUTCOME_STREAM):
                    states.add(_fingerprint(longitudinal.child_stream(value, index)))
            else:
                reserved["cluster"].add(int(fit_seed.generate_state(1)[0]))
    return reserved, states


@cache
def _schedule(phase: int):
    require(phase in DRAWS, "phase")
    reserved, external_states = _external()
    forbidden = set().union(*reserved.values())
    states = set()
    keys = set()
    reduced = set()
    assignments = {}
    audit = {}

    def add(key, seed):
        state = _state(seed)
        require(
            tuple(key) not in keys and state not in states and state not in external_states,
            f"duplicate stream {key}",
        )
        keys.add(tuple(key))
        states.add(state)

    for stage in [1] if phase == 1 else [1, 3]:
        if stage == 3:
            reserved["smoke"] = reduced.copy()
            forbidden.update(reduced)
            order = [(law, i) for law in LAWS for i in range(DRAWS[stage])]
            allocated = _allocate([words(stage, law, i, 2) for law, i in order], forbidden)
            assignments = dict(zip(order, allocated, strict=True))
            audit = {
                "reserved": {
                    k: {"distinct": len(v), "sha256": digest(sorted(v))}
                    for k, v in reserved.items()
                },
                "reserved_union": len(forbidden),
                "external_states": len(external_states),
                "assignments": len(allocated),
                "assignments_sha256": digest(allocated),
                "repairs": [r for r in allocated if r["fit_attempt"]],
            }
        for law in LAWS:
            for i in range(DRAWS[stage]):
                data = words(stage, law, i, 1)
                add(data, data)
                stream = seeds(1, law, i) if stage == 1 else assignments[law, i]
                fit = stream["fit"]
                require(
                    fit not in forbidden
                    and fit not in reduced
                    and fit == _reduce(stream["fit_words"]),
                    f"duplicate or invalid fit {stage}/{law}/{i}",
                )
                reduced.add(fit)
                add(stream["fit_words"], fit)
            for j in range(len(TARGETS[law])):
                key = words(stage, law, j, 3)
                add(key, key)
    audit.update(unique_states=len(states), unique_keys=len(keys), unique_fits=len(reduced))
    return assignments, audit


def check_schedule(phase: int) -> dict[str, Any]:
    """Validate the same deterministic audit on each launch, resume and replay."""
    return _schedule(phase)[1]
