"""Every random draw and cached operation is one the assessment cache's eviction rule can read."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

import cleverly
from cleverly.assessment import (
    SENSITIVITY_ROUTES,
)

SRC = Path(cleverly.__file__).resolve().parent


#: Every call that can seed a generator under ``src/``, by file and line text, with why it
#: needs no mark or which function marks it. ``marks`` sites must call
#: ``note_fresh_entropy`` in the same function when their argument is ``None``.
_DRAWS = re.compile(r"(SeedSequence|default_rng|RandomState|check_random_state)\(")


_MARKS = {
    "utils/random.py",
    "survival/engine.py",
    "survival/longitudinal.py",
    "learners/crossfit.py",
    "longitudinal/estimator.py",
    "validation/simulation.py",
    "inference/bootstrap.py",
    "targeting_curves.py",
    "inference/multiplier.py",
    "learners/torch/transformer.py",
}


_TIE_DRAW = (
    "sensitivity/_simulated_confounding_continuous.py",
    "return np.random.default_rng([0x544945, bits & 0xFFFFFFFF, bits >> 32])",
)


#: Sites whose argument is never ``None`` there, or whose state is replaced before use.
_SAFE = {
    ("validation/interval_check.py", "SeedSequence(seed)"): "integer from sample_seed_streams",
    ("validation/interval_check.py", "default_rng(sample_seed)"): "spawned sample sequence",
    ("_curve_assessment.py", "default_rng(seed)"): "seed from _seed(), an int",
    ("survival/engine.py", "default_rng(seed)"): "seed resolved by _resolved_seed",
    ("survival/diagnostics.py", "SeedSequence([int(seed), _LOCAL_SEED_KEY"): "list seed",
    ("survival/_pit.py", "default_rng(seed).permutation(n)"): (
        "the local split's SeedSequence from diagnostics._local_seed, never None"
    ),
    ("survival/_pit.py", "default_rng(seed).spawn(1)"): (
        "the permute_x mutation's child of the same SeedSequence, never None"
    ),
    ("survival/longitudinal.py", "default_rng(self.seed)"): "seed resolved by _resolved_seed",
    ("survival/engine.py", "default_rng()"): "state set from the stored rng_state next line",
    (
        "utils/random.py",
        "twin = np.random.default_rng()",
    ): "state set from a recorded state next line (replay)",
    ("sensitivity/_simulated_confounding_survival.py", "SeedSequence([root_seed"): "list seed",
    ("sensitivity/_simulated_confounding_survival.py", "default_rng(seed)"): "spawned int",
    ("sensitivity/_simulated_confounding_continuous.py", "default_rng(seed)"): "coupling int",
    _TIE_DRAW: "fixed tag and the 53 bits of the unit's seeded coupling uniform for the tied set",
    ("sensitivity/simulated_confounding.py", "SeedSequence([root_seed"): "list seed",
    ("sensitivity/simulated_confounding.py", "default_rng(latent_seed)"): "spawned int",
    ("learners/crossfit.py", "RandomState(seed)"): "seed validated as an integer",
    ("learners/crossfit.py", "RandomState(int(seed))"): (
        "psu_balanced_folds takes an int seed; its caller TMLE._folds resolves None through "
        "_fresh_seed, which marks the fresh entropy"
    ),
    (
        "learners/torch/_core.py",
        "SeedSequence(seed).generate_state",
    ): "seed from resolve_seed, an int",
    ("learners/torch/transformer.py", "default_rng(seed)"): "seed from _joint_seed, an int",
    ("learners/crossfit.py", "SeedSequence(self.random_state)"): "only when random_state is set",
    ("targeting_curves.py", "default_rng([0 if random_state"): "list seed",
    ("riesz/direct.py", "default_rng([0 if seed is None"): (
        "list seed: the draw's seed with the outer fold and member, so inner folds are fixed"
    ),
    ("riesz/longitudinal.py", "default_rng("): (
        "list seed: the draw's seed with the outer fold and stage, so inner folds are fixed"
    ),
    ("inference/bootstrap.py", "default_rng(draw.sequence)"): "spawned sequence",
    ("survival/engine.py", "default_rng(sequence)"): "a bootstrap draw's spawned sequence",
    ("validation/_seeds.py", "SeedSequence(root)"): "validated root",
    ("validation/_seeds.py", "SeedSequence([root"): "list seed",
    ("validation/_continuous_survival_refute.py", "default_rng(seed)"): "resolved seed",
    ("validation/outcome_processes.py", "default_rng(seed)"): "child seed",
    ("validation/_point_generated.py", "default_rng(seed)"): "child seed",
    ("validation/_sampled_refute.py", "default_rng(seed)"): "the sample's child seed",
    ("validation/_longitudinal_plasmode.py", "default_rng(seed)"): "child seed",
    ("validation/_reassignment.py", "default_rng(seed)"): "child seed",
    ("validation/_reassignment_test.py", "SeedSequence([int(root_seed)"): "list seed",
    ("validation/_readings.py", "default_rng(jitter_seed)"): (
        "band_readings refuses a positive jitter without a seed; the caller passes a list-seed int"
    ),
    ("validation/refute.py", "SeedSequence([root_seed"): "list seed",
    ("validation/_planned_refits.py", "np.random.default_rng(root),"): (
        "refute's resolved root, replayed for the banded preflight"
    ),
    ("validation/_planned_refits.py", "np.random.default_rng(0), 0"): (
        "constant: the noise frame's columns only, for counting"
    ),
    ("validation/refute.py", "default_rng(seed)"): "child seed from the resolved root",
    ("validation/_learner_assessment.py", "default_rng(seed)"): (
        "resolve_assessment_seed's root or its child ints"
    ),
    ("validation/_learner_longitudinal.py", "default_rng(seed)"): (
        "the history and density checks' child ints, which learner_assessment passes from "
        "resolve_assessment_seed"
    ),
    ("validation/_learner_families.py", "default_rng(seed)"): (
        "the history test's, the ladders' and the share draws' child ints, which "
        "learner_assessment passes from resolve_assessment_seed"
    ),
    ("validation/_learner_longitudinal.py", "default_rng(0)"): (
        "constant: the rate-timing blocks (redraws, labels, QR, basis), whose values are never read"
    ),
    ("learners/_training_share.py", "default_rng(int(self.seed))"): (
        "the share draw's int seed, set by the drift check"
    ),
    ("validation/refute.py", "np.random.default_rng(seed), observed"): "child seed",
    ("validation/refute.py", "_subset_draw(data, np.random.default_rng(0), fraction)[1:]"): (
        "constant: only the unit and row counts are read, which depend on the data and the "
        "fraction, not the draw"
    ),
    ("longitudinal/structural.py", "SeedSequence([int(random_state)"): "list seed",
    ("longitudinal/structural.py", "SeedSequence([int(self.random_state), _REDRAW_ENTROPY])"): (
        "list seed: a seeded repeated fit's replacement splits, from random_state and a tag"
    ),
    ("longitudinal/frequency.py", "default_rng(0)"): "constant",
    ("validation/_learner_families.py", "np.random.default_rng(0)"): (
        "constant: the plan's one-row-per-cluster sample prices the bound; the check's own draws "
        "come from the check's seed"
    ),
    ("longitudinal/estimator.py", "SeedSequence([entropy"): "list seed",
    ("interventions/_rule_learners.py", "SeedSequence([int(seed)"): "list seed",
    ("estimators/ep.py", "SeedSequence(entropy)"): "list seed",
    ("estimators/atmle.py", "default_rng(random_state)"): "seed resolved by its only caller",
    ("sensitivity/_balance_bands.py", "SeedSequence([int(seed), BALANCE_TAG])"): (
        "list seed: resolve_assessment_seed's root with the balance tag"
    ),
    ("sensitivity/_balance_time_bands.py", "SeedSequence([int(seed), BALANCE_TAG, tag])"): (
        "list seed: resolve_assessment_seed's root with the balance tag and the exposure's tag"
    ),
    ("validation/_weight_calibration.py", "SeedSequence([int(seed), IW_TAG, key])"): (
        "list seed: resolve_assessment_seed's root with the inverse-weight tag and the member key"
    ),
    ("validation/_weight_calibration.py", "default_rng(sequence)"): (
        "the member's SeedSequence on the line above"
    ),
    ("learners/torch/transformer.py", "SeedSequence(seed).spawn(count)"): (
        "the fit's seed from _joint_seed, which notes fresh entropy when random_state is unset"
    ),
    ("learners/torch/transformer.py", 'default_rng(getattr(self, "_split_seed", seed))'): (
        "member 0's seed, or the fit's seed from _joint_seed on the line above"
    ),
    ("inference/_joint_reference.py", "default_rng(_SEED)"): "a fixed seed of the module",
    ("exposure_ranking.py", "default_rng(seed).standard_normal"): (
        "multiplier_seed, validated as an integer by _check_adjustment"
    ),
}


def _draw_sites() -> list[tuple[str, int, str]]:
    sites = []
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        for number, line in enumerate(path.read_text().splitlines(), 1):
            text = line.strip()
            if not _DRAWS.search(text) or text.startswith(("#", ">>>", "...")):
                continue
            if "``" in text or relative.startswith("datasets/"):
                # Prose, and the dataset generators, which no assessment calls.
                continue
            sites.append((relative, number, text))
    return sites


def test_every_generator_seeding_site_is_classified() -> None:
    unclassified = []
    sites = _draw_sites()
    assert [(path, line) for path, _, line in sites].count(_TIE_DRAW) == 1
    for relative, number, text in sites:
        if any(relative == file and fragment in text for (file, fragment) in _SAFE):
            continue
        if relative in _MARKS:
            source = (SRC / relative).read_text().splitlines()
            window = "\n".join(source[max(0, number - 6) : number])
            if "note_fresh_entropy()" in window:
                continue
        unclassified.append(f"{relative}:{number}: {text}")
    assert unclassified == []


def test_removing_a_marker_fails_the_site_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation control for W9 (a)."""
    original = Path.read_text

    def unmarked(self: Path, *args: Any, **kwargs: Any) -> str:
        text = original(self, *args, **kwargs)
        if self.name == "multiplier.py":
            return text.replace("note_fresh_entropy()", "pass")
        return text

    monkeypatch.setattr(Path, "read_text", unmarked)
    with pytest.raises(AssertionError):
        test_every_generator_seeding_site_is_classified()


def test_every_operation_is_classified() -> None:
    """Every operation name that reaches the cache is one the rule knows how to read."""
    names = {f"sensitivity.{name}" for name in SENSITIVITY_ROUTES}
    names |= {
        f"diagnostics.{row}"
        for row in (
            "support",
            "nuisance_models",
            "score_equations",
            "corrections",
            "truncation_curve",
            "refute",
            "calibration",
            "risk_comparison",
            "stability",
            "modifier_stability",
            "targeting_curve",
        )
    }
    names |= {
        "validate",
        "diagnostics.influence",
        "diagnostics.run_all",
        "sensitivity.run_all",
        "sensitivity.derived_risk_ratio",
        # A blip projection's inverse-weight members (X132 Part B), read by the calibration
        # check. It names no capability row, so the rule keeps it, never evicts it.
        "diagnostics.blip_weight_calibration",
        # A family fit's inverse-weight members (X132 Part C), read by the calibration check
        # and inverse_weight_calibration; kept, never evicted, for the same reason.
        "diagnostics.family_weight_calibration",
    }
    literal = re.compile(r'_cached\(\s*[\w.]+,\s*"([^"]+)"')
    found = set()
    for path in SRC.rglob("*.py"):
        found |= set(literal.findall(path.read_text()))
    assert found <= names, found - names
