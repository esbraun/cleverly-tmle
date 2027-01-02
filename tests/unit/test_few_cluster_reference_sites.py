"""Only the allowed modules read a normal or t quantile directly."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


#: The modules allowed to read a normal or t quantile directly, and why.
ALLOWED = {
    "inference/delta.py": "the one home of the reference quantile",
    "inference/_hidden.py": (
        "two shifted normal tails for the empty-prefix allowance only. The interval still "
        "uses the fitted reference, including its cluster degrees of freedom"
    ),
    "inference/multiplier.py": "the pointwise critical value of a band, which refuses a t estimate",
    "validation/nuisance.py": "a Bonferroni calibration screen, not an interval",
    "survival/_pit.py": (
        "the one-sided p-values of the local calibration split test and the per-step path test, "
        "studentized means (Kim and Ramdas 2024, Lemma 2.1): diagnostics, not intervals"
    ),
    "validation/_reassignment_test.py": (
        "the planned false-alarm rate of the reassignment verdicts, a design calculation, not "
        "an interval"
    ),
    "datasets/synthetic.py": "a data generator",
    "datasets/pricing.py": "a data generator",
    "datasets/two_decisions.py": "a data generator's truth quadrature on the normal scale",
    "longitudinal/gformula.py": "an inverse-CDF draw of a Gaussian covariate, not an interval",
    "sensitivity/simulated_confounding.py": "a latent perturbation threshold",
    "riesz/min_distance.py": (
        "the Lasso penalty level Phi^{-1}(1 - c2 / (2p)) of the direct representer, not an interval"
    ),
    "validation/_learner_assessment.py": (
        "the drift flag's power at a stated drift, a normal tail probability, not an interval"
    ),
    "inference/regret.py": (
        "the chance that a fold rule disagrees with the average rule, a normal tail probability "
        "inside the regret estimate; the interval's own quantile comes from the reference"
    ),
    "exposure_ranking.py": (
        "the step-down max-T statistic, the normal quantile of each row's own p-value, which "
        "refuses a row on a t reference"
    ),
}


FORBIDDEN_ATTRIBUTES = {"ppf", "sf", "cdf", "isf"}


FORBIDDEN_NAMES = {"ndtr", "ndtri", "erfinv", "NormalDist"}


def quantile_reads(source: str) -> list[str]:
    """Every normal or t quantile, tail, ``NormalDist`` or ``1.96`` literal in ``source``."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES:
                owner = node.value
                owner_name = (
                    owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, "id", "")
                )
                if owner_name in {"norm", "t"}:
                    found.append(f"{owner_name}.{node.attr}")
            if node.attr in FORBIDDEN_NAMES:
                found.append(node.attr)
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            found.append(node.id)
        elif isinstance(node, ast.Constant) and node.value == 1.96:
            found.append("1.96")
    return found


class TestNoSecondNormalQuantile:
    def test_only_the_allowed_modules_read_a_quantile(self) -> None:
        package = ROOT / "src" / "cleverly"
        offenders = {}
        for path in sorted(package.rglob("*.py")):
            relative = path.relative_to(package).as_posix()
            if relative in ALLOWED:
                continue
            reads = quantile_reads(path.read_text(encoding="utf-8"))
            if reads:
                offenders[relative] = reads
        assert not offenders

    def test_every_allowed_module_still_reads_one(self) -> None:
        package = ROOT / "src" / "cleverly"
        for relative in ALLOWED:
            assert quantile_reads((package / relative).read_text(encoding="utf-8")), relative

    def test_the_empty_prefix_uses_only_tail_probabilities(self) -> None:
        source = (ROOT / "src/cleverly/inference/_hidden.py").read_text(encoding="utf-8")
        assert set(quantile_reads(source)) == {"ndtr"}

    def test_a_stray_call_is_found(self) -> None:
        stray = "from scipy import stats\nz = stats.norm.ppf(0.975)\nw = 1.96\n"
        assert sorted(quantile_reads(stray)) == ["1.96", "norm.ppf"]
