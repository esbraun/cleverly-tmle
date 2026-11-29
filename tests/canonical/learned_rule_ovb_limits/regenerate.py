"""Regenerate the learned-rule omitted-variable bound limits (X11 (n2)) under the RM30 run form."""

from pathlib import Path

from tests.canonical.learned_rule_run import run
from tests.studies import learned_rule_ovb_limits, learned_rule_ovb_limits_properties

if __name__ == "__main__":
    run(
        learned_rule_ovb_limits,
        learned_rule_ovb_limits_properties,
        here=Path(__file__).resolve().parent,
    )
