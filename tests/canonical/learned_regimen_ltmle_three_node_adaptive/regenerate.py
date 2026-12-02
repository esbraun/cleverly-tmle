"""Regenerate the adaptive learned three-node regimen evidence (X11 (b2)(1)) under the RM30 run
form."""

from pathlib import Path

from tests.canonical.learned_rule_run import run
from tests.studies import (
    learned_regimen_ltmle_three_node_adaptive,
    learned_regimen_ltmle_three_node_adaptive_properties,
)

if __name__ == "__main__":
    run(
        learned_regimen_ltmle_three_node_adaptive,
        learned_regimen_ltmle_three_node_adaptive_properties,
        here=Path(__file__).resolve().parent,
    )
