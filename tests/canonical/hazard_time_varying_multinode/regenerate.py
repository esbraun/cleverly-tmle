"""Run each shard with OUTPUT --shard J, then use OUTPUT --collect.

For a red calibration row use hazard_time_varying_multinode_properties.finite_sample_red.
The SE ratio interval must include the arm's expected finite-sample ratio,
coverage must be consistent with 0.95 and diagnosis must find no defect.

See tests/studies/x334-declarations.md for the fixed design and loss rules.
"""

from tests.studies.canonical_hazard_time_varying_multinode import STUDY
from tests.studies.x334_driver import main

if __name__ == "__main__":
    main(STUDY.slug)
