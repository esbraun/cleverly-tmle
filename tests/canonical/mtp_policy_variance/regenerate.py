"""Run each shard with OUTPUT --shard J, then use OUTPUT --collect.

See tests/studies/x334-declarations.md for the fixed design and loss rules.
"""

from tests.studies.canonical_mtp_policy_variance import STUDY
from tests.studies.x334_driver import main

if __name__ == "__main__":
    main(STUDY.slug)
