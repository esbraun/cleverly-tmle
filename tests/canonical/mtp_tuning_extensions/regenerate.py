"""Regenerate the X75 tuned-cap extensions at a longitudinal node (``mtp-tuning-extensions``).

Declared, not run: the property phase refuses until the declaration commit sets
``DECLARED_REPLICATES`` from the committed pilot (:mod:`tests.studies.canonical_mtp_tuning_extensions`).
"""

from pathlib import Path

from tests.canonical.regenerate import main
from tests.studies import canonical_mtp_tuning_extensions, mtp_tuning_extensions_properties

if __name__ == "__main__":
    main(
        canonical_mtp_tuning_extensions,
        mtp_tuning_extensions_properties,
        here=Path(__file__).resolve().parent,
    )
