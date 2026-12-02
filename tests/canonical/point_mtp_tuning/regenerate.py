"""Regenerate tuned-cap and fitted-policy evidence at a point treatment (``point-mtp-tuning``)."""

from pathlib import Path

from tests.canonical.regenerate import main
from tests.studies import canonical_point_mtp_tuning, point_mtp_tuning_properties

if __name__ == "__main__":
    main(
        canonical_point_mtp_tuning,
        point_mtp_tuning_properties,
        here=Path(__file__).resolve().parent,
    )
