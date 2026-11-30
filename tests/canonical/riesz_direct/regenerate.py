"""Regenerate the ``riesz-direct`` evidence (an undeclared draft; no comparator exists for a direct
minimum-distance representer)."""

from pathlib import Path

from tests.canonical.regenerate import main
from tests.studies import riesz_direct, riesz_direct_properties

if __name__ == "__main__":
    main(
        riesz_direct,
        riesz_direct_properties,
        here=Path(__file__).resolve().parent,
    )
