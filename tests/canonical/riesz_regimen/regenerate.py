"""Regenerate the ``riesz-regimen`` evidence (an undeclared draft; the RieszCML runner joins at
the declaration)."""

from pathlib import Path

from tests.canonical.regenerate import main
from tests.studies import riesz_regimen, riesz_regimen_properties

if __name__ == "__main__":
    main(
        riesz_regimen,
        riesz_regimen_properties,
        here=Path(__file__).resolve().parent,
    )
