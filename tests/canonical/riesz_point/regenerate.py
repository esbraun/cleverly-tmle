"""Regenerate the ``riesz-point`` evidence (an undeclared draft; the RieszCML runner joins at the
declaration)."""

from pathlib import Path

from tests.canonical.regenerate import main
from tests.studies import riesz_point, riesz_point_properties

if __name__ == "__main__":
    main(
        riesz_point,
        riesz_point_properties,
        here=Path(__file__).resolve().parent,
    )
