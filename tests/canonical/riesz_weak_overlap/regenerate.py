"""Regenerate the ``riesz-weak-overlap`` evidence (an undeclared draft; no comparator)."""

from pathlib import Path

from tests.canonical.regenerate import main
from tests.studies import riesz_weak_overlap, riesz_weak_overlap_properties

if __name__ == "__main__":
    main(
        riesz_weak_overlap,
        riesz_weak_overlap_properties,
        here=Path(__file__).resolve().parent,
    )
