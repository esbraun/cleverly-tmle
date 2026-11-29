"""A committed pilot CSV, read the first time a test asks for its rows.

The hazard study-design modules read their pilots (``pilot.csv.gz``, 14 to 25 MB compressed and
about 140 MB in memory each) at import. Collection imports every test module in every xdist
worker, whether or not the worker's shard runs any of the module's tests, so four of those
frames sat in each of the four workers of every CI shard before its first test. A
:class:`Pilot` reads its file on first use instead, once per process.
"""

from __future__ import annotations

import functools
from pathlib import Path

import pandas as pd

__all__ = ["Pilot"]


@functools.cache
def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


class Pilot:
    """The rows of one pilot file, read on first use.

    Parameters
    ----------
    source : pathlib.Path or pandas.DataFrame
        The committed pilot file, or the rows themselves (a test that stands in for the file).
    """

    def __init__(self, source: Path | pd.DataFrame) -> None:
        self._source = source

    def frame(self) -> pd.DataFrame:
        """Every row, or an empty frame while the file is not committed."""
        source = self._source
        return source if isinstance(source, pd.DataFrame) else _read(source)

    def rows(self, label: str) -> pd.DataFrame:
        """The rows of one pilot label, empty while the file or the label is missing."""
        frame = self.frame()
        return frame.loc[frame["label"] == label] if not frame.empty else frame

    def has_prefix(self, prefix: str) -> bool:
        """Whether some committed label starts with ``prefix``."""
        frame = self.frame()
        return not frame.empty and bool(frame["label"].str.startswith(prefix).any())
