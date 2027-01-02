"""Synthetic coverage counts only. No study keys."""

import numpy as np
import pandas as pd
import pytest

from tests.studies import x428


@pytest.mark.parametrize("key", ["par", "paf"])
@pytest.mark.parametrize("n,k", [(2974, 2774), (4000, 3724)])
def test_mixed_subset(n, k, key):
    i = np.arange(4000)
    for hits in (k - 1, k):
        # All excluded rows have the outcome that would argue the other way.
        frame = pd.DataFrame(
            {
                "clusters": (i > 800).astype(int),
                "outcomes": np.where(i >= n, 2, (i > 800).astype(int)),
                "hit": np.where(i >= n, hits < k, i < hits),
            }
        )
        for j in (4, 10):
            v = x428.verdict(j, key, frame)
            assert v["n"] == n and v["hits"] == hits
            assert v["clear"] == ((j == 4) == (hits >= k))
        for j in (0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 12):
            assert x428.verdict(j, key, frame)["clear"] == ((j < 7) == (frame.hit.sum() >= 3724))
        assert x428.verdict(13, key, frame)["clear"] == (key == "par" or frame.hit.sum() < 3724)
        assert x428.verdict(14, key, frame)["reporting"]
        assert x428.verdict(13, key, frame)["reporting"] == (key == "par")
        production = x428.verdict(15, key, frame)
        control = x428.verdict(16, key, frame)
        assert not production["reporting"]
        assert production["clear"] == (frame.hit.sum() >= 3724)
        assert control["reporting"] == (key == "paf")
        assert control["clear"] == (key == "paf" or frame.hit.sum() < 3724)
