"""Compare result frames that hold measured numbers inside JSON text."""

import json
from typing import Any

import pandas as pd


def assert_result_frames_close(left: Any, right: Any, *, rtol: float, atol: float = 0.0) -> None:
    """Allow rounding in the numbers of ``caution_counts`` as in the number columns."""
    plain = {}
    for side, frame in (("left", left), ("right", right)):
        counts = [json.loads(text) for text in frame["caution_counts"]]
        plain[side] = pd.DataFrame(
            [{"row": i, **record} for i, row in enumerate(counts) for record in row]
        )
    pd.testing.assert_frame_equal(
        left.drop(columns="caution_counts"),
        right.drop(columns="caution_counts"),
        rtol=rtol,
        atol=atol,
    )
    pd.testing.assert_frame_equal(plain["left"], plain["right"], rtol=rtol, atol=atol)
