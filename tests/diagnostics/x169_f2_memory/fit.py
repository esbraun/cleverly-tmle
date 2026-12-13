"""Refit ``SELECTION`` (X169-F2) from the records the guard test replays.

The unmargined draw covers each ``tracemalloc`` peak (``p07``) and the margined prediction covers
each resident-set peak (``p06``, ``p08``); the objective is the sum of the margined ratios. Run
from a cleverly-tmle checkout: ``python -m tests.diagnostics.x169_f2_memory.fit``. ``c_stack`` is
a fixed count (four doubles per stacked censoring row), not a fitted constant.
"""

import numpy as np
from scipy.optimize import linprog

from cleverly.longitudinal._memory_guard import MARGIN
from tests.unit.test_survival_ctmle_memory_guard import RECORDS

STACK = 4.0


def main() -> None:
    rows, fixed, peaks, traced = [], [], [], []
    for n, nodes, w, arms, horizons, _folds, _pooled, stack, peak, kind in RECORDS:
        cells = 8.0 * n * nodes
        rows.append([cells, cells * arms, cells * arms * horizons, cells * w])
        fixed.append(8 * STACK * stack)
        peaks.append(peak)
        traced.append(kind == "traced")
    a, f, b, t = np.array(rows), np.array(fixed), np.array(peaks, float), np.array(traced)
    need = np.where(t, b, b / MARGIN)  # a x + f >= need
    res = linprog(
        (a / b[:, None]).sum(0), A_ub=-a, b_ub=f - need, bounds=[(0, None)] * 4, method="highs"
    )
    x = np.ceil(res.x * 100) / 100
    print("status", res.status, "base, plan, kept, width =", x)
    pred = MARGIN * (a @ x + f)
    for record, p, peak, is_traced in zip(RECORDS, pred, b, t, strict=True):
        kind = "traced" if is_traced else "rss"
        print(record[:7], kind, round(p / peak, 3), round(p / MARGIN / peak, 3))


if __name__ == "__main__":
    main()
