"""Fold covariance of a learned regimen, by enumeration and independent refits."""

from __future__ import annotations

import itertools
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logit
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from cleverly.inference.results import estimate_covariance
from cleverly.longitudinal import LTMLE, LearnedRegimen
from cleverly.longitudinal import learned as lr
from cleverly.validation.longitudinal import _longitudinal_scores
from tests.studies import _learned_regimen_law as law
from tests.studies._learned_regimen_k import q_learning
from tests.studies._learned_regimen_k3_law import OutcomeLogistic
from tests.unit import test_longitudinal_learned_regimen as two
from tests.unit import test_longitudinal_learned_regimen_k as many

NAME = two.LABEL
OFF = LearnedRegimen(fold_covariance=False)


def three_folds(frame, *args, **settings):
    """The shared fit at three folds, whose three pairs these tests count one by one."""
    return two.fit(frame, *args, **{"n_folds": 3, **settings})


def _law(patch, kind):
    patch.setattr(law, "Y_BLIP1", (0.3, 1.2) if kind == "only1" else (0, 0))
    patch.setattr(law, "Y_BLIP2", (-0.1, 1.2, 0) if kind == "only2" else (0, 0, 0))
    patch.setattr(law, "L2_MEAN", (0.5, 0.2, 0))
    if kind == "rare":
        patch.setattr(law, "G1", (0.8, -2.5))
        patch.setattr(law, "G2", (-2, 0.3, 0.4))


def _probe(seed, **kw):
    return LTMLE(
        LearnedRegimen(),
        n_folds=3,
        random_state=seed,
        outcome_learner=law.outcome_learner(),
        pseudo_learner=law.declared_node1(),
        treatment_learner=law.nuisance_learner(),
        censoring_learner=law.nuisance_learner(),
        **kw,
    ).fit(law.draw(503, seed), **law.COLUMNS)[NAME]


def test_signed_covariance(monkeypatch):
    _law(monkeypatch, "null")
    negative = _probe(10)
    assert negative.folds.covariance == pytest.approx(-0.00253, abs=5e-6)
    assert negative.std_error == negative.curve_std_error
    positive = _probe(11)
    assert positive.folds.covariance > 0
    assert positive.std_error**2 == pytest.approx(
        positive.curve_std_error**2 + positive.folds.covariance
    )


def _parts(result, frame, columns, train, kind):
    """Q-learning, recursion, treatment and retention fits on precisely train."""
    data = result.data
    k = data.n_times
    hist = many.HISTORY[:k] if k < 4 else [*many.HISTORY, [*many.HISTORY[-1], "L4"]]

    class Bounded(LinearRegression):
        def predict(self, x):
            return np.clip(super().predict(x), 0.35, 0.65)

    pseudo = Bounded if kind == "bounds" else LinearRegression
    rules = q_learning(
        frame,
        train,
        treatment=columns["treatment"],
        censoring=columns["censoring"],
        history=hist,
        outcome="Y",
        outcome_model=lambda: OutcomeLogistic(max_iter=1000),
        pseudo_model=pseudo,
    ).rules
    followed = np.ones(len(frame), bool)
    at_risk = followed.copy()
    product = np.ones(len(frame))
    weights = []
    cap = next(iter(result.fits.values())).trim_threshold
    for t in range(1, k + 1):
        a = frame[f"A{t}"].to_numpy()
        c = frame[f"C{t}"].to_numpy()

        def probability(y, current, t=t, at_risk=at_risk):
            x = np.nan_to_num(data.full_history_design(t, include_current=current))
            rows = train & at_risk
            p = two.logistic().fit(x[rows], y[rows]).predict_proba(x)[:, 1]
            return np.where(y == 1, p, 1 - p)

        g = 0.5 if kind == "known" else probability(a, False)
        retention = 0.9 if kind == "known" else 1 if kind == "uncensored" else probability(c, True)
        at_risk &= c == 1
        followed &= at_risk & (a == rules[:, t - 1])
        factor = g * retention
        product *= factor if cap is None else np.maximum(factor, 1 / cap)
        weights.append(followed / np.clip(product, *result.config.g_bounds))
    q = [np.nan_to_num(frame.Y.to_numpy())]
    terms = []
    for j in reversed(range(k)):
        x = np.nan_to_num(frame[hist[j]].to_numpy())
        rows = train & (weights[j] > 0)
        if j == k - 1:
            pred = OutcomeLogistic(max_iter=1000).fit(x[rows], q[-1][rows]).predict_proba(x)[:, 1]
        else:
            pred = np.clip(pseudo().fit(x[rows], q[-1][rows]).predict(x), 0, 1)
        terms.append(weights[j] * (q[-1] - pred))
        q.append(pred)
    return rules, q, np.column_stack([q[-1], *reversed(terms)])


@pytest.mark.parametrize(
    "kind",
    [
        "two",
        "three",
        "four",
        "rare",
        "only1",
        "only2",
        "bounds",
        "clipped",
        "known",
        "uncensored",
        "trim",
        "constant",
    ],
)
def test_longhand(kind, monkeypatch):
    k = {"three": 3, "four": 4}.get(kind, 2)
    columns = dict({2: two.COLUMNS, 3: many.COLUMNS, 4: many.FOUR}[k])
    n = 1802 if k > 2 or kind == "rare" else 503
    frame = two.panel(n) if k == 2 else many.panel(n, four=k == 4)
    if kind in ("rare", "only1", "only2"):
        _law(monkeypatch, kind)
        frame = law.draw(n, 335)
    settings = two.settings(n_folds=3)
    extra = {}
    if kind == "uncensored":
        frame = frame.dropna().reset_index(drop=True)
        n = len(frame)
        extra["censoring"] = None
    if kind == "constant":
        frame.loc[(frame.A1 == 1) & (frame.A2 == 1) & (frame.C2 == 1), "Y"] = 1.0
    if kind == "known":
        extra.update(
            treatment_probabilities=np.full((n, k), 0.5),
            censoring_probabilities=np.full((n, k), 0.9),
        )
        settings["ratio_trim"] = 0.99
    if kind == "trim":
        settings["ratio_trim"] = 0.95
    if kind == "bounds":
        settings["node_bounds"] = {1: (0.35, 0.65)}
    if kind == "clipped":
        settings["g_bounds"] = (0.25, 1.0)
    result = LTMLE(LearnedRegimen(), **settings).fit(frame, **(columns | extra))
    estimate = result[NAME]
    if kind == "clipped":
        # The bound binds, so a pair that ignored it would move by other amounts.
        fitted = next(iter(result.fits.values()))
        assert np.mean(fitted.cumulative != fitted.cumulative_unbounded) > 0.1
    if kind == "constant":
        assert estimate.inference == "constant_node_plugin" and estimate.node is None
    if kind == "trim":
        assert estimate.inference == "trimmed_ratio_plugin"
    if kind == "known":
        assert np.isfinite(estimate.std_error)
    a = result.repeats[0].folds.assignment
    own = [_parts(result, frame, columns, a != i, kind)[2] for i in range(3)]
    moves = np.zeros((3, 3))
    for u, v in itertools.combinations(range(3), 2):
        _, _, other = _parts(result, frame, columns, (a != u) & (a != v), kind)
        for first, second in ((u, v), (v, u)):
            pieces = (own[first] - other)[a == first].sum(axis=0) / n
            moves[first, second] = pieces.sum()
    assert estimate.folds is not None
    np.testing.assert_allclose(estimate.folds.transfers[0], moves, atol=1e-8)
    c = float(np.sum(moves * moves.T))
    assert estimate.folds.covariance == pytest.approx(c, abs=1e-9)
    assert estimate.plugin_std_error**2 == pytest.approx(
        estimate.curve_std_error**2 + max(c, 0), abs=1e-9
    )


G1, G2 = 0.4, (0.35, 0.6)  # P(A1 = 1), P(A2 = 1 | L)
PL = (0.3, 0.6)  # P(L = 1 | A1)


def QY(a1, level, a2):
    return 0.3 + 0.2 * a1 * level + 0.25 * a2 * (1 - level) - 0.1 * a1 * a2


ROWS = list(itertools.product((0, 1), repeat=4))


def b(p, x):
    return p if x else 1 - p


PROB = np.array(
    [
        b(G1, a1) * b(PL[a1], level) * b(G2[level], a2) * b(QY(a1, level, a2), y)
        for a1, level, a2, y in ROWS
    ]
)


def mean(rows, pick, value):
    v = [value(r) for r in rows if pick(r)]
    return sum(v) / len(v) if v else 0.5


def nuisance(rows):
    """Backward Q-learning, then the recursion of its rule, on ``rows``."""
    d2, carried = {}, {}
    for a1, level in itertools.product((0, 1), repeat=2):
        q = [
            mean(rows, lambda r, key=(a1, level, a2): r[:3] == key, lambda r: r[3]) for a2 in (0, 1)
        ]
        d2[a1, level] = int(q[1] > q[0])
        carried[a1, level] = q[d2[a1, level]]
    v = [
        mean(rows, lambda r, a1=a1: r[0] == a1, lambda r, a1=a1: carried[a1, r[1]]) for a1 in (0, 1)
    ]
    d1 = int(v[1] > v[0])
    q2 = {
        level: mean(
            rows,
            lambda r, level=level: r[0] == d1 and r[1] == level and r[2] == d2[d1, level],
            lambda r: r[3],
        )
        for level in (0, 1)
    }
    q1 = mean(rows, lambda r: r[0] == d1, lambda r: q2[r[1]])
    return d1, (d2[d1, 0], d2[d1, 1]), q2, q1


def curve(fit):
    d1, d2, q2, q1 = fit
    a, level, c, y = np.array(ROWS).T
    first = a == d1
    second = first & (c == np.take(d2, level))
    masks = SimpleNamespace(following=lambda t: (first, second)[t - 1])
    plan = SimpleNamespace(masks=lambda data: masks)
    g = np.full(16, b(G1, d1))
    cumulative = np.column_stack((g, g * np.where(c, np.take(G2, level), 1 - np.take(G2, level))))
    mech = SimpleNamespace(cumulative=lambda *args: cumulative)
    return lr._regimen_curve(
        SimpleNamespace(n_times=2),
        (plan, mech),
        (0, 1),
        {1: np.full(16, q1, dtype=float), 2: np.array([q2[i] for i in level])},
        y,
    )


def test_identity():
    ALL = {}
    for size in (1, 2):
        for s in itertools.product(range(16), repeat=size):
            ALL[s] = curve(nuisance([ROWS[i] for i in s]))
    MEAN = {s: PROB @ c for s, c in ALL.items()}
    pair = exact = raw = 0.0
    for s in itertools.product(range(16), repeat=3):
        p = PROB[s[0]] * PROB[s[1]] * PROB[s[2]]
        u, v, w = s
        dv, du, duv = (u, w), (v, w), (w,)  # training rows without v, without u, without both
        Fv, Fu = ALL[dv][v] - MEAN[dv], ALL[du][u] - MEAN[du]
        Tv = Fv - (ALL[duv][v] - MEAN[duv])
        Tu = Fu - (ALL[duv][u] - MEAN[duv])
        pair += p * Fu * Fv
        exact += p * Tv * Tu
        raw += p * (ALL[dv][v] - ALL[duv][v]) * (ALL[du][u] - ALL[duv][u])
    assert pair == pytest.approx(0.190265067412, abs=1e-12)
    assert exact == pytest.approx(pair, abs=1e-12)
    assert raw == pytest.approx(0.209375362, abs=5e-10)


def test_readers(monkeypatch):
    frame = two.panel(503, 10)
    result = two.fit(frame)
    base = two.fit(frame, OFF)
    e, old = result[NAME], base[NAME]
    assert e.folds.added > 0
    assert e.psi == old.psi
    assert e.curve_std_error == old.std_error
    np.testing.assert_array_equal(e.influence_curve, old.influence_curve)
    assert e.ci[0] < old.ci[0] < old.ci[1] < e.ci[1]
    assert _longitudinal_scores(result, tolerance=1e-4) == _longitudinal_scores(
        base, tolerance=1e-4
    )
    assert result.config.regimens != base.config.regimens
    assert result.config.plan_fingerprints == base.config.plan_fingerprints
    assert old.folds is None
    assert "no_fold_covariance" in base.config.support_key.qualifiers
    assert "no_fold_covariance" not in result.config.support_key.qualifiers
    assert old.support.label == e.support.label == "experimental"
    assert f"{e.curve_std_error:.3g}" in str(result.summary())
    assert pickle.loads(pickle.dumps(result))[NAME].folds.covariance == e.folds.covariance
    assert result.covariance()[0, 0] == pytest.approx(e.std_error**2)
    assert estimate_covariance(result.estimates, [NAME])[0, 0] == pytest.approx(e.std_error**2)
    slope = 1 / (e.psi * (1 - e.psi))
    assert abs(e.wald_test(0.5).statistic) == pytest.approx(
        abs(logit(e.psi)) / (slope * e.std_error)
    )
    for fn, m in [(lambda p: logit(p[0]), slope), (lambda p: 1 - p[0], -1)]:
        derived = result.contrast(fn, [NAME])
        assert derived.folds.covariance == pytest.approx(e.folds.covariance * m**2)
    (fitted,) = result.fits.values()
    plan = lr.learned_plan(LearnedRegimen(), result.data).with_assignment(fitted.assignment)
    z = lr._regimen_curve(
        result.data,
        (plan, result.mechanism),
        result.config.g_bounds,
        {s.time: s.targeted for s in fitted.steps},
        lr.seed_carried(result.data, result.scaler, horizon=2),
    )
    np.testing.assert_allclose(
        z, fitted.influence_curve_scaled + fitted.psi_scaled, atol=1e-12, rtol=0
    )
    current = two.fit(frame, n_folds=2)
    assert current[NAME].inference == "constant_node_plugin"
    assert current[NAME].folds is None
    monkeypatch.setattr(LTMLE, "_check_levels", False)
    short = two.fit(frame, n_folds=2)
    assert short[NAME].folds is None and short[NAME].support.label == "experimental"
    assert "no_fold_covariance" in short.config.support_key.qualifiers
    assert np.isfinite(short[NAME].std_error)
    with pytest.raises(ValueError):
        LearnedRegimen(fold_covariance=1)


def test_plot():
    pytest.importorskip("matplotlib")
    from cleverly.plotting import _diagnostics, forest

    result = two.fit(two.panel(503, 10))
    e = result[NAME]
    curve = e.influence_curve
    assert _diagnostics._variance_gap(e, result, float(np.sum(curve**2)), 503, 503)
    figure = forest(result)
    drawn = np.concatenate(
        [
            np.asarray(s)[:, 0]
            for ax in figure.axes
            for c in ax.collections
            if hasattr(c, "get_segments")
            for s in c.get_segments()
        ]
    )
    for limit in e.ci:
        assert np.min(abs(drawn - limit)) < 1e-9


def test_scale():
    f = two.panel(503)
    f["Y"] = 0.1 + 0.75 * f.Y + 0.05 * np.random.default_rng(2).random(len(f))

    def fit(scale):
        return two.fit(
            f.assign(Y=f.Y * scale), outcome_learner=LinearRegression(), q_bounds=(0, scale)
        )[NAME]

    a, b = fit(1), fit(10)
    assert abs(a.folds.covariance) > 1e-6
    assert b.folds.covariance == pytest.approx(100 * a.folds.covariance)


def test_zero(monkeypatch):
    f = two.panel(503)

    def fixed(data, plan, **kw):
        codes = np.column_stack((f.W1 > 0.2, f.L2 > -0.1)).astype(float)
        return codes, np.zeros_like(codes), ()

    monkeypatch.setattr(lr, "_learn_in_fold", fixed)
    settings = two.settings(
        outcome_learner=DummyRegressor(strategy="constant", constant=0.5),
        pseudo_learner=DummyRegressor(strategy="constant", constant=0.5),
    )
    f["Y"] = 0.1 + 0.8 * f.Y

    def fit(**extra):
        return LTMLE(LearnedRegimen(), q_bounds=(0, 1), **settings).fit(f, **two.COLUMNS, **extra)[
            NAME
        ]

    assert 0 < abs(fit().folds.covariance) < 0.001

    class Never(two.logistic().__class__):
        def fit(self, *args, **kwargs):
            raise AssertionError("known mechanism fitted")

    settings.update(treatment_learner=Never(), censoring_learner=Never())
    e = fit(
        treatment_probabilities=np.full((503, 2), 0.5),
        censoring_probabilities=np.full((503, 2), 0.9),
    )
    assert e.folds.covariance == 0


@pytest.mark.parametrize("failure", ["prefix", "followers", "value", "runtime", "moves"])
def test_pair_failure(failure, monkeypatch):
    f = two.panel(503)
    a = three_folds(f, OFF).folds.assignment
    if failure == "prefix":
        f.loc[(a == 2) & (f.A1 == 1) & (f.A2 == 1), "A2"] = 0
    base = three_folds(f, OFF)
    original = lr._learn_in_fold
    calls = []

    def stub(data, plan, **kw):
        if kw["fold"] is None:
            calls.append(1)
            if failure == "followers":
                codes = np.zeros((data.n, 2))
                codes[:, 1] = 1 - np.nan_to_num(f.A2)
                return codes, np.zeros_like(codes), ()
            if failure == "value":
                raise ValueError("pair failed")
            if failure == "runtime":
                raise RuntimeError("defect")
        return original(data, plan, **kw)

    monkeypatch.setattr(lr, "_learn_in_fold", stub)
    if failure == "moves":

        def broken(*args):
            raise ValueError("bad sum")

        monkeypatch.setattr(lr, "transfer_from_moves", broken)
        with pytest.raises(ValueError, match="bad sum"):
            three_folds(f)
        return
    if failure == "runtime":
        with pytest.raises(RuntimeError, match="defect"):
            three_folds(f)
        return
    with pytest.warns(UserWarning, match="without fold 0 and fold 1"):
        result = three_folds(f)
    assert bool(calls) == (failure != "prefix")
    assert result[NAME].folds is None
    assert result[NAME].psi == base[NAME].psi
    assert result[NAME].std_error == base[NAME].std_error
    assert result[NAME].support.label == "experimental"
    assert "no_fold_covariance" in result.config.support_key.qualifiers
    assert "leaves out" in result[NAME].support.reason


def test_pair_locality(monkeypatch):
    frame = two.panel(503)
    original = lr.untargeted_recursion
    captured = []

    def capture(data, plan, **kwargs):
        nodes = original(data, plan, **kwargs)
        captured.append((plan.values.copy(), [s.initial.copy() for s in nodes]))
        return nodes

    monkeypatch.setattr(lr, "untargeted_recursion", capture)
    a = three_folds(frame).folds.assignment
    changed = frame.copy()
    changed.loc[a != 2, "Y"] = 1 - frame.Y
    three_folds(changed)
    assert len(captured) == 6
    np.testing.assert_array_equal(captured[0][1], captured[3][1])
    rules, q, _ = _parts(three_folds(frame, OFF), frame, two.COLUMNS, a == 2, "two")
    for idx in (0, 3):
        codes, initial = captured[idx]
        np.testing.assert_array_equal(codes, rules)
        for j, pred in enumerate(initial):
            rows = (
                ((frame.C1 == 1) & (rules[:, 0] == frame.A1))
                if j == 0
                else np.ones(len(frame), bool)
            )
            np.testing.assert_allclose(pred[rows], q[j + 1][rows], atol=1e-8)


def test_workers(monkeypatch):
    f = two.panel(503)

    def fit(jobs):
        return three_folds(
            f, n_jobs=jobs, pseudo_learner=RandomForestRegressor(n_estimators=4, random_state=7)
        )[NAME]

    parallel = fit(2)
    original = lr._learn_in_fold
    seen = []

    def track(*args, **kw):
        if kw["fold"] is None:
            seen.append(tuple(np.flatnonzero(kw["train"])))
        return original(*args, **kw)

    monkeypatch.setattr(lr, "_learn_in_fold", track)
    serial = fit(1)
    assert len(seen) == len(set(seen)) == 3
    np.testing.assert_array_equal(serial.folds.transfers, parallel.folds.transfers)


def test_replicate_refusal():
    from cleverly.longitudinal import LongitudinalData
    from tests.unit.test_replicate_weights_longitudinal import KW, _jk1_frame

    frame, design = _jk1_frame()
    data = LongitudinalData.from_frame(frame, **KW, replicates=design)
    two._refused(
        lambda: LTMLE(LearnedRegimen(), **two.settings()).fit(data),
        "replicates=",
    )


def test_memory_phase():
    from dataclasses import replace

    from cleverly.longitudinal import _memory_guard as guard

    data = two.fit(two.panel(503), OFF).data

    def counts(option, folds):
        return guard.fit_counts(
            LTMLE(option, **two.settings(n_folds=folds)),
            data,
            plans=4,
            horizons=(2,),
            folds=folds,
            repeats=1,
            paths=None,
            multinode=True,
            later=True,
            learned_nodes=2,
        )

    one = counts(LearnedRegimen(), 3)
    assert one.learned_pairs == 3
    assert counts(OFF, 3).learned_pairs == counts(LearnedRegimen(), 2).learned_pairs == 0
    assert guard.predicted_bytes(one) > guard.predicted_bytes(counts(OFF, 3))
    for jobs in (1, 2, 4):
        prediction = guard.predict(replace(one, jobs=jobs))
        assert prediction.workers >= min(3, jobs) * guard.draw_bytes(replace(one, folds=1, plans=5))


@pytest.mark.parametrize(
    ("name", "coverage", "ratio", "action"),
    [
        ("U1", (0.91, 0.94), (0.96, 1.03), "revert term"),
        ("U8", (0.91, 0.94), (1.2, 1.3), "limit with owner"),
        ("R1", (0.91, 0.94), (0.89, 0.94), "wait"),
        ("O1", (0.91, 0.94), (0.90, 0.94), "limit with owner"),
        ("O2", (0.90, 0.94), (0.94, 1.08), "wait"),
        ("P1", (0.93, 0.97), (1.01, 1.08), "conservative by up to about 10%, shortfall with owner"),
        ("P2", (0.93, 0.99), (1.01, 1.08), "revert term"),
        ("U9", (0.94, 0.96), (0.92, 0.94), "fresh cell on new seeds sized from both runs"),
        ("N1", (0.88, 0.92), (0.7, 0.8), "void and redesign"),
        ("N2", (0.94, 0.98), (1.07, 1.25), "void and redesign"),
    ],
)
def test_disposition(name, coverage, ratio, action):
    from tests.studies.evidence.inference import Interval
    from tests.studies.learned_regimen_fold_covariance import disposition

    verdict = disposition(
        name, Interval(*coverage), Interval(*ratio), True, missing=0.02, fallback=0.02
    )
    assert verdict["after_diagnosis"] == action
    assert verdict["diagnose_first"] == bool(verdict["red"])
    # A conservative reading keeps the band rule's verdict: the row is red and listed.
    assert verdict["red"], "every case here misses a gate"


def _pilot(ratio, size=4000):
    """Pilot rows of a cell whose reported standard error is ``ratio`` times the error's SD."""
    rng = np.random.default_rng(7)
    error = rng.standard_normal(size)
    se = ratio * (1 + 0.1 * rng.standard_normal(size))
    return [
        {"shown": True, "estimate": e, "truth": 0.0, "se": s, "covered": bool(abs(e) <= 1.96 * s)}
        for e, s in zip(error, se, strict=True)
    ]


def test_sizing_is_the_smallest_step_that_reaches_the_share_and_never_exceeds_the_cap():
    from tests.diagnostics.x335_fold_covariance import run

    rows = _pilot(1.0)
    size, probability = run.recommend("U1", rows, 1000, share=0.02)
    assert 1 - probability <= 0.02
    assert 1 - run.chance("U1", rows, size - run.STEP)[0] > 0.02
    # At the edge of the band no size reaches the share: the recommendation stops at the cap.
    size, probability = run.recommend("U1", _pilot(0.935), 8000, share=0.02)
    assert size <= run.MOST and 1 - probability > 0.02


def test_reported_cells_wait_for_nothing():
    from tests.studies.evidence.inference import Interval
    from tests.studies.learned_regimen_fold_covariance import disposition

    verdict = disposition(
        "S7", Interval(0.8, 0.9), Interval(0.8, 0.9), True, missing=0.5, fallback=0.5
    )
    assert verdict == {"red": [], "diagnose_first": False, "after_diagnosis": "reported"}


def test_attempts():
    from tests.studies.learned_regimen_fold_covariance import summarize

    rows = [
        {
            "shown": True,
            "status": "influence_curve",
            "corrected": i != 0,
            "fallback": i == 0,
            "cause": "",
            "plugin": True,
            "covered": True,
            "truth": 0.5,
            "estimate": 0.5 + np.sin(i) * 0.01,
            "se": 0.007,
        }
        for i in range(100)
    ]
    for why in ("refused", "truncated_cumulative"):
        rows.append(
            {
                "shown": False,
                "status": why,
                "corrected": False,
                "fallback": False,
                "cause": why,
                "plugin": False if why != "refused" else None,
            }
        )
    summary = summarize("U1", rows)
    assert summary["attempts"] == 102
    assert summary["intervals"] == 100 and summary["corrected"] == 99
    assert summary["pair_fallbacks"] == summary["refused"] == summary["withheld"] == 1
    assert summary["coverage"] == 1 and summary["plugin_coverage"] == 100 / 101
