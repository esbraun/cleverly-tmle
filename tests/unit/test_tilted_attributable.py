"""Two separate solves supply the tilted attributable limits."""

import warnings

import numpy as np
import pandas as pd
import pytest

from cleverly.estimators import TMLE
from cleverly.sensitivity.missingness import missingness_tilt
from tests.unit.test_policy_ratio_interval import _ix, _lr

ROOT = 399826517


def fit(i=0, prob=None, risk=0.05, n=2000, **kw):
    rng = np.random.default_rng([ROOT, 71241, i, 81359, 3759])
    w = rng.binomial(1, 0.25, n)
    a = rng.binomial(1, 0.4, n)
    sparse = w * a == 1
    r = rng.binomial(1, np.where(sparse, prob or 0.9, 0.9))
    y = rng.binomial(1, np.where(sparse, 1.0 if prob is None else 0.95, risk))
    if prob is None:
        r[sparse] = 0
        r[np.flatnonzero(sparse)[:2]] = 1
    data = pd.DataFrame({"Y": np.where(r, y, np.nan), "A": a, "W": w, "R": r})
    args = {
        "outcome_learner": _ix(),
        "treatment_learner": _lr(),
        "missingness_learner": _ix(),
        "cross_fit": False,
        "simultaneous": False,
        "random_state": ROOT,
        "estimands": ("par", "paf"),
    }
    return (
        TMLE(**(args | kw))
        .fit(data, delta="R", outcome="Y", treatment="A", covariates=["W"])
        .single()
    )


def test_two_successes():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        source = fit()
        result = missingness_tilt(source, [-1.0, 0.0, 2.0])
    assert {w.category.__name__ for w in seen} == {"PositivityWarning"}
    assert {c.code for c in result.cautions} == {
        c.code for name in result.estimands for c in source[name].cautions
    }
    assert set(result.assumptions) == {
        note for name in result.estimands for note in source[name].assumptions
    }
    frame = result.to_frame().tail(2)
    assert list(frame.interval_status) == ["targeted", "targeted_descriptive"]
    np.testing.assert_allclose(
        frame[["psi", "ci_lower", "ci_upper"]],
        [[0.093475, 0.047394, 0.140455], [0.573678, 0.383664, 0.752628]],
        rtol=0,
        atol=5e-7,
    )
    assert np.isfinite(frame.std_err).all()
    assert "Missing limits" not in str(result.summary())


def _risk(q, p, t):
    odds = np.exp(t)
    return p * q + (1 - p) * q * odds / (1 - q + q * odds)


def _enumerate(arm, natural, alpha, slopes, F, D, PB, PO, fraction, iid=None):
    """Recompute each whole prefix from scratch using odds and received rows."""
    from scipy.stats import norm

    pop = arm.population
    node = pop.nodes[0]
    w = pop.weights / pop.weights.sum()
    B, O = w @ F, w @ D
    b, c = slopes
    result = 0.0
    for a, t in enumerate(natural.tilt):
        j = arm.chances[0][:, a]
        taken = node.taken == a
        k = natural.kappa[:, a]
        g = natural.chances[0][:, a]
        pi = natural.response[:, a]
        h = w * abs(b * j + c * g)
        l = w * k * b * j / node.bounded[:, a]
        r = w * k * c / pi
        f = taken & np.isfinite(pop.outcome)
        credit = np.sum((l * arm.residuals[0] + r * natural.residuals[0])[f] ** 2)
        u = arm.predictions[0][:, a]
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = h * k / np.where(g > 0, node.raw[:, a], 1.0)
        best = 0.0
        for order, required in ((abs(l + r), None), (raw, None), (-u, 0), (u, 1)):
            ids = sorted(np.flatnonzero(h > 0), key=lambda i: -order[i])
            for n in range(1, len(ids) + 1):
                if n < len(ids) and np.isclose(order[ids[n - 1]], order[ids[n]], atol=0, rtol=1e-9):
                    continue
                rows = np.array(ids[:n])
                values = pop.outcome[rows[f[rows]]]
                if len(values) and (
                    np.ptp(values) or (required is not None and values[0] != required)
                ):
                    continue
                q = 1 - (alpha / 2) ** (1 / len(values)) if len(values) else 1.0
                v = values[0] if len(values) else 0.0
                best = max(
                    best, q * (h[rows] @ k[rows]), h[rows] @ _risk(q, pi[rows], (1 - 2 * v) * t)
                )
                for target in [0.0, 1.0] if not len(values) else [abs(v - q)]:
                    ref = rows[j[rows] == 1]
                    obs = rows[taken[rows]]
                    new_b = np.clip(B + w[ref] @ (_risk(target, PB[ref], t) - F[ref]), 0, 1)
                    new_o = O + w[obs] @ (_risk(target, PO[obs], t) - D[obs])
                    if fraction:
                        if new_o > 8 * np.spacing(
                            max(O, w[obs] @ D[obs], w[obs] @ _risk(target, PO[obs], t))
                        ):
                            delta = abs(B / O - new_b / new_o)
                        else:
                            continue
                    else:
                        delta = abs((new_o - new_b) - (O - B))
                    best = max(best, delta)
                    if not len(values) and iid is not None:
                        i0, n0 = iid

                        def radius(x, v, i0=i0, n0=n0):
                            amounts = -i0 / v + x * n0 / v**2 if fraction else n0 - i0
                            return norm.isf(alpha / 2) * np.linalg.norm(amounts)

                        best = max(
                            best,
                            np.sqrt(
                                max(0, (delta + radius(new_b, new_o)) ** 2 - radius(B, O) ** 2)
                            ),
                        )
        result += max(0.0, (best / norm.isf(alpha / 2)) ** 2 - credit)
    return result


def test_whole_prefixes():
    for noise in (False, True):
        _whole_prefixes(noise)


def _whole_prefixes(noise):
    from cleverly.inference._hidden import Node, PolicyRecord, Population, observed_variance

    rng = np.random.default_rng(730491)
    for case in range(32):
        size = 10
        a = np.arange(size) % 3
        ref = case % 3
        j = np.broadcast_to(np.eye(3)[ref], (size, 3))
        g = rng.dirichlet([2.0, 2.0, 2.0], size)
        p = rng.uniform(0.15, 0.95, g.shape)
        k = rng.uniform(0.1, 1.4, g.shape)
        u = rng.choice([0.1, 0.4, 0.7], g.shape)
        pb, po, F, D = rng.uniform(0.03, 0.97, (4, size))
        y = np.full(size, np.nan)
        y[: case % 7] = rng.integers(2, size=case % 7)
        w = rng.uniform(0.3, 2.0, size)
        w[-1] = 0
        raw = g * p
        raw[1:4] = 0
        res = rng.uniform(-0.3, 0.3, (2, size))
        for ix, scale in (
            (np.arange(size), 1.0),
            (np.arange(size)[::-1], 37.0),
            (rng.permutation(size), 1.0),
        ):
            node = Node(a[ix], (g * p)[ix], raw[ix], np.ones(size, bool))
            pop = Population(np.arange(size), w[ix] * scale, y[ix], (1, None), (node,))
            arm = PolicyRecord(pop, (j[ix],), (u[ix],), (res[0, ix],))
            nat = PolicyRecord(
                pop,
                (g[ix],),
                (u[ix],),
                (res[1, ix],),
                response=p[ix],
                tilt=np.array([2.0, -1.0, 0.0]),
                kappa=k[ix],
            )
            B, O = np.average([F, D], axis=1, weights=w)
            for fraction, slopes in ((False, (-1.0, 1.0)), (True, (-1 / O, B / O**2))):
                alpha = 0.1 if case % 2 else 0.05
                iid = (res[0, ix] / size, res[1, ix] / size) if noise else None
                expected = _enumerate(
                    arm, nat, alpha, slopes, F[ix], D[ix], pb[ix], po[ix], fraction, iid
                )
                actual = observed_variance(
                    arm,
                    nat,
                    alpha,
                    slopes,
                    ratio=((size, B, O, F[ix], D[ix]),),
                    response_pair=(pb[ix], po[ix]),
                    fraction=fraction,
                    iid=iid,
                )
                np.testing.assert_allclose(
                    actual,
                    expected,
                    atol=1e-10,
                    rtol=1e-9,
                    err_msg=f"case {case}, fraction {fraction}",
                )


def test_conditional_oracle():
    from unittest.mock import patch

    from cleverly.inference import _hidden as h

    result = fit()
    original = h._qualifying_cuts

    def known(order, y, *args, **kwargs):
        idx, ends, v, q = original(order, y, *args, **kwargs)
        count = np.cumsum(np.isfinite(y[idx]))[ends]
        return idx, ends, v, np.where((count == 2) & (v == 1), 0.82, q)

    reach = h._reach

    def exact_only(*args, **kwargs):
        if kwargs.get("exact") is not None:
            return reach(*args, **kwargs)
        with patch.object(h, "_qualifying_cuts", original):
            return reach(*args, **kwargs)

    with patch.object(h, "_qualifying_cuts", known), patch.object(h, "_reach", exact_only):
        table = missingness_tilt(result, [2.0]).to_frame()
    b = _risk(0.05, 0.9, 2.0)
    o = 0.9 * b + 0.1 * _risk(0.18, 0.01, 2.0)
    np.testing.assert_allclose(table.ci_lower, [0.051015, 0.400267], atol=5e-7, rtol=0)
    assert (table.ci_lower < [o - b, 1 - b / o]).all()
    assert (table.ci_upper > [o - b, 1 - b / o]).all()


@pytest.mark.parametrize("noise", [True, False])
def test_review_examples(noise, monkeypatch):
    from cleverly.inference import results

    original = results.attributable

    def omit(*args, **kw):
        kw["iid"] = None
        return original(*args, **kw)

    if not noise:
        monkeypatch.setattr(results, "attributable", omit)
    for ref, i in ((True, 5), (False, 76)):
        rng = np.random.default_rng([399, 77001, 8 if ref else 6, i])
        w = rng.choice(2, 2000, p=[0.75, 0.25] if ref else [0.5, 0.5])
        a = rng.binomial(1, np.full(2000, 0.4 if ref else 0.5))
        r = rng.binomial(1, np.where((w == 1) & (a != int(ref)), 0.007 if ref else 0.004, 0.9))
        q = np.array([[0.05, 0.22], [0.1, 0.1]] if ref else [[0.02, 0.02], [0.02, 0.15]])
        y = np.where(r, rng.binomial(1, q[a, w]), np.nan)
        d = pd.DataFrame({"A": a, "R": r, "Y": y, "W": w})
        f = (
            TMLE(
                outcome_learner=_ix(),
                treatment_learner=_lr(),
                missingness_learner=_ix(),
                cross_fit=False,
                simultaneous=False,
                random_state=i,
                estimands=("par", "paf"),
            )
            .fit(d, delta="R", outcome="Y", treatment="A", covariates=["W"])
            .single()
        )
        table = missingness_tilt(f, [2.0]).to_frame().set_index("estimand")
        assert table.interval_status.to_dict() == {
            "par": "targeted" if ref else "targeted_descriptive",
            "paf": "targeted_descriptive",
        }
        if ref:
            np.testing.assert_allclose(
                table.loc["paf", ["ci_lower", "ci_upper"]].astype(float),
                [-1.558394, 0.533738] if noise else [-1.354200, 0.325700],
                rtol=0,
                atol=5e-7,
            )
        else:
            np.testing.assert_allclose(table.ci_lower, [0.139395, 0.833014], rtol=0, atol=5e-7)


def test_tilt_guard():
    from dataclasses import replace

    from cleverly.inference._hidden import observed_variance
    from tests.unit.test_correlated_contrast_interval import _record

    for weights in ([0.0, 1.0, 3.0], [111.0, 37.0, 0.0]):
        arm = _record(np.ones(3, int), np.full(3, np.nan), 0.0, w=np.array(weights))
        p = np.ones((3, 2))
        nat = replace(arm, chances=(p / 2,), response=p, kappa=p, tilt=np.full(2, 2.0))
        for steps in (-1, 0, 8, 9):
            b, o = 0.05, 0.25 + steps * np.spacing(0.25)
            value = observed_variance(
                arm,
                nat,
                0.05,
                (-1 / o, b / o**2),
                ratio=((3, b, o, np.full(3, b), np.full(3, 0.25)),),
                response_pair=(p[:, 0], p[:, 1]),
            )
            if steps == 9:
                from scipy.stats import norm

                expected = (abs(b / o - b / (9 * np.spacing(0.25))) / norm.isf(0.025)) ** 2
                np.testing.assert_allclose(value, expected, rtol=1e-9)
            else:
                assert 0 < value < 100


def widths():
    from scipy.special import expit

    values = []
    for seed in (748301, 748302, 748303):
        rng = np.random.default_rng(seed)
        x, y, z = rng.normal(size=(3, 500))
        a = rng.binomial(1, expit(-0.3 + 0.4 * x - 0.3 * z))
        r = rng.binomial(1, expit(1.6 + 0.3 * y - 0.3 * a))
        event = rng.binomial(1, expit(-2.7 + 0.6 * x + 0.4 * y + 0.5 * a))
        frame = pd.DataFrame(
            {"X": x, "Y": y, "Z": z, "A": a, "R": r, "event": np.where(r, event, np.nan)}
        )
        model = TMLE(
            outcome_learner=_lr(),
            treatment_learner=_lr(),
            missingness_learner=_lr(),
            cross_fit=False,
            simultaneous=False,
            random_state=seed,
            estimands=("par", "paf"),
        )
        fit = model.fit(
            frame, treatment="A", outcome="event", covariates=["X", "Y", "Z"], delta="R"
        ).single()
        f = missingness_tilt(fit, [1.0, 2.0], estimands=["paf"]).to_frame()
        values.extend(f.ci_upper - f.ci_lower)
    return values


def test_shown_width():
    np.testing.assert_allclose(np.median(widths()), 0.6603229927585752, atol=1e-10, rtol=1e-9)


def test_saved_splits_and_plot():
    import matplotlib.pyplot as plt

    from cleverly.estimators.serialize import dumps, loads
    from cleverly.sensitivity.missingness import _targeted_tilt, _tilt_targets

    for repeats in (2, 3):
        f = fit(cross_fit=True, n_folds=3, repeats=repeats)
        before = dumps(f)
        grid = missingness_tilt(f, [0.0, 2.0])
        pd.testing.assert_frame_equal(
            grid.to_frame(),
            missingness_tilt(loads(before), [0.0, 2.0]).to_frame(),
            check_exact=True,
        )
        inputs = {}
        targets = list(_tilt_targets(f).values())
        for _ in range(2):
            tilted = _targeted_tilt(f, targets, 2.0, {0.0: 1.0, 1.0: 1.0}, inputs)
            for name, e in tilted.items():
                row = grid.to_frame().query("gamma==2").set_index("estimand").loc[name]
                np.testing.assert_array_equal(
                    [e.psi, e.std_error, *e.ci], [row.psi, row.std_err, row.ci_lower, row.ci_upper]
                )
                assert f.covariance([name])[0, 0] == f[name].variance
        assert dumps(f) == before
        if repeats == 3:
            fresh = fit(cross_fit=True, n_folds=3, repeats=3)
            pd.testing.assert_frame_equal(
                grid.to_frame(), missingness_tilt(fresh, [0.0, 2.0]).to_frame(), check_exact=True
            )
            e = tilted["paf"]
            np.testing.assert_allclose(
                [e.psi, e.std_error, *e.ci],
                [0.572679, 0.129539, 0.301202, 0.828210],
                atol=5e-7,
                rtol=0,
            )
            figure = grid.plot(estimand="paf")
            assert figure.axes[0].collections
            plt.close(figure)


def test_options_and_reconstruction():
    from unittest.mock import patch

    from cleverly.estimators.serialize import dumps, loads
    from cleverly.inference.results import attributable
    from tests.unit.test_attributable_mar_stack import _estimator, _frame

    for role in ("weighted", "strata", "cluster", "three", "calibrated"):
        multi = role == "three"
        frame = _frame(n=800, arms=3 if multi else 2)
        frame["weight"] = np.where(frame.index % 11, 1.0 + frame.W2, 0.0)
        frame["site"] = frame.index // 4
        names = ("par", "paf")
        options = {
            "weighted": {"weights": "weight"},
            "cluster": {"id": "site"},
            "strata": {"strata": "W2"},
        }.get(role, {})
        model = _estimator(
            names,
            cross_fit=False,
            n_bootstrap=3,
            calibrate_propensity=role == "calibrated",
            **({"reference": 1.0} if multi else {}),
        )
        f = model.fit(
            frame, outcome="Y", treatment="A", delta="Delta", covariates=["W1", "W2"], **options
        ).single()
        direction = {0.0: 2.0, 1.0: -1.0, 2.0: 0.0} if multi else {0.0: 1.0, 1.0: -0.5}
        replay, _ = model.retarget(f.data, f.nuisance, estimands=names)
        with patch("cleverly.inference.results.attributable", wraps=attributable) as calls:
            sweep = missingness_tilt(f, [0.0, 1.0], arm_gamma=direction)
        assert bool(calls.call_count) == (role != "cluster")
        for args, kwargs in calls.call_args_list:
            for mean, surface in zip(args[3:], kwargs["surfaces"], strict=True):
                np.testing.assert_allclose(
                    mean,
                    np.average(surface, weights=args[1].population.weights),
                    atol=1e-10,
                    rtol=1e-9,
                )
        for name in sweep.estimands:
            assert f[name].bootstrap is not None
            np.testing.assert_allclose(replay[name].ci, f[name].ci, rtol=1e-9, atol=1e-10)
        assert np.isfinite(sweep.to_frame()[["ci_lower", "ci_upper"]]).all().all()
        pd.testing.assert_frame_equal(
            sweep.to_frame(),
            missingness_tilt(loads(dumps(f)), [0.0, 1.0], arm_gamma=direction).to_frame(),
            check_exact=True,
        )


def test_tilted_prefix_blocks(monkeypatch):
    """Check both tilted links against direct enumeration across block boundaries."""
    from cleverly.inference import _hidden as h

    monkeypatch.setattr(h, "_CUT_BLOCK", 2)
    test_whole_prefixes()
