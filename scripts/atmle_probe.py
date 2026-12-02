import sys
import numpy as np
sys.path.insert(0, ".")
from cleverly.estimators import atmle
from tests.unit import test_atmle_selection_equivalence as t
basis, multiplier, response, k, _ = t._problem("collinear", 1)
full = atmle._RLoss(basis, multiplier, response, k)
grid = full.grid()
captured = []
orig = atmle._coordinate_descent
def cap(gram, linear, penalty, start):
    captured.append((gram.copy(), linear.copy(), penalty, start.copy()))
    return orig(gram, linear, penalty, start)
atmle._coordinate_descent = cap
full.path(grid[29:30])
gram, linear, penalty, start = captured[0]
np.set_printoptions(precision=17)
slack = atmle._slack(linear, penalty)
print("slack", slack, "penalty", penalty); print("start", start.tolist())
c = start.copy(); d = np.diag(gram).copy(); grad = gram @ c - linear
seen = {}; prev = c.copy()
for s in range(100000):
    for j in range(c.size):
        rho = d[j]*c[j]-grad[j]; new = np.sign(rho)*max(abs(rho)-penalty, 0.0)/d[j]; ch = new-c[j]
        if ch != 0.0: grad += ch*gram[:, j]; c[j] = new
    if s % 10 == 9:
        b = s//10
        active = np.flatnonzero(c); pol = np.zeros_like(c)
        if active.size:
            pol[active] = np.linalg.lstsq(gram[np.ix_(active, active)], linear[active]-penalty*np.sign(c[active]), rcond=None)[0]
        cons = bool(np.all(np.sign(pol[active]) == np.sign(c[active])))
        res = atmle._optimality(gram, linear, penalty, pol); resc = atmle._optimality(gram, linear, penalty, c)
        key = c.tobytes()
        if b < 15 or b % 1000 == 0:
            print(b, "active", active.tolist(), "cons", cons, "res_pol %.3e res_c %.3e" % (res, resc), "max|dc| %.3e" % np.max(np.abs(c-prev)), "recur", seen.get(key))
        if key in seen and b > 20: print('recurs at', b, 'first', seen[key]); break
        seen.setdefault(key, b); prev = c.copy()
        grad = gram @ c - linear
print("distinct states", len(seen))
