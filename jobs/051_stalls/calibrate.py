"""A small candidate-error model. Grouped cross-validation is descriptive, with all events of a frame kept together."""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from receiver import OUT


def features(blank, active, rank, logmass, width):
    return np.array([1., min(60., blank)/20, np.clip(active, -5., 12.)/5, np.log1p(rank)/4, max(-10., logmass)/5, width == 512])


def fit(x, y):
    def loss(w):
        score = x@w
        ridge = np.r_[0., w[1:]]*.25
        return np.logaddexp(0., (1.-2*y)*score).sum()+.5*ridge@w, x.T@(expit(score)-y)+ridge
    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method="BFGS")
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


def data():
    with (OUT/"trace.jsonl").open() as f:
        rows = list(map(json.loads, f))
    assert len(rows) == len({r["seed"] for r in rows}) == 24
    block = [(j, e) for j, r in enumerate(rows) for e in r["events"] if e["blank"] >= 0]
    x = [features(e["blank"], e["active"], e["rank"], e["logmass"], e["width"]) for j, e in block]
    return np.array(x), np.array([not e["hit"] for _, e in block], float), np.array([j for j, _ in block])


if __name__ == "__main__":
    x, y, ix = data()
    risk = np.zeros_like(y)
    for fold in range(6):
        subset = ix%6 == fold
        risk[subset] = expit(x[subset]@fit(x[~subset], y[~subset]))
    print("coefficients", fit(x, y).tolist())
    for policy, reject in [("active", x[:, 2] < 0.), ("learned", risk >= .2)]:
        for e in (1, 0):
            print(policy, "blocked", ("wrong" if e else "right"), reject[y == e].sum(), "of", (y == e).sum())
    print("cross-validated Brier scores, intercept and model", y.var(), ((y-risk)**2).mean())

# Fit by the script above. Keep the fitted rule independent of development files when deployed.
WEIGHTS = np.array([1.51350672005, -1.93564231918, -3.5046317323, 1.44723095070, 1.32425261445, .88976031863])
