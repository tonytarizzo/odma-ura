"""Keep only likely placements in the costly second pass. Redistribute omitted interference energy."""
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from code_design import Tree, feedback, radio, sparse
from occupancy_model import offset


def screen(s, y, h, factor):
    m = s.model
    raw, _ = radio.estimate(radio.Observation(m, y, s.noise_var, 0))
    power = min(raw, radio.MAX_K*m.pattern_energy.max())
    scores = np.empty(m.p)
    edges = np.r_[0, np.flatnonzero(np.diff(m.pattern_energy))+1, m.p]
    for b, end in zip(edges[:-1], edges[1:]):
        left = max(0., power-m.pattern_energy[b])
        a = m.amplitudes[b, 0]
        v = s.noise_var+left/m.n
        f = a*(y-left*m.mean)/v
        terms = (np.logaddexp(f, -f)-np.log(2.)-a*a/(2*v))[m.positions[b:end]]
        terms[:, 0] = f[m.positions[b:end, 0]]-a*a/(2*v)
        scores[b:end] = terms.sum(1)
    order = np.argsort(-scores, kind="stable")
    # Even the weakest retained bank must admit the full clipped target in the intercept equation.
    length = max(int(radio.MAX_K*m.pattern_energy.max()/m.pattern_energy.min())+1, factor*h)
    ids = np.sort(order[:length])
    tail = order[length:]
    intercept = offset(scores, m.pattern_energy, power)
    other = expit(scores[tail]+intercept) @ m.pattern_energy[tail]
    return ids, other


class Compact:
    def __init__(self, s, y, h, refine, *, method, factor):
        m = s.model
        ids, other = screen(s, y, h, factor)
        kept = SimpleNamespace(p=len(ids), n=m.n, mean=m.mean, code=m.code, positions=m.positions[ids],
                               amplitudes=m.amplitudes[ids], pattern_energy=m.pattern_energy[ids])
        # Pay for the omitted tail as uniform unresolved energy and its coherent mean.
        sub = SimpleNamespace(model=kept, noise_var=s.noise_var+other/m.n)
        shift = other*m.mean
        self.bank = feedback.Feedback(sub, y-shift, h, refine, method=method)
        self.bank.y = y
        self.bank.mean += shift
        self.rank = np.full(m.p, -np.inf)
        self.rank[ids] = self.bank.rank
        self.index = np.full(m.p, -1)
        self.index[ids] = np.arange(len(ids))

    def identify(self, p):
        self.bank.identify(int(self.index[p]))

    def llr(self, p, discrete):
        if self.index[p] == -1:
            raise ValueError("Query outside the selected bank")
        out = self.bank.llr(self.index[p], discrete)
        self.positive = self.bank.positive
        return out


def run(scenario, *, factor=4, odds=True, slack=6):
    if not sparse.route(scenario):
        from code_design import run
        return run(scenario, method="matched")
    if scenario.slots or not np.all(scenario.model.amplitudes == scenario.model.amplitudes[:, :1]):
        raise ValueError("The projection assumes flat, pilot-free packets")
    tree = Tree(scenario.model.code)
    factory = partial(Compact, method="joint" if odds else "joint_sign", factor=factor)
    with patch.object(feedback, "Derivative", lambda maximum: tree), patch.object(feedback.search, "Banks", factory):
        return feedback.search.run(scenario, method="guard", slack=slack)
