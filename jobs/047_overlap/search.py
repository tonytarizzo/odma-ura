"""Held-out interference estimates and selective discrete marginalization for DEC-38."""
import math
from time import perf_counter
from unittest.mock import patch

import numpy as np
import radio
from framework.polar_conditional_serial import _occupancy, SerialMoments, update
from framework.polar_tractable import Work


class Banks:
    """Initial scores omit an eighth of the positions for the corresponding interference estimate."""
    def __init__(self, s, y, h, refine=False):
        model = s.model
        pos = model.positions
        self.model, self.y, self.noise = model, y, s.noise_var
        self.mean = np.zeros(model.n)
        self.var = np.full(model.n, s.noise_var)
        if refine:
            const = np.array(model.keys, dtype=object) == 0
            prior = SerialMoments(pos, model.amplitudes, const, model.n, y, s.noise_var, h)
            self.rank, self.pi = update(prior), prior.pi
        else:
            # Each of the three energy groups uses a single amplitude. Evaluate each scalar function once per use.
            v = s.noise_var + (h-1)/model.n
            self.rank = np.empty(model.p)
            held = np.empty((model.p, 8))
            for i in range(3):
                ids = np.flatnonzero(radio.GROUP == i)
                a = model.amplitudes[ids[0], 0]
                field = y*(a/v)
                lookup = np.logaddexp(field, -field)-math.log(2.)-a*a/(2*v)
                at = pos[ids]
                terms = lookup[at]
                terms[:, 0] = field[at[:, 0]]-a*a/(2*v)
                self.rank[ids] = terms.sum(1)
                group = np.arange(len(ids))[:, None]*8 + at%8
                folds = np.bincount(group.ravel(), weights=terms.ravel(), minlength=len(ids)*8).reshape(-1, 8)
                held[ids] = self.rank[ids, None]-folds
            self.pi = _occupancy(held, h)
        for start in range(0, model.p, 1024):
            p = np.arange(start, min(model.p, start+1024))
            at = pos[p]
            q = self.pi[p[:, None], at%8]
            w = model.amplitudes[p]**2*q
            w[:, 0] *= (1-q[:, 0])
            self.var += np.bincount(at.ravel(), weights=w.ravel(), minlength=model.n)
            np.add.at(self.mean, at[:, 0], model.amplitudes[p, 0]*q[:, 0])
        self.cleared = np.zeros(model.p, bool)
        # Store two best nonconstant contributions. Remaining terms share a Gaussian residual.
        top = np.argsort(-self.pi.max(1), kind="stable")[:4*h]
        ids = pos[top, 1:].ravel()
        masks = np.repeat(top, model.code.n-1)
        strength = self.pi[masks, ids%8]*model.pattern_energy[masks]
        self.rivals = []
        for _ in range(2):
            best = np.full(model.n, -1.)
            np.maximum.at(best, ids, strength)
            loc = np.flatnonzero((strength >= 0) & (best[ids] == strength))
            idx = np.full(model.n, -1, int)
            idx[ids[loc]] = masks[loc]
            self.rivals.append(idx)
            strength[masks == idx[ids]] = -1

    def contribution(self, p):
        at, a = self.model.positions[p], self.model.amplitudes[p]
        q = self.pi[p, at%8]
        w = a*a*q
        w[0] *= 1-q[0]
        return at, a[0]*q[0], w

    def identify(self, p):
        at, b, w = self.contribution(p)
        self.mean[at[0]] -= b
        self.var[at] -= w
        self.cleared[p] = True

    def llr(self, p, discrete):
        at, b, w = self.contribution(p)
        a = self.model.amplitudes[p]
        y = self.y[at]-self.mean[at]
        y[0] += b
        v = self.var[at]-w
        if discrete:
            first, second = (indices[at] for indices in self.rivals)
            r = np.where((first == p) | self.cleared[first], second, first)
            ok = (r >= 0) & (r != p) & ~self.cleared[r]
            prob = np.where(ok, self.pi[r, at%8], 0.)
            amp = self.model.amplitudes[r, 0]
            v -= prob*amp**2
        if not np.isfinite(v).all() or np.any(v < self.noise-1e-12):
            raise ArithmeticError("Invalid residual variance")
        llr = 2*a*y/v
        bias = -a*a/(2*v)
        if discrete:
            def mixture(u):
                f = u*amp/v
                return np.log(1-prob+prob*np.exp(-amp**2/(2*v))*np.cosh(f))
            correction = mixture(y-a)
            llr += correction-mixture(y+a)
            bias += correction
        # Log ratio of this full BPSK candidate to a blank placement, before the sign-dependent term.
        self.positive = (a*y/v+bias-(mixture(y) if discrete else 0.)).sum()
        return llr


def native(s, method):
    start = perf_counter()
    model, y = s.model, s.y.copy()
    work, accepted, valid, rounds = Work(model), {}, set(), []
    calls = held = 0
    for step in range(30):
        h = s.k-len(accepted)
        if h == 0:
            break
        full = -(h-1)*math.log1p(-model.code.n/model.n) >= math.log(2.)
        use_old = full and method in ("late", "late_mix")
        weighted = h >= 16
        if use_old:
            const = np.array(model.keys, dtype=object) == 0
            bank = SerialMoments(model.positions, model.amplitudes, const, model.n, y, s.noise_var, h)
            rank = update(bank)
        elif weighted:
            bank = Banks(s, y, h, refine=full and method in ("refined", "guard", "soft"))
            rank = bank.rank
        if weighted:
            held += 1
            queue = np.argsort(-rank, kind="stable")[:h+5]
        else:
            queue = work.patterns(y, h+5)
        current = []
        for p in queue:
            at = model.positions[p]
            if use_old:
                llr = bank.llr(p)
            elif weighted:
                llr = bank.llr(p, method in ("late_mix", "mix", "refined", "guard"))
            else:
                llr = 2*model.amplitudes[p]*y[at]/(s.noise_var+(h-1)/model.n)
            payloads, _ = model.code.decode_list(llr)
            calls += 1
            words = [model.word(p, data) for data in payloads]
            valid.update(words)
            if words and words[0] not in accepted:
                word = words[0]
                if method == "guard" and weighted:
                    log_ratio = bank.positive - llr[model.code.encode(payloads[0]) == 1].sum()
                    if log_ratio < model.B*math.log(2.)-math.log(h-len(current)):
                        continue
                accepted[word] = step
                current.append(word)
                if weighted:
                    y[at] -= model.symbols(word)[1]
                    bank.identify(int(p))
                if len(accepted) == s.k:
                    break
        rounds.append(len(current))
        if not current:
            break
        if not weighted:
            for word in current:
                p, values = model.symbols(word)
                y[model.positions[p]] -= values
    return accepted, dict(calls=calls, rounds=rounds, held_rounds=held, seconds=perf_counter()-start, valid_ids=sorted(valid))


def run(scenario, *, method, slack=0):
    if method not in ("late", "late_mix", "mix", "moments", "guard", "refined", "soft"):
        raise ValueError("Unknown interference method")
    with patch.object(radio.transfer, "native", lambda s: native(s, method)):
        return radio.run(scenario, fitted=True, slack=slack)
