"""Cross-check the physical signed competitor mixtures by direct summation on a small bank."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

from paired import radio
from feedback import Feedback
from mixture import Double


class Interference(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(48111)
        n, p = 725, 36
        self.group = np.repeat(np.arange(3), p//3)
        pos = np.stack([rng.choice(n, 256, replace=False) for _ in self.group])
        power = radio.LEVELS[self.group]
        amp = np.ones_like(pos)*np.sqrt(power[:, None]/256)
        mean = np.bincount(pos[:, 0], amp[:, 0], minlength=n)/p
        m = SimpleNamespace(positions=pos, amplitudes=amp, mean=mean, pattern_energy=power, n=n, p=p, code=SimpleNamespace(n=256))
        self.s = SimpleNamespace(model=m, noise_var=.003, y=rng.normal(0., np.sqrt(18/n+.003), n))

    def test_direct(self):
        s = self.s
        for method in ("joint", "joint2", "joint_rank", "double"):
            with patch.object(radio, "N", s.model.n), patch.object(radio, "GROUP", self.group):
                bank = Double(s, s.y, 18) if method == "double" else Feedback(s, s.y, 18, refine=True, method=method)
            queue = np.argsort(-bank.rank, kind="stable")[:23]
            for p in queue[:4]:
                llr = bank.llr(p, True)
                plus = []
                for j, site in enumerate(s.model.positions[p]):
                    expected, guard = self.direct(bank, p, site, s.model.amplitudes[p, j], method)
                    self.assertAlmostEqual(llr[j], expected)
                    plus.append(guard)
                self.assertAlmostEqual(bank.positive, sum(plus))
                bank.identify(p)

    def test_mask_diagnostic(self):
        from snapshot import demap
        masks = np.array([0, 2, 12, 25, 35, 35])
        s = self.s
        positions = s.model.positions[masks]
        amps = s.model.amplitudes[masks]
        signs = np.random.default_rng(4803).uniform(-1., 1., size=positions.shape)
        for mu in (None, signs):
            actual = demap(s, masks, mu)
            for j, site in enumerate(positions[0, 1:], 1):
                offsets = [(0., 1.)]
                for p, i in zip(*np.nonzero(positions == site)):
                    if not p:
                        continue
                    m = 1. if i == 0 else (mu[p, i] if mu is not None else 0.)
                    offsets = [(x+a*amps[p, i], w*(1+a*m)/2) for x, w in offsets for a in (1, -1)]
                x, w = np.array(offsets).T
                vals = s.y[site]-x+np.array([[-1.], [1.]])*amps[0, j]
                pos, neg = logsumexp(-.5*vals**2/s.noise_var, b=w, axis=1)
                self.assertAlmostEqual(actual[0, j], pos-neg)

    def direct(self, b, tag, site, a, method):
        m = b.model
        y, v = self.s.y[site], self.s.noise_var
        discrete = []
        for r in b.rivals:
            p = r[site] if method == "double" else r[site]//256
            if p >= 0 and p != tag and not b.cleared[p]:
                discrete.append(p)
        discrete = discrete[:2 if method == "double" else 1]
        terms = [(0., 1.)]
        for p, j in zip(*np.nonzero(m.positions == site)):
            if p == tag or b.cleared[p]:
                continue
            if method == "double":
                q, shift = b.pi[p, site%8], 0.
            else:
                q = b.pi[p, j]
                shift = b.delta[p][j] if p in b.delta else 0.
            amp = m.amplitudes[p, j]
            if not j:
                shift = q*amp
            if p in discrete:
                law = [(-amp, .5*(q-shift/amp)), (0., 1-q), (amp, .5*(q+shift/amp))]
                terms = [(x+t, w*u) for x, w in terms for t, u in law]
            else:
                y -= shift
                v += q*amp**2-shift**2
        x, w = np.array(terms).T
        r = np.array([y-a, y+a, y])[:, None]
        pos, neg, blank = logsumexp(-.5*(r-x)**2/v, b=w, axis=1)
        return pos-neg, pos-blank
