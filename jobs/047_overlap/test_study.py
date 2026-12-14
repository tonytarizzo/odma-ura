"""Small independent checks for the interference scores and algebraic branches."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import collisions as code
from erasure import check_tile
from search import Banks, radio


class StudyTests(unittest.TestCase):
    def test_channels(self):
        rng = np.random.default_rng(4717)
        group = 3*np.arange(12)//12
        pos = np.stack([rng.choice(19, 8, replace=False) for _ in group])
        energy = radio.LEVELS[group]
        amp = np.broadcast_to(np.sqrt(energy[:, None]/8), pos.shape)
        model = SimpleNamespace(p=12, n=19, positions=pos, pattern_energy=energy, amplitudes=amp, code=SimpleNamespace(n=8))
        y = rng.normal(size=19)
        with patch.object(radio, "GROUP", group):
            b = Banks(SimpleNamespace(model=model, noise_var=.2), y, 5)
        for cleared in (None, 2, 5):
            if cleared is not None:
                b.identify(cleared)
            for p in np.flatnonzero(~b.cleared):
                for discrete in (False, True):
                    llr = b.llr(p, discrete)
                    base = 0
                    for j, site in enumerate(pos[p]):
                        r, v = y[site], .2
                        powers = {}
                        for q, k in zip(*np.nonzero(pos == site)):
                            if q == p or b.cleared[q]:
                                continue
                            pi, a = b.pi[q, site%8], amp[q, k]
                            if k:
                                powers[q] = pi*a*a
                                v += pi*a*a
                            else:
                                r -= pi*a
                                v += pi*(1-pi)*a*a
                        rival = next((q[site] for q in b.rivals if q[site] in powers), None) if discrete else None
                        law = [(0, 1)]
                        if rival is not None:
                            v -= powers[rival]
                            a, pi = amp[rival, 0], b.pi[rival, site%8]
                            law = [(0, 1-pi), (a, pi/2), (-a, pi/2)]

                        def likelihood(x):
                            return np.log(sum(w*np.exp(-.5*(r-x-z)**2/v) for z, w in law))

                        a = amp[p, j]
                        self.assertAlmostEqual(llr[j], likelihood(a)-likelihood(-a))
                        base += likelihood(a)-likelihood(0)
                    self.assertAlmostEqual(b.positive, base)

    def test_tile(self):
        check_tile()

    def test_pair_inversion(self):
        rng = np.random.default_rng(4728)
        for i in range(3):
            x, z = (int.from_bytes(rng.bytes(11), "big") >> 2 for _ in range(2))
            for y in (x, z):
                indices = rng.choice(254, 188, replace=False)
                received = (code.term(i, x)+code.term(i, y))[indices]
                self.assertEqual(Counter(code.pair(i, indices, received)), Counter([x, y]))

    def test_perturbation(self):
        e = code.solution()[1]
        for t in (.01, .25, 1.):
            book = code.continuous_book(t, np.arange(3, 258)[None, :].repeat(code.P, 0))
            a, b = [sum(1 << (85-j) for j in js) for js in [(8, 34), (71, 82)]]
            _, amp, c, eps = book
            dist = (np.sqrt(e)-16*amp)**2+508*np.sqrt(e/256)*eps**2/(amp+c)
            self.assertLessEqual(np.sqrt(code.PCLASS @ dist), .271422*t)
            for p in (0, 5462, 10923):
                w = p << 86
                first = code.continuous_signal(book, [w+a, w+b])
                second = code.continuous_signal(book, [w, w+(a ^ b)])
                self.assertGreaterEqual(np.linalg.norm(first-second), 2*np.sqrt(14)*eps)
