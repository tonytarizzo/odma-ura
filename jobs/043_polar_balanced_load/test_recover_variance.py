"""Direct moment evaluation against exhaustive chip outcomes, including repeated identified placements."""
import unittest
from importlib import import_module
from unittest.mock import patch

import numpy as np

recovery = import_module('jobs.043_polar_balanced_load.recover_variance')


class ConditionalMixtureTest(unittest.TestCase):
    @staticmethod
    def moments():
        cls = recovery.SerialMoments
        m = object.__new__(cls)
        m.P, m.h, m.noise = 5, 3, .1
        m.pos = np.array([[0,1], [1,2], [0,2], [2,0], [0,1]])
        m.amp = np.array([[2.,1.], [1.,3.], [.5,1.], [2.,1.], [2.,1.]])
        m.constant = np.array([True,False])
        m.raw = np.array([1.,2.,3.])
        m.identified = {1}
        m.pi = np.array([[1.,.9,.8], [1.,1.,1.], [1e-19,1e-20,5e-21], [1e-20,2e-21,1e-20], [1e-20,2e-20,1e-20]])
        m.pi = np.pad(m.pi, ((0,0),(0,5)), mode='edge')
        return m

    def test_exhaustive_distribution(self):
        m = self.moments()
        for pattern in (0,1):
            expected = []
            restricted = m.identified | {pattern}
            for chip, amplitude in zip(m.pos[pattern], m.amp[pattern], strict=True):
                weighted = []
                other = [q for q in range(m.P) if q not in restricted]
                for q in range(m.P):
                    mass = 1/m.P if q in restricted else (len(other)/m.P)*m.pi[q,chip%8]/sum(m.pi[other,chip%8])
                    offsets = np.flatnonzero(m.pos[q] == chip)
                    a = m.amp[q, offsets[0]] if len(offsets) else 0.
                    is_fixed = len(offsets) and m.constant[offsets[0]]
                    atoms = [a] if is_fixed else [a,-a]
                    weighted.extend((x,mass/len(atoms)) for x in atoms)
                mean = sum(x*w for x,w in weighted)
                variance = sum((x-mean)**2*w for x,w in weighted)
                expected.append(2*amplitude*(m.raw[chip]-(m.h-1)*mean)/(m.noise+(m.h-1)*variance))
            np.testing.assert_allclose(recovery.direct_llr(m, pattern), expected, rtol=1e-14, atol=1e-14)

    def test_subtracted_normalizer_has_wrong_sign(self):
        m = self.moments()
        # Recreate the sign error in the HPC pilot when two users remain. The complement's positive
        # weights are far below an ulp of the tagged mass, and the downdated sum lies one ulp below it.
        m.sums = np.nextafter(m.pi[0], 0.)
        m.known_mean = np.zeros(3)
        m.known_energy = np.zeros(3)
        m.known_mean[m.pos[1]] = m.amp[1] * m.constant
        m.known_energy[m.pos[1]] = m.amp[1]**2
        m.mean = np.zeros(3)
        m.energy = np.zeros(3)
        group = m.pos[0] % 8
        m.mean[m.pos[0]] = m.pi[0, group] * m.amp[0] * m.constant
        m.energy[m.pos[0]] = np.nextafter(m.pi[0, group] * m.amp[0]**2, np.inf)
        with self.assertRaisesRegex(ArithmeticError, 'Invalid conditional nuisance variance'):
            m.llr(0)
        with recovery.recover_on_error() as events:
            np.testing.assert_array_equal(m.llr(0), recovery.direct_llr(m, 0))
        self.assertEqual(len(events), 1)

    def test_guard_and_zero_mass(self):
        m = self.moments()
        result = np.array([123.])
        with patch.object(recovery.SerialMoments, 'llr', return_value=result):
            with recovery.recover_on_error() as events:
                self.assertIs(m.llr(0), result)
            self.assertEqual(events, [])
        with patch.object(recovery.SerialMoments, 'llr', side_effect=ArithmeticError('other failure')):
            with recovery.recover_on_error() as events, self.assertRaisesRegex(ArithmeticError, 'other failure'):
                m.llr(0)
        with patch.object(recovery.SerialMoments, 'llr', side_effect=ArithmeticError('Invalid conditional nuisance variance')):
            with recovery.recover_on_error() as events:
                np.testing.assert_array_equal(m.llr(0), recovery.direct_llr(m, 0))
                m.pi[2:] = 0.
                with self.assertRaisesRegex(ArithmeticError, 'Zero unrestricted placement mass'):
                    m.llr(0)
            self.assertEqual(events, [dict(pattern=0, remaining=3, identified=1)])


if __name__ == '__main__':
    unittest.main()
