"""Physical and native-receiver checks, using seeds outside the simulation panels."""
import unittest
from importlib import import_module
from unittest.mock import patch

import numpy as np

physical = import_module('jobs.044_polar_matched.physical')
from baselines.odma_polar import ODMAPolarBaseline
from baselines.polar import PolarCode
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario, integer


class MatchedAirTest(unittest.TestCase):
    def test_source_waveforms_power_and_pairing(self):
        model = physical.geometry(141)
        block = ODMAPolarBaseline(100, 30000, 141, prefix_bits=14, code_length=256, power_levels=physical.POWER_LEVELS)
        np.testing.assert_array_equal(model.positions, block.positions)
        power = (model.amplitudes ** 2).sum(1)
        levels, sizes = np.unique(power, return_counts=True)
        np.testing.assert_array_equal(sizes, [5462, 5461, 5461])
        np.testing.assert_allclose(levels / levels[0], np.array([.64, .92, 1.44]) / .64)
        self.assertAlmostEqual(power.mean(), 1.)
        rng = np.random.default_rng([671129, 712, 0])
        bits = rng.integers(2, size=(250, 100), dtype=np.uint8)
        signal = block.encode(bits).sum(0)
        z = rng.standard_normal(30000)
        zi = np.random.default_rng([390274, 712, 0]).standard_normal(30000)
        for db in (0., 1.5):
            s, imag, labels = physical.frame(model, 712, db)
            self.assertEqual(s.k, 250)
            self.assertEqual(labels, [integer(row) for row in bits])
            sigma = np.sqrt(1 / (200 * 10**(db / 10)))
            self.assertAlmostEqual(s.noise_var, sigma**2)
            np.testing.assert_allclose((s.y - signal) / sigma, z, atol=2e-14, rtol=0)
            np.testing.assert_allclose(imag, zi*sigma, atol=0., rtol=0.)

    def test_scl_equivalence_on_continuous_llrs(self):
        rng = np.random.default_rng(17)
        ref, fast = PolarCode(86, 256, 16, 128), RepetitionPolarCode(86, 256, 16, 128)
        passes = fails = 0
        for noise in (0.7, 1.0, 1.3, 2.0, 4.0):
            for _ in range(6):
                bits = rng.integers(2, size=86, dtype=np.uint8)
                sign = 1. - 2.*ref.encode(bits)
                llr = 2*(sign+rng.normal(0., noise, 256))/noise**2
                expected, metrics = ref.decode_list(llr)
                actual, costs = fast.decode_list(llr)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_allclose(costs, metrics, rtol=0., atol=2e-11)
                passes += int(len(actual)>0)
                fails += int(len(actual)==0)
        self.assertGreater(min(passes, fails), 0)

    def test_real_screen_matches_independent_ordinary_receiver(self):
        block = ODMAPolarBaseline(15, 280, 999, prefix_bits=4, code_length=32, crc_bits=4, list_size=128,
                                  power_levels=physical.POWER_LEVELS, detector_slack=5, max_iterations=30)
        rng = np.random.default_rng(10)
        messages = rng.integers(2, size=(7,15), dtype=np.uint8)
        messages[1,:4] = messages[0,:4]
        amp = np.broadcast_to(np.sqrt(block.pattern_energy/32)[:,None], block.positions.shape)
        m = physical.make_model(block.polar, block.positions, amp, block.n)
        y = block.encode(messages).sum(0) + rng.normal(0., .075, block.n)
        s = PolarScenario(m, y.copy(), len(messages), .075**2)
        expected, meta = block.decode(y, s.k, s.noise_var)
        counts, trace = physical.native(s, np.zeros_like(y))
        self.assertEqual(list(counts), [integer(row) for row in expected])
        self.assertEqual(trace['rounds'], [r['new_messages'] for r in meta['trace']])
        self.assertEqual(trace['calls'], meta['polar_trials'])
        self.assertIs(m.code, block.polar)
        np.testing.assert_array_equal(s.y, y)

    def test_complex_screen_and_signed_llr(self):
        code = PolarCode(2, 8, 4, 128)
        pos = np.arange(16).reshape(2, 8)
        amps = np.broadcast_to(np.sqrt(np.array([.8, 1.2])/8)[:,None], pos.shape)
        m = physical.make_model(code, pos, amps, 16)
        y, imag = np.repeat([2., -1.],8), np.repeat([0.,3.],8)
        s = PolarScenario(m, y, 1, .25)
        for q, selected in ((np.zeros(16),0), (imag,1)):
            with patch.object(RepetitionPolarCode, 'decode_list', return_value=(np.zeros((1,2),dtype=np.uint8), [0.])) as decoder:
                counts, trace = physical.native(s, q)
            self.assertEqual(counts, {selected << 2:1})
            self.assertEqual(trace, {'rounds':[1], 'calls':1})
            np.testing.assert_array_equal(decoder.call_args.args[0], 2*amps[selected]*y[pos[selected]]/.25)


if __name__ == '__main__':
    unittest.main()
