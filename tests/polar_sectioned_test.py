"""Finite global CRC laws, independent encodings and physical source checks for the sectioned construction."""

from fractions import Fraction
import unittest

import numpy as np
from scipy.special import logsumexp

from baselines.polar import PolarCode
from framework.polar_sectioned import Interface, PRECISION, SectionCode, walsh
from framework.polar_tractable import PolarModel


def bit_vector(value, length):
    return np.array([(value >> (length - 1 - j)) & 1 for j in range(length)], dtype=np.uint8)


def number(values):
    result = 0
    for value in values:
        result = 2 * result + int(value)
    return result


def crc_reference(payload, rank, lower):
    value = number(payload) << rank
    for power in range(len(payload) + rank - 1, rank - 1, -1):
        if (value >> power) & 1:
            value ^= ((1 << rank) | lower) << (power - rank)
    return np.concatenate((payload, bit_vector(value, rank)))


def encode_reference(payload, code, lower):
    full = crc_reference(payload, code.crc_bits, lower)
    blocks = []
    for j, parent in enumerate(code.parents):
        values = np.zeros(parent.n, dtype=np.uint8)
        values[parent.information] = full[code.offset[j]:code.offset[j + 1]]
        blocks.extend([sum(int(values[i]) for i in range(parent.n) if (position & i) == position) % 2
                       for position in range(parent.n)])
    return np.asarray(blocks, dtype=np.uint8)


def binary_rank(rows):
    pivots = {}
    for row in rows:
        value = number(row)
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                break
    return len(pivots)


class SectionedTest(unittest.TestCase):
    def test_global_source_normalization_and_every_finite_prefix_conditional(self):
        rng = np.random.default_rng(711833)
        for dims in ((3, 4), (2, 2, 3)):
            code = SectionCode(3, 4, dims, 8)
            interface = Interface(code)
            payloads = np.array([bit_vector(value, 3) for value in range(8)])
            full = np.array([crc_reference(payload, 4, 0x3) for payload in payloads])
            encoded = np.array([encode_reference(payload, code, 0x3) for payload in payloads])
            np.testing.assert_array_equal(code.encode(payloads), encoded)
            for scale in (0., .2, 1., 8.):
                llr, incoming = rng.normal(size=code.n) * scale, rng.normal(size=7) * scale
                query = interface.query(llr, incoming)
                logw = (1 - 2 * encoded.astype(float)) @ llr / 2 + (1 - 2 * full.astype(float)) @ incoming / 2
                self.assertAlmostEqual(query["logz"], logsumexp(logw) - 3 * np.log(2), places=11)
                rounded = [interface.target_probability(payload, query) for payload in payloads]
                self.assertEqual(sum(rounded), Fraction(1))
                nominal = np.exp(logw - logsumexp(logw))
                np.testing.assert_allclose(list(map(float, rounded)), nominal, rtol=1e-12, atol=1e-14)
                for j, table in enumerate(interface.tables):
                    start, end = code.offset[j:j + 2]
                    for prefix in sorted({tuple(row[:start]) for row in full}):
                        indices = [i for i, row in enumerate(full) if tuple(row[:start]) == prefix]
                        remainder = 0
                        for section in range(j):
                            local = number(full[indices[0], code.offset[section]:code.offset[section + 1]])
                            remainder ^= int(interface.tables[section]["syndromes"][local])
                        actual = interface.conditional(query, j, remainder)
                        expected = [Fraction(0) for _ in table["inputs"]]
                        for i in indices:
                            expected[number(full[i, start:end])] += rounded[i]
                        total = sum(expected)
                        np.testing.assert_allclose(actual, [float(value / total) for value in expected], rtol=1e-13, atol=1e-15)
                draws, _ = interface.sample(query, 257, 778)
                self.assertEqual(draws.shape, (257, 3))
                self.assertTrue(all(tuple(row) in set(map(tuple, payloads)) for row in draws))
                if scale == 0:
                    self.assertTrue(all(value == Fraction(1, 8) for value in rounded))

    def test_float_sampler_frequencies_follow_the_rounded_legal_law(self):
        code = SectionCode(3, 4, (2, 2, 3), 8)
        interface = Interface(code)
        query = interface.query(np.linspace(-.6, .8, code.n), np.linspace(.3, -.2, 7))
        probabilities = np.array([float(interface.target_probability(bit_vector(value, 3), query)) for value in range(8)])
        draws, _ = interface.sample(query, 20000, 811926)
        frequencies = np.bincount([number(row) for row in draws], minlength=8) / len(draws)
        np.testing.assert_allclose(frequencies, probabilities, rtol=0, atol=.015)

    def test_default_source_rank_syndromes_and_physical_means_energy(self):
        code, interface = SectionCode(), Interface(SectionCode())
        self.assertEqual(code.n, 512)
        self.assertEqual(PRECISION, 128)
        payloads = np.eye(87, dtype=np.uint8)
        encoded = np.array([encode_reference(payload, code, 0x1021) for payload in payloads])
        np.testing.assert_array_equal(code.encode(payloads), encoded)
        self.assertEqual(binary_rank(encoded), 87)
        self.assertFalse(np.any(~encoded.any(axis=0)))
        original = PolarCode(87, 512, 16).encode(payloads)
        np.testing.assert_array_equal(np.flatnonzero(~original.any(axis=0)), [0])
        columns = []
        for i in range(103):
            value = 1 << (102 - i)
            for power in range(102, 15, -1):
                if (value >> power) & 1:
                    value ^= ((1 << 16) | 0x1021) << (power - 16)
            columns.append(value)
        checked = 0
        for j, table in enumerate(interface.tables):
            local = columns[code.offset[j]:code.offset[j + 1]]
            for inputs, actual in zip(table["inputs"], table["syndromes"]):
                expected = 0
                for bit, column in zip(inputs, local):
                    if bit:
                        expected ^= column
                self.assertEqual(actual, expected)
                checked += 1
        self.assertEqual(checked, 61440)
        positions = np.arange(1024).reshape(2, 512)
        model = PolarModel(code, positions, np.full((2, 512), 1 / np.sqrt(512)), 1024)
        np.testing.assert_array_equal(model.mean, np.zeros(1024))
        for word in (0, 1, 3, (1 << 87) + 76543):
            self.assertAlmostEqual(float(model.waveform(word) @ model.waveform(word)), 1., places=14)
        self.assertFalse(hasattr(code, "decode_list"))
        self.assertNotIsInstance(code, PolarCode)

    def test_tiny_source_moments_and_integer_xor_convolution(self):
        code = SectionCode(3, 4, (3, 4), 8)
        positions = np.arange(32).reshape(2, 16)
        model = PolarModel(code, positions, np.full((2, 16), .25), 32)
        waveforms = np.array([model.waveform(word) for word in range(16)])
        np.testing.assert_allclose(model.mean, waveforms.mean(axis=0), atol=1e-15)
        np.testing.assert_allclose(np.sum(waveforms**2, axis=1), 1., atol=1e-15)
        centered = waveforms - model.mean
        self.assertAlmostEqual(float(np.mean(np.sum(centered**2, axis=1))), 1 - model.mean @ model.mean, places=14)
        a, b = np.arange(16, dtype=object) + 1, np.arange(16, 0, -1, dtype=object)
        reference = np.zeros(16, dtype=object)
        for i in range(16):
            for j in range(16):
                reference[i ^ j] += a[i] * b[j]
        transformed = walsh(walsh(a) * walsh(b))
        self.assertTrue(all(value % 16 == 0 for value in transformed))
        np.testing.assert_array_equal(transformed // 16, reference)

    def test_support_failures_and_invalid_inputs_are_explicit(self):
        code = SectionCode(3, 4, (3, 4), 8)
        interface = Interface(code)
        with self.assertRaisesRegex(ArithmeticError, "Quantization"):
            interface.query(np.full(code.n, 20.))
        with self.assertRaisesRegex(ArithmeticError, "underflow"):
            interface.query(np.full(code.n, 100.))
        for llr in (np.zeros(code.n - 1), np.full(code.n, np.nan)):
            with self.assertRaises(ValueError):
                interface.query(llr)
        with self.assertRaises(ValueError):
            interface.query(np.zeros(code.n), np.zeros(6))
        with self.assertRaises(ValueError):
            code.encode([0, .5, 1])
        with self.assertRaises(ValueError):
            SectionCode(3, 4, (3, 3), 8)


if __name__ == "__main__":
    unittest.main()
