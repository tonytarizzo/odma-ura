"""Exact biased-affine normalization, direct-sum contraction and enumeration limits."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from diagnose_pair_activation import prepare
from diagnose_pair_soft_groups import block_log_evidence, components, contract, linear_coordinates, query, soft_basis
from framework.polar_tractable import integer
from baselines.polar import PolarCode


def exact_mass(fields, equations):
    scores = np.array([sum(field * (-1) ** ((x >> j) & 1) for j, field in enumerate(fields))
                       for x in range(1 << len(fields))])
    selected = [x for x in range(len(scores)) if all((key & x).bit_count() % 2 == rhs for key, rhs in equations)]
    return float(logsumexp(scores[selected]) - logsumexp(scores))


class PairSoftGroupsTests(unittest.TestCase):
    def test_linear_representations_and_fundamental_relations_reconstruct_original_rows(self):
        keys = [11, 13, 7, 3, 8, 0, 11, 6]
        basis, representations, dependencies = linear_coordinates(keys)
        for original, representation in zip(keys, representations):
            value = 0
            for j, index in enumerate(basis):
                if representation & (1 << j):
                    value ^= keys[index]
            self.assertEqual(value, original)
        for relation in dependencies:
            value = 0
            for j, key in enumerate(keys):
                if relation & (1 << j):
                    value ^= key
            self.assertEqual(value, 0)
        self.assertEqual(len(basis) + len(dependencies), len(keys))

    def test_direct_sum_components_are_invariant_under_invertible_coordinates(self):
        keys = [1, 2, 3, 4, 8, 12, 16]
        expected = [{0, 1, 2}, {3, 4, 5}, {6}]
        for transformed in (keys, [key ^ ((key & 1) << 2) ^ ((key & 2) << 3) for key in keys]):
            blocks = components(transformed)
            self.assertEqual([set(block['indices']) for block in blocks], expected)
            self.assertEqual([block['rank'] for block in blocks], [2, 2, 1])
            self.assertEqual([block['exponent'] for block in blocks], [1, 1, 0])

    def test_weighted_group_queries_equal_exhaustive_laws_and_source_refinement(self):
        rng = np.random.default_rng(55128)
        fields = rng.normal(size=7)
        for count in range(6):
            point = int(rng.integers(0, 128))
            equations = [(int(key), (int(key) & point).bit_count() % 2) for key in rng.integers(1, 128, count)]
            result, meta = query(fields, equations)
            self.assertTrue(meta['complete'])
            self.assertAlmostEqual(result, exact_mass(fields, equations), places=12)
            for key in (1, 3, 37):
                children = []
                for rhs in (0, 1):
                    try:
                        child, _ = query(fields, equations + [(key, rhs)])
                        children.append(math.exp(child))
                    except ValueError:
                        children.append(0.)
                self.assertAlmostEqual(sum(children), math.exp(result), places=12)

    def test_primal_dual_evidence_and_signed_cancellation_are_explicit(self):
        for keys, fields in (([1, 2, 3], [4., 4., -4.]), ([1, 2, 4, 3, 5, 7], [.2, -.4, 1., -.3, .5, -.7])):
            primal, _ = block_log_evidence(keys, np.array(fields), 'primal')
            dual, cancellation = block_log_evidence(keys, np.array(fields), 'dual')
            self.assertAlmostEqual(primal, dual, places=11)
            self.assertGreaterEqual(cancellation, 0.)
        _, cancellation = block_log_evidence([1, 2, 3], np.array([4., 4., -4.]), 'dual')
        self.assertGreater(cancellation, 6.)

    def test_fixed_coordinates_duplicates_zero_fields_and_redundancy_keep_normalization(self):
        fields = np.array([.6, -.6, 0., .9])
        equations = [(3, 0), (8, 1), (3, 0)]
        reduced = contract(fields, equations)
        self.assertEqual(reduced['constraint_rank'], 2)
        self.assertEqual(reduced['fixed_coordinates'], 1)
        self.assertEqual(reduced['merged_coordinates'], 1)
        self.assertEqual(reduced['removed_zero_fields'], 2)
        actual, _ = query(fields, equations)
        self.assertAlmostEqual(actual, exact_mass(fields, equations), places=13)
        actual, _ = query(fields, [])
        self.assertAlmostEqual(actual, 0., places=13)
        fixed = [(1 << j, (11 >> j) & 1) for j in range(4)]
        actual, meta = query(fields, fixed)
        self.assertAlmostEqual(actual, exact_mass(fields, fixed), places=13)
        self.assertEqual(meta['enumerated_states'], 0)
        with self.assertRaises(ValueError):
            query(fields, [(1, 0), (1, 1)])

    def test_cap_refuses_a_large_connected_block_before_enumeration(self):
        equations = [((1 << (4 + j)) | key, j % 2) for j, key in enumerate((3, 5, 9, 6, 10, 12))]
        fields = np.linspace(-.8, .9, 10)
        value, meta = query(fields, equations, 3)
        self.assertIsNone(value)
        self.assertFalse(meta['complete'])
        self.assertEqual(meta['maximum_exponent'], 4)
        self.assertEqual(meta['enumerated_states'], 0)
        value, meta = query(fields, equations, 4)
        self.assertAlmostEqual(value, exact_mass(fields, equations), places=12)
        self.assertEqual(meta['enumerated_states'], 16)

    def test_strongest_soft_basis_preserves_every_conditioned_code_score(self):
        code = PolarCode(4, 16, 4)
        keys = [integer(row) for row in code.encode(np.eye(4, dtype=np.uint8)).T]
        model = prepare(keys, 4, np.random.default_rng(57).normal(size=(16, 4)), (((9, 1),), ((6, 0),)))
        basis = soft_basis(model)
        self.assertEqual(len(basis['keys']), model['r'])
        for x in range(1 << model['r']):
            z = sum(((key & x).bit_count() % 2) << j for j, key in enumerate(basis['keys']))
            original = sum(field * (-1) ** ((key & x).bit_count() % 2) for key, field in zip(model['keys'], model['fields']))
            changed = sum(field * (-1) ** ((z >> j) & 1) for j, field in enumerate(basis['fields']))
            changed += sum(field * (-1) ** ((key & z).bit_count() % 2) for key, field in basis['remaining'])
            self.assertAlmostEqual(original, changed, places=12)


if __name__ == '__main__':
    unittest.main()
