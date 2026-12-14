"""Exact affine-mixture laws, joint queries and bounded-filter observer checks."""

from collections import Counter
import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import integer
from diagnose_pair_activation import prepare
from diagnose_pair_groups import affine_point, draw_pairs, factor_update, filter_groups, group_mass, group_table, reduce_equation


def legal(rows, dimension):
    return np.array([all((key & x).bit_count() % 2 == rhs for key, rhs in rows.values())
                     for x in range(1 << dimension)])


class PairGroupsTests(unittest.TestCase):
    def test_affine_queries_and_uniform_members_match_exhaustive_systems(self):
        for equations in ([], [(3, 1), (5, 0), (6, 1)], [(8, 1), (4, 0), (2, 1), (1, 1)], [(15, 1), (12, 0)]):
            rows = {}
            for key, rhs in equations:
                key, rhs, _ = reduce_equation(rows, key, rhs)
                if key:
                    rows[key.bit_length() - 1] = (key, rhs)
                else:
                    self.assertEqual(rhs, 0)
            support = legal(rows, 4)
            draws = Counter(affine_point(rows, 4, x) for x in range(16))
            self.assertEqual(sorted(draws), list(np.flatnonzero(support)))
            self.assertEqual(set(draws.values()), {16 // support.sum()})
            for key, rhs in itertools.product(range(16), range(2)):
                selected = np.array([(key & x).bit_count() % 2 == rhs for x in range(16)])
                self.assertEqual(group_mass(rows, [(key, rhs)]), float(selected[support].mean()))
                self.assertEqual(group_mass(rows, [(key, rhs), (key, rhs ^ 1)]), 0.)

    def test_joint_membership_is_stronger_than_separate_component_membership(self):
        rows = {1:(3, 1)}  # The two roles disagree: (0,1) or (1,0), never (0,0).
        self.assertEqual(group_mass(rows, [(2, 0)]), .5)
        self.assertEqual(group_mass(rows, [(1, 0)]), .5)
        self.assertEqual(group_mass(rows, [(2, 0), (1, 0)]), 0.)

    def test_local_update_including_fixed_parities_matches_every_point(self):
        for rows in ({}, {2:(5, 1)}, {2:(5, 1), 1:(3, 0)}):
            source = legal(rows, 3).astype(float); source /= source.sum()
            for key, field in itertools.product(range(8), (-4., -.3, 0., .7, 8.)):
                logz, active, reduced, rhs, _ = factor_update(rows, key, field)
                law = (1 - active) * source
                if active:
                    child = dict(rows); child[reduced.bit_length() - 1] = (reduced, rhs)
                    child_law = legal(child, 3).astype(float); child_law /= child_law.sum()
                    law += active * child_law
                weights = source * np.exp([field * (1 - 2 * ((key & x).bit_count() % 2)) for x in range(8)])
                self.assertAlmostEqual(logz, math.log(weights.sum()), places=13)
                np.testing.assert_allclose(law, weights / weights.sum(), atol=2e-15)

    def test_untruncated_forward_mixture_matches_each_full_prefix(self):
        mixture, scores, evidence = [(1., {})], np.zeros(8), 1.
        for key, field in zip((1, 2, 3, 5, 7), (.3, -.7, .4, 1., -.2)):
            children = []
            for weight, rows in mixture:
                logz, active, reduced, rhs, _ = factor_update(rows, key, field)
                weight *= math.exp(logz)
                children.append((weight * (1 - active), rows))
                if active:
                    child = dict(rows); child[reduced.bit_length() - 1] = (reduced, rhs)
                    children.append((weight * active, child))
            total = sum(w for w, _ in children); evidence *= total
            mixture = [(w / total, rows) for w, rows in children]
            approximate = np.zeros(8)
            for weight, rows in mixture:
                support = legal(rows, 3)
                approximate[support] += weight / support.sum()
            scores += [field * (1 - 2 * ((key & x).bit_count() % 2)) for x in range(8)]
            np.testing.assert_allclose(approximate, np.exp(scores - logsumexp(scores)), atol=2e-15)
            self.assertAlmostEqual(math.log(evidence), logsumexp(scores) - math.log(8), places=13)

    def test_observer_changes_no_selection_and_reports_joint_mass_at_every_prefix(self):
        model = dict(r=3, keys=[1, 2, 3, 5, 7], fields=np.array([.3, -.7, .4, 1., -.2]), constant=.8)
        rng, control_rng = np.random.default_rng(724), np.random.default_rng(724)
        groups, meta = filter_groups(model, 8, rng, (0, 7))
        control, _ = filter_groups(model, 8, control_rng)
        self.assertEqual(groups, control)
        self.assertEqual(rng.random(), control_rng.random())
        lost = None
        for end in range(1, 6):
            selected = meta['order'][:end]
            prefix = dict(model, keys=[model['keys'][j] for j in selected], fields=model['fields'][selected])
            current, _ = filter_groups(prefix, 8, np.random.default_rng(724))
            point_counts = [sum(legal(rows, 3)[x] for x in (0, 7)) for rows in current]
            compatible = sum(n > 0 for n in point_counts)
            probability = sum(n * 2. ** (len(rows) - 3) for n, rows in zip(point_counts, current)) / 8
            entry = meta['trace'][end - 1]
            self.assertEqual(entry['compatible_groups'], compatible)
            if probability:
                self.assertAlmostEqual(entry['truth_log_probability'], math.log(probability), places=13)
            else:
                self.assertIsNone(entry['truth_log_probability'])
                lost = lost or end
        self.assertEqual(None if meta['first_loss'] is None else meta['first_loss']['factor'], lost)

    def test_independent_factors_and_fixed_source_have_exact_evidence(self):
        model = dict(r=3, keys=[1, 2, 4], fields=np.array([.4, -.8, 1.2]), constant=-.7)
        groups, meta = filter_groups(model, 5, np.random.default_rng(17), (2,))
        expected = model['constant'] + np.log(np.cosh(model['fields'])).sum()
        self.assertAlmostEqual(meta['log_evidence'], expected, places=13)
        self.assertEqual(meta['work'].get('resampling_steps', 0), 0)
        fixed = dict(r=0, keys=[], fields=np.array([]), constant=2.)
        groups, meta = filter_groups(fixed, 3, np.random.default_rng(17), (0,))
        self.assertEqual(groups, [{}, {}, {}])
        self.assertEqual(meta['log_evidence'], 2.)
        self.assertIsNone(meta['first_loss'])

    def test_bounded_pair_draws_and_table_preserve_crc_and_unequal_source_constraints(self):
        code = PolarCode(4, 16, 4)
        keys = [integer(row) for row in code.encode(np.eye(4, dtype=np.uint8)).T]
        channels = np.random.default_rng(31).normal(size=(16, 4))
        constraints = (((9, 1),), ((9, 0), (6, 1)))
        model = prepare(keys, 4, channels, constraints)
        groups, _ = filter_groups(model, 32, np.random.default_rng(72))
        table = group_table(model, groups, 16)
        self.assertAlmostEqual(table.sum(), 1., places=13)
        for pair in draw_pairs(model, groups, np.random.default_rng(61)):
            self.assertGreater(table[pair], 0.)
        for pair in zip(*np.nonzero(table)):
            self.assertTrue(all(all((int(word) & key).bit_count() % 2 == rhs for key, rhs in path)
                                for word, path in zip(pair, constraints)))


if __name__ == '__main__':
    unittest.main()
