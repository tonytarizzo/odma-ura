"""Affine basis coordinates, full-ball discovery and physical/source-mass accounting."""
import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits
from diagnose_cell_affine_basis import ball_tail_log, conditional_factors, query


class AffineBasisTests(unittest.TestCase):
    def setUp(self):
        self.code=PolarCode(4,16,4)
        self.factors=np.random.default_rng(6901).normal(size=(16,2))

    def census(self,equations):
        words=[word for word in range(16) if all((word&key).bit_count()%2==rhs for key,rhs in equations)]
        coded=self.code.encode(np.array([bits(word,4) for word in words]))
        return words,self.factors[np.arange(16)[None],coded].sum(1)

    def test_full_radius_is_exact_and_partial_mass_bounds_cover(self):
        equations=((9,1),(3,0));expected,values=self.census(equations);scores=dict(zip(expected,values))
        for radius in (0,1,2):
            words,logs,meta=query(self.code,self.factors,equations,radius=radius)
            self.assertEqual(len(words),sum(math.comb(2,j) for j in range(radius+1)))
            self.assertLessEqual(meta['log_mass_lower'],logsumexp(values)+1e-12)
            self.assertGreaterEqual(meta['log_mass_upper'],logsumexp(values)-1e-12)
            for word,value in zip(words,logs):self.assertAlmostEqual(value,scores[word],places=12)
            if radius==2:
                self.assertEqual(set(words),set(expected))
                self.assertAlmostEqual(meta['log_mass_upper'],logsumexp(values),places=12)

    def test_basis_distance_exactly_characterizes_full_ball_inclusion_without_observer_effect(self):
        equations=((9,1),);expected,_=self.census(equations)
        baseline,logs,meta=query(self.code,self.factors,equations,radius=1)
        for word in expected:
            words,values,observed=query(self.code,self.factors,equations,radius=1,observer_word=word)
            self.assertEqual(words,baseline);np.testing.assert_array_equal(values,logs)
            self.assertEqual(word in words,observed['observer_flip_distance']<=1)
            for key in ('selected_rows','center','log_mass_lower','log_mass_upper'):self.assertEqual(meta[key],observed[key])

    def test_tail_matches_exhaustive_product_probability_and_handles_rare_events(self):
        weights=np.array([.3,-2.,0.,1.]);logp=-np.logaddexp(0.,2*np.abs(weights));logq=-np.logaddexp(0.,-2*np.abs(weights))
        for radius in range(5):
            values=[sum(logp[j] if value else logq[j] for j,value in enumerate(pattern))
                    for pattern in itertools.product((0,1),repeat=4) if sum(pattern)>radius]
            self.assertAlmostEqual(ball_tail_log(weights,radius),float(logsumexp(values)),places=12)
        self.assertTrue(np.isfinite(ball_tail_log(np.full(80,1000.),2)))

    def test_fixed_cell_zero_fields_and_inconsistent_or_truncated_requests(self):
        equations=tuple((1<<j,(7>>j)&1) for j in range(4))
        words,_,meta=query(self.code,self.factors,equations,radius=0)
        self.assertEqual(words,[7]);self.assertEqual(meta['log_mass_lower'],meta['log_mass_upper'])
        words,_,meta=query(self.code,np.zeros((16,2)),radius=4)
        self.assertEqual(len(words),16);self.assertAlmostEqual(meta['log_mean_upper'],0.,places=12)
        with self.assertRaises(ValueError):query(self.code,self.factors,((1,0),(1,1)))
        with self.assertRaises(ValueError):query(self.code,self.factors,radius=2,candidate_cap=5)

    def test_conditional_binary_factors_are_original_pair_factors(self):
        channels=np.random.default_rng(6902).normal(size=(16,4))
        for role in (0,1):
            factors=conditional_factors(self.code,channels,6,role)
            words,values,_=query(self.code,factors,radius=4)
            pairs=[(6,word) if role==0 else (word,6) for word in words]
            coded=self.code.encode(np.array([[bits(a,4),bits(b,4)] for a,b in pairs]))
            physical=channels[np.arange(16)[None],(coded[:,0]<<1)|coded[:,1]].sum(1)
            np.testing.assert_allclose(values,physical,atol=1e-12,rtol=0)

    def test_large_payload_radius_two_has_polynomial_candidate_count(self):
        code=PolarCode(87,512,16);factors=np.random.default_rng(6903).normal(size=(512,2))
        words,_,meta=query(code,factors,((3,1),(5,0)),radius=2)
        self.assertEqual(len(words),1+85+math.comb(85,2))
        self.assertTrue(all((word&3).bit_count()%2==1 and (word&5).bit_count()%2==0 for word in words))


if __name__=='__main__':unittest.main()
