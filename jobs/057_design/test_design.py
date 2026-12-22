"""Lightweight model and scoring checks. Run choose.py --verify for the full calibrated choices."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.stats import gamma

import study57 as t
import analyse57 as a
import choose
import risk
import repeat57


class Model(unittest.TestCase):
    def test_moments(self):
        base = t.design("four","wide")
        q = .8
        z = np.array([.003,.016,.044,.10])
        risk.moments.cache_clear()
        try:
            with patch.object(t.g,"load",return_value=None), patch.object(t.g,"quantiles",return_value=np.array([q])):
                actual = risk.curves(base,z)
        finally:
            risk.moments.cache_clear()
        m = base.service.m
        law = gamma(a=m,scale=1/m)
        expected = np.zeros((3,len(z)))
        for weight,p in zip(*base.allocation()):
            for i in range(3):
                for j,v in enumerate(z):
                    x = v*base.length*q/(2*m*p)
                    expected[i,j] += weight*quad(lambda g:law.pdf(g)*(g*p)**i,0,x)[0]
        np.testing.assert_allclose(actual,expected,atol=6e-6)
        self.assertTrue((actual[2]>=actual[1]**2).all())

    def test_energy_and_pairing(self):
        for name in (*a.ARRAYS,*a.SCALAR):
            tasks = t.tasks(name)
            for arm in tasks[0][-1]:
                plan = t.design(tasks[0][2],arm)
                self.assertAlmostEqual(t.s.energy(plan).mean(),1.)
                self.assertLessEqual(t.s.energy(plan).max(),2.5)
            self.assertEqual(len(set(x[0] for x in tasks)),len(tasks))
        base = t.design("four","rule")
        for plan in choose.splits(base):
            w,p = plan.allocation()
            self.assertAlmostEqual(w@p,1.)
            self.assertAlmostEqual(w.sum(),1.)
            self.assertLessEqual(max(p),2.500001)
            self.assertEqual(replace(plan,mix=(),spread=base.spread),base)

    def test_one_worse_corner_is_rejected(self):
        scores = np.array([[0.,0.],[-3.,.01],[-.04,-.02],[-.01,-.05]])[:,None,:]
        self.assertEqual(choose.select(scores)[0],2)
        self.assertEqual(choose.select(scores[:2])[0],0)
        with self.assertRaises(ValueError):
            choose.select(np.array([[0.,np.inf]]))

    def test_crossings(self):
        x = np.arange(4.)
        data = np.array([[.2,.08,.12,.05],[.2,.09,.13,.12],[.2,.12,.12,.11],[.01,.01,.01,.01],[.4,.10,.10,.04]])
        valid = [a.crossing(x,v,.10)[1] for v in data]
        np.testing.assert_allclose(a.thresholds(x,data,.1),np.array(valid,dtype=float),equal_nan=True)

    def test_dense_load_check(self):
        base,proposal = t.design("four","rule"),t.design("four","wide")
        db = np.array([[1.,1.,1.],[.8,.95,.8]])
        with patch.object(choose,"choose",return_value=(proposal,{})), patch.object(choose,"scores",return_value=db) as scores:
            self.assertEqual(choose.recommend(base,3)[0],base)
            self.assertEqual(scores.call_args.args[1],(1,2,3))
            self.assertEqual(choose.recommend(base,3,minimum=.04)[0],proposal)

    def test_paired_banks(self):
        r = dict(arm="rule",db=1.,public=1,seed=2,combined=.1)
        with self.assertRaises(ValueError):
            a.grid([r,r],"rule")
        with self.assertRaises(ValueError):
            a.grid([r,dict(r,seed=3,arm="wide")],"rule")

    def test_pair_sign_likelihoods(self):
        # The four noiseless outcomes give the exact moments. Check their soft metrics by summing over both signs.
        h,g = 1.3-.47j,.54+.39j
        y = np.array([h+g,h-g,-h+g,-h-g])
        v = .43
        def direct(a,b):
            def marginal(s):
                return np.logaddexp(*[-abs(y-s*a-t*b)**2/v for t in (-1,1)])
            return marginal(1)-marginal(-1)
        truth = [direct(h,g),direct(g,h)]
        for llr in repeat57.pair_llrs(y,v):
            match = next(i for i,x in enumerate(truth) if any(np.allclose(llr,s*x) for s in (-1,1)))
            truth.pop(match)
        self.assertFalse(truth)

    def test_reject_mismatched_transfer(self):
        with self.assertRaises(ValueError):
            t.validate(t.tasks("four320")[0],[])
        with self.assertRaises(ValueError):
            choose.choose(t.design("four","rule"),321)


if __name__=="__main__":
    unittest.main()
