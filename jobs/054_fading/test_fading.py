"""Small independent algebra, channel and receiver checks. Run as a script from the checkout root."""
from collections import Counter
from dataclasses import replace
from itertools import product
from math import comb
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import betaincc, betainccinv

import fading as f
import moments
import pairs
import pbs
import pilot
import summary


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        pbs.build(tmp.name)
        cls.bank = f.geometry(5410000,quiet=109,spread="rotate",tagged=True,n=3200,r=18)
        cls.labels = f.words(5410001,6)

    def test_waveform(self):
        b = self.bank
        x = f.waveform(b,self.labels).toarray()
        np.testing.assert_array_equal(np.sum(abs(x)**2,axis=1),1)
        self.assertFalse(x[:,-109:].any())
        self.assertTrue(np.all(np.diff(b.sites,axis=1)>0))
        frame,labels,h,v = f.transmit(b,5410001,6,3.,2)
        rng = np.random.default_rng([46102,5410001])
        noise = rng.standard_normal((4,3200)).T
        z = x.T@(h[:,::2]+1j*h[:,1::2])
        np.testing.assert_allclose(frame.y[:,::2],z.real+np.sqrt(v)*noise[:,::2],atol=1.e-14)
        np.testing.assert_allclose(frame.y[:,1::2],z.imag+np.sqrt(v)*noise[:,1::2],atol=1.e-14)
        self.assertEqual(labels,self.labels)
        self.assertAlmostEqual(v,10**(-.3)/200)

    def test_fit(self):
        labels = self.labels+[self.labels[0]^13]
        y = np.random.default_rng(512).normal(size=(3200,6))
        for bank in (self.bank,replace(self.bank,turn=None)):
            residual, gain = f.refit(bank,y,labels)
            x = f.waveform(bank,labels).toarray()
            z = f.complex_view(y)
            exact = np.linalg.lstsq(x.T,z,rcond=None)[0]
            np.testing.assert_allclose(f.complex_view(gain),exact,atol=1.e-12)
            np.testing.assert_allclose(f.complex_view(residual),z-x.T@exact,atol=1.e-12)
            repeated = f.waveform(bank,[labels[0]]*2)
            np.testing.assert_allclose(repeated.T@exact[:2],np.outer(x[0],exact[:2].sum(0)))

    def test_public_powers(self):
        for profile,maximum in (("equal",1.),("half",1.22),("shelf",1.44)):
            e = f.energies(profile)
            self.assertAlmostEqual(e.mean(),1.)
            self.assertAlmostEqual(e.max(),maximum)
            labels = [(p<<85)|12 for p in (0,10924,16385,21846)]
            x = f.waveform(replace(self.bank,energy=e),labels)
            np.testing.assert_allclose(np.sum(abs(x.toarray())**2,axis=1),np.unique(e) if profile!="equal" else 1.)

    def test_budget_guards(self):
        frame = f.Frame(self.bank,np.ones((3200,2)))
        for kwargs in (dict(pairs=True),dict(passes=21),dict(noise=0.)):
            with self.assertRaises(ValueError):
                f.run(frame,**kwargs)
        with self.assertRaises(ValueError):
            f.select(self.bank,[],[],[],64,55.,f.Budget())

    def test_orientation_and_charging(self):
        w = self.labels[0]
        p = w>>85
        for r in (16,18,24,None):
            b = replace(self.bank,r=r or 24,checks=None if r is None else self.bank.checks,sign=None,turn=None)
            code = f.CODE if r is None else f.tag_code(r)[0]
            self.assertEqual(code.information[-1],255)
            llr = 150*f.waveform(b,[w]).data
            a,metric = f.paths(llr,32,code)
            other,_ = f.paths(-llr,32,code)
            np.testing.assert_array_equal((a[0]^other[0]).nonzero()[0],[len(a[0])-1])
            self.assertAlmostEqual(metric[0],f.L*np.logaddexp(0.,-abs(llr[0])))
            for sign in (-1,1):
                budget = f.Budget()
                labels,calls = f.select(b,[],[p,p],[sign*llr,-sign*llr],32,55.,budget)
                self.assertEqual(labels,[w])
                if r in (16,18):
                    self.assertEqual((calls,budget.tested,budget.spent),(1,1,1.))
                    budget = f.Budget(spent=640*2**(r-16))
                    self.assertFalse(f.select(b,[],[p],[llr],32,55.,budget)[0])
                    self.assertTrue(budget.exhausted)
                elif r==24:
                    budget = f.Budget(tested=f.BUDGET-1)
                    self.assertEqual(f.select(b,[],[p],[llr],32,55.,budget)[0],[w])
                    self.assertEqual(budget.tested,f.BUDGET)

    def test_lift(self):
        # Every triple of two-bit values, including repeated ones, tests one determinant.
        triples = np.array(list(product(range(4),repeat=3)),dtype=np.uint8)
        a = np.column_stack((triples,triples[:,0]^triples[:,1]^triples[:,2]))
        d = np.zeros((a.size,85),np.uint8)
        d[:,:2] = np.unpackbits(a.reshape(-1,1),axis=1)[:,-2:]
        count = np.sum(np.bitwise_xor.reduce(f.features(d).reshape(len(a),4,-1),axis=1).sum(1)==0)
        self.assertEqual(count,40)
        delta = comb(320,4)/f.P**3+comb(320,3)*(5/8)**16/f.P**2
        self.assertLess(delta+f.BUDGET/2**23,.01)
        self.assertLess(delta+2560/(2**17-20*32),.02)

    def test_scale_and_idle(self):
        b = self.bank
        for k in (0,6):
            frame,labels,_,_ = f.transmit(b,5410002,k,20.,2)
            for a in (1.,13.):
                out,meta = f.run(f.Frame(b,a*frame.y),passes=20)
                self.assertEqual(out,Counter(labels))
                self.assertAlmostEqual(meta["vhat"],a*a*np.mean(frame.y[-109:]**2))
        for m,n in ((1,30000),(8,3200),(50,3200)):
            p = .001*2.**-100
            q = betainccinv(m,m*(n-1),p)
            self.assertAlmostEqual(betaincc(m,m*(n-1),q)/p,1.,places=9)

    def test_scatter(self):
        b = self.bank
        z = np.random.default_rng(54000).standard_normal((3091,6))
        with patch.object(f,"P",128):
            observed = f.scatter_score(b,z)[:4]
        for p,val in enumerate(observed):
            u = f.iq(f.complex_view(z[b.sites[p]])*np.where(b.turn[p,:,None],-1j,1.))
            centered = u[:,:,None]*u[:,None,:]-np.eye(6)
            mat = centered.reshape(256,-1)
            prod = mat@mat.T
            target = (prod.sum()-np.trace(prod))/(256*255)+.25*np.trace(centered.mean(0))
            self.assertAlmostEqual(val,target,places=5)

    def test_pair(self):
        signs = np.tile(np.array(list(product([-1.,1.],repeat=2))),(64,1))
        for h in ([[4.,1.],[1.,5.]],[[9.,0.],[4.,0.]]):
            logits = pairs.demap(signs@h)
            agreement = abs(np.sign(logits)@signs)/len(signs)
            np.testing.assert_array_equal(agreement.sum(0),1)
            np.testing.assert_array_equal(agreement.sum(1),1)

    def test_crossing(self):
        grid = [1.,2.,3.]
        y = np.array([[[.04,.01],[.08,.03],[.04,.01]],[[.02,0]]*3,[[.03,.03]]*3])
        lo,mid,hi = summary.crossing(grid,y)
        np.testing.assert_equal(mid,[2.75,np.nan,np.nan])
        np.testing.assert_equal(lo,[2.,-np.inf,3.])
        np.testing.assert_equal(hi,[3.,1.,np.inf])

    def test_pilot_and_moments(self):
        pilot.check()
        moments.check()


if __name__ == "__main__":
    unittest.main()
