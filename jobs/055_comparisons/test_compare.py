"""Small validation cases independent of the production observations."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import common
import gf64
import li
import soft
import yan


class Checks(unittest.TestCase):
    def test_degree(self):
        for size,n,w in [(300,1000,60),(500,778,60)]:
            bank = common.patterns(np.random.default_rng(61),size,n,w)
            self.assertTrue((np.diff(bank)>0).all())
            self.assertLessEqual(np.ptp(np.bincount(bank.ravel(),minlength=n)),1)

    def test_metric(self):
        self.assertAlmostEqual(common.score([1,2,3],[1,2,4])["combined"],2/3)
        self.assertAlmostEqual(common.score([1,2,3],[1,2])["combined"],1/3)
        self.assertEqual(common.score([1,2],[])["combined"],1.)
        self.assertEqual(common.score([1,1],[1])["miss"],0)

    def test_pairing(self):
        words,h,z = common.draws(611,12,100,3200,8)
        self.assertEqual(words,common.s.f.words(611,12))
        np.testing.assert_array_equal(common.s.f.iq(h),common.s.f.channels(611,12,8,"rayleigh"))
        expected = np.random.default_rng([46102,611]).standard_normal((16,3200)).T
        np.testing.assert_array_equal(common.s.f.iq(z),expected)
        _,h,z = common.draws(611,12,100,30000,1,True)
        self.assertTrue((h==1).all())
        np.testing.assert_array_equal(z[:,0],np.random.default_rng([46102,611]).standard_normal(30000))

    def test_soft(self):
        sys.path.insert(0,str(common.ROOT/"jobs/042_polar_combinations"))
        from paper_soft import SoftSCL
        ref = SoftSCL(68,256,16,64)
        rng = np.random.default_rng(551)
        x = rng.normal(size=(6,256))*np.array([.1,1.,2.,3.,8.,12.])[:,None]
        expected = np.array([ref.decode_means(row)[0] for row in x])
        np.testing.assert_allclose(soft.posterior(li.CODE,x),expected,atol=1e-11)
        data = rng.integers(2,size=(4,68))
        ca = []
        signs = 1.-2.*li.CODE.encode(data)
        means = soft.posterior(li.CODE,9*signs,ca=ca)
        np.testing.assert_array_equal(ca,data)
        np.testing.assert_array_equal(np.sign(means),signs)

    def test_li_likelihood(self):
        # Marginalize a single BPSK sign over three receive antennas, with our old placement partially overlapping.
        rng = np.random.default_rng(2)
        y = rng.normal(size=(5,3))+1j*rng.normal(size=(5,3))
        h = rng.normal(size=(2,3))+1j*rng.normal(size=(2,3))
        sites = np.array([[0,2],[1,2]])
        means = np.array([[.1,.2],[.3,.4]])
        state = li.field(y,h,sites,means,.8)
        other = np.array([[2,4],[1,2]])
        llr,sc = li.messages(state,other,h,np.array([[1,-1],[0,1]]),"shared")
        for i in range(2):
            z = y.copy()
            v = np.full(y.shape,.8)
            z[sites[1-i]] -= means[1-i,:,None]*h[1-i]
            v[sites[1-i]] += (1-means[1-i,:,None]**2)*abs(h[1-i])**2
            def lp(q):
                return (-abs(z[other[i]]-q*h[i])**2/v[other[i]]).sum(1)
            np.testing.assert_allclose(llr[i],lp(1)-lp(-1))
            self.assertAlmostEqual(sc[i],(np.logaddexp(lp(1),lp(-1))-np.log(2)-lp(0)).sum())

    def test_nonbinary(self):
        self.assertTrue((np.count_nonzero(gf64.H,axis=0)==2).all())
        self.assertTrue((np.count_nonzero(gf64.H,axis=1)==3).all())
        rng = np.random.default_rng(550)
        bits = rng.integers(2,size=(36,84))
        encoded = gf64.encode(bits)
        values = encoded.reshape(-1,42,6)@(1<<np.arange(5,-1,-1))
        syn = np.bitwise_xor.reduce(gf64.MUL[gf64.H,values[:,None,:]],axis=2)
        self.assertFalse(syn.any())
        llr = 12*(1.-2.*encoded)
        llr[:,3] *= -1
        mean,hard,ok = gf64.decode(llr,8)
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(hard,encoded)
        np.testing.assert_array_equal(mean,1.-2.*encoded)
        # One further BP round with the previous check messages must match two rounds in one call.
        test = rng.normal(size=(5,252))
        state = np.ones((5,84,64))
        gf64.decode(test,1,state)
        np.testing.assert_allclose(gf64.decode(test,1,state)[0],gf64.decode(test,2)[0],atol=2e-12)

    def test_yan(self):
        rng = np.random.default_rng(15)
        z = rng.normal(size=(5,252))+1j*rng.normal(size=(5,252))
        v = rng.uniform(.2,3.,size=z.shape)
        flip = 1-2*rng.integers(2,size=z.shape)
        np.testing.assert_array_equal(yan.estimate(z,v),yan.estimate(z*flip,v))
        g = yan.estimate(z,v)
        expected = (abs(z+g[:,None])**2-abs(z-g[:,None])**2)/v
        np.testing.assert_allclose(yan.channel_scores(z,v,g),expected,atol=1e-13)


if __name__=="__main__":
    unittest.main()
