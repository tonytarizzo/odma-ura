"""Model and implementation checks. Run from jobs/056_feedback with unittest."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import trials as t
import allocation
import cluster56
import feedback as fb
import finite
import limits54
import measure
import moment
import power
import reliability
import screen
import sensitivity
import soft


class FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        t.job.pbs.build(cls.tmp.name)
        cls.p = t.design("anchor","final")
        cls.bank = t.s.geometry(cls.p,56500001)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_soft(self):
        code = t.s.code(self.p.payload,self.p.r,self.p.length)
        llr = np.random.default_rng(121).normal(0,2,(8,code.n))
        x,w,_ = moment.paths(code,llr,32)
        y = np.einsum("ijk,ij->ik",x,w)+(1-w.sum(1,keepdims=True))*np.tanh(llr/2)
        np.testing.assert_allclose(y,soft.posterior(code,llr),atol=2e-12)
        self.assertTrue(np.all(w.sum(1)<=1+1e-12))

    def test_pilot_scores(self):
        from types import SimpleNamespace
        import shortlist
        rng = np.random.default_rng(104)
        h = rng.standard_normal((9,4))+1j*rng.standard_normal((9,4))
        y = rng.standard_normal((512,4))+1j*rng.standard_normal((512,4))
        frame = SimpleNamespace(bank=SimpleNamespace(a=np.empty((0,0))),n0=1.8,y=y)
        actual = shortlist.scores(frame,h)
        x,r = t.s.f.iq(h),t.s.f.iq(y)
        for i in (0,3,7):
            rest = np.delete(x,i,axis=0)
            inv = np.linalg.inv(.9*np.eye(8)+.5*rest.T@rest)
            ll = lambda q: -.5*np.einsum("ij,jk,ik->i",q,inv,q)
            marginal = np.logaddexp(ll(r+x[i]),ll(r-x[i]))-np.log(2.)-ll(r)
            np.testing.assert_allclose(actual[:,i]-.5*x[i]@inv@x[i],marginal,atol=1e-11)

    def test_cavity(self):
        rng = np.random.default_rng(902)
        p = np.arange(11)
        z = rng.normal(size=(self.bank.n-self.bank.quiet,16))
        mu = rng.uniform(-1,1,(len(p),self.p.length))
        scale = rng.uniform(1.01,1.2,len(p))
        cavity = moment.fit(self.bank,p,mu,z,scale,cavity=True)
        for i in (0,3,10):
            keep = p!=i
            h = moment.fit(self.bank,p[keep],mu[keep],z,scale[keep])
            pred = mu[keep,:,None]*t.s.f.iq(h)[:,None,:]
            residual = z-fb.ref.scatter(self.bank,z,p[keep],pred)
            np.testing.assert_allclose(cavity[i],fb.arr.align(self.bank,residual,p[[i]])[0],atol=1.e-12)

    def test_thresholds(self):
        rng = np.random.default_rng(462)
        for k in (1,5,20,320):
            v,total = power.g.ordered(rng.random((24,k)),rng.random((24,k)),k)
            for passes in (1,2,5,32):
                b = power.thresholds(v,total,passes)
                self.assertTrue(np.all(np.diff(b)>=0))
                for n0 in np.linspace(-.5,1,25):
                    actual = power.g.remaining(v,total,n0,passes)
                    np.testing.assert_array_equal((b<n0).sum(1),actual)

    def test_bounds(self):
        for k in (0,1,2,99,319,320):
            np.testing.assert_allclose(reliability.limits(self.p,k,2560),limits54.false_limits(self.p,k))
        budget = reliability.allowance(self.p,.02)
        self.assertEqual(budget,615)
        self.assertLess(reliability.limits(self.p,320,budget)[0],.005)
        self.assertGreater(reliability.limits(self.p,320,budget+1)[0],.005)
        self.assertEqual(reliability.needed_bits(self.p,.10),18)
        self.assertEqual(reliability.needed_bits(self.p,.02),20)
        self.assertLess(reliability.limits(t.design("anchor","new_tight"),320,2560)[0],.005)

    def test_adjacent(self):
        # Independent evaluation via the integer-shape Gamma survival function, including the K-1 copy cap.
        from math import exp,factorial
        for name in ("four","anchor","sixteen","large"):
            p = t.design(name,"final")
            m = p.service.m
            weights,levels = p.allocation()
            survival = lambda x: exp(-x)*sum(float(x)**i/factorial(i) for i in range(m))
            for k in (1,100,320):
                rho = p.service.bits*10**(limits54.required(limits54.adjacent,p,k)/10)
                alpha = reliability.limits(p,k-1,p.allowance)[1]*2.**-p.service.bits
                low,high = 0.,500.
                for _ in range(80):
                    mid = (low+high)/2
                    x = levels*rho
                    threshold = (1+x)*(mid+m*np.log1p(x))/x
                    if weights@np.array([survival(y) for y in threshold])>alpha:
                        low = mid
                    else:
                        high = mid
                miss = 1-weights@np.array([survival(y) for y in threshold/(1+x)])
                self.assertAlmostEqual(miss-(k-1)*2.**-p.service.bits,p.service.target,places=8)

    def test_gate(self):
        from dataclasses import replace
        bank = replace(self.bank,sites=self.bank.sites[:257],turn=self.bank.turn[:257])
        for m in (4,8,16,50):
            z = np.random.default_rng(m).normal(size=(bank.n-bank.quiet,2*m))
            rows = fb.arr.align(bank,z,np.arange(len(bank.sites)))
            score,_ = fb.arr.project(rows)
            gate = np.quantile(score,.8)
            indices = screen.survivors(bank,z,gate)
            self.assertTrue(set(np.flatnonzero(score>=gate))<=set(indices))
            self.assertTrue(np.all(score[indices]>=gate-.001))

    def test_control(self):
        for k in (0,100,320):
            frame,_,_ = t.s.transmit(self.p,self.bank,56500002,k,-4.5)
            base,meta = t.decode(frame,"final")
            test,info = fb.run(frame,mode="plain")
            self.assertEqual(base,test)
            self.assertEqual(meta,info)

    def test_silence_and_budget(self):
        for k in (0,50):
            frame,_,_ = t.s.transmit(self.p,self.bank,56500003,k,-4.6)
            out,meta = fb.run(frame,mode="fit_joint1",ordered=True,budget=615,head=4)
            self.assertLessEqual(meta["spent"],615)
            self.assertLessEqual(len(out),320)
            if not k:
                self.assertFalse(out)

    def test_installed_power(self):
        for arm in ("lp","new","new_tight","pair","cert18","cert19","flat18","split18"):
            plan = t.design("anchor",arm)
            energy = t.s.energy(plan)
            self.assertEqual(len(energy),1<<plan.j)
            self.assertAlmostEqual(energy.mean(),1.)
            self.assertLessEqual(energy.max(),2.)
            if arm=="pair":
                self.assertAlmostEqual(energy.var(),t.s.energy(self.p).var())
            if arm in ("cert18","cert19","new_tight"):
                self.assertLessEqual(reliability.limits(plan,320,plan.allowance)[0],.005)

    def test_allocation(self):
        # Compare the cutting-plane solution with exhaustive two-moment mixtures on a three-point alphabet.
        levels = np.array([.75,1.,1.25])
        z = np.linspace(0.,2.,41)
        count = np.minimum(1.,z[:,None]/levels)
        energy = count**2*levels
        beta = np.array([.1,.95])
        base = np.array([.4,.2])
        miss = .5
        lower,w,i = allocation.solve(levels,z,count,energy,beta,miss,base)
        upper,_,_ = allocation.solve(levels,z,count,energy,beta,miss,base,upper=True)
        self.assertAlmostEqual(levels@w,1.)
        self.assertLessEqual(count[i]@w,miss+1.e-9)
        self.assertLessEqual(lower,upper+1.e-9)
        grid = np.linspace(0,.5,1001)
        weights = np.stack([grid,1-2*grid,grid])
        valid = count@weights<=miss+1.e-12
        noise = z[:,None,None]-beta[None,:,None]*(np.vstack((energy[1:],levels))@weights)[:,None,:]
        ratios = np.minimum.accumulate((noise/base[None,:,None]).min(1)[::-1],axis=0)[::-1]
        self.assertAlmostEqual(lower,ratios[valid].max(),places=3)

    def test_power_transition(self):
        from unittest.mock import patch
        plan = t.design("anchor","flat18")
        with patch.object(power.g,"load",return_value=None), patch.object(power.g,"quantiles",return_value=np.linspace(.75,.85,12)):
            f,g = sensitivity.law(plan),sensitivity.law(plan,.001)
        s,beta = sensitivity.transition(f,.075)
        split,_ = sensitivity.transition(g,.075)
        for factor in (.8,1.1):
            n,z,analytic = sensitivity.sensitivity(f,s,beta*factor)
            changed,_,_ = sensitivity.sensitivity(g,split,beta*factor)
            self.assertEqual(z>s,factor>1)
            self.assertEqual(analytic>0,factor>1)
            self.assertAlmostEqual(analytic,(changed-n)*1.e6,places=6)

    def test_surrogate_bound(self):
        from unittest.mock import patch
        z = np.r_[np.linspace(.015,.23,41),np.inf]
        rates = np.linspace(.001,2.,15)
        p = self.p
        with patch.object(power.g,"load",return_value=None), patch.object(power.g,"quantiles",return_value=np.array([.8])):
            cdf,logmgf = finite.laws(p,.97,z,rates)
        self.assertAlmostEqual(cdf[-1],1.)
        w,x = p.allocation()
        m = p.service.m
        np.testing.assert_allclose(np.exp(logmgf[:,-1]),(1-np.outer(rates,x)/m)**(-m)@w)
        sites = (p.service.n-p.quiet)/.97
        args = cdf,logmgf,z,rates,sites,320
        a = finite.bound(*args,.025,1)
        b = finite.bound(*args,.025,32)
        self.assertTrue(0<b<a<=1.)
        self.assertGreaterEqual(finite.bound(*args,.03,32),b)

    def test_banks(self):
        spec = list(cluster56.panels())
        jobs = cluster56.schedule(spec)
        self.assertEqual(len(jobs),sum(row[3]*row[4] for row in spec))
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                cluster56.check(Path(tmp),jobs,"wrong")
        rows = [dict(seed=i,public=i//2,service="anchor",k=320,arm="new",db=x,combined=(.15+.05*(i//2))*(1-x))
                for i in range(4) for x in (0.,1.)]
        curve = measure.curves(rows)["new"]
        self.assertEqual(len(np.unique(curve[3].round(8))),3)
        with self.assertRaises(ValueError):
            measure.curves(rows[:-1])

    def test_saved_actions(self):
        task = (56500030,56500031,"anchor",24,(-4.3,),("new","new_tight","cert19"))
        rows = measure.validate(t.simulate(task),task)
        with self.assertRaises(ValueError):
            measure.validate(rows[1:],task)
        with self.assertRaises(ValueError):
            measure.validate(rows+[rows[0]],task)
        for key,value in (("spent",2561),("false",20),("public",0),("terminal",[-1]),("wide",257)):
            with self.assertRaises(ValueError):
                measure.validate([dict(rows[0],**{key:value}),*rows[1:]],task)


if __name__=="__main__":
    unittest.main()
