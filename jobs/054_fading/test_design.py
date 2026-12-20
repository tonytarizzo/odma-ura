"""Physical contract, search accounting and independent checks on the design calculation."""
from collections import Counter
from dataclasses import fields, replace
from math import comb
import unittest

import numpy as np
from scipy.special import gamma, gammainccinv, gammaincinv, roots_genlaguerre
from scipy.stats import ncf

import allocation54 as allocation
import array54 as array
import bench54 as bench
import compare
import fading as f
import limits54 as bounds
import predict as g
import service54 as radio
import final54 as cluster
import refine54 as refine
import stall54 as stall


class DesignRules(unittest.TestCase):
    def test_revisit_budget(self):
        for budget,queries in [(2560,1056),(2520,2080)]:
            bound = g.exception(15)+(budget+comb(g.CAP,2)*queries/2**15/65)/(2**17-queries)
            self.assertLess(bound,.02)

    def test_collisions(self):
        self.assertEqual(g.collisions(15,0),0.)
        for j in (3,13,16):
            self.assertAlmostEqual(g.collisions(j,2),.5/(2**j))
        self.assertEqual(g.prefix(.005),15)
        self.assertGreater(g.collisions(14,320),.005)
        self.assertLess(g.collisions(15,320),.005)

    def test_checks(self):
        for j in range(13,17):
            for fdr in (.005,.02,.04):
                for w in (640,1280,2560,5120):
                    r = g.check_bits(j,fdr,w)
                    self.assertLessEqual(g.exception(j)+w/(2**(r-1)-640),fdr)
                    self.assertGreater(g.exception(j)+w/(2**(r-2)-640),fdr)
        self.assertEqual([g.check_bits(15,.02,w) for w in (640,1280,2560,5120)],[16,17,18,19])
        with self.assertRaises(ValueError):
            replace(bench.locked("anchor"),r=17)

    def test_exhaustive_orders(self):
        rng = np.random.default_rng(548005)
        for k in (2,4,6):
            a,v = rng.uniform(.1,2.,(2,12,k))
            _,z = g.margins(v,a,5)
            for n0 in (.0,.3,.6,1.,2.):
                left = g.remaining(*g.ordered(v,a,5),n0,k)
                np.testing.assert_array_equal(left,np.sum(z<n0,axis=1))
                self.assertTrue((left<=g.remaining(*g.ordered(v,a,5),n0,1)).all())
            for row in range(len(a)):
                for n0 in (.0,.3,.6,1.,2.):
                    def solve(left):
                        active = sum(a[row,j] for j in left)
                        moves = [i for i in left if v[row,i]>=n0+(active-a[row,i])/5]
                        return min((solve(left-{i}) for i in moves),default=len(left))
                    self.assertEqual(solve(set(range(k))),np.sum(z[row]<n0))

    def test_precise_ties(self):
        # Packet 2 has lower tolerance but more power. Only removal of 2 is possible at this noise.
        _,z = g.margins(np.array([[.6,.5]]),np.array([[.1,.5]]),1.)
        np.testing.assert_allclose(z,[[.4,.4]])
        a,b = bench.locked("anchor"),bench.locked("short")
        p,db,_ = g.select([a,b],np.array([[1.,2.,np.inf],[.2,4.,np.inf]]))
        self.assertEqual(p,a)
        self.assertTrue(np.isinf(db[-1]))

    def test_public_energy(self):
        for name in bench.SERVICES:
            p = bench.locked(name)
            e = radio.energy(p)
            self.assertEqual(len(e),1<<p.j)
            self.assertAlmostEqual(e.mean(),1.)
            self.assertLessEqual(e.max()*256/p.length,3.)
            self.assertLessEqual(e.max(),2.)
        np.testing.assert_array_equal(radio.energy(g.standard(g.Service(100,3200,8))),f.energies("half"))

    def test_frozen_panels(self):
        import pbs
        panels = " ".join(bench.PANELS_BY_STUDY.values()).split()
        seeds = [seed for panel in panels for _,seed,*_ in bench.tasks(panel)]
        self.assertEqual(len(seeds),len(set(seeds)))
        release = bench.stage("release")[3]["rule"]
        self.assertEqual(release,replace(bench.locked("anchor"),score="scatter",limit=1024,passes=32))
        for (_,seed,bank,points,plans),task in zip(bench.tasks("paper_match"),pbs.schedule(5470001),strict=True):
            self.assertNotIn(seed,seeds)
            self.assertEqual((seed,bank),task[:2])
            self.assertEqual(plans,{"rule":release})
            k = task[2][0][1]
            self.assertEqual(radio.words(seed,k,100),f.words(seed,k))
            self.assertEqual({(n,law,arms) for n,_,law,arms in points},{(k,"rayleigh",("rule",))})
            self.assertTrue(set(pbs.GRIDS[k][0])<={db for _,db,_,_ in points})


class Mathematics(unittest.TestCase):
    def test_raw_count(self):
        p = bench.locked("anchor")
        rms = bounds.region_error(p,250,-4.,False)
        self.assertAlmostEqual(rms[0]**2,sum(bounds.count_error(p,250,-4.).values()))
        self.assertAlmostEqual(rms[1]**2,1/(p.quiet*p.service.m))
        self.assertTrue(np.all(bounds.region_error(p,250,-4.)>rms))
        self.assertAlmostEqual(bounds.shared_overlap(p.payload,p.r,p.length),1/p.length)
        errors = [sum(bounds.count_error(p,250,-4.,q).values()) for q in range(1,p.service.n-p.length+1)]
        self.assertEqual(bounds.quiet_oracle(p,250,-4.),1+np.argmin(errors))
        self.assertAlmostEqual(np.sqrt(errors[p.quiet-1]),7.681,places=3)
        self.assertEqual(bounds.count_error(replace(p,spread=0.),250,-4.)["power"],0.)
        self.assertEqual(bounds.quiet_oracle(p,0,-4.),p.service.n-p.length)

    def test_cap_quadrature(self):
        c,m,b,r = 128,8,70.,21.
        a = bounds.cap_area(c,b)
        x,w = roots_genlaguerre(160,m-1)
        expected = w@ncf.cdf(a*(c-1)/(1-a),1,c-1,2*r*x)/gamma(m)
        self.assertAlmostEqual(bounds.cap_miss(c,m,b,r),expected,places=9)
        p = bench.locked("anchor")
        self.assertGreater(bounds.search_bits(p),p.payload)
        self.assertGreater(bounds.polar_miss(p,320,r),bounds.polar_miss(p,320,r,use_checks=False))

    def test_detection(self):
        for name in bench.SERVICES:
            p = bench.locked(name)
            s = p.service
            z = gammainccinv(s.m,g.CAP/2.**s.bits)
            rho = z/gammaincinv(s.m,s.target)-1
            self.assertTrue(bounds.equal_support(s))
            self.assertAlmostEqual(bounds.detection_miss(replace(p,spread=0.),100,rho),s.target,places=9)
            self.assertGreaterEqual(bounds.detection_miss(p,100,rho),s.target-1.e-9)
            self.assertGreater(bounds.load_bound(p,320),bounds.load_bound(p,10))

    def test_population(self):
        x = np.arange(1001)/100
        f,h = allocation.moments(1,x,[1.],np.ones(1))
        np.testing.assert_allclose(f[:,0],1.-np.exp(-x))
        np.testing.assert_allclose(h[:,0],1.-(1.+x)*np.exp(-x))
        lo,hi = allocation.noise(x,f[:,0],h[:,0],np.array([0.,4.]),.1)
        self.assertLessEqual(lo[0],-np.log(.9))
        self.assertGreaterEqual(hi[0],-np.log(.9))
        self.assertLess(hi[1],0.)

    def test_mix(self):
        for name,table in bench.MIX.items():
            p = replace(bench.locked(name),spread=0.,mix=table)
            self.assertAlmostEqual(radio.energy(p).mean(),1.)
            self.assertEqual(sum(a for a,_ in table),2**p.j)
        with self.assertRaises(ValueError):
            replace(p,mix=((32768,-1.),))

    def test_direction(self):
        rows = np.random.default_rng(9854).normal(size=(2,32,6))
        y = rows[:,:,0]
        half,tau = radio.projected(np.array([1.7,1.8]),y,6)
        updated = radio.innovation(rows,y,half,tau)
        for i in range(2):
            r = np.tanh(half[i])
            r -= y[i]*(r@y[i])/(y[i]@y[i])
            for j in range(32):
                other = np.arange(32)!=j
                weight = r[other]
                line = (weight@rows[i,other,1:])/(1/tau[i]+weight@weight)
                self.assertAlmostEqual(updated[i,j],half[i,j]+line@rows[i,j,1:])
        flipped = radio.innovation(rows,-y,-half,tau)
        np.testing.assert_allclose(flipped,-updated)


class FinalDesign(unittest.TestCase):
    def test_extrinsic(self):
        values = np.random.default_rng(41).normal(size=(3,8))
        frozen = np.arange(8)<7
        out = refine.extrinsic(values,frozen)
        np.testing.assert_allclose(out,values.sum(axis=1,keepdims=True)-values,atol=1.e-11)
        np.testing.assert_allclose(refine.extrinsic(values,frozen&False),0.,atol=1.e-12)
        # The last unfrozen bit changes every chip sign together.
        mask = np.array([True,True,True,False,True,False,False,False])
        np.testing.assert_allclose(refine.extrinsic(-values,mask),-refine.extrinsic(values,mask),atol=1.e-10)

    def test_occupancy_and_search(self):
        from scipy.stats import binom
        for k in (1,2,3,10,100,320):
            z = np.arange(k+1)
            expected = binom.pmf(z,k,2.**-15)@np.maximum(z-2,0)*2**15/k
            self.assertAlmostEqual(expected,bounds.two_floor(15,k),places=12)
        p = cluster.design("anchor","final")
        self.assertEqual(bounds.path_limit(p),1280)
        self.assertLess(bounds.false_limits(p,320)[0],.02)
        self.assertLess(bounds.false_limits(p,0)[1],.021)
        for k in (1,100,320):
            self.assertGreater(bounds.required(bounds.adjacent,p,k),bounds.required(bounds.detection_miss,p,k))
        equal = replace(p,spread=0.)
        shape = p.service.m
        for k in (1,320):
            threshold = gammainccinv(shape,bounds.false_limits(p,k-1)[1]*2.**-100)
            rho = threshold/gammaincinv(shape,p.service.target)-1
            self.assertAlmostEqual(bounds.adjacent(equal,k,rho),p.service.target,places=10)

    def test_stall_frontier(self):
        rng = np.random.default_rng(54009)
        for k in (1,2,7,8):
            v,a = g.ordered(rng.uniform(.5,1.5,(32,k)),rng.uniform(.2,1.8,(32,k)),k*1.5)
            v *= 1-np.arange(k-1,-1,-1)/(3*k)
            barrier = (v-a)[:,(k-1)//2:].min(1)
            for n in (.1,.4,.6,.8,1.):
                expected = barrier<n
                q = g.remaining(v,a,n,k)
                np.testing.assert_array_equal(expected,2*q>=k)
            self.assertLessEqual(stall.frontier(v,a,1),stall.frontier(v,a,k))
            one = v[:,(k-1)//2]-a[:,-1]
            self.assertAlmostEqual(stall.frontier(v,a,1),np.quantile(one.clip(min=0),.05,method="lower"),delta=.0001)

    def test_frozen_eight_antenna_reference(self):
        p = cluster.design("anchor","final")
        reference = g.Design(g.Service(100,3200,8,.10,.02),15,18,256,109,.75,.6950399226852981,2560,
                             score="scatter",limit=1024,width=32,passes=32)
        self.assertAlmostEqual(p.cutoff,reference.cutoff,places=12)
        self.assertEqual(replace(p,cutoff=reference.cutoff),reference)
        self.assertEqual(cluster.receiver("final"),dict(combine="adaptive",review=True,resume=True))
        self.assertEqual(radio.CAP,320)
        np.testing.assert_allclose(radio.energy(p),np.repeat([.77125,.8313337758652264,.96625,1.33],
                                                            [10924,5461,5461,10922]),rtol=1.e-12)

    def test_final_schedule(self):
        jobs = cluster.schedule()
        self.assertEqual(len(jobs),len({x[0] for x in jobs}))
        self.assertTrue(all(s>=5970001 and s!=u for s,u,*_ in jobs))
        self.assertEqual({k for _,_,service,k,grid in jobs if service=="anchor" and "paper" in grid},set(compare.MARKERS))
        for service,k,n,grid in cluster.panels():
            self.assertGreater(n,1)
            self.assertIn("final",grid)
            for arm,levels in grid.items():
                self.assertEqual(tuple(sorted(set(levels))),levels)
                if arm=="paper":
                    self.assertIn(cluster.design(service,"final").service.m,(8,50))
                    continue
                plan = cluster.design(service,arm)
                self.assertAlmostEqual(radio.energy(plan).mean(),1.)
                self.assertLess(bounds.false_limits(plan,k)[0],plan.service.false)
                self.assertNotIn("k",cluster.receiver(arm))
            if service=="anchor" and k in compare.MARKERS:
                self.assertIn(compare.MARKERS[k],grid["final"])
                self.assertIn(compare.MARKERS[k],grid["paper"])


class Physical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compare.build_worker()
        cls.p = g.standard(g.Service(100,3200,8))
        cls.bank = radio.geometry(cls.p,5481000)

    def test_real_receiver(self):
        seed = 5481000
        p,b = self.p,self.bank
        x,words,var = radio.transmit(p,b,seed,30,-3.)
        old = f.geometry(seed,"half",p.quiet,"rotate",True,p.service.n,18)
        obs,labels,_,v = f.transmit(old,seed,30,-3.,8)
        self.assertEqual(words,labels)
        self.assertEqual(v,var)
        np.testing.assert_array_equal(x.y,obs.y)
        result,meta = radio.run(x)
        ref,m = f.run(obs,passes=20)
        self.assertEqual(result,ref)
        for key in ("rounds","spent","tested","veto"):
            self.assertEqual(meta[key],m[key])

    def test_separate_iq(self):
        for name in ("short","twelve","extended"):
            p = bench.locked(name)
            bank = radio.geometry(p,5481901)
            x,words,v = radio.transmit(p,bank,5481902,4,4.)
            signals = radio.waveform(p,bank,words).toarray()
            self.assertTrue((signals[:,-p.quiet:]==0).all())
            self.assertTrue((np.count_nonzero(signals,axis=1)==p.length).all())
            np.testing.assert_allclose(np.sum(abs(signals)**2,axis=1),1.)
            self.assertAlmostEqual(2*p.service.bits*v*10**.4,1.)
            gain = f.channels(5481902,4,p.service.m,"rayleigh")
            noise = (x.y[:,::2]+1j*x.y[:,1::2])-signals.T@(gain[:,::2]+1j*gain[:,1::2])
            iid = np.random.default_rng([46102,5481902]).normal(size=(2*p.service.m,p.service.n)).T*np.sqrt(v)
            np.testing.assert_allclose(noise,iid[:,::2]+1j*iid[:,1::2],atol=1.e-14)
            result,meta = radio.run(x)
            self.assertTrue(Counter(words)<=result)
            self.assertLessEqual(meta["spent"],p.allowance)
            del bank,x

    def test_blind_and_silent(self):
        x,_,_ = radio.transmit(self.p,self.bank,5481600,0,-3.)
        self.assertEqual([a.name for a in fields(x)],["design","bank","y"])
        self.assertFalse(radio.run(x)[0])
        for params in (dict(k=0),dict(noise=1.),dict(gain=1.)):
            with self.assertRaises(ValueError):
                radio.run(x,**params)
        with self.assertRaises(ValueError):
            radio.run(replace(x,y=x.y[:,:-2]))
        with self.assertRaises(ValueError):
            radio.run(replace(x,design=replace(self.p,spread=0.)))

    def test_light_region(self):
        p,b = replace(self.p,quiet=0),array.light_bank(self.bank,5481012)
        q = self.p.quiet
        self.assertTrue(np.all(np.sum(b.sites>=b.n-q,axis=1)==1))
        self.assertTrue(np.all(np.sum(self.bank.sites!=b.sites,axis=1)==1))
        frame,truth,v = radio.transmit(p,b,5481003,8,3.)
        x = radio.waveform(p,b,truth).toarray()
        np.testing.assert_allclose(np.sum(abs(x[:,-q:])**2,axis=1),np.sum(abs(x)**2,axis=1)/p.length)
        result,meta = radio.run(frame,combine="guarded",review=True,light=q)
        self.assertGreater(meta["skipped"],0)
        self.assertTrue(Counter(truth)<=result)
        raw,noise = array.meter(frame.y,q,1/p.length)
        self.assertEqual((raw,noise),(meta['raw'],meta['vhat']))
        np.testing.assert_allclose(np.sum(frame.y**2)/p.service.m,raw+2*p.service.n*noise)
        with self.assertRaises(ValueError):
            array.meter(frame.y,q,.5)
        with self.assertRaises(ValueError):
            radio.run(frame,combine="adaptive")

    def test_sparse_switch(self):
        p = g.receiver(bench.locked("anchor"))
        bank = radio.geometry(p,5840004)
        frame,truth,_ = radio.transmit(p,bank,5840004,1,8.)
        result,meta = radio.run(frame,combine="adaptive",review=True)
        self.assertFalse(meta['enabled'])
        self.assertEqual(result,Counter(truth))
        self.assertEqual(result,radio.run(frame)[0])
        frame,_,_ = radio.transmit(p,bank,5840004,80,-4.)
        result,meta = radio.run(frame,combine="adaptive",review=True)
        self.assertTrue(meta['enabled'])
        self.assertEqual(result,radio.run(frame,combine="guarded",review=True)[0])

    def test_soft_subtraction(self):
        x,words,v = radio.transmit(self.p,self.bank,5481210,80,-5.)
        z,_ = array.whiten(self.bank,x.y)
        p = np.array([w>>self.p.payload for w in words[:4]])
        # Explicitly remove every other mask in the physical IQ coordinates.
        pred,signals = [],[]
        for j in p:
            y = array.align(self.bank,z,np.array([j]))[0]
            vals,vecs = np.linalg.eigh(y.T@y/len(y))
            u,s,c = vecs[:,-1],vals[-1]-1,z.shape[1]/len(y)
            a = .5*(s-c+np.sqrt(max(0,(s-c)**2-4*c)))
            h = u*np.sqrt(max(a*a-c,0)/(a+c))
            signs = np.tanh(y@h)
            physical = np.zeros_like(f.complex_view(z))
            physical[self.bank.sites[j]] = f.complex_view(signs[:,None]*h)*np.where(self.bank.turn[j,:,None],1j,1.)
            pred.append(f.iq(physical))
            signals.append((s,u))
        got = array.joint(self.bank,z,p,"fixed")
        for i,j in enumerate(p):
            s,u = signals[i]
            y = z-.5*sum(x for t,x in enumerate(pred) if t!=i)
            projected = array.align(self.bank,y,np.array([j]))[0]@u
            np.testing.assert_allclose(got[i],2*np.sqrt(max(s,0))*self.bank.sign[j]*projected,atol=1.e-10)

    def test_shared_placement(self):
        p = replace(self.p,score="scatter",limit=1024,passes=32)
        words = [(j<<p.payload)+2*j for j in range(68)]+[1]
        gain = f.channels(5481430,len(words),p.service.m,"rayleigh")
        gain[0] *= 4
        y = f.iq(radio.waveform(p,self.bank,words).T@f.complex_view(gain))
        y += np.random.default_rng(5481431).normal(size=y.shape)*.01
        frame = radio.Frame(p,self.bank,y)
        first,meta = radio.run(frame,combine="fixed")
        both,review = radio.run(frame,combine="fixed",review=True)
        self.assertEqual(both,first+Counter(review["extra"]))
        self.assertIn(1,review["extra"])
        self.assertIn(0,first)
        self.assertLessEqual(review["spent"],2560)

    def test_profile_has_no_tag_access(self):
        p = cluster.design("anchor","final")
        bank = replace(self.bank,energy=radio.energy(p))
        obs,labels,_ = radio.transmit(p,bank,5490200,1,2.)
        mask = np.array([labels[0]>>p.payload])
        def proposal(book):
            return list(refine.proposals(p,book,obs.y,mask))[0][1]
        rows = proposal(bank)
        self.assertTrue(0<len(rows)<=256)
        np.testing.assert_array_equal(rows,proposal(replace(bank,checks=None)))
        value,_ = radio.verify(p,bank.checks[mask[0]],rows)
        self.assertEqual(value,labels[0]%(1<<p.payload))

    def test_cluster_validation(self):
        task = (5960002,5961002,"anchor",0,{"final":(-5.,)})
        rows = cluster.simulate(task)
        self.assertTrue(cluster.check(rows,task))
        for key,value in [("bank",1),("plan","stale"),("receiver",{}),("tested",10**9),("wide",258),("spent",2561),
                          ("sent",1.),("miss",1),("action",[-1]),("extra",[3]),("vhat",0.)]:
            with self.assertRaises(ValueError,msg=key):
                cluster.check([dict(rows[0],**{key:value})],task)
        for invalid in ([],rows+rows):
            with self.assertRaises(ValueError):
                cluster.check(invalid,task)

    def test_scoring(self):
        row = bench.measure(self.p,self.bank,5481111,5481000,5,-2.,"rayleigh","old",1.)
        def check(r):
            return bench.validate([r],5481111,5481000,[(5,-2.,"rayleigh",("old",))],{"old":self.p})
        self.assertTrue(check(row))
        for key,val in [("miss",42),("false",42),("bank",1),("spent",2561),("action",[-1]),("sent",0)]:
            with self.assertRaises(ValueError):
                check(dict(row,**{key:val}))


if __name__=="__main__":
    unittest.main()
