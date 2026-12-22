"""Independent recurrence, accounting and small receiver checks for the 057 confirmation."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import csr_matrix

import cluster57 as c
import finite57 as design
import grid57 as g
import receiver57 as receiver
import report57 as report

li = c.t.prior.li


def direct(strength,cost,passes,noise):
    remaining = np.ones(strength.shape,dtype=bool)
    for _ in range(passes):
        remaining &= (strength+cost<noise+(remaining*cost).sum(-1,keepdims=True))
    return remaining


class Finite(unittest.TestCase):
    def test_integer_ties_and_exact_limits(self):
        rng = np.random.default_rng(57)
        for k in (1,2,5,17,320):
            strength,cost = rng.integers(0,16,(2,10,k))
            for passes in (1,2,3,12,32):
                q = design.thresholds(strength,cost,passes)
                self.assertTrue((np.diff(q,axis=1)>=0).all())
                for level in (-10,-3,0,.5,1,4,10,16,*np.unique(q[0])[:6]):
                    np.testing.assert_array_equal((q<level).sum(1),direct(strength,cost,passes,level).sum(1))

    def test_recurrence(self):
        rng = np.random.default_rng(34)
        for k in (1,3,20,50):
            s,cost = rng.uniform(0,5,k),rng.uniform(0,.2,k)
            order = np.argsort(s+cost)
            x = (s+cost)[order]
            total = cost[order].cumsum()
            value = x-total[-1]
            for passes in range(1,7):
                q = design.thresholds(s[None],cost[None],passes)[0]
                np.testing.assert_allclose(q,value,atol=1e-13)
                prev = np.r_[value[1:],np.inf]
                value = np.array([max(np.minimum(prev[j:],z-total[j:])) for j,z in enumerate(x)])
                self.assertTrue((q<=value+1e-13).all())

    def test_monotonic_load(self):
        rng = np.random.default_rng(44)
        s,cost = rng.random((2,200,12))
        cost *= .15
        for n in (1,2,8):
            old = direct(s[:,:-1],cost[:,:-1],n,.2)
            more = direct(s,cost,n,.2)
            self.assertFalse(np.any(old & ~more[:,:-1]))
        with self.assertRaises(ValueError):
            design.thresholds(s,-cost,4)


class Campaign(unittest.TestCase):
    def test_complete_schedule(self):
        ids = set()
        keys = set()
        for p,items in c.schedule():
            for i in items:
                key = p.kind,p.name,i
                self.assertNotIn(key,ids)
                ids.add(key)
            if items[0]:
                continue
            for arm,levels in c.grid(p).items():
                if arm in p.grid and p.kind=="array" and arm not in receiver.PAPERS:
                    plan = receiver.plan(p.key,arm)
                    self.assertAlmostEqual(receiver.s.energy(plan).mean(),1)
                    self.assertEqual(plan.service.bits,p.key[0])
                    self.assertEqual(plan.service.m,p.key[2])
                for db in levels:
                    key = p.name,arm,db
                    self.assertNotIn(key,keys)
                    keys.add(key)
        for m in (4,8,12,16,50):
            self.assertTrue(all(("array",f"m{m}k{k}",0) in ids for k in g.LOADS))
        self.assertTrue(all(("gaussian",f"g{k}",0) in ids for k in g.LOADS))

    def test_li_cavity(self):
        rng = np.random.default_rng(571)
        def normal(shape):
            return rng.normal(size=shape)+1j*rng.normal(size=shape)
        y,h = normal((70,5)),normal((263,5))
        sites = np.array([rng.permutation(70)[:12] for _ in h])
        overlap = rng.integers(-1,12,sites.shape)
        inputs = y,h,sites,rng.uniform(-.5,.5,sites.shape),30
        ref = li.field(*inputs)
        test = receiver.field(*inputs)
        for a,b in zip(ref[:2],test[:2]):
            np.testing.assert_array_equal(a,b)
        for other in (sites,sites[:,::-1]):
            args = other,h,overlap,"shared"
            for a,b in zip(receiver.bounded_messages(li.messages)(test,*args),li.messages(ref,*args)):
                np.testing.assert_array_equal(a,b)
        b = SimpleNamespace(a=np.empty((20,1)),mask=csr_matrix(rng.normal(size=(43,69)).astype("f")))
        f = SimpleNamespace(y=y,real=False,bank=b,n0=1.)
        np.testing.assert_array_equal(receiver.coarse(f,h,"magnitude"),li.coarse(f,h,"magnitude"))

    def test_accounting(self):
        p = replace(next(g.anchor()),frames=2,grid={"new":(1.,2.)})
        words = receiver.s.words(p.first,p.k,p.key[0])
        out = words[1:]+[words[-1],1]
        self.assertEqual(c.score(p,0,out)["false"],2)
        rows = [dict(action=out,arm="new",db=db,seconds=1.,**c.score(p,0,out)) for db in (1.,2.)]
        obj = dict(release="ok",panel=p.name,kind=p.kind,i=0,seed=p.first,bank=p.public,rows=rows)
        c.validate(obj,p,0,"ok")
        for bad in (dict(rows=rows[:1]),dict(rows=rows*2),dict(bank=p.public+1),dict(release="bad")):
            with self.assertRaises(ValueError):
                c.validate(obj|bad,p,0,"ok")
        rows[0]["false"] = 0
        with self.assertRaises(ValueError):
            c.validate(obj,p,0,"ok")

    def test_no_extrapolation(self):
        p = replace(next(g.anchor()),frames=4,repeats=2)
        frames = []
        for i in range(p.frames):
            words = receiver.s.words(p.seeds(i)[0],p.k,p.key[0])
            frames.append([dict(arm=arm,db=j,action=words[n:]) for arm,nums in
                           dict(new=[0,3,1],pilot=[0,1,3],li=[3]*3,finite=[0]*3).items() for j,n in enumerate(nums)])
        _,rows,pairs = report.estimate(p,frames,draws=20)
        by = {r["arm"]:r for r in rows if r["test"]=="sum10"}
        self.assertEqual(by["new"]["db"],2)
        self.assertEqual(by["new"]["banks"],2)
        self.assertEqual(by["pilot"]["status"],"reversal")
        self.assertEqual(by["li"]["status"],"unreached")
        self.assertEqual(by["finite"]["status"],"below")
        self.assertTrue(all(np.isnan(r["saving"]) for r in pairs))
        with self.assertRaises(ValueError):
            report.estimate(p,frames[:-1]+[frames[-1][1:]],draws=20)
