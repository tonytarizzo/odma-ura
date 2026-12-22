from dataclasses import replace
import subprocess
import sys
import unittest

import numpy as np

import grid58 as g
import arrays58 as a
import cluster58 as cluster
import design58 as d
import report58


class Capacity(unittest.TestCase):
    def test_dominance_and_constraint(self):
        scores = np.array([[1.,4.],[2.,2.],[.8,3.]])
        i,stat = d.choose(scores)
        self.assertEqual(i,2)
        self.assertLess(stat["fixed_loss"],0.)
        self.assertEqual(d.choose(scores,slack=0.)[0],1)
        scores[2,1] = 5.
        self.assertEqual(d.choose(scores)[0],0)

    def test_unserved_peak(self):
        scores = np.array([[1.,np.inf],[2.,3.],[3.,2.]])
        i,stat = d.choose(scores)
        self.assertFalse(stat["fixed_feasible"])
        self.assertEqual(i,1)
        self.assertEqual(stat["min_loss"],1.)
        with self.assertRaises(ValueError):
            d.choose(scores[:1])

    def test_menu(self):
        for key in ((100,3200,4),(128,3200,8),(100,3200,8)):
            options = dict(d.menu(key))
            self.assertEqual(next(iter(options.values())),a.plan(key,"fixed"))
            self.assertEqual(len(options),len(set(options.values())))
            for p in options.values():
                e = a.s.energy(p)
                self.assertEqual(len(e),1<<p.j)
                self.assertAlmostEqual(e.mean(),1.)
                self.assertGreater(e.min(),0)
                self.assertLessEqual(e.max()*256/p.length,3.)
                self.assertLessEqual(d.f.limits(p,320,p.allowance)[0],.02)
            if key[2]==4:
                self.assertEqual(options["256-9/16@0.5"],a.plan(key,"guard"))
                self.assertEqual(options["256-spread0.625"],a.plan(key,"cap200"))
            if key[0]==128:
                self.assertEqual({p.length for p in options.values()},{256,512})
                self.assertEqual(options["512-11/16@0.75"],a.plan(key,"guard"))
        strict = a.plan((100,3200,8),"strict")
        self.assertEqual(replace(strict,spread=0.),a.plan((100,3200,8),"flat19"))

    def test_schedule(self):
        jobs = list(cluster.schedule())
        self.assertEqual(sum(p.frames for p in g.panels()),sum(len(ids) for p,ids in jobs))
        self.assertFalse(any(p.archive for p in g.panels() if p.name.startswith("confirm")))
        for p in g.panels():
            if p.kind in ("array","adaptive"):
                for arm in p.grid:
                    self.assertEqual(a.plan(p.key,arm).service.bits,p.key[0])
            report58.compare(p,cluster.c.grid(p))

    def test_meter_and_signs(self):
        # Keep the min-sum kernel and fading decoder out of the same interpreter.
        subprocess.run([sys.executable,"-c","""
import numpy as np
import gm58 as m
book = m.geometry(88,j=12,compact=True)
assert len(book.slots)==1
assert (book.positions[:,0]==0).all() and book.positions[:,1:].min()>0
f,words,v = m.transmit(book,123,50,.4)
x = np.zeros(m.N)
for label in words:
    p,signs = book.symbols(label)
    assert np.isclose(signs@signs,1.) and signs[0]==book.slots[0]
    x[book.positions[p]] += signs
z = np.random.default_rng([46102,123]).standard_normal(m.N)
np.testing.assert_allclose(f.y,x+z*np.sqrt(v),atol=1.e-12)
np.testing.assert_allclose(m.meter(f)[0],50+z[0]*np.sqrt(512*v))
score,q = m.soft_load(f.y,book.positions[:,1:],np.sqrt(book.power/512),v,50)
assert np.isclose(q.sum(),50,atol=1.e-4) and np.isfinite(score).all()
"""],cwd=g.HERE,check=True)

    def test_sign_pairs(self):
        subprocess.run([sys.executable,"-c","""
import numpy as np
import gm58 as m
import pair58 as pair
rng = np.random.default_rng(58300)
c = m.geometry(13,compact=True).code
index = c.information[c.information<256]
table = pair.patterns(tuple(index))
data = rng.integers(2,size=(64,c.payload_bits),dtype=np.uint8)
signs = 1.-2.*c.encode(data)
selected = data[:,c.information[:c.payload_bits]<256]@(1<<np.arange(len(index)))
np.testing.assert_array_equal(signs[:,:256]*signs[:,256:],np.tile(table[selected],4))
x = rng.normal(0,.5,(3,511))
mu,rel,z = pair.feedback(x,table)
t = np.column_stack((np.ones(3),np.tanh(x)))
u = t[:,:256]*t[:,256:]
# Direct finite products for a few messages, including the mate of the constant sign.
d = np.tile(table,4)
weights = np.prod(1+u[:,None]*d[None],axis=-1)
np.testing.assert_allclose(z,np.log(weights.mean(1)),atol=2.e-12)
for chip in [1,64,255,256,322,511]:
    j = chip%256
    rest = weights/(1+u[:,j,None]*d[:,j])
    expected = (rest@d[:,j])/rest.sum(1)*t[:,chip^256]
    np.testing.assert_allclose(mu[:,chip-1],expected,atol=2.e-12)
    np.testing.assert_allclose(rel[:,chip-1],np.log(rest.mean(1))-z,atol=2.e-12)
"""],cwd=g.HERE,check=True)

    def test_wider_proposals(self):
        import adaptive58 as ad
        self.assertTrue(ad.widen(250,0,0))
        self.assertTrue(ad.widen(250,130,2))
        self.assertFalse(ad.widen(250,130,24))
        self.assertFalse(ad.widen(250,220,1))
        p = a.plan((100,3200,8),"adapt_flat")
        self.assertEqual(p,a.plan((100,3200,8),"flat"))
        self.assertEqual(a.plan((100,3200,8),"adapt_wide"),a.plan((100,3200,8),"new"))
        self.assertEqual(a.plan((100,3200,4),"adapt_split"),a.plan((100,3200,4),"split"))
        c = a.s.code(p.payload,p.r,p.length)
        rng = np.random.default_rng(58231)
        data = rng.integers(2,size=(80,c.k),dtype=np.uint8)
        raw = rng.normal(size=(c.n,16))
        batches = iter((data[:64],data[16:]))
        def paths(_,code,width):
            self.assertEqual(width,64)
            return next(batches),np.arange(width)
        selected,_ = ad.shortlist(ad.Views(None,None,raw),c,paths,32)
        power = np.sum(((1.-2.*c.encode(data))@raw)**2,axis=1)
        np.testing.assert_array_equal(selected,data[np.argsort(-power)[:32]])

    def test_trajectory_selection(self):
        subprocess.run([sys.executable,"-c","""
from collections import Counter
from unittest.mock import patch
import pair58 as p
base = Counter(range(10))
meta = dict(raw=150.,calls=5,tests=4,wides=1,attempts=1,skips=1,passes=2)
with patch.object(p,"decode") as rerun:
    p.resume(None,base,dict(meta,raw=8.))
    p.resume(None,Counter(range(149)),meta)
    rerun.assert_not_called()
    rerun.return_value = Counter(range(40)),meta
    choice,record = p.resume(None,base,meta)
    assert choice==base and record["restarted"] and not record["replaced"] and record["calls"]==10
    rerun.return_value = Counter(range(149)),meta
    choice,record = p.resume(None,base,meta)
    assert len(choice)==149 and record["replaced"] and record["wides"]==2
"""],cwd=g.HERE,check=True)

    def test_reweighting(self):
        subprocess.run([sys.executable,"-c","""
import numpy as np
import reweight58 as rw
m = rw.stable.geometry(3,"shelf")
sites = m.positions.copy()
amps = m.amplitudes.copy()
rw.reweight(m,1.)
np.testing.assert_allclose(amps,m.amplitudes,atol=1.e-12)
rw.reweight(m,0.)
np.testing.assert_array_equal(sites,m.positions)
np.testing.assert_allclose((m.amplitudes**2).sum(1),1.)
np.testing.assert_allclose(m.count[m.positions[:,0]]*m.amplitudes[:,0],1.)
np.testing.assert_allclose(m.meter[m.positions[:,0]]*m.amplitudes[:,0],1.-1./256)
"""],cwd=g.HERE,check=True)


if __name__=="__main__":
    unittest.main()
