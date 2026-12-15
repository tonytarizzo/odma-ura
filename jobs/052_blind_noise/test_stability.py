"""Independent enumeration for the CRC search, physical comparisons and receiver interface."""
from collections import Counter
from dataclasses import fields
from itertools import product
from math import factorial
from types import SimpleNamespace
import unittest

import numpy as np

import basis
import physical_score as physical
import stable
from blind import Frame, radio


class TestStability(unittest.TestCase):
    def test_energy_per_seed(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        from experiment import read
        from curve_stats import truth

        jobs = {1: (320, {"blind": [350]}, 8), 2: (320, {"blind": [375]}, 9)}
        def trial(s, db):
            return dict(k=320, seed=s, bank_seed=7+s, arm="blind", db=db, estimate=319, seconds=1., setup=1.,
                        calls={}, action=[], final=radio.score(truth(s,320)[0],{}))

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"trials.jsonl"
            rows = [trial(1,350), trial(2,375)]
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            self.assertEqual(read(path,jobs), rows)
            for wrong in (rows[:1], rows+rows[:1], [trial(1,375),trial(2,350)], [rows[0],dict(rows[1],bank_seed=8)]):
                path.write_text("".join(json.dumps(r)+"\n" for r in wrong))
                with self.assertRaises(ValueError):
                    read(path,jobs)

    def test_extreme_rival(self):
        scores = np.array([[0.,-1.,-3.],[-1.,0.,-2.],[-50.,-10.,-30.]])
        weights = np.array([1.e-316,1.,0.])
        with np.errstate(over="raise",invalid="raise"):
            y = stable.signed_mixture(scores,axis=1,b=weights)
        np.testing.assert_allclose(y,[-1.,0.,-10.],atol=1.e-14)

    def test_basis(self):
        rng = np.random.default_rng(530501)
        for b in (1,3,6,9):
            g = rng.integers(2,size=(b,256),dtype=np.uint8)
            g[:, :b] = np.eye(b)
            g[:, -4:] = g[:, :1]
            packed = np.packbits(g,axis=1,bitorder="little").view("<u8").astype(np.uint64,copy=False)
            payloads = np.array(list(product([0,1],repeat=b)),np.uint8)
            code = payloads@g%2
            for t in range(5):
                llr = rng.normal(size=256)
                llr[-4:] *= 50
                if not t:
                    llr[:] = 0.
                distance = abs(llr)@(code!=(llr<0.)).T
                # A new column is independent iff it doubles the number of distinct projections.
                pivots = []
                for i in np.argsort(-abs(llr),kind="stable"):
                    if len(np.unique(code[:,pivots+[i]],axis=0))>2**len(pivots):
                        pivots.append(i)
                        if len(pivots)==b:
                            break
                wrong = (code[:,pivots]!=(llr[pivots]<0)).sum(1)
                for order in (0,1,2,3,10000):
                    data,cost = basis.search(packed,llr,order)
                    self.assertAlmostEqual(cost,min(distance[wrong<=order]),places=9)
                    self.assertAlmostEqual(cost,abs(llr)[((data@g%2)!=(llr<0.))].sum(),places=9)
        with self.assertRaises(ValueError):
            basis.search(np.zeros((4,4),np.uint64),np.zeros(256),2)

    def test_code(self):
        rng = np.random.default_rng(530502)
        for b in (85,86):
            code = radio.PolarCode(b,256,16,128)
            g = basis.generator(code)
            for _ in range(5):
                payload = rng.integers(2,size=b,dtype=np.uint8)
                llr = (1.-2.*code.encode(payload))*rng.uniform(.2,4.,256)
                llr[0] = 0.
                for depth in (0,3,100000):
                    x,cost = basis.search(g,llr,depth)
                    self.assertEqual(cost,0.)
                    np.testing.assert_array_equal(x,payload)

    def test_physical(self):
        from scipy.integrate import quad
        rng = np.random.default_rng(530503)
        at = np.array([[0,1,2],[1,2,3],[0,3,4],[0,4,5]])
        x = rng.normal(size=at.shape)
        model = SimpleNamespace(B=2,positions=at,symbols=lambda w:(w,x[w]))
        mat = np.zeros((4,6))
        mat[np.arange(4)[:,None],at] = x
        for _ in range(20):
            y = rng.normal(size=6)
            frame = Frame(model,y)
            original = Counter({0:2,1:1,3:2})

            def check(c):
                r = y-np.array([c[i] for i in range(4)])@mat
                density = quad(lambda v: v**(-4)*np.exp(-(r@r)/(2*v)),0,np.inf,epsabs=1.e-16)[0]
                n = c.total()
                mass = factorial(n)/4**n/np.prod([factorial(i) for i in c.values()])
                return np.log(density*mass)

            z = check(original)
            answer,steps = physical.review(frame,original,pool=range(4))
            c = original.copy()
            for w,d,delta in steps:
                before = check(c)
                c[w] += d
                self.assertAlmostEqual(check(c)-before,delta,places=7)
                self.assertGreater(delta,0.)
            self.assertEqual(c,answer)
            self.assertGreaterEqual(check(c),z-1.e-10)
            for w,d in product(range(4),(-1,1)):
                a = c.copy()
                a[w] += d
                if a[w]>=0:
                    self.assertLessEqual(check(a),check(c)+1.e-9)

    def test_boundary(self):
        self.assertEqual([f.name for f in fields(Frame)],["model","y"])
        with self.assertRaises(ValueError):
            stable.run(radio.Observation(None,np.zeros(30000),1.,0))
        with self.assertRaises(ValueError):
            stable.run(Frame(None,np.full(30000,np.nan)))

    def test_diversity(self):
        from unittest.mock import patch
        from precision import risk
        m = stable.geometry(5300905,"shelf")
        obs,labels = radio.transmit(m,0,5300906,250,2.25)
        frame = Frame(m,obs.y)
        truth = Counter(labels)
        info = dict(initial=250.,vhat=obs.noise_var,calls={128:17},basis={"probes":5})
        expected = risk(m,250,2.25)[0]
        with patch.object(stable,"recover",return_value=(truth,dict(calls={128:4},veto=False,updated=0.))) as rerun:
            out,_ = stable.diversify(frame,truth,info.copy())
            self.assertEqual(out,truth)
            rerun.assert_not_called()
            out,meta = stable.diversify(frame,Counter(labels[:100]),info.copy())
            self.assertAlmostEqual(meta["shift"],expected)
            self.assertAlmostEqual(rerun.call_args.args[2],obs.noise_var*(1.+expected))
            self.assertEqual(out,truth)
            self.assertEqual(meta["calls"],{128:21})
            self.assertEqual(meta["basis"],info["basis"])
            self.assertEqual(dict(meta["entry"]),Counter(labels[:100]))

    def test_pair(self):
        rng = np.random.default_rng(5350555)
        # The noiseless pair sum fixes the difference and a projection of the first word.
        for b in (4,7):
            code = rng.integers(0,2,size=(b,256),dtype=np.uint8)
            code[:,0] = 0
            code[0,b:] = code[1,b:]
            code[:,1:b+1] = np.eye(b,dtype=np.uint8)
            g = np.packbits(code,axis=1,bitorder="little").view("<u8").astype(np.uint64,copy=False)
            x = np.array(list(product([0,1],repeat=b)),np.uint8)@code%2
            for d in x:
                count = int(np.sum((x[:,d==0]==0).all(axis=1)))
                self.assertEqual(count,2**(b-physical.projection_rank(g,d==0)))
        self.assertAlmostEqual(physical.pair_bound(),.00025833817323580525)
        code = radio.PolarCode(85,256,16,128)
        g = basis.generator(code)
        for same in (False,True):
            for _ in range(7):
                u,v = rng.integers(0,2,size=(2,85),dtype=np.uint8)
                if same:
                    v = u
                x = .07*(2.-2.*code.encode(u)-2.*code.encode(v))
                words = physical.pair(code,g,x[1:],.07,.0001)
                if physical.projection_rank(g,code.encode(u^v)==0)!=85-int((u^v).any()):
                    self.assertIsNone(words)
                else:
                    self.assertEqual(Counter(map(bytes,words)),Counter(map(bytes,(u,v))))
                    self.assertTrue(physical.identifies(code,g,words,x[1:],.07,.001))
                    self.assertFalse(physical.identifies(code,g,words,x[1:],.07,.3))

    def test_projected(self):
        from unittest.mock import patch
        import refine
        m = stable.geometry(5300900,"steps")
        self.assertEqual(len(m.count),8)
        self.assertAlmostEqual(m.pattern_energy.mean(),1.)
        self.assertAlmostEqual(m.amplitudes.max()**2,1.45/256)
        sent,_ = radio.transmit(m,0,5300901,300,3.)
        obs,raw,_,_ = stable.project(Frame(m,sent.y))
        s = radio.PolarScenario(obs.model,obs.y,320,obs.noise_var)
        h = round(raw)+6
        tree = stable.Tree(m.code)
        with patch.object(stable.feedback,"Derivative",lambda maximum:tree):
            a = stable.Projected(s,obs.y,h,True,method="joint")
            b = stable.Quick(s,obs.y,h,True,method="joint")
        self.assertLess(np.max(abs(a.rank-b.rank)),refine.bound(.002)+1.e-9)
        top = np.argsort(-a.rank,kind="stable")[:h+5]
        np.testing.assert_array_equal(np.argsort(-b.rank,kind="stable")[:h+5],top)
        np.testing.assert_allclose(a.rank[top],b.rank[top],rtol=0.,atol=1.e-10)
        np.testing.assert_array_equal(b.var[:len(m.count)],np.full(len(m.count),obs.noise_var))
        for i in top[:5]:
            x,z = a.llr(i,True),b.llr(i,True)
            self.assertEqual(z[0],0.)
            np.testing.assert_allclose(x,z,rtol=0.,atol=1.e-5)

    def test_prefix(self):
        rng = np.random.default_rng(530318)
        base = stable.geometry(530318,"shelf")
        for cut in (10924,21846):
            m = stable.Split(base,cut,530318)
            self.assertEqual(m.mass.sum(),1.)
            np.testing.assert_allclose(m.mass@m.pattern_energy,1.,atol=1.e-13,rtol=0.)
            self.assertAlmostEqual((m.amplitudes[:,0]**2)@m.mass,1./256)
            self.assertTrue(np.all(m.positions[:,1:]>=len(m.meter)))
            self.assertTrue(np.all(np.diff(m.positions[32768:,1:],axis=1)>0))
            np.testing.assert_array_equal(m.positions[:32768],base.positions)
            codes = stable.pick(m)
            for prefix in (0,cut-1,cut,32767):
                for last in (0,1):
                    word = (prefix<<85)|(last<<84)|int.from_bytes(rng.bytes(10),"big")
                    p,x = m.symbols(word)
                    self.assertEqual(p,prefix+32768*(last if prefix<cut else 0))
                    b = codes(p).payload_bits
                    payload = [(word>>i)&1 for i in reversed(range(b))]
                    self.assertEqual(m.word(p,payload),word)
                    self.assertAlmostEqual(m.mass[p],2.**(b-100))
                    self.assertAlmostEqual(x@x,base.pattern_energy[prefix])
                    self.assertAlmostEqual(m.count[m.positions[p,0]]*x[0],1.)
                    if prefix>=cut:
                        np.testing.assert_array_equal(x,base.symbols(word)[1])
            self.assertEqual(len(np.unique(m.short.encode(np.eye(84,dtype=np.uint8)),axis=1).T),256)

    def test_cap(self):
        from scipy.stats import t
        for n in (31,30000):
            for size in (1,32,319):
                for repeat in (False,True):
                    a = (size+1)/((1+repeat)*2**100)
                    x = np.sqrt((n-1)*np.expm1(2*(10.-np.log(a))/n))
                    bound = (size if repeat else 2**100)*t.sf(x,n-1)
                    np.testing.assert_allclose(physical.addition_bound(size,10.,repeat,n),min(1.,bound),rtol=1.e-11)
        self.assertEqual(physical.addition_bound(320),0.)
        self.assertLess(physical.addition_bound(319,duplicate=True),1.e-25)

    def test_pair_certificate(self):
        # Independent brute-force comparison against every zero, singleton and unordered double.
        rng = np.random.default_rng(5350500)
        b = 5
        code = radio.PolarCode(85,256,16,128)
        gen = code.encode(np.eye(85,dtype=np.uint8))[:b]
        g = np.packbits(gen,axis=1,bitorder="little").view("<u8").astype(np.uint64,copy=False)
        words = np.array(list(product((0,1),repeat=b)),dtype=np.uint8)
        small = SimpleNamespace(encode=lambda u:u@gen%2)
        x = 1.-2.*small.encode(words)[:,1:]
        i,j = np.triu_indices(len(x))
        hypotheses = np.vstack((x[i]+x[j],x,np.zeros_like(x[:1])))
        passed = 0
        for _ in range(128):
            p = rng.integers(len(i))
            radius = rng.uniform(.05,2.1)
            y = hypotheses[p]+rng.uniform(-radius,radius,size=255)
            if physical.identifies(small,g,(words[i[p]],words[j[p]]),y,1.,radius):
                passed += 1
                compatible = (abs(hypotheses-y)<=radius).all(axis=1)
                np.testing.assert_array_equal(np.flatnonzero(compatible),[p])
        self.assertGreater(passed,10)


if __name__=="__main__":
    unittest.main()
