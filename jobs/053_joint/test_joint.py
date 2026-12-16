"""Small exhaustive and independent checks of the two directions of soft inference."""
from collections import Counter
from itertools import product
import os
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.special import logsumexp

from joint53 import Tree, Sites, component, count_feedback, physical_score, radio, subtract
from diagnostic import additions


class Inference(unittest.TestCase):
    @unittest.skipUnless(os.getenv("ODMA_FULL")=="1","set ODMA_FULL=1 for the archived full receiver check")
    def test_full(self):
        from panels53 import Frame, audited, joint53, scl, stable
        scl.install()
        records = {r["seed"]:r for r in audited("random","belief")}
        extra = next(r for r in audited("fixed","target") if r["seed"]==5360041)
        cheap = next(r for r in audited("check","tiered") if r["seed"]==5380011)
        for r,mode in ((records[5360001],"belief"),(records[5360072],"tiered"),(extra,"target"),(cheap,"tiered")):
            seed = r["seed"]
            model = stable.geometry(r["bank_seed"],"shelf")
            obs,_ = radio.transmit(model,0,seed,r["k"],r["db"]/100)
            out,meta = joint53.run(Frame(model,obs.y),method=mode)
            self.assertEqual("joint" in meta,"extension" in r)
            self.assertEqual(out,Counter(dict(r.get("extension",r)["action"])))
            self.assertEqual(dict(meta["entry"]),dict(r["entry"]))
            if "joint" in meta:
                self.assertEqual(meta["joint"]["steps"],r["extension"]["steps"])
                self.assertEqual(dict(meta["joint"]["partial"]),dict(r["extension"]["partial"]))
            del model,obs
        model = stable.geometry(5360001,"shelf")
        idle,_ = radio.transmit(model,0,5360001,0,2.25)
        out,meta = joint53.run(Frame(model,idle.y))
        self.assertFalse(out)
        self.assertNotIn("joint",meta)

    def test_triggers(self):
        from joint53 import short
        for n in range(321):
            for k in (0,40,113.5,320):
                self.assertEqual(short(k,n,"tiered"),short(k,n,"target"))
                self.assertEqual(short(k,n,"target-release"),short(k,n,"target"))
                if short(k,n,"belief"):
                    self.assertTrue(short(k,n,"target"))
        self.assertFalse(short(100,75,"belief"))
        self.assertFalse(short(100,95,"target"))

    def test_complete_pair(self):
        rng = np.random.default_rng(531764)
        pos = np.stack([rng.choice(300,256,replace=False) for _ in range(6)])
        x = rng.choice([-.06,.06],size=pos.shape)
        model = SimpleNamespace(positions=pos,symbols=lambda w:(w,x[w]),B=100,n=300)
        f = SimpleNamespace(model=model,y=rng.normal(size=300))
        old = Counter([0,0,1])
        copies = Counter([2,3,4,5])
        g,i,j,both,*_ = additions(f,old,copies)
        def score(out):
            r = subtract(f,out)
            return physical_score.score(r@r,300,out)
        expected = [score(old+Counter([a+2,b+2]))-score(old) for a,b in zip(i,j)]
        np.testing.assert_allclose(both,expected,rtol=1.e-13)
        np.testing.assert_allclose(g,[score(old+Counter([w]))-score(old) for w in copies],rtol=1.e-13)
        old = Counter([0,1])
        model.symbols = lambda w:(w%4,x[w])
        g,i,j,both,*_ = additions(f,old,copies,old)
        moves = [(w,None) for w in copies]+[(4,0),(5,1)]
        def apply_moves(*indices):
            out = old.copy()
            for k in indices:
                w,drop = moves[k]
                if drop is not None:
                    del out[drop]
                out[w] += 1
            return score(out)-score(old)
        np.testing.assert_allclose(g,[apply_moves(k) for k in range(len(moves))],atol=1.e-11)
        np.testing.assert_allclose(both,[apply_moves(a,b) for a,b in zip(i,j)],atol=1.e-11)

    def test_measurements(self):
        p = np.array([0.,.02,.45,.8,1.,.6,.7])
        for y,v in [(3.4,.95),(-1.1,.001)]:
            result = count_feedback(p,y,v)
            for i in range(len(p)):
                q = np.delete(p,i)
                binary = np.array(list(product([0,1],repeat=len(q))))
                w = np.prod(np.where(binary,q,1.-q),1)
                channel = -.5*(y-binary.sum(1)[:,None]-np.arange(2))**2/v
                off,on = logsumexp(channel,axis=0,b=w[:,None])
                self.assertAlmostEqual(result[i],on-off,places=9)

    def test_channel(self):
        rng = np.random.default_rng(5360001)
        for n in range(1,8):
            amplitude = np.array([.05,.055,.06,.075])[np.arange(n)%4]
            prob = rng.dirichlet(np.ones(3),size=n)
            prob[0] = [0.,0.,1.]
            y = np.array([.11,-.033,2.4])
            v = np.array([.002,.003,.0005])
            at = np.broadcast_to(np.arange(3),(n,3))
            z = Sites(at,amplitude[:,None],y,v)(np.broadcast_to(prob[:,None,:],(n,3,3)))
            # Explicitly remove each incident edge, including at atoms of mass zero.
            for i in range(n):
                rest = np.delete(np.arange(n),i)
                states = np.array(list(product(range(3),repeat=n-1)),int)
                weight = prob[rest,states].prod(1)
                u = (states-1)@amplitude[rest]
                for j in range(3):
                    error = y-(j-1)*amplitude[i]-u[:,None]
                    expected = logsumexp(-.5*error**2/v,axis=0,b=weight[:,None])
                    np.testing.assert_allclose(z[i,:,j],expected,rtol=1.e-12,atol=1.e-12)

    def test_payload(self):
        rng = np.random.default_rng(5359551)
        code = radio.PolarCode(85,256,16,128)
        law = Tree(code)
        x = 1.-2.*code.encode(rng.integers(2,size=(3,85),dtype=np.uint8))[:,1:]
        field = .46*x[1]+rng.normal(0,.65,255)
        incoming = np.column_stack((-field,np.zeros_like(field),field))
        terms = np.logaddexp(-field,field)-np.log(2.)
        prior = -terms.sum()-5.
        p,gap = component(law,np.r_[0.,2*field],x,85,terms,prior)
        self.assertTrue(np.isfinite(gap).all())
        for i in (0,1,31,126,127,128,254):
            cavity = incoming.copy()
            cavity[i] = 0.
            h = cavity[:,2]
            # Recompute the unconstrained payload partition with this one observation erased.
            mean,_,z = law.message(np.r_[0.,2*h],evidence=True)
            diffuse = np.exp(prior+(np.logaddexp(-h,h)-np.log(2.)).sum()+z)*(1.-len(x)*2.**-85)
            w = np.exp(prior+x@h-85*np.log(2.))
            s = diffuse*mean[i+1]+w@x[:,i]
            a = diffuse+w.sum()
            expected = np.array([.5*(a-s),1.,.5*(a+s)])/(1.+a)
            np.testing.assert_allclose(p[i],expected,rtol=1.e-10,atol=1.e-12)


if __name__=="__main__":
    unittest.main()
