"""Independent signal, coding, scoring and reconstruction tests for the 054 comparisons."""
from collections import Counter
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import compare
import fading as f
import paper
import pbs
import summary


class Transition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        pbs.build(cls.tmp.name)
        cls.b = paper.geometry(5449000,m=8,fraction=.25)

    @classmethod
    def tearDownClass(cls):
        del cls.b
        cls.tmp.cleanup()

    def test_kernel(self):
        # Exercise the full 1024-leaf workspace, sign convention and CRC against a separate Python traversal.
        rng = np.random.default_rng(5449009)
        for length in (256,512,1024):
            c = paper.code(length)
            self.assertEqual(len(np.unique(c.information)),101)
            for sigma in (.7,1.6,2.6):
                msg = rng.integers(2,size=85,dtype=np.uint8)
                y = 1.-2.*c.encode(msg)+sigma*rng.normal(size=length)
                llr = 2*y/sigma**2
                u,metrics = c.decode_list(llr)
                value = int.from_bytes(np.packbits(u[0]),"big")>>3 if len(u) else None
                self.assertEqual(paper.decode(llr,128),value)
                if sigma<1:
                    self.assertEqual(value,int.from_bytes(np.packbits(msg),"big")>>3)
                if len(u):
                    cost = np.logaddexp(0.,(2.*c.encode(u)-1)*llr).sum(axis=1)
                    np.testing.assert_allclose(metrics,cost,atol=1.e-9,rtol=0.)
        with self.assertRaises(ValueError):
            paper.decode(np.ones(2048),32)

    def test_entire_unfiltered_list(self):
        # A CRC-only test can pass vacuously if neither traversal finds a valid word.
        c = paper.code(1024)
        raw = paper.PolarCode(101,512,0,128)
        raw.n,raw.frozen,raw.information = c.n,c.frozen,c.information
        llr = np.random.default_rng(5449010).normal(size=1024)
        expected,cost = raw.decode_list(llr)
        u,metric = np.empty((128,1024),np.uint8),np.empty(128)
        size = f.fast_scl.wide(llr,c.frozen.view(np.uint8),1024,128,1,u,metric)
        self.assertEqual(size,128)
        np.testing.assert_equal(u[:,c.information],expected)
        np.testing.assert_allclose(metric,cost,rtol=0.,atol=1.e-9)

    def test_dictionary(self):
        rng = np.random.default_rng([54471,5449000])
        rows = rng.choice(f.P,800,replace=False)
        for p in (0,1,411,19540,32767):
            a = paper.pilot_matrix(self.b,[p])[:,0]
            active = np.flatnonzero(a)
            self.assertEqual(len(active),800)
            expected = np.exp(-2j*np.pi*((rows*p)%f.P)/f.P)*np.sqrt(.25/800)
            np.testing.assert_allclose(a[active],expected,atol=1.e-15)
            self.assertAlmostEqual(np.vdot(a,a).real,.25)

    def test_independent_frame(self):
        b = self.b
        seed,k,m,db = 5449001,9,8,-4.
        frame,labels,n0 = paper.transmit(b,seed,k,db,m)
        self.assertEqual(set(vars(frame)),{"bank","y"})
        self.assertEqual(labels,f.words(seed,k))
        self.assertAlmostEqual(10*np.log10(1/(100*n0)),db)
        h = f.complex_view(f.channels(seed,k,m,"rayleigh"))
        signal = np.zeros((b.n,m),complex)
        for label,g in zip(labels,h):
            p = label>>85
            x = np.zeros(b.n,complex)
            x[:b.span] = b.pilots[p].conj()/2.
            data = np.array([int(bit) for bit in f"{label:0100b}"[15:]],np.uint8)
            bits = paper.code(1024).encode(data)
            x[b.span+b.data[p]] = ((1-2.*bits[::2])+1j*(1.-2.*bits[1::2]))*np.sqrt(.75/1024)
            self.assertAlmostEqual(np.vdot(x,x).real,1.)
            signal += np.outer(x,g)
        z = np.random.default_rng([46102,seed]).standard_normal((2*m,b.n)).T*np.sqrt(n0/2)
        np.testing.assert_allclose(f.complex_view(frame.y)-signal,z[:,::2]+1j*z[:,1::2],atol=1.e-13)
        other = f.geometry(5449000,n=3200,quiet=109,spread="rotate",tagged=True,r=18,profile="half")
        obs,truth,channels,v = f.transmit(other,seed,k,db,m)
        self.assertAlmostEqual(2*v,n0)
        self.assertEqual(truth,labels)
        np.testing.assert_equal(f.complex_view(channels),h)
        residual = f.complex_view(obs.y)-f.waveform(other,truth).T@h
        np.testing.assert_allclose(residual,z[:,::2]+1j*z[:,1::2],atol=1.e-13)

    def test_formats(self):
        b = self.b
        for length,qpsk in compare.FORMATS.values():
            size = length//(1+qpsk)
            data = np.arange(size).reshape(1,-1)
            test = replace(b,length=length,qpsk=qpsk,data=data)
            word = (1<<84)+105
            x = paper.data_matrix(test,[word])
            self.assertEqual(x.nnz,size)
            self.assertAlmostEqual(np.vdot(x.data,x.data).real,.75)
            llr = x.data.view(float) if qpsk else x.data
            self.assertEqual(paper.decode(200*llr,32),word)

    def test_coherent_packing(self):
        # Same binary code, same noise per real coordinate. Any difference in a multiuser run has other causes.
        rng = np.random.default_rng(54554)
        w = (1<<84)+157
        v = .01
        for n in (256,512,1024):
            z = np.sqrt(v/2)*rng.normal(size=n)
            soft = []
            for qpsk in (False,True):
                count = n//(1+qpsk)
                b = replace(self.b,length=n,qpsk=qpsk,data=np.arange(count)[None,:])
                x = paper.data_matrix(b,[w]).data
                y = x+(z.view(complex) if qpsk else z)
                score = paper.soft_factor(b,v,"single")*y.view(float)
                gain = np.sqrt((1.-b.fraction)/n)
                exact = ((y.view(float)+gain)**2-(y.view(float)-gain)**2)/v
                np.testing.assert_allclose(score,exact,atol=1.e-12)
                soft.append(score)
            np.testing.assert_allclose(*soft,atol=1.e-12)

    def test_blind_occupied_length(self):
        b = f.geometry(5449000,n=3200,quiet=109,spread="rotate",tagged=True,r=18,profile="half",length=512)
        obs,labels,_,_ = f.transmit(b,5449002,6,2.,8)
        a = f.waveform(b,labels)
        np.testing.assert_equal(a.getnnz(axis=1),512)
        energy = np.array(a.multiply(a.conj()).sum(axis=1)).ravel().real
        np.testing.assert_allclose(energy,[b.energy[w>>85] for w in labels])
        self.assertTrue(f.tag_code(18,512)[1][-1].all())
        self.assertEqual(f.run(obs,passes=20)[0],Counter(labels))
        with self.assertRaises(ValueError):
            f.geometry(1,tagged=True,spread="rotate",length=1024)

    def test_detector_and_cancellation(self):
        b = self.b
        frame,labels,n0 = paper.transmit(b,5449002,8,12.,8)
        y = f.complex_view(frame.y)
        p,h = paper.detect(b,y[:b.span],8,n0,1)
        self.assertEqual(len(set(p)),12)
        a = paper.pilot_matrix(b,p)
        # Augmented least squares, independent of the normal-equations implementation.
        x = np.vstack((a,np.sqrt(n0)*np.eye(len(p))))
        z = np.vstack((y[:b.span],np.zeros((len(p),8))))
        np.testing.assert_allclose(h,np.linalg.lstsq(x,z,rcond=None)[0],atol=1.e-11,rtol=0.)
        original = frame.y.copy()
        for refit in (False,True):
            result,meta = paper.run(frame,k=8,n0=n0,refit=refit)
            self.assertEqual(result,Counter(labels))
            self.assertEqual(sum(n for _,n in meta["rounds"]),8)
            np.testing.assert_equal(original,frame.y)

    def test_spatial_controls(self):
        h,g,p = (f.complex_view(f.channels(357,8,16,law)) for law in ("rayleigh","fixed_norm","array_phase"))
        np.testing.assert_allclose(np.sum(np.abs(g)**2,axis=1),16.)
        np.testing.assert_allclose(g/h,np.tile((g/h)[:,:1],(1,16)))
        np.testing.assert_allclose(p,h/abs(h))
        np.testing.assert_allclose(abs(p),1.)

    def test_zero_reservation(self):
        b = f.geometry(5449000,n=3200,quiet=0,spread="rotate",tagged=True,r=18)
        obs,labels,_,_ = f.transmit(b,5449002,6,2.,8)
        got,meta = f.run(obs,passes=20)
        self.assertEqual(got,Counter(labels))
        x,y = f.waveform(b,list(got)).T.toarray(),f.complex_view(obs.y)
        r = y-x@np.linalg.lstsq(x,y,rcond=None)[0]
        self.assertAlmostEqual(np.vdot(r,r).real/(16*(3200-6)),meta["vhat"])
        with self.assertRaises(ValueError):
            f.run(f.Frame(b,obs.y[:,:2]))

    def test_replay_validation(self):
        seed,bank,k,db = 5449002,5449000,8,12.
        row = paper.measure(self.b,seed,bank,k,8,db)
        row.update(arm="paper",setup=.1)
        points = [(3200,k,8,db,"rayleigh",("paper",))]
        compare.check([row],seed,bank,points)
        for change in (dict(seed=seed+1),dict(bank=seed),dict(miss=1),dict(action=[]),dict(detected=[0]*12),
                       dict(calls=8,rounds=[(8,8)]),dict(fraction=.2),dict(width=32),dict(sent=8.5)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                compare.check([dict(row,**change)],seed,bank,points)
        with self.assertRaises(ValueError):
            compare.check([],seed,bank,points)

    def test_energy_sweeps(self):
        for k in compare.GRIDS:
            a,b = compare.plan(f"grid{k}"),compare.plan(f"equal{k}")
            self.assertEqual(a[:2],b[:2])
            self.assertEqual([row[:-1] for row in a[2]],[row[:-1] for row in b[2]])
        tasks = pbs.schedule()
        self.assertEqual(len(tasks),len(set(s for s,_,_ in tasks)))
        self.assertEqual(tasks,pbs.schedule(5470001))
        for seed,public,points in tasks:
            self.assertEqual(seed,public)
            self.assertGreater(seed,5470000)
            self.assertEqual(len({p[1] for p in points}),1)
            self.assertTrue(all(n==3200 and m==8 and law=="rayleigh" for n,k,m,d,law,arms in points))
            for arm in ("half","equal","paper"):
                grid = [d for n,k,m,d,law,arms in points if arm in arms]
                self.assertEqual(grid,sorted(set(grid)))
                self.assertIn(compare.MARKERS[points[0][1]],grid)

    def test_last_crossing(self):
        y = np.array([[.15,.08,.12,.08],[.22,.19,.15,.14],[.07,.04,.03,.01]])
        lo,mid,hi = summary.crossing([-4.,-3.,-2.,-1.],y[:,:,None],(.1,))
        np.testing.assert_equal(lo,[-2.,-1.,-np.inf])
        np.testing.assert_equal(hi,[-1.,np.inf,-4.])
        np.testing.assert_allclose(mid,[-1.5,np.nan,np.nan])

    def test_weighted_and_membership_scores(self):
        # Same numerical suffix on a different prefix must count as one miss and one false.
        sent = (7<<85)+222
        fake = (8<<85)+222
        a,b = Counter([sent,sent]),Counter([sent,fake])
        self.assertEqual((a-b).total(),1)
        row = dict(k=2,length=2,miss=(a-b).total(),false=(b-a).total(),membership=sum(w not in b for w in a.elements()),
                   setup=.1,seconds=.1,sent=2,calls=2,lost_pilots=0)
        node = summary.node(row)
        self.assertEqual((node["miss"],node["membership"],node["combined"]),(.5,0.,.5))
        row.update(length=0,miss=2,false=0,membership=2)
        self.assertEqual(summary.node(row)["combined"],1.)


if __name__=="__main__":
    unittest.main()
