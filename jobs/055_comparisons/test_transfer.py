"""The schedule, physical transfer and error readout. No cluster or prior outputs required."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import cluster55 as cluster
import report55 as report
import study55 as st
from common import Frame, score
import payload55


class Transfer(unittest.TestCase):
    def test_plan(self):
        ps = list(st.panels())
        tasks = list(cluster.schedule(ps))
        self.assertEqual(len(tasks),len({(p.name,i) for p,i in tasks}))
        self.assertEqual([p.k for p in ps if p.key==st.ANCHOR],[10,50,100,150,200,250,300,320])
        self.assertEqual(st.design(st.ANCHOR,"fixed"),st.final54.design("anchor","final"))
        self.assertEqual(st.design(st.SINGLE,"rule"),st.bench54.stage("fine")[3]["rule"])
        for key in st.RULE:
            fixed = st.design(key,"fixed")
            self.assertEqual((fixed.j,fixed.r,fixed.length,fixed.quiet,fixed.spread),(15,18,256,109,.75))
            for arm in ("rule","fixed"):
                self.assertAlmostEqual(st.s.energy(st.design(key,arm)).mean(),1.)
        for p in ps:
            if p.real:
                continue
            self.assertIn("pilot",p.grid)
            self.assertEqual("li" in p.grid,p.old!="li16")
            self.assertEqual("fixed" in p.grid,p.key!=st.ANCHOR)

    def test_crossing(self):
        grid = np.array([0.,1.,2.,3.])
        for v,status in [([0,0,0,0],"below grid"),([.8,.5,.3,.2],"unreached"),([.8,.05,.3,.2],"reversal")]:
            self.assertEqual(report.crossing(grid,np.array(v),.1)[:2],(status,None))
        _,db,left,right = report.crossing(grid,np.array([.09,.08,.11,.07]),.10)
        self.assertAlmostEqual(db,2.25)
        self.assertEqual((left,right),(2,3))

    def test_incomplete_li_point(self):
        import recover55
        p = next(p for p in st.panels() if p.name=="m50k200")
        rows = [dict(arm="li",db=db,combined=.4 if db<=-12 else .01)
                for db in p.grid["li"] for _ in range({-14:6,-12:11}.get(db,12))]
        bounds = recover55.crossing_limits(p,rows)
        for target in report.TARGETS:
            lo,hi = bounds["targets"][target]["interpolation"]
            self.assertLess(lo,hi)
            for missing in (0.,.6,2.):
                rates = np.array([.2,(11*.4+missing)/12]+[.01]*5)
                crossing = report.crossing(np.array(p.grid["li"]),rates,target)[1]
                self.assertLessEqual(lo-1e-10,crossing)
                self.assertLessEqual(crossing,hi+1e-10)
        with self.assertRaises(ValueError):
            recover55.crossing_limits(p,rows[:-1])

    def test_real_evidence(self):
        # Scalar likelihood uses variance N0/2. All nonzero real pilot filters give the same magnitude ordering.
        y = np.array([[.2],[-.6],[1.]])
        h = np.ones((1,1))
        sites = np.array([[0,2]])
        state = st.li.field(y,h,sites,np.zeros((1,2)),.7)
        llr,cl = st.li.messages(state,sites,h,np.array([[0,1]]),"real")
        def lp(x):
            return -(y[sites,0]-x)**2/1.4
        np.testing.assert_allclose(llr,lp(1)-lp(-1))
        np.testing.assert_allclose(cl,(np.logaddexp(lp(1),lp(-1))-np.log(2)-lp(0)).sum(1))
        rng = np.random.default_rng(45)
        b = st.li.Bank(np.ones((4,3)),None,rng.uniform(size=(32,30)),5)
        obs = Frame(b,rng.normal(size=(33,1)),.9,real=True)
        got = st.li.coarse(obs,np.ones((3,1)),"magnitude")
        expected = np.argsort(-(b.mask@abs(obs.y[3:,0])))[:10]
        np.testing.assert_array_equal(got,np.tile(expected,(3,1)))

    def test_payload(self):
        np.testing.assert_array_equal(payload55.code(100).information,st.paper.INFO)
        with TemporaryDirectory() as tmp:
            st.final54.pbs.build(tmp)
            rng = np.random.default_rng(99)
            for bits in (64,100,128):
                c = payload55.code(bits)
                word = rng.integers(2,size=bits-15,dtype=np.uint8)
                soft = 14*(1.-2.*c.encode(word))
                recovered = payload55.decode(soft,c)
                self.assertEqual(recovered,payload55.pack(word))
                if bits==100:
                    self.assertEqual(recovered,st.paper.decode(soft,128))

    def test_reject_bad_record(self):
        p = next(st.panels())
        r = dict(action=[],arm="pilot",seconds=1,**score(range(p.k),[]))
        cluster.validate(r,p,0)
        with self.assertRaises(ValueError):
            cluster.validate(dict(r,miss=0),p,0)
        with self.assertRaises(ValueError):
            list(cluster.schedule([replace(p,grid={"li":[1,1]})]))
        with self.assertRaises(ValueError):
            report.summarize(p,[[r]])

    def test_graphs(self):
        # Exercise every facet with synthetic measurements. These temporary plots are never experimental output.
        import graphs55
        nodes,thresholds = [],[]
        for p in st.panels():
            arms = set(p.grid)
            if p.old=="li16":
                arms.update(["rule","li"])
            if p.name=="unit300":
                arms.update(["gmac","yan"])
            rows = [dict(arm=a,db=db,seconds=1.,first=1,detected=1,kept=1,selected=1,eligible=1,
                         **score(range(p.k),range(p.k if db>0 and a!="li" else 0)))
                    for a in arms for db in [-1.,3.]]
            ns,ts = report.summarize(p,[rows]*p.frames)
            nodes.extend(ns)
            thresholds.extend(ts)
        with TemporaryDirectory() as tmp:
            graphs55.figures(Path(tmp),nodes,thresholds)
            self.assertTrue((Path(tmp)/"savings.png").is_file())
            self.assertEqual(len(list(Path(tmp).glob("*.png"))),11)


if __name__=="__main__":
    unittest.main()
