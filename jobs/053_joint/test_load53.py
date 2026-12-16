"""Checks for the load curve. The shell smoke command also runs native receivers."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import load53 as study
from curve_stats import truth
from summary53 import endpoint, summarize


def smoke():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        study.install(root)
        k,s = 50,5599001
        plan = {f:[60,200] for f in study.families(k)}
        study.worker(root,k,[s],plan)
        with patch.object(study,"evaluate",side_effect=AssertionError("Unnecessary rerun")):
            study.worker(root,k,[s],plan)
        rows = [r for f,grid in plan.items() for r in study.block(root,"confirm",k,f,s,grid)]
        arms = {a:nodes for f,nodes in plan.items() for a in study.arms(f)}
        summarize(root/"analysis",{k:([s],arms,rows)},study.version(),study.LABELS,study.PAPER)
        if not (root/"analysis/required_ebn0_vs_load.pdf").is_file():
            raise ValueError("Missing load plot")
        # K250 must have the same physical transmitter as the saved Job 048 reconstruction.
        oz = study.bank(250,study.OZ,s)[0]
        orig = study.bank(250,study.DEC,s)[0]
        np.testing.assert_array_equal(oz.positions,orig.positions)
        np.testing.assert_array_equal(oz.amplitudes,orig.amplitudes)
    print("Smoke passed",study.version())


class LoadStudy(unittest.TestCase):
    def test_coverage(self):
        all_ids = set()
        for k in study.LOADS:
            ids = study.seeds(k)
            self.assertEqual(ids,[i for load,part in study.tasks() if load==k for i in part])
            self.assertEqual(len(ids),64 if k<=25 else 32)
            self.assertFalse(all_ids.intersection(ids))
            all_ids.update(ids)
            self.assertFalse(all_ids.intersection(study.pilots(k)))
            all_ids.update(study.pilots(k))
            for f in study.families(k):
                self.assertEqual((k,f) in study.SCOUTS,study.archive(k,f) is None)
            self.assertEqual(study.OZ in study.families(k),k in study.PAPER)
        self.assertEqual(len(study.SCOUTS),22)
        self.assertEqual(len(study.tasks()),80)

    def test_bounds(self):
        for q,expected in [([-np.inf,-np.inf,1.],("at_most",1.)),([2.,np.inf,np.inf],("above",2.)),
                           ([1.1,1.12,1.2],("bracketed",1.12))]:
            self.assertEqual(endpoint(q),expected)

    def test_scout(self):
        def fake(root,stage,k,f,s,grid,run):
            words = truth(s,k)[0]
            results = []
            for d in grid:
                for a,limit in ((study.BASE,140),(study.TARGET,90)):
                    out = dict.fromkeys(words if d>=limit else words[:1],1)
                    results.append(dict(seed=s,k=k,db=d,arm=a,setup=1.,seconds=1.,estimate=k,calls={},
                                        action=sorted(out.items()),final=study.radio.score(words,out)))
            return results
        with patch.object(study,"block",side_effect=fake):
            grid = study.scout_grid(None,10,study.BASE)
            self.assertLess(grid[0],90)
            self.assertGreater(grid[-1],140)
            self.assertTrue(4<=len(grid)<=6)

    def test_matching(self):
        s,k,d = 5599001,10,125
        words = truth(s,k)[0]
        out = dict.fromkeys(words,1)
        row = dict(seed=s,k=k,bank_seed=s,db=d,arm=study.BASE,initial=10.,seconds=1.,setup=1.,estimate=10,calls={},
                   action=sorted(out.items()),final=study.radio.score(words,out),release="test")
        with patch.object(study.radio,"transmit",side_effect=AssertionError("Unnecessary transmission")):
            new = study.joint(row,None)
        self.assertFalse(new["trigger"])
        self.assertEqual(new["action"],row["action"])
        for invalid in [dict(new,bank_seed=0),dict(new,release="wrong"),dict(new,action=[]),row]:
            with self.assertRaises(ValueError):
                study.check([row,invalid],k,study.BASE,s,[d],"test")


if __name__=="__main__":
    unittest.main()
