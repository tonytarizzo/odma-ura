"""Synthetic matched geometry panels for factor contrasts, threshold censoring and timing provenance."""
from importlib import import_module
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

mod = import_module('jobs.045_polar_power.analysis')


def matrix():
    seeds,grid = list(range(4)),[170,270,370]
    rows = {}
    for seed in seeds:
        for j,db in enumerate(grid):
            for power,method in mod.CELLS:
                losses = ([30,15,5],[25,11,2])[power=='three']
                miss = losses[j]+seed if method!='soft' else 140
                sent = [85,83,82]
                missed = [min(miss,85),max(0,miss-85),0]
                m = dict(list_misses=miss,count_misses=miss,false_copies=0,foreign_ids=0,output_copies=250-miss,
                         list_size=250-miss,sent_by_class=sent,missed_by_class=missed)
                rows[seed,db,power,method] = dict(metrics=m,seconds=float(1+seed)+(2 if power=='three' else 0),
                        calls=5,calls_by_width={'128':3,'512':2},host='laptop-or-compute',platform='pbs' if seed else 'smoke')
    return seeds,grid,rows


def prior(root):
    t = dict(status='interpolated',snr_db=3.,censor_bounds_db=[3.,3.])
    (root/'tin_confirm').mkdir()
    (root/'analysis.json').write_text(json.dumps(dict(release='test',decision=dict(native_calibrated=False,competitive_energy=False),
                                                    list_crossings=dict(thresholds={'complex_native':t}))))
    (root/'tin_confirm/analysis.json').write_text(json.dumps(dict(receiver_release='test', shortlist_calibrated=False,
                                                                 list_crossings=dict(thresholds={'shortlist_native':t}))))


class PowerAnalysisTest(unittest.TestCase):
    def test_paired_grid_and_anchor(self):
        seeds,grid,rows = matrix()
        with TemporaryDirectory() as tmp, patch.object(mod,'PRIOR',Path(tmp)), patch.object(mod,'DRAWS',250):
            prior(Path(tmp))
            out = Path(tmp)/'power'
            report = mod.analyze(grid,rows,seeds,out)
            self.assertEqual(report,json.loads((out/'analysis.json').read_text()))
            md = (out/'analysis.md').read_text()
            self.assertIn('## Original Job 044',md)
            self.assertIn('Özates-style, shortlist TIN',md)
            self.assertIn('Li-style soft output (scalar)',md)
            pdf = out/'matched_power_pupe.pdf'
            self.assertTrue(pdf.read_bytes().startswith(b'%PDF-'))
            if shutil.which('pdftoppm'):
                subprocess.run(['pdftoppm','-singlefile','-r','90','-png',str(pdf),str(out/'smoke')],check=True)
                from matplotlib.image import imread
                raster = imread(out/'smoke.png')
                self.assertGreater(raster.shape[0],350)
                self.assertGreater(raster.shape[1],750)
                self.assertGreater(float(raster.max()-raster.min()),.9)
        self.assertEqual(report['platforms'],{'smoke':24,'pbs':72})
        curves = report['list_energy']
        self.assertEqual(curves['thresholds']['equal']['soft']['interpolated_95_db'],[3.7,None])
        self.assertEqual(len(curves['contrasts']),16)
        select = lambda a,b:next(m for m in curves['contrasts'] if m['first']==a and m['second']==b)
        self.assertEqual(select(['equal','shortlist_native'],['equal','transfer38'])['paired_95_db'],[0.,0.])
        self.assertGreater(select(['equal','complex_native'],['three','complex_native'])['paired_95_db'][0],0.)
        both_open = select(['equal','soft'],['three','soft'])
        self.assertIsNone(both_open['db_saved_by_second'])
        self.assertEqual(both_open['grid_aware_paired_95_db'],[None,None])
        native = report['energies']['270']['equal']['complex_native']
        self.assertEqual(native['totals']['list_misses'],66)
        self.assertEqual(native['missed_by_class'],[66,0,0])
        self.assertEqual(native['pbs_frames'],3)
        self.assertEqual(native['charged_pbs_mean_seconds'],3.)
        self.assertEqual(native['decoder_calls'],{'128':12,'512':8})
        cost = next(x for x in report['anchor_270_pbs_time_ratios'] if x['first']==['equal','soft'] and x['second']==['three','soft'])
        self.assertEqual(cost['pbs_pairs'],3)
        self.assertAlmostEqual(cost['second_over_first_mean'],5/3)

    def test_figure_uses_only_measured_points_and_one_published_anchor(self):
        from matplotlib.figure import Figure
        grid = [170,270,370]
        cell = dict(list_pupe=0.,list_pupe_95=[0.,.02])
        stats = {str(k):{p:{a:cell for a in mod.METHODS} for p in mod.POWERS} for k in grid}
        def inspect(fig,*args,**kwargs):
            for axis,p in zip(fig.axes,mod.POWERS,strict=True):
                lines = {line.get_label():line for line in axis.lines}
                for arm in mod.METHODS:
                    line = lines[mod.METHOD_LABEL[arm]]
                    self.assertEqual(line.get_linestyle(),'None')
                    np.testing.assert_allclose(line.get_xdata(),np.array(grid)/100)
                    np.testing.assert_array_equal(line.get_ydata(),np.zeros(3))
                self.assertIn('5% target',lines)
                name = 'Özates et al., published Fig. 3'
                self.assertEqual(name in lines,p=='three')
                if p=='three':
                    np.testing.assert_allclose(lines[name].get_xdata(),[2.7])
                    np.testing.assert_allclose(lines[name].get_ydata(),[5.])
        with patch.object(Figure,'savefig',inspect):
            mod.performance_pdf(dict(grid_cdb=grid,energies=stats,frames_per_energy=4))

    def test_mixed_censored_bootstrap(self):
        grid = [170,270,370]
        losses = np.full((2,3,8),20)
        losses[0,:,0] = [0,0,0]
        losses[1,:,0] = [50,0,50]
        weights = np.array([[2,0],[1,1],[0,2]])
        results = mod.energy(losses,grid,weights)
        t = results['thresholds']['equal']['complex_native']
        self.assertEqual(t['status'],'ambiguous')
        self.assertEqual(t['bootstrap_status'],{'left_censored':1,'ambiguous':2})
        self.assertEqual(t['grid_aware_95_db'],[None,None])

    def test_integrity_and_pbs_only(self):
        seeds,grid,rows = matrix()
        r = rows[1,270,'three','soft']
        r['metrics']['sent_by_class'] = [86,82,82]
        with self.assertRaisesRegex(ValueError,'class multiplicities'):
            mod.arrays(grid,rows,seeds)
        r['metrics']['sent_by_class'] = [85,83,82]
        for item in rows.values():
            item['platform'] = 'smoke'
        data,work,_ = mod.arrays(grid,rows,seeds)
        w = np.full((5,4),1)
        c = mod.cell_summary(data,work,1,0,w)
        self.assertIsNone(c['charged_pbs_mean_seconds'])
        self.assertTrue(all(x['second_over_first_mean'] is None for x in mod.anchor_costs(data,1,w)))
        del rows[0,170,'equal','soft']
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            mod.arrays(grid,rows,seeds)


if __name__=='__main__':
    unittest.main()
