"""Scalar Fourier marginals, numerical envelopes and the remaining coordinate-product approximation."""
import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel, PolarScenario
from diagnose_cell_beam import Cell, State, gaussian_score
from diagnose_cell_marginals import ScalarMarginals, cell_characteristic


class CellMarginalTests(unittest.TestCase):
    def setUp(self):
        self.model=PolarModel(PolarCode(2,4,0),np.array([[0,1,2,3],[1,2,3,4]]),
            np.array([[1.,2.,3.,4.],[4.,3.,2.,1.]])/math.sqrt(30),5)
        self.root=Cell((0,1),tuple(self.model.keys),np.ones(4),3)
        self.scenario=PolarScenario(self.model,np.arange(5)/7,2,.17)

    def state(self,cells,counts,prior=0.,scenario=None):
        s=scenario or self.scenario;mean=np.zeros(s.model.n);variance=np.full(s.model.n,s.noise_var)
        for key,count in counts.items():
            mu,cov=cells[key].moments(s.model,full=True);mean+=count*mu;variance+=count*np.diag(cov)
        return State(counts,mean,variance,prior,gaussian_score(s.y,mean,variance,prior))

    def exact(self,cells,counts,scenario=None):
        s=scenario or self.scenario;slots=[]
        for key,count in counts.items():
            words=[word for word in range(8) if cells[key].contains(self.model,word)]
            slots.extend([words]*count)
        sums=np.array([sum((self.model.waveform(word) for word in row),np.zeros(self.model.n))
                       for row in itertools.product(*slots)])
        logs=-.5*np.log(2*np.pi*s.noise_var)-(s.y-sums)**2/(2*s.noise_var)
        return np.exp(logsumexp(logs,axis=0)-math.log(len(sums)))

    def test_characteristics_match_every_small_cell(self):
        frequencies=np.array([-2.,-.3,0.,.3,2.]);queue=[self.root]
        while queue:
            cell=queue.pop();words=[w for w in range(8) if cell.contains(self.model,w)]
            signals=np.array([self.model.waveform(w) for w in words])
            expected=np.exp(1j*signals[:,:,None]*frequencies).mean(0)
            np.testing.assert_allclose(cell_characteristic(self.model,cell,frequencies),expected,atol=1e-14,rtol=0)
            if not cell.leaf:
                key=next((key for key in cell.keys if key),None);queue.extend(cell.split(key)[0])

    def test_exact_marginals_with_repeats_and_distinct_cells(self):
        left,right=self.root.split()[0];cells={0:self.root,1:left,2:right}
        for counts in ({0:2},{1:2},{1:1,2:1}):
            state=self.state(cells,counts);engine=ScalarMarginals(self.scenario,cells,[state]);row=engine.evaluate(state)
            expected=self.exact(cells,counts)
            np.testing.assert_allclose(row['density'],expected,atol=1e-12,rtol=0)
            self.assertTrue(np.all(np.array(row['density_lower'])<=expected))
            self.assertTrue(np.all(np.array(row['density_upper'])>=expected))

    def test_analytic_series_and_alias_bounds_cover_coarse_evaluations(self):
        cells={0:self.root};state=self.state(cells,{0:2});expected=self.exact(cells,{0:2})
        for margin in (1.,2.,9.):
            engine=ScalarMarginals(self.scenario,cells,[state],margin=margin,tail_tolerance=.02,roundoff_scaled=1e-13)
            row=engine.evaluate(state)
            self.assertTrue(np.all(np.array(row['density_lower'])<=expected+1e-14))
            self.assertTrue(np.all(np.array(row['density_upper'])>=expected-1e-14))

    def test_scalar_source_split_identity_but_product_need_not_preserve_it(self):
        left,right=self.root.split()[0];cells={0:self.root,1:left,2:right}
        parent=self.state(cells,{0:2});children=[self.state(cells,{k:v for k,v in ((1,t),(2,2-t)) if v}) for t in range(3)]
        engine=ScalarMarginals(self.scenario,cells,[parent]+children);p=engine.evaluate(parent);rows=[engine.evaluate(s) for s in children]
        weights=np.array([.25,.5,.25]);mixture=weights@np.array([r['density'] for r in rows])
        np.testing.assert_allclose(mixture,p['density'],atol=1e-13,rtol=0)
        product_mixture=logsumexp(np.log(weights)+[r['score'] for r in rows])
        self.assertGreater(abs(product_mixture-p['score']),1e-4)

    def test_deterministic_endpoint_is_original_physical_likelihood(self):
        cell=self.root.split()[0][0]
        while not cell.leaf:cell=cell.split(next(key for key in cell.keys if key))[0][0]
        cells={0:cell};state=self.state(cells,{0:2},prior=-1.2)
        engine=ScalarMarginals(self.scenario,cells,[state]);row=engine.evaluate(state)
        expected=state.score-self.model.n/2*math.log(2*math.pi)
        self.assertAlmostEqual(row['score'],expected,places=8)
        self.assertLessEqual(row['score_lower'],expected+1e-12);self.assertGreaterEqual(row['score_upper'],expected-1e-12)

    def test_tiny_density_is_flagged_and_jensen_remains_explicit(self):
        cell=self.root.split()[0][0]
        while not cell.leaf:cell=cell.split(next(key for key in cell.keys if key))[0][0]
        cells={0:cell};s=PolarScenario(self.model,2*self.model.waveform(cell.word(self.model))+8,2,.1)
        state=self.state(cells,{0:2},scenario=s);row=ScalarMarginals(s,cells,[state]).evaluate(state)
        self.assertGreater(row['unresolved_relative'],0)
        expected=state.score-self.model.n/2*math.log(2*math.pi)
        self.assertLessEqual(row['score_lower'],expected+1e-10);self.assertGreater(row['score_upper'],expected)

    def test_large_payload_characteristic_uses_no_word_enumeration(self):
        code=PolarCode(87,512,16);model=PolarModel(code,np.arange(512)[None],np.full((1,512),1/math.sqrt(512)),512)
        cell=Cell((0,),tuple(model.keys),np.ones(512),(1<<87)-1)
        values=cell_characteristic(model,cell,np.array([0.,1.,2.]))
        self.assertEqual(values.shape,(512,3));np.testing.assert_array_equal(values[:,0],np.ones(512))
        self.assertLessEqual(float(np.max(np.abs(values))),1.+1e-14)

    def test_invalid_controls_and_noninteger_occupancies_are_rejected(self):
        cells={0:self.root};state=self.state(cells,{0:2})
        with self.assertRaises(ValueError):ScalarMarginals(self.scenario,cells,[state],margin=0)
        engine=ScalarMarginals(self.scenario,cells,[state]);state.counts={0:1.5}
        with self.assertRaises(ValueError):engine.evaluate(state)

    def test_equal_scalar_marginals_and_covariance_can_hide_odma_coactivity(self):
        model=PolarModel(PolarCode(2,2,0),np.array([[0,1],[2,3],[0,2],[1,3]]),np.ones((4,2))/math.sqrt(2),4)
        cells=[Cell(patterns,tuple(model.keys),np.ones(2),3) for patterns in ((0,1),(2,3))]
        frequencies=np.linspace(-3,3,11)
        np.testing.assert_allclose(cell_characteristic(model,cells[0],frequencies),
                                   cell_characteristic(model,cells[1],frequencies),atol=1e-14,rtol=0)
        first,second=[cell.moments(model,full=True) for cell in cells]
        np.testing.assert_array_equal(first[0],second[0]);np.testing.assert_array_equal(first[1],second[1])
        y=np.array([1.,1.,0.,0.])/math.sqrt(2);noise=.025;logs=[];fourth=[]
        for cell in cells:
            signals=np.array([model.waveform(word) for word in range(16) if cell.contains(model,word)])
            logs.append(float(logsumexp(-np.sum((y-signals)**2,axis=1)/(2*noise))-math.log(len(signals))))
            fourth.append(float(np.mean(signals[:,0]**2*signals[:,1]**2)-1/16))
        self.assertGreater(logs[0]-logs[1],18.)
        np.testing.assert_allclose(fourth,[1/16,-1/16],atol=1e-14,rtol=0)


if __name__=='__main__':unittest.main()
