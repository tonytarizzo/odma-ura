"""Pair-character laws, centered cumulants, bounded Fourier integration and grouped-score limits."""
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
from diagnose_cell_pair_marginals import PairMarginals, cell_fourth, pair_characteristic, select_pairs


class PairMarginalTests(unittest.TestCase):
    def setUp(self):
        self.model=PolarModel(PolarCode(2,4,0),np.array([[0,1,2,3],[1,2,3,4]]),
            np.array([[1.,2.,3.,4.],[4.,3.,2.,1.]])/math.sqrt(30),5)
        self.root=Cell((0,1),tuple(self.model.keys),np.ones(4),3)
        self.scenario=PolarScenario(self.model,np.arange(5)/7,2,.17)

    def signals(self,cell,model=None):
        model=model or self.model
        return np.array([model.waveform(word) for word in range(len(model.positions)*(1<<model.b)) if cell.contains(model,word)])

    def state(self,cells,counts,scenario=None):
        s=scenario or self.scenario;mean=np.zeros(s.model.n);variance=np.full(s.model.n,s.noise_var)
        for key,count in counts.items():
            mu,cov=cells[key].moments(s.model,full=True);mean+=count*mu;variance+=count*np.diag(cov)
        return State(counts,mean,variance,0.,gaussian_score(s.y,mean,variance,0.))

    def exact_pairs(self,cells,counts,pairs,scenario=None):
        s=scenario or self.scenario;slots=[]
        for key,count in counts.items():slots.extend([self.signals(cells[key],s.model)]*count)
        sums=np.array([np.sum(row,axis=0) for row in itertools.product(*slots)])
        return np.array([np.exp(logsumexp(-np.sum((s.y[list(pair)]-sums[:,list(pair)])**2,axis=1)/(2*s.noise_var))
                                    -math.log(len(sums))-math.log(2*math.pi*s.noise_var)) for pair in pairs])

    def test_characteristics_and_centered_cumulants_match_every_small_cell(self):
        left=np.array([-1.7,0.,.9]);right=np.array([-.8,.2,2.3]);queue=[self.root]
        while queue:
            cell=queue.pop();signals=self.signals(cell);centered=signals-signals.mean(0)
            covariance=centered.T@centered/len(signals);variance=np.diag(covariance)
            fourth=(centered**2).T@(centered**2)/len(signals)-np.outer(variance,variance)-2*covariance**2
            actual_cov,actual_fourth=cell_fourth(self.model,cell)
            np.testing.assert_allclose(actual_cov,covariance,atol=1e-14,rtol=0)
            np.testing.assert_allclose(actual_fourth,fourth,atol=1e-14,rtol=0)
            for i,j in ((0,1),(0,4),(1,3)):
                expected=np.exp(1j*(signals[:,i,None,None]*left[None,:,None]+signals[:,j,None,None]*right[None,None,:])).mean(0)
                np.testing.assert_allclose(pair_characteristic(self.model,cell,(i,j),left,right),expected,atol=1e-14,rtol=0)
            if not cell.leaf:queue.extend(cell.split(next((key for key in cell.keys if key),None))[0])

    def test_cumulants_add_for_independent_nonzero_mean_cells(self):
        cell=self.root.split()[0][0];left,right=cell.split(next(key for key in cell.keys if key))[0]
        a,b=self.signals(left),self.signals(right)
        summed=(a[:,None,:]+b[None,:,:]).reshape(-1,self.model.n);z=summed-summed.mean(0)
        covariance=z.T@z/len(z);variance=np.diag(covariance)
        fourth=(z*z).T@(z*z)/len(z)-np.outer(variance,variance)-2*covariance**2
        np.testing.assert_allclose(fourth,cell_fourth(self.model,left)[1]+cell_fourth(self.model,right)[1],atol=1e-14,rtol=0)

    def test_pair_densities_with_repeated_and_different_cells(self):
        left,right=self.root.split()[0];cells={0:self.root,1:left,2:right};pairs=[(0,1),(2,4)]
        states=[self.state(cells,counts) for counts in ({0:2},{1:2},{1:1,2:1})]
        engine=PairMarginals(self.scenario,cells,states,pairs);rows,_=engine.evaluate_all(states)
        for state,row in zip(states,rows):
            expected=self.exact_pairs(cells,state.counts,pairs)
            np.testing.assert_allclose([r['density'] for r in row['pairs']],expected,atol=1e-12,rtol=0)
            self.assertTrue(all(r['lower']<=value<=r['upper'] for r,value in zip(row['pairs'],expected)))

    def test_two_dimensional_alias_and_tail_bounds_cover_coarse_grids(self):
        cells={0:self.root};state=self.state(cells,{0:2});pairs=[(0,1),(2,4)]
        expected=self.exact_pairs(cells,state.counts,pairs)
        for margin in (1.,2.,9.):
            engine=PairMarginals(self.scenario,cells,[state],pairs,margin=margin,tail_tolerance=.02,roundoff_scaled=1e-13)
            rows,_=engine.evaluate_all([state])
            self.assertTrue(all(r['lower']-1e-14<=value<=r['upper']+1e-14 for r,value in zip(rows[0]['pairs'],expected)))

    def test_pair_source_mixture_identity_does_not_make_block_product_exact(self):
        left,right=self.root.split()[0];cells={0:self.root,1:left,2:right}
        states=[self.state(cells,{0:2})]+[self.state(cells,{k:v for k,v in ((1,t),(2,2-t)) if v}) for t in range(3)]
        engine=PairMarginals(self.scenario,cells,states,[(0,1),(2,4)]);rows,_=engine.evaluate_all(states)
        weights=np.array([.25,.5,.25])
        np.testing.assert_allclose(weights@np.array([[p['density'] for p in r['pairs']] for r in rows[1:]]),
                                   [p['density'] for p in rows[0]['pairs']],atol=1e-13,rtol=0)
        self.assertGreater(abs(logsumexp(np.log(weights)+[r['score'] for r in rows[1:]])-rows[0]['score']),1e-4)

    def test_deterministic_endpoint_and_unresolved_tiny_density(self):
        cell=self.root.split()[0][0]
        while not cell.leaf:cell=cell.split(next(key for key in cell.keys if key))[0][0]
        cells={0:cell}
        for shift in (0.,8.):
            s=PolarScenario(self.model,2*self.model.waveform(cell.word(self.model))+shift,2,.1)
            state=self.state(cells,{0:2},s);engine=PairMarginals(s,cells,[state],[(0,1),(2,4)])
            rows,_=engine.evaluate_all([state]);row=rows[0]
            exact=state.score-self.model.n/2*math.log(2*math.pi)
            self.assertLessEqual(row['score_lower'],exact+1e-10);self.assertGreaterEqual(row['score_upper'],exact-1e-10)
            if not shift:self.assertAlmostEqual(row['score'],exact,places=8)
            else:self.assertTrue(any(p['lower']==0 for p in row['pairs']))

    def test_receiver_selection_and_pairs_detect_equal_covariance_coactivity(self):
        model=PolarModel(PolarCode(2,2,0),np.array([[0,1],[2,3],[0,2],[1,3]]),np.ones((4,2))/math.sqrt(2),4)
        cells={j:Cell(patterns,tuple(model.keys),np.ones(2),3) for j,patterns in enumerate(((0,1),(2,3)))}
        s=PolarScenario(model,np.array([1.,1.,0.,0.])/math.sqrt(2),1,.025)
        states=[self.state(cells,{j:1},s) for j in cells];pairs,selection=select_pairs(s,cells,states,2)
        self.assertEqual(pairs,[(0,1),(2,3)])
        engine=PairMarginals(s,cells,states,pairs);rows,scalar=engine.evaluate_all(states)
        self.assertAlmostEqual(scalar[0]['score'],scalar[1]['score'],places=12)
        expected=[float(np.log(self.exact_pairs(cells,state.counts,pairs,s)).sum()) for state in states]
        np.testing.assert_allclose([row['score'] for row in rows],expected,atol=1e-7,rtol=0)
        self.assertGreater(rows[0]['score']-rows[1]['score'],17.)
        self.assertEqual(selection['work']['candidate_pairs'],6)

    def test_large_payload_primitive_and_invalid_pairs(self):
        model=PolarModel(PolarCode(87,512,16),np.arange(512)[None],np.full((1,512),1/math.sqrt(512)),512)
        cell=Cell((0,),tuple(model.keys),np.ones(512),(1<<87)-1)
        value=pair_characteristic(model,cell,(0,1),[0.,1.],[-1.,0.,1.])
        self.assertEqual(value.shape,(2,3));self.assertEqual(value[0,1],1.)
        cells={0:self.root};state=self.state(cells,{0:2})
        with self.assertRaises(ValueError):PairMarginals(self.scenario,cells,[state],[(0,1),(1,2)])
        with self.assertRaises(ValueError):select_pairs(self.scenario,cells,[state],3)

    def test_all_pair_marginals_can_miss_a_polar_affine_constraint(self):
        model=PolarModel(PolarCode(4,4,0),np.arange(4)[None],np.full((1,4),.5),4)
        root=Cell((0,),tuple(model.keys),np.ones(4),15);parity=0
        for key in model.keys:parity^=key
        left,right=root.split(parity)[0];frequencies=np.array([-3.,-.1,0.,.7,2.])
        for pair in itertools.combinations(range(4),2):
            np.testing.assert_allclose(pair_characteristic(model,left,pair,frequencies,frequencies),
                pair_characteristic(model,right,pair,frequencies,frequencies),atol=1e-14,rtol=0)
        y=np.full(4,.5);noise=.01;logs=[]
        for cell in (left,right):
            signals=self.signals(cell,model)
            logs.append(float(logsumexp(-np.sum((y-signals)**2,axis=1)/(2*noise))-math.log(len(signals))))
        self.assertAlmostEqual(logs[0]-logs[1],50.-math.log(4),places=12)


if __name__=='__main__':unittest.main()
