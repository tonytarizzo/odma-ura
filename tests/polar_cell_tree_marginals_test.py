"""Normalized forest laws, signed numerical bounds, and whole-observation pair coverage."""

import itertools
import math
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel, PolarScenario
from diagnose_cell_beam import Cell, State, gaussian_score
from diagnose_cell_pair_marginals import PairMarginals, forest_degrees
from diagnose_cell_tree_marginals import maximum_tree, projected_characteristic, select_tree


class TreeMarginalTests(unittest.TestCase):
    def setUp(self):
        self.model=PolarModel(PolarCode(2,4,0),np.array([[0,1,2,3],[1,2,3,4]]),
            np.array([[1.,2.,3.,4.],[4.,3.,2.,1.]])/math.sqrt(30),5)
        self.root=Cell((0,1),tuple(self.model.keys),np.ones(4),3)
        self.scenario=PolarScenario(self.model,np.arange(5)/7,2,.17)

    def state(self,cells,counts,scenario=None):
        s=scenario or self.scenario;mean=np.zeros(s.model.n);variance=np.full(s.model.n,s.noise_var)
        for key,count in counts.items():
            mu,cov=cells[key].moments(s.model,full=True);mean+=count*mu;variance+=count*np.diag(cov)
        return State(counts,mean,variance,-.7,gaussian_score(s.y,mean,variance,-.7))

    def exact(self,cells,state,pairs,scenario=None):
        s=scenario or self.scenario;slots=[]
        for key,count in state.counts.items():
            signals=[s.model.waveform(w) for w in range(len(s.model.positions)*(1<<s.model.b)) if cells[key].contains(s.model,w)]
            slots.extend([signals]*count)
        sums=np.array([np.sum(row,axis=0) for row in itertools.product(*slots)])
        logs=-.5*np.log(2*np.pi*s.noise_var)-(s.y-sums)**2/(2*s.noise_var)
        singles=logsumexp(logs,axis=0)-math.log(len(sums))
        edges=[float(logsumexp(logs[:,i]+logs[:,j])-math.log(len(sums))) for i,j in pairs]
        return state.log_prior+sum(edges)+float((1-forest_degrees(s.model.n,pairs))@singles)

    def test_discrete_tree_is_normalized_and_preserves_all_edge_marginals(self):
        p=np.arange(1,37,dtype=float).reshape(3,2,3,2)**1.3;p/=p.sum()
        edges=[(0,1),(1,2),(1,3)];degree=forest_degrees(4,edges)
        singles=[p.sum(axis=tuple(j for j in range(4) if j!=i)) for i in range(4)]
        pairs={edge:p.sum(axis=tuple(j for j in range(4) if j not in edge)) for edge in edges}
        q=np.zeros_like(p)
        for index in np.ndindex(p.shape):
            q[index]=np.prod([pairs[i,j][index[i],index[j]] for i,j in edges])
            q[index]*=np.prod([singles[i][index[i]]**(1-degree[i]) for i in range(4)])
        self.assertAlmostEqual(q.sum(),1.,places=14)
        for edge in edges:np.testing.assert_allclose(q.sum(axis=tuple(j for j in range(4) if j not in edge)),pairs[edge],atol=1e-14)
        self.assertGreater(float(np.max(abs(q-p))),1e-5)

    def test_maximum_tree_matches_exhaustive_small_graph_and_deterministic_ties(self):
        edges=[(float(value),i,j) for (i,j),value in zip(itertools.combinations(range(4),2),(2,7,1,3,6,4))]
        selected,values=maximum_tree(4,list(reversed(edges)));scores=[]
        for subset in itertools.combinations(edges,3):
            try:forest_degrees(4,[(i,j) for _,i,j in subset])
            except ValueError:continue
            scores.append(sum(value for value,_,_ in subset))
        self.assertEqual(sum(values),max(scores));self.assertEqual(len(selected),3)
        ties=[(1.,i,j) for i,j in itertools.combinations(range(4),2)]
        self.assertEqual(maximum_tree(4,ties)[0],[(0,1),(0,2),(0,3)])

    def test_observation_selected_tree_need_not_be_a_normalized_sampling_density(self):
        p=np.array([1.,2.,4.,3.,7.,5.,9.,6.]).reshape(2,2,2);p/=p.sum()
        singles=[p.sum(axis=tuple(j for j in range(3) if j!=i)) for i in range(3)];laws=[]
        for edges in ([(0,1),(1,2)],[(0,2),(1,2)]):
            degree=forest_degrees(3,edges);pairs={edge:p.sum(axis=tuple(j for j in range(3) if j not in edge)) for edge in edges}
            q=np.zeros_like(p)
            for index in np.ndindex(p.shape):
                q[index]=np.prod([pairs[i,j][index[i],index[j]] for i,j in edges])
                q[index]*=np.prod([singles[i][index[i]]**(1-degree[i]) for i in range(3)])
            self.assertAlmostEqual(q.sum(),1.,places=14);laws.append(q)
        self.assertGreater(float(np.maximum(*laws).sum()),1.+1e-3)

    def test_physical_forest_scores_match_enumeration_with_repeats(self):
        left,right=self.root.split()[0];cells={0:self.root,1:left,2:right}
        states=[self.state(cells,counts) for counts in ({0:2},{1:1,2:1})]
        for pairs in ([(0,1),(1,2),(1,3),(3,4)],[(0,1),(1,2)]):
            engine=PairMarginals(self.scenario,cells,states,pairs,forest=True);rows,_=engine.evaluate_all(states)
            for state,row in zip(states,rows):
                exact=self.exact(cells,state,pairs)
                self.assertAlmostEqual(row['score'],exact,places=10)
                self.assertLessEqual(row['score_lower'],exact+1e-12);self.assertGreaterEqual(row['score_upper'],exact-1e-12)

    def test_signed_interval_bounds_cover_coarse_pair_and_scalar_evaluations(self):
        cells={0:self.root};state=self.state(cells,{0:2});pairs=[(0,i) for i in range(1,5)]
        for margin in (1.,2.):
            engine=PairMarginals(self.scenario,cells,[state],pairs,forest=True,margin=margin,tail_tolerance=.02)
            rows,_=engine.evaluate_all([state]);exact=self.exact(cells,state,pairs)
            self.assertLessEqual(rows[0]['score_lower'],exact);self.assertGreaterEqual(rows[0]['score_upper'],exact)
        self.assertEqual(engine.scalar_exponents.tolist(),[-3,0,0,0,0])

    def test_deterministic_endpoint_and_tiny_divisors_keep_explicit_bounds(self):
        cell=self.root.split()[0][0]
        while not cell.leaf:cell=cell.split(next(key for key in cell.keys if key))[0][0]
        cells={0:cell};pairs=[(0,i) for i in range(1,5)]
        for shift in (0.,8.):
            s=PolarScenario(self.model,2*self.model.waveform(cell.word(self.model))+shift,2,.1)
            state=self.state(cells,{0:2},s);engine=PairMarginals(s,cells,[state],pairs,forest=True)
            rows,_=engine.evaluate_all([state]);row=rows[0];exact=self.exact(cells,state,pairs,s)
            self.assertLessEqual(row['score_lower'],exact+1e-10);self.assertGreaterEqual(row['score_upper'],exact-1e-10)
            if shift:self.assertGreater(row['scalar_unresolved_remaining'],0)
            else:self.assertAlmostEqual(row['score'],exact,places=8)

    def test_normalization_does_not_restore_source_split_consistency(self):
        left,right=self.root.split()[0];cells={0:self.root,1:left,2:right}
        states=[self.state(cells,{0:2})]+[self.state(cells,{k:v for k,v in ((1,t),(2,2-t)) if v}) for t in range(3)]
        pairs=[(0,1),(1,2),(1,3),(3,4)];rows,_=PairMarginals(self.scenario,cells,states,pairs,forest=True).evaluate_all(states)
        gap=logsumexp(np.log([.25,.5,.25])+[r['score'] for r in rows[1:]])-rows[0]['score']
        self.assertGreater(abs(gap),1e-4)

    def test_receiver_tree_connects_all_coordinates_and_rejects_cycles(self):
        cells={0:self.root};state=self.state(cells,{0:2});pairs,meta=select_tree(self.scenario,cells,[state])
        self.assertEqual(len(pairs),4);self.assertTrue(np.all(forest_degrees(5,pairs)>0))
        self.assertEqual(sum(meta['degree']),8)
        with self.assertRaises(ValueError):PairMarginals(self.scenario,cells,[state],[(0,1),(1,2),(0,2)],forest=True)
        with self.assertRaises(ValueError):maximum_tree(4,[(1.,0,1),(1.,2,3)])

    def test_fixed_orthogonal_rotation_exposes_the_pair_invisible_polar_parity(self):
        model=PolarModel(PolarCode(4,4,0),np.arange(4)[None],np.full((1,4),.5),4)
        root=Cell((0,),tuple(model.keys),np.ones(4),15);parity=0
        for key in model.keys:parity^=key
        cells=root.split(parity)[0]
        rotation=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2
        np.testing.assert_array_equal(rotation@rotation.T,np.eye(4))
        y=np.full(4,.5);noise=.01;rotated=[];original=[];physical=[]
        for cell in cells:
            signals=np.array([model.waveform(w) for w in range(16) if cell.contains(model,w)])
            frequencies=np.array([-.7,0.,1.3])
            for weights in rotation:
                expected=np.exp(1j*(signals@weights)[:,None]*frequencies).mean(0)
                actual=projected_characteristic(model,cell,list(range(4)),weights,frequencies)
                np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=0)
            residuals=y-signals;changed=residuals@rotation.T
            np.testing.assert_allclose(np.sum(residuals**2,axis=1),np.sum(changed**2,axis=1),atol=1e-14)
            original.append(float((logsumexp(-residuals**2/(2*noise),axis=0)-math.log(8)).sum()))
            rotated.append(float((logsumexp(-changed**2/(2*noise),axis=0)-math.log(8)).sum()))
            physical.append(float(logsumexp(-np.sum(residuals**2,axis=1)/(2*noise))-math.log(8)))
        self.assertAlmostEqual(original[0],original[1],places=12)
        self.assertAlmostEqual(rotated[0]-rotated[1],50.+math.log(27/256),places=10)
        self.assertGreater(rotated[0]-rotated[1],47.)
        self.assertAlmostEqual(physical[0]-physical[1],50.-math.log(4),places=12)

    def test_projected_characteristic_matches_every_small_affine_cell(self):
        queue=[self.root];frequencies=np.array([-3.,-.4,0.,1.3,4.]);coordinates=[0,1,2,4];weights=np.array([.5,-.5,.5,.5])
        while queue:
            cell=queue.pop();signals=np.array([self.model.waveform(w) for w in range(8) if cell.contains(self.model,w)])
            expected=np.exp(1j*(signals[:,coordinates]@weights)[:,None]*frequencies).mean(0)
            work=Counter();actual=projected_characteristic(self.model,cell,coordinates,weights,frequencies,work)
            np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=0)
            self.assertLessEqual(work['local_sign_assignments'],16*len(cell.patterns))
            if not cell.leaf:queue.extend(cell.split(next((key for key in cell.keys if key),None))[0])

    def test_large_payload_projection_only_enumerates_four_character_bits(self):
        model=PolarModel(PolarCode(87,512,16),np.arange(512)[None],np.full((1,512),1/math.sqrt(512)),512)
        cell=Cell((0,),tuple(model.keys),np.ones(512),(1<<87)-1);work=Counter()
        values=projected_characteristic(model,cell,[0,3,67,511],[.5,-.5,.5,.5],[0.,1.,2.],work)
        self.assertEqual(values[0],1.);self.assertLessEqual(work['local_sign_assignments'],16)
        self.assertEqual(work['frequency_atom_entries'],3*work['local_sign_assignments'])
        with self.assertRaises(ValueError):projected_characteristic(model,cell,[0,0],[1.,1.],[0.])


if __name__=='__main__':unittest.main()
