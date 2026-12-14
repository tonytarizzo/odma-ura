"""Parity-block discovery, orthogonal projection, and bounded scalar scoring under a common work grid."""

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
from diagnose_cell_marginals import ScalarMarginals
from diagnose_cell_projected_marginals import (HADAMARD, ProjectedMarginals, block_law, common_distance,
    four_circuits, rotate, rotation_arms, select_blocks, validate_transform)


class ProjectedMarginalTests(unittest.TestCase):
    def setUp(self):
        self.model=PolarModel(PolarCode(3,4,0),np.array([[0,1,2,3],[1,2,3,4]]),np.full((2,4),.5),5)
        self.root=Cell((0,1),tuple(self.model.keys),np.ones(4),7)
        self.scenario=PolarScenario(self.model,np.arange(5)/7,2,.17)

    def state(self,cells,counts,scenario=None):
        s=scenario or self.scenario;mean=np.zeros(s.model.n);variance=np.full(s.model.n,s.noise_var)
        for key,count in counts.items():
            mu,cov=cells[key].moments(s.model,full=True);mean+=count*mu;variance+=count*np.diag(cov)
        return State(counts,mean,variance,-.3,gaussian_score(s.y,mean,variance,-.3))

    def signals(self,cell,model=None):
        model=model or self.model
        return np.array([model.waveform(w) for w in range(len(model.positions)*(1<<model.b)) if cell.contains(model,w)])

    def test_four_circuits_match_exhaustive_minimal_relations(self):
        keys=(0,1,2,3,4,5,6,7,1);actual,stats=four_circuits(keys)
        expected=[]
        for indices in itertools.combinations(range(len(keys)),4):
            values=[keys[i] for i in indices]
            if len(set(values))==4 and all(values) and values[0]^values[1]^values[2]^values[3]==0:expected.append(indices)
        self.assertEqual(actual,expected);self.assertEqual(stats['output_pair_entries'],36)
        with self.assertRaises(RuntimeError):four_circuits(keys,cap=0)

    def test_block_laws_match_all_small_affine_cells_and_projected_moments(self):
        queue=[self.root];block=(0,1,2,4)
        while queue:
            cell=queue.pop();values,weights=block_law(self.model,cell,block)
            signals=self.signals(cell)[:,list(block)]
            frequencies=np.array([-.7,0.,1.3])
            for direction in HADAMARD:
                expected=np.exp(1j*(signals@direction)[:,None]*frequencies).mean(0)
                actual=weights@np.exp(1j*(values@direction)[:,None]*frequencies)
                np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=0)
            np.testing.assert_allclose(weights@values,signals.mean(0),atol=1e-14)
            np.testing.assert_allclose((values*weights[:,None]).T@values,signals.T@signals/len(signals),atol=1e-14)
            if not cell.leaf:queue.extend(cell.split(next((key for key in cell.keys if key),None))[0])

    def test_projected_repeated_user_densities_match_exact_enumeration(self):
        left,right=self.root.split()[0];cells={0:self.root,1:left,2:right};blocks=[(0,1,2,4)];rotations=[HADAMARD]
        states=[self.state(cells,c) for c in ({0:2},{1:1,2:1})]
        engine=ProjectedMarginals(self.scenario,cells,states,blocks,rotations)
        for state in states:
            slots=[]
            for key,count in state.counts.items():slots.extend([self.signals(cells[key])]*count)
            sums=np.array([np.sum(row,axis=0) for row in itertools.product(*slots)])
            changed=rotate(self.scenario.y-sums,blocks,rotations)
            logs=-.5*math.log(2*math.pi*self.scenario.noise_var)-changed**2/(2*self.scenario.noise_var)
            expected=np.exp(logsumexp(logs,axis=0)-math.log(len(sums)));row=engine.evaluate(state)
            np.testing.assert_allclose(row['density'],expected,atol=1e-12,rtol=0)
            self.assertTrue(np.all(np.array(row['density_lower'])<=expected));self.assertTrue(np.all(np.array(row['density_upper'])>=expected))

    def test_common_distance_bounds_every_rotation_and_identity_replays(self):
        cells={0:self.root};state=self.state(cells,{0:2});blocks=[(0,1,2,4)]
        distance=common_distance(self.scenario,cells,[state],list(blocks[0]));orders=[]
        for name,actual,rotations in rotation_arms(blocks):
            engine=ProjectedMarginals(self.scenario,cells,[state],actual,rotations,minimum_distance=distance)
            radius=2*engine.radius[0];self.assertLessEqual(float(np.max(abs(engine.y)+radius)),distance+1e-12)
            orders.append(engine.order);row=engine.evaluate(state)
            if name=='identity':
                reference=ScalarMarginals(self.scenario,cells,[state],minimum_distance=distance).evaluate(state)
                self.assertAlmostEqual(row['score'],reference['score'],places=10)
        self.assertEqual(len(set(orders)),1)

    def test_projection_preserves_physical_norm_and_deterministic_endpoint(self):
        cell=self.root.split()[0][0]
        while not cell.leaf:cell=cell.split(next(key for key in cell.keys if key))[0][0]
        cells={0:cell};state=self.state(cells,{0:2});blocks=[(0,1,2,4)]
        for _,actual,rotations in rotation_arms(blocks):
            residual=self.scenario.y-2*self.model.waveform(cell.word(self.model))
            self.assertAlmostEqual(float(residual@residual),float(np.sum(rotate(residual,actual,rotations)**2)),places=13)
            engine=ProjectedMarginals(self.scenario,cells,[state],actual,rotations);row=engine.evaluate(state)
            exact=state.score-self.model.n/2*math.log(2*math.pi)
            self.assertAlmostEqual(row['score'],exact,places=8)

    def test_receiver_selection_finds_the_affine_parity_toy(self):
        model=PolarModel(PolarCode(4,4,0),np.arange(4)[None],np.full((1,4),.5),4)
        root=Cell((0,),tuple(model.keys),np.ones(4),15);parity=0
        for key in model.keys:parity^=key
        cells=dict(enumerate(root.split(parity)[0]));s=PolarScenario(model,np.full(4,.5),1,.01)
        states=[self.state(cells,{j:1},s) for j in cells];blocks,_=select_blocks(s,cells,states,count=1)
        self.assertEqual(blocks,[(0,1,2,3)])
        engine=ProjectedMarginals(s,cells,states,blocks,[HADAMARD]);rows=[engine.evaluate(state) for state in states]
        # The adverse cell has tiny densities; assess the valid interval rather than claiming relative Fourier accuracy.
        contrast=47.75065942152477
        self.assertLessEqual(rows[0]['score_lower']-rows[1]['score_upper'],contrast)
        self.assertGreaterEqual(rows[0]['score_upper']-rows[1]['score_lower'],contrast)
        self.assertGreater(rows[0]['score_lower']-rows[1]['score_upper'],40.)

    def test_normalization_does_not_restore_source_split_consistency(self):
        parent=self.root.split()[0][0];left,right=parent.split(next(key for key in parent.keys if key))[0]
        cells={0:parent,1:left,2:right}
        states=[self.state(cells,{0:2})]+[self.state(cells,{k:v for k,v in ((1,t),(2,2-t)) if v}) for t in range(3)]
        engine=ProjectedMarginals(self.scenario,cells,states,[(0,1,2,3)],[HADAMARD]);rows=[engine.evaluate(s) for s in states]
        self.assertGreater(abs(logsumexp(np.log([.25,.5,.25])+[r['score'] for r in rows[1:]])-rows[0]['score']),1e-4)

    def test_rotation_can_hide_an_odma_pattern_difference(self):
        left,right=self.root.split()[0];cells={0:left,1:right};states=[self.state(cells,{i:1}) for i in cells]
        identity=ScalarMarginals(self.scenario,cells,states);rotated=ProjectedMarginals(self.scenario,cells,states,[(0,1,2,4)],[HADAMARD])
        native=[identity.evaluate(state) for state in states];changed=[rotated.evaluate(state) for state in states]
        self.assertGreater(float(np.max(abs(np.array(native[0]['density'])-native[1]['density']))),.01)
        np.testing.assert_allclose(changed[0]['density'],changed[1]['density'],atol=1e-13,rtol=0)

    def test_invalid_transform_and_missing_circuits_are_explicit(self):
        with self.assertRaises(ValueError):validate_transform(8,[(0,1,2,3),(3,4,5,6)],[HADAMARD,HADAMARD])
        with self.assertRaises(ValueError):validate_transform(4,[(0,1,2,3)],[2*HADAMARD])
        cells={0:self.root};state=self.state(cells,{0:2})
        with self.assertRaises(ValueError):select_blocks(self.scenario,cells,[state],2)


if __name__=='__main__':unittest.main()
