"""Physical gain identities, legal basis moves, and oracle correction-path calculations."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from diagnose_cell_affine_basis import query
from diagnose_cell_basis_landscape import Landscape, correction_branch_rank, error_cube


class BasisLandscapeTests(unittest.TestCase):
    def setUp(self):
        self.code=PolarCode(5,16,4);self.factors=np.random.default_rng(6911).normal(size=(16,2))
        self.equations=((19,1),)
        _,_,self.meta=query(self.code,self.factors,self.equations,radius=2)
        self.landscape=Landscape(self.code,self.factors,self.meta)

    def test_coordinates_characters_and_all_moves_equal_physical_encoding(self):
        landscape=self.landscape;masks,matrix=landscape.moves(2)
        for coordinate in range(1<<landscape.rank):
            word=landscape.word(coordinate)
            self.assertEqual(landscape.coordinate(word),coordinate)
            self.assertEqual((word&19).bit_count()%2,1)
            _,values=landscape.physical([coordinate]+[coordinate^mask for mask in masks])
            terms=landscape.terms(coordinate)
            self.assertAlmostEqual(landscape.constant+terms.sum(),values[0],places=12)
            np.testing.assert_allclose(-2.*(terms@matrix),values[1:]-values[0],atol=1e-12,rtol=0)

    def test_ascent_terminates_at_checked_local_maximum_and_returns_evaluated_words(self):
        landscape=self.landscape
        for order in (1,2):
            result=landscape.ascent(landscape.word(self.meta['center']),order,32,128)
            self.assertTrue(result['terminated_local'])
            self.assertLessEqual(result['final_maximum_gain'],1e-9)
            self.assertTrue(all(b['log_weight']>a['log_weight']+1e-9 for a,b in zip(result['path'],result['path'][1:])))
            coordinates={row['coordinate'] for row in result['path']};masks,_=landscape.moves(order)
            all_evaluated=coordinates|{value^mask for value in coordinates for mask in masks}
            self.assertEqual({landscape.coordinate(word) for word in result['words']},all_evaluated)

    def test_error_cube_matches_explicit_correction_paths_and_barriers(self):
        class Toy:
            rank=3
            def __init__(self,values):self.values=np.array(values,dtype=float)
            def coordinate(self,word):return word
            def physical(self,coordinates):return coordinates,self.values[coordinates]
        easy=error_cube(Toy([0,1,1,2,1,2,2,3]),0,7)
        self.assertTrue(all(p['strictly_improving_correction_path'] for p in easy['paths']))
        hard=error_cube(Toy([0,-2,-2,-1,-2,-1,-1,3]),0,7)
        self.assertEqual([p['minimum_drop_below_center'] for p in hard['paths']],[2.,1.])
        self.assertFalse(any(p['strictly_improving_correction_path'] for p in hard['paths']))
        with self.assertRaises(ValueError):error_cube(Toy([0]*8),0,7,max_dimension=2)

    def test_fully_fixed_cell_has_no_moves(self):
        equations=tuple((1<<j,(13>>j)&1) for j in range(5))
        _,_,meta=query(self.code,self.factors,equations,radius=0)
        landscape=Landscape(self.code,self.factors,meta);result=landscape.ascent(13)
        self.assertEqual(result['words'],[13]);self.assertTrue(result['terminated_local'])
        self.assertIsNone(result['final_maximum_gain'])
        self.assertTrue(all(p['strictly_improving_correction_path'] for p in error_cube(landscape,0,13)['paths']))

    def test_beam_scores_legal_neighbors_without_reexpansion(self):
        landscape=self.landscape
        result=landscape.beam([landscape.word(self.meta['center'])],width=8,rounds=8,keep=128)
        expanded=[value for row in result['trace'] for value in row['expanded']]
        self.assertEqual(len(expanded),len(set(expanded)))
        self.assertEqual(result['expansions'],len(expanded))
        self.assertTrue(all(len(row['expanded'])<=8 for row in result['trace']))
        _,scores=landscape.physical([landscape.coordinate(word) for word in result['words']])
        np.testing.assert_allclose(result['log_weights'],scores,atol=1e-12,rtol=0)
        self.assertEqual(len(result['words']),1<<landscape.rank)

    def test_oracle_path_ranks_match_direct_complete_neighbor_scoring(self):
        landscape=self.landscape;center=self.meta['center'];masks,_=landscape.moves(2)
        for target in range(1<<landscape.rank):
            result=correction_branch_rank(landscape,center,landscape.word(target))
            cube=error_cube(landscape,center,landscape.word(target))
            self.assertEqual(result['minimum_maximum_local_rank'] is not None,
                             cube['paths'][1]['strictly_improving_correction_path'])
            for row in result['path']:
                _,scores=landscape.physical([row['parent_coordinate']^mask for mask in masks])
                self.assertEqual(row['rank'],1+np.count_nonzero(scores>row['child_log_weight']+1e-9))
            if result['path']:
                self.assertEqual(result['minimum_maximum_local_rank'],max(row['rank'] for row in result['path']))
            def complete_paths(coordinate):
                if coordinate==target:return [0]
                _,scores=landscape.physical([coordinate]+[coordinate^mask for mask in masks])
                costs=[];remaining=coordinate^target
                for index,mask in enumerate(masks):
                    if mask&remaining!=mask or scores[index+1]<=scores[0]+1e-9:continue
                    rank=1+int(np.count_nonzero(scores[1:]>scores[index+1]+1e-9))
                    costs.extend(max(rank,cost) for cost in complete_paths(coordinate^mask))
                return costs
            costs=complete_paths(center)
            self.assertEqual(result['minimum_maximum_local_rank'],min(costs) if costs else None)


if __name__=='__main__':unittest.main()
