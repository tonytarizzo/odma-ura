"""General joint constraints, early output-support projection and physical-mass checks."""

import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, integer
from diagnose_cell_likelihood import affine_pair_scl, affine_scl
from diagnose_cell_relational import root_cell
from diagnose_cell_joint_constraints import cell_scl, frozen_frontier, joint_affine_scl, joint_rules, project_channels
from diagnose_cell_joint_search import companion_mix, component_mix, conditional_candidates, search


def fixture(b=4,n=16):
    code=PolarCode(b,n,4)
    keys=[integer(row) for row in code.encode(np.eye(b,dtype=np.uint8)).T]
    channels=np.random.default_rng(8213).normal(size=(n,4))
    channels-=logsumexp(channels,axis=1,keepdims=True)
    return code,keys,channels


def census(code,channels,equations):
    b=code.payload_bits
    pairs=[(u,v) for u,v in itertools.product(range(1<<b),repeat=2)
           if all((((u<<b)|v)&q).bit_count()%2==rhs for q,rhs in equations)]
    coded=code.encode(np.array([[bits(u,b),bits(v,b)] for u,v in pairs]))
    logs=channels[np.arange(code.n)[None],(coded[:,0]<<1)|coded[:,1]].sum(1)
    return pairs,logs


class JointConstraintTests(unittest.TestCase):
    def test_causal_visibility_equals_exhaustive_projected_prefix_dimensions(self):
        b=4; equations=((0b10010011,1),(0b01100110,0),(0b11110000,1))
        _,profile,free=joint_rules(b,equations)
        legal=[(u,v) for u,v in itertools.product(range(16),repeat=2)
               if all((((u<<b)|v)&q).bit_count()%2==r for q,r in equations)]
        self.assertEqual(len(legal),1<<free)
        for t in range(1,b+1):
            prefixes={(u>>(b-t),v>>(b-t)) for u,v in legal}
            self.assertEqual(len(prefixes),1<<(2*t-profile[t-1]))

    def test_general_joint_constraints_exhaust_every_legal_physical_pair(self):
        code,_,ch=fixture(); equations=((0b10010011,1),(0b01100110,0),(0b11110000,1))
        expected,logs=census(code,ch,equations)
        pairs,metrics,meta=joint_affine_scl(code,ch,equations,width=256)
        self.assertEqual(set(pairs),set(expected)); values=dict(zip(expected,logs))
        for pair,cost in zip(pairs,metrics): self.assertAlmostEqual(-cost,values[pair],places=12)
        self.assertAlmostEqual(meta['log_mass_lower'],logsumexp(logs),places=12)
        self.assertAlmostEqual(meta['log_mass_upper'],logsumexp(logs),places=12)

    def test_separate_constraints_reproduce_existing_joint_scl(self):
        code,_,ch=fixture(); constraints=(((9,1),(6,0)),((3,1),))
        equations=tuple((q<<4,r) for q,r in constraints[0])+constraints[1]
        for width in (1,4,32):
            old,old_metrics,old_meta=affine_pair_scl(code,ch,constraints,width)
            pairs,metrics,meta=joint_affine_scl(code,ch,equations,width)
            self.assertEqual(pairs,[tuple(map(integer,pair)) for pair in old])
            np.testing.assert_allclose(metrics,old_metrics,atol=1e-12,rtol=0)
            self.assertAlmostEqual(meta['log_mass_upper'],old_meta['log_mass_upper'],places=12)

    def test_output_support_projection_preserves_every_leaf_and_partition(self):
        code,keys,ch=fixture(); cell=root_cell(keys,4,(((9,1),),((3,0),)))
        q=next(a^b for a,b in zip(cell.first,cell.second) if a^b)
        cell=cell.split(q,1)
        expected,logs=census(code,ch,cell.path)
        masked,prefactor,support=project_channels(cell,ch)
        self.assertLess(support['allowed_symbol_states'],4*code.n)
        coded=code.encode(np.array([[bits(u,4),bits(v,4)] for u,v in expected]))
        projected=masked[np.arange(code.n)[None],(coded[:,0]<<1)|coded[:,1]].sum(1)+prefactor
        np.testing.assert_allclose(projected,logs,atol=1e-12,rtol=0)
        for enabled in (False,True):
            pairs,metrics,meta=cell_scl(code,ch,cell,256,enabled)
            self.assertEqual(set(pairs),set(expected))
            self.assertAlmostEqual(meta['log_mass_lower'],logsumexp(logs),places=12)
            self.assertAlmostEqual(meta['log_mass_upper'],logsumexp(logs),places=12)

    def test_pruned_projected_mass_bounds_cover_exact_legal_sum(self):
        code,keys,ch=fixture(); cell=root_cell(keys,4,((),()))
        q=next(a^b for a,b in zip(cell.first,cell.second) if a^b); cell=cell.split(q,0)
        _,logs=census(code,ch,cell.path); exact=logsumexp(logs)
        for projected in (False,True):
            for width in (1,3,8):
                _,_,meta=cell_scl(code,ch,cell,width,projected)
                self.assertLessEqual(meta['log_mass_lower'],exact+1e-12)
                self.assertGreaterEqual(meta['log_mass_upper'],exact-1e-12)

    def test_projected_complete_xor_agrees_with_conditional_binary_scl(self):
        code,keys,ch=fixture(); delta=7; cell=root_cell(keys,4,((),()))
        for j in range(4): cell=cell.split((1<<(4+j))|(1<<j),(delta>>j)&1)
        difference=code.encode(bits(delta,4))
        llr=ch[np.arange(code.n),difference]-ch[np.arange(code.n),3-difference]
        for width in (1,3,8):
            expected,_,_=affine_scl(code,llr,(),width)
            pairs,_,_=cell_scl(code,ch,cell,width,True)
            self.assertEqual(pairs,[(integer(v),integer(v)^delta) for v in expected])

    def test_observer_does_not_change_search_or_bounds(self):
        code,keys,ch=fixture(); cell=root_cell(keys,4,(((9,1),),()))
        truth=census(code,ch,cell.path)[0][0]
        a,am,meta=cell_scl(code,ch,cell,3,True)
        b,bm,observed=cell_scl(code,ch,cell,3,True,truth)
        self.assertEqual(a,b); np.testing.assert_array_equal(am,bm)
        for key in ('work','log_mass_lower','log_mass_upper'): self.assertEqual(meta[key],observed[key])
        self.assertEqual(len(observed['observer_trace']),code.payload_bits)

    def test_zero_likelihood_legal_code_returns_explicit_empty_list(self):
        code=PolarCode(1,2,0); ch=np.full((2,4),-np.inf); ch[0,0]=0; ch[1,3]=0
        pairs,metrics,meta=joint_affine_scl(code,ch,width=4)
        self.assertEqual(pairs,[]); self.assertEqual(len(metrics),0)
        self.assertEqual(meta['log_mass_lower'],-math.inf); self.assertEqual(meta['log_mass_upper'],-math.inf)

    def test_duplicate_and_contradictory_equations_are_handled_by_rank(self):
        _,a,free=joint_rules(4,((19,1),(19,1)))
        _,b,same=joint_rules(4,((19,1),))
        self.assertEqual((a,free),(b,same))
        with self.assertRaises(ValueError): joint_rules(4,((19,0),(19,1)))

    def test_large_payload_projection_executes_without_message_alphabet(self):
        code=PolarCode(87,512,16); keys=[integer(r) for r in code.encode(np.eye(87,dtype=np.uint8)).T]
        root=root_cell(keys,87,((),())); g=next(g for g in keys if g)
        cell=root.split((g<<87)|g,1)
        channels=np.tile([-2.,0.,0.,-2.],(512,1))
        pairs,_,meta=cell_scl(code,channels,cell,2,True)
        self.assertEqual(meta['free_bits'],173)
        self.assertTrue(all(((u^v)&g).bit_count()%2==1 for u,v in pairs))

    def test_budgeted_continuation_search_preserves_pool_scores_and_cover_bounds(self):
        code,keys,ch=fixture(3,8); constraints=((),())
        pairs,logs=census(code,ch,()); expected=dict(zip(pairs,logs)); exact=logsumexp(logs)-6*math.log(2)
        for list_width in (2,64):
            result=search(code,ch,keys,constraints,beam_width=4,list_width=list_width,query_cap=31)
            self.assertLessEqual(result['queries'],31)
            self.assertLessEqual(result['log_mean_lower'],exact+1e-12)
            self.assertGreaterEqual(result['log_mean_upper'],exact-1e-12)
            for pair,value in zip(result['pairs'],result['log_weights']):
                self.assertAlmostEqual(value,expected[tuple(pair)],places=12)
            if list_width==64:
                self.assertEqual(set(result['pairs']),set(expected))
                self.assertAlmostEqual(result['log_mean_lower'],exact,places=12)

    def test_continuation_observer_never_changes_candidates(self):
        code,keys,ch=fixture(3,8)
        a=search(code,ch,keys,((),()),beam_width=2,list_width=2,query_cap=15)
        b=search(code,ch,keys,((),()),beam_width=2,list_width=2,query_cap=15,observer_pair=(3,5))
        for key in ('pairs','log_weights','queries','depth','log_mean_lower','log_mean_upper'):
            self.assertEqual(a[key],b[key])

    def test_component_recombination_is_bounded_and_physically_scored(self):
        code,_,ch=fixture(3,8); all_pairs,all_logs=census(code,ch,()); expected=dict(zip(all_pairs,all_logs))
        original=[(0,0),(1,2),(2,1)]; logs=[expected[p] for p in original]
        pairs,values,meta=component_mix(code,ch,original,logs,seeds=2)
        self.assertLessEqual(meta['extra_pairs'],4);self.assertTrue(set(original)<=set(pairs))
        for pair,value in zip(pairs,values):self.assertAlmostEqual(value,expected[pair],places=12)
        self.assertEqual(component_mix(code,ch,[],[],2)[0],[])

    def test_all_component_companion_expansion_preserves_physical_scores_and_separate_constraints(self):
        code,keys,ch=fixture(3,8); root=root_cell(keys,3,(((3,1),),((5,0),)))
        pairs,logs=census(code,ch,root.path); expected=dict(zip(pairs,logs))
        supplied=pairs[::3]; values=[expected[pair] for pair in supplied]
        for seeds in (1,2,32):
            result,scores,meta=companion_mix(code,ch,supplied,values,seeds)
            self.assertTrue(set(supplied)<=set(result)<=set(expected))
            self.assertLessEqual(meta['pair_products'],seeds*sum(meta['component_counts']))
            for pair,value in zip(result,scores):self.assertAlmostEqual(value,expected[pair],places=12)
            if seeds==32:
                self.assertEqual(len(result),len({p[0] for p in supplied})*len({p[1] for p in supplied}))
        self.assertEqual(companion_mix(code,ch,[],[],2)[0],[])

    def test_causal_and_projected_search_both_bound_the_exhaustive_root(self):
        code,keys,ch=fixture(3,8); constraints=(((3,1),),((5,0),)); root=root_cell(keys,3,constraints)
        _,logs=census(code,ch,root.path); exact=logsumexp(logs)-root.free.bit_count()*math.log(2)
        for projected in (False,True):
            result=search(code,ch,keys,constraints,beam_width=2,list_width=2,query_cap=15,projected=projected)
            self.assertLessEqual(result['log_mean_lower'],exact+1e-12)
            self.assertGreaterEqual(result['log_mean_upper'],exact-1e-12)
            self.assertEqual(result['projected'],projected)

    def test_conditional_companion_lists_preserve_root_weights_and_bounds(self):
        code,keys,ch=fixture(3,8); constraints=(((3,1),),((5,0),));root=root_cell(keys,3,constraints)
        pairs,logs=census(code,ch,root.path);expected=dict(zip(pairs,logs))
        exact=logsumexp(logs)-root.free.bit_count()*math.log(2)
        result=conditional_candidates(code,ch,keys,constraints,list_width=2,seeds=2)
        self.assertLessEqual(result['queries'],5)
        self.assertLessEqual(result['log_mean_lower'],exact+1e-12)
        self.assertGreaterEqual(result['log_mean_upper'],exact-1e-12)
        for pair,value in zip(result['pairs'],result['log_weights']):self.assertAlmostEqual(value,expected[pair],places=12)
        root_pairs=result['records'][0]['pairs']
        for role,words in enumerate(result['selected_companions']):
            self.assertTrue(set(words)<={pair[role] for pair in root_pairs})
        for record in result['records'][1:]:
            self.assertTrue(all(pair[record['role']]==record['companion'] for pair in record['pairs']))


if __name__=='__main__': unittest.main()
