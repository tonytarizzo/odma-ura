"""Independent finite checks for a change of coordinates in implicit joint guide search."""

from collections import Counter
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"jobs/037_polar_tractable"))
from diagnose_joint_prefix import coefficient_bound, joint_children, packed_check_bound, parity_split, payload_from_path, polar_lp_graph, run, short_checks
from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel, PolarScenario, Work
from diagnose_crc_constraints import constrained_list


class JointPrefixTest(unittest.TestCase):
    def setUp(self):
        amplitudes=np.array([[1.,2.,3.,4.],[4.,3.,2.,1.]])/np.sqrt(30)
        self.model=PolarModel(PolarCode(3,4,0,8),np.array([[0,1,2,3],[1,2,4,5]]),amplitudes,6)

    def test_affine_cells_partition_payloads_preserve_scores_and_bound(self):
        rng=np.random.default_rng(451)
        for _ in range(10):
            original=dict(enumerate(rng.normal(size=16)))
            queue=[(original,15,(),list(range(16)))]
            leaves=[]
            while queue:
                coefficients,free,path,words=queue.pop()
                bound=coefficient_bound(coefficients)
                exact=[sum(a*(-1 if (g&w).bit_count()%2 else 1) for g,a in original.items()) for w in words]
                self.assertGreaterEqual(bound+1e-12,max(exact))
                if not free:
                    self.assertEqual(words,[payload_from_path(path)])
                    self.assertAlmostEqual(coefficients[0],exact[0],places=12)
                    leaves.extend(words)
                    continue
                q=max((g for g in coefficients if g),key=lambda g:abs(coefficients[g]))
                for value in (0,1):
                    child,pivot=parity_split(coefficients,q,value)
                    subset=[w for w in words if ((q&w).bit_count()%2)==value]
                    self.assertLessEqual(coefficient_bound(child),bound+1e-12)
                    queue.append((child,free^pivot,path+((q,value),),subset))
            self.assertEqual(sorted(leaves),list(range(16)))

    def test_both_coordinate_rules_match_exhaustive_multiset_children(self):
        rng=np.random.default_rng(452)
        model=self.model
        phi=np.stack([model.waveform(w) for w in range(1 << model.B)],axis=1)
        for states in ([()],[(1,1),(0,3)],[(0,1),(1,2),(3,3)]):
            depth=len(states[0]); k=depth+2; variance=.3
            for _ in range(3):
                s=PolarScenario(model,rng.normal(size=6),k,variance)
                score={}
                for parent in states:
                    for w in range(phi.shape[1]):
                        child=tuple(sorted((*parent,w)))
                        r=s.y-phi[:,child].sum(axis=1)-model.mean
                        prior=math.lgamma(depth+2)-sum(math.lgamma(n+1) for n in Counter(child).values())
                        score[child]=prior-r@r/(2*(variance+1/model.n))
                expected=sorted(score,key=lambda w:(-score[w],w))[:5]
                for mode in ("payload","parity"):
                    actual,logs,info=joint_children(s,Work(model),states,5,mode=mode)
                    self.assertTrue(info["complete"])
                    json.dumps(info)
                    self.assertEqual(actual,expected)
                    np.testing.assert_allclose(logs,[score[w] for w in expected],atol=1e-12,rtol=0)

    def test_budget_cap_reports_unresolved_search(self):
        s=PolarScenario(self.model,np.arange(6,dtype=float),2,.5)
        states,_,info=joint_children(s,Work(self.model),[()],4,node_limit=1)
        self.assertFalse(info["complete"])
        self.assertEqual(info["reason"],"node_cap")
        self.assertEqual(states,[])
        with self.assertRaises(RuntimeError):
            run(s,node_limit=1)

    def test_zero_field_ties_and_repeated_counts(self):
        s=PolarScenario(self.model,self.model.mean.copy(),2,.5)
        outputs=[]
        for mode in ("payload","parity"):
            states,_,info=joint_children(s,Work(self.model),[()],7,mode=mode)
            self.assertTrue(info["complete"])
            outputs.append(states)
        self.assertEqual(outputs[0],outputs[1])

    def test_disjoint_check_bound_dominates_exhaustive_code_scores(self):
        from itertools import combinations
        from functools import reduce
        from operator import xor
        keys=list(range(1,16))
        checks=short_checks(keys)
        expected=sorted(c for size in (3,4) for c in combinations(range(len(keys)),size)
                        if reduce(xor,(keys[i] for i in c))==0)
        self.assertEqual(checks,expected)
        rng=np.random.default_rng(453)
        for _ in range(20):
            coefficients=rng.normal(size=len(keys))
            bound,_=packed_check_bound(coefficients,checks)
            exact=max(sum(a*(-1 if (g&w).bit_count()%2 else 1) for g,a in zip(keys,coefficients)) for w in range(16))
            self.assertGreaterEqual(bound+1e-12,exact)
            self.assertLessEqual(bound,np.abs(coefficients).sum()+1e-12)

    def test_large_generator_raw_prefix_plateau(self):
        from framework.polar_tractable import integer
        rows=PolarCode(87,512,16,16).encode(np.eye(87,dtype=np.uint8)).T
        keys=[integer(row) for row in rows]
        for depth in range(11):
            projected=[g & ((1 << (87-depth))-1) for g in keys]
            self.assertEqual(len(set(projected)),512)
            self.assertEqual(projected.count(0),1)
        projected=[g & ((1 << 76)-1) for g in keys]
        self.assertEqual(len(set(projected)),256)

    def test_sparse_factor_graph_encodes_original_polar_crc(self):
        from scipy.optimize import linprog
        rng=np.random.default_rng(454)
        for b,n,crc in ((3,8,4),(6,32,8),(87,512,16)):
            code=PolarCode(b,n,crc,8)
            matrix,rhs,symbols,operations=polar_lp_graph(code)
            messages=(np.array([[int(w>>i&1) for i in range(b-1,-1,-1)] for w in range(1<<b)],dtype=np.uint8)
                      if b<8 else rng.integers(2,size=(20,b),dtype=np.uint8))
            encoded=code.encode(messages)
            for payload,expected in zip(messages,encoded):
                values=np.zeros(matrix.shape[1],dtype=np.uint8)
                values[:b]=payload
                for left,right,output in operations:
                    values[output]=values[left]^values[right]
                actual=np.array([values[node] if node>=0 else 0 for node in symbols])
                np.testing.assert_array_equal(actual,expected)
                self.assertTrue(np.all(matrix@values <= rhs))
            if b==3:
                h=rng.normal(size=n); objective=np.zeros(matrix.shape[1]); active=symbols>=0
                np.add.at(objective,symbols[active],2*h[active])
                result=linprog(objective,A_ub=matrix,b_ub=rhs,bounds=(0,1),method='highs')
                self.assertTrue(result.success)
                self.assertGreaterEqual(h.sum()-result.fun+1e-10,max((1.-2.*encoded)@h))

    def test_dynamic_crc_list_matches_exact_small_code_and_contains_native(self):
        from framework.polar_tractable import integer
        rng=np.random.default_rng(455)
        for b,n,crc in ((3,8,4),(6,32,8),(87,512,16)):
            for size in (4,128):
                code=PolarCode(b,n,crc,size)
                for _ in range(3):
                    llr=rng.normal(size=n)
                    actual,metrics=constrained_list(code,llr)
                    native,_=code.decode_list(llr)
                    self.assertTrue(set(map(integer,native)) <= set(map(integer,actual)))
                    self.assertEqual(len(actual),min(size,1<<b))
                    exact=np.logaddexp(0.,-(1.-2.*code.encode(actual))*llr).sum(1)
                    np.testing.assert_allclose(metrics,exact,atol=1e-10,rtol=0)
                    if size >= 1<<b:
                        self.assertEqual(len(set(map(integer,actual))),1<<b)
                    self.assertTrue(np.all(np.diff(metrics)>=-1e-12))

    def test_affine_occupancy_split_preserves_iid_mass_and_joint_likelihood(self):
        from itertools import product
        model=self.model; alphabet=range(1 << model.B)
        q=next(g for g in model.groups if g)
        likelihoods={t:[] for t in range(3)}
        y=np.arange(model.n)/7
        for words in product(alphabet,repeat=3):
            group=[w for w in words if model.split(w)[0]==0]
            if len(group)!=2:
                continue
            zero=sum((q & model.split(w)[1]).bit_count()%2==0 for w in group)
            self.assertEqual(sum((-1)**((q & model.split(w)[1]).bit_count()%2) for w in group),2*zero-2)
            residual=y-sum((model.waveform(w) for w in words),np.zeros(model.n))
            likelihoods[zero].append(math.exp(-residual@residual/.6))
        parent_prior=math.comb(3,2)/8
        for zero,values in likelihoods.items():
            child_prior=parent_prior*math.comb(2,zero)/4
            self.assertAlmostEqual(child_prior,len(values)/len(alphabet)**3,places=14)
            # Conditional cell averages preserve the full sum likelihood, including cross-user terms and repeats.
            self.assertAlmostEqual(child_prior*np.mean(values),sum(values)/len(alphabet)**3,places=14)


if __name__=="__main__":
    unittest.main()
