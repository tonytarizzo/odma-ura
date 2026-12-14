"""Independent finite checks of boundary states, exchangeable transitions and complete-word markers."""

import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import PolarModel,integer
from diagnose_cell_beam import Cell
from diagnose_cell_trellis import CountTrellis,PairMaxTrellis,basis,intersection,log10_histograms,rank_profile,tree_profile


def span(rows):
    result={0}
    for row in rows:result|={value^int(row) for value in result}
    return result


def matrix_rank(matrix):
    matrix=np.array(matrix,dtype=np.uint8,copy=True);rank=0
    for column in range(matrix.shape[1]):
        selected=np.flatnonzero(matrix[rank:,column])
        if not len(selected):continue
        index=rank+selected[0];matrix[[rank,index]]=matrix[[index,rank]]
        for j in range(rank+1,len(matrix)):
            if matrix[j,column]:matrix[j]^=matrix[rank]
        rank+=1
        if rank==len(matrix):break
    return rank


class CountTrellisTests(unittest.TestCase):
    def test_ordered_pair_maxima_and_readout_match_exhaustive_joint_scores(self):
        keys = (1, 2, 4, 7)
        words = np.array([[(v & key).bit_count() % 2 for key in keys] for v in range(8)], dtype=np.int8)
        symbols = (2 * words[:, None] + words[None]).reshape(64, 4)
        potentials = np.random.default_rng(7163).normal(size=(3, 4, 4))
        potentials[1] = 0.
        potentials[2, 0, :] = -np.inf
        potentials[0, 1, 2] = -np.inf
        for order in (range(4), (3, 1, 0, 2)):
            engine = PairMaxTrellis(keys, order=order)
            found = engine.maximize(potentials)
            for i, table in enumerate(potentials):
                scores = table[np.arange(4), symbols].sum(axis=1)
                if not np.isfinite(scores).any():
                    self.assertIsNone(found['values'][i])
                    self.assertEqual(found['symbols'][i], [-1] * 4)
                    continue
                self.assertAlmostEqual(found['values'][i], float(scores.max()), places=12)
                path = np.array(found['symbols'][i])
                self.assertIn(tuple(path), set(map(tuple, symbols)))
                self.assertAlmostEqual(float(table[np.arange(4), path].sum()), found['values'][i], places=12)
            self.assertEqual(found['work']['transition_evaluations'], 3 * engine.transition_count)

    def setUp(self):
        self.code=PolarCode(3,4,0)
        self.payloads=np.array(list(itertools.product((0,1),repeat=3)),dtype=np.uint8)
        self.coded=self.code.encode(self.payloads)
        self.keys=tuple(integer(row) for row in self.code.encode(np.eye(3,dtype=np.uint8)).T)

    def test_boundary_intersections_match_exhaustive_spans(self):
        rng=np.random.default_rng(3)
        for _ in range(30):
            left=list(map(int,rng.integers(32,size=5)));right=list(map(int,rng.integers(32,size=4)))
            common=intersection(left,right,5)
            self.assertEqual(span(common),span(left)&span(right))
            self.assertEqual(len(common),len(basis(left))+len(basis(right))-len(basis(left+right)))

    def test_minimal_states_match_distinct_future_extension_sets(self):
        code=PolarCode(4,8,4);payloads=np.array(list(itertools.product((0,1),repeat=4)),dtype=np.uint8);words=code.encode(payloads)
        keys=tuple(integer(row) for row in code.encode(np.eye(4,dtype=np.uint8)).T)
        for order in (range(8),(0,4,2,6,1,5,3,7)):
            profile=rank_profile(keys,order);ordered=words[:,list(order)]
            for j,rank in enumerate(profile):
                extensions={}
                for word in ordered:extensions.setdefault(tuple(word[:j]),set()).add(tuple(word[j:]))
                self.assertEqual(len({frozenset(v) for v in extensions.values()}),1<<int(rank))

    def test_all_trellis_paths_are_uniform_legal_words(self):
        offsets=np.array([1,0,1,0]);engine=CountTrellis(self.keys,offsets,order=[2,0,3,1]);paths={(0,()):1.}
        for edges in engine.edges:
            following={}
            for (state,path),probability in paths.items():
                for target,symbol in edges[state]:following[(target,path+(symbol,))]=probability/len(edges[state])
            paths=following
        expected={tuple(word[list(engine.order)]) for word in (self.coded^offsets)}
        self.assertEqual({path for _,path in paths},expected)
        np.testing.assert_allclose(list(paths.values()),np.full(8,1/8),rtol=0,atol=0)

    def test_joint_evidence_and_marked_counts_match_ordered_enumeration(self):
        y=np.array([.2,-.4,.8,.1]);amplitude=np.array([.3,.4,.5,.7]);variance=.17;signals=amplitude*(1.-2.*self.coded)
        for k in (1,2,3):
            tuples=list(itertools.product(range(8),repeat=k));sums=np.array([signals[list(words)].sum(0) for words in tuples])
            logs=-2*math.log(2*math.pi*variance)-np.sum((y-sums)**2,axis=1)/(2*variance)
            exact=float(logsumexp(logs)-k*math.log(8));weights=np.exp(logs-logsumexp(logs))
            counts=np.zeros(k+1)
            for words,weight in zip(tuples,weights):counts[words.count(2)]+=weight
            for order in (range(4),(2,0,3,1)):
                engine=CountTrellis(self.keys,order=order)
                plain=engine.evaluate(y,amplitude,k,variance)
                marked=engine.evaluate(y,amplitude,k,variance,marked_bits=self.coded[2])
                self.assertAlmostEqual(plain['log_evidence'],exact,places=12)
                self.assertAlmostEqual(marked['log_evidence'],exact,places=12)
                np.testing.assert_allclose(marked['count_posterior'],counts,atol=1e-13,rtol=0)

    def test_affine_cell_evidence_obeys_source_split(self):
        model=PolarModel(self.code,np.arange(4)[None],np.full((1,4),.5),4)
        parent=Cell((0,),self.keys,np.ones(4),7);children,rho=parent.split(self.keys[0])
        y=np.array([.7,-.2,.1,-.8]);amplitudes=np.full(4,.5)
        root=CountTrellis(parent.keys).evaluate(y,amplitudes,1,.12)['log_evidence']
        split=[CountTrellis(c.keys,(c.signs<0).astype(int)).evaluate(y,amplitudes,1,.12)['log_evidence'] for c in children]
        self.assertAlmostEqual(root,float(logsumexp(np.log([rho,1-rho])+split)),places=12)
        for cell,value in zip(children,split):
            words=[w for w in range(8) if cell.contains(model,w)];signals=np.array([model.waveform(w) for w in words])
            exact=logsumexp(-2*math.log(2*math.pi*.12)-np.sum((y-signals)**2,axis=1)/(.24))-math.log(len(words))
            self.assertAlmostEqual(value,float(exact),places=12)

    def test_zero_signal_normalization_and_binomial_source_counts(self):
        y=np.array([.1,-.2,.3,-.4]);variance=.3;k=4
        result=CountTrellis(self.keys).evaluate(y,np.zeros(4),k,variance,marked_bits=self.coded[0])
        expected=-2*math.log(2*math.pi*variance)-float(y@y)/(2*variance)
        self.assertAlmostEqual(result['log_evidence'],expected,places=12)
        np.testing.assert_allclose(result['count_posterior'],[math.comb(k,j)*(1/8)**j*(7/8)**(k-j) for j in range(k+1)],atol=1e-14)

    def test_fixture_crc_two_user_evidence_and_counts_are_exact(self):
        code=PolarCode(6,32,8);payloads=np.array(list(itertools.product((0,1),repeat=6)),dtype=np.uint8);coded=code.encode(payloads)
        amplitudes=np.full(32,1/math.sqrt(32));signals=amplitudes*(1.-2.*coded)
        y=signals[3]+signals[19]+np.random.default_rng(16).normal(0,.1,32);variance=.01
        logs=-16*math.log(2*math.pi*variance)-np.sum((y-signals[:,None,:]-signals[None,:,:])**2,axis=2)/(2*variance)
        weights=np.exp(logs-logsumexp(logs));exact=float(logsumexp(logs)-2*math.log(64))
        keys=[integer(row) for row in code.encode(np.eye(6,dtype=np.uint8)).T]
        result=CountTrellis(keys).evaluate(y,amplitudes,2,variance,marked_bits=coded[3])
        expected=np.zeros(3)
        for first,second in itertools.product(range(64),repeat=2):expected[(first==3)+(second==3)]+=weights[first,second]
        self.assertAlmostEqual(result['log_evidence'],exact,places=11)
        np.testing.assert_allclose(result['count_posterior'],expected,atol=1e-12,rtol=0)

    def test_separate_boundary_bit_counts_lose_joint_compatibility(self):
        engine=CountTrellis((1,2,3,1,2));self.assertEqual(int(engine.profile[2]),2)
        first=(0,3);second=(1,2)
        self.assertEqual([sum((s>>j)&1 for s in first) for j in range(2)],
                         [sum((s>>j)&1 for s in second) for j in range(2)])
        def next_sum(states):
            self.assertTrue(all(len(engine.edges[2][s])==1 for s in states))
            return sum(1-2*engine.edges[2][s][0][1] for s in states)
        self.assertEqual(next_sum(first),2);self.assertEqual(next_sum(second),-2)

    def test_large_profiles_match_independent_binary_matrix_ranks(self):
        code=PolarCode(87,512,16);generator=code.encode(np.eye(87,dtype=np.uint8)).T
        keys=[integer(row) for row in generator];order=[int(f'{i:09b}'[::-1],2) for i in range(512)]
        profile=rank_profile(keys,order)
        for j in (64,169,256,384):
            expected=matrix_rank(generator[order[:j]])+matrix_rank(generator[order[j:]])-87
            self.assertEqual(int(profile[j]),expected)
        self.assertEqual(int(profile.max()),47)
        for r in range(7):
            self.assertAlmostEqual(log10_histograms(r,3),math.log10(math.comb((1<<r)+2,3)),places=12)

    def test_caps_and_invalid_inputs_are_explicit(self):
        with self.assertRaises(RuntimeError):CountTrellis(self.keys,max_state_bits=0)
        with self.assertRaises(ValueError):CountTrellis(self.keys,order=[0,0,1,2])
        with self.assertRaises(ValueError):CountTrellis(self.keys,offsets=[0,0,0,2])
        engine=CountTrellis(self.keys)
        with self.assertRaises(RuntimeError):engine.evaluate(np.zeros(4),np.full(4,.5),4,.1,transition_cap=1)
        with self.assertRaises(RuntimeError):engine.evaluate(np.zeros(4),np.full(4,.5),4,.1,state_cap=1)

    def test_tree_constraints_match_joint_boundary_image(self):
        keys=(1,2,4,3,5,6,7,1);b=3;profile=tree_profile(keys)
        for node in profile['nodes']:
            start,stop=node['start'],node['stop'];middle=(start+stop)//2
            inside=keys[start:stop];outside=keys[:start]+keys[stop:]
            boundary=intersection(inside,outside,b)
            self.assertEqual(len(span(boundary)),1<<node['edge_rank'])
            if stop-start>1:
                left=keys[start:middle];right=keys[middle:stop]
                forms=boundary+intersection(left,right+outside,b)+intersection(right,left+outside,b)
            else:forms=boundary+inside
            values={tuple((form&v).bit_count()%2 for form in forms) for v in range(1<<b)}
            self.assertEqual(len(values),1<<node['constraint_rank'])

    def test_conditioning_can_raise_width_and_obeys_rank_bound(self):
        original=(1,2,4,8);baseline=rank_profile(original)
        self.assertEqual(int(baseline.max()),0)
        for check in range(1,16):
            free=basis([v for v in range(16) if (v&check).bit_count()%2==0])
            reduced=tuple(sum(((key&v).bit_count()%2)<<j for j,v in enumerate(free)) for key in original)
            profile=rank_profile(reduced)
            self.assertTrue(np.all(abs(profile-baseline)<=1))
            if check==15:self.assertEqual(int(profile.max()),1)


if __name__=='__main__':unittest.main()
