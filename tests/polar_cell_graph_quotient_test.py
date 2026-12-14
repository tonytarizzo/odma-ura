"""Exact affine circuit contraction, state-space dimension and physical observation folding."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits, independent
from diagnose_cell_graph_quotient import quotient_graph
from diagnose_cell_conditional_bp import query


class GraphQuotientTests(unittest.TestCase):
    def test_small_legal_code_image_and_exact_quotient_dimension(self):
        code=PolarCode(4,16,4)
        for equations in ((),((9,1),),((9,1),(6,0))):
            data=quotient_graph(code,equations);graph=data['graph'];pivots={}
            for nodes,rhs in graph.groups:
                for row,value in zip(nodes,rhs):
                    self.assertEqual(value,0)
                    independent(sum(1<<int(j) for j in row),pivots)
            self.assertEqual(graph.variables-len(pivots),data['free_bits'])
            for word in range(16):
                if any((word&key).bit_count()%2!=value for key,value in equations):continue
                values=np.array([(word&key).bit_count()%2 for key in data['keys']],dtype=np.uint8)
                self.assertEqual(graph.violations(values),0)
                output=data['output_phases'].copy();mapping=data['output_mapping'];active=mapping>=0
                output[active]^=values[mapping[active]]
                np.testing.assert_array_equal(output,code.encode(bits(word,4)))
                payload=data['payload_phases'].copy();mapping=data['payload_mapping'];active=mapping>=0
                payload[active]^=values[mapping[active]]
                np.testing.assert_array_equal(payload,bits(word,4))

    def test_physical_fields_fold_with_phase_and_constant(self):
        code=PolarCode(4,16,4);data=quotient_graph(code,((9,1),));llr=np.arange(16)/5-.5
        mapping=data['output_mapping'];phases=data['output_phases'];active=mapping>=0
        prior=np.zeros(data['graph'].variables)
        np.add.at(prior,mapping[active],llr[active]*(1.-2.*phases[active]))
        constant=float(np.sum(llr[~active]*(1.-2.*phases[~active])))
        for word in range(16):
            if (word&9).bit_count()%2!=1:continue
            values=np.array([(word&key).bit_count()%2 for key in data['keys']])
            expected=np.sum(llr*(1.-2.*code.encode(bits(word,4))))
            self.assertAlmostEqual(expected,constant+np.sum(prior*(1.-2.*values)),places=12)

    def test_large_graph_rank_preserves_affine_dimension(self):
        code=PolarCode(87,512,16);data=quotient_graph(code,((9,1),(6,0)));pivots={}
        for nodes,_ in data['graph'].groups:
            for row in nodes:independent(sum(1<<int(j) for j in row),pivots)
        self.assertEqual(data['graph'].variables-len(pivots),85)
        self.assertLess(data['graph'].variables,data['stats']['original_variables'])

    def test_contracted_guidance_full_mass_and_fixed_cell(self):
        code=PolarCode(4,16,4);factors=np.random.default_rng(7041).normal(size=(16,2))
        for equations in (((9,1),),tuple((1<<j,(7>>j)&1) for j in range(4))):
            result=query(code,factors,equations,iterations=5,checkpoints=(2,5),width=16,wide=16,projected=True,contracted=True)
            self.assertAlmostEqual(result['log_mass_lower'],result['log_mass_upper'],places=12)
            if len(equations)==4:
                self.assertEqual(result['pools']['bp_union']['words'],[7]);self.assertEqual(result['graph_variables'],0)


if __name__=='__main__':unittest.main()
