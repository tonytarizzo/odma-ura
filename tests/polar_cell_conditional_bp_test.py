"""Original physical metrics, union normalization and finite whole-code conditional BP controls."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jobs/037_polar_tractable'))
from baselines.polar import PolarCode
from framework.polar_tractable import bits
from diagnose_cell_conditional_bp import projected_affine_scl, query
from diagnose_cell_likelihood import affine_scl


class ConditionalBPTests(unittest.TestCase):
    def test_exhaustive_small_union_and_original_mass(self):
        code=PolarCode(4,16,4);factors=np.random.default_rng(7021).normal(size=(16,2));equations=((9,1),)
        result=query(code,factors,equations,iterations=5,checkpoints=(2,5),width=16,wide=16)
        words=[word for word in range(16) if (word&9).bit_count()%2==1]
        encoded=code.encode(np.array([bits(word,4) for word in words]));values=factors[np.arange(16)[None],encoded].sum(1)
        expected=dict(zip(words,values))
        for name in ('scl128','scl512','bp_union'):
            pool=result['pools'][name];self.assertEqual(set(pool['words']),set(words))
            for word,score in zip(pool['words'],pool['log_weights']):self.assertAlmostEqual(score,expected[word],places=12)
        self.assertAlmostEqual(result['log_mass_lower'],logsumexp(values),places=12)
        self.assertAlmostEqual(result['log_mass_upper'],logsumexp(values),places=12)
        self.assertAlmostEqual(result['log_mean_lower'],logsumexp(values)-3*np.log(2),places=12)

    def test_additive_channel_constants_do_not_change_proposals(self):
        code=PolarCode(4,16,4);factors=np.random.default_rng(7022).normal(size=(16,2));shift=np.arange(16)/3
        first=query(code,factors,(),iterations=5,checkpoints=(2,5),width=2,wide=4)
        second=query(code,factors+shift[:,None],(),iterations=5,checkpoints=(2,5),width=2,wide=4)
        for name,pool in first['pools'].items():
            self.assertEqual(pool['words'],second['pools'][name]['words'])
            np.testing.assert_allclose(np.array(pool['log_weights'])+shift.sum(),second['pools'][name]['log_weights'],atol=1e-12,rtol=0)
        self.assertAlmostEqual(first['log_mass_upper']+shift.sum(),second['log_mass_upper'],places=12)

    def test_projected_kernel_preserves_physical_metrics_and_full_mass(self):
        code=PolarCode(4,16,4);llr=np.random.default_rng(7023).normal(size=16);equations=((9,1),(6,0))
        payloads,metrics,meta=projected_affine_scl(code,llr,equations,16)
        ordinary,ordinary_metrics,reference=affine_scl(code,llr,equations,16)
        np.testing.assert_array_equal(payloads,ordinary)
        np.testing.assert_allclose(metrics,ordinary_metrics,atol=1e-12,rtol=0)
        self.assertAlmostEqual(meta['log_mass_upper'],reference['log_mass_upper'],places=12)
        factors=np.column_stack((llr/2,-llr/2))
        result=query(code,factors,equations,iterations=5,checkpoints=(2,5),width=16,wide=16,projected=True)
        self.assertAlmostEqual(result['log_mass_upper'],result['log_mass_lower'],places=12)
        self.assertTrue(result['projected'])


if __name__=='__main__':unittest.main()
