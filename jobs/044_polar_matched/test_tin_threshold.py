from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tin_threshold as mod


class ThresholdCheck(unittest.TestCase):
    def test_invalid_source_and_width(self):
        seed = 144
        base = dict(seed=seed, db=270, hashes={'real':'test'}, labels=[0]*250, groups=[5462,5461,5461])
        pairs = [(0,1)]
        result = dict(seed=seed,db=270,hashes={'real':'test'},receiver_release='abc',supplement='sup',geometry_seconds=1.,
                      arm=dict(action=pairs,metrics=mod.study.summary(base['labels'],pairs,np.repeat(np.arange(3),base['groups'])),
                               seconds=1.,rounds=[1],calls=4))
        versions = dict(receiver_release='abc',supplement='sup')
        mod.checked(result,base,versions)
        result['arm']['rounds'] = [2]
        with self.assertRaisesRegex(ValueError,'action'):
            mod.checked(result,base,versions)
        result['hashes'] = {'real':'unmatched'}
        with self.assertRaisesRegex(ValueError,'Unpaired'):
            mod.checked(result,base,versions)

    def test_comparison_labels(self):
        names = ('shortlist_native','complex_native','transfer38')
        errs = np.array([[[20,70,30],[10,60,15],[4,40,8]]]*4)
        w = np.full((7,4),1,dtype=int)
        stats = mod.crossings(errs,np.array([2.,3.,4.]),w,names)
        self.assertEqual(set(stats['thresholds']),set(names))
        self.assertEqual(stats['thresholds']['complex_native']['status'],'right_censored')
        self.assertTrue(stats['gains']['shortlist_native_minus_transfer38']['db_saved_by_second']<0.)


if __name__=='__main__':
    unittest.main()
