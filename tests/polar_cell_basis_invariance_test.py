"""A common invertible user-basis change only relabels complete paired SCL decisions."""

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'jobs/037_polar_tractable'))
from diagnose_cell_joint_constraints import cell_scl
from diagnose_cell_relational import root_cell
from tests.polar_cell_joint_constraints_test import fixture


def transformed(code,keys,channels,equations,rows):
    permutation=np.array([2*((rows[0]&state).bit_count()%2)+(rows[1]&state).bit_count()%2 for state in range(4)])
    inverse=np.argsort(permutation);mask=(1<<code.payload_bits)-1
    cell=root_cell(keys,code.payload_bits,((),()))
    for key,rhs in equations:
        first,second=key>>code.payload_bits,key&mask
        high=(first if inverse[2]&2 else 0)^(second if inverse[2]&1 else 0)
        low=(first if inverse[1]&2 else 0)^(second if inverse[1]&1 else 0)
        reduced=(high<<code.payload_bits)|low
        for row,value in cell.path:
            if reduced&(1<<(row.bit_length()-1)):reduced,rhs=reduced^row,rhs^value
        if reduced:cell=cell.split(reduced,rhs)
        elif rhs:raise AssertionError('Invertible basis changed consistency')
    def restore(pair):
        u,v=pair
        return ((u if inverse[2]&2 else 0)^(v if inverse[1]&2 else 0),
                (u if inverse[2]&1 else 0)^(v if inverse[1]&1 else 0))
    return cell,channels[:,inverse],restore


class PairedBasisInvariance(unittest.TestCase):
    def test_all_six_user_bases_preserve_finite_paired_lists(self):
        code,keys,channels=fixture(4,16);root=root_cell(keys,4,(((9,1),),((3,0),)))
        for projected,width in itertools.product((False,True),(1,3,8,64)):
            pairs,costs,meta=cell_scl(code,channels,root,width,projected)
            for rows in itertools.permutations((1,2,3),2):
                cell,changed,restore=transformed(code,keys,channels,root.path,rows)
                other,values,info=cell_scl(code,changed,cell,width,projected)
                self.assertEqual(pairs,[restore(pair) for pair in other])
                np.testing.assert_allclose(costs,values,atol=1e-11,rtol=0)
                self.assertAlmostEqual(meta['log_mass_lower'],info['log_mass_lower'],places=10)
                self.assertAlmostEqual(meta['log_mass_upper'],info['log_mass_upper'],places=10)


if __name__=='__main__':unittest.main()
