"""Direct enumeration of sector sums, small trellises and physical trie lists."""
from itertools import product
import math
import numpy as np
from scipy.special import logsumexp

from innovation_sector import (CountTrellis, PolarCode, binary, by_destination, column_section, geometry, integer, selected, trellis_sum,
                               trie_decode)


def finite():
    rng=np.random.default_rng(4242)
    for keys in [[1,2,3,4,2,5],[1,2,4,3,6,7]]:
        t=CountTrellis(keys);mask=np.array([[(x&k).bit_count()&1 for k in keys] for x in range(8)])
        val=rng.normal(size=(17,len(keys),2))
        sums=trellis_sum(val,t,by_destination(t),batch=6)
        true=[logsumexp(arr[np.arange(len(keys)),mask].sum(1)) for arr in val]
        np.testing.assert_allclose(sums,true,atol=2e-14)
    for n,b,k in [(8,3,4),(16,6,4)]:
        c=PolarCode(b,n,k,512);all_pay=binary(np.arange(1<<b),b)
        for _ in range(12):
            llr=rng.normal(size=n);sectors=np.sort(rng.choice(4,rng.integers(1,5),replace=False))
            words,pm=trie_decode(c,llr,sectors,2,1<<c.k)
            valid=np.isin((all_pay[:,:2]@np.array([2,1])),sectors)
            true=all_pay[valid];physical=np.logaddexp(0.,-(1.-2.*c.encode(true))*llr).sum(1)
            idx=np.argsort(physical,kind='stable')
            np.testing.assert_array_equal(words,true[idx]);np.testing.assert_allclose(pm,physical[idx],atol=1e-13)
    g=geometry();llr=rng.normal(size=512);look,sc,short,tbl=g.score(llr,return_potentials=True)
    full=binary(np.arange(65536),16)@g.next_gen%2
    for i in [0,11,1307,4095]:
        exact=logsumexp(tbl[i,np.arange(64)[None,:],full].sum(1))-16*math.log(2.)
        np.testing.assert_allclose(look[i],exact,atol=1e-12)
    c=PolarCode(87,512,16,64)
    w,p=c.decode_list(llr);x,q=trie_decode(c,llr,np.arange(4096),12,64)
    np.testing.assert_array_equal(w,x);np.testing.assert_allclose(p,q,atol=0)
    # A one-column direct check of the conditional spectrum.
    offset=np.array([[4,32],[0,64]],np.uint8);tail=np.array([0,1,2,3],np.uint8)
    labels,signs=column_section(offset,tail);v=rng.normal(size=8)
    for ij in np.ndindex(offset.shape):
        enum=np.unpackbits(np.bitwise_xor(tail,offset[ij])[:,None],axis=1)
        np.testing.assert_allclose(logsumexp(signs[labels[ij]]@v),logsumexp((1.-2*enum)@v),atol=1e-14)
    return dict(finite_trellis=34,finite_complete_lists=24,explicit_65536_future_sums=4,all_sector_identity=1,
                dimension=g.dimension,max_trellis_states=2**int(g.trellis.profile.max()),
                transitions=sum(a.shape[0]*a.shape[1] for a in g.edges))


if __name__=='__main__':print(finite())
