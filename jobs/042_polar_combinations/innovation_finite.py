"""Exact finite controls of the sign partitions and excluded-word cavity normalization."""
from itertools import product
import math
import numpy as np
from scipy.special import logsumexp
from innovation_dual import alternative_odds, components, score_fields


def finite():
    rng=np.random.default_rng(104202);cases=0
    for keys in ((0,1,2,3,4,8,12),(0,1,1,2,3,4),(1,2,4,8,16,31),(1,2,4,8,16)):
        s=components(keys);b=max(keys).bit_length()
        words=np.array([[(x&k).bit_count()%2 for k in keys] for x in range(1<<b)])
        star=[]
        for bits in product(*[range(len(w)) for _,w in s['blocks']]):
            full=np.zeros(len(keys))
            for j,(ix,w) in zip(bits,s['blocks']):full[ix]=w[j]
            star.append(full)
        star=np.array(star);assert len(star)==1<<s['rank']
        assert all(any(np.array_equal(a,c) for c in star) for a in words)
        for amp in (.1,1.,2.,8.,60.):
            t=rng.normal(size=(10,len(keys)))*amp
            base,dual=score_fields(t,s)
            exact=logsumexp(t@(1-2*star).T,axis=1)-math.log(len(star))
            np.testing.assert_allclose(exact,dual,atol=1e-8,rtol=0)
            if len(star)>len(words) and amp==2:
                assert np.max(abs(exact-logsumexp(t@(1-2*words).T,axis=1)+math.log(len(words))))>1e-5
            for field in t[:3]:
                w=words[rng.integers(len(words))];ell=2*field*(1-2*w)
                odds=alternative_odds(ell,s,b,2)
                logrel=(1-2*star)@field-(1-2*w)@field
                expected=math.log(2*((1<<b)-1)/(len(star)-1))+logsumexp(logrel[np.any(star!=w,axis=1)])
                np.testing.assert_allclose(odds,expected,atol=1e-7)
                cases+=1
    return dict(cases=cases,projection_checks=200)


if __name__=='__main__':print(finite())
