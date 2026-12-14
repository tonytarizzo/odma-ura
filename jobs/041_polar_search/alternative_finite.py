"""Exhaustively check the section, both partial balls, syndrome join and original physical scores."""
from itertools import product
import numpy as np
from alternative_join import parameterize,projected,search
from legal_hull_scl import equations
from baselines.polar import PolarCode,append_crc


def finite():
    rng=np.random.default_rng(417921)
    b=5
    code=PolarCode(b,16,4,128)
    words=np.array(list(product((0,1),repeat=b)),np.uint8)
    data=append_crc(words,4); encoded=code.encode(words)
    cases=0
    for t in range(36):
        llr=rng.normal(size=16)
        paths=None if t%4==0 else rng.integers(2,size=(1+t%12,code.k),dtype=np.uint8)
        if paths is not None and t%3: paths[0]=data[t%len(data)]
        rules=equations(code,paths)
        got,scores,stats=search(code,llr,paths,checks=4,radius=1,cap=10000)
        wanted=[]
        if rules is not None:
            anchor,base=parameterize(code,rules)
            proj=projected(code,anchor,base,llr,4)
            for z in product((0,1),repeat=len(base)):
                v=np.array(z,dtype=np.uint8); u=((v@base)&1)^anchor
                assignment=np.array([sum(z[j] for j in range(len(z)) if k>>j&1)%2 for k in proj['keys']],np.uint8)
                assert np.isclose(proj['constant']+((1.-2*assignment)@proj['fields']),(1.-2*code.encode(u))@llr)
                difference=(assignment[proj['sel']]!=(proj['fields'][proj['sel']]<0))
                if all(difference[side].sum()<=1 for side in proj['sides']): wanted.append(u.tobytes())
        assert len(set(v.tobytes() for v in got))==len(got)
        assert sorted(wanted)==sorted(v.tobytes() for v in got)
        if len(got):
            np.testing.assert_allclose(scores,.5*(1.-2*code.encode(got))@llr,atol=1e-12)
        cases+=1
    return cases


if __name__=='__main__':
    print(finite())
