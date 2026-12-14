"""Bound the information in all chip magnitudes for a uniform colliding payload difference."""
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.special import logsumexp,ndtr
from numpy.polynomial.hermite import hermgauss

from frames import OUT,frame,read,write
from framework.polar_tractable import independent


def folded_information(a,v,order=64):
    z,weight=hermgauss(order)
    noise=np.sqrt(2*v)*z[:,None]; weight=weight[:,None]/np.sqrt(np.pi)
    total=np.zeros_like(a)
    for scale,prob in [(0,.5),(2,.25),(-2,.25)]:
        obs=scale*a+noise;field=2*a*obs/v
        llr=np.logaddexp(field,-field)-np.log(2.)-2*a*a/v
        label=1 if scale else -1
        total+=prob*np.sum(weight*(1-np.logaddexp(0,-label*llr)/np.log(2.)),axis=0)
    return total


def check_geometry(seed):
    s,truth,_=frame(seed);m=s.model;use=np.asarray(m.keys,dtype=object)!=0
    # Positive-amplitude AWGN magnitude channels degrade monotonically in their amplitude.
    grid=np.linspace(m.amplitudes.min(),m.amplitudes.max(),129)
    val=folded_information(grid,s.noise_var,64);other=folded_information(grid,s.noise_var,96)
    assert np.max(np.abs(val-other))<5e-7 and np.all(np.diff(val)>=0)
    lo=[];hi=[]
    for start in range(0,m.p,128):
        a=m.amplitudes[start:start+128,use]
        idx=np.searchsorted(grid,a,side='left').clip(0,len(grid)-1)
        upper=val[idx].sum(1);lower=val[np.maximum(idx-1,0)].sum(1)
        hi.extend(upper);lo.extend(lower)
    pat={}
    for w in truth:pat.setdefault(w>>m.b,[]).append(w)
    exact=[]
    for p,words in pat.items():
        if len(words)!=2:continue
        delta=(words[0]^words[1])&((1<<m.b)-1);pivots={}
        for row in m.keys:
            row=int(row)
            if (row&delta).bit_count()%2==0:independent(row,pivots)
        exact.append(dict(p=p,rank=len(pivots),delta_zero=delta==0))
    return dict(seed=seed,patterns=m.p,lower_I_bits=min(lo),upper_I_bits=max(hi),max_bracket=max(np.asarray(hi)-lo),
                weakest_fano=(m.b-max(hi)-1)/np.log2(float((1<<m.b)-1)),ranks=exact)


if __name__=='__main__':
    seeds=(973002,973008,973055)
    rows=[check_geometry(s) for s in seeds]
    write(OUT/'collision'/'genie_bound.json',rows);print(rows)
