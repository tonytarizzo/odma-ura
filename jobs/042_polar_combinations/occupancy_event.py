"""Remove a copy after observing a placement event, preserving induced count variance."""
from itertools import product
import math
import sys
import time

import numpy as np
from scipy.stats import binom

from frames import OUT,frame,read,write
from framework.polar_conditional_serial import update
from framework.polar_serial_repair import SerialMoments
from framework.polar_repetition_scl import RepetitionPolarCode


def extra_law(h,P,activity):
    if not activity:return (h-1)/P,(h-1)/P*(1-1/P)
    j=np.arange(h);weights=binom.pmf(j+1,h,1/P);weights/=weights.sum()
    mean=j@weights
    return mean,((j-mean)**2)@weights


def mv(h,j,varj,mp,ep,mo,eo):
    mean=j*mp+(h-1-j)*mo
    variance=j*(ep-mp**2)+(h-1-j)*(eo-mo**2)+varj*(mp-mo)**2
    return mean,variance


def llr(m,p,activity):
    assert p not in m.identified
    at=m.pos[p];amp=m.amp[p];g=at%8;weight=m.pi[p,g];P=m.P
    soft=(1-(len(m.identified)+1)/P)/(m.sums[g]-weight)
    mo=(m.known_mean[at]/P+soft*(m.mean[at]-weight*amp*m.constant))/(1-1/P)
    eo=(m.known_energy[at]/P+soft*(m.energy[at]-weight*amp**2))/(1-1/P)
    j,varj=extra_law(m.h,P,activity)
    mean,v=mv(m.h,j,varj,amp*m.constant,amp**2,mo,eo)
    return 2*amp*(m.raw[at]-mean)/(m.noise+v)


def finite():
    for P in (2,3):
        for h in (2,3,4):
            # p has a deterministic positive chip. Every other placement has an independent fair sign.
            seq=list(product(range(P),repeat=h));j=[v.count(0)-1 for v in seq if 0 in v]
            avg,var=extra_law(h,P,True)
            np.testing.assert_allclose([avg,var],[np.mean(j),np.var(j)],atol=1e-13)
            m,v=mv(h,avg,var,.4,.16,0.,.49)
            mean=second=0.
            for u in j:
                k=h-1-u;z=np.array([.4*u+.7*sum(s) for s in product((-1,1),repeat=k)])
                mean+=np.mean(z)/len(j);second+=np.mean(z*z)/len(j)
            np.testing.assert_allclose([m,v],[mean,second-mean*mean],atol=1e-12)
    print('six exhaustively enumerated occurrence counts and physical mixture moments')


def run(seed):
    s,truth,g=frame(seed);m=s.model;code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
    fixed=np.asarray(m.keys,dtype=object)==0;out={}
    for key in ('event','tag') if seed%2 else ('tag','event'):
        t=time.perf_counter();r=s.y.copy();mom=SerialMoments(m.positions,m.amplitudes,fixed,m.n,r,s.noise_var,s.k)
        queue=np.argsort(-update(mom),kind='stable')[:s.k+5];accepted={};peak=0.;delta=0.;lists=[]
        for p in queue:
            tag=mom.llr(p);test=llr(mom,p,key=='event')
            if key=='tag':np.testing.assert_allclose(tag,test,atol=1e-10,rtol=1e-10)
            else:
                peak=max(peak,float(np.max(abs(test-tag))));delta+=float(np.mean(abs(test-tag)))
            ids=[m.word(p,a) for a in code.decode_list(tag if key=='tag' else test)[0]];lists.append(ids)
            if ids and ids[0] not in accepted:
                w=ids[0];accepted[w]=1;_,x=m.symbols(w);r[m.positions[p]]-=x;mom.identify(int(p))
        out[key]=dict(correct=len(set(accepted)&set(truth)),false=len(set(accepted)-set(truth)),calls=len(queue),
                      seconds=time.perf_counter()-t,peak=peak,mean_change=delta/len(queue),lists=lists)
    historical=read(OUT/'native/combined_first'/f'frame_{seed}.json')['arms']['combined']
    for k in ('correct','false','calls'):assert historical[k]==out['tag'][k]
    return dict(seed=seed,arms=out)


if __name__=='__main__':
    if sys.argv[1]=='finite':finite()
    else:
        root=OUT/'occupancy_event';root.mkdir(exist_ok=True)
        for seed in range(7101,7113):
            write(root/f'{seed}.json',run(seed));print(seed,flush=True)
