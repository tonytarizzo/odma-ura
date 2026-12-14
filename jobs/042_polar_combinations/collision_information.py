"""Single-use information of the exact equal-amplitude two-user Gaussian channel."""
from collections import Counter
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp

from frames import OUT,PANELS,frame,read,write
from collision import first_llr


def information(a,v,order):
    z,w=hermgauss(order);z=z[:,None]*np.sqrt(2*v);w=w[:,None]/np.sqrt(np.pi)
    sums=np.zeros(3)
    for x,y in ((1,1),(1,-1),(-1,1),(-1,-1)):
        obs=(x+y)*a+z;b=a*obs/v;k=a*a/(2*v)
        llr=first_llr(b,k);xor=np.logaddexp(2*b,-2*b)-np.log(2.)-4*k
        channel=np.stack([-(obs-sign*a)**2/(2*v) for sign in (2,0,0,-2)])
        joint=-(obs-(x+y)*a)**2/(2*v)-logsumexp(channel,axis=0)+np.log(4.)
        sums+=np.array([(w*(1-np.logaddexp(0,-x*llr)/np.log(2.))).sum(0).mean(),
                        (w*(1-np.logaddexp(0,-x*y*xor)/np.log(2.))).sum(0).mean(),
                        (w*joint/np.log(2.)).sum(0).mean()])/4
    return sums


if __name__=='__main__':
    selected=[];how=[]
    for seed in PANELS['development']:
        ref=read(OUT/'development'/f'prefix_{seed}.json')
        arm=read(OUT/'development'/f'frame_{seed}.json')['arms']['held_scan_rate']
        labels=Counter(ref['labels']);pat=Counter(w>>87 for w in ref['labels'])
        action=Counter(dict(arm['action']));missed=labels-action
        mp=Counter(w>>87 for w in missed.elements())
        pairs=[p for p,c in mp.items() if c==2 and pat[p]==2]
        if not pairs:continue
        s,_,_=frame(seed);m=s.model;use=np.array(m.keys,dtype=object)!=0
        h=100-sum(c for _,c in arm['fitted']);v=s.noise_var+(h-2)/m.n
        for p in pairs:
            a=m.amplitudes[p,use];hi=information(a,v,64);lo=information(a,v,48)
            np.testing.assert_allclose(hi,lo,atol=3e-7,rtol=1e-6)
            selected.append(hi);how.append(dict(seed=seed,pattern=p,h=h,information=hi.tolist()))
    values=np.asarray(selected)
    out=dict(labels=['one_user','xor','joint_pair'],conditional_rows=how,mean=values.mean(0).tolist(),
             single_rate=87/511,pair_rate=174/511)
    write(OUT/'collision'/'information.json',out);print(out)
