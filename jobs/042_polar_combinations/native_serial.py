"""Online native SIC with sparse updates of the tagged nuisance law."""
from collections import Counter
import hashlib
import math
import time
import numpy as np

from framework.polar_held_interference import HeldResourceMoments
from framework.polar_tractable import Work
from native_model import conditional_update


class OnlineMoments(HeldResourceMoments):
    def __init__(self,*args):
        super().__init__(*args)
        self.known_mean=np.zeros_like(self.mean)
        self.known_energy=np.zeros_like(self.energy)
        self.known=set()

    def identify(self,p):
        self.h-=1
        if p in self.known:
            return
        at,a=self.pos[p],self.amp[p]
        w=self.pi[p,at%8]
        self.energy[at]-=w*a**2
        self.mean[at]-=w*a*self.constant
        self.known_energy[at]+=a**2
        self.known_mean[at]+=a*self.constant
        self.sums-=self.pi[p]
        self.known.add(p)

    def llr(self,p):
        if not self.known:
            return super().llr(p)
        at,a=self.pos[p],self.amp[p]
        if self.h==1:
            return 2*a*self.raw[at]/self.noise
        g=at%8
        extra=int(p not in self.known)
        w=extra*self.pi[p,g]
        restricted=len(self.known)+extra
        if restricted==self.P:
            other=np.zeros(len(at))
        else:
            other=(1-restricted/self.P)/(self.sums[g]-w)
        mean=(self.known_mean[at]+extra*a*self.constant)/self.P+other*(self.mean[at]-w*a*self.constant)
        second=(self.known_energy[at]+extra*a**2)/self.P+other*(self.energy[at]-w*a**2)
        variance=self.noise+(self.h-1)*(second-mean**2)
        if np.any(variance<self.noise-1e-13):
            raise ArithmeticError("Invalid sparse update of tagged nuisance power")
        return 2*a*(self.raw[at]-(self.h-1)*mean)/variance


def native(s,kind,first_only=False):
    start=time.perf_counter();m=s.model
    r=s.y.copy(); accepted={}; valid_ids=set(); work=Work(m); rounds=[];calls=0; high_rounds=0; first_words=[]
    constant=np.array(m.keys,dtype=object)==0
    for step in range(1 if first_only else 30):
        h=s.k-len(accepted)
        if h==0:break
        density=m.code.n/m.n
        high=h>1 and (density==1 or -(h-1)*math.log1p(-density)>=math.log(2.))
        high_rounds+=int(high)
        moments=None
        if high:
            factory=OnlineMoments if kind=='online' else HeldResourceMoments
            moments=factory(m.positions,m.amplitudes,constant,m.n,r,s.noise_var,h)
        serial=high and kind in ('online','stale')
        if high and kind in ('rank','update','both'):
            scores=conditional_update(moments,update=kind in ('both','update'))
            queue=np.argsort(-scores,kind='stable')[:h+5] if kind!='update' else work.patterns(r,h+5)
        else:queue=work.patterns(r,h+5)
        current=[]
        for p in queue:
            a=m.amplitudes[p];at=m.positions[p]
            llr=moments.llr(p) if high else 2*a*r[at]/(s.noise_var+(h-1)/m.n)
            words,_=m.code.decode_list(llr)
            calls+=1
            valid=[m.word(p,u) for u in words]
            valid_ids.update(valid)
            if valid and valid[0] not in accepted:
                w=valid[0];accepted[w]=step;current.append(w)
                if serial:
                    p0,values=m.symbols(w)
                    r[m.positions[p0]]-=values
                    if kind=='online':moments.identify(p0)
                if len(accepted)==s.k:break
        if step==0:first_words=current.copy()
        rounds.append(len(current))
        if not current:break
        if not serial:
            for w in current:
                p,values=m.symbols(w);r[m.positions[p]]-=values
    return accepted, dict(calls=calls,rounds=rounds,held_rounds=high_rounds,first_words=first_words,seconds=time.perf_counter()-start,
                          valid_ids=sorted(valid_ids),residual_sha256=hashlib.sha256(r.tobytes()).hexdigest())
