"""Within-round SIC on a frozen tag-conditioned activity queue."""
import hashlib
import math
import time

import numpy as np

from framework.polar_tractable import Work
from native_serial import OnlineMoments
from native_model import conditional_update


def native(s, first_only=False):
    start=time.perf_counter()
    model=s.model; residual=s.y.copy(); accepted={}; discovered=set(); rounds=[];first_words=[]; queries=0; weighted_rounds=0
    constant=np.array(model.keys,dtype=object)==0
    work=Work(model)
    for step in range(1 if first_only else 30):
        h=s.k-len(accepted)
        if h==0:break
        density=model.code.n/model.n
        weighted=h>1 and (density==1 or -(h-1)*math.log1p(-density)>=math.log(2.))
        if weighted:
            moments=OnlineMoments(model.positions,model.amplitudes,constant,model.n,residual,s.noise_var,h)
            scores=conditional_update(moments)
            queue=np.argsort(-scores,kind='stable')[:h+5]
            weighted_rounds+=1
        else:queue=work.patterns(residual,h+5)
        current=[]
        for p in queue:
            llr=moments.llr(p) if weighted else 2*model.amplitudes[p]*residual[model.positions[p]]/(s.noise_var+(h-1)/model.n)
            payloads,_=model.code.decode_list(llr);queries+=1
            legal=[model.word(p,u) for u in payloads];discovered.update(legal)
            if legal and legal[0] not in accepted:
                w=legal[0];accepted[w]=step;current.append(w)
                if weighted:
                    pos,x=model.symbols(w);residual[model.positions[pos]]-=x;moments.identify(pos)
                if len(accepted)==s.k:break
        if step==0:first_words=current.copy()
        rounds.append(len(current))
        if not current:break
        if not weighted:
            for w in current:
                p,x=model.symbols(w);residual[model.positions[p]]-=x
    return accepted,dict(calls=queries,rounds=rounds,held_rounds=weighted_rounds,seconds=time.perf_counter()-start,
                         valid_ids=sorted(discovered),residual_sha256=hashlib.sha256(residual.tobytes()).hexdigest(),first_words=first_words)
