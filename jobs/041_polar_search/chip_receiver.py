"""DEC-35 terminal magnitude with held-resource chip moments in high-collision native rounds."""
from collections import Counter
import hashlib
import math
import time
from unittest.mock import patch

import numpy as np

from chip_trial import HeldChip, ROOT
from baselines.polar import PolarCode
from framework.polar_tractable import Work
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_terminal_query import run as incumbent
import rollback_frames


def high_collision(h,model):
    return -(h-1)*math.log1p(-model.code.n/model.n)>=math.log(2.)


def native(s,mode):
    start=time.perf_counter()
    m=s.model; residual=s.y.copy();accepted={};valid_ids=set();rounds=[];calls=0;history=[]
    work=Work(m);wide=None
    c=np.array(m.keys,dtype=object)==0
    for step in range(30):
        h=s.k-len(accepted)
        if h==0:break
        high=high_collision(h,m); model=None;code=m.code
        tick=time.perf_counter()
        if high and mode=='held':
            model=HeldChip(m.positions,m.amplitudes,c,m.n,residual,s.noise_var,h)
        if high and mode=='wide':
            if wide is None:wide=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,256)
            code=wide
        setup=time.perf_counter()-tick
        chosen=[]
        t=time.perf_counter()
        for p in work.patterns(residual,h+5):
            x=model.llr(p) if model else 2*m.amplitudes[p]*residual[m.positions[p]]/(s.noise_var+(h-1)/m.n)
            words,_=code.decode_list(x); calls+=1
            valid=[m.word(p,v) for v in words]; valid_ids.update(valid)
            if valid and valid[0] not in accepted:
                accepted[valid[0]]=step;chosen.append(valid[0])
                if len(accepted)==s.k:break
        history.append(dict(h=h,high=high,setup=setup,query_and_scan=time.perf_counter()-t))
        rounds.append(len(chosen))
        if not chosen:break
        for w in chosen:
            p,y=m.symbols(w);residual[m.positions[p]]-=y
    return accepted,dict(calls=calls,rounds=rounds,seconds=time.perf_counter()-start,valid_ids=sorted(valid_ids),
        residual_sha256=hashlib.sha256(residual.tobytes()).hexdigest(),study_rounds=history,study_accepted=list(accepted))


def run(scenario,*,mode='held'):
    if mode not in ('held','wide','ordinary'):
        raise ValueError('Unknown native demapper')
    if type(scenario.model.code) is not PolarCode or scenario.model.code.list_size!=128:
        raise ValueError('Require the original 128-list scenario')
    # The published DEC-35 resolves this native entry at call time. Processes, not threads, run independent pairs.
    previous=rollback_frames.native
    if mode=='ordinary':
        def observed(s):
            accepted,meta=previous(s)
            return accepted,{**meta,'study_accepted':list(accepted)}
    else:
        def observed(s):return native(s,mode)
    with patch.object(rollback_frames,'native',observed):
        action,meta=incumbent(scenario,selector='magnitude')
    return action,{**meta,'native_demapper':mode}
