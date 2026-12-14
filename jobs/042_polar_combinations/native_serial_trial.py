"""Enumerated serial nuisance law and fixed-queue blinded native search."""
from collections import Counter
import copy
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'jobs/037_polar_tractable')]
from frames import frame,write
from framework.polar_repetition_scl import RepetitionPolarCode
from framework.polar_tractable import PolarScenario
from native_serial import OnlineMoments,native


def finite():
    pos=np.array([[0,2,4],[0,1,3],[1,2,3],[0,1,4]])
    amp=np.array([[.3,.4,.7],[.2,.6,.4],[.7,.3,.5],[.4,.2,.9]])
    raw=np.array([.51,-.4,.35,-.1,.76]);noise=.21; fixed=np.array([1,0,0],bool)
    est=OnlineMoments(pos,amp,fixed,5,raw,noise,6);ref=est.pi.copy();known=set();checks=0
    for stage,accepted in enumerate([None,1,1,0,2,3]):
        if accepted is not None:
            est.identify(accepted);known.add(accepted);raw[pos[accepted]]-=amp[accepted]*np.array([1,1,-1])
        h=6-stage
        for p in range(4):
            llr=est.llr(p)
            for j,i in enumerate(pos[p]):
                locked=known|{p};other=set(range(4))-locked
                probs={q:1/4 for q in locked}
                denom=sum(ref[q,i%8] for q in other)
                probs.update({q:(1-len(locked)/4)*ref[q,i%8]/denom for q in other})
                atoms=[]
                for q,w in probs.items():
                    at=np.flatnonzero(pos[q]==i);a=amp[q,at[0]] if len(at) else 0.
                    atoms.extend((a if len(at) and fixed[at[0]] else sign*a,w/2) for sign in (-1,1))
                if h<=3:
                    sums=[(sum(s for s,_ in items),np.prod([w for _,w in items])) for items in itertools.product(atoms,repeat=h-1)]
                    avg=sum(s*w for s,w in sums);v=noise+sum((s-avg)**2*w for s,w in sums)
                else:
                    avg1=sum(s*w for s,w in atoms);avg=(h-1)*avg1;v=noise+(h-1)*sum((s-avg1)**2*w for s,w in atoms)
                np.testing.assert_allclose(2*amp[p,j]*(raw[i]-avg)/v,llr[j],rtol=1e-12,atol=1e-12);checks+=1
    return checks


def main():
    out=ROOT/'results/dec42_study/native/serial_first';out.mkdir(exist_ok=False,parents=True)
    files=[Path(__file__),Path(__file__).with_name('native_serial.py'),Path(__file__).with_name('native_serial_design.md')]
    write(out/'freeze.json',dict(finite=finite(),sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    rows=[]
    for seed in range(7101,7113):
        s,truth,_=frame(seed);m=copy.copy(s.model);m.code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
        obs=PolarScenario(m,s.y,s.k,s.noise_var,s.sampling)
        prior=json.loads((ROOT/f'results/dec35_search_study/chip/frame_{seed}.json').read_text())
        assert prior['truth']==truth
        arms={}
        for k in (('held','stale','online') if seed%2 else ('online','stale','held')):
            accepted,meta=native(obs,k,True)
            if k=='held': assert list(accepted)==[v[0] for v in prior['data']['held']['calls'] if v]
            arms[k]=dict(correct=len(set(accepted)&set(truth)),false=len(set(accepted)-set(truth)),calls=meta['calls'],
                         seconds=meta['seconds'],ids=sorted(accepted),bank=meta['valid_ids'])
        rows.append(arms);write(out/f'frame_{seed}.json',dict(seed=seed,arms=arms));print(seed,flush=True)
    def compare(k,base):
        d=[r[k]['correct']-r[base]['correct'] for r in rows]; f=[r[k]['false']-r[base]['false'] for r in rows]
        return dict(delta=sum(d),wins=sum(x>0 for x in d),leave_best=sum(d)-max(d),false=sum(f),per_frame=d)
    ds={k:compare(k,'held') for k in ('stale','online')}; extra=compare('online','stale')
    passes={k:d['delta']>=8 and d['wins']>=6 and d['leave_best']>0 and d['false']<=3 for k,d in ds.items()}
    prefer=extra['delta']>=4 and extra['wins']>=4 and extra['false']<=2
    choice=('online' if passes['online'] and (prefer or not passes['stale']) else 'stale' if passes['stale'] else None)
    res=dict(deltas=ds,extra=extra,passes=passes,selected=choice,
             totals={k:{v:sum(r[k][v] for r in rows) for v in ('correct','false','calls','seconds')} for k in rows[0]})
    write(out/'summary.json',res);print(res,flush=True)


if __name__=='__main__':main()
