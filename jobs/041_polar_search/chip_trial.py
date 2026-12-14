"""Fixed native-round comparison and finite interference identity check."""
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

from chip import HeldChip
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'jobs/037_polar_tractable')]
from framework.polar_repetition_scl import RepetitionPolarCode
from rollback_frames import geometry,make_frame

ARMS=('original','uniform','held','wide')


def finite():
    pos=np.array([[0,2,4],[0,3,4],[1,2,4],[1,3,5]])
    a=np.arange(1,13).reshape(4,3)/12
    constant=np.array([True,False,False])
    raw=np.array([.7,-.2,.4,1.,-1,.1])
    for uniform in (False,True):
        model=HeldChip(pos,a,constant,6,raw,.2,3,uniform)
        for p in range(4):
            ref=[]
            for k,i in enumerate(pos[p]):
                probs=model.pi[:,i%8].copy()
                probs[p]=0;probs*=.75/probs.sum();probs[p]=.25
                atoms=[]
                for q in range(4):
                    idx=np.flatnonzero(pos[q]==i)
                    b=a[q,idx[0]] if len(idx) else 0.
                    signs=[1.] if len(idx) and constant[idx[0]] else [1.,-1.]
                    atoms.extend((b*s,probs[q]/len(signs)) for s in signs)
                allpairs=[(x+y,px*py) for x,px in atoms for y,py in atoms]
                mu=sum(x*v for x,v in allpairs);var=sum((x-mu)**2*v for x,v in allpairs)
                ref.append(2*a[p,k]*(raw[i]-mu)/(.2+var))
            np.testing.assert_allclose(ref,model.llr(p),atol=1e-12)
    return 24


def run(s,ranking,mode):
    begin=time.perf_counter();m=s.model
    code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,256 if mode=='wide' else 128)
    estimator=HeldChip(m.positions,m.amplitudes,np.array(m.keys,dtype=object)==0,m.n,s.y,s.noise_var,s.k,mode=='uniform') if mode in ('uniform','held') else None
    setup=time.perf_counter()-begin
    calls=[];tic=time.perf_counter()
    for p in ranking:
        x=estimator.llr(p) if estimator else 2*m.amplitudes[p]*s.y[m.positions[p]]/(s.noise_var+(s.k-1)/m.n)
        words,_=code.decode_list(x)
        calls.append([m.word(int(p),w) for w in words])
    return dict(calls=calls,setup=setup,search=time.perf_counter()-tic)


def main(directory):
    directory.mkdir(parents=True,exist_ok=False)
    checks=finite();rows=[]
    files=[Path(__file__),Path(__file__).with_name('chip.py'),Path(__file__).with_name('chip_design.md')]
    (directory/'freeze.json').write_text(json.dumps(dict(exact_checks=checks,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})))
    for i,seed in enumerate(range(7101,7113)):
        m,_=geometry(seed);s,labels=make_frame(m,seed,0)
        rank=np.argsort(-np.abs(s.y[m.positions]).sum(1),kind='stable')[:105]
        data={k:run(s,rank,k) for k in ARMS[i%4:]+ARMS[:i%4]}
        row=dict(seed=seed,truth=labels,patterns=rank.tolist(),data=data)
        (directory/f'frame_{seed}.json').write_text(json.dumps(row,separators=(',',':')))
        rows.append(row);print(seed,'complete',flush=True)
    wins=0;gains=[];novel=[];totals={k:Counter() for k in ARMS}
    for r in rows:
        truth=set(r['truth']);pools={}
        for arm,d in r['data'].items():
            first={v[0] for v in d['calls'] if v};full={w for v in d['calls'] for w in v};pools[arm]=(first,full)
            totals[arm].update(correct=len(first&truth),false=len(first-truth),bank_correct=len(full&truth),
                               bank_false=len(full-truth),setup=d['setup'],search=d['search'])
        gains.append(len(pools['held'][0]&truth)-len(pools['original'][0]&truth))
        novel.append(len((pools['held'][1]-pools['wide'][1])&truth))
    def seconds(k):return totals[k]['setup']+totals[k]['search']
    gate=sum(gains)>=4 and sum(g>0 for g in gains)>=2 and sum(gains)>max(gains) and sum(v>0 for v in novel)>=2 and seconds('held')<=2*seconds('wide')
    result=dict(totals=totals,gains=gains,novel=novel,gate=gate)
    (directory/'summary.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':
    main(Path(sys.argv[1]))
