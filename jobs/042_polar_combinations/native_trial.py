"""Prospective first-round comparison and physical identities."""
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'jobs/037_polar_tractable')]
from native_model import HeldResourceMoments, conditional_update, folded_terms, scalar_scores
from framework.polar_repetition_scl import RepetitionPolarCode
from rollback_frames import geometry, make_frame

ARMS=('held','scalar','rank','update','both')


def finite():
    pos=np.array([[0,2,4],[0,1,3],[1,2,3],[0,1,4]])
    amp=np.array([[.3,.4,.7],[.2,.6,.4],[.7,.3,.5],[.4,.2,.9]])
    raw=np.array([.51,-.4,.35,-.1,.76]); noise=.21; constant=np.array([1,0,0],bool); h=3
    est=HeldResourceMoments(pos,amp,constant,5,raw,noise,h)
    rank=conditional_update(est,update=False)
    checks=0
    for p in range(len(pos)):
        reference=0.
        for j,i in enumerate(pos[p]):
            pi=est.pi[:,i%8].copy(); pi[p]=0.; pi*=3/(4*pi.sum()); pi[p]=.25
            atoms=[]
            for q in range(len(pos)):
                at=np.flatnonzero(pos[q]==i)
                a=amp[q,at[0]] if len(at) else 0.
                atoms.extend([(a if len(at) and constant[at[0]] else sign*a,pi[q]/2) for sign in (-1,1)])
            nuisance=[(x+y,px*py) for (x,px),(y,py) in itertools.product(atoms,repeat=2)]
            mean=sum(x*px for x,px in nuisance); variance=noise+sum((x-mean)**2*px for x,px in nuisance)
            a=amp[p,j]; z=raw[i]-mean
            magnitude=np.array([z]) if constant[j] else np.array([abs(z),-abs(z)])
            # This holds for each target sign, including a sign shared across several chips.
            for sign in ((1,) if constant[j] else (1,-1)):
                direct=np.log(np.exp(-.5*(magnitude-sign*a)**2/variance).sum()/np.exp(-.5*magnitude**2/variance).sum())
                if sign==1: reference+=direct
                expected=float(folded_terms(np.array([[a*z/variance]]),np.array([[a*a/(2*variance)]]),constant[j:j+1])[0,0])
                np.testing.assert_allclose(direct,expected,rtol=1e-13,atol=1e-13); checks+=1
        np.testing.assert_allclose(rank[p],reference,atol=1e-12);checks+=1
    conditional_update(est)
    ref_energy=np.zeros(5);ref_mean=np.zeros(5)
    for p in range(len(pos)):
        for j,i in enumerate(pos[p]):
            ref_energy[i]+=est.pi[p,i%8]*amp[p,j]**2
            ref_mean[i]+=est.pi[p,i%8]*amp[p,j]*constant[j]
    np.testing.assert_allclose(ref_energy,est.energy,atol=1e-13);np.testing.assert_allclose(ref_mean,est.mean,atol=1e-13)
    return checks+2


def first(s,labels,name):
    t=time.perf_counter()
    m=s.model; constant=np.asarray(m.keys,dtype=object)==0
    est=HeldResourceMoments(m.positions,m.amplitudes,constant,m.n,s.y,s.noise_var,s.k)
    if name=='scalar':
        scores=scalar_scores(s)
    elif name in ('rank','update','both'):
        scores=conditional_update(est,update=name in ('update','both'))
    if name in ('held','update'):
        scores=np.abs(s.y[m.positions]).sum(1)
    rank=np.argsort(-scores,kind='stable')[:s.k+5]
    setup=time.perf_counter()-t
    code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
    selected=[]; bank=set()
    for pattern in rank:
        words,_=code.decode_list(est.llr(pattern))
        w=[int(m.word(pattern,payload)) for payload in words]
        bank.update(w)
        if w: selected.append(w[0])
    truth=set(labels)
    return dict(correct=len(set(selected)&truth),false=len(set(selected)-truth),bank_correct=len(bank&truth),
                active=len(set(w>>m.b for w in truth)&set(rank)),calls=len(rank),seconds=time.perf_counter()-t,setup=setup)


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    files=[Path(__file__),Path(__file__).with_name('native_design.md'),Path(__file__).with_name('native_model.py')]
    (out/'freeze.json').write_text(json.dumps(dict(finite=finite(),sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})))
    rows=[]
    for i,seed in enumerate(range(7101,7113)):
        m,_=geometry(seed); s,labels=make_frame(m,seed,0)
        arms={a:first(s,labels,a) for a in ARMS[i%5:]+ARMS[:i%5]}
        row=dict(seed=seed,arms=arms); rows.append(row)
        (out/f'frame_{seed}.json').write_text(json.dumps(row))
        print(seed,flush=True)
    totals={k:dict(sum((Counter(r['arms'][k]) for r in rows),Counter())) for k in ARMS}
    deltas={k:[r['arms'][k]['correct']-r['arms']['held']['correct'] for r in rows] for k in ARMS}
    passes={k:sum(ds)>=8 and sum(v>0 for v in ds)>=6 and sum(ds)-max(ds)>0 and totals[k]['false']<=totals['held']['false']+3 for k,ds in deltas.items()}
    chose='both' if passes['both'] else max((k for k in ('rank','update') if passes[k] and totals[k]['correct']>=totals['both']['correct']),key=lambda k:totals[k]['correct'],default=None)
    result=dict(totals=totals,deltas=deltas,passes=passes,selected=chose)
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':main(Path(sys.argv[1]))
