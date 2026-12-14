"""Conditional two-pattern SCL using the companion's disjoint private samples."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'jobs/037_polar_tractable')]
from baselines.polar import PolarCode, polar_transform
from framework.polar_tractable import integer
from rollback_frames import geometry, make_frame
from diagnose_exterior_magnitude import source_path, historical_contexts

PROFILE=ROOT/'results/polar_dec35_exploration_2026-11-11/exterior_magnitude/profile.json'


def mixture(y,a,b,v,prob):
    # The shared log-density constants cancel in the bit odds, even for deterministic nuisance signs.
    plus,minus=2*b*(y-a)/v,2*b*(y+a)/v
    def term(z):
        with np.errstate(divide='ignore'):
            return np.logaddexp(np.log(prob)+z/2,np.log1p(-prob)-z/2)
    return 2*a*y/v+term(plus)-term(minus)


def finite():
    rng=np.random.default_rng(254334)
    for prob in [0.,1.,.03,.48,.7]:
        a,b,v=rng.uniform(.1,2,3); y=rng.normal(size=16)
        def density(s):
            return sum(p*np.exp(-(y-s*a-t*b)**2/(2*v)) for p,t in [(prob,1),(1-prob,-1)])
        np.testing.assert_allclose(mixture(y,a,b,v,prob),np.log(density(1)/density(-1)),atol=1e-12)
    test=PolarCode(4,8,0,16); private=rng.normal(size=8); private[[1,3]]=0
    data,pm=test.decode_list(private)
    w=test.encode(data)
    prob=(np.exp(-pm-logsumexp(-pm))[:,None]*(1-w)).sum(0)
    direct=-np.logaddexp(0,-(1.-2.*w)*private).sum(1)
    np.testing.assert_allclose(prob,(np.exp(direct-logsumexp(direct))[:,None]*(1-w)).sum(0),atol=1e-12)


def run():
    finite()
    prof=json.loads(PROFILE.read_bytes())
    units={}
    for row in prof['targets']:
        if row['status']=='complete_bank_counts_correct':
            units.setdefault(row['unique_target'],row)
    assert len(units)==22
    groups=defaultdict(list)
    for r in units.values(): groups[r['seed']].append(r)
    results=[]
    for seed,rows in groups.items():
        model,_=geometry(seed); s,labels=make_frame(model,seed,0)
        saved=json.loads(source_path(seed).read_bytes())
        assert labels==saved['labels'] and hashlib.sha256(s.y.tobytes()).hexdigest()==saved['y_sha256']
        ctx={v['query']:v for v in historical_contexts(s,saved)[0]}
        inner=PolarCode(103,512,0,128)
        assert np.array_equal(inner.information,model.code.information)
        for row in rows:
            target=row['target']; p,t=model.symbols(target); comp=row['observer']['companion']; q,b=model.symbols(comp)
            v=s.noise_var; pat=model.positions[p]; other=model.positions[q]; a=model.amplitudes[p]; amp=model.amplitudes[q]
            context=ctx[row['query']]; raw=context['global_raw']
            assert context['pattern']==p and p==row['pattern']
            # Subtracting the two remaining true words must leave precisely this frame's physical noise.
            diff=raw.copy();diff[pat]-=t;diff[other]-=b
            noise=s.y.copy()
            for msg in labels:
                pp,w=model.symbols(msg);noise[model.positions[pp]]-=w
            np.testing.assert_allclose(diff,noise,rtol=0,atol=1e-14)
            if p==q:
                results.append(dict(seed=seed,target=target,same_pattern=True));continue
            _,i,j=np.intersect1d(pat,other,assume_unique=True,return_indices=True)
            start=time.perf_counter()
            private=2*amp*raw[other]/v;private[j]=0
            bits,pm=inner.decode_list(private)
            u=np.zeros((len(bits),512),np.uint8);u[:,inner.information]=bits
            signs=polar_transform(u)[:,j]
            weight=np.exp(-pm-logsumexp(-pm)); weight/=weight.sum()
            prob=np.clip(weight@(1-signs),0.,1.)
            preparation=time.perf_counter()-start
            bare=2*a*raw[pat]/v
            fixed=bare.copy();fixed[i]-=2*a[i]*b[j]/v
            laws=dict(gaussian=context['gaussian'],bare=bare,oracle=fixed)
            for name,m in [('position',np.where(np.asarray(model.keys,dtype=object)[j]==0,1.,.5)),('private',prob)]:
                laws[name]=bare.copy();laws[name][i]=mixture(raw[pat][i],a[i],amp[j],v,m)
            ids={}; times={}
            for name,llr in laws.items():
                start=time.perf_counter()
                words,_=model.code.decode_list(llr)
                ids[name]=[(p<<87)|integer(w) for w in words]
                times[name]=time.perf_counter()-start
            assert (target in ids['gaussian'])==row['saved_list_membership']['gaussian128']
            results.append(dict(seed=seed,target=target,companion=comp,query=row['query'],intersection=len(i),ids=ids,
                hits={k:target in v for k,v in ids.items()}|{'wide':row['saved_list_membership']['gaussian512']},
                private_seconds=preparation,target_seconds=times,private_sign_brier=float(np.mean((prob-(b[j]>0))**2))))
    return dict(profile_sha256=hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        design_sha256=hashlib.sha256(Path(__file__).with_name('overlap_design.md').read_bytes()).hexdigest(), rows=results)


if __name__=='__main__':
    with Path(sys.argv[1]).open('x') as f:
        json.dump(run(),f,indent=2,allow_nan=False)
