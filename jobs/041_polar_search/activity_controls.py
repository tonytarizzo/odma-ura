"""Simpler ODMA occupancy estimates using ordinary magnitude or all observed samples."""
import argparse
from collections import Counter
import functools
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from scipy.special import expit

import chip_receiver
from chip_trial import HeldChip, RepetitionPolarCode, geometry, make_frame, run
from waterfall_trial import channel


class GlobalActivity(HeldChip):
    def __init__(self, pos, amp, constant, n, raw, noise, h, *, kind):
        self.pos,self.amp,self.constant,self.n = pos,amp,constant,n
        self.raw,self.noise,self.h,self.P = raw,noise,h,len(pos)
        if kind=='hard':
            if h<2 or self.P<2:
                raise ValueError('Need at least one possible other placement')
            scores = np.abs(raw[pos]).sum(axis=1)
            weight = np.zeros(self.P)
            weight[np.argsort(-scores,kind='stable')[:h]] = 1.
        elif kind=='global':
            variance = noise+(h-1)/n
            field = amp*raw[pos]/variance
            terms = np.logaddexp(field,-field)-np.log(2.)
            terms[:,constant] = field[:,constant]
            score = (terms-amp**2/(2*variance)).sum(axis=1)
            expected = -self.P*np.expm1(h*np.log1p(-1/self.P))
            lo,hi = -np.max(score)-60.,-np.min(score)+60.
            for _ in range(50):
                mid = (lo+hi)*.5
                if expit(score+mid).sum()<expected:
                    lo=mid
                else:
                    hi=mid
            weight = expit(score+(lo+hi)*.5)
            np.testing.assert_allclose(weight.sum(),expected,atol=1e-8,rtol=0)
        else:
            raise ValueError('Unknown activity control')
        self.pi = np.broadcast_to(weight[:,None],(self.P,8))
        self.sums = np.full(8,weight.sum())
        self.energy = np.bincount(pos.ravel(),weights=(weight[:,None]*amp**2).ravel(),minlength=n)
        self.mean = np.bincount(pos[:,constant].ravel(),weights=(weight[:,None]*amp[:,constant]).ravel(),minlength=n)


def first(out, source):
    out.mkdir(exist_ok=False)
    arms=('original','held','global','hard')
    rows=[]
    for j,seed in enumerate(range(7101,7113)):
        ref=json.loads((source/f'frame_{seed}.json').read_bytes())
        m,_=geometry(seed)
        s, labels=make_frame(m,seed,0)
        truth=set(labels)
        ranking=np.array(ref['patterns'])
        assert labels==ref['truth']
        row={}
        for k in arms[j%4:]+arms[:j%4]:
            tic=time.perf_counter()
            if k in ('original','held'):
                calls=run(s,ranking,k)['calls']
                assert calls==ref['data'][k]['calls']
            else:
                model=GlobalActivity(m.positions,m.amplitudes,np.array(m.keys,dtype=object)==0,m.n,s.y,s.noise_var,s.k,kind=k)
                code=RepetitionPolarCode(m.b,m.code.n,m.code.crc_bits,128)
                calls=[]
                for p in ranking:
                    payloads,_=code.decode_list(model.llr(p))
                    calls.append([m.word(p,v) for v in payloads])
            seconds=time.perf_counter()-tic
            choices={v[0] for v in calls if v}
            all_ids={v for block in calls for v in block}
            row[k]=dict(correct=len(choices&truth),false=len(choices-truth),bank=len(all_ids&truth),seconds=seconds)
        rows.append(row)
    totals={k:sum((Counter(r[k]) for r in rows),Counter()) for k in arms}
    selected=max(('hard','global'),key=lambda k:(totals[k]['correct'],-totals[k]['false']))
    differences={k:[r['held']['correct']-r[k]['correct'] for r in rows] for k in ('hard','global')}
    specific=all(sum(d)>=8 and sum(x>0 for x in d)>=7 and totals['held']['false']<=totals[k]['false']+3 for k,d in differences.items())
    result=dict(totals=totals,selected=selected,differences=differences,specific=specific,rows=rows)
    (out/'selection.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!='rows'},flush=True)


def whole(out,source,selection):
    out.mkdir(exist_ok=False)
    kind=json.loads(selection.read_bytes())['selected']
    receipt=json.loads((source/'freeze.json').read_bytes())
    (out/'freeze.json').write_text(json.dumps(dict(seeds=receipt['seeds'],kind=kind,source=receipt['sources'],
        choice_sha256=hashlib.sha256(selection.read_bytes()).hexdigest()),indent=2))
    for seed in receipt['seeds']:
        tic=time.perf_counter()
        m,_=geometry(seed)
        g=time.perf_counter()-tic
        s,labels=channel(m,seed,0,receipt.get('ebn0_db',.5))
        y=hashlib.sha256(s.y.tobytes()).hexdigest()
        tic=time.perf_counter()
        with patch.object(chip_receiver,'HeldChip',functools.partial(GlobalActivity,kind=kind)):
            counts,meta=chip_receiver.run(s)
        wall=time.perf_counter()-tic
        assert meta['complete'] and set(counts)<=set(meta['bank']) and sum(counts.values())<=s.k
        truth=Counter(labels)
        row=dict(seed=seed,y=y,labels=labels,action=sorted(counts.items()),misses=(truth-Counter(counts)).total(),
                 false=(Counter(counts)-truth).total(),wall=wall,geometry_seconds=g,native_calls=meta['native']['calls'])
        (out/f'frame_{seed}.json').write_text(json.dumps(row,separators=(',',':')))
        print(seed,'complete',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('first','whole'))
    ap.add_argument('out',type=Path)
    ap.add_argument('source',type=Path)
    ap.add_argument('--selection',type=Path)
    a=ap.parse_args()
    if a.mode=='first':
        first(a.out,a.source)
    else:
        whole(a.out,a.source,a.selection)
