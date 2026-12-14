"""Complete unconditional raw/weak counterparts to the already measured always-paid challenge."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from provisional import CountBank,PolarCode,added,plain,strongest,support_completion
from provisional_trial import BASE,geometry,hp,input_snapshot,make_frame,measure

def read(p):return json.loads(p.read_bytes())


def added_stage(s,meta,prior,wmode):
    tick=time.perf_counter()
    bank=CountBank(s,meta['bank']);a=Counter(dict(meta['cancellation_action']));m=s.model;h=s.k-a.total()
    r=s.y-bank.matrix@bank.vector(a)
    if wmode=='raw':
        skip=meta['terminal_query']['pattern'] if meta['terminal_query'] and a==Counter(dict(prior)) else None
        p=strongest(m,r,skip)
        llr=plain(s,r,p,h)
        w=None
    else:
        w=min(a,key=lambda w:(float(r[bank.atoms[w][0]]@bank.atoms[w][1]),w))
        p=m.split(w)[0];ix,phi=bank.atoms[w]
        llr=2*m.amplitudes[p]*(r[ix]+phi)/(s.noise_var+h/m.n)
    code=PolarCode(m.b,m.code.n,m.code.crc_bits,4096);assert np.array_equal(code.information,m.code.information)
    payload,metric=code.decode_list(llr)
    ids=[m.word(p,b) for b in payload]
    fit=added(bank,a,ids)
    out,completion=support_completion(s,fit,bank.words)
    return dict(out),dict(bank=bank.words,ids=ids,list_metrics=metric.tolist(),pattern=p,target=w,fit=sorted(fit.items()),
                          completion=completion,seconds=time.perf_counter()-tick)


def panel(root,name):
    source=root/('rate_'+name)
    records=sorted(source.glob('frame_*.json'));assert len(records)==128
    dest=root/('paid_'+name);dest.mkdir(exist_ok=False)
    (dest/'freeze.json').write_text(json.dumps(dict(driver=hp(Path(__file__)),design=hp(Path(__file__).with_name('provisional_paid_controls.md')),
              reused_summary=hp(source/'summary.json'))))
    rows=[]
    for fi in records:
        old=read(fi);seed=old['seed']
        if name=='development':
            bp=BASE/'count_growth/main'/fi.name;b=read(bp);prior=b['arms']['count_growth'];t=read(BASE/'algebra/folded_terminal/main'/fi.name)
        else:
            bp=BASE/'paper_position/terminal_local/main'/fi.name;b=read(bp);prior=b['baseline'];t=b
        assert hp(bp)==old['archived_input']
        mag=t['arms']['magnitude']['trace'] if t['eligible'] else None
        meta=dict(bank=sorted(set(prior['bank']).union(mag['query_ids'] if mag else [])),
                  terminal_query=mag,cancellation_action=mag['cancellation'] if mag else prior['cancellation_action'])
        m,_=geometry(seed);s,labels=make_frame(m,seed,0);truth=Counter(labels)
        assert labels==b['labels'] and input_snapshot(s)==b['input_snapshot']
        row=dict(seed=seed,h=old['h'],pre_h=old['pre_h'],trigger=old['gated']['trace']['issued'],source=hp(fi))
        for arm in ('always','incumbent','gated'):
            row[arm]={k:old[arm][k] for k in ('matched','misses','false','floor','action')}
        for arm in (('raw','weak') if seed%2 else ('weak','raw')):
            if meta['cancellation_action']:
                out,extra=added_stage(s,meta,prior['cancellation_action'],arm)
                row[arm]=dict(**measure(out,extra['bank'],truth),issued=True,trace=extra)
                if row['trigger']:
                    orig=old[arm]['trace']
                    assert dict(old[arm]['action'])==out and all(orig[k]==extra[k] for k in ('bank','ids','list_metrics','pattern','target'))
                    assert dict(orig['fit'])==dict(extra['fit'])
            else:row[arm]=dict(**row['incumbent'],issued=False,trace=dict(seconds=0.))
        rows.append(row);(dest/fi.name).write_text(json.dumps(row))
    totals={a:{k:sum(r[a][k] for r in rows) for k in ('misses','false','floor')} for a in ('incumbent','gated','always','raw','weak')}
    compare={}
    for a in ('incumbent','raw','weak'):
        diff=[r[a]['misses']-r['always']['misses'] for r in rows]
        compare[a]=dict(saved=sum(diff),wins=sum(d>0 for d in diff),losses=sum(d<0 for d in diff),
                        leave_best=sum(diff)-max([0]+diff),extra_false=totals['always']['false']-totals[a]['false'])
    seconds={a:sum(r[a]['trace']['seconds'] for r in rows) for a in ('raw','weak')}
    result=dict(frames=len(rows),totals=totals,unconditional_signed_vs=compare,additional_seconds=seconds,
                calls={a:sum(r[a]['issued'] for r in rows) for a in ('raw','weak')})
    (dest/'summary.json').write_text(json.dumps(result,indent=2));print(name,result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    args=p.parse_args()
    for name in ('development','disjoint'):panel(args.root,name)
