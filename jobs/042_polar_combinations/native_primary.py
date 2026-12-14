"""Blinded native nomination, complete A/B arms and the always-paid occupied comparator."""
import argparse
from functools import partial
import hashlib
from pathlib import Path
import time

from frames import OUT,ROOT,PANELS,counts,digest,frame,read,write
from framework.polar_serial_repair import prefix as public_prefix
from framework.polar_signed_restoration import finish as always
from framework.polar_rate_challenge import finish as rate
from framework.polar_terminal_scan import finish as scan
from framework.polar_two_raw import finish as two
from queue42 import native as dynamic


def nominate():
    rows=[read(OUT/'folded'/'dev'/f'{s}.json')['arms'] for s in range(7113,7129)]
    def comparison(arm,k):
        d=[r[k]['misses']-r[arm]['misses'] for r in rows]
        false=sum(r[arm]['false']-r[k]['false'] for r in rows)
        ratio=sum(r[arm]['geometry']+r[arm]['seconds'] for r in rows)/sum(r[k]['geometry']+r[k]['seconds'] for r in rows)
        calls=sum(r[arm]['calls'] for r in rows)/sum(r[k]['calls'] for r in rows)
        acc=sum(d)>0 and sum(v>0 for v in d)>=2 and sum(d)-max(0,*d)>0 and false<=sum(d) and ratio<=2
        eff=sum(d)>=0 and false<=0 and min(d)>=-2 and calls<=.85 and ratio<=.92
        return dict(saved=sum(d),false_added=false,allin_ratio=ratio,call_ratio=calls,wins=sum(v>0 for v in d),
                    leave_best=sum(d)-max(0,*d),passes=acc or eff)
    info={k:comparison('folded',k) for k in ('fixed','dynamic')}
    dynamic_rows=[read(OUT/'queue'/'dev'/f'{s}.json')['arms'] for s in range(7113,7129)]
    # The standalone refreshed-magnitude policy failed its predeclared complete comparison.
    assert sum(r['dynamic']['misses'] for r in dynamic_rows)>sum(r['fixed']['misses'] for r in dynamic_rows)
    eligible=['online']
    if all(v['passes'] for v in info.values()):eligible.append('folded')
    records={'folded':[r['folded'] for r in rows],'online':[r['fixed'] for r in dynamic_rows]}
    key=lambda arm:tuple(sum(z[k] for z in records[arm]) for k in ('misses','false','calls'))
    return dict(policy=min(eligible,key=key),development={k:key(k) for k in records},eligibility=info,eligible=eligible)


def cost(s,truth,output,meta,seconds):
    assert meta['complete'] and set(output)<=set(meta['bank'])
    missing=sum(1 for w in truth if w not in meta['bank'])
    return dict(**counts(output,truth),seconds=seconds,bank_missing=missing,fitted=meta['cancellation_action'],
                native_calls=meta.get('native',{}).get('calls'))


def run(panel,seed,policy):
    cold=read(OUT/panel/f'prefix_{seed}.json');s,truth,_=frame(seed)
    assert cold['labels']==truth and hashlib.sha256(s.y.tobytes()).hexdigest()==cold['y']
    start=time.perf_counter()
    output,m=public_prefix(s) if policy=='online' else public_prefix(s,partial(dynamic,folded=True))
    dt=time.perf_counter()-start
    arms={}
    n=m['native'];prefix=dict(bank=m['bank'],output=sorted(output.items()),cancellation_action=m['cancellation_action'],
                              seconds=dt,complete=True,native_calls=n['calls'],native_rounds=n['rounds'])
    for tag in ('held','selected'):
        if tag=='held':
            d=cold['prefix']['held'];o=dict(d['output']);z={k:d[k] for k in ('bank','cancellation_action','complete')}
            t0=d['seconds']
        else:o=output;z=m;t0=dt
        start=time.perf_counter();a,zscan=scan(s,o,z);t1=t0+time.perf_counter()-start
        start=time.perf_counter();b,m2=always(s,a,zscan);t2=t1+time.perf_counter()-start
        arms[tag+'_scan_always']=cost(s,truth,b,m2,t2)
        if tag=='selected':
            start=time.perf_counter();b,m2=rate(s,a,zscan);t2=t1+time.perf_counter()-start
            arms['selected_scan_rate']=cost(s,truth,b,m2,t2)
            if m2['rate_challenge']['issued']:
                q=arms['selected_scan_always'];assert q['action']==arms['selected_scan_rate']['action']
            start=time.perf_counter();b,m2=two(s,o,z)
            arms['selected_two']=cost(s,truth,b,m2,t0+time.perf_counter()-start)
    return dict(seed=seed,y=cold['y'],policy=policy,geometry_seconds=cold['geometry_seconds'],prefix=prefix,arms=arms)


def source_hashes():
    files=[Path(__file__),ROOT/'framework/polar_serial_repair.py',ROOT/'framework/polar_signed_restoration.py',
           ROOT/'framework/polar_terminal_scan.py',ROOT/'framework/polar_rate_challenge.py',ROOT/'jobs/042_polar_combinations/queue42.py',
           ROOT/'jobs/042_polar_combinations/folded_queue.py']
    return {str(x.relative_to(ROOT)):digest(x) for x in files}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['freeze','A','B']);a=p.parse_args()
    out=OUT/'selected';out.mkdir(exist_ok=True)
    if a.task=='freeze':
        f=nominate();write(out/'freeze.json',dict(**f,sources=source_hashes()));print(f)
    else:
        f=read(out/'freeze.json');assert f['sources']==source_hashes()
        d=out/a.task;d.mkdir(exist_ok=True)
        for seed in PANELS[a.task]:
            while not (OUT/a.task/f'prefix_{seed}.json').exists():time.sleep(2)
            write(d/f'{seed}.json',run(a.task,seed,f['policy']));print(seed,flush=True)
