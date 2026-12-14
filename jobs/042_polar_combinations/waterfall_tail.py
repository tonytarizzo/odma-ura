"""Terminal transfer after the separately selected low-energy conditional serial front end."""
import argparse
import time
from pathlib import Path

from frames import OUT,counts,digest,frame,read,write
from framework.polar_signed_restoration import finish as always
from framework.polar_rate_challenge import finish as rate
from framework.polar_terminal_scan import finish as scan

PANELS={'waterfall':list(range(7113,7129)),'waterfall_a':list(range(989201,989225)),'waterfall_b':list(range(989301,989325))}


def stage(panel,seed):
    path=OUT/'native'/panel/f'combined_{seed}.json'
    while not path.exists():time.sleep(2)
    source=read(path);s,truth,_=frame(seed,.25);d=source['prefix'];assert truth==source['labels']
    out=dict(d['output']);meta={k:d[k] for k in ('cancellation_action','complete','bank')}
    start=time.perf_counter();a,m=scan(s,out,meta);cost=d['seconds']+time.perf_counter()-start
    arms={'two':dict(**counts(dict(source['raw']['action']),truth),seconds=source['raw']['complete_seconds'])}
    for k,op in (('rate',rate),('always',always)):
        start=time.perf_counter();q,extra=op(s,a,m);sec=cost+time.perf_counter()-start
        assert extra['complete'];arms[k]=dict(**counts(q,truth),seconds=sec)
    return dict(seed=seed,y=source['y'],geometry_seconds=source['geometry_seconds'],arms=arms)


def summarize(rows):
    t={};gate={}
    for k in ('two','rate','always'):
        t[k]={j:sum(r['arms'][k][j] for r in rows) for j in ('misses','false')}
        t[k]['seconds']=sum(r['arms'][k]['seconds']+r['geometry_seconds'] for r in rows)
    for k in ('rate','always'):
        d=[r['arms']['two']['misses']-r['arms'][k]['misses'] for r in rows]
        f=t[k]['false']-t['two']['false']
        gate[k]=dict(saved=sum(d),wins=sum(v>0 for v in d),losses=sum(v<0 for v in d),leave_best=sum(d)-max(0,*d),
                     passed=sum(d)>0 and sum(v>0 for v in d)>=2 and sum(d)-max(0,*d)>0 and f<=sum(d)
                            and t[k]['seconds']<=2*t['two']['seconds'])
    selected=min(['two',*[k for k in ('rate','always') if gate[k]['passed']]],key=lambda k:tuple(t[k][j] for j in ('misses','false','seconds')))
    return dict(totals=t,gates=gate,nomination=selected)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=PANELS);a=p.parse_args()
    root=OUT/'waterfall_tail';out=root/a.panel;out.mkdir(parents=True,exist_ok=True)
    if a.panel!='waterfall':
        nom=read(root/'waterfall'/'summary.json')['nomination']
        if nom=='two':raise ValueError("The secondary terminal gate stopped on development")
        write(out/'freeze.json',dict(nomination=nom,sources=digest(Path(__file__))))
    rows=[]
    for seed in PANELS[a.panel]:
        row=stage(a.panel,seed);write(out/f'{seed}.json',row);rows.append(row);print(seed,flush=True)
    result=summarize(rows);write(out/'summary.json',result);print(result)
