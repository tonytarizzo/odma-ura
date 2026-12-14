"""Select and confirm paired full-count receivers; freeze inputs and source digests before each phase."""
import argparse
from pathlib import Path
from unittest.mock import patch

from native_complete import OUT,ROOT,run
import native_complete
from native_combined import native as combined_native
from frames import digest,read,write

SINGLES=('both','online')


def collect(panel,lo,hi,kinds,db,worker,workers):
    out=OUT/panel
    freeze=read(out/'panel.json')
    assert freeze['sources']==sources() and freeze['seeds']==list(range(lo,hi+1)) and freeze['kinds']==kinds and freeze['db']==db
    prior=native_complete.prefix
    def prefix(s,kind):
        if kind!='combined': return prior(s,kind)
        with patch.object(native_complete.held,'native',combined_native):return native_complete.held.prefix(s)
    with patch.object(native_complete,'prefix',prefix):
        for seed in freeze['seeds'][worker::workers]:run(seed,kinds,panel,db)


def sources():
    paths=[p for p in Path(__file__).parent.glob('native*.py') if not p.name.endswith('_trial.py')]
    paths.extend(ROOT/x for x in ('framework/polar_held_interference.py','framework/polar_two_raw.py','framework/polar_count_feedback.py',
                                'framework/polar_terminal_query.py','jobs/037_polar_tractable/rollback_frames.py'))
    return {str(x.relative_to(ROOT)):digest(x) for x in sorted(paths)}


def test(rows,arm,baseline):
    pairs=[(r[baseline],r[arm]) for r in rows]
    for a,b in pairs:assert a['seed']==b['seed'] and a['y']==b['y'] and a['labels']==b['labels'] and a['ebn0']==b['ebn0']
    d=[a['raw']['misses']-b['raw']['misses'] for a,b in pairs];f=sum(b['raw']['false']-a['raw']['false'] for a,b in pairs)
    saved_native=sum(a['native']['misses']-b['native']['misses'] for a,b in pairs)
    tc=sum(b['raw']['all_in'] for a,b in pairs)/sum(a['raw']['all_in'] for a,b in pairs)
    nc=sum(b['prefix']['native_calls'] for a,b in pairs)/sum(a['prefix']['native_calls'] for a,b in pairs)
    won=sum(v>0 for v in d);lost=sum(v<0 for v in d);leave=sum(d)-max(0,*d)
    accuracy=sum(d)>0 and won>=2 and leave>=0 and f<=sum(d) and tc<2
    efficiency=sum(d)>=0 and f<=0 and min(d)>=-2 and nc<=.85 and tc<=.92
    waterfall=sum(d)>=10 and won>=5 and leave>0 and f<=sum(d) and tc<=2 and saved_native>0
    return dict(missed_saved=sum(d),false_extra=f,wins=won,ties=len(d)-won-lost,losses=lost,leave_best=leave,
                delta=d,worst_loss=max(0,-min(d)),cost_ratio=tc,native_call_ratio=nc,native_saved=saved_native,
                accuracy=accuracy,efficiency=efficiency,waterfall=waterfall)


def reduce(panel,lo,hi,kinds,db):
    out=OUT/panel
    rows=[{k:read(out/f'{k}_{seed}.json') for k in kinds} for seed in range(lo,hi+1)]
    assert all(r[k]['ebn0']==db for r in rows for k in kinds)
    totals={}
    for k in kinds:
        arm=[r[k] for r in rows]
        totals[k]={'native':{key:sum(v['native'][key] for v in arm) for key in ('misses','false','seconds')},
                   'native_calls':sum(v['prefix']['native_calls'] for v in arm),'geometry':sum(v['geometry_seconds'] for v in arm),
                   'bank_floor':sum(sum(w not in set(v['prefix']['bank']) for w in v['labels']) for v in arm),
                   'native_severe':sum(v['native']['misses']>=50 for v in arm),'severe':sum(v['raw']['misses']>=50 for v in arm),
                   'raw':{key:sum(v['raw'][key] for v in arm) for key in ('misses','false','all_in','complete_seconds')},
                   'magnitude':{key:sum(v['magnitude'][key] for v in arm) for key in ('misses','false','all_in','complete_seconds')}}
    pairs={a:{b:test(rows,a,b) for b in kinds if b!=a} for a in kinds}
    result=dict(seeds=list(range(lo,hi+1)),db=db,totals=totals,comparisons=pairs)
    path=out/f'summary_{"_".join(kinds)}.json';write(path,result);print(totals,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('freeze','collect','reduce'));p.add_argument('panel');p.add_argument('lo',type=int);p.add_argument('hi',type=int)
    p.add_argument('kinds',nargs='+',choices=['held','both','stale','online','combined']);p.add_argument('--db',type=float,default=.5)
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    a=p.parse_args();d=OUT/a.panel
    if a.task=='freeze':
        d.mkdir(exist_ok=True);write(d/'panel.json',dict(seeds=list(range(a.lo,a.hi+1)),kinds=a.kinds,db=a.db,sources=sources()))
    elif a.task=='collect':collect(a.panel,a.lo,a.hi,a.kinds,a.db,a.worker,a.workers)
    else:reduce(a.panel,a.lo,a.hi,a.kinds,a.db)
