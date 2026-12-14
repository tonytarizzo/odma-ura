"""Factor the complete receiver at its fitted state, charge reusable work once to each arm."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import time

from frames import OUT,PANELS,ROOT,counts,digest,frame,read,write
from framework.polar_progressive_terminal import finish as progress
from framework.polar_rate_challenge import finish as challenge
from framework.polar_terminal_query import finish as one
from framework.polar_terminal_scan import finish as scan
from framework.polar_two_raw import finish as two

FINISHERS = {'magnitude': lambda s,a,m:one(s,a,m,'magnitude'), 'two':two, 'scan':scan, 'progress':progress}
CANDIDATES = ('held_two_rate','held_scan_rate','held_progress_rate')
CONTROLS = ('original','held_magnitude','scalar_magnitude_rate','scalar_two','scalar_scan')


def characterize(s,truth,output,meta,seconds,calls=0):
    assert meta['complete'] and set(output)<=set(meta['bank'])
    return dict(**counts(output,truth),bank_missing=sum(c for w,c in Counter(truth).items() if w not in meta['bank']),
        seconds=seconds,terminal_calls=calls,fitted=meta['cancellation_action'],bank_size=len(meta['bank']))


def evaluate(s, prefix, *, include_control=True):
    truth=prefix['labels']
    assert hashlib.sha256(s.y.tobytes()).hexdigest()==prefix['y']
    arms=dict(prefix_results={})
    for k in ('original','native'):
        if k in prefix:
            arms[k]=prefix[k]
    histories={}
    for name,data in prefix['prefix'].items():
        initial=dict(data['output'])
        baseline={k:data[k] for k in ('bank','complete','cancellation_action')}
        arms['prefix_results'][name]=characterize(s,truth,initial,baseline,data['seconds'])
        methods=list(FINISHERS)
        offset=prefix['seed']%len(methods)
        methods=methods[offset:]+methods[:offset]
        for tail in methods:
            start=time.perf_counter()
            out,meta=FINISHERS[tail](s,initial,baseline)
            cost=time.perf_counter()-start
            key=f'{name}_{tail}'
            calls=len(meta.get('terminal_queries',[])) if tail!='magnitude' else int(meta['terminal_query'] is not None)
            arms[key]=characterize(s,truth,out,meta,data['seconds']+cost,calls)
            histories[key]=meta.get('terminal_queries',[])
            start=time.perf_counter()
            final,combined=challenge(s,out,meta)
            extra=time.perf_counter()-start
            rate=combined['rate_challenge']
            arms[key+'_rate']=characterize(s,truth,final,combined,data['seconds']+cost+extra,calls+int(rate['issued']))
            arms[key+'_rate'].update(rate_issued=rate['issued'],selected=rate['selected'])
        if include_control:
            k=f'{name}_progress'
            calls=arms[k]['terminal_calls']
            start=time.perf_counter()
            out,meta=progress(s,initial,baseline,fixed_calls=calls)
            final,combined=challenge(s,out,meta)
            extra=time.perf_counter()-start
            assert len(meta['terminal_queries'])==calls
            arms[f'{name}_fixed_rate']=characterize(s,truth,final,combined,data['seconds']+extra,calls+int(combined['rate_challenge']['issued']))
    return dict(seed=prefix['seed'],ebn0=prefix['ebn0'],y=prefix['y'],geometry_seconds=prefix['geometry_seconds'],arms=arms,
                progress_histories={k:v for k,v in histories.items() if k.endswith('_progress')})


def totals(rows):
    result={}
    for k in rows[0]['arms']:
        if k=='prefix_results':continue
        arms=[row['arms'][k] for row in rows]
        result[k]=dict(misses=sum(a['misses'] for a in arms),false=sum(a['false'] for a in arms),
            seconds=sum(a['seconds']+row['geometry_seconds'] for a,row in zip(arms,rows,strict=True)),
            terminal_calls=sum(a.get('terminal_calls',0) for a in arms))
    return result


def pair(rows,other,arm):
    ds=[r['arms'][other]['misses']-r['arms'][arm]['misses'] for r in rows]
    return dict(saved=sum(ds),wins=sum(d>0 for d in ds),ties=ds.count(0),losses=sum(d<0 for d in ds),
                leave_best=sum(ds)-max(0,*ds),worst_loss=max(0,-min(ds)),diffs=ds)


def sources():
    paths=[Path(__file__),ROOT/'framework/polar_progressive_terminal.py',ROOT/'framework/polar_rate_challenge.py',
           ROOT/'framework/polar_terminal_scan.py',ROOT/'framework/polar_two_raw.py',ROOT/'framework/polar_terminal_query.py']
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('panel',choices=PANELS)
    p.add_argument('task',choices=('prepare','run','reduce'))
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    a=p.parse_args();panel=OUT/a.panel;seeds=PANELS[a.panel];stamp=panel/'decision_freeze.json'
    if a.task=='prepare':
        assert not stamp.exists()
        choice=None if a.panel=='development' else read(OUT/'development'/'summary.json')['nomination']
        write(stamp,dict(seeds=seeds,sources=sources(),nomination=choice));return
    f=read(stamp)
    assert f['sources']==sources() and f['seeds']==seeds
    if a.task=='reduce':
        rows=[read(panel/f'frame_{seed}.json') for seed in seeds]
        assert [r['seed'] for r in rows]==seeds and len({r['y'] for r in rows})==len(rows)
        sums=totals(rows)
        choice=f['nomination'] or min(CANDIDATES,key=lambda k:(sums[k]['misses'],sums[k]['false'],sums[k]['seconds']))
        pairs={k:pair(rows,k,choice) for k in sums}
        write(panel/'summary.json',dict(frames=len(rows),nomination=choice,totals=sums,pairs=pairs))
        print(choice, {k:(sums[k]['misses'],sums[k]['false']) for k in sums});return
    for seed in seeds[a.worker::a.workers]:
        path=panel/f'frame_{seed}.json'
        if path.exists():raise FileExistsError(path)
        prefix=read(panel/f'prefix_{seed}.json')
        s,labels,_=frame(seed,prefix['ebn0'])
        assert labels==prefix['labels'] and seed==prefix['seed']
        write(path,evaluate(s,prefix));print(seed,flush=True)


if __name__=='__main__':
    main()
