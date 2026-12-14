"""Fresh scalar-prefix complete measurements for local-dual policies which repeated on both historical panels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from innovation_dual import ROOT
from innovation_finish import finish
from innovation_trial import OUT,finite,hp,write
from framework.polar_count_growth import run as count_growth
from framework.polar_rate_challenge import finish as rate_finish
from framework.polar_terminal_query import finish as magnitude_finish
from framework.polar_terminal_scan import finish as scan_finish
from framework.polar_two_raw import finish as two_finish
from provisional_trial import geometry,input_snapshot,make_frame,measure

SEEDS=range(987001,987129)


def measure_output(s,truth,out,meta,seconds):
    scored=measure(out,meta['bank'],truth)
    ah=hashlib.sha256(json.dumps(scored.pop('action'),separators=(',',':')).encode()).hexdigest()
    n=len(meta.get('terminal_queries',[]))
    if 'rate_challenge' in meta:n+=bool(meta['rate_challenge']['issued'])
    return dict(**scored,seconds=seconds,action_sha256=ah,terminal_calls=n)


def fresh(seed,policies):
    t=time.perf_counter();model,_=geometry(seed);s,labels=make_frame(model,seed,0);geometry_seconds=time.perf_counter()-t
    truth=Counter(labels);t=time.perf_counter();base,prior=count_growth(s);prefix=time.perf_counter()-t
    assert prior['complete']
    row=dict(seed=seed,observation=input_snapshot(s),geometry_seconds=geometry_seconds,prefix_seconds=prefix,arms={})
    def record(name,t0,output,meta,common=prefix):
        row['arms'][name]=measure_output(s,truth,output,meta,common+time.perf_counter()-t0)
    t=time.perf_counter();out,meta=scan_finish(s,base,prior);record('scan',t,out,meta)
    t=time.perf_counter();out,meta=magnitude_finish(s,base,prior,'magnitude');magtime=time.perf_counter()-t;record('magnitude_one',t,out,meta)
    t=time.perf_counter();out,meta=rate_finish(s,out,meta);record('DEC37',t,out,meta,prefix+magtime)
    t=time.perf_counter();two,meta=two_finish(s,base,prior);twotime=time.perf_counter()-t;record('two_raw',t,two,meta)
    row['prefix']=dict(initial_fit=prior['cancellation_action'],initial_bank=prior['bank'],two_fit=meta['cancellation_action'],
                       two_bank=meta['bank'],two_output=sorted(two.items()),
                       queries=[{k:q[k] for k in ('pattern','ids','llr_sha256','variance')} for q in meta['terminal_queries']])

    for mode in (policies if seed%2 else policies[::-1]):
        t=time.perf_counter();out,extra=finish(s,two,meta,policy=mode);record(mode,t,out,extra,prefix+twotime)
        row['arms'][mode].update(issued=extra['issued'],total_calls=len(meta['terminal_queries'])+int(extra['issued']),
                                selected=extra.get('word'),pattern=extra.get('pattern'),llr=extra.get('llr_sha256'))
    return row


def eligible():
    data={k:json.loads((OUT/f'join_{k}'/'summary.json').read_bytes()) for k in ('development','disjoint')}
    modes={'join_gate':['repeat_gate','dual_gate','rate_gate','base'],'join':['repeat','occ_dual','rate','base']}
    gates={m:all(all(x['pairs'][f'{c}/{m}']['passes'] for c in controls) for x in data.values()) for m,controls in modes.items()}
    policies=['join_gate','join','repeat_gate','repeat','dual_gate','occ_dual','rate_gate','rate'] if any(gates.values()) else []
    gates['selected']='join_gate' if gates['join_gate'] else ('join' if gates['join'] else None)
    if gates['join'] and gates['join_gate']:
        within=[]
        for panel in data:
            rows=[json.loads(p.read_bytes()) for p in (OUT/f'join_{panel}').glob('frame_*.json')]
            d=[r['arms']['join_gate']['misses']-r['arms']['join']['misses'] for r in rows]
            within.append(sum(x>0 for x in d)>=2 and sum(d)>max(d))
        if all(within):gates['selected']='join'
    return gates,policies


def summarize(path):
    rows=[json.loads(p.read_bytes()) for p in sorted(path.glob('frame_*.json'))]
    arms=rows[0]['arms'].keys()
    totals={a:{k:sum(r['arms'][a][k] for r in rows) for k in ('misses','false','floor','seconds')} for a in arms}
    pairs={}
    for b,ctls in [('join_gate',['two_raw','scan','rate_gate','dual_gate','repeat_gate','rate']),('join',['two_raw','scan','rate','occ_dual','repeat','join_gate'])]:
        if b not in arms:continue
        for c in ctls:
            d=[r['arms'][c]['misses']-r['arms'][b]['misses'] for r in rows]
            f=totals[b]['false']-totals[c]['false']
            pairs[c+'/'+b]=dict(saved=sum(d),better=sum(x>0 for x in d),worse=sum(x<0 for x in d),
                               leave_best=sum(d)-max([0]+d),worst_loss=-min([0]+d),extra_false=f)
    return dict(frames=len(rows),totals=totals,paired=pairs,geometry=sum(r['geometry_seconds'] for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['prepare','run','summarize'])
    p.add_argument('--worker',default=0,type=int);p.add_argument('--workers',default=1,type=int);args=p.parse_args()
    out=OUT/'confirmation'
    src=[Path(__file__),*(Path(__file__).with_name('innovation_'+f) for f in ['finish.py','dual.py','join.py','join_design.md','sector.py','trial.py']),
         *(ROOT/'framework'/f for f in ['polar_count_growth.py','polar_two_raw.py','polar_rate_challenge.py','polar_terminal_scan.py'])]
    hashes={str(p.relative_to(ROOT)):hp(p) for p in src}
    selection=next(line for line in Path(__file__).with_name('innovation_results.md').read_text().splitlines() if line.startswith('**Selection before'))
    hashes['selection_paragraph']=hashlib.sha256(selection.encode()).hexdigest()
    if args.task=='prepare':
        gates,policies=eligible()
        if not policies:raise RuntimeError('No local-dual policy passed both frozen historical gates')
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(gates=gates,policies=policies,sources=hashes,seeds=list(SEEDS),finite=finite()))
    elif args.task=='run':
        freeze=json.loads((out/'freeze.json').read_bytes());assert freeze['sources']==hashes
        for seed in list(SEEDS)[args.worker::args.workers]:
            path=out/f'frame_{seed}.json'
            if path.exists():raise FileExistsError(path)
            write(path,fresh(seed,freeze['policies']));print(seed,flush=True)
    else:print(json.dumps(summarize(out),indent=2))
