"""Blind physical selection across all surviving parents of the final CRC/polar constituent."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
import numpy as np

from innovation_dual import CountBank,PolarCode,added,support_completion
from innovation_tail import actual,parent_bank
from innovation_tail_soft import best_suffix,finite,representation,row_keys
from innovation_trial import OUT,PANELS,hp,measure,reconstruct,write
from innovation_sector_trial import paid_input
from provisional_trial import BASE

MODES=('adaptive0','adaptive1','adaptive2','fixed2')


def candidates(m,p,llr,v,tail,mode):
    """Every returned score is a maximum over the paid parents and the corresponding tail candidate space."""
    start=time.perf_counter();px,alpha=parent_bank(tail.code,llr,tail.length,4096);psecs=time.perf_counter()-start
    start=time.perf_counter();phase=px@tail.gen[:tail.prefix,-1,:]%2;z=alpha*(1.-2*phase)
    upper=np.abs(z).sum(1)/2;order=np.argsort(-upper,kind='stable');keys=row_keys(tail);k=m.b-tail.prefix
    threshold=m.amplitudes[p]@m.amplitudes[p]/(2*v)+m.B*math.log(2.)
    fixed=representation(keys,np.arange(tail.length),k) if mode=='fixed' else None
    val=np.full(3,threshold);best=[None]*3;visited=0
    for i in order:
        # Every 64-sign suffix score is bounded by half the conditional absolute field sum.
        guard=16*np.finfo(float).eps*m.code.n*(1.+upper[i]+abs(threshold))
        if upper[i]+guard < (val[2] if fixed is not None else min(val)):break
        visited+=1
        view=fixed if fixed is not None else representation(keys,np.argsort(-abs(z[i]),kind='stable'),k)
        opts=best_suffix(z[i],*view)
        for j in ((2,) if fixed is not None else (0,1,2)):
            score,payload=opts[j]
            if score<val[j] or score<=threshold:continue
            w=m.word(p,np.r_[px[i],payload])
            if score>val[j] or best[j] is None or w<best[j]:val[j]=score;best[j]=w
    for j,w in enumerate(best):
        if w is None:continue
        _,phi=m.symbols(w);sgn=np.sign(phi);np.testing.assert_allclose(val[j],sgn@llr/2,atol=2e-11,rtol=0)
    return best,dict(parent_seconds=psecs,search_seconds=time.perf_counter()-start,parents=len(px),evaluated=visited,
                     threshold=float(threshold),best_values=val.tolist())


def query_context(s,meta,prior):
    qs=meta['terminal_queries'];p,llr=paid_input(s,prior,qs)
    which=max(i for i,q in enumerate(qs) if not q['ids'])
    if 'variance' in qs[which]:v=qs[which]['variance']
    else:
        fit=Counter(dict(prior['cancellation_action']));bank=CountBank(s,prior['bank'])
        if which:fit=added(bank,fit,qs[0]['ids'])
        v=s.noise_var+max(0,s.k-fit.total()-1)/s.model.n
    return p,llr,v


def case(seed,panel):
    old=json.loads((OUT/panel/f'frame_{seed}.json').read_bytes());inc=old['base']
    arms={a:inc for a in MODES};arms['wide8192']=inc
    row=dict(seed=seed,base=inc,third=old['arms']['magnitude'],arms=arms,trace={})
    if not old['h']:return row
    s,truth,meta,base,_=reconstruct(seed,panel);m=s.model;qs=meta['terminal_queries']
    if not any(not q['ids'] for q in qs):return row
    if panel=='development':
        prior=json.loads((BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())['arms']['count_growth']
    elif panel=='disjoint':
        prior=json.loads((BASE/'paper_position/terminal_local/main'/f'frame_{seed}.json').read_bytes())['baseline']
    else:raise ValueError('Fresh study requires its own cold prefix retention')
    fit=Counter(dict(meta['cancellation_action']));p,llr,v=query_context(s,meta,prior);t=actual()
    ids={};outside={w for w in truth if w not in set(meta['bank']) and m.split(w)[0]==p}
    for typ in (('adaptive','fixed') if seed%2 else ('fixed','adaptive')):
        best,tr=candidates(m,p,llr,v,t,typ);row['trace'][typ]=tr
        for j in ((0,1,2) if typ=='adaptive' else (2,)):
            ids[typ+str(j)]=[] if best[j] is None else [best[j]]
    if panel=='development':
        previous=json.loads((OUT/'sector_development'/f'frame_{seed}.json').read_bytes())
        wide=previous['arms']['wide8192'];arms['wide8192']={k:wide[k] for k in ('misses','false','floor')}
    else:
        wide=PolarCode(m.b,m.code.n,m.code.crc_bits,8192);words,_=wide.decode_list(llr);ids['wide8192']=[m.word(p,x) for x in words]
    for a,ix in ids.items():
        b=CountBank(s,meta['bank']);used=added(b,fit,ix);out,_=support_completion(s,used,b.words)
        met=measure(out,b.words,truth);met.pop('action');arms[a]=met
    row.update(pattern=p,proposals=ids,outside_truth=sorted(outside))
    return row


def aggregate(path):
    rows=[json.loads(q.read_bytes()) for q in sorted(path.glob('frame_*.json'))]
    def val(r,a):return r[a] if a in ('base','third') else r['arms'][a]
    totals={a:{k:sum(val(r,a)[k] for r in rows) for k in ('misses','false','floor')} for a in ('base','third','wide8192',*MODES)}
    pairs={}
    for b in MODES[:3]:
        for c in ('base','third','wide8192','fixed2'):
            d=[val(r,c)['misses']-val(r,b)['misses'] for r in rows];fg=totals[b]['false']-totals[c]['false']
            pairs[c+'/'+b]=dict(saved=sum(d),better=sum(x>0 for x in d),worse=sum(x<0 for x in d),leave_best=sum(d)-max([0]+d),
                                worst=-min([0]+d),false_extra=fg,passes=sum(x>0 for x in d)>=2 and sum(d)>max([0]+d) and min(d)>=-2 and fg<=sum(d))
    trial=[r for r in rows if r['trace']]
    return dict(frames=len(rows),eligible=len(trial),totals=totals,pairs=pairs,
                stage={name:{k:sum(r['trace'][name][k] for r in trial) for k in ('parent_seconds','search_seconds','parents','evaluated')}
                       for name in ('fixed','adaptive')},emitted={a:sum(bool(r['proposals'][a]) for r in trial) for a in MODES},
                true_missed={a:sum(len(set(r['outside_truth'])&set(r['proposals'][a])) for r in trial) for a in MODES})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['development','disjoint']);p.add_argument('task',choices=['prepare','run','summarize'])
    args=p.parse_args();out=OUT/f'tail_soft_full_{args.panel}'
    src=[Path(__file__),*(Path(__file__).with_name('innovation_'+p) for p in ['tail_soft.py','tail_soft_design.md','tail.py','sector_trial.py'])]
    hashes={p.name:hp(p) for p in src};seeds=list(PANELS[args.panel])
    if args.task=='prepare':
        prereq=json.loads((OUT/'tail_soft_development/ceiling.json').read_bytes())['summary']['adaptive2']['passes']
        if not prereq:raise RuntimeError('Real parent and reliable-basis ceiling failed')
        out.mkdir(parents=True,exist_ok=False);write(out/'freeze.json',dict(sources=hashes,seeds=seeds,finite=finite()))
    elif args.task=='run':
        assert hashes==json.loads((out/'freeze.json').read_bytes())['sources']
        for seed in seeds:write(out/f'frame_{seed}.json',case(seed,args.panel));print(seed,flush=True)
    else:print(json.dumps(aggregate(out),indent=2))
