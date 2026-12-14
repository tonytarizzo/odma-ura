"""Check the standalone framework stage against frozen topology, full query bytes and outputs."""
import argparse
import json
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np

from innovation_trial import OUT,reconstruct,measure
from framework.polar_constituent_challenge import finish


def case(seed,panel):
    s,truth,meta,base,_=reconstruct(seed,panel)
    old=json.loads((OUT/f'join_{panel}'/f'frame_{seed}.json').read_bytes())
    lower=json.loads((OUT/panel/f'frame_{seed}.json').read_bytes())
    counts,stat=finish(s,base,meta);trace=stat['constituent_challenge']
    score=measure(counts,stat['bank'],truth);assert all(score[k]==old['arms']['join'][k] for k in ['misses','false','floor'])
    want,G=old['scores']['join'];assert trace['selected']==want
    np.testing.assert_allclose(trace['log_odds'],G,atol=1e-10,rtol=0)
    key=str((trace['pattern'],want));query=old['calls'][key] if key in old['calls'] else lower['distinct'][key]
    assert trace['ids']==query['ids'] and trace['llr_sha256']==query['llr']
    return dict(seed=seed,score_error=abs(G-trace['log_odds']),candidates=len(trace['ids']),misses=score['misses'])


def fresh_check(path):
    from provisional_trial import geometry,input_snapshot,make_frame
    data=json.loads(path.read_bytes());seed=data['seed'];m,_=geometry(seed);s,truth=make_frame(m,seed,0)
    assert input_snapshot(s)==data['observation']
    source=data['prefix'];meta=dict(complete=True,bank=source['two_bank'],cancellation_action=source['two_fit'])
    action,result=finish(s,dict(source['two_output']),meta)
    r=data['arms']['join'];got=measure(action,result['bank'],Counter(truth))
    digest=hashlib.sha256(json.dumps(got.pop('action'),separators=(',',':')).encode()).hexdigest()
    assert digest==r['action_sha256'] and all(got[k]==r[k] for k in ('misses','false','floor'))
    q=result['constituent_challenge'];assert q['llr_sha256']==r['llr'] and q['selected']==r['selected']
    labels=Counter(truth);ordinary=data['arms']['rate']
    new_true=[int(w) for w in q['new_ids'] if w in labels]
    return dict(seed=seed,action=digest,misses=got['misses'],false=got['false'],selected=q['selected'],
                saved_over_ordinary=ordinary['misses']-got['misses'],joined_donor_transmitted=q['selected'] in labels,
                ordinary_donor_transmitted=ordinary['selected'] in labels,
                true_on_joined_placement=sum(c for w,c in labels.items() if m.split(w)[0]==q['pattern']),
                new_true_ids=new_true,selected_new_true_ids=[w for w in new_true if action.get(w,0)>0])


def fresh_panels(paths):
    from scipy.stats import binomtest
    rows=[json.loads(p.read_bytes()) for p in paths];out={}
    for name,group in [('first',rows[:64]),('second',rows[64:]),('all',rows)]:
        if not group:continue
        totals={a:{k:sum(v['arms'][a][k] for v in group) for k in ('misses','false','seconds')}
                for a in group[0]['arms']}
        pairs={}
        for a in ('two_raw','scan','DEC37','rate','rate_gate','occ_dual','repeat','join_gate'):
            d=[r['arms'][a]['misses']-r['arms']['join']['misses'] for r in group]
            f=totals['join']['false']-totals[a]['false']
            pairs[a]=dict(saved=sum(d),wins=sum(x>0 for x in d),losses=sum(x<0 for x in d),leave_best=sum(d)-max([0]+d),
                          worst=-min([0]+d),extra_false=f,passes=sum(x>0 for x in d)>=2 and sum(d)>max([0]+d) and min(d)>=-2 and f<=sum(d))
        q=pairs['rate'];discordant=q['wins']+q['losses']
        sign_p=binomtest(q['wins'],discordant,.5).pvalue if discordant else 1.
        issued={a:sum(r['arms'][a]['issued'] for r in group) for a in totals if 'issued' in group[0]['arms'][a]}
        out[name]=dict(frames=len(group),totals=totals,pairs=pairs,paired_sign_p_vs_rate=sign_p,issued=issued,
                       geometry_seconds=sum(r['geometry_seconds'] for r in group))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['development','disjoint','fresh','fresh_summary']);p.add_argument('--seeds',type=int,nargs='+')
    a=p.parse_args()
    if a.panel.startswith('fresh'):
        parent=OUT/'confirmation';paths=sorted(parent.glob('frame_*.json'))
        if a.panel=='fresh_summary':print(json.dumps(fresh_panels(paths),indent=2))
        else:
            if a.seeds:paths=[parent/f'frame_{seed}.json' for seed in a.seeds]
            else:
                deltas=[p for p in paths if (lambda r:r['arms']['join']['misses']!=r['arms']['rate']['misses'])(json.loads(p.read_bytes()))]
                paths=list(dict.fromkeys([paths[0],paths[-1],*deltas]))
            print(json.dumps([fresh_check(p) for p in paths],indent=2))
    else:
        start=7101 if a.panel=='development' else 7501
        seeds=a.seeds or [start,start+15,start+31,start+47,start+63,start+79,start+95,start+111,start+127]
        print(json.dumps([case(s,a.panel) for s in seeds]))
