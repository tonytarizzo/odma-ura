"""Apply the frozen challenge to previously cold-run, development-disjoint physical frames."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from bank_challenge import ARMS,BASE,contrast,digest,finite,geometry,input_snapshot,make_frame,score,stage
from bank_receiver import run
from framework.polar_count_feedback import support_completion

SEEDS=range(7501,7629)


def main(data,out):
    hashes={p.name:digest(p) for p in [Path(__file__),*(Path(__file__).with_name(name) for name in
            ('bank_confirmation_design.md','bank_challenge.py','bank_receiver.py','bank_substitution.py'))]}
    tested=finite()
    out.mkdir(parents=True,exist_ok=False)
    saved=[json.loads((data/f'frame_{s}.json').read_bytes()) for s in SEEDS]
    assert [r['seed'] for r in saved]==list(SEEDS) and all(r['baseline']['complete'] for r in saved)
    elig=[r['seed'] for r in saved if r['eligible']]
    cold={elig[0],elig[-1],next(r['seed'] for r in saved if not r['eligible'])}
    rows=[]
    for i,b in enumerate(saved):
        seed=b['seed']
        truth=Counter(b['labels'])
        curr=b['arms']['magnitude'] if b['eligible'] else None
        prior=Counter(dict(b['baseline']['cancellation_action']))
        bank=set(b['baseline']['bank'])
        assert b['eligible']==(prior.total()==99)
        if curr:
            tr=curr['trace']
            fit=Counter(dict(tr['cancellation']))
            bank.update(tr['query_ids'])
        action=Counter(dict(curr['action'] if curr else b['baseline_action']))
        incumbent=score(action,bank,truth)
        expected=curr['metrics'] if curr else b['reference']
        assert (incumbent['misses'],incumbent['false'],incumbent['floor'])==tuple(expected[k] for k in
               ('misses','false_copies','multiplicity_capable_oracle_bank_miss_floor'))
        row=dict(seed=seed,eligible=b['eligible'],incumbent=incumbent,common_seconds=b['geometry_seconds']+b['base_seconds']
                 +b['finish_seconds']['magnitude'],source_sha256=digest(data/f'frame_{seed}.json'))
        if curr or seed in cold:
            model,_=geometry(seed)
            scenario,labels=make_frame(model,seed,0)
            assert labels==b['labels'] and input_snapshot(scenario)==b['input_snapshot']
        if curr:
            assert support_completion(scenario,fit,bank)[0]==action
            row['queries']={}
            for arm in ARMS[i%3:]+ARMS[:i%3]:
                q=stage(scenario,bank,fit,prior,tr['pattern'],arm)
                q['excess_ranks']=[i for i,w in enumerate(q.pop('ranked'),1) if fit[w]>truth[w]]
                row['queries'][arm]=q
                row[arm]=score(Counter(dict(q['output'])),bank.union(q['new_ids']),truth)
        else:
            row.update({arm:incumbent for arm in ARMS})
        if seed in cold:
            tick=time.perf_counter()
            counts,meta=run(scenario)
            elapsed=time.perf_counter()-tick
            q=row.get('queries',{}).get('signed')
            assert counts==(dict(q['output']) if q else dict(action)) and meta['complete']
            assert set(meta['bank'])==bank.union(q['new_ids'] if q else [])
            if q:
                for key in ('word','pattern','query_ids','list_metrics','new_ids','output','fit'):
                    assert q[key]==meta['challenge'][key], key
                semantic=[key for key in q['completion'] if not key.endswith('seconds')]
                assert all(q['completion'][key]==meta['challenge']['completion'][key] for key in semantic)
            else:
                assert meta['challenge'] is None
            row['cold_verified_seconds']=elapsed
        rows.append(row)
        (out/f'frame_{seed}.json').write_text(json.dumps(row))
    cols=('incumbent',*ARMS)
    totals={arm:dict(sum((Counter(r[arm]) for r in rows),Counter())) for arm in cols}
    pairs={a+'_'+b:contrast(rows,a,b) for a,b in (('incumbent','signed'),('incumbent','weak'),('incumbent','raw'),
                                                    ('raw','signed'),('raw','weak'),('weak','signed'))}
    shared=sum(r['common_seconds'] for r in rows)
    times={arm:sum(sum(r['queries'][arm]['times'].values()) for r in rows if r['eligible']) for arm in ARMS}
    result=dict(finite=tested,source_hashes=hashes,cold=sorted(cold),cold_seconds=sum(r.get('cold_verified_seconds',0.) for r in rows),
                totals=totals,pairs=pairs,frames=len(rows),eligible=len(elig),common_seconds=shared,stage_seconds=times,
                total_including_geometry={arm:shared+times.get(arm,0.) for arm in cols})
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=BASE/'paper_position/terminal_local/main')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    main(args.input,args.out)
