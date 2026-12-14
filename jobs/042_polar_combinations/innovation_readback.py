"""Reconcile identical-trigger paid controls, historical comparators and candidate/decision costs."""
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/dec42_study/innovation'


def read(path):return json.loads(path.read_bytes())


def readback(panel):
    rows=[read(p) for p in sorted((OUT/panel).glob('frame_*.json'))]
    C={};qcost={}
    def add(name,vals):
        C[name]={k:sum(x[k] for x in vals) for k in ['misses','false']}
    for name in ['base','raw_dual','rate','occ_dual','weak','dual_gate','rate_gate','magnitude','folded']:
        add(name,[r['base'] if name=='base' else r['arms'][name] for r in rows])
    X={}
    for a,trigger,mode in [('dual_on_dual','dual_gate','occ_dual'),('rate_on_dual','dual_gate','rate'),
                           ('weak_on_dual','dual_gate','weak'),('dual_on_rate','rate_gate','occ_dual'),
                           ('rate_on_rate','rate_gate','rate')]:
        X[a]=[r['arms'][mode] if trigger in r['chosen'] else r['base'] for r in rows]
        add(a,X[a])
    D={}
    for a,b in [('rate_on_dual','dual_on_dual'),('weak_on_dual','dual_on_dual'),('rate_on_rate','dual_on_rate')]:
        d=[u['misses']-v['misses'] for u,v in zip(X[a],X[b])]
        D[a+'/'+b]=dict(saved=sum(d),better=sum(x>0 for x in d),worse=sum(x<0 for x in d),leave_best=sum(d)-max([0]+d))
    for arm in ('raw_dual','dual_gate','rate_gate','occ_dual','rate','weak','magnitude'):
        qcost[arm]=sum(r['distinct'][str(tuple(r['chosen'][arm]))]['seconds'] for r in rows if arm in r['chosen'])
    for k in ('block_seconds','magnitude_seconds','dual_seconds','control_seconds'):
        qcost[k]=sum(r['diagnostics'].get('raw' if k in ('block_seconds','magnitude_seconds') else 'occupied',{}).get(k,0.) for r in rows)
    qcost['one_time_geometry']=sum(r['construction_seconds'] for r in rows)
    if panel in ('development','disjoint'):
        hist=ROOT/'results/dec35_search_study'
        add('DEC37',[read(hist/'provisional'/f'rate_{panel}'/f"frame_{r['seed']}.json")['gated'] for r in rows])
        if panel=='development':
            add('scan',[read(hist/'alternative/multibank_trial'/f"frame_{r['seed']}.json")['arms']['ordinary4096'] for r in rows])
    opportunity={}
    if panel in ('development','disjoint'):
        for a in ('magnitude','folded','raw_dual','rate','occ_dual','rate_gate','dual_gate'):
            picked=missing=absent=outcomes=0
            for r in rows:
                if a not in r['chosen']:continue
                seed=r['seed'];q,w=r['chosen'][a]
                folder=ROOT/'results/polar_dec35_exploration_2026-11-11'
                if panel=='development':
                    meta=read(folder/'count_growth/main'/f'frame_{seed}.json')['arms']['count_growth']
                else:meta=read(folder/'paper_position/terminal_local/main'/f'frame_{seed}.json')['baseline']
                ref=read(hist/'provisional'/f'allocation_{panel}'/f'frame_{seed}.json')
                bank=set(meta['bank'])
                if 'first' in ref:bank.update(ref['first']['ids'],ref['second']['raw']['ids'])
                truth=dict(ref['truth']);outside=[t for t in truth if t not in bank and t>>87==q]
                picked+=1;missing+=bool(outside);absent+=w is not None and w not in truth
                outcomes+=r['base']['misses']>r['arms'][a]['misses']
            opportunity[a]=dict(issued=picked,missing_id_on_selected_placement=missing,selected_id_absent=absent,improved_frames=outcomes)
    return dict(frames=len(rows),totals=C,direction=D,costs=qcost,opportunity=opportunity,
                common_seconds=sum(r['costs'].get('base_seconds',0.)+r['costs'].get('two_raw_extra',0.) for r in rows),
                decoder_geometry_seconds=sum(r['costs'].get('geometry',0.) for r in rows))


if __name__=='__main__':print(json.dumps(readback(sys.argv[1]),indent=2))
