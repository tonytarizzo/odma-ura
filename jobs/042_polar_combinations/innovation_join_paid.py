"""Gate-vs-ranking attribution at a development-calibrated common terminal query frequency."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/dec42_study/innovation'


def summary(panel):
    th=json.loads((OUT/'join_development/paid_thresholds.json').read_bytes())['thresholds']
    old=[json.loads(p.read_bytes()) for p in sorted((OUT/panel).glob('frame_*.json'))]
    joined=[json.loads(p.read_bytes()) for p in sorted((OUT/f'join_{panel}').glob('frame_*.json'))]
    assert len(old)==len(joined)==128
    results={}
    for name,t in th.items():
        scores=[];controls=[]
        for r,j in zip(old,joined):
            assert r['seed']==j['seed']
            if name=='repeat':score=j['scores']['repeat'][1];mode='repeat'
            else:
                mode='rate' if name=='rate' else 'occ_dual'
                score=r['diagnostics']['occupied']['rate_max' if name=='rate' else 'dual_max']
            scores.append(score);controls.append(j['arms'][mode] if score>=t else j['base'])
        d=[c['misses']-j['arms']['join_gate']['misses'] for c,j in zip(controls,joined)]
        results[name]=dict(issued=sum(s>=t for s in scores),threshold=t,misses=sum(c['misses'] for c in controls),
            false=sum(c['false'] for c in controls),joined_saved=sum(d),joined_better=sum(v>0 for v in d),
            joined_worse=sum(v<0 for v in d),joined_leave_best=sum(d)-max([0]+d))
    return results


def winners(panel):
    out=[]
    for f in sorted((OUT/f'join_{panel}').glob('frame_*.json')):
        j=json.loads(f.read_bytes())
        if j['arms']['join']['misses']>=j['arms']['rate']['misses']:continue
        d=json.loads((OUT/panel/f.name).read_bytes());r=ROOT/'results'
        tr=json.loads((r/'dec35_search_study/provisional'/f'allocation_{panel}'/f.name).read_bytes())
        base=r/'polar_dec35_exploration_2026-11-11'
        if panel=='development':prior=json.loads((base/'count_growth/main'/f.name).read_bytes())['arms']['count_growth']
        else:prior=json.loads((base/'paper_position/terminal_local/main'/f.name).read_bytes())['baseline']
        bank=set(prior['bank'])
        if 'first' in tr:bank.update(tr['first']['ids'],tr['second']['raw']['ids'])
        q,w=j['chosen']['join'];key=str((q,w));receipt=j['calls'].get(key,d['distinct'].get(key));truth=dict(tr['truth'])
        out.append(dict(seed=j['seed'],old=d['chosen']['rate'],selected=j['chosen']['join'],
            new_true=[v for v in receipt['ids'] if v in truth and v not in bank],donor_was_transmitted=w in truth,
            goal_pattern_occupancy=sum(c for v,c in truth.items() if v>>87==q),other_was_transmitted=d['chosen']['rate'][1] in truth))
    return out


if __name__=='__main__':
    routine=winners if '--winners' in sys.argv[2:] else summary
    print(json.dumps(routine(sys.argv[1]),indent=2))
