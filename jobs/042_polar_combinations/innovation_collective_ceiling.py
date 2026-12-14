"""Placement-only ceiling for any new same-placement discovery after one joined donor challenge."""
from collections import Counter
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/dec42_study/innovation'


def ceiling(panel):
    rows=[]
    for f in sorted((OUT/f'join_{panel}').glob('frame_*.json')):
        j=json.loads(f.read_bytes());seed=j['seed']
        dual=json.loads((OUT/panel/f.name).read_bytes());r=ROOT/'results'
        allocation=json.loads((r/'dec35_search_study/provisional'/f'allocation_{panel}'/f.name).read_bytes())
        base=r/'polar_dec35_exploration_2026-11-11'
        if panel=='development':pre=json.loads((base/'count_growth/main'/f.name).read_bytes())['arms']['count_growth']
        else:pre=json.loads((base/'paper_position/terminal_local/main'/f.name).read_bytes())['baseline']
        bank=set(pre['bank'])
        if 'first' in allocation:bank.update(allocation['first']['ids'],allocation['second']['raw']['ids'])
        q=str(tuple(j['chosen']['join']))
        call=j['calls'][q] if q in j['calls'] else dual['distinct'][q]
        bank.update(call['ids']);placements={w>>87 for w in bank};truth=dict(allocation['truth'])
        eligible=[w for w in truth if w not in bank and w>>87 in placements]
        if eligible:rows.append(dict(seed=seed,missing=eligible))
    return dict(rows=rows,distinct_frames=len(rows),complete_ids=sum(len(r['missing']) for r in rows))


if __name__=='__main__':print(json.dumps(ceiling(sys.argv[1]),indent=2))
