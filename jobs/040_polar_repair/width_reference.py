"""Apply the fresh study's descriptive width-512 comparator to all 128 archived development frames."""
import json
from pathlib import Path
import sys

import legal_hull_scl_fresh as study


def run(reference):
    result=[]
    for seed in study.parent.SEEDS:
        src=json.loads((study.parent.BASE/'count_growth/main'/f'frame_{seed}.json').read_bytes())
        row=json.loads((reference/f'frame_{seed}.json').read_bytes())
        if row['eligible']:
            model,_=study.geometry(seed)
            s,labels=study.make_frame(model,seed,0)
            assert src['labels']==labels and study.parent.input_snapshot(s)==src['input_snapshot']
            study.extra512(s,src['arms']['count_growth'],labels,row)
            arm=row['arms']['ordinary512']; hull=row['arms']['hull']
            result.append(dict(seed=seed,misses=arm['misses'],false=arm['false'],query_seconds=row['times']['ordinary512'],
                post_seconds=row['times']['ordinary512_post'],hull_gain=arm['misses']-hull['misses']))
        else:
            result.append(dict(seed=seed,**row['base'],query_seconds=0,post_seconds=0,hull_gain=0))
    return dict(rows=result,totals={key:sum(r[key] for r in result) for key in ['misses','false','query_seconds','post_seconds','hull_gain']})


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
