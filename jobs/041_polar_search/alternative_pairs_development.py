"""Development-only matched replacement of the reliability computation in the syndrome join."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np

import alternative_development as original
from alternative_pairs import prepare,candidates,observed_errors,finite
from framework.polar_tractable import bits


def query(s,p,llr,paths):
    start=time.perf_counter(); c=s.model.code
    plan=prepare(c,llr,paths)
    if plan is None:
        return [],np.empty((0,c.payload_bits),np.uint8),dict(empty_section=True,returned=0,query_seconds=time.perf_counter()-start),None
    payload,scores,meta=candidates(c,llr,plan)
    penalty=(s.model.amplitudes[p]@s.model.amplitudes[p])/(2*s.noise_var)+s.model.B*np.log(2.)
    best=None if not len(scores) else int(scores.argmax())
    selected=[] if best is None or scores[best]<=penalty else [s.model.word(p,payload[best])]
    return selected,payload,dict(**meta,empty_section=False,returned=len(scores),query_seconds=time.perf_counter()-start),plan


def main(out,direct):
    out.mkdir(parents=True,exist_ok=False)
    job=Path(__file__).parent
    frozen=json.loads((direct/'freeze.json').read_bytes())
    files={**frozen['source_hashes'],**{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
        (Path(__file__),job/'alternative_pairs.py',job/'alternative_pairs_design.md')}}
    assert all(hashlib.sha256((job/k).read_bytes()).hexdigest()==v for k,v in files.items())
    (out/'freeze.json').write_text(json.dumps(dict(finite=finite(),files=files)))
    rows=[]; direct_rows=[]
    for seed in range(7101,7229):
        d=json.loads((direct/f'frame_{seed}.json').read_bytes())
        observed={}
        def measured(s,p,llr,paths):
            chosen,words,meta,plan=query(s,p,llr,paths)
            name='unrestricted' if paths is None else 'section'
            if plan is not None:
                targets=[bits(w%(1<<s.model.b),s.model.b) for w in d['missing']]
                observed[name]=observed_errors(s.model.code,plan,targets)
            return chosen,words,meta
        with patch.object(original,'candidate',measured):
            row=original.frame(seed)
        if row['eligible']:
            assert row['p']==d['p'] and row['llr_digest']==d['llr_digest']
            for arm in ('wide','scl_hull','ordinary256','ordinary512'):
                assert json.loads(json.dumps(row['arms'][arm]))==d['arms'][arm]
            row['errors']=observed
            for name in observed:
                q=row['diag'][name]
                assert q['cap_exceeded'] or len(q['true_in_ball'])==sum(max(x['pair'])<=3 for x in observed[name])
                assert d['diag'][name]['cap_exceeded'] or len(d['diag'][name]['true_in_ball'])==sum(max(x['direct'])<=3 for x in observed[name])
        rows.append(row);direct_rows.append(d)
        (out/f'frame_{seed}.json').write_text(json.dumps(row,separators=(',',':'),allow_nan=False))
    result=original.summary(rows)
    for name in ('unrestricted','section'):
        delta=[d['arms'][name]['misses']-r['arms'][name]['misses'] for r,d in zip(rows,direct_rows,strict=True)]
        f=sum(r['arms'][name]['false']-d['arms'][name]['false'] for r,d in zip(rows,direct_rows,strict=True))
        result['gates'][name].update(direct_gain=sum(delta),direct_wins=sum(v>0 for v in delta),direct_losses=sum(v<0 for v in delta),
            direct_extra_false=f,beats_direct=sum(delta)>=2 and sum(v>0 for v in delta)>=2 and sum(delta)>max(delta) and f<=sum(delta))
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--direct',type=Path,required=True)
    a=p.parse_args();main(a.out,a.direct)
