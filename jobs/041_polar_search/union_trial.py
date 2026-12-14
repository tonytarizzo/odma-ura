"""Two-trajectory bank unions on paired cold receipts and the original observation."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

from chip_trial import geometry, make_frame
from framework.polar_count_feedback import support_completion
from framework.polar_full_pattern import CountBank


def combine(s, left, right):
    bank = CountBank(s, set(left['bank']).union(right['bank']))
    actions = [dict(left['action'])]
    if left['action'] != right['action']:
        actions.append(dict(right['action']))
    select = max(actions, key=lambda a:bank.objective(bank.vector(a)))
    fits = [bank.refit(a) for a in actions]
    if not all(meta['converged'] for _,meta in fits):
        raise RuntimeError('An endpoint failed its count refit')
    best = max((a for a,_ in fits), key=lambda a:bank.objective(bank.vector(a)))
    output,_ = support_completion(s,best,bank.words)
    return dict(output),dict(select),len(bank.words)


def read(panel, seed):
    row = json.loads((panel/f'frame_{seed}.json').read_bytes())
    model,_ = geometry(seed)
    s, labels = make_frame(model, seed, 0)
    assert labels == row['labels'] and hashlib.sha256(s.y.tobytes()).hexdigest() == row['y']
    arms = row['arms']
    truth = Counter(labels)
    stats = {k:dict(misses=v['misses'],false=v['false'],seconds=v['wall_with_geometry']) for k,v in arms.items()}
    left = arms['ordinary']
    for other in ('held','wide'):
        right = arms[other]
        tic = time.perf_counter()
        action,select,num = combine(s,left,right)
        wall = time.perf_counter()-tic
        counts = Counter(action)
        stats[other+'_union'] = dict(misses=(truth-counts).total(),false=(counts-truth).total(),num=num,
            seconds=left['seconds']+right['seconds']+wall+row['geometry_seconds'],union_seconds=wall,
            floor=sum(c for w,c in truth.items() if w not in left['bank'] and w not in right['bank']),
            select_misses=(truth-Counter(select)).total(),incumbent_exclusive=sorted(set(truth)&set(action)-set(left['bank'])),
            outside_outputs=sorted(set(truth)&set(action)-set(dict(left['action']))-set(dict(right['action']))))
    return dict(seed=seed,arms=stats)


def analyze(rows):
    totals = {}
    for k in rows[0]['arms']:
        source = [r['arms'][k] for r in rows]
        totals[k] = {j:sum(x[j] for x in source) for j in ('misses','false','seconds')}
        if k.endswith('_union'):
            totals[k].update(floor=sum(x['floor'] for x in source),select_misses=sum(x['select_misses'] for x in source),
                             exclusive_frames=sum(bool(x['incumbent_exclusive']) for x in source))
    pairs = {}
    for x in ('ordinary','held','wide_union'):
        d = [r['arms'][x]['misses']-r['arms']['held_union']['misses'] for r in rows]
        pairs[x] = dict(saved=sum(d),wins=sum(z>0 for z in d),losses=sum(z<0 for z in d),leave_best=sum(d)-max(0,*d))
    a,b = totals['held_union'],totals['ordinary']
    gate = all(p['saved']>=2 and p['wins']>=2 and p['leave_best']>0 for p in pairs.values())
    gate = gate and a['false']<=b['false'] and a['seconds']<=2*b['seconds'] and a['exclusive_frames']>=2
    return dict(totals=totals,pairs=pairs,gate=gate)


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    freeze = json.loads((folder/'freeze.json').read_bytes())
    rows = [read(folder,seed) for seed in freeze['seeds']]
    result = analyze(rows)
    with (folder/'union.json').open('x') as file:
        json.dump(dict(rows=rows,**result),file,indent=2)
    print(result,flush=True)
