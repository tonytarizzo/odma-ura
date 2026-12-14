"""Aggregate changed full-word coverage by frame and verify the two preregistered gates."""

import json
from collections import defaultdict
from pathlib import Path
import sys


def summarize(path):
    data=json.loads(path.read_bytes())
    frames=defaultdict(lambda:defaultdict(set))
    changed=defaultdict(int)
    for r in data['rows']:
        f=frames[r['seed']]
        f['bank'].update(r['bank_on_pattern'])
        f['truth'].update(r['truth'])
        f['accessible'].update(r['accessible'])
        for name,ids in r['ids'].items():
            for p in r['patterns']:
                f[name].update((p<<87)|w for w in ids)
            changed[name]+=int(ids!=r['ids']['wide'])
    result={}
    for name in ('ordinary','wide','wide512','pairs','restart'):
        match=sum(len(f[name]&f['truth']) for f in frames.values())
        extra=sum(len((f[name]-f['ordinary'])&f['truth']) for f in frames.values())
        missing=sum(len((f['ordinary']-f[name])&f['truth']) for f in frames.values())
        novel=[len((f[name]-f['bank']-f['wide'])&f['truth']) for f in frames.values()]
        net_gain=[len((f[name]-f['bank'])&f['truth'])-len((f['wide']-f['bank'])&f['truth']) for f in frames.values()]
        result[name]=dict(matched=match,new_vs128=extra,lost_vs128=missing,extra_beyond_bank_256=sum(novel),
            false_added_vs128=sum(len(f[name]-f['ordinary']-f['truth']) for f in frames.values()) if path.stem=='paid' else None,
            novel_frames=[s for s,n in zip(frames,novel,strict=True) if n],leave_best_net_vs256=sum(net_gain)-max(0,*net_gain),
            different_ordered_lists_vs256=changed[name])
    time=data['times']
    for name in ('pairs','restart'):
        score=result[name]
        elapsed=time['pairs'] if name=='pairs' else time['ordinary']+time['restart_extra']
        score.update(seconds=elapsed,accuracy_gate=len(score['novel_frames'])>=2 and score['leave_best_net_vs256']>0,
            efficiency_gate=changed[name]==0 and elapsed<=.8*time['wide'])
    return dict(calls=len(data['rows']),frames=len(frames),reruns=sum(r['flipped'] is not None for r in data['rows']),
        distinct_targets_in_selected_sibling=sum(len(f['accessible']) for f in frames.values()),times=time,arms=result)


if __name__=='__main__':
    directory=Path(sys.argv[1])
    print(json.dumps({key:summarize(directory/(key+'.json')) for key in ('supplied','paid')},indent=2))
