"""Count-verified matched results for the combined receiver, including small paper subsets."""
from collections import Counter
import numpy as np

from frames import OUT,PANELS,read,write
from audit import check_counts,gate,intervals
from trial import CONTROLS,totals


def load_rows(panel):
    selected=read(OUT/'selected'/'freeze.json')['policy'];rows=[]
    for seed in PANELS[panel]:
        root=OUT/panel;base=read(root/f'frame_{seed}.json');cold=read(root/f'prefix_{seed}.json')
        side=read(OUT/'selected'/panel/f'{seed}.json');joint=read(OUT/'member'/panel/f'{seed}.json')
        assert side['policy']==selected and side['seed']==joint['seed']==seed
        assert len({r['y'] for r in (cold,base,side,joint)})==1
        assert base['arms']['held_scan_rate']['action']==joint['arms']['base']['action']
        truth=Counter(cold['labels'])
        for key,arm in side['arms'].items():check_counts(arm,truth);base['arms'][key]=arm
        for k in ('mutual','oneway','first'):
            arm=joint['arms'][k];check_counts(arm,truth)
            base['arms']['held_pair_'+k]={**arm,'seconds':arm.get('gross',arm['seconds'])}
        base['native_calls']={'held':cold['prefix']['held']['native_calls'],'selected':side['prefix']['native_calls']}
        base['labels']=cold['labels'];rows.append(base)
    return rows


def collision_stats(rows,arms):
    pop=Counter();out={k:Counter() for k in arms}
    for row in rows:
        truth=Counter(row['labels']);pat=Counter(w>>87 for w in row['labels'])
        pop['frames']+=1;pop['repeated_message_copies']+=100-len(truth)
        pop['copies_on_shared_placements']+=sum(n for n in pat.values() if n>=2)
        pop['frames_with_shared_placements']+=int(len(pat)<100)
        for k in arms:
            arm=row['arms'][k];missed=truth-Counter(dict(arm['action']))
            out[k]['missed_singleton_placements']+=sum(c for w,c in missed.items() if pat[w>>87]==1)
            out[k]['missed_shared_placements']+=sum(c for w,c in missed.items() if pat[w>>87]>=2)
            out[k]['error_frames']+=int(bool(missed));out[k]['severe_frames']+=int(missed.total()>=50)
    return dict(population=pop,arms=out)


def main():
    blocks=[load_rows(k) for k in ('A','B')];rows=sum(blocks,[])
    assert len({r['y'] for r in rows})==128
    candidates=('held_scan_rate','selected_scan_rate','held_scan_always','selected_scan_always','held_pair_mutual')
    controls={c:list(CONTROLS) for c in candidates}
    for k in ('selected_scan_rate','held_scan_always','held_pair_mutual'):controls[k].append('held_scan_rate')
    controls['selected_scan_always']+=['held_scan_rate','selected_scan_rate']
    gates={k:gate(blocks,k,controls[k]) for k in candidates}
    base='selected_scan_rate';extra_eff=[]
    for b in blocks:
        t=totals(b);nc={k:sum(r['native_calls'][k] for r in b) for k in ('held','selected')}
        ratio=t[base]['seconds']/t['held_scan_rate']['seconds'];calls=nc['selected']/nc['held']
        extra_eff.append(dict(native_calls=nc,time_ratio=ratio,call_ratio=calls,
            passed=all(t[base][j]<=t['held_scan_rate'][j] for j in ('misses','false')) and calls<=.85 and ratio<=.92))
    details={k:intervals(blocks,k,other) for k,other in (('held_pair_mutual','held_scan_rate'),('held_pair_oneway','held_scan_rate'),
        ('held_pair_first','held_scan_rate'),('selected_scan_rate','held_scan_rate'),('selected_two','scalar_two'),
        ('held_scan_always','held_scan_rate'),('selected_scan_always','selected_scan_rate'))}
    keys=['native','original','scalar_magnitude','held_magnitude','scalar_magnitude_rate','scalar_two','scalar_scan',*candidates]
    study=dict(totals=totals(rows),cohorts=[totals(b) for b in blocks],gates=gates,online_efficiency=extra_eff,details=details,
               collisions=collision_stats(rows,keys),paper16=totals(blocks[0][:8]+blocks[1][:8]),
               paper32=totals(blocks[0][:16]+blocks[1][:16]))
    write(OUT/'comparison.json',study)
    for k in keys:
        t=study['totals'][k];print(k,t['misses'],t['false'],round(t['seconds'],2))
    print('prospective accuracy:',{k:v['passes'] for k,v in gates.items()},'serial efficiency:',[e['passed'] for e in extra_eff])


if __name__=='__main__':main()
