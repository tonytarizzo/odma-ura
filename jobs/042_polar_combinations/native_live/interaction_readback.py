"""Diagnostic overlap of complete output choices after all four actions have been frozen."""
from collections import Counter
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from frames import read,write
from native_complete import OUT


def main():
    spans={'waterfall_a':range(989201,989225),'waterfall_b':range(989301,989325)};panels={}
    for panel,seeds in spans.items():
        stats=Counter();cases=[]
        for seed in seeds:
            q,s,c=[read(OUT/panel/f'{k}_{seed}.json') for k in ('both','online','combined')];truth=Counter(c['labels'])
            assert q['y']==s['y']==c['y'];Q,S,C=[truth&Counter(dict(r['raw']['action'])) for r in (q,s,c)]
            union=Q|S;joint_extra=C-union;other_extra=union-C;native=Counter(dict(c['native']['action']));pre=set(c['prefix']['bank'])
            delta=C.total()-max(Q.total(),S.total());st=Counter(joint_only=joint_extra.total(),single_union_only=other_extra.total(),
                joint_exclusive_in_native=(joint_extra&native).total(),joint_exclusive_in_prefix_bank=sum(n for w,n in joint_extra.items() if w in pre),
                one_oracle_selected_misses=100-max(Q.total(),S.total()),joint_misses=100-C.total(),
                joint_beats_better_single=int(delta>0),joint_ties_better_single=int(delta==0),joint_loses_better_single=int(delta<0))
            stats.update(st);cases.append(dict(seed=seed,**st))
        panels[panel]=dict(totals=stats,frames=cases)
    aggregate=sum((x['totals'] for x in panels.values()),Counter());write(OUT/'waterfall_interaction_overlap.json',dict(panels=panels,pooled=aggregate));print(aggregate,flush=True)


if __name__=='__main__':main()
